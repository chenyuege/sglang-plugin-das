import os
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("MSA2 tests require PyTorch") from exc

from hcu_sglang.layers.attention.msa2.ops import (
    Config,
    attend,
    compress,
    pack,
    rotate,
    select_blocks,
)
from hcu_sglang.layers.attention.msa2.storage import FileTransport, LayerPages, PagePool


class TestMSA2(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1213)

    def test_stage3_config(self):
        self.assertEqual(Config().stage3, "torch")
        with self.assertRaisesRegex(ValueError, "stage3"):
            Config(stage3="unknown")
        with self.assertRaisesRegex(ValueError, "128 blocks"):
            Config(stage3="flashmla", topk=129)

    def test_partial_rotation_preserves_values(self):
        x = torch.randn(5, 2, 256)
        y = rotate(x, torch.arange(5), 10000.0)
        torch.testing.assert_close(x[..., 64:], y[..., 64:], atol=0, rtol=0)
        torch.testing.assert_close(x[..., :64].norm(dim=-1), y[..., :64].norm(dim=-1))
        torch.testing.assert_close(x[0], y[0])
        self.assertFalse(torch.equal(x[1], y[1]))

    def test_pooling_and_shared_selection(self):
        keys = torch.randn(64, 128)
        pooled = compress(keys, torch.zeros(128))
        torch.testing.assert_close(pooled, keys.view(16, 4, 128).mean(1))
        q = torch.zeros(2, 2, 128)
        q[:, 1, 2] = 2
        pooled.zero_()
        pooled[10, 2] = 10
        ids = select_blocks(q, pooled, 63, Config(topk=3, local=1))
        self.assertEqual(ids.tolist(), [[0, 3, 2], [0, 4, 2]])
        pooled[15, 2] = 100
        ids = select_blocks(q, pooled, 63, Config(topk=3, local=1))
        self.assertEqual(ids.tolist(), [[0, 3, 2], [0, 4, 3]])

    def test_short_prompt_ties_and_future_blocks(self):
        cfg = Config(topk=4, local=2)
        ids = select_blocks(torch.ones(81, 2, 128), torch.zeros(20, 128), 0, cfg)
        self.assertEqual(ids[0].tolist(), [0, -1, -1, -1])
        self.assertEqual(ids[16].tolist(), [0, 1, -1, -1])
        self.assertEqual(ids[-1].tolist(), [0, 4, 5, 1])
        self.assertTrue((ids <= torch.arange(81)[:, None] // 16).all())

    def test_file_cache_tail_reuse_and_capacity(self):
        transport = FileTransport(None)
        self.addCleanup(transport.close)
        pool = PagePool(transport, 5)
        cache = LayerPages(Config(topk=4, hot=3), pool)
        keys = torch.randn(80, 256)
        ids = torch.tensor([[0, 2, 3, 1]])
        cache.prefetch(ids)
        cache.consume(keys[:79], ids)
        self.assertEqual(set(cache.hot), {0, 2, 3})
        cache.prefetch(ids.expand(4, -1))
        self.assertEqual(pool.stats["misses"], 1)
        data, blocks = cache.consume(keys[79:], ids)
        self.assertEqual(blocks.tolist(), list(range(5)))
        self.assertTrue(torch.equal(data.flatten(), pack(keys).flatten()))
        with self.assertRaises(MemoryError):
            pool.write(data[:1])
        cache.release(keys.device)
        self.assertEqual(sorted(pool.write(data)), list(range(5)))
        self.assertEqual(pool.stats["submitted"], pool.stats["finished"])

    def test_short_read_never_reaches_attention(self):
        transport = FileTransport(None)
        self.addCleanup(transport.close)
        ticket = transport.submit([0])
        with self.assertRaisesRegex(OSError, "short page read"):
            transport.finish(ticket, "cpu")

    def test_no_double_submit_and_rollback(self):
        transport = FileTransport(None)
        self.addCleanup(transport.close)
        pool = PagePool(transport, 1)
        cache = LayerPages(Config(), pool)
        cache.prefetch(torch.zeros(1, 1, dtype=torch.int32))
        with self.assertRaisesRegex(RuntimeError, "unfinished"):
            cache.prefetch(torch.zeros(1, 1, dtype=torch.int32))
        transport.file.close()
        with self.assertRaises(ValueError):
            cache.consume(torch.randn(16, 256), torch.zeros(1, 1, dtype=torch.int32))
        self.assertEqual(pool.free, [0])
        self.assertEqual(cache.offsets, [])

    @unittest.skipUnless(
        os.getenv("SGLANG_PLUGINS") == "hcu_minimax_m4"
        and torch.version.hip
        and torch.cuda.is_available(),
        "needs SGLang M4 on HCU",
    )
    def test_flashmla_stage3_dispatch(self):
        from importlib.util import find_spec
        from types import SimpleNamespace

        if find_spec("flash_mla._msa2") is None:
            self.skipTest("optional FlashMLA MSA2 extension not built")
        from flash_mla import msa2_sparse_fwd

        from hcu_sglang.layers.attention.msa2.backend import MSA2Backend

        cfg = Config(stage3="flashmla")
        backend = MSA2Backend(SimpleNamespace(msa2_config=cfg, msa2_pool=None))
        self.assertIs(backend.attend, msa2_sparse_fwd)
        q = torch.randn(1, 8, 256, device="cuda")
        kv = pack(torch.randn(3, 16, 256, device="cuda"))
        positions = torch.tensor([84], device="cuda")
        blocks = torch.tensor([[0, 5, 3]], device="cuda", dtype=torch.int32)
        ids = torch.tensor([0, 3, 5], device="cuda", dtype=torch.int32)
        args = q, kv, blocks, positions, ids
        torch.testing.assert_close(
            backend.attend(*args), attend(*args), atol=1e-5, rtol=1e-4
        )

    @unittest.skipUnless(
        torch.version.hip and torch.cuda.is_available(), "requires HCU"
    )
    def test_attention_graph_replay(self):
        q = torch.randn(1, 8, 256, device="cuda")
        kv = pack(torch.randn(3, 16, 256, device="cuda"))
        positions = torch.tensor([80], device="cuda")
        blocks = torch.tensor([[0, 5, 3]], device="cuda", dtype=torch.int32)
        ids = torch.tensor([0, 3, 5], device="cuda", dtype=torch.int32)

        def compute():
            return attend(q, kv, blocks, positions, ids)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                compute()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = compute()
        for position in (80, 94, 95):
            q.normal_()
            positions.fill_(position)
            graph.replay()
            torch.testing.assert_close(out, compute())

    @unittest.skipUnless(
        os.getenv("SGLANG_PLUGINS") == "hcu_minimax_m4", "needs SGLang M4"
    )
    @torch.inference_mode()
    def test_packed_requests_reorder_and_chunked_decode(self):
        from types import SimpleNamespace

        from sglang.srt.layers.attention.attention_registry import ATTENTION_BACKENDS
        from sglang.srt.model_executor.forward_context import (
            ForwardContext,
            forward_context,
        )
        from sglang.srt.plugins import load_plugins

        from examples.minimax_m4_msa2 import batch_for
        from hcu_sglang.layers.attention.msa2.layer import MSA2Layer, run_layers

        load_plugins()
        cfg = Config(heads=2, index_heads=2, topk=4, hot=3)
        modules = [MSA2Layer(i, 16, cfg) for i in range(3)]
        ff = [torch.nn.Linear(16, 16) for _ in modules]
        device = "cuda" if torch.cuda.is_available() else "cpu"
        for m in modules + ff:
            m.to(device)
        data = [torch.randn(size, 16, device=device) for size in (83, 66)]
        transport = FileTransport(None)
        self.addCleanup(transport.close)
        pool = PagePool(transport, 80)
        backend = ATTENTION_BACKENDS["hcu_msa2"](
            SimpleNamespace(msa2_config=cfg, msa2_pool=pool)
        )
        self.assertIs(backend.attend, attend)

        def run(reqs, prefix, sizes, decode=False):
            batch = batch_for(device, reqs, prefix, sizes, decode)
            inputs = torch.cat(
                [data[r][p : p + n] for r, p, n in zip(reqs, prefix, sizes)]
            )
            return run_layers(inputs, batch, modules, ff).split(sizes)

        with forward_context(ForwardContext(backend)):
            full = run([0, 1], [0, 0], [83, 66])
            with self.assertRaisesRegex(ValueError, "reused request"):
                run([0], [0], [1])
            for i in (0, 1):
                backend.release(i)
            first = run([1, 0], [0, 0], [15, 17])
            second = run([0, 1], [17, 15], [65, 50])
            third = run([1, 0], [65, 82], [1, 1], True)
            for i in (0, 1):
                chunked = torch.cat([first[1 - i], second[i], third[1 - i]])
                torch.testing.assert_close(chunked, full[i], atol=3e-5, rtol=1e-4)
                backend.release(i)
        self.assertEqual(len(set(pool.free)), pool.next_id)


if __name__ == "__main__":
    unittest.main()

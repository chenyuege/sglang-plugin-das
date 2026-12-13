import argparse
import json
import os
from types import SimpleNamespace

import torch
from sglang.srt.layers.attention.attention_registry import ATTENTION_BACKENDS
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.plugins import load_plugins
from torch import nn

from hcu_sglang.layers.attention.msa2.layer import MSA2Layer, run_layers
from hcu_sglang.layers.attention.msa2.ops import BLOCK, DIM, INDEX, ROTARY, Config
from hcu_sglang.layers.attention.msa2.storage import FileTransport, PagePool


def batch_for(device, requests, prefixes, sizes, decode=False):
    lengths = [a + b for a, b in zip(prefixes, sizes, strict=True)]
    positions = torch.cat([torch.arange(a, b) for a, b in zip(prefixes, lengths)])
    return ForwardBatch(
        forward_mode=ForwardMode.DECODE if decode else ForwardMode.EXTEND,
        batch_size=len(requests),
        input_ids=positions.to(device),
        positions=positions.to(device),
        req_pool_indices=torch.tensor(requests, dtype=torch.int32, device=device),
        seq_lens=torch.tensor(lengths, dtype=torch.int32, device=device),
        seq_lens_sum=sum(lengths),
        extend_seq_lens=torch.tensor(sizes, dtype=torch.int32, device=device),
        extend_prefix_lens=torch.tensor(prefixes, dtype=torch.int32, device=device),
        out_cache_loc=torch.arange(len(positions), device=device),
    )


def last_oracle(layer, q, keys, index_q, index_k):
    length = len(keys)
    count = (length + BLOCK - 1) // BLOCK
    cfg = layer.config
    forced = {0, *range(max(0, count - cfg.local), count)}
    scores = {}
    probe = layer.probe.detach().cpu().double()
    for b in range(count):
        if b in forced:
            continue
        windows = index_k[b * BLOCK : (b + 1) * BLOCK].double().view(4, 4, INDEX)
        logits = torch.einsum("wtd,d->wt", windows, probe) / INDEX**0.5
        representatives = torch.einsum("wt,wtd->wd", logits.softmax(1), windows)
        scores[b] = (index_q.double() @ representatives.T).max().item()
    ranked = sorted(scores, key=scores.get, reverse=True)
    selected = forced.union(ranked[: cfg.topk - len(forced)])
    cache = keys.double().clamp(-448, 448).to(torch.float8_e4m3fn).double()
    mask = torch.tensor([i // BLOCK in selected for i in range(length)])
    logits = q.double() @ cache.T / DIM**0.5
    expected = logits.masked_fill(~mask, -torch.inf).softmax(-1) @ cache[:, ROTARY:]
    return sorted(selected), expected


@torch.inference_mode()
def check(device, directory, full, transport=None, *, stage3="torch"):
    torch.manual_seed(1213)
    config = (
        Config(hot=6, stage3=stage3)
        if full
        else Config(heads=4, index_heads=3, topk=5, hot=3, stage3=stage3)
    )
    n = 2111 if full else 111
    width = 64
    layers = nn.ModuleList(MSA2Layer(i, width, config) for i in range(3)).to(device)
    ffns = nn.ModuleList(nn.Linear(width, width, bias=False) for _ in layers).to(device)
    tokens = torch.randn(n + 3, width, device=device)
    if transport is None:
        transport = FileTransport(directory)
    pool = PagePool(transport, capacity=1024)
    backend = ATTENTION_BACKENDS["hcu_msa2"](
        SimpleNamespace(msa2_config=config, msa2_pool=pool)
    )
    traces = []
    outputs = []
    selected = []

    def record_main(module, args, out):
        q, k = args[:2]
        traces.append((q[-1].cpu(), k[:, 0].cpu(), out[-1].cpu()))

    def record_indices(module, args):
        state = backend.states[7, 2]
        selected.append(state.selected[-1].cpu().tolist())

    target = layers[2]
    target.attention.register_forward_hook(record_main)
    target.attention.register_forward_pre_hook(record_indices)
    layers[0].register_forward_hook(lambda m, a, y: outputs.append(y.clone()))
    try:
        with forward_context(ForwardContext(backend)):
            for start, size in [(0, n), (n, 1), (n + 1, 1), (n + 2, 1)]:
                batch = batch_for(device, [7], [start], [size], decode=size == 1)
                result = run_layers(tokens[start : start + size], batch, layers, ffns)
                assert result.shape == (size, width) and result.isfinite().all()
        history = torch.cat(outputs)
        all_pos = torch.arange(len(history), device=device)
        x = target.norm(history)
        meta = SimpleNamespace(positions=all_pos)
        iq = target._project(x, meta, target.iq, target.iq_norm, config.index_heads)
        ik = target._project(x, meta, target.ik, target.ik_norm, 1)
        keys = torch.cat([t[1] for t in traces])
        for j, (q, _, actual) in enumerate(traces):
            end = n + j
            ids, reference = last_oracle(
                target, q, keys[:end], iq[end - 1].cpu(), ik[:end, 0].cpu()
            )
            got = sorted(i for i in selected[j] if i >= 0)
            assert got == ids, (got, ids)
            error = (actual.double() - reference.flatten()).abs().max().item()
            torch.testing.assert_close(
                actual, reference.flatten().float(), atol=1e-5, rtol=1e-4
            )
            print(
                json.dumps(
                    {"length": end, "blocks": len(ids), "layer": 2, "max_abs": error}
                )
            )
        assert pool.stats["misses"] > 0 and pool.stats["evicted"] > 0
        assert pool.stats["submitted"] == pool.stats["finished"] > 0
        print(
            json.dumps(
                dict(mode="full" if full else "small", stage3=stage3, **pool.stats)
            )
        )
    finally:
        backend.release(7)
        transport.close()
    assert len(pool.free) == pool.next_id and not backend.states


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--directory", default=None)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--stage3", choices=("torch", "flashmla"), default="torch")
    args = parser.parse_args()
    if "hcu_minimax_m4" not in os.getenv("SGLANG_PLUGINS", "").split(","):
        parser.error("set SGLANG_PLUGINS=hcu_minimax_m4 before importing SGLang")
    load_plugins()
    check(args.device, args.directory, args.full, stage3=args.stage3)
    print("MSA2_DEMO_PASS")

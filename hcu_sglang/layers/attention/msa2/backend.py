from dataclasses import dataclass

import torch
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.model_executor.forward_batch_info import ForwardMode

from .ops import DIM, GROUP, INDEX, ROTARY, attend, compress, select_blocks
from .storage import LayerPages


@dataclass
class _State:
    cache: LayerPages
    length: int = 0
    pooled: torch.Tensor | None = None
    remainder: torch.Tensor | None = None
    selected: torch.Tensor | None = None

    def prepare(self, q, k, probe, config):
        if self.selected is not None:
            raise RuntimeError("duplicate MSA2 plan")
        if self.remainder is not None:
            k = torch.cat((self.remainder, k))
        end = len(k) // GROUP * GROUP
        pooled = compress(k[:end], probe)
        if self.pooled is not None:
            pooled = torch.cat((self.pooled, pooled))
        self.remainder = k[end:].clone()
        self.pooled = pooled
        self.selected = select_blocks(q, pooled, self.length, config)
        self.cache.prefetch(self.selected)


class MSA2Backend(AttentionBackend):
    def __init__(self, runner):
        super().__init__()
        self.config = runner.msa2_config
        if self.config.stage3 == "flashmla":
            from flash_mla import msa2_sparse_fwd

            self.attend = msa2_sparse_fwd
        else:
            self.attend = attend
        self.pool = runner.msa2_pool
        self.states = {}
        self.batch = None
        self.token_to_kv_pool = getattr(runner, "token_to_kv_pool", None)
        self.req_to_token_pool = getattr(runner, "req_to_token_pool", None)

    def init_forward_metadata(self, forward_batch):
        if any(s.selected is not None for s in self.states.values()):
            raise RuntimeError("consume or release outstanding MSA2 plans first")
        batch = forward_batch
        if batch.forward_mode == ForwardMode.DECODE:
            lengths = [1] * batch.batch_size
        elif batch.forward_mode == ForwardMode.EXTEND:
            lengths = batch.extend_seq_lens.tolist()
        else:
            raise NotImplementedError("MSA2 supports eager EXTEND and DECODE")
        requests = batch.req_pool_indices.tolist()
        if len(set(requests)) != batch.batch_size or len(requests) != batch.batch_size:
            raise ValueError("expected one row per active request")
        spans = []
        offset = 0
        for req, end, size in zip(
            requests, batch.seq_lens.tolist(), lengths, strict=True
        ):
            if size <= 0 or size > end or req < 0:
                raise ValueError("invalid MSA2 request span")
            spans.append((req, end - size, slice(offset, offset + size)))
            offset += size
        if offset != len(batch.input_ids):
            raise ValueError("MSA2 does not accept padded batches")
        self.spans = spans
        self.batch = batch

    def plan(self, layer_id, batch, q, k, probe):
        if batch is not self.batch:
            raise RuntimeError("stale forward metadata")
        rows = len(batch.input_ids)
        if q.shape != (rows, self.config.index_heads, INDEX) or k.shape != (
            rows,
            INDEX,
        ):
            raise ValueError("incorrect index projection layout")
        for req, prefix, span in self.spans:
            key = req, layer_id
            if key not in self.states:
                if prefix:
                    raise ValueError("missing request history")
                self.states[key] = _State(LayerPages(self.config, self.pool))
            state = self.states[key]
            if state.length != prefix:
                raise ValueError("non-contiguous prefix or reused request slot")
            state.prepare(q[span], k[span], probe, self.config)

    def _run(self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs):
        if forward_batch is not self.batch or not save_kv_cache or kwargs:
            raise ValueError("expected current append-only MSA2 batch")
        if layer.scaling != DIM**-0.5 or layer.v_head_dim != DIM - ROTARY:
            raise ValueError("incorrect MSA2 scaling or value dimension")
        rows = len(forward_batch.input_ids)
        if q.shape != (rows, self.config.heads, DIM) or k.shape != (rows, 1, DIM):
            raise ValueError("incorrect shared-KV layout")
        if (
            v.data_ptr() != k[..., ROTARY:].data_ptr()
            or v.shape != (rows, 1, DIM - ROTARY)
            or v.stride(-1) != 1
            or (rows > 1 and v.stride(0) != k.stride(0))
        ):
            raise ValueError("V must alias the non-rotary part of K")
        result = []
        for req, prefix, span in self.spans:
            state = self.states.get((req, layer.layer_id))
            if state is None or state.selected is None or state.length != prefix:
                raise RuntimeError("missing lookahead or stale plan")
            selected = state.selected
            pages, ids = state.cache.consume(k[span, 0], selected)
            positions = torch.arange(len(selected), device=q.device) + prefix
            for part in range(0, len(selected), 16):
                tile = slice(part, part + 16)
                result.append(
                    self.attend(
                        q[span][tile], pages, selected[tile], positions[tile], ids
                    )
                )
            state.length += len(selected)
            state.selected = None
        if not result:
            return q.new_empty((0, self.config.heads * (DIM - ROTARY)))
        return torch.cat(result)

    forward_extend = _run
    forward_decode = _run

    def release(self, req):
        for key in [key for key in self.states if key[0] == req]:
            state = self.states.pop(key)
            if state.pooled is not None:
                state.cache.release(state.pooled.device)

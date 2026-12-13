from dataclasses import dataclass

import torch

BLOCK = 16
DIM = 256
ROTARY = 64
INDEX = 128
GROUP = 4
PAGE = BLOCK * DIM


@dataclass(frozen=True)
class Config:
    topk: int = 128
    local: int = 2
    hot: int = 128
    heads: int = 128
    index_heads: int = 16
    theta: float = 10000.0
    stage3: str = "torch"

    def __post_init__(self):
        if self.stage3 not in ("torch", "flashmla"):
            raise ValueError("stage3 must be torch or flashmla")
        if self.stage3 == "flashmla" and self.topk > 128:
            raise ValueError("FlashMLA MSA2 supports up to 128 blocks")
        if not 1 <= self.local < self.topk or self.hot < self.local + 1:
            raise ValueError("reserve slots for sink and local blocks")
        if min(self.heads, self.index_heads, self.theta) <= 0:
            raise ValueError("invalid head count or rotary base")


def rotate(x, positions, theta):
    freq = torch.arange(0, ROTARY, 2, device=x.device).float() / ROTARY
    angle = positions.float()[:, None, None] * theta ** (-freq)
    cosine, sine = angle.cos(), angle.sin()
    a, b = x[..., :ROTARY].float().unflatten(-1, (-1, 2)).unbind(-1)
    prefix = torch.stack((a * cosine - b * sine, b * cosine + a * sine), -1)
    return torch.cat((prefix.flatten(-2).to(x.dtype), x[..., ROTARY:]), -1)


def compress(keys, pool_query):
    keys = keys.reshape(-1, GROUP, INDEX).float()
    weights = (keys @ pool_query.float() * INDEX**-0.5).softmax(-1)
    return (weights[..., None] * keys).sum(1)


def select_blocks(q, pooled, start, config):
    count = (start + len(q) + BLOCK - 1) // BLOCK
    slots = BLOCK // GROUP
    padded = torch.nn.functional.pad(pooled, (0, 0, 0, count * slots - len(pooled)))
    scores = q.float() @ padded.T * INDEX**-0.5
    scores = scores.view(len(q), -1, count, slots).amax((1, 3))
    ids = torch.arange(count, device=q.device)[None, :]
    current = (start + torch.arange(len(q), device=q.device)[:, None]) // BLOCK
    required = (ids == 0) | (ids > current - config.local)
    scores.masked_fill_(required, torch.inf)
    scores.masked_fill_(ids > current, -torch.inf)
    order = scores.argsort(dim=-1, descending=True, stable=True)[:, : config.topk]
    return torch.where(order <= current, order, -1).int()


def pack(k):
    return k.clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)


def attend(q, pages, block_ids, positions, page_ids):
    from flash_mla.msa_interface import expand_kv_block_indexes_to_token_indices

    indices = expand_kv_block_indexes_to_token_indices(
        block_ids.contiguous(), block_size=BLOCK, token_topk=block_ids.shape[1] * BLOCK
    )
    valid = (indices >= 0) & (indices <= positions[:, None])
    keys = pages.view(torch.float8_e4m3fn).float().view(-1, DIM)
    slots = torch.searchsorted(page_ids, block_ids.clamp_min(0).contiguous())
    physical = slots[..., None] * BLOCK + torch.arange(BLOCK, device=q.device)
    kv = keys[physical.flatten(1)]
    logits = q.float() @ kv.transpose(1, 2) * DIM**-0.5
    weights = logits.masked_fill(~valid[:, None], -torch.inf).softmax(-1)
    return (weights @ kv[..., ROTARY:]).to(q.dtype).flatten(1)

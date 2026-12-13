import torch
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.model_executor.forward_context import get_attn_backend
from torch import nn

from .ops import DIM, INDEX, ROTARY, rotate


class MSA2Layer(nn.Module):
    def __init__(self, layer_id, hidden_size, config):
        super().__init__()
        self.layer_id = layer_id
        self.config = config
        self.norm = nn.RMSNorm(hidden_size, eps=1e-6)
        self.q = nn.Linear(hidden_size, config.heads * DIM, bias=False)
        self.k = nn.Linear(hidden_size, DIM, bias=False)
        self.q_norm = nn.RMSNorm(DIM, eps=1e-6)
        self.k_norm = nn.RMSNorm(DIM, eps=1e-6)
        self.iq = nn.Linear(hidden_size, config.index_heads * INDEX, bias=False)
        self.ik = nn.Linear(hidden_size, INDEX, bias=False)
        self.iq_norm = nn.RMSNorm(INDEX, eps=1e-6)
        self.ik_norm = nn.RMSNorm(INDEX, eps=1e-6)
        self.probe = nn.Parameter(torch.randn(INDEX))
        self.attention = RadixAttention(
            config.heads, DIM, DIM**-0.5, 1, layer_id, v_head_dim=DIM - ROTARY
        )
        self.out = nn.Linear(config.heads * (DIM - ROTARY), hidden_size, bias=False)

    def _project(self, x, batch, proj, norm, heads):
        z = norm(proj(x).unflatten(-1, (heads, -1)))
        return rotate(z, batch.positions, self.config.theta)

    def prefetch(self, residual, batch):
        x = self.norm(residual)
        q = self._project(x, batch, self.iq, self.iq_norm, self.config.index_heads)
        k = self._project(x, batch, self.ik, self.ik_norm, 1)
        get_attn_backend().plan(self.layer_id, batch, q, k[:, 0], self.probe)

    def forward(self, residual, batch):
        if self.layer_id < 2:
            self.prefetch(residual, batch)
        x = self.norm(residual)
        q = self._project(x, batch, self.q, self.q_norm, self.config.heads)
        k = self._project(x, batch, self.k, self.k_norm, 1)
        h = self.attention(q, k, k[..., ROTARY:], batch)
        return residual + self.out(h)


def run_layers(hidden, batch, layers, feed_forward):
    if len(layers) != len(feed_forward):
        raise ValueError("one residual FFN per MSA2 layer is required")
    backend = get_attn_backend()
    backend.init_forward_metadata(batch)
    for i, layer in enumerate(layers):
        hidden = layer(hidden, batch)
        if i + 2 < len(layers):
            layers[i + 2].prefetch(hidden, batch)
        hidden = hidden + feed_forward[i](hidden)
    return hidden

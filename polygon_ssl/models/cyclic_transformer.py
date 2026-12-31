"""Transformer encoder with cyclic relative position bias.

A closed boundary has no natural origin, so absolute position encodings would
break start-point invariance. Instead every attention layer adds a learnable
bias b(d(i, j)) where d is the cyclic distance min(|i-j|, N-|i-j|) between
boundary tokens (a T5-style relative bias with the distance defined on the
ring). Special tokens (CLS, GLOBAL) get three dedicated buckets:
special->boundary, boundary->special, special->special.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CyclicRelativeBias(nn.Module):
    def __init__(self, n_boundary: int, n_special: int, n_heads: int,
                 position_bias: str = "cyclic"):
        super().__init__()
        if position_bias not in {"cyclic", "linear"}:
            raise ValueError("position_bias must be cyclic or linear")
        self.position_bias = position_bias
        # Linear ablation uses the ordinary unsigned distance |i-j|. Special
        # buckets, attention, depth and width are otherwise unchanged.
        n_cyc = n_boundary // 2 + 1 if position_bias == "cyclic" else n_boundary
        self.table = nn.Embedding(n_cyc + 3, n_heads)
        nn.init.zeros_(self.table.weight)

        s = n_special + n_boundary
        bucket = torch.full((s, s), n_cyc + 2, dtype=torch.long)  # special-special
        i = torch.arange(n_boundary)
        if position_bias == "cyclic":
            d = (i[None, :] - i[:, None]) % n_boundary
            d = torch.minimum(d, n_boundary - d)
        else:
            d = (i[None, :] - i[:, None]).abs()
        bucket[n_special:, n_special:] = d
        bucket[:n_special, n_special:] = n_cyc      # special query -> boundary key
        bucket[n_special:, :n_special] = n_cyc + 1  # boundary query -> special key
        self.register_buffer("bucket", bucket, persistent=False)

    def forward(self) -> torch.Tensor:
        """Additive attention bias of shape (1, n_heads, S, S)."""
        return self.table(self.bucket).permute(2, 0, 1).unsqueeze(0)


class _SelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        qkv = self.qkv(x).reshape(b, s, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)  # each (B, H, S, hd)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=bias, dropout_p=self.dropout if self.training else 0.0
        )
        return self.proj(out.transpose(1, 2).reshape(b, s, d))


class _Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = _SelfAttention(d_model, n_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), bias)
        return x + self.ffn(self.norm2(x))


class CyclicTransformer(nn.Module):
    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 6,
        d_ff: int = 1024,
        n_boundary: int = 64,
        n_special: int = 2,
        dropout: float = 0.1,
        position_bias: str = "cyclic",
    ):
        super().__init__()
        self.bias = CyclicRelativeBias(n_boundary, n_special, n_heads, position_bias)
        self.blocks = nn.ModuleList(
            _Block(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bias = self.bias()
        for block in self.blocks:
            x = block(x, bias)
        return self.norm(x)

"""Polygon encoder: token embedding + [CLS] + global token + cyclic Transformer."""

from __future__ import annotations

import torch
import torch.nn as nn

from polygon_ssl.models.cyclic_transformer import CyclicTransformer


class PolygonEncoder(nn.Module):
    """Sequence layout: [CLS, GLOBAL, b_0 ... b_{N-1}]; embedding z = h[CLS]."""

    N_SPECIAL = 2

    def __init__(
        self,
        d_in: int = 4,
        g_in: int = 6,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 6,
        d_ff: int = 1024,
        n_points: int = 64,
        dropout: float = 0.1,
        position_bias: str = "cyclic",
    ):
        super().__init__()
        self.n_points = n_points
        self.d_model = d_model
        self.token_proj = nn.Linear(d_in, d_model)
        self.global_proj = nn.Sequential(
            nn.Linear(g_in, d_model), nn.GELU(), nn.Linear(d_model, d_model)
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.transformer = CyclicTransformer(
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
            n_boundary=n_points,
            n_special=self.N_SPECIAL,
            dropout=dropout,
            position_bias=position_bias,
        )

    def forward(
        self,
        tokens: torch.Tensor,
        gfeat: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """tokens (B, N, d_in), gfeat (B, g_in), mask bool (B, N) True = masked.

        Returns hidden states (B, N_SPECIAL + N, d_model).
        """
        b = tokens.shape[0]
        x = self.token_proj(tokens)
        if mask is not None:
            x = torch.where(mask.unsqueeze(-1), self.mask_token.to(x.dtype), x)
        seq = torch.cat(
            [
                self.cls_token.expand(b, -1, -1),
                self.global_proj(gfeat).unsqueeze(1),
                x,
            ],
            dim=1,
        )
        return self.transformer(seq)

    @torch.no_grad()
    def embed(self, tokens: torch.Tensor, gfeat: torch.Tensor) -> torch.Tensor:
        """Frozen-encoder convenience: shape embedding z (B, d_model)."""
        return self.forward(tokens, gfeat)[:, 0]

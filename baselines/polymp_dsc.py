"""PolyMP-DSC exterior-ring backbone with independent graph statistics.

Reference: zexhuang/PolyMP, commit 1c8613a6c4e778c55a4f63f6dd6ceffca3b7e01d.
Evaluate the two directed edges per vertex in parallel. Statistics match PyG
when evaluating one polygon at a time, even in batches with padding.
"""
from pathlib import Path

import numpy as np
import torch
from torch import nn


WEIGHT = Path(__file__).resolve().parent / "weights/PolyMP-DSC/glyph/frac0.8/epoch100.pt"


def normalize_ring(xy):
    # PyG NormalizeScale in local double coordinates before conversion to float32.
    pos = xy - xy.mean(0)
    return (pos * (0.999999 / np.abs(pos).max())).astype(np.float32)


class RingMessages(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.affine_w = nn.Parameter(torch.ones(channels))
        self.affine_b = nn.Parameter(torch.zeros(channels))
        self.linear = nn.Linear(channels * 2, 64)
        self.scale = nn.Parameter(torch.ones(64))
        self.shift = nn.Parameter(torch.zeros(64))
        self.activation = nn.PReLU()

    def forward(self, x, valid, lengths, neighbors):
        # Both directions occur, so the edge difference mean is zero.
        adj = x[torch.arange(len(x), device=x.device)[:, None, None], neighbors]
        delta = (adj - x.unsqueeze(2)).masked_fill(~valid.unsqueeze(2), 0)
        n_edges = 2 * lengths * x.size(-1)
        variance = delta.square().sum((1, 2, 3)) / (n_edges - 1)
        relative = delta / (variance.sqrt()[:, None, None, None] + 1e-5)
        features = torch.cat((x.unsqueeze(2).expand_as(adj),
                              self.affine_w * relative + self.affine_b), dim=-1)
        out = self.linear(features).amax(2).float()
        # PyG graph-mode LayerNorm for one graph, eps outside the square root.
        count = (lengths * out.size(-1))[:, None, None]
        mean = (out * valid).sum((1, 2), keepdim=True) / count
        centered = (out - mean) * valid
        std = (centered.square().sum((1, 2), keepdim=True) / count).sqrt()
        norm = centered / (std + 1e-5) * self.scale + self.shift
        return self.activation(norm.transpose(1, 2)).transpose(1, 2)


class PolyMPDSC(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.mp1 = RingMessages(2)
        self.mp2 = RingMessages(64)
        self.fc1 = nn.Sequential(nn.Linear(2, 64), nn.LayerNorm(64), nn.PReLU())
        self.fc2 = nn.Sequential(nn.Linear(64, 64), nn.LayerNorm(64), nn.PReLU())
        self.dropout = nn.Dropout(0.25)
        if pretrained:
            state = torch.load(WEIGHT, map_location="cpu", weights_only=True)["params"]
            backbone = {}
            for key, tensor in state.items():
                if key.startswith("cls."):
                    continue
                name = key.replace(".conv.nn.", ".linear.").replace(".conv.", ".")
                name = name.replace(".norm.weight", ".scale").replace(".norm.bias", ".shift")
                backbone[name.replace(".act.", ".activation.")] = tensor
            self.load_state_dict(backbone, strict=True)

    def forward(self, pos, lengths):
        indices = torch.arange(pos.size(1), device=pos.device)[None, :]
        valid = (indices < lengths[:, None]).unsqueeze(-1)
        neighbors = torch.stack((indices - 1, indices + 1), -1) % lengths[:, None, None]

        def pool(x):
            return x.masked_fill(~valid, -torch.inf).amax(1)

        g0 = self.fc1(pool(pos))
        h1 = self.mp1(pos, valid, lengths, neighbors)
        g1 = self.fc2(g0 + pool(h1))
        h2 = self.mp2(h1, valid, lengths, neighbors)
        return self.dropout(self.fc2(g0 + g1 + pool(h2)))

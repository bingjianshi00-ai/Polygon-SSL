"""DI-SSL (Figshare 32211402 v1), DeltaNet and ResNet1D-18 before the projection head."""
from pathlib import Path

import numpy as np
import torch
from torch import nn


WEIGHT = Path(__file__).resolve().parent / "weights/DI-SSL/seed42/backbone.pt"


def interpolate(xy):
    """Allocate 128 samples to closed-ring edges by largest fractional remainder."""
    if not 3 <= len(xy) <= 128:
        raise ValueError("DI-SSL expects 3 to 128 vertices excluding closure")
    v = (xy - (xy.min(0) + xy.max(0)) / 2).astype(np.float32)
    v /= np.ptp(xy, axis=0).max() / 2
    edges = np.roll(v, -1, axis=0) - v
    length = np.linalg.norm(edges, axis=1)
    quota = 128 * length / length.sum()
    counts = np.floor(quota).astype(int)
    counts[np.argsort(counts - quota)[:128 - counts.sum()]] += 1
    offset = np.arange(128) - np.repeat(np.cumsum(counts) - counts, counts)
    fraction = offset / np.repeat(counts, counts)
    return (np.repeat(v, counts, axis=0) +
            fraction[:, None] * np.repeat(edges, counts, axis=0)).astype(np.float32)


class Residual(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        stride = 1 if inputs == outputs else 2
        self.conv1 = nn.Conv1d(inputs, outputs, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm1d(outputs)
        self.conv2 = nn.Conv1d(outputs, outputs, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(outputs)
        self.downsample = nn.Identity() if stride == 1 else nn.Sequential(
            nn.Conv1d(inputs, outputs, 1, stride, bias=False), nn.BatchNorm1d(outputs))

    def forward(self, x):
        hidden = self.bn1(self.conv1(x)).relu()
        return (self.downsample(x) + self.bn2(self.conv2(hidden))).relu()


class DISSL(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("offsets", torch.tensor(
            [64, 32, 16, 8, 4, 2, 1, -32, -16, -8, -4, -2, -1]), persistent=False)
        self.conv1 = nn.Conv1d(13, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm1d(64)
        self.pool = nn.MaxPool1d(3, 2, 1)
        inputs = 64
        for i, outputs in enumerate((64, 128, 256, 512), 1):
            block = nn.Sequential(Residual(inputs, outputs), Residual(outputs, outputs))
            setattr(self, f"layer{i}", block)
            inputs = outputs
        self.fc = nn.Linear(512, 512)
        self.load_state_dict(torch.load(WEIGHT, map_location="cpu", weights_only=True))

    def forward(self, points):
        diff = points[:, self.offsets, None] - points[:, None]
        distances = diff.square().sum(-1).sqrt()
        x = self.pool(self.bn1(self.conv1(distances)).relu())
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return self.fc(x.mean(-1))

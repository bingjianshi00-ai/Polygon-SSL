"""Pretraining heads and losses: masked (l, theta) reconstruction + InfoNCE."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ReconstructionHead(nn.Module):
    """Predicts (l, sin(theta), cos(theta)) at masked boundary positions."""

    def __init__(self, d_model: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 3)
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)


def masked_reconstruction_loss(
    pred: torch.Tensor, target: torch.Tensor
) -> dict[str, torch.Tensor]:
    """pred/target (M, 3) with channels (l, sin, cos).

    Arclength: MSE. Turning angle is periodic, so it is supervised on the unit
    circle: MSE against (sin, cos) targets, which is monotone in 1 - cos(error)
    (the simple, stable stand-in for a von Mises NLL).
    """
    if pred.shape[0] == 0:
        zero = pred.sum() * 0.0
        return {"loss_l": zero, "loss_theta": zero, "loss_recon": zero}
    loss_l = F.mse_loss(pred[:, 0], target[:, 0])
    loss_theta = F.mse_loss(pred[:, 1:], target[:, 1:])
    return {"loss_l": loss_l, "loss_theta": loss_theta, "loss_recon": loss_l + loss_theta}


class ProjectionHead(nn.Module):
    def __init__(self, d_model: int, proj_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, proj_dim)
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


def info_nce(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    """Symmetric NT-Xent over the batch: positives are matching rows of z1/z2."""
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)
    logits = z1 @ z2.t() / temperature
    targets = torch.arange(z1.shape[0], device=z1.device)
    return 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.t(), targets))

"""Self-supervised pretraining: masked (l, theta) reconstruction + InfoNCE.

Per step, view A is encoded with 40% of its boundary tokens replaced by the
learnable [MASK] embedding (reconstruction loss on the masked positions); view
B is encoded clean. The two CLS embeddings form the contrastive pair, so the
contrastive head also sees the masked view — one forward pass each, MAE-style.
"""

from __future__ import annotations

import math

import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR

from polygon_ssl.models.encoder import PolygonEncoder
from polygon_ssl.models.heads import (
    ProjectionHead,
    ReconstructionHead,
    info_nce,
    masked_reconstruction_loss,
)


class PolygonPretrainModule(pl.LightningModule):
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
        mask_ratio: float = 0.4,
        lambda_con: float = 1.0,
        temperature: float = 0.2,
        proj_dim: int = 128,
        lr: float = 3e-4,
        weight_decay: float = 0.05,
        warmup_steps: int = 2000,
        max_steps: int = 200_000,
        gather_contrastive: bool = False,
        tokenizer_config: dict | None = None,
        pretrain_seed: int | None = None,
        config_id: str | None = None,
        lambda_rec: float = 1.0,
        position_bias: str = "cyclic",
    ):
        super().__init__()
        if not 0 <= mask_ratio <= 1:
            raise ValueError("mask_ratio must be between 0 and 1")
        if any(not math.isfinite(w) or w < 0 for w in (lambda_rec, lambda_con)):
            raise ValueError("Loss weights must be finite and nonnegative")
        if lambda_con == 0 and (lambda_rec == 0 or mask_ratio == 0):
            raise ValueError("At least one active training objective is required")
        self.save_hyperparameters()
        self.encoder = PolygonEncoder(
            d_in=d_in,
            g_in=g_in,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
            n_points=n_points,
            dropout=dropout,
            position_bias=position_bias,
        )
        self.recon_head = ReconstructionHead(d_model)
        self.proj_head = ProjectionHead(d_model, proj_dim)

    def _random_mask(self, batch: int, device: torch.device) -> torch.Tensor:
        n = self.hparams.n_points
        k = 0 if self.hparams.mask_ratio == 0 else max(1, round(self.hparams.mask_ratio * n))
        scores = torch.rand(batch, n, device=device)
        idx = scores.argsort(dim=1)[:, :k]
        mask = torch.zeros(batch, n, dtype=torch.bool, device=device)
        return mask.scatter_(1, idx, True)

    def _step(self, batch: dict[str, torch.Tensor], stage: str) -> torch.Tensor:
        tokens_a, g_a = batch["tokens_a"], batch["global_a"]
        tokens_b, g_b = batch["tokens_b"], batch["global_b"]
        b = tokens_a.shape[0]

        mask = self._random_mask(b, tokens_a.device)
        h_a = self.encoder(tokens_a, g_a, mask=mask)
        boundary_h = h_a[:, self.encoder.N_SPECIAL :, :]
        pred = self.recon_head(boundary_h[mask])
        losses = masked_reconstruction_loss(pred, tokens_a[..., :3][mask])

        h_b = self.encoder(tokens_b, g_b)
        z_a = self.proj_head(h_a[:, 0])
        z_b = self.proj_head(h_b[:, 0])
        if (
            self.hparams.gather_contrastive
            and stage == "train"
            and self.trainer.world_size > 1
        ):
            z_a_all = self.all_gather(z_a, sync_grads=True).flatten(0, 1)
            z_b_all = self.all_gather(z_b, sync_grads=True).flatten(0, 1)
            rank_offset = self.global_rank * b
            targets = torch.arange(rank_offset, rank_offset + b, device=z_a.device)
            z_a = F.normalize(z_a, dim=1)
            z_b = F.normalize(z_b, dim=1)
            z_a_all = F.normalize(z_a_all, dim=1)
            z_b_all = F.normalize(z_b_all, dim=1)
            logits_ab = z_a @ z_b_all.t() / self.hparams.temperature
            logits_ba = z_b @ z_a_all.t() / self.hparams.temperature
            loss_con = 0.5 * (
                F.cross_entropy(logits_ab, targets)
                + F.cross_entropy(logits_ba, targets)
            )
        else:
            loss_con = info_nce(z_a, z_b, self.hparams.temperature)

        # Keep both forward branches in the graph even for a zero weight. This
        # preserves DDP participation and the existing random-number stream;
        # a disabled head gets zero task gradient, not useful reconstruction.
        loss = self.hparams.lambda_rec * losses["loss_recon"] + self.hparams.lambda_con * loss_con
        sync_dist = self.trainer.world_size > 1
        self.log_dict(
            {
                f"{stage}/loss": loss,
                f"{stage}/loss_recon": losses["loss_recon"],
                f"{stage}/loss_l": losses["loss_l"],
                f"{stage}/loss_theta": losses["loss_theta"],
                f"{stage}/loss_con": loss_con,
            },
            prog_bar=(stage == "train"),
            sync_dist=sync_dist,
            batch_size=b,
        )
        return loss

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx):
        self._step(batch, "val")

    def configure_optimizers(self):
        decay, no_decay = [], []
        for param in self.parameters():
            if not param.requires_grad:
                continue
            (decay if param.ndim >= 2 else no_decay).append(param)
        optimizer = torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": self.hparams.weight_decay},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=self.hparams.lr,
            betas=(0.9, 0.95),
        )
        warmup, total = self.hparams.warmup_steps, self.hparams.max_steps

        def schedule(step: int) -> float:
            if step < warmup:
                return step / max(1, warmup)
            t = min((step - warmup) / max(1, total - warmup), 1.0)
            return 0.5 * (1.0 + math.cos(math.pi * t))

        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": LambdaLR(optimizer, schedule), "interval": "step"},
        }

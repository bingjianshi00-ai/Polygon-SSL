"""Downstream classification: linear probe (frozen encoder) or full finetune."""

from __future__ import annotations

import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

from polygon_ssl.models.encoder import PolygonEncoder

_ENCODER_KEYS = ("d_in", "g_in", "d_model", "n_heads", "n_layers", "d_ff", "n_points", "dropout", "position_bias")


def load_pretrained_encoder(ckpt_path: str) -> tuple[PolygonEncoder, dict]:
    """Rebuild the encoder from a PolygonPretrainModule checkpoint."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hp = dict(ckpt.get("hyper_parameters", {}))
    encoder = PolygonEncoder(**{k: hp[k] for k in _ENCODER_KEYS if k in hp})
    state = {
        k[len("encoder.") :]: v
        for k, v in ckpt["state_dict"].items()
        if k.startswith("encoder.")
    }
    encoder.load_state_dict(state)
    return encoder, hp


class PolygonClassifierModule(pl.LightningModule):
    def __init__(
        self,
        n_classes: int,
        encoder_ckpt: str | None = None,
        freeze_encoder: bool = True,
        lr: float = 1e-3,
        encoder_lr: float = 1e-4,
        weight_decay: float = 0.0,
        # encoder architecture (used when training from scratch, i.e. no ckpt)
        d_in: int = 4,
        g_in: int = 6,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 6,
        d_ff: int = 1024,
        n_points: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.save_hyperparameters()
        if encoder_ckpt:
            self.encoder, _ = load_pretrained_encoder(encoder_ckpt)
        else:
            if freeze_encoder:
                raise ValueError("freeze_encoder=True requires encoder_ckpt (nothing to probe)")
            self.encoder = PolygonEncoder(
                d_in=d_in, g_in=g_in, d_model=d_model, n_heads=n_heads,
                n_layers=n_layers, d_ff=d_ff, n_points=n_points, dropout=dropout,
            )
        if freeze_encoder:
            self.encoder.requires_grad_(False)
        self.head = nn.Linear(self.encoder.d_model, n_classes)

    def forward(self, tokens: torch.Tensor, gfeat: torch.Tensor) -> torch.Tensor:
        if self.hparams.freeze_encoder:
            self.encoder.eval()
            with torch.no_grad():
                z = self.encoder(tokens, gfeat)[:, 0]
        else:
            z = self.encoder(tokens, gfeat)[:, 0]
        return self.head(z)

    def _step(self, batch, stage: str) -> torch.Tensor:
        logits = self(batch["tokens"], batch["global"])
        loss = F.cross_entropy(logits, batch["label"])
        acc = (logits.argmax(dim=1) == batch["label"]).float().mean()
        self.log_dict(
            {f"{stage}/loss": loss, f"{stage}/acc": acc},
            prog_bar=True,
            batch_size=batch["label"].shape[0],
        )
        return loss

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx):
        self._step(batch, "val")

    def test_step(self, batch, batch_idx):
        self._step(batch, "test")

    def configure_optimizers(self):
        if self.hparams.freeze_encoder:
            return torch.optim.AdamW(
                self.head.parameters(),
                lr=self.hparams.lr,
                weight_decay=self.hparams.weight_decay,
            )
        return torch.optim.AdamW(
            [
                {"params": self.encoder.parameters(), "lr": self.hparams.encoder_lr},
                {"params": self.head.parameters(), "lr": self.hparams.lr},
            ],
            weight_decay=self.hparams.weight_decay,
        )

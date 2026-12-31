"""Single-device, paired training for the fourth batch of Polygon-SSL experiments."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytorch_lightning as pl
import shapely
import torch
from torch import nn
from torch.utils.data import Dataset

from polygon_ssl.data.pretrain_dataset import PolygonViewAugment
from polygon_ssl.models.cyclic_transformer import CyclicRelativeBias
from polygon_ssl.tokenizer.resample import prepare_ring, signed_area
from scripts._local_geometry import TOKENIZER, sampled_ring
from scripts._sensitivity_training import SweepCheckpoint, SweepDataModule, SweepPretrainModule
from scripts._sensitivity_utils import file_sha256, read_json

POSITIONS = ("sinusoidal", "linear", "cyclic")


class SinusoidalTransformer(nn.Module):
    """Add fixed absolute positions after masking. Keep the three special-token biases."""

    def __init__(self, backbone, n, special, width, heads):
        super().__init__()
        self.blocks, self.norm = backbone.blocks, backbone.norm
        frequencies = 10000. ** (-torch.arange(0, width, 2, dtype=torch.float32) / width)
        phase = torch.arange(n)[:, None] * frequencies
        code = torch.zeros(1, n + special, width)
        code[0, special:, 0::2] = phase.sin()
        code[0, special:, 1::2] = phase[:, :width // 2].cos()
        self.register_buffer("code", code, persistent=False)
        # Boundary pairs always get zero bias. The other buckets match CyclicRelativeBias.
        bucket = torch.zeros(n + special, n + special, dtype=torch.long)
        bucket[:special, special:] = 1
        bucket[special:, :special] = 2
        bucket[:special, :special] = 3
        self.register_buffer("bucket", bucket, persistent=False)
        self.special_bias = nn.Parameter(torch.zeros(3, heads))

    def forward(self, x):
        x = x + self.code.to(dtype=x.dtype)
        table = nn.functional.pad(self.special_bias, (0, 0, 1, 0))
        bias = table[self.bucket].permute(2, 0, 1).unsqueeze(0)
        for block in self.blocks:
            x = block(x, bias)
        return self.norm(x)


class PositionModule(SweepPretrainModule):
    """Initialize all common parameters from exactly the same random stream."""

    def __init__(self, cfg):
        position = cfg["model"]["position_bias"]
        if position not in POSITIONS:
            raise ValueError(f"Unknown position encoding {position}")
        common = deepcopy(cfg)
        common["model"]["position_bias"] = "cyclic"
        super().__init__(common)
        self.cfg = cfg
        self.hparams["position_bias"] = position
        enc = self.encoder
        if position == "linear":
            # nn.Embedding draws random weights before zeroing them.
            with torch.random.fork_rng(devices=[]):
                enc.transformer.bias = CyclicRelativeBias(
                    enc.n_points, enc.N_SPECIAL, self.hparams.n_heads, "linear")
        elif position == "sinusoidal":
            enc.transformer = SinusoidalTransformer(
                enc.transformer, enc.n_points, enc.N_SPECIAL, enc.d_model, self.hparams.n_heads)


def local_ring(wkb):
    geom = shapely.from_wkb(wkb)
    if geom.geom_type == "MultiPolygon":
        geom = max(geom.geoms, key=lambda part: part.area)
    xy = np.asarray(geom.exterior.coords, dtype=np.float64)[:, :2]
    local = xy - xy[0]
    return prepare_ring(local), signed_area(local) < 0


def aligned_view(ring, anchor, augment, seed, random_shift, audit=None):
    """Align the nearest sample to the original first retained corner, then optionally roll."""
    rng = np.random.default_rng(seed)
    current = augment(ring, rng)
    points, tokens = sampled_ring(current)
    distances = np.linalg.norm(points - anchor, axis=1)
    start = int(distances.argmin())
    shift = int(rng.integers(len(tokens))) if random_shift else 0
    if audit is not None:
        # Replay only the simplification with the identical initial RNG state.
        simplified = PolygonViewAugment(p_jitter=0.)(ring, np.random.default_rng(seed))
        perimeter = np.linalg.norm(np.roll(ring, -1, axis=0) - ring, axis=1).sum()
        audit.update(simplify_start_changed=bool(np.any(simplified[0] != ring[0])),
                     orientation_changed=bool(signed_area(current) < 0),
                     resample_start_changed=bool(np.linalg.norm(points[0] - current[0]) > 1e-7),
                     alignment_index=start, shift=shift,
                     before_over_perimeter=distances[0] / perimeter,
                     after_over_perimeter=distances[start] / perimeter)
    return np.roll(tokens, shift - start, axis=0)


class PositionDataset(Dataset):
    def __init__(self, base, random_shift):
        if base.tokenizer.config != TOKENIZER.config:
            raise ValueError("Position experiment requires the 64-point boundary-only tokenizer")
        self.base = base
        self.random_shift = random_shift

    def __len__(self):
        return len(self.base.wkb)

    def __getitem__(self, key):
        idx, epoch = key if isinstance(key, tuple) else (int(key), 0)
        ring, _ = local_ring(self.base.wkb[idx])
        anchor = TOKENIZER.sample_boundary(ring)[0]
        out = {}
        for view, name in enumerate(("a", "b")):
            tokens = aligned_view(ring, anchor, self.base.augment,
                                  [self.base.view_seed, idx, epoch, view], self.random_shift)
            out[f"tokens_{name}"] = torch.from_numpy(tokens)
            out[f"global_{name}"] = torch.zeros(6)
        return out


class PositionDataModule(SweepDataModule):
    def setup(self, stage=None):
        if hasattr(self, "train_data"):
            return
        super().setup(stage)
        self.train_data = PositionDataset(self.train_data, self.cfg["experiment"]["random_shift"])
        # Hold the validation task fixed across both augmentation conditions.
        self.val_data = PositionDataset(self.val_data, False)
        if self.cfg["experiment"]["smoke"]:
            self.val_ids = self.val_ids[:self.cfg["data"]["batch_size"]]


class PositionCheckpoint(SweepCheckpoint):
    """Atomically replace the last intermediate checkpoint, keep the final one separately."""

    def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
        step = trainer.global_step
        if not torch.isfinite(outputs["loss"]):
            raise FloatingPointError(f"Nonfinite loss at step {step}")
        if step == self.start_step + 1 or step % 250 == 0 or step == self.stop_step:
            print(f"step {step}/{self.stop_step} loss={float(outputs['loss']):.5f}", flush=True)
        if step % self.cfg["save_interval"] and step != self.stop_step:
            return
        path = Path(self.cfg["run_dir"]) / ("final.ckpt" if step == self.stop_step else "last.ckpt")
        tmp = path.with_suffix(".tmp")
        trainer.save_checkpoint(tmp)
        tmp.replace(path)


def checkpoint(cfg, path):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    hp = saved["hyper_parameters"]
    if (saved["sensitivity_config"] != cfg or saved["sensitivity_world_size"] != 1
            or hp["position_bias"] != cfg["model"]["position_bias"]
            or hp["pretrain_seed"] != cfg["seed"]
            or saved["sensitivity_protocol_hash"] != cfg["experiment"]["protocol_sha256"]):
        raise ValueError(f"Checkpoint differs from the requested position experiment: {path}")
    return saved


def fit(cfg):
    out = Path(cfg["run_dir"])
    stop = cfg["model"]["max_steps"]
    resume = out / "last.ckpt"
    start = checkpoint(cfg, resume)["global_step"] if resume.exists() else 0
    if not 0 <= start < stop:
        raise ValueError(f"Invalid resume step {start}")
    pl.seed_everything(cfg["seed"], workers=True)
    torch.set_float32_matmul_precision("high")
    module = PositionModule(cfg)
    trainer = pl.Trainer(
        accelerator=cfg["accelerator"], devices=1, max_steps=stop, precision=cfg["precision"],
        gradient_clip_val=cfg["gradient_clip_val"], val_check_interval=cfg["val_check_interval"],
        check_val_every_n_epoch=None, log_every_n_steps=cfg["log_every_n_steps"],
        enable_checkpointing=False, enable_model_summary=False, enable_progress_bar=False,
        num_sanity_val_steps=0, use_distributed_sampler=False,
        logger=pl.loggers.CSVLogger(str(out), name="logs"),
        callbacks=[PositionCheckpoint(cfg, stop)])
    trainer.fit(module, datamodule=PositionDataModule(cfg, start, stop),
                ckpt_path=str(resume) if start else None)


def run_job(path):
    from scripts._position_eval import evaluate

    cfg = read_json(path)
    out = Path(cfg["run_dir"])
    device = "cuda" if cfg["accelerator"] == "gpu" else "cpu"
    if device == "cuda" and (torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("Each job requires one visible BF16-capable GPU")
    torch.set_num_threads(2)
    final = out / "final.ckpt"
    if not final.exists():
        fit(cfg)
    saved = checkpoint(cfg, final)
    if saved["global_step"] != cfg["model"]["max_steps"]:
        raise ValueError(f"Expected final training step in {final}")
    torch.set_float32_matmul_precision("highest")
    model = PositionModule(cfg)
    model.load_state_dict(saved["state_dict"], strict=True)
    inputs = out.parent.parent / "yan.npz"
    if file_sha256(inputs) != cfg["experiment"]["yan_sha256"]:
        raise ValueError("Yan inputs changed")
    evaluate(model.requires_grad_(False).eval().to(device), inputs, cfg, device)


if __name__ == "__main__":
    run_job(Path(sys.argv[1]))

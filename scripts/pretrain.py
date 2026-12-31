#!/usr/bin/env python
"""Self-supervised pretraining entry point.

Usage:
  python scripts/pretrain.py --config configs/pretrain.yaml
  python scripts/pretrain.py --config configs/pretrain.yaml --resume runs/pretrain/last.ckpt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytorch_lightning as pl
import torch
import yaml
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint

from polygon_ssl.data.datamodule import PretrainDataModule
from polygon_ssl.lightning_modules.pretrain import PolygonPretrainModule


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", default=None, help="checkpoint to resume from")
    ap.add_argument("--stop-after-steps", type=int, default=None,
                    help="optimizer-step stop; model.max_steps remains the LR schedule horizon")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    pl.seed_everything(cfg.get("seed", 42), workers=True)
    torch.set_float32_matmul_precision("high")

    stop = args.stop_after_steps if args.stop_after_steps is not None else cfg.get("stop_after_steps", cfg["model"]["max_steps"])
    if not 0 < stop <= cfg["model"]["max_steps"]:
        ap.error("stop-after-steps must be positive and <= model.max_steps")
    sweep = "experiment" in cfg
    if sweep:
        from scripts._sensitivity_training import SweepDataModule, SweepPretrainModule, SweepCheckpoint
        start = 0
        if args.resume:
            saved = torch.load(args.resume, map_location="cpu", weights_only=False)
            start = saved["global_step"]
            if saved.get("sensitivity_config") != cfg:
                raise ValueError("Resume configuration differs from checkpoint")
        if start >= stop:
            ap.error("checkpoint already reached the requested stop")
        datamodule = SweepDataModule(cfg, start, stop)
        module = SweepPretrainModule(cfg)
    else:
        datamodule = PretrainDataModule(**cfg["data"])
        module = PolygonPretrainModule(**cfg["model"])
        from dataclasses import asdict
        module.hparams["tokenizer_config"] = asdict(datamodule.tokenizer_config)

    run_dir = Path(cfg.get("run_dir", "runs/pretrain"))
    callbacks = [
        ModelCheckpoint(
            dirpath=run_dir,
            filename="step{step:07d}-val{val/loss:.4f}",
            auto_insert_metric_name=False,
            monitor="val/loss",
            mode="min",
            save_top_k=3,
            save_last=True,
        ),
        LearningRateMonitor(logging_interval="step"),
    ]
    if sweep:
        callbacks = [SweepCheckpoint(cfg, stop), LearningRateMonitor(logging_interval="step")]
    trainer = pl.Trainer(
        accelerator=cfg.get("accelerator", "auto"),
        devices=cfg.get("devices", 1),
        num_nodes=cfg.get("num_nodes", 1),
        strategy=cfg.get("strategy", "auto"),
        precision=cfg.get("precision", "bf16-mixed"),
        max_steps=stop,
        val_check_interval=cfg.get("val_check_interval", 2000),
        check_val_every_n_epoch=None,
        gradient_clip_val=cfg.get("gradient_clip_val", 1.0),
        accumulate_grad_batches=cfg.get("accumulate_grad_batches", 1),
        log_every_n_steps=cfg.get("log_every_n_steps", 50),
        default_root_dir=str(run_dir),
        callbacks=callbacks,
        enable_checkpointing=not sweep,
        use_distributed_sampler=not sweep,
        num_sanity_val_steps=0 if sweep else 2,
    )
    trainer.fit(module, datamodule=datamodule, ckpt_path=args.resume)


if __name__ == "__main__":
    main()

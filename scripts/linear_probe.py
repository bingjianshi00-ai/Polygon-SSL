#!/usr/bin/env python
"""Task 1 — building shape classification: linear probe / finetune / scratch.

Label-efficiency curve: run with --per-class 5 10 50 (and without, for the
full-label point); each value trains its own head on the same fixed split.

Usage:
  # frozen encoder + linear head (default)
  python scripts/linear_probe.py --ckpt runs/pretrain/last.ckpt \
      --data data/downstream/building_shapes/data/test_5010.shp --per-class 10

  # from-scratch baseline (no pretraining)
  python scripts/linear_probe.py --scratch \
      --data data/downstream/building_shapes/data/test_5010.shp
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import ModelCheckpoint

from polygon_ssl.data.datamodule import ShapeClsDataModule
from polygon_ssl.data.shape_cls import SHAPE_CLASSES
from polygon_ssl.lightning_modules.classify import PolygonClassifierModule
from scripts._sensitivity_utils import tokenizer_config, classification_metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="path to test_5010.shp")
    ap.add_argument("--ckpt", default=None, help="pretraining checkpoint")
    ap.add_argument("--scratch", action="store_true", help="train encoder from scratch")
    ap.add_argument("--finetune", action="store_true", help="unfreeze the encoder")
    ap.add_argument("--per-class", type=int, default=None, help="labels per class (default: all)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split-seed", type=int, default=None, help="fixed split independent of head/few-shot seed")
    ap.add_argument("--config", default=None, help="training YAML for legacy checkpoints")
    ap.add_argument("--allow-tokenizer-override", action="store_true")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--precision", default="bf16-mixed")
    ap.add_argument("--predictions-csv", default=None)
    ap.add_argument(
        "--global-mode",
        choices=["full", "no_area", "none"],
        default=None,
        help="global descriptor ablation: full, zero log(area), or zero all global features",
    )
    ap.add_argument("--run-dir", default="runs/shape_cls")
    ap.add_argument("--results-csv", default=None, help="append final metrics to this CSV")
    args = ap.parse_args()

    if args.scratch and args.ckpt:
        ap.error("--scratch and --ckpt are mutually exclusive")
    if not args.scratch and not args.ckpt:
        ap.error("either --ckpt or --scratch is required")

    pl.seed_everything(args.seed, workers=True)
    torch.set_float32_matmul_precision("high")
    hp = torch.load(args.ckpt, map_location="cpu", weights_only=False)["hyper_parameters"] if args.ckpt else {}
    tok_cfg = tokenizer_config(hp, args.config, args.global_mode, args.allow_tokenizer_override)
    args.global_mode = tok_cfg.global_mode
    split_seed = args.seed if args.split_seed is None else args.split_seed

    datamodule = ShapeClsDataModule(
        shp_path=args.data,
        tokenizer=asdict(tok_cfg),
        batch_size=args.batch_size,
        per_class=args.per_class,
        seed=args.seed,
        split_cache=str(Path(args.run_dir) / f"split_seed{split_seed}.json"),
        split_seed=split_seed,
        num_workers=args.num_workers,
    )
    module = PolygonClassifierModule(
        n_classes=len(SHAPE_CLASSES),
        encoder_ckpt=args.ckpt,
        freeze_encoder=not (args.scratch or args.finetune),
        lr=args.lr,
        n_points=tok_cfg.n_points,
        d_in=tok_cfg.d_in,
    )

    tag = f"seed{args.seed}_gm{args.global_mode}_pc{args.per_class or 'all'}_" + (
        "scratch" if args.scratch else ("finetune" if args.finetune else "probe")
    )
    checkpoint = ModelCheckpoint(
        dirpath=Path(args.run_dir) / tag, monitor="val/acc", mode="max", save_top_k=1
    )
    trainer = pl.Trainer(
        accelerator="auto",
        devices=1,
        max_epochs=args.epochs,
        precision=args.precision,
        default_root_dir=str(Path(args.run_dir) / tag),
        callbacks=[checkpoint],
        log_every_n_steps=10,
    )
    trainer.fit(module, datamodule=datamodule)
    results = trainer.test(module, datamodule=datamodule, ckpt_path="best")
    test_acc = float(results[0]["test/acc"])
    test_loss = float(results[0]["test/loss"])
    # trainer.test(..., ckpt_path="best") has loaded the validation-selected weights.
    module.eval()
    truth, predictions = [], []
    with torch.no_grad():
        for batch in datamodule.test_dataloader():
            logits = module(batch["tokens"].to(module.device), batch["global"].to(module.device))
            truth.extend(batch["label"].tolist())
            predictions.extend(logits.argmax(1).cpu().tolist())
    scores = classification_metrics(truth, predictions, list(range(len(SHAPE_CLASSES))))
    if args.predictions_csv:
        path = Path(args.predictions_csv)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["object_index", "true", "predicted"])
            writer.writerows(zip(datamodule.test_set.indices, truth, predictions))
    print(f"[{tag}] test acc = {test_acc:.4f}")

    if args.results_csv:
        path = Path(args.results_csv)
        path.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "tag": tag,
            "mode": "scratch" if args.scratch else ("finetune" if args.finetune else "probe"),
            "per_class": args.per_class if args.per_class is not None else "all",
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "seed": args.seed,
            "global_mode": args.global_mode,
            "ckpt": args.ckpt or "",
            "data": args.data,
            "best_model_path": checkpoint.best_model_path,
            "test_acc": test_acc,
            "test_loss": test_loss,
            "test_macro_f1": scores["macro_f1"],
            "test_balanced_accuracy": scores["balanced_accuracy"],
            "split_seed": split_seed,
            "n_points": tok_cfg.n_points,
            "corner_deg": tok_cfg.corner_deg,
        }
        write_header = not path.exists()
        if not write_header:
            with path.open(newline="", encoding="utf-8") as f:
                if next(csv.reader(f)) != list(row):
                    raise ValueError("Existing results CSV has a different schema; choose a new output file")
        with path.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if write_header:
                writer.writeheader()
            writer.writerow(row)
        print(f"[{tag}] appended results to {path}")


if __name__ == "__main__":
    main()

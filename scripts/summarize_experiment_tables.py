#!/usr/bin/env python
"""Aggregate shape-classification and retrieval CSVs into publication tables."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def fmt_mean_std(mean: float, std: float) -> str:
    if pd.isna(std):
        return f"{mean:.4f}"
    return f"{mean:.4f} +/- {std:.4f}"


def summarize_shape_cls(paths: list[Path], out_dir: Path) -> None:
    frames = [pd.read_csv(p) for p in paths if p.exists()]
    if not frames:
        print("[shape_cls] no input files")
        return
    df = pd.concat(frames, ignore_index=True)
    df["per_class"] = df["per_class"].astype(str)
    group_cols = ["global_mode", "mode", "per_class"]
    for col in group_cols:
        if col not in df.columns:
            df[col] = "full" if col == "global_mode" else ""
    summary = (
        df.groupby(group_cols, dropna=False)
        .agg(
            n_runs=("test_acc", "size"),
            seeds=("seed", lambda x: ",".join(map(str, sorted(set(x))))),
            test_acc_mean=("test_acc", "mean"),
            test_acc_std=("test_acc", "std"),
            test_loss_mean=("test_loss", "mean"),
            test_loss_std=("test_loss", "std"),
        )
        .reset_index()
    )
    summary["test_acc_mean_std"] = [
        fmt_mean_std(m, s) for m, s in zip(summary.test_acc_mean, summary.test_acc_std)
    ]
    out_csv = out_dir / "shape_cls_multiseed_summary.csv"
    out_md = out_dir / "shape_cls_multiseed_summary.md"
    summary.to_csv(out_csv, index=False)
    out_md.write_text(summary.to_markdown(index=False) + "\n", encoding="utf-8")
    print(f"[shape_cls] wrote {out_csv}")
    print(f"[shape_cls] wrote {out_md}")


def summarize_retrieval(paths: list[Path], out_dir: Path) -> None:
    frames = [pd.read_csv(p) for p in paths if p.exists()]
    if not frames:
        print("[retrieval] no input files")
        return
    df = pd.concat(frames, ignore_index=True)
    if "global_mode" not in df.columns:
        df["global_mode"] = "full"
    if "seed" not in df.columns:
        df["seed"] = 42
    metrics = ["cos_mean", "cos_std", "cos_min", "recall_at_1", "recall_at_5", "map"]
    summary = (
        df.groupby(["global_mode", "transform"], dropna=False)
        .agg(
            n_runs=("transform", "size"),
            seeds=("seed", lambda x: ",".join(map(str, sorted(set(x))))),
            **{f"{m}_mean": (m, "mean") for m in metrics},
            **{f"{m}_std": (m, "std") for m in metrics},
        )
        .reset_index()
    )
    out_csv = out_dir / "retrieval_invariance_summary.csv"
    out_md = out_dir / "retrieval_invariance_summary.md"
    summary.to_csv(out_csv, index=False)
    out_md.write_text(summary.to_markdown(index=False) + "\n", encoding="utf-8")
    print(f"[retrieval] wrote {out_csv}")
    print(f"[retrieval] wrote {out_md}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape-cls", nargs="*", default=[])
    ap.add_argument("--retrieval", nargs="*", default=[])
    ap.add_argument("--out-dir", default="runs/ijgis_next/summary")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summarize_shape_cls([Path(p) for p in args.shape_cls], out_dir)
    summarize_retrieval([Path(p) for p in args.retrieval], out_dir)


if __name__ == "__main__":
    main()

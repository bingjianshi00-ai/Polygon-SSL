#!/usr/bin/env python
"""Summarize the retrieval and shape-classification evaluation suite."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="runs/eval_shape_suite")
    args = ap.parse_args()

    out_dir = Path(args.dir)
    retrieval = out_dir / "retrieval_metrics.csv"
    cls = out_dir / "shape_cls_results.csv"

    if retrieval.exists():
        df = pd.read_csv(retrieval)
        cols = ["transform", "cos_mean", "cos_std", "cos_min", "recall_at_1", "recall_at_5", "map"]
        print("\n[retrieval / invariance]")
        print(df[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    else:
        print(f"\n[retrieval / invariance] missing: {retrieval}")

    if cls.exists():
        df = pd.read_csv(cls)
        df["per_class"] = df["per_class"].astype(str)
        order = ["5", "10", "50", "all"]
        df["per_class"] = pd.Categorical(df["per_class"], categories=order, ordered=True)
        pivot = (
            df.pivot_table(
                index="per_class",
                columns="mode",
                values="test_acc",
                aggfunc="max",
                observed=False,
            )
            .reindex(order)
            .reset_index()
        )
        print("\n[shape classification test accuracy]")
        print(pivot.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

        if {"probe", "scratch"}.issubset(pivot.columns):
            pivot["probe_minus_scratch"] = pivot["probe"] - pivot["scratch"]
            print("\n[pretraining gain: probe - scratch]")
            print(
                pivot[["per_class", "probe_minus_scratch"]].to_string(
                    index=False, float_format=lambda x: f"{x:+.4f}"
                )
            )
    else:
        print(f"\n[shape classification] missing: {cls}")


if __name__ == "__main__":
    main()

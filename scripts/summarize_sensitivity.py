#!/usr/bin/env python
"""Aggregate downstream repeats WITHIN pretraining seeds, then compare seeds."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from scripts._sensitivity_utils import core_grid, read_json


def summarize(eval_root, out):
    metrics, coverage, other_metrics = [], [], []
    for path in sorted(Path(eval_root).rglob("metadata.json")):
        meta = read_json(path)
        root = path.parent
        row = {"config_id": meta["config_id"], "pretrain_seed": meta["pretrain_seed"], "step": meta["step"],
               "n_points": meta["tokenizer"]["n_points"], "mask_ratio": meta["mask_ratio"]}
        coverage.append({**row, **{t: (root / f"{t}_SUCCESS.json").exists()
                                  for t in ("shape", "reconstruction", "transfer", "cost")}})
        sources = [("shape", "shape_retrieval_metrics.csv", ["complexity", "transform"], ["map", "recall_at_1"]),
                   ("transfer", "transfer_metrics.csv", ["transform"], ["recall_at_1", "recall_at_5", "cos_mean"]),
                   ("reconstruction", "reconstruction_metrics.csv", [], ["corner_mae_deg", "l_nrmse", "hausdorff_original_1024_sqrt_area"]),
                   ("cost", "inference_cost.csv", ["scope"], ["ms_per_polygon", "polygons_per_sec", "peak_gpu_bytes"])]
        for task, filename, dimensions, names in sources:
            if not (root / f"{task}_SUCCESS.json").exists():
                continue
            for result in pd.read_csv(root / filename).to_dict("records"):
                if task == "shape" and result["complexity"] != "all":
                    continue
                setting = "/".join(str(result[k]) for k in dimensions) or "all"
                for metric in names:
                    other_metrics.append({**row, "task": task, "setting": setting,
                                          "metric": metric, "value": result[metric]})
        if not (root / "shape_SUCCESS.json").exists():
            continue
        probe = pd.read_csv(root / "probe_metrics.csv")
        if meta["probe_epochs"] != 100:
            raise ValueError(f"Non-standard probe budget in {path}; keep smoke outputs separate")
        for budget, part in probe.groupby("per_class"):
            if len(part) != 5 or set(part.downstream_seed) != set(range(101, 106)):
                raise ValueError(f"Incomplete/duplicate downstream repeats in {root}")
            metrics.append({**row, "per_class": str(budget), "macro_f1": part.macro_f1.mean(),
                            "accuracy": part.accuracy.mean(), "within_pretrain_sd": part.macro_f1.std(ddof=1)})
    Path(out).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(coverage).to_csv(Path(out) / "coverage.csv", index=False)
    if other_metrics:
        other = pd.DataFrame(other_metrics)
        other.to_csv(Path(out) / "other_metrics_per_seed.csv", index=False)
        keys = ["step", "config_id", "task", "setting", "metric"]
        if other.duplicated(keys + ["pretrain_seed"]).any():
            raise ValueError("Duplicate task evaluations for a pretraining seed")
        other.groupby(keys).value.agg(["count", "mean", "std"]).to_csv(Path(out) / "other_metrics_summary.csv")
    if not metrics:
        raise ValueError("No completed shape evaluations found")
    frame = pd.DataFrame(metrics)
    keys = ["step", "config_id", "per_class"]
    if frame.duplicated(keys + ["pretrain_seed"]).any():
        raise ValueError("Duplicate evaluations of a pretraining seed; choose one evaluation tree")
    frame.to_csv(Path(out) / "per_pretrain_seed.csv", index=False)
    summary = frame.groupby(keys).agg(n_pretrain=("pretrain_seed", "size"),
                                      mean_f1=("macro_f1", "mean"), sd_pretrain=("macro_f1", "std"),
                                      mean_accuracy=("accuracy", "mean"),
                                      mean_within_sd=("within_pretrain_sd", "mean")).reset_index()
    summary["complete_3_seeds"] = summary.n_pretrain == 3
    summary.to_csv(Path(out) / "probe_summary.csv", index=False)
    reference = frame[frame.config_id == "n064_r40"][["step", "per_class", "pretrain_seed", "macro_f1"]]
    paired = frame.merge(reference, on=["step", "per_class", "pretrain_seed"], suffixes=("", "_default"))
    paired["delta_f1"] = paired.macro_f1-paired.macro_f1_default
    paired.to_csv(Path(out) / "paired_differences.csv", index=False)
    return frame, summary


def plot(frame, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for step in sorted(frame.step.unique()):
        part = frame[(frame.step == step) & (frame.per_class == "10")]
        if part.empty:
            continue
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
        for ax, variable, subset in [(axes[0], "n_points", part[part.mask_ratio == .4]),
                                      (axes[1], "mask_ratio", part[part.n_points == 64])]:
            s = subset.groupby(variable).macro_f1.agg(["mean", "std"])
            ax.errorbar(s.index, s["mean"], yerr=s["std"], fmt="o-", capsize=3)
            ax.set_xlabel(variable)
            ax.set_ylabel("10-shot macro-F1 (pretraining seed mean +/- SD)")
            ax.grid(alpha=.2)
        grid = part.groupby(["n_points", "mask_ratio"]).macro_f1.mean().unstack()
        grid = grid.reindex(index=[32, 64, 128], columns=[.25, .4, .75])
        im = axes[2].imshow(grid, vmin=0, vmax=1, cmap="viridis")
        axes[2].set_xticks(range(3), grid.columns)
        axes[2].set_yticks(range(3), grid.index)
        axes[2].set_xlabel("mask ratio")
        axes[2].set_ylabel("n_points")
        for i in range(3):
            for j in range(3):
                v = grid.iloc[i, j]
                axes[2].text(j, i, f"{v:.3f}" if np.isfinite(v) else "missing", ha="center", color="white")
        fig.colorbar(im, ax=axes[2])
        fig.suptitle(f"Core sweep, optimizer step {step}; missing configurations are not imputed")
        fig.tight_layout()
        fig.savefig(Path(out) / f"core_step{step}.png", dpi=200)
        fig.savefig(Path(out) / f"core_step{step}.pdf")
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eval-root", default="runs/ijgis_sensitivity/eval")
    ap.add_argument("--out-dir", default="runs/ijgis_sensitivity/summary")
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()
    frame, summary = summarize(args.eval_root, args.out_dir)
    print(summary.to_string(index=False))
    if args.plot:
        plot(frame, args.out_dir)


if __name__ == "__main__":
    main()

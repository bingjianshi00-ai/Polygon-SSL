#!/usr/bin/env python
"""Produce component-ablation tables and paired seed differences, not N/r curves."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import yaml

from scripts._ablation_utils import (SEEDS, TASKS, VARIANTS, eval_folder, load_plan, verify_evaluation)
from scripts.run_ablation import check_checkpoint

COMPARISONS = (
    ("reconstruction_supervision", "full", "contrast_masked"),
    ("masking_in_contrastive", "contrast_masked", "contrast_clean"),
    ("contrastive_supervision", "full", "recon_only"),
    ("cyclic_vs_linear", "full", "linear_bias"),
    ("corner_vs_uniform", "full", "uniform_sample"),
)


def metrics_for_run(folder, meta):
    """Average the five probe repeats before treating a pretrain seed as one unit."""
    probe = pd.read_csv(folder / "probe_metrics.csv", dtype={"per_class": str})
    values = {}
    if set(probe.per_class) != {"5", "10", "all"}:
        raise ValueError(f"Incomplete probe budgets: {folder}")
    for budget, part in probe.groupby("per_class"):
        if len(part) != 5 or set(part.downstream_seed) != set(range(101, 106)):
            raise ValueError(f"Incomplete/duplicate downstream seeds: {folder}")
        for metric in ("macro_f1", "accuracy"):
            if not np.isfinite(part[metric]).all():
                raise ValueError(f"Invalid probe metric: {folder}")
            values[f"probe_{budget}_{metric}"] = part[metric].mean()
    shape = pd.read_csv(folder / "shape_retrieval_metrics.csv")
    for row in shape[shape.complexity == "all"].to_dict("records"):
        values[f"yan_{row['transform']}_r1"] = row["recall_at_1"]
        if row["transform"] == "orig":
            values["class_map"] = row["map"]
    for row in pd.read_csv(folder / "transfer_metrics.csv").to_dict("records"):
        values[f"transfer_{row['transform']}_r1"] = row["recall_at_1"]
    token = pd.read_csv(folder / "token_roll_metrics.csv").iloc[0]
    values.update(token_roll_r1=token.recall_at_1, token_roll_cos=token.cos_mean)
    rec = pd.read_csv(folder / "reconstruction_metrics.csv").iloc[0]
    for metric in ("corner_mae_deg", "l_nrmse", "hausdorff_original_1024_sqrt_area",
                   "original_corner_mean_distance_sqrt_area"):
        values[metric] = rec[metric] if meta["reconstruction_trained"] else np.nan
    for row in pd.read_csv(folder / "inference_cost.csv").to_dict("records"):
        values[f"{row['scope']}_ms"] = row["ms_per_polygon"]
        values["encoder_parameters"] = row["parameters"]
    # No missing retrieval task can masquerade as a complete result.
    required = {f"{scope}_{kind}_r1" for scope in ("yan", "transfer")
                for kind in ("orig", "rotate", "scale", "reparam", "roll")}
    if not required <= values.keys() or any(not np.isfinite(values[k]) for k in required):
        raise ValueError(f"Incomplete/nonfinite retrieval results: {folder}")
    return values


def aggregate(frame):
    if frame.duplicated(["config_id", "pretrain_seed", "metric"]).any():
        raise ValueError("Duplicate pretraining seed results")
    summary = frame.groupby(["config_id", "metric"], sort=False).value.agg(
        n_pretrain="count", mean="mean", sd="std").reset_index()
    differences = []
    for name, left, right in COMPARISONS:
        a = frame[frame.config_id == left]
        b = frame[frame.config_id == right]
        joined = a.merge(b, on=["pretrain_seed", "metric"], suffixes=("_left", "_right"))
        for row in joined.to_dict("records"):
            differences.append({"comparison": name, "left": left, "right": right,
                                "pretrain_seed": row["pretrain_seed"], "metric": row["metric"],
                                "delta_left_minus_right": row["value_left"] - row["value_right"]})
    paired = pd.DataFrame(differences, columns=["comparison", "left", "right", "pretrain_seed",
                                              "metric", "delta_left_minus_right"])
    grouped = paired.groupby(["comparison", "left", "right", "metric"], sort=False)
    paired_summary = grouped.delta_left_minus_right.agg(n_pairs="count", mean_delta="mean", sd_delta="std").reset_index()
    return summary, paired, paired_summary


def plot(summary, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [("probe_10_macro_f1", "10-shot macro-F1 (%)"), ("class_map", "Class retrieval mAP (%)"),
              ("transfer_reparam_r1", "15-city reparameterization R@1 (%)"),
              ("token_roll_r1", "Token-shift identity R@1 (%)")]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    names = list(VARIANTS)
    for ax, (metric, label) in zip(axes.flat, panels):
        part = summary[summary.metric == metric].set_index("config_id").reindex(names)
        ax.errorbar(100 * part["mean"], np.arange(len(names)), xerr=100 * part["sd"], fmt="o", capsize=3)
        ax.set_yticks(np.arange(len(names)), names)
        ax.invert_yaxis()
        ax.set_xlabel(label)
        ax.grid(axis="x", alpha=.2)
    fig.suptitle("80k component ablations: pretraining-seed mean +/- sample SD")
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(out / f"ablation.{suffix}", dpi=220)
    plt.close(fig)


def summarize(manifest, out, allow_incomplete=False, make_plot=False):
    entries, settings = load_plan(manifest)
    values, coverage = [], []
    for row in entries:
        folder = eval_folder(row, settings)
        complete = all((folder / f"{t}_SUCCESS.json").exists() for t in TASKS)
        coverage.append({"config_id": row["config_id"], "pretrain_seed": row["pretrain_seed"],
                         "reused": row["reuse"], "complete": complete, "checkpoint": row["checkpoint"]})
        if not complete:
            if allow_incomplete:
                continue
            raise ValueError(f"Missing evaluation: {folder}; complete it or use --allow-incomplete for a draft")
        cfg = yaml.safe_load(Path(row["config"]).read_text(encoding="utf-8"))
        check_checkpoint(row, settings, cfg)
        meta = verify_evaluation(row, settings)
        for metric, value in metrics_for_run(folder, meta).items():
            values.append({"config_id": row["config_id"], "pretrain_seed": row["pretrain_seed"],
                           "metric": metric, "value": value})
    if not values:
        raise ValueError("No complete evaluations; no result table was produced")
    frame = pd.DataFrame(values)
    if not allow_incomplete:
        for name in VARIANTS:
            if set(frame[frame.config_id == name].pretrain_seed) != set(SEEDS):
                raise ValueError(f"Missing pretraining seeds: {name}")
    summary, paired, pair_summary = aggregate(frame)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(coverage).to_csv(out / "coverage.csv", index=False)
    frame.to_csv(out / "metrics_per_seed.csv", index=False)
    summary.to_csv(out / "metrics_summary.csv", index=False)
    paired.to_csv(out / "paired_differences.csv", index=False)
    pair_summary.to_csv(out / "paired_summary.csv", index=False)
    columns = ["probe_10_macro_f1", "probe_all_macro_f1", "class_map", "transfer_reparam_r1",
               "transfer_roll_r1", "token_roll_r1", "corner_mae_deg", "hausdorff_original_1024_sqrt_area"]
    table = []
    for name, variant in VARIANTS.items():
        result = {"config_id": name, **variant}
        for metric in columns:
            cell = summary[(summary.config_id == name) & (summary.metric == metric)]
            if cell.empty or cell.iloc[0].n_pretrain == 0:
                result[metric] = "N/A" if metric in columns[-2:] and variant["lambda_rec"] == 0 else "missing"
            else:
                c = cell.iloc[0]
                factor = 100 if metric in columns[:6] else 1
                result[metric] = f"{factor*c['mean']:.3f} +/- {factor*c['sd']:.3f} (n={int(c.n_pretrain)})"
        table.append(result)
    pd.DataFrame(table).to_csv(out / "paper_table.csv", index=False)
    if make_plot:
        plot(summary, out)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default="configs/ablation_full80_v1/manifest.json")
    ap.add_argument("--out-dir", default="runs/ablation_full80_v1/summary")
    ap.add_argument("--allow-incomplete", action="store_true")
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()
    summary = summarize(args.manifest, args.out_dir, args.allow_incomplete, args.plot)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

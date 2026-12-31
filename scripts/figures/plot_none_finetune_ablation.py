"""Plot the none-input ablation summary without modifying experiment results."""
import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/osm-ablation-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODELS = ["full", "contrast_masked", "contrast_clean", "recon_only", "linear_bias", "uniform_sample"]
LABELS = ["Full", "Contrast (masked)", "Contrast (clean)", "Reconstruction only", "Linear bias", "Uniform sampling"]
COLORS = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9"]
BUDGETS = ["5", "10", "50", "all"]
METRICS = ["test_acc", "test_macro_f1", "test_balanced_accuracy"]
TITLES = ["Accuracy", "Macro F1", "Balanced accuracy"]
RETRIEVAL = ["rotate", "scale", "reparam", "roll", "original_map"]
RTITLES = ["Rotation", "Scaling", "Reparameterization", "Cyclic shift", "Original mAP"]


def save(fig, out, name):
    for ext in ["png", "pdf"]:
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def heatmap(ax, frame, columns, labels, title):
    values = frame.reindex(index=MODELS[1:], columns=columns).to_numpy() * 100
    if not np.isfinite(values).all():
        raise ValueError(f"Missing/nonfinite paired differences: {title}")
    limit = max(np.abs(values).max(), 0.001)
    im = ax.imshow(values, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
    ax.set_xticks(range(len(columns)), labels)
    ax.set_yticks(range(5), LABELS[1:])
    ax.set_title(title)
    for (r, c), value in np.ndenumerate(values):
        ax.text(c, r, f"{value:+.2f}", ha="center", va="center",
                color="white" if abs(value) > limit * .6 else "black", fontsize=9)
    return im


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary-dir", type=Path, default=Path("runs/ablation_none80_finetune_v1/paper_summary"))
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()
    out = args.out_dir or args.summary_dir / "figures"
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "savefig.facecolor": "white"})
    classification = pd.read_csv(args.summary_dir / "table11_summary.csv", dtype={"per_class": str})
    retrieval = pd.read_csv(args.summary_dir / "table12_summary.csv")
    for frame in [classification, retrieval]:
        if not frame.n_pretrain.eq(3).all() or not np.isfinite(frame[["mean", "sd"]]).all().all():
            raise ValueError("Expected finite means and SDs from three pretraining seeds")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")
    for ax, metric, title in zip(axes, METRICS, TITLES):
        for i, model in enumerate(MODELS):
            rows = classification[(classification.config_id == model) & (classification.metric == metric)].set_index("per_class").loc[BUDGETS]
            ax.errorbar(np.arange(4) + (i-2.5)*.025, rows["mean"]*100, yerr=rows.sd*100,
                        color=COLORS[i], marker="o", ms=4, lw=1.4, capsize=2, label=LABELS[i])
        ax.set_xticks(range(4), ["5-shot", "10-shot", "50-shot", "All labels"])
        ax.set_title(title)
        ax.set_ylabel("Score (%)")
        ax.grid(axis="y", alpha=.2)
    axes[1].legend(loc="upper center", bbox_to_anchor=(.5, -.17), ncol=3, frameon=False)
    fig.suptitle("Classification ablation | mean ± SD across 3 pretraining seeds")
    save(fig, out, "table11_classification")

    fig, axes = plt.subplots(1, 5, figsize=(16, 5), sharey=True, layout="constrained")
    for ax, metric, title in zip(axes, RETRIEVAL, RTITLES):
        rows = retrieval[retrieval.metric == metric].set_index("config_id").loc[MODELS]
        for i in range(6):
            ax.errorbar(rows.iloc[i]["mean"]*100, i, xerr=rows.iloc[i]["sd"]*100,
                        fmt="o", color=COLORS[i], capsize=3)
        ax.set_title(title)
        ax.set_xlabel("mAP (%)" if metric == "original_map" else "Recall@1 (%)")
        ax.grid(axis="x", alpha=.2)
    axes[0].set_yticks(range(6), LABELS)
    axes[0].invert_yaxis()
    fig.suptitle("Retrieval ablation | mean ± SD across 3 pretraining seeds; panel scales differ")
    save(fig, out, "table12_retrieval")

    paired = pd.read_csv(args.summary_dir / "table11_paired_differences.csv", dtype={"per_class": str})
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), layout="constrained")
    for ax, metric, title in zip(axes, METRICS, TITLES):
        matrix = paired[paired.metric == metric].pivot_table(index="config_id_other", columns="per_class", values="delta_full_minus_other", aggfunc="mean")
        im = heatmap(ax, matrix, BUDGETS, ["5-shot", "10-shot", "50-shot", "All"], title)
        fig.colorbar(im, ax=ax, shrink=.65, label="Percentage points")
    fig.suptitle("Mean paired difference: Full − variant | positive = Full higher; panel scales differ")
    save(fig, out, "table11_paired_differences")

    paired = pd.read_csv(args.summary_dir / "table12_paired_differences.csv")
    matrix = paired.pivot_table(index="config_id_other", columns="metric", values="delta_full_minus_other", aggfunc="mean")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [4, 1]}, layout="constrained")
    for ax, cols, labels, title in [(axes[0], RETRIEVAL[:4], RTITLES[:4], "Recall@1"), (axes[1], RETRIEVAL[4:], ["Original"], "mAP")]:
        im = heatmap(ax, matrix, cols, labels, title)
        fig.colorbar(im, ax=ax, shrink=.65, label="Percentage points")
    fig.suptitle("Mean paired difference: Full − variant | positive = Full higher; panel scales differ")
    save(fig, out, "table12_paired_differences")
    (out / "README.md").write_text(
        "# Ablation figures\n\nSource: ../table11_*.csv and ../table12_*.csv.\n"
        "Error bars: sample SD across three pretraining seeds, not confidence intervals.\n"
        "Classification downstream seeds are averaged within each pretraining seed before summarizing.\n"
        "Paired heatmaps: mean(Full - variant) across matched pretraining seeds, in percentage points.\n"
        "Positive values favor Full. No significance claims are implied.\n"
        "Retrieval panels and heatmap panels use separate scales, as labeled.\n"
        "PNG: 300 dpi; PDF: vector graphics.\n", encoding="utf-8")
    print(f"Saved 4 figures in PNG and PDF formats to {out.resolve()}")


if __name__ == "__main__":
    main()

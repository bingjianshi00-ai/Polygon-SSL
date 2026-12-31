#!/usr/bin/env python
"""Two paper figures for the capitals application.

(1) capitals_repr : grouped bar chart of the representation-level control
    (bag-of-shapes pipeline fixed; only the per-building shape representation
    swapped) for predicting region / climate / income (5-fold macro-F1).
    Reads runs/ijgis_next/capitals/repr_comparison.csv.

(2) capitals_space : 2D "global morphology space" of the 196 capitals. Each
    capital's standardized bag-of-shapes + scale descriptor is projected with
    PCA; points are colored by morphological cluster, sized by median footprint
    area, with a few well-known capitals labeled. Reads the cached embeddings
    and capital_clusters.csv.

Writes only to runs/figures/capitals_{repr,space}.{png,pdf}.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "scripts"))
from _pltcjk import setup_cjk

K, SEED, MIN_BLDG = 64, 0, 1500
CAP_DIR = Path("runs/ijgis_next/capitals")
FIG = Path("runs/figures")
LABEL_CAPS = ["Beijing", "Tokyo", "London", "Paris", "Washington, D.C.",
              "Cairo", "Lagos", "Moscow", "New Delhi", "Brasilia",
              "Jakarta", "Nairobi", "Riyadh", "Reykjavik"]


def fig_repr():
    df = pd.read_csv(CAP_DIR / "repr_comparison.csv").set_index("target")
    targets = [("region", "Predict\nWB region"), ("climate", "Predict\nclimate (Köppen)"),
               ("income", "Predict\nincome group")]
    reps = [("majority", "Majority baseline", "#b0b0b0"),
            ("scale_only", "Scale only (size)", "#8da0cb"),
            ("fourier_shape", "Fourier descriptor", "#66c2a5"),
            ("classic_shape", "Classic geometric descriptor", "#fc8d62"),
            ("ours_shape", "Ours (learned shape)", "#d7301f")]
    n = len(reps); w = 0.16
    x = np.arange(len(targets))
    fig, ax = plt.subplots(figsize=(9.2, 4.7))
    for i, (col, lab, c) in enumerate(reps):
        vals = [df.loc[t[0], col] for t in targets]
        off = (i - (n - 1) / 2) * w
        bars = ax.bar(x + off, vals, w, label=lab, color=c,
                      edgecolor="black", linewidth=0.5,
                      zorder=3 if col == "ours_shape" else 2)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.006, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=7,
                    fontweight="bold" if col == "ours_shape" else "normal")
    ax.set_xticks(x); ax.set_xticklabels([t[1] for t in targets], fontsize=10.5)
    ax.set_ylabel("5-fold CV macro-F1", fontsize=11)
    ax.set_ylim(0, 0.62)
    ax.set_title("Representation-level control: fix the bag-of-shapes pipeline, "
                 "swap only the per-building shape representation", fontsize=10.5)
    ax.legend(ncol=5, fontsize=7.6, loc="upper center", bbox_to_anchor=(0.5, -0.12),
              frameon=False)
    ax.grid(axis="y", alpha=0.3, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "capitals_repr.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG / "capitals_repr.pdf", bbox_inches="tight")
    print("wrote runs/figures/capitals_repr.{png,pdf}")


CLIM_NAME = {"A": "A Tropical", "B": "B Arid", "C": "C Temperate", "D": "D Cold (cont.)"}
REGION_ABBR = {
    "Sub-Saharan Africa": "Sub-Saharan Africa",
    "Europe & Central Asia": "Europe & Central Asia",
    "Latin America & Caribbean": "Latin America & Carib.",
    "East Asia & Pacific": "East Asia & Pacific",
    "Middle East & North Africa": "Middle East & N. Africa",
    "South Asia": "South Asia",
    "North America": "North America",
}


def fig_space():
    z = np.load(CAP_DIR / "emb_cache.npz", allow_pickle=True)
    emb, logarea, cap_arr = z["emb"], z["logarea"], z["cap"]
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)
    res = pd.read_csv(CAP_DIR / "capital_clusters.csv")
    caps = list(res["capital"])
    idx_by = {c: np.where(cap_arr == c)[0] for c in caps}

    rng = np.random.default_rng(SEED)
    pool = np.concatenate([emb[rng.choice(v, min(1500, len(v)), replace=False)]
                           for v in idx_by.values()])
    km = KMeans(K, random_state=SEED, n_init=6).fit(pool)
    H = np.zeros((len(caps), K)); scale = np.zeros((len(caps), 5))
    for i, c in enumerate(caps):
        H[i] = np.bincount(km.predict(emb[idx_by[c]]), minlength=K) / len(idx_by[c])
        scale[i] = np.percentile(logarea[idx_by[c]], [10, 30, 50, 70, 90])

    def zc(X):
        return (X - X.mean(0)) / (X.std(0) + 1e-9)
    feat = np.concatenate([zc(H), 1.5 * zc(scale)], axis=1)
    pca = PCA(n_components=2, random_state=SEED).fit(feat)
    xy = pca.transform(feat)
    evr = pca.explained_variance_ratio_ * 100

    res = res.set_index("capital").loc[caps].reset_index()
    kop = pd.read_csv("data/capitals/capitals_meta.csv").set_index("capital")["koppen_main"]
    cl = res["cluster"].to_numpy()
    med = res["median_area_m2"].to_numpy()
    region = res["wb_region"].to_numpy()
    clim = np.array([kop.get(c, "") if isinstance(kop.get(c, ""), str) else "" for c in caps])
    sizes = 22 + 150 * (np.log10(med) - np.log10(med).min()) / (
        np.log10(med).max() - np.log10(med).min() + 1e-9)

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.4))
    xlab = f"Morphology PC1 ({evr[0]:.0f}% var.)"
    ylab = f"Morphology PC2 ({evr[1]:.0f}% var.)"

    def base(ax):
        ax.set_xlabel(xlab, fontsize=9.5); ax.set_ylabel(ylab, fontsize=9.5)
        ax.grid(alpha=0.22)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    # (a) morphological clusters + labels
    axa = axes[0, 0]; cmap = plt.get_cmap("tab10")
    for k in sorted(np.unique(cl)):
        m = cl == k
        axa.scatter(xy[m, 0], xy[m, 1], s=sizes[m], color=cmap((k - 1) % 10),
                    edgecolors="black", linewidths=0.35, alpha=0.85,
                    label=f"Cluster {k} (med. {int(np.median(med[m]))} m²)", zorder=3)
    name2i = {c: i for i, c in enumerate(caps)}
    for nm in LABEL_CAPS:
        if nm in name2i:
            i = name2i[nm]
            axa.annotate(nm, (xy[i, 0], xy[i, 1]), fontsize=7.8,
                         xytext=(4, 3), textcoords="offset points", zorder=5)
    axa.legend(fontsize=6.8, loc="upper left", framealpha=0.9)
    axa.set_title("(a) Morphological cluster (unsupervised)", fontsize=10.5)
    base(axa)

    # (b) World Bank region
    axb = axes[0, 1]; cmap2 = plt.get_cmap("Set2")
    regs = sorted(pd.unique(region))
    for j, r in enumerate(regs):
        m = region == r
        axb.scatter(xy[m, 0], xy[m, 1], s=sizes[m], color=cmap2(j % 8),
                    edgecolors="black", linewidths=0.3, alpha=0.85,
                    label=REGION_ABBR.get(r, r), zorder=3)
    axb.legend(fontsize=6.6, loc="upper left", framealpha=0.9)
    axb.set_title("(b) Colored by World Bank region", fontsize=10.5)
    base(axb)

    # (c) Köppen climate
    axc = axes[1, 0]; clim_colors = {"A": "#1b9e77", "B": "#d95f02", "C": "#7570b3", "D": "#1f78b4"}
    mna = ~np.isin(clim, list(CLIM_NAME))
    if mna.any():
        axc.scatter(xy[mna, 0], xy[mna, 1], s=sizes[mna], color="#cccccc",
                    edgecolors="black", linewidths=0.3, alpha=0.7,
                    label="Ocean / NA (island)", zorder=2)
    for g in ["A", "B", "C", "D"]:
        m = clim == g
        if m.any():
            axc.scatter(xy[m, 0], xy[m, 1], s=sizes[m], color=clim_colors[g],
                        edgecolors="black", linewidths=0.3, alpha=0.85,
                        label=CLIM_NAME[g], zorder=3)
    axc.legend(fontsize=6.8, loc="upper left", framealpha=0.9)
    axc.set_title("(c) Colored by Köppen climate group", fontsize=10.5)
    base(axc)

    # (d) continuous median footprint area
    axd = axes[1, 1]
    sc = axd.scatter(xy[:, 0], xy[:, 1], s=sizes, c=np.log10(med), cmap="viridis",
                     edgecolors="black", linewidths=0.3, alpha=0.9, zorder=3)
    cb = fig.colorbar(sc, ax=axd, fraction=0.046, pad=0.02)
    cb.set_label("log₁₀ median footprint area (m²)", fontsize=9)
    axd.set_title("(d) Colored by median footprint area (scale axis)", fontsize=10.5)
    base(axd)

    fig.suptitle("Global building-morphology space of 196 national capitals "
                 "(PCA of frozen-embedding bag-of-shapes + scale; point size ∝ median footprint area)",
                 fontsize=12, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(FIG / "capitals_space.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG / "capitals_space.pdf", bbox_inches="tight")
    print("wrote runs/figures/capitals_space.{png,pdf}")


def main():
    setup_cjk()
    FIG.mkdir(parents=True, exist_ok=True)
    fig_repr()
    fig_space()


if __name__ == "__main__":
    main()

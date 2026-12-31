#!/usr/bin/env python
"""Plot transfer-city embedding PCA and city-center similarity diagnostics."""

from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from adjustText import adjust_text
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import silhouette_score
from matplotlib.patches import Patch


FONT_FAMILY = ["Aptos", "Inter", "Segoe UI", "DejaVu Sans", "Arial", "sans-serif"]
TOKENS = {
    "surface": "#FCFCFD",
    "panel": "#FFFFFF",
    "ink": "#1F2430",
    "muted": "#6F768A",
    "grid": "#E6E8F0",
    "axis": "#D7DBE7",
}
COLORS = {
    "Americas": "#A3BEFA",
    "East Asia": "#F0986E",
    "Oceania": "#FFE15B",
    "North Africa": "#A3D576",
    "Southeast Asia": "#F390CA",
}
EDGE_COLORS = {
    "Americas": "#2E4780",
    "East Asia": "#804126",
    "Oceania": "#736422",
    "North Africa": "#386411",
    "Southeast Asia": "#8A3A6F",
}


def macro_region(region: str) -> str:
    mapping = {
        "usa": "Americas",
        "brazil": "Americas",
        "china": "East Asia",
        "japan": "East Asia",
        "australia": "Oceania",
        "egypt": "North Africa",
        "singapore": "Southeast Asia",
    }
    return mapping.get(str(region), str(region).title())


def pretty_city(city: str) -> str:
    parts = str(city).split("_")
    if parts[0] in {"usa", "china", "japan", "brazil", "australia", "egypt"}:
        parts = parts[1:]
    return " ".join(p.title() for p in parts)


def use_chart_theme() -> None:
    sns.set_theme(
        style="whitegrid",
        rc={
            "figure.facecolor": TOKENS["surface"],
            "savefig.facecolor": TOKENS["surface"],
            "axes.facecolor": TOKENS["panel"],
            "axes.edgecolor": TOKENS["axis"],
            "axes.labelcolor": TOKENS["ink"],
            "grid.color": TOKENS["grid"],
            "grid.linewidth": 0.8,
            "font.family": "sans-serif",
            "font.sans-serif": FONT_FAMILY,
        },
    )


def add_header(fig, ax, title: str, subtitle: str, title_width: int = 78) -> None:
    title = textwrap.fill(title, width=title_width, break_long_words=False)
    subtitle = textwrap.fill(subtitle, width=110, break_long_words=False)
    ax.set_title("")
    fig.subplots_adjust(top=0.84)
    left = ax.get_position().x0
    fig.text(left, 0.975, title, ha="left", va="top", fontsize=14, fontweight="semibold", color=TOKENS["ink"])
    fig.text(left, 0.925, subtitle, ha="left", va="top", fontsize=9.5, color=TOKENS["muted"])
    sns.despine(ax=ax)


def plot_pca(df: pd.DataFrame, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(12.5, 8.2), dpi=180)
    order = ["Americas", "East Asia", "Oceania", "North Africa", "Southeast Asia"]
    for macro in order:
        sub = df[df["macro_region"] == macro]
        ax.scatter(
            sub["pc1"],
            sub["pc2"],
            s=3.0,
            alpha=0.16,
            color=COLORS[macro],
            linewidths=0,
            rasterized=True,
            label=macro,
        )

    cent = (
        df.groupby(["source_city", "source_region", "macro_region"], as_index=False)
        .agg(pc1=("pc1", "mean"), pc2=("pc2", "mean"), n=("pc1", "size"))
    )
    texts = []
    for _, row in cent.iterrows():
        macro = row["macro_region"]
        ax.scatter(
            row["pc1"],
            row["pc2"],
            s=58,
            facecolor=COLORS[macro],
            edgecolor=EDGE_COLORS[macro],
            linewidth=1.2,
            zorder=4,
        )
        texts.append(
            ax.text(
                row["pc1"],
                row["pc2"],
                pretty_city(row["source_city"]),
                fontsize=8.4,
                color=TOKENS["ink"],
                zorder=5,
            )
        )
    adjust_text(
        texts,
        ax=ax,
        arrowprops=dict(arrowstyle="-", color=TOKENS["muted"], lw=0.55, alpha=0.65),
        expand=(1.08, 1.18),
        force_text=(0.25, 0.35),
    )

    ax.set_xlabel("PCA 1")
    ax.set_ylabel("PCA 2")
    handles = [
        Patch(facecolor=COLORS[m], edgecolor=EDGE_COLORS[m], label=m)
        for m in order
    ]
    ax.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0, 1.02),
        ncol=5,
        frameon=False,
        borderaxespad=0,
        fontsize=8.8,
    )
    add_header(
        fig,
        ax,
        "Transfer-city building embeddings separate by broad geography, with overlap inside similar urban form regions",
        "PCA projection of 75,000 frozen encoder embeddings; 5,000 sampled buildings per city across 15 transfer cities.",
    )
    fig.savefig(out_dir / "transfer_embedding_pca_by_region.png", bbox_inches="tight")
    fig.savefig(out_dir / "transfer_embedding_pca_by_region.svg", bbox_inches="tight")
    plt.close(fig)


def plot_centroid_pca(df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    cent = (
        df.groupby(["source_city", "source_region", "macro_region"], as_index=False)
        .agg(
            pc1=("pc1", "mean"),
            pc2=("pc2", "mean"),
            pc1_sd=("pc1", "std"),
            pc2_sd=("pc2", "std"),
            n=("pc1", "size"),
        )
    )
    cent["city_label"] = cent["source_city"].map(pretty_city)
    cent.to_csv(out_dir / "transfer_city_pca_centroids.csv", index=False)

    fig, ax = plt.subplots(figsize=(10.6, 7.2), dpi=180)
    order = ["Americas", "East Asia", "Oceania", "North Africa", "Southeast Asia"]
    for macro in order:
        sub = cent[cent["macro_region"] == macro]
        ax.scatter(
            sub["pc1"],
            sub["pc2"],
            s=115,
            facecolor=COLORS[macro],
            edgecolor=EDGE_COLORS[macro],
            linewidth=1.2,
            label=macro,
            zorder=3,
        )
    texts = [
        ax.text(row.pc1, row.pc2, row.city_label, fontsize=9.2, color=TOKENS["ink"], zorder=4)
        for row in cent.itertuples(index=False)
    ]
    adjust_text(
        texts,
        ax=ax,
        arrowprops=dict(arrowstyle="-", color=TOKENS["muted"], lw=0.6, alpha=0.7),
        expand=(1.1, 1.25),
        force_text=(0.35, 0.45),
    )
    ax.axhline(0, color=TOKENS["axis"], linewidth=0.9)
    ax.axvline(0, color=TOKENS["axis"], linewidth=0.9)
    ax.set_xlabel("PCA 1")
    ax.set_ylabel("PCA 2")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=5, frameon=False, borderaxespad=0, fontsize=8.8)
    add_header(
        fig,
        ax,
        "City centroids reveal partial geographic structure rather than clean country clusters",
        "Each point is the mean PCA coordinate for 5,000 building embeddings from one transfer city.",
    )
    fig.savefig(out_dir / "transfer_city_pca_centroids.png", bbox_inches="tight")
    fig.savefig(out_dir / "transfer_city_pca_centroids.svg", bbox_inches="tight")
    plt.close(fig)
    return cent


def plot_similarity(emb_path: Path, meta_path: Path, out_dir: Path) -> pd.DataFrame:
    emb = np.load(emb_path)["embeddings"].astype(np.float64)
    meta = pd.read_parquet(meta_path)
    meta = meta.assign(
        macro_region=meta["source_region"].map(macro_region),
        city_label=meta["source_city"].map(pretty_city),
    )
    centroids = []
    labels = []
    regions = []
    for city, sub in meta.groupby("source_city", sort=True):
        z = emb[sub.index.to_numpy()].mean(axis=0)
        z = z / max(np.linalg.norm(z), 1e-12)
        centroids.append(z)
        labels.append(pretty_city(city))
        regions.append(str(sub["macro_region"].iloc[0]))
    C = np.vstack(centroids)
    sim = C @ C.T
    dist = np.clip(1.0 - sim, 0.0, 2.0)
    order = leaves_list(linkage(squareform(dist, checks=False), method="average"))
    sim_df = pd.DataFrame(sim, index=labels, columns=labels)
    sim_ordered = sim_df.iloc[order, order]

    fig, ax = plt.subplots(figsize=(10.8, 9.2), dpi=180)
    sns.heatmap(
        sim_ordered,
        ax=ax,
        cmap=sns.light_palette("#5477C4", as_cmap=True),
        vmin=float(np.percentile(sim, 5)),
        vmax=1.0,
        square=True,
        cbar_kws={"label": "Cosine similarity"},
        linewidths=0.35,
        linecolor=TOKENS["grid"],
    )
    ax.tick_params(axis="x", labelrotation=45, labelsize=8.4)
    ax.tick_params(axis="y", labelrotation=0, labelsize=8.4)
    ax.set_xlabel("")
    ax.set_ylabel("")
    add_header(
        fig,
        ax,
        "City-center similarity groups several cities by regional urban-form families",
        "Cosine similarity between mean 256-d embeddings per city; rows and columns are hierarchically ordered.",
    )
    fig.savefig(out_dir / "transfer_city_centroid_similarity.png", bbox_inches="tight")
    fig.savefig(out_dir / "transfer_city_centroid_similarity.svg", bbox_inches="tight")
    plt.close(fig)

    nearest = []
    for i, label in enumerate(labels):
        order_i = np.argsort(-sim[i])
        neighbors = [j for j in order_i if j != i][:3]
        nearest.append(
            {
                "city": label,
                "macro_region": regions[i],
                "nearest_1": labels[neighbors[0]],
                "nearest_1_cosine": sim[i, neighbors[0]],
                "nearest_2": labels[neighbors[1]],
                "nearest_2_cosine": sim[i, neighbors[1]],
                "nearest_3": labels[neighbors[2]],
                "nearest_3_cosine": sim[i, neighbors[2]],
            }
        )
    nearest_df = pd.DataFrame(nearest)
    nearest_df.to_csv(out_dir / "transfer_city_nearest_centroids.csv", index=False)
    sim_df.to_csv(out_dir / "transfer_city_centroid_similarity_matrix.csv")
    return nearest_df


def write_cluster_diagnostics(df: pd.DataFrame, emb_path: Path, meta_path: Path, out_dir: Path) -> pd.DataFrame:
    emb = np.load(emb_path)["embeddings"].astype(np.float32)
    meta = pd.read_parquet(meta_path).assign(macro_region=lambda d: d["source_region"].map(macro_region))
    rng = np.random.default_rng(42)
    n = min(15000, len(meta))
    idx = np.sort(rng.choice(np.arange(len(meta)), n, replace=False))
    rows = []
    for label_col in ["source_city", "source_region", "macro_region"]:
        labels = meta[label_col].iloc[idx].to_numpy()
        rows.append(
            {
                "label": label_col,
                "n_sample": n,
                "n_groups": int(pd.Series(labels).nunique()),
                "silhouette_cosine": float(silhouette_score(emb[idx], labels, metric="cosine")),
            }
        )
    diagnostics = pd.DataFrame(rows)
    diagnostics.to_csv(out_dir / "transfer_embedding_cluster_diagnostics.csv", index=False)
    return diagnostics


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pca-csv", default="runs/transfer_eval/summary/transfer_embedding_pca2.csv")
    ap.add_argument("--embeddings", default="runs/transfer_eval/transfer_embeddings_5k_city.npz")
    ap.add_argument("--metadata", default="runs/transfer_eval/transfer_embeddings_5k_city_meta.parquet")
    ap.add_argument("--out-dir", default="runs/transfer_eval/figures")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    use_chart_theme()

    df = pd.read_csv(args.pca_csv)
    df["macro_region"] = df["source_region"].map(macro_region)
    plot_pca(df, out_dir)
    plot_centroid_pca(df, out_dir)
    nearest = plot_similarity(Path(args.embeddings), Path(args.metadata), out_dir)
    diagnostics = write_cluster_diagnostics(df, Path(args.embeddings), Path(args.metadata), out_dir)

    print("[done] wrote figures and diagnostics to", out_dir)
    print("cluster diagnostics:")
    print(diagnostics.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nnearest city centroids:")
    print(nearest.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()

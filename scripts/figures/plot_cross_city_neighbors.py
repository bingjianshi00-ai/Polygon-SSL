#!/usr/bin/env python
"""Plot cross-city nearest-neighbor building footprint examples.

For selected transfer cities, choose a few query buildings and retrieve their
nearest neighbors from other cities in the frozen embedding space. The figure
draws normalized polygon outlines so shape similarity is readable without map
scale or orientation dominating the comparison.
"""

from __future__ import annotations

import argparse
import math
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shapely
from shapely import affinity
from shapely.geometry import Polygon


TARGET_CITIES = [
    "china_beijing",
    "china_shanghai",
    "japan_tokyo",
    "usa_los_angeles",
    "brazil_sao_paulo",
]

TOKENS = {
    "surface": "#FCFCFD",
    "panel": "#FFFFFF",
    "ink": "#1F2430",
    "muted": "#6F768A",
    "grid": "#E6E8F0",
    "axis": "#D7DBE7",
}
COLORS = {
    "query": "#1F2430",
    "rank1": "#5477C4",
    "rank2": "#CC6F47",
    "rank3": "#71B436",
}


def pretty_city(city: str) -> str:
    parts = str(city).split("_")
    if parts[0] in {"usa", "china", "japan", "brazil", "australia", "egypt"}:
        parts = parts[1:]
    return " ".join(p.title() for p in parts)


def use_chart_theme() -> None:
    sns.set_theme(
        style="white",
        rc={
            "figure.facecolor": TOKENS["surface"],
            "savefig.facecolor": TOKENS["surface"],
            "axes.facecolor": TOKENS["panel"],
            "axes.edgecolor": TOKENS["axis"],
            "font.family": "sans-serif",
            "font.sans-serif": ["Aptos", "Inter", "Segoe UI", "DejaVu Sans", "Arial", "sans-serif"],
        },
    )


def add_header(fig, title: str, subtitle: str) -> None:
    fig.text(
        0.04,
        0.985,
        textwrap.fill(title, width=95, break_long_words=False),
        ha="left",
        va="top",
        fontsize=16,
        fontweight="semibold",
        color=TOKENS["ink"],
        linespacing=1.05,
    )
    fig.text(
        0.04,
        0.94,
        textwrap.fill(subtitle, width=135, break_long_words=False),
        ha="left",
        va="top",
        fontsize=10,
        color=TOKENS["muted"],
        linespacing=1.18,
    )


def largest_polygon(geom):
    if geom.geom_type == "Polygon":
        return geom
    if geom.geom_type == "MultiPolygon":
        return max(geom.geoms, key=lambda g: g.area)
    return geom


def long_axis_angle(poly: Polygon) -> float:
    rect = poly.minimum_rotated_rectangle
    if rect.geom_type != "Polygon":
        return 0.0
    coords = np.asarray(rect.exterior.coords)
    if len(coords) < 3:
        return 0.0
    edges = coords[1:] - coords[:-1]
    lengths = np.linalg.norm(edges, axis=1)
    edge = edges[int(np.argmax(lengths))]
    return math.degrees(math.atan2(edge[1], edge[0]))


def normalized_exterior(geom, slot_x: float, slot_y: float = 0.0, size: float = 0.92) -> np.ndarray:
    poly = largest_polygon(geom)
    if not isinstance(poly, Polygon):
        return np.empty((0, 2))
    angle = long_axis_angle(poly)
    poly = affinity.rotate(poly, -angle, origin="centroid")
    coords = np.asarray(poly.exterior.coords, dtype=float)
    center = coords[:-1].mean(axis=0)
    coords = coords - center
    span = np.ptp(coords, axis=0)
    scale = max(float(span.max()), 1e-9)
    coords = coords / scale * size
    coords[:, 0] += slot_x
    coords[:, 1] += slot_y
    return coords


def load_joined_metadata(meta_path: Path, corpus_path: Path) -> pd.DataFrame:
    meta = pd.read_parquet(meta_path).copy()
    meta["emb_idx"] = np.arange(len(meta), dtype=np.int64)
    corpus = pd.read_parquet(
        corpus_path,
        columns=["source_file", "source_fid", "source_city", "geometry", "area", "nverts", "utm_epsg"],
    )
    corpus = corpus.rename(
        columns={
            "geometry": "geometry_wkb",
            "area": "corpus_area",
            "nverts": "corpus_nverts",
            "utm_epsg": "corpus_utm_epsg",
        }
    )
    joined = meta.merge(
        corpus,
        on=["source_file", "source_fid", "source_city"],
        how="left",
        validate="one_to_one",
    )
    missing = int(joined["geometry_wkb"].isna().sum())
    if missing:
        raise ValueError(f"{missing} metadata rows could not be matched to transfer corpus geometry")
    return joined


def nvert_band(nverts: int) -> str:
    if nverts <= 5:
        return "simple"
    if nverts <= 10:
        return "medium"
    return "complex"


def distinct_city_neighbors(sim: np.ndarray, meta: pd.DataFrame, query_city: str, top_pool: int = 800) -> list[int]:
    pool_n = min(top_pool, len(sim))
    idx = np.argpartition(-sim, np.arange(pool_n))[:pool_n]
    idx = idx[np.argsort(-sim[idx])]
    out = []
    seen = {query_city}
    for j in idx:
        city = str(meta.iloc[j]["source_city"])
        if city in seen:
            continue
        out.append(int(j))
        seen.add(city)
        if len(out) == 3:
            break
    return out


def choose_cases(emb: np.ndarray, meta: pd.DataFrame, cities: list[str], per_city: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    cases = []
    for city in cities:
        city_idx = meta.index[meta["source_city"] == city].to_numpy()
        selected_queries = set()
        centroid = emb[city_idx].mean(axis=0)
        centroid = centroid / max(float(np.linalg.norm(centroid)), 1e-12)
        bands = ["simple", "medium", "complex"]
        for band in bands[:per_city]:
            band_idx = np.array(
                [i for i in city_idx if nvert_band(int(meta.at[i, "nverts"])) == band],
                dtype=np.int64,
            )
            if len(band_idx) == 0:
                band_idx = np.array([i for i in city_idx if i not in selected_queries], dtype=np.int64)
            if len(band_idx) == 0:
                continue
            ranked = band_idx[np.argsort(-(emb[band_idx] @ centroid))]
            best = None
            for qi in ranked[:80]:
                if int(qi) in selected_queries:
                    continue
                sim = emb[int(qi)] @ emb.T
                sim[meta["source_city"].to_numpy() == city] = -np.inf
                neigh = distinct_city_neighbors(sim, meta, city)
                if len(neigh) == 3:
                    best = {"query_idx": int(qi), "neighbor_idx": neigh, "score": float(sim[neigh[0]])}
                    break
            if best is None:
                continue
            selected_queries.add(best["query_idx"])
            best["band"] = band
            cases.append(best)

        while len([c for c in cases if meta.at[c["query_idx"], "source_city"] == city]) < per_city:
            available = np.array([i for i in city_idx if i not in selected_queries], dtype=np.int64)
            if len(available) == 0:
                break
            qi = int(rng.choice(available))
            sim = emb[qi] @ emb.T
            sim[meta["source_city"].to_numpy() == city] = -np.inf
            neigh = distinct_city_neighbors(sim, meta, city)
            if len(neigh) == 3:
                selected_queries.add(qi)
                cases.append({"query_idx": qi, "neighbor_idx": neigh, "score": float(sim[neigh[0]]), "band": nvert_band(int(meta.at[qi, "nverts"]))})
    return cases


def build_case_tables(cases: list[dict], emb: np.ndarray, meta: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows = []
    long_rows = []
    for case_id, case in enumerate(cases, start=1):
        qi = case["query_idx"]
        q = meta.iloc[qi]
        summary_rows.append(
            {
                "case_id": case_id,
                "query_idx": qi,
                "query_city": q["source_city"],
                "query_city_label": pretty_city(q["source_city"]),
                "query_source_fid": q["source_fid"],
                "query_area": q["area"],
                "query_nverts": q["nverts"],
                "band": case["band"],
                "top1_cosine": case["score"],
            }
        )
        long_rows.append(
            {
                "case_id": case_id,
                "role": "query",
                "rank": 0,
                "emb_idx": qi,
                "city": q["source_city"],
                "city_label": pretty_city(q["source_city"]),
                "source_fid": q["source_fid"],
                "area": q["area"],
                "nverts": q["nverts"],
                "cosine_to_query": 1.0,
            }
        )
        for rank, ni in enumerate(case["neighbor_idx"], start=1):
            n = meta.iloc[ni]
            long_rows.append(
                {
                    "case_id": case_id,
                    "role": "neighbor",
                    "rank": rank,
                    "emb_idx": ni,
                    "city": n["source_city"],
                    "city_label": pretty_city(n["source_city"]),
                    "source_fid": n["source_fid"],
                    "area": n["area"],
                    "nverts": n["nverts"],
                    "cosine_to_query": float(emb[qi] @ emb[ni]),
                }
            )
    return pd.DataFrame(summary_rows), pd.DataFrame(long_rows)


def draw_shape(ax, geom, slot: int, color: str, lw: float, label: str) -> None:
    x = float(slot) * 1.22
    coords = normalized_exterior(geom, x)
    if len(coords) == 0:
        return
    ax.plot(coords[:, 0], coords[:, 1], color=color, lw=lw)
    ax.fill(coords[:, 0], coords[:, 1], color=color, alpha=0.05)
    ax.text(x, -0.62, label, ha="center", va="top", fontsize=7.0, color=TOKENS["ink"])


def plot_cases(summary: pd.DataFrame, long: pd.DataFrame, meta: pd.DataFrame, out_dir: Path) -> None:
    rows = list(dict.fromkeys(summary["query_city"].to_list()))
    n_rows = len(rows)
    n_cols = int(summary.groupby("query_city").size().max())
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(17.5, 11.8), dpi=190)
    if n_rows == 1:
        axes = np.array([axes])

    for ax in axes.flat:
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_xlim(-0.60, 4.25)
        ax.set_ylim(-0.76, 0.62)

    for r, city in enumerate(rows):
        city_cases = summary[summary["query_city"] == city].reset_index(drop=True)
        for c, case in city_cases.iterrows():
            ax = axes[r, c]
            case_rows = long[long["case_id"] == case["case_id"]].sort_values("rank")
            for item in case_rows.itertuples(index=False):
                geom = shapely.from_wkb(meta.iloc[int(item.emb_idx)]["geometry_wkb"])
                if item.rank == 0:
                    color = COLORS["query"]
                    label = f"Q {case['band']}"
                    lw = 1.35
                else:
                    color = COLORS[f"rank{int(item.rank)}"]
                    label = f"{int(item.rank)} {item.city_label}\n{item.cosine_to_query:.3f}"
                    lw = 1.05
                draw_shape(ax, geom, int(item.rank), color, lw, label)
            if c == 0:
                ax.text(-0.62, 0.0, pretty_city(city), ha="right", va="center", fontsize=10.5, fontweight="semibold", color=TOKENS["ink"], rotation=90)

    fig.subplots_adjust(left=0.075, right=0.985, top=0.855, bottom=0.045, wspace=0.10, hspace=0.20)
    add_header(
        fig,
        "Cross-city nearest neighbors show that the embedding retrieves similar building shapes across geography",
        "Rows are query cities; each panel shows one query footprint and its three nearest neighbors from different cities. Footprints are independently normalized for orientation and scale; labels show cosine similarity to the query.",
    )
    legend_handles = [
        plt.Line2D([0], [0], color=COLORS["query"], lw=1.8, label="Query"),
        plt.Line2D([0], [0], color=COLORS["rank1"], lw=1.8, label="Nearest 1"),
        plt.Line2D([0], [0], color=COLORS["rank2"], lw=1.8, label="Nearest 2"),
        plt.Line2D([0], [0], color=COLORS["rank3"], lw=1.8, label="Nearest 3"),
    ]
    fig.legend(handles=legend_handles, loc="upper left", bbox_to_anchor=(0.04, 0.912), ncol=4, frameon=False, fontsize=9)
    fig.savefig(out_dir / "cross_city_nearest_neighbors.png", bbox_inches="tight")
    fig.savefig(out_dir / "cross_city_nearest_neighbors.svg", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--embeddings", default="runs/transfer_eval/transfer_embeddings_5k_city.npz")
    ap.add_argument("--metadata", default="runs/transfer_eval/transfer_embeddings_5k_city_meta.parquet")
    ap.add_argument("--corpus", default="data/transfer/transfer_corpus_50k_city.parquet")
    ap.add_argument("--out-dir", default="runs/transfer_eval/nearest_neighbors")
    ap.add_argument("--cities", nargs="+", default=TARGET_CITIES)
    ap.add_argument("--per-city", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    use_chart_theme()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    emb = np.load(args.embeddings)["embeddings"].astype(np.float32)
    meta = load_joined_metadata(Path(args.metadata), Path(args.corpus))
    cases = choose_cases(emb, meta, args.cities, args.per_city, args.seed)
    summary, long = build_case_tables(cases, emb, meta)
    summary.to_csv(out_dir / "cross_city_neighbor_cases.csv", index=False)
    long.to_csv(out_dir / "cross_city_neighbor_matches.csv", index=False)
    plot_cases(summary, long, meta, out_dir)

    print(f"[done] wrote {out_dir / 'cross_city_nearest_neighbors.png'}")
    print(f"[done] wrote {out_dir / 'cross_city_nearest_neighbors.svg'}")
    print(f"[done] wrote {out_dir / 'cross_city_neighbor_cases.csv'}")
    print(f"[done] wrote {out_dir / 'cross_city_neighbor_matches.csv'}")
    print(long[long["role"] == "neighbor"].groupby("city_label")["cosine_to_query"].agg(["count", "mean", "max"]).sort_values("count", ascending=False).to_string(float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()

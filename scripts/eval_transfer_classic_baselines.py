#!/usr/bin/env python
"""Classic descriptor diagnostics on the 15-city transfer corpus.

This complements the Polygon-SSL transfer embedding analysis by asking whether
Fourier/geometry/turning descriptors produce similar city-center structures.
It writes a compact set of CSV summaries only; no existing experiment files are
modified.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import shapely
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from scripts.eval_classic_shape_baselines import feature_matrix

_EPS = 1e-12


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


def choose_rows(df: pd.DataFrame, max_per_city: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    parts = []
    for _, sub in df.groupby("source_city", sort=True):
        if len(sub) > max_per_city:
            idx = rng.choice(sub.index.to_numpy(), max_per_city, replace=False)
            sub = sub.loc[np.sort(idx)]
        parts.append(sub)
    return pd.concat(parts, ignore_index=True)


def normalize_features(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    z = StandardScaler().fit_transform(x)
    return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), _EPS)


def centroid_table(z: np.ndarray, meta: pd.DataFrame, descriptor: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    centroids = []
    labels = []
    for city, sub in meta.groupby("source_city", sort=True):
        idx = sub.index.to_numpy()
        c = z[idx].mean(axis=0)
        c = c / max(np.linalg.norm(c), _EPS)
        centroids.append(c)
        labels.append(pretty_city(city))
        rows.append(
            {
                "descriptor": descriptor,
                "source_city": city,
                "city": pretty_city(city),
                "source_region": sub["source_region"].iloc[0],
                "macro_region": sub["macro_region"].iloc[0],
                "n": len(sub),
            }
        )
    C = np.vstack(centroids)
    sim = C @ C.T
    sim_df = pd.DataFrame(sim, index=labels, columns=labels)

    nearest = []
    for i, row in enumerate(rows):
        order = [j for j in np.argsort(-sim[i]) if j != i][:3]
        nearest.append(
            {
                **row,
                "nearest_1": labels[order[0]],
                "nearest_1_cosine": float(sim[i, order[0]]),
                "nearest_2": labels[order[1]],
                "nearest_2_cosine": float(sim[i, order[1]]),
                "nearest_3": labels[order[2]],
                "nearest_3_cosine": float(sim[i, order[2]]),
            }
        )
    return pd.DataFrame(nearest), sim_df


def pca_table(z: np.ndarray, meta: pd.DataFrame, descriptor: str) -> pd.DataFrame:
    pca = PCA(n_components=2, random_state=42)
    xy = pca.fit_transform(z)
    out = meta[
        [
            "source_city",
            "source_region",
            "macro_region",
            "area",
            "nverts",
            "source_fid",
        ]
    ].copy()
    out.insert(0, "descriptor", descriptor)
    out["city_label"] = out["source_city"].map(pretty_city)
    out["pc1"] = xy[:, 0]
    out["pc2"] = xy[:, 1]
    out["pca_var1"] = pca.explained_variance_ratio_[0]
    out["pca_var2"] = pca.explained_variance_ratio_[1]
    return out


def diagnostics(z: np.ndarray, meta: pd.DataFrame, descriptor: str, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = min(15000, len(meta))
    idx = np.sort(rng.choice(np.arange(len(meta)), n, replace=False))
    rows = []
    for col in ["source_city", "source_region", "macro_region"]:
        labels = meta[col].iloc[idx].to_numpy()
        rows.append(
            {
                "descriptor": descriptor,
                "label": col,
                "n_sample": n,
                "n_groups": int(pd.Series(labels).nunique()),
                "silhouette_cosine": float(silhouette_score(z[idx], labels, metric="cosine")),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default="data/transfer/transfer_corpus_50k_city.parquet")
    ap.add_argument("--out-dir", default="runs/ijgis_next/transfer_classic")
    ap.add_argument("--max-per-city", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--descriptors", nargs="+", default=["geom", "fourier", "turning", "all"])
    ap.add_argument("--fourier-points", type=int, default=128)
    ap.add_argument("--fourier-keep", type=int, default=16)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.input)
    df = choose_rows(df, max_per_city=args.max_per_city, seed=args.seed)
    df = df.assign(macro_region=df["source_region"].map(macro_region))
    geoms = [shapely.from_wkb(x) for x in df["geometry"].to_list()]
    meta_cols = [
        "source_city",
        "source_region",
        "macro_region",
        "area",
        "nverts",
        "source_fid",
    ]
    meta = df[meta_cols].reset_index(drop=True)
    print(f"[data] selected {len(meta):,} rows from {args.input}")

    all_pca = []
    all_nearest = []
    all_diag = []
    for descriptor in args.descriptors:
        print(f"[descriptor] {descriptor}")
        x = feature_matrix(
            geoms,
            descriptor=descriptor,
            fourier_points=args.fourier_points,
            fourier_keep=args.fourier_keep,
        )
        z = normalize_features(x)
        pca_df = pca_table(z, meta, descriptor)
        nearest_df, sim_df = centroid_table(z, meta, descriptor)
        diag_df = diagnostics(z, meta, descriptor, seed=args.seed)

        pca_df.to_csv(out_dir / f"{descriptor}_pca2.csv", index=False)
        nearest_df.to_csv(out_dir / f"{descriptor}_city_nearest_centroids.csv", index=False)
        sim_df.to_csv(out_dir / f"{descriptor}_city_centroid_similarity_matrix.csv")
        diag_df.to_csv(out_dir / f"{descriptor}_cluster_diagnostics.csv", index=False)
        all_pca.append(pca_df)
        all_nearest.append(nearest_df)
        all_diag.append(diag_df)

    pd.concat(all_pca, ignore_index=True).to_csv(out_dir / "classic_transfer_pca2.csv", index=False)
    pd.concat(all_nearest, ignore_index=True).to_csv(out_dir / "classic_transfer_city_nearest_centroids.csv", index=False)
    pd.concat(all_diag, ignore_index=True).to_csv(out_dir / "classic_transfer_cluster_diagnostics.csv", index=False)
    print(f"[done] wrote summaries to {out_dir}")


if __name__ == "__main__":
    main()

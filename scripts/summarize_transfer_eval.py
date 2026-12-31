#!/usr/bin/env python
"""Summarize transfer invariance metrics and create a 2D embedding projection."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metrics", required=True, help="transfer invariance CSV")
    ap.add_argument("--embeddings", required=True, help=".npz from export_transfer_embeddings.py")
    ap.add_argument("--metadata", required=True, help="metadata parquet aligned with embeddings")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics = pd.read_csv(args.metrics)
    by_transform = (
        metrics.groupby("transform")[["cos_mean", "cos_std", "cos_min", "recall_at_1", "recall_at_5", "median_rank"]]
        .mean()
        .reset_index()
    )
    by_city = metrics.pivot_table(
        index=["city", "region"],
        columns="transform",
        values=["cos_mean", "recall_at_1", "recall_at_5"],
    )
    by_city.columns = [f"{metric}_{transform}" for metric, transform in by_city.columns]
    by_city = by_city.reset_index()

    by_transform.to_csv(out_dir / "invariance_by_transform.csv", index=False)
    by_city.to_csv(out_dir / "invariance_by_city.csv", index=False)

    emb = np.load(args.embeddings)["embeddings"]
    meta = pd.read_parquet(args.metadata)
    xy = PCA(n_components=2, random_state=42).fit_transform(emb)
    proj = meta.copy()
    proj["pc1"] = xy[:, 0].astype(np.float32)
    proj["pc2"] = xy[:, 1].astype(np.float32)
    proj.to_parquet(out_dir / "transfer_embedding_pca2.parquet", index=False)
    proj[["source_city", "source_region", "area", "nverts", "pc1", "pc2"]].to_csv(
        out_dir / "transfer_embedding_pca2.csv", index=False
    )

    print("[done] wrote")
    print(f"  {out_dir / 'invariance_by_transform.csv'}")
    print(f"  {out_dir / 'invariance_by_city.csv'}")
    print(f"  {out_dir / 'transfer_embedding_pca2.parquet'}")
    print(by_transform.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()

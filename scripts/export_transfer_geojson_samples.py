#!/usr/bin/env python
"""Export small lon/lat GeoJSON samples from the transfer corpus for mapping."""

from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely


def sample_rows(df: pd.DataFrame, per_city: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    parts = []
    for _, sub in df.groupby("source_city", sort=True):
        if len(sub) > per_city:
            idx = rng.choice(sub.index.to_numpy(), per_city, replace=False)
            sub = sub.loc[np.sort(idx)]
        parts.append(sub)
    return pd.concat(parts, ignore_index=True)


def to_wgs84(df: pd.DataFrame) -> gpd.GeoDataFrame:
    df = df.copy()
    df["geometry"] = shapely.from_wkb(df["geometry"].to_numpy())
    parts = []
    for epsg, sub in df.groupby("utm_epsg", sort=False):
        gdf = gpd.GeoDataFrame(sub, geometry="geometry", crs=f"EPSG:{int(epsg)}")
        parts.append(gdf.to_crs("EPSG:4326"))
    return gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs="EPSG:4326")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="transfer corpus parquet")
    ap.add_argument("--output", required=True, help="output GeoJSON")
    ap.add_argument("--per-city", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_parquet(args.input)
    df = sample_rows(df, args.per_city, args.seed)
    gdf = to_wgs84(df)
    keep = [
        "source_city",
        "source_region",
        "source_fid",
        "osm_id",
        "area",
        "nverts",
        "bucket",
        "geometry",
    ]
    gdf = gdf[[c for c in keep if c in gdf.columns]]
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(args.output, driver="GeoJSON")
    print(f"[done] wrote {args.output}: {len(gdf):,} features")


if __name__ == "__main__":
    main()

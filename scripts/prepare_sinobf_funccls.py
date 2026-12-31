#!/usr/bin/env python
"""Prepare a balanced SinoBF-1 building-function classification corpus.

SinoBF-1 ships one shapefile per city (EPSG:4326) with a ``Function`` field
labelled per GB/T 50841-2013. This script:

  * reads a set of city shapefiles,
  * keeps a configurable set of function classes (drops ``Unknown`` noise and
    ultra-rare classes by default),
  * takes the largest polygon part, projects each polygon to its local UTM zone
    (geometry must be metric before tokenization), filters by area / vertex count,
  * balances classes with a per-class cap,
  * writes a GeoParquet (WKB geometry) + a cached stratified 60/20/20 split.

Output columns: geometry (WKB, local-UTM), label (str), label_idx (int),
city (str), area (m^2), nverts, utm_epsg.

This is the Method-B cross-region downstream task: the encoder is pretrained on
European OSM, evaluated here on real, irregular Chinese building footprints whose
size correlates with function -- the adversarial test for the "log(area) is a
shortcut" finding.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.prepare_pretrain_data import largest_polygon, utm_epsg

DEFAULT_CLASSES = [
    "Residential",
    "Commercial",
    "Educational",
    "Sport and art",
    "Industrial",
]


def city_name(path: str) -> str:
    return Path(path).name.replace("_SinoBF-1.shp", "")


def process_city(
    path: str,
    keep: set[str],
    presample_cap: int,
    min_area: float,
    min_vertices: int,
    max_vertices: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    gdf = gpd.read_file(path)[["Function", "geometry"]]
    gdf = gdf[gdf["Function"].isin(keep)].reset_index(drop=True)
    if len(gdf) == 0:
        return pd.DataFrame()
    # Pre-sample big classes before the (costly) projection step.
    parts = []
    for cls, sub in gdf.groupby("Function", sort=True):
        if len(sub) > presample_cap:
            sub = sub.iloc[rng.choice(len(sub), presample_cap, replace=False)]
        parts.append(sub)
    gdf = pd.concat(parts).reset_index(drop=True)

    geoms = [largest_polygon(shapely.force_2d(g)) for g in gdf.geometry.values]
    ok = [g is not None for g in geoms]
    gdf = gdf.loc[ok].reset_index(drop=True)
    gdf = gpd.GeoDataFrame(
        {"Function": gdf["Function"].values}, geometry=[g for g in geoms if g is not None], crs="EPSG:4326"
    )
    cent = gdf.geometry.representative_point()
    gdf["epsg"] = [utm_epsg(x, y) for x, y in zip(cent.x, cent.y)]

    out = []
    for epsg, sub in gdf.groupby("epsg", sort=False):
        sub = sub.to_crs(epsg=int(epsg))
        area = sub.geometry.area.to_numpy()
        nverts = np.array([len(g.exterior.coords) - 1 for g in sub.geometry.values])
        mask = (area >= min_area) & (nverts >= min_vertices) & (nverts <= max_vertices)
        sub = sub.loc[mask]
        if len(sub) == 0:
            continue
        out.append(
            pd.DataFrame(
                {
                    "geometry": shapely.to_wkb(sub.geometry.values),
                    "label": sub["Function"].values,
                    "area": area[mask].astype(np.float32),
                    "nverts": nverts[mask].astype(np.int32),
                    "utm_epsg": np.int32(epsg),
                }
            )
        )
    if not out:
        return pd.DataFrame()
    df = pd.concat(out, ignore_index=True)
    df["city"] = city_name(path)
    return df


def stratified_split(labels: np.ndarray, seed: int) -> dict[str, list[int]]:
    rng = np.random.default_rng(seed)
    train, val, test = [], [], []
    for cls in np.unique(labels):
        idx = np.where(labels == cls)[0]
        rng.shuffle(idx)
        n = len(idx)
        n_tr, n_va = int(0.6 * n), int(0.2 * n)
        train += idx[:n_tr].tolist()
        val += idx[n_tr : n_tr + n_va].tolist()
        test += idx[n_tr + n_va :].tolist()
    return {
        "train": sorted(train),
        "val": sorted(val),
        "test": sorted(test),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", default="data/downstream/sinobf_funccls/raw_cities")
    ap.add_argument("--output", default="data/downstream/sinobf_funccls/sinobf_funccls_corpus.parquet")
    ap.add_argument("--split-out", default="data/downstream/sinobf_funccls/split_seed42.json")
    ap.add_argument("--classes", nargs="*", default=DEFAULT_CLASSES)
    ap.add_argument("--per-class-cap", type=int, default=3000)
    ap.add_argument("--presample-cap", type=int, default=6000, help="per-city per-class cap before projection")
    ap.add_argument("--min-area", type=float, default=10.0)
    ap.add_argument("--min-vertices", type=int, default=4)
    ap.add_argument("--max-vertices", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    keep = set(args.classes)
    files = sorted(glob.glob(str(Path(args.input_dir) / "*.shp")))
    print(f"found {len(files)} city shapefiles; keeping classes: {sorted(keep)}")

    frames = []
    for f in files:
        df = process_city(
            f, keep, args.presample_cap, args.min_area, args.min_vertices, args.max_vertices, args.seed
        )
        if len(df):
            frames.append(df)
            print(f"  {city_name(f):40s} kept {len(df):>7d}")
    full = pd.concat(frames, ignore_index=True)

    # Balance: floor every class to a common size = min(cap, smallest class count).
    rng = np.random.default_rng(args.seed)
    counts = full.groupby("label").size()
    target = min(args.per_class_cap, int(counts.min()))
    print(f"\nper-class counts before balancing:\n{counts.to_string()}")
    print(f"balancing every class to {target} (bottleneck class = {counts.idxmin()})")
    parts = []
    for cls, sub in full.groupby("label", sort=True):
        sub = sub.iloc[rng.choice(len(sub), target, replace=False)]
        parts.append(sub)
    bal = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

    classes = sorted(bal["label"].unique())
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    bal["label_idx"] = bal["label"].map(cls_to_idx).astype(np.int32)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    bal.to_parquet(args.output, index=False)

    split = stratified_split(bal["label_idx"].to_numpy(), args.seed)
    Path(args.split_out).write_text(
        json.dumps({"classes": classes, "cls_to_idx": cls_to_idx, **split}), encoding="utf-8"
    )

    print(f"\nwrote {len(bal)} polygons -> {args.output}")
    print("class distribution (balanced corpus):")
    print(bal["label"].value_counts().to_string())
    print(f"\nsplit sizes: train={len(split['train'])} val={len(split['val'])} test={len(split['test'])}")
    print(f"split -> {args.split_out}")
    print("\nper-class median area (m^2) — confirms size<->function signal:")
    print(bal.groupby("label")["area"].median().round(1).sort_values(ascending=False).to_string())


if __name__ == "__main__":
    main()

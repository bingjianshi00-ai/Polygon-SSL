#!/usr/bin/env python
"""Clean and sample city-level transfer building footprints.

This script converts the city GeoPackages produced by
scripts/data/04_download_transfer_city_samples.sh into a single parquet that is compatible
with the pretrained polygon encoder. Sampling is capped per city so large
cities do not swamp smaller transfer domains.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from scripts.prepare_pretrain_data import _clean_project_frame, _sample_final


def city_id_from_path(path: str) -> str:
    name = Path(path).stem
    for suffix in ("_buildings", "-buildings"):
        name = name.replace(suffix, "")
    return name.replace("-", "_")


def region_from_city(city: str) -> str:
    if city == "singapore":
        return "singapore"
    return city.split("_", 1)[0]


def sample_city(path: str, args, rng: np.random.Generator) -> pd.DataFrame:
    import pyogrio

    city = city_id_from_path(path)
    region = region_from_city(city)
    layer = args.layer
    if layer is None:
        layers = pyogrio.list_layers(path)
        if len(layers) != 1:
            raise ValueError(f"{path} has {len(layers)} layers; pass --layer explicitly")
        layer = str(layers[0][0])
    info = pyogrio.read_info(path, layer=layer)
    n_features = int(info["features"])
    fields = set(info["fields"])
    read_columns = ["osm_id"] if "osm_id" in fields else []
    sample_prob = min(
        1.0,
        (args.per_city * args.candidate_factor) / max(n_features, 1),
    )

    print(f"[city] {city}: {n_features:,} raw features, candidate p={sample_prob:.4f}")
    parts = []
    progress = tqdm(total=n_features, desc=city, unit="feat", dynamic_ncols=True)
    for offset in range(0, n_features, args.chunk_size):
        n_chunk = min(args.chunk_size, n_features - offset)
        gdf = pyogrio.read_dataframe(
                path,
                layer=layer,
            columns=read_columns,
            skip_features=offset,
            max_features=n_chunk,
            on_invalid="warn",
            fid_as_index=True,
        )
        progress.update(len(gdf))
        if len(gdf) == 0:
            continue
        gdf["source_fid"] = gdf.index.to_numpy(dtype=np.int64)
        if sample_prob < 1.0:
            mask = rng.random(len(gdf)) < sample_prob
            if not mask.any():
                continue
            gdf = gdf.loc[mask].reset_index(drop=True)
        gdf["source_file"] = Path(path).name
        gdf["source_country"] = city
        part = _clean_project_frame(
            gdf,
            min_area=args.min_area,
            min_vertices=args.min_vertices,
            max_vertices=args.max_vertices,
        )
        if len(part):
            part["source_city"] = city
            part["source_region"] = region
            parts.append(part)
    progress.close()

    if not parts:
        print(f"  [warn] {city}: no valid candidates")
        return pd.DataFrame()

    candidates = pd.concat(parts, ignore_index=True)
    print(f"  [clean] {city}: {len(candidates):,} candidate polygons")
    sampled = _sample_final(candidates, args.per_city, rng)
    sampled["source_city"] = city
    sampled["source_region"] = region
    print(f"  [sample] {city}: {len(sampled):,} polygons kept")
    return sampled


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", nargs="+", required=True, help="city building GeoPackage files")
    ap.add_argument("--output", required=True, help="output transfer parquet")
    ap.add_argument("--layer", default=None)
    ap.add_argument("--per-city", type=int, default=50_000)
    ap.add_argument("--min-area", type=float, default=10.0)
    ap.add_argument("--min-vertices", type=int, default=4)
    ap.add_argument("--max-vertices", type=int, default=500)
    ap.add_argument("--chunk-size", type=int, default=300_000)
    ap.add_argument("--candidate-factor", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    frames = []
    for path in sorted(args.input):
        frames.append(sample_city(path, args, rng))
    out = pd.concat([f for f in frames if len(f)], ignore_index=True)
    if "bucket" not in out.columns:
        out = _sample_final(out, len(out), rng)
    preferred = [
        "geometry",
        "area",
        "nverts",
        "utm_epsg",
        "osm_id",
        "source_fid",
        "source_file",
        "source_country",
        "source_city",
        "source_region",
        "bucket",
    ]
    out = out[[c for c in preferred if c in out.columns]]
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.output, index=False)
    print(f"[done] wrote {args.output}: {len(out):,} rows")
    print(out.groupby("source_city").size().sort_index().to_string())


if __name__ == "__main__":
    main()

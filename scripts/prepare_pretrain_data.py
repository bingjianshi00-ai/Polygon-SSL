#!/usr/bin/env python
"""Build the pretraining corpus: clean OSM/Overture building footprints and
stratified-sample them into a single parquet of UTM-projected polygons.

Cleaning rules (paper implementation details):
  * make_valid on invalid geometries, explode multipolygons, keep largest part
  * project each footprint to its local UTM zone before any metric computation
  * drop area < min-area (m^2), vertex count outside [min-vertices, max-vertices]

Stratified sampling: buckets = vertex-count bin x area quartile, equal quota
per bucket (shortfall redistributed), so the corpus is not swamped by
4-vertex rectangles.

Usage:
  python scripts/prepare_pretrain_data.py \
      --input data/buildings_eu.parquet --output data/pretrain/eu_2m.parquet \
      --target-n 2000000
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.validation import make_valid
from tqdm.auto import tqdm

VERTEX_BINS = [4, 6, 10, 20, 50, 501]  # right-open bins on vertex count
BASE_COLUMNS = ["geometry", "area", "nverts", "utm_epsg"]
META_COLUMNS = ["osm_id", "source_fid", "source_file", "source_country"]


def read_buildings(path: str, geometry_column: str, layer: str | None) -> gpd.GeoDataFrame:
    p = Path(path)
    if p.suffix == ".parquet":
        try:
            return gpd.read_parquet(path)
        except Exception:
            df = pd.read_parquet(path, columns=[geometry_column])
            geom = shapely.from_wkb(df[geometry_column].values)
            return gpd.GeoDataFrame(geometry=geom, crs="EPSG:4326")
    return gpd.read_file(path, layer=layer)


def largest_polygon(geom):
    if geom is None or geom.is_empty:
        return None
    geom = make_valid(geom)
    if geom.geom_type == "Polygon":
        return geom
    if geom.geom_type in ("MultiPolygon", "GeometryCollection"):
        polys = [g for g in getattr(geom, "geoms", []) if g.geom_type == "Polygon"]
        if polys:
            return max(polys, key=lambda g: g.area)
    return None


def utm_epsg(lon: float, lat: float) -> int:
    zone = int(np.clip((lon + 180.0) // 6.0 + 1, 1, 60))
    return (32600 if lat >= 0 else 32700) + zone


def source_country(path: str) -> str:
    name = Path(path).stem
    for suffix in ("_buildings", "-buildings", "-latest"):
        name = name.replace(suffix, "")
    return name.replace("-", "_")


def empty_output_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=BASE_COLUMNS + META_COLUMNS)


def _clean_project_frame(
    gdf: gpd.GeoDataFrame,
    min_area: float,
    min_vertices: int,
    max_vertices: int,
) -> pd.DataFrame:
    if len(gdf) == 0:
        return empty_output_frame()
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    for col in META_COLUMNS:
        if col not in gdf.columns:
            gdf[col] = pd.NA
    gdf = gdf.to_crs("EPSG:4326")[["geometry"] + META_COLUMNS]
    geoms = [largest_polygon(geom) for geom in gdf.geometry.values]
    attrs = gdf[META_COLUMNS].reset_index(drop=True)
    gdf = gpd.GeoDataFrame(attrs, geometry=geoms, crs="EPSG:4326")
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].reset_index(drop=True)
    if len(gdf) == 0:
        return empty_output_frame()

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Geometry is in a geographic CRS.*")
        cent = gdf.geometry.centroid
    gdf["epsg"] = [utm_epsg(x, y) for x, y in zip(cent.x, cent.y)]
    parts = []
    for epsg, sub in gdf.groupby("epsg", sort=False):
        sub = sub.to_crs(epsg=int(epsg))
        sub["area"] = sub.geometry.area
        sub["nverts"] = [len(g.exterior.coords) - 1 for g in sub.geometry.values]
        keep = (
            (sub["area"] >= min_area)
            & (sub["nverts"] >= min_vertices)
            & (sub["nverts"] <= max_vertices)
            & sub.geometry.is_valid
        )
        sub = sub[keep]
        if len(sub):
            parts.append(
                pd.DataFrame(
                    {
                        "geometry": shapely.to_wkb(sub.geometry.values),
                        "area": sub["area"].astype(np.float32).to_numpy(),
                        "nverts": sub["nverts"].astype(np.int32).to_numpy(),
                        "utm_epsg": sub["epsg"].astype(np.int32).to_numpy(),
                        "osm_id": sub["osm_id"].astype("string").to_numpy(),
                        "source_fid": sub["source_fid"].astype(np.int64).to_numpy(),
                        "source_file": sub["source_file"].astype("string").to_numpy(),
                        "source_country": sub["source_country"].astype("string").to_numpy(),
                    }
                )
            )
    if not parts:
        return empty_output_frame()
    return pd.concat(parts, ignore_index=True)


def _sample_final(candidates: pd.DataFrame, target_n: int, rng: np.random.Generator) -> pd.DataFrame:
    if len(candidates) == 0:
        return candidates
    vbin = np.digitize(candidates["nverts"], VERTEX_BINS)
    abin = pd.qcut(candidates["area"], 4, labels=False, duplicates="drop").fillna(0)
    candidates = candidates.copy()
    candidates["bucket"] = (vbin * 10 + np.asarray(abin, dtype=int)).astype(np.int32)

    if len(candidates) <= target_n:
        return candidates.reset_index(drop=True)

    buckets = candidates.groupby("bucket").indices
    quota = target_n // len(buckets)
    chosen, leftovers = [], []
    for _, idx in sorted(buckets.items()):
        idx = np.asarray(idx)
        rng.shuffle(idx)
        chosen.append(idx[:quota])
        leftovers.append(idx[quota:])
    chosen = np.concatenate(chosen)
    shortfall = target_n - len(chosen)
    if shortfall > 0:
        pool = np.concatenate([lv for lv in leftovers if len(lv)])
        rng.shuffle(pool)
        chosen = np.concatenate([chosen, pool[:shortfall]])
    return candidates.iloc[np.sort(chosen)].reset_index(drop=True)


def prepare_streaming(args, rng: np.random.Generator) -> pd.DataFrame:
    import pyogrio

    infos = []
    total_raw = 0
    for path in args.input:
        info = pyogrio.read_info(path, layer=args.layer)
        n = int(info["features"])
        available_fields = set(info["fields"])
        read_columns = ["osm_id"] if "osm_id" in available_fields else []
        infos.append((path, n, read_columns))
        total_raw += n
    sample_prob = min(1.0, (args.target_n * args.candidate_factor) / max(total_raw, 1))
    print(f"[stream] {total_raw:,} raw features")
    print(f"[stream] candidate sample probability={sample_prob:.4f}")

    candidate_parts = []
    total_candidates = 0
    for path, n_features, read_columns in infos:
        print(f"[read] {path} ({n_features:,} features)")
        file_candidates = 0
        progress = tqdm(total=n_features, desc=Path(path).name, unit="feat", dynamic_ncols=True)
        for offset in range(0, n_features, args.chunk_size):
            n_chunk = min(args.chunk_size, n_features - offset)
            gdf = pyogrio.read_dataframe(
                path,
                layer=args.layer,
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
            gdf["source_country"] = source_country(path)
            part = _clean_project_frame(
                gdf,
                min_area=args.min_area,
                min_vertices=args.min_vertices,
                max_vertices=args.max_vertices,
            )
            if len(part):
                candidate_parts.append(part)
                file_candidates += len(part)
                total_candidates += len(part)
        progress.close()
        print(f"  [candidates] {file_candidates:,} kept from {Path(path).name}")

    if not candidate_parts:
        return empty_output_frame().assign(bucket=pd.Series(dtype=np.int32))
    candidates = pd.concat(candidate_parts, ignore_index=True)
    print(f"[clean] {len(candidates):,} candidate polygons after filters")
    return _sample_final(candidates, args.target_n, rng)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", nargs="+", required=True, help="building footprint file(s)")
    ap.add_argument("--output", required=True, help="output parquet path")
    ap.add_argument("--geometry-column", default="geometry")
    ap.add_argument("--layer", default=None, help="layer name for gpkg/gdb inputs")
    ap.add_argument("--target-n", type=int, default=2_000_000)
    ap.add_argument("--min-area", type=float, default=10.0)
    ap.add_argument("--min-vertices", type=int, default=4)
    ap.add_argument("--max-vertices", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--chunk-size", type=int, default=500_000)
    ap.add_argument(
        "--candidate-factor",
        type=float,
        default=4.0,
        help="raw oversampling multiplier before final stratified sampling",
    )
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    suffixes = {Path(path).suffix.lower() for path in args.input}
    use_streaming = args.layer is not None and suffixes <= {".gpkg"}
    if use_streaming:
        sampled = prepare_streaming(args, rng)
        print(f"[sample] {len(sampled):,} polygons kept")
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        sampled.to_parquet(args.output, index=False)
        print(f"[done] wrote {args.output}")
        return

    # Convert each local UTM group to WKB before joining different CRSs.
    frames = []
    for path in args.input:
        print(f"[read] {path}")
        gdf = read_buildings(path, args.geometry_column, args.layer)
        if gdf.crs is None:
            print("  warning: missing CRS, assuming EPSG:4326")
        gdf["source_file"] = Path(path).name
        gdf["source_country"] = source_country(path)
        gdf["source_fid"] = np.arange(len(gdf), dtype=np.int64)
        part = _clean_project_frame(gdf, args.min_area, args.min_vertices, args.max_vertices)
        if len(part):
            frames.append(part)
    if not frames:
        raise ValueError("No valid footprints after cleaning")
    out = _sample_final(pd.concat(frames, ignore_index=True), args.target_n, rng)
    print(f"[sample] {len(out):,} polygons kept")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.output, index=False)
    print(f"[done] wrote {args.output}")


if __name__ == "__main__":
    main()

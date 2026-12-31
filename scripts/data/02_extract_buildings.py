#!/usr/bin/env python
"""Extract building polygons from OSM PBF files using pyrosm.

Replaces the bash-based scripts/data/02_extract_buildings.sh pipeline (osmium + ogr2ogr
not required). Reads one or more .osm.pbf files, filters building=* polygons,
removes obviously degenerate geometries, saves one GeoParquet per input file.

Usage:
  python scripts/data/02_extract_buildings.py                           # auto-scan data/raw/osm/
  python scripts/data/02_extract_buildings.py --input data/raw/osm/germany-latest.osm.pbf
  python scripts/data/02_extract_buildings.py --out-dir data/processed/buildings

Output: data/processed/buildings/<country>_buildings.parquet
         geometry column stores WKB bytes (consistent with prepare_pretrain_data.py)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
import time

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.validation import make_valid
from tqdm.auto import tqdm


def pbf_to_buildings_parquet(
    pbf_path: Path,
    out_path: Path,
    min_area_deg2: float = 1e-10,
    min_vertices: int = 4,
    max_vertices: int = 1000,
) -> int:
    """Extract buildings from one PBF, save parquet, return record count."""
    try:
        import pyrosm
    except ImportError:
        sys.exit("pyrosm not installed: pip install pyrosm fiona")

    step_bar = tqdm(
        total=5,
        desc=pbf_path.name,
        unit="step",
        leave=False,
        dynamic_ncols=True,
    )
    print(f"\n[{pbf_path.name}] loading OSM data (this takes a few minutes for large files)...")
    t0 = time.time()
    try:
        osm = pyrosm.OSM(str(pbf_path))
        step_bar.update(1)

        print(f"[{pbf_path.name}] extracting buildings...")
        gdf = osm.get_buildings()
        step_bar.update(1)
        if gdf is None or len(gdf) == 0:
            print(f"[{pbf_path.name}] no buildings found, skipping")
            return 0
        print(f"[{pbf_path.name}] {len(gdf)} raw building geometries  ({time.time()-t0:.0f}s)")

        # Keep only polygon geometries (buildings that are closed ways/relations)
        gdf = gdf[gdf.geometry.notna()].copy()
        gdf = gdf[gdf.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].reset_index(drop=True)
        step_bar.update(1)

        # Repair and explode multipolygons (keep the largest part)
        def largest_polygon(geom):
            geom = make_valid(geom)
            if geom.geom_type == "Polygon":
                return geom if not geom.is_empty else None
            polys = [g for g in getattr(geom, "geoms", []) if g.geom_type == "Polygon" and not g.is_empty]
            return max(polys, key=lambda g: g.area) if polys else None

        print(f"[{pbf_path.name}] repairing and filtering...")
        geometries = tqdm(
            gdf.geometry,
            desc=f"{pbf_path.stem}: repair",
            unit="geom",
            leave=False,
            dynamic_ncols=True,
        )
        gdf["geometry"] = [largest_polygon(geom) for geom in geometries]
        gdf = gdf[gdf.geometry.notna()].reset_index(drop=True)

        nverts = tqdm(
            gdf.geometry,
            desc=f"{pbf_path.stem}: vertices",
            unit="geom",
            leave=False,
            dynamic_ncols=True,
        )
        gdf["_nverts"] = [len(g.exterior.coords) - 1 for g in nverts]
        gdf["_area"] = gdf.geometry.area
        mask = (
            (gdf["_nverts"] >= min_vertices)
            & (gdf["_nverts"] <= max_vertices)
            & (gdf["_area"] >= min_area_deg2)
            & gdf.geometry.is_valid
        )
        gdf = gdf[mask].reset_index(drop=True)
        step_bar.update(1)
        print(f"[{pbf_path.name}] {len(gdf)} buildings after geometry filter")

        # Save minimal parquet: WKB geometry + osm_id
        keep_cols = ["osm_id"] if "osm_id" in gdf.columns else []
        wkb_iter = tqdm(
            gdf.geometry.values,
            desc=f"{pbf_path.stem}: WKB",
            unit="geom",
            leave=False,
            dynamic_ncols=True,
        )
        out_df = pd.DataFrame({
            "geometry": [shapely.to_wkb(geom) for geom in wkb_iter],
            **{c: gdf[c] for c in keep_cols},
        })
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_parquet(str(out_path), index=False)
        step_bar.update(1)
        size_mb = out_path.stat().st_size / 1e6
        print(f"[{pbf_path.name}] -> {out_path} ({size_mb:.0f} MB, {len(out_df)} rows, {time.time()-t0:.0f}s total)")
        return len(out_df)
    finally:
        step_bar.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", nargs="*", default=None, help="PBF file(s); default: auto-scan data/raw/osm/")
    ap.add_argument("--out-dir", default="data/processed/buildings")
    ap.add_argument("--min-vertices", type=int, default=4)
    ap.add_argument("--max-vertices", type=int, default=1000)
    args = ap.parse_args()

    raw_dir = Path("data/raw/osm")
    if args.input:
        pbf_files = [Path(p) for p in args.input]
    else:
        pbf_files = sorted(raw_dir.glob("*.osm.pbf"))
        # Exclude the filtered intermediate files if any
        pbf_files = [p for p in pbf_files if "buildings" not in p.name]

    if not pbf_files:
        sys.exit(f"No PBF files found in {raw_dir}. Pass --input explicitly.")

    out_dir = Path(args.out_dir)
    total = 0
    for pbf in tqdm(pbf_files, desc="PBF files", unit="file", dynamic_ncols=True):
        # germany-latest.osm.pbf -> germany_buildings.parquet
        name = pbf.stem.replace("-latest", "").replace("-", "_")
        out_path = out_dir / f"{name}_buildings.parquet"
        if out_path.exists():
            n_existing = len(pd.read_parquet(out_path))
            print(f"[skip] {out_path} already exists ({n_existing} rows)")
            total += n_existing
            continue
        total += pbf_to_buildings_parquet(
            pbf, out_path,
            min_vertices=args.min_vertices,
            max_vertices=args.max_vertices,
        )

    print(f"\n{'='*50}")
    print(f"Total buildings extracted: {total:,}")
    print(f"Output directory: {out_dir}")
    print(f"\nNext step:")
    print(f"  python scripts/prepare_pretrain_data.py \\")
    print(f"      --input {out_dir}/*.parquet \\")
    print(f"      --output data/pretrain/corpus.parquet \\")
    print(f"      --target-n 2000000")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Audit sampling fidelity and token invariance, without training any model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import Polygon

from polygon_ssl.tokenizer.features import boundary_tokens
from polygon_ssl.tokenizer.resample import corner_preserving_resample, prepare_ring, turning_angles
from scripts._sensitivity_training import verify_protocol
from scripts._sensitivity_utils import complexity, file_sha256, read_json
from scripts.eval_transfer_invariance import transform_polygon


def audit_polygon(geom, n, alpha):
    ring = prepare_ring(np.asarray(geom.exterior.coords)[:, :2])
    points = corner_preserving_resample(ring, n, alpha)
    sampled = Polygon(points)
    angles = np.abs(turning_angles(ring))
    ref = ring[angles >= np.deg2rad(30)]
    tolerance = 1e-7 * max(np.sqrt(geom.area), 1.0)
    retained = (np.linalg.norm(ref[:, None] - points[None], axis=2).min(1) <= tolerance).mean() if len(ref) else np.nan
    result = {"n_points": n, "corner_deg": alpha, **complexity(geom),
              "corner_budget_overflow": int((angles >= np.deg2rad(alpha)).sum()) > n,
              "reference_corner_retention": retained, "invalid": not sampled.is_valid or sampled.area <= 0,
              "area_relative_error": abs(sampled.area-geom.area)/max(geom.area, 1e-12),
              "hausdorff_sqrt_area": sampled.boundary.hausdorff_distance(geom.boundary)/np.sqrt(geom.area),
              "iou": sampled.intersection(geom).area/sampled.union(geom).area if sampled.is_valid else np.nan}
    base = boundary_tokens(points)
    for ti, kind in enumerate(("rotate", "reparam", "roll")):
        altered = transform_polygon(geom, kind, np.random.default_rng(700 + ti))
        current = boundary_tokens(corner_preserving_resample(altered.exterior.coords, n, alpha))
        result[f"token_maxdiff_{kind}"] = min(float(np.max(np.abs(base-np.roll(current, k, axis=0)))) for k in range(n))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol", default="runs/ijgis_sensitivity/protocol")
    ap.add_argument("--out-dir", default="runs/ijgis_sensitivity/geometry_audit")
    ap.add_argument("--max-n", type=int, default=10000)
    ap.add_argument("--source", choices=["pretrain", "transfer"], default="pretrain")
    ap.add_argument("--n-points", type=int, nargs="+", default=[16, 32, 64, 128, 256])
    ap.add_argument("--corner-deg", type=float, nargs="+", default=[30.0])
    args = ap.parse_args()
    root = Path(args.protocol)
    protocol = verify_protocol(root)
    source = protocol["corpus" if args.source == "pretrain" else "transfer"]
    if file_sha256(source["path"]) != source["sha256"]:
        raise ValueError("Corpus changed")
    if args.source == "pretrain":
        ids = np.load(root / "pretrain_split.npz")["val"]
    else:
        selections = read_json(root / "transfer_ids.json")
        ids = np.array([idx for city in sorted(selections) for idx in selections[city]], dtype=np.int64)
    ids = np.sort(np.random.default_rng(7).choice(ids, min(args.max_n, len(ids)), replace=False))
    df = pd.read_parquet(source["path"], columns=["geometry"])
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for idx in ids:
        geom = shapely.from_wkb(df.geometry.iloc[idx])
        if geom.geom_type == "MultiPolygon":
            geom = max(geom.geoms, key=lambda g: g.area)
        for n in args.n_points:
            for alpha in args.corner_deg:
                try:
                    row = {"object_index": int(idx), **audit_polygon(geom, n, alpha), "error": ""}
                except (ValueError, shapely.errors.GEOSException) as e:
                    row = {"object_index": int(idx), "n_points": n, "corner_deg": alpha, "error": str(e)}
                rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "geometry_objects.csv", index=False)
    summary = frame.groupby(["n_points", "corner_deg"])
    summary.mean(numeric_only=True).to_csv(out / "geometry_mean.csv")
    continuous = [c for c in frame.select_dtypes(include="number").columns
                  if c not in ("object_index", "n_points", "corner_deg")]
    summary[continuous].quantile(.95).to_csv(out / "geometry_p95.csv")
    summary[continuous].quantile(.99).to_csv(out / "geometry_p99.csv")
    frame.groupby(["n_points", "corner_deg", "complexity"]).mean(numeric_only=True).to_csv(
        out / "geometry_by_complexity.csv")
    summary["error"].apply(lambda x: (x != "").mean()).to_csv(out / "geometry_failure_rate.csv")
    print(f"wrote {len(frame)} object/configuration audits to {out}")


if __name__ == "__main__":
    main()

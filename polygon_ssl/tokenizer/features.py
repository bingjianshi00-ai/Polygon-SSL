"""Intrinsic boundary token features and global shape descriptors.

Boundary token i (similarity-invariant by construction):
  l_i      arclength of edge i divided by total perimeter
  sin/cos of theta_i, the signed turning angle at point i (periodic quantity,
           encoded on the unit circle so no wrap-around discontinuity)
  r_i      distance from point i to the ring centroid, divided by sqrt(area)

Global descriptors carry the *controlled* scale leak (log area) plus
dimensionless shape statistics, injected as a dedicated token so downstream
tasks that need absolute size can use it and the ablation can remove it.
"""

from __future__ import annotations

import numpy as np
from shapely.geometry import Polygon

from polygon_ssl.tokenizer.resample import turning_angles

_EPS = 1e-12


def ring_centroid_area(pts: np.ndarray) -> tuple[np.ndarray, float]:
    """Centroid and area of an open CCW ring via the shoelace formulas."""
    x, y = pts[:, 0], pts[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cross = x * y1 - x1 * y
    area = 0.5 * float(cross.sum())
    denom = 6.0 * area if abs(area) > _EPS else _EPS
    cx = float(((x + x1) * cross).sum()) / denom
    cy = float(((y + y1) * cross).sum()) / denom
    return np.array([cx, cy]), area


def boundary_tokens(pts: np.ndarray, use_radius: bool = True) -> np.ndarray:
    """Token features (N, 3 or 4) for a resampled open CCW ring (N, 2)."""
    e = np.roll(pts, -1, axis=0) - pts
    seg = np.linalg.norm(e, axis=1)
    perim = max(float(seg.sum()), _EPS)
    turn = turning_angles(pts)
    cols = [seg / perim, np.sin(turn), np.cos(turn)]
    if use_radius:
        centroid, area = ring_centroid_area(pts)
        scale = np.sqrt(max(abs(area), _EPS))
        cols.append(np.linalg.norm(pts - centroid, axis=1) / scale)
    return np.stack(cols, axis=1).astype(np.float32)


def global_descriptors(poly: Polygon, n_raw_vertices: int | None = None) -> np.ndarray:
    """Global descriptor vector (6,): [log_area, compactness, rectangularity,
    elongation, convexity, log_vertex_count]."""
    area = poly.area
    perim = poly.length
    if n_raw_vertices is None:
        n_raw_vertices = max(len(poly.exterior.coords) - 1, 3)

    mrr = poly.minimum_rotated_rectangle
    if mrr.geom_type == "Polygon" and mrr.area > _EPS:
        mc = np.asarray(mrr.exterior.coords)
        s1 = float(np.linalg.norm(mc[1] - mc[0]))
        s2 = float(np.linalg.norm(mc[2] - mc[1]))
        elongation = min(s1, s2) / max(s1, s2, _EPS)
        rectangularity = area / mrr.area
    else:
        elongation, rectangularity = 1.0, 1.0

    hull_area = poly.convex_hull.area
    convexity = area / hull_area if hull_area > _EPS else 1.0
    compactness = 4.0 * np.pi * area / max(perim * perim, _EPS)

    return np.array(
        [
            np.log(max(area, 1e-6)),
            compactness,
            rectangularity,
            elongation,
            convexity,
            np.log(float(n_raw_vertices)),
        ],
        dtype=np.float32,
    )

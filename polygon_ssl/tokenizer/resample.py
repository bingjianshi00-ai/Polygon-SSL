"""Corner-preserving equal-arclength resampling of a closed polygon boundary.

Buildings are mostly rectilinear: the corners carry nearly all shape
information, so pure equal-arclength resampling that lets sample points drift
past corners blurs right angles badly. The hybrid scheme used here keeps every
vertex whose absolute turning angle exceeds `corner_deg`, then distributes the
remaining budget along the arcs between consecutive corners proportionally to
arc length (largest-remainder rounding so the total is exact).

The resampled point set is a function of the boundary *geometry* only — it does
not depend on the starting vertex of the input ring nor on collinear vertices
inserted by re-parameterization. Consequently the resulting token sequence of
two similarity-equivalent polygons is equal up to a cyclic shift (the discrete
form of the turning-function equivalence, cf. Arkin et al. 1991).
"""

from __future__ import annotations

import numpy as np

_EPS = 1e-12


def signed_area(pts: np.ndarray) -> float:
    """Shoelace signed area of an open ring (CCW positive)."""
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def prepare_ring(coords) -> np.ndarray:
    """Return a clean open CCW ring (M, 2): no closing duplicate, no zero edges."""
    pts = np.asarray(coords, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"expected (M, 2) coordinates, got {pts.shape}")
    if len(pts) >= 2 and np.linalg.norm(pts[0] - pts[-1]) <= _EPS:
        pts = pts[:-1]
    if len(pts) >= 2:
        keep = np.ones(len(pts), dtype=bool)
        keep[1:] = np.linalg.norm(np.diff(pts, axis=0), axis=1) > _EPS
        pts = pts[keep]
        if len(pts) >= 2 and np.linalg.norm(pts[-1] - pts[0]) <= _EPS:
            pts = pts[:-1]
    if len(pts) < 3:
        raise ValueError("degenerate ring: fewer than 3 distinct vertices")
    if signed_area(pts) < 0:
        pts = pts[::-1].copy()
    return pts


def turning_angles(pts: np.ndarray) -> np.ndarray:
    """Signed exterior turning angle (radians, CCW positive) at each vertex.

    Angle at vertex i is the heading change from edge (i-1 -> i) to edge
    (i -> i+1), wrapped to (-pi, pi]. For a simple CCW ring the angles sum
    to exactly 2*pi.
    """
    e = np.roll(pts, -1, axis=0) - pts
    heading = np.arctan2(e[:, 1], e[:, 0])
    turn = heading - np.roll(heading, 1)
    return (turn + np.pi) % (2.0 * np.pi) - np.pi


def _points_at_arclength(pts: np.ndarray, cum: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Interpolate boundary points at arclength positions s (within [0, perim))."""
    m = len(pts)
    idx = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, m - 1)
    seg_len = cum[idx + 1] - cum[idx]
    t = np.where(seg_len > _EPS, (s - cum[idx]) / np.maximum(seg_len, _EPS), 0.0)
    a = pts[idx]
    b = pts[(idx + 1) % m]
    return a + (b - a) * t[:, None]


def corner_preserving_resample(
    coords,
    n_points: int = 64,
    corner_deg: float = 30.0,
) -> np.ndarray:
    """Resample a closed ring to exactly `n_points` points, keeping sharp corners.

    Returns an open CCW ring (n_points, 2). Corners (|turning angle| >=
    corner_deg) are kept verbatim; if there are more corners than the budget,
    the sharpest `n_points` are kept. Remaining points are spread along the
    arcs between consecutive corners proportionally to arc length.
    """
    pts = prepare_ring(coords)
    e = np.roll(pts, -1, axis=0) - pts
    seg_len = np.linalg.norm(e, axis=1)
    perim = float(seg_len.sum())
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])  # cum[i] = arclength of vertex i

    turn = turning_angles(pts)
    corner_idx = np.where(np.abs(turn) >= np.deg2rad(corner_deg))[0]
    if len(corner_idx) == 0:
        # No sharp corner (near-circular shape): anchor at the most-bent vertex
        # so the sampling stays deterministic under re-parameterization.
        corner_idx = np.array([int(np.argmax(np.abs(turn)))])
    if len(corner_idx) > n_points:
        order = np.argsort(-np.abs(turn[corner_idx]), kind="stable")[:n_points]
        corner_idx = np.sort(corner_idx[order])

    n_fill = n_points - len(corner_idx)
    s_corner = cum[corner_idx]
    arc_len = np.diff(np.concatenate([s_corner, [s_corner[0] + perim]]))

    # Largest-remainder allocation of fill points across arcs.
    quota = n_fill * arc_len / perim
    counts = np.floor(quota).astype(np.int64)
    short = n_fill - int(counts.sum())
    if short > 0:
        frac = quota - counts
        counts[np.argsort(-frac, kind="stable")[:short]] += 1

    samples = []
    for j in range(len(s_corner)):
        samples.append(s_corner[j])
        k = counts[j]
        if k > 0:
            offs = (np.arange(1, k + 1) / (k + 1)) * arc_len[j]
            samples.extend((s_corner[j] + offs).tolist())
    s_all = np.mod(np.asarray(samples, dtype=np.float64), perim)
    return _points_at_arclength(pts, cum, s_all)


def equal_arclength_resample(coords, n_points: int = 64, corner_deg: float = 30.0) -> np.ndarray:
    """Uniform arc positions, sharing the hybrid sampler's first anchor.

    Only the anchor is forced to a vertex. Other samples are spaced at P/N;
    sharp corners are not inserted. Matching the anchor avoids introducing an
    arbitrary coordinate-dependent origin as a second experimental change.
    Symmetric corner ties retain the original sampler's input-order policy.
    """
    if n_points < 3:
        raise ValueError("n_points must be >= 3")
    pts = prepare_ring(coords)
    seg = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    perimeter = float(cum[-1])
    if not np.isfinite(perimeter) or perimeter <= _EPS:
        raise ValueError("Expected a finite nonzero perimeter")
    turn = turning_angles(pts)
    corners = np.flatnonzero(np.abs(turn) >= np.deg2rad(corner_deg))
    if len(corners) == 0:
        corners = np.array([int(np.argmax(np.abs(turn)))])
    if len(corners) > n_points:
        order = np.argsort(-np.abs(turn[corners]), kind="stable")[:n_points]
        corners = np.sort(corners[order])
    positions = (cum[corners[0]] + np.arange(n_points) * (perimeter / n_points)) % perimeter
    return _points_at_arclength(pts, cum, positions)

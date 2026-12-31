"""Geometry, pairing and scoring for the frozen boundary-token experiments."""
from __future__ import annotations

import numpy as np
from shapely.geometry import Polygon
from sklearn.metrics import average_precision_score, f1_score

from polygon_ssl.tokenizer import PolygonTokenizer, TokenizerConfig, boundary_tokens, turning_angles

TOKENIZER = PolygonTokenizer(TokenizerConfig(global_mode="none"))
N = TOKENIZER.config.n_points
WALL, CORNER, SPIKE, IGNORE = 0, 1, 2, -1
INTERIOR, SEAM = 31, 0  # zero-based, equivalent to positions 32 and 1 in the paper
OFFSETS = np.arange(-2, 4)


def sampled_ring(ring, tokenizer=TOKENIZER):
    """Use the project sampler and compute the radial channel in local coordinates."""
    points = tokenizer.sample_boundary(ring)
    tokens = boundary_tokens(points - points.mean(axis=0))
    if not np.isfinite(tokens).all():
        raise ValueError("Non-finite boundary features")
    return points, tokens


def match_vertices(points, vertices):
    """Original vertex index at each sampled point, or -1 for an interpolation."""
    distances = np.linalg.norm(points[:, None, :] - vertices[None, :, :], axis=2)
    nearest = distances.argmin(axis=1)
    return np.where(distances.min(axis=1) <= 1e-5, nearest, -1)


def inject_spikes(ring, rng):
    """Insert triangles before sampling. Return vertex origins, including both bases."""
    edges = np.roll(ring, -1, axis=0) - ring
    lengths = np.linalg.norm(edges, axis=1)
    perimeter = lengths.sum()
    eligible = np.flatnonzero(lengths > .08 * perimeter)
    if not len(eligible):
        raise ValueError("no_long_wall")
    count = min(len(eligible), int(rng.integers(1, 3)))
    selected = rng.choice(eligible, count, replace=False)
    result, origins = [], []
    for i, start in enumerate(ring):
        result.append(start)
        origins.append(i)
        if i not in selected:
            continue
        tangent = edges[i] / lengths[i]
        normal = np.array([-tangent[1], tangent[0]]) * rng.choice([-1, 1])
        mid = start + .5 * edges[i]
        half_width = .5 * rng.uniform(.02, .04) * perimeter
        height = half_width * np.tan(np.deg2rad(rng.uniform(32, 65)) / 2)
        result.extend([mid - half_width * tangent, mid + height * normal,
                       mid + half_width * tangent])
        origins.extend([-1, -2, -1])  # base, apex, base
    damaged = np.asarray(result)
    polygon = Polygon(damaged)
    if not polygon.is_valid or not polygon.exterior.is_ccw or polygon.area <= 0:
        raise ValueError("invalid_injection")
    return damaged, np.asarray(origins)


def spike_example(ring, rng):
    """Labels follow retained vertices. Never assign labels just by index adjacency."""
    damaged, origins = inject_spikes(ring, rng)
    points, tokens = sampled_ring(damaged)
    at = match_vertices(points, damaged)
    source = np.full(N, -3)  # interpolated
    source[at >= 0] = origins[at[at >= 0]]
    labels = np.full(N, IGNORE, dtype=np.int64)
    original_sharp = np.abs(turning_angles(ring)) >= np.deg2rad(TOKENIZER.config.corner_deg)
    original = source >= 0
    labels[original] = np.where(original_sharp[source[original]], CORNER, IGNORE)
    labels[(source == -1) | (source == -2)] = SPIKE
    # Bent interpolations and shallow original corners have ambiguous supervision.
    straight = np.abs(turning_angles(points)) < 1e-6
    labels[straight & (source == -3)] = WALL
    counts = dict(injected=int((origins == -2).sum()), apex_kept=int((source == -2).sum()),
                  bases_kept=int((source == -1).sum()))
    return tokens, labels, counts


def spike_splits(size, seed):
    """All tokens of a building stay together. The small budget is nested."""
    ids = np.random.default_rng(seed).permutation(size)
    train, val, test = np.split(ids, [round(.6 * size), round(.8 * size)])
    if len(train) < 50 or not len(val) or not len(test):
        raise ValueError("Not enough polygons for the 50-building budget")
    return dict(train=train, few=train[:50], val=val, test=test)


def candidate_masks(tokens, labels, seed):
    """Match signed 5-degree bins on held-out data, independently of model scores."""
    angle = np.rad2deg(np.arctan2(tokens[..., 1], tokens[..., 2]))
    high = (np.abs(angle) >= 30) & np.isin(labels, [CORNER, SPIKE])
    matched = np.zeros_like(high)
    rng = np.random.default_rng(seed)
    bins = np.floor(angle / 5)
    for b in np.unique(bins[high]):
        group = high & (bins == b)
        a, c = [np.flatnonzero(group & (labels == label)) for label in (SPIKE, CORNER)]
        k = min(len(a), len(c))
        if k:
            for pool in (a, c):
                matched.flat[rng.choice(pool, k, replace=False)] = True
    return high, matched


def spike_scores(labels, logits, high, matched):
    """Three-way macro-F1 and conditional spike-vs-corner discrimination."""
    valid = labels != IGNORE
    metrics = {"macro_f1": f1_score(labels[valid], logits.argmax(-1)[valid],
                                    labels=[WALL, CORNER, SPIKE], average="macro", zero_division=0)}
    for name, mask in (("high", high), ("matched", matched)):
        truth = labels[mask] == SPIKE
        score = logits[..., SPIKE][mask] - logits[..., CORNER][mask]
        if truth.any() and not truth.all():
            metrics[name + "_ap"] = average_precision_score(truth, score)
            metrics[name + "_f1"] = f1_score(truth, score > 0, zero_division=0)
        else:
            metrics[name + "_ap"] = metrics[name + "_f1"] = np.nan
    return metrics


def seam_example(ring):
    """Select the strongest retained original corner, not an interpolation artifact."""
    points, tokens = sampled_ring(ring)
    original = match_vertices(points, ring)
    angles = np.abs(turning_angles(ring))
    eligible = ((original >= 0) & (angles[original] >= np.pi / 4)
                & (np.abs(turning_angles(points)) >= np.pi / 4))
    if not eligible.any():
        return None
    target = int(np.argmax(np.where(eligible, angles[original], -1)))
    return tokens, target


def place_corner(tokens, targets, position):
    """Roll boundary tokens only, masking identical physical points in both views."""
    n = tokens.shape[1]
    source = (np.arange(n) + targets[:, None] - position) % n
    rolled = tokens[np.arange(len(tokens))[:, None], source]
    mask = np.zeros(source.shape, dtype=bool)
    mask[:, (position + OFFSETS) % n] = True
    return rolled, mask


def angle_deg(values):
    return np.rad2deg(np.arctan2(values[..., 1].astype(np.float64), values[..., 2]))


def angular_error(pred, truth):
    return np.abs((pred - truth + 180.) % 360. - 180.)


def paired_interval(delta, repeats=2000, seed=42):
    """Percentile bootstrap over paired polygons, with bounded working memory."""
    rng = np.random.default_rng(seed)
    means = []
    for start in range(0, repeats, 100):
        draws = rng.choice(delta, size=(min(100, repeats - start), len(delta)))
        means.extend(draws.mean(axis=1))
    return np.percentile(means, [2.5, 97.5])

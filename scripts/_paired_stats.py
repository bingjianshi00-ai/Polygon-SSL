"""Paired inference on saved scores. All tests use a two-sided alternative."""
from __future__ import annotations

import numpy as np


def holm(pvalues):
    """Step-down family-wise adjustment, returned in original order."""
    p = np.asarray(pvalues, dtype=float)
    if p.ndim != 1 or not np.all((0 <= p) & (p <= 1)):
        raise ValueError("Invalid p-values")
    order = p.argsort()
    out = np.empty_like(p)
    out[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return out


def sign_flip(delta, draws, seed):
    """Under joint sign symmetry, flip the whole contribution of each cluster.

    Zeros need no random sign. Include equal-magnitude statistics in both tails.
    """
    x = np.asarray(delta, dtype=float)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all() or draws < 1:
        raise ValueError("Expected finite paired differences and positive draws")
    x = x[x != 0]
    n = len(x)
    threshold = abs(x.sum()) - 1e-12 * np.abs(x).sum()
    exact = n <= 16
    count = 2**n if exact else draws
    rng = np.random.default_rng(seed)
    exceed = 0
    for start in range(0, count, 256):
        stop = min(count, start + 256)
        if exact:
            bits = (np.arange(start, stop)[:, None] >> np.arange(n)) & 1
        else:
            bits = rng.integers(2, size=(stop - start, n), dtype=np.int8)
        statistics = np.einsum("ij,j->i", 2 * bits - 1, x)
        exceed += int(np.count_nonzero(np.abs(statistics) >= threshold))
    p = exceed / count if exact else (exceed + 1) / (count + 1)
    return p, "exact" if exact else "monte_carlo", count


def clustered_scores(a, b, groups, splits):
    """Aggregate repeated test appearances without changing split weights.

    Rows are unique clusters, columns are evaluation splits. Numerators and
    denominators are kept separate for bootstrap replicates of unequal size.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    if (a.ndim != 1 or not a.size or a.shape != b.shape or
            a.shape != np.shape(groups) or a.shape != np.shape(splits) or
            not np.isfinite([a, b]).all()):
        raise ValueError("Invalid paired observations")
    _, g = np.unique(groups, return_inverse=True)
    _, s = np.unique(splits, return_inverse=True)
    n_splits = s.max() + 1
    indices = g * n_splits + s

    def totals(weights):
        return np.bincount(indices, weights, minlength=(g.max()+1)*n_splits).reshape(-1, n_splits)

    sizes = totals(None)
    denominators = sizes.sum(axis=0)
    mean_a = (totals(a).sum(axis=0) / denominators).mean()
    mean_b = (totals(b).sum(axis=0) / denominators).mean()
    diff = totals(a - b)
    contributions = (diff / denominators).mean(axis=1)
    return mean_a, mean_b, contributions, diff, sizes


def bootstrap(diff, sizes, repeats, seed):
    """Resample paired clusters, keeping all splits of a cluster together."""
    rng = np.random.default_rng(seed)
    n = len(diff)
    means = np.empty(repeats)
    simple = diff.shape[1] == 1 and np.all(sizes == 1)
    for start in range(0, repeats, 128):
        block = means[start:start+128]
        indices = rng.integers(n, size=(len(block), n))
        if simple:
            block[:] = diff[:, 0][indices].mean(axis=1)
        else:
            indices += n * np.arange(len(block))[:, None]
            freq = np.bincount(indices.ravel(), minlength=indices.size).reshape(indices.shape)
            denom = freq @ sizes
            if np.any(denom == 0):
                raise ValueError("Bootstrap draw missing a split")
            numer = np.einsum("ij,jk->ik", freq, diff)
            block[:] = (numer / denom).mean(axis=1)
    return np.quantile(means, [.025, .975])


def adjust(frame):
    frame = frame.copy()
    families = frame.groupby("family").p_raw
    frame["family_size"] = families.transform("size")
    frame["p_holm"] = families.transform(holm)
    frame["reject_05"] = frame.p_holm <= .05
    return frame

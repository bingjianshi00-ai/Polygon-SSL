"""Numerical checks for paired statistics on synthetic data."""
from itertools import product

import numpy as np
import pandas as pd
import pytest

from scripts._paired_stats import adjust, bootstrap, clustered_scores, holm, sign_flip


@pytest.mark.parametrize("n,minimum", [(3,.25), (5,.0625), (15,2/32768)])
def test_two_sided_resolution(n, minimum):
    assert sign_flip(np.ones(n), 7, 1) == (minimum, "exact", 2**n)


def test_exact_includes_ties_and_both_tails():
    assert sign_flip([0,0], 9, 7) == (1, "exact", 1)
    assert sign_flip([0,1,-1], 9, 7)[0] == 1
    x = np.array([1,2,3,-1,0,4])
    p = np.mean([abs(np.dot(s, x)) >= abs(x.sum()) for s in product([-1,1], repeat=len(x))])
    assert sign_flip(x, 7, 0)[0] == sign_flip(-x, 7, 0)[0] == p
    with pytest.raises(ValueError):
        sign_flip([1, np.nan], 1, 0)


def test_monte_carlo_is_repeatable_nonzero_and_bounded():
    assert sign_flip(np.ones(100), 999, 42) == (0.001, "monte_carlo", 999)
    x = np.arange(-21,24)
    assert sign_flip(x, 599, 4) == sign_flip(-x, 599, 4)


def test_holm_keeps_family_and_original_order():
    frame = pd.DataFrame(dict(family=["x","y","x","x","x"], p_raw=[.04,.04,.01,.013,.6]))
    result = adjust(frame)
    np.testing.assert_allclose(result.p_holm, [.08,.04,.04,.04,.6])
    assert result.reject_05.tolist() == [False, True, True, True, False]
    with pytest.raises(ValueError):
        holm([np.nan])


def test_split_equal_weighting_and_repeated_id():
    # Cluster 1 recurs in two splits and appears twice in split 42.
    a, b, v, diff, counts = clustered_scores([1, 1, 0, 0, 1], [0, 0, 0, 1, 1],
                                              [1,1,2,1,2], [42,42,42,43,43])
    assert a == pytest.approx((2/3+1/2)/2)
    assert b == pytest.approx(.5)
    assert v.sum() == pytest.approx(a-b)
    np.testing.assert_array_equal(counts, [[2,1],[1,1]])
    np.testing.assert_allclose(v, [1/12, 0])
    # Slow direct resampling of BOTH splits using the same cluster draw.
    rng = np.random.default_rng(4)
    boot = []
    for ids in rng.integers(2, size=(999, 2)):
        boot.append(np.mean(diff[ids].sum(0) / counts[ids].sum(0)))
    np.testing.assert_allclose(bootstrap(diff, counts, 999, 4), np.quantile(boot, [.025,.975]))


def test_bootstrap_matches_original_city_sampling():
    x = np.linspace(-1, 3, 15)
    draws = np.random.default_rng(42).choice(x, size=(2000, len(x)))
    ci = bootstrap(x[:, None], np.ones((15,1)), 2000, 42)
    np.testing.assert_allclose(ci, np.percentile(draws.mean(axis=1), [2.5,97.5]))

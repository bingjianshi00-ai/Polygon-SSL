"""Regression checks for inductive city vocabularies and fixed-class scoring."""
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Polygon
from threadpoolctl import threadpool_limits

from scripts.capitals.eval_capital_transfer import city_folds, fit_vocabulary, score, stable_tokens
from scripts.eval_city_transfer import features


def test_capital_tokens_match_corrected_table4():
    ring = np.array([[0., 0.], [6., .1], [6., 3.], [2., 3.], [2., 5.], [0., 5.]])
    g = Polygon(ring + [11324568.321, 5487621.123])
    reference = features([g])
    np.testing.assert_array_equal(stable_tokens(g), reference["tokens"][0])
    assert np.max(abs(reference["raw"] - reference["tokens"])) > 1e-3


def test_missing_labels_excluded_and_absent_classes_scored():
    cities = pd.DataFrame({"climate": ["A", "A", "B", None, "B", "A"],
                           "climate_fold": [0, 1, 2, -1, 3, 4]})
    for fold, train, test in city_folds(cities, "climate"):
        assert 3 not in np.r_[train, test]
        assert set(train).isdisjoint(test)
        assert (cities.iloc[test].climate_fold == fold).all()
    assert score(["A", "A"], ["A", "A"], ["A", "B"]) == .5
    cities.loc[3, "climate_fold"] = 3
    with pytest.raises(ValueError, match="Label mask"):
        list(city_folds(cities, "climate"))


def test_held_out_and_unlabelled_cities_cannot_affect_training_vocabulary():
    rng = np.random.default_rng(17)
    x = rng.normal(size=(400, 7))
    pool = np.arange(400).reshape(5, 80)[:, :48]
    offsets = np.arange(0, 401, 80)
    train, test = np.array([0, 2, 4]), np.array([1])
    changed = x.copy()
    changed[80:160] += 100
    changed[240:320] -= 100
    with threadpool_limits(limits=1):
        a, b = [fit_vocabulary(z, pool, offsets, train, test, True, 1) for z in (x, changed)]
    for field in ("mean", "scale", "centers"):
        np.testing.assert_array_equal(a[field], b[field])
    np.testing.assert_allclose(a["mean"], x[pool[train].ravel()].mean(axis=0))
    np.testing.assert_array_equal(a["hist"][:3], b["hist"][:3])
    assert not np.array_equal(a["hist"][3], b["hist"][3])

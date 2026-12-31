"""Regression tests for the 2B splits/probes and 2C cost protocol."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest
import torch
from shapely.geometry import Polygon

from scripts.eval_glyph_probes import (
    GRID, choose_rbf, inner_folds, make_classifier, rbf_fit, split_plan,
)
from scripts.eval_matched_cost import (
    build_batch, count, forward_fn, graph_adapter, graph_embedding, make_network,
    summarize, time_batches, triplets,
)


def test_budget_and_split_parity():
    from polygon_ssl.data.shape_cls import stratified_split, subsample_per_class

    labels = np.repeat(np.arange(10), 146)
    groups = np.arange(len(labels)).astype(str)
    for seed, budget, tr, val, test, fresh, folds in split_plan(labels, groups, [42, 43]):
        legacy = stratified_split(labels, seed=seed)
        np.testing.assert_array_equal(test, legacy["test"])
        np.testing.assert_array_equal(val, legacy["val"])
        expected = legacy["train"]
        if budget != "all":
            expected = subsample_per_class(expected, labels, int(budget), seed=seed)
        np.testing.assert_array_equal(tr, expected)
        assert len(test) == len(val) == 290 and fresh.all()
        assert not set(tr).intersection(np.r_[test, val])
        assert len(tr) == {"5": 50, "10": 100, "all": 880}[budget]
        np.testing.assert_array_equal(np.sort(np.concatenate([v for _, v in folds])), np.arange(len(tr)))


def test_repeat_detection_does_not_change_training_or_test_ids():
    labels = np.repeat(np.arange(10), 146)
    groups = np.arange(len(labels))
    _, _, tr, _, te, _, _ = next(split_plan(labels, groups, [42]))
    groups[te[0]] = groups[tr[0]]
    _, _, tr2, _, te2, fresh, _ = next(split_plan(labels, groups, [42]))
    np.testing.assert_array_equal(tr, tr2)
    np.testing.assert_array_equal(te, te2)
    np.testing.assert_array_equal(np.flatnonzero(~fresh), [0])


def test_group_folds_and_train_only_rbf_grid():
    labels = np.repeat(np.arange(3), 12)
    groups = np.arange(len(labels)) // 2
    folds = inner_folds(labels, groups, 43)
    for tr, valid in folds:
        assert set(groups[tr]).isdisjoint(groups[valid])
    x = np.random.default_rng(2).normal(size=(len(labels), 8)).astype(np.float32)
    x[:, 0] = 0
    scaler, svm = rbf_fit(x, labels, 10., 1.)
    fixed = make_classifier("rbf_svm", 43).fit(x, labels)
    np.testing.assert_array_equal(svm.predict(scaler.transform(x)), fixed.predict(x))
    assert svm.gamma == pytest.approx(fixed[-1]._gamma)
    best, scores = choose_rbf(x, labels, folds)
    assert len(scores) == len(GRID) == 9
    assert scores[GRID.index(best)]["mean_cv_acc"] == max(s["mean_cv_acc"] for s in scores)


def test_warmup_and_aggregate_timing():
    calls = []
    samples = time_batches("test", "forward", "cpu", calls.append, [1, 2], 8, 3, 2)
    assert calls == [1, 2, 1, 1, 2, 1, 2]
    assert len(samples) == 4 and sum(x["n"] for x in samples) == 32
    for i, s in enumerate(samples):
        s.update(elapsed_s=(i+1)*.008, ms_per_polygon=i+1)
    row = summarize(samples).iloc[0]
    assert row.ms_per_polygon == pytest.approx(2.5)
    assert row.polygons_per_sec == pytest.approx(400.)
    samples[0]["elapsed_s"] = np.nan
    with pytest.raises(ValueError, match="invalid timings"):
        summarize(samples)


GEOMS = [Polygon([(0, 0), (4, 0), (4, 2), (0, 2)]),
         Polygon([(0, 0), (3, 0), (3, 2), (1, 2), (1, 5), (0, 5)])]


def test_prepared_tokens_and_deep_heads():
    x, g = build_batch("polygon_ssl", GEOMS)
    assert x.shape == (2, 64, 4) and g.shape == (2, 6) and not g.any()
    assert build_batch("fourier", GEOMS).shape == (2, 32)
    for method, params in (("cnn1d", 125770), ("gcn", 51594)):
        enc, head = make_network(method, None)
        assert count(enc) + count(head) == params
        features = forward_fn(method, enc.eval(), "cpu")(build_batch(method, GEOMS))
        assert features.shape == (2, 128) and head(features).shape == (2, 10)


@pytest.mark.skipif(
    not Path("baselines/PolyGNN/model_new.py").is_file()
    or any(importlib.util.find_spec(name) is None
           for name in ("torch_geometric", "torch_scatter", "torch_sparse", "torchvision")),
    reason="Optional PolygonGNN source or dependencies unavailable (see baselines/README.md)",
)
@torch.no_grad()
def test_graph_logits_match_official_adapter():
    from torch_geometric.data import Batch
    pg = graph_adapter()
    torch.manual_seed(42)
    enc, head = make_network("polygongnn", None)
    enc.eval()
    head.eval()
    assert count(enc) == 1412996 and count(head) == 67594
    official = Batch.from_data_list([pg.build_graph(g, i) for i, g in enumerate(GEOMS)])
    _, expected, _ = pg.forward(official, enc, head, "cpu", 0.)
    batch = build_batch("polygongnn", GEOMS)
    encoded = forward_fn("polygongnn", enc, "cpu")(batch)
    assert encoded.shape == (2, 384)
    torch.testing.assert_close(head(encoded), expected)
    torch.testing.assert_close(graph_embedding(enc, batch, triplets(batch)), encoded)

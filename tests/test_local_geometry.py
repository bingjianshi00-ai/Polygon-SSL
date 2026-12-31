"""Regression tests for the local downstream tasks. No trained weights required."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from polygon_ssl.models import PolygonEncoder, ReconstructionHead
from polygon_ssl.tokenizer import turning_angles
from scripts._local_geometry import (
    CORNER, IGNORE, INTERIOR, N, SEAM, SPIKE, WALL, angular_error, candidate_masks,
    inject_spikes, match_vertices, paired_interval, place_corner, sampled_ring,
    seam_example, spike_example, spike_scores, spike_splits,
)
from scripts.eval_local_geometry import encode_spikes, fit_probe, seam_errors, summarize_seams


RING = np.array([[0, 0], [13, 0], [13, 4], [6, 4], [6, 7], [0, 7]], dtype=float)


def test_stable_radius_despite_large_utm_translation():
    x = sampled_ring(RING)[1]
    translated = sampled_ring(RING + [640000, 5840000])[1]
    np.testing.assert_allclose(x, translated, atol=1e-6)


def test_label_only_retained_injected_points():
    missed_base = False
    for seed in range(20):
        damaged, origins = inject_spikes(RING, np.random.default_rng(seed))
        angles = np.abs(np.rad2deg(turning_angles(damaged)[origins == -2]))
        assert 1 <= len(angles) <= 2 and np.all((angles >= 32) & (angles <= 65))
        points, expected = sampled_ring(damaged)
        x, y, counts = spike_example(RING, np.random.default_rng(seed))
        np.testing.assert_array_equal(x, expected)
        at = match_vertices(points, damaged)
        np.testing.assert_array_equal(y == SPIKE, (at >= 0) & (origins[at] < 0))
        assert np.count_nonzero(y == CORNER) == len(RING)
        assert np.count_nonzero(y == SPIKE) == counts["apex_kept"] + counts["bases_kept"]
        missed_base |= counts["bases_kept"] < 2 * counts["injected"]
    assert missed_base


def test_building_splits_nested_and_disjoint():
    ids = spike_splits(2000, 42)
    np.testing.assert_array_equal(ids["few"], ids["train"][:50])
    arrays = [ids[k] for k in ("train", "val", "test")]
    assert list(map(len, arrays)) == [1200, 400, 400]
    np.testing.assert_array_equal(np.sort(np.concatenate(arrays)), np.arange(2000))
    assert not np.array_equal(ids["test"], spike_splits(2000, 43)["test"])


def test_candidate_matching_and_metrics():
    angles = np.deg2rad([0, 31, 32, 33, -32, 21, -34, 71, 70])
    x = np.zeros((1, len(angles), 4))
    x[..., 1], x[..., 2] = np.sin(angles), np.cos(angles)
    labels = np.array([[WALL, SPIKE, CORNER, CORNER, CORNER, SPIKE, SPIKE, SPIKE, IGNORE]])
    high, matched = candidate_masks(x, labels, 42)
    assert high.sum() == 6 and matched.sum() == 4
    assert not matched[0, 7] and (labels[matched] == SPIKE).sum() == 2
    assert np.all(high[matched])
    logits = np.eye(3)[labels]
    scores = spike_scores(labels, logits, high, matched)
    assert all(v == pytest.approx(1.0) for v in scores.values())
    assert np.isnan(spike_scores(labels, logits, high, matched & False)["matched_ap"])


def test_probe_independent_of_test_labels():
    features = torch.randn(6, 4, 4)
    labels = torch.tensor([[0, 1, 2, IGNORE]] * 6)
    parts = (np.arange(3), np.array([3]), np.array([4, 5]))
    first = fit_probe(features, labels, *parts, epochs=3)
    labels[4:] = IGNORE
    second = fit_probe(features, labels, *parts, epochs=3)
    np.testing.assert_array_equal(first[0], second[0])
    assert first[1:] == second[1:]


def test_seam_views_hide_identical_physical_tokens():
    x = np.broadcast_to(np.arange(N)[None, :, None], (4, N, 1))
    targets = np.array([0, 11, 32, 63])
    a, ma = place_corner(x, targets, INTERIOR)
    b, mb = place_corner(x, targets, SEAM)
    np.testing.assert_array_equal(a[:, INTERIOR, 0], targets)
    np.testing.assert_array_equal(b[:, SEAM, 0], targets)
    np.testing.assert_array_equal(np.flatnonzero(ma[0]), np.arange(29, 35))
    np.testing.assert_array_equal(np.flatnonzero(mb[0]), [0, 1, 2, 3, 62, 63])
    np.testing.assert_array_equal(np.roll(a, -31, axis=1), b)
    np.testing.assert_array_equal(np.roll(ma, -31, axis=1), mb)


def test_seam_circular_error_and_bootstrap():
    np.testing.assert_allclose(angular_error(np.array([179, -175]), np.array([-179, 180])), [2, 5])
    np.testing.assert_array_equal(paired_interval(np.full(8, -1.2), 51), [-1.2, -1.2])
    theta = np.arange(N) * 2 * np.pi / N
    assert seam_example(np.stack([np.cos(theta), np.sin(theta)], axis=1)) is None


def test_cyclic_forward_and_paired_summary(tmp_path):
    torch.manual_seed(5)
    model = SimpleNamespace(
        encoder=PolygonEncoder(d_model=16, n_heads=2, n_layers=1, d_ff=32).eval(),
        recon_head=ReconstructionHead(16).eval(),
    )
    for name, p in model.encoder.named_parameters():
        if "table.weight" in name:
            torch.nn.init.normal_(p)
    x, target = seam_example(RING)
    data = {"tokens": np.stack([x, x]), "targets": np.array([target, target]), "yan_ids": [22, 37]}
    h = encode_spikes(model, data["tokens"], 1, "cpu")
    assert h.shape == (2, N, 16) and not h.requires_grad
    pairs = seam_errors(model, data, 1, "cpu")
    assert pairs.prediction_drift.max() < .001
    frames = []
    for seed in (42, 43):
        for model_id, delta in [("full", 0.), ("linear_bias", 1. if seed == 42 else 3.)]:
            frames.append(pairs.assign(model=model_id, pretrain_seed=seed, delta_mae=delta))
    summarize_seams(frames, tmp_path)
    s = pd.read_csv(tmp_path / "seam_summary.csv").set_index("model").loc["linear_minus_cyclic"]
    assert s.n == 2 and s.delta_mae == s.delta_ci_low == s.delta_ci_high == 2.
    with pytest.raises(ValueError, match="paired"):
        summarize_seams(frames[:-1], tmp_path)

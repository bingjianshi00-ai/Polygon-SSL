"""1C geometry, retrieval and inference checks. No dataset or checkpoints needed."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Polygon
import torch

from scripts._local_geometry import N, TOKENIZER
from scripts._sensitivity_utils import class_ap
from scripts.eval_occlusion import (
    block_mask, close_chord, corner_errors, encode, evaluate, paired_effects, retrieval_ap, summarize,
)


def test_contiguous_blocks_wrap_and_share_start():
    starts = np.arange(N)
    a, b = (block_mask(starts, length) for length in (16, 22))
    assert np.all(a.sum(1) == 16) and np.all(b.sum(1) == 22)
    assert np.all(b[a])
    np.testing.assert_array_equal(np.flatnonzero(a[61]), [*range(13), 61, 62, 63])
    np.testing.assert_array_equal(a & ~np.roll(a, 1, axis=1), np.eye(N, dtype=bool))
    for indices, length in [([-1], 16), ([64], 22), ([2.5], 16), ([0], 0), ([1], 63), ([1], 2.5)]:
        with pytest.raises(ValueError):
            block_mask(indices, length)


def test_chord_preserves_visible_vertices_and_cuts_across_origin():
    ring = np.array([[0, 0], [4, 0], [4, 4], [0, 4]], dtype=float)
    points = TOKENIZER.sample_boundary(ring)
    cut = close_chord(ring, points, 60, 8)
    np.testing.assert_allclose(cut, [[1, 0], [4, 0], [4, 4], [0, 4], [0, 1.25]])
    assert Polygon(cut).area == pytest.approx(16 - 1.25 / 2)
    np.testing.assert_allclose(close_chord(ring, points, 12, 8),
                               [[0, 0], [2.75, 0], [4, 1], [4, 4], [0, 4]])
    # An additional visible original vertex need not be in the sampled sequence.
    extra = np.insert(ring, 3, [2, 4.1], axis=0)
    assert [2, 4.1] in close_chord(extra, points, 60, 8).tolist()


def test_chord_rejects_crossing_or_coincident_ends():
    ring = np.array([[0, 0], [6, 0], [6, 6], [4, 6], [4, 2], [2, 2], [2, 6], [0, 6]], float)
    points = np.zeros((N, 2))
    points[63], points[16] = [0, 4], [6, 4]
    assert close_chord(ring, points, 0, 16) is None
    points[16] = points[63]
    assert close_chord(ring, points, 0, 16) is None


def test_subset_ap_removes_correct_self_and_handles_ties():
    labels = np.array([0, 0, 1, 1, 1, 0])
    gallery = torch.tensor([[1., 0.], [0., 1.], [1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
    query = gallery.roll(1, 0)
    rows = np.array([4, 0, 5])
    expected = class_ap((query @ gallery.T).numpy(), labels)
    actual = retrieval_ap(query[rows], gallery, labels, rows, chunk=2)
    np.testing.assert_allclose(actual, expected[rows])
    np.testing.assert_allclose(retrieval_ap(query[rows] * 0, gallery, labels, rows), 2 / 5)
    with pytest.raises(ValueError, match="No positive"):
        retrieval_ap(query[:1], gallery, np.arange(6), [0])


def test_chord_ap_uses_paired_clean_queries_and_full_gallery():
    ids, labels = np.arange(20, 24), np.array([0, 0, 1, 1])
    selected = np.array([1, 3])
    x = np.array([[1., 0.], [0., 1.], [-1., 0.], [-1., 0.]], np.float32)
    damaged = {m: {"fourier": x[selected[::-1]]} for m in (16, 22)}
    inputs = (ids, labels, {"fourier": x}, {}, selected, damaged)
    clean, scores = evaluate("fourier", 0, None, inputs, 3, "cpu")
    np.testing.assert_allclose(clean, class_ap(x @ x.T, labels))
    assert set(scores.protocol) == {"chord"}
    for _, frame in scores.groupby("hidden"):
        np.testing.assert_array_equal(frame.yan_id, ids[selected])
        np.testing.assert_allclose(frame.clean_ap, clean[selected])
        np.testing.assert_allclose(frame.occluded_ap, [1 / 3, 1 / 3])
        np.testing.assert_allclose(frame["drop"], clean[selected] - frame.occluded_ap)


def test_corner_mae_ignores_visible_and_no_corner_objects():
    angles = np.deg2rad([[179, 10, -70, 40], [0, 0, 10, 90]])
    tokens = np.zeros((2, 4, 4))
    tokens[..., 1], tokens[..., 2] = np.sin(angles), np.cos(angles)
    mask = np.array([[True, True, True, False]] * 2)
    pred = np.array([[-179., 160., -74., 0.], [0., 0., 0., 0.]])
    errors = corner_errors(tokens, mask, pred)
    np.testing.assert_array_equal(errors["n_corners"], [2, 0])
    np.testing.assert_allclose(errors["corner_mae"], [3., np.nan])
    np.testing.assert_allclose(errors["straight_mae"], [124.5, np.nan])


def test_no_untrained_mask_or_fourier_mask():
    model = SimpleNamespace(hparams=SimpleNamespace(mask_ratio=0.))
    for encoder in (model, None):
        with pytest.raises(ValueError):
            encode(encoder, np.zeros((2, 64, 4)), 2, "cpu", block_mask([1, 2], 16))


def test_paired_effects_use_objects_not_seeds_and_positive_drop_reduction():
    frames = []
    for seed, gain in [(42, .04), (43, .08)]:
        for name, clean, occ in [("full", .85, .6 + gain), ("contrast_masked", .84, .6)]:
            frames.append(pd.DataFrame(dict(
                model=name, pretrain_seed=seed, yan_id=[3, 9], protocol="mask", hidden=16,
                clean_ap=clean, occluded_ap=occ, drop=clean-occ)))
    scores = pd.concat(frames, ignore_index=True)
    seeds, effects = paired_effects(scores.sample(frac=1, random_state=4))
    np.testing.assert_allclose(seeds.drop_reduction, [.03, .07])
    row = effects.iloc[0]
    assert row.n == 2 and row.occluded_gain == pytest.approx(.06)
    assert row.drop_reduction == pytest.approx(.05)
    assert row.drop_reduction_low == pytest.approx(row.drop_reduction_high)
    with pytest.raises(ValueError, match="Unpaired"):
        paired_effects(scores.iloc[1:])
    with pytest.raises(ValueError, match="Incomplete"):
        paired_effects(scores.drop([0, 2, 5, 7]))


def test_summary_keeps_query_weighted_map_and_reports_class_balance(tmp_path):
    frames = []
    for name in ("full", "contrast_masked", "contrast_clean"):
        for seed in (42, 43):
            frames.append(pd.DataFrame(dict(
                model=name, pretrain_seed=seed, yan_id=[1, 2, 3], protocol="chord", hidden=16,
                label=[0, 0, 1], clean_ap=1., occluded_ap=[.1, .2, .9], drop=[.9, .8, .1],
                corner_mae=np.nan, straight_mae=np.nan)))
    summarize(pd.concat(frames, ignore_index=True), tmp_path)
    summary = pd.read_csv(tmp_path / "occlusion_summary.csv")
    assert len(summary) == 3 and (summary.n == 3).all()
    np.testing.assert_allclose(summary.occluded_map, .4)
    np.testing.assert_allclose(summary.balanced_occluded_map, (.15 + .9) / 2)
    assert summary.corner_mae.isna().all()
    assert len(pd.read_csv(tmp_path / "occlusion_by_class.csv")) == 12

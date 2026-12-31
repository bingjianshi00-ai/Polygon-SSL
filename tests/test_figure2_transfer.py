"""Figure 2 and 15-city transfer regression tests, without external data or weights."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
import shapely
from shapely.geometry import Polygon
import torch

from scripts._local_geometry import N
from scripts.eval_figure2 import fixed_masks, score, select_ids, predict
from scripts.eval_city_transfer import (
    KINDS, area_pair, city_plan, features, score_pair, transformed,
)
from scripts._sensitivity_utils import file_sha256


def test_reconstruction_masks_are_fixed_and_match_sweep():
    ids = np.array([231, 54, 103])
    masks = fixed_masks(ids)
    assert masks.shape == (3, 5, 64)
    assert np.all(masks.sum(-1) == 26)
    np.testing.assert_array_equal(fixed_masks(ids[::-1]), masks[::-1])
    rng = np.random.default_rng(np.random.SeedSequence([7, 54, 3, 64]))
    np.testing.assert_array_equal(np.flatnonzero(masks[1, 3]), np.sort(rng.choice(64, 26, replace=False)))


def test_validation_membership_hash_and_duplicates(tmp_path):
    np.savez(tmp_path / "pretrain_split.npz", val=np.arange(1, 3501), n_rows=4000)
    path = tmp_path / "reconstruction_ids.npy"
    for start in (0, 1):
        np.save(path, np.arange(start, start + 3000))
        protocol = {"files": {path.name: file_sha256(path)}, "corpus":{"n_rows":4000}}
        if start == 0:
            with pytest.raises(ValueError, match="holdout"):
                select_ids(tmp_path, protocol)
        else:
            np.testing.assert_array_equal(select_ids(tmp_path, protocol), np.arange(1, 3001))
    np.save(path, np.ones(3000, dtype=int))
    with pytest.raises(ValueError, match="changed"):
        select_ids(tmp_path, protocol)
    protocol["files"][path.name] = file_sha256(path)
    with pytest.raises(ValueError, match="holdout"):
        select_ids(tmp_path, protocol)


def test_reconstruction_errors_and_missing_corner_handling():
    tokens = np.zeros((2, N, 4))
    tokens[:, :, 0] = 1/N
    tokens[:, :, 2] = 1
    theta = np.deg2rad(179.)
    tokens[0, 0, 1:3] = [np.sin(theta), np.cos(theta)]
    masks = np.zeros((2, 1, N), bool)
    masks[:, 0, :26] = True
    pred = tokens[:, None, :, :3].copy()
    pred[0, 0, 0, 1] *= -1
    pred[:, 0, 26:] = np.nan  # visible positions must be copied from the input
    scores = score([5, 7], tokens, masks, pred)
    assert scores.corner_mae_deg.iloc[0] == pytest.approx(2)
    assert scores.angle_mae_deg.iloc[0] == pytest.approx(2/26)
    assert np.isnan(scores.corner_mae_deg.iloc[1])
    assert (scores.l_rmse == 0).all()


def test_flattened_inference_preserves_repeat_order():
    class Encoder:
        N_SPECIAL = 2

        def __call__(self, x, g, mask):
            assert torch.all(g == 0)
            out = x[..., :3].clone()
            out[..., 1] = mask.float()
            return torch.cat((out[:, :2], out), dim=1)

    model = SimpleNamespace(encoder=Encoder(), recon_head=lambda x: x,
                            hparams=SimpleNamespace(lambda_rec=1., mask_ratio=.4))
    tokens = np.zeros((3, 64, 4), dtype=np.float32)
    tokens[:, :, 0] = np.arange(3)[:, None]
    masks = fixed_masks([1, 2, 3])
    pred = predict(model, tokens, masks, "cpu", batch=4)
    np.testing.assert_array_equal(pred[..., 1], masks)
    np.testing.assert_array_equal(pred[..., 0], np.broadcast_to(np.arange(3)[:, None, None], masks.shape))


POLY = Polygon([(0, 0), (8, 0), (8, 6), (0, 6)], holes=[[(1, 1), (4, 1), (4, 2), (1, 2)]])


def test_plan_matches_original_interleaved_sampling():
    polys = [POLY, Polygon([(0, 0), (5, 0), (2, 3)])] * 12
    df = pd.DataFrame(dict(source_city=["b", "a", "a", "b"] * 6, geometry=shapely.to_wkb(polys)))
    plan = city_plan(df, 8)
    rng = np.random.default_rng(42)
    for city in ("a", "b"):
        rows = plan[plan.city == city]
        idx = np.sort(rng.choice(df.index[df.source_city == city], 8, replace=False))
        np.testing.assert_array_equal(rows.corpus_id, idx)
        np.testing.assert_array_equal(rows.degrees, [rng.uniform(0., 360.) for i in idx])
        np.testing.assert_array_equal(rows.factor, [rng.uniform(.5, 2.) for i in idx])
        np.testing.assert_array_equal(rows.segments, [rng.integers(100, 300) for i in idx])
        np.testing.assert_array_equal(rows["shift"], [rng.integers(1, 4) if i % 2 == 0 else 0 for i in idx])


def test_geometric_transforms_and_radius():
    g = shapely.affinity.translate(POLY, 635000, 5490000)
    row = SimpleNamespace(degrees=71., factor=1.3, segments=190, shift=1)
    for kind in KINDS:
        h = transformed(g, row, kind)
        assert len(h.interiors) == 1
        assert h.area == pytest.approx(g.area * (1.3**2 if kind == "scale" else 1.))
        if kind == "roll":
            assert h.equals(g)
            assert h.exterior.coords[0] == g.exterior.coords[-2]
    f = features([g, POLY])
    np.testing.assert_allclose(f["tokens"][0], f["tokens"][1], atol=1e-6)
    np.testing.assert_array_equal(f["raw"][..., :3], f["tokens"][..., :3])
    np.testing.assert_allclose(np.exp(f["log_area"]), POLY.area)


def test_fusion_uses_gallery_stats_and_query_area():
    z = np.eye(2)
    x, q = area_pair(z, z, np.array([1., 3.]), np.array([2., 4.]), .5)
    np.testing.assert_allclose(x[:, 2], np.array([-.5, .5]) / np.sqrt(1.25))
    np.testing.assert_allclose(q[:, 2], [0., 1/np.sqrt(2)])
    np.testing.assert_allclose(np.linalg.norm(q, axis=1), 1)
    assert area_pair(z, z, [2., 2.], [3., 4.], 0.)[1] is z
    with pytest.raises(ValueError, match="Constant"):
        area_pair(z, z, [2., 2.], [3., 4.], .2)


def test_rank_ties_and_identity():
    x = np.ones((12, 3))
    tied = score_pair(x, x)
    np.testing.assert_allclose(tied.recall_at_1, 1/12)
    np.testing.assert_allclose(tied.recall_at_5, 5/12)
    np.testing.assert_allclose(tied.recall_at_10, 10/12)
    np.testing.assert_allclose(tied.expected_rank, 6.5)
    assert (score_pair(np.eye(12), np.eye(12)).recall_at_1 == 1).all()
    with pytest.raises(ValueError):
        score_pair(np.eye(12), np.zeros((12, 12)))

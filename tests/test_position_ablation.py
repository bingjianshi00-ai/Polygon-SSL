"""Guard the paired design and exact restart of the position ablation."""
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from shapely.geometry import Polygon

from polygon_ssl.data.pretrain_dataset import PolygonViewAugment
from scripts._local_geometry import TOKENIZER
from scripts._position_eval import METRICS, paired_deltas, shift_scores
from scripts._position_training import (
    POSITIONS, PositionDataset, PositionModule, aligned_view, checkpoint, fit, local_ring,
)
from scripts._sensitivity_utils import file_sha256
from scripts.run_position_ablation import make_config, prepare_jobs
from test_sensitivity import protocol


def settings(smoke=False):
    return dict(design=dict(corpus=dict(path="data/pretrain/corpus.parquet"),
                            protocol_sha256="test", smoke=smoke), files={"yan.npz": "test"})


def small(out, position, shift=False):
    cfg = make_config(out, settings(True), 42, position, shift, True, 0)
    cfg["data"]["batch_size"] = 4
    # Relative boundary biases influence CLS only after the first layer.
    cfg["model"].update(d_model=16, n_heads=2, n_layers=2, d_ff=32, proj_dim=8)
    return cfg


def test_design_stages_reuse_identical_runs(tmp_path):
    previous = []
    for stage, n in (("pilot", 3), ("main", 9), ("mirror", 18)):
        args = SimpleNamespace(stage=stage, cpu=False, workers=8)
        jobs = prepare_jobs(args, tmp_path, settings())
        assert len(jobs) == len({c["run_dir"] for c in jobs}) == n
        assert jobs[:len(previous)] == previous
        previous = jobs
    assert sum(cfg["experiment"]["random_shift"] for cfg in jobs) == 9
    for cfg in jobs:
        assert cfg["model"]["max_steps"] == 30000
        assert cfg["model"]["mask_ratio"] == .4
        assert cfg["data"]["tokenizer"] == asdict(TOKENIZER.config)
        assert cfg["devices"] == cfg["accumulate_grad_batches"] == 1
        assert cfg["data"]["batch_size"] == 256


def test_common_initialization_special_tokens_and_roll(tmp_path):
    models, states = {}, []
    for name in POSITIONS:
        torch.manual_seed(42)
        models[name] = PositionModule(small(tmp_path, name)).eval()
        states.append(torch.get_rng_state())
    t = torch.randn(4, 64, 4)
    g = torch.zeros(4, 6)
    ref = models["cyclic"]
    masks = []
    for model, state in zip(models.values(), states):
        assert torch.equal(state, states[0])
        for key, param in model.named_parameters():
            if "transformer.bias." not in key and "special_bias" not in key:
                assert torch.equal(param, ref.state_dict()[key])
        mask = model._random_mask(4, "cpu")
        assert mask.sum().item() == 4 * 26
        masks.append(mask)
    assert all(torch.equal(masks[0], mask) for mask in masks)
    absolute = models["sinusoidal"].encoder.transformer
    assert torch.count_nonzero(absolute.code[:, :2]) == 0
    assert torch.count_nonzero(absolute.bucket[2:, 2:]) == 0
    assert torch.all(absolute.code[0, 2, 1::2] == 1)
    assert torch.all(absolute.code[0, 2, 0::2] == 0)
    for name, model in models.items():
        enc = model.encoder
        if name != "sinusoidal":
            torch.nn.init.normal_(enc.transformer.bias.table.weight)
        a, b = enc.embed(t, g), enc.embed(t.roll(32, 1), g)
        assert torch.allclose(a, b, atol=2e-6, rtol=2e-6) == (name == "cyclic")


def test_augmentation_changes_only_token_origin():
    polygon = Polygon(np.array([[0, 0], [1, 4], [3, 3], [5, 4], [6, 0]]) + [600000, 5500000])
    ring, reversed_ring = local_ring(polygon.wkb)
    assert reversed_ring
    base = SimpleNamespace(wkb=[polygon.wkb], view_seed=43, tokenizer=TOKENIZER,
                           augment=PolygonViewAugment())
    a, b = [PositionDataset(base, roll)[0, 1] for roll in (False, True)]
    for i, view in enumerate(("a", "b")):
        record = {}
        aligned_view(ring, TOKENIZER.sample_boundary(ring)[0], base.augment, [43, 0, 1, i], True, record)
        assert record["after_over_perimeter"] <= record["before_over_perimeter"]
        assert torch.equal(a["tokens_"+view].roll(record["shift"], 0), b["tokens_"+view])
        assert not torch.any(b["global_"+view])


def test_drift_ties_and_interactions():
    vectors = np.array([[1, 0], [1, 0], [0, 1.]])
    scores = shift_scores(vectors, vectors * 2)
    np.testing.assert_allclose(scores.r1, [.5, .5, 1])
    assert not scores[["one_minus_cos", "l2"]].to_numpy().any()
    rows = pd.DataFrame([dict(seed=seed, position=p, augmentation=aug,
                            **{field: seed + i * scale for field in METRICS})
                         for seed in (42, 43) for i, p in enumerate(POSITIONS)
                         for aug, scale in (("off", 1), ("on", 3))])
    diff = paired_deltas(rows)
    assert (diff[diff.contrast == "linear_minus_cyclic"].on_minus_off == -2).all()
    assert (diff[diff.contrast == "sinusoidal_minus_cyclic"].off == -2).all()


def test_exact_paired_restart(protocol, tmp_path):
    root, corpus = protocol
    cfg = small(tmp_path, "sinusoidal", shift=True)
    cfg["data"]["parquet_path"] = str(corpus)
    cfg["experiment"].update(protocol=str(root), protocol_sha256=file_sha256(root/"protocol.json"))
    cfg["model"]["max_steps"] = 5
    cfg["save_interval"] = 3
    out = tmp_path / "jobs/on_sinusoidal_seed42"
    fit(cfg)
    assert checkpoint(cfg, out/"last.ckpt")["global_step"] == 3
    initial = checkpoint(cfg, out/"final.ckpt")["state_dict"]
    fit(cfg)
    resumed = checkpoint(cfg, out/"final.ckpt")
    assert resumed["global_step"] == 5
    for key, expected in initial.items():
        torch.testing.assert_close(resumed["state_dict"][key], expected, rtol=0, atol=0)

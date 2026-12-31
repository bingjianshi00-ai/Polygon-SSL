"""Component ablations: gradients, geometry, checkpoint roundtrips and evaluation."""
from __future__ import annotations

import copy
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from shapely.geometry import LineString, Point, Polygon

from polygon_ssl.lightning_modules.pretrain import PolygonPretrainModule
from polygon_ssl.models.cyclic_transformer import CyclicRelativeBias
from polygon_ssl.models.encoder import PolygonEncoder
from polygon_ssl.tokenizer.features import boundary_tokens, global_descriptors
from polygon_ssl.tokenizer.resample import corner_preserving_resample, equal_arclength_resample
from polygon_ssl.tokenizer.tokenizer import PolygonTokenizer, TokenizerConfig
from scripts._ablation_utils import VARIANTS, load_plan, semantic_config, verify_checkpoint
from scripts._sensitivity_utils import file_sha256
from scripts.summarize_ablation import aggregate, metrics_for_run
from test_sensitivity import protocol, tiny_config, fit  # shared synthetic frozen protocol


RING = np.array([[0, 0], [4.3, 0], [4.3, 1.4], [1.7, 1.4], [1.7, 3.1], [0, 3.1]], float)


def module_for(variant):
    torch.manual_seed(123)
    model = {k: v for k, v in VARIANTS[variant].items() if k != "resample_mode"}
    module = PolygonPretrainModule(n_points=16, d_model=16, n_heads=2, n_layers=2, d_ff=32,
                                   dropout=0, **model)
    module._trainer = SimpleNamespace(world_size=1)
    module.log_dict = lambda *a, **kw: None
    return module


@pytest.mark.parametrize("variant", VARIANTS)
def test_loss_switch_gradients(variant):
    torch.set_num_threads(1)
    module = module_for(variant)
    batch = {"tokens_a": torch.randn(4, 16, 4), "tokens_b": torch.randn(4, 16, 4),
             "global_a": torch.randn(4, 6), "global_b": torch.randn(4, 6)}
    loss = module._step(batch, "train")
    assert torch.isfinite(loss)
    loss.backward()
    # Zero-weight branches stay in the graph for DDP without learning a task.
    for head, active in ((module.recon_head, VARIANTS[variant]["lambda_rec"] > 0),
                         (module.proj_head, VARIANTS[variant]["lambda_con"] > 0)):
        grads = [p.grad for p in head.parameters()]
        assert all(g is not None and torch.isfinite(g).all() for g in grads)
        total = sum(g.abs().sum().item() for g in grads)
        assert (total > 0) == active
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.encoder.parameters())


def test_default_loss_matches_original_formula():
    from polygon_ssl.models.heads import info_nce, masked_reconstruction_loss
    module = module_for("full")
    batch = {"tokens_a": torch.randn(4, 16, 4), "tokens_b": torch.randn(4, 16, 4),
             "global_a": torch.randn(4, 6), "global_b": torch.randn(4, 6)}
    state = torch.get_rng_state()
    actual = module._step(batch, "train")
    torch.set_rng_state(state)
    mask = module._random_mask(4, torch.device("cpu"))
    ha = module.encoder(batch["tokens_a"], batch["global_a"], mask)
    pred = module.recon_head(ha[:, 2:][mask])
    rec = masked_reconstruction_loss(pred, batch["tokens_a"][..., :3][mask])["loss_recon"]
    hb = module.encoder(batch["tokens_b"], batch["global_b"])
    expected = rec + info_nce(module.proj_head(ha[:, 0]), module.proj_head(hb[:, 0]), .2)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("kwargs", [{"lambda_rec": -1}, {"lambda_con": float("nan")},
                                     {"lambda_rec": 0, "lambda_con": 0},
                                     {"mask_ratio": 0, "lambda_con": 0}])
def test_invalid_loss_configs(kwargs):
    with pytest.raises(ValueError):
        PolygonPretrainModule(**kwargs)


def test_cyclic_and_linear_distance_and_invariance():
    cyc = CyclicRelativeBias(16, 2, 2)
    lin = CyclicRelativeBias(16, 2, 2, "linear")
    assert cyc.bucket[2, -1] == 1 and lin.bucket[2, -1] == 15
    assert lin.table.num_embeddings - cyc.table.num_embeddings == 7
    torch.manual_seed(42)
    encoder = PolygonEncoder(n_points=16, d_model=16, n_heads=2, n_layers=2, d_ff=32, dropout=0).eval()
    torch.nn.init.normal_(encoder.transformer.bias.table.weight)
    t, g = torch.randn(3, 16, 4), torch.randn(3, 6)
    torch.testing.assert_close(encoder.embed(t, g), encoder.embed(torch.roll(t, 5, 1), g), atol=2e-6, rtol=2e-6)
    linear = PolygonEncoder(n_points=16, d_model=16, n_heads=2, n_layers=2, d_ff=32,
                            dropout=0, position_bias="linear").eval()
    torch.nn.init.normal_(linear.transformer.bias.table.weight)
    assert not torch.allclose(linear.embed(t, g), linear.embed(torch.roll(t, 5, 1), g), atol=1e-5)


def test_resampling_uniform_spacing_and_legacy_default():
    uniform = equal_arclength_resample(RING, 16)
    hybrid = corner_preserving_resample(RING, 16)
    boundary = LineString(np.vstack([RING, RING[:1]]))
    positions = np.array([boundary.project(Point(p)) for p in uniform])
    gaps = (np.roll(positions, -1) - positions) % boundary.length
    np.testing.assert_allclose(gaps, boundary.length / 16, atol=1e-12)
    np.testing.assert_array_equal(uniform[0], hybrid[0])
    assert sum(np.linalg.norm(uniform - p, axis=1).min() < 1e-9 for p in RING) < len(RING)
    default = PolygonTokenizer(TokenizerConfig(n_points=16))
    t, g = default(Polygon(RING))
    np.testing.assert_array_equal(t, boundary_tokens(hybrid))
    np.testing.assert_array_equal(g, global_descriptors(Polygon(RING)))
    tok = PolygonTokenizer(TokenizerConfig(n_points=16, resample_mode="equal_arclength"))
    np.testing.assert_array_equal(tok(Polygon(RING))[0], boundary_tokens(uniform))
    # Uniform sampling retains intrinsic similarity equivariance for a fixed origin.
    a = .73
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    transformed = 2.5 * RING @ rot.T + [8., -4.]
    np.testing.assert_allclose(tok(Polygon(transformed))[0], tok(Polygon(RING))[0], atol=1e-6)


@pytest.mark.parametrize("variant", ["contrast_masked", "contrast_clean", "recon_only", "linear_bias", "uniform_sample"])
def test_checkpoint_roundtrip_and_evaluation(protocol, tmp_path, variant):
    from polygon_ssl.lightning_modules.classify import load_pretrained_encoder
    root, corpus = protocol
    cfg = tiny_config(root, corpus, tmp_path / variant)
    cfg["model"].update({k: v for k, v in VARIANTS[variant].items() if k != "resample_mode"})
    cfg["data"]["tokenizer"]["resample_mode"] = VARIANTS[variant]["resample_mode"]
    cfg["experiment"]["config_id"] = variant
    original = fit(cfg, 2).eval()
    path = Path(cfg["run_dir"]) / "step0000002.ckpt"
    encoder, hp = load_pretrained_encoder(str(path))
    encoder.eval()
    tok = PolygonTokenizer(TokenizerConfig(**hp["tokenizer_config"]))
    t, g = tok(Polygon(RING))
    inputs = (torch.tensor(t[None]), torch.tensor(g[None]))
    torch.testing.assert_close(encoder.embed(*inputs), original.encoder.embed(*inputs), rtol=0, atol=0)
    verify_checkpoint(path, cfg, file_sha256(root / "protocol.json"), 2)
    bad = copy.deepcopy(cfg)
    bad["data"]["batch_size"] *= 2
    with pytest.raises(ValueError, match="configuration mismatch"):
        verify_checkpoint(path, bad, file_sha256(root / "protocol.json"), 2)
    out = tmp_path / "eval"
    cmd = [sys.executable, "scripts/eval_sensitivity.py", "--ckpt", str(path), "--protocol", str(root),
           "--out-dir", str(out), "--device", "cpu", "--batch-size", "16", "--probe-epochs", "2",
           "--tasks", "shape", "reconstruction", "transfer", "cost", "token_roll"]
    result = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ,
                            "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(list(out.glob("*_SUCCESS.json"))) == 5
    rec = pd.read_csv(out / "reconstruction_metrics.csv")
    if VARIANTS[variant]["lambda_rec"] == 0:
        assert rec.isna().all().all()
        assert (out / "reconstruction_status.json").is_file()
    else:
        assert np.isfinite(rec.hausdorff_original_1024_sqrt_area).all()
        assert "original_corner_mean_distance_sqrt_area" in rec
    if variant == "linear_bias":
        assert hp["position_bias"] == "linear"
    from scripts._sensitivity_utils import read_json
    metrics = metrics_for_run(out, read_json(out / "metadata.json"))
    assert np.isfinite(metrics["probe_10_macro_f1"])
    assert np.isfinite(metrics["token_roll_r1"])


def test_config_semantics_and_seed_aggregation():
    cfg = {"seed": 42, "run_dir": "old", "stop_after_steps": 30000,
           "data": {"parquet_path": "data/example.parquet", "tokenizer": {}},
           "model": {"mask_ratio": 0, "lambda_con": 1}}
    new = copy.deepcopy(cfg)
    new.update(run_dir="new", stop_after_steps=80000)
    new["model"].update(lambda_rec=0, position_bias="cyclic")
    new["data"]["tokenizer"]["resample_mode"] = "corner_preserving"
    assert semantic_config(cfg) == semantic_config(new)
    rows = [{"config_id": name, "pretrain_seed": seed, "metric": "probe_10_macro_f1",
             "value": .5 + .01 * (seed - 42) + (.1 if name == "full" else 0)}
            for name in ("full", "contrast_masked") for seed in (42, 43, 44)]
    summary, pairs, paired_summary = aggregate(pd.DataFrame(rows))
    assert summary.n_pretrain.eq(3).all()
    np.testing.assert_allclose(summary.sd, .01)
    np.testing.assert_allclose(pairs.delta_left_minus_right, .1)
    assert paired_summary.n_pairs.iloc[0] == 3


def test_plan_generation_and_tamper_detection(protocol, tmp_path):
    import yaml
    from scripts.prepare_ablation import prepare
    root, corpus = protocol
    base = tiny_config(root, corpus, tmp_path / "unused")
    path = tmp_path / "base.yaml"
    path.write_text(yaml.safe_dump(base), encoding="utf-8")
    config_dir = tmp_path / "configs"
    entries, settings = prepare(path, config_dir, tmp_path / "runs", root)
    assert len(entries) == settings["n_train"] == 18
    assert settings["n_reused"] == 0
    assert {r["config_id"] for r in entries} == set(VARIANTS)
    assert all(not r["reuse"] for r in entries)
    load_plan(config_dir / "manifest.json")
    prepare(path, config_dir, tmp_path / "runs", root)  # exact regeneration is idempotent
    changed = Path(entries[0]["config"])
    changed.write_text(changed.read_text() + "# altered\n")
    with pytest.raises(ValueError, match="Config changed"):
        load_plan(config_dir / "manifest.json")
    with pytest.raises(FileExistsError):
        prepare(path, config_dir, tmp_path / "runs", root)


@pytest.mark.parametrize("variant", ["contrast_masked", "contrast_clean", "recon_only"])
def test_ddp_zero_weight_branches(protocol, tmp_path, variant):
    """Exercise actual two-rank gather/backprop; zero heads must not hang DDP."""
    import yaml
    root, corpus = protocol
    cfg = tiny_config(root, corpus, tmp_path / variant)
    cfg.update(devices=2, strategy="ddp", log_every_n_steps=1)
    cfg["model"].update({k: v for k, v in VARIANTS[variant].items() if k != "resample_mode"})
    cfg["experiment"]["config_id"] = variant
    path = tmp_path / "ddp.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    result = subprocess.run([sys.executable, "scripts/pretrain.py", "--config", str(path)],
                            capture_output=True, text=True, env=env, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr
    saved = torch.load(Path(cfg["run_dir"]) / "step0000002.ckpt", weights_only=False)
    assert saved["sensitivity_world_size"] == 2 and saved["global_step"] == 2


def test_smoke_runner_preview_execute_and_skip(protocol, tmp_path):
    import yaml
    from scripts.prepare_ablation import prepare
    root, corpus = protocol
    base = tiny_config(root, corpus, tmp_path / "unused")
    path = tmp_path / "base.yaml"
    path.write_text(yaml.safe_dump(base), encoding="utf-8")
    config_dir, run_root = tmp_path / "configs", tmp_path / "runs"
    prepare(path, config_dir, run_root, root)
    cmd = [sys.executable, "scripts/run_ablation.py", "--manifest", str(config_dir / "manifest.json"),
           "--stage", "smoke", "--config-ids", "contrast_masked"]
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    preview = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=60)
    assert preview.returncode == 0, preview.stdout + preview.stderr
    assert "Preview only" in preview.stdout and not (run_root / "smoke").exists()
    for attempt in range(2):
        result = subprocess.run(cmd + ["--execute"], capture_output=True, text=True, env=env, timeout=60)
        assert result.returncode == 0, result.stdout + result.stderr
        if attempt:
            assert "[complete smoke]" in result.stdout
    assert (run_root / "smoke/pretrain/contrast_masked_seed42/step0000020.ckpt").is_file()

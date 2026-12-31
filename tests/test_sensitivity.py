"""Regression tests for sweep fairness, retrieval metrics, and exact CPU resume."""

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import pytorch_lightning as pl
from shapely.geometry import Polygon

from scripts._sensitivity_utils import (class_ap, core_grid, identity_scores, mask_count,
                                        read_json, tokenizer_config, validate_split, write_json)
from scripts._sensitivity_training import (StepBatchSampler, SweepDataModule,
                                            SweepPretrainModule, SweepCheckpoint)
from scripts.prepare_sensitivity import generate_configs, prepare_protocol


def test_core_grid_and_configs(tmp_path):
    grid = core_grid()
    assert len(grid) == len(set(grid)) == 13
    import yaml
    base = yaml.safe_load(Path("configs/pretrain_4gpu.yaml").read_text())
    entries = generate_configs(base, tmp_path / "cfg", "runs/test_core", "runs/test_protocol")
    assert len(entries) == 39
    assert sum(e["confirm_80k"] for e in entries) == 9
    assert len({e["config"] for e in entries}) == 39
    configs = [yaml.safe_load(Path(e["config"]).read_text()) for e in entries]
    assert all(c["data"]["seed"] == 42 and c["model"]["max_steps"] == 80000 for c in configs)
    assert all(c["model"]["n_points"] == c["data"]["tokenizer"]["n_points"] for c in configs)


def test_ties_and_self_exclusion():
    scores = identity_scores(np.ones((20, 20)))
    np.testing.assert_allclose(scores["recall_at_1"], .05)
    np.testing.assert_allclose(scores["recall_at_5"], .25)
    np.testing.assert_allclose(identity_scores(np.eye(5))["recall_at_1"], 1)
    # Removing self, rather than setting its relevance to 0, gives perfect AP.
    sim = np.array([[1, .9, 0, 0], [.9, 1, 0, 0], [0, 0, 1, .9], [0, 0, .9, 1]])
    np.testing.assert_allclose(class_ap(sim, np.array([0, 0, 1, 1])), 1)
    with pytest.raises(ValueError):
        identity_scores(np.array([[np.nan]]))


def test_tokenizer_metadata():
    hp = {"n_points": 128, "d_in": 4, "tokenizer_config": {
        "n_points": 128, "corner_deg": 45, "use_radius": True, "global_mode": "none"}}
    assert tokenizer_config(hp).corner_deg == 45
    with pytest.raises(ValueError):
        tokenizer_config(hp, global_mode="full")
    assert tokenizer_config(hp, global_mode="full", allow_override=True).global_mode == "full"
    with pytest.raises(ValueError):
        tokenizer_config({**hp, "n_points": 64})


def test_mask_zero_and_empty_loss():
    from polygon_ssl.lightning_modules.pretrain import PolygonPretrainModule
    from polygon_ssl.models.heads import masked_reconstruction_loss
    module = PolygonPretrainModule(n_points=16, d_model=16, n_heads=2, n_layers=1, d_ff=32, mask_ratio=0)
    assert not module._random_mask(2, torch.device("cpu")).any()
    x = torch.empty(0, 3, requires_grad=True)
    loss = masked_reconstruction_loss(x, x)["loss_recon"]
    assert loss.item() == 0 and torch.isfinite(loss)
    loss.backward()
    assert mask_count(64, .4) == 26
    with pytest.raises(ValueError):
        mask_count(64, 1.1)


def test_sharding_resume_and_split():
    ids = np.arange(48)
    first = list(StepBatchSampler(ids, 4, 0, 2, 42, 0, 10))
    second = list(StepBatchSampler(ids, 4, 1, 2, 42, 0, 10))
    assert all(not (set(a) & set(b)) for a, b in zip(first, second))
    assert list(StepBatchSampler(ids, 4, 0, 2, 42, 4, 10)) == first[4:]
    with pytest.raises(ValueError):
        validate_split({"train": [0, 1], "val": [1, 2]}, 3)


@pytest.fixture
def protocol(tmp_path):
    import geopandas as gpd
    from polygon_ssl.data.shape_cls import SHAPE_CLASSES
    def polygon(i):
        angle = np.linspace(0, 2*np.pi, 7, endpoint=False)
        r = np.array([1, .8, 1.1, .7, 1.2, .9, 1.0]) + i * .002
        return Polygon(np.c_[r*np.cos(angle), r*np.sin(angle)])
    geoms = [polygon(i) for i in range(200)]
    corpus = tmp_path / "corpus.parquet"
    pd.DataFrame({"geometry": [g.wkb for g in geoms], "nverts": [7]*200}).to_parquet(corpus)
    yan = tmp_path / "yan.shp"
    gpd.GeoDataFrame({"name": [c for c in SHAPE_CLASSES for _ in range(20)], "geometry": geoms},
                     crs="EPSG:32631").to_file(yan)
    transfer = tmp_path / "transfer.parquet"
    pd.DataFrame({"geometry": [g.wkb for g in geoms[:20]],
                  "source_city": ["A"]*10 + ["B"]*10}).to_parquet(transfer)
    root = tmp_path / "protocol"
    args = SimpleNamespace(protocol=str(root), corpus=str(corpus), yan=str(yan), transfer=str(transfer))
    prepare_protocol(args)
    return root, corpus


def tiny_config(root, corpus, run_dir):
    return {"seed": 42, "run_dir": str(run_dir), "devices": 1, "accelerator": "cpu",
            "precision": "32-true", "strategy": "auto", "val_check_interval": 2,
            "checkpoint_steps": [2, 4], "stop_after_steps": 2,
            "data": {"parquet_path": str(corpus), "batch_size": 4, "num_workers": 0, "seed": 42,
                     "tokenizer": {"n_points": 16, "corner_deg": 30., "use_radius": True, "global_mode": "none"}},
            "model": {"n_points": 16, "d_in": 4, "d_model": 16, "n_heads": 2, "n_layers": 1,
                      "d_ff": 32, "mask_ratio": .4, "max_steps": 6, "warmup_steps": 1,
                      "dropout": .1, "gather_contrastive": True},
            "experiment": {"config_id": "n016_r40", "protocol": str(root), "version": 1}}


def fit(cfg, stop, resume=None):
    torch.set_num_threads(1)
    pl.seed_everything(42, workers=True)
    start = 0 if resume is None else torch.load(resume, weights_only=False)["global_step"]
    module = SweepPretrainModule(cfg)
    trainer = pl.Trainer(accelerator="cpu", devices=1, max_steps=stop, precision="32-true",
                         logger=False, enable_progress_bar=False, enable_model_summary=False,
                         enable_checkpointing=False, use_distributed_sampler=False, num_sanity_val_steps=0,
                         val_check_interval=2, check_val_every_n_epoch=None,
                         callbacks=[SweepCheckpoint(cfg, stop)])
    trainer.fit(module, datamodule=SweepDataModule(cfg, start, stop), ckpt_path=resume)
    return module


def test_training_resume_matches_uninterrupted(protocol, tmp_path):
    root, corpus = protocol
    cfg = tiny_config(root, corpus, tmp_path / "resumed")
    continuous_cfg = copy.deepcopy(cfg)
    continuous_cfg["run_dir"] = str(tmp_path / "continuous")
    uninterrupted = fit(continuous_cfg, 4)
    fit(cfg, 2)
    ckpt = Path(cfg["run_dir"]) / "step0000002.ckpt"
    resumed = fit(cfg, 4, str(ckpt))
    for key, value in uninterrupted.state_dict().items():
        torch.testing.assert_close(resumed.state_dict()[key], value, rtol=0, atol=0)
    saved = torch.load(Path(cfg["run_dir"]) / "step0000004.ckpt", weights_only=False)
    assert saved["global_step"] == 4
    assert saved["hyper_parameters"]["tokenizer_config"]["global_mode"] == "none"
    assert saved["hyper_parameters"]["max_steps"] == 6
    # Standard original-class loader remains compatible with new checkpoints.
    from polygon_ssl.lightning_modules.pretrain import PolygonPretrainModule
    loaded = PolygonPretrainModule.load_from_checkpoint(str(ckpt), weights_only=False)
    assert loaded.hparams.n_points == 16


def test_full_evaluation_pipeline(protocol, tmp_path):
    import subprocess
    import sys
    root, corpus = protocol
    cfg = tiny_config(root, corpus, tmp_path / "eval_model")
    fit(cfg, 2)
    out = tmp_path / "eval"
    command = [sys.executable, "scripts/eval_sensitivity.py", "--ckpt",
               str(Path(cfg["run_dir"]) / "step0000002.ckpt"), "--protocol", str(root),
               "--out-dir", str(out), "--device", "cpu", "--probe-epochs", "2", "--batch-size", "16"]
    import os
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    result = subprocess.run(command, capture_output=True, text=True, env=env)
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(pd.read_csv(out / "probe_metrics.csv")) == 15
    assert len(pd.read_csv(out / "reconstruction_objects.csv")) == 2
    assert len(pd.read_csv(out / "transfer_metrics.csv")) == 5
    assert len(list(out.glob("*_SUCCESS.json"))) == 4


def test_pretrain_cli_and_summary(protocol, tmp_path):
    import subprocess
    import sys
    import os
    import yaml
    root, corpus = protocol
    cfg = tiny_config(root, corpus, tmp_path / "cli")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    result = subprocess.run([sys.executable, "scripts/pretrain.py", "--config", str(path)],
                            capture_output=True, text=True, env=env)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (Path(cfg["run_dir"]) / "step0000002.ckpt").exists()
    from scripts.summarize_sensitivity import summarize, plot
    evaluation = tmp_path / "summary_input"
    # Different downstream variance must not increase the pretraining replicate count.
    for seed in (42, 43, 44):
        run = evaluation / str(seed)
        write_json(run / "metadata.json", {"config_id": "n064_r40", "pretrain_seed": seed,
                   "step": 30000, "tokenizer": {"n_points": 64}, "mask_ratio": .4, "probe_epochs": 100})
        write_json(run / "shape_SUCCESS.json", {})
        pd.DataFrame([{"downstream_seed": s, "per_class": 10, "macro_f1": .5+.01*(seed-42),
                       "accuracy": .6} for s in range(101, 106)]).to_csv(run / "probe_metrics.csv", index=False)
        pd.DataFrame([{"complexity": "all", "transform": "orig", "map": .5,
                       "recall_at_1": .8}]).to_csv(run / "shape_retrieval_metrics.csv", index=False)
    frame, table = summarize(evaluation, tmp_path / "summary")
    assert table.n_pretrain.iloc[0] == 3
    assert table.sd_pretrain.iloc[0] == pytest.approx(.01)
    plot(frame, tmp_path / "summary")
    assert (tmp_path / "summary" / "core_step30000.png").exists()

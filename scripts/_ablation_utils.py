"""Experiment definitions and checks shared by the component-ablation CLIs."""
from __future__ import annotations

import copy
from dataclasses import asdict
from pathlib import Path

from scripts._sensitivity_utils import file_sha256, object_hash, read_json

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 43, 44)
TASKS = ("shape", "reconstruction", "transfer", "cost", "token_roll")
VARIANTS = {
    "full": {"mask_ratio": .4, "lambda_rec": 1., "lambda_con": 1.,
             "position_bias": "cyclic", "resample_mode": "corner_preserving"},
    "contrast_masked": {"mask_ratio": .4, "lambda_rec": 0., "lambda_con": 1.,
                        "position_bias": "cyclic", "resample_mode": "corner_preserving"},
    "contrast_clean": {"mask_ratio": 0., "lambda_rec": 0., "lambda_con": 1.,
                       "position_bias": "cyclic", "resample_mode": "corner_preserving"},
    "recon_only": {"mask_ratio": .4, "lambda_rec": 1., "lambda_con": 0.,
                   "position_bias": "cyclic", "resample_mode": "corner_preserving"},
    "linear_bias": {"mask_ratio": .4, "lambda_rec": 1., "lambda_con": 1.,
                    "position_bias": "linear", "resample_mode": "corner_preserving"},
    "uniform_sample": {"mask_ratio": .4, "lambda_rec": 1., "lambda_con": 1.,
                       "position_bias": "cyclic", "resample_mode": "equal_arclength"},
}
REUSE_IDS = {"full": "n064_r40", "contrast_clean": "n064_r00"}
# Audited pre-change source bundle used by the completed full80 experiments.
# Default-path numerical compatibility is covered by tests/test_ablation.py.
LEGACY_SOURCE_HASH = "c6ccb0311ca6bea7d3209b9761cc4ad18531da02979d1c4fa08e3e9027e72924"


def write_once(path, text):
    path = Path(path)
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise FileExistsError(f"Different file exists: {path}; use a new experiment directory")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(text)


def world_size(cfg):
    devices = cfg["devices"]
    count = len(devices) if isinstance(devices, list) else devices
    return count * cfg.get("num_nodes", 1)


def semantic_config(cfg):
    """Compare training conditions, allowing output names and save cadence to differ."""
    from polygon_ssl.tokenizer.tokenizer import TokenizerConfig
    cfg = copy.deepcopy(cfg)
    for name in ("run_dir", "experiment", "stop_after_steps", "checkpoint_steps"):
        cfg.pop(name, None)
    cfg["num_nodes"] = cfg.get("num_nodes", 1)
    cfg["data"]["tokenizer"] = asdict(TokenizerConfig(**cfg["data"]["tokenizer"]))
    cfg["data"]["parquet_path"] = str(Path(cfg["data"]["parquet_path"]).resolve())
    model = cfg["model"]
    model.setdefault("position_bias", "cyclic")
    model.setdefault("lambda_rec", 1.)
    # Old r=0 runs had lambda_rec=1 but an empty masked set: same zero loss.
    if model["mask_ratio"] == 0:
        model["lambda_rec"] = 0.
    return cfg


def verify_checkpoint(path, cfg, protocol_hash, step, allowed_sources=None):
    """Validate saved training conditions, not just the checkpoint filename."""
    import torch
    from polygon_ssl.tokenizer.tokenizer import TokenizerConfig
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if saved.get("global_step") != step:
        raise ValueError(f"Wrong training step: {path}")
    if saved.get("sensitivity_protocol_hash") != protocol_hash:
        raise ValueError(f"Different/missing frozen protocol: {path}")
    actual_cfg = saved.get("sensitivity_config")
    if actual_cfg is None or semantic_config(actual_cfg) != semantic_config(cfg):
        raise ValueError(f"Training configuration mismatch (including batch, seed, losses, tokenizer): {path}")
    if saved.get("sensitivity_world_size") != world_size(cfg):
        raise ValueError(f"World size differs: {path}")
    hp = saved["hyper_parameters"]
    if hp.get("pretrain_seed") != cfg["seed"]:
        raise ValueError(f"Pretraining seed differs: {path}")
    expected_model = semantic_config(cfg)["model"]
    actual_model = {key: hp.get(key, {"lambda_rec": 1., "position_bias": "cyclic"}.get(key))
                    for key in expected_model}
    if actual_model.get("mask_ratio") == 0:
        actual_model["lambda_rec"] = 0.
    if actual_model != expected_model:
        raise ValueError(f"Checkpoint hyperparameters disagree with saved configuration: {path}")
    if (not hp.get("tokenizer_config") or asdict(TokenizerConfig(**hp["tokenizer_config"]))
            != asdict(TokenizerConfig(**cfg["data"]["tokenizer"]))):
        raise ValueError(f"Checkpoint tokenizer differs: {path}")
    source = saved.get("sensitivity_provenance", {}).get("source_hash")
    if allowed_sources is not None and source not in allowed_sources:
        raise ValueError(f"Unreviewed training source {source} in {path}; use --fresh to retrain controls")
    return {"step": step, "pretrain_seed": hp["pretrain_seed"],
            "source_config_id": hp.get("config_id"), "training_source_hash": source,
            "packages": saved.get("sensitivity_provenance", {}).get("packages", {}),
            "checkpoint_hash": file_sha256(path)}


def evaluation_source_hash():
    paths = list((ROOT / "polygon_ssl").rglob("*.py"))
    paths += [ROOT / "scripts" / name for name in (
        "eval_sensitivity.py", "eval_transfer_invariance.py", "viz_reconstruction.py",
        "_sensitivity_utils.py", "_sensitivity_training.py")]
    return object_hash({p.relative_to(ROOT).as_posix(): file_sha256(p) for p in sorted(paths)})


def load_plan(manifest):
    """An immutable plan cannot silently switch configurations or reuse weights."""
    import yaml
    manifest = Path(manifest)
    settings = read_json(manifest.parent / "settings.json")
    if file_sha256(manifest) != settings["manifest_hash"]:
        raise ValueError("Manifest changed; generate a new experiment directory")
    if file_sha256(Path(settings["protocol"]) / "protocol.json") != settings["protocol_hash"]:
        raise ValueError("Frozen protocol changed")
    entries = read_json(manifest)
    for row in entries:
        if file_sha256(row["config"]) != row["config_hash"]:
            raise ValueError(f"Config changed: {row['config']}")
        cfg = yaml.safe_load(Path(row["config"]).read_text(encoding="utf-8"))
        if cfg["seed"] != row["pretrain_seed"] or cfg["experiment"]["config_id"] != row["config_id"]:
            raise ValueError("Manifest/config identity mismatch")
    return entries, settings


def eval_folder(row, settings):
    return Path(settings["eval_root"]) / row["config_id"] / f"seed{row['pretrain_seed']}" / "step0080000"


def evaluation_binding(row, settings, checkpoint_hash, device):
    return {"config_id": row["config_id"], "pretrain_seed": row["pretrain_seed"],
            "checkpoint_hash": checkpoint_hash, "protocol_hash": settings["protocol_hash"],
            "eval_batch_size": settings["eval_batch_size"], "probe_epochs": 100,
            "device": device, "evaluation_source_hash": evaluation_source_hash()}


def verify_evaluation(row, settings, device=None):
    """Require task markers to describe this same complete evaluation."""
    folder = eval_folder(row, settings)
    meta = read_json(folder / "metadata.json")
    binding = read_json(folder / "ablation_binding.json")
    digest = file_sha256(row["checkpoint"])
    expected = evaluation_binding(row, settings, digest, device or meta["device"])
    if binding != expected:
        raise ValueError(f"Evaluation binding changed: {folder}")
    for key in ("config_id", "pretrain_seed", "checkpoint_hash", "protocol_hash",
                "eval_batch_size", "probe_epochs", "device"):
        if meta[key] != expected[key]:
            raise ValueError(f"Evaluation metadata mismatch: {key} in {folder}")
    if meta["step"] != 80000:
        raise ValueError(f"Expected 80k evaluation: {folder}")
    for task in TASKS:
        if read_json(folder / f"{task}_SUCCESS.json") != meta:
            raise ValueError(f"Task marker mismatch: {task} in {folder}")
    return meta

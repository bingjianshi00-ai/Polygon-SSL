"""Small shared helpers for the controlled N/mask sweep (no training on import)."""

from __future__ import annotations

import hashlib
import json
import warnings
import subprocess
from importlib.metadata import version, PackageNotFoundError
from dataclasses import asdict
from pathlib import Path

import numpy as np


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def object_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def training_provenance():
    root = Path(__file__).resolve().parents[1]
    paths = list((root / "polygon_ssl").rglob("*.py"))
    paths += [root / "scripts" / name for name in
              ("pretrain.py", "_sensitivity_utils.py", "_sensitivity_training.py")]
    hashes = {p.relative_to(root).as_posix(): file_sha256(p) for p in sorted(paths)}
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                                text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unavailable"
    packages = {}
    for name in ("torch", "pytorch-lightning", "numpy", "shapely", "pyarrow"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = "unavailable"
    return {"git_commit": commit, "source_hash": object_hash(hashes), "source_files": hashes,
            "packages": packages}


def mask_count(n, ratio):
    if n < 3 or not 0 <= ratio <= 1:
        raise ValueError("n_points >= 3 and 0 <= mask_ratio <= 1 are required")
    return 0 if ratio == 0 else min(n, max(1, round(n * ratio)))


def core_grid():
    pairs = {(n, 0.4) for n in (16, 32, 64, 128, 256)}
    pairs |= {(64, r) for r in (0.1, 0.25, 0.4, 0.6, 0.75)}
    pairs |= {(n, r) for n in (32, 64, 128) for r in (0.25, 0.4, 0.75)}
    return [(f"n{n:03d}_r{round(100*r):02d}", n, r) for n, r in sorted(pairs)]


def tokenizer_config(hp, config_path=None, global_mode=None, allow_override=False):
    """New checkpoints carry tokenizer_config; old ones accept an explicit YAML."""
    from polygon_ssl.tokenizer.tokenizer import TokenizerConfig
    saved = hp.get("tokenizer_config")
    if config_path:
        import yaml
        supplied = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))["data"]["tokenizer"]
        if saved and asdict(TokenizerConfig(**supplied)) != asdict(TokenizerConfig(**saved)):
            raise ValueError("YAML tokenizer differs from checkpoint tokenizer_config")
        saved = supplied
    if saved:
        cfg = TokenizerConfig(**saved)
    else:
        warnings.warn("Legacy checkpoint has no tokenizer metadata; using corner_deg=30 and explicit/default global mode.")
        cfg = TokenizerConfig(n_points=hp.get("n_points", 64),
                              use_radius=hp.get("d_in", 4) == 4,
                              global_mode=global_mode or "full")
    if global_mode is not None and cfg.global_mode != global_mode:
        if not allow_override:
            raise ValueError("global_mode differs from training; pass --allow-tokenizer-override for an intentional inference ablation")
        cfg.global_mode = global_mode
    if cfg.n_points != hp.get("n_points", cfg.n_points) or cfg.d_in != hp.get("d_in", cfg.d_in):
        raise ValueError("Tokenizer N/d_in does not match encoder architecture")
    return cfg


def validate_split(split, n):
    keys = ("train", "val", "test") if "test" in split else ("train", "val")
    arrays = [np.asarray(split[k], dtype=np.int64) for k in keys]
    if any(len(a) == 0 for a in arrays):
        raise ValueError("Every split must be non-empty")
    joined = np.concatenate(arrays)
    if len(joined) != n or not np.array_equal(np.sort(joined), np.arange(n)):
        raise ValueError("Split must cover every object exactly once, without overlap")
    return dict(zip(keys, arrays))


def identity_scores(sim, atol=1e-7):
    """Per-query expected R@k under random tie breaking, including the true item."""
    sim = np.asarray(sim, dtype=np.float64)
    if sim.ndim != 2 or sim.shape[0] != sim.shape[1] or len(sim) == 0:
        raise ValueError("Identity retrieval requires a non-empty square similarity matrix")
    if not np.isfinite(sim).all() or not np.isfinite(atol) or atol < 0:
        raise ValueError("Non-finite similarities or negative tie tolerance")
    target = np.diag(sim)[:, None]
    higher = (sim > target + atol).sum(1)
    tied = (np.abs(sim - target) <= atol).sum(1)
    return {"recall_at_1": np.clip((1 - higher) / tied, 0, 1),
            "recall_at_5": np.clip((5 - higher) / tied, 0, 1),
            "expected_rank": higher + (tied + 1) / 2,
            "tied_count": tied}


def class_ap(sim, labels, groups=None):
    """Exclude self/same-source duplicates BEFORE ranking; tied scores use grouped AP."""
    from sklearn.metrics import average_precision_score
    sim = np.asarray(sim)
    labels = np.asarray(labels)
    if sim.shape != (len(labels), len(labels)) or not np.isfinite(sim).all():
        raise ValueError("Expected a finite square class-retrieval matrix")
    groups = np.arange(len(labels)) if groups is None else np.asarray(groups)
    aps = np.full(len(labels), np.nan)
    for i in range(len(labels)):
        keep = groups != groups[i]
        relevant = labels[keep] == labels[i]
        if relevant.any():
            aps[i] = average_precision_score(relevant, sim[i, keep])
    return aps


def geometry_ids(geoms):
    # Normalization catches exact cyclic/orientation duplicates, not approximate shapes.
    import shapely
    return [hashlib.sha256(shapely.normalize(g).wkb).hexdigest() for g in geoms]


def complexity(geom):
    from polygon_ssl.tokenizer.resample import prepare_ring, turning_angles
    ring = prepare_ring(np.asarray(geom.exterior.coords)[:, :2])
    angles = turning_angles(ring)
    k = int((np.abs(angles) >= np.deg2rad(30)).sum())
    group = "le8" if k <= 8 else "9to16" if k <= 16 else "17to32" if k <= 32 else "gt32"
    return {"n_vertices": len(ring), "k30": k, "concave_count": int((angles < -1e-8).sum()),
            "complexity": group}


def classification_metrics(y, pred, classes):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
    return {"accuracy": float(accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, labels=classes, average="macro", zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred))}


def split_by_geometry(labels, ids, seed=42):
    """Stratified 60/20/20 split of exact-geometry groups, not individual copies."""
    labels, ids = np.asarray(labels), np.asarray(ids)
    rng = np.random.default_rng(seed)
    split = {"train": [], "val": [], "test": []}
    for group in np.unique(ids):
        if len(np.unique(labels[ids == group])) != 1:
            raise ValueError("An identical geometry has conflicting labels; resolve it before splitting")
    for cls in np.unique(labels):
        groups = np.unique(ids[labels == cls])
        if len(groups) < 5:
            raise ValueError("At least five distinct geometries per class are needed")
        rng.shuffle(groups)
        a, b = round(.6 * len(groups)), round(.8 * len(groups))
        for name, part in zip(split, (groups[:a], groups[a:b], groups[b:])):
            split[name].extend(np.flatnonzero(np.isin(ids, part)).tolist())
    return {k: sorted(v) for k, v in split.items()}

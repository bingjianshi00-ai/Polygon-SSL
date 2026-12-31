#!/usr/bin/env python
"""Write the 13-config core sweep and immutable data manifests; never train."""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import yaml

from scripts._sensitivity_utils import (core_grid, file_sha256, geometry_ids, mask_count,
                                        object_hash, read_json, split_by_geometry, write_json)


def generate_configs(base, out_dir, run_root, protocol):
    """Shared fixed settings; data.seed remains fixed while training seeds vary."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for name, n, r in core_grid():
        for seed in (42, 43, 44):
            cfg = copy.deepcopy(base)
            cfg["seed"] = seed
            cfg["run_dir"] = f"{run_root}/pretrain/{name}/seed{seed}"
            cfg["stop_after_steps"] = 30000
            cfg["checkpoint_steps"] = [10000, 30000, 80000]
            cfg["data"]["seed"] = 42
            cfg["data"]["tokenizer"].update(n_points=n, corner_deg=30.0, use_radius=True, global_mode="none")
            cfg["model"].update(n_points=n, d_in=4, mask_ratio=r, max_steps=80000,
                                 warmup_steps=3000, gather_contrastive=True)
            cfg["experiment"] = {"config_id": name, "protocol": str(protocol), "version": 1}
            path = out_dir / f"{name}_seed{seed}.yaml"
            content = yaml.safe_dump(cfg, sort_keys=False)
            if path.exists() and path.read_text(encoding="utf-8") != content:
                raise FileExistsError(f"Refusing to replace a different config: {path}; use a new output directory")
            path.write_text(content, encoding="utf-8")
            entries.append({"config_id": name, "n_points": n, "mask_ratio": r,
                            "mask_count": mask_count(n, r), "mask_ratio_effective": mask_count(n, r)/n,
                            "pretrain_seed": seed, "config": path.as_posix(),
                            "run_dir": cfg["run_dir"], "confirm_80k": n in (32, 64, 128) and r == .4})
    write_json(out_dir / "manifest.json", entries)
    return entries


def prepare_protocol(args):
    import pyarrow.parquet as pq
    import shapely
    from polygon_ssl.data.shape_cls import YanShapeDataset, subsample_per_class
    root = Path(args.protocol)
    path = root / "protocol.json"
    if path.exists():
        raise FileExistsError(f"Protocol already exists: {path}; reuse it or choose a new directory")
    root.mkdir(parents=True, exist_ok=True)
    parquet = pq.ParquetFile(args.corpus)
    n = parquet.metadata.num_rows
    n_val = max(1, int(.01 * n))
    if n < 100:
        raise ValueError("At least 100 pretraining rows required")
    # Save validation IDs only; training is their complement in original row order.
    val = np.sort(np.random.default_rng(42).choice(n, n_val, replace=False))
    np.savez_compressed(root / "pretrain_split.npz", val=val, n_rows=np.array(n))
    ds = YanShapeDataset(args.yan)
    labels = ds.labels.numpy()
    ids = geometry_ids(ds.geoms)
    split = split_by_geometry(labels, ids, seed=42)
    fewshot = {}
    for seed in range(101, 106):
        for budget in (5, 10):
            idx = subsample_per_class(np.array(split["train"]), labels, budget, seed=seed)
            if len(idx) != budget * len(np.unique(labels)):
                raise ValueError("Insufficient few-shot training objects")
            fewshot[f"{seed}_{budget}"] = idx.tolist()
    write_json(root / "yan_split.json", {"split": split, "fewshot": fewshot,
                                         "geometry_ids": ids, "labels": labels.tolist()})
    rec = np.random.default_rng(7).choice(val, min(3000, len(val)), replace=False)
    np.save(root / "reconstruction_ids.npy", np.sort(rec))
    # Fixed city samples, independent of model and evaluation order.
    transfer = pq.read_table(args.transfer, columns=["source_city"]).to_pandas()
    rng = np.random.default_rng(42)
    city_ids = {}
    for city in sorted(transfer.source_city.unique()):
        pool = np.flatnonzero(transfer.source_city.to_numpy() == city)
        city_ids[str(city)] = np.sort(rng.choice(pool, min(2000, len(pool)), replace=False)).tolist()
    write_json(root / "transfer_ids.json", city_ids)
    files = ["pretrain_split.npz", "yan_split.json", "reconstruction_ids.npy", "transfer_ids.json"]
    protocol = {"version": 1, "split_seed": 42, "eval_seed": 7,
                "pretrain_seeds": [42, 43, 44], "downstream_seeds": list(range(101, 106)),
                "corpus": {"path": args.corpus, "sha256": file_sha256(args.corpus), "n_rows": n},
                "yan": {"path": args.yan, "geometry_hash": object_hash(ids), "label_hash": object_hash(labels.tolist())},
                "transfer": {"path": args.transfer, "sha256": file_sha256(args.transfer)},
                "files": {f: file_sha256(root / f) for f in files},
                "retrieval_tie_atol": 1e-7, "reconstruction_mask_ratio": .4}
    write_json(path, protocol)
    print(f"wrote {path}: {n-n_val} train / {n_val} held out, {len(ds)} Yan objects")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", default="configs/pretrain_4gpu.yaml")
    ap.add_argument("--out-dir", default="configs/sensitivity_core")
    ap.add_argument("--run-root", default="runs/ijgis_sensitivity")
    ap.add_argument("--protocol", default="runs/ijgis_sensitivity/protocol")
    ap.add_argument("--prepare-data", action="store_true")
    ap.add_argument("--corpus", default="data/pretrain/corpus.parquet")
    ap.add_argument("--yan", default="data/downstream/building_shapes/data/test_5010.shp")
    ap.add_argument("--transfer", default="data/transfer/transfer_corpus_50k_city.parquet")
    ap.add_argument("--batch-size", type=int, default=None, help="per GPU; apply to ALL configurations")
    ap.add_argument("--devices", type=int, nargs="+", default=None)
    args = ap.parse_args()
    base = yaml.safe_load(Path(args.base).read_text(encoding="utf-8"))
    base["data"]["parquet_path"] = args.corpus
    if args.batch_size is not None:
        if args.batch_size < 1:
            ap.error("batch size must be positive")
        base["data"]["batch_size"] = args.batch_size
    if args.devices is not None:
        base["devices"] = args.devices
    if args.prepare_data:
        prepare_protocol(args)
    entries = generate_configs(base, args.out_dir, args.run_root, args.protocol)
    print(f"wrote {len(entries)} runs (13 configurations x 3 seeds), 9 confirmation runs")


if __name__ == "__main__":
    main()

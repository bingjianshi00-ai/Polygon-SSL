#!/usr/bin/env python
"""Prepare six matched component ablations; no training is started."""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml

from scripts._ablation_utils import (LEGACY_SOURCE_HASH, REUSE_IDS, SEEDS, VARIANTS,
                                     verify_checkpoint, world_size, write_once)
from scripts._sensitivity_utils import file_sha256, training_provenance


def prepare(base_path, out_dir, run_root, protocol, reuse_root=None, global_mode="full"):
    if global_mode not in {"full", "no_area", "none"}:
        raise ValueError("Unknown global feature mode")
    if reuse_root and global_mode != "full":
        raise ValueError("Non-full inputs require fresh pretraining; legacy controls use full inputs")
    from scripts._sensitivity_training import verify_protocol
    verify_protocol(protocol)
    protocol_hash = file_sha256(Path(protocol) / "protocol.json")
    base = yaml.safe_load(Path(base_path).read_text(encoding="utf-8"))
    base["data"]["tokenizer"].update(n_points=64, corner_deg=30., use_radius=True, global_mode=global_mode)
    base["model"].update(n_points=64, d_in=4, g_in=6, max_steps=80000,
                         warmup_steps=3000, gather_contrastive=True)
    if base.get("accumulate_grad_batches", 1) != 1:
        raise ValueError("This protocol uses no gradient accumulation")
    source = training_provenance()
    files, entries = {}, []
    for name, variant in VARIANTS.items():
        for seed in SEEDS:
            cfg = copy.deepcopy(base)
            cfg.update(seed=seed, run_dir=f"{run_root}/pretrain/{name}/seed{seed}",
                       stop_after_steps=80000, checkpoint_steps=[10000, 30000, 50000, 80000])
            cfg["data"]["seed"] = 42
            cfg["data"]["tokenizer"]["resample_mode"] = variant["resample_mode"]
            cfg["model"].update({k: v for k, v in variant.items() if k != "resample_mode"})
            cfg["experiment"] = {"config_id": name, "protocol": str(protocol), "version": 1,
                                 "family": "component_ablation"}
            path = Path(out_dir) / f"{name}_seed{seed}.yaml"
            content = yaml.safe_dump(cfg, sort_keys=False)
            import hashlib
            row = {"config_id": name, "pretrain_seed": seed, "config": path.as_posix(),
                   "config_hash": hashlib.sha256(content.encode("utf-8")).hexdigest(),
                   "run_dir": cfg["run_dir"], "reuse": bool(reuse_root and name in REUSE_IDS),
                   "checkpoint": str(Path(cfg["run_dir"]) / "step0080000.ckpt")}
            if row["reuse"]:
                source_id = REUSE_IDS[name]
                ckpt = Path(reuse_root) / "pretrain" / source_id / f"seed{seed}" / "step0080000.ckpt"
                if not ckpt.is_file():
                    raise FileNotFoundError(f"Missing reusable model: {ckpt}; supply --fresh to train all 18 runs")
                proof = verify_checkpoint(ckpt, cfg, protocol_hash, 80000,
                                          {LEGACY_SOURCE_HASH, source["source_hash"]})
                if proof["source_config_id"] != source_id:
                    raise ValueError(f"Wrong legacy model identity: {ckpt}")
                row.update(checkpoint=ckpt.as_posix(), reuse_proof=proof)
            entries.append(row)
            files[path] = content
    manifest_text = json.dumps(entries, ensure_ascii=False, indent=2) + "\n"
    import hashlib
    settings = {"version": 1, "base": str(base_path), "run_root": str(run_root),
                "eval_root": f"{run_root}/eval", "protocol": str(protocol), "protocol_hash": protocol_hash,
                "manifest_hash": hashlib.sha256(manifest_text.encode()).hexdigest(),
                "training_source_hash": source["source_hash"], "packages": source["packages"],
                "eval_batch_size": 128, "target_step": 80000, "pretrain_seeds": list(SEEDS),
                "world_size": world_size(base), "microbatch": base["data"]["batch_size"],
                "global_batch": world_size(base) * base["data"]["batch_size"],
                "n_reused": sum(r["reuse"] for r in entries), "n_train": sum(not r["reuse"] for r in entries)}
    files[Path(out_dir) / "manifest.json"] = manifest_text
    files[Path(out_dir) / "settings.json"] = json.dumps(settings, ensure_ascii=False, indent=2) + "\n"
    # Check every destination before writing any of them.
    for path, text in files.items():
        if path.exists() and path.read_text(encoding="utf-8") != text:
            raise FileExistsError(f"Existing plan differs: {path}; choose a new --out-dir and --run-root")
    for path, text in files.items():
        write_once(path, text)
    return entries, settings


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", default="configs/pretrain_4gpu.yaml")
    ap.add_argument("--out-dir", default="configs/ablation_full80_v1")
    ap.add_argument("--run-root", default="runs/ablation_full80_v1")
    ap.add_argument("--protocol", default="runs/ijgis_sensitivity/protocol")
    ap.add_argument("--reuse-root", default="runs/server2g_full_v1")
    ap.add_argument("--fresh", action="store_true", help="train all six variants from scratch")
    ap.add_argument("--global-mode", choices=["full", "no_area", "none"], default="full")
    args = ap.parse_args()
    entries, settings = prepare(args.base, args.out_dir, args.run_root, args.protocol,
                                None if args.fresh else args.reuse_root, global_mode=args.global_mode)
    print(f"READY: {len(entries)} models; reuse={settings['n_reused']}, new training={settings['n_train']}; "
          f"global batch={settings['global_batch']}; all evaluated at 80k. No training started.")


if __name__ == "__main__":
    main()

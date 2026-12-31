#!/usr/bin/env python
"""Sequential component ablations: preview by default, run with --execute."""
from __future__ import annotations

import argparse
import copy
import json
import shlex
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml

from scripts._ablation_utils import (ROOT, TASKS, eval_folder, evaluation_binding, load_plan,
                                     verify_checkpoint, verify_evaluation, write_once)
from scripts._sensitivity_utils import file_sha256, read_json, training_provenance, write_json


def check_checkpoint(row, settings, cfg, path=None, step=80000):
    path = Path(path or row["checkpoint"])
    source = (row["reuse_proof"]["training_source_hash"] if row["reuse"]
              else settings["training_source_hash"])
    proof = verify_checkpoint(path, cfg, settings["protocol_hash"], step, {source})
    if row["reuse"] and proof != row["reuse_proof"]:
        raise ValueError(f"Reusable checkpoint changed: {path}")
    if not row["reuse"]:
        import torch
        saved = torch.load(path, map_location="cpu", weights_only=False)
        if saved["sensitivity_config"] != cfg:
            raise ValueError(f"Checkpoint belongs to a different run: {path}")
    return proof


def launch(command, log, execute):
    print(shlex.join(command), flush=True)
    if not execute:
        return
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"LOG: {log}", flush=True)
    with log.open("a", encoding="utf-8") as stream:
        result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    write_json(log.with_suffix(".status.json"), {"command": command, "returncode": result.returncode})
    if result.returncode:
        raise SystemExit(f"Run failed ({result.returncode}): see {log}. Later runs were not started.")


def train(row, settings, execute):
    cfg = yaml.safe_load(Path(row["config"]).read_text(encoding="utf-8"))
    if row["reuse"]:
        if execute:
            check_checkpoint(row, settings, cfg)
        print(f"[reuse] {row['config_id']} seed{row['pretrain_seed']}: {row['checkpoint']}")
        return
    target = Path(row["checkpoint"])
    if target.exists():
        check_checkpoint(row, settings, cfg)
        print(f"[complete] {target}")
        return
    command = [sys.executable, "scripts/pretrain.py", "--config", row["config"]]
    partials = sorted(Path(row["run_dir"]).glob("step???????.ckpt"), reverse=True)
    if partials:
        partial = partials[0]
        step = int(partial.stem[4:])
        if step >= 80000:
            raise ValueError(f"Unexpected checkpoint: {partial}")
        check_checkpoint(row, settings, cfg, partial, step)
        command += ["--resume", str(partial)]
    log = Path(settings["run_root"]) / "logs" / f"{row['config_id']}_seed{row['pretrain_seed']}_train.log"
    launch(command, log, execute)
    if execute:
        check_checkpoint(row, settings, cfg)


def evaluate(row, settings, device, execute):
    folder = eval_folder(row, settings)
    command = [sys.executable, "scripts/eval_sensitivity.py", "--ckpt", row["checkpoint"],
               "--protocol", settings["protocol"], "--out-dir", str(folder),
               "--batch-size", str(settings["eval_batch_size"]), "--probe-epochs", "100",
               "--device", device, "--config-id", row["config_id"]]
    pending = list(TASKS)
    if execute:
        cfg = yaml.safe_load(Path(row["config"]).read_text(encoding="utf-8"))
        proof = check_checkpoint(row, settings, cfg)
        binding = evaluation_binding(row, settings, proof["checkpoint_hash"], device)
        if folder.exists() and any(folder.iterdir()) and not (folder / "ablation_binding.json").exists():
            raise ValueError(f"Unbound existing evaluation directory: {folder}; choose a new experiment")
        write_once(folder / "ablation_binding.json", json.dumps(binding, indent=2) + "\n")
        pending = []
        meta_path = folder / "metadata.json"
        meta = read_json(meta_path) if meta_path.exists() else None
        if meta:
            for key in ("config_id", "pretrain_seed", "checkpoint_hash", "protocol_hash",
                        "eval_batch_size", "probe_epochs", "device"):
                if meta[key] != binding[key]:
                    raise ValueError(f"Existing evaluation disagrees on {key}: {folder}")
        for task in TASKS:
            marker = folder / f"{task}_SUCCESS.json"
            if not marker.exists():
                pending.append(task)
            elif meta is None or read_json(marker) != meta:
                raise ValueError(f"Invalid task marker: {marker}")
    if pending:
        command += ["--tasks", *pending]
        log = Path(settings["run_root"]) / "logs" / f"{row['config_id']}_seed{row['pretrain_seed']}_eval.log"
        launch(command, log, execute)
    else:
        print(f"[complete] {folder}")
    if execute:
        verify_evaluation(row, settings, device)


def smoke(row, settings, execute):
    cfg = yaml.safe_load(Path(row["config"]).read_text(encoding="utf-8"))
    cfg = copy.deepcopy(cfg)
    root = Path(settings["run_root"]) / "smoke"
    name = f"{row['config_id']}_seed{row['pretrain_seed']}"
    cfg.update(run_dir=str(root / "pretrain" / name), stop_after_steps=20,
               checkpoint_steps=[20], val_check_interval=10, log_every_n_steps=1)
    cfg["data"].update(batch_size=8, num_workers=0)
    cfg["experiment"]["config_id"] = "smoke_" + row["config_id"]
    path = root / "configs" / f"{name}.yaml"
    if execute:
        write_once(path, yaml.safe_dump(cfg, sort_keys=False))
    ckpt = Path(cfg["run_dir"]) / "step0000020.ckpt"
    if ckpt.exists():
        verify_checkpoint(ckpt, cfg, settings["protocol_hash"], 20, {settings["training_source_hash"]})
        print(f"[complete smoke] {ckpt}")
        return
    launch([sys.executable, "scripts/pretrain.py", "--config", str(path)],
           root / "logs" / f"{name}.log", execute)
    if execute:
        verify_checkpoint(ckpt, cfg, settings["protocol_hash"], 20, {settings["training_source_hash"]})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default="configs/ablation_full80_v1/manifest.json")
    ap.add_argument("--stage", required=True, choices=["status", "smoke", "train", "eval", "check"])
    ap.add_argument("--config-ids", nargs="+")
    ap.add_argument("--seeds", nargs="+", type=int)
    ap.add_argument("--device", default="cuda", help="evaluation device only; training devices come from YAML")
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args()
    if Path.cwd().resolve() != ROOT:
        ap.error("Run from the project root")
    entries, settings = load_plan(args.manifest)
    if args.config_ids and not set(args.config_ids) <= {r["config_id"] for r in entries}:
        ap.error("Unknown config ID")
    if args.seeds and not set(args.seeds) <= {r["pretrain_seed"] for r in entries}:
        ap.error("Unknown seed")
    seeds = args.seeds or ([42] if args.stage == "smoke" else settings["pretrain_seeds"])
    rows = [r for r in entries if r["pretrain_seed"] in seeds
            and (not args.config_ids or r["config_id"] in args.config_ids)]
    if args.stage in {"train", "smoke"} and args.execute:
        if training_provenance()["source_hash"] != settings["training_source_hash"]:
            raise ValueError("Training source changed since preparation; create a new experiment plan")
    for row in rows:
        if args.stage == "status":
            done = sum((eval_folder(row, settings) / f"{t}_SUCCESS.json").exists() for t in TASKS)
            print(f"{row['config_id']:18s} seed{row['pretrain_seed']} "
                  f"{'reuse' if row['reuse'] else 'train'} "
                  f"ckpt={'yes' if Path(row['checkpoint']).is_file() else 'no'} tasks={done}/{len(TASKS)}")
        elif args.stage == "train":
            train(row, settings, args.execute)
        elif args.stage == "smoke":
            smoke(row, settings, args.execute)
        elif args.stage == "eval":
            evaluate(row, settings, args.device, args.execute)
        else:
            cfg = yaml.safe_load(Path(row["config"]).read_text(encoding="utf-8"))
            check_checkpoint(row, settings, cfg)
            verify_evaluation(row, settings)
            print(f"CHECK_OK: {row['config_id']} seed{row['pretrain_seed']}")
    if args.stage == "status":
        print("File counts only; use --stage check for metadata/hash validation of completed experiments.")
    elif args.stage in {"train", "eval", "smoke"} and not args.execute:
        print("Preview only. Add --execute to run.")


if __name__ == "__main__":
    main()

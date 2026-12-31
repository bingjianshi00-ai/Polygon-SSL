#!/usr/bin/env python
"""Print or sequentially execute the core sweep. Dry-run is the default."""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts._sensitivity_utils import read_json, write_json, file_sha256

ROOT = Path(__file__).resolve().parents[1]


def commands(entries, stage, protocol, eval_root, eval_batch_size=256):
    target = 80000 if stage in ("confirm", "eval80") else 30000
    for row in entries:
        if target == 80000 and not row["confirm_80k"]:
            continue
        ckpt = Path(row["run_dir"]) / f"step{target:07d}.ckpt"
        if stage in ("scan", "confirm"):
            cmd = [sys.executable, "scripts/pretrain.py", "--config", row["config"],
                   "--stop-after-steps", str(target)]
            if stage == "confirm":
                cmd += ["--resume", str(Path(row["run_dir"]) / "step0030000.ckpt")]
            yield row, cmd, ckpt
        else:
            out = Path(eval_root) / row["config_id"] / f"seed{row['pretrain_seed']}" / f"step{target:07d}"
            cmd = [sys.executable, "scripts/eval_sensitivity.py", "--ckpt", str(ckpt),
                   "--protocol", protocol, "--out-dir", str(out),
                   "--batch-size", str(eval_batch_size)]
            yield row, cmd, out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default="configs/sensitivity_core/manifest.json")
    ap.add_argument("--stage", choices=["scan", "confirm", "eval30", "eval80"], required=True)
    ap.add_argument("--protocol", default="runs/ijgis_sensitivity/protocol")
    ap.add_argument("--eval-root", default="runs/ijgis_sensitivity/eval")
    ap.add_argument("--eval-batch-size", type=int, default=256,
                    help="evaluation batch size, kept identical across configurations")
    ap.add_argument("--config-ids", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--execute", action="store_true", help="otherwise only print commands")
    args = ap.parse_args()
    if args.eval_batch_size < 1:
        ap.error("eval-batch-size must be positive")
    entries = read_json(args.manifest)
    if args.config_ids and not set(args.config_ids) <= {r["config_id"] for r in entries}:
        ap.error("unknown config ID")
    if args.seeds and not set(args.seeds) <= {r["pretrain_seed"] for r in entries}:
        ap.error("unknown seed")
    entries = [r for r in entries if (not args.config_ids or r["config_id"] in args.config_ids)
               and (not args.seeds or r["pretrain_seed"] in args.seeds)]
    for row, cmd, output in commands(entries, args.stage, args.protocol, args.eval_root,
                                     args.eval_batch_size):
        print(shlex.join(cmd), flush=True)
        if not args.execute:
            continue
        if args.stage in ("scan", "confirm"):
            if (ROOT / output).exists():
                # Never silently accept an unrelated or incomplete checkpoint.
                import torch
                import yaml
                saved = torch.load(ROOT / output, map_location="cpu", weights_only=False)
                cfg = yaml.safe_load((ROOT / row["config"]).read_text(encoding="utf-8"))
                target = 80000 if args.stage == "confirm" else 30000
                if saved.get("global_step") != target or saved.get("sensitivity_config") != cfg:
                    raise ValueError(f"Existing checkpoint does not match planned run: {output}")
                print(f"[skip] completed {output}")
                continue
            if args.stage == "confirm" and not (ROOT / Path(row["run_dir"]) / "step0030000.ckpt").exists():
                raise FileNotFoundError("Confirmation requires the exact 30k checkpoint")
            # A partially completed scan can resume a fixed 10k checkpoint.
            partial = ROOT / Path(row["run_dir"]) / "step0010000.ckpt"
            if args.stage == "scan" and partial.exists():
                cmd += ["--resume", str(partial)]
        else:
            existing = ROOT / output / "metadata.json"
            checkpoint_path = Path(cmd[cmd.index("--ckpt") + 1])
            if existing.exists():
                meta = read_json(existing)
                if (meta["checkpoint_hash"] != file_sha256(ROOT / checkpoint_path)
                        or meta["protocol_hash"] != file_sha256(ROOT / args.protocol / "protocol.json")
                        or meta["probe_epochs"] != 100
                        or meta["eval_batch_size"] != args.eval_batch_size):
                    raise ValueError("Existing evaluation metadata does not match this planned run")
            tasks = [t for t in ("shape", "reconstruction", "transfer", "cost")
                     if not (ROOT / output / f"{t}_SUCCESS.json").exists()]
            if not tasks:
                print(f"[skip] evaluated {output}")
                continue
            cmd += ["--tasks", *tasks]
        log = ROOT / row["run_dir"] / f"{args.stage}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as f:
            result = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        write_json(log.with_suffix(".status.json"), {"command": cmd, "returncode": result.returncode})
        if result.returncode:
            raise SystemExit(f"Run failed ({result.returncode}); see {log}. No automatic retry.")


if __name__ == "__main__":
    main()

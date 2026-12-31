#!/usr/bin/env python
"""Separate N=256 smoke run for the ACTUAL batch/hardware; never lowers batch."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import yaml


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/sensitivity_core/n256_r40_seed42.yaml")
    ap.add_argument("--run-dir", default="runs/ijgis_sensitivity/preflight")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if not 0 < args.steps <= cfg["model"]["max_steps"]:
        ap.error("steps must be positive and no larger than schedule horizon")
    cfg["run_dir"] = args.run_dir
    cfg["experiment"]["config_id"] += "_preflight"
    cfg["checkpoint_steps"] = [args.steps]
    cfg["stop_after_steps"] = args.steps
    cfg["val_check_interval"] = args.steps
    path = Path(args.run_dir) / "config.yaml"
    print(yaml.safe_dump(cfg, sort_keys=False))
    print("Preflight only; inspect GPU memory/time before launching the 39-run scan.")
    if not args.execute:
        return
    if path.exists():
        raise FileExistsError("Preflight directory already used; choose another --run-dir")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    subprocess.run([sys.executable, "scripts/pretrain.py", "--config", str(path)], check=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Batch 4: paired 30k-step position experiments, one model per visible GPU."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import fcntl
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

from polygon_ssl.data.pretrain_dataset import PolygonViewAugment
from scripts._ablation_utils import ROOT, SEEDS
from scripts._local_geometry import TOKENIZER
from scripts._position_eval import completed, prepare_yan, save_json, summarize
from scripts._position_training import POSITIONS, aligned_view, local_ring
from scripts._sensitivity_training import StepBatchSampler, verify_protocol
from scripts._sensitivity_utils import file_sha256, object_hash, read_json, training_provenance
from scripts.prepare_none_finetune_ablation import DEFAULT_MANIFEST, load_paper

BASE = Path("configs/pretrain_scale_2p0M.yaml")
PROTOCOL = Path("runs/ijgis_sensitivity/protocol")
SHARED = ("yan.npz", "resampling.csv", "anchor_audit.csv")


def check_sources():
    protocol = verify_protocol(PROTOCOL)
    corpus = protocol["corpus"]
    if file_sha256(corpus["path"]) != corpus["sha256"] or pq.ParquetFile(
            corpus["path"]).metadata.num_rows != corpus["n_rows"]:
        raise ValueError("Pretraining data changed")
    plan, plan_hash = load_paper(DEFAULT_MANIFEST, verify_live=False)
    for name, digest in plan["data_files"].items():
        if file_sha256(name) != digest:
            raise ValueError(f"Yan source changed: {name}")
    sources = training_provenance()
    extra = ["run_position_ablation.py", "_position_training.py", "_position_eval.py",
             "_local_geometry.py", "eval_local_geometry.py", "eval_city_transfer.py",
             "_ablation_utils.py", "prepare_none_finetune_ablation.py"]
    hashes = {name: file_sha256(Path("scripts")/name) for name in extra}
    return plan, dict(protocol_sha256=file_sha256(PROTOCOL/"protocol.json"),
                      corpus=corpus, plan_hash=plan_hash, base_sha256=file_sha256(BASE),
                      training_source=sources["source_hash"], packages=sources["packages"], scripts=hashes)


def audit_anchors(corpus, out, smoke):
    with np.load(PROTOCOL/"pretrain_split.npz") as split:
        if int(split["n_rows"]) != corpus["n_rows"] or len(split["val"]) != 20000:
            raise ValueError("Unexpected pretraining split")
        train = np.setdiff1d(np.arange(corpus["n_rows"]), split["val"])
    batches = StepBatchSampler(train, 256, 0, 1, 42, 0, 4)
    ids = [idx for batch in batches for idx, _ in batch]
    if smoke:
        ids = ids[:32]
    wkbs = pq.read_table(corpus["path"], columns=["geometry"]).column(0).take(ids).to_pylist()
    augment = PolygonViewAugment()
    rows = []
    for idx, wkb in zip(ids, wkbs):
        ring, reversed_ring = local_ring(wkb)
        anchor = TOKENIZER.sample_boundary(ring)[0]
        for view in (0, 1):
            record = dict(train_id=idx, seed=42, epoch=0, view=view, reversed_ring=reversed_ring)
            key = [42, idx, 0, view]
            off = aligned_view(ring, anchor, augment, key, False, record)
            on_record = {}
            on = aligned_view(ring, anchor, augment, key, True, on_record)
            record["mirror_shift"] = on_record["shift"]
            np.testing.assert_array_equal(on, np.roll(off, record["mirror_shift"], axis=0))
            if record["shift"] != 0 or record["after_over_perimeter"] > record["before_over_perimeter"]:
                raise ValueError(f"Incorrect view alignment for row {idx}")
            rows.append(record)
    frame = pd.DataFrame(rows)
    frame.to_csv(out/"anchor_audit.csv", index=False)
    print(f"Seed 42 audit: {(frame.alignment_index != 0).sum()}/{len(frame)} views realigned, "
          f"median residual/perimeter={frame.after_over_perimeter.median():.5g}", flush=True)


def shared_inputs(out, smoke):
    plan, sources = check_sources()
    design = dict(smoke=smoke, **sources)
    manifest = out/"inputs.json"
    if manifest.exists():
        saved = read_json(manifest)
        if saved["design"] != design or saved["files"] != {p: file_sha256(out/p) for p in SHARED}:
            raise ValueError("Inputs, code or environment changed. Use the original setup or a fresh --out.")
        return saved
    if any(p.name not in (*SHARED, ".lock", "inputs.tmp") for p in out.iterdir()):
        raise ValueError(f"Choose a new experiment directory: {out}")
    audit_anchors(sources["corpus"], out, smoke)
    prepare_yan(plan, out, smoke)
    saved = dict(design=design, files={name: file_sha256(out/name) for name in SHARED})
    save_json(manifest, saved)
    return saved


def make_config(out, inputs, seed, position, shift, cpu, workers):
    smoke = inputs["design"]["smoke"]
    cfg = yaml.safe_load(BASE.read_text())
    if cfg["data"]["parquet_path"] != inputs["design"]["corpus"]["path"]:
        raise ValueError("Pretraining template and protocol have different corpora")
    name = f"{'on' if shift else 'off'}_{position}_seed{seed}"
    cfg.update(seed=seed, run_dir=str(out/"jobs"/name), save_interval=2 if smoke else 2500)
    cfg["data"].update(batch_size=256, num_workers=workers, tokenizer=asdict(TOKENIZER.config))
    cfg["model"].update(position_bias=position, lambda_rec=1.)
    if smoke:
        cfg.update(log_every_n_steps=1, val_check_interval=2)
        cfg["model"].update(max_steps=3, warmup_steps=1)
        if cpu:
            cfg.update(accelerator="cpu", precision="32-true")
    cfg["experiment"] = dict(config_id=name, protocol=str(PROTOCOL), random_shift=shift,
                             smoke=smoke, design_hash=object_hash(inputs), radius="local",
                             protocol_sha256=inputs["design"]["protocol_sha256"],
                             yan_sha256=inputs["files"]["yan.npz"])
    return cfg


def prepare_jobs(args, out, inputs):
    seeds = SEEDS[:1] if args.stage == "pilot" else SEEDS
    shifts = (False, True) if args.stage == "mirror" else (False,)
    configs = []
    for shift in shifts:
        for seed in seeds:
            for position in POSITIONS:
                cfg = make_config(out, inputs, seed, position, shift, args.cpu, args.workers)
                folder = Path(cfg["run_dir"])
                folder.mkdir(parents=True, exist_ok=True)
                path = folder/"config.json"
                if path.exists():
                    if read_json(path) != cfg:
                        raise ValueError(f"Changed training configuration: {path}")
                else:
                    if any(p.name != "config.tmp" for p in folder.iterdir()):
                        raise ValueError(f"Unexpected existing files: {folder}")
                    save_json(path, cfg)
                configs.append(cfg)
    return configs


def execute(device, configs, lock):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=device, OMP_NUM_THREADS="2",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for cfg in configs:
        folder = Path(cfg["run_dir"])
        log = folder/"train.log"
        print(f"Start {folder.name} on {device or 'CPU'} | {log}", flush=True)
        with log.open("a") as stream:
            # Retain the root lock even if the launcher is interrupted while a child is running.
            result = subprocess.run([sys.executable, "-u", "-m", "scripts._position_training",
                                     str(folder/"config.json")], env=env, stdout=stream,
                                    stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
        if result.returncode or not completed(cfg):
            raise RuntimeError(f"Failed job {folder.name}. See {log} and rerun the same command.")
        print(f"Finished {folder.name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["pilot", "main", "mirror"], default="pilot",
                        help="3 jobs (seed 42), 9 jobs (42-44), or 18 jobs (both augmentations)")
    parser.add_argument("--workers", type=int, help="DataLoader workers per job (GPU 8, CPU 0)")
    parser.add_argument("--out", type=Path, help="Shared root for all stages of the same experiment")
    parser.add_argument("--check-only", action="store_true", help="Verify and prepare inputs and configurations")
    parser.add_argument("--smoke", action="store_true", help="3 steps per model, first 64 Yan IDs")
    parser.add_argument("--cpu", action="store_true", help="CPU smoke test only")
    args = parser.parse_args()
    if args.workers is None:
        args.workers = 0 if args.cpu else 8
    if args.workers < 0 or (args.cpu and not args.smoke):
        parser.error("Use nonnegative --workers and restrict --cpu to --smoke")
    os.chdir(ROOT)
    mode = ("cpu_smoke" if args.cpu else "smoke") if args.smoke else "run"
    out = args.out or Path("runs/position_ablation_v1")/mode
    out.mkdir(exist_ok=True, parents=True)
    with (out/".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"Another process is using {out}")
        inputs = shared_inputs(out, args.smoke)
        configs = prepare_jobs(args, out, inputs)
        pending = [c for c in configs if not completed(c)]
        print(f"{mode} {args.stage} | {len(configs)} jobs, {len(pending)} pending | {out}", flush=True)
        if args.check_only:
            return
        if pending:
            devices = [""] if args.cpu else os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")
            if not args.cpu and (not all(d.isdigit() for d in devices) or len(set(devices)) != len(devices)):
                parser.error("Set CUDA_VISIBLE_DEVICES to distinct comma-separated GPU indices")
            with ThreadPoolExecutor(max_workers=min(len(devices), len(pending))) as pool:
                jobs = [pool.submit(execute, gpu, pending[i::len(devices)], lock)
                        for i, gpu in enumerate(devices[:len(pending)])]
                for job in jobs:
                    job.result()
        summarize(configs, out/"reports"/args.stage)


if __name__ == "__main__":
    main()

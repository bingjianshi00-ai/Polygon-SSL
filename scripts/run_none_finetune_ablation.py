#!/usr/bin/env python
"""Run none-input ablations; Table 11 finetune, Table 12 frozen retrieval.

Training/evaluation are previews unless --execute is supplied. Completed jobs
are content-verified and skipped. Interrupted downstream jobs restart in a new
attempt directory; existing artifacts are retained.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import queue
import shlex
import subprocess
import sys
import threading

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import yaml

from scripts._ablation_utils import ROOT, VARIANTS, load_plan, write_once
from scripts._sensitivity_utils import file_sha256, read_json, write_json
from scripts.prepare_none_finetune_ablation import DEFAULT_MANIFEST, load_paper
from scripts.run_ablation import check_checkpoint


def jobs_for(row, plan):
    root = Path(plan["eval_root"]) / row["config_id"] / f"seed{row['pretrain_seed']}"
    yield {"kind": "table12", "row": row, "folder": root / "table12"}
    for seed in plan["table11"]["downstream_seeds"]:
        for budget in plan["table11"]["budgets"]:
            yield {"kind": "table11", "row": row, "downstream_seed": seed, "budget": str(budget),
                   "folder": root / "table11" / f"seed{seed}_pc{budget}"}


def binding_for(job, plan_hash, checkpoint_hash):
    return {"version": 1, "paper_plan_hash": plan_hash, "checkpoint_hash": checkpoint_hash,
            "checkpoint": job["row"]["checkpoint"], "config_id": job["row"]["config_id"],
            "pretrain_seed": job["row"]["pretrain_seed"], "kind": job["kind"],
            "downstream_seed": job.get("downstream_seed"), "budget": job.get("budget")}


def command_for(job, plan, attempt):
    common = ["--ckpt", job["row"]["checkpoint"], "--data", plan["data"], "--global-mode", "none"]
    if job["kind"] == "table12":
        p = plan["table12"]
        return [sys.executable, "scripts/eval_retrieval.py", *common,
                "--seed", str(p["seed"]), "--max-n", str(p["max_n"]),
                "--batch-size", str(p["batch_size"]), "--tie-atol", str(p["tie_atol"]),
                "--metrics-csv", str(attempt / "metrics.csv"), "--out", str(attempt / "embeddings.npz")]
    p = plan["table11"]
    world = p.get("world_size", 1)
    launcher = [sys.executable]
    if world > 1:
        launcher += ["-m", "torch.distributed.run", "--standalone", "--nnodes=1", f"--nproc_per_node={world}"]
    cmd = [*launcher, "scripts/finetune_shape_ddp.py", *common, "--finetune",
           "--expect-world-size", str(world), "--accelerator", p.get("accelerator", "gpu"),
           "--seed", str(job["downstream_seed"]), "--split-seed", str(job["downstream_seed"]),
           "--epochs", str(p["epochs"]), "--batch-size", str(p["batch_size"]),
           "--lr", str(p["head_lr"]), "--precision", p["precision"], "--num-workers", str(p.get("num_workers", 4)),
           "--encoder-lr", str(p.get("encoder_lr", 1e-4)),
           "--run-dir", str(attempt / "training"), "--results-csv", str(attempt / "metrics.csv"),
           "--predictions-csv", str(attempt / "predictions.csv")]
    if job["budget"] != "all":
        cmd += ["--per-class", job["budget"]]
    return cmd


def validate_metrics(job, plan, path):
    frame = pd.read_csv(path, dtype={"per_class": str})
    if job["kind"] == "table12":
        p = plan["table12"]
        if len(frame) != 5 or set(frame["transform"]) != set(p["transforms"]):
            raise ValueError(f"Incomplete/duplicate retrieval transforms: {path}")
        if not frame.n.eq(p["max_n"]).all() or not frame.seed.eq(p["seed"]).all():
            raise ValueError(f"Retrieval sample size/seed differs: {path}")
        if not frame.global_mode.eq("none").all() or not frame.ckpt.eq(job["row"]["checkpoint"]).all():
            raise ValueError(f"Wrong retrieval encoder: {path}")
        if not frame.data.eq(plan["data"]).all() or not np.allclose(frame.tie_atol,p["tie_atol"],rtol=0,atol=0):
            raise ValueError(f"Retrieval data/tie protocol differs: {path}")
        metrics = ["recall_at_1", "recall_at_5", "map"]
        if not np.isfinite(frame[["cos_mean", "cos_std", "cos_min", *metrics]].to_numpy()).all():
            raise ValueError(f"Nonfinite retrieval scores: {path}")
    else:
        p = plan["table11"]
        if len(frame) != 1:
            raise ValueError(f"Expected exactly one finetune result: {path}")
        r = frame.iloc[0]
        expected = {"mode": "finetune", "global_mode": "none", "per_class": job["budget"],
                    "seed": job["downstream_seed"], "split_seed": job["downstream_seed"],
                    "epochs": p["epochs"], "batch_size": p["batch_size"], "lr": p["head_lr"],
                    "world_size": p.get("world_size",1), "global_batch_size": p["batch_size"]*p.get("world_size",1),
                    "encoder_lr": p.get("encoder_lr",1e-4),
                    "ckpt": job["row"]["checkpoint"], "data": plan["data"]}
        if any(r[k] != v for k, v in expected.items()):
            raise ValueError(f"Finetune protocol mismatch: {path}")
        metrics = ["test_acc", "test_macro_f1", "test_balanced_accuracy"]
        pred = pd.read_csv(Path(path).parent / "predictions.csv")
        if pred.empty or pred.object_index.duplicated().any():
            raise ValueError(f"Invalid test predictions: {path}")
        split = plan["splits"][str(job["downstream_seed"])]
        if pred.object_index.tolist() != split["test"]:
            raise ValueError(f"Test objects differ from the frozen split: {path}")
        if pred.true.tolist() != [plan["dataset_labels"][i] for i in split["test"]]:
            raise ValueError(f"Test labels differ from frozen dataset: {path}")
        if not np.isclose((pred.true == pred.predicted).mean(), r.test_acc, atol=1e-6):
            raise ValueError(f"Accuracy does not match saved predictions: {path}")
    values = frame[metrics].to_numpy()
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError(f"Invalid scores: {path}")
    return frame


def verify_job(job, plan, binding):
    marker = job["folder"] / "SUCCESS.json"
    if not marker.exists():
        return None
    state = read_json(marker)
    if state["binding"] != binding or read_json(job["folder"] / "binding.json") != binding:
        raise ValueError(f"Evaluation binding differs: {marker}")
    for path, digest in state["files"].items():
        if file_sha256(path) != digest:
            raise ValueError(f"Completed artifact changed: {path}")
    return validate_metrics(job, plan, state["metrics"])


def execute_job(job, plan, binding, gpu):
    folder = job["folder"]
    folder.mkdir(parents=True, exist_ok=True)
    # Also prevents two independent invocations from running the same job.
    with (folder / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if verify_job(job, plan, binding) is not None:
            print(f"[complete] {folder}", flush=True)
            return
        write_once(folder / "binding.json", json.dumps(binding, indent=2) + "\n")
        attempts = [int(p.name.split("_")[1]) for p in folder.glob("attempt_*") if p.is_dir()]
        attempt = folder / f"attempt_{max(attempts, default=0)+1:04d}"
        attempt.mkdir()
        if job["kind"] == "table11":
            write_json(attempt / "training" / f"split_seed{job['downstream_seed']}.json",
                       plan["splits"][str(job["downstream_seed"])])
        command = command_for(job, plan, attempt)
        write_json(attempt / "command.json", {"command": command, "cuda_visible_devices": str(gpu)})
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        print(f"[GPU {gpu}] {folder}; LOG: {attempt / 'run.log'}", flush=True)
        with (attempt / "run.log").open("w") as stream:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
        write_json(attempt / "exit.json", {"returncode": result.returncode})
        if result.returncode:
            raise RuntimeError(f"Task failed ({result.returncode}): {attempt / 'run.log'}")
        frame = validate_metrics(job, plan, attempt / "metrics.csv")
        files = [attempt / "metrics.csv"]
        if job["kind"] == "table11":
            files += [attempt / "predictions.csv", Path(frame.iloc[0].best_model_path),
                      attempt / "training" / f"split_seed{job['downstream_seed']}.json"]
        else:
            files += [attempt / "embeddings.npz"]
        state = {"binding": binding, "metrics": str(attempt / "metrics.csv"),
                 "files": {str(p): file_sha256(p) for p in files}}
        write_json(attempt / "SUCCESS.tmp.json", state)
        (attempt / "SUCCESS.tmp.json").replace(folder / "SUCCESS.json")


def collect(entries, settings, plan, plan_hash):
    classification, retrieval = [], []
    for row in entries:
        cfg = yaml.safe_load(Path(row["config"]).read_text())
        proof = check_checkpoint(row, settings, cfg)
        for job in jobs_for(row, plan):
            binding = binding_for(job, plan_hash, proof["checkpoint_hash"])
            frame = verify_job(job, plan, binding)
            if frame is None:
                raise ValueError(f"Missing result: {job['folder']}")
            frame = frame.copy()
            frame["config_id"], frame["pretrain_seed"] = row["config_id"], row["pretrain_seed"]
            (classification if job["kind"] == "table11" else retrieval).append(frame)
    return pd.concat(classification, ignore_index=True), pd.concat(retrieval, ignore_index=True)


def summarize_frames(classification, retrieval, out, budgets):
    """The five finetunes are averaged BEFORE treating a pretrain seed as one unit."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    classification.to_csv(out / "table11_raw.csv", index=False)
    retrieval.to_csv(out / "table12_raw.csv", index=False)
    c = classification.groupby(["config_id", "pretrain_seed", "per_class"], sort=False)[
        ["test_acc", "test_macro_f1", "test_balanced_accuracy"]].mean().reset_index()
    c.to_csv(out / "table11_per_pretrain_seed.csv", index=False)
    r = retrieval.pivot(index=["config_id", "pretrain_seed"], columns="transform", values="recall_at_1")
    r = r[["rotate", "scale", "reparam", "roll"]].copy()
    r["original_map"] = retrieval[retrieval["transform"] == "orig"].set_index(["config_id", "pretrain_seed"])["map"]
    r = r.reset_index()
    r.to_csv(out / "table12_per_pretrain_seed.csv", index=False)
    long11 = c.melt(id_vars=["config_id", "pretrain_seed", "per_class"], var_name="metric")
    long12 = r.melt(id_vars=["config_id", "pretrain_seed"], var_name="metric")
    for name, long, keys in [("table11", long11, ["config_id", "per_class", "metric"]),
                             ("table12", long12, ["config_id", "metric"])]:
        summary = long.groupby(keys, sort=False).value.agg(n_pretrain="count", mean="mean", sd="std").reset_index()
        summary.to_csv(out / f"{name}_summary.csv", index=False)
        if name == "table11":
            part = summary[summary.metric == "test_acc"].copy()
            part["column"] = part.per_class.map(lambda b: "全部" if b == "all" else f"{b}-shot")
            columns = ["全部" if b == "all" else f"{b}-shot" for b in budgets]
        else:
            part = summary.copy()
            part["column"] = part.metric.replace({"original_map": "原始 mAP"})
            columns = ["rotate", "scale", "reparam", "roll", "原始 mAP"]
        part["display"] = part.apply(lambda x: f"{x['mean']:.4f} ± {x['sd']:.4f}", axis=1)
        for value, suffix in [("mean", "means"), ("display", "mean_sd")]:
            table = part.pivot(index="config_id", columns="column", values=value).reindex(
                index=list(VARIANTS), columns=columns)
            table.to_csv(out / f"{name}_{suffix}.csv", float_format="%.4f")
            if suffix == "mean_sd":
                lines = ["| 方法 | " + " | ".join(columns) + " |", "|---|" + "---:|"*len(columns)]
                lines += ["| none / " + str(idx) + " | " + " | ".join(map(str, row)) + " |" for idx,row in table.iterrows()]
                note = ("Table 11：finetune Accuracy，先平均五个下游种子，再汇总三个预训练种子。" if name == "table11" else
                        "Table 12：冻结预训练编码器，n=3000；四种变换 R@1 与原始类别 mAP。")
                (out / f"{name}.md").write_text(note + "\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
                table.to_latex(out / f"{name}.tex", escape=True, caption=note)
        join = ["pretrain_seed", "metric"] + (["per_class"] if name == "table11" else [])
        paired = long[long.config_id == "full"].merge(long[long.config_id != "full"], on=join, suffixes=("_full", "_other"))
        paired["delta_full_minus_other"] = paired.value_full - paired.value_other
        paired.to_csv(out / f"{name}_paired_differences.csv", index=False)
    print(f"SUMMARY: {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--stage", required=True, choices=["status", "smoke", "train", "table11", "table12", "eval", "check", "summarize"])
    ap.add_argument("--config-ids", nargs="+", choices=list(VARIANTS))
    ap.add_argument("--seeds", nargs="+", type=int, choices=[42,43,44])
    ap.add_argument("--gpus", nargs="+", type=int, default=[0,1,2,3],
                    help="physical CUDA IDs: all four together for one DDP finetune; independent GPUs for retrieval")
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args()
    if Path.cwd().resolve() != ROOT:
        ap.error("Run from project root")
    if len(set(args.gpus)) != len(args.gpus) or min(args.gpus) < 0:
        ap.error("GPU IDs must be distinct non-negative integers")
    if args.stage in {"check", "summarize"} and (args.config_ids or args.seeds):
        ap.error("Final check/summary require all six variants and all three pretraining seeds")
    entries, settings = load_plan(args.manifest)
    for row in entries:
        cfg = yaml.safe_load(Path(row["config"]).read_text())
        if row["reuse"] or cfg["data"]["tokenizer"]["global_mode"] != "none":
            ap.error("This runner requires fresh none-input models")
    rows = [r for r in entries if (not args.config_ids or r["config_id"] in args.config_ids)
            and (not args.seeds or r["pretrain_seed"] in args.seeds)]
    plan, plan_hash = load_paper(args.manifest)
    if args.stage in {"train", "smoke"}:
        cmd = [sys.executable, "scripts/run_ablation.py", "--manifest", args.manifest, "--stage", args.stage]
        if args.config_ids: cmd += ["--config-ids", *args.config_ids]
        if args.seeds: cmd += ["--seeds", *map(str,args.seeds)]
        if args.execute: cmd += ["--execute"]
        raise SystemExit(subprocess.run(cmd, cwd=ROOT).returncode)
    if args.stage == "status":
        for row in rows:
            jobs = list(jobs_for(row, plan))
            counts = {k: sum((j["folder"] / "SUCCESS.json").exists() for j in jobs if j["kind"] == k) for k in ["table11","table12"]}
            print(f"{row['config_id']:18} seed{row['pretrain_seed']} ckpt={Path(row['checkpoint']).exists()} "
                  f"Table11={counts['table11']}/20 Table12={counts['table12']}/1")
        print("File counts only; --stage check validates provenance and result hashes.")
        return
    if args.stage in {"check", "summarize"}:
        c,r = collect(entries, settings, plan, plan_hash)
        print(f"CHECK_OK: {len(entries)} checkpoints, {len(c)} finetunes, {len(r)//5} retrieval evaluations")
        if args.stage == "summarize":
            summarize_frames(c,r,Path(settings["run_root"])/"paper_summary",plan["table11"]["budgets"])
        return
    jobs = [j for r in rows for j in jobs_for(r,plan) if args.stage == "eval" or j["kind"] == args.stage]
    world = plan['table11'].get('world_size',1)
    if any(j['kind']=='table11' for j in jobs) and len(args.gpus)!=world:
        ap.error(f"Table 11 requires exactly {world} GPUs for each DDP finetune")
    if not args.execute:
        for job in jobs:
            print(shlex.join(command_for(job,plan,job["folder"] / "attempt_PREVIEW")))
        print(f"Preview only: {len(jobs)} jobs; add --execute. Pretraining uses YAML GPUs; --gpus applies only downstream.")
        return
    import torch
    if not torch.cuda.is_available():
        ap.error("CUDA unavailable; evaluation does not silently fall back to CPU")
    proofs = {}
    for row in rows:
        cfg = yaml.safe_load(Path(row["config"]).read_text())
        proofs[(row["config_id"],row["pretrain_seed"])] = check_checkpoint(row,settings,cfg)["checkpoint_hash"]
    # Retrieval can occupy independent GPUs; each finetune owns the entire DDP group.
    pending = queue.Queue()
    failed = threading.Event()
    for job in jobs:
        if job['kind']=='table12': pending.put(job)
    def worker(gpu):
        while not failed.is_set():
            try: job = pending.get_nowait()
            except queue.Empty: return
            key = (job["row"]["config_id"],job["row"]["pretrain_seed"])
            try:
                execute_job(job,plan,binding_for(job,plan_hash,proofs[key]),gpu)
            except Exception:
                failed.set()
                raise
    with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
        futures = [pool.submit(worker,gpu) for gpu in args.gpus]
        for future in futures: future.result()
    for job in jobs:
        if job['kind']!='table11': continue
        key = (job['row']['config_id'],job['row']['pretrain_seed'])
        execute_job(job,plan,binding_for(job,plan_hash,proofs[key]),','.join(map(str,args.gpus)))


if __name__ == "__main__":
    main()

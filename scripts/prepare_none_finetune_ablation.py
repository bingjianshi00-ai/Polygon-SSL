#!/usr/bin/env python
"""Prepare fresh none-input, six-component 4x768 pretraining and Tables 11/12."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml
from scripts._ablation_utils import ROOT, write_once, world_size
from scripts._sensitivity_utils import file_sha256, object_hash, read_json
from scripts.prepare_ablation import prepare

DEFAULT_MANIFEST = "configs/ablation_none80_finetune_v1/manifest.json"


def evaluation_sources():
    paths = list((ROOT / "polygon_ssl").rglob("*.py"))
    paths += [ROOT / "scripts" / name for name in (
        "linear_probe.py", "eval_retrieval.py", "_sensitivity_utils.py", "_ablation_utils.py",
        "run_ablation.py", "prepare_none_finetune_ablation.py", "run_none_finetune_ablation.py",
        "finetune_shape_ddp.py")]
    return {p.relative_to(ROOT).as_posix(): file_sha256(p) for p in sorted(paths)}


def dataset_files(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    files = sorted(path.parent.glob(path.stem + ".*")) if path.suffix == ".shp" else [path]
    return {str(p): file_sha256(p) for p in files if p.is_file()}


def prepare_paper(out_dir, run_root, data, refresh=False):
    import numpy as np
    from polygon_ssl.data.shape_cls import YanShapeDataset, stratified_split
    from polygon_ssl.tokenizer.tokenizer import TokenizerConfig
    from scripts._sensitivity_utils import geometry_ids
    ds = YanShapeDataset(data, TokenizerConfig(global_mode="none"))
    uniform = YanShapeDataset(data, TokenizerConfig(global_mode="none", resample_mode="equal_arclength"))
    labels = ds.labels.numpy()
    ids = geometry_ids(ds.geoms)
    if ids != geometry_ids(uniform.geoms) or not np.array_equal(labels, uniform.labels.numpy()):
        raise ValueError("Sampling variants retained different downstream objects")
    splits = {str(seed): {k: v.tolist() for k,v in stratified_split(labels, seed=seed).items()}
              for seed in range(42,47)}
    if any(min(np.bincount(labels[s['train']])) < 50 for s in splits.values()):
        raise ValueError("50-shot requires at least 50 training objects in every class")
    if len(ds) < 3000:
        raise ValueError("Table 12 requires 3000 downstream objects")
    plan = {
        "version": 2, "input_global_mode": "none", "eval_root": f"{run_root}/paper_eval",
        "data": str(data), "data_files": dataset_files(data),
        "evaluation_sources": evaluation_sources(),
        "dataset_labels": labels.tolist(), "geometry_ids_hash": object_hash(ids), "splits": splits,
        "table11": {"mode": "finetune", "budgets": ["5", "10", "50", "all"],
                    "downstream_seeds": [42, 43, 44, 45, 46], "split": "stratified_60_20_20",
                    "split_seed": "downstream_seed", "epochs": 100, "batch_size": 768,
                    "world_size": 4, "global_batch_size": 3072, "strategy": "ddp",
                    "accelerator": "gpu", "validation_sampler": "unpadded_rank_strided",
                    "head_lr": 1e-3, "encoder_lr": 1e-4, "weight_decay": 0.0,
                    "precision": "bf16-mixed", "selection": "best_validation_accuracy"},
        "table12": {"encoder": "pretrained_frozen_before_finetuning", "max_n": 3000,
                    "seed": 42, "batch_size": 512, "tie_atol": 1e-7,
                    "transforms": ["orig", "rotate", "scale", "reparam", "roll"],
                    "class_map": "exclude_query_self_before_ranking"},
    }
    path = Path(out_dir) / "paper_evaluation.json"
    content = json.dumps(plan, ensure_ascii=False, indent=2) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") != content and refresh:
        old = read_json(path)
        for directory in {Path(old['eval_root']), Path(plan['eval_root'])}:
            if directory.exists() and any(directory.iterdir()):
                raise ValueError(f"Cannot refresh after evaluation has started: {directory}; choose a new experiment")
        backup = path.with_name(f"paper_evaluation.previous_{file_sha256(path)[:12]}.json")
        write_once(backup,path.read_text(encoding="utf-8"))
        temporary = path.with_suffix('.tmp')
        temporary.write_text(content,encoding="utf-8")
        temporary.replace(path)
        path.with_suffix('.sha256').write_text(file_sha256(path)+'\n')
    write_once(path, content)
    write_once(path.with_suffix(".sha256"), file_sha256(path) + "\n")
    return plan


def load_paper(manifest, verify_live=True):
    path = Path(manifest).parent / "paper_evaluation.json"
    if file_sha256(path) != path.with_suffix(".sha256").read_text().strip():
        raise ValueError("Paper evaluation plan changed; use a new experiment directory")
    plan = read_json(path)
    if verify_live:
        if plan["evaluation_sources"] != evaluation_sources():
            raise ValueError("Evaluation code changed since preparation; use a new experiment directory")
        if plan["data_files"] != dataset_files(plan["data"]):
            raise ValueError("Downstream dataset changed since preparation")
    return plan, object_hash(plan)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", default="configs/pretrain_4gpu.yaml")
    ap.add_argument("--out-dir", default=str(Path(DEFAULT_MANIFEST).parent))
    ap.add_argument("--run-root", default="runs/ablation_none80_finetune_v1")
    ap.add_argument("--protocol", default="runs/ijgis_sensitivity/protocol")
    ap.add_argument("--data", default="data/downstream/building_shapes/data/test_5010.shp")
    ap.add_argument("--refresh-evaluation-plan", action="store_true",
                    help="Archive and replace only an evaluation plan with no started evaluations; preserves pretraining")
    args = ap.parse_args()
    base = yaml.safe_load(Path(args.base).read_text())
    if world_size(base) != 4 or base["data"]["batch_size"] != 768 or base.get("accumulate_grad_batches", 1) != 1:
        ap.error("This experiment requires 4 GPUs x 768, without gradient accumulation")
    if base.get("accelerator") != "gpu":
        ap.error("GPU pretraining is required")
    dataset_files(args.data)
    entries, _ = prepare(args.base, args.out_dir, args.run_root, args.protocol, global_mode="none")
    prepare_paper(args.out_dir, args.run_root, args.data, refresh=args.refresh_evaluation_plan)
    print(f"READY: {len(entries)} fresh none-input models; 4 x 768 = 3072; 80k steps.")
    print("Table 11: 360 finetunes (18 x 5 seeds x 4 budgets), 4-GPU DDP x 768/GPU; global batch capacity 3072.")
    print("Few-shot datasets may produce smaller final batches; no extra training labels are introduced.")
    print("Table 12: 18 frozen PRETRAINED retrieval evaluations, n=3000. No training started.")


if __name__ == "__main__":
    main()

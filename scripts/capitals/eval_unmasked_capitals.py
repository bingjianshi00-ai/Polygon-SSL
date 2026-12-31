"""Frozen contrast_clean 80k, seeds 42–44. Default: seven-region classification."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import fcntl
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "runs/capitals_unmasked_v1/.mpl"))

import numpy as np
import pandas as pd
import shapely
import torch
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits

from polygon_ssl.models.encoder import PolygonEncoder
from scripts.capitals import eval_capital_transfer as base
from scripts._sensitivity_utils import file_sha256, read_json

SEEDS = (42, 43, 44)
PROTOCOL = Path("runs/unified_shape_v1/full/protocol.json")
WEIGHTS = {s: f"runs/ablation_none80_finetune_v1/pretrain/contrast_clean/seed{s}/step0080000.ckpt"
           for s in SEEDS}
TABLES = ("predictions", "fold_metrics", "per_seed", "summary", "paired_effects",
          "confusion", "class_recall")


def load_models(device):
    expected = read_json(PROTOCOL)["inputs"]
    models = {}
    for seed, path in WEIGHTS.items():
        if file_sha256(path) != expected[path]:
            raise ValueError(f"Unrecognized checkpoint: {path}")
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        cfg = ckpt["sensitivity_config"]
        if not (ckpt["global_step"] == 80000 and cfg["seed"] == seed
                and cfg["experiment"]["config_id"] == "contrast_clean"
                and cfg["model"]["mask_ratio"] == cfg["model"]["lambda_rec"] == 0
                and cfg["model"]["lambda_con"] == 1
                and cfg["data"]["tokenizer"] == asdict(base.TOKENIZER.config)):
            raise ValueError(f"Not the intended unmasked pretraining run: {path}")
        encoder = PolygonEncoder()
        encoder.load_state_dict({k.removeprefix("encoder."): v for k, v in ckpt["state_dict"].items()
                                 if k.startswith("encoder.")})
        models[seed] = encoder.eval().requires_grad_(False).to(device)
    return models


def extract(data, models, out, args):
    """Tokenize once per city, evaluate all three frozen encoders on the same inputs."""
    folder = out / "embeddings"
    folder.mkdir(exist_ok=True)
    for i, (lo, hi) in enumerate(zip(data.offsets[:-1], data.offsets[1:])):
        rows = data.buildings.iloc[lo:hi]
        path = folder / f"city_{i:03d}.npz"
        if not path.exists():
            tokens = np.stack([base.stable_tokens(g) for g in shapely.from_wkb(rows.geometry.to_numpy())])
            zeros = np.zeros((len(rows), 6), dtype=np.float32)
            vectors = {f"seed{s}": base.embedding(enc, tokens, zeros, args.device, args.batch_size)
                       for s, enc in models.items()}
            if not all(np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-5) for x in vectors.values()):
                raise ValueError(f"Invalid embedding in {path}")
            base.save_arrays(path, source_index=rows.source_index.to_numpy(), **vectors)
        if (i+1) % 10 == 0 or i+1 == len(data.cities):
            print(f"Embeddings: {i+1}/{len(data.cities)} cities, all seeds", flush=True)


def read_vectors(data, out, seed):
    x = np.empty((len(data.buildings), 256), dtype=np.float32)
    for i, (lo, hi) in enumerate(zip(data.offsets[:-1], data.offsets[1:])):
        with np.load(out / "embeddings" / f"city_{i:03d}.npz") as cache:
            np.testing.assert_array_equal(cache["source_index"], data.buildings.source_index.values[lo:hi])
            block = cache[f"seed{seed}"]
            if block.shape != (hi-lo, 256) or not np.allclose(np.linalg.norm(block, axis=1), 1, atol=1e-5):
                raise ValueError(f"Invalid embedding cache: city {i}, seed {seed}")
            x[lo:hi] = block
    return x


def evaluate(data, out, args):
    records = []
    folder = out / "vocabularies"
    folder.mkdir(exist_ok=True)
    # Baselines are deterministic and evaluated only once, not replicated as seeds.
    for seed in (None, *SEEDS):
        if seed is not None:
            data.descriptors["unmasked"] = read_vectors(data, out, seed)
        for target in args.targets:
            y = data.cities[target].to_numpy()
            for fold, train, test in base.city_folds(data.cities, target):
                print(f"{target} | seed {seed or 'baseline'} | fold {fold+1}/5", flush=True)
                scale = data.scale[np.r_[train, test]]
                predictions = {}
                if seed is None:
                    majority = pd.Series(y[train]).mode().iloc[0]
                    predictions["majority"] = np.repeat(majority, len(test))
                    predictions["scale_only"] = base.probe(scale, y[train])
                for name in (("classic", "fourier") if seed is None else ("unmasked",)):
                    path = folder / f"{target}_fold{fold}_{name}_{seed or 'baseline'}.npz"
                    hist = base.histograms(data, name, train, test, path, n_init=1 if args.smoke else 6)
                    predictions[name] = base.probe(hist, y[train])
                    predictions[name+"_scale"] = base.probe(np.c_[hist, scale], y[train])
                for method, pred in predictions.items():
                    records.append(pd.DataFrame(dict(target=target, method=method, seed=seed or "baseline",
                                                     fold=fold, capital=data.cities.index[test],
                                                     true=y[test], predicted=pred)))
        if seed is not None:
            del data.descriptors["unmasked"]
    return pd.concat(records, ignore_index=True)


def summarize(pred, cities, out):
    folds, per_seed, matrices, recalls = [], [], [], []
    for (target, method, seed), part in pred.groupby(["target", "method", "seed"], sort=False):
        key = dict(target=target, method=method, seed=seed)
        truth = cities[target].dropna()
        classes = np.unique(truth)
        p = part.set_index("capital", verify_integrity=True).sort_index()
        if (not p.true.equals(truth) or not p.predicted.isin(classes).all()
                or not p.fold.equals(cities.loc[truth.index, target+"_fold"])):
            raise ValueError(f"Invalid out-of-fold assignments: {key}")
        scores = []
        for k, sub in p.groupby("fold"):
            scores.append(base.score(sub.true, sub.predicted, classes))
            folds.append(dict(**key, fold=k, n=len(sub), classes_present=sub.true.nunique(),
                              macro_f1=scores[-1]))
        per_seed.append(dict(**key, n=len(p), mean_f1=np.mean(scores), fold_sd=np.std(scores, ddof=1),
                             pooled_f1=base.score(p.true, p.predicted, classes)))
        cm = confusion_matrix(p.true, p.predicted, labels=classes)
        for i, label in enumerate(classes):
            recalls.append(dict(**key, label=label, support=cm[i].sum(), recall=cm[i,i]/cm[i].sum()))
            for j, other in enumerate(classes):
                matrices.append(dict(**key, true=label, predicted=other, count=cm[i,j]))
    metrics = pd.DataFrame(folds)
    stats = pd.DataFrame(per_seed)
    summary = stats.groupby(["target", "method"]).agg(
        n_cities=("n", "first"), mean_f1=("mean_f1", "mean"), seed_sd=("mean_f1", "std"),
        pooled_f1=("pooled_f1", "mean"), pooled_seed_sd=("pooled_f1", "std"))
    # Describe fold variation after averaging seed-specific scores within each fold.
    avg = metrics.groupby(["target", "method", "fold"]).macro_f1.mean()
    summary["fold_sd"] = avg.groupby(level=[0, 1]).std()
    effects = []
    for target, group in metrics.groupby("target"):
        baseline = group[group.seed == "baseline"].pivot(index="fold", columns="method", values="macro_f1")
        for seed in SEEDS:
            learned = group[group.seed == seed].pivot(index="fold", columns="method", values="macro_f1")
            paired = baseline.join(learned)
            for m, ref in [("unmasked", "fourier"), ("unmasked", "classic"),
                           ("unmasked_scale", "unmasked"), ("unmasked_scale", "scale_only"),
                           ("unmasked_scale", "fourier_scale"), ("unmasked_scale", "classic_scale")]:
                delta = paired[m] - paired[ref]
                effects.append(dict(target=target, seed=seed, method=m, reference=ref,
                                    mean_delta=delta.mean(), wins=(delta > 0).sum(),
                                    **{f"fold_{k}": v for k, v in delta.items()}))
    for name, table in zip(TABLES, (pred, metrics, stats, summary.reset_index(),
                                    pd.DataFrame(effects), pd.DataFrame(matrices), pd.DataFrame(recalls))):
        table.to_csv(out / f"{name}.csv", index=False)
    print(summary.round(5).to_string(), flush=True)


def run(args, out, mode):
    meta = base.manifest(args, mode)
    meta.pop("checkpoint")
    meta["targets"] = args.targets
    meta["sources"][str(Path(__file__).resolve().relative_to(ROOT))] = file_sha256(__file__)
    meta["inputs"][str(PROTOCOL)] = file_sha256(PROTOCOL)
    meta["weights"] = {p: read_json(PROTOCOL)["inputs"][p] for p in WEIGHTS.values()}
    manifest = out / "run.json"
    if manifest.exists():
        if read_json(manifest) != meta:
            raise ValueError("Protocol changed. Restore the original settings or choose a new --out.")
        if (out / "SUCCESS.json").exists():
            for name, digest in read_json(out / "SUCCESS.json")["outputs"].items():
                if file_sha256(out / name) != digest:
                    raise ValueError(f"Completed output has changed: {name}")
            print(f"Verified completed {mode} run: {out}")
            return
    else:
        if any(p.name not in (".lock", "run.tmp") for p in out.iterdir()):
            raise ValueError("Choose an empty output folder")
        base.save_json(manifest, meta)
    data = base.load_cohort(args.smoke)
    models = load_models("cpu" if args.check_only else args.device)
    print(f"{mode}: {len(data.cities)} cities, {len(data.buildings)} buildings, seeds {SEEDS}", flush=True)
    data.cities.to_csv(out / "cities.csv")
    base.save_arrays(out / "buildings.npz", source_index=data.buildings.source_index.to_numpy(),
                     shared_row=data.buildings.shared_row.to_numpy(), pool=data.pool,
                     offsets=data.offsets, scale=data.scale)
    outputs = ["cities.csv", "buildings.npz"]
    if not args.check_only:
        extract(data, models, out, args)
        del models
        if args.device == "cuda":
            torch.cuda.empty_cache()
        summarize(evaluate(data, out, args), data.cities, out)
        outputs.extend(f"{name}.csv" for name in TABLES)
    base.save_json(out / "SUCCESS.json", dict(mode=mode, seeds=list(SEEDS), targets=args.targets,
                   cities=len(data.cities), buildings=len(data.buildings),
                   outputs={s: file_sha256(out / s) for s in outputs}))
    print(f"Completed {mode}: {out.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--targets", nargs="+", choices=base.TARGETS, default=["region"])
    parser.add_argument("--out", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check-only", action="store_true")
    group.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if min(args.threads, args.batch_size) < 1 or len(set(args.targets)) != len(args.targets):
        parser.error("Use positive thread and batch counts and distinct targets.")
    os.chdir(ROOT)
    mode = "check" if args.check_only else "smoke" if args.smoke else "run"
    out = args.out or Path("runs/capitals_unmasked_v1") / mode
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another process is using this output directory")
        torch.set_num_threads(args.threads)
        with threadpool_limits(limits=args.threads, user_api="openmp"), threadpool_limits(limits=1, user_api="blas"):
            run(args, out, mode)


if __name__ == "__main__":
    main()

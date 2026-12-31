#!/usr/bin/env python
"""Table 8: predict capital attributes with a training-city-only shape vocabulary."""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import shapely
import sklearn
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch

from polygon_ssl.tokenizer import boundary_tokens
from polygon_ssl.tokenizer.resample import prepare_ring
from scripts._local_geometry import TOKENIZER, sampled_ring
from scripts._sensitivity_utils import file_sha256, read_json, tokenizer_config, write_json
from scripts.capitals._capital_inputs import (
    CHECKPOINT, CONFIG, CONTROLS, FILES, FOLDS, K, SEED, TARGETS, load_cohort,
)
from scripts.eval_city_transfer import embedding

SHAPES = ("classic", "fourier", "none")
METHODS = (*CONTROLS, *SHAPES, *(m+"_scale" for m in SHAPES))
BASE = Path("runs/capital_transfer_v1")


def save_arrays(path, **arrays):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez(stream, **arrays)
    tmp.replace(path)


def save_json(path, value):
    tmp = path.with_suffix(".tmp")
    write_json(tmp, value)
    tmp.replace(path)


def stable_tokens(geom):
    """Match 2A: keep the original first three channels and center only for radius."""
    points, tokens = sampled_ring(prepare_ring(geom.exterior.coords))
    tokens[:, :3] = boundary_tokens(points, use_radius=False)
    return tokens


def load_encoder(device):
    from polygon_ssl.lightning_modules.classify import load_pretrained_encoder

    encoder, hp = load_pretrained_encoder(CHECKPOINT)
    if tokenizer_config(hp, CONFIG, "none") != TOKENIZER.config:
        raise ValueError("Tokenizer differs from the Table 4 none encoder")
    return encoder.eval().requires_grad_(False).to(device)


def city_embeddings(data, out, args):
    folder = out / "embeddings"
    folder.mkdir(exist_ok=True)
    result = np.empty((len(data.buildings), 256), dtype=np.float32)
    encoder = None
    reused = 0
    for i, name in enumerate(data.cities.index):
        lo, hi = data.offsets[i:i+2]
        rows = data.buildings.iloc[lo:hi]
        ids = rows.source_index.to_numpy()
        path = folder / f"city_{i:03d}.npz"
        if path.exists():
            with np.load(path) as cache:
                np.testing.assert_array_equal(cache["source_index"], ids)
                values = cache["embedding"]
            reused += 1
        else:
            if encoder is None:
                if args.device == "cuda" and not torch.cuda.is_available():
                    raise RuntimeError("CUDA unavailable for embedding. Select an available GPU or use --device cpu.")
                encoder = load_encoder(args.device)
            tokens = np.stack([stable_tokens(g) for g in shapely.from_wkb(rows.geometry.to_numpy())])
            glob = np.zeros((len(rows), 6), dtype=np.float32)
            values = embedding(encoder, tokens, glob, args.device, args.batch_size)
        if values.shape != (len(rows), 256) or not np.allclose(np.linalg.norm(values, axis=1), 1, atol=1e-5):
            raise ValueError(f"Invalid embedding for {name}")
        if not path.exists():
            save_arrays(path, source_index=ids, embedding=values)
        result[lo:hi] = values
        if (i+1) % 10 == 0 or i+1 == len(data.cities):
            print(f"Embeddings {i+1}/{len(data.cities)} cities | {hi} rows | {reused} cities reused", flush=True)
    return result


def city_folds(cities, target):
    """Indices refer to the full city list. Missing climate labels never enter either set."""
    fold_id = cities[target+"_fold"].to_numpy()
    if not np.array_equal(fold_id >= 0, cities[target].notna().to_numpy()):
        raise ValueError(f"Label mask mismatch for {target}")
    for fold in FOLDS:
        train = np.flatnonzero((fold_id >= 0) & (fold_id != fold))
        test = np.flatnonzero(fold_id == fold)
        yield fold, train, test


def fit_vocabulary(values, pool, offsets, train, test, standardize, n_init):
    """Only training-city candidates contribute to the scaler and K-means centers."""
    chosen = pool[train].ravel()
    sample = values[chosen]
    extra = {}
    if standardize:
        scaler = StandardScaler().fit(sample)
        sample = scaler.transform(sample)
        extra = dict(mean=scaler.mean_, scale=scaler.scale_)
    km = KMeans(n_clusters=K, random_state=SEED, n_init=n_init, algorithm="lloyd").fit(sample)
    if len(np.unique(km.labels_)) != K:
        raise ValueError("Empty vocabulary cluster")
    hist = np.empty((len(train)+len(test), K), dtype=np.float64)
    for row, city in enumerate(np.r_[train, test]):
        x = values[offsets[city]:offsets[city+1]]
        if standardize:
            x = scaler.transform(x)
        hist[row] = np.bincount(km.predict(x), minlength=K) / len(x)
    return dict(hist=hist, centers=km.cluster_centers_, n_iter=km.n_iter_, inertia=km.inertia_, **extra)


def histograms(data, name, train, test, path, n_init):
    ids = data.buildings.source_index.to_numpy()[data.pool[train].ravel()]
    association = dict(train_cities=train, test_cities=test, fit_source_index=ids)
    if path.exists():
        with np.load(path) as cache:
            for key, expected in association.items():
                np.testing.assert_array_equal(cache[key], expected)
            hist = cache["hist"]
    else:
        fitted = fit_vocabulary(data.descriptors[name], data.pool, data.offsets, train, test,
                                standardize=name == "classic", n_init=n_init)
        hist = fitted["hist"]
        save_arrays(path, **association, **fitted)
    if hist.shape != (len(train)+len(test), K) or (hist < 0).any() or not np.allclose(hist.sum(1), 1):
        raise ValueError(f"Invalid city histograms in {path}")
    return hist


def probe(x, train_y):
    model = make_pipeline(StandardScaler(), LogisticRegression(
        class_weight="balanced", C=1., max_iter=5000, random_state=SEED))
    n = len(train_y)
    model.fit(x[:n], train_y)
    return model.predict(x[n:])


def evaluate(data, out, smoke):
    folder = out / "vocabularies"
    folder.mkdir(exist_ok=True)
    records = []
    for target in TARGETS:
        labels = data.cities[target].to_numpy()
        controls = data.controls[data.controls.target == target].pivot(
            index="capital", columns="representation", values="predicted")
        for fold, train, test in city_folds(data.cities, target):
            names = data.cities.index[test]
            scale = data.scale[np.r_[train, test]]
            predictions = {m: controls.loc[names, m].to_numpy() for m in CONTROLS}
            if smoke:
                predictions["scale_only"] = probe(scale, labels[train])
            for name in SHAPES:
                path = folder / f"{target}_fold{fold}_{name}.npz"
                state = "reuse" if path.exists() else "fit"
                print(f"{target} | fold {fold+1}/5 | {name} | {state} | {len(train)} training cities",
                      flush=True)
                start = perf_counter()
                hist = histograms(data, name, train, test, path, n_init=1 if smoke else 6)
                predictions[name] = probe(hist, labels[train])
                predictions[name+"_scale"] = probe(np.column_stack((hist, scale)), labels[train])
                print(f"  completed in {perf_counter()-start:.1f} s", flush=True)
            for method, pred in predictions.items():
                reused = method in CONTROLS and not (smoke and method == "scale_only")
                records.append(pd.DataFrame(dict(target=target, method=method, fold=fold,
                    capital=names, true=labels[test], predicted=pred, reused=reused)))
            pd.concat(records, ignore_index=True).to_csv(out / "predictions.csv", index=False)
    return pd.concat(records, ignore_index=True)


def score(y, pred, classes):
    return f1_score(y, pred, average="macro", labels=classes, zero_division=0)


def summarize(predictions, cities, out, smoke):
    if predictions.duplicated(["target", "method", "capital"]).any():
        raise ValueError("Repeated out-of-fold prediction")
    rows, summary = [], []
    for target in TARGETS:
        truth = cities[target].dropna()
        classes = np.unique(truth)
        for method in METHODS:
            p = predictions[(predictions.target == target) & (predictions.method == method)]
            p = p.set_index("capital").sort_index()
            if (not p.true.equals(truth) or not p.predicted.isin(classes).all()
                    or not p.fold.equals(cities.loc[truth.index, target+"_fold"])):
                raise ValueError(f"Invalid out-of-fold predictions for {target}/{method}")
            scores = []
            for fold in FOLDS:
                part = p[p.fold == fold]
                scores.append(score(part.true, part.predicted, classes))
                rows.append(dict(target=target, method=method, fold=fold, n_test=len(part),
                                 classes_present=part.true.nunique(), n_classes=len(classes),
                                 macro_f1=scores[-1], accuracy=(part.true == part.predicted).mean()))
            summary.append(dict(target=target, method=method, n=len(p), macro_f1=np.mean(scores),
                                sd=np.std(scores, ddof=1), oof_macro_f1=score(p.true, p.predicted, classes),
                                oof_accuracy=(p.true == p.predicted).mean()))
    folds = pd.DataFrame(rows)
    folds.to_csv(out / "fold_metrics.csv", index=False)
    stats = pd.DataFrame(summary)
    stats.to_csv(out / "summary.csv", index=False)
    table = stats.pivot(index="method", columns="target", values="macro_f1").loc[list(METHODS), list(TARGETS)]
    table.to_csv(out / "table8.csv")
    print("SMOKE ONLY" if smoke else "Table 8 | five-fold mean macro-F1")
    print(table.round(5).to_string(), flush=True)
    comparisons = [("none", ref) for ref in ("scale_only", "classic", "fourier")]
    comparisons += [("none_scale", ref) for ref in ("none", "scale_only", "classic_scale", "fourier_scale")]
    contrasts = []
    for target in TARGETS:
        part = folds[folds.target == target].pivot(index="fold", columns="method", values="macro_f1")
        oof = stats[stats.target == target].set_index("method").oof_macro_f1
        for method, ref in comparisons:
            delta = part[method]-part[ref]
            contrasts.append(dict(target=target, method=method, reference=ref, delta=delta.mean(),
                                  sd=delta.std(), wins=(delta>0).sum(), oof_delta=oof[method]-oof[ref],
                                  **{f"fold_{k}": delta[k] for k in FOLDS}))
    pd.DataFrame(contrasts).to_csv(out / "paired_effects.csv", index=False)
    draw(stats, out, smoke)


def draw(stats, out, smoke):
    import matplotlib.pyplot as plt

    names = ["Majority", "Area", "Geometry", "Fourier", "Polygon-SSL",
             "Geometry + area", "Fourier + area", "Polygon-SSL + area"]
    fig, axes = plt.subplots(1, 3, sharex=True, sharey=True, figsize=(10.2, 3.85))
    y = np.arange(len(names))
    for ax, target in zip(axes, TARGETS):
        part = stats[stats.target == target].set_index("method").loc[list(METHODS)]
        for i, row in enumerate(part.itertuples()):
            color = "#00756c" if row.Index.startswith("none") else "#485d7b"
            ax.errorbar(row.macro_f1, i, xerr=row.sd, color=color, fmt="o", capsize=3, ms=5)
        ax.set_title(f"{target.title()} (n = {part.n.iloc[0]})")
        ax.set_yticks(y, names)
        ax.set_ylim(len(names)-.5, -.5)
        ax.set_xlim(0, max(.65, (stats.macro_f1+stats.sd).max()+.03))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=.2)
    fig.supxlabel("Macro-F1 (five-fold mean ± one standard deviation)", fontsize=10)
    if smoke:
        fig.text(.5, .5, "SMOKE TEST", size=24, alpha=.3, ha="center")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / ("figure5."+ext), dpi=200, bbox_inches="tight")
    plt.close(fig)


def manifest(args, mode):
    sources = [
        "scripts/capitals/eval_capital_transfer.py", "scripts/capitals/_capital_inputs.py",
        "scripts/capitals/capitals_repr_comparison.py", "scripts/_local_geometry.py",
        "scripts/eval_city_transfer.py", "scripts/eval_classic_shape_baselines.py",
        "scripts/_sensitivity_utils.py", "polygon_ssl/lightning_modules/classify.py",
        "polygon_ssl/models/encoder.py", "polygon_ssl/models/cyclic_transformer.py",
        "polygon_ssl/tokenizer/tokenizer.py", "polygon_ssl/tokenizer/resample.py", "polygon_ssl/tokenizer/features.py",
    ]
    return dict(mode=mode, device=args.device, batch_size=args.batch_size, threads=args.threads,
                checkpoint=CHECKPOINT, radius="centered, as in Table 4", k=K, seed=SEED,
                n_init=1 if args.smoke else 6, candidates_per_city=8 if args.smoke else 1500,
                sources={s: file_sha256(s) for s in sources}, inputs={str(k): v for k,v in FILES.items()},
                versions=dict(numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__,
                              torch=str(torch.__version__), shapely=shapely.__version__))


def run(args, out, mode):
    print(f"{mode} | {out.resolve()}", flush=True)
    meta = manifest(args, mode)
    if (out/"run.json").exists():
        if read_json(out/"run.json") != meta:
            raise ValueError("Run settings or code changed. Use the original settings or a fresh --out.")
        if (out/"SUCCESS.json").exists():
            status = read_json(out/"SUCCESS.json")
            for name, digest in status["outputs"].items():
                if file_sha256(out/name) != digest:
                    raise ValueError(f"Output changed after completion: {name}")
            print("Already completed. Verified result files.", flush=True)
            return
    else:
        if any(f.name not in {".lock", ".mpl", "run.tmp"} for f in out.iterdir()):
            raise ValueError("Output directory contains unrelated files")
        save_json(out/"run.json", meta)

    data = load_cohort(args.smoke)
    print(f"{len(data.cities)} cities | {len(data.buildings)} buildings | "
          f"{data.pool.size} vocabulary candidates | verified historical controls", flush=True)
    data.cities.to_csv(out/"cities.csv")
    save_arrays(out/"buildings.npz", shared_row=data.buildings.shared_row.to_numpy(),
                source_index=data.buildings.source_index.to_numpy(), offsets=data.offsets,
                pool=data.pool, scale=data.scale)
    outputs = ["cities.csv", "buildings.npz"]
    if args.check_only:
        load_encoder("cpu")
        print("Verified checkpoint, split labels, 588 descriptor samples and source hashes.", flush=True)
    else:
        data.descriptors["none"] = city_embeddings(data, out, args)
        if args.device == "cuda":
            torch.cuda.empty_cache()
        pred = evaluate(data, out, args.smoke)
        summarize(pred, data.cities, out, args.smoke)
        outputs += ["predictions.csv", "fold_metrics.csv", "summary.csv", "table8.csv",
                    "paired_effects.csv", "figure5.pdf", "figure5.png"]
    save_json(out/"SUCCESS.json", dict(mode=mode, cities=len(data.cities), buildings=len(data.buildings),
              outputs={s:file_sha256(out/s) for s in outputs}))
    print(f"Complete: {out.resolve()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--out", type=Path, help="Same settings and path resume completed city and fold caches")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check-only", action="store_true")
    modes.add_argument("--smoke", action="store_true", help="Use 16 buildings per city for a pipeline test")
    args = parser.parse_args()
    if min(args.threads, args.batch_size) <= 0:
        parser.error("Threads and batch size must be positive")
    os.chdir(ROOT)
    mode = "check" if args.check_only else "smoke" if args.smoke else "run"
    out = args.out or BASE / mode
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(out.resolve()/".mpl"))
    with (out/".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another process is using this output directory")
        torch.set_num_threads(args.threads)
        with threadpool_limits(limits=args.threads, user_api="openmp"), threadpool_limits(limits=1, user_api="blas"):
            run(args, out, mode)


if __name__ == "__main__":
    main()

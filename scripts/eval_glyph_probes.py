#!/usr/bin/env python
"""2B / Table 5: paired linear and Gaussian-kernel probes of frozen glyph representations."""
from __future__ import annotations

import argparse
from datetime import datetime
from itertools import product
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import shapely
import sklearn
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
import torch

from scripts._sensitivity_utils import file_sha256, geometry_ids, write_json
from scripts.eval_city_transfer import LEGACY
from scripts.eval_classic_shape_baselines import feature_matrix, make_classifier
from scripts.eval_glyph_transfer import embed_ssl, MODELS
from polygon_ssl.data.shape_cls import stratified_split, subsample_per_class

ROOT = Path(__file__).resolve().parents[1]
DATA = Path("data/downstream/glyph_shapes/glyph_corpus.parquet")
DATA_SHA = "98c83916922aa55ffe0798a2ea32e70d009f25c27808117c457b37bbc88ac0d8"
HISTORICAL = Path("runs/ijgis_next/glyph_transfer/glyph_transfer_results.csv")
SEEDS = (42, 43, 44, 45, 46)
BUDGETS = ("5", "10", "all")
RBF_METHODS = ("ssl-none", "ssl-full", "fourier")
# First candidate is the project's fixed RBF reference. Ties retain the first candidate.
GRID = tuple(product((10., 1., 100.), (1., .25, 4.)))


def inner_folds(labels, groups, seed):
    """Rows are relative to the budgeted training subset, not the original dataset."""
    # Randomize group IDs before stratification, keeping each group's class counts intact.
    unique, inverse = np.unique(groups, return_inverse=True)
    group_ids = np.random.default_rng(seed).permutation(len(unique))[inverse]
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=False)
    folds = list(splitter.split(np.zeros(len(labels)), labels, group_ids))
    for train, valid in folds:
        if (set(groups[train]) & set(groups[valid]) or set(labels[train]) != set(labels)
                or set(labels[valid]) != set(labels)):
            raise ValueError("Invalid group-aware inner fold")
    return folds


def split_plan(labels, groups, seeds):
    for seed in seeds:
        split = stratified_split(labels, seed=seed)
        for budget in BUDGETS:
            train = split["train"]
            if budget != "all":
                train = subsample_per_class(train, labels, int(budget), seed=seed)
            test = split["test"]
            fresh = ~np.isin(groups[test], groups[train])
            if not fresh.any():
                raise ValueError("All test contours occur in the budgeted training set")
            folds = inner_folds(labels[train], groups[train], seed)
            yield seed, budget, train, split["val"], test, fresh, folds


def rbf_fit(x, y, c, factor):
    """Multiply sklearn's gamma='scale' by the same factors for each feature family."""
    scaler = StandardScaler().fit(x)
    z = scaler.transform(x)
    var = float(z.astype(np.float64).var())
    gamma = factor / (z.shape[1] * var) if var > 0 else factor
    return scaler, SVC(kernel="rbf", C=c, gamma=gamma).fit(z, y)


def choose_rbf(x, labels, folds):
    # No held-out or test labels enter tuning, even in the 5-shot condition.
    rows = []
    for c, factor in GRID:
        scores = []
        for train, valid in folds:
            scaler, model = rbf_fit(x[train], labels[train], c, factor)
            scores.append(model.score(scaler.transform(x[valid]), labels[valid]))
        rows.append(dict(C=c, gamma_factor=factor, mean_cv_acc=float(np.mean(scores)),
                         **{f"fold_{i}": v for i, v in enumerate(scores)}))
    best = max(rows, key=lambda r: r["mean_cv_acc"])
    return (best["C"], best["gamma_factor"]), rows


def evaluate(features, labels, plans, out):
    scores, predictions, tuning = [], [], []
    for i, (seed, budget, train, _, test, fresh, folds) in enumerate(plans, 1):
        for name, x in features.items():
            spec = dict(seed=seed, budget=budget, method=name)
            models = {"linear": make_classifier("logistic", seed).fit(x[train], labels[train])}
            if name in RBF_METHODS:
                models["rbf_fixed"] = make_classifier("rbf_svm", seed).fit(x[train], labels[train])
                (c, factor), search = choose_rbf(x[train], labels[train], folds)
                tuning.extend(dict(**spec, **candidate) for candidate in search)
                scaler, svm = rbf_fit(x[train], labels[train], c, factor)
                models["rbf_cv"] = make_pipeline(scaler, svm)
            for head, model in models.items():
                pred = model.predict(x[test])
                hit = pred == labels[test]
                settings = dict(**spec, head=head)
                scores.append(dict(**settings, n_train=len(train), n_test=len(test),
                                   n_unseen=int(fresh.sum()), acc=hit.mean(),
                                   acc_unseen=hit[fresh].mean(), macro_f1=f1_score(labels[test], pred, average="macro"),
                                   C=model[-1].C, gamma_factor=factor if head == "rbf_cv" else
                                   (1. if head == "rbf_fixed" else np.nan)))
                predictions.append(pd.DataFrame(dict(**settings, row=test, true=labels[test],
                                                     predicted=pred, unseen=fresh)))
        print(f"[{i}/{len(plans)}] split={seed} budget={budget} train={len(train)} "
              f"test={len(test)} unseen_contours={fresh.sum()}", flush=True)
        pd.DataFrame(scores).to_csv(out / "per_seed.csv", index=False)
    pd.DataFrame(tuning).to_csv(out / "cv_grid.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(out / "predictions.csv.gz", index=False)
    return pd.DataFrame(scores)


def summarize(scores, out, smoke):
    group = ["method", "head", "budget"]
    stats = scores.groupby(group).agg(
        runs=("seed", "nunique"), acc=("acc", "mean"), sd=("acc", "std"),
        acc_unseen=("acc_unseen", "mean"), sd_unseen=("acc_unseen", "std"),
        macro_f1=("macro_f1", "mean"))
    if len(stats) != 33 or not stats.runs.eq(1 if smoke else 5).all():
        raise ValueError("Incomplete Table 5")
    stats.to_csv(out / "summary.csv")
    table = stats.acc.unstack().loc[:, list(BUDGETS)]
    table.to_csv(out / "table5_accuracy.csv")
    print(table.round(5).to_string())
    pairs = []
    for head in ("linear", "rbf_fixed", "rbf_cv"):
        for ref in ("fourier", "ssl-full"):
            a = scores[(scores.method == "ssl-none") & (scores["head"] == head)]
            b = scores[(scores.method == ref) & (scores["head"] == head)]
            joined = a.merge(b, on=["seed", "budget"], validate="1:1")
            if len(joined) != len(a):
                raise ValueError("Unpaired comparison")
            pairs.append(pd.DataFrame(dict(head=head, reference=ref, seed=joined.seed, budget=joined.budget,
                                           delta=joined.acc_x-joined.acc_y,
                                           delta_unseen=joined.acc_unseen_x-joined.acc_unseen_y)))
    deltas = pd.concat(pairs, ignore_index=True)
    deltas.to_csv(out / "paired_per_seed.csv", index=False)
    deltas.groupby(["head", "reference", "budget"]).agg(
        delta=("delta", "mean"), sd=("delta", "std"), wins=("delta", lambda v: int((v > 0).sum())),
        delta_unseen=("delta_unseen", "mean")).to_csv(out / "paired_effects.csv")
    if HISTORICAL.exists():
        old = pd.read_csv(HISTORICAL, dtype={"per_class": str}).rename(columns={"per_class": "budget"})
        base = scores[scores["head"] == "linear"].merge(
            old[old.kind == "probe"], on=["seed", "budget", "method"], how="left",
            suffixes=("", "_old"), validate="1:1")
        base["difference"] = base.acc - base.acc_old
        base.to_csv(out / "linear_reproduction.csv", index=False)
        print("Largest absolute difference from historical linear probe:", base.difference.abs().max())
    draw(stats, out, smoke)


def draw(stats, out, smoke):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.5), sharey=True)
    names = ["Fourier", "Full", "Boundary only"]
    for ax, (head, title) in zip(axes, [("linear", "Linear"), ("rbf_fixed", "RBF SVM (fixed)"),
                                      ("rbf_cv", "RBF SVM (inner CV)")]):
        for method, label, color, marker in zip(("fourier", "ssl-full", "ssl-none"), names,
                                                 ("#9a5529", "#586d9f", "#00766e"), ("o", "^", "s")):
            part = stats.loc[(method, head)].loc[list(BUDGETS)]
            ax.errorbar(np.arange(3), part.acc, yerr=part.sd.fillna(0), label=label, color=color,
                        marker=marker, capsize=3)
        ax.set_title(title)
        ax.set_xticks([0, 1, 2], ["5-shot", "10-shot", "All"])
        ax.set_ylim(max(0, stats.acc.min()-.13), 1.01)
        ax.grid(axis="y", alpha=.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Test accuracy")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, loc="lower center", frameon=False)
    fig.tight_layout(rect=[0, .11, 1, 1])
    if smoke:
        fig.text(.5, .5, "SMOKE TEST", ha="center", alpha=.25, size=24)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"figure3c.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def run(args, out):
    if file_sha256(DATA) != DATA_SHA:
        raise ValueError("Glyph corpus differs from Table 5")
    checkpoints = {}
    for mode in ("full", "none"):
        path, _, expected = LEGACY[mode]
        if MODELS[f"ssl-{mode}"] != path or file_sha256(path) != expected:
            raise ValueError(f"Unexpected {mode} checkpoint")
        checkpoints[mode] = dict(path=path, sha256=expected)
    df = pd.read_parquet(DATA)
    geoms = shapely.from_wkb(df.geometry.to_numpy())
    labels = df.label.to_numpy(dtype=np.int64)
    if not np.array_equal(np.bincount(labels), np.full(10, 146)):
        raise ValueError("Expected 146 rows per digit")
    groups = np.asarray(geometry_ids(geoms))
    seeds = SEEDS[:1] if args.smoke else SEEDS
    plans = list(split_plan(labels, groups, seeds))
    glyphs = pd.DataFrame(dict(row=np.arange(len(df)), label=labels, font=df.font, geometry_id=groups))
    glyphs["conflicting_labels"] = glyphs.groupby("geometry_id").label.transform("nunique") > 1
    glyphs.to_csv(out / "glyphs.csv", index=False)
    audit, splits = [], {}
    for seed, budget, tr, val, test, fresh, folds in plans:
        key = f"{seed}_{budget}"
        for name, idx in [("train", tr), ("val", val), ("test", test), ("unseen", test[fresh])]:
            splits[f"{key}_{name}"] = idx
        for j, (_, valid) in enumerate(folds):
            splits[f"{key}_inner_valid_{j}"] = tr[valid]
        audit.append(dict(seed=seed, budget=budget, train=len(tr), val=len(val), test=len(test),
                          repeated_test=int((~fresh).sum()), unseen_test=int(fresh.sum())))
    pd.DataFrame(audit).to_csv(out / "split_audit.csv", index=False)
    np.savez_compressed(out / "splits.npz", **splits)
    print(f"{len(df)} rows | {len(set(groups))} distinct contours | {df.font.nunique()} font names")
    src = ["scripts/eval_glyph_probes.py", "scripts/eval_glyph_transfer.py", "scripts/eval_city_transfer.py",
           "scripts/eval_classic_shape_baselines.py", "polygon_ssl/data/shape_cls.py",
           "polygon_ssl/tokenizer/features.py", "polygon_ssl/tokenizer/resample.py", "polygon_ssl/models/encoder.py"]
    write_json(out / "run.json", dict(data=str(DATA), sha256=DATA_SHA, checkpoints=checkpoints, seeds=seeds,
               grid=GRID, gamma="multiple of scale", inner_cv=3, budgets=BUDGETS, device=args.device,
               smoke=args.smoke, check_only=args.check_only, threads=args.threads, batch_size=args.batch_size,
               sklearn=sklearn.__version__, numpy=np.__version__, torch=torch.__version__,
               sources={p: file_sha256(p) for p in src}))
    if args.check_only:
        return
    features = {}
    for mode in ("none", "full"):
        print(f"Frozen {mode} encoder", flush=True)
        features[f"ssl-{mode}"] = embed_ssl(checkpoints[mode]["path"], mode, geoms, args.device, args.batch_size)
    for desc in ("fourier", "geom", "turning"):
        features[desc] = feature_matrix(geoms, desc, 128, 16)
    if not all(np.isfinite(x).all() for x in features.values()):
        raise ValueError("Non-finite descriptor")
    np.savez_compressed(out / "features.npz", **features)
    scores = evaluate(features, labels, plans, out)
    summarize(scores, out, args.smoke)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--smoke", action="store_true", help="Use only split 42 with all three budgets")
    modes.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)
    if min(args.threads, args.batch_size) < 1 or (args.device == "cuda" and not torch.cuda.is_available()):
        parser.error("Expected positive threads/batch size and an available device")
    mode = "check" if args.check_only else "smoke" if args.smoke else "run"
    out = args.out or Path("runs/glyph_probes_v1") / f"{mode}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("MPLCONFIGDIR", str(out.resolve() / ".mpl"))
    print(f"{mode} | {args.device} | {out.resolve()}", flush=True)
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=1, user_api="blas"):
        run(args, out)
    write_json(out / "SUCCESS.json", dict(mode=mode, smoke=args.smoke, check_only=args.check_only))
    print("Complete:", out.resolve())


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Paired significance tests for the building-shape classification comparisons.

All methods are evaluated on the SAME 5 seeds (42--46) = same stratified splits,
so accuracies are paired per seed. We report the paired t-test (scipy.ttest_rel,
two-sided) with the mean difference; Wilcoxon signed-rank is also reported but
note its two-sided p is floored at 0.0625 for n=5.

Per-seed accuracies are read from existing run CSVs; Fourier+RBF is (re)computed
on the same splits (it was only run single-seed before).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from polygon_ssl.data.shape_cls import YanShapeDataset, stratified_split, subsample_per_class
from scripts.eval_classic_shape_baselines import feature_matrix, make_classifier

SEEDS = [42, 43, 44, 45, 46]
BUDGETS = ["5", "10", "50", "all"]
DATA = "data/downstream/building_shapes/data/test_5010.shp"


def load_perseed(csv, mode=None, global_mode=None):
    """Return {(per_class): {seed: acc}} from a shape-cls results CSV."""
    df = pd.read_csv(csv)
    df["per_class"] = df["per_class"].astype(str)
    if mode is not None:
        df = df[df["mode"] == mode]
    if global_mode is not None and "global_mode" in df.columns:
        df = df[df["global_mode"] == global_mode]
    out = {}
    for pc in BUDGETS:
        sub = df[df["per_class"] == pc]
        out[pc] = {int(r.seed): float(r.test_acc) for r in sub.itertuples()}
    return out


def load_deep(csv, model):
    df = pd.read_csv(csv)
    df["per_class"] = df["per_class"].astype(str)
    df = df[df["model"] == model]
    return {pc: {int(r.seed): float(r.test_acc) for r in df[df.per_class == pc].itertuples()}
            for pc in BUDGETS}


def fourier_rbf_perseed():
    ds = YanShapeDataset(DATA)
    labels = ds.labels.numpy().astype(np.int64)
    X = feature_matrix(ds.geoms, "fourier", 128, 16)
    out = {pc: {} for pc in BUDGETS}
    for seed in SEEDS:
        sp = stratified_split(labels, seed=seed)
        tr, te = sp["train"], sp["test"]
        for pc in BUDGETS:
            tri = tr if pc == "all" else subsample_per_class(tr, labels, int(pc), seed=seed)
            clf = make_classifier("rbf_svm", seed)
            clf.fit(X[tri], labels[tri])
            out[pc][seed] = float((clf.predict(X[te]) == labels[te]).mean())
    return out


def paired(a: dict, b: dict):
    """a,b: {seed:acc}; aligned over SEEDS."""
    av = np.array([a[s] for s in SEEDS])
    bv = np.array([b[s] for s in SEEDS])
    diff = av - bv
    t_p = stats.ttest_rel(av, bv).pvalue
    try:
        w_p = stats.wilcoxon(av, bv).pvalue
    except ValueError:
        w_p = float("nan")
    return av.mean(), bv.mean(), diff.mean(), t_p, w_p


def main():
    methods = {
        "SSL-finetune": load_perseed("runs/ijgis_next/shape_cls_multiseed_5seed/shape_cls_results.csv",
                                     mode="finetune", global_mode="full"),
        "SSL-probe":    load_perseed("runs/ijgis_next/shape_cls_multiseed_5seed/shape_cls_results.csv",
                                     mode="probe", global_mode="full"),
        "SSL-scratch":  load_perseed("runs/ijgis_next/shape_cls_multiseed_5seed/shape_cls_results.csv",
                                     mode="scratch", global_mode="full"),
        "SSL-none-probe": load_perseed("runs/ijgis_next/shape_cls_multiseed_none/shape_cls_results.csv",
                                       mode="probe", global_mode="none"),
        "cnn1d": load_deep("runs/ijgis_next/deep_baselines/deep_baselines_results.csv", "cnn1d"),
        "gcn":   load_deep("runs/ijgis_next/deep_baselines/deep_baselines_results.csv", "gcn"),
    }
    print("computing Fourier+RBF on the same 5 splits...")
    methods["fourier-rbf"] = fourier_rbf_perseed()

    comparisons = [
        ("SSL-finetune", "cnn1d"),
        ("SSL-finetune", "fourier-rbf"),
        ("SSL-probe", "SSL-scratch"),
        ("SSL-none-probe", "fourier-rbf"),
        ("SSL-none-probe", "cnn1d"),
        ("cnn1d", "gcn"),
    ]
    rows = []
    for A, B in comparisons:
        for pc in BUDGETS:
            if not methods[A][pc] or not methods[B][pc]:
                continue
            ma, mb, d, tp, wp = paired(methods[A][pc], methods[B][pc])
            rows.append({
                "comparison": f"{A} vs {B}", "per_class": pc,
                "meanA": round(ma, 4), "meanB": round(mb, 4), "mean_diff": round(d, 4),
                "t_pvalue": f"{tp:.2e}", "wilcoxon_p": f"{wp:.3f}",
                "sig@0.05": "yes" if tp < 0.05 else "no",
            })
    out = pd.DataFrame(rows)
    out_dir = Path("runs/ijgis_next/significance")
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / "paired_tests.csv", index=False)
    (out_dir / "paired_tests.md").write_text(out.to_markdown(index=False) + "\n", encoding="utf-8")
    print(out.to_string(index=False))
    print(f"\nwrote {out_dir/'paired_tests.md'}")


if __name__ == "__main__":
    main()

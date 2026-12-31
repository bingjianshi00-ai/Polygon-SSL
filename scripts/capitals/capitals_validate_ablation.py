#!/usr/bin/env python
"""Does the learned SHAPE representation add signal beyond raw building SIZE?

Predicts national income group (4-class) and macro-region from three capital
descriptors, with 5-fold stratified CV (macro-F1):
  (a) scale-only  : log-area percentiles (needs no learned representation)
  (b) shape-only  : bag-of-shapes histogram over frozen embeddings
  (c) shape+scale : both
If (b) clearly beats the majority baseline and (c) > (a), the self-supervised
shape representation contributes beyond simply measuring footprint size.
Uses the cached capital embeddings (no re-embedding).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

K, SEED, MIN_BLDG = 64, 0, 1500
INCOME_ORD = {"Low income": 0, "Lower middle income": 1,
              "Upper middle income": 2, "High income": 3}


def macro_f1(X, y):
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(max_iter=5000, C=1.0, class_weight="balanced"))
    return cross_val_score(clf, X, y, cv=cv, scoring="f1_macro").mean()


def main():
    z = np.load("runs/ijgis_next/capitals/emb_cache.npz", allow_pickle=True)
    emb, logarea, cap_arr = z["emb"], z["logarea"], z["cap"]
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)
    cov = pd.read_csv("data/capitals/capitals_meta.csv").set_index("capital")

    counts = pd.Series(cap_arr).value_counts()
    caps = sorted(c for c in pd.unique(cap_arr)
                  if c in cov.index and counts.get(c, 0) >= MIN_BLDG)
    idx_by = {c: np.where(cap_arr == c)[0] for c in caps}

    rng = np.random.default_rng(SEED)
    pool = np.concatenate([emb[rng.choice(v, min(1500, len(v)), replace=False)] for v in idx_by.values()])
    km = KMeans(K, random_state=SEED, n_init=6).fit(pool)

    H = np.zeros((len(caps), K)); scale = np.zeros((len(caps), 5))
    for i, c in enumerate(caps):
        H[i] = np.bincount(km.predict(emb[idx_by[c]]), minlength=K) / len(idx_by[c])
        scale[i] = np.percentile(logarea[idx_by[c]], [10, 30, 50, 70, 90])

    inc = np.array([INCOME_ORD[cov.loc[c, "income_group"]] for c in caps])
    reg = np.array([cov.loc[c, "wb_region"] for c in caps])

    print(f"{len(caps)} capitals; income dist:", np.bincount(inc).tolist())
    for name, y in [("income (4-class)", inc), ("region", reg)]:
        # majority baseline macro-F1
        vc = pd.Series(y).value_counts(normalize=True)
        maj = pd.Series(y).mode().iat[0]
        base = (np.array(y) == maj).mean()
        f_scale = macro_f1(scale, y)
        f_shape = macro_f1(H, y)
        f_both = macro_f1(np.concatenate([H, scale], 1), y)
        print(f"\n=== predict {name} (macro-F1, 5-fold CV) ===")
        print(f"  majority-accuracy baseline : {base:.3f}")
        print(f"  scale-only (size)          : {f_scale:.3f}")
        print(f"  shape-only (bag-of-shapes) : {f_shape:.3f}")
        print(f"  shape + scale              : {f_both:.3f}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Representation-level control for the capitals application.

Question: does OUR self-supervised embedding beat established shape
descriptors when used as the per-building shape representation in the
*same* bag-of-shapes city pipeline?

We hold everything fixed (same capitals, same buildings, same K=64 k-means
shape vocabulary, same per-capital histogram, same 5-fold macro-F1 CV) and
swap only the per-building shape vector:
  (a) ours      : frozen Polygon-SSL embedding (from emb_cache.npz)
  (b) classic   : scale-invariant geometric descriptors
                  (compactness, rectangularity, elongation, convexity,
                   bbox-aspect, extent, log vertex count)
  (c) fourier   : normalized elliptic Fourier descriptors (rotation/scale/
                  translation invariant)
Targets: World Bank macro-region and income group. We also report scale-only
(log-area percentiles) and a majority baseline for reference.

Reuses the cached embeddings and reproduces the EXACT same building set/order
the cache was built from, so the three representations describe identical
footprints. Writes only to runs/ijgis_next/capitals/repr_comparison.{csv,txt}.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import Polygon
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from polygon_ssl.tokenizer.features import global_descriptors
from scripts.eval_classic_shape_baselines import fourier_descriptor

K, SEED, MIN_BLDG, N_PER = 64, 0, 1500, 3000
_EPS = 1e-12
INCOME_ORD = {"Low income": 0, "Lower middle income": 1,
              "Upper middle income": 2, "High income": 3}


def largest(g):
    return max(g.geoms, key=lambda p: p.area) if g.geom_type == "MultiPolygon" else g


def classic_shape_vec(poly: Polygon) -> np.ndarray:
    """Scale-invariant classic shape descriptor (no raw size)."""
    base = global_descriptors(poly)            # [logA, compact, rect, elong, convex, logV]
    minx, miny, maxx, maxy = poly.bounds
    w = max(maxx - minx, _EPS); h = max(maxy - miny, _EPS)
    bbox_aspect = min(w, h) / max(w, h)
    extent = poly.area / max(w * h, _EPS)
    # drop logA (size); keep shape-only descriptors + count + bbox stats
    return np.array([base[1], base[2], base[3], base[4], base[5],
                     bbox_aspect, extent], dtype=np.float64)


def bag_of_shapes(per_bldg, idx_by, caps):
    """k-means vocabulary over buildings -> per-capital histogram."""
    rng = np.random.default_rng(SEED)
    pool = np.concatenate([per_bldg[rng.choice(v, min(1500, len(v)), replace=False)]
                           for v in idx_by.values()])
    km = KMeans(K, random_state=SEED, n_init=6).fit(pool)
    H = np.zeros((len(caps), K))
    for i, c in enumerate(caps):
        a = km.predict(per_bldg[idx_by[c]])
        H[i] = np.bincount(a, minlength=K) / len(a)
    return H


def macro_f1(X, y):
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(max_iter=5000, C=1.0, class_weight="balanced"))
    return cross_val_score(clf, X, y, cv=cv, scoring="f1_macro").mean()


def main():
    z = np.load("runs/ijgis_next/capitals/emb_cache.npz", allow_pickle=True)
    emb, logarea_cache, cap_cache = z["emb"], z["logarea"], z["cap"]
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)

    # reproduce the EXACT building set/order the cache was built from
    df = pd.read_parquet("data/capitals/capitals_buildings.parquet")
    df = (df.groupby("capital", group_keys=False)
            .apply(lambda g: g.sample(min(N_PER, len(g)), random_state=SEED)))
    df = df.reset_index(drop=True)
    classic, fourier, logarea, caps_keep = [], [], [], []
    for b, cap in zip(df["geometry"].to_numpy(), df["capital"].to_numpy()):
        try:
            g = largest(shapely.force_2d(shapely.from_wkb(bytes(b))))
            if g.geom_type != "Polygon" or not g.is_valid or len(g.exterior.coords) < 4:
                continue
            xy = np.asarray(g.exterior.coords).copy()
            lat0 = xy[:, 1].mean()
            xy[:, 0] *= 111320.0 * np.cos(np.radians(lat0)); xy[:, 1] *= 110540.0
            mp = Polygon(xy)
            if mp.area < 1:
                continue
            classic.append(classic_shape_vec(mp))
            fourier.append(fourier_descriptor(mp, n_points=128, keep=16))
            logarea.append(np.log10(mp.area)); caps_keep.append(cap)
        except Exception:
            pass
    classic = np.asarray(classic); fourier = np.asarray(fourier)
    logarea = np.asarray(logarea); cap_arr = np.array(caps_keep)

    assert cap_arr.shape[0] == cap_cache.shape[0] and (cap_arr == cap_cache).all(), \
        f"building set mismatch: {cap_arr.shape} vs {cap_cache.shape}"
    print(f"aligned {len(cap_arr)} footprints with cache")

    cov = pd.read_csv("data/capitals/capitals_meta.csv").set_index("capital")
    counts = pd.Series(cap_arr).value_counts()
    caps = sorted(c for c in pd.unique(cap_arr)
                  if c in cov.index and counts.get(c, 0) >= MIN_BLDG)
    idx_by = {c: np.where(cap_arr == c)[0] for c in caps}
    print(f"{len(caps)} capitals after MIN_BLDG={MIN_BLDG}")

    # standardize per-building descriptors before vocabulary (emb already L2)
    cl_z = (classic - classic.mean(0)) / (classic.std(0) + 1e-9)
    H_ours = bag_of_shapes(emb, idx_by, caps)
    H_classic = bag_of_shapes(cl_z, idx_by, caps)
    H_fourier = bag_of_shapes(fourier, idx_by, caps)
    scale = np.zeros((len(caps), 5))
    for i, c in enumerate(caps):
        scale[i] = np.percentile(logarea[idx_by[c]], [10, 30, 50, 70, 90])

    inc = np.array([INCOME_ORD[cov.loc[c, "income_group"]] for c in caps])
    reg = np.array([cov.loc[c, "wb_region"] for c in caps])
    # Koppen main climate group (A/B/C/D); micro-island capitals over ocean are NaN
    kop = cov["koppen_main"].astype("string") if "koppen_main" in cov.columns else pd.Series(dtype="string")
    clim = np.array([kop.get(c, "") if isinstance(kop.get(c, ""), str) else "" for c in caps], dtype=object)
    clim_mask = np.array([isinstance(v, str) and v in {"A", "B", "C", "D"} for v in clim])

    def row_for(name, y, mask=None):
        if mask is None:
            mask = np.ones(len(caps), dtype=bool)
        y = np.asarray(y)[mask]
        maj = (y == pd.Series(y).mode().iat[0]).mean()
        return {
            "target": name,
            "n": int(mask.sum()),
            "majority": round(maj, 3),
            "scale_only": round(macro_f1(scale[mask], y), 3),
            "fourier_shape": round(macro_f1(H_fourier[mask], y), 3),
            "classic_shape": round(macro_f1(H_classic[mask], y), 3),
            "ours_shape": round(macro_f1(H_ours[mask], y), 3),
            "ours_shape+scale": round(macro_f1(np.concatenate([H_ours, scale], 1)[mask], y), 3),
        }

    rows = [
        row_for("region", reg),
        row_for("climate", clim, clim_mask),
        row_for("income", inc),
    ]
    out = pd.DataFrame(rows)
    out_dir = Path("runs/ijgis_next/capitals"); out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / "repr_comparison.csv", index=False)
    txt = out.to_string(index=False)
    (out_dir / "repr_comparison.txt").write_text(txt + "\n")
    print("\n=== bag-of-shapes representation comparison (5-fold macro-F1) ===")
    print(txt)
    print(f"\nwrote {out_dir/'repr_comparison.csv'}")


if __name__ == "__main__":
    main()

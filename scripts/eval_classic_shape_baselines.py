#!/usr/bin/env python
"""Classic shape-descriptor baselines for Yan building-shape experiments.

This script is intentionally standalone: it reads the same downstream
shapefile/split protocol as the Polygon-SSL experiments, writes only to a new
output directory, and does not touch existing checkpoints or result files.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from shapely import affinity
from shapely.geometry import Polygon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from polygon_ssl.data.shape_cls import YanShapeDataset, stratified_split, subsample_per_class
from polygon_ssl.tokenizer.features import global_descriptors
from polygon_ssl.tokenizer.resample import prepare_ring, turning_angles

_EPS = 1e-12


def _largest_polygon(geom) -> Polygon:
    if geom.geom_type == "Polygon":
        return geom
    if geom.geom_type == "MultiPolygon":
        return max(geom.geoms, key=lambda g: g.area)
    raise ValueError(f"unsupported geometry type: {geom.geom_type}")


def _interp_ring_at_arclength(poly: Polygon, n_points: int) -> np.ndarray:
    pts = prepare_ring(np.asarray(poly.exterior.coords, dtype=np.float64))
    edges = np.roll(pts, -1, axis=0) - pts
    seg = np.linalg.norm(edges, axis=1)
    perim = max(float(seg.sum()), _EPS)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    sample_s = np.linspace(0.0, perim, n_points, endpoint=False)
    idx = np.clip(np.searchsorted(cum, sample_s, side="right") - 1, 0, len(pts) - 1)
    local = (sample_s - cum[idx]) / np.maximum(seg[idx], _EPS)
    return pts[idx] + local[:, None] * edges[idx]


def geom_stats(poly: Polygon) -> np.ndarray:
    poly = _largest_polygon(poly)
    area = max(float(poly.area), _EPS)
    perim = max(float(poly.length), _EPS)
    minx, miny, maxx, maxy = poly.bounds
    width = max(float(maxx - minx), _EPS)
    height = max(float(maxy - miny), _EPS)
    bbox_area = max(width * height, _EPS)
    bbox_aspect = min(width, height) / max(width, height)
    extent = area / bbox_area
    n_vertices = max(len(poly.exterior.coords) - 1, 3)
    base = global_descriptors(poly, n_raw_vertices=n_vertices)
    return np.concatenate(
        [
            base,
            np.array(
                [
                    np.log(perim),
                    bbox_aspect,
                    extent,
                    float(len(poly.interiors)),
                ],
                dtype=np.float32,
            ),
        ]
    )


def fourier_descriptor(poly: Polygon, n_points: int = 128, keep: int = 16) -> np.ndarray:
    pts = _interp_ring_at_arclength(_largest_polygon(poly), n_points=n_points)
    z = pts[:, 0] + 1j * pts[:, 1]
    z = z - z.mean()
    scale = np.sqrt(np.mean(np.abs(z) ** 2))
    if scale <= _EPS:
        return np.zeros(2 * keep, dtype=np.float32)
    coeff = np.fft.fft(z / scale) / len(z)
    feat = np.concatenate([np.abs(coeff[1 : keep + 1]), np.abs(coeff[-keep:])])
    norm = np.linalg.norm(feat)
    if norm > _EPS:
        feat = feat / norm
    return feat.astype(np.float32)


def turning_stats(poly: Polygon, n_bins: int = 16) -> np.ndarray:
    pts = prepare_ring(np.asarray(_largest_polygon(poly).exterior.coords, dtype=np.float64))
    edges = np.roll(pts, -1, axis=0) - pts
    seg = np.linalg.norm(edges, axis=1)
    seg = seg / max(float(seg.sum()), _EPS)
    turn = turning_angles(pts)
    abs_turn = np.abs(turn)

    signed_hist, _ = np.histogram(turn, bins=n_bins, range=(-np.pi, np.pi), weights=seg)
    abs_bins = np.array([0.0, np.pi / 18.0, np.pi / 9.0, np.pi / 6.0, np.pi / 4.0, np.pi / 2.0, np.pi])
    abs_hist, _ = np.histogram(abs_turn, bins=abs_bins, weights=seg)
    entropy = -float(np.sum(seg * np.log(np.maximum(seg, _EPS)))) / np.log(max(len(seg), 2))
    stats = np.array(
        [
            float(abs_turn.mean()),
            float(abs_turn.std()),
            float(abs_turn.max()),
            float(np.sum(turn[turn > 0]) / (2.0 * np.pi)),
            float(np.sum(np.abs(turn[turn < 0])) / (2.0 * np.pi)),
            float((abs_turn >= np.deg2rad(15.0)).mean()),
            float((abs_turn >= np.deg2rad(30.0)).mean()),
            float((abs_turn >= np.deg2rad(60.0)).mean()),
            float((abs_turn >= np.deg2rad(90.0)).mean()),
            entropy,
        ],
        dtype=np.float32,
    )
    return np.concatenate([stats, signed_hist.astype(np.float32), abs_hist.astype(np.float32)])


def feature_matrix(
    geoms: list[Polygon],
    descriptor: str,
    fourier_points: int,
    fourier_keep: int,
) -> np.ndarray:
    rows = []
    for geom in geoms:
        parts = []
        if descriptor in {"geom", "all"}:
            parts.append(geom_stats(geom))
        if descriptor in {"fourier", "all"}:
            parts.append(fourier_descriptor(geom, n_points=fourier_points, keep=fourier_keep))
        if descriptor in {"turning", "all"}:
            parts.append(turning_stats(geom))
        if not parts:
            raise ValueError(f"unknown descriptor: {descriptor}")
        rows.append(np.concatenate(parts))
    x = np.vstack(rows).astype(np.float32)
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def make_classifier(name: str, seed: int):
    if name == "logistic":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=5000, C=10.0, random_state=seed),
        )
    if name == "rbf_svm":
        return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10.0, gamma="scale"))
    raise ValueError(f"unknown classifier: {name}")


def parse_per_class(values: list[str]) -> list[int | None]:
    parsed: list[int | None] = []
    for value in values:
        parsed.append(None if value == "all" else int(value))
    return parsed


def run_classification(
    args: argparse.Namespace,
    geoms: list[Polygon],
    labels: np.ndarray,
    out_dir: Path,
) -> None:
    split_cache = out_dir / f"classic_split_seed{args.seed}.json"
    splits = stratified_split(labels, seed=args.seed, cache_path=str(split_cache))
    rows = []

    for descriptor in args.descriptors:
        x = feature_matrix(geoms, descriptor, args.fourier_points, args.fourier_keep)
        for clf_name in args.classifiers:
            for per_class in parse_per_class(args.per_class_list):
                train_idx = splits["train"]
                if per_class is not None:
                    train_idx = subsample_per_class(train_idx, labels, per_class, seed=args.seed)
                clf = make_classifier(clf_name, args.seed)
                clf.fit(x[train_idx], labels[train_idx])
                val_pred = clf.predict(x[splits["val"]])
                test_pred = clf.predict(x[splits["test"]])
                rows.append(
                    {
                        "task": "shape_cls",
                        "descriptor": descriptor,
                        "classifier": clf_name,
                        "per_class": per_class if per_class is not None else "all",
                        "seed": args.seed,
                        "n_train": len(train_idx),
                        "n_val": len(splits["val"]),
                        "n_test": len(splits["test"]),
                        "val_acc": accuracy_score(labels[splits["val"]], val_pred),
                        "test_acc": accuracy_score(labels[splits["test"]], test_pred),
                    }
                )
                print(
                    f"[shape_cls] descriptor={descriptor:<7} clf={clf_name:<8} "
                    f"per_class={per_class or 'all':>3} test_acc={rows[-1]['test_acc']:.4f}"
                )

    path = out_dir / "classic_shape_cls_results.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    df = pd.DataFrame(rows)
    summary = df.sort_values(["per_class", "test_acc"], ascending=[True, False])
    summary.to_csv(out_dir / "classic_shape_cls_summary.csv", index=False)
    (out_dir / "classic_shape_cls_summary.md").write_text(
        summary.to_markdown(index=False) + "\n", encoding="utf-8"
    )
    print(f"[shape_cls] wrote {path}")


def transform_polygon(poly: Polygon, kind: str, rng: np.random.Generator) -> Polygon:
    if kind == "rotate":
        return affinity.rotate(poly, rng.uniform(0.0, 360.0), origin="centroid")
    if kind == "scale":
        factor = rng.uniform(0.5, 2.0)
        return affinity.scale(poly, xfact=factor, yfact=factor, origin="centroid")
    if kind == "reparam":
        seg = poly.exterior.length / int(rng.integers(100, 300))
        return poly.segmentize(seg)
    if kind == "roll":
        ring = np.asarray(poly.exterior.coords)[:-1]
        k = int(rng.integers(1, len(ring)))
        return Polygon(np.roll(ring, k, axis=0))
    raise ValueError(kind)


def l2_normalize(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), _EPS)


def class_map(sim: np.ndarray, labels: np.ndarray) -> float:
    aps = []
    order = np.argsort(-sim, axis=1)
    for i in range(sim.shape[0]):
        rel = (labels[order[i]] == labels[i]).astype(np.float64)
        rel[order[i] == i] = 0.0
        denom = rel.sum()
        if denom <= 0:
            continue
        hits = np.cumsum(rel)
        ranks = np.arange(1, len(rel) + 1)
        aps.append(float((rel * hits / ranks).sum() / denom))
    return float(np.mean(aps))


def scaled_embeddings(x_orig: np.ndarray, x_query: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    scaler = StandardScaler()
    z_orig = l2_normalize(scaler.fit_transform(x_orig))
    if x_query is None:
        return z_orig, z_orig
    return z_orig, l2_normalize(scaler.transform(x_query))


def run_retrieval(
    args: argparse.Namespace,
    geoms: list[Polygon],
    labels: np.ndarray,
    out_dir: Path,
) -> None:
    rng = np.random.default_rng(args.seed)
    idx = np.arange(len(geoms))
    if len(idx) > args.max_n:
        idx = np.sort(rng.choice(idx, args.max_n, replace=False))
    geoms = [geoms[i] for i in idx]
    labels = labels[idx]
    rows = []

    for descriptor in args.descriptors:
        x_orig = feature_matrix(geoms, descriptor, args.fourier_points, args.fourier_keep)
        z_orig, _ = scaled_embeddings(x_orig)
        orig_map = class_map(z_orig @ z_orig.T, labels)
        rows.append(
            {
                "task": "retrieval",
                "descriptor": descriptor,
                "seed": args.seed,
                "n": len(geoms),
                "transform": "orig",
                "cos_mean": 1.0,
                "cos_std": 0.0,
                "cos_min": 1.0,
                "recall_at_1": 1.0,
                "recall_at_5": 1.0,
                "map": orig_map,
            }
        )
        print(f"[retrieval] descriptor={descriptor:<7} transform=orig map={orig_map:.4f}")

        for kind in ("rotate", "scale", "reparam", "roll"):
            transformed = [transform_polygon(g, kind, rng) for g in geoms]
            x_t = feature_matrix(transformed, descriptor, args.fourier_points, args.fourier_keep)
            z_orig, z_t = scaled_embeddings(x_orig, x_t)
            cos = np.sum(z_orig * z_t, axis=1)
            sim = z_t @ z_orig.T
            rank_of_self = (sim > np.diag(sim)[:, None]).sum(axis=1)
            rows.append(
                {
                    "task": "retrieval",
                    "descriptor": descriptor,
                    "seed": args.seed,
                    "n": len(geoms),
                    "transform": kind,
                    "cos_mean": float(cos.mean()),
                    "cos_std": float(cos.std()),
                    "cos_min": float(cos.min()),
                    "recall_at_1": float((rank_of_self == 0).mean()),
                    "recall_at_5": float((rank_of_self < 5).mean()),
                    "map": class_map(sim, labels),
                }
            )
            print(
                f"[retrieval] descriptor={descriptor:<7} transform={kind:<7} "
                f"R@1={rows[-1]['recall_at_1']:.4f} cos={rows[-1]['cos_mean']:.4f}"
            )

    path = out_dir / "classic_retrieval_metrics.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "classic_retrieval_summary.csv", index=False)
    (out_dir / "classic_retrieval_summary.md").write_text(
        df.to_markdown(index=False) + "\n", encoding="utf-8"
    )
    print(f"[retrieval] wrote {path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/downstream/building_shapes/data/test_5010.shp")
    ap.add_argument("--out-dir", default="runs/ijgis_next/classic_baselines")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-n", type=int, default=3000)
    ap.add_argument("--per-class-list", nargs="+", default=["5", "10", "50", "all"])
    ap.add_argument("--descriptors", nargs="+", default=["geom", "fourier", "turning", "all"])
    ap.add_argument("--classifiers", nargs="+", default=["logistic", "rbf_svm"])
    ap.add_argument("--fourier-points", type=int, default=128)
    ap.add_argument("--fourier-keep", type=int, default=16)
    ap.add_argument("--skip-classification", action="store_true")
    ap.add_argument("--skip-retrieval", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = YanShapeDataset(args.data)
    geoms = [_largest_polygon(g) for g in dataset.geoms]
    labels = dataset.labels.numpy()
    print(f"loaded {len(geoms)} polygons from {args.data}")

    if not args.skip_classification:
        run_classification(args, geoms, labels, out_dir)
    if not args.skip_retrieval:
        run_retrieval(args, geoms, labels, out_dir)


if __name__ == "__main__":
    main()

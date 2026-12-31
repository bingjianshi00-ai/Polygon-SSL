#!/usr/bin/env python
"""Task 2 — zero-training shape retrieval + invariance verification.

For every test polygon, build four transformed copies (rotation, uniform
scaling, re-parameterization by edge densification, ring start-point roll),
embed everything with the frozen encoder, then report per transform:
  * cosine similarity between original and transformed embeddings (mean/std/min)
  * identity retrieval: query = transformed, database = originals, Recall@1/@5
  * class retrieval mAP (average precision over same-class ranking)

This is the empirical counterpart of Proposition 1: intrinsic-input models
should sit near cos = 1; coordinate-input baselines degrade.

Usage:
  python scripts/eval_retrieval.py --ckpt runs/pretrain/last.ckpt \
      --data data/downstream/building_shapes/data/test_5010.shp
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from shapely import affinity
from shapely.geometry import Polygon

from polygon_ssl.data.shape_cls import YanShapeDataset
from polygon_ssl.lightning_modules.classify import load_pretrained_encoder
from polygon_ssl.tokenizer.tokenizer import PolygonTokenizer, TokenizerConfig
from scripts._sensitivity_utils import tokenizer_config, identity_scores, class_ap


def transform_polygon(poly: Polygon, kind: str, rng: np.random.Generator) -> Polygon:
    if kind == "rotate":
        return affinity.rotate(poly, rng.uniform(0.0, 360.0), origin="centroid")
    if kind == "scale":
        f = rng.uniform(0.5, 2.0)
        return affinity.scale(poly, xfact=f, yfact=f, origin="centroid")
    if kind == "reparam":
        seg = poly.exterior.length / int(rng.integers(100, 300))
        return poly.segmentize(seg)
    if kind == "roll":
        ring = np.asarray(poly.exterior.coords)[:-1]
        k = int(rng.integers(1, len(ring)))
        return Polygon(np.roll(ring, k, axis=0))
    raise ValueError(kind)


@torch.no_grad()
def embed_all(encoder, tokenizer, geoms, device, batch_size=512) -> torch.Tensor:
    feats = [tokenizer(g) for g in geoms]
    tokens = torch.from_numpy(np.stack([f[0] for f in feats]))
    gfeat = torch.from_numpy(np.stack([f[1] for f in feats]))
    out = []
    for i in range(0, len(tokens), batch_size):
        out.append(
            encoder.embed(tokens[i : i + batch_size].to(device), gfeat[i : i + batch_size].to(device)).cpu()
        )
    z = torch.cat(out)
    return torch.nn.functional.normalize(z, dim=1)


def class_map(sim: torch.Tensor, labels: np.ndarray) -> float:
    """Mean average precision of same-class retrieval (query rows of sim)."""
    return float(np.nanmean(class_ap(sim.cpu().numpy(), labels)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True, help="path to test_5010.shp")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-n", type=int, default=2000, help="subsample size for speed")
    ap.add_argument("--batch-size", type=int, default=512, help="embedding batch size")
    ap.add_argument(
        "--global-mode",
        choices=["full", "no_area", "none"],
        default=None,
        help="global descriptor ablation: full, zero log(area), or zero all global features",
    )
    ap.add_argument("--out", default=None, help="optional .npz dump of embeddings")
    ap.add_argument("--config", default=None)
    ap.add_argument("--allow-tokenizer-override", action="store_true")
    ap.add_argument("--tie-atol", type=float, default=1e-7)
    ap.add_argument("--metrics-csv", default=None, help="optional CSV file for metrics")
    args = ap.parse_args()
    if args.batch_size < 1:
        ap.error("batch-size must be positive")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(args.seed)

    encoder, hp = load_pretrained_encoder(args.ckpt)
    encoder.eval().to(device)
    tok_cfg = tokenizer_config(hp, args.config, args.global_mode, args.allow_tokenizer_override)
    tokenizer = PolygonTokenizer(tok_cfg)
    args.global_mode = tok_cfg.global_mode

    dataset = YanShapeDataset(args.data)
    idx = np.arange(len(dataset.geoms))
    if len(idx) > args.max_n:
        idx = np.sort(rng.choice(idx, args.max_n, replace=False))
    geoms = [dataset.geoms[i] for i in idx]
    labels = dataset.labels.numpy()[idx]

    z_orig = embed_all(encoder, tokenizer, geoms, device, args.batch_size)
    orig_map = class_map(z_orig @ z_orig.t(), labels)
    orig_identity = identity_scores((z_orig @ z_orig.t()).numpy(), args.tie_atol)
    print(f"embedded {len(geoms)} originals; class-retrieval mAP (orig->orig): "
          f"{orig_map:.4f}\n")

    header = f"{'transform':<10} {'cos_mean':>9} {'cos_std':>8} {'cos_min':>8} {'R@1':>7} {'R@5':>7} {'mAP':>7}"
    print(header)
    print("-" * len(header))
    dumps = {"labels": labels, "z_orig": z_orig.numpy()}
    rows = [
        {
            "ckpt": args.ckpt,
            "data": args.data,
            "seed": args.seed,
            "global_mode": args.global_mode,
            "n": len(geoms),
            "transform": "orig",
            "cos_mean": 1.0,
            "cos_std": 0.0,
            "cos_min": 1.0,
            "recall_at_1": float(orig_identity["recall_at_1"].mean()),
            "recall_at_5": float(orig_identity["recall_at_5"].mean()),
            "tie_rate": float((orig_identity["tied_count"] > 1).mean()),
            "tie_atol": args.tie_atol,
            "map": orig_map,
        }
    ]
    for kind in ("rotate", "scale", "reparam", "roll"):
        transformed = [transform_polygon(g, kind, rng) for g in geoms]
        z_t = embed_all(encoder, tokenizer, transformed, device, args.batch_size)
        cos = (z_t * z_orig).sum(dim=1)
        sim = z_t @ z_orig.t()  # query transformed against original database
        identity = identity_scores(sim.numpy(), args.tie_atol)
        r1 = float(identity["recall_at_1"].mean())
        r5 = float(identity["recall_at_5"].mean())
        map_value = class_map(sim, labels)
        print(
            f"{kind:<10} {cos.mean():9.4f} {cos.std():8.4f} {cos.min():8.4f} "
            f"{r1:7.4f} {r5:7.4f} {map_value:7.4f}"
        )
        rows.append(
            {
                "ckpt": args.ckpt,
                "data": args.data,
                "seed": args.seed,
                "global_mode": args.global_mode,
                "n": len(geoms),
                "transform": kind,
                "cos_mean": float(cos.mean()),
                "cos_std": float(cos.std()),
                "cos_min": float(cos.min()),
                "recall_at_1": r1,
                "recall_at_5": r5,
                "tie_rate": float((identity["tied_count"] > 1).mean()),
                "tie_atol": args.tie_atol,
                "map": map_value,
            }
        )
        dumps[f"z_{kind}"] = z_t.numpy()

    if args.out:
        np.savez(args.out, **dumps)
        print(f"\nsaved embeddings to {args.out}")
    if args.metrics_csv:
        path = Path(args.metrics_csv)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"saved metrics to {path}")


if __name__ == "__main__":
    main()

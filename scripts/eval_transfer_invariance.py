#!/usr/bin/env python
"""Evaluate OOD transform invariance on transfer-city building samples."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import shapely
import torch
from shapely import affinity
from shapely.geometry import Polygon
from tqdm.auto import tqdm

from polygon_ssl.lightning_modules.classify import load_pretrained_encoder
from polygon_ssl.tokenizer.tokenizer import PolygonTokenizer, TokenizerConfig
from scripts._sensitivity_utils import tokenizer_config, identity_scores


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
        if len(ring) < 4:
            return poly
        k = int(rng.integers(1, len(ring)))
        return Polygon(np.roll(ring, k, axis=0))
    raise ValueError(kind)


@torch.no_grad()
def embed_all(encoder, tokenizer, geoms, device: str, batch_size: int) -> torch.Tensor:
    out = []
    for i in range(0, len(geoms), batch_size):
        feats = [tokenizer(g) for g in geoms[i : i + batch_size]]
        tokens = torch.from_numpy(np.stack([f[0] for f in feats])).to(device)
        gfeat = torch.from_numpy(np.stack([f[1] for f in feats])).to(device)
        z = encoder.embed(tokens, gfeat)
        out.append(torch.nn.functional.normalize(z, dim=1).cpu())
    return torch.cat(out, dim=0)


def sample_city_rows(df: pd.DataFrame, max_n: int, rng: np.random.Generator) -> pd.DataFrame:
    if len(df) <= max_n:
        return df.reset_index(drop=True)
    idx = rng.choice(df.index.to_numpy(), max_n, replace=False)
    return df.loc[np.sort(idx)].reset_index(drop=True)


def city_metrics(encoder, tokenizer, city_df, city: str, args, device: str, rng) -> list[dict]:
    geoms = [shapely.from_wkb(x) for x in city_df["geometry"].to_list()]
    z_orig = embed_all(encoder, tokenizer, geoms, device, args.batch_size)
    rows = []
    for kind in args.transforms:
        transformed = [transform_polygon(g, kind, rng) for g in geoms]
        z_t = embed_all(encoder, tokenizer, transformed, device, args.batch_size)
        cos = (z_t * z_orig).sum(dim=1)
        sim = z_t @ z_orig.t()
        identity = identity_scores(sim.numpy(), getattr(args, "tie_atol", 1e-7))
        rows.append(
            {
                "city": city,
                "region": str(city_df["source_region"].iloc[0]) if "source_region" in city_df else "",
                "n": len(geoms),
                "transform": kind,
                "cos_mean": float(cos.mean()),
                "cos_std": float(cos.std()),
                "cos_min": float(cos.min()),
                "recall_at_1": float(identity["recall_at_1"].mean()),
                "recall_at_5": float(identity["recall_at_5"].mean()),
                "median_rank": float(np.median(identity["expected_rank"])),
                "tie_rate": float((identity["tied_count"] > 1).mean()),
                "tie_atol": getattr(args, "tie_atol", 1e-7),
            }
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="transfer corpus parquet")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True, help="metrics CSV")
    ap.add_argument("--max-per-city", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--global-mode", default=None, choices=["full", "no_area", "none"],
                    help="must match the tokenizer global_mode the checkpoint was trained with")
    ap.add_argument("--config", default=None)
    ap.add_argument("--allow-tokenizer-override", action="store_true")
    ap.add_argument("--tie-atol", type=float, default=1e-7)
    ap.add_argument(
        "--transforms",
        nargs="+",
        default=["rotate", "scale", "reparam", "roll"],
        choices=["rotate", "scale", "reparam", "roll"],
    )
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    df = pd.read_parquet(args.input)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder, hp = load_pretrained_encoder(args.ckpt)
    encoder.eval().to(device)
    tokenizer = PolygonTokenizer(tokenizer_config(hp, args.config, args.global_mode, args.allow_tokenizer_override))

    rows = []
    cities = sorted(df["source_city"].unique())
    for city in tqdm(cities, desc="cities", unit="city", dynamic_ncols=True):
        city_df = sample_city_rows(df[df["source_city"] == city], args.max_per_city, rng)
        rows.extend(city_metrics(encoder, tokenizer, city_df, city, args, device, rng))

    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[done] wrote {path}")
    summary = pd.DataFrame(rows).groupby("transform")[["cos_mean", "recall_at_1", "recall_at_5"]].mean()
    print(summary.to_string(float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()

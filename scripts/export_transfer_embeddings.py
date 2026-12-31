#!/usr/bin/env python
"""Export frozen encoder embeddings for sampled transfer-city polygons."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import shapely
import torch
from tqdm.auto import tqdm

from polygon_ssl.lightning_modules.classify import load_pretrained_encoder
from polygon_ssl.tokenizer.tokenizer import PolygonTokenizer, TokenizerConfig


def choose_rows(df: pd.DataFrame, max_per_city: int | None, seed: int) -> pd.DataFrame:
    if max_per_city is None:
        return df.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    parts = []
    for _, sub in df.groupby("source_city", sort=True):
        if len(sub) > max_per_city:
            idx = rng.choice(sub.index.to_numpy(), max_per_city, replace=False)
            sub = sub.loc[np.sort(idx)]
        parts.append(sub)
    return pd.concat(parts, ignore_index=True)


@torch.no_grad()
def embed_geometries(encoder, tokenizer, geoms, device: str, batch_size: int) -> np.ndarray:
    out = []
    for i in tqdm(range(0, len(geoms), batch_size), desc="embed", unit="batch", dynamic_ncols=True):
        batch = geoms[i : i + batch_size]
        feats = [tokenizer(g) for g in batch]
        tokens = torch.from_numpy(np.stack([f[0] for f in feats])).to(device)
        gfeat = torch.from_numpy(np.stack([f[1] for f in feats])).to(device)
        z = encoder.embed(tokens, gfeat)
        z = torch.nn.functional.normalize(z, dim=1)
        out.append(z.cpu().numpy().astype(np.float32))
    return np.concatenate(out, axis=0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="transfer corpus parquet")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out-npz", required=True, help="compressed embedding matrix + row ids")
    ap.add_argument("--out-meta", required=True, help="metadata parquet aligned with embeddings")
    ap.add_argument("--max-per-city", type=int, default=5000)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_parquet(args.input)
    df = choose_rows(df, args.max_per_city, args.seed)
    print(f"[data] {len(df):,} rows selected from {args.input}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder, hp = load_pretrained_encoder(args.ckpt)
    encoder.eval().to(device)
    tokenizer = PolygonTokenizer(
        TokenizerConfig(n_points=hp.get("n_points", 64), use_radius=hp.get("d_in", 4) == 4)
    )

    geoms = [shapely.from_wkb(x) for x in df["geometry"].to_list()]
    emb = embed_geometries(encoder, tokenizer, geoms, device=device, batch_size=args.batch_size)
    Path(args.out_npz).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_npz, embeddings=emb, row_index=df.index.to_numpy())

    meta_cols = [
        "source_city",
        "source_region",
        "source_file",
        "source_fid",
        "osm_id",
        "area",
        "nverts",
        "utm_epsg",
        "bucket",
    ]
    meta = df[[c for c in meta_cols if c in df.columns]].copy()
    Path(args.out_meta).parent.mkdir(parents=True, exist_ok=True)
    meta.to_parquet(args.out_meta, index=False)
    print(f"[done] embeddings: {args.out_npz} {emb.shape}")
    print(f"[done] metadata:   {args.out_meta}")


if __name__ == "__main__":
    main()

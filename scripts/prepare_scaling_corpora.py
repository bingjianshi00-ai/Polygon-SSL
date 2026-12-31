#!/usr/bin/env python
"""Create nested pretraining-corpus subsets for the data-scaling study.

A single fixed permutation of the 2M corpus is taken; the 0.2M/0.5M/1.0M
subsets are prefixes of it, so they are strictly nested (0.2M subset of 0.5M
subset of 1.0M subset of full). Because the full corpus is already a stratified
sample over country x (vertex-bucket x area-quartile), a random prefix preserves
that distribution in expectation. The 2.0M point reuses the original corpus
directly (no copy).

Writes only to data/pretrain/scaling/; does not touch the original corpus.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SUBSETS = {"0p2M": 200_000, "0p5M": 500_000, "1p0M": 1_000_000}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", default="data/pretrain/corpus.parquet")
    ap.add_argument("--out-dir", default="data/pretrain/scaling")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.corpus)
    n = len(df)
    print(f"loaded full corpus: {n} rows, {len(df.columns)} cols")
    perm = np.random.default_rng(args.seed).permutation(n)

    for name, size in SUBSETS.items():
        if size > n:
            print(f"  skip {name}: requested {size} > {n}")
            continue
        sub = df.iloc[perm[:size]].reset_index(drop=True)
        path = out_dir / f"corpus_{name}.parquet"
        sub.to_parquet(path, index=False)
        # sanity: distribution preservation on the bucket column
        frac = (sub["bucket"].value_counts(normalize=True).sort_index()
                if "bucket" in sub else None)
        print(f"  wrote {path}  ({len(sub)} rows)"
              + (f"  bucket-KL≈{kl(df['bucket'], sub['bucket']):.2e}" if frac is not None else ""))
    print(f"\n2.0M point uses original corpus directly: {args.corpus}")


def kl(full, sub):
    p = full.value_counts(normalize=True).sort_index()
    q = sub.value_counts(normalize=True).sort_index().reindex(p.index, fill_value=1e-9)
    return float((p * np.log(p / q)).sum())


if __name__ == "__main__":
    main()

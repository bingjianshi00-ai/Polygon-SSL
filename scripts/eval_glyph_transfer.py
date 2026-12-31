#!/usr/bin/env python
"""Out-of-domain transfer test: building-pretrained encoder on font-glyph shapes.

The encoder never saw a glyph during pretraining (OSM buildings only). We freeze
it, read out [CLS] embeddings, and fit a linear classifier (label-efficiency
protocol identical to the building-shape experiments) to test whether the
representation transfers to a different polygon domain. Baselines on the SAME
splits: classic descriptors (Fourier / geometry / turning) with the same linear
head, and supervised end-to-end deep nets (1D-CNN, GCN) from
scripts/eval_deep_baselines.py.

Writes only to runs/ijgis_next/glyph_transfer/.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from polygon_ssl.data.shape_cls import stratified_split, subsample_per_class
from polygon_ssl.lightning_modules.classify import load_pretrained_encoder
from polygon_ssl.tokenizer.tokenizer import PolygonTokenizer, TokenizerConfig
from scripts.eval_classic_shape_baselines import feature_matrix
from scripts.eval_deep_baselines import (
    CNN1D,
    GCN,
    cyclic_norm_adj,
    node_features,
    resample_ring,
)

MODELS = {
    "ssl-full": "runs/pretrain_5gpu/step0078000-val1.9561.ckpt",
    "ssl-none": "runs/pretrain_global_none/step0078000-val2.0311.ckpt",
}
GLOBAL_MODE = {"ssl-full": "full", "ssl-none": "none"}


@torch.no_grad()
def embed_ssl(ckpt, global_mode, geoms, device, batch_size=1024):
    encoder, hp = load_pretrained_encoder(ckpt)
    encoder.eval().to(device)
    tok = PolygonTokenizer(TokenizerConfig(
        n_points=hp.get("n_points", 64), use_radius=hp.get("d_in", 4) == 4,
        global_mode=global_mode))
    out = []
    for i in range(0, len(geoms), batch_size):
        feats = [tok(g) for g in geoms[i:i + batch_size]]
        tokens = torch.from_numpy(np.stack([f[0] for f in feats])).to(device)
        gfeat = torch.from_numpy(np.stack([f[1] for f in feats])).to(device)
        out.append(encoder.embed(tokens, gfeat).cpu())
    return torch.cat(out).numpy().astype(np.float32)


def linear_probe(X, labels, splits, per_class, seed):
    tr = splits["train"]
    if per_class is not None:
        tr = subsample_per_class(tr, labels, per_class, seed=seed)
    te = splits["test"]
    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(max_iter=5000, C=10.0, random_state=seed))
    clf.fit(X[tr], labels[tr])
    return float((clf.predict(X[te]) == labels[te]).mean())


def train_deep(model_name, X, labels, splits, per_class, seed, adj, n_classes, device,
               epochs=100, bs=256):
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr = splits["train"]
    if per_class is not None:
        tr = subsample_per_class(tr, labels, per_class, seed=seed)
    te = splits["test"]
    Xt = torch.from_numpy(X).to(device)
    yt = torch.from_numpy(labels).to(device)
    if model_name == "cnn1d":
        model = CNN1D(n_classes).to(device)
        fwd = lambda idx: model(Xt[idx])
    else:
        model = GCN(X.shape[2], n_classes).to(device)
        fwd = lambda idx: model(Xt[idx], adj)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()
    tr_t = torch.as_tensor(tr, device=device)
    for _ in range(epochs):
        model.train()
        perm = tr_t[torch.randperm(len(tr_t), device=device)]
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            lossf(fwd(idx), yt[idx]).backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        te_t = torch.as_tensor(te, device=device)
        acc = (fwd(te_t).argmax(1) == yt[te_t]).float().mean().item()
    return acc


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/downstream/glyph_shapes/glyph_corpus.parquet")
    ap.add_argument("--out-dir", default="runs/ijgis_next/glyph_transfer")
    ap.add_argument("--seeds", nargs="*", type=int, default=[42, 43, 44, 45, 46])
    ap.add_argument("--per-class", nargs="*", default=["5", "10", "all"])
    ap.add_argument("--n-points", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    device = args.device if torch.cuda.is_available() else "cpu"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.data)
    geoms = [shapely.from_wkb(b) for b in df["geometry"]]
    labels = df["label"].to_numpy().astype(np.int64)
    n_classes = int(labels.max()) + 1
    print(f"loaded {len(geoms)} glyphs, {n_classes} classes")

    # --- precompute features ---
    feat_cache = {}
    for name in MODELS:
        print(f"embedding {name} ...")
        feat_cache[name] = embed_ssl(MODELS[name], GLOBAL_MODE[name], geoms, device)
    for desc in ("fourier", "geom", "turning"):
        feat_cache[desc] = feature_matrix(geoms, desc, 128, 16)
    coords = np.stack([resample_ring(g, args.n_points) for g in geoms])      # (M,N,2)
    node_feats = np.stack([node_features(c) for c in coords])               # (M,N,5)
    adj = cyclic_norm_adj(args.n_points).to(device)

    probe_methods = list(MODELS) + ["fourier", "geom", "turning"]
    deep_methods = ["cnn1d", "gcn"]
    rows = []
    for seed in args.seeds:
        splits = stratified_split(labels, seed=seed)
        for pc in args.per_class:
            per_class = None if pc == "all" else int(pc)
            for m in probe_methods:
                acc = linear_probe(feat_cache[m], labels, splits, per_class, seed)
                rows.append({"method": m, "kind": "probe", "per_class": pc, "seed": seed, "acc": acc})
            for m in deep_methods:
                X = coords if m == "cnn1d" else node_feats
                acc = train_deep(m, X, labels, splits, per_class, seed, adj, n_classes, device)
                rows.append({"method": m, "kind": "supervised", "per_class": pc, "seed": seed, "acc": acc})
            print(f"  seed={seed} pc={pc:>3}: " +
                  " ".join(f"{r['method']}={r['acc']:.3f}" for r in rows[-len(probe_methods)-len(deep_methods):]))

    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "glyph_transfer_results.csv", index=False)
    summary = (res.groupby(["method", "kind", "per_class"])["acc"].agg(["mean", "std"]).reset_index())
    summary["mean_std"] = summary.apply(lambda r: f"{r['mean']:.4f}±{r['std']:.4f}", axis=1)
    summary = summary.sort_values(["per_class", "mean"], ascending=[True, False])
    summary.to_csv(out_dir / "glyph_transfer_summary.csv", index=False)
    (out_dir / "glyph_transfer_summary.md").write_text(
        summary[["method", "kind", "per_class", "mean_std"]].to_markdown(index=False) + "\n",
        encoding="utf-8")
    print("\n=== glyph transfer (test acc, mean±std over seeds) ===")
    print(summary[["method", "kind", "per_class", "mean_std"]].to_string(index=False))


if __name__ == "__main__":
    main()

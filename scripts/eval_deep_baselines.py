#!/usr/bin/env python
"""Deep-learning baselines for building-shape classification, on the SAME Yan
dataset / split / label-efficiency protocol as Polygon-SSL.

Two faithful reimplementations of well-cited published architecture families
(trained supervised end-to-end; we re-implement the architecture and train it on
our exact split so the numbers are directly comparable):

  * cnn1d -- 1D-CNN over the resampled boundary coordinate sequence.
      Following van 't Veer, Bloem & Folmer (2018), "Deep Learning for
      Classification Tasks on Geospatial Vector Polygons" (arXiv:1806.03857),
      and the ResNet1D polygon baseline in Mai et al. (2023, GeoInformatica
      27(2):289-340, "Towards General-Purpose Representation Learning of
      Polygonal Geometries").

  * gcn -- Graph Convolutional Network (Kipf & Welling, 2017) over the building
      exterior graph (nodes = boundary vertices, edges = boundary adjacency),
      i.e. the graph construction of the GCAE shape model of Yan, Ai, Yang & Tong
      (2021, IJGIS 35(3):490-512, "Graph convolutional autoencoder model for the
      shape coding and cognition of buildings in maps"). GCAE is an
      unsupervised autoencoder; here we train its graph encoder + a classifier
      head supervised, for a like-for-like classification comparison.

Same protocol as scripts/suites/run_shape_cls_multiseed.sh: 100 epochs, batch 256,
Adam lr 1e-3, per-class label budgets {5,10,50,all}, seeds {42..46}, identical
stratified split (polygon_ssl.data.shape_cls.stratified_split).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from polygon_ssl.data.shape_cls import (
    SHAPE_CLASSES,
    YanShapeDataset,
    stratified_split,
    subsample_per_class,
)


# --------------------------- input construction ---------------------------

def resample_ring(geom, n: int) -> np.ndarray:
    """Equal-arclength resample of the exterior to n points; translation+scale
    normalized (center at centroid, divide by RMS radius)."""
    ring = geom.exterior
    L = ring.length
    pts = np.array([ring.interpolate(t / n * L).coords[0] for t in range(n)], dtype=np.float64)
    pts = pts - pts.mean(axis=0, keepdims=True)
    rms = np.sqrt((pts**2).sum(axis=1).mean()) + 1e-9
    return (pts / rms).astype(np.float32)


def node_features(coords: np.ndarray) -> np.ndarray:
    """Per-node features for the GCN: normalized (x,y), segment length, turning
    angle (sin,cos) -- the local geometric descriptors used by Yan et al. 2021."""
    n = len(coords)
    nxt = np.roll(coords, -1, axis=0)
    prv = np.roll(coords, 1, axis=0)
    seg = np.linalg.norm(nxt - coords, axis=1, keepdims=True)
    v1 = coords - prv
    v2 = nxt - coords
    a1 = np.arctan2(v1[:, 1], v1[:, 0])
    a2 = np.arctan2(v2[:, 1], v2[:, 0])
    turn = np.arctan2(np.sin(a2 - a1), np.cos(a2 - a1))
    return np.concatenate(
        [coords, seg, np.sin(turn)[:, None], np.cos(turn)[:, None]], axis=1
    ).astype(np.float32)  # (n, 5)


def cyclic_norm_adj(n: int) -> torch.Tensor:
    """Symmetric-normalized adjacency of a cycle graph with self-loops (Kipf-Welling)."""
    A = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        A[i, (i + 1) % n] = 1.0
        A[i, (i - 1) % n] = 1.0
    A += np.eye(n, dtype=np.float32)
    d = A.sum(1)
    dinv = np.diag(1.0 / np.sqrt(d))
    return torch.from_numpy(dinv @ A @ dinv)


# --------------------------- models ---------------------------

class CNN1D(nn.Module):
    """1D-CNN over the (2, N) boundary coordinate sequence (circular padding)."""

    def __init__(self, n_classes: int, ch: int = 64):
        super().__init__()
        def block(cin, cout):
            return nn.Sequential(
                nn.Conv1d(cin, cout, 5, padding=2, padding_mode="circular"),
                nn.BatchNorm1d(cout), nn.ReLU(),
            )
        self.net = nn.Sequential(block(2, ch), block(ch, ch * 2), block(ch * 2, ch * 2))
        self.head = nn.Linear(ch * 2, n_classes)

    def forward(self, x):  # x: (B, N, 2)
        h = self.net(x.transpose(1, 2))          # (B, C, N)
        h = h.mean(dim=2)                         # global average pool
        return self.head(h)


class GCNLayer(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.lin = nn.Linear(cin, cout)

    def forward(self, x, adj):  # x:(B,N,F) adj:(N,N)
        return torch.einsum("nm,bmf->bnf", adj, self.lin(x))


class GCN(nn.Module):
    """3-layer GCN over the exterior graph + mean pool + classifier."""

    def __init__(self, in_dim: int, n_classes: int, hid: int = 128):
        super().__init__()
        self.g1, self.g2, self.g3 = GCNLayer(in_dim, hid), GCNLayer(hid, hid), GCNLayer(hid, hid)
        self.act = nn.ReLU()
        self.head = nn.Sequential(nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, n_classes))

    def forward(self, x, adj):
        x = self.act(self.g1(x, adj))
        x = self.act(self.g2(x, adj))
        x = self.act(self.g3(x, adj))
        return self.head(x.mean(dim=1))


# --------------------------- train / eval ---------------------------

def train_eval(model_name, X, labels, splits, per_class, seed, adj, device, epochs, bs):
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr = splits["train"]
    if per_class is not None:
        tr = subsample_per_class(tr, labels, per_class, seed=seed)
    te = splits["test"]
    Xt = torch.from_numpy(X).to(device)
    yt = torch.from_numpy(labels).to(device)

    if model_name == "cnn1d":
        model = CNN1D(len(SHAPE_CLASSES)).to(device)
        fwd = lambda idx: model(Xt[idx])
    else:
        model = GCN(X.shape[2], len(SHAPE_CLASSES)).to(device)
        fwd = lambda idx: model(Xt[idx], adj)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()

    tr_t = torch.as_tensor(tr, device=device)
    for _ in range(epochs):
        model.train()
        perm = tr_t[torch.randperm(len(tr_t), device=device)]
        for i in range(0, len(perm), bs):
            idx = perm[i : i + bs]
            opt.zero_grad()
            loss = lossf(fwd(idx), yt[idx])
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        te_t = torch.as_tensor(te, device=device)
        pred = fwd(te_t).argmax(1)
        acc = (pred == yt[te_t]).float().mean().item()
    return acc


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/downstream/building_shapes/data/test_5010.shp")
    ap.add_argument("--out-dir", default="runs/ijgis_next/deep_baselines")
    ap.add_argument("--models", nargs="*", default=["cnn1d", "gcn"])
    ap.add_argument("--n-points", type=int, default=64)
    ap.add_argument("--seeds", nargs="*", type=int, default=[42, 43, 44, 45, 46])
    ap.add_argument("--per-class", nargs="*", default=["5", "10", "50", "all"])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = YanShapeDataset(args.data)
    labels = ds.labels.numpy().astype(np.int64)
    coords = np.stack([resample_ring(g, args.n_points) for g in ds.geoms])  # (M,N,2)
    feats = np.stack([node_features(c) for c in coords])                    # (M,N,5)
    adj = cyclic_norm_adj(args.n_points).to(args.device)
    print(f"loaded {len(labels)} polygons, {len(SHAPE_CLASSES)} classes")

    rows = []
    for model_name in args.models:
        X = coords if model_name == "cnn1d" else feats
        for seed in args.seeds:
            splits = stratified_split(labels, seed=seed)
            for pc in args.per_class:
                per_class = None if pc == "all" else int(pc)
                acc = train_eval(model_name, X, labels, splits, per_class, seed,
                                 adj, args.device, args.epochs, args.batch_size)
                rows.append({"model": model_name, "per_class": pc, "seed": seed, "test_acc": acc})
                print(f"  {model_name:6s} pc={pc:>3s} seed={seed} acc={acc:.4f}")

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "deep_baselines_results.csv", index=False)
    summary = (
        df.groupby(["model", "per_class"])["test_acc"]
        .agg(["mean", "std"]).reset_index()
        .assign(mean_std=lambda d: d.apply(lambda r: f"{r['mean']:.4f}±{r['std']:.4f}", axis=1))
    )
    summary.to_csv(out_dir / "deep_baselines_summary.csv", index=False)
    (out_dir / "deep_baselines_summary.md").write_text(summary.to_markdown(index=False) + "\n", encoding="utf-8")
    print("\n=== summary (mean±std over seeds) ===")
    print(summary[["model", "per_class", "mean_std"]].to_string(index=False))


if __name__ == "__main__":
    main()

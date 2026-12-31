#!/usr/bin/env python
"""Official PolygonGNN (Yu et al., KDD 2024) on the Yan building-shape benchmark.

Uses the authors' released model verbatim -- the spatial heterogeneous-visibility
-graph network `Smodel` from baselines/PolyGNN/model_new.py, with their 2nd-order
edge-triplet geometry encoding (util.triplets / get_angle), contrastive auxiliary
loss, and global-add-pool + MLP readout. We only supply the data adapter: each
Yan building is turned into the authors' graph representation -- nodes = exterior
vertices, 'inside' edges = the polygon visibility graph (boundary edges + internal
diagonals), 'apart' edges = empty (single-part polygons). For single-part inputs
the authors' random-spanning-tree step is a no-op (it only subsamples cross-part
'apart' edges, never 'inside' edges), so the full visibility graph is used.

Same protocol as scripts/eval_deep_baselines.py: identical Yan stratified split,
per-class budgets {5,10,50,all}, seeds {42..46}, supervised end-to-end. Writes
only to runs/ijgis_next/polygongnn/.

Refs: Yu, Hu, Li, Zhao (2024), "PolygonGNN: Representation Learning for Polygonal
Geometries with Heterogeneous Visibility Graph", KDD'24, pp. 4012-4022.
Code: https://github.com/dyu62/PolyGNN
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from shapely.geometry import LineString, Point

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "baselines" / "PolyGNN"))

from torch_geometric.data import HeteroData
from torch_geometric.loader import DataLoader
from torch_geometric.nn import MLP
from torch_geometric.nn.pool import global_add_pool

import util  # noqa: E402  (authors' util: triplets, get_angle)
from model_new import Smodel  # noqa: E402  (authors' model)

from polygon_ssl.data.shape_cls import YanShapeDataset, stratified_split, subsample_per_class  # noqa: E402


# --------- visibility graph (authors' crossing primitive, verbatim) ---------

def cross_product(p1, p2, p3):
    return (p2[0] - p1[0]) * (p3[1] - p1[1]) - (p3[0] - p1[0]) * (p2[1] - p1[1])


def colinear(p1, p2, p3):
    if (p1[1]-p2[1])*(p2[0]-p3[0]) == (p1[0]-p2[0])*(p2[1]-p3[1]) and min(p1[0], p2[0]) < p3[0] < max(p1[0], p2[0]):
        return True
    if (p1[1]-p2[1])*(p2[0]-p3[0]) == (p1[0]-p2[0])*(p2[1]-p3[1]) and min(p1[1], p2[1]) < p3[1] < max(p1[1], p2[1]):
        return True
    return False


def is_intersected(p1, p2, p3, p4):
    if colinear(p1, p2, p3) or colinear(p1, p2, p4):
        return True
    return (cross_product(p1, p2, p3) * cross_product(p1, p2, p4) < 0
            and cross_product(p3, p4, p1) * cross_product(p3, p4, p2) < 0)


def visibility_edges(poly):
    """Inside edges of a single simple polygon: boundary edges + internal diagonals."""
    pts = np.asarray(poly.exterior.coords, dtype=np.float64)[:-1]
    n = len(pts)
    boundary = [(i, (i + 1) % n) for i in range(n)]
    diag = []
    edges = [(pts[i], pts[(i + 1) % n]) for i in range(n)]
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue  # boundary edge
            p1, p2 = pts[i], pts[j]
            if any(is_intersected(p1, p2, a, b) for a, b in edges):
                continue
            mid = Point((p1 + p2) / 2.0)
            if poly.contains(mid):
                diag.append((i, j))
    und = boundary + diag
    und = und + [(b, a) for a, b in und]  # undirected
    return pts, np.array(und, dtype=np.int64).T  # (2, E)


def build_graph(poly, label):
    pts, ei = visibility_edges(poly)
    pos = pts - pts.mean(0, keepdims=True)
    extent = max(pos.max(0) - pos.min(0)) + 1e-9
    pos = pos / extent
    d = HeteroData()
    d["vertices"].x = torch.zeros((len(pts), 1), dtype=torch.float)
    d["vertices"].pos = torch.tensor(pos, dtype=torch.float)
    d["vertices", "inside", "vertices"].edge_index = torch.tensor(ei, dtype=torch.long)
    d["vertices", "apart", "vertices"].edge_index = torch.zeros((2, 0), dtype=torch.long)
    d.y = torch.tensor(int(label), dtype=torch.long)
    return d


# --------------------------- contrastive aux loss (authors') ---------------------------

def contrastive_loss(emb, labels, margin=1.0):
    pos = labels.view(-1, 1) == labels.view(1, -1)
    neg = ~pos
    npos = pos.sum() - labels.shape[0]
    nneg = neg.sum()
    if npos == 0 or nneg == 0:
        return torch.tensor(0.0, device=emb.device)
    dist = torch.cdist(emb, emb) / np.sqrt(emb.shape[1])
    neg_idx = torch.nonzero(neg)
    sel = neg_idx[torch.randperm(len(neg_idx))[:npos]]
    pos2 = pos.clone()
    pos2.fill_diagonal_(False)
    pd_ = dist[pos2].view(-1, 1)
    nd_ = dist[sel[:, 0], sel[:, 1]].view(-1, 1)
    return (pd_ - nd_ + margin).clamp(min=0).mean()


# --------------------------- forward (authors' single-part path) ---------------------------

def forward(data, model, head, device, loss_coef):
    data = data.to(device)
    ei1 = data["vertices", "inside", "vertices"].edge_index
    ei2 = data["vertices", "apart", "vertices"].edge_index
    combined = torch.cat([ei1, ei2], 1)
    num_edge_inside = ei1.shape[1]
    x = data["vertices"].pos
    batch = data["vertices"].batch
    label = data.y.long().view(-1)
    e2, _, edx_jk, edx_ij = util.triplets(combined, x.shape[0])
    inp = torch.zeros([x.shape[0], model.input_featuresize], device=device)
    out = model(inp, x, [ei1, ei2], e2, edx_jk, edx_ij, batch, num_edge_inside, True)
    out = torch.cat(out, dim=1)
    emb = global_add_pool(out, batch).clamp(max=1e6)
    closs = contrastive_loss(emb, label) * loss_coef
    logits = head(emb)
    loss = F.cross_entropy(logits, label) + closs
    return loss, logits, label


def run_split(graphs, labels, splits, per_class, seed, device, args):
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr = splits["train"]
    if per_class is not None:
        tr = subsample_per_class(tr, labels, per_class, seed=seed)
    te = splits["test"]
    n_classes = int(labels.max()) + 1
    model = Smodel(h_channel=args.h_ch, input_featuresize=args.h_ch, localdepth=args.localdepth,
                   num_interactions=args.num_interactions, finaldepth=args.finaldepth,
                   share="0", batchnorm="True").to(device)
    head = MLP(in_channels=args.h_ch * args.num_interactions, hidden_channels=args.h_ch,
               out_channels=n_classes, num_layers=args.classifier_depth, dropout=0.0).to(device)
    opt = torch.optim.Adam(list(model.parameters()) + list(head.parameters()), lr=args.lr)
    tr_loader = DataLoader([graphs[i] for i in tr], batch_size=args.batch, shuffle=True)
    te_loader = DataLoader([graphs[i] for i in te], batch_size=256, shuffle=False)
    for _ in range(args.epochs):
        model.train(); head.train()
        for data in tr_loader:
            opt.zero_grad()
            loss, _, _ = forward(data, model, head, device, args.loss_coef)
            loss.backward(); opt.step()
    model.eval(); head.eval()
    correct = total = 0
    with torch.no_grad():
        for data in te_loader:
            _, logits, label = forward(data, model, head, device, args.loss_coef)
            correct += (logits.argmax(1) == label).sum().item(); total += label.numel()
    return correct / total


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/downstream/building_shapes/data/test_5010.shp")
    ap.add_argument("--out-dir", default="runs/ijgis_next/polygongnn")
    ap.add_argument("--seeds", nargs="*", type=int, default=[42, 43, 44, 45, 46])
    ap.add_argument("--per-class", nargs="*", default=["5", "10", "50", "all"])
    ap.add_argument("--h-ch", type=int, default=128)
    ap.add_argument("--localdepth", type=int, default=1)
    ap.add_argument("--num-interactions", type=int, default=3)
    ap.add_argument("--finaldepth", type=int, default=3)
    ap.add_argument("--classifier-depth", type=int, default=3)
    ap.add_argument("--loss-coef", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=3e-4)  # authors' order of magnitude (1e-4); stable here
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    device = args.device if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    ds = YanShapeDataset(args.data)
    labels = ds.labels.numpy().astype(np.int64)
    print(f"building visibility graphs for {len(labels)} polygons ...")
    graphs = [build_graph(g, y) for g, y in zip(ds.geoms, labels)]
    avg_e = np.mean([g["vertices", "inside", "vertices"].edge_index.shape[1] for g in graphs])
    print(f"done. mean inside-edges/graph = {avg_e:.1f}")

    rows = []
    for seed in args.seeds:
        splits = stratified_split(labels, seed=seed)
        for pc in args.per_class:
            acc = run_split(graphs, labels, splits, None if pc == "all" else int(pc), seed, device, args)
            rows.append({"model": "polygongnn", "per_class": pc, "seed": seed, "test_acc": acc})
            print(f"  pc={pc:>3} seed={seed} acc={acc:.4f}")

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "polygongnn_results.csv", index=False)
    summ = (df.groupby("per_class")["test_acc"].agg(["mean", "std"]).reset_index()
            .assign(mean_std=lambda d: d.apply(lambda r: f"{r['mean']:.4f}±{r['std']:.4f}", axis=1)))
    summ.to_csv(out_dir / "polygongnn_summary.csv", index=False)
    (out_dir / "polygongnn_summary.md").write_text(summ.to_markdown(index=False) + "\n", encoding="utf-8")
    print("\n=== PolygonGNN (official Smodel) on Yan, mean±std over seeds ===")
    print(summ[["per_class", "mean_std"]].to_string(index=False))


if __name__ == "__main__":
    main()

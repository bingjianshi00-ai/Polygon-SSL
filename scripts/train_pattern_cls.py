#!/usr/bin/env python
"""Task 3 — building-group pattern classification (smoke-test scale).

Node features are frozen shape embeddings z (or handcrafted global descriptors
with --baseline, the standard practice this task is meant to beat). The public
gcnn repo ships only 20 demo groups, so this script is a pipeline smoke test
until the full pattern dataset is obtained.

Usage:
  python scripts/train_pattern_cls.py --ckpt runs/pretrain/last.ckpt \
      --data data/downstream/building_patterns/lib/data/test20r.shp
  python scripts/train_pattern_cls.py --baseline \
      --data data/downstream/building_patterns/lib/data/test20r.shp
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from polygon_ssl.lightning_modules.classify import load_pretrained_encoder
from polygon_ssl.tasks.pattern_gnn import BuildingGroupDataset, GroupPatternGNN, collate_groups


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="gcnn-style shapefile (inFID, type)")
    ap.add_argument("--ckpt", default=None, help="pretraining checkpoint (node features = z)")
    ap.add_argument("--baseline", action="store_true", help="handcrafted global descriptors as node features")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.baseline == bool(args.ckpt):
        ap.error("exactly one of --ckpt / --baseline is required")

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    dataset = BuildingGroupDataset(args.data)
    print(f"{len(dataset)} groups, {dataset.n_classes} classes")
    if len(dataset) < 100:
        print("WARNING: demo-scale dataset — results are a smoke test, not reportable numbers")

    encoder = None
    in_dim = 6  # handcrafted global descriptors
    if args.ckpt:
        encoder, _ = load_pretrained_encoder(args.ckpt)
        encoder.eval().to(device)
        in_dim = encoder.d_model

    # Stratified 70/30 split on group labels.
    labels = np.array([g["label"] for g in dataset.groups])
    rng = np.random.default_rng(args.seed)
    train_idx, test_idx = [], []
    for cls in np.unique(labels):
        idx = np.where(labels == cls)[0]
        rng.shuffle(idx)
        cut = max(1, int(0.7 * len(idx)))
        train_idx.extend(idx[:cut])
        test_idx.extend(idx[cut:])
    loader_kw = dict(batch_size=8, collate_fn=collate_groups)
    train_loader = DataLoader(Subset(dataset, train_idx), shuffle=True, **loader_kw)
    test_loader = DataLoader(Subset(dataset, test_idx), shuffle=False, **loader_kw)

    def node_features(batch: dict) -> torch.Tensor:
        if encoder is None:
            return batch["global"].to(device)
        with torch.no_grad():
            return encoder.embed(batch["tokens"].to(device), batch["global"].to(device))

    model = GroupPatternGNN(in_dim=in_dim, n_classes=dataset.n_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    def evaluate(loader) -> float:
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for batch in loader:
                logits = model(
                    node_features(batch),
                    batch["edge_index"].to(device),
                    batch["edge_attr"].to(device),
                    batch["batch"].to(device),
                )
                correct += (logits.argmax(1).cpu() == batch["label"]).sum().item()
                total += len(batch["label"])
        return correct / max(total, 1)

    for epoch in range(args.epochs):
        model.train()
        for batch in train_loader:
            logits = model(
                node_features(batch),
                batch["edge_index"].to(device),
                batch["edge_attr"].to(device),
                batch["batch"].to(device),
            )
            loss = F.cross_entropy(logits, batch["label"].to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if (epoch + 1) % 50 == 0:
            print(f"epoch {epoch + 1}: train acc {evaluate(train_loader):.3f}, "
                  f"test acc {evaluate(test_loader):.3f}")

    print(f"final test acc: {evaluate(test_loader):.4f}")


if __name__ == "__main__":
    main()

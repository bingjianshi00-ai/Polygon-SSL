#!/usr/bin/env python
"""Downstream evaluation of the data-scaling pretraining sweep.

For each scaling checkpoint (0.2M/0.5M/1.0M/2.0M pretraining corpus), report
metrics that probe representation quality without further pretraining:
  * best pretraining val loss (from the checkpoint filename);
  * Yan shape-cls linear probe (frozen encoder), 5 seeds, budgets {10, all};
  * shape retrieval under the 4 OOD transforms (R@1) + class-retrieval mAP.

Produces a tidy CSV/MD and the scaling-curve figure. Reads only the scaling run
dirs; writes only to runs/ijgis_next/scaling/ and runs/figures/.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from polygon_ssl.data.shape_cls import YanShapeDataset, stratified_split, subsample_per_class
from polygon_ssl.lightning_modules.classify import load_pretrained_encoder
from polygon_ssl.tokenizer.tokenizer import PolygonTokenizer, TokenizerConfig
from scripts.eval_classic_shape_baselines import class_map, l2_normalize, transform_polygon

SIZES = {"0p2M": 0.2, "0p5M": 0.5, "1p0M": 1.0, "2p0M": 2.0}
SEEDS = [42, 43, 44, 45, 46]
DATA = "data/downstream/building_shapes/data/test_5010.shp"
TRANSFORMS = ["rotate", "scale", "reparam", "roll"]


def best_ckpt(run_dir: Path):
    cands = []
    for p in run_dir.glob("step*-val*.ckpt"):
        m = re.search(r"val([0-9.]+)\.ckpt$", p.name)
        if m:
            cands.append((float(m.group(1)), p))
    if not cands:
        return None, None
    val, path = min(cands, key=lambda x: x[0])
    return path, val


@torch.no_grad()
def embed(encoder, tok, geoms, device, bs=1024):
    out = []
    for i in range(0, len(geoms), bs):
        feats = [tok(g) for g in geoms[i:i + bs]]
        tokens = torch.from_numpy(np.stack([f[0] for f in feats])).to(device)
        gfeat = torch.from_numpy(np.stack([f[1] for f in feats])).to(device)
        out.append(encoder.embed(tokens, gfeat).cpu())
    return torch.cat(out).numpy().astype(np.float32)


def probe(X, labels, budget):
    accs = []
    for seed in SEEDS:
        sp = stratified_split(labels, seed=seed)
        tr = sp["train"] if budget == "all" else subsample_per_class(sp["train"], labels, int(budget), seed=seed)
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=10.0, random_state=seed))
        clf.fit(X[tr], labels[tr])
        accs.append(float((clf.predict(X[sp["test"]]) == labels[sp["test"]]).mean()))
    return float(np.mean(accs)), float(np.std(accs))


def retrieval(encoder, tok, geoms, labels, device, seed=42, max_n=3000):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(geoms))
    if len(idx) > max_n:
        idx = np.sort(rng.choice(idx, max_n, replace=False))
    g = [geoms[i] for i in idx]
    lab = labels[idx]
    z0 = l2_normalize(embed(encoder, tok, g, device))
    res = {"map_orig": class_map(z0 @ z0.T, lab)}
    for kind in TRANSFORMS:
        zt = l2_normalize(embed(encoder, tok, [transform_polygon(x, kind, rng) for x in g], device))
        sim = zt @ z0.T
        rank = (sim > np.diag(sim)[:, None]).sum(axis=1)
        res[f"r1_{kind}"] = float((rank == 0).mean())
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scaling-dir", default="runs/ijgis_next/scaling")
    ap.add_argument("--out-dir", default="runs/ijgis_next/scaling")
    ap.add_argument("--fig", default="runs/figures/scaling.png")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    device = args.device if torch.cuda.is_available() else "cpu"

    ds = YanShapeDataset(DATA)
    geoms = list(ds.geoms)
    labels = ds.labels.numpy().astype(np.int64)

    rows = []
    for name, n_million in SIZES.items():
        run_dir = Path(args.scaling_dir) / f"pretrain_{name}"
        ckpt, val = best_ckpt(run_dir)
        if ckpt is None:
            print(f"[skip] no ckpt in {run_dir}")
            continue
        encoder, hp = load_pretrained_encoder(str(ckpt))
        encoder.eval().to(device)
        tok = PolygonTokenizer(TokenizerConfig(
            n_points=hp.get("n_points", 64), use_radius=hp.get("d_in", 4) == 4, global_mode="full"))
        X = embed(encoder, tok, geoms, device)
        p10_m, p10_s = probe(X, labels, "10")
        pall_m, pall_s = probe(X, labels, "all")
        ret = retrieval(encoder, tok, geoms, labels, device)
        row = {"corpus_M": n_million, "name": name, "val_loss": val,
               "probe10_mean": round(p10_m, 4), "probe10_std": round(p10_s, 4),
               "probeall_mean": round(pall_m, 4), "probeall_std": round(pall_s, 4),
               "map_orig": round(ret["map_orig"], 4),
               **{k: round(v, 4) for k, v in ret.items() if k.startswith("r1_")}}
        rows.append(row)
        print(f"{name}: val={val:.4f} probe10={p10_m:.4f} probeAll={pall_m:.4f} "
              f"mAP={ret['map_orig']:.4f} r1_scale={ret['r1_scale']:.4f}")

    df = pd.DataFrame(rows).sort_values("corpus_M")
    out_dir = Path(args.out_dir)
    df.to_csv(out_dir / "scaling_summary.csv", index=False)
    (out_dir / "scaling_summary.md").write_text(df.to_markdown(index=False) + "\n", encoding="utf-8")
    print("\n" + df.to_string(index=False))

    # figure: corpus size (log x) vs downstream
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    x = df["corpus_M"].to_numpy()
    ax[0].errorbar(x, df["probe10_mean"], yerr=df["probe10_std"], marker="o", capsize=3, label="probe 10-shot")
    ax[0].errorbar(x, df["probeall_mean"], yerr=df["probeall_std"], marker="s", capsize=3, label="probe all-label")
    ax[0].set_xscale("log"); ax[0].set_xlabel("pretraining corpus size (million buildings)")
    ax[0].set_ylabel("Yan shape-cls test accuracy")
    ax[0].set_xticks(x); ax[0].set_xticklabels([f"{v:g}M" for v in x]); ax[0].grid(alpha=0.3); ax[0].legend()
    ax[1].plot(x, df["map_orig"], marker="o", label="class-retrieval mAP")
    ax[1].plot(x, df["r1_reparam"], marker="v", label="reparam R@1")
    ax[1].plot(x, df["r1_scale"], marker="^", label="scale R@1")
    ax[1].set_xscale("log"); ax[1].set_xlabel("pretraining corpus size (million buildings)")
    ax[1].set_ylabel("retrieval metric")
    ax[1].set_xticks(x); ax[1].set_xticklabels([f"{v:g}M" for v in x]); ax[1].grid(alpha=0.3); ax[1].legend()
    fig.suptitle("Pretraining-data scaling (frozen-encoder downstream)")
    fig.tight_layout()
    Path(args.fig).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.fig, dpi=150, bbox_inches="tight")
    fig.savefig(str(args.fig).replace(".png", ".pdf"), bbox_inches="tight")
    print(f"\nwrote {args.fig}")


if __name__ == "__main__":
    main()

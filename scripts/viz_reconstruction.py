#!/usr/bin/env python
"""Visualize masked-boundary reconstruction and report reconstruction error.

The pretext task masks 40% of the boundary tokens and predicts their
(arclength l, turning angle theta) from the unmasked context. Here we (1) render
a panel of real OSM buildings with their model reconstruction overlaid on the
ground truth (masked vertices highlighted), and (2) quantify reconstruction
error on a held-out sample against two trivial baselines, so the masked-boundary
objective is shown to be both non-trivial and well solved.

Shape is recovered from the intrinsic (l, theta) sequence by integrating the
turning function: heading_i = cumsum(theta), p_{i+1} = p_i + l_i *
(cos heading_i, sin heading_i). The same integrator is applied to the ground
truth tokens and to the token sequence whose masked entries are replaced by
predictions, so any visible gap is purely the model's reconstruction error.

Writes only to runs/ijgis_next/reconstruction/ and runs/figures/.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from polygon_ssl.lightning_modules.pretrain import PolygonPretrainModule
from polygon_ssl.tokenizer.tokenizer import PolygonTokenizer, TokenizerConfig
from scripts._sensitivity_utils import tokenizer_config

CKPT = "runs/pretrain_5gpu/step0078000-val1.9561.ckpt"


def integrate(l: np.ndarray, sin: np.ndarray, cos: np.ndarray) -> np.ndarray:
    """Turning-function -> closed 2D contour (N+1 points)."""
    theta = np.arctan2(sin, cos)
    heading = np.cumsum(theta)
    step = l[:, None] * np.stack([np.cos(heading), np.sin(heading)], axis=1)
    pts = np.concatenate([[[0.0, 0.0]], np.cumsum(step, axis=0)], axis=0)
    return pts


def rigid_align(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Rotate+translate `src` onto `dst` (Procrustes, no scaling).

    Global orientation/position are not predicted by the similarity-invariant
    encoder, so we remove that gauge freedom before plotting; the residual is the
    genuine shape error.
    """
    sc, dc = src.mean(0), dst.mean(0)
    h = (src - sc).T @ (dst - dc)
    u, _, vt = np.linalg.svd(h)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    return (src - sc) @ r + dc


@torch.no_grad()
def reconstruct(module, tokens, gfeat, mask):
    """Return predicted (l, sin, cos) at every position (masked = model, else GT)."""
    enc = module.encoder
    t = torch.from_numpy(tokens[None]).float()
    g = torch.from_numpy(gfeat[None]).float()
    m = torch.from_numpy(mask[None])
    h = enc(t, g, mask=m)
    boundary = h[:, enc.N_SPECIAL:, :]
    pred = module.recon_head(boundary)[0].numpy()          # (N, 3)
    out = tokens[:, :3].copy()
    out[mask] = pred[mask]
    norm = np.hypot(out[:, 1], out[:, 2])                   # renormalize (sin,cos)
    out[:, 1] /= np.maximum(norm, 1e-9)
    out[:, 2] /= np.maximum(norm, 1e-9)
    return out


def panel(module, tok, geoms, mask_ratio, seed, out_png):
    rng = np.random.default_rng(seed)
    n = len(geoms)
    ncol = min(n, 4)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.0 * ncol, 3.0 * nrow))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for i, geom in enumerate(geoms):
        tokens, gfeat = tok(geom)
        N = tokens.shape[0]
        k = max(1, round(mask_ratio * N))
        mask = np.zeros(N, dtype=bool)
        mask[rng.choice(N, k, replace=False)] = True
        recon = reconstruct(module, tokens, gfeat, mask)

        gt = integrate(tokens[:, 0], tokens[:, 1], tokens[:, 2])
        pr = rigid_align(integrate(recon[:, 0], recon[:, 1], recon[:, 2]), gt)
        ax = axes[i]
        ax.plot(*np.append(gt, gt[:1], axis=0).T, "-", color="#444", lw=2.0, label="ground truth")
        ax.plot(*np.append(pr, pr[:1], axis=0).T, "--", color="#d1495b", lw=1.8, label="reconstruction")
        ax.scatter(gt[:-1][mask, 0], gt[:-1][mask, 1], s=22, color="#edae49",
                   zorder=5, label="masked vertices")
        ax.set_aspect("equal")
        ax.set_title(f"{int(mask.sum())}/{N} masked", fontsize=9)
        if i == 0:
            ax.legend(fontsize=7, loc="upper right", framealpha=0.9)
    fig.suptitle(f"Masked-boundary reconstruction ({100*mask_ratio:g}% of tokens hidden)", fontsize=12)
    fig.tight_layout()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    fig.savefig(str(out_png).replace(".png", ".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_png}")


@torch.no_grad()
def metrics(module, tok, geoms, mask_ratio, seed):
    """Masked-position error vs two trivial baselines, averaged over geoms."""
    rng = np.random.default_rng(seed)
    enc = module.encoder
    l_err, a_err = [], []
    base_l_err, base_a_err = [], []
    for geom in geoms:
        tokens, gfeat = tok(geom)
        N = tokens.shape[0]
        k = max(1, round(mask_ratio * N))
        mask = np.zeros(N, dtype=bool)
        mask[rng.choice(N, k, replace=False)] = True
        t = torch.from_numpy(tokens[None]).float()
        g = torch.from_numpy(gfeat[None]).float()
        m = torch.from_numpy(mask[None])
        pred = module.recon_head(enc(t, g, mask=m)[:, enc.N_SPECIAL:, :])[0].numpy()

        tl, ts, tc = tokens[mask, 0], tokens[mask, 1], tokens[mask, 2]
        pl = pred[mask, 0]
        pa = np.arctan2(pred[mask, 1], pred[mask, 2])
        ta = np.arctan2(ts, tc)
        ang = np.abs((pa - ta + np.pi) % (2 * np.pi) - np.pi)
        l_err.append(np.sqrt(np.mean((pl - tl) ** 2)))
        a_err.append(np.degrees(np.mean(ang)))
        # baselines: l = mean of visible l ; theta = 0 (straight)
        vis_l = tokens[~mask, 0].mean()
        base_l_err.append(np.sqrt(np.mean((vis_l - tl) ** 2)))
        base_a_err.append(np.degrees(np.mean(np.abs(ta))))
    return {
        "n": len(geoms),
        "model_l_rmse": float(np.mean(l_err)),
        "baseline_l_rmse": float(np.mean(base_l_err)),
        "model_angle_mae_deg": float(np.mean(a_err)),
        "baseline_angle_mae_deg": float(np.mean(base_a_err)),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--corpus", default="data/pretrain/corpus.parquet")
    ap.add_argument("--out-dir", default="runs/ijgis_next/reconstruction")
    ap.add_argument("--fig", default="runs/figures/reconstruction.png")
    ap.add_argument("--mask-ratio", type=float, default=0.4)
    ap.add_argument("--n-panel", type=int, default=8)
    ap.add_argument("--n-metrics", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--config", default=None)
    ap.add_argument("--global-mode", default=None, choices=["full", "no_area", "none"])
    ap.add_argument("--holdout-ids", default=None, help=".npy original corpus row IDs; core sweep requires this")
    args = ap.parse_args()
    if not 0 < args.mask_ratio < 1:
        ap.error("reconstruction evaluation requires 0 < mask-ratio < 1")

    module = PolygonPretrainModule.load_from_checkpoint(args.ckpt, map_location="cpu")
    module.eval()
    hp = module.hparams
    tok = PolygonTokenizer(tokenizer_config(hp, args.config, args.global_mode))

    rng = np.random.default_rng(args.seed)
    df = pd.read_parquet(args.corpus, columns=["geometry", "nverts"])
    if hp.get("config_id") and not args.holdout_ids:
        ap.error("sensitivity checkpoints require --holdout-ids; use eval_sensitivity.py for audited metrics")
    if args.holdout_ids:
        df = df.iloc[np.load(args.holdout_ids).astype(np.int64)]
    else:
        print("[warning] full-corpus sampling is a legacy visualization, not a held-out estimate")
    # panel: pick recognizable buildings (8-24 raw vertices) for clarity
    cand = df[(df["nverts"] >= 6) & (df["nverts"] <= 16)]
    pidx = rng.choice(cand.index.to_numpy(), min(args.n_panel, len(cand)), replace=False)
    panel_geoms = [shapely.from_wkb(b) for b in df.loc[pidx, "geometry"]]
    if panel_geoms:
        panel(module, tok, panel_geoms, args.mask_ratio, args.seed, args.fig)

    midx = rng.choice(df.index.to_numpy(), min(args.n_metrics, len(df)), replace=False)
    metric_geoms = [shapely.from_wkb(b) for b in df.loc[midx, "geometry"]]
    m = metrics(module, tok, metric_geoms, args.mask_ratio, args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([m]).to_csv(out_dir / "reconstruction_metrics.csv", index=False)
    print("\n=== masked-position reconstruction error (n={}) ===".format(m["n"]))
    print(f"  arclength l   RMSE : model {m['model_l_rmse']:.4f}  vs baseline {m['baseline_l_rmse']:.4f}")
    print(f"  turning angle MAE  : model {m['model_angle_mae_deg']:.2f} deg  vs baseline {m['baseline_angle_mae_deg']:.2f} deg")
    (out_dir / "reconstruction_metrics.md").write_text(
        pd.DataFrame([m]).to_markdown(index=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Rebuild Figure 2 on the frozen OSM holdout with Table 6 joint, boundary-only weights."""
from __future__ import annotations

import argparse
from datetime import datetime
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shapely
import torch
import yaml

from polygon_ssl.tokenizer import boundary_tokens
from scripts._ablation_utils import ROOT, SEEDS
from scripts._local_geometry import N, angle_deg, angular_error, sampled_ring
from scripts._sensitivity_utils import file_sha256, mask_count, write_json
from scripts.eval_local_geometry import verified_inputs, load_model


def legacy_membership(nverts):
    """Replay the default visualization draws and the original torch random_split."""
    config = yaml.safe_load(Path("configs/pretrain_5gpu.yaml").read_text())["data"]
    n = len(nverts)
    val_count = max(1, int(config["val_fraction"] * n))
    val = torch.randperm(n, generator=torch.Generator().manual_seed(config["seed"]))[-val_count:].numpy()
    rng = np.random.default_rng(7)
    panel = rng.choice(np.flatnonzero((nverts >= 6) & (nverts <= 16)), 8, replace=False)
    metrics = rng.choice(n, 3000, replace=False)
    return pd.DataFrame(dict(corpus_id=np.r_[panel, metrics],
                             subset=["panel"] * len(panel) + ["metrics"] * len(metrics),
                             legacy_validation=np.isin(np.r_[panel, metrics], val)))


def fixed_masks(ids, seed=7, repeats=5):
    """Match eval_sensitivity.evaluate_reconstruction exactly, independently of row order."""
    masks = np.zeros((len(ids), repeats, N), dtype=bool)
    for i, idx in enumerate(ids):
        for j in range(repeats):
            rng = np.random.default_rng([seed, int(idx), j, N])
            masks[i, j, rng.choice(N, mask_count(N, .4), replace=False)] = True
    return masks


def select_ids(root, protocol):
    path = root / "reconstruction_ids.npy"
    if file_sha256(path) != protocol["files"][path.name]:
        raise ValueError("Frozen reconstruction list changed")
    ids = np.load(path)
    with np.load(root / "pretrain_split.npz") as split:
        val, n = split["val"], int(split["n_rows"])
    if (n != protocol["corpus"]["n_rows"] or len(np.unique(val)) != len(val)
            or val.min() < 0 or val.max() >= n or ids.shape != (3000,)
            or not np.issubdtype(ids.dtype, np.integer) or len(np.unique(ids)) != len(ids)
            or not np.isin(ids, val).all()):
        raise ValueError("Expected 3000 distinct original OSM holdout rows")
    return ids


def prepare(root, protocol, smoke, out):
    ids = select_ids(root, protocol)
    if smoke:
        ids = ids[:64]
    table = pq.read_table(protocol["corpus"]["path"], columns=["geometry", "nverts", "source_file", "source_fid"])
    old = legacy_membership(table["nverts"].to_numpy())
    old.to_csv(out / "legacy_sampling.csv", index=False)
    print("Old validation counts:", old.groupby("subset").legacy_validation.sum().to_dict())
    selected = table.take(ids).to_pandas()
    geoms = shapely.from_wkb(selected.pop("geometry").to_numpy())
    if not np.all(shapely.is_valid(geoms)) or any(g.geom_type != "Polygon" for g in geoms):
        raise ValueError("Unsupported geometry in the fixed panel pool")
    tokens, radius_diff = [], []
    for g in geoms:
        points, x = sampled_ring(g.exterior.coords)
        tokens.append(x)
        radius_diff.append(np.abs(x[:, 3] - boundary_tokens(points)[:, 3]).max())
    tokens = np.stack(tokens)
    masks = fixed_masks(ids, protocol["eval_seed"], 1 if smoke else 5)
    # Choose examples without looking at any predictions. Use the first scored mask.
    eligible = np.flatnonzero(selected.nverts.between(6, 16))
    panel = np.random.default_rng(7).choice(eligible, min(len(eligible), 8), replace=False)
    if len(panel) < 8:
        raise ValueError("Fewer than eight eligible panel rows")
    selected["corpus_id"] = ids
    selected["max_radius_change"] = radius_diff
    selected["interiors"] = shapely.get_num_interior_rings(geoms)
    selected["panel_order"] = 0
    selected.loc[panel, "panel_order"] = np.arange(1, 9)
    selected.to_csv(out / "objects.csv", index=False)
    np.savez_compressed(out / "inputs.npz", corpus_ids=ids, tokens=tokens, masks=masks, panel_rows=panel)
    return ids, tokens, masks, panel


@torch.inference_mode()
def predict(model, tokens, masks, device, batch):
    if model.hparams.lambda_rec <= 0 or model.hparams.mask_ratio != .4:
        raise ValueError("Missing trained reconstruction head or wrong mask ratio")
    flat = masks.reshape(-1, N)
    pred = []
    for i in range(0, len(flat), batch):
        m = torch.from_numpy(flat[i:i + batch]).to(device)
        x = torch.from_numpy(tokens[np.arange(i, i + len(m)) // masks.shape[1]]).to(device)
        h = model.encoder(x, x.new_zeros((len(m), 6)), mask=m)
        pred.append(model.recon_head(h[:, model.encoder.N_SPECIAL:]).cpu().numpy())
    return np.concatenate(pred).reshape(*masks.shape, 3)


def score(ids, tokens, masks, pred):
    truth = tokens[:, None, :, :3].astype(np.float64)
    merged = np.where(masks[..., None], pred, truth)
    if not np.isfinite(merged).all():
        raise ValueError("Non-finite prediction")
    deg = angle_deg(truth)
    diff = angular_error(angle_deg(merged), deg)
    corners = np.abs(deg) >= 30
    length = truth[..., 0]
    baseline = np.where(~masks, length, 0.).sum(-1, keepdims=True) / (~masks).sum(-1, keepdims=True)

    def avg(value, subset=masks):
        n = subset.sum(-1)
        return np.divide(np.where(subset, value, 0.).sum(-1), n,
                         out=np.full(n.shape, np.nan), where=n > 0)

    heading = np.cumsum(np.deg2rad(angle_deg(merged)), axis=-1)
    gap = np.abs((merged[..., 0] * np.exp(1j * heading)).sum(-1))
    metrics = dict(angle_mae_deg=avg(diff), baseline_angle_mae_deg=avg(np.abs(deg)),
                   corner_mae_deg=avg(diff, masks & corners),
                   baseline_corner_mae_deg=avg(np.abs(deg), masks & corners),
                   noncorner_mae_deg=avg(diff, masks & ~corners),
                   masked_corners=(masks & corners).sum(-1),
                   l_rmse=np.sqrt(avg((merged[..., 0] - length)**2)),
                   baseline_l_rmse=np.sqrt(avg((baseline - length)**2)),
                   closure_gap=gap, negative_fraction=avg(merged[..., 0] < 0))
    return pd.DataFrame(dict(corpus_id=np.repeat(ids, masks.shape[1]),
                             repeat=np.tile(np.arange(masks.shape[1]), len(ids)),
                             **{k: v.ravel() for k, v in metrics.items()}))


def draw_panel(ids, tokens, masks, panel, pred, out):
    from scripts.viz_reconstruction import integrate, rigid_align
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(2, 4, figsize=(12, 5.9))
    fig.subplots_adjust(left=.018, right=.982, top=.88, bottom=.035, wspace=.12, hspace=.20)
    lines = [Line2D([], [], color="#172836", lw=2, label="Sampled boundary"),
             Line2D([], [], color="#bc344b", lw=1.65, ls="--", label="Reconstruction"),
             Line2D([], [], color="#e39a28", marker="o", lw=0, label="Masked position")]
    fig.legend(handles=lines, ncol=3, loc="upper center", frameon=False, fontsize=12)
    for i, (ax, row) in enumerate(zip(axes.flat, panel)):
        mask = masks[row, 0]
        t = tokens[row, :, :3].astype(float)
        completed = np.where(mask[:, None], pred[row, 0], t)
        ref = integrate(*t.T)
        recon = rigid_align(integrate(*completed.T), ref)
        ax.plot(*ref.T, color="#172836", lw=2)
        # Never connect the predicted endpoint back to the origin artificially.
        ax.plot(*recon.T, color="#bc344b", lw=1.6, ls="--")
        ax.scatter(*ref[:-1][mask].T, color="#e39a28", edgecolors="white", linewidths=.35, s=22, zorder=3)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.margins(.085)
        ax.set_title(f"({chr(97+i)})", fontsize=11, pad=1)
    fig.savefig(out / "reconstruction.pdf", bbox_inches="tight")
    fig.savefig(out / "reconstruction.png", bbox_inches="tight", dpi=240)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    os.chdir(ROOT)
    if min(args.batch_size, args.threads) < 1:
        parser.error("Expected a positive batch size and thread count")
    torch.set_num_threads(args.threads)
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    seeds = SEEDS[:1] if args.smoke else SEEDS
    mode = "smoke" if args.smoke else "run"
    out = args.out or Path("runs/figure2_v1") / f"{mode}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("MPLCONFIGDIR", str(out.resolve() / ".matplotlib"))
    print("Figure 2:", out, args.device)
    root, protocol, _, models = verified_inputs(["figure2"], seeds)
    ids, tokens, masks, panel = prepare(root, protocol, args.smoke, out)
    write_json(out / "run.json", dict(device=args.device, mode=mode, n=len(ids), seeds=seeds,
               checkpoints=models, protocol=protocol, panel_seed=42, panel_repeat=0,
               mask_repeats=masks.shape[1], masked=int(masks[0, 0].sum()), global_mode="none",
               torch_version=torch.__version__, numpy_version=np.__version__,
               sources={p: file_sha256(p) for p in ["scripts/eval_figure2.py", "scripts/viz_reconstruction.py",
                   "scripts/eval_local_geometry.py", "scripts/_local_geometry.py", "polygon_ssl/tokenizer/features.py",
                   "polygon_ssl/tokenizer/resample.py", "polygon_ssl/models/encoder.py"]}))
    means = []
    for row in models:
        seed = row["pretrain_seed"]
        print(f"Joint seed={seed} | {len(ids)} objects x {masks.shape[1]} masks", flush=True)
        model = load_model(row, args.device)
        pred = predict(model, tokens, masks, args.device, args.batch_size)
        del model
        scores = score(ids, tokens, masks, pred)
        scores.to_csv(out / f"per_mask_{seed}.csv.gz", index=False)
        objects = scores.drop(columns="repeat").groupby("corpus_id").mean()
        objects.to_csv(out / f"per_object_{seed}.csv.gz")
        means.append(dict(pretrain_seed=seed, n=len(ids), with_corner=int(objects.corner_mae_deg.count()),
                          **objects.mean().to_dict()))
        np.savez_compressed(out / f"prediction_{seed}.npz", masked_predictions=pred[masks])
        if seed == 42:
            draw_panel(ids, tokens, masks, panel, pred, out)
            scores[scores.repeat == 0].set_index("corpus_id").loc[ids[panel]].to_csv(out / "panel.csv")
    frame = pd.DataFrame(means).set_index("pretrain_seed")
    frame.to_csv(out / "per_seed.csv")
    summary = frame.drop(columns=["n", "with_corner"]).agg(["mean", "std"]).T
    summary.to_csv(out / "summary.csv")
    print(summary.to_string())
    write_json(out / "SUCCESS.json", dict(mode=mode, n=len(ids), seeds=seeds, repeats=masks.shape[1]))


if __name__ == "__main__":
    main()

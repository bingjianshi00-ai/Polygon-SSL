#!/usr/bin/env python
"""Yan-10 contiguous boundary occlusion: frozen retrieval and corner recovery."""
from __future__ import annotations

import argparse
from datetime import datetime
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from shapely.geometry import LineString, Point, Polygon
import torch
import torch.nn.functional as F

from polygon_ssl.tokenizer import PolygonTokenizer, TokenizerConfig
from polygon_ssl.tokenizer.resample import prepare_ring
from scripts._ablation_utils import ROOT, SEEDS, VARIANTS
from scripts._local_geometry import N, TOKENIZER, angle_deg, angular_error, paired_interval, sampled_ring
from scripts._sensitivity_utils import file_sha256, object_hash, write_json
from scripts.eval_local_geometry import load_model, verified_inputs, yan_pool


LENGTHS = (16, 22)
SAMPLERS = {
    "corner_preserving": TOKENIZER,
    "equal_arclength": PolygonTokenizer(TokenizerConfig(global_mode="none", resample_mode="equal_arclength")),
}


def block_mask(starts, length):
    """A single contiguous block on the ring, including blocks that wrap around."""
    starts = np.asarray(starts)
    if (starts.ndim != 1 or not np.issubdtype(starts.dtype, np.integer)
            or not isinstance(length, (int, np.integer))
            or np.any((starts < 0) | (starts >= N)) or not 0 < length < N - 1):
        raise ValueError("Invalid occlusion starts or length")
    return (np.arange(N) - starts[:, None]) % N < length


def close_chord(ring, points, start, length):
    """Replace the hidden arc on the original CCW exterior, retaining visible detail.

    The two visible endpoints can be interpolations. Locate them on the original
    ring so that all models, including Fourier, see exactly the same damaged polygon.
    """
    line = LineString(np.vstack([ring, ring[0]]))
    left, right = points[[(start - 1) % N, (start + length) % N]]
    a, b = line.project(Point(left)), line.project(Point(right))
    perimeter = line.length
    tol = 1e-9 * perimeter
    visible = (a - b) % perimeter
    if min(visible, perimeter - visible) <= tol:
        return None
    offsets = np.r_[0., np.cumsum(np.linalg.norm(np.diff(ring, axis=0), axis=1))]
    distance = (offsets - b) % perimeter
    keep = (distance > tol) & (distance < visible - tol)
    if not keep.any():
        return None
    # Keep the original traversal origin when it is still visible.
    coords = np.vstack([ring[keep], left, right])
    coords = coords[np.argsort(np.r_[offsets[keep], a, b])]
    poly = Polygon(coords)
    if not poly.is_valid or poly.area <= 1e-12 or not poly.exterior.is_ccw:
        return None
    return coords


def descriptor_inputs(rings):
    from scripts.eval_classic_shape_baselines import fourier_descriptor

    features = {}
    for kind, tokenizer in SAMPLERS.items():
        features[kind] = np.stack([sampled_ring(r, tokenizer)[1] for r in rings])
    features["fourier"] = np.stack([fourier_descriptor(Polygon(r), n_points=128, keep=16)
                                    for r in rings])
    return features


def prepare_queries(plan, seed, smoke, out):
    from scripts.eval_classic_shape_baselines import scaled_embeddings

    ds, ids = yan_pool(plan)
    labels = ds.labels.numpy()[ids]
    starts = np.random.default_rng(seed).integers(N, size=len(ids))
    if smoke:
        # A prefix of the sorted Yan IDs could contain only one class.
        take = np.sort(np.concatenate([np.flatnonzero(labels == c)[:10] for c in np.unique(labels)]))
        ids, labels, starts = ids[take], labels[take], starts[take]
    if np.unique(labels, return_counts=True)[1].min() < 2:
        raise ValueError("Every query needs another example of its class")
    rings = [prepare_ring(ds.geoms[i].exterior.coords) for i in ids]
    points = [TOKENIZER.sample_boundary(ring) for ring in rings]
    masks, chords = {}, {}
    audit = pd.DataFrame(dict(yan_id=ids, label=labels, start=starts))
    common = np.ones(len(ids), dtype=bool)
    for m in LENGTHS:
        masks[m] = block_mask(starts, m)
        chords[m] = [close_chord(r, p, s, m) for r, p, s in zip(rings, points, starts)]
        valid = np.array([r is not None for r in chords[m]])
        audit[f"valid_chord_{m}"] = valid
        common &= valid
    audit["chord_query"] = common
    audit.to_csv(out / "query_plan.csv", index=False)
    coverage = audit.groupby("label").agg(
        gallery=("yan_id", "size"), valid_16=("valid_chord_16", "sum"),
        valid_22=("valid_chord_22", "sum"), paired=("chord_query", "sum"))
    coverage["retained_fraction"] = coverage.paired / coverage.gallery
    coverage.to_csv(out / "chord_coverage.csv")
    if not common.any():
        raise ValueError("No valid paired chord queries")
    selected = np.flatnonzero(common)
    clean = descriptor_inputs(rings)
    damaged = {m: descriptor_inputs([chords[m][i] for i in selected]) for m in LENGTHS}
    # The project's classic retrieval fits feature scaling only on clean gallery items.
    clean["fourier_raw"] = clean["fourier"]
    for m in LENGTHS:
        damaged[m]["fourier_raw"] = damaged[m]["fourier"]
        clean["fourier"], damaged[m]["fourier"] = scaled_embeddings(
            clean["fourier_raw"], damaged[m]["fourier_raw"])
    np.savez_compressed(out / "inputs.npz", yan_ids=ids, labels=labels, starts=starts,
                        chord_rows=selected, **{f"mask_{m}": masks[m] for m in LENGTHS},
                        **{f"clean_{k}": v for k, v in clean.items()},
                        **{f"chord_{m}_{k}": v for m in LENGTHS for k, v in damaged[m].items()})
    print(f"Clean gallery and mask queries: {len(ids)} | paired chord queries: {len(selected)}",
          flush=True)
    return ids, labels, clean, masks, selected, damaged


def retrieval_ap(query, gallery, labels, rows, chunk=128):
    """Per-query grouped AP, same tie convention as _sensitivity_utils.class_ap.

    rows maps a possibly smaller query set into the full clean gallery.
    Inputs are L2-normalized CPU tensors. Drop self *before* computing ranks.
    """
    rows = np.asarray(rows)
    labels = np.asarray(labels)
    n = len(gallery)
    if (labels.shape != (n,) or rows.shape != (len(query),) or not len(rows)
            or not np.issubdtype(rows.dtype, np.integer)
            or np.any((rows < 0) | (rows >= n)) or chunk < 1):
        raise ValueError("Invalid query to gallery mapping")
    results = []
    ranks = np.arange(1, n)
    for start in range(0, len(rows), chunk):
        idx = rows[start:start + chunk]
        sim = (query[start:start + chunk] @ gallery.T).numpy()
        if not np.isfinite(sim).all():
            raise ValueError("Non-finite similarity")
        keep = np.arange(n)[None, :] != idx[:, None]
        scores = sim[keep].reshape(len(idx), n - 1)
        relevant = (labels[None, :] == labels[idx, None])[keep].reshape(scores.shape)
        positives = relevant.sum(axis=1)
        if not positives.all():
            raise ValueError("No positive after self exclusion")
        order = np.argsort(-scores, axis=1)
        scores = np.take_along_axis(scores, order, axis=1)
        hits = np.take_along_axis(relevant, order, axis=1)
        precision = hits.cumsum(axis=1) / ranks
        # All positives tied at a score receive precision at the end of that group.
        ends = np.ones_like(hits)
        ends[:, :-1] = scores[:, :-1] != scores[:, 1:]
        end_idx = np.where(ends, ranks - 1, n)
        end_idx = np.minimum.accumulate(end_idx[:, ::-1], axis=1)[:, ::-1]
        results.append((np.take_along_axis(precision, end_idx, axis=1) * hits).sum(1) / positives)
    return np.concatenate(results)


@torch.inference_mode()
def encode(model, tokens, batch_size, device, mask=None):
    if model is None:
        if mask is not None:
            raise ValueError("Fourier requires observed geometry")
        return torch.from_numpy(tokens), None  # both Fourier variants are already L2 normalized
    if mask is not None and model.hparams.mask_ratio == 0:
        raise ValueError("Checkpoint has no trained mask token")
    features, predictions = [], []
    for i in range(0, len(tokens), batch_size):
        x = torch.from_numpy(tokens[i:i + batch_size]).to(device)
        m = None if mask is None else torch.from_numpy(mask[i:i + batch_size]).to(device)
        h = model.encoder(x, x.new_zeros((len(x), 6)), mask=m)
        features.append(h[:, 0].cpu())
        if m is not None and model.hparams.lambda_rec > 0:
            pred = model.recon_head(h[:, model.encoder.N_SPECIAL:])
            predictions.append(angle_deg(pred.cpu().numpy()))
    z = F.normalize(torch.cat(features), dim=1)
    return z, np.concatenate(predictions) if predictions else None


def corner_errors(tokens, mask, pred):
    """Per-object MAE over hidden corners, with zero turning as straight-line baseline."""
    truth = angle_deg(tokens)
    corners = mask & (np.abs(truth) >= 30.)
    count = corners.sum(axis=1)
    if not np.isfinite(pred[corners]).all():
        raise ValueError("Non-finite reconstructed angle")

    def average(error):
        total = np.where(corners, error, 0.).sum(axis=1)
        return np.divide(total, count, out=np.full(len(total), np.nan), where=count > 0)

    return dict(n_corners=count, corner_mae=average(angular_error(pred, truth)),
                straight_mae=average(np.abs(truth)))


def evaluate(name, seed, model, inputs, batch_size, device):
    ids, labels, clean, masks, selected, damaged = inputs
    kind = name if model is None else VARIANTS[name]["resample_mode"]
    original = clean[kind]
    gallery, _ = encode(model, original, batch_size, device)
    rows = np.arange(len(ids))
    clean_ap = retrieval_ap(gallery, gallery, labels, rows)
    frames = []
    for m in LENGTHS:
        conditions = [("chord", selected, damaged[m][kind], None)]
        if model is not None and model.hparams.mask_ratio > 0:
            conditions.append(("mask", rows, original, masks[m]))
        for protocol, idx, tokens, mask in conditions:
            z, pred = encode(model, tokens, batch_size, device, mask)
            ap = retrieval_ap(z, gallery, labels, idx)
            errors = corner_errors(tokens, mask, pred) if pred is not None else {}
            frames.append(pd.DataFrame(dict(
                model=name, pretrain_seed=seed, protocol=protocol, hidden=m, yan_id=ids[idx],
                label=labels[idx], clean_ap=clean_ap[idx], occluded_ap=ap, drop=clean_ap[idx]-ap,
                **errors)))
    return clean_ap, pd.concat(frames, ignore_index=True)


def paired_effects(scores):
    """Compare paired AP and degradation separately, conditional on gallery and checkpoints."""
    per_seed, pooled = [], []
    for (protocol, m), frame in scores.groupby(["protocol", "hidden"]):
        index = ["pretrain_seed", "yan_id"]
        cols = ["clean_ap", "occluded_ap", "drop"]
        joint = frame[frame.model == "full"].set_index(index)[cols].sort_index()
        controls = ["contrast_masked"]
        if protocol == "chord":
            controls.append("contrast_clean")
        for control in controls:
            other = frame[frame.model == control].set_index(index)[cols].sort_index()
            if joint.empty or not joint.index.is_unique or not joint.index.equals(other.index):
                raise ValueError(f"Unpaired rows for {control}")
            effect = joint - other
            effect.columns = ["clean_gain", "occluded_gain", "drop_reduction"]
            effect["drop_reduction"] *= -1  # positive = joint loses less mAP
            n_seeds = effect.index.get_level_values("pretrain_seed").nunique()
            if effect.isna().any().any() or not effect.groupby("yan_id").size().eq(n_seeds).all():
                raise ValueError("Incomplete pretraining seed pairs")
            meta = dict(protocol=protocol, hidden=m, comparison=f"full_vs_{control}")
            per_seed.append(effect.groupby("pretrain_seed").mean().reset_index().assign(**meta))
            by_object = effect.groupby("yan_id").mean()
            row = dict(**meta, n=len(by_object), **by_object.mean().to_dict())
            for metric in ("occluded_gain", "drop_reduction"):
                lo, hi = paired_interval(by_object[metric].to_numpy())
                row[metric + "_low"], row[metric + "_high"] = lo, hi
            pooled.append(row)
    return pd.concat(per_seed, ignore_index=True), pd.DataFrame(pooled)


def summarize(scores, out):
    group = ["protocol", "hidden", "model"]
    seed_group = group + ["pretrain_seed"]
    metrics = dict(n=("yan_id", "size"), clean_map=("clean_ap", "mean"),
                   occluded_map=("occluded_ap", "mean"), drop=("drop", "mean"))
    by_class = scores.groupby(seed_group + ["label"]).agg(**metrics)
    by_class.to_csv(out / "occlusion_by_class.csv")
    # Valid chord rates vary across classes. Keep query-weighted mAP primary.
    balanced = by_class.groupby(seed_group)[["clean_map", "occluded_map", "drop"]].mean()
    by_seed = scores.groupby(seed_group).agg(
        **metrics, objects_with_corners=("corner_mae", "count"),
        corner_mae=("corner_mae", "mean"), straight_mae=("straight_mae", "mean"))
    by_seed = by_seed.join(balanced.add_prefix("balanced_"))
    by_seed.to_csv(out / "occlusion_per_seed.csv")
    summary = by_seed.groupby(group).agg(
        n=("n", "first"), clean_map=("clean_map", "mean"), clean_sd=("clean_map", "std"),
        occluded_map=("occluded_map", "mean"), occluded_sd=("occluded_map", "std"),
        drop=("drop", "mean"), drop_sd=("drop", "std"),
        balanced_clean_map=("balanced_clean_map", "mean"),
        balanced_occluded_map=("balanced_occluded_map", "mean"), balanced_drop=("balanced_drop", "mean"),
        objects_with_corners=("objects_with_corners", "first"),
        corner_mae=("corner_mae", "mean"), corner_sd=("corner_mae", "std"),
        straight_mae=("straight_mae", "mean"))
    per_seed, effects = paired_effects(scores)
    summary.to_csv(out / "occlusion_summary.csv")
    per_seed.to_csv(out / "paired_per_seed.csv", index=False)
    effects.to_csv(out / "paired_effects.csv", index=False)
    print(summary[["n", "clean_map", "occluded_map", "drop", "corner_mae"]].round(5).to_string())
    print(effects.round(5).to_string(index=False))


def run(args, out, device):
    print("Checking frozen Table 6 inputs ...", flush=True)
    root, _, plan, selected = verified_inputs(["occlusion"], args.seeds)
    sources = ["scripts/eval_occlusion.py", "scripts/eval_local_geometry.py", "scripts/_local_geometry.py",
               "scripts/eval_classic_shape_baselines.py", "scripts/_sensitivity_utils.py",
               "scripts/_ablation_utils.py", "polygon_ssl/data/shape_cls.py", "polygon_ssl/lightning_modules/pretrain.py",
               "polygon_ssl/tokenizer/tokenizer.py", "polygon_ssl/tokenizer/features.py", "polygon_ssl/tokenizer/resample.py",
               "polygon_ssl/models/encoder.py", "polygon_ssl/models/cyclic_transformer.py", "polygon_ssl/models/heads.py"]
    write_json(out / "run.json", dict(
        smoke=args.smoke, check_only=args.check_only, device=str(device), threads=args.threads,
        batch_size=args.batch_size, seeds=args.seeds, occlusion_seed=args.occlusion_seed,
        sampling=plan["table12"], lengths=list(LENGTHS), n_points=N, checkpoints=selected,
        protocol_sha256=file_sha256(root / "protocol.json"), paper_plan_hash=object_hash(plan),
        torch_version=torch.__version__, numpy_version=np.__version__,
        sources={p: file_sha256(p) for p in sources}))
    inputs = prepare_queries(plan, args.occlusion_seed, args.smoke, out)
    if args.check_only:
        print(f"Verified {len(selected)} weights and prepared queries. No inference.")
        return
    results = []
    clean = pd.DataFrame(dict(yan_id=inputs[0], label=inputs[1]))
    jobs = [("fourier", 0, None), ("fourier_raw", 0, None)] + [
        (row["config_id"], row["pretrain_seed"], row) for row in selected]
    for i, (name, seed, row) in enumerate(jobs, 1):
        print(f"[{i}/{len(jobs)}] {name} seed={seed}", flush=True)
        model = load_model(row, device) if row else None
        clean_ap, scores = evaluate(name, seed, model, inputs, args.batch_size, device)
        clean[f"{name}_{seed}"] = clean_ap
        scores.to_csv(out / f"queries_{name}_{seed}.csv.gz", index=False)
        results.append(scores)
        del model
    clean.to_csv(out / "clean_ap.csv.gz", index=False)
    summarize(pd.concat(results, ignore_index=True), out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0 etc.")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS))
    ap.add_argument("--occlusion-seed", type=int, default=7, help="Shared start for each pair of blocks")
    ap.add_argument("--smoke", action="store_true", help="10 objects per class and one pretraining seed")
    ap.add_argument("--check-only", action="store_true", help="Verify all inputs and construct queries only")
    ap.add_argument("--out", type=Path, help="New output directory relative to repository root")
    args = ap.parse_args()
    if min(args.batch_size, args.threads) <= 0 or args.occlusion_seed < 0:
        ap.error("Batch size and threads must be positive, seed must be non-negative")
    if len(set(args.seeds)) != len(args.seeds):
        ap.error("Duplicate pretraining seeds")
    if args.smoke:
        args.seeds = args.seeds[:1]
    os.chdir(ROOT)
    torch.set_num_threads(args.threads)
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        ap.error("CUDA unavailable. Check CUDA_VISIBLE_DEVICES or use --device cpu.")
    mode = "check" if args.check_only else "smoke" if args.smoke else "run"
    tag = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = args.out or Path("runs/occlusion_v1") / f"{mode}_{tag}"
    if out.exists():
        ap.error(f"Output directory exists: {out}. Choose a new path or omit --out.")
    out.mkdir(parents=True)
    os.environ.setdefault("MPLCONFIGDIR", str(out.resolve() / ".matplotlib"))
    print(f"Device: {device} | Output: {out.resolve()}", flush=True)
    run(args, out, device)
    write_json(out / "SUCCESS.json", dict(mode=mode, smoke=args.smoke, check_only=args.check_only))
    print(f"Complete: {out.resolve()}")


if __name__ == "__main__":
    main()

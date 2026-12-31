#!/usr/bin/env python
"""Frozen, paired evaluation of one core-sweep checkpoint on a frozen protocol."""

from __future__ import annotations

import argparse
import copy
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import shapely
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset

from polygon_ssl.data.shape_cls import YanShapeDataset
from polygon_ssl.lightning_modules.classify import load_pretrained_encoder
from polygon_ssl.lightning_modules.pretrain import PolygonPretrainModule
from polygon_ssl.tokenizer.tokenizer import PolygonTokenizer
from scripts._sensitivity_training import verify_protocol
from scripts._sensitivity_utils import (class_ap, classification_metrics, complexity, file_sha256,
                                        geometry_ids, identity_scores, mask_count, object_hash,
                                        read_json, tokenizer_config, validate_split, write_json)
from scripts.eval_transfer_invariance import embed_all, transform_polygon


def save_rows(out, name, rows):
    df = pd.DataFrame(rows)
    df.to_csv(Path(out) / name, index=False)
    return df


def retrieval_rows(encoder, tok, geoms, labels, ids, args, city="Yan"):
    z0 = embed_all(encoder, tok, geoms, args.device, args.batch_size).numpy()
    groups = geometry_ids(geoms)
    levels = [complexity(g) for g in geoms]
    rows = []
    for ti, kind in enumerate(("orig", "rotate", "scale", "reparam", "roll")):
        if kind == "orig":
            z = z0
        else:
            changed = [transform_polygon(g, kind, np.random.default_rng(
                np.random.SeedSequence([7, int(i), ti]))) for i, g in zip(ids, geoms)]
            z = embed_all(encoder, tok, changed, args.device, args.batch_size).numpy()
        sim = z @ z0.T
        scores = identity_scores(sim, args.tie_atol)
        aps = class_ap(sim, labels) if labels is not None else np.full(len(geoms), np.nan)
        ap_dedup = class_ap(sim, labels, groups) if labels is not None else aps
        cosine = (z * z0).sum(1)
        for j, idx in enumerate(ids):
            rows.append({"city": city, "object_index": int(idx), "transform": kind,
                         "label": int(labels[j]) if labels is not None else -1,
                         "geometry_id": groups[j], **levels[j], "cosine": float(cosine[j]),
                         "recall_at_1": scores["recall_at_1"][j], "recall_at_5": scores["recall_at_5"][j],
                         "expected_rank": scores["expected_rank"][j], "tied_count": scores["tied_count"][j],
                         "ap": aps[j], "ap_without_exact_duplicates": ap_dedup[j]})
    return rows


def summarize_retrieval(df):
    rows = []
    for (city, transform), part in df.groupby(["city", "transform"]):
        for level in ["all"] + sorted(part.complexity.unique()):
            sub = part if level == "all" else part[part.complexity == level]
            rows.append({"city": city, "transform": transform, "complexity": level, "n": len(sub),
                         "cos_mean": sub.cosine.mean(), "cos_p05": sub.cosine.quantile(.05),
                         "recall_at_1": sub.recall_at_1.mean(), "recall_at_5": sub.recall_at_5.mean(),
                         "median_expected_rank": sub.expected_rank.median(),
                         "tie_rate": (sub.tied_count > 1).mean(), "map": sub.ap.mean(),
                         "class_macro_map": sub.groupby("label").ap.mean().mean(),
                         "map_without_exact_duplicates": sub.ap_without_exact_duplicates.mean()})
    return rows


def train_probe(X, labels, train, val, test, seed, epochs, device):
    """Original protocol: raw frozen CLS, one linear head, AdamW 1e-3, 100 epochs."""
    torch.manual_seed(seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    classes = np.unique(labels)
    head = torch.nn.Linear(X.shape[1], len(classes)).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0)
    loader = DataLoader(TensorDataset(torch.from_numpy(X[train]), torch.from_numpy(labels[train])),
                        batch_size=256, shuffle=True, drop_last=False,
                        generator=torch.Generator().manual_seed(seed))
    xv = torch.from_numpy(X[val]).to(device)
    best_score, best, best_epoch = -1.0, None, 0
    for epoch in range(epochs):
        head.train()
        for x, y in loader:
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(head(x.to(device)), y.to(device))
            loss.backward()
            optimizer.step()
        head.eval()
        with torch.no_grad():
            pred = head(xv).argmax(1).cpu().numpy()
        score = f1_score(labels[val], pred, labels=classes, average="macro", zero_division=0)
        if score > best_score:
            best_score, best_epoch = score, epoch + 1
            best = copy.deepcopy(head.state_dict())
    head.load_state_dict(best)
    with torch.no_grad():
        probabilities = head(torch.from_numpy(X[test]).to(device)).softmax(1).cpu().numpy()
    return probabilities, best_epoch


def evaluate_shape(encoder, tok, protocol, root, args):
    ds = YanShapeDataset(protocol["yan"]["path"])
    labels = ds.labels.numpy().astype(np.int64)
    ids = geometry_ids(ds.geoms)
    if object_hash(ids) != protocol["yan"]["geometry_hash"] or object_hash(labels.tolist()) != protocol["yan"]["label_hash"]:
        raise ValueError("Yan geometry/order/labels changed")
    saved = read_json(root / "yan_split.json")
    split = validate_split(saved["split"], len(ds))
    # embed_all normalizes for retrieval; probes use raw CLS, matching linear_probe.py.
    feats = [tok(g) for g in ds.geoms]
    X = []
    with torch.no_grad():
        for i in range(0, len(ds), args.batch_size):
            t = torch.from_numpy(np.stack([f[0] for f in feats[i:i+args.batch_size]])).to(args.device)
            g = torch.from_numpy(np.stack([f[1] for f in feats[i:i+args.batch_size]])).to(args.device)
            X.append(encoder.embed(t, g).cpu().numpy())
    X = np.concatenate(X).astype(np.float32)
    np.savez_compressed(Path(args.out_dir) / "shape_embeddings.npz", embeddings=X, labels=labels)
    predictions, metrics = [], []
    for seed in protocol["downstream_seeds"]:
        for budget in (5, 10, "all"):
            train = split["train"] if budget == "all" else np.array(saved["fewshot"][f"{seed}_{budget}"])
            if not np.isin(train, split["train"]).all():
                raise ValueError("Few-shot IDs leak outside training pool")
            prob, best_epoch = train_probe(X, labels, train, split["val"], split["test"], seed,
                                           args.probe_epochs, args.device)
            pred = prob.argmax(1)
            y = labels[split["test"]]
            metrics.append({"downstream_seed": seed, "per_class": budget, "best_epoch": best_epoch,
                            "n_train": len(train), "n_val": len(split["val"]), "n_test": len(y),
                            **classification_metrics(y, pred, np.unique(labels))})
            for j, idx in enumerate(split["test"]):
                predictions.append({"downstream_seed": seed, "per_class": budget, "object_index": int(idx),
                                    "true": int(y[j]), "predicted": int(pred[j]), **complexity(ds.geoms[idx]),
                                    **{f"p{c}": float(prob[j, c]) for c in range(prob.shape[1])}})
    pred_df = save_rows(args.out_dir, "shape_predictions.csv", predictions)
    save_rows(args.out_dir, "probe_metrics.csv", metrics)
    stratified = []
    for (seed, budget, level), part in pred_df.groupby(["downstream_seed", "per_class", "complexity"]):
        stratified.append({"downstream_seed": seed, "per_class": budget, "complexity": level, "n": len(part),
                           **classification_metrics(part.true, part.predicted, np.unique(part.true))})
    save_rows(args.out_dir, "probe_complexity.csv", stratified)
    per_class = []
    for (seed, budget), part in pred_df.groupby(["downstream_seed", "per_class"]):
        scores = f1_score(part.true, part.predicted, labels=np.unique(labels), average=None, zero_division=0)
        for cls, score in zip(np.unique(labels), scores):
            per_class.append({"downstream_seed": seed, "per_class": budget, "class": int(cls),
                              "f1": score, "support": int((part.true == cls).sum())})
    save_rows(args.out_dir, "probe_per_class.csv", per_class)
    test = split["test"]
    rows = retrieval_rows(encoder, tok, [ds.geoms[i] for i in test], labels[test], test, args)
    df = save_rows(args.out_dir, "shape_retrieval_queries.csv", rows)
    save_rows(args.out_dir, "shape_retrieval_metrics.csv", summarize_retrieval(df))


def longest_run(mask):
    if mask.all():
        return len(mask)
    best = current = 0
    for value in np.r_[mask, mask]:
        current = current + 1 if value else 0
        best = max(best, current)
    return min(best, len(mask))


@torch.no_grad()
def evaluate_token_roll(encoder, tok, protocol, root, args):
    """Shift already tokenized boundaries, isolating encoder start invariance.

    Raw-ring shifts also exercise the sampler; this diagnostic keeps sampled
    geometry and global descriptors identical and changes sequence origin only.
    """
    ds = YanShapeDataset(protocol["yan"]["path"])
    labels = ds.labels.numpy().astype(np.int64)
    if (object_hash(geometry_ids(ds.geoms)) != protocol["yan"]["geometry_hash"]
            or object_hash(labels.tolist()) != protocol["yan"]["label_hash"]):
        raise ValueError("Yan geometry/order/labels changed")
    ids = validate_split(read_json(root / "yan_split.json")["split"], len(ds))["test"]
    original, shifted, shifts = [], [], []
    for begin in range(0, len(ids), args.batch_size):
        part = ids[begin:begin + args.batch_size]
        features = [tok(ds.geoms[i]) for i in part]
        offsets = [int(np.random.default_rng(np.random.SeedSequence([7, int(i), 91]))
                       .integers(1, tok.config.n_points)) for i in part]
        shifts.extend(offsets)
        t = torch.from_numpy(np.stack([f[0] for f in features])).to(args.device)
        g = torch.from_numpy(np.stack([f[1] for f in features])).to(args.device)
        rolled = torch.stack([torch.roll(x, k, 0) for x, k in zip(t, offsets)])
        original.append(torch.nn.functional.normalize(encoder.embed(t, g), dim=1).cpu().numpy())
        shifted.append(torch.nn.functional.normalize(encoder.embed(rolled, g), dim=1).cpu().numpy())
    z0, z1 = np.concatenate(original), np.concatenate(shifted)
    sim = z1 @ z0.T
    scores = identity_scores(sim, args.tie_atol)
    cos = (z1 * z0).sum(1)
    ap = class_ap(sim, labels[ids])
    save_rows(args.out_dir, "token_roll_queries.csv", [
        {"object_index": int(i), "shift": shifts[j], "cosine": cos[j], "ap": ap[j],
         **{k: v[j] for k, v in scores.items()}} for j, i in enumerate(ids)])
    save_rows(args.out_dir, "token_roll_metrics.csv", [{
        "n": len(ids), "cos_mean": cos.mean(), "map": np.nanmean(ap),
        "recall_at_1": scores["recall_at_1"].mean(), "recall_at_5": scores["recall_at_5"].mean()}])


@torch.no_grad()
def evaluate_reconstruction(module, tok, protocol, root, args):
    from scripts.viz_reconstruction import integrate, rigid_align
    from shapely.geometry import LineString, Polygon
    from polygon_ssl.tokenizer.resample import prepare_ring, turning_angles
    ids = np.load(root / "reconstruction_ids.npy").astype(np.int64)
    holdout = np.load(root / "pretrain_split.npz")["val"]
    if not np.isin(ids, holdout).all():
        raise ValueError("Reconstruction IDs include training objects")
    if file_sha256(protocol["corpus"]["path"]) != protocol["corpus"]["sha256"]:
        raise ValueError("Pretraining corpus changed")
    df = pd.read_parquet(protocol["corpus"]["path"], columns=["geometry"])
    rows, masks = [], []
    for idx in ids:
        geom = shapely.from_wkb(df.geometry.iloc[idx])
        if geom.geom_type == "MultiPolygon":
            geom = max(geom.geoms, key=lambda g: g.area)
        tokens, gfeat = tok(geom)
        n = len(tokens)
        k = mask_count(n, .4)
        truth_angle = np.arctan2(tokens[:, 1], tokens[:, 2])
        corners = np.abs(truth_angle) >= np.deg2rad(30)
        points = tok.sample_boundary(geom.exterior.coords)
        perimeter = np.linalg.norm(np.roll(points, -1, axis=0)-points, axis=1).sum()
        normalized = (points-points.mean(0))/perimeter
        gt = integrate(*tokens[:, :3].T)
        # Put the ORIGINAL ring in the token reconstruction's rigid coordinate frame.
        u, _, vt = np.linalg.svd(normalized.T @ (gt[:-1]-gt[:-1].mean(0)))
        rotation = u @ vt
        if np.linalg.det(rotation) < 0:
            u[:, -1] *= -1
            rotation = u @ vt
        raw = prepare_ring(np.asarray(geom.exterior.coords)[:, :2])
        raw_corners = np.abs(turning_angles(raw)) >= np.deg2rad(30)
        raw = ((raw-points.mean(0))/perimeter) @ rotation + gt[:-1].mean(0)
        original = LineString(np.vstack([raw, raw[:1]]))
        area_scale = np.sqrt(geom.area)/perimeter
        fractions = np.linspace(0, 1, 1024, endpoint=False)
        for repeat in range(5):
            rng = np.random.default_rng(np.random.SeedSequence([7, int(idx), repeat, n]))
            mask = np.zeros(n, bool)
            mask[rng.choice(n, k, replace=False)] = True
            masks.append(mask)
            t = torch.from_numpy(tokens[None]).to(args.device)
            g = torch.from_numpy(gfeat[None]).to(args.device)
            m = torch.from_numpy(mask[None]).to(args.device)
            h = module.encoder(t, g, mask=m)[:, module.encoder.N_SPECIAL:]
            pred = module.recon_head(h)[0].cpu().numpy()
            angle = np.arctan2(pred[:, 1], pred[:, 2])
            error = np.degrees(np.abs(np.arctan2(np.sin(angle-truth_angle), np.cos(angle-truth_angle))))
            rmse = float(np.sqrt(np.mean((pred[mask, 0]-tokens[mask, 0])**2)))
            baseline = float(np.sqrt(np.mean((tokens[~mask, 0].mean()-tokens[mask, 0])**2)))
            reconstructed = tokens[:, :3].copy()
            reconstructed[mask] = pred[mask]
            pr = rigid_align(integrate(*reconstructed.T), gt)
            # No closure correction: a closing segment is used only to assess validity.
            closure = float(np.linalg.norm(pr[-1]-pr[0]))
            boundary = LineString(pr)
            target = LineString(gt)
            q = Polygon(pr)
            dense = shapely.line_interpolate_point(boundary, fractions, normalized=True)
            dense_raw = shapely.line_interpolate_point(original, fractions, normalized=True)
            d_forward = shapely.distance(dense, original)
            d_backward = shapely.distance(dense_raw, boundary)
            original_corner_dist = shapely.distance(shapely.points(raw[raw_corners]), boundary) / area_scale
            c = mask & corners
            straight = mask & ~corners
            rows.append({"object_index": int(idx), "mask_repeat": repeat, **complexity(geom),
                         "masked_count": k, "mask_ratio_effective": k/n, "visible_corners": int((corners & ~mask).sum()),
                         "masked_arclength": float(tokens[mask, 0].sum()), "longest_mask_run": longest_run(mask),
                         "angle_mae_deg": error[mask].mean(),
                         "corner_mae_deg": error[c].mean() if c.any() else np.nan,
                         "straight_mae_deg": error[straight].mean() if straight.any() else np.nan,
                         "masked_corners": int(c.sum()), "l_rmse": rmse, "l_nrmse": n*rmse,
                         "sampled_corner_count": int(corners.sum()),
                         "original_corner_count": int(raw_corners.sum()),
                         "original_corner_mean_distance_sqrt_area": (
                             original_corner_dist.mean() if len(original_corner_dist) else np.nan),
                         "baseline_l_nrmse": n*baseline,
                         "baseline_angle_mae_deg": np.degrees(np.abs(truth_angle[mask])).mean(),
                         "closure_residual": closure, "reconstruction_invalid": not q.is_valid,
                         "negative_length_fraction": float((pred[mask, 0] < 0).mean()),
                         "boundary_mean_original_sqrt_area": .5*(d_forward.mean()+d_backward.mean())/area_scale,
                         "hausdorff_original_1024_sqrt_area": max(d_forward.max(), d_backward.max())/area_scale,
                         "hausdorff_token_target": boundary.hausdorff_distance(target)})
    part = save_rows(args.out_dir, "reconstruction_masks.csv", rows)
    np.savez_compressed(Path(args.out_dir) / "reconstruction_masks.npz", masks=np.stack(masks),
                        object_ids=np.repeat(ids, 5), repeats=np.tile(np.arange(5), len(ids)))
    numeric = part.select_dtypes(include=[np.number, bool]).columns.difference(["object_index", "mask_repeat"])
    objects = part.groupby("object_index")[numeric].mean().reset_index()
    objects = objects.merge(part[["object_index", "complexity"]].drop_duplicates(), on="object_index")
    objects.to_csv(Path(args.out_dir) / "reconstruction_objects.csv", index=False)
    pd.DataFrame([objects.drop(columns="object_index").mean(numeric_only=True)]).to_csv(
        Path(args.out_dir) / "reconstruction_metrics.csv", index=False)
    objects.groupby("complexity").mean(numeric_only=True).to_csv(Path(args.out_dir) / "reconstruction_complexity.csv")


def evaluate_transfer(encoder, tok, protocol, root, args):
    path = protocol["transfer"]["path"]
    if file_sha256(path) != protocol["transfer"]["sha256"]:
        raise ValueError("Transfer data changed")
    df = pd.read_parquet(path, columns=["geometry", "source_city"])
    selections = read_json(root / "transfer_ids.json")
    rows = []
    for city, ids in selections.items():
        if not (df.iloc[ids].source_city == city).all():
            raise ValueError("City manifest mismatch")
        geoms = [shapely.from_wkb(w) for w in df.iloc[ids].geometry]
        geoms = [max(g.geoms, key=lambda p: p.area) if g.geom_type == "MultiPolygon" else g for g in geoms]
        rows.extend(retrieval_rows(encoder, tok, geoms, None, ids, args, city))
        print(f"transfer: {city}, n={len(ids)}")
    part = save_rows(args.out_dir, "transfer_queries.csv", rows)
    city = save_rows(args.out_dir, "transfer_city_metrics.csv", summarize_retrieval(part))
    # All-city average gives equal weight to cities, not objects.
    summary = city[city.complexity == "all"].groupby("transform").mean(numeric_only=True).reset_index()
    summary.to_csv(Path(args.out_dir) / "transfer_metrics.csv", index=False)


@torch.no_grad()
def evaluate_cost(encoder, tok, protocol, root, args):
    ids = np.load(root / "reconstruction_ids.npy").astype(np.int64)[:args.batch_size]
    frame = pd.read_parquet(protocol["corpus"]["path"], columns=["geometry"])
    geoms = [shapely.from_wkb(w) for w in frame.iloc[ids].geometry]
    geoms = [max(g.geoms, key=lambda p: p.area) if g.geom_type == "MultiPolygon" else g for g in geoms]
    def tensors():
        features = [tok(g) for g in geoms]
        return (torch.from_numpy(np.stack([x[0] for x in features])).to(args.device),
                torch.from_numpy(np.stack([x[1] for x in features])).to(args.device))
    t, g = tensors()
    def sync():
        if args.device.startswith("cuda"):
            torch.cuda.synchronize()
    rows = []
    for name in ("encoder_only", "tokenization_transfer_encoder"):
        def forward():
            a, b = tensors() if name != "encoder_only" else (t, g)
            encoder.embed(a, b)
        for _ in range(5):
            forward()
        sync()
        if args.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        for _ in range(20):
            forward()
        sync()
        elapsed = time.perf_counter()-start
        rows.append({"scope": name, "device": args.device, "dtype": "float32", "batch_size": len(ids),
                     "parameters": sum(p.numel() for p in encoder.parameters()),
                     "ms_per_polygon": 1000*elapsed/(20*len(ids)), "polygons_per_sec": 20*len(ids)/elapsed,
                     "peak_gpu_bytes": torch.cuda.max_memory_allocated() if args.device.startswith("cuda") else 0})
    save_rows(args.out_dir, "inference_cost.csv", rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--protocol", default="runs/ijgis_sensitivity/protocol")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tasks", nargs="+", choices=["shape", "reconstruction", "transfer", "cost", "token_roll"],
                    default=["shape", "reconstruction", "transfer", "cost"])
    ap.add_argument("--config-id", default=None, help="label a verified reused checkpoint in a new experiment")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--probe-epochs", type=int, default=100)
    args = ap.parse_args()
    if args.batch_size < 1 or args.probe_epochs < 1:
        ap.error("batch size and epochs must be positive")
    root = Path(args.protocol)
    protocol = verify_protocol(root)
    checkpoint = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    if checkpoint.get("sensitivity_protocol_hash") != file_sha256(root / "protocol.json"):
        raise ValueError("Checkpoint was not trained under this exact protocol")
    hp = checkpoint["hyper_parameters"]
    encoder, _ = load_pretrained_encoder(args.ckpt)
    encoder.to(args.device).eval()
    cfg = tokenizer_config(hp)
    tok = PolygonTokenizer(cfg)
    args.tie_atol = protocol["retrieval_tie_atol"]
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    metadata = {"checkpoint": args.ckpt, "checkpoint_hash": file_sha256(args.ckpt),
                "protocol_hash": file_sha256(root / "protocol.json"), "step": checkpoint["global_step"],
                "config_id": args.config_id or hp["config_id"], "source_config_id": hp["config_id"],
                "pretrain_seed": hp["pretrain_seed"],
                "tokenizer": asdict(cfg), "mask_ratio": hp["mask_ratio"],
                "lambda_rec": hp.get("lambda_rec", 1.0), "lambda_con": hp["lambda_con"],
                "position_bias": hp.get("position_bias", "cyclic"),
                "reconstruction_trained": hp.get("lambda_rec", 1.0) > 0 and hp["mask_ratio"] > 0,
                "training_provenance": checkpoint.get("sensitivity_provenance"),
                "probe_epochs": args.probe_epochs, "eval_batch_size": args.batch_size, "device": args.device}
    path = Path(args.out_dir) / "metadata.json"
    if path.exists() and read_json(path) != metadata:
        raise ValueError("Output directory belongs to another evaluation; choose a new directory")
    write_json(path, metadata)
    for task in args.tasks:
        marker = Path(args.out_dir) / f"{task}_SUCCESS.json"
        if marker.exists():
            raise FileExistsError(f"Task already evaluated: {marker}; use a new output directory")
        if task == "shape":
            evaluate_shape(encoder, tok, protocol, root, args)
        elif task == "reconstruction":
            if metadata["reconstruction_trained"]:
                module = PolygonPretrainModule.load_from_checkpoint(args.ckpt, map_location=args.device,
                                                                   weights_only=False).to(args.device).eval()
                evaluate_reconstruction(module, tok, protocol, root, args)
            else:
                # A randomly initialized/zero-gradient head is not a trained
                # reconstruction baseline. Preserve missing values in tables.
                save_rows(args.out_dir, "reconstruction_metrics.csv", [{
                    name: np.nan for name in ("corner_mae_deg", "l_nrmse",
                        "hausdorff_original_1024_sqrt_area", "original_corner_mean_distance_sqrt_area")}])
                write_json(Path(args.out_dir) / "reconstruction_status.json", {
                    "status": "not_applicable", "reason": "No reconstruction supervision during training"})
        elif task == "transfer":
            evaluate_transfer(encoder, tok, protocol, root, args)
        elif task == "token_roll":
            evaluate_token_roll(encoder, tok, protocol, root, args)
        else:
            evaluate_cost(encoder, tok, protocol, root, args)
        write_json(marker, metadata)


if __name__ == "__main__":
    main()

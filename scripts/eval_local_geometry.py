#!/usr/bin/env python
"""Frozen Table 6 models: synthetic OSM spike probing and paired Yan seam reconstruction."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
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
import torch.nn.functional as F
import yaml

from polygon_ssl.tokenizer.resample import prepare_ring
from scripts._ablation_utils import ROOT, SEEDS, VARIANTS, load_plan
from scripts._local_geometry import (
    CORNER, IGNORE, INTERIOR, OFFSETS, SEAM, SPIKE, TOKENIZER, WALL,
    angle_deg, angular_error, candidate_masks, paired_interval, place_corner,
    seam_example, spike_example, spike_scores, spike_splits,
)
from scripts._sensitivity_utils import file_sha256, geometry_ids, object_hash, read_json, write_json
from scripts.prepare_none_finetune_ablation import DEFAULT_MANIFEST, load_paper
from scripts.run_ablation import check_checkpoint

SPIKE_MODELS = ("full", "contrast_masked", "contrast_clean", "recon_only")
SEAM_MODELS = ("full", "linear_bias")
METRICS = ["macro_f1", "high_ap", "high_f1", "matched_ap", "matched_f1"]


def verified_inputs(tasks, seeds):
    """Bind each model to the weights actually used for the published ablation rows."""
    entries, settings = load_plan(DEFAULT_MANIFEST)
    plan, plan_hash = load_paper(DEFAULT_MANIFEST, verify_live=False)
    root = Path(settings["protocol"])
    protocol = read_json(root / "protocol.json")
    if "spike" in tasks or "figure2" in tasks:
        if file_sha256(protocol["corpus"]["path"]) != protocol["corpus"]["sha256"]:
            raise ValueError("Pretraining corpus differs from the frozen protocol")
        if file_sha256(root / "pretrain_split.npz") != protocol["files"]["pretrain_split.npz"]:
            raise ValueError("Pretraining holdout changed")
    if "seam" in tasks or "occlusion" in tasks:
        for path, expected in plan["data_files"].items():
            if file_sha256(path) != expected:
                raise ValueError(f"Yan file changed: {path}")
    models = set()
    if "spike" in tasks:
        models.update(SPIKE_MODELS)
    if "seam" in tasks:
        models.update(SEAM_MODELS)
    if "occlusion" in tasks:
        models.update(VARIANTS)
    if "figure2" in tasks:
        models.add("full")
    if "transfer" in tasks:
        models.update(("full", "contrast_clean"))
    selected = []
    for row in entries:
        name, seed = row["config_id"], row["pretrain_seed"]
        if name not in models or seed not in seeds:
            continue
        cfg = yaml.safe_load(Path(row["config"]).read_text())
        expected = asdict(TOKENIZER.config)
        expected["resample_mode"] = VARIANTS[name]["resample_mode"]
        if cfg["data"]["tokenizer"] != expected:
            raise ValueError(f"Expected the Table 6 none tokenizer: {row['config']}")
        binding = read_json(Path(plan["eval_root"]) / name / f"seed{seed}/table12/binding.json")
        if (binding["paper_plan_hash"] != plan_hash or binding["checkpoint"] != row["checkpoint"]
                or file_sha256(row["checkpoint"]) != binding["checkpoint_hash"]):
            raise ValueError(f"Unexpected checkpoint or paper plan: {row['checkpoint']}")
        proof = check_checkpoint(row, settings, cfg)
        selected.append({**row, "sha256": proof["checkpoint_hash"]})
    if {(r["config_id"], r["pretrain_seed"]) for r in selected} != {(m, s) for m in models for s in seeds}:
        raise ValueError("Incomplete model selection")
    return root, protocol, plan, selected


def load_model(row, device):
    from polygon_ssl.lightning_modules.pretrain import PolygonPretrainModule

    saved = torch.load(row["checkpoint"], map_location="cpu", weights_only=False)
    model = PolygonPretrainModule(**saved["sensitivity_config"]["model"])
    model.load_state_dict(saved["state_dict"], strict=True)
    return model.requires_grad_(False).eval().to(device)


def make_spikes(root, corpus, size, seed, out):
    with np.load(root / "pretrain_split.npz") as split:
        val = split["val"]
        if (int(split["n_rows"]) != corpus["n_rows"] or len(np.unique(val)) != len(val)
                or val.min() < 0 or val.max() >= corpus["n_rows"]):
            raise ValueError("Invalid pretraining holdout")
    ids = np.random.default_rng(seed).permutation(val)
    table = pq.read_table(corpus["path"], columns=["geometry", "source_file", "source_fid"]).take(ids)
    rows, tokens, labels, seen = [], [], [], set()
    rejected = Counter()
    for j, idx in enumerate(ids):
        key = (table["source_file"][j].as_py(), table["source_fid"][j].as_py())
        geom = shapely.from_wkb(table["geometry"][j].as_py())
        if (key in seen or geom.geom_type != "Polygon" or not geom.is_valid
                or geom.interiors or geom.area < 10):
            rejected["ineligible_source"] += 1
            continue
        xy = np.asarray(geom.exterior.coords)[:, :2]
        ring = prepare_ring(xy - xy[0])
        if len(ring) < 6:
            rejected["under_six_vertices"] += 1
            continue
        # A building gets one fixed perturbation, independent of the downstream split.
        rng = np.random.default_rng([seed, int(idx)])
        try:
            x, y, counts = spike_example(ring, rng)
        except ValueError as error:
            if str(error) not in {"no_long_wall", "invalid_injection"}:
                raise
            rejected[str(error)] += 1
            continue
        seen.add(key)
        rows.append(dict(corpus_id=idx, source_file=key[0], source_fid=key[1], **counts))
        tokens.append(x)
        labels.append(y)
        if len(rows) == size:
            break
    if len(rows) < size:
        raise ValueError(f"Only {len(rows)} of {size} valid buildings in the holdout")
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "spike_objects.csv", index=False)
    x, y = np.stack(tokens), np.stack(labels)
    np.savez_compressed(out / "spike_inputs.npz", tokens=x, labels=y, corpus_id=frame.corpus_id.to_numpy())
    audit = dict(n=size, rejected=dict(rejected), injected=int(frame.injected.sum()),
                 apex_recall=float(frame.apex_kept.sum() / frame.injected.sum()),
                 base_recall=float(frame.bases_kept.sum() / (2 * frame.injected.sum())),
                 label_counts={str(k): int((y == k).sum()) for k in [IGNORE, WALL, CORNER, SPIKE]})
    write_json(out / "spike_audit.json", audit)
    print(f"OSM spike construction: {audit}", flush=True)
    return x, y


def yan_pool(plan):
    """Return the verified Yan dataset and the ordered Table 6 retrieval IDs."""
    from polygon_ssl.data.shape_cls import YanShapeDataset

    ds = YanShapeDataset(plan["data"], TOKENIZER.config)
    if (object_hash(geometry_ids(ds.geoms)) != plan["geometry_ids_hash"]
            or ds.labels.tolist() != plan["dataset_labels"]):
        raise ValueError("Yan order or labels differ from Table 6")
    spec = plan["table12"]
    pool = np.sort(np.random.default_rng(spec["seed"]).choice(len(ds), spec["max_n"], replace=False))
    return ds, pool


def make_seams(plan, smoke, out):
    ds, pool = yan_pool(plan)
    if smoke:
        pool = pool[:64]
    ids, targets, tokens, excluded = [], [], [], []
    for i in pool:
        ring = prepare_ring(ds.geoms[i].exterior.coords)
        example = seam_example(ring)
        if example is None:
            excluded.append(int(i))
            continue
        x, target = example
        tokens.append(x)
        targets.append(target)
        ids.append(i)
    if not ids:
        raise ValueError("Yan subset has no eligible corners")
    data = dict(tokens=np.stack(tokens), targets=np.array(targets), yan_ids=np.array(ids))
    np.savez_compressed(out / "seam_inputs.npz", **data)
    write_json(out / "seam_audit.json", dict(n_selected=len(pool), n_used=len(ids),
               excluded_ids=excluded, positions=[INTERIOR, SEAM], offsets=OFFSETS.tolist()))
    print(f"Yan seam pairs: {len(ids)}/{len(pool)}", flush=True)
    return data


def make_splits(x, y, seeds, out):
    splits = {}
    for seed in seeds:
        split = spike_splits(len(x), seed)
        test = split["test"]
        high, matched = candidate_masks(x[test], y[test], seed)
        splits[seed] = dict(**split, high=high, matched=matched)
        np.savez_compressed(out / f"spike_split{seed}.npz", **splits[seed])
        print(f"Split {seed}: high-angle candidates={high.sum()}, matched={matched.sum()}", flush=True)
    return splits


@torch.no_grad()
def encode_spikes(model, x, batch_size, device):
    hidden = []
    for chunk in torch.from_numpy(x).split(batch_size):
        t = chunk.to(device)
        h = model.encoder(t, t.new_zeros((len(t), 6)))[:, model.encoder.N_SPECIAL:]
        hidden.append(h)
    return torch.cat(hidden)


def fit_probe(features, labels, train, val, test, epochs):
    """Balanced full-batch linear probe. Validation selects the epoch, never the test set."""
    def labeled(ids):
        idx = torch.as_tensor(ids, device=features.device)
        y = labels[idx].flatten()
        valid = y != IGNORE
        return features[idx].flatten(0, 1)[valid], y[valid]

    x, y = labeled(train)
    vx, vy = labeled(val)
    counts = torch.bincount(y, minlength=3)
    if counts.min() == 0:
        raise ValueError("Missing class in the probe training set")
    weight = counts.float().reciprocal()
    scale, mean = torch.std_mean(x, dim=0, correction=0)
    scale = scale.clamp_min(1e-6)
    x, vx = (x - mean) / scale, (vx - mean) / scale
    head = torch.nn.Linear(x.shape[-1], 3, device=x.device)
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.01, weight_decay=.01)
    best = float("inf")
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(head(x), y, weight=weight)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            valid = F.cross_entropy(head(vx), vy, weight=weight).item()
            if not np.isfinite(valid):
                raise ValueError("Non-finite probe validation loss")
            if valid < best:
                best, best_epoch = valid, epoch
                params = {k: v.clone() for k, v in head.state_dict().items()}
    head.load_state_dict(params)
    with torch.no_grad():
        tx = features[torch.as_tensor(test, device=x.device)]
        logits = head((tx - mean) / scale).cpu().numpy()
    return logits, best_epoch, best


def probe_model(name, seed, features, y, splits, epochs, out):
    labels = torch.from_numpy(y).to(features.device)
    records, predictions = [], {}
    for split_seed, split in splits.items():
        test = split["test"]
        for budget, train_key in (("50", "few"), ("all", "train")):
            logits, epoch, loss = fit_probe(features, labels, split[train_key], split["val"], test, epochs)
            predictions[f"split{split_seed}_{budget}"] = logits
            metrics = spike_scores(y[test], logits, split["high"], split["matched"])
            records.append(dict(model=name, pretrain_seed=seed, split_seed=split_seed,
                                budget=budget, best_epoch=epoch, val_loss=loss,
                                n_high=int(split["high"].sum()), n_matched=int(split["matched"].sum()),
                                **metrics))
    np.savez_compressed(out / f"spike_logits_{name}_{seed}.npz", **predictions)
    return records


@torch.no_grad()
def seam_errors(model, data, batch_size, device):
    x, targets = data["tokens"], data["targets"]
    truth = angle_deg(x[np.arange(len(x)), targets])
    predictions = []
    for position in (INTERIOR, SEAM):
        rolled, mask = place_corner(x, targets, position)
        pred = []
        for start in range(0, len(x), batch_size):
            t = torch.from_numpy(rolled[start:start + batch_size]).to(device)
            m = torch.from_numpy(mask[start:start + batch_size]).to(device)
            h = model.encoder(t, t.new_zeros((len(t), 6)), mask=m)
            pred.append(model.recon_head(h[:, model.encoder.N_SPECIAL + position]).cpu().numpy())
        predictions.append(angle_deg(np.concatenate(pred)))
    interior, seam = predictions
    e0, e1 = angular_error(interior, truth), angular_error(seam, truth)
    if not np.isfinite(e0 + e1).all():
        raise ValueError("Non-finite seam errors")
    return pd.DataFrame(dict(yan_id=data["yan_ids"], target=targets, truth_deg=truth,
                             interior_pred_deg=interior, seam_pred_deg=seam,
                             interior_mae=e0, seam_mae=e1, delta_mae=e1-e0,
                             prediction_drift=angular_error(interior, seam)))


def summarize_spikes(records, out):
    raw = pd.DataFrame(records)
    raw.to_csv(out / "spike_scores.csv", index=False)
    # Downstream repeats share the encoder. Only average these within each seed.
    by_seed = raw.groupby(["model", "pretrain_seed", "budget"])[METRICS].mean()
    by_seed.to_csv(out / "spike_per_seed.csv")
    summary = by_seed.groupby(["model", "budget"]).agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.to_csv(out / "spike_summary.csv")
    diffs = []
    for control in SPIKE_MODELS[1:]:
        delta = by_seed.loc["full"] - by_seed.loc[control]
        diffs.append(delta.assign(comparison=f"full_minus_{control}"))
    pd.concat(diffs).to_csv(out / "spike_paired_deltas.csv")
    print(summary[[m + "_mean" for m in METRICS]].round(5).to_string(), flush=True)


def summarize_seams(frames, out):
    pairs = pd.concat(frames, ignore_index=True)
    design = pairs.pivot(index="yan_id", columns=["model", "pretrain_seed"], values="delta_mae")
    if (design.isna().any().any()
            or not design["full"].columns.equals(design["linear_bias"].columns)):
        raise ValueError("Seam comparison must be paired by polygon and pretraining seed")
    pairs.to_csv(out / "seam_pairs.csv", index=False)
    fields = ["interior_mae", "seam_mae", "delta_mae", "prediction_drift"]
    pairs.groupby(["model", "pretrain_seed"])[fields].mean().to_csv(out / "seam_per_seed.csv")
    # For inference over objects, average across the same seeds for each polygon first.
    by_object = pairs.groupby(["model", "yan_id"])[fields].mean()
    cyclic, linear = by_object.loc["full"], by_object.loc["linear_bias"]
    results = []
    for label, frame in (("full", cyclic), ("linear_bias", linear), ("linear_minus_cyclic", linear-cyclic)):
        low, high = paired_interval(frame.delta_mae.to_numpy())
        results.append(dict(model=label, n=len(frame), **frame.mean().to_dict(),
                            delta_ci_low=low, delta_ci_high=high))
    summary = pd.DataFrame(results)
    summary.to_csv(out / "seam_summary.csv", index=False)
    print(summary.to_string(index=False), flush=True)


def run(args, out, device):
    tasks = ["spike", "seam"] if args.task == "both" else [args.task]
    print("Verifying Table 6 checkpoints and data ...", flush=True)
    root, protocol, plan, selected = verified_inputs(tasks, args.seeds)
    split_seeds = plan["table11"]["downstream_seeds"]
    if args.smoke:
        split_seeds = split_seeds[:1]
    meta = dict(task=args.task, smoke=args.smoke, check_only=args.check_only,
                device=str(device), batch_size=args.batch_size, threads=args.threads,
                probe_epochs=args.epochs, split_seeds=split_seeds, pretrain_seeds=args.seeds,
                protocol_sha256=file_sha256(root / "protocol.json"), injection_seed=protocol["eval_seed"],
                paper_plan_hash=object_hash(plan), checkpoints=selected, tokenizer=asdict(TOKENIZER.config),
                torch_version=torch.__version__, numpy_version=np.__version__,
                sources={str(p): file_sha256(p) for p in (
                    "scripts/eval_local_geometry.py", "scripts/_local_geometry.py",
                    "polygon_ssl/tokenizer/features.py", "polygon_ssl/tokenizer/resample.py",
                    "polygon_ssl/models/encoder.py", "polygon_ssl/models/cyclic_transformer.py",
                    "polygon_ssl/models/heads.py")})
    write_json(out / "run.json", meta)
    if "spike" in tasks:
        x, y = make_spikes(root, protocol["corpus"], 100 if args.smoke else 2000,
                           protocol["eval_seed"], out)
        splits = make_splits(x, y, split_seeds, out)
    if "seam" in tasks:
        seams = make_seams(plan, args.smoke, out)
    if args.check_only:
        print(f"Checked {len(selected)} checkpoints and prepared samples. No inference.", flush=True)
        return
    spike_rows, seam_frames = [], []
    if "spike" in tasks:
        print("Probe: raw four-channel baseline", flush=True)
        spike_rows = probe_model("raw", 0, torch.from_numpy(x).to(device), y, splits, args.epochs, out)
    for i, row in enumerate(selected, 1):
        name, seed = row["config_id"], row["pretrain_seed"]
        print(f"[{i}/{len(selected)}] {name}, pretrain seed {seed}", flush=True)
        model = load_model(row, device)
        if "spike" in tasks and name in SPIKE_MODELS:
            features = encode_spikes(model, x, args.batch_size, device)
            spike_rows.extend(probe_model(name, seed, features, y, splits, args.epochs, out))
            del features
        if "seam" in tasks and name in SEAM_MODELS:
            frame = seam_errors(model, seams, args.batch_size, device)
            seam_frames.append(frame.assign(model=name, pretrain_seed=seed))
        del model
    if spike_rows:
        summarize_spikes(spike_rows, out)
    if seam_frames:
        summarize_seams(seam_frames, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", choices=["both", "spike", "seam"], default="both")
    ap.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0 etc.")
    ap.add_argument("--threads", type=int, default=4, help="PyTorch CPU threads")
    ap.add_argument("--batch-size", type=int, default=128, help="Frozen encoder batch size")
    ap.add_argument("--epochs", type=int, default=100, help="Full-batch linear probe epochs")
    ap.add_argument("--seeds", type=int, choices=SEEDS, nargs="+", help="Pretraining seeds (default: all)")
    ap.add_argument("--out", type=Path, help="New output directory, relative to project root")
    ap.add_argument("--smoke", action="store_true", help="100 OSM, 64 Yan, one seed and split, 4 probe epochs")
    ap.add_argument("--check-only", action="store_true", help="Verify weights and construct data only")
    args = ap.parse_args()
    if min(args.threads, args.batch_size, args.epochs) < 1:
        ap.error("threads, batch size and epochs must be positive")
    args.seeds = args.seeds or list(SEEDS)
    if len(set(args.seeds)) != len(args.seeds):
        ap.error("Duplicate seeds")
    if args.smoke:
        args.epochs, args.seeds = 4, args.seeds[:1]
    os.chdir(ROOT)
    torch.set_num_threads(args.threads)
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        ap.error("CUDA is unavailable. Check CUDA_VISIBLE_DEVICES or use --device cpu.")
    mode = "check" if args.check_only else "smoke" if args.smoke else "run"
    tag = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = args.out or Path("runs/local_geometry_v1") / f"{mode}_{args.task}_{tag}"
    if out.exists():
        ap.error(f"Output directory exists, use a new --out or omit it: {out}")
    out.mkdir(parents=True)
    os.environ.setdefault("MPLCONFIGDIR", str(out.resolve() / ".matplotlib"))
    print(f"Device: {device} | Output: {out.resolve()}", flush=True)
    run(args, out, device)
    write_json(out / "SUCCESS.json", {"mode": mode, "task": args.task, "smoke": args.smoke,
                                     "check_only": args.check_only})
    print(f"Complete: {out.resolve()}")


if __name__ == "__main__":
    main()

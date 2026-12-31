"""Yan identity retrieval, embedding drift and same-corner reconstruction for batch 4."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from polygon_ssl.tokenizer.resample import prepare_ring
from scripts._local_geometry import N, sampled_ring, seam_example
from scripts._sensitivity_utils import file_sha256, read_json, write_json
from scripts.eval_city_transfer import embedding, score_pair, unit_rows
from scripts.eval_local_geometry import seam_errors, yan_pool

REFERENCE = Path("runs/local_geometry_v1/both_20261228_010224/seam_inputs.npz")
SEAM_FIELDS = ["interior_mae", "seam_mae", "delta_mae", "prediction_drift"]
SHIFT_FIELDS = ["r1", "r5", "one_minus_cos", "l2", "tie_rate"]
METRICS = [f"{kind}_{metric}" for kind in ("token", "ring") for metric in SHIFT_FIELDS] + SEAM_FIELDS
JOB_FILES = ("config.json", "final.ckpt", "queries.csv", "seam_pairs.csv", "metrics.json")


def save_json(path, value):
    tmp = path.with_suffix(".tmp")
    write_json(tmp, value)
    tmp.replace(path)


def prepare_yan(plan, out, smoke):
    ds, ids = yan_pool(plan)
    if len(ids) != 3000:
        raise ValueError("Expected the Table 6 pool of 3,000 Yan buildings")
    if smoke:
        ids = ids[:64]
    original, shifted, targets, audit = [], [], [], []
    for idx in ids:
        ring = prepare_ring(ds.geoms[idx].exterior.coords)
        example = seam_example(ring)
        if example is None:
            raise ValueError(f"Previously eligible Yan corner missing at ID {idx}")
        tokens, target = example
        raw_shift = len(ring) // 2
        _, other = sampled_ring(np.roll(ring, raw_shift, axis=0))
        # Diagnose changes in the sampler separately. Never realign a retrieval query.
        errors = np.max(np.abs(tokens[(np.arange(N) - np.arange(N)[:, None]) % N] - other),
                        axis=(1, 2))
        audit.append(dict(yan_id=idx, n_vertices=len(ring), raw_shift=raw_shift,
                          best_token_roll=errors.argmin(), max_residual=errors.min(),
                          matches_roll=errors.min() <= 1e-5))
        original.append(tokens)
        shifted.append(other)
        targets.append(target)
    data = dict(yan_ids=ids, tokens=np.stack(original), targets=np.asarray(targets),
                raw_tokens=np.stack(shifted))
    if REFERENCE.is_file():
        with np.load(REFERENCE) as ref:
            for name in ("yan_ids", "tokens", "targets"):
                np.testing.assert_array_equal(data[name], ref[name][:len(ids)])
    frame = pd.DataFrame(audit)
    frame.to_csv(out/"resampling.csv", index=False)
    np.savez_compressed(out/"yan.npz", **data)
    print(f"Yan: {len(ids)} gallery items and corners, "
          f"{(~frame.matches_roll).sum()} raw shifts change tokens beyond a roll", flush=True)


def shift_scores(gallery, query):
    scores = score_pair(gallery, query)
    scores["one_minus_cos"] = (1. - scores.cosine).clip(lower=0.)
    scores["l2"] = np.linalg.norm(unit_rows(query) - unit_rows(gallery), axis=1)
    scores["tie_rate"] = (scores.tied_count > 1).astype(float)
    return scores.rename(columns={"recall_at_1": "r1", "recall_at_5": "r5"})


def evaluate(model, inputs, cfg, device):
    with np.load(inputs) as z:
        data = dict(z)
    ids, tokens = data["yan_ids"], data["tokens"]
    out = Path(cfg["run_dir"])
    batch = cfg["data"]["batch_size"]
    zeros = np.zeros((len(ids), 6), np.float32)
    gallery = embedding(model.encoder, tokens, zeros, device, batch)
    metrics = dict(position=cfg["model"]["position_bias"], seed=cfg["seed"],
                   augmentation="on" if cfg["experiment"]["random_shift"] else "off",
                   steps=cfg["model"]["max_steps"], n=len(ids),
                   parameters=sum(p.numel() for p in model.encoder.parameters()))
    queries = []
    for name, x in (("token", np.roll(tokens, N // 2, axis=1)), ("ring", data["raw_tokens"])):
        query = embedding(model.encoder, x, zeros, device, batch)
        scores = shift_scores(gallery, query)
        queries.append(scores.assign(yan_id=ids, transform=name))
        for field in SHIFT_FIELDS:
            metrics[f"{name}_{field}"] = float(scores[field].mean())
    pairs = seam_errors(model, data, batch, device)
    for field in SEAM_FIELDS:
        metrics[field] = float(pairs[field].mean())
    pd.concat(queries, ignore_index=True).to_csv(out/"queries.csv", index=False)
    pairs.to_csv(out/"seam_pairs.csv", index=False)
    save_json(out/"metrics.json", metrics)
    save_json(out/"SUCCESS.json", dict(smoke=cfg["experiment"]["smoke"],
              files={name: file_sha256(out/name) for name in JOB_FILES}))
    print(metrics, flush=True)


def completed(cfg):
    out = Path(cfg["run_dir"])
    if not (out/"SUCCESS.json").exists():
        return False
    saved = read_json(out/"SUCCESS.json")
    if (saved["smoke"] != cfg["experiment"]["smoke"] or read_json(out/"config.json") != cfg
            or saved["files"] != {name: file_sha256(out/name) for name in JOB_FILES}):
        raise ValueError(f"Changed results or settings at {out}")
    return True


def paired_deltas(rows):
    """Each contrast compares matched pretraining seeds, optionally in both conditions."""
    scores = rows.set_index(["seed", "position", "augmentation"])[METRICS]
    contrasts = []
    for seed in sorted(rows.seed.unique()):
        for position in ("sinusoidal", "linear"):
            diff = scores.loc[seed, position] - scores.loc[seed, "cyclic"]
            record = diff.T.rename_axis("metric").reset_index()
            if "on" in record:
                record["on_minus_off"] = record["on"] - record["off"]
            contrasts.append(record.assign(seed=seed, contrast=position + "_minus_cyclic"))
    return pd.concat(contrasts, ignore_index=True)


def summarize(configs, folder):
    records = []
    for cfg in configs:
        if not completed(cfg):
            raise RuntimeError(f"Incomplete job: {cfg['run_dir']}")
        row = read_json(Path(cfg["run_dir"])/"metrics.json")
        expected = (cfg["model"]["position_bias"], cfg["seed"],
                    "on" if cfg["experiment"]["random_shift"] else "off",
                    cfg["model"]["max_steps"], 64 if cfg["experiment"]["smoke"] else 3000)
        if tuple(row[key] for key in ("position", "seed", "augmentation", "steps", "n")) != expected:
            raise ValueError("Mismatched result identity")
        records.append(row)
    rows = pd.DataFrame(records).sort_values(["seed", "position", "augmentation"])
    if rows.duplicated(["position", "seed", "augmentation"]).any() or not np.isfinite(rows[METRICS]).all().all():
        raise ValueError("Duplicate runs or nonfinite measurements")
    summary = rows.groupby(["augmentation", "position"])[METRICS].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary["n_seeds"] = rows.seed.nunique()
    folder.mkdir(exist_ok=True, parents=True)
    rows.to_csv(folder/"per_seed.csv", index=False)
    summary.to_csv(folder/"summary.csv")
    paired_deltas(rows).to_csv(folder/"paired_deltas.csv", index=False)
    save_json(folder/"SUCCESS.json", dict(smoke=configs[0]["experiment"]["smoke"], jobs=len(rows),
              steps=int(rows.steps.iloc[0]), n_yan=int(rows.n.iloc[0]),
              files={name: file_sha256(folder/name) for name in
                     ("per_seed.csv", "summary.csv", "paired_deltas.csv")}))
    print(summary[["n_seeds", "token_r1_mean", "ring_r1_mean", "delta_mae_mean"]].to_string())
    print(f"Results: {folder}", flush=True)

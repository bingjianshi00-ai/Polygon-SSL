#!/usr/bin/env python
"""Table 4 / Section 6.1. Paired within-city identity retrieval and log-area fusion."""
from __future__ import annotations

import argparse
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
from shapely import affinity
from shapely.geometry import Polygon
import torch
import torch.nn.functional as F

from polygon_ssl.tokenizer import TokenizerConfig, boundary_tokens, global_descriptors
from polygon_ssl.tokenizer.resample import prepare_ring
from scripts._ablation_utils import ROOT, SEEDS
from scripts._local_geometry import TOKENIZER, paired_interval
from scripts._sensitivity_utils import file_sha256, identity_scores, tokenizer_config, write_json
from scripts.eval_local_geometry import verified_inputs

LEGACY = {
    "full": ("runs/pretrain_5gpu/step0078000-val1.9561.ckpt", "configs/pretrain_5gpu.yaml",
             "683fd98996a0c5dabcab3a56ebbb5bc65dbb11a169ad63172919ae04634fce96"),
    "no_area": ("runs/pretrain_no_area/step0076000-val2.0466.ckpt", "configs/pretrain_no_area_g123.yaml",
                "3611e2c1d262051bed8011665d93079f65648954d5af956b6e0ec87c9282e4a3"),
    "none": ("runs/pretrain_global_none/step0078000-val2.0311.ckpt", "configs/pretrain_global_none_g123.yaml",
             "75d725d4d9a94d2b3cda279e00347baa5329f8a6cd8e76be1392f838b17bbfa4"),
}
KINDS = ("rotate", "scale", "reparam", "roll")
GAMMAS = (0., .2, .5, 1.)
METRICS = ["recall_at_1", "recall_at_5", "recall_at_10", "cosine", "median_rank", "tie_rate"]
TOL = 1e-7


def city_plan(df, size=2000):
    """Replay eval_transfer_invariance's interleaved draws, including the roll of each exterior."""
    rng = np.random.default_rng(42)
    frames = []
    for city, sub in df.groupby("source_city", sort=True):
        if len(sub) < size:
            raise ValueError(f"Insufficient rows in {city}")
        ids = sub.index.to_numpy()
        if len(ids) > size:
            ids = np.sort(rng.choice(ids, size, replace=False))
        geoms = shapely.from_wkb(df.loc[ids, "geometry"].to_numpy())
        if any(g.geom_type != "Polygon" or not g.is_valid or g.area <= 0 for g in geoms):
            raise ValueError(f"Invalid gallery for {city}")
        n = np.array([len(g.exterior.coords) - 1 for g in geoms])
        frames.append(pd.DataFrame(dict(
            city=city, corpus_id=ids, degrees=rng.uniform(0, 360, size),
            factor=rng.uniform(.5, 2., size), segments=rng.integers(100, 300, size),
            shift=[rng.integers(1, k) if k >= 4 else 0 for k in n],
            interiors=shapely.get_num_interior_rings(geoms))))
    return pd.concat(frames, ignore_index=True)


def transformed(poly, row, kind):
    if kind == "rotate":
        return affinity.rotate(poly, row.degrees, origin="centroid")
    if kind == "scale":
        return affinity.scale(poly, row.factor, row.factor, origin="centroid")
    if kind == "reparam":
        return poly.segmentize(poly.exterior.length / row.segments)
    if kind == "roll":
        ring = np.asarray(poly.exterior.coords)[:-1]
        # A change of starting vertex must not fill courtyards.
        return Polygon(np.roll(ring, row.shift, axis=0), [h.coords for h in poly.interiors])
    raise ValueError(kind)


def features(geoms):
    from scripts.eval_classic_shape_baselines import fourier_descriptor

    tokens, legacy, globals_, fourier = [], [], [], []
    for g in geoms:
        ring = prepare_ring(g.exterior.coords)
        points = TOKENIZER.sample_boundary(ring)
        raw = boundary_tokens(points)
        x = raw.copy()
        x[:, 3] = boundary_tokens(points - points.mean(0))[:, 3]
        tokens.append(x)
        legacy.append(raw)
        globals_.append(global_descriptors(g, n_raw_vertices=len(ring)))
        fourier.append(fourier_descriptor(g, n_points=128, keep=16))
    block = dict(tokens=np.stack(tokens), raw=np.stack(legacy), globals=np.stack(globals_),
                 fourier=np.stack(fourier), log_area=np.log(shapely.area(geoms)))
    if not all(np.isfinite(x).all() for x in block.values()):
        raise ValueError("Non-finite input feature")
    return block


def load_encoders(selected, device):
    from polygon_ssl.lightning_modules.classify import load_pretrained_encoder

    models, records = {}, []
    for mode, (path, cfg, expected) in LEGACY.items():
        if file_sha256(path) != expected:
            raise ValueError(f"Unexpected Table 4 checkpoint: {path}")
        enc, hp = load_pretrained_encoder(path)
        tok = tokenizer_config(hp, cfg, mode)
        if tok != TokenizerConfig(global_mode=mode):
            raise ValueError(f"Unexpected Table 4 tokenizer: {mode}")
        models[mode, 42] = enc.requires_grad_(False).eval().to(device)
        records.append(dict(model=mode, pretrain_seed=42, checkpoint=path, sha256=expected,
                            config=cfg, config_hash=file_sha256(cfg), tokenizer=asdict(tok)))
    for row in selected:
        name = {"full": "joint80", "contrast_clean": "contrast_clean80"}[row["config_id"]]
        enc, _ = load_pretrained_encoder(row["checkpoint"])
        models[name, row["pretrain_seed"]] = enc.requires_grad_(False).eval().to(device)
        records.append(dict(model=name, **row))
    return models, records


@torch.inference_mode()
def embedding(enc, tokens, g, device, batch):
    vectors = []
    for i in range(0, len(tokens), batch):
        t = torch.from_numpy(tokens[i:i + batch]).to(device)
        z = enc.embed(t, torch.from_numpy(g[i:i + batch]).to(device))
        vectors.append(z.cpu())
    return F.normalize(torch.cat(vectors), dim=1).numpy()


def encode(block, models, device, batch):
    outputs = {}
    g = block["globals"]
    no_area = g.copy()
    no_area[:, 0] = 0
    zeros = np.zeros_like(g)
    for (name, seed), enc in models.items():
        aux = {"full": g, "no_area": no_area}.get(name, zeros)
        outputs[name, seed] = embedding(enc, block["tokens"], aux, device, batch)
        if name == "none":
            outputs["none_legacy_radius", seed] = embedding(enc, block["raw"], zeros, device, batch)
    return outputs


def unit_rows(x):
    x = np.asarray(x, dtype=np.float64)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(norm).all() or (norm <= 0).any():
        raise ValueError("Expected nonzero finite descriptor")
    return x / norm


def area_pair(z, q, gallery_log_area, query_log_area, gamma):
    """Use only untransformed gallery statistics. Query area follows its own transformation."""
    if gamma == 0:
        return z, q
    mu, sd = np.mean(gallery_log_area), np.std(gallery_log_area)
    if not np.isfinite(sd) or sd <= 0:
        raise ValueError("Constant or invalid log area")
    def append(vec, area):
        return unit_rows(np.column_stack((unit_rows(vec), gamma * ((area - mu) / sd))))
    return append(z, gallery_log_area), append(q, query_log_area)


def score_pair(gallery, query):
    if gallery.shape != query.shape:
        raise ValueError("Identity retrieval expects aligned rows")
    # Use double precision for normalized cosine to keep arithmetic noise below the tie tolerance.
    a, b = [torch.from_numpy(unit_rows(x)) for x in (gallery, query)]
    sim = (b @ a.T).numpy()
    scores = identity_scores(sim, TOL)
    tied = scores["tied_count"]
    higher = scores["expected_rank"] - (tied + 1) / 2
    scores["recall_at_10"] = np.clip((10 - higher) / tied, 0, 1)
    scores["cosine"] = sim.diagonal().copy()
    return pd.DataFrame(scores)


def evaluate_city(sub, geoms, models, args):
    from scripts.eval_classic_shape_baselines import scaled_embeddings

    clean = features(geoms)
    db = encode(clean, models, args.device, args.batch_size)
    rows = []
    for kind in KINDS:
        shapes = [transformed(g, row, kind) for g, row in zip(geoms, sub.itertuples(index=False))]
        block = features(shapes)
        delta = block["log_area"] - clean["log_area"]
        expected = 2*np.log(sub.factor.to_numpy()) if kind == "scale" else 0.
        if not np.allclose(delta, expected, atol=1e-6, rtol=0):
            raise ValueError(f"Unexpected area change for {kind}")
        q = encode(block, models, args.device, args.batch_size)
        pairs = {key: (db[key], q[key]) for key in db}
        pairs["fourier", 0] = scaled_embeddings(clean["fourier"], block["fourier"])
        pairs["fourier_raw", 0] = (clean["fourier"], block["fourier"])
        for gamma in GAMMAS[1:]:
            pairs[f"none_area_{gamma:g}", 42] = area_pair(
                db["none", 42], q["none", 42], clean["log_area"], block["log_area"], gamma)
        for (name, seed), (gallery, query) in pairs.items():
            part = score_pair(gallery, query)
            part["corpus_id"] = sub.corpus_id.to_numpy()
            part["model"] = name
            part["pretrain_seed"] = seed
            part["transform"] = kind
            part["city"] = sub.city.iloc[0]
            rows.append(part)
    return pd.concat(rows, ignore_index=True)


def city_metrics(scores):
    return scores.assign(tie_rate=scores.tied_count > 1).groupby(
        ["city", "transform", "model", "pretrain_seed"], as_index=False).agg(
            n=("corpus_id", "size"), recall_at_1=("recall_at_1", "mean"),
            recall_at_5=("recall_at_5", "mean"), recall_at_10=("recall_at_10", "mean"),
            cosine=("cosine", "mean"), median_rank=("expected_rank", "median"), tie_rate=("tie_rate", "mean"))


def draw_results(summary, curve, out, smoke):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    def save(fig, stem):
        if smoke:
            fig.text(.5, .5, "SMOKE TEST", ha="center", rotation=25, fontsize=25, alpha=.25)
        for suffix in ("pdf", "png"):
            fig.savefig(out / f"{stem}.{suffix}", bbox_inches="tight", dpi=200)
        plt.close(fig)

    labels = ["Rotation", "Scaling", "Densification", "Start shift"]
    methods = ["full", "no_area", "none", "fourier", "fourier_raw", "joint80", "contrast_clean80"]
    names = ["Full", "No area", "Boundary only", "Fourier (scaled)", "Fourier (raw)",
             "Joint (80k)", "Contrastive (80k)"]
    grid = summary.recall_at_1.unstack().loc[methods, list(KINDS)]
    grid.to_csv(out / "table4_r1.csv")
    fig, ax = plt.subplots(figsize=(6.2, 3.4), layout="constrained")
    ax.imshow(grid, cmap="Blues", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(range(4), labels)
    ax.set_yticks(range(len(names)), names)
    ax.tick_params(length=0, pad=6)
    ax.xaxis.tick_top()
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i, row in enumerate(grid.to_numpy()):
        for j, value in enumerate(row):
            ax.text(j, i, f"{value:.4f}", ha="center", va="center",
                    color="white" if value > .6 else "#193647")
    for y in (2.5, 4.5):
        ax.axhline(y, color="white", lw=2)
    ax.set_xlabel("Within-city R@1 (equal city weights)", labelpad=8)
    save(fig, "figure3d")

    fig, ax = plt.subplots(figsize=(6.4, 3.4), layout="constrained")
    for name, label, marker, color in zip(KINDS, labels, ["o", "s", "^", "x"],
                                          ["#176f73", "#b64c24", "#475c96", "#6c4d75"]):
        rows = curve[curve["transform"] == name].sort_values("gamma")
        ax.plot(rows.gamma, rows.recall_at_1, marker=marker, color=color, label=label)
    ax.set(ylim=(-.03, 1.05), xticks=GAMMAS, xlabel="Log-area weight γ", ylabel="Within-city R@1")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e9ec")
    ax.legend(frameon=False, bbox_to_anchor=(1., 1.), loc="upper left")
    save(fig, "area_curve")


def summarize(city, out):
    if city.duplicated(["city", "model", "transform", "pretrain_seed"]).any() or city.n.nunique() != 1:
        raise ValueError("Inconsistent city groups")
    group = ["model", "transform"]
    per_seed = city.groupby(group + ["pretrain_seed"])[METRICS].mean()
    per_seed.to_csv(out / "per_seed.csv")
    by_city = city.groupby(group + ["city"])[METRICS].mean()
    if not by_city.groupby(group).size().eq(city.city.nunique()).all():
        raise ValueError("Incomplete city coverage")
    summary = per_seed.groupby(group).mean().join(per_seed.groupby(group).std().add_suffix("_seed_sd"))
    summary = summary.join(by_city.groupby(group).std().add_suffix("_city_sd"))
    summary.to_csv(out / "summary.csv")
    names = {"none": 0., **{f"none_area_{g:g}": g for g in GAMMAS[1:]}}
    curve = summary.loc[list(names)].reset_index()
    curve["gamma"] = curve.model.map(names)
    curve[["gamma", "transform", *METRICS]].to_csv(out / "area_curve.csv", index=False)
    comparisons = [("none", "none_legacy_radius"), ("none", "no_area"), ("none", "full"),
                   ("none", "fourier"), ("none", "fourier_raw"), ("contrast_clean80", "joint80")]
    comparisons.extend((name, "none") for name in names if name != "none")
    effects = []
    for treatment, control in comparisons:
        a, b = by_city.loc[treatment], by_city.loc[control]
        if not a.index.equals(b.index):
            raise ValueError("Unpaired city rows")
        for kind, frame in (a - b).groupby("transform"):
            vals = frame.recall_at_1.to_numpy()
            lo, hi = paired_interval(vals)
            effects.append(dict(model=treatment, reference=control, transform=kind, cities=len(frame),
                                r1_delta=vals.mean(), r1_low=lo, r1_high=hi, r1_wins=int((vals > 0).sum()),
                                r5_delta=frame.recall_at_5.mean(), cosine_delta=frame.cosine.mean()))
    pd.DataFrame(effects).to_csv(out / "paired_effects.csv", index=False)
    draw_results(summary, curve, out, smoke=city.city.nunique() < 15)
    print(summary.recall_at_1.unstack()[list(KINDS)].round(6).to_string())


def run(args, out):
    root, protocol, _, selected = verified_inputs(["transfer"], SEEDS[:1] if args.smoke else SEEDS)
    data = protocol["transfer"]
    if file_sha256(data["path"]) != data["sha256"]:
        raise ValueError("Transfer corpus differs from the frozen version")
    df = pq.read_table(data["path"], columns=["source_city", "geometry"]).to_pandas()
    # Original Table 4 advances the same RNG for sampling and transformations.
    # The independent sensitivity sweep's transfer_ids.json is a different experiment.
    plan = city_plan(df)
    if len(plan) != 30000 or plan.city.nunique() != 15 or plan.corpus_id.duplicated().any():
        raise ValueError("Expected 15 cities and 30000 distinct corpus rows")
    if args.smoke:
        plan = plan.groupby("city").head(64)
        plan = plan[plan.city.isin(plan.city.unique()[:2])].copy()
    plan.to_csv(out / "query_plan.csv", index=False, float_format="%.17g")
    models, records = load_encoders(selected, args.device)
    print(f"{len(models)} checkpoints | {len(plan)} rows | {plan.city.nunique()} cities | "
          f"{(plan.interiors > 0).sum()} footprints with courtyards", flush=True)
    sources = ["scripts/eval_city_transfer.py", "scripts/eval_local_geometry.py", "scripts/_local_geometry.py",
               "scripts/eval_classic_shape_baselines.py", "scripts/_sensitivity_utils.py",
               "polygon_ssl/tokenizer/features.py", "polygon_ssl/tokenizer/resample.py", "polygon_ssl/models/encoder.py",
               "polygon_ssl/models/cyclic_transformer.py", "polygon_ssl/lightning_modules/classify.py"]
    write_json(out / "run.json", dict(smoke=args.smoke, check_only=args.check_only, device=args.device,
               threads=args.threads, batch_size=args.batch_size, checkpoints=records, transfer=data,
               sampling_seed=42, n=len(plan), cities=plan.city.nunique(), transforms=KINDS, gamma=GAMMAS,
               tie_atol=TOL, cosine_dtype="float64", plan_sha256=file_sha256(out / "query_plan.csv"),
               protocol_sha256=file_sha256(root / "protocol.json"), torch_version=torch.__version__,
               numpy_version=np.__version__, shapely_version=shapely.__version__,
               sources={s: file_sha256(s) for s in sources}))
    if args.check_only:
        return
    (out / "queries").mkdir()
    summaries = []
    for index, (city, sub) in enumerate(plan.groupby("city"), 1):
        print(f"[{index}/{plan.city.nunique()}] {city}  n={len(sub)}", flush=True)
        geoms = shapely.from_wkb(df.loc[sub.corpus_id, "geometry"].to_numpy())
        scores = evaluate_city(sub, geoms, models, args)
        summary = city_metrics(scores)
        if (len(summary) != (len(models) + 6) * len(KINDS) or not summary.n.eq(len(sub)).all()
                or not np.isfinite(summary[METRICS].to_numpy()).all()):
            raise ValueError(f"Incomplete metrics for {city}")
        scores.to_parquet(out / "queries" / f"{city}.parquet", index=False)
        summaries.append(summary)
        table = pd.concat(summaries, ignore_index=True)
        table.to_csv(out / "city_metrics.csv", index=False)
    summarize(table, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=4)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check-only", action="store_true", help="Validate inputs, weights and all city draws")
    modes.add_argument("--smoke", action="store_true", help="Two cities x 64 queries and one Table 6 seed")
    parser.add_argument("--out", type=Path, help="New directory, relative to repository root")
    args = parser.parse_args()
    os.chdir(ROOT)
    if min(args.threads, args.batch_size) < 1:
        parser.error("Batch size and threads must be positive")
    torch.set_num_threads(args.threads)
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Check CUDA_VISIBLE_DEVICES or select cpu.")
    mode = "check" if args.check_only else "smoke" if args.smoke else "run"
    out = args.out or Path("runs/city_transfer_v1") / f"{mode}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("MPLCONFIGDIR", str(out.resolve() / ".matplotlib"))
    print(f"{mode} | {args.device} | {out.resolve()}", flush=True)
    run(args, out)
    write_json(out / "SUCCESS.json", dict(mode=mode, smoke=args.smoke, check_only=args.check_only))
    print("Complete:", out.resolve())


if __name__ == "__main__":
    main()

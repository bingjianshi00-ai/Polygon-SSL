"""Yan-10 retrieval, linear probes, matched supervised runs and within-city identity tests."""
import argparse
from contextlib import contextmanager
import fcntl
from itertools import product
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import Polygon
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import _unified_shape as uni
from scripts._local_geometry import paired_interval, sampled_ring
from scripts._sensitivity_utils import class_ap, file_sha256, object_hash, read_json, write_json
from scripts.eval_classic_shape_baselines import make_classifier
from scripts.eval_city_transfer import KINDS, city_metrics, score_pair, transformed, unit_rows
from polygon_ssl.tokenizer.resample import prepare_ring


def ensure_file(path, payload):
    """Concurrent workers must agree on the protocol, including source and input hashes."""
    with TemporaryDirectory(dir=path.parent) as tmp:
        temp = Path(tmp) / path.name
        write_json(temp, payload)
        try:
            os.link(temp, path)
        except FileExistsError:
            if path.read_bytes() != temp.read_bytes():
                raise ValueError(f"Protocol changed in {path}. Choose a new --out directory.")


def complete(path, fingerprint):
    if not path.exists():
        return False
    meta = read_json(path / "done.json")
    if meta["protocol"] != fingerprint or not meta["files"]:
        raise ValueError(f"Invalid result {path}")
    for file, digest in meta["files"].items():
        uni.verify(path / file, digest)
    return True


@contextmanager
def task(path, fingerprint):
    """Commit a complete task at once. Incomplete work cannot enter the tables."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with (path.parent / (path.name + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if complete(path, fingerprint):
            yield None
            return
        start = monotonic()
        print("Running", path, flush=True)
        with TemporaryDirectory(dir=path.parent) as tmp:
            stage = Path(tmp) / "results"
            stage.mkdir()
            yield stage
            hashes = {p.name: file_sha256(p) for p in stage.iterdir()}
            write_json(stage / "done.json", dict(protocol=fingerprint, files=hashes))
            stage.rename(path)
        print("Saved", path, f"{monotonic()-start:.1f}s", flush=True)


def retrieval(x, y, ids, raw):
    z = x[ids]
    labels = y[ids]
    sim = z @ z.T
    if raw:
        ss = (z*z).sum(1)
        sim = 2*sim - ss[:, None] - ss[None, :]
    ap = class_ap(sim, labels)
    np.fill_diagonal(sim, -np.inf)
    ranked = np.argsort(-sim, axis=1, kind="stable")[:, :100]
    rel = labels[ranked] == labels[:, None]
    rows = pd.DataFrame(dict(yan_id=ids, label=labels, ap=ap, p5=rel[:, :5].mean(1),
                             p10=rel[:, :10].mean(1), p100=rel.mean(1),
                             r100=rel.sum(1)/(np.bincount(labels)[labels]-1)))
    if not np.isfinite(rows.to_numpy()).all():
        raise ValueError("Invalid retrieval statistics")
    return rows


def predictions(name, seed, budget, ids, y, pred):
    return pd.DataFrame(dict(model=name, split=seed, budget=budget, yan_id=ids,
                             label=y[ids], prediction=pred))


def frozen_run(folder, name, z, labels, gallery, jobs):
    x = z if name == "di_raw" else unit_rows(z)
    scores = retrieval(x, labels, gallery, name == "di_raw")
    scores.to_csv(folder / "queries.csv", index=False)
    rows = []
    with threadpool_limits(limits=1):
        for (seed, budget), (tr, te) in jobs.items():
            clf = make_classifier("logistic", seed)
            clf.fit(x[tr], labels[tr])
            rows.append(predictions(name, seed, budget, te, labels, clf.predict(x[te])))
    pd.concat(rows).to_csv(folder / "predictions.csv.gz", index=False)
    print(name, "mAP", round(scores.ap.mean(), 6), flush=True)


def fit(folder, name, inputs, labels, tr, te, seed, budget, cfg, device):
    torch.manual_seed(seed)
    enc = uni.model_for(name, device, training=True)
    torch.manual_seed(seed + 1000)
    head = nn.Linear(uni.WIDTH[uni.family(name)], 10).to(device)
    opt = torch.optim.AdamW([dict(params=enc.parameters(), lr=cfg["encoder_lr"]),
                             dict(params=head.parameters(), lr=cfg["head_lr"])],
                            weight_decay=cfg["weight_decay"])
    # Each step sees the entire support set exactly once, including the short last chunk.
    targets = torch.as_tensor(labels[tr], device=device)
    batches = [(x, lengths, targets[torch.as_tensor(slot, device=device)])
               for slot, x, lengths in inputs.batches(tr, cfg["batch"])]
    history = []
    for step in range(cfg["steps"]):
        opt.zero_grad(set_to_none=True)
        total = torch.zeros((), device=device)
        for x, lengths, target in batches:
            logits = head(uni.forward(enc, name, x, lengths))
            loss = F.cross_entropy(logits, target, reduction="sum") / len(tr)
            loss.backward()
            total += loss.detach()
        if not torch.isfinite(total):
            raise FloatingPointError(f"Invalid training loss at {name}/{seed}/{budget}/{step}")
        opt.step()
        history.append(total.item())
    pred = uni.predict(enc, name, inputs, te, cfg["batch"], head.eval()).argmax(1)
    predictions(name, seed, budget, te, labels, pred).to_csv(folder / "predictions.csv.gz", index=False)
    write_json(folder / "fit.json", dict(model=name, split=seed, budget=budget, n_train=len(tr),
               n_test=len(te), train_loss=history, encoder_params=sum(p.numel() for p in enc.parameters()),
               head_params=sum(p.numel() for p in head.parameters()), accuracy=float((pred==labels[te]).mean())))


def open_rings(geoms):
    return [np.asarray(g.exterior.coords)[:-1, :2] for g in geoms]


def run_yan(stage, root, cfg, plan, device, rank, world):
    ds, labels, ids, jobs = uni.yan_inputs(plan, cfg)
    split_records = {f"{s}_{k}": dict(train=t.tolist(), test=v.tolist()) for (s,k),(t,v) in jobs.items()}
    ensure_file(root / "indices.json", dict(gallery=ids.tolist(), samples=split_records))
    rings = open_rings(ds.geoms)
    fingerprint = object_hash(cfg)
    cache = {}
    for i, name in enumerate(uni.FROZEN if stage == "frozen" else uni.TRAIN):
        if stage == "frozen":
            if i % world != rank:
                continue
            with task(root / stage / name, fingerprint) as folder:
                if folder is None:
                    continue
                model = uni.model_for(name, device)
                inputs = uni.prepare(uni.family(name), rings, device, psrt_model=model, tokens=ds.tokens)
                z = uni.predict(model, name, inputs, np.arange(len(labels)), cfg["batch"])
                frozen_run(folder, name, z, labels, ids, jobs)
        else:
            for j, ((seed, budget), (tr, te)) in enumerate(jobs.items()):
                if (j + i) % world != rank:
                    continue
                path = root / stage / name / f"{seed}_{budget}"
                with task(path, fingerprint) as folder:
                    if folder is None:
                        continue
                    key = uni.family(name)
                    if key not in cache:
                        tokenizer = uni.psrt.PSRTEncoder() if key == "psrt" else None
                        cache[key] = uni.prepare(key, rings, device, psrt_model=tokenizer, tokens=ds.tokens)
                    fit(folder, name, cache[key], labels, tr, te, seed, budget, cfg, device)


def cap_ring(ring, limit):
    """Bound the vertex count for models with a hard limit. No prefix truncation."""
    if len(ring) <= limit:
        return ring
    polygon = Polygon(ring)
    span = np.ptp(ring, axis=0).max()
    # Remove numerical collinearity first. Search only if real corners still exceed the limit.
    low, high = 0., span * 1e-9
    best = polygon.simplify(high, preserve_topology=True)
    if len(best.exterior.coords) > limit + 1:
        low, high = high, span
        best = polygon.simplify(high, preserve_topology=True)
        for _ in range(20):
            mid = (low + high) / 2
            candidate = polygon.simplify(mid, preserve_topology=True)
            if len(candidate.exterior.coords) <= limit + 1:
                high, best = mid, candidate
            else:
                low = mid
    result = np.asarray(best.exterior.coords)[:-1]
    if not 3 <= len(result) <= limit or not best.is_valid or best.area <= 0:
        raise ValueError(f"Cannot simplify a {len(ring)}-vertex exterior to {limit}")
    return result


def city_embeddings(geoms, models, cfg, device):
    rings = open_rings(geoms)
    slots = np.arange(len(rings))
    info = {"vertices": np.array(list(map(len, rings)))}
    vectors = {}
    for key in uni.WIDTH:
        current, tokens = rings, None
        if key in ("di", "psrt"):
            limit = cfg[key + "_limit"]
            current = [cap_ring(r, limit) for r in rings]
            info[key + "_vertices"] = np.array(list(map(len, current)))
        if key == "con":
            tokens = torch.from_numpy(np.stack([sampled_ring(prepare_ring(r))[1] for r in rings]))
        inputs = uni.prepare(key, current, device, psrt_model=models["psrt"], tokens=tokens)
        for name, model in models.items():
            if uni.family(name) == key:
                vectors[name] = uni.predict(model, name, inputs, slots, cfg["batch"])
    return vectors, pd.DataFrame(info)


def city_plan(cfg):
    plan = pd.read_csv(uni.CITY / "query_plan.csv", float_precision="round_trip")
    if (len(plan) != 30000 or plan.city.nunique() != 15 or plan.corpus_id.duplicated().any()
            or not plan.groupby("city").size().eq(2000).all()):
        raise ValueError("Invalid archived city query plan")
    count, size = cfg["city_sizes"]
    return plan[plan.city.isin(plan.city.unique()[:count])].groupby("city").head(size)


def run_city(root, cfg, device, rank, world):
    plan = city_plan(cfg)
    df = pd.read_parquet(cfg["transfer_path"], columns=["source_city", "geometry"])
    models = {name: uni.model_for(name, device) for name in uni.FROZEN if name != "di_raw"}
    models["psrt_mean"] = models["psrt"]
    for i, (city, sub) in enumerate(plan.groupby("city")):
        if i % world != rank:
            continue
        with task(root / "city" / city, object_hash(cfg)) as folder:
            if folder is None:
                continue
            rows = df.loc[sub.corpus_id]
            if not rows.source_city.eq(city).all():
                raise ValueError(f"Unexpected corpus order for {city}")
            geoms = shapely.from_wkb(rows.geometry.to_numpy())
            gallery, counts = city_embeddings(geoms, models, cfg, device)
            counts["transform"] = "clean"
            sizes, results = [counts], []
            for kind in KINDS:
                query = [transformed(g, r, kind) for g, r in zip(geoms, sub.itertuples(index=False))]
                vectors, counts = city_embeddings(query, models, cfg, device)
                counts["transform"] = kind
                sizes.append(counts)
                for name in models:
                    scores = score_pair(gallery[name], vectors[name])
                    scores["corpus_id"] = sub.corpus_id.to_numpy()
                    scores["model"] = name
                    scores["city"] = city
                    scores["transform"] = kind
                    scores["pretrain_seed"] = int(name[-2:]) if name.startswith("con") else (
                        42 if name == "di" else -1)
                    results.append(scores)
            counts = pd.concat(sizes, ignore_index=True)
            counts["corpus_id"] = np.tile(sub.corpus_id.to_numpy(), len(sizes))
            counts.to_parquet(folder / "vertices.parquet", index=False)
            scores = pd.concat(results, ignore_index=True)
            scores.to_parquet(folder / "queries.parquet", index=False)
            city_metrics(scores).to_csv(folder / "metrics.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["all", "frozen", "fit", "city", "summary", "check"])
    parser.add_argument("--out", type=Path, default=Path("runs/unified_shape_v1"))
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    parser.add_argument("--batch", type=int, default=256, help="Maximum examples per forward pass")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--smoke", action="store_true", help="Run small checks under a separate folder")
    args = parser.parse_args()
    if min(args.batch, args.threads) <= 0:
        parser.error("batch and threads must be positive")
    os.chdir(uni.ROOT)
    torch.set_num_threads(args.threads)
    root = args.out / ("smoke" if args.smoke else "full")
    rank, world = int(os.getenv("RANK", "0")), int(os.getenv("WORLD_SIZE", "1"))
    if args.stage == "summary":
        from scripts.summarize_unified_shape import summarize
        if rank == 0:
            summarize(root, require_all=True)
        return
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(int(os.getenv("LOCAL_RANK", "0")))
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
    cfg, plan = uni.protocol(args.smoke, device, args.batch)
    if args.stage == "check":
        ds, _, ids, jobs = uni.yan_inputs(plan, cfg)
        print(f"{len(ds)} Yan, {len(ids)} gallery, {len(jobs)} training sets, {len(city_plan(cfg))} city rows")
        for name in uni.TRAIN:
            model = uni.model_for(name, device, training=True)
            print(name, sum(p.numel() for p in model.parameters()))
        return
    root.mkdir(parents=True, exist_ok=True)
    ensure_file(root / "protocol.json", cfg)
    stages = ["frozen", "fit", "city"] if args.stage == "all" else [args.stage]
    for stage in stages:
        if stage == "city":
            run_city(root, cfg, device, rank, world)
        else:
            run_yan(stage, root, cfg, plan, device, rank, world)
    if world == 1:
        from scripts.summarize_unified_shape import summarize
        summarize(root, require_all=args.stage == "all")
    else:
        print(f"Worker {rank}/{world} complete. Run summary after all workers finish.", flush=True)


if __name__ == "__main__":
    main()

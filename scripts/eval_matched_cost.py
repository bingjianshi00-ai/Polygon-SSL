#!/usr/bin/env python
"""2C / Table 7: matched Yan batches for CPU and GPU inference cost, without training."""
from __future__ import annotations

import argparse
from datetime import datetime
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
DEPS = ROOT / ".venv_polygon_cost"
sys.path.insert(0, str(ROOT))
if DEPS.is_dir():
    sys.path.insert(0, str(DEPS))

import numpy as np
import pandas as pd
import shapely
import torch
from torch import nn

from scripts._sensitivity_utils import file_sha256, write_json

METHODS = ("polygon_ssl", "polygongnn", "cnn1d", "gcn", "fourier")
SEED = 42
GNN_SETTINGS = dict(h_channel=128, input_featuresize=128, localdepth=1, num_interactions=3,
                    finaldepth=3, share="0", batchnorm="True")


def graph_adapter():
    try:
        from scripts import eval_polygongnn as adapter
    except (ImportError, OSError) as exc:
        raise RuntimeError("PolygonGNN dependencies unavailable. See baselines/README.md") from exc
    if Path(adapter.util.__file__).resolve() != ROOT / "baselines/PolyGNN/util.py":
        raise RuntimeError("Wrong PolygonGNN util module")
    return adapter


def load_inputs(n):
    from scripts.eval_city_transfer import LEGACY
    from scripts.eval_local_geometry import yan_pool
    from scripts.prepare_none_finetune_ablation import DEFAULT_MANIFEST, load_paper

    plan, digest = load_paper(DEFAULT_MANIFEST, verify_live=False)
    for path, expected in plan["data_files"].items():
        if file_sha256(path) != expected:
            raise ValueError(f"Unexpected Yan input: {path}")
    ckpt, _, expected = LEGACY["none"]
    if file_sha256(ckpt) != expected:
        raise ValueError("Unexpected boundary-only encoder checkpoint")
    ds, pool = yan_pool(plan)
    ids = np.random.default_rng(SEED).permutation(pool)[:n]
    geoms = [ds.geoms[i] for i in ids]
    if len(set(ids)) != n or any(g.geom_type != "Polygon" or g.interiors or not g.is_valid for g in geoms):
        raise ValueError("Expected distinct corpus rows with simple single-ring geometry")
    info = pd.DataFrame(dict(yan_id=ids, label=ds.labels.numpy()[ids],
                             vertices=[len(g.exterior.coords) - 1 for g in geoms]))
    return geoms, info, dict(checkpoint=ckpt, sha256=expected, plan_hash=digest, data_files=plan["data_files"])


def make_network(name, checkpoint):
    from scripts.eval_deep_baselines import CNN1D, GCN
    if name == "polygon_ssl":
        from polygon_ssl.lightning_modules.classify import load_pretrained_encoder
        enc, _ = load_pretrained_encoder(checkpoint)
        return enc, nn.Linear(enc.d_model, 10)
    if name == "polygongnn":
        pg = graph_adapter()
        enc = pg.Smodel(**GNN_SETTINGS)
        head = pg.MLP(in_channels=enc.h_channel * enc.num_interactions, hidden_channels=enc.h_channel,
                      out_channels=10, num_layers=3, dropout=0.)
        return enc, head
    if name in ("cnn1d", "gcn"):
        enc = CNN1D(10) if name == "cnn1d" else GCN(5, 10)
        head, enc.head = enc.head, nn.Identity()
        return enc, head
    raise ValueError(name)


def build_batch(name, geoms):
    """Start from decoded polygons. Include stacking or PyG collation in CPU preparation."""
    if name == "polygon_ssl":
        from scripts._local_geometry import sampled_ring
        tokens = np.stack([sampled_ring(g.exterior.coords)[1] for g in geoms])
        return torch.from_numpy(tokens), torch.zeros((len(geoms), 6))
    if name == "polygongnn":
        from scripts.eval_polygongnn import build_graph
        from torch_geometric.data import Batch
        batch = Batch.from_data_list([build_graph(g, 0) for g in geoms])
        return (batch["vertices"].pos, batch["vertices"].batch,
                batch["vertices", "inside", "vertices"].edge_index,
                batch["vertices", "apart", "vertices"].edge_index)
    if name in ("cnn1d", "gcn"):
        from scripts.eval_deep_baselines import resample_ring, node_features
        coords = [resample_ring(g, 64) for g in geoms]
        x = [node_features(c) for c in coords] if name == "gcn" else coords
        return (torch.from_numpy(np.stack(x)),)
    if name == "fourier":
        from scripts.eval_classic_shape_baselines import fourier_descriptor
        return np.stack([fourier_descriptor(g, 128, 16) for g in geoms])
    raise ValueError(name)


def to_device(tensors, device):
    return tuple(x.to(device) for x in tensors)


def triplets(tensors):
    from scripts.eval_polygongnn import util
    pos, _, inside, apart = tensors
    e2, _, jk, ij = util.triplets(torch.cat((inside, apart), 1), pos.shape[0])
    return e2, jk, ij


def graph_embedding(enc, tensors, indices):
    """Same Smodel + add pooling as the official adapter, without training loss or logits."""
    from scripts.eval_polygongnn import global_add_pool
    pos, batch, inside, apart = tensors
    x = pos.new_zeros((len(pos), enc.input_featuresize))
    out = enc(x, pos, [inside, apart], *indices, batch, inside.shape[1], True)
    return global_add_pool(torch.cat(out, dim=1), batch).clamp(max=1e6)


def forward_fn(name, enc, device):
    if name == "polygon_ssl":
        return lambda x: enc.embed(*x)
    if name == "polygongnn":
        return lambda x: graph_embedding(enc, x, triplets(x))
    if name == "cnn1d":
        return lambda x: enc(*x)
    if name == "gcn":
        from scripts.eval_deep_baselines import cyclic_norm_adj
        adj = cyclic_norm_adj(64).to(device)
        return lambda x: enc(x[0], adj)
    raise ValueError(name)


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def time_batches(name, stage, device, fn, batches, size, warmup, passes):
    """Use identical full batches in each timed pass. Synchronize at batch boundaries."""
    for i in range(warmup):
        fn(batches[i % len(batches)])
    sync(device)
    rows = []
    for repeat in range(passes):
        for i, batch in enumerate(batches):
            sync(device)
            start = perf_counter()
            result = fn(batch)
            sync(device)
            duration = perf_counter() - start
            del result
            rows.append(dict(model=name, stage=stage, device=device, repeat=repeat, batch=i,
                             n=size, elapsed_s=duration, ms_per_polygon=1e3*duration/size))
    return rows


def summarize(samples):
    frame = pd.DataFrame(samples)
    if frame.empty or not np.isfinite(frame.elapsed_s).all() or (frame.elapsed_s <= 0).any():
        raise ValueError("Empty or invalid timings")
    summary = frame.groupby(["model", "device", "stage"], as_index=False).agg(
        batches=("n", "size"), timed_polygons=("n", "sum"), seconds=("elapsed_s", "sum"),
        median_ms=("ms_per_polygon", "median"), p95_ms=("ms_per_polygon", lambda x: x.quantile(.95)))
    summary["ms_per_polygon"] = 1000*summary.seconds/summary.timed_polygons
    summary["polygons_per_sec"] = summary.timed_polygons/summary.seconds
    return summary


def hardware(devices):
    cpu = platform.processor()
    if Path("/proc/cpuinfo").exists():
        cpu = next((s.split(":", 1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                    if s.startswith("model name")), cpu)
    info = dict(cpu=cpu, platform=platform.platform(), cuda_visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"))
    if "cuda" in devices:
        info["gpu"] = torch.cuda.get_device_name()
        try:
            info["gpu_snapshot"] = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,name,memory.used,utilization.gpu,driver_version",
                 "--format=csv"], text=True, timeout=8).splitlines()
        except (OSError, subprocess.SubprocessError):
            info["gpu_snapshot"] = None
    return info


def inspect_graphs(geoms, info, batch_size):
    """Count directed visibility edges and non-backtracking triplets per raw polygon."""
    edges, counts = [], []
    for i in range(0, len(geoms), batch_size):
        tensors = build_batch("polygongnn", geoms[i:i+batch_size])
        _, batch, inside, _ = tensors
        e2, _, _ = triplets(tensors)
        edges.extend(torch.bincount(batch[inside[0]], minlength=batch_size).tolist())
        counts.extend(torch.bincount(batch[e2[0]], minlength=batch_size).tolist())
    info["inside_edges"] = edges
    info["triplets"] = counts
    if min(counts) <= 0:
        raise ValueError("Empty visibility triplets")
    return info


def count(model):
    return sum(p.numel() for p in model.parameters())


def validate_output(result, n):
    if (result.ndim != 2 or result.shape[0] != n or not torch.isfinite(result).all()):
        raise ValueError("Invalid model output")


@torch.no_grad()
def benchmark(name, raw, checkpoint, args):
    size = args.batch_size
    def prepare(group):
        return build_batch(name, group)

    if name == "fourier":
        features = prepare(raw[0])
        if not np.isfinite(features).all():
            raise ValueError("Non-finite Fourier features")
        rows = [] if args.check_only else time_batches(
            name, "end_to_end", "cpu", prepare, raw, size, args.warmup, args.pipeline_repeats)
        return rows, dict(model=name, encoder=0, classifier=0, total=0, embedding_dim=features.shape[1])

    enc, head = make_network(name, checkpoint)
    enc.eval().requires_grad_(False)
    head.eval().requires_grad_(False)
    cpu_batches = [prepare(x) for x in raw]
    rows = []
    if not args.check_only:
        rows += time_batches(name, "preprocess", "cpu", prepare, raw, size, args.warmup, args.pipeline_repeats)

    for device in args.devices:
        enc.to(device)
        head.to(device)
        forward = forward_fn(name, enc, device)
        ready = [to_device(tensors, device) for tensors in cpu_batches]
        z = forward(ready[0])
        validate_output(z, size)
        validate_output(head(z), size)
        if args.check_only:
            continue
        print(f"  {device} | forward and end-to-end", flush=True)
        rows += time_batches(name, "forward", device, forward, ready, size, args.warmup, args.repeats)
        rows += time_batches(name, "forward_head", device, lambda x: head(forward(x)),
                             ready, size, args.warmup, args.repeats)
        if name == "polygongnn":
            cached = [(x, triplets(x)) for x in ready]
            rows += time_batches(name, "triplets", device, triplets, ready, size, args.warmup, args.repeats)
            rows += time_batches(name, "cached_forward", device, lambda pair: graph_embedding(enc, *pair),
                                 cached, size, args.warmup, args.repeats)
            del cached
        rows += time_batches(name, "end_to_end", device, lambda x: forward(to_device(prepare(x), device)),
                             raw, size, args.warmup, args.pipeline_repeats)
    params = dict(model=name, encoder=count(enc), classifier=count(head), total=count(enc)+count(head),
                  embedding_dim=z.shape[1])
    return rows, params


def run(args, out):
    from importlib.metadata import version
    graph_adapter()
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    if "cuda" in args.devices:
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
    n = 32 if args.smoke else 1024
    geoms, info, meta = load_inputs(n)
    raw = [geoms[i:i+args.batch_size] for i in range(0, n, args.batch_size)]
    sources = ["scripts/eval_matched_cost.py", "scripts/eval_polygongnn.py",
               "scripts/eval_deep_baselines.py", "scripts/eval_classic_shape_baselines.py",
               "scripts/_local_geometry.py", "scripts/eval_local_geometry.py", "scripts/eval_city_transfer.py",
               "baselines/PolyGNN/model_new.py", "baselines/PolyGNN/util.py", "polygon_ssl/tokenizer/features.py",
               "polygon_ssl/tokenizer/resample.py", "polygon_ssl/models/encoder.py", "polygon_ssl/models/cyclic_transformer.py"]
    versions = {p: version(p) for p in ("torch", "torchvision", "torch-geometric", "torch-scatter",
                                       "torch-sparse", "shapely", "numpy", "pandas")}
    write_json(out / "run.json", dict(**meta, sample_seed=SEED, n=n, devices=args.devices,
               hardware=hardware(args.devices), versions=versions, cuda=torch.version.cuda,
               batch_size=args.batch_size, warmup_batches=args.warmup, passes=args.repeats,
               pipeline_passes=args.pipeline_repeats, cpu_threads=args.threads, precision="FP32",
               methods=METHODS, polygon_gnn=GNN_SETTINGS, smoke=args.smoke, check_only=args.check_only,
               sources={s: file_sha256(s) for s in sources}))
    print(f"Preparing {n} Yan geometries, batch={args.batch_size}, {args.devices}", flush=True)
    info["batch"] = np.arange(n) // args.batch_size
    inspect_graphs(geoms, info, args.batch_size).to_csv(out / "objects.csv", index=False)
    print(info[["vertices", "inside_edges", "triplets"]].describe().round(2).to_string(), flush=True)
    timings, parameters = [], []
    for i, name in enumerate(METHODS, 1):
        print(f"[{i}/{len(METHODS)}] {name}", flush=True)
        samples, params = benchmark(name, raw, meta["checkpoint"], args)
        parameters.append(params)
        pd.DataFrame(parameters).to_csv(out / "parameters.csv", index=False)
        if args.check_only:
            continue
        timings.extend(samples)
        pd.DataFrame(timings).to_csv(out / "batch_timings.csv", index=False)
    if args.check_only:
        return
    table = summarize(timings)
    table.to_csv(out / "summary.csv", index=False)
    main = table[(table.stage == "forward") | (table.model == "fourier")].copy()
    cols = ["ms_per_polygon", "polygons_per_sec"]
    report = main.pivot(index="model", columns="device", values=cols)
    report.columns = [f"{dev}_{metric}" for metric, dev in report.columns]
    report = pd.DataFrame(parameters).set_index("model").join(report)
    report.to_csv(out / "table7.csv")
    print(report.round(5).to_string(), flush=True)
    write_json(out / "hardware_end.json", hardware(args.devices))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--devices", nargs="+", choices=["cpu", "cuda"], default=["cpu", "cuda"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=256, help="Must divide the 1024-polygon sample")
    ap.add_argument("--warmup", type=int, default=5, help="Untimed batches per stage")
    ap.add_argument("--repeats", type=int, default=10, help="Passes over all batches for model timing")
    ap.add_argument("--pipeline-repeats", type=int, default=3, help="Passes for CPU prep and end-to-end")
    ap.add_argument("--out", type=Path)
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument("--check-only", action="store_true", help="Inspect all graphs and check a batch per model")
    modes.add_argument("--smoke", action="store_true", help="32 rows, batches of 16, one pass")
    args = ap.parse_args()
    if args.smoke:
        args.batch_size = 16
        args.warmup = args.repeats = args.pipeline_repeats = 1
    if min(args.batch_size, args.threads, args.warmup, args.repeats, args.pipeline_repeats) < 1 or 1024 % args.batch_size:
        ap.error("Use positive arguments and a batch size dividing 1024")
    if len(set(args.devices)) != len(args.devices):
        ap.error("Duplicate devices")
    if "cuda" in args.devices and not torch.cuda.is_available():
        ap.error("CUDA unavailable. Use --devices cpu for a CPU-only run.")
    os.chdir(ROOT)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    mode = "check" if args.check_only else "smoke" if args.smoke else "run"
    out = args.out or Path("runs/matched_cost_v1") / f"{mode}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("MPLCONFIGDIR", str(out.resolve() / ".mpl"))
    print(f"{mode} | {out.resolve()}", flush=True)
    run(args, out)
    write_json(out / "SUCCESS.json", dict(mode=mode, devices=args.devices, smoke=args.smoke, check_only=args.check_only))
    print("Complete:", out.resolve())


if __name__ == "__main__":
    main()

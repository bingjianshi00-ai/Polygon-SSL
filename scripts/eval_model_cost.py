#!/usr/bin/env python
"""Parameter count and inference latency/throughput for Polygon-SSL vs baselines.

Reports, for the encoder actually used downstream (frozen) and for the
end-to-end deep baselines, the trainable parameter count and the wall-clock
forward-pass cost at N=64 boundary points, on GPU and CPU. The classic Fourier
descriptor is included as a zero-parameter, closed-form reference (its cost is
the FFT pipeline, timed on CPU).

Writes only to runs/ijgis_next/model_cost/.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from polygon_ssl.lightning_modules.classify import load_pretrained_encoder
from scripts.eval_classic_shape_baselines import fourier_descriptor
from scripts.eval_deep_baselines import CNN1D, GCN, cyclic_norm_adj

CKPT = "runs/pretrain_5gpu/step0078000-val1.9561.ckpt"


def n_params(m: torch.nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


@torch.no_grad()
def time_torch(forward, *, device, batch, repeats, warmup) -> float:
    """Return ms per polygon (forward pass), averaged over `repeats` batches."""
    for _ in range(warmup):
        forward()
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(repeats):
        forward()
    if device == "cuda":
        torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / repeats
    return dt / batch * 1e3


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--out-dir", default="runs/ijgis_next/model_cost")
    ap.add_argument("--n-points", type=int, default=None, help="defaults to checkpoint N")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--repeats", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    encoder, hp = load_pretrained_encoder(args.ckpt)
    N, B = hp.get("n_points", 64), args.batch
    if args.n_points is not None and args.n_points != N:
        ap.error("--n-points must match checkpoint architecture")
    d_in = hp.get("d_in", 4)

    models = {}  # name -> (module, forward_builder(device))
    encoder_params = n_params(encoder)
    cnn = CNN1D(10)
    gcn = GCN(5, 10)

    rows = []
    for device in (["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]):
        enc = encoder.to(device).eval()
        tokens = torch.randn(B, N, d_in, device=device)
        gfeat = torch.randn(B, hp.get("g_in", 6), device=device)
        coords = torch.randn(B, N, 2, device=device)
        node_f = torch.randn(B, N, 5, device=device)
        adj = cyclic_norm_adj(N).to(device)
        c = cnn.to(device).eval()
        g = gcn.to(device).eval()

        specs = [
            ("Polygon-SSL (encoder)", encoder_params, lambda: enc.embed(tokens, gfeat)),
            ("1D-CNN (van 't Veer 2018)", n_params(cnn), lambda: c(coords)),
            ("GCN (GCAE, Yan 2021)", n_params(gcn), lambda: g(node_f, adj)),
        ]
        for name, params, fwd in specs:
            ms = time_torch(fwd, device=device, batch=B, repeats=args.repeats, warmup=args.warmup)
            rows.append({"model": name, "params": params, "params_M": round(params / 1e6, 3),
                         "device": device, "ms_per_polygon": round(ms, 5),
                         "polygons_per_sec": round(1e3 / ms, 1)})
            print(f"{device:4s} {name:30s} {params/1e6:6.3f}M  {ms:.4f} ms/poly  {1e3/ms:8.1f}/s")

    # Classic Fourier descriptor: closed form, CPU only, timed per polygon.
    from shapely.geometry import Polygon
    rng = np.random.default_rng(0)
    polys = []
    for _ in range(64):
        ang = np.sort(rng.uniform(0, 2 * np.pi, 20))
        r = rng.uniform(0.5, 1.0, 20)
        polys.append(Polygon(np.c_[r * np.cos(ang), r * np.sin(ang)]).buffer(0))
    polys = [p for p in polys if p.geom_type == "Polygon"]
    for _ in range(5):
        [fourier_descriptor(p) for p in polys]
    t0 = time.perf_counter()
    for _ in range(args.repeats):
        [fourier_descriptor(p) for p in polys]
    ms = (time.perf_counter() - t0) / args.repeats / len(polys) * 1e3
    rows.append({"model": "Fourier descriptor (classic)", "params": 0, "params_M": 0.0,
                 "device": "cpu", "ms_per_polygon": round(ms, 5),
                 "polygons_per_sec": round(1e3 / ms, 1)})
    print(f"cpu  {'Fourier descriptor (classic)':30s} {0.0:6.3f}M  {ms:.4f} ms/poly  {1e3/ms:8.1f}/s")

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "model_cost.csv", index=False)
    (out_dir / "model_cost.md").write_text(df.to_markdown(index=False) + "\n", encoding="utf-8")
    print(f"\nwrote {out_dir/'model_cost.md'}")


if __name__ == "__main__":
    main()

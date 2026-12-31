"""Train on synthetic footprints, reload the checkpoint and embed two polygons.

Run from the project root with python examples/quickstart.py.
No external dataset, GPU or downloaded checkpoint is needed.
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from shapely.geometry import Polygon
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from polygon_ssl.lightning_modules.classify import load_pretrained_encoder
from polygon_ssl.tokenizer import PolygonTokenizer, TokenizerConfig


def footprints():
    rng = np.random.default_rng(42)
    for _ in range(64):
        width, height = rng.uniform(6, 30, size=2)
        x, y = rng.uniform(0.2, 0.8, size=2) * (width, height)
        yield Polygon([(0, 0), (width, 0), (width, y), (x, y), (x, height), (0, height)])


def embed(checkpoint, polygons):
    encoder, hparams = load_pretrained_encoder(str(checkpoint))
    tokenizer = PolygonTokenizer(TokenizerConfig(**hparams["tokenizer_config"]))
    boundary, descriptors = zip(*(tokenizer(polygon) for polygon in polygons))
    tokens = torch.from_numpy(np.stack(boundary))
    global_features = torch.from_numpy(np.stack(descriptors))
    return encoder.eval().embed(tokens, global_features)


def main():
    torch.set_num_threads(1)
    with TemporaryDirectory(prefix="polygon-ssl-") as tmp:
        folder = Path(tmp)
        corpus = folder / "footprints.parquet"
        polygons = list(footprints())
        pq.write_table(pa.table({"geometry": [g.wkb for g in polygons]}), corpus)
        config = yaml.safe_load((ROOT / "configs/pretrain_smoke.yaml").read_text(encoding="utf-8"))
        config.update(accelerator="cpu", precision="32-true", run_dir=str(folder / "model"))
        config["data"].update(parquet_path=str(corpus), batch_size=8, num_workers=0, val_fraction=0.125)
        config["model"].update(n_layers=2, d_ff=512)
        path = folder / "train.yaml"
        path.write_text(yaml.safe_dump(config), encoding="utf-8")
        subprocess.run(
            [sys.executable, "scripts/pretrain.py", "--config", str(path)],
            cwd=ROOT, check=True, env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        )
        vectors = embed(folder / "model/last.ckpt", polygons[:2])
        if vectors.shape != (2, 256) or not torch.isfinite(vectors).all():
            raise RuntimeError("Unexpected encoder output")
        print(f"Embeddings: {tuple(vectors.shape)} | all finite")


if __name__ == "__main__":
    main()

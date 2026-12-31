"""Yan data, gallery and boundary-only encoder for unified shape evaluation."""
from pathlib import Path

import numpy as np

from polygon_ssl.data.shape_cls import YanShapeDataset
from polygon_ssl.lightning_modules.classify import load_pretrained_encoder
from polygon_ssl.tokenizer import TokenizerConfig

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/ablation_none80_finetune_v1"
SHP = ROOT / "data/downstream/building_shapes/data/test_5010.shp"


def yan():
    ds = YanShapeDataset(str(SHP), TokenizerConfig(global_mode="none"))
    if len(ds) != 4994:
        raise ValueError("The unified evaluation expects 4,994 retained Yan polygons")
    return ds


def gallery(ds):
    return np.sort(np.random.default_rng(42).choice(len(ds), 3000, replace=False))


def load(seed=42):
    path = RUN / f"pretrain/contrast_clean/seed{seed}/step0080000.ckpt"
    encoder, _ = load_pretrained_encoder(str(path))
    return encoder.eval()

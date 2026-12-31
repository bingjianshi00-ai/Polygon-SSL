"""Yan et al. (IJGIS 2021) building shape classification dataset.

10 template classes E/F/H/I/L/O/T/U/Y/Z, 500 buildings each, shipped as
shapefiles (data/downstream/building_shapes/data/test_5010.shp). The original
protocol is unsupervised; for supervised probing we define a stratified
60/20/20 split with a fixed seed, persisted to JSON so every experiment uses
identical indices.
"""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import torch
from torch.utils.data import Dataset

from polygon_ssl.tokenizer.tokenizer import PolygonTokenizer, TokenizerConfig

SHAPE_CLASSES = list("EFHILOTUYZ")
_CLASS_TO_IDX = {c: i for i, c in enumerate(SHAPE_CLASSES)}


class YanShapeDataset(Dataset):
    """Pre-tokenizes the whole shapefile once (≈5k polygons, a few seconds)."""

    def __init__(
        self,
        shp_path: str,
        tokenizer_config: TokenizerConfig | None = None,
        drop_invalid: bool = True,
        drop_templates: bool = True,
    ):
        gdf = gpd.read_file(shp_path)
        if drop_invalid and "valid" in gdf.columns:
            gdf = gdf[gdf["valid"] == 1]
        if drop_templates and "isT" in gdf.columns:
            gdf = gdf[gdf["isT"] != 1]
        gdf = gdf[gdf["name"].isin(_CLASS_TO_IDX)].reset_index(drop=True)

        tokenizer = PolygonTokenizer(tokenizer_config)
        tokens, gfeats, labels, geoms = [], [], [], []
        for geom, name in zip(gdf.geometry, gdf["name"]):
            if geom.geom_type == "MultiPolygon":
                geom = max(geom.geoms, key=lambda g: g.area)
            try:
                t, g = tokenizer(geom)
            except ValueError:
                continue
            tokens.append(t)
            gfeats.append(g)
            labels.append(_CLASS_TO_IDX[name])
            geoms.append(geom)
        self.tokens = torch.from_numpy(np.stack(tokens))
        self.gfeats = torch.from_numpy(np.stack(gfeats))
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.geoms = geoms  # kept for retrieval/invariance evaluation

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "tokens": self.tokens[idx],
            "global": self.gfeats[idx],
            "label": self.labels[idx],
        }


def stratified_split(
    labels: np.ndarray,
    ratios: tuple[float, float, float] = (0.6, 0.2, 0.2),
    seed: int = 42,
    cache_path: str | None = None,
) -> dict[str, np.ndarray]:
    """Per-class shuffled 60/20/20 split; cached to JSON for reproducibility."""
    if cache_path is not None and Path(cache_path).exists():
        with open(cache_path) as f:
            cached = json.load(f)
        return {k: np.asarray(v, dtype=np.int64) for k, v in cached.items()}

    rng = np.random.default_rng(seed)
    splits: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    for cls in np.unique(labels):
        idx = np.where(labels == cls)[0]
        rng.shuffle(idx)
        n_train = round(len(idx) * ratios[0])
        n_val = round(len(idx) * ratios[1])
        splits["train"].extend(idx[:n_train].tolist())
        splits["val"].extend(idx[n_train : n_train + n_val].tolist())
        splits["test"].extend(idx[n_train + n_val :].tolist())

    out = {k: np.sort(np.asarray(v, dtype=np.int64)) for k, v in splits.items()}
    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "w") as f:
            json.dump({k: v.tolist() for k, v in out.items()}, f)
    return out


def subsample_per_class(
    train_idx: np.ndarray, labels: np.ndarray, per_class: int, seed: int = 42
) -> np.ndarray:
    """Label-efficiency experiments: keep `per_class` training samples per class."""
    rng = np.random.default_rng(seed)
    kept = []
    for cls in np.unique(labels[train_idx]):
        pool = train_idx[labels[train_idx] == cls]
        rng.shuffle(pool)
        kept.extend(pool[:per_class].tolist())
    return np.sort(np.asarray(kept, dtype=np.int64))

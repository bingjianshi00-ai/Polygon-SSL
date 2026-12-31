"""Pretraining dataset: parquet of building footprints -> two augmented token views.

View augmentations deliberately exclude rotation/scaling — the intrinsic
(l, theta) representation is already invariant to them, which is exactly the
ablation contrast against coordinate-input baselines. The views differ by:
  * random cyclic shift of the token start (start-point ambiguity),
  * Douglas-Peucker simplification with random tolerance,
  * small vertex jitter (relative to sqrt(area)).
"""

from __future__ import annotations

import numpy as np
import pyarrow.parquet as pq
import shapely
import torch
from shapely.geometry import Polygon
from torch.utils.data import Dataset, get_worker_info

from polygon_ssl.tokenizer.features import ring_centroid_area
from polygon_ssl.tokenizer.resample import prepare_ring
from polygon_ssl.tokenizer.tokenizer import PolygonTokenizer, TokenizerConfig


class PolygonViewAugment:
    def __init__(
        self,
        p_simplify: float = 0.8,
        simplify_max: float = 0.03,
        p_jitter: float = 0.5,
        jitter_max: float = 0.01,
    ):
        self.p_simplify = p_simplify
        self.simplify_max = simplify_max
        self.p_jitter = p_jitter
        self.jitter_max = jitter_max

    def __call__(self, ring: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        _, area = ring_centroid_area(ring)
        scale = float(np.sqrt(max(abs(area), 1e-12)))
        out = ring
        if rng.random() < self.p_simplify:
            tol = rng.uniform(0.0, self.simplify_max) * scale
            simplified = Polygon(out).simplify(tol, preserve_topology=True)
            if simplified.geom_type == "Polygon" and not simplified.is_empty:
                cand = np.asarray(simplified.exterior.coords, dtype=np.float64)
                if len(cand) >= 4:  # closed ring with >= 3 distinct vertices
                    out = cand[:-1]
        if rng.random() < self.p_jitter:
            sigma = rng.uniform(0.0, self.jitter_max) * scale
            jittered = out + rng.normal(0.0, sigma, size=out.shape)
            if Polygon(jittered).is_valid:
                out = jittered
        return out


class PretrainPolygonDataset(Dataset):
    """Reads a parquet file with a WKB geometry column (one building per row)."""

    def __init__(
        self,
        parquet_path: str,
        tokenizer_config: TokenizerConfig | None = None,
        wkb_column: str = "geometry",
        augment: bool = True,
    ):
        table = pq.read_table(parquet_path, columns=[wkb_column])
        self.wkb: list[bytes] = table.column(0).to_pylist()
        self.tokenizer = PolygonTokenizer(tokenizer_config)
        self.augment = PolygonViewAugment() if augment else None
        self._rng: np.random.Generator | None = None

    def __len__(self) -> int:
        return len(self.wkb)

    @property
    def rng(self) -> np.random.Generator:
        if self._rng is None:
            info = get_worker_info()
            seed = (torch.initial_seed() + (info.id if info else 0)) % (2**32)
            self._rng = np.random.default_rng(seed)
        return self._rng

    def _view(self, ring: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        if self.augment is not None:
            ring = self.augment(ring, self.rng)
        tokens, gfeat = self.tokenizer(ring)
        if self.augment is not None:
            shift = int(self.rng.integers(0, len(tokens)))
            tokens = np.roll(tokens, shift, axis=0)
        return torch.from_numpy(np.ascontiguousarray(tokens)), torch.from_numpy(gfeat)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        geom = shapely.from_wkb(self.wkb[idx])
        if geom.geom_type == "MultiPolygon":  # largest part; rings handled in v2
            geom = max(geom.geoms, key=lambda g: g.area)
        ring = prepare_ring(np.asarray(geom.exterior.coords, dtype=np.float64))
        tokens_a, g_a = self._view(ring)
        tokens_b, g_b = self._view(ring)
        return {
            "tokens_a": tokens_a,
            "global_a": g_a,
            "tokens_b": tokens_b,
            "global_b": g_b,
        }

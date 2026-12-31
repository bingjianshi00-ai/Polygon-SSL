"""Polygon -> (boundary tokens, global descriptor) tokenizer."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from shapely.geometry import Polygon

from polygon_ssl.tokenizer.features import boundary_tokens, global_descriptors
from polygon_ssl.tokenizer.resample import corner_preserving_resample, equal_arclength_resample, prepare_ring


@dataclass
class TokenizerConfig:
    n_points: int = 64
    corner_deg: float = 30.0
    use_radius: bool = True
    global_mode: str = "full"  # full | no_area | none
    resample_mode: str = "corner_preserving"  # corner_preserving | equal_arclength

    @property
    def d_in(self) -> int:
        return 4 if self.use_radius else 3

    @property
    def g_in(self) -> int:
        return 6


class PolygonTokenizer:
    """Maps a simple polygon (exterior ring only) to model input arrays.

    Returns
    -------
    tokens : float32 (n_points, d_in)
    gfeat  : float32 (6,)
    """

    def __init__(self, config: TokenizerConfig | None = None):
        self.config = config or TokenizerConfig()
        if self.config.global_mode not in {"full", "no_area", "none"}:
            raise ValueError(f"unknown global_mode: {self.config.global_mode}")
        if self.config.resample_mode not in {"corner_preserving", "equal_arclength"}:
            raise ValueError(f"unknown resample_mode: {self.config.resample_mode}")

    def sample_boundary(self, ring) -> np.ndarray:
        """Shared by tokenization and reconstruction diagnostics."""
        sampler = (corner_preserving_resample if self.config.resample_mode == "corner_preserving"
                   else equal_arclength_resample)
        return sampler(ring, n_points=self.config.n_points, corner_deg=self.config.corner_deg)

    def __call__(self, geom) -> tuple[np.ndarray, np.ndarray]:
        if isinstance(geom, Polygon):
            ring = np.asarray(geom.exterior.coords, dtype=np.float64)
            poly = geom
        else:
            ring = np.asarray(geom, dtype=np.float64)
            poly = Polygon(prepare_ring(ring))
        n_raw = len(prepare_ring(ring))
        pts = self.sample_boundary(ring)
        tokens = boundary_tokens(pts, use_radius=self.config.use_radius)
        gfeat = global_descriptors(poly, n_raw_vertices=n_raw)
        if self.config.global_mode == "no_area":
            gfeat = gfeat.copy()
            gfeat[0] = 0.0
        elif self.config.global_mode == "none":
            gfeat = np.zeros_like(gfeat)
        return tokens, gfeat

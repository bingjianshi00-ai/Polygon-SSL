"""Unit tests for the tokenizer's invariance claims (discrete Proposition 1).

Boundary tokens must be:
  * exactly invariant to translation / rotation / uniform scaling,
  * invariant (up to cyclic shift) to the input ring's starting vertex,
  * invariant to re-parameterization (inserting collinear vertices).
Global descriptors must be similarity-invariant except log_area (the
controlled scale leak) and log_vertex_count (parameterization-dependent).
"""

import numpy as np
import pytest
from shapely.geometry import Polygon

from polygon_ssl.tokenizer.features import boundary_tokens, global_descriptors
from polygon_ssl.tokenizer.resample import corner_preserving_resample, turning_angles, prepare_ring
from polygon_ssl.tokenizer.tokenizer import PolygonTokenizer

L_SHAPE = np.array([[0, 0], [4, 0], [4, 1.5], [1.5, 1.5], [1.5, 3], [0, 3]], dtype=float)
RECTANGLE = np.array([[0, 0], [5, 0], [5, 2], [0, 2]], dtype=float)
T_SHAPE = np.array(
    [[0, 3], [5, 3], [5, 4], [3.2, 4], [3.2, 8], [1.8, 8], [1.8, 4], [0, 4]], dtype=float
)


def star_polygon(seed: int = 0, n: int = 17) -> np.ndarray:
    """Random star-shaped simple polygon (generic, no symmetry ties)."""
    rng = np.random.default_rng(seed)
    ang = np.sort(rng.uniform(0, 2 * np.pi, n))
    rad = rng.uniform(1.0, 3.0, n)
    return np.stack([rad * np.cos(ang), rad * np.sin(ang)], axis=1)


SHAPES = {
    "L": L_SHAPE,
    "rect": RECTANGLE,
    "T": T_SHAPE,
    "star": star_polygon(),
}


def tokens_of(ring: np.ndarray, n_points: int = 64) -> np.ndarray:
    return boundary_tokens(corner_preserving_resample(ring, n_points=n_points))


def cyclic_max_diff(a: np.ndarray, b: np.ndarray) -> float:
    """Min over cyclic shifts of the max abs difference between token arrays."""
    assert a.shape == b.shape
    best = np.inf
    for k in range(len(a)):
        best = min(best, float(np.abs(a - np.roll(b, k, axis=0)).max()))
    return best


def similarity_transform(ring: np.ndarray, angle: float, scale: float, t: np.ndarray) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, -s], [s, c]])
    return scale * ring @ rot.T + t


@pytest.mark.parametrize("name", SHAPES)
class TestBoundaryTokenInvariance:
    def test_similarity_transform(self, name):
        ring = SHAPES[name]
        transformed = similarity_transform(ring, angle=0.7137, scale=3.3, t=np.array([12.0, -7.0]))
        assert cyclic_max_diff(tokens_of(ring), tokens_of(transformed)) < 1e-6

    def test_start_vertex_roll(self, name):
        ring = SHAPES[name]
        for k in (1, len(ring) // 2, len(ring) - 1):
            assert cyclic_max_diff(tokens_of(ring), tokens_of(np.roll(ring, k, axis=0))) < 1e-6

    def test_reparameterization(self, name):
        ring = SHAPES[name]
        densified = Polygon(ring).segmentize(Polygon(ring).exterior.length / 199.0)
        dense_ring = np.asarray(densified.exterior.coords)[:-1]
        assert len(dense_ring) > len(ring)
        assert cyclic_max_diff(tokens_of(ring), tokens_of(dense_ring)) < 1e-6

    def test_feature_identities(self, name):
        t = tokens_of(SHAPES[name])
        # arclength fractions partition the perimeter
        assert abs(t[:, 0].sum() - 1.0) < 1e-6
        # sin/cos lie on the unit circle
        assert np.abs(t[:, 1] ** 2 + t[:, 2] ** 2 - 1.0).max() < 1e-6


@pytest.mark.parametrize("name", SHAPES)
def test_turning_angles_sum_to_2pi(name):
    pts = corner_preserving_resample(SHAPES[name], n_points=64)
    assert abs(turning_angles(pts).sum() - 2 * np.pi) < 1e-6


def test_resample_counts_and_orientation():
    for n in (32, 64, 128):
        pts = corner_preserving_resample(L_SHAPE, n_points=n)
        assert pts.shape == (n, 2)
    cw = L_SHAPE[::-1]  # clockwise input is normalized to CCW
    assert cyclic_max_diff(tokens_of(L_SHAPE), tokens_of(cw)) < 1e-6


def test_corner_preservation():
    """Every sharp corner of the L-shape must appear verbatim among samples."""
    pts = corner_preserving_resample(L_SHAPE, n_points=64)
    for corner in L_SHAPE:
        assert np.min(np.linalg.norm(pts - corner, axis=1)) < 1e-9


class TestGlobalDescriptors:
    def test_rotation_translation_invariant(self):
        a = global_descriptors(Polygon(L_SHAPE))
        ring = similarity_transform(L_SHAPE, angle=1.234, scale=1.0, t=np.array([5.0, 9.0]))
        b = global_descriptors(Polygon(ring))
        np.testing.assert_allclose(a, b, atol=1e-5)

    def test_scale_changes_only_log_area(self):
        a = global_descriptors(Polygon(L_SHAPE))
        b = global_descriptors(Polygon(L_SHAPE * 4.0))
        np.testing.assert_allclose(a[1:], b[1:], atol=1e-5)
        assert abs((b[0] - a[0]) - 2 * np.log(4.0)) < 1e-5  # log(s^2 A) = log A + 2 log s


def test_tokenizer_end_to_end():
    tok = PolygonTokenizer()
    tokens, gfeat = tok(Polygon(T_SHAPE))
    assert tokens.shape == (64, 4) and tokens.dtype == np.float32
    assert gfeat.shape == (6,) and gfeat.dtype == np.float32


def test_degenerate_ring_rejected():
    with pytest.raises(ValueError):
        prepare_ring(np.array([[0.0, 0.0], [1.0, 1.0]]))

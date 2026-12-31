"""Verified building rows, per-city samples, and historical out-of-fold controls."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from sklearn.metrics import f1_score

from scripts._sensitivity_utils import file_sha256
from scripts.capitals.capitals_repr_comparison import INCOME_ORD, K, MIN_BLDG, SEED, classic_shape_vec
from scripts.eval_city_transfer import LEGACY
from scripts.eval_classic_shape_baselines import fourier_descriptor


SHARED = Path("experiments/mask010_comparison/results/shared/capitals/attempt_0001/buildings.parquet")
HISTORY = Path("experiments/mask010_comparison/results/mask040/capitals/attempt_0001")
DESCRIPTORS = Path("output/audits/ward_representation_comparison/building_descriptors.npz")
META = Path("data/capitals/capitals_meta.csv")
CHECKPOINT, CONFIG, CHECKPOINT_SHA = LEGACY["none"]
FILES = {
    SHARED: "0e2d1df04d545f67826e9373b85bf7df7d1bd94e19ed7a9b55a9956a96beb40c",
    META: "8cfbb8bfbba51d51efafedc30b382fe248cf7b6f6015eb249bb551f671650eb5",
    DESCRIPTORS: "97a8172539728dde184e68e92e0be6bf1aea0a3a5aaf44d8741b66c31ca0f0b5",
    HISTORY / "city_features.npz": "99e87eee016e81f51ce082e65474f11f9af63ed584300d734839202138b6cc0a",
    HISTORY / "predictions.csv": "ce64fb56178202e9e1eb21754471755964968b3920ff3becf9edd0eb61859c46",
    HISTORY / "metrics.csv": "d267f12802b0843eb66ae649a994b6799f7b7356884f5cada3971a0e510abd4e",
    Path(CHECKPOINT): CHECKPOINT_SHA,
    Path(CONFIG): "0a63c4859ea1d3ce9521ad074c67e2cd5190ad4ce4e2f9d29b58b3a633ba9f76",
}
TARGETS = ("region", "climate", "income")
CONTROLS = ("majority", "scale_only")
FOLDS = range(5)
PERCENTILES = [10, 30, 50, 70, 90]


@dataclass
class Cohort:
    buildings: pd.DataFrame
    offsets: np.ndarray             # city i occupies [offsets[i], offsets[i+1])
    pool: np.ndarray                # eligible rows, selected separately within each city
    cities: pd.DataFrame
    scale: np.ndarray
    descriptors: dict[str, np.ndarray]
    controls: pd.DataFrame


def check_files():
    for path, expected in FILES.items():
        if file_sha256(path) != expected:
            raise ValueError(f"Input differs from the verified capitals protocol: {path}")


def load_controls(cities):
    """Recover the existing splits, requiring matching labels and training-fold majorities."""
    old = pd.read_csv(HISTORY / "predictions.csv", dtype={"true": str, "predicted": str})
    old = old[old.representation.isin(CONTROLS)].copy()
    scores = pd.read_csv(HISTORY / "metrics.csv").set_index(["target", "representation", "fold"])
    for target in TARGETS:
        labels = cities[target].dropna()
        classes = np.unique(labels)
        parts = {}
        for name in CONTROLS:
            p = old[(old.target == target) & (old.representation == name)]
            p = p.set_index("capital", verify_integrity=True).sort_index()
            if (not p.index.equals(labels.index) or not p.true.equals(labels)
                    or not p.predicted.isin(classes).all() or set(p.fold) != set(FOLDS)):
                raise ValueError(f"Incompatible historical labels or folds: {target}/{name}")
            parts[name] = p
            for fold in FOLDS:
                held = p.fold == fold
                counts = np.array([(p.true[~held] == c).sum() for c in classes])
                if not counts.all():
                    raise ValueError(f"Missing training class: {target}/{fold}")
                if name == "majority" and not p.predicted[held].eq(classes[counts.argmax()]).all():
                    raise ValueError("Majority prediction differs from the training-fold mode")
                score = f1_score(p.true[held], p.predicted[held], labels=classes,
                                 average="macro", zero_division=0)
                if abs(score - scores.loc[(target, name, fold), "macro_f1"]) > 1e-12:
                    raise ValueError("Historical macro-F1 mismatch")
        if not parts["majority"].fold.equals(parts["scale_only"].fold):
            raise ValueError(f"Controls disagree on city assignments for {target}")
        cities[target+"_fold"] = parts["majority"].fold.reindex(cities.index, fill_value=-1)
    return old


def load_cohort(smoke=False):
    check_files()
    frame = pd.read_parquet(SHARED)
    if len(frame) != 591202 or not frame.source_index.is_unique or not frame.capital.is_monotonic_increasing:
        raise ValueError("Unexpected building identities or order")
    counts = frame.capital.value_counts()
    caps = sorted(counts[counts >= MIN_BLDG].index)
    meta = pd.read_csv(META).set_index("capital", verify_integrity=True).loc[caps]
    cities = pd.DataFrame(index=meta.index)
    cities["region"] = meta.wb_region
    cities["climate"] = meta.koppen_main.where(meta.koppen_main.isin(list("ABCD")))
    cities["income"] = meta.income_group.map(INCOME_ORD).astype(int).astype(str)
    if [cities[t].count() for t in TARGETS] != [196, 172, 196] or counts[caps].sum() != 586038:
        raise ValueError("Unexpected target sizes")
    controls = load_controls(cities)

    groups = frame.groupby("capital", sort=True).indices
    by_city = [groups[c] for c in caps]
    rng = np.random.default_rng(SEED)
    expected = np.stack([rng.choice(idx, 1500, replace=False) for idx in by_city])
    area = frame.logarea.to_numpy()
    with np.load(HISTORY / "city_features.npz") as old:
        np.testing.assert_array_equal(old["capitals"], caps)
        pool = old["vocabulary_object_indices"].reshape(len(caps), 1500)
        np.testing.assert_array_equal(pool, expected)
        scale = old["scale"]
        np.testing.assert_allclose(scale, [np.percentile(area[idx], PERCENTILES) for idx in by_city],
                                   rtol=0, atol=1e-12)
    # Smoke uses the same cities and folds, but all features use the same reduced rows.
    if smoke:
        by_city = [idx[:16] for idx in pool]
        pool = pool[:, :8]
        scale = np.stack([np.percentile(area[idx], PERCENTILES) for idx in by_city])
    selected = np.concatenate(by_city)
    positions = np.full(len(frame), -1, dtype=np.int64)
    positions[selected] = np.arange(len(selected))
    pool = positions[pool]
    cities["n_buildings"] = [len(idx) for idx in by_city]
    offsets = np.r_[0, cities.n_buildings.cumsum().to_numpy()]
    if np.any(pool < offsets[:-1, None]) or np.any(pool >= offsets[1:, None]):
        raise ValueError("Candidate vocabulary rows crossed a city boundary")
    descriptors = {}
    with np.load(DESCRIPTORS) as d:
        np.testing.assert_array_equal(d["caps"], frame.capital.to_numpy())
        np.testing.assert_array_equal(d["logarea"], area)
        for name, width in (("classic", 7), ("fourier", 32)):
            values = d[name][selected]
            if values.shape != (len(selected), width) or not np.isfinite(values).all():
                raise ValueError(f"Invalid {name} cache")
            descriptors[name] = values

    buildings = frame.iloc[selected].reset_index(names="shared_row")
    # Verify descriptor semantics as well as the row-wise city and area keys.
    sample = np.column_stack((offsets[:-1], (offsets[:-1]+offsets[1:])//2, offsets[1:]-1)).ravel()
    geoms = shapely.from_wkb(buildings.geometry.to_numpy()[sample])
    np.testing.assert_allclose(descriptors["classic"][sample], [classic_shape_vec(g) for g in geoms],
                               rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(descriptors["fourier"][sample], [fourier_descriptor(g) for g in geoms],
                               rtol=1e-7, atol=1e-8)
    return Cohort(buildings, offsets, pool, cities, scale, descriptors, controls)

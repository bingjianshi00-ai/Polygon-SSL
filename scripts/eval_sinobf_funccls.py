#!/usr/bin/env python
"""Method-B: building-function classification on SinoBF-1 (real Chinese footprints).

Compares, on the same balanced corpus + fixed stratified split:
  * Polygon-SSL embeddings under three real retrained models (full / no_area / none),
  * classic descriptors (fourier / geom / turning),
using a standardized logistic-regression probe. Because functional classes are
size-correlated, this is the adversarial test for the "log(area) is a shortcut"
finding: if `none` still wins, the boundary-only result generalizes; if `full`
wins, scale is task-relevant here (a clean applicability boundary).

Reports macro-F1, balanced accuracy, accuracy, and per-class F1.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from polygon_ssl.lightning_modules.classify import load_pretrained_encoder
from polygon_ssl.tokenizer.tokenizer import PolygonTokenizer, TokenizerConfig
from scripts.eval_classic_shape_baselines import fourier_descriptor, geom_stats, turning_stats

MODELS = {
    "full": "runs/pretrain_5gpu/step0078000-val1.9561.ckpt",
    "no_area": "runs/pretrain_no_area/step0076000-val2.0466.ckpt",
    "none": "runs/pretrain_global_none/step0078000-val2.0311.ckpt",
}


@torch.no_grad()
def embed(ckpt: str, global_mode: str, geoms, device: str, batch_size: int) -> np.ndarray:
    encoder, hp = load_pretrained_encoder(ckpt)
    encoder.eval().to(device)
    tok = PolygonTokenizer(
        TokenizerConfig(
            n_points=hp.get("n_points", 64),
            use_radius=hp.get("d_in", 4) == 4,
            global_mode=global_mode,
        )
    )
    out = []
    for i in range(0, len(geoms), batch_size):
        feats = [tok(g) for g in geoms[i : i + batch_size]]
        tokens = torch.from_numpy(np.stack([f[0] for f in feats])).to(device)
        gfeat = torch.from_numpy(np.stack([f[1] for f in feats])).to(device)
        z = encoder.embed(tokens, gfeat)
        z = torch.nn.functional.normalize(z, dim=1)
        out.append(z.cpu().numpy().astype(np.float32))
    return np.concatenate(out, axis=0)


def classic_matrix(name: str, geoms) -> np.ndarray:
    fn = {"fourier": fourier_descriptor, "geom": geom_stats, "turning": turning_stats}[name]
    return np.stack([fn(g) for g in geoms]).astype(np.float32)


def stratified_split(labels: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Fresh per-seed 60/20/20 stratified split; returns (train_idx, test_idx)."""
    rng = np.random.default_rng(seed)
    train, test = [], []
    for cls in np.unique(labels):
        idx = np.where(labels == cls)[0]
        rng.shuffle(idx)
        n_tr = int(0.6 * len(idx))
        n_va = int(0.2 * len(idx))
        train += idx[:n_tr].tolist()
        test += idx[n_tr + n_va :].tolist()
    return np.array(train), np.array(test)


def evaluate(x: np.ndarray, labels: np.ndarray, classes: list[str], seeds: list[int]) -> dict:
    macro, balacc, acc, per_cls = [], [], [], []
    for seed in seeds:
        tr, te = stratified_split(labels, seed)
        scaler = StandardScaler().fit(x[tr])
        xs = scaler.transform(x)
        clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0, random_state=seed)
        clf.fit(xs[tr], labels[tr])
        pred = clf.predict(xs[te])
        macro.append(f1_score(labels[te], pred, average="macro"))
        balacc.append(balanced_accuracy_score(labels[te], pred))
        acc.append(accuracy_score(labels[te], pred))
        per_cls.append(f1_score(labels[te], pred, average=None, labels=list(range(len(classes)))))
    per_cls = np.mean(per_cls, axis=0)
    return {
        "macro_f1": float(np.mean(macro)), "macro_f1_std": float(np.std(macro)),
        "balanced_acc": float(np.mean(balacc)), "balanced_acc_std": float(np.std(balacc)),
        "accuracy": float(np.mean(acc)),
        "per_class_f1": {c: round(float(v), 4) for c, v in zip(classes, per_cls)},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", default="data/downstream/sinobf_funccls/sinobf_funccls_corpus.parquet")
    ap.add_argument("--split", default="data/downstream/sinobf_funccls/split_seed42.json")
    ap.add_argument("--out-dir", default="runs/ijgis_next/sinobf_funccls")
    ap.add_argument("--representations", nargs="*",
                    default=["full", "no_area", "none", "fourier", "geom", "turning"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--seeds", nargs="*", type=int, default=[42, 43, 44, 45, 46])
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.corpus)
    meta = json.loads(Path(args.split).read_text())
    classes = meta["classes"]
    labels = df["label_idx"].to_numpy()
    geoms = [shapely.force_2d(shapely.from_wkb(b)) for b in df["geometry"].to_list()]
    print(f"corpus: {len(df)} polygons, {len(classes)} classes; "
          f"chance macro-F1 ~ {1/len(classes):.3f}; seeds={args.seeds}")

    rows = []
    for rep in args.representations:
        print(f"\n=== {rep} ===")
        if rep in MODELS:
            x = embed(MODELS[rep], rep, geoms, args.device, args.batch_size)
        else:
            x = classic_matrix(rep, geoms)
        res = evaluate(x, labels, classes, args.seeds)
        print(f"  macro-F1={res['macro_f1']:.4f}±{res['macro_f1_std']:.4f}  "
              f"bal-acc={res['balanced_acc']:.4f}  acc={res['accuracy']:.4f}")
        print(f"  per-class F1: {res['per_class_f1']}")
        rows.append({
            "representation": rep,
            "dim": int(x.shape[1]),
            "macro_f1": round(res["macro_f1"], 4),
            "macro_f1_std": round(res["macro_f1_std"], 4),
            "balanced_acc": round(res["balanced_acc"], 4),
            "accuracy": round(res["accuracy"], 4),
            **{f"f1_{c}": res["per_class_f1"][c] for c in classes},
        })

    out = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    out.to_csv(out_dir / "funccls_results.csv", index=False)
    (out_dir / "funccls_results.md").write_text(out.to_markdown(index=False) + "\n", encoding="utf-8")
    print(f"\nwrote {out_dir/'funccls_results.csv'}")
    print(out[["representation", "macro_f1", "balanced_acc", "accuracy"]].to_string(index=False))


if __name__ == "__main__":
    main()

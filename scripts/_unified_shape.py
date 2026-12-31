"""Common sample, checkpoint and input contracts for the 2025–2026 comparison."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from baselines import di_ssl, polymp_dsc, psrt
from scripts import _yan as common
from polygon_ssl.data.shape_cls import subsample_per_class
from polygon_ssl.models.encoder import PolygonEncoder
from scripts._sensitivity_utils import (
    file_sha256, geometry_ids, object_hash, read_json, validate_split,
)
from scripts.prepare_none_finetune_ablation import DEFAULT_MANIFEST, load_paper

ROOT = common.ROOT
CITY = ROOT / "runs/city_transfer_v1/plan"
WIDTH = {"con": 256, "psrt": 384, "di": 512, "poly": 64}
FROZEN = ("con42", "con43", "con44", "psrt", "psrt_mean", "di", "di_raw", "poly")
TRAIN = ("psrt", "poly", "poly_random", "di", "con42", "con_random")
BUDGETS = ("5", "10", "50", "all")
SPLITS = range(42, 47)


def family(name):
    return "con" if name.startswith("con") else name.split("_")[0]


def verify(path, expected):
    if file_sha256(path) != expected:
        raise ValueError(f"Checksum mismatch: {path}")


def protocol(smoke, device, batch):
    plan, digest = load_paper(DEFAULT_MANIFEST, verify_live=False)
    files = dict(plan["data_files"])
    city = read_json(CITY / "run.json")
    con = [r for r in city["checkpoints"] if r["model"] == "contrast_clean80"]
    if sorted(row["pretrain_seed"] for row in con) != [42, 43, 44]:
        raise ValueError("The full city plan must contain all three contrastive checkpoints")
    files.update({row["checkpoint"]: row["sha256"] for row in con})
    files[city["transfer"]["path"]] = city["transfer"]["sha256"]
    files[str((CITY / "query_plan.csv").relative_to(ROOT))] = city["plan_sha256"]
    weights = ROOT / "baselines/weights"
    manifest = {row["file"]: row["sha256"] for row in read_json(weights / "manifest.json")}
    for path in [di_ssl.WEIGHT, polymp_dsc.WEIGHT, psrt.DEFAULT / "config.json",
                 psrt.DEFAULT / "pytorch_model.bin", psrt.DEFAULT / "vocab.txt"]:
        files[str(path.relative_to(ROOT))] = manifest[str(path.relative_to(weights))]
    for path, expected in files.items():
        verify(ROOT / path, expected)
    sources = ["baselines/psrt.py", "baselines/polymp_dsc.py", "baselines/di_ssl.py",
               "scripts/_unified_shape.py", "scripts/run_unified_shape.py", "scripts/eval_city_transfer.py",
               "scripts/_sensitivity_utils.py", "scripts/eval_classic_shape_baselines.py",
               "scripts/_local_geometry.py", "scripts/_yan.py"]
    sources.extend(str(p.relative_to(ROOT)) for p in sorted((ROOT / 'polygon_ssl').rglob('*.py')))
    return dict(smoke=smoke, device=device.type, torch=str(torch.__version__), numpy=np.__version__,
                inputs=files, transfer_path=city["transfer"]["path"], yan_plan=digest, sources={k: file_sha256(ROOT / k) for k in sources},
                frozen=FROZEN, training=TRAIN, budgets=BUDGETS[:1] if smoke else BUDGETS,
                splits=list(SPLITS[:1] if smoke else SPLITS), batch=batch, steps=2 if smoke else 100,
                optimizer="AdamW", encoder_lr=1e-4, head_lr=1e-3, weight_decay=0.,
                city_sizes=[2, 64] if smoke else [15, 2000], tie_atol=1e-7,
                psrt_limit=62, di_limit=128, cap_method="topology-preserving Douglas-Peucker"), plan


def yan_inputs(plan, cfg):
    ds = common.yan()
    y = ds.labels.numpy()
    if y.tolist() != plan["dataset_labels"] or object_hash(geometry_ids(ds.geoms)) != plan["geometry_ids_hash"]:
        raise ValueError("Yan sample identities or labels differ from paper evaluation")
    ids = common.gallery(ds)
    if cfg["smoke"]:
        ids = np.sort(np.concatenate([ids[y[ids] == k][:16] for k in range(10)]))
    jobs = {}
    for seed in cfg["splits"]:
        split = validate_split(plan["splits"][str(seed)], len(ds))
        for budget in cfg["budgets"]:
            train = split["train"]
            if budget != "all":
                train = subsample_per_class(train, y, int(budget), seed)
                if not np.all(np.bincount(y[train], minlength=10) == int(budget)):
                    raise ValueError("Label budget mismatch")
            test = split["test"]
            if cfg["smoke"]:
                test = np.sort(np.concatenate([test[y[test] == k][:8] for k in range(10)]))
            jobs[seed, budget] = train, test
    return ds, y, ids, jobs


def model_for(name, device, training=False):
    key = family(name)
    if key == "con":
        model = PolygonEncoder() if name == "con_random" else common.load(int(name[-2:]))
    elif key == "psrt":
        model = psrt.PSRTEncoder()
        if training:
            # Correspond to hidden_dropout_prob and attention_probs_dropout_prob.
            for layer in model.layers:
                layer.dropout1.p = layer.dropout2.p = layer.self_attn.dropout = 0.1
    elif key == "di":
        model = di_ssl.DISSL()
    elif key == "poly":
        model = polymp_dsc.PolyMPDSC(pretrained=name != "poly_random")
    else:
        raise ValueError(name)
    model.to(device).requires_grad_(training).train(training)
    if training and key == "di":
        # Make the result independent of the microbatch partition for BN.
        for layer in model.modules():
            if isinstance(layer, nn.BatchNorm1d):
                layer.eval()
    return model


@dataclass
class Inputs:
    data: torch.Tensor
    lengths: np.ndarray

    def batches(self, ids, batch_size):
        order = np.argsort(self.lengths[ids], kind="stable")
        for start in range(0, len(order), batch_size):
            slot = order[start:start + batch_size]
            rows = ids[slot]
            size = self.lengths[rows]
            index = torch.as_tensor(rows, device=self.data.device)
            yield slot, self.data.index_select(0, index)[:, :int(size.max())], size


def prepare(key, rings, device, *, psrt_model=None, tokens=None):
    if key == "con":
        data = tokens
    elif key == "di":
        data = torch.from_numpy(np.stack([di_ssl.interpolate(r) for r in rings]))
    else:
        if key == "psrt":
            seqs = [psrt_model.tokenize(r) for r in rings]
        else:
            seqs = [torch.from_numpy(polymp_dsc.normalize_ring(r)) for r in rings]
        return Inputs(pad_sequence(seqs, batch_first=True).to(device), np.array(list(map(len, seqs))))
    return Inputs(data.to(device), np.full(len(data), data.size(1)))


def forward(model, name, x, lengths):
    key = family(name)
    if key == "con":
        return model(x, x.new_zeros((len(x), 6)))[:, 0]
    if key == "psrt":
        return model(x, pooling="mean" if name == "psrt_mean" else "cls")
    if key == "poly":
        return model(x, torch.as_tensor(lengths, device=x.device))
    return model(x)


@torch.inference_mode()
def predict(model, name, inputs, ids, batch, head=None):
    model.eval()
    result = np.empty((len(ids), 10 if head is not None else WIDTH[family(name)]), dtype=np.float64)
    for slot, x, lengths in inputs.batches(ids, batch):
        z = forward(model, name, x, lengths)
        result[slot] = (head(z) if head is not None else z).cpu().numpy()
    if not np.isfinite(result).all():
        raise FloatingPointError(f"Non-finite outputs for {name}")
    return result

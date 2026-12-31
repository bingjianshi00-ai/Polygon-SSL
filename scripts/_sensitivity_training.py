"""Opt-in training adapters for the sweep; original model/data classes stay intact."""

from __future__ import annotations

import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytorch_lightning as pl
import shapely
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Sampler

from polygon_ssl.data.pretrain_dataset import PretrainPolygonDataset, PolygonViewAugment
from polygon_ssl.lightning_modules.pretrain import PolygonPretrainModule
from polygon_ssl.tokenizer.resample import prepare_ring
from polygon_ssl.tokenizer.tokenizer import TokenizerConfig
from scripts._sensitivity_utils import file_sha256, mask_count, read_json, write_json, training_provenance


def verify_protocol(directory):
    root = Path(directory)
    protocol = read_json(root / "protocol.json")
    for name, digest in protocol["files"].items():
        if file_sha256(root / name) != digest:
            raise ValueError(f"Protocol file changed: {root / name}")
    return protocol


class SweepDataset(PretrainPolygonDataset):
    """Augmentation is a pure function of seed, object, epoch and view index."""

    def __init__(self, *args, view_seed=42, **kwargs):
        super().__init__(*args, **kwargs)
        self.view_seed = view_seed

    def __getitem__(self, key):
        idx, epoch = key if isinstance(key, tuple) else (int(key), 0)
        geom = shapely.from_wkb(self.wkb[idx])
        if geom.geom_type == "MultiPolygon":
            geom = max(geom.geoms, key=lambda g: g.area)
        ring = prepare_ring(np.asarray(geom.exterior.coords, dtype=np.float64))
        out = {}
        for view, name in enumerate(("a", "b")):
            rng = np.random.default_rng(np.random.SeedSequence([self.view_seed, idx, epoch, view]))
            current = self.augment(ring, rng) if self.augment else ring
            tokens, gfeat = self.tokenizer(current)
            if self.augment:
                tokens = np.roll(tokens, int(rng.integers(len(tokens))), axis=0)
            out[f"tokens_{name}"] = torch.from_numpy(np.ascontiguousarray(tokens))
            out[f"global_{name}"] = torch.from_numpy(gfeat)
        return out


class StepBatchSampler(Sampler):
    """DDP shards of the same epoch permutation, resuming at a global microbatch."""

    def __init__(self, indices, batch_size, rank, world_size, seed, start, stop):
        self.indices = np.asarray(indices)
        self.batch_size, self.rank, self.world_size = batch_size, rank, world_size
        self.seed, self.start, self.stop = seed, start, stop
        self.batches_per_epoch = len(indices) // (batch_size * world_size)
        if self.batches_per_epoch < 1:
            raise ValueError("Training set is smaller than one global batch")

    def __len__(self):
        return self.stop - self.start

    def __iter__(self):
        previous = None
        for batch in range(self.start, self.stop):
            epoch, offset = divmod(batch, self.batches_per_epoch)
            if epoch != previous:
                order = np.random.default_rng(np.random.SeedSequence([self.seed, epoch])).permutation(self.indices)
                previous = epoch
            begin = (offset * self.world_size + self.rank) * self.batch_size
            yield [(int(i), epoch) for i in order[begin:begin + self.batch_size]]


class SweepDataModule(pl.LightningDataModule):
    def __init__(self, cfg, start_step, stop_step):
        super().__init__()
        self.cfg, self.start_step, self.stop_step = cfg, start_step, stop_step

    def setup(self, stage=None):
        if hasattr(self, "train_data"):
            return
        data = self.cfg["data"]
        root = Path(self.cfg["experiment"]["protocol"])
        protocol = verify_protocol(root)
        if file_sha256(data["parquet_path"]) != protocol["corpus"]["sha256"]:
            raise ValueError("Pretraining corpus differs from frozen protocol")
        split = np.load(root / "pretrain_split.npz")
        n = int(split["n_rows"])
        val = split["val"].astype(np.int64)
        if len(np.unique(val)) != len(val) or len(val) == 0 or val.min() < 0 or val.max() >= n:
            raise ValueError("Invalid pretraining holdout IDs")
        self.train_ids = np.setdiff1d(np.arange(n), val)
        tok = TokenizerConfig(**data["tokenizer"])
        self.train_data = SweepDataset(data["parquet_path"], tok, data.get("wkb_column", "geometry"),
                                       view_seed=self.cfg["seed"])
        if len(self.train_data) != n:
            raise ValueError("Pretraining row count changed")
        # Reuse WKB storage, with a separate deterministic validation augmentation stream.
        self.val_data = object.__new__(SweepDataset)
        self.val_data.wkb = self.train_data.wkb
        self.val_data.tokenizer = self.train_data.tokenizer
        self.val_data.augment = PolygonViewAugment()
        self.val_data.view_seed = 1000042
        self.val_ids = val.tolist()

    def train_dataloader(self):
        data = self.cfg["data"]
        accum = self.cfg.get("accumulate_grad_batches", 1)
        batches = StepBatchSampler(self.train_ids, data["batch_size"], self.trainer.global_rank,
                                   self.trainer.world_size, self.cfg["seed"],
                                   self.start_step * accum, self.stop_step * accum)
        return DataLoader(self.train_data, batch_sampler=batches, num_workers=data["num_workers"],
                          pin_memory=True, generator=torch.Generator().manual_seed(2026),
                          persistent_workers=data["num_workers"] > 0)

    def val_dataloader(self):
        from torch.utils.data import Subset
        data = self.cfg["data"]
        # Equal validation batches on every rank; no validation all-gather is used.
        return DataLoader(Subset(self.val_data, self.val_ids), batch_size=data["batch_size"],
                          num_workers=data["num_workers"], pin_memory=True,
                          generator=torch.Generator().manual_seed(2027))


class SweepPretrainModule(PolygonPretrainModule):
    def __init__(self, cfg):
        super().__init__(**cfg["model"])
        self.cfg = cfg
        tok = TokenizerConfig(**cfg["data"]["tokenizer"])
        if tok.n_points != self.hparams.n_points or tok.d_in != self.hparams.d_in:
            raise ValueError("data.tokenizer and model N/d_in differ")
        self.hparams["tokenizer_config"] = asdict(tok)
        self.hparams["pretrain_seed"] = cfg["seed"]
        self.hparams["config_id"] = cfg["experiment"]["config_id"]
        mask_count(tok.n_points, self.hparams.mask_ratio)
        self.mask_generators = {}
        self.saved_rng = None
        self.provenance = training_provenance()

    def _random_mask(self, batch, device):
        stage = "train" if self.training else "val"
        if stage not in self.mask_generators:
            seed = self.cfg["seed"] + self.global_rank * 100000 + (0 if stage == "train" else 10000)
            self.mask_generators[stage] = torch.Generator().manual_seed(seed)
        n = self.hparams.n_points
        k = mask_count(n, self.hparams.mask_ratio)
        scores = torch.rand(batch, n, generator=self.mask_generators[stage])
        idx = scores.argsort(dim=1)[:, :k]
        mask = torch.zeros(batch, n, dtype=torch.bool).scatter_(1, idx, True)
        return mask.to(device)

    def on_validation_epoch_start(self):
        self.mask_generators.pop("val", None)

    def on_save_checkpoint(self, checkpoint):
        np_state = np.random.get_state()
        # Lists/primitives keep the RNG payload compatible with weights_only loaders.
        np_state = (np_state[0], np_state[1].tolist(), *np_state[2:])
        state = {"torch": torch.get_rng_state(), "numpy": np_state, "python": random.getstate(),
                 "mask": {k: g.get_state() for k, g in self.mask_generators.items()},
                 "cuda": torch.cuda.get_rng_state() if self.device.type == "cuda" else None}
        states = [None] * self.trainer.world_size
        if dist.is_initialized():
            dist.all_gather_object(states, state)
        else:
            states[0] = state
        checkpoint["sensitivity_rng"] = states
        checkpoint["sensitivity_config"] = self.cfg
        checkpoint["sensitivity_provenance"] = self.provenance
        checkpoint["sensitivity_protocol_hash"] = file_sha256(Path(self.cfg["experiment"]["protocol"]) / "protocol.json")
        checkpoint["sensitivity_world_size"] = self.trainer.world_size

    def on_load_checkpoint(self, checkpoint):
        if checkpoint.get("sensitivity_config") != self.cfg:
            raise ValueError("Resume requires exactly the same experiment configuration")
        if checkpoint["sensitivity_provenance"]["source_hash"] != self.provenance["source_hash"]:
            raise ValueError("Training source changed since checkpoint; use the same source to resume")
        expected = file_sha256(Path(self.cfg["experiment"]["protocol"]) / "protocol.json")
        if checkpoint.get("sensitivity_protocol_hash") != expected:
            raise ValueError("Resume protocol changed")
        self.saved_rng = checkpoint["sensitivity_rng"]

    def on_train_start(self):
        if self.saved_rng is None:
            return
        if len(self.saved_rng) != self.trainer.world_size:
            raise ValueError("Cannot resume with a different world size")
        state = self.saved_rng[self.global_rank]
        torch.set_rng_state(state["torch"].cpu())
        np_state = state["numpy"]
        np.random.set_state((np_state[0], np.asarray(np_state[1], dtype=np.uint32), *np_state[2:]))
        random.setstate(state["python"])
        if state["cuda"] is not None:
            torch.cuda.set_rng_state(state["cuda"].cpu())
        for name, value in state["mask"].items():
            self.mask_generators[name] = torch.Generator().set_state(value.cpu())


class SweepCheckpoint(pl.Callback):
    """Save exact optimizer-step checkpoints and per-session measured cost."""

    def __init__(self, cfg, stop_step):
        self.cfg, self.stop_step = cfg, stop_step
        self.last_saved = -1
        self.started = None

    def on_train_start(self, trainer, module):
        self.started = time.perf_counter()
        self.start_step = trainer.global_step
        if module.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        world = trainer.world_size
        b = self.cfg["data"]["batch_size"]
        expected = len(self.cfg["devices"]) if isinstance(self.cfg["devices"], list) else self.cfg["devices"]
        expected *= self.cfg.get("num_nodes", 1)
        if world != expected:
            raise ValueError(f"Expected world_size={expected}, got {world}")
        if trainer.is_global_zero:
            run_dir = Path(self.cfg["run_dir"])
            write_json(run_dir / "resolved_config.json", self.cfg)
            write_json(run_dir / "provenance.json", module.provenance)
            write_json(run_dir / "batch_metadata.json", {
                "world_size": world, "microbatch": b, "B_con": b * world,
                "B_opt": b * world * self.cfg.get("accumulate_grad_batches", 1),
                "schedule_horizon": self.cfg["model"]["max_steps"],
                "precision": self.cfg.get("precision", "bf16-mixed"),
                "device_name": torch.cuda.get_device_name() if module.device.type == "cuda" else "CPU",
                "cuda_version": torch.version.cuda,
                "mask_ratio_effective": mask_count(module.hparams.n_points, module.hparams.mask_ratio)/module.hparams.n_points})

    def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
        step = trainer.global_step
        if step == self.last_saved or step <= self.start_step:
            return
        if step in self.cfg.get("checkpoint_steps", []) or step == self.stop_step:
            trainer.save_checkpoint(Path(self.cfg["run_dir"]) / f"step{step:07d}.ckpt")
            self.last_saved = step

    def on_train_end(self, trainer, module):
        seconds = time.perf_counter() - self.started
        values = torch.tensor([seconds, torch.cuda.max_memory_allocated() if module.device.type == "cuda" else 0],
                              dtype=torch.float64, device=module.device)
        if dist.is_initialized():
            dist.all_reduce(values, op=dist.ReduceOp.MAX)
        if trainer.is_global_zero:
            steps = trainer.global_step - self.start_step
            batch = self.cfg["data"]["batch_size"] * trainer.world_size * self.cfg.get("accumulate_grad_batches", 1)
            write_json(Path(self.cfg["run_dir"]) / f"cost_{self.start_step}_{trainer.global_step}.json", {
                "start_step": self.start_step, "stop_step": trainer.global_step, "seconds": float(values[0]),
                "gpu_hours": float(values[0]) * trainer.world_size / 3600 if module.device.type == "cuda" else 0.0,
                "peak_gpu_bytes": int(values[1]), "samples_seen": steps * batch,
                "seconds_per_step_including_validation": float(values[0]) / max(steps, 1)})

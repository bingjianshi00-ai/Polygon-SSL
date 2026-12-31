"""Lightning DataModules for pretraining and downstream shape classification."""

from __future__ import annotations

import numpy as np
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, Subset, random_split

from polygon_ssl.data.pretrain_dataset import PretrainPolygonDataset
from polygon_ssl.data.shape_cls import YanShapeDataset, stratified_split, subsample_per_class
from polygon_ssl.tokenizer.tokenizer import TokenizerConfig


class PretrainDataModule(pl.LightningDataModule):
    def __init__(
        self,
        parquet_path: str,
        tokenizer: dict | None = None,
        wkb_column: str = "geometry",
        batch_size: int = 1024,
        num_workers: int = 8,
        val_fraction: float = 0.01,
        seed: int = 42,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.tokenizer_config = TokenizerConfig(**(tokenizer or {}))

    def setup(self, stage: str | None = None):
        full = PretrainPolygonDataset(
            self.hparams.parquet_path,
            tokenizer_config=self.tokenizer_config,
            wkb_column=self.hparams.wkb_column,
            augment=True,
        )
        n_val = max(1, int(len(full) * self.hparams.val_fraction))
        self.train_set, self.val_set = random_split(
            full,
            [len(full) - n_val, n_val],
            generator=torch.Generator().manual_seed(self.hparams.seed),
        )

    def _loader(self, dataset, shuffle: bool) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=self.hparams.batch_size,
            shuffle=shuffle,
            num_workers=self.hparams.num_workers,
            pin_memory=True,
            drop_last=shuffle,
            persistent_workers=self.hparams.num_workers > 0,
        )

    def train_dataloader(self) -> DataLoader:
        return self._loader(self.train_set, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return self._loader(self.val_set, shuffle=False)


class ShapeClsDataModule(pl.LightningDataModule):
    def __init__(
        self,
        shp_path: str,
        tokenizer: dict | None = None,
        batch_size: int = 256,
        num_workers: int = 4,
        per_class: int | None = None,
        seed: int = 42,
        split_cache: str | None = None,
        split_seed: int | None = None,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.tokenizer_config = TokenizerConfig(**(tokenizer or {}))

    def setup(self, stage: str | None = None):
        self.dataset = YanShapeDataset(self.hparams.shp_path, self.tokenizer_config)
        labels = self.dataset.labels.numpy()
        splits = stratified_split(
            labels, seed=self.hparams.split_seed if self.hparams.split_seed is not None else self.hparams.seed,
            cache_path=self.hparams.split_cache
        )
        train_idx = splits["train"]
        if self.hparams.per_class is not None:
            train_idx = subsample_per_class(
                train_idx, labels, self.hparams.per_class, seed=self.hparams.seed
            )
        self.train_set = Subset(self.dataset, train_idx.tolist())
        self.val_set = Subset(self.dataset, splits["val"].tolist())
        self.test_set = Subset(self.dataset, splits["test"].tolist())

    def _loader(self, dataset, shuffle: bool) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=self.hparams.batch_size,
            shuffle=shuffle,
            num_workers=self.hparams.num_workers,
            pin_memory=True,
        )

    def train_dataloader(self) -> DataLoader:
        return self._loader(self.train_set, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return self._loader(self.val_set, shuffle=False)

    def test_dataloader(self) -> DataLoader:
        return self._loader(self.test_set, shuffle=False)

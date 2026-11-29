#!/usr/bin/env python3
"""Training-only coordinate standardization.

Fit the means and population standard deviations (``ddof=0``) on the training
split, then apply the same transformation to validation, test, new inputs and
plotting grids:

    u_j = (x_j - mean_j) / scale_j

A zero standard deviation is replaced by 1. Biases are separate model
parameters; no column of ones is added to ``X``.

``load_standardized`` caches the transformed splits under ``processed_data/``
so they do not have to be recomputed.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
sys.path[:0] = [str(SRC_DIR), str(ROOT_DIR)]

from load_data import load_archive

__all__ = ["Standardizer", "standardize_splits", "load_standardized"]

DATA_DIR = ROOT_DIR / "data"
PROCESSED_DIR = SRC_DIR / "processed_data"
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class Standardizer:
    """Fitted transformation ``u = (x - mean) / scale``."""

    mean_: np.ndarray
    scale_: np.ndarray

    @classmethod
    def fit(cls, X_train: np.ndarray) -> "Standardizer":
        """Fit on the training features only."""
        mean = X_train.mean(axis=0)
        scale = X_train.std(axis=0, ddof=0)
        scale[scale == 0.0] = 1.0
        return cls(mean, scale)

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Apply the fitted transformation."""
        return (X - self.mean_) / self.scale_


def standardize_splits(
    data: dict[str, np.ndarray],
) -> tuple[Standardizer, dict[str, np.ndarray]]:
    """Fit on ``data["X_train"]`` and transform the three supplied splits."""
    standardizer = Standardizer.fit(data["X_train"])
    transformed = {
        split: standardizer.transform(data[f"X_{split}"])
        for split in SPLITS
    }
    return standardizer, transformed


def load_standardized(name: str):
    """Return ``(standardizer, splits, labels)``, using the cache."""
    cache = PROCESSED_DIR / f"{name}_standardized.npz"

    if cache.exists():
        with np.load(cache, allow_pickle=False) as archive:
            standardizer = Standardizer(archive["mean"], archive["scale"])
            splits = {split: archive[f"X_{split}"] for split in SPLITS}
            labels = {split: archive[f"y_{split}"] for split in SPLITS}
        return standardizer, splits, labels

    data = load_archive(DATA_DIR / f"{name}.npz")
    standardizer, splits = standardize_splits(data)
    labels = {split: data[f"y_{split}"] for split in SPLITS}
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache,
        mean=standardizer.mean_,
        scale=standardizer.scale_,
        **{f"X_{split}": splits[split] for split in SPLITS},
        **{f"y_{split}": labels[split] for split in SPLITS},
    )
    return standardizer, splits, labels

#!/usr/bin/env python3
"""Training-only coordinate standardization.

Fit the means and population standard deviations (``ddof=0``) on the training
split, then apply the same transformation to validation, test, new inputs and
plotting grids:

    u_j = (x_j - mean_j) / scale_j

A zero standard deviation is replaced by 1. Biases are separate model
parameters; no column of ones is added to ``X``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["Standardizer", "standardize_splits"]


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
        for split in ("train", "val", "test")
    }
    return standardizer, transformed

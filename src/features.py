#!/usr/bin/env python3
"""Prescribed nonlinear feature maps for Experiment B (Section 5.2).

The maps are applied to the **raw** two-dimensional coordinates, before any
standardization:

    phi_xor(x)     = (x1, x2, x1 * x2)
    phi_circles(x) = (x1, x2, x1^2 + x2^2)

A new :class:`standardize.Standardizer` must be fitted on the mapped training
features and then applied unchanged to the mapped validation and test features.
These are fixed, prescribed model families; the maps are not selected by
looking at the test split.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
sys.path[:0] = [str(SRC_DIR), str(ROOT_DIR)]

__all__ = ["FEATURE_MAPS", "FEATURE_DESCRIPTIONS", "map_features", "map_splits"]

SPLITS = ("train", "val", "test")

#: Human-readable form of each map, useful in reports and saved metadata.
FEATURE_MAPS = {
    "xor": "phi_xor(x) = (x1, x2, x1*x2)",
    "circles": "phi_circles(x) = (x1, x2, x1^2 + x2^2)",
}

#: Column names of the mapped features.
FEATURE_DESCRIPTIONS = {
    "xor": ("x1", "x2", "x1*x2"),
    "circles": ("x1", "x2", "x1^2 + x2^2"),
}


def map_features(dataset: str, X: np.ndarray) -> np.ndarray:
    """Apply the prescribed map for ``dataset`` to raw coordinates ``X``.

    Parameters
    ----------
    dataset : ``"xor"`` or ``"circles"``.
    X : array of shape ``(n, 2)`` with raw coordinates.

    Returns
    -------
    array of shape ``(n, 3)`` with the mapped features.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != 2:
        raise ValueError(f"Expected raw features of shape (n, 2), got {X.shape}")

    x1, x2 = X[:, 0], X[:, 1]
    if dataset == "xor":
        return np.column_stack((x1, x2, x1 * x2))
    if dataset == "circles":
        return np.column_stack((x1, x2, x1**2 + x2**2))
    raise KeyError(
        f"No prescribed feature map for {dataset!r}; "
        f"available maps: {sorted(FEATURE_MAPS)}"
    )


def map_splits(dataset: str, data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Apply :func:`map_features` to the raw ``X_train``/``X_val``/``X_test``."""
    return {
        split: map_features(dataset, data[f"X_{split}"])
        for split in SPLITS
    }

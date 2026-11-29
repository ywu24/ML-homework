#!/usr/bin/env python3
"""Section 4 implementation checks for the three supplied datasets."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
sys.path[:0] = [str(SRC_DIR), str(ROOT_DIR)]

from load_data import EXPECTED, load_archive
from standardize import DATA_DIR, PROCESSED_DIR, SPLITS, load_standardized

DATASETS = ("linear", "xor", "circles")


def check_dataset(name: str, data, standardizer, splits, labels) -> None:
    """Check shapes, finite values, labels, and the standardization."""
    sizes, dimension = EXPECTED[f"{name}.npz"]

    for split, n in zip(SPLITS, sizes):
        X, y, U = data[f"X_{split}"], data[f"y_{split}"], splits[split]
        assert X.shape == (n, dimension), (name, split, X.shape)
        assert y.shape == (n,), (name, split, y.shape)
        assert U.shape == X.shape, (name, split, U.shape)
        assert np.isfinite(X).all(), (name, split, "non-finite X")
        assert np.isfinite(U).all(), (name, split, "non-finite U")
        assert np.isin(y, (0, 1)).all(), (name, split, np.unique(y))
        assert np.array_equal(labels[split], y), (name, split, "labels changed")
        assert np.allclose(U, standardizer.transform(X)), (name, split, "wrong transform")

    assert np.allclose(splits["train"].mean(axis=0), 0.0, atol=1e-12), name
    assert np.allclose(splits["train"].std(axis=0), 1.0, atol=1e-12), name


if __name__ == "__main__":
    for name in DATASETS:
        cached = (PROCESSED_DIR / f"{name}_standardized.npz").exists()
        data = load_archive(DATA_DIR / f"{name}.npz")
        standardizer, splits, labels = load_standardized(name)
        check_dataset(name, data, standardizer, splits, labels)
        source = "cache" if cached else "computed"
        print(f"{name}: checks passed ({source})")

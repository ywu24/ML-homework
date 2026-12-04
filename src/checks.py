#!/usr/bin/env python3
"""Section 4 implementation checks for the three supplied datasets."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
sys.path[:0] = [str(SRC_DIR), str(ROOT_DIR)]

from features import FEATURE_MAPS, map_splits
from load_data import EXPECTED, load_archive
from models import LogisticRegression, ReLUNetwork, sigmoid
from standardize import (
    DATA_DIR,
    PROCESSED_DIR,
    SPLITS,
    Standardizer,
    load_standardized,
)

DATASETS = ("linear", "xor", "circles")

#: Deterministic parameters and examples for the Section 4 prediction check.
CHECK_SEED = 0
CHECK_EXAMPLES = 5
CHECK_HIDDEN = 4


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


def check_logistic_predictions_and_gradients(
    name: str, U: np.ndarray, y: np.ndarray
) -> None:
    """Compare vectorized logistic predictions with a per-example loop.

    The parameters are deliberately non-zero (and the L2 term active) so the
    comparison is not accidentally trivial.
    """
    model = LogisticRegression(l2=1e-2)
    rng = np.random.default_rng(CHECK_SEED)
    model.weights_ = rng.normal(size=U.shape[1])
    model.bias_ = float(rng.normal())

    example = U[:CHECK_EXAMPLES]
    # Separate evaluation, one example at a time: dot product plus scalar bias.
    per_example_logits = np.array(
        [float(model.weights_ @ u) + model.bias_ for u in example]
    )

    vectorized_logits = model.decision_function(example)
    assert np.allclose(vectorized_logits, per_example_logits), (name, "logistic logits")
    assert np.allclose(model.predict_proba(example), sigmoid(per_example_logits)), (
        name,
        "logistic probabilities",
    )
    assert np.array_equal(model.predict(example), per_example_logits >= 0.0), (
        name,
        "logistic labels",
    )

    dw, db = model.gradients(example, y[:CHECK_EXAMPLES])
    assert dw.shape == model.weights_.shape, (name, "logistic dw", dw.shape)
    assert np.ndim(db) == 0, (name, "logistic db is not a scalar", db)
    assert np.isfinite(dw).all(), (name, "logistic non-finite dw")
    assert np.isfinite(db), (name, "logistic non-finite db")


def check_network_predictions_and_gradients(
    name: str, U: np.ndarray, y: np.ndarray
) -> None:
    """Compare vectorized network predictions with a per-example loop.

    Non-zero biases keep every path through the network exercised, and the
    separate evaluation is written from the definition rather than by calling
    ``forward``.
    """
    model = ReLUNetwork(hidden=CHECK_HIDDEN, l2=1e-2, seed=CHECK_SEED)
    rng = np.random.default_rng(CHECK_SEED + 1)
    W1, b1, W2, b2 = model.init_parameters(U.shape[1], rng)
    b1 = rng.normal(size=b1.shape)
    b2 = rng.normal(size=b2.shape)
    model.weights1_, model.biases1_ = W1, b1
    model.weights2_, model.biases2_ = W2, b2

    example = U[:CHECK_EXAMPLES]
    per_example_logits = []
    for u in example:
        hidden = np.maximum(W1 @ u + b1, 0.0)
        per_example_logits.append(float(W2[0] @ hidden + b2[0]))
    per_example_logits = np.asarray(per_example_logits)

    _, _, vectorized_logits, _ = model.forward(example)
    assert np.allclose(vectorized_logits, per_example_logits), (name, "network logits")
    assert np.allclose(
        model.predict_proba(example), sigmoid(per_example_logits)
    ), (name, "network probabilities")

    dW1, db1, dW2, db2 = model.gradients(example, y[:CHECK_EXAMPLES])
    for label, gradient, parameter in (
        ("dW1", dW1, model.weights1_),
        ("db1", db1, model.biases1_),
        ("dW2", dW2, model.weights2_),
        ("db2", db2, model.biases2_),
    ):
        assert gradient.shape == parameter.shape, (name, label, gradient.shape)
        assert np.isfinite(gradient).all(), (name, f"non-finite {label}")


def check_predictions_and_gradients(name: str, U: np.ndarray, y: np.ndarray) -> None:
    """Section 4 check 2 for both handwritten models."""
    check_logistic_predictions_and_gradients(name, U, y)
    check_network_predictions_and_gradients(name, U, y)


def check_feature_map(name: str, data: dict[str, np.ndarray]) -> None:
    """Experiment B: verify the prescribed map and its training-only scaling."""
    assert name in FEATURE_MAPS, name
    mapped = map_splits(name, data)
    X_train = data["X_train"]

    for split in SPLITS:
        X = data[f"X_{split}"]
        mapped_split = mapped[split]
        assert mapped_split.shape == (X.shape[0], 3), (name, split, mapped_split.shape)
        assert np.isfinite(mapped_split).all(), (name, split, "non-finite map")

    assert np.allclose(mapped["train"][:, :2], X_train), (name, "first two columns")
    if name == "xor":
        expected = X_train[:, 0] * X_train[:, 1]
    else:
        expected = X_train[:, 0] ** 2 + X_train[:, 1] ** 2
    assert np.allclose(mapped["train"][:, 2], expected), (name, "third column")

    standardizer = Standardizer.fit(mapped["train"])
    U_train = standardizer.transform(mapped["train"])
    assert np.allclose(U_train.mean(axis=0), 0.0, atol=1e-12), name
    assert np.allclose(U_train.std(axis=0), 1.0, atol=1e-12), name


if __name__ == "__main__":
    for name in DATASETS:
        cached = (PROCESSED_DIR / f"{name}_standardized.npz").exists()
        data = load_archive(DATA_DIR / f"{name}.npz")
        standardizer, splits, labels = load_standardized(name)
        check_dataset(name, data, standardizer, splits, labels)
        check_predictions_and_gradients(name, splits["train"], labels["train"])
        detail = "predictions and gradient shapes"
        if name in FEATURE_MAPS:
            check_feature_map(name, data)
            detail += " and prescribed feature maps"
        source = "cache" if cached else "computed"
        print(f"{name}: checks passed ({source}; {detail})")

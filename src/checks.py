#!/usr/bin/env python3
"""Section 4 implementation checks for the three supplied datasets.

Every check is asserted, and the measured evidence is also written to
``src/results/checks.json`` so that the implementation-check table in the
report has a machine-readable source. Run ``python src/checks.py``.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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

#: Tolerance used for the standardization checks.
TOLERANCE = 1e-12

DEFAULT_OUTPUT = SRC_DIR / "results" / "checks.json"


def _jsonable(value: Any) -> Any:
    """Recursively convert numpy types and non-finite floats for strict JSON."""
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_jsonable(item) for item in value.tolist()]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, (bool, int, str)) or value is None:
        return value
    return str(value)


def check_dataset(name: str, data, standardizer, splits, labels) -> dict[str, Any]:
    """Check shapes, finite values, labels, and the standardization."""
    sizes, dimension = EXPECTED[f"{name}.npz"]
    split_records: dict[str, Any] = {}

    for split, n in zip(SPLITS, sizes):
        X, y, U = data[f"X_{split}"], data[f"y_{split}"], splits[split]
        assert X.shape == (n, dimension), (name, split, X.shape)
        assert y.shape == (n,), (name, split, y.shape)
        assert U.shape == X.shape, (name, split, U.shape)
        assert np.isfinite(X).all(), (name, split, "non-finite X")
        assert np.isfinite(U).all(), (name, split, "non-finite U")
        assert np.isin(y, (0, 1)).all(), (name, split, np.unique(y))
        assert np.array_equal(labels[split], y), (name, split, "labels changed")
        transform = standardizer.transform(X)
        max_transform_difference = float(np.abs(U - transform).max())
        assert np.allclose(U, transform), (name, split, "wrong transform")
        split_records[split] = {
            "X_shape": list(X.shape),
            "y_shape": list(y.shape),
            "standardized_shape": list(U.shape),
            "max_abs_raw_value": float(np.abs(X).max()),
            "max_abs_standardized_value": float(np.abs(U).max()),
            "max_abs_transform_difference": max_transform_difference,
            "class_counts": [int(np.sum(y == 0)), int(np.sum(y == 1))],
        }

    train_mean = splits["train"].mean(axis=0)
    train_std = splits["train"].std(axis=0)
    assert np.allclose(train_mean, 0.0, atol=TOLERANCE), name
    assert np.allclose(train_std, 1.0, atol=TOLERANCE), name

    return {
        "splits": split_records,
        "standardization": {
            "max_abs_training_mean": float(np.abs(train_mean).max()),
            "max_abs_training_std_minus_one": float(np.abs(train_std - 1.0).max()),
            "tolerance": TOLERANCE,
        },
    }


def check_logistic_predictions_and_gradients(
    name: str, U: np.ndarray, y: np.ndarray
) -> dict[str, Any]:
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
    probabilities = model.predict_proba(example)
    expected_probabilities = sigmoid(per_example_logits)
    assert np.allclose(probabilities, expected_probabilities), (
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

    return {
        "examples": CHECK_EXAMPLES,
        "max_abs_logit_difference_vs_loop": float(
            np.abs(vectorized_logits - per_example_logits).max()
        ),
        "max_abs_probability_difference_vs_loop": float(
            np.abs(probabilities - expected_probabilities).max()
        ),
        "predictions_match_loop": True,
        "gradient_shapes": {"dw": list(dw.shape), "db": list(np.shape(db))},
        "max_abs_gradient": float(max(np.abs(dw).max(), np.abs(db))),
        "gradients_finite": True,
    }


def check_network_predictions_and_gradients(
    name: str, U: np.ndarray, y: np.ndarray
) -> dict[str, Any]:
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
    probabilities = model.predict_proba(example)
    expected_probabilities = sigmoid(per_example_logits)
    assert np.allclose(probabilities, expected_probabilities), (
        name,
        "network probabilities",
    )

    dW1, db1, dW2, db2 = model.gradients(example, y[:CHECK_EXAMPLES])
    gradient_shapes: dict[str, list[int]] = {}
    for label, gradient, parameter in (
        ("dW1", dW1, model.weights1_),
        ("db1", db1, model.biases1_),
        ("dW2", dW2, model.weights2_),
        ("db2", db2, model.biases2_),
    ):
        assert gradient.shape == parameter.shape, (name, label, gradient.shape)
        assert np.isfinite(gradient).all(), (name, f"non-finite {label}")
        gradient_shapes[label] = list(gradient.shape)

    maximum_gradient = max(
        np.abs(gradient).max() for gradient in (dW1, db1, dW2, db2)
    )
    return {
        "examples": CHECK_EXAMPLES,
        "hidden_width": CHECK_HIDDEN,
        "max_abs_logit_difference_vs_loop": float(
            np.abs(vectorized_logits - per_example_logits).max()
        ),
        "max_abs_probability_difference_vs_loop": float(
            np.abs(probabilities - expected_probabilities).max()
        ),
        "predictions_match_loop": True,
        "gradient_shapes": gradient_shapes,
        "max_abs_gradient": float(maximum_gradient),
        "gradients_finite": True,
    }


def check_predictions_and_gradients(
    name: str, U: np.ndarray, y: np.ndarray
) -> dict[str, Any]:
    """Section 4 check 2 for both handwritten models."""
    return {
        "logistic": check_logistic_predictions_and_gradients(name, U, y),
        "network": check_network_predictions_and_gradients(name, U, y),
    }


def check_feature_map(name: str, data: dict[str, np.ndarray]) -> dict[str, Any]:
    """Experiment B: verify the prescribed map and its training-only scaling."""
    assert name in FEATURE_MAPS, name
    mapped = map_splits(name, data)
    X_train = data["X_train"]

    mapped_shapes = {}
    for split in SPLITS:
        X = data[f"X_{split}"]
        mapped_split = mapped[split]
        assert mapped_split.shape == (X.shape[0], 3), (name, split, mapped_split.shape)
        assert np.isfinite(mapped_split).all(), (name, split, "non-finite map")
        mapped_shapes[split] = list(mapped_split.shape)

    assert np.allclose(mapped["train"][:, :2], X_train), (name, "first two columns")
    if name == "xor":
        expected = X_train[:, 0] * X_train[:, 1]
    else:
        expected = X_train[:, 0] ** 2 + X_train[:, 1] ** 2
    assert np.allclose(mapped["train"][:, 2], expected), (name, "third column")

    standardizer = Standardizer.fit(mapped["train"])
    U_train = standardizer.transform(mapped["train"])
    assert np.allclose(U_train.mean(axis=0), 0.0, atol=TOLERANCE), name
    assert np.allclose(U_train.std(axis=0), 1.0, atol=TOLERANCE), name

    return {
        "feature_map": FEATURE_MAPS[name],
        "mapped_shapes": mapped_shapes,
        "max_abs_third_column_difference_vs_definition": float(
            np.abs(mapped["train"][:, 2] - expected).max()
        ),
        "first_two_columns_match_raw": True,
        "standardization": {
            "max_abs_training_mean": float(np.abs(U_train.mean(axis=0)).max()),
            "max_abs_training_std_minus_one": float(
                np.abs(U_train.std(axis=0) - 1.0).max()
            ),
            "tolerance": TOLERANCE,
        },
    }


def run(datasets: tuple[str, ...] = DATASETS) -> dict[str, Any]:
    """Run every check and collect the measured evidence."""
    records: dict[str, Any] = {}
    for name in datasets:
        cached = (PROCESSED_DIR / f"{name}_standardized.npz").exists()
        data = load_archive(DATA_DIR / f"{name}.npz")
        standardizer, splits, labels = load_standardized(name)
        record = {
            "source": "cache" if cached else "computed",
            "dataset": check_dataset(name, data, standardizer, splits, labels),
            "predictions_and_gradients": check_predictions_and_gradients(
                name, splits["train"], labels["train"]
            ),
        }
        if name in FEATURE_MAPS:
            record["feature_map"] = check_feature_map(name, data)
        records[name] = record

    return {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "experiment": "Section 4 implementation checks",
            "datasets": list(datasets),
            "check_seed": CHECK_SEED,
            "check_examples": CHECK_EXAMPLES,
            "check_hidden": CHECK_HIDDEN,
            "tolerance": TOLERANCE,
            "data_dir": str(DATA_DIR),
            "processed_dir": str(PROCESSED_DIR),
            "note": (
                "Every assertion behind the implementation-check table passed. "
                "The recorded values are the measured evidence (shapes, class "
                "counts, maximum deviations, standardization residuals and "
                "gradient magnitudes), not tolerances or expected constants."
            ),
        },
        "datasets": records,
    }


def save_results(payload: dict[str, Any], output: Path) -> Path:
    """Write ``payload`` as strict, human-readable JSON."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(_jsonable(payload), handle, indent=2, allow_nan=False)
        handle.write("\n")
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"machine-readable check record (default: {DEFAULT_OUTPUT})",
    )
    args = parser.parse_args(argv)

    payload = run()
    output = save_results(payload, args.output)

    for name, record in payload["datasets"].items():
        detail = "predictions and gradient shapes"
        if "feature_map" in record:
            detail += " and prescribed feature maps"
        print(f"{name}: checks passed ({record['source']}; {detail})")
    print(f"Saved check record to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

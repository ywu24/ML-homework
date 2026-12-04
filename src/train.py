#!/usr/bin/env python3
"""Train every prescribed model configuration on the three datasets.

For each dataset this script runs the full Section 5 grid:

* logistic regression: ``l2`` in ``LOGISTIC_L2_CHOICES`` (3 runs);
* ReLU network: ``hidden`` x ``l2`` in ``NETWORK_HIDDEN_CHOICES`` x
  ``NETWORK_L2_CHOICES``, each with seeds 0, 1, 2 (4 x 3 = 12 runs);
* linear SVM: ``C`` in ``SVM_C_CHOICES`` (3 runs).

For XOR and circles it also runs Experiment B (Section 5.2): the prescribed
feature map is applied to the raw coordinates, a new standardizer is fitted on
the mapped training features, and logistic regression is trained in the
resulting three-dimensional space with the same grid, learning rate, update
budget, and selection rule as above.

Hyperparameters are selected per dataset from the *validation* split only:

* logistic regression: smallest final validation classification error; ties
  prefer the larger ``l2``;
* SVM: smallest final validation classification error; ties prefer the smaller
  ``C``;
* network: smallest mean final validation error over seeds 0, 1, 2 for each
  ``(hidden, l2)``; ties prefer smaller ``hidden`` and then larger ``l2``. All
  three runs of the chosen configuration are kept (the best seed is never
  selected on its own).

Every candidate's validation result is written to JSON so the selection can be
verified. The test split is never inspected or used for selection.

Run from the repository root::

    python src/train.py
    python src/train.py --output src/results/train_results.json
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

from features import FEATURE_DESCRIPTIONS, FEATURE_MAPS, map_splits
from load_data import load_archive
from models import (
    LOGISTIC_L2_CHOICES,
    NETWORK_HIDDEN_CHOICES,
    NETWORK_L2_CHOICES,
    NETWORK_SEEDS,
    N_UPDATES,
    SVM_C_CHOICES,
    LinearSVM,
    LogisticRegression,
    ReLUNetwork,
)
from standardize import DATA_DIR, SPLITS, Standardizer, load_standardized

DATASETS = ("linear", "xor", "circles")
MAPPED_DATASETS = tuple(FEATURE_MAPS)
DEFAULT_OUTPUT = SRC_DIR / "results" / "train_results.json"

#: Metrics required for a handwritten run to count as eligible.
REQUIRED_METRICS = ("objective", "train_bce", "train_error", "val_bce", "val_error")


def _finite(value: Any) -> bool:
    """Return whether ``value`` is a finite real number."""
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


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
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, (bool, int, str)) or value is None:
        return value
    return str(value)


def _history_record(history, n_updates: int) -> dict[str, Any]:
    """Summarize the final iterate of a handwritten model's training history."""
    arrays = history.as_arrays()
    final_update = int(arrays["update"][-1])
    final = {
        name: float(values[-1])
        for name, values in arrays.items()
        if name != "update"
    }
    completed = final_update == n_updates
    eligible = completed and all(_finite(final.get(name)) for name in REQUIRED_METRICS)
    return {
        "final_update": final_update,
        "completed": completed,
        "eligible": eligible,
        "final": final,
        # Full per-update diagnostics, retained for verification and later plots.
        "history": {name: values.tolist() for name, values in arrays.items()},
    }


def train_logistic(
    U_train: np.ndarray,
    y_train: np.ndarray,
    U_val: np.ndarray,
    y_val: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[float, LogisticRegression]]:
    """Train one logistic regression per ``l2`` and return records and models."""
    candidates: list[dict[str, Any]] = []
    models: dict[float, LogisticRegression] = {}

    for l2 in LOGISTIC_L2_CHOICES:
        model = LogisticRegression(l2=l2)
        history = model.fit(U_train, y_train, U_val, y_val)
        record = {
            "model": "logistic",
            "l2": float(l2),
            "seed": None,
            **_history_record(history, N_UPDATES),
        }
        candidates.append(record)
        models[float(l2)] = model

    return candidates, models


def train_mapped_logistic(
    name: str,
    data: dict[str, np.ndarray],
) -> tuple[dict[str, Any], dict[float, LogisticRegression]]:
    """Experiment B: logistic regression on a prescribed mapped feature space.

    The map is applied to the raw coordinates, a fresh standardizer is fitted on
    the mapped training features only, and that standardizer is applied
    unchanged to the mapped validation and test features. Logistic regression
    then uses exactly the same grid, learning rate, update budget, and selection
    rule as the original-input runs.
    """
    mapped = map_splits(name, data)
    standardizer = Standardizer.fit(mapped["train"])
    U = {split: standardizer.transform(mapped[split]) for split in SPLITS}
    y = {split: data[f"y_{split}"] for split in SPLITS}

    candidates, models = train_logistic(
        U["train"], y["train"], U["val"], y["val"]
    )
    selected = _select_logistic(candidates)
    result = {
        "feature_map": FEATURE_MAPS[name],
        "feature_names": list(FEATURE_DESCRIPTIONS[name]),
        # Fitted on mapped training features only; kept so validation, test,
        # new inputs, and plotting grids use exactly the same transformation.
        "standardizer": {
            "mean": standardizer.mean_.tolist(),
            "scale": standardizer.scale_.tolist(),
        },
        "candidates": candidates,
        "selected": selected,
    }
    return result, models


def train_svm(
    U_train: np.ndarray,
    y_train: np.ndarray,
    U_val: np.ndarray,
    y_val: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[float, LinearSVM]]:
    """Train one deterministic linear SVM per ``C`` and return records and models."""
    candidates: list[dict[str, Any]] = []
    models: dict[float, LinearSVM] = {}

    for C in SVM_C_CHOICES:
        model = LinearSVM(C=C)
        error = float("nan")
        train_error = float("nan")
        try:
            model.fit(U_train, y_train)
            error = float(np.mean(model.predict(U_val) != y_val))
            train_error = float(np.mean(model.predict(U_train) != y_train))
        except Exception as exc:  # pragma: no cover - defensive, library failure
            print(f"LinearSVM(C={C}) failed: {exc}", file=sys.stderr)

        candidates.append(
            {
                "model": "svm",
                "C": float(C),
                "seed": None,
                "final_update": None,
                "completed": _finite(error),
                "eligible": _finite(error),
                "final": {
                    "val_error": error,
                    "train_error": train_error,
                    # The SVM exposes scores, not probabilities.
                    "train_bce": None,
                    "val_bce": None,
                    "objective": None,
                },
                "history": None,
            }
        )
        models[float(C)] = model

    return candidates, models


def train_network(
    U_train: np.ndarray,
    y_train: np.ndarray,
    U_val: np.ndarray,
    y_val: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[tuple[int, float, int], ReLUNetwork]]:
    """Train every ``(hidden, l2, seed)`` network and return records and models."""
    candidates: list[dict[str, Any]] = []
    models: dict[tuple[int, float, int], ReLUNetwork] = {}

    for hidden in NETWORK_HIDDEN_CHOICES:
        for l2 in NETWORK_L2_CHOICES:
            for seed in NETWORK_SEEDS:
                model = ReLUNetwork(hidden=hidden, l2=l2, seed=seed)
                history = model.fit(U_train, y_train, U_val, y_val)
                record = {
                    "model": "network",
                    "hidden": int(hidden),
                    "l2": float(l2),
                    "seed": int(seed),
                    **_history_record(history, N_UPDATES),
                }
                candidates.append(record)
                models[(int(hidden), float(l2), int(seed))] = model

    return candidates, models


def _select_logistic(candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Smallest final validation error, ties preferring the larger ``l2``."""
    eligible = [c for c in candidates if c["eligible"]]
    if not eligible:
        return None
    best = min(eligible, key=lambda c: (c["final"]["val_error"], -c["l2"]))
    return {
        "l2": best["l2"],
        "final_val_error": best["final"]["val_error"],
        "final_val_bce": best["final"].get("val_bce"),
        "final_train_error": best["final"].get("train_error"),
        "final_train_bce": best["final"].get("train_bce"),
        "final_objective": best["final"].get("objective"),
        "eligible_candidates": len(eligible),
        "total_candidates": len(candidates),
        "tie_break": "larger l2 on equal validation error",
    }


def _select_svm(candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Smallest final validation error, ties preferring the smaller ``C``."""
    eligible = [c for c in candidates if c["eligible"]]
    if not eligible:
        return None
    best = min(eligible, key=lambda c: (c["final"]["val_error"], c["C"]))
    return {
        "C": best["C"],
        "final_val_error": best["final"]["val_error"],
        "final_train_error": best["final"].get("train_error"),
        "eligible_candidates": len(eligible),
        "total_candidates": len(candidates),
        "tie_break": "smaller C on equal validation error",
    }


def _select_network(
    candidates: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Smallest mean validation error over seeds, ties preferring small h then large l2."""
    configurations: list[dict[str, Any]] = []

    for hidden in NETWORK_HIDDEN_CHOICES:
        for l2 in NETWORK_L2_CHOICES:
            runs = [
                c
                for c in candidates
                if c["hidden"] == int(hidden) and c["l2"] == float(l2)
            ]
            runs.sort(key=lambda c: c["seed"])
            seeds = [c["seed"] for c in runs]
            errors = [c["final"]["val_error"] for c in runs]
            complete = seeds == list(NETWORK_SEEDS) and all(c["eligible"] for c in runs)
            eligible = complete and all(_finite(error) for error in errors)

            configuration: dict[str, Any] = {
                "hidden": int(hidden),
                "l2": float(l2),
                "seeds": seeds,
                "seed_val_errors": {
                    str(c["seed"]): c["final"]["val_error"] for c in runs
                },
                "mean_val_error": float(np.mean(errors)) if eligible else None,
                "std_val_error": float(np.std(errors, ddof=1)) if eligible else None,
                "eligible": eligible,
            }
            configurations.append(configuration)

    eligible = [configuration for configuration in configurations if configuration["eligible"]]
    if not eligible:
        return None, configurations

    best = min(
        eligible,
        key=lambda configuration: (
            configuration["mean_val_error"],
            configuration["hidden"],
            -configuration["l2"],
        ),
    )
    selected_runs = [
        c
        for c in candidates
        if c["hidden"] == best["hidden"] and c["l2"] == best["l2"]
    ]
    selected_runs.sort(key=lambda c: c["seed"])

    selected = {
        "hidden": best["hidden"],
        "l2": best["l2"],
        "mean_val_error": best["mean_val_error"],
        "std_val_error": best["std_val_error"],
        "runs": [
            {
                "seed": c["seed"],
                "final_val_error": c["final"]["val_error"],
                "final_val_bce": c["final"].get("val_bce"),
                "final_train_error": c["final"].get("train_error"),
                "final_train_bce": c["final"].get("train_bce"),
                "final_objective": c["final"].get("objective"),
            }
            for c in selected_runs
        ],
        "eligible_candidates": len(eligible),
        "total_candidates": len(configurations),
        "tie_break": "smaller hidden, then larger l2, on equal mean validation error",
    }
    return selected, configurations


def train_dataset(
    name: str,
) -> tuple[dict[str, Any], dict[str, dict[Any, Any]]]:
    """Train all candidate configurations for one dataset."""
    _, splits, labels = load_standardized(name)
    U_train, y_train = splits["train"], labels["train"]
    U_val, y_val = splits["val"], labels["val"]

    print(f"\n=== {name} ===", flush=True)
    print("logistic regression (3 configurations)", flush=True)
    logistic_candidates, logistic_models = train_logistic(
        U_train, y_train, U_val, y_val
    )
    print("linear SVM (3 configurations)", flush=True)
    svm_candidates, svm_models = train_svm(U_train, y_train, U_val, y_val)
    print("ReLU network (4 configurations x 3 seeds)", flush=True)
    network_candidates, network_models = train_network(
        U_train, y_train, U_val, y_val
    )

    mapped_result = None
    mapped_models: dict[float, LogisticRegression] = {}
    if name in MAPPED_DATASETS:
        print(
            f"Experiment B: logistic regression on {FEATURE_MAPS[name]}",
            flush=True,
        )
        data = load_archive(DATA_DIR / f"{name}.npz")
        mapped_result, mapped_models = train_mapped_logistic(name, data)

    logistic_selected = _select_logistic(logistic_candidates)
    svm_selected = _select_svm(svm_candidates)
    network_selected, network_configurations = _select_network(network_candidates)

    results = {
        "dataset": name,
        "logistic": {
            "candidates": logistic_candidates,
            "selected": logistic_selected,
        },
        "network": {
            "candidates": network_candidates,
            "configurations": network_configurations,
            "selected": network_selected,
        },
        "svm": {
            "candidates": svm_candidates,
            "selected": svm_selected,
        },
    }
    models = {
        "logistic": logistic_models,
        "network": network_models,
        "svm": svm_models,
    }
    if mapped_result is not None:
        results["mapped_logistic"] = mapped_result
        models["mapped_logistic"] = mapped_models
    return results, models


def _print_selection(name: str, results: dict[str, Any]) -> None:
    """Print the selected configuration for each model class."""
    logistic = results["logistic"]["selected"]
    svm = results["svm"]["selected"]
    network = results["network"]["selected"]

    print(f"\n{name}: selected hyperparameters (validation only)")
    if logistic is None:
        print("  logistic: no eligible model")
    else:
        print(
            f"  logistic: l2={logistic['l2']:g}, "
            f"val error={logistic['final_val_error']:.4f}"
        )
    if svm is None:
        print("  SVM: no eligible model")
    else:
        print(
            f"  SVM: C={svm['C']:g}, "
            f"val error={svm['final_val_error']:.4f}"
        )
    if network is None:
        print("  network: no eligible configuration")
    else:
        print(
            f"  network: h={network['hidden']}, l2={network['l2']:g}, "
            f"mean val error={network['mean_val_error']:.4f} "
            f"(sd={network['std_val_error']:.4f}, "
            f"seeds={[run['seed'] for run in network['runs']]})"
        )

    mapped = results.get("mapped_logistic")
    if mapped is not None:
        mapped_selected = mapped["selected"]
        if mapped_selected is None:
            print("  mapped logistic: no eligible model")
        else:
            print(
                f"  mapped logistic ({mapped['feature_map']}): "
                f"l2={mapped_selected['l2']:g}, "
                f"val error={mapped_selected['final_val_error']:.4f}"
            )


def train_all(
    datasets: tuple[str, ...] = DATASETS,
) -> tuple[dict[str, Any], dict[str, dict[str, dict[Any, Any]]]]:
    """Train every configuration on every requested dataset."""
    all_results: dict[str, Any] = {}
    all_models: dict[str, dict[str, dict[Any, Any]]] = {}

    for name in datasets:
        results, models = train_dataset(name)
        all_results[name] = results
        all_models[name] = models
        _print_selection(name, results)

    payload = {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "datasets": list(datasets),
            "n_updates": N_UPDATES,
            "grids": {
                "logistic_l2": [float(value) for value in LOGISTIC_L2_CHOICES],
                "network_hidden": [int(value) for value in NETWORK_HIDDEN_CHOICES],
                "network_l2": [float(value) for value in NETWORK_L2_CHOICES],
                "network_seeds": [int(value) for value in NETWORK_SEEDS],
                "svm_C": [float(value) for value in SVM_C_CHOICES],
            },
            "selection": {
                "logistic": (
                    "smallest final validation classification error; "
                    "ties prefer the larger l2"
                ),
                "svm": (
                    "smallest final validation classification error; "
                    "ties prefer the smaller C"
                ),
                "network": (
                    "smallest mean final validation classification error over "
                    "seeds 0, 1, 2; ties prefer smaller h, then larger l2; all "
                    "three runs of the chosen configuration are kept"
                ),
                "mapped_logistic": (
                    "same grid and rule as logistic regression on the original "
                    "inputs: smallest final validation classification error; "
                    "ties prefer the larger l2"
                ),
            },
            "experiment_b": {
                "datasets": list(MAPPED_DATASETS),
                "feature_maps": {
                    name: FEATURE_MAPS[name] for name in MAPPED_DATASETS
                },
                "standardization": (
                    "A new standardizer is fitted on the mapped training "
                    "features (ddof=0, zero scale replaced by 1) and applied "
                    "unchanged to the mapped validation and test features."
                ),
            },
            "note": (
                "Selection uses only the validation split. Mapped test features "
                "are prepared for Experiment C but the test split is not "
                "evaluated or used for selection here."
            ),
        },
        "datasets": all_results,
    }
    return payload, all_models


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
        "datasets",
        nargs="*",
        choices=DATASETS,
        default=list(DATASETS),
        help="datasets to train on (default: all three)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"JSON output path (default: {DEFAULT_OUTPUT})",
    )
    args = parser.parse_args(argv)

    payload, _ = train_all(tuple(args.datasets))
    output = save_results(payload, args.output)
    print(f"\nSaved validation results for every candidate to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Experiment C (Section 5.3): test-set evaluation, training curves, timing.

The hyperparameters are **frozen**: they are read from ``train_results.json``,
which was produced by ``train.py`` using the validation split only. This script
does not select anything again and never looks at the test split to choose a
model. It re-trains the selected models on the original training split (the
fitted models are not serialized by ``train.py``), evaluates them on the
training, validation and test splits, and records the wall-clock training time.

What is reported
----------------
* For every dataset and every selected model (logistic regression, the ReLU
  network, the linear SVM, and, for XOR and circles, the mapped-feature
  logistic regression): classification error on all three splits, and the
  unregularized mean binary cross-entropy on all three splits for the two
  handwritten models (the SVM exposes scores, not probabilities, so its
  cross-entropy is blank).
* Wall-clock training time for the handwritten models only. The timer covers
  parameter initialization and exactly the 1,000 gradient computations and
  parameter updates; every diagnostic evaluation (training/validation losses,
  objectives and classification errors) is excluded. Each selected model is
  re-trained a few times with the same seed and data and the median is
  reported. The SVM's time is not recorded because it comes from a library
  solver and is not comparable with the two gradient-descent implementations.
* The per-update training curves for the noisy dataset chosen before viewing
  test results (circles): regularized training objective, unregularized
  validation cross-entropy, training classification error and validation
  classification error, for the selected logistic model and for the three
  seeds of the selected network configuration.

The script also checks that re-training reproduces the final diagnostics stored
in ``train_results.json``; a mismatch means the frozen choices no longer match
the recorded runs and is reported as an error.

Run from the repository root::

    python src/experiment_c.py
    python src/experiment_c.py --results src/results/train_results.json \\
        --output src/results/experiment_c.json
"""
from __future__ import annotations

import argparse
import csv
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
from load_data import load_archive
from models import (
    N_UPDATES,
    LinearSVM,
    LogisticRegression,
    ReLUNetwork,
)
from standardize import DATA_DIR, SPLITS, Standardizer, load_standardized

DATASETS = ("linear", "xor", "circles")
MAPPED_DATASETS = tuple(FEATURE_MAPS)

#: Noisy dataset fixed *before* any test result is inspected (Section 5.3).
NOISY_DATASET = "circles"

DEFAULT_RESULTS = SRC_DIR / "results" / "train_results.json"
DEFAULT_OUTPUT = SRC_DIR / "results" / "experiment_c.json"
DEFAULT_TABLE = SRC_DIR / "results" / "experiment_c_table.csv"
DEFAULT_FIGURE_DIR = SRC_DIR / "results" / "figures"

#: Re-training must reproduce the frozen runs to this absolute tolerance.
CONSISTENCY_ATOL = 1e-9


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


def _final_metrics(history) -> dict[str, float]:
    """Return the last recorded value of every diagnostic column."""
    arrays = history.as_arrays()
    return {
        name: float(values[-1]) for name, values in arrays.items() if name != "update"
    }


def _history_payload(history) -> dict[str, list[float]]:
    """Return the full per-update diagnostics as plain lists."""
    return {name: values.tolist() for name, values in history.as_arrays().items()}


def _check_consistency(
    label: str, history, expected_final: dict[str, Any]
) -> dict[str, Any]:
    """Verify that a re-trained run reproduces its frozen final diagnostics.

    ``expected_final`` uses the ``train_results.json`` names (``final_val_bce``
    etc.); the history uses the bare metric names. Any mismatch larger than
    ``CONSISTENCY_ATOL`` is a hard error because the frozen selection would no
    longer describe the runs being reported.
    """
    final = _final_metrics(history)
    diffs: dict[str, float] = {}
    for key, expected in expected_final.items():
        if not key.startswith("final_") or expected is None:
            continue
        metric = key[len("final_") :]
        if metric not in final:
            continue
        diffs[metric] = abs(final[metric] - float(expected))

    worst = max(diffs.values(), default=0.0)
    if worst > CONSISTENCY_ATOL:
        raise RuntimeError(
            f"{label}: re-trained run does not reproduce train_results.json "
            f"(max |difference| = {worst:g} > {CONSISTENCY_ATOL:g}); "
            "re-run src/train.py before Experiment C"
        )
    return {
        "max_abs_difference": worst,
        "metrics_compared": sorted(diffs),
        "tolerance": CONSISTENCY_ATOL,
    }


def _evaluate_splits(
    model: LogisticRegression | ReLUNetwork | LinearSVM,
    splits: dict[str, np.ndarray],
    labels: dict[str, np.ndarray],
    *,
    probabilities: bool,
) -> dict[str, dict[str, Any]]:
    """Classification error (and BCE) of ``model`` on train, validation, test."""
    evaluation: dict[str, dict[str, Any]] = {}
    for split in SPLITS:
        U, y = splits[split], labels[split]
        error = float(np.mean(model.predict(U) != y))
        record: dict[str, Any] = {"error": error, "accuracy": 1.0 - error}
        if probabilities:
            record["bce"] = float(model.loss(U, y))
            if split == "train":
                record["objective"] = float(model.objective(U, y))
        else:
            record["bce"] = None
            record["objective"] = None
        evaluation[split] = record
    return evaluation


def _aggregate_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean and sample standard deviation over the fixed network seeds."""
    aggregate: dict[str, Any] = {}
    for split in SPLITS:
        for metric in ("error", "bce", "accuracy"):
            values = [run["splits"][split][metric] for run in runs]
            if all(value is not None for value in values):
                aggregate[f"{split}_{metric}_mean"] = float(np.mean(values))
                aggregate[f"{split}_{metric}_std"] = float(np.std(values, ddof=1))
            else:
                aggregate[f"{split}_{metric}_mean"] = None
                aggregate[f"{split}_{metric}_std"] = None
    times = [run["train_time_seconds"] for run in runs]
    aggregate["train_time_seconds_mean"] = float(np.mean(times))
    aggregate["train_time_seconds_std"] = float(np.std(times, ddof=1))
    return aggregate


def _train_logistic(
    U: dict[str, np.ndarray],
    y: dict[str, np.ndarray],
    l2: float,
    timing_repeats: int,
) -> tuple[dict[str, Any], Any]:
    """Re-train one selected logistic regression and evaluate every split."""
    model = LogisticRegression(l2=l2)
    history = model.fit(U["train"], y["train"], U["val"], y["val"])
    record = {
        "hyperparameters": {"l2": float(l2)},
        "train_time_seconds_runs": [float(model.train_time_seconds_)],
        "splits": _evaluate_splits(model, U, y, probabilities=True),
        "history": _history_payload(history),
    }
    for _ in range(max(timing_repeats, 1) - 1):
        repeat = LogisticRegression(l2=l2)
        repeat.fit(U["train"], y["train"], U["val"], y["val"])
        record["train_time_seconds_runs"].append(float(repeat.train_time_seconds_))
    record["train_time_seconds"] = float(
        np.median(record["train_time_seconds_runs"])
    )
    return record, history


def _train_network(
    U: dict[str, np.ndarray],
    y: dict[str, np.ndarray],
    hidden: int,
    l2: float,
    seeds: list[int],
    timing_repeats: int,
) -> tuple[dict[str, Any], list[Any]]:
    """Re-train all seeds of the selected network configuration."""
    runs: list[dict[str, Any]] = []
    histories: list[Any] = []
    for seed in seeds:
        model = ReLUNetwork(hidden=hidden, l2=l2, seed=seed)
        history = model.fit(U["train"], y["train"], U["val"], y["val"])
        histories.append(history)
        times = [float(model.train_time_seconds_)]
        for _ in range(max(timing_repeats, 1) - 1):
            repeat = ReLUNetwork(hidden=hidden, l2=l2, seed=seed)
            repeat.fit(U["train"], y["train"], U["val"], y["val"])
            times.append(float(repeat.train_time_seconds_))
        runs.append(
            {
                "seed": int(seed),
                "train_time_seconds": float(np.median(times)),
                "train_time_seconds_runs": times,
                "splits": _evaluate_splits(model, U, y, probabilities=True),
                "history": _history_payload(history),
            }
        )
    record = {
        "hyperparameters": {"hidden": int(hidden), "l2": float(l2)},
        "seeds": [int(seed) for seed in seeds],
        "runs": runs,
        "aggregate": _aggregate_runs(runs),
    }
    return record, histories


def _train_svm(
    U: dict[str, np.ndarray],
    y: dict[str, np.ndarray],
    C: float,
) -> dict[str, Any]:
    """Re-train the selected linear SVM; its timing is intentionally omitted."""
    model = LinearSVM(C=C)
    model.fit(U["train"], y["train"])
    return {
        "hyperparameters": {"C": float(C)},
        # The library solver's time is not comparable with the handwritten
        # gradient-descent implementations, so it is not recorded.
        "train_time_seconds": None,
        "splits": _evaluate_splits(model, U, y, probabilities=False),
    }


def evaluate_dataset(
    name: str, frozen: dict[str, Any], timing_repeats: int
) -> dict[str, Any]:
    """Evaluate every selected model of one dataset on the test split."""
    _, splits, labels = load_standardized(name)

    result: dict[str, Any] = {"dataset": name}

    # --- Logistic regression (selected lambda) -----------------------------
    selected = frozen["logistic"]["selected"]
    if selected is None:
        raise RuntimeError(f"{name}: no logistic model was selected")
    result["logistic"], history = _train_logistic(
        splits, labels, selected["l2"], timing_repeats
    )
    result["logistic"]["consistency"] = _check_consistency(
        f"{name}/logistic", history, selected
    )

    # --- ReLU network (selected h, lambda; all three fixed seeds) ----------
    selected = frozen["network"]["selected"]
    if selected is None:
        raise RuntimeError(f"{name}: no network configuration was selected")
    seeds = [int(run["seed"]) for run in selected["runs"]]
    result["network"], histories = _train_network(
        splits,
        labels,
        selected["hidden"],
        selected["l2"],
        seeds,
        timing_repeats,
    )
    result["network"]["consistency"] = [
        _check_consistency(
            f"{name}/network/seed={run['seed']}",
            history,
            expected,
        )
        for run, history, expected in zip(
            result["network"]["runs"], histories, selected["runs"]
        )
    ]

    # --- Linear SVM (selected C) -------------------------------------------
    selected = frozen["svm"]["selected"]
    if selected is None:
        raise RuntimeError(f"{name}: no SVM was selected")
    result["svm"] = _train_svm(splits, labels, selected["C"])

    # --- Experiment B mapped-feature logistic regression -------------------
    if name in MAPPED_DATASETS:
        mapped_frozen = frozen.get("mapped_logistic")
        if mapped_frozen is None or mapped_frozen.get("selected") is None:
            raise RuntimeError(f"{name}: no mapped-feature logistic was selected")
        data = load_archive(DATA_DIR / f"{name}.npz")
        mapped = map_splits(name, data)
        stored = mapped_frozen["standardizer"]
        standardizer = Standardizer(
            np.asarray(stored["mean"], dtype=float),
            np.asarray(stored["scale"], dtype=float),
        )
        U = {split: standardizer.transform(mapped[split]) for split in SPLITS}
        y = {split: data[f"y_{split}"] for split in SPLITS}
        result["mapped_logistic"], history = _train_logistic(
            U, y, mapped_frozen["selected"]["l2"], timing_repeats
        )
        result["mapped_logistic"]["feature_map"] = mapped_frozen["feature_map"]
        result["mapped_logistic"]["consistency"] = _check_consistency(
            f"{name}/mapped_logistic", history, mapped_frozen["selected"]
        )
    else:
        result["mapped_logistic"] = None

    return result


def _fmt(value: Any, digits: int = 4) -> str:
    """Format a number for the console/CSV table, or blank for ``None``."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return f"{float(value):.{digits}f}"


def _mean_std(mean: Any, std: Any, digits: int = 4) -> str:
    """Render ``mean +/- std`` for a network aggregate."""
    if mean is None:
        return ""
    if std is None:
        return _fmt(mean, digits)
    return f"{float(mean):.{digits}f} +/- {float(std):.{digits}f}"


def build_table(payload: dict[str, Any]) -> list[dict[str, str]]:
    """Flatten the per-dataset results into the compact Section 6 table."""
    rows: list[dict[str, str]] = []
    for name in payload["meta"]["datasets"]:
        result = payload["datasets"][name]

        logistic = result["logistic"]
        rows.append(
            {
                "dataset": name,
                "model": "logistic",
                "hyperparameters": f"lambda={logistic['hyperparameters']['l2']:g}",
                "train_error": _fmt(logistic["splits"]["train"]["error"]),
                "val_error": _fmt(logistic["splits"]["val"]["error"]),
                "test_error": _fmt(logistic["splits"]["test"]["error"]),
                "test_bce": _fmt(logistic["splits"]["test"]["bce"]),
                "train_time_seconds": _fmt(logistic["train_time_seconds"]),
                "notes": "",
            }
        )

        network = result["network"]
        aggregate = network["aggregate"]
        rows.append(
            {
                "dataset": name,
                "model": "network",
                "hyperparameters": (
                    f"h={network['hyperparameters']['hidden']}, "
                    f"lambda={network['hyperparameters']['l2']:g}"
                ),
                "train_error": _mean_std(
                    aggregate["train_error_mean"], aggregate["train_error_std"]
                ),
                "val_error": _mean_std(
                    aggregate["val_error_mean"], aggregate["val_error_std"]
                ),
                "test_error": _mean_std(
                    aggregate["test_error_mean"], aggregate["test_error_std"]
                ),
                "test_bce": _mean_std(
                    aggregate["test_bce_mean"], aggregate["test_bce_std"]
                ),
                "train_time_seconds": _mean_std(
                    aggregate["train_time_seconds_mean"],
                    aggregate["train_time_seconds_std"],
                ),
                "notes": "mean +/- sample sd over seeds 0, 1, 2",
            }
        )

        svm = result["svm"]
        rows.append(
            {
                "dataset": name,
                "model": "svm",
                "hyperparameters": f"C={svm['hyperparameters']['C']:g}",
                "train_error": _fmt(svm["splits"]["train"]["error"]),
                "val_error": _fmt(svm["splits"]["val"]["error"]),
                "test_error": _fmt(svm["splits"]["test"]["error"]),
                "test_bce": "",
                "train_time_seconds": "",
                "notes": "scores only; time not recorded",
            }
        )

        mapped = result["mapped_logistic"]
        if mapped is not None:
            rows.append(
                {
                    "dataset": name,
                    "model": "mapped logistic",
                    "hyperparameters": (
                        f"lambda={mapped['hyperparameters']['l2']:g}"
                    ),
                    "train_error": _fmt(mapped["splits"]["train"]["error"]),
                    "val_error": _fmt(mapped["splits"]["val"]["error"]),
                    "test_error": _fmt(mapped["splits"]["test"]["error"]),
                    "test_bce": _fmt(mapped["splits"]["test"]["bce"]),
                    "train_time_seconds": _fmt(mapped["train_time_seconds"]),
                    "notes": mapped["feature_map"],
                }
            )
    return rows


def write_table(rows: list[dict[str, str]], path: Path) -> Path:
    """Write the compact table as CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "dataset",
        "model",
        "hyperparameters",
        "train_error",
        "val_error",
        "test_error",
        "test_bce",
        "train_time_seconds",
        "notes",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return path


def plot_training_curves(curves: dict[str, Any], directory: Path) -> list[Path]:
    """Plot the four Section 5.3 curves for the selected models on circles."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    panels = (
        ("objective", "Regularized training objective", "objective"),
        ("val_bce", "Unregularized validation cross-entropy", "mean BCE"),
        ("train_error", "Training classification error", "error"),
        ("val_error", "Validation classification error", "error"),
    )

    logistic = curves["logistic"]
    network_runs = curves["network"]
    seed_styles = ("-", "--", ":")

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.5), constrained_layout=True)
    for axis, (metric, title, ylabel) in zip(axes.ravel(), panels):
        axis.plot(
            logistic["update"],
            logistic[metric],
            color="C0",
            linewidth=2.2,
            label=f"logistic (lambda={curves['logistic_l2']:g})",
        )
        for index, run in enumerate(network_runs):
            axis.plot(
                run["history"]["update"],
                run["history"][metric],
                color="C1",
                linewidth=1.2,
                linestyle=seed_styles[index % len(seed_styles)],
                label=f"network seed {run['seed']}",
            )
        axis.set_title(title)
        axis.set_xlabel("gradient update")
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8, frameon=False)

    fig.suptitle(
        f"Experiment C: selected models on the noisy {curves['dataset']} dataset "
        f"(network h={curves['network_hidden']}, lambda={curves['network_l2']:g})",
        fontsize=11,
    )

    outputs = []
    for suffix in ("png", "pdf"):
        path = directory / f"experiment_c_{curves['dataset']}_training_curves.{suffix}"
        fig.savefig(path, dpi=160)
        outputs.append(path)
    plt.close(fig)
    return outputs


def run(
    results_path: Path, timing_repeats: int = 3
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """Evaluate all selected models and assemble the Experiment C payload."""
    results_path = Path(results_path)
    frozen = json.loads(results_path.read_text(encoding="utf-8"))
    if frozen.get("meta", {}).get("n_updates") != N_UPDATES:
        raise RuntimeError(
            f"{results_path} was not produced with the prescribed {N_UPDATES} updates"
        )

    datasets = {
        name: evaluate_dataset(name, frozen["datasets"][name], timing_repeats)
        for name in DATASETS
    }

    noisy = datasets[NOISY_DATASET]
    curves = {
        "dataset": NOISY_DATASET,
        "logistic_l2": noisy["logistic"]["hyperparameters"]["l2"],
        "network_hidden": noisy["network"]["hyperparameters"]["hidden"],
        "network_l2": noisy["network"]["hyperparameters"]["l2"],
        "logistic": noisy["logistic"]["history"],
        "network": [
            {"seed": run["seed"], "history": run["history"]}
            for run in noisy["network"]["runs"]
        ],
    }

    payload = {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "experiment": "C (Section 5.3)",
            "source_results": str(results_path),
            "datasets": list(DATASETS),
            "n_updates": N_UPDATES,
            "frozen_selection": (
                "Hyperparameters are read from train_results.json and were "
                "selected on the validation split only. No test result is used "
                "for selection."
            ),
            "noisy_dataset": NOISY_DATASET,
            "noisy_dataset_choice": (
                "Fixed before inspecting any test result, as required."
            ),
            "error_definition": (
                "E_S = mean(1{prediction != label}) with predictions "
                "1{probability >= 1/2} for the handwritten models and "
                "SVC.predict for the SVM."
            ),
            "cross_entropy": (
                "Mean binary cross-entropy without the weight penalty for "
                "logistic regression, mapped-feature logistic regression and the "
                "network. The SVM exposes scores, not probabilities, so its "
                "cross-entropy is blank."
            ),
            "timing": {
                "clock": "time.perf_counter()",
                "included": (
                    "parameter initialization and the gradient computation plus "
                    "parameter update of the 1,000 full-gradient updates"
                ),
                "excluded": (
                    "all diagnostic evaluations: training/validation losses, "
                    "objectives and classification errors, including the "
                    "per-update training-loss divergence check"
                ),
                "repeats": int(timing_repeats),
                "summary": (
                    "median over independent re-trains of the selected model "
                    "with the same seed and data"
                ),
                "svm_recorded": False,
                "svm_note": (
                    "The library SVM solver is not timed; its runtime is not a "
                    "direct comparison with the two gradient-descent "
                    "implementations."
                ),
            },
            "consistency": (
                "Re-trained selected models reproduce the final diagnostics in "
                f"train_results.json to within {CONSISTENCY_ATOL:g}."
            ),
        },
        "datasets": datasets,
        "training_curves": curves,
    }
    return payload, build_table(payload)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        type=Path,
        default=DEFAULT_RESULTS,
        help=f"frozen selection from train.py (default: {DEFAULT_RESULTS})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"JSON output path (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--table",
        type=Path,
        default=DEFAULT_TABLE,
        help=f"compact CSV table path (default: {DEFAULT_TABLE})",
    )
    parser.add_argument(
        "--figures",
        type=Path,
        default=DEFAULT_FIGURE_DIR,
        help=f"figure directory (default: {DEFAULT_FIGURE_DIR})",
    )
    parser.add_argument(
        "--no-figures",
        action="store_true",
        help="skip figure generation (matplotlib not needed)",
    )
    parser.add_argument(
        "--timing-repeats",
        type=int,
        default=3,
        help=(
            "number of identical re-trains used to time each selected model; "
            "the median is reported (default: 3)"
        ),
    )
    args = parser.parse_args(argv)
    if args.timing_repeats < 1:
        parser.error("--timing-repeats must be at least 1")

    payload, rows = run(args.results, args.timing_repeats)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(_jsonable(payload), handle, indent=2, allow_nan=False)
        handle.write("\n")

    table_path = write_table(rows, args.table)

    figure_paths: list[Path] = []
    if not args.no_figures:
        figure_paths = plot_training_curves(payload["training_curves"], args.figures)

    print(f"\nExperiment C: selected models on the test split")
    print(
        f"{'dataset':<8} {'model':<15} {'train':>8} {'val':>8} {'test':>8} "
        f"{'test BCE':>9} {'time (s)':>12}"
    )
    for row in rows:
        print(
            f"{row['dataset']:<8} {row['model']:<15} "
            f"{row['train_error']:>8} {row['val_error']:>8} "
            f"{row['test_error']:>8} {row['test_bce']:>9} "
            f"{row['train_time_seconds']:>12}"
        )

    print(f"\nSaved results to {args.output}")
    print(f"Saved compact table to {table_path}")
    for path in figure_paths:
        print(f"Saved figure to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Section 6.2: decision regions and boundaries in the original input plane.

For every dataset this script draws, on a common 2-D prediction grid, the
selected logistic regression, the selected linear SVM and the selected ReLU
network. For XOR and circles it also draws the selected mapped-feature
logistic regression (Experiment B). The grid lives in the **raw** input
coordinates, so all models are shown in the same plane even though they are
trained on standardized (and, for the mapped model, mapped) features.

Choices are frozen: the hyperparameters are read from ``train_results.json``,
which was produced by ``train.py`` using the validation split only. Nothing is
selected again and the test split is never inspected. Each selected model is
re-trained on the original training split.

Conventions required by Section 6.2:

* training observations only are plotted as points;
* within a dataset every panel shares the same axis limits;
* class 0 is always blue, class 1 is always red, with the same tints for the
  decision regions in every panel;
* the network panel always shows **seed 0** of the selected configuration and
  says so in its title, so no attractive boundary is chosen after seeing test
  results.

A classifier that predicts a single class over the whole grid has no boundary
curve in view; the script detects this and labels the panel instead of drawing
a spurious contour.

Run from the repository root::

    python src/decision_regions.py
    python src/decision_regions.py --resolution 400
    python src/decision_regions.py --no-figures
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
sys.path[:0] = [str(SRC_DIR), str(ROOT_DIR)]

from features import FEATURE_MAPS, map_features, map_splits
from load_data import load_archive
from models import N_UPDATES, LinearSVM, LogisticRegression, ReLUNetwork
from standardize import DATA_DIR, Standardizer, load_standardized

DATASETS = ("linear", "xor", "circles")
MAPPED_DATASETS = tuple(FEATURE_MAPS)

DEFAULT_RESULTS = SRC_DIR / "results" / "train_results.json"
DEFAULT_OUTPUT = SRC_DIR / "results" / "decision_regions.json"
DEFAULT_GRIDS = SRC_DIR / "results" / "decision_regions_grids.npz"
DEFAULT_FIGURE_DIR = SRC_DIR / "results" / "figures"

#: Prediction-grid resolution per axis and padding around the training data.
GRID_RESOLUTION = 300
AXIS_MARGIN = 0.05

#: The network boundary is always drawn from this fixed seed (Section 6.2).
NETWORK_SEED = 0

#: Consistent colour convention: class 0 blue, class 1 red.
CLASS_COLORS = {0: "#18559b", 1: "#af2d2d"}
REGION_COLORS = {0: "#cfe0f3", 1: "#f2d0d0"}

#: LaTeX form of the prescribed maps, used only in figure titles.
FEATURE_MAPS_LATEX = {
    "xor": r"$\phi(x)=(x_1,\;x_2,\;x_1x_2)$",
    "circles": r"$\phi(x)=(x_1,\;x_2,\;x_1^2+x_2^2)$",
}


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


def _axis_limits(
    X_train: np.ndarray, margin: float = AXIS_MARGIN
) -> tuple[np.ndarray, np.ndarray]:
    """Padded raw-coordinate limits shared by every panel of one dataset."""
    low = X_train.min(axis=0)
    high = X_train.max(axis=0)
    span = high - low
    span[span == 0.0] = 1.0
    return low - margin * span, high + margin * span


def _make_grid(
    low: np.ndarray, high: np.ndarray, resolution: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(x1, x2, gx1, gx2)`` for a raw-coordinate prediction grid."""
    x1 = np.linspace(float(low[0]), float(high[0]), resolution)
    x2 = np.linspace(float(low[1]), float(high[1]), resolution)
    gx1, gx2 = np.meshgrid(x1, x2)  # shape (resolution, resolution)
    return x1, x2, gx1, gx2


def _make_entry(
    key: str,
    label: str,
    hyperparameters: dict[str, Any],
    model: Any,
    transform_raw: Callable[[np.ndarray], np.ndarray],
    train_U: np.ndarray,
    train_y: np.ndarray,
    *,
    score_mode: str = "decision",
    seed: int | None = None,
    feature_map: str | None = None,
) -> dict[str, Any]:
    """Package a fitted model with the raw-grid score/predict closures.

    ``score`` is a signed quantity whose zero level is the 0.5-probability
    boundary: the logistic/mapped logistic/SVM decision function, or the
    network output logit. ``classify`` reproduces the model's own prediction
    rule (``probability >= 1/2``, or ``SVC.predict``).
    """

    def score(raw: np.ndarray) -> np.ndarray:
        U = transform_raw(raw)
        if score_mode == "logit":
            _, _, logits, _ = model.forward(U)
            return np.asarray(logits)
        return np.asarray(model.decision_function(U))

    def classify(raw: np.ndarray) -> np.ndarray:
        return np.asarray(model.predict(transform_raw(raw)))

    train_error = float(np.mean(model.predict(train_U) != train_y))
    return {
        "key": key,
        "label": label,
        "hyperparameters": hyperparameters,
        "seed": seed,
        "feature_map": feature_map,
        "train_error": train_error,
        "train_accuracy": 1.0 - train_error,
        "score": score,
        "classify": classify,
    }


def _build_model_entries(
    name: str, frozen: dict[str, Any]
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    """Re-train the frozen selected models and prepare their grid predictors."""
    standardizer, splits, labels = load_standardized(name)
    U_train, y_train = splits["train"], labels["train"]
    data = load_archive(DATA_DIR / f"{name}.npz")
    X_train, y_train_raw = data["X_train"], data["y_train"]

    entries: list[dict[str, Any]] = []

    # --- Logistic regression on standardized original inputs -----------------
    logistic_selected = frozen["logistic"]["selected"]
    if logistic_selected is None:
        raise RuntimeError(f"{name}: no logistic model was selected")
    logistic_l2 = float(logistic_selected["l2"])
    logistic = LogisticRegression(l2=logistic_l2)
    logistic.fit(U_train, y_train)
    entries.append(
        _make_entry(
            "logistic",
            "logistic regression",
            {"l2": logistic_l2},
            logistic,
            standardizer.transform,
            U_train,
            y_train,
        )
    )

    # --- Linear SVM on standardized original inputs --------------------------
    svm_selected = frozen["svm"]["selected"]
    if svm_selected is None:
        raise RuntimeError(f"{name}: no SVM was selected")
    svm_C = float(svm_selected["C"])
    svm = LinearSVM(C=svm_C)
    svm.fit(U_train, y_train)
    entries.append(
        _make_entry(
            "svm",
            "linear SVM",
            {"C": svm_C},
            svm,
            standardizer.transform,
            U_train,
            y_train,
        )
    )

    # --- ReLU network, deliberately seed 0 of the selected configuration -----
    network_selected = frozen["network"]["selected"]
    if network_selected is None:
        raise RuntimeError(f"{name}: no network configuration was selected")
    hidden = int(network_selected["hidden"])
    network_l2 = float(network_selected["l2"])
    network = ReLUNetwork(hidden=hidden, l2=network_l2, seed=NETWORK_SEED)
    network.fit(U_train, y_train)
    entries.append(
        _make_entry(
            "network",
            "ReLU network",
            {"hidden": hidden, "l2": network_l2},
            network,
            standardizer.transform,
            U_train,
            y_train,
            score_mode="logit",
            seed=NETWORK_SEED,
        )
    )

    # --- Experiment B: mapped-feature logistic regression --------------------
    if name in MAPPED_DATASETS:
        mapped_frozen = frozen.get("mapped_logistic")
        if mapped_frozen is None or mapped_frozen.get("selected") is None:
            raise RuntimeError(f"{name}: no mapped-feature logistic was selected")
        mapped = map_splits(name, data)
        stored = mapped_frozen["standardizer"]
        mapped_standardizer = Standardizer(
            np.asarray(stored["mean"], dtype=float),
            np.asarray(stored["scale"], dtype=float),
        )
        mapped_train = mapped_standardizer.transform(mapped["train"])
        mapped_l2 = float(mapped_frozen["selected"]["l2"])
        mapped_logistic = LogisticRegression(l2=mapped_l2)
        mapped_logistic.fit(mapped_train, data["y_train"])

        def transform_mapped(raw: np.ndarray) -> np.ndarray:
            return mapped_standardizer.transform(map_features(name, raw))

        entries.append(
            _make_entry(
                "mapped_logistic",
                "mapped logistic regression",
                {"l2": mapped_l2},
                mapped_logistic,
                transform_mapped,
                mapped_train,
                data["y_train"],
                feature_map=mapped_frozen["feature_map"],
            )
        )

    return entries, X_train, y_train_raw


def evaluate_dataset(
    name: str, frozen: dict[str, Any], resolution: int = GRID_RESOLUTION
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Evaluate every selected model on the shared raw-coordinate grid."""
    entries, X_train, y_train = _build_model_entries(name, frozen)
    low, high = _axis_limits(X_train)
    x1, x2, gx1, gx2 = _make_grid(low, high, resolution)
    raw_grid = np.column_stack((gx1.ravel(), gx2.ravel()))

    grid_arrays: dict[str, np.ndarray] = {
        f"{name}_x1": x1,
        f"{name}_x2": x2,
    }
    models: list[dict[str, Any]] = []

    for entry in entries:
        score = np.asarray(entry["score"](raw_grid), dtype=float).reshape(gx1.shape)
        predicted = np.asarray(entry["classify"](raw_grid)).reshape(gx1.shape)
        predicted = predicted.astype(np.int64)
        boundary_present = bool(np.any(predicted == 0) and np.any(predicted == 1))
        constant_prediction = (
            None if boundary_present else int(predicted.flat[0])
        )

        grid_arrays[f"{name}_{entry['key']}_score"] = score
        grid_arrays[f"{name}_{entry['key']}_class"] = predicted.astype(np.int8)

        models.append(
            {
                "model": entry["key"],
                "label": entry["label"],
                "hyperparameters": entry["hyperparameters"],
                "seed": entry["seed"],
                "feature_map": entry["feature_map"],
                "train_error": entry["train_error"],
                "train_accuracy": entry["train_accuracy"],
                "grid": {
                    "score_min": float(np.min(score)),
                    "score_max": float(np.max(score)),
                    "score_zero_crossed": bool(
                        np.min(score) < 0.0 < np.max(score)
                    ),
                    "predicted_class_fraction": {
                        "0": float(np.mean(predicted == 0)),
                        "1": float(np.mean(predicted == 1)),
                    },
                    "boundary_present": boundary_present,
                    "constant_prediction": constant_prediction,
                },
            }
        )

    record = {
        "dataset": name,
        "axis_limits": {
            "x1": [float(low[0]), float(high[0])],
            "x2": [float(low[1]), float(high[1])],
        },
        "grid_resolution": int(resolution),
        "train_points": {
            "total": int(X_train.shape[0]),
            "class_counts": {
                "0": int(np.sum(y_train == 0)),
                "1": int(np.sum(y_train == 1)),
            },
        },
        "models": models,
    }
    return record, grid_arrays


def _model_title(
    model_record: dict[str, Any], dataset: str
) -> str:
    """Panel title naming the model, its frozen choice, and the network seed."""
    label = model_record["label"]
    hyperparameters = model_record["hyperparameters"]
    if model_record["model"] == "logistic":
        choice = rf"$\lambda={hyperparameters['l2']:g}$"
    elif model_record["model"] == "svm":
        choice = rf"$C={hyperparameters['C']:g}$"
    elif model_record["model"] == "network":
        choice = (
            rf"$h={hyperparameters['hidden']}$, "
            rf"$\lambda={hyperparameters['l2']:g}$, "
            rf"seed {model_record['seed']}"
        )
    else:
        choice = rf"$\lambda={hyperparameters['l2']:g}$"
    title = f"{label} ({choice})\ntrain error = {model_record['train_error']:.3f}"
    if model_record.get("feature_map") and dataset in FEATURE_MAPS_LATEX:
        title += f"\n{FEATURE_MAPS_LATEX[dataset]}"
    return title


def plot_dataset(
    record: dict[str, Any],
    grids: dict[str, np.ndarray],
    X_train: np.ndarray,
    y_train: np.ndarray,
    directory: Path,
) -> list[Path]:
    """Draw one multi-panel decision-region figure for ``record['dataset']``."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    name = record["dataset"]
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    x1 = grids[f"{name}_x1"]
    x2 = grids[f"{name}_x2"]
    models = record["models"]
    n_panels = len(models)

    fig, axes = plt.subplots(
        1,
        n_panels,
        figsize=(4.05 * n_panels, 4.35),
        constrained_layout=True,
        squeeze=False,
    )
    # Keep a clear gap between the figure suptitle and the panel titles.
    fig.set_constrained_layout_pads(h_pad=0.12)
    axes = axes.ravel()

    for axis, model_record in zip(axes, models):
        key = model_record["model"]
        score = grids[f"{name}_{key}_score"]
        predicted = grids[f"{name}_{key}_class"]

        axis.contourf(
            x1,
            x2,
            predicted,
            levels=[-0.5, 0.5, 1.5],
            colors=[REGION_COLORS[0], REGION_COLORS[1]],
            zorder=0,
        )
        if model_record["grid"]["boundary_present"]:
            axis.contour(
                x1,
                x2,
                score,
                levels=[0.0],
                colors="#222222",
                linewidths=1.5,
                zorder=2,
            )
        else:
            constant = model_record["grid"]["constant_prediction"]
            axis.text(
                0.5,
                0.5,
                f"constant prediction: class {constant}\n(no boundary in view)",
                transform=axis.transAxes,
                ha="center",
                va="center",
                fontsize=9,
                color="#222222",
                bbox={"boxstyle": "round,pad=0.35", "facecolor": "white",
                      "edgecolor": "#999999", "alpha": 0.9},
                zorder=4,
            )

        for label, color in CLASS_COLORS.items():
            rows = y_train == label
            axis.scatter(
                X_train[rows, 0],
                X_train[rows, 1],
                s=4,
                color=color,
                alpha=0.45,
                linewidths=0,
                rasterized=True,
                zorder=3,
            )

        axis.set_xlim(record["axis_limits"]["x1"])
        axis.set_ylim(record["axis_limits"]["x2"])
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlabel(r"$x_1$")
        axis.set_ylabel(r"$x_2$")
        axis.set_title(_model_title(model_record, name), fontsize=9.5)

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            markersize=5,
            markerfacecolor=CLASS_COLORS[label],
            markeredgewidth=0,
            label=f"class {label} observation",
        )
        for label in (0, 1)
    ]
    legend_handles.extend(
        [
            Patch(facecolor=REGION_COLORS[0], label="predicted class 0 region"),
            Patch(facecolor=REGION_COLORS[1], label="predicted class 1 region"),
            Line2D([0], [0], color="#222222", linewidth=1.5,
                   label="decision boundary"),
        ]
    )
    fig.legend(
        handles=legend_handles,
        loc="outside lower center",
        ncol=5,
        frameon=False,
        fontsize=8.5,
    )
    fig.suptitle(
        f"{name}: decision regions on the raw input plane "
        f"(training observations, {record['grid_resolution']}$\\times$"
        f"{record['grid_resolution']} grid)",
        fontsize=11,
    )

    outputs: list[Path] = []
    for suffix in ("png", "pdf"):
        path = directory / f"decision_regions_{name}.{suffix}"
        fig.savefig(path, dpi=170, bbox_inches="tight")
        outputs.append(path)
    plt.close(fig)
    return outputs


def run(
    results_path: Path,
    resolution: int = GRID_RESOLUTION,
    datasets: tuple[str, ...] = DATASETS,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Build the decision-region payload and the grids for ``datasets``."""
    results_path = Path(results_path)
    frozen = json.loads(results_path.read_text(encoding="utf-8"))
    if frozen.get("meta", {}).get("n_updates") != N_UPDATES:
        raise RuntimeError(
            f"{results_path} was not produced with the prescribed {N_UPDATES} updates"
        )

    records: dict[str, Any] = {}
    grids: dict[str, np.ndarray] = {}
    for name in datasets:
        record, dataset_grids = evaluate_dataset(
            name, frozen["datasets"][name], resolution
        )
        records[name] = record
        grids.update(dataset_grids)

    payload = {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "experiment": "Section 6.2 decision regions and boundaries",
            "source_results": str(results_path),
            "datasets": list(datasets),
            "grid_resolution": int(resolution),
            "axis_margin": AXIS_MARGIN,
            "network_seed": NETWORK_SEED,
            "network_seed_note": (
                "The network panel uses seed 0 of the selected (h, lambda) "
                "configuration. The seed is fixed in advance and is not chosen "
                "after inspecting the test split."
            ),
            "points": (
                "Only training observations (raw coordinates) are plotted; "
                "validation and test points are not shown."
            ),
            "prediction_rule": (
                "Class 1 if probability >= 1/2 (logit >= 0) for the handwritten "
                "models, and SVC.predict for the linear SVM."
            ),
            "boundary_definition": (
                "Zero contour of the model score: the logistic/mapped logistic "
                "decision function, the network output logit, and the SVM signed "
                "distance. A model that predicts a single class over the whole "
                "grid has no boundary in view and is labelled as constant."
            ),
            "colour_convention": (
                "class 0 = blue (#18559b), class 1 = red (#af2d2d); the filled "
                "regions use matching light tints in every panel."
            ),
            "frozen_selection": (
                "Hyperparameters are read from train_results.json and were "
                "selected on the validation split only. The test split is not "
                "used here."
            ),
        },
        "datasets": records,
    }
    return payload, grids


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "datasets",
        nargs="*",
        choices=DATASETS,
        default=list(DATASETS),
        help="datasets to draw (default: all three)",
    )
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
        "--grids",
        type=Path,
        default=DEFAULT_GRIDS,
        help=f"npz grid output path (default: {DEFAULT_GRIDS})",
    )
    parser.add_argument(
        "--figures",
        type=Path,
        default=DEFAULT_FIGURE_DIR,
        help=f"figure directory (default: {DEFAULT_FIGURE_DIR})",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=GRID_RESOLUTION,
        help=f"grid points per axis (default: {GRID_RESOLUTION})",
    )
    parser.add_argument(
        "--no-figures",
        action="store_true",
        help="skip figure generation (matplotlib not needed)",
    )
    args = parser.parse_args(argv)
    if args.resolution < 2:
        parser.error("--resolution must be at least 2")

    requested = list(args.datasets)
    payload, grids = run(args.results, args.resolution, tuple(requested))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(_jsonable(payload), handle, indent=2, allow_nan=False)
        handle.write("\n")

    np.savez_compressed(args.grids, **grids)

    figure_paths: list[Path] = []
    if not args.no_figures:
        for name in requested:
            data = load_archive(DATA_DIR / f"{name}.npz")
            figure_paths.extend(
                plot_dataset(
                    payload["datasets"][name],
                    grids,
                    data["X_train"],
                    data["y_train"],
                    args.figures,
                )
            )

    print("\nDecision regions: selected models on the raw input plane")
    for name in requested:
        record = payload["datasets"][name]
        print(f"\n=== {name} ===")
        for model in record["models"]:
            grid = model["grid"]
            seed = (
                f", seed {model['seed']}" if model["seed"] is not None else ""
            )
            boundary = (
                "boundary"
                if grid["boundary_present"]
                else f"constant class {grid['constant_prediction']}"
            )
            print(
                f"  {model['label']:<28} "
                f"train error={model['train_error']:.4f}  "
                f"grid: {boundary}{seed}; "
                f"P(class 1)={grid['predicted_class_fraction']['1']:.3f}"
            )

    print(f"\nSaved results to {args.output}")
    print(f"Saved prediction grids to {args.grids}")
    for path in figure_paths:
        print(f"Saved figure to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

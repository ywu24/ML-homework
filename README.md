# Machine Learning Homework

Implementation, experiments, and report for *From Linear Classifiers to Learned
Representations* (Machine Learning, MSc in Engineering in Computer Science and
Artificial Intelligence, Sapienza University of Rome).

The central question is when a classifier fails because it was not trained well
and when it fails because its model class cannot express a suitable decision
boundary. The project implements logistic regression and a one-hidden-layer
ReLU network in NumPy, compares them with a linear soft-margin SVM, and adds
prescribed nonlinear features by hand. Every model choice is made on the
validation split; the test split is used only after the choices are frozen.

## Quick start

From the repository root, with `data/` present, the whole pipeline is one
command:

```bash
python src/checks.py && python src/train.py && python src/experiment_c.py && python src/decision_regions.py
```

If your shell does not support `&&`, run the four stages separately:

```bash
python src/checks.py            # implementation checks; writes results/checks.json
python src/train.py             # candidate grid + validation-only selection
python src/experiment_c.py      # test evaluation, training curves, timing
python src/decision_regions.py  # decision regions and boundaries
```

- `checks.py` asserts the data shapes, labels, standardization, vectorized
  predictions, and gradient shapes before any experiment.
- `train.py` writes `src/results/train_results.json` with every candidate's
  validation metrics and per-update history.
- `experiment_c.py` reads the frozen selections and writes
  `src/results/experiment_c.json`, `src/results/experiment_c_table.csv`, and the
  training-curve figures.
- `decision_regions.py` reads the same frozen selections and writes the
  decision-region figures plus the numerical grids behind them.

Apart from generation timestamps and wall-clock timings, repeated runs reproduce
the same numerical results.

## Requirements

The recorded results use:

| Package         | Version |
| --------------- | ------- |
| Python          | 3.14.3  |
| `numpy`         | 2.4.4   |
| `scikit-learn`  | 1.8.0   |
| `matplotlib`    | 3.11.2  |

`scikit-learn` is used only for the linear SVM baseline and `matplotlib` only
for figures; everything else relies on NumPy and the standard library. Install
the third-party packages with:

```bash
python -m pip install numpy==2.4.4 scikit-learn==1.8.0 matplotlib==3.11.2
```

The LaTeX report additionally needs a TeX distribution with `latexmk` and
`biber`.

## Repository layout

```text
.
├── data/                  supplied archives, manifest, and data notes
├── src/                   implementation and experiment scripts
│   ├── checks.py          Section 4 implementation checks
│   ├── standardize.py     training-only standardization
│   ├── models.py          logistic regression, ReLU network, SVM wrapper
│   ├── features.py        prescribed XOR/circles feature maps
│   ├── train.py           candidate grids and validation-only selection
│   ├── experiment_c.py    test evaluation, curves, timing, results table
│   ├── decision_regions.py decision-region figures and grids
│   ├── processed_data/    standardized cache (generated)
│   └── results/           machine-readable results and figures (generated)
├── report/                LaTeX source, bibliography, compiled PDF
├── load_data.py           archive validation helper
├── generate_data.py       dataset regeneration helper
├── assets/                dataset preview
├── Homework - Final.pdf   original assignment PDF
└── README.md
```

## Data

`data/` contains `linear.npz`, `xor.npz`, and `circles.npz`. Each archive has
6,000 training, 2,000 validation, and 1,000 test examples, with `X_*` of shape
`(n, 2)` and dtype `float64`, and `y_*` of shape `(n,)` and dtype `int64` with
labels in `{0, 1}`. The `xor` and `circles` datasets contain deliberate label
noise (10% and 5% respectively), so a nonzero error floor is expected.

- `data/manifest.json` records the array shapes, dtypes, SHA-256 hashes, the
  generation seeds (`1101`, `1102`, `1103`), and the generator versions. The
  generator versions differ from the experiment environment in
  [Requirements](#requirements); the former describe how the fixed archives were
  created, the latter how the reported results were produced.
- `data/DATASET.md` describes the array format and preprocessing contract.
- `assets/dataset-preview.pdf` shows the raw training splits.

Validate the supplied archives with `python load_data.py`. To regenerate a
separate copy without touching `data/`:

```bash
python generate_data.py --output-dir regenerated
```

## Reproducibility details

- **Reproduction command:** the single command in [Quick start](#quick-start),
  or the four stages individually, run from the repository root.
- **Machine:** AMD Ryzen 5 4600H, 6 physical / 12 logical cores, Windows 11
  Home 10.0.26200.
- **Run time:** the full pipeline takes about 3 minutes end to end on the
  machine above (189 s in the recorded run, including all figures). Of this,
  `python src/experiment_c.py` takes about 64 s with the default three timing
  repeats and figure generation (`--timing-repeats 1` shortens the run).
  Selected-model wall-clock training times, with diagnostics excluded, are
  reported in `src/results/experiment_c_table.csv`; the library SVM is not
  timed.
- **Seeds:** every network `(h, λ)` configuration is trained with
  `np.random.default_rng(seed)` for seeds `0, 1, 2`, keeping the sample order
  fixed. Logistic regression starts from zero parameters and the linear SVM is
  deterministic, so neither requires an additional random seed. Data generation
  uses separate fixed seeds recorded in `data/manifest.json`.
- **Output locations:**
  - `src/results/checks.json` — measured evidence behind the implementation
    checks (shapes, class counts, standardization and prediction residuals,
    gradient shapes and magnitudes);
  - `src/results/train_results.json` — validation metrics and training history
    for every candidate;
  - `src/results/experiment_c.json` — selected-model test metrics, timings, and
    the circles training curves;
  - `src/results/experiment_c_table.csv` — the compact Section 6 table;
  - `src/results/decision_regions.json` — axis limits, train errors, predicted
    class fractions, boundary flags, and the network seed;
  - `src/results/decision_regions_grids.npz` — the numerical prediction grids
    behind the decision-region figures;
  - `src/results/figures/` — decision-region and training-curve figures in both
    `.png` and `.pdf` format.

The pipeline can be rerun end-to-end without manual edits or interactive model
selection: `train.py` freezes the choices in `train_results.json`, and both
downstream scripts read them from there.

## Report

The LaTeX source for the 4–6 page report is in `report/`; the compiled PDF is
`report/main.pdf`. The body (title through conclusion) is six pages; references
and the technical appendix follow. The report reuses the figures in
`src/results/figures/` and the compact table derived from
`src/results/experiment_c_table.csv`. Compile it with:

```bash
cd report
latexmk -pdf main.tex
```

See `report/README.md` for the file map, the mapping to the homework
requirements, and a pre-submission checklist.

## Preprocessing — `src/standardize.py`

Training-only coordinate standardization for the supplied datasets.

- `Standardizer.fit(X_train)` computes per-coordinate means and population
  standard deviations (`ddof=0`) from the training split only.
- `transform(X)` applies `u = (x - mean) / scale` using the stored fitted
  values, so validation/test data, new inputs, and plotting grids use exactly
  the same transformation.
- A zero standard deviation is replaced with `scale = 1`.
- Biases are separate model parameters; no column of ones is added to `X`.
- `standardize_splits(data)` fits once on `X_train` and transforms the `train`,
  `val`, and `test` arrays of an archive loaded from `data/`.

### Usage

```python
from standardize import Standardizer, standardize_splits

standardizer = Standardizer.fit(X_train)
U_train = standardizer.transform(X_train)
U_val = standardizer.transform(X_val)

# Keep the fitted values with the trained model.
model.standardizer = standardizer
```

Or, for an archive dictionary:

```python
standardizer, splits = standardize_splits(data)
U_train, U_val, U_test = splits["train"], splits["val"], splits["test"]
```

## Implementation checks — `src/checks.py`

Sanity checks for the three supplied datasets (`linear`, `xor`, `circles`).

- For every split: shape of `X`, `y` and `U` matches `EXPECTED` from
  `load_data.py`, all entries are finite, labels are `{0, 1}`, the cached labels
  are unchanged, and `U` equals `standardizer.transform(X)`.
- For the training split: per-coordinate mean ≈ 0 and standard deviation ≈ 1
  (tolerance `1e-12`).
- Each dataset is checked against the archive in `data/` and the standardized
  splits returned by `load_standardized`, so the cached `.npz` in
  `src/processed_data/` is validated too.
- Predictions for a few deterministic training examples are compared between the
  vectorized `decision_function`/`forward`/`predict_proba` paths and a separate
  per-example loop, for both `LogisticRegression` and `ReLUNetwork`.
- Every weight and bias gradient returned by `gradients` is checked against the
  shape of its parameter (`dw (d,)`, `db ()`; `dW1 (h, d)`, `db1 (h,)`,
  `dW2 (1, h)`, `db2 (1,)`) and for finite values.
- For XOR and circles, the prescribed Experiment B maps are checked against
  their definitions, and the mapped training features are verified to have mean
  ≈ 0 and standard deviation ≈ 1 after fitting a fresh standardizer.

Run it as a script:

```bash
python src/checks.py
python src/checks.py --output path/to/checks.json
```

Besides printing a one-line summary per dataset, the script writes every
measured value to `src/results/checks.json`, so the implementation-check table
in the report has a machine-readable source. The record includes the per-split
shapes and class counts, the maximum standardization and transform residuals,
the maximum vectorized-versus-loop prediction differences, and the gradient
shapes and magnitudes.

## Models — `src/models.py`

The three classifiers compared in Section 5, all on standardized features `U`
(biases are separate parameters, so no ones column is appended).

- Shared interface: `fit(U, y, U_val=None, y_val=None)`, `decision_function(U)`,
  `predict_proba(U)`, `predict(U)`, `loss(U, y)` (unregularized mean BCE) and
  `objective(U, y)` (BCE + `l2 * ||W||^2`, biases unpenalized).
- `TrainingHistory` stores per-update diagnostics column-wise
  (`objective`, `train_bce`, `train_error`, plus `val_bce`/`val_error`) and
  exports them with `as_arrays()` for plotting or `np.savez`.
- `LogisticRegression` and `ReLUNetwork` use full-batch gradient descent:
  exactly `N_UPDATES` updates, logging at update 0, every `RECORD_EVERY`
  updates, and the final iterate. Grids are prescribed in
  `LOGISTIC_L2_CHOICES`, `NETWORK_HIDDEN_CHOICES`, `NETWORK_L2_CHOICES`,
  `NETWORK_SEEDS` and `SVM_C_CHOICES`.
- `LinearSVM` wraps `sklearn.svm.SVC(kernel="linear")`; it exposes scores only,
  so it has no `predict_proba`/`loss`.
- `sigmoid`, `binary_cross_entropy_from_logits` and `classification_error` are
  module-level helpers. Cross-entropy is evaluated in logit space
  (`log(1 + exp(z))` via `np.logaddexp`), so saturated predictions stay finite
  and exact instead of collapsing to `nan` or being clipped at 1e-12.

Both handwritten models are fully implemented in `src/models.py`. Run from
`src/` or add `src/` to `PYTHONPATH` when importing the modules directly.

## Feature maps — `src/features.py`

Prescribed nonlinear maps applied to the **raw** coordinates of the XOR and
circles datasets:

- `phi_xor(x) = (x1, x2, x1*x2)`;
- `phi_circles(x) = (x1, x2, x1^2 + x2^2)`.

`map_features(name, X)` maps an `(n, 2)` array to `(n, 3)` and
`map_splits(name, data)` applies it to the raw train/validation/test arrays.
For each mapped dataset a fresh `Standardizer` is fitted on the mapped training
features and applied unchanged to the mapped validation and test features, as
required by Section 5.2. These maps are fixed model families, not features
chosen using the test split.

## Training and selection — `src/train.py`

Loads the three standardized datasets (using `src/processed_data/` when
present) and trains every candidate configuration on each dataset:

- 3 logistic regressions: `l2 ∈ {0, 1e-3, 1e-2}`;
- 12 networks: `h ∈ {2, 16}` × `l2 ∈ {0, 1e-3}` × seeds `{0, 1, 2}`;
- 3 linear SVMs: `C ∈ {0.1, 1, 10}`;
- for XOR and circles, 3 mapped-feature logistic regressions in the
  three-dimensional space of the prescribed map, using the same `l2` choices,
  learning rate, 1,000-update budget, and selection rule as the original-input
  logistic runs.

Selection uses only the validation split:

- logistic: smallest final validation error; ties prefer larger `l2`;
- SVM: smallest final validation error; ties prefer smaller `C`;
- network: smallest mean validation error over the three seeds; ties prefer
  smaller `h`, then larger `l2`. All three runs of the chosen configuration are
  retained;
- mapped-feature logistic: identical to the original-input logistic rule.

Every candidate's final validation metrics and per-update history are saved to
`src/results/train_results.json` so the selection can be verified. For XOR and
circles the JSON also contains a `mapped_logistic` block with the feature-map
description, the mapped-feature standardizer (`mean`/`scale`), every candidate,
and the selected `l2`. Mapped test features are prepared with that standardizer
for Experiment C, but the test split is never evaluated or used for selection.

```bash
python src/train.py
python src/train.py --output path/to/results.json
```

## Experiment C — `src/experiment_c.py`

Evaluates the **frozen** selections on the test splits and records the
training curves and wall-clock training time required by Section 5.3.

- Reads the selected hyperparameters from `src/results/train_results.json`
  (validation-only selection) and re-trains those models on the original
  training split. Nothing is re-selected and the validation/test splits are
  never used for fitting.
- Reports classification error on train/validation/test for every selected
  model (logistic, network, linear SVM, and, for XOR and circles,
  mapped-feature logistic). For the probability models it also reports the
  unregularized mean binary cross-entropy on each split; the SVM exposes scores
  only, so its cross-entropy is blank.
- Wall-clock training time is measured with `time.perf_counter()` around
  parameter initialization and the 1,000 gradient computations and parameter
  updates. All diagnostic evaluations (training/validation losses, objectives
  and classification errors) are excluded. Each selected model is re-trained
  three times with the same seed and data and the median is reported;
  `--timing-repeats` changes this. The SVM's time is not recorded because the
  library solver is not comparable with the two gradient-descent
  implementations.
- The noisy dataset is fixed to **circles** before any test result is
  inspected. For circles the script plots the regularized training objective,
  unregularized validation cross-entropy, training classification error and
  validation classification error over updates for the selected logistic model
  and for the three seeds of the selected network.
- Re-training is checked against the frozen final diagnostics in
  `train_results.json` (tolerance `1e-9`); a mismatch aborts with a clear
  error.

Outputs:

- `src/results/experiment_c.json` — machine-readable per-split errors,
  cross-entropies, timings, selected hyperparameters, consistency checks, and
  the per-update curves for circles;
- `src/results/experiment_c_table.csv` — the compact Section 6 table (network
  values are mean ± sample standard deviation over seeds 0, 1, 2);
- `src/results/figures/experiment_c_circles_training_curves.{png,pdf}` — the
  four training curves.

```bash
python src/experiment_c.py
python src/experiment_c.py --timing-repeats 5
python src/experiment_c.py --no-figures
```

Requires `numpy`, `scikit-learn` (SVM baseline) and `matplotlib` (figures).

## Decision regions — `src/decision_regions.py`

Implements the Section 6.2 evidence. For each dataset it draws, on one common
`300 × 300` prediction grid in the **raw** `(x1, x2)` input plane:

- the selected logistic regression;
- the selected linear SVM;
- the selected ReLU network, always at **seed 0** of the selected `(h, λ)`
  configuration (the seed is fixed in advance and identified in the title);
- for XOR and circles, the selected mapped-feature logistic regression from
  Experiment B.

The models are frozen from `src/results/train_results.json` (validation-only
selection) and re-trained on the original training split; the test split is not
used. The script plots training observations only, uses the same axis limits in
every panel of a dataset, and keeps a consistent colour convention: class 0 is
blue, class 1 is red, with matching light tints for the predicted regions.

Boundaries are the zero contour of the model score (logit / decision function /
SVM signed distance). If a model predicts a single class over the whole grid it
has no boundary in view; the panel is labelled as a constant classifier instead
of drawing a spurious contour.

Outputs:

- `src/results/figures/decision_regions_{linear,xor,circles}.{png,pdf}` — one
  multi-panel figure per dataset;
- `src/results/decision_regions.json` — axis limits, train errors, predicted
  class fractions, boundary/constant flags, and the network seed;
- `src/results/decision_regions_grids.npz` — the raw axes, per-model scores and
  predicted class grids behind the figures.

```bash
python src/decision_regions.py
python src/decision_regions.py xor --resolution 400
python src/decision_regions.py --no-figures
```

## Deliverables

- `src/` — Python implementation and experiment pipeline (NumPy; SVM via
  scikit-learn).
- `src/results/` — machine-readable numerical results and all report figures.
- `report/main.pdf` — the 4–6 page report (body), followed by references and
  an optional appendix.
- `README.md` — this file.

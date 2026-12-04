# Machine Learning Homework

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

## Section 4 checks — `src/checks.py`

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

Run it as a script (needs numpy):

```bash
python src/checks.py
```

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
- `sigmoid`, `binary_cross_entropy_from_logits`, `classification_error` and
  `numeric_gradient` are module-level helpers (the last for the Section 4
  gradient check). Cross-entropy is evaluated in logit space
  (`log(1 + exp(z))` via `np.logaddexp`), so saturated predictions stay finite
  and exact instead of collapsing to `nan` or being clipped at 1e-12.

Both handwritten models are fully implemented in `src/models.py`.

Run from `src/` or add `src/` to `PYTHONPATH`.

## Experiment B feature maps — `src/features.py`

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

Every candidate’s final validation metrics and per-update history are saved to
`src/results/train_results.json` so the selection can be verified. For XOR and
circles the JSON also contains a `mapped_logistic` block with the feature-map
description, the mapped-feature standardizer (`mean`/`scale`), every candidate,
and the selected `l2`. Mapped test features are prepared with that standardizer
for Experiment C, but the test split is never evaluated or used for selection.

```bash
python src/train.py
python src/train.py --output path/to/results.json
```

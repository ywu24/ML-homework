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

Run from `src/` or add `src/` to `PYTHONPATH`.

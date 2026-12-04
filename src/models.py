#!/usr/bin/env python3
"""The three classifiers compared in Section 5 of the homework.

The two handwritten models (logistic regression and the ReLU network) are
trained with full-batch gradient descent on standardized features ``U`` from
``standardize.py``. Biases are separate parameters, so ``U`` never gets a
column of ones appended. The linear SVM is a thin wrapper around scikit-learn.

Shared model interface
----------------------
``fit(U, y, U_val=None, y_val=None)``
    Run exactly ``n_updates`` full-gradient updates and return a
    :class:`TrainingHistory` with the diagnostics requested in Section 5.
``decision_function(U)`` / ``predict_proba(U)`` / ``predict(U)``
    Real-valued score, probability of class 1, and the 0.5-thresholded label.
``loss(U, y)``
    Unregularized mean binary cross-entropy, i.e. the reported predictive
    metric (Section 5.3).
``objective(U, y)``
    The optimized regularized training objective,
    ``loss(U, y) + l2 * ||W||^2``, with the biases left unpenalized.
"""

from __future__ import annotations

import sys
import time

import numpy as np

__all__ = [
    "sigmoid",
    "binary_cross_entropy_from_logits",
    "classification_error",
    "numeric_gradient",
    "TrainingHistory",
    "LogisticRegression",
    "ReLUNetwork",
    "LinearSVM",
]

EPSILON = 1e-12

#: Prescribed grids from the Section 5 table.
LOGISTIC_L2_CHOICES = (0.0, 1e-3, 1e-2)
NETWORK_HIDDEN_CHOICES = (2, 16)
NETWORK_L2_CHOICES = (0.0, 1e-3)
NETWORK_SEEDS = (0, 1, 2)
SVM_C_CHOICES = (0.1, 1.0, 10.0)

LOGISTIC_LEARNING_RATE = 0.1
NETWORK_LEARNING_RATE = 0.05
N_UPDATES = 1000
RECORD_EVERY = 10

"""
def sigmoid(x):
    return 1 / (1 + np.exp(-x))
"""


# stable sigmoid to avoid overflow to inf and RuntimeWarning
# results are identical to the naive version
def sigmoid(x):
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def binary_cross_entropy_from_logits(logits, y) -> float:
    """Mean binary cross-entropy computed directly from the logits.

    With ``p = sigmoid(z)`` the two terms are ``-log p = log(1 + exp(-z))`` and
    ``-log(1 - p) = log(1 + exp(z))``, so no probability is ever subtracted from
    one. Computing it in probability space is what breaks down here: ``p``
    rounds to exactly ``1`` around ``z = 37``, and then ``0 * log(0)`` turns
    into ``nan`` (or an ``inf`` that has to be hidden by clipping).
    """
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    # np.logaddexp(0, u) is log(1 + exp(u)) without overflowing for large u.
    return float(np.mean(y * np.logaddexp(0.0, -z) + (1.0 - y) * np.logaddexp(0.0, z)))


'''
def binary_cross_entropy(probability, y) -> float:
    """Mean binary cross-entropy of probabilities against 0/1 labels.

    Superseded by ``binary_cross_entropy_from_logits``: clipping the
    probabilities keeps the result finite, but caps the loss at
    ``-log(EPSILON)`` and misreports saturated predictions.
    """
    p = np.clip(np.asarray(probability, dtype=np.float64), EPSILON, 1.0 - EPSILON)
    y = np.asarray(y, dtype=np.float64)
    # np.log1p is a numerically stable way to compute the log of the complement of
    # a probability
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log1p(-p)))
'''


def classification_error(probability, y, threshold: float = 0.5) -> float:
    """Fraction of examples whose thresholded probability differs from ``y``."""
    return float(np.mean((np.asarray(probability) >= threshold) != np.asarray(y)))


'''
def numeric_gradient(function, parameter, eps: float = 1e-6) -> np.ndarray:
    """Central-difference gradient of ``function()`` with respect to ``parameter``.

    ``function`` takes no arguments and returns a scalar; ``parameter`` is
    perturbed in place and restored. Use it for the Section 4 gradient check.
    """
    gradient = np.zeros_like(parameter, dtype=np.float64)
    iterator = np.nditer(parameter, flags=["multi_index"])
    for _ in iterator:
        index = iterator.multi_index
        original = parameter[index]
        parameter[index] = original + eps
        plus = function()
        parameter[index] = original - eps
        minus = function()
        parameter[index] = original
        gradient[index] = (plus - minus) / (2.0 * eps)
    return gradient
'''


class TrainingHistory:
    """Per-update diagnostics, recorded as plain lists and exported as arrays.

    Metric names are free-form; ``fit`` should record ``objective``,
    ``train_bce`` and ``train_error`` always, plus ``val_bce`` and
    ``val_error`` when a validation split is supplied.
    """

    def __init__(self) -> None:
        self.updates: list[int] = []
        self.metrics: dict[str, list[float]] = {}

    def record(self, update: int, **metrics: float) -> None:
        """Append one diagnostic row at ``update``."""
        self.updates.append(int(update))
        for name, value in metrics.items():
            self.metrics.setdefault(name, []).append(float(value))

    def as_arrays(self) -> dict[str, np.ndarray]:
        """Return ``{"update": ..., <metric>: ...}`` for saving or plotting."""
        arrays: dict[str, np.ndarray] = {
            "update": np.asarray(self.updates, dtype=np.int64)
        }
        for name, values in self.metrics.items():
            arrays[name] = np.asarray(values, dtype=np.float64)
        return arrays


class LogisticRegression:
    """Binary logistic regression with an L2 penalty on the weights.

    Parameters
    ----------
    learning_rate : step size for full-batch gradient descent.
    l2 : penalty weight, ``l2 * ||w||^2``; the bias is not penalized.
    n_updates : number of full-gradient updates (1,000 in Section 5).
    record_every : diagnostic interval; update 0 and the final update are
        always recorded.

    Attributes (set by ``fit``)
    ---------------------------
    weights_ : shape ``(d,)``.
    bias_ : scalar.
    history_ : the returned :class:`TrainingHistory`.
    train_time_seconds_ : wall-clock seconds for initialization plus updates.

    The last attribute deliberately excludes every diagnostic evaluation
    (objectives, losses and classification errors, on training or validation
    data), so it measures the cost of parameter initialization and the
    ``n_updates`` full-gradient updates.
    """

    def __init__(
        self,
        learning_rate: float = LOGISTIC_LEARNING_RATE,
        l2: float = 0.0,  # defaults to 0 if not specified
        n_updates: int = N_UPDATES,
        record_every: int = RECORD_EVERY,
    ) -> None:
        self.learning_rate = float(learning_rate)
        self.l2 = float(l2)
        self.n_updates = int(n_updates)
        self.record_every = int(record_every)
        self.weights_: np.ndarray | None = None
        self.bias_: float = 0.0
        self.history_: TrainingHistory | None = None
        self.train_time_seconds_: float = 0.0

    def init_parameters(self, n_features: int) -> tuple[np.ndarray, float]:
        """Return ``(w, b)``; Section 5 starts every parameter at zero."""
        return (np.zeros(n_features, dtype=float), 0.0)

    def decision_function(self, U: np.ndarray) -> np.ndarray:
        """Return ``U @ weights_ + bias_``, shape ``(n,)``."""
        assert self.weights_ is not None, "call fit() first"
        return U @ self.weights_ + self.bias_

    def predict_proba(self, U: np.ndarray) -> np.ndarray:
        """Return ``sigmoid(decision_function(U))``, shape ``(n,)``."""
        return sigmoid(self.decision_function(U))

    def predict(self, U: np.ndarray) -> np.ndarray:
        """Return ``(predict_proba(U) >= 0.5)`` as an ``int64`` array."""
        return (self.predict_proba(U) >= 0.5).astype(np.int64)

    def loss(self, U: np.ndarray, y: np.ndarray) -> float:
        """Unregularized mean binary cross-entropy."""
        return binary_cross_entropy_from_logits(self.decision_function(U), y)

    def objective(self, U: np.ndarray, y: np.ndarray) -> float:
        """``loss(U, y) + l2 * ||weights_||^2``."""
        assert self.weights_ is not None, "call fit() first"
        return self.loss(U, y) + self.l2 * float(self.weights_ @ self.weights_)

    def gradients(self, U: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
        """Return ``(dObjective/dw, dObjective/db)`` of shapes ``(d,)`` and scalar."""
        err = self.predict_proba(U) - y
        n = U.shape[0]
        assert self.weights_ is not None, "call fit() first"
        reg = 2 * self.l2 * self.weights_  # regularization term

        # dObjective/dw
        dw = (U.T @ err) / n + reg

        # dObjective/db
        db = float(err.sum() / n)

        return (dw, db)

    def fit(
        self,
        U: np.ndarray,
        y: np.ndarray,
        U_val: np.ndarray | None = None,  # validation set U
        y_val: np.ndarray | None = None,  # validation set y
    ) -> TrainingHistory:
        """Run exactly ``n_updates`` updates and return the diagnostics.

        Record at update 0, every ``record_every`` updates, and after the last
        update: ``objective``, ``train_bce``, ``train_error`` and, when a
        validation split is given, ``val_bce`` and ``val_error``. Stop and
        report if the loss or a gradient becomes non-finite (Section 5).
        """
        U = np.asarray(U, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if (U_val is None) != (y_val is None):
            raise ValueError("U_val and y_val must be provided together")
        use_val = U_val is not None and y_val is not None
        if use_val:
            U_val = np.asarray(U_val, dtype=np.float64)
            y_val = np.asarray(y_val, dtype=np.float64)

        init_start = time.perf_counter()
        self.weights_, self.bias_ = self.init_parameters(U.shape[1])
        training_seconds = time.perf_counter() - init_start
        history = TrainingHistory()

        def report_non_finite(
            update: int,
            quantity: str,
            detail: str = "",
            *,
            stopping: bool = True,
        ) -> None:
            """Announce a non-finite value and whether it stops training."""
            suffix = f" ({detail})" if detail else ""
            action = "stopping training." if stopping else "continuing."
            print(
                f"LogisticRegression.fit: non-finite {quantity}{suffix} at "
                f"update {update}; {action}",
                file=sys.stderr,
            )

        def report_non_finite_metrics(
            update: int, metrics: dict[str, float], *, stopping: bool
        ) -> None:
            for name, value in metrics.items():
                if not np.isfinite(value):
                    report_non_finite(update, name, f"value={value}", stopping=stopping)

        def record(update: int, train_bce: float) -> dict[str, float]:
            """Snapshot the requested diagnostics at ``update``."""
            metrics = {
                "objective": self.objective(U, y),
                "train_bce": train_bce,  # use the precomputed value for efficiency
                "train_error": classification_error(self.predict_proba(U), y),
            }
            if use_val:
                metrics["val_bce"] = self.loss(U_val, y_val)
                metrics["val_error"] = classification_error(
                    self.predict_proba(U_val), y_val
                )
            history.record(update, **metrics)
            return metrics

        # Update 0 is the initialization, before any gradient step.
        metrics = record(0, self.loss(U, y))
        bad_init = [
            name
            for name in ("objective", "train_bce")
            if not np.isfinite(metrics[name])
        ]
        if bad_init:
            report_non_finite_metrics(0, metrics, stopping=True)
            self.history_ = history
            self.train_time_seconds_ = float(training_seconds)
            return history
        report_non_finite_metrics(0, metrics, stopping=False)

        for update in range(1, self.n_updates + 1):
            # Time only the gradient computation and the parameter update.
            # Every loss/error evaluation below is a diagnostic and is excluded.
            step_start = time.perf_counter()
            dw, db = self.gradients(U, y)
            dw_finite = bool(np.isfinite(dw).all())
            db_finite = bool(np.isfinite(db))
            gradients_finite = dw_finite and db_finite
            if gradients_finite:
                new_weights = self.weights_ - self.learning_rate * dw
                new_bias = self.bias_ - self.learning_rate * db
                weights_finite = bool(np.isfinite(new_weights).all())
                bias_finite = bool(np.isfinite(new_bias))
                update_finite = weights_finite and bias_finite
            training_seconds += time.perf_counter() - step_start

            if not dw_finite:
                report_non_finite(
                    update,
                    "gradient dObjective/dw",
                    f"{np.count_nonzero(~np.isfinite(dw))} non-finite entries",
                )
            if not db_finite:
                report_non_finite(update, "gradient dObjective/db", f"value={db}")
            if not gradients_finite:
                break

            # A step that makes the parameters non-finite is the divergence
            # point: keep the last finite iterate and stop.
            if not weights_finite:
                report_non_finite(
                    update,
                    "weights after update",
                    f"{np.count_nonzero(~np.isfinite(new_weights))} "
                    "non-finite entries",
                )
            if not bias_finite:
                report_non_finite(update, "bias after update", f"value={new_bias}")
            if not update_finite:
                break

            self.weights_ = new_weights
            self.bias_ = new_bias

            # Check the loss on every update
            train_bce = self.loss(U, y)
            if not np.isfinite(train_bce):
                report_non_finite(update, "train_bce", f"value={train_bce}")
                break

            if update % self.record_every == 0 or update == self.n_updates:
                metrics = record(update, train_bce)
                report_non_finite_metrics(update, metrics, stopping=False)

        self.history_ = history
        self.train_time_seconds_ = float(training_seconds)
        return history


class ReLUNetwork:
    """``U -> ReLU(U W1^T + b1) -> sigmoid(A1 W2^T + b2)``, one hidden layer.

    Initialization follows Section 3: ``W1`` of shape ``(h, d)`` has entries
    drawn independently from ``N(0, 2 / d)``, ``W2`` of shape ``(1, h)`` from
    ``N(0, 1 / h)`` (these are variances, so pass ``sqrt(2 / d)`` and
    ``sqrt(1 / h)`` as standard deviations), and all biases start at zero.

    Attributes (set by ``fit``)
    ---------------------------
    weights1_ : shape ``(h, d)``.
    biases1_ : shape ``(h,)``.
    weights2_ : shape ``(1, h)``.
    biases2_ : shape ``(1,)``.
    history_ : the returned :class:`TrainingHistory`.
    train_time_seconds_ : wall-clock seconds for initialization plus updates.

    The last attribute deliberately excludes every diagnostic evaluation
    (objectives, losses and classification errors, on training or validation
    data), so it measures the cost of parameter initialization and the
    ``n_updates`` full-gradient updates.
    """

    def __init__(
        self,
        hidden: int = 16,
        learning_rate: float = NETWORK_LEARNING_RATE,
        l2: float = 0.0,
        n_updates: int = N_UPDATES,
        record_every: int = RECORD_EVERY,
        seed: int = 0,
    ) -> None:
        self.hidden = int(hidden)
        self.learning_rate = float(learning_rate)
        self.l2 = float(l2)
        self.n_updates = int(n_updates)
        self.record_every = int(record_every)
        self.seed = int(seed)
        self.weights1_: np.ndarray | None = None
        self.biases1_: np.ndarray | None = None
        self.weights2_: np.ndarray | None = None
        self.biases2_: np.ndarray | None = None
        self.history_: TrainingHistory | None = None
        self.train_time_seconds_: float = 0.0

    def init_parameters(
        self, n_features: int, rng: np.random.Generator | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(W1, b1, W2, b2)`` drawn from a fresh ``default_rng(seed)``."""
        rng = np.random.default_rng(self.seed) if rng is None else rng
        W1 = np.asarray(
            [
                rng.normal(loc=0.0, scale=np.sqrt(2.0 / n_features), size=n_features)
                for i in range(self.hidden)
            ]
        )
        b1 = np.zeros(self.hidden)
        W2 = rng.normal(
            loc=0.0,
            scale=np.sqrt(1.0 / self.hidden),
            size=(1, self.hidden),
        )
        b2 = np.zeros(1)

        return (W1, b1, W2, b2)

    def forward(
        self, U: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(Z1, A1, Z2, p)``: hidden activations, logits, and probabilities."""
        # W1, b1, W2, b2 = self.init_parameters(U.shape[1])
        assert self.weights1_ is not None, "call fit() first"
        assert self.weights2_ is not None, "call fit() first"
        assert self.biases1_ is not None, "call fit() first"
        assert self.biases2_ is not None, "call fit() first"

        Z1 = (
            U @ self.weights1_.T + self.biases1_
        )  # (n,d) (d,h) @  = (n,h) -> (n,h) + (h,1) = (n,h)
        A1 = np.maximum(Z1, 0)  # ReLU
        Z2 = (
            A1 @ self.weights2_.T + self.biases2_
        )  # (n,h) @ (h,1) = (n,1) -> (n,1) + (1,1) = (n,1)
        p = sigmoid(Z2)

        return (Z1, A1, Z2.ravel(), p.ravel())  # ravel to transform from (n,1) to (n,)

    def predict_proba(self, U: np.ndarray) -> np.ndarray:
        """Return the output probabilities, shape ``(n,)``."""
        _, _, _, p = self.forward(U)
        return p

    def predict(self, U: np.ndarray) -> np.ndarray:
        """Return ``(predict_proba(U) >= 0.5)`` as an ``int64`` array."""
        return (self.predict_proba(U) >= 0.5).astype(np.int64)

    def loss(self, U: np.ndarray, y: np.ndarray) -> float:
        """Unregularized mean binary cross-entropy."""
        _, _, Z2, _ = self.forward(U)
        return binary_cross_entropy_from_logits(Z2, y)

    def objective(self, U: np.ndarray, y: np.ndarray) -> float:
        """``loss(U, y) + l2 * (||W1||^2 + ||W2||^2)``."""
        assert self.weights1_ is not None, "call fit() first"
        assert self.weights2_ is not None, "call fit() first"

        return self.loss(U, y) + self.l2 * float(
            np.sum(self.weights1_**2) + np.sum(self.weights2_**2)
        )

    def gradients(
        self, U: np.ndarray, y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(dW1, db1, dW2, db2)`` with the shapes of the parameters."""
        Z1, A1, Z2, p = self.forward(U)  # (n,h) (n,h) (n,) (n,)

        dZ2 = (p - y) / p.shape[0]  # (n,)

        dW2 = (
            dZ2[None, :] @ A1 + 2 * self.l2 * self.weights2_
        )  # (1,n) @ (n,h) = (1,h) -> (1,h) + (1,h) = (1,h)
        db2 = dZ2.sum(axis=0, keepdims=True)  # (n,) -> (1,)

        dZ1 = (
            dZ2[:, None] @ self.weights2_ * (Z1 > 0)
        )  # (n,1) @ (1,h) = (n,h) -> (n,h) * (n,h) = (n,h)

        dW1 = (
            dZ1.T @ U + 2 * self.l2 * self.weights1_
        )  # (h,n) @ (n,d) = (h,d) -> (h,d) + (h,d) = (h,d)
        db1 = dZ1.sum(axis=0)  # (n,h) -> (1,h) -> (h,)

        return (dW1, db1, dW2, db2)

    def fit(
        self,
        U: np.ndarray,
        y: np.ndarray,
        U_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> TrainingHistory:
        """Run exactly ``n_updates`` updates and return the diagnostics.

        Reinitialize from scratch with ``seed`` on every call (Section 3) and
        record the same metrics as :meth:`LogisticRegression.fit`.
        """
        U = np.asarray(U, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if (U_val is None) != (y_val is None):
            raise ValueError("U_val and y_val must be provided together")
        use_val = U_val is not None and y_val is not None
        if use_val:
            U_val = np.asarray(U_val, dtype=np.float64)
            y_val = np.asarray(y_val, dtype=np.float64)

        init_start = time.perf_counter()
        self.weights1_, self.biases1_, self.weights2_, self.biases2_ = (
            self.init_parameters(U.shape[1])
        )
        training_seconds = time.perf_counter() - init_start
        history = TrainingHistory()

        def report_non_finite(
            update: int,
            quantity: str,
            detail: str = "",
            *,
            stopping: bool = True,
        ) -> None:
            """Announce a non-finite value and whether it stops training."""
            suffix = f" ({detail})" if detail else ""
            action = "stopping training." if stopping else "continuing."
            print(
                f"ReLUNetwork.fit: non-finite {quantity}{suffix} at "
                f"update {update}; {action}",
                file=sys.stderr,
            )

        def report_non_finite_metrics(
            update: int, metrics: dict[str, float], *, stopping: bool
        ) -> None:
            for name, value in metrics.items():
                if not np.isfinite(value):
                    report_non_finite(update, name, f"value={value}", stopping=stopping)

        def record(update: int, train_bce: float) -> dict[str, float]:
            """Snapshot the requested diagnostics at ``update``."""
            metrics = {
                "objective": self.objective(U, y),
                "train_bce": train_bce,  # use the precomputed value for efficiency
                "train_error": classification_error(self.predict_proba(U), y),
            }
            if use_val:
                metrics["val_bce"] = self.loss(U_val, y_val)
                metrics["val_error"] = classification_error(
                    self.predict_proba(U_val), y_val
                )
            history.record(update, **metrics)
            return metrics

        # Update 0 is the initialization, before any gradient step.
        metrics = record(0, self.loss(U, y))
        bad_init = [
            name
            for name in ("objective", "train_bce")
            if not np.isfinite(metrics[name])
        ]
        if bad_init:
            report_non_finite_metrics(0, metrics, stopping=True)
            self.history_ = history
            self.train_time_seconds_ = float(training_seconds)
            return history
        report_non_finite_metrics(0, metrics, stopping=False)

        for update in range(1, self.n_updates + 1):
            # Time only the gradient computation and the parameter update.
            # Every loss/error evaluation below is a diagnostic and is excluded.
            step_start = time.perf_counter()
            dW1, db1, dW2, db2 = self.gradients(U, y)
            dW1_finite = bool(np.isfinite(dW1).all())
            db1_finite = bool(np.isfinite(db1).all())
            dW2_finite = bool(np.isfinite(dW2).all())
            db2_finite = bool(np.isfinite(db2).all())
            gradients_finite = (
                dW1_finite and db1_finite and dW2_finite and db2_finite
            )
            if gradients_finite:
                new_weights1 = self.weights1_ - self.learning_rate * dW1
                new_biases1 = self.biases1_ - self.learning_rate * db1
                new_weights2 = self.weights2_ - self.learning_rate * dW2
                new_biases2 = self.biases2_ - self.learning_rate * db2
                weights1_finite = bool(np.isfinite(new_weights1).all())
                biases1_finite = bool(np.isfinite(new_biases1).all())
                weights2_finite = bool(np.isfinite(new_weights2).all())
                biases2_finite = bool(np.isfinite(new_biases2).all())
                update_finite = (
                    weights1_finite
                    and biases1_finite
                    and weights2_finite
                    and biases2_finite
                )
            training_seconds += time.perf_counter() - step_start

            if not dW1_finite:
                report_non_finite(
                    update,
                    "gradient dObjective/dW1",
                    f"{np.count_nonzero(~np.isfinite(dW1))} non-finite entries",
                )
            if not dW2_finite:
                report_non_finite(
                    update,
                    "gradient dObjective/dW2",
                    f"{np.count_nonzero(~np.isfinite(dW2))} non-finite entries",
                )
            if not db1_finite:
                report_non_finite(update, "gradient dObjective/db1", f"value={db1}")
            if not db2_finite:
                report_non_finite(update, "gradient dObjective/db2", f"value={db2}")
            if not gradients_finite:
                break

            # A step that makes the parameters non-finite is the divergence
            # point: keep the last finite iterate and stop.
            if not weights1_finite:
                report_non_finite(
                    update,
                    "weights1 after update",
                    f"{np.count_nonzero(~np.isfinite(new_weights1))} "
                    "non-finite entries",
                )
            if not weights2_finite:
                report_non_finite(
                    update,
                    "weights2 after update",
                    f"{np.count_nonzero(~np.isfinite(new_weights2))} "
                    "non-finite entries",
                )
            if not biases1_finite:
                report_non_finite(update, "bias1 after update", f"value={new_biases1}")
            if not biases2_finite:
                report_non_finite(update, "bias2 after update", f"value={new_biases2}")
            if not update_finite:
                break

            self.weights1_ = new_weights1
            self.biases1_ = new_biases1
            self.weights2_ = new_weights2
            self.biases2_ = new_biases2

            # Check the loss on every update
            train_bce = self.loss(U, y)
            if not np.isfinite(train_bce):
                report_non_finite(update, "train_bce", f"value={train_bce}")
                break

            if update % self.record_every == 0 or update == self.n_updates:
                metrics = record(update, train_bce)
                report_non_finite_metrics(update, metrics, stopping=False)

        self.history_ = history
        self.train_time_seconds_ = float(training_seconds)
        return history


class LinearSVM:
    """Soft-margin linear SVM baseline (``sklearn.svm.SVC(kernel="linear")``).

    Only ``C`` is selected (Section 5). The SVM exposes scores rather than
    probabilities, so no ``predict_proba``/``loss`` is provided and its
    cross-entropy stays blank in the results table.
    """

    def __init__(self, C: float = 1.0) -> None:
        self.C = float(C)
        self.model_ = None

    def fit(self, U: np.ndarray, y: np.ndarray) -> "LinearSVM":
        """Fit a deterministic linear SVC and return ``self``."""
        from sklearn.svm import SVC

        self.model_ = SVC(kernel="linear", C=self.C).fit(U, y)
        return self

    def decision_function(self, U: np.ndarray) -> np.ndarray:
        """Return the signed distance to the hyperplane, shape ``(n,)``."""
        return self.model_.decision_function(U)

    def predict(self, U: np.ndarray) -> np.ndarray:
        """Return the predicted 0/1 labels, shape ``(n,)``."""
        return self.model_.predict(U)

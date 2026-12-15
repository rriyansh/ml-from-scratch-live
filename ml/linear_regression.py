"""Linear regression with least squares and batch gradient descent."""
import numpy as np

from .metrics import mse


def _matrix(X):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or min(X.shape) == 0 or not np.isfinite(X).all():
        raise ValueError("X must be a nonempty finite two-dimensional matrix")
    return X


def _target(y, rows, numeric=True):
    y = np.asarray(y, dtype=float if numeric else None)
    if y.shape != (rows,) or (numeric and not np.isfinite(y).all()):
        raise ValueError("y must contain one valid value per feature row")
    return y


def _design(X):
    return np.column_stack((np.ones(len(X)), X))


class LinearRegression:
    """Set method='normal' for OLS or method='gd' for batch gradient descent."""

    def __init__(self, method="normal", learning_rate=0.05, epochs=200):
        if method not in {"normal", "gd"}:
            raise ValueError("method must be 'normal' or 'gd'")
        if not np.isfinite(learning_rate) or learning_rate <= 0 or type(epochs) is not int or epochs < 1:
            raise ValueError("positive finite learning rate and positive integer epochs required")
        self.method, self.learning_rate, self.epochs = method, learning_rate, epochs
        self.weights_ = None

    def fit(self, X, y, callback=None):
        A = _design(_matrix(X))
        y = _target(y, len(A))
        if self.method == "normal":
            # The normal equation squares the condition number. Fall back to
            # a direct least-squares solve when the design is rank-deficient
            # or sufficiently ill-conditioned that the equation is unstable.
            if A.shape[0] >= A.shape[1] and np.linalg.cond(A) < 1e6:
                w = np.linalg.solve(A.T @ A, A.T @ y)
            else:
                w = np.linalg.lstsq(A, y, rcond=None)[0]
        else:
            w = np.zeros(A.shape[1])
            for epoch in range(1, self.epochs + 1):
                w -= self.learning_rate * (2 / len(A)) * (A.T @ (A @ w - y))
                if not np.isfinite(w).all():
                    raise ValueError("training diverged; lower the learning rate or scale features")
                if callback is not None:
                    callback(epoch, mse(y, A @ w), w.copy())
        self.weights_ = w
        return self

    def predict(self, X):
        A = _design(_matrix(X))
        if self.weights_ is None or A.shape[1] != len(self.weights_):
            raise ValueError("fit the model and provide the training feature count")
        return A @ self.weights_

    def score(self, X, y):
        """Coefficient of determination (R²), not MSE."""
        prediction = self.predict(X)
        y = _target(y, len(prediction))
        total = np.sum((y - y.mean()) ** 2)
        residual = np.sum((y - prediction) ** 2)
        return float(1 - residual / total) if total else float(residual <= np.finfo(float).eps)

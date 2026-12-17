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
            # Solve on the original design: normal equations square the
            # condition number, and A.T @ y can overflow on finite data.
            w = np.linalg.lstsq(A, y, rcond=None)[0]
            if not np.isfinite(w).all():
                raise ValueError("least-squares fit exceeded safe numerical scale")
        else:
            w = np.zeros(A.shape[1])
            for epoch in range(1, self.epochs + 1):
                prediction = self._checked_predict(A, w)
                with np.errstate(over="ignore", invalid="ignore"):
                    w -= self.learning_rate * (2 / len(A)) * (A.T @ (prediction - y))
                if not np.isfinite(w).all():
                    raise ValueError("training diverged; lower the learning rate or scale features")
                if callback is not None:
                    callback(epoch, mse(y, self._checked_predict(A, w)), w.copy())
        self._checked_predict(A, w)
        self.weights_ = w
        return self

    @staticmethod
    def _checked_predict(design, weights):
        with np.errstate(over="ignore", invalid="ignore"):
            values = design @ weights
        if not np.isfinite(values).all():
            raise ValueError("predictions exceed safe numerical scale")
        return values

    def predict(self, X):
        A = _design(_matrix(X))
        if self.weights_ is None or A.shape[1] != len(self.weights_):
            raise ValueError("fit the model and provide the training feature count")
        return self._checked_predict(A, self.weights_)

    def score(self, X, y):
        """Coefficient of determination (R²), not MSE."""
        prediction = self.predict(X)
        y = _target(y, len(prediction))
        if np.all(y == y[0]):
            # R² is undefined on constant data; return 1 for a match
            # within floating-point roundoff and 0 otherwise.
            return float(np.allclose(y, prediction, rtol=4 * np.finfo(float).eps, atol=0))
        magnitude = max(np.max(np.abs(y)), np.max(np.abs(prediction)))
        yy, pp = y / magnitude, prediction / magnitude
        total = np.sum((yy - yy.mean()) ** 2)
        residual = np.sum((yy - pp) ** 2)
        if total == 0:
            raise ValueError("target variance is too small relative to prediction scale")
        with np.errstate(over="ignore"):
            result = float(1 - residual / total)
        if not np.isfinite(result):
            raise ValueError("R² exceeds safe numerical scale")
        return result

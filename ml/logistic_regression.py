"""Binary logistic regression with stable logits and BCE."""
import numpy as np

from .linear_regression import _design, _matrix, _target
from .metrics import accuracy


def sigmoid(z):
    z = np.asarray(z, dtype=float)
    decay = np.exp(-np.abs(z))
    return np.where(z >= 0, 1 / (1 + decay), decay / (1 + decay))


class LogisticRegression:
    """Binary classifier for 0/1 labels trained with batch gradient descent."""

    def __init__(self, learning_rate=0.2, epochs=200):
        if not np.isfinite(learning_rate) or learning_rate <= 0 or type(epochs) is not int or epochs < 1:
            raise ValueError("positive finite learning rate and positive integer epochs required")
        self.learning_rate, self.epochs = learning_rate, epochs
        self.weights_ = None

    def fit(self, X, y, callback=None):
        A = _design(_matrix(X))
        y = _target(y, len(A))
        if not np.isin(y, [0, 1]).all():
            raise ValueError("binary targets must be 0 or 1")
        w = np.zeros(A.shape[1])
        for epoch in range(1, self.epochs + 1):
            logits = self._checked_logits(A, w)
            with np.errstate(over="ignore", invalid="ignore"):
                w -= self.learning_rate * (A.T @ (sigmoid(logits) - y)) / len(A)
            if not np.isfinite(w).all():
                raise ValueError("training diverged; use scaled features or a smaller learning rate")
            if callback is not None:
                z = self._checked_logits(A, w)
                loss = np.logaddexp(0, (1 - 2 * y) * z).mean()
                callback(epoch, float(loss), w.copy())
        self._checked_logits(A, w)
        self.weights_ = w
        return self

    @staticmethod
    def _checked_logits(design, weights):
        with np.errstate(over="ignore", invalid="ignore"):
            logits = design @ weights
        if not np.isfinite(logits).all():
            raise ValueError("logistic logits exceed safe numerical scale; rescale features")
        return logits

    def _logits(self, X):
        A = _design(_matrix(X))
        if self.weights_ is None or A.shape[1] != len(self.weights_):
            raise ValueError("fit the model and provide the training feature count")
        return self._checked_logits(A, self.weights_)

    def predict_proba(self, X):
        """Return the probability of label 1 for each row."""
        return sigmoid(self._logits(X))

    def predict(self, X):
        # Compare logits rather than rounded probabilities: tiny negative
        # logits can round to exactly 0.5 after sigmoid.
        return (self._logits(X) >= 0.0).astype(int)

    def score(self, X, y):
        return accuracy(y, self.predict(X))

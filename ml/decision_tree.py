"""Greedy CART classifier with binary numerical splits and Gini impurity."""
from dataclasses import dataclass

import numpy as np

from .linear_regression import _matrix, _target
from .metrics import accuracy


@dataclass(frozen=True)
class _Node:
    label: int
    feature: int = -1
    threshold: float = 0.0
    left: object = None
    right: object = None


def _gini(counts):
    probabilities = counts / counts.sum()
    return 1 - float(probabilities @ probabilities)


class DecisionTreeClassifier:
    """Classify numeric feature rows; ties use the first sorted label or split."""

    def __init__(self, max_depth=5, min_samples_leaf=1):
        if type(max_depth) is not int or max_depth < 0:
            raise ValueError("max_depth must be a nonnegative integer")
        if type(min_samples_leaf) is not int or min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be a positive integer")
        self.max_depth, self.min_samples_leaf = max_depth, min_samples_leaf
        self.root_ = None

    def fit(self, X, y):
        X = _matrix(X)
        targets = _target(y, len(X), numeric=False)
        if np.issubdtype(targets.dtype, np.inexact) and not np.isfinite(targets).all():
            raise ValueError("class labels must be finite")
        classes, encoded = np.unique(targets, return_inverse=True)
        n_features = X.shape[1]

        def grow(rows, depth):
            counts = np.bincount(encoded[rows], minlength=len(classes))
            majority = int(counts.argmax())
            best = None
            gain = 0.0
            if depth == self.max_depth or len(rows) < 2 * self.min_samples_leaf or np.count_nonzero(counts) < 2:
                return _Node(majority)
            for feature in range(n_features):
                order = rows[np.argsort(X[rows, feature], kind="stable")]
                values = X[order, feature]
                left = np.zeros_like(counts)
                right = counts.copy()
                for i in range(1, len(order)):
                    label = encoded[order[i - 1]]
                    left[label] += 1
                    right[label] -= 1
                    if min(i, len(order) - i) < self.min_samples_leaf or values[i - 1] == values[i]:
                        continue
                    impurity = (i * _gini(left) + (len(order) - i) * _gini(right)) / len(order)
                    candidate = _gini(counts) - impurity
                    if candidate > gain + 1e-12:
                        gain = candidate
                        # The lower observed value is the inclusive boundary.
                        best = (feature, float(values[i - 1]), order[:i], order[i:])
            if best is None:
                return _Node(majority)
            feature, threshold, left_rows, right_rows = best
            return _Node(majority, feature, threshold, grow(left_rows, depth + 1), grow(right_rows, depth + 1))

        root = grow(np.arange(len(X)), 0)
        self.root_, self.classes_, self.n_features_ = root, classes, n_features
        return self

    def predict(self, X):
        X = _matrix(X)
        if self.root_ is None or X.shape[1] != self.n_features_:
            raise ValueError("fit the model and provide the training feature count")
        labels = []
        for row in X:
            node = self.root_
            while node.feature >= 0:
                node = node.left if row[node.feature] <= node.threshold else node.right
            labels.append(node.label)
        return self.classes_[labels]

    def score(self, X, y):
        return accuracy(y, self.predict(X))

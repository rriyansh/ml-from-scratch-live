"""NumPy metrics with explicit shape and input validation."""
import numpy as np


def _pair(y, predictions):
    y, predictions = np.asarray(y), np.asarray(predictions)
    if y.ndim != 1 or y.shape != predictions.shape or not y.size:
        raise ValueError("inputs must have equal, nonempty one-dimensional shapes")
    return y, predictions


def mse(y, predictions):
    y, predictions = _pair(y, predictions)
    y, predictions = y.astype(float), predictions.astype(float)
    if not np.isfinite(y).all() or not np.isfinite(predictions).all():
        raise ValueError("mean squared error requires finite inputs")
    with np.errstate(over="ignore", under="ignore"):
        residual = np.abs(y - predictions)
        scale = residual.max()
        if scale == 0:
            return 0.0
        if not np.isfinite(scale):
            raise ValueError("mean squared error exceeds safe numerical scale")
        # Average bounded squared residuals first. Forming all squares
        # or their sum directly can overflow even if the mean fits.
        normalized = residual / scale
        result = (np.mean(normalized * normalized) * scale) * scale
    if not np.isfinite(result):
        raise ValueError("mean squared error exceeds safe numerical scale")
    return float(result)


def accuracy(y, predictions):
    y, predictions = _pair(y, predictions)
    return float(np.mean(y == predictions))


def precision_recall(y, predictions, positive=1):
    y, predictions = _pair(y, predictions)
    true = y == positive
    called = predictions == positive
    tp = np.count_nonzero(true & called)
    p, r = np.count_nonzero(called), np.count_nonzero(true)
    return (tp / p if p else 0.0, tp / r if r else 0.0)


def precision(y, predictions, positive=1):
    return precision_recall(y, predictions, positive)[0]


def recall(y, predictions, positive=1):
    return precision_recall(y, predictions, positive)[1]


def silhouette_score(X, labels):
    """Mean Euclidean silhouette; singleton clusters contribute zero."""
    X, labels = np.asarray(X, dtype=float), np.asarray(labels)
    if X.ndim != 2 or labels.shape != (len(X),) or not np.isfinite(X).all():
        raise ValueError("expected finite feature rows and one label per row")
    if X.shape[1] == 0:
        raise ValueError("silhouette requires at least one feature")
    groups, inverse = np.unique(labels, return_inverse=True)
    if not 2 <= len(groups) < len(X):
        raise ValueError("silhouette requires 2 to n-1 clusters")
    # One reduction per row rather than allocating/scanning k membership
    # masks per row; cluster sizes are constant across distance queries.
    counts = np.bincount(inverse)
    totals = 0.0
    for i, row in enumerate(X):
        own = inverse[i]
        if counts[own] == 1:
            continue
        with np.errstate(over="ignore"):
            distances = np.hypot.reduce(X - row, axis=1)
        if not np.isfinite(distances).all():
            # Retry at a proportional scale if subtracting/summing finite
            # coordinates exceeds float range. Silhouette is scale invariant.
            scale = max(np.max(np.abs(X)), 1)
            distances = np.hypot.reduce(X / scale - row / scale, axis=1)
        peak = distances.max()
        if peak == 0:
            continue
        # Scaling per row also prevents overflow while summing cluster distances.
        sums = np.bincount(inverse, weights=distances / peak)
        a = sums[own] / (counts[own] - 1)
        means = sums / counts
        means[own] = np.inf
        b = means.min()
        scale = max(a, b)
        totals += (b - a) / scale if scale else 0.0
    return float(totals / len(X))

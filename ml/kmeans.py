"""Lloyd clustering with seeded k-means++ initialization."""
import numpy as np

from .linear_regression import _matrix


def _dist2(X, centers):
    # Keep the workspace two-dimensional; broadcasting all centers at
    # once would allocate rows × centers × features twice.
    distances = np.empty((len(X), len(centers)))
    with np.errstate(over="ignore", invalid="ignore"):
        for index, center in enumerate(centers):
            delta = X - center
            distances[:, index] = np.einsum("ij,ij->i", delta, delta)
    if not np.isfinite(distances).all():
        raise ValueError("squared distances exceed safe numerical scale; rescale features")
    return distances


def _inertia(distances):
    with np.errstate(over="ignore"):
        inertia = float(distances.min(axis=1).sum())
    if not np.isfinite(inertia):
        raise ValueError("cluster inertia exceeds safe numerical scale; rescale features")
    return inertia


class KMeans:
    """Use one seeded initialization; score is negative sum of squared distances."""

    def __init__(self, clusters=2, max_iter=100, tolerance=1e-6, seed=0):
        if type(clusters) is not int or type(max_iter) is not int or min(clusters, max_iter) < 1:
            raise ValueError("clusters and max_iter must be positive integers")
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError("tolerance must be finite and nonnegative")
        self.clusters, self.max_iter, self.tolerance, self.seed = clusters, max_iter, tolerance, seed
        self.centers_ = None

    def fit(self, X, callback=None):
        X = _matrix(X)
        if len(np.unique(X, axis=0)) < self.clusters:
            raise ValueError("clusters cannot exceed the number of distinct rows")
        rng = np.random.default_rng(self.seed)
        centers = [X[rng.integers(len(X))]]
        while len(centers) < self.clusters:
            nearest = _dist2(X, np.asarray(centers)).min(axis=1)
            max_distance = nearest.max()
            if max_distance == 0:
                raise ValueError("squared distances underflowed; rescale features")
            normalized = nearest / max_distance
            centers.append(X[rng.choice(len(X), p=normalized / normalized.sum())])
        centers = np.asarray(centers)
        for iteration in range(1, self.max_iter + 1):
            distances = _dist2(X, centers)
            labels = distances.argmin(axis=1)
            nearest = distances.min(axis=1)
            updated = centers.copy()
            for j in range(self.clusters):
                members = X[labels == j]
                if len(members):
                    # Sum offsets around the current center. A direct sum can
                    # overflow even when points and their centroid are finite.
                    updated[j] = centers[j] + (members - centers[j]).mean(axis=0)
                else:
                    farthest = nearest.argmax()
                    updated[j] = X[farthest]
                    nearest[farthest] = -1
            shift = np.abs(updated - centers).max()
            centers = updated
            if callback is not None:
                callback(iteration, _inertia(_dist2(X, centers)), centers.copy())
            if shift <= self.tolerance:
                break
        final = _dist2(X, centers)
        inertia = _inertia(final)
        self.centers_, self.labels_, self.inertia_ = centers, final.argmin(axis=1), inertia
        return self

    def _distances(self, X):
        X = _matrix(X)
        if self.centers_ is None or self.centers_.shape[1] != X.shape[1]:
            raise ValueError("fit the model and provide the training feature count")
        return _dist2(X, self.centers_)

    def predict(self, X):
        return self._distances(X).argmin(axis=1)

    def score(self, X, y=None):
        return -_inertia(self._distances(X))

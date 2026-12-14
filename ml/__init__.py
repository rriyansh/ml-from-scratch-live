"""Classic machine learning algorithms implemented with NumPy."""
from .decision_tree import DecisionTreeClassifier
from .kmeans import KMeans
from .linear_regression import LinearRegression
from .logistic_regression import LogisticRegression
from .metrics import accuracy, mse, precision, precision_recall, recall, silhouette_score

__all__ = [
    "DecisionTreeClassifier", "KMeans", "LinearRegression", "LogisticRegression",
    "accuracy", "mse", "precision", "precision_recall", "recall", "silhouette_score",
]

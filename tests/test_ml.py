"""Independent numerical and edge-case checks for each estimator."""
import unittest

import numpy as np

from ml import DecisionTreeClassifier, KMeans, LinearRegression, LogisticRegression
from ml import accuracy, mse, precision_recall, silhouette_score
from ml.logistic_regression import sigmoid


class LinearTests(unittest.TestCase):
    def test_r2_rejects_an_unrepresentable_ratio_instead_of_returning_infinity(self):
        model = LinearRegression().fit([[0.], [1.]], [1., 1.])
        with np.errstate(over="raise"):
            with self.assertRaisesRegex(ValueError, "R² exceeds"):
                model.score([[0.], [1.]], [0., 1e-160])

    def test_prediction_overflow_is_error_and_failed_refit_preserves_model(self):
        with np.errstate(over="raise", invalid="raise"):
            model = LinearRegression().fit([[-1.], [1.]], [-4., 4.])
            with self.assertRaisesRegex(ValueError, "predictions exceed"):
                model.predict([[1e308]])
            gd = LinearRegression(method="gd", epochs=1, learning_rate=1)
            gd.fit([[-1.], [1.]], [-1., 1.])
            original = gd.weights_.copy()
            with self.assertRaisesRegex(ValueError, "predictions exceed"):
                gd.fit([[-1e154], [1e154]], [-1., 1.])
            np.testing.assert_array_equal(gd.weights_, original)

    def test_r2_remains_finite_for_large_residuals_and_varying_targets(self):
        model = LinearRegression().fit([[0.], [1.]], [0., 0.])
        with np.errstate(over="raise", invalid="raise"):
            self.assertAlmostEqual(model.score([[0.], [1.]], [-1e308, 1e308]), 0.0)
        self.assertEqual(model.score([[0.], [1.]], [1e-10, 1e-10]), 0.0)

    def test_ols_avoids_overflow_in_normal_equation_rhs(self):
        features = [[-2.0], [0.0], [2.0]]
        targets = [-1e308, 0.0, 1e308]
        with np.errstate(over="raise", invalid="raise"):
            model = LinearRegression().fit(features, targets)
            np.testing.assert_allclose(model.predict(features) / 1e308, [-1., 0., 1.], atol=1e-12)

    def test_ols_handles_rank_deficient_input(self):
        column = np.linspace(-2, 2, 17)
        X = np.column_stack((column, 2 * column))
        y = 2 + 3 * column
        model = LinearRegression().fit(X, y)
        np.testing.assert_allclose(model.predict(X), y, atol=1e-12)

    def test_gradient_descent_reduces_loss(self):
        X = np.linspace(-1, 1, 21).reshape(-1, 1)
        y = -1 + 2 * X[:, 0]
        losses = []
        model = LinearRegression(method="gd", epochs=150).fit(X, y, lambda _, loss, w: losses.append(loss))
        self.assertLess(losses[-1], losses[0] / 100)
        self.assertGreater(model.score(X, y), 0.999)


class LogisticTests(unittest.TestCase):
    def test_logistic_rejects_overflowed_logits_instead_of_emitting_a_label(self):
        with np.errstate(over="raise", invalid="raise"):
            model = LogisticRegression(epochs=1, learning_rate=4).fit([[-2.], [2.]], [0, 1])
            with self.assertRaisesRegex(ValueError, "logistic logits exceed"):
                model.predict([[1e308]])
            with self.assertRaisesRegex(ValueError, "logistic logits exceed"):
                model.predict_proba([[1e308]])
            prior = model.weights_.copy()
            with self.assertRaisesRegex(ValueError, "logistic logits exceed"):
                model.fit([[-1e154], [1e154]], [0, 1])
            np.testing.assert_array_equal(model.weights_, prior)

    def test_prediction_preserves_direction_of_tiny_logits(self):
        model = LogisticRegression(epochs=1).fit([[-1.0], [1.0]], [0, 1])
        np.testing.assert_array_equal(model.predict([[-1e-20], [1e-20]]), [0, 1])

    def test_binary_predictions_and_loss(self):
        X = np.array([[-2.0], [-1.0], [1.0], [2.0]])
        y = np.array([0, 0, 1, 1])
        model = LogisticRegression().fit(X, y)
        np.testing.assert_array_equal(model.predict(X), y)
        self.assertGreater(model.predict_proba(X)[-1], 0.95)

    def test_extreme_logits_and_invalid_targets(self):
        with np.errstate(over="raise"):
            np.testing.assert_array_equal(sigmoid([-1000.0, 1000.0]), [0, 1])
        with self.assertRaises(ValueError):
            LogisticRegression().fit([[0], [1]], [0, 2])


class ClusterTests(unittest.TestCase):
    def test_kmeans_centroid_does_not_overflow_for_equivalent_large_points(self):
        with np.errstate(over="raise"):
            model = KMeans(clusters=1).fit([[1e308, 0], [1e308, 2]])
        np.testing.assert_array_equal(model.centers_, [[1e308, 1]])
        self.assertEqual(model.inertia_, 2)


    def test_kmeans_refuses_infinite_inertia_without_replacing_previous_fit(self):
        model = KMeans(clusters=1).fit([[-1.], [1.]])
        original = model.centers_.copy()
        points = [[-6e153]] * 3 + [[6e153]] * 3
        with self.assertRaisesRegex(ValueError, "inertia exceeds"):
            model.fit(points)
        np.testing.assert_array_equal(model.centers_, original)
        self.assertEqual(model.inertia_, 2)
        with self.assertRaisesRegex(ValueError, "inertia exceeds"):
            model.score(points)

    def test_kmeans_validates_distance_scale_and_normalizes_large_weight_sums(self):
        with self.assertRaisesRegex(ValueError, "safe numerical scale"):
            KMeans().fit([[-1e200], [1e200]])
        with self.assertRaisesRegex(ValueError, "underflowed"):
            KMeans().fit([[-1e-200], [1e-200]])
        points = 1.1e153 * np.array([[-4.], [-3.], [-2.], [0.], [4.], [5.], [6.], [7.]])
        model = KMeans(seed=1).fit(points)
        self.assertTrue(np.isfinite(model.centers_).all())

    def test_distance_columns_match_direct_euclidean_calculation(self):
        from ml.kmeans import _dist2

        X = np.arange(24.0).reshape(6, 4)
        centers = np.array([[0, -2, 1, 5], [2, 3, 4, 5], [10, 4, 0, -1]])
        expected = np.array([[sum((row - c) ** 2) for c in centers] for row in X])
        np.testing.assert_array_equal(_dist2(X, centers), expected)

    def test_two_separated_clusters(self):
        X = np.array([[-4.0], [-3.0], [3.0], [4.0]])
        model = KMeans(seed=12).fit(X)
        np.testing.assert_allclose(np.sort(model.centers_.ravel()), [-3.5, 3.5])
        self.assertEqual(model.score(X), -1)
        self.assertGreater(silhouette_score(X, model.labels_), 0.8)

    def test_fails_with_too_few_distinct_points(self):
        with self.assertRaises(ValueError):
            KMeans(clusters=2).fit([[1.0], [1.0]])


class TreeTests(unittest.TestCase):
    def test_tree_rejects_nonfinite_numeric_labels_before_refitting(self):
        model = DecisionTreeClassifier().fit([[0], [1]], ["lower", "higher"])
        for label in (np.nan, np.inf, -np.inf):
            with self.subTest(label=label), self.assertRaisesRegex(ValueError, "labels must be finite"):
                model.fit([[0], [1]], [0., label])
            np.testing.assert_array_equal(model.predict([[0], [1]]), ["lower", "higher"])

    def test_failed_refit_preserves_previous_fitted_model(self):
        from unittest.mock import patch

        model = DecisionTreeClassifier().fit([[0], [1]], [0, 1])
        with patch("ml.decision_tree._gini", side_effect=ValueError("training failed")):
            with self.assertRaisesRegex(ValueError, "training failed"):
                model.fit([[0, 1], [1, 0]], [2, 3])
        np.testing.assert_array_equal(model.predict([[0], [1]]), [0, 1])

    def test_numeric_split_predicts_text_labels(self):
        X = [[-1], [0], [1], [2]]
        y = ["cold", "cold", "hot", "hot"]
        self.assertEqual(DecisionTreeClassifier(max_depth=1).fit(X, y).score(X, y), 1)

    def test_depth_zero_returns_majority_label(self):
        mdl = DecisionTreeClassifier(max_depth=0).fit([[0], [1], [2]], [0, 1, 1])
        np.testing.assert_array_equal(mdl.predict([[0], [300]]), [1, 1])


class MetricsTests(unittest.TestCase):
    def test_mse_averages_large_residuals_without_overflow(self):
        with np.errstate(over="raise"):
            self.assertAlmostEqual(mse([0, 0], [1e154, -1e154]) / 1e308, 1.)
            self.assertAlmostEqual(mse([0] * 4, [2e154, 0, 0, 0]) / 1e308, 1.)
            with self.assertRaisesRegex(ValueError, "exceeds safe numerical scale"):
                mse([0], [2e154])

    def test_silhouette_is_stable_under_extreme_uniform_scaling(self):
        features = np.array([[-3.], [-2.], [2.], [3.]])
        labels = [0, 0, 1, 1]
        expected = silhouette_score(features, labels)
        self.assertAlmostEqual(silhouette_score(features * 1e-200, labels), expected)
        self.assertAlmostEqual(silhouette_score(features * 5e307, labels), expected)

    def test_silhouette_matches_direct_means_with_a_singleton(self):
        features = np.array([[0.], [1.], [10.], [12.], [30.]])
        labels = np.array(["a", "a", "b", "b", "c"])
        expected = []
        for i, label in enumerate(labels):
            own = [abs(features[i, 0] - features[j, 0]) for j in range(len(labels))
                   if i != j and labels[j] == label]
            other = [np.abs(features[i] - features[labels == group]).mean()
                     for group in sorted(set(labels) - {label})]
            expected.append((min(other) - np.mean(own)) / max(min(other), np.mean(own)) if own else 0.)
        self.assertAlmostEqual(silhouette_score(features, labels), np.mean(expected))

    def test_mse_rejects_nonfinite_inputs(self):
        for invalid in (np.nan, np.inf, -np.inf):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "finite"):
                mse([1, 2], [1, invalid])

    def test_regression_and_binary_metrics(self):
        self.assertEqual(mse([0, 2], [2, 2]), 2)
        self.assertEqual(accuracy([0, 0, 1, 1], [0, 1, 0, 1]), 0.5)
        self.assertEqual(precision_recall([1, 1, 0, 0], [1, 0, 1, 1]), (1 / 3, 1 / 2))
        self.assertEqual(precision_recall([0, 0], [0, 0]), (0.0, 0.0))

    def test_silhouette_singleton_and_invalid_cluster_count(self):
        X = [[0], [1], [10]]
        self.assertAlmostEqual(silhouette_score(X, [0, 0, 1]), (0.9 + 8 / 9) / 3)
        with self.assertRaises(ValueError):
            silhouette_score(X, [0, 1, 2])


if __name__ == "__main__":
    unittest.main()

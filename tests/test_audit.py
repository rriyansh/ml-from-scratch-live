"""Numerical, leakage, and CLI regression tests."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from audit import build_receipt, grouped_holdout, label_copies, main, scale_from_train, score


INPUT = b"""x, count, post_status, target
1,1,10,no
1,1,10,no
2,2,10,no
3,1,10,no
4,3,10,no
4,4,20,yes
5,3,20,yes
6,4,20,yes
7,3,20,yes
7,3,20,yes
"""


class AuditTests(unittest.TestCase):
    def test_deterministic_receipt_drops_leakage_and_groups_duplicates(self):
        result = build_receipt(INPUT, "target")
        self.assertEqual(result, build_receipt(INPUT, "target"))
        self.assertEqual(result["features"]["excluded_as_training_label_encodings"], ["post_status"])
        self.assertEqual(result["features"]["used"], ["x", "count"])
        self.assertEqual(result["split"]["duplicate_groups"], 2)
        self.assertEqual(result["split"]["identical_feature_groups_crossing"], 0)
        self.assertEqual(set(result["metrics"]), {"majority", "logistic_regression", "decision_tree"})
        for details in result["metrics"].values():
            self.assertEqual(sum(map(sum, details["confusion_matrix"])), result["rows"]["holdout"])

    def test_inverse_label_encoding_and_constant_are_distinguished(self):
        X = np.array([[0, 8, 5], [1, 6, 5], [0, 8, 5], [1, 6, 5]])
        self.assertEqual(label_copies(X, np.array([0, 1, 0, 1])), [0, 1])

    def test_split_refuses_conflicts(self):
        X = np.asarray([[1, 3], [1, 3], [4, 2], [5, 1]])
        with self.assertRaisesRegex(ValueError, "conflicting labels"):
            grouped_holdout(X, np.asarray([0, 1, 0, 1]), 0.25, 42)

    def test_grouping_keeps_duplicate_rows_in_one_partition(self):
        X = np.asarray([[0], [0], [1], [2], [3], [3], [4], [5]])
        train, test, groups = grouped_holdout(X, np.array([0, 0, 0, 0, 1, 1, 1, 1]), 0.3, 2)
        self.assertEqual(groups, 2)
        self.assertFalse(set(X[train, 0]) & set(X[test, 0]))
        self.assertEqual(len(train) + len(test), len(X))

    def test_scaler_is_fit_on_training_only(self):
        train, test = scale_from_train(np.asarray([[1., 3.], [3., 3.]]), np.asarray([[100., 4.]]))
        np.testing.assert_array_equal(train, [[-1, 0], [1, 0]])
        np.testing.assert_array_equal(test, [[98, 1]])

    def test_confusion_rows_are_actual_labels(self):
        r = score(np.asarray([0, 0, 1, 1]), np.asarray([0, 0, 0, 1]), ["no", "yes"])
        self.assertEqual(r["confusion_matrix"], [[2, 0], [1, 1]])
        self.assertAlmostEqual(r["macro_f1"], (0.8 + 2 / 3) / 2)
        self.assertEqual(r["per_class"]["yes"]["support"], 2)

    def test_rejects_invalid_csv(self):
        for data, message in [
            (b"x,x,target\n1,2,no", "unique"),
            (b"x,target\n1,2,no", "expected 2 fields"),
            (b"x,target\nNaN,no", "finite"),
            (b"x,target\n1,no\n2,no", "two distinct labels"),
        ]:
            with self.subTest(data=data), self.assertRaisesRegex(ValueError, message):
                build_receipt(data, "target")

    def test_cli_reads_stdin_and_returns_parseable_json(self):
        output = io.StringIO()
        stream = io.TextIOWrapper(io.BytesIO(INPUT), encoding="utf-8")
        with patch("sys.stdin", stream), contextlib.redirect_stdout(output):
            main(["-", "--target", "target", "--seed", "12"])
        self.assertEqual(json.loads(output.getvalue())["seed"], 12)

    def test_cli_creates_receipt_but_preserves_existing_paths(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "input.csv"
            output = Path(folder) / "out.json"
            source.write_bytes(INPUT)
            main([str(source), "--target", "target", "--output", str(output)])
            receipt = output.read_bytes()
            self.assertEqual(json.loads(receipt)["schema_version"], 1)
            for existing, expected in ((source, INPUT), (output, receipt)):
                stderr = io.StringIO()
                with self.subTest(existing=existing), contextlib.redirect_stderr(stderr):
                    with self.assertRaises(SystemExit) as exc:
                        main([str(source), "--target", "target", "--output", str(existing)])
                    self.assertEqual(exc.exception.code, 2)
                    self.assertIn("refusing to overwrite existing output", stderr.getvalue())
                    self.assertEqual(existing.read_bytes(), expected)

    def test_quality_gate_preserves_receipt_on_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "input.csv"
            output = Path(folder) / "out.json"
            source.write_bytes(INPUT)
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                status = main([str(source), "--target", "target", "--output", str(output),
                               "--gate-model", "majority", "--min-macro-f1", "1"])
            gate = json.loads(output.read_text())["quality_gate"]
            self.assertEqual(gate["model"], "majority")
            self.assertEqual(gate["minimum_macro_f1"], 1)
            self.assertFalse(gate["passed"])
            self.assertLess(gate["measured_macro_f1"], 1)
            self.assertIn("is below", stderr.getvalue())
            self.assertEqual(status, 1)

    def test_quality_gate_accepts_threshold_equality(self):
        stream = io.TextIOWrapper(io.BytesIO(INPUT), encoding="utf-8")
        output = io.StringIO()
        threshold = str(build_receipt(INPUT, "target")["metrics"]["logistic_regression"]["macro_f1"])
        with patch("sys.stdin", stream), contextlib.redirect_stdout(output):
            status = main(["-", "--target", "target", "--min-macro-f1", threshold])
        gate = json.loads(output.getvalue())["quality_gate"]
        self.assertEqual(gate["model"], "logistic_regression")
        self.assertEqual(gate["measured_macro_f1"], gate["minimum_macro_f1"])
        self.assertTrue(gate["passed"])
        self.assertEqual(status, 0)

    def test_quality_gate_rejects_invalid_threshold_or_orphaned_model(self):
        for args in (["--min-macro-f1", "nan"], ["--min-macro-f1", "1.01"],
                     ["--min-macro-f1", "-0.01"], ["--gate-model", "majority"]):
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as exc:
                    main(["unused.csv", "--target", "target", *args])
                self.assertEqual(exc.exception.code, 2)

    def test_cli_invalid_schema_exits_nonzero(self):
        stream = io.TextIOWrapper(io.BytesIO(INPUT), encoding="utf-8")
        stderr = io.StringIO()
        with patch("sys.stdin", stream), contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as exc:
            main(["-", "--target", "nonexisting"])
        self.assertEqual(exc.exception.code, 2)
        self.assertIn("target column", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()

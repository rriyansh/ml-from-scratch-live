"""End-to-end checks with paper-trail receipts from the public audit CLI."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class CompareReceiptsTests(unittest.TestCase):
    def test_cli_refuses_correctly_fingerprinted_but_inconsistent_metric_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            baseline, candidate = (Path(folder) / name for name in ("before.json", "after.json"))
            original = self.audit(baseline)
            for change, error in (
                (lambda obj: obj["metrics"]["logistic_regression"].update(macro_f1=.9),
                 "macro F1 does not match"),
                (lambda obj: obj["metrics"]["logistic_regression"]["confusion_matrix"][0].append(0),
                 "invalid logistic_regression confusion matrix"),
                (lambda obj: obj["rows"].update(holdout=1), "does not match holdout support"),
                (lambda obj: obj["split"]["holdout_per_class"].pop(original["classes"][0]),
                 "does not match holdout support"),
            ):
                with self.subTest(error=error):
                    changed = json.loads(json.dumps(original))
                    change(changed)
                    candidate.write_text(json.dumps(changed), encoding="utf-8")
                    run = self.cli("compare_receipts.py", baseline, candidate)
                    self.assertEqual(run.returncode, 2, run.stderr)
                    self.assertEqual(run.stdout, "")
                    self.assertIn(error, run.stderr)

    def cli(self, *args):
        return subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, capture_output=True, text=True)

    def audit(self, path, *options):
        run = self.cli("audit.py", "examples/support-escalation.csv", "--target", "escalated",
                       "--output", path, *options)
        self.assertEqual(run.returncode, 0, run.stderr)
        return json.loads(path.read_text())

    def test_compares_same_exact_partition_and_gates_model_drop(self):
        with tempfile.TemporaryDirectory() as folder:
            baseline, candidate = (Path(folder) / file for file in ("before.json", "after.json"))
            a = self.audit(baseline)
            b = self.audit(candidate)
            self.assertEqual(a["split"]["partition_sha256"], b["split"]["partition_sha256"])
            self.assertEqual(self.cli("compare_receipts.py", baseline, candidate).returncode, 0)
            metrics = b["metrics"]["logistic_regression"]
            matrix = metrics["confusion_matrix"]
            matrix[0][0] -= 1
            matrix[0][1] += 1
            actual = [sum(row) for row in matrix]
            called = [sum(row[i] for row in matrix) for i in range(2)]
            metrics["macro_f1"] = sum(2 * matrix[i][i] / (actual[i] + called[i]) for i in range(2)) / 2
            candidate.write_text(json.dumps(b), encoding="utf-8")
            failed = self.cli("compare_receipts.py", baseline, candidate)
            self.assertEqual(failed.returncode, 1)
            self.assertFalse(json.loads(failed.stdout)["passed"])
            allowed = a["metrics"]["logistic_regression"]["macro_f1"] - metrics["macro_f1"]
            passed = self.cli("compare_receipts.py", baseline, candidate, "--max-macro-f1-drop", str(allowed))
            self.assertEqual(passed.returncode, 0, passed.stderr)
            self.assertTrue(json.loads(passed.stdout)["passed"])

    def test_refuses_same_sized_changed_partition_and_other_incompatible_receipts(self):
        with tempfile.TemporaryDirectory() as folder:
            baseline, candidate = (Path(folder) / file for file in ("before.json", "after.json"))
            a = self.audit(baseline)
            b = self.audit(candidate, "--seed", "1")
            self.assertEqual(a["rows"], b["rows"])
            run = self.cli("compare_receipts.py", baseline, candidate)
            self.assertEqual(run.returncode, 2)
            self.assertIn("partition SHA-256", run.stderr)
            self.assertEqual(run.stdout, "")

            for field, expected in (("classes", "ordered classes"), ("strategy", "split protocol"),
                                    ("partition_sha256", "regenerate")):
                with self.subTest(field=field):
                    b = json.loads(baseline.read_text())
                    if field == "classes":
                        b[field].reverse()
                    elif field == "strategy":
                        b["split"][field] = "chronological"
                    else:
                        del b["split"][field]
                    candidate.write_text(json.dumps(b), encoding="utf-8")
                    run = self.cli("compare_receipts.py", baseline, candidate)
                    self.assertEqual(run.returncode, 2)
                    self.assertIn(expected, run.stderr)
                    self.assertEqual(run.stdout, "")

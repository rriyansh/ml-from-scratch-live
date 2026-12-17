"""End-to-end checks with paper-trail receipts from the public audit CLI."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class CompareReceiptsTests(unittest.TestCase):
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
            b["metrics"]["logistic_regression"]["macro_f1"] = .98
            candidate.write_text(json.dumps(b), encoding="utf-8")
            failed = self.cli("compare_receipts.py", baseline, candidate)
            self.assertEqual(failed.returncode, 1)
            self.assertFalse(json.loads(failed.stdout)["passed"])
            passed = self.cli("compare_receipts.py", baseline, candidate, "--max-macro-f1-drop", ".02")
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

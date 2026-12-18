"""Numerical, leakage, and CLI regression tests."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from audit import build_receipt, entity_holdout, grouped_holdout, label_copies, main, near_duplicate_sample, scale_from_train, score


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


TEMPORAL = b"""x,observed,entity,target
29.95,2026-01-04T00:00Z,old,yes
30,2026-01-02,team-c,yes
10,2026-01-03T19:00-05:00,team-d,no
10,2026-01-01,old,no
20,2026-01-02,team-a,no
40,2026-01-02,team-b,yes
"""


class AuditTests(unittest.TestCase):
    def test_receipt_write_failure_leaves_no_destination_and_can_retry(self):
        from audit import write_new_receipt

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "receipt.json"
            original = Path.write_text

            def partial_write(path, content, **kwargs):
                original(path, "{", **kwargs)
                raise OSError("simulated interrupted receipt write")

            with patch.object(Path, "write_text", partial_write):
                with self.assertRaisesRegex(OSError, "interrupted receipt write"):
                    write_new_receipt(output, '{"schema_version": 1}')
            self.assertEqual(list(Path(directory).iterdir()), [])
            write_new_receipt(output, '{"schema_version": 1}')
            with self.assertRaisesRegex(ValueError, "refusing to overwrite"):
                write_new_receipt(output, "{}")
            self.assertEqual(json.loads(output.read_text()), {"schema_version": 1})
            self.assertEqual(list(Path(directory).iterdir()), [output])

    def test_cli_feature_drift_uses_training_reference_and_retained_features(self):
        header = "stable,shifted,flat,post_status,entity,observed,target"
        rows = [header]
        for i in range(8):
            label = "yes" if i % 2 else "no"
            date = "2026-01-01" if i < 4 else "2026-01-02"
            rows.append(f"{i % 4},{i},{5 if i < 6 else 6},{i % 2},private-{i},{date},{label}")
        data = ("\n".join(rows) + "\n").encode()
        args = [sys.executable, "audit.py", "-", "--target", "target", "--time-column", "observed",
                "--holdout-start", "2026-01-02", "--group-by", "entity"]
        baseline = subprocess.run(args, input=data, capture_output=True, check=True)
        detailed = subprocess.run(args + ["--feature-drift"], input=data, capture_output=True, check=True)
        self.assertNotIn(b"private-", detailed.stdout)
        receipt = json.loads(detailed.stdout)
        drift = receipt.pop("feature_drift")
        self.assertEqual(receipt, json.loads(baseline.stdout))
        self.assertEqual(set(drift), {"stable", "shifted", "flat"})
        self.assertEqual(drift["stable"]["ks_distance"], 0)
        self.assertEqual(drift["shifted"]["ks_distance"], 1)
        self.assertEqual(drift["shifted"]["holdout_above_train_range"], 4)
        self.assertEqual(drift["shifted"]["holdout_below_train_range"], 0)
        self.assertEqual(drift["flat"], {"ks_distance": .5, "train_constant": True,
                                         "holdout_above_train_range": 2, "holdout_below_train_range": 0,
                                         "holdout_outside_train_range_fraction": .5})

    def test_cli_pins_calendar_boundary_and_reports_requested_and_observed_times(self):
        args = [sys.executable, "audit.py", "-", "--target", "target", "--time-column", "observed"]
        for cutoff in ("2026-01-03T05:30+05:30", "2026-01-04T00:00Z"):
            with self.subTest(cutoff=cutoff):
                run = subprocess.run(args + ["--exclude", "entity", "--holdout-start", cutoff],
                                     input=TEMPORAL, capture_output=True, check=True)
                receipt = json.loads(run.stdout)
                self.assertIsNone(receipt["target_holdout_fraction"])
                self.assertEqual(receipt["rows"], {"total": 6, "training": 4, "holdout": 2})
                split = receipt["split"]
                self.assertEqual(split["strategy"], "chronological_fixed_cutoff")
                self.assertEqual(split["holdout_start_utc"], "2026-01-04T00:00:00+00:00")
                day = "03" if "+05:30" in cutoff else "04"
                self.assertEqual(split["requested_holdout_start_utc"], f"2026-01-{day}T00:00:00+00:00")
        for options, message in (
            (["--exclude", "entity", "--holdout-start", "2026-01-01"], "both labels"),
            (["--exclude", "entity", "--holdout-start", "01/03/2026"], "ISO-8601"),
            (["--group-by", "entity", "--holdout-start", "2026-01-03"], "entity groups cross"),
            (["--holdout", ".25", "--holdout-start", "2026-01-03"], "not allowed with argument"),
        ):
            with self.subTest(options=options):
                invalid = subprocess.run(args + options, input=TEMPORAL, capture_output=True)
                self.assertEqual(invalid.returncode, 2, invalid.stderr)
                self.assertIn(message, invalid.stderr.decode())
                self.assertEqual(invalid.stdout, b"")

    def test_cli_holdout_support_gate_reports_receipt_before_failing(self):
        args = [sys.executable, "audit.py", "-", "--target", "target",
                "--time-column", "observed", "--exclude", "entity", "--holdout", ".2"]
        for minimum, code in ((1, 0), (2, 1)):
            with self.subTest(minimum=minimum):
                run = subprocess.run(args + ["--min-holdout-per-class", str(minimum)],
                                     input=TEMPORAL, capture_output=True)
                self.assertEqual(run.returncode, code, run.stderr)
                result = json.loads(run.stdout)
                self.assertEqual(result["holdout_support_gate"],
                                 {"minimum_per_class": minimum, "rows_per_class": {"no": 1, "yes": 1},
                                  "passed": code == 0})
                self.assertEqual(b"below the required" in run.stderr, code == 1)
        invalid = subprocess.run(args + ["--min-holdout-per-class", "0"],
                                 input=TEMPORAL, capture_output=True)
        self.assertEqual(invalid.returncode, 2)
        self.assertIn(b"positive integer", invalid.stderr)

    def test_near_duplicate_cli_does_not_spend_half_its_budget_across_a_gap(self):
        rows = ["projected,other,observed,target"]
        rows.extend(f"{-i / 1000},{0 if i == 6 else 50},2026-01-01,{i % 2}"
                    for i in range(1, 126))
        rows.extend(f"{100 + i},50,2026-01-01,{i % 2}" for i in range(125))
        rows.extend(f"{0 if i == 100 else 1000 + i},0,2026-01-02,{i % 2}" for i in range(250))
        run = subprocess.run(
            [sys.executable, "audit.py", "-", "--target", "target", "--time-column", "observed",
             "--near-duplicate-threshold", ".0001", "--fail-on-leakage"],
            input=("\n".join(rows) + "\n").encode(), capture_output=True,
        )
        self.assertEqual(run.returncode, 1, run.stderr)
        near = json.loads(run.stdout)["split"]["near_duplicate_check"]
        self.assertTrue(near["sampled"])
        self.assertEqual(near["near_duplicate_pairs_found"], 1)
        self.assertEqual((near["examples"][0]["training_row"], near["examples"][0]["holdout_row"]), (6, 351))

    def test_near_duplicate_rms_uses_finite_normalized_coordinate_gaps(self):
        train_x = np.array([[1.2e308, 0., 0., 0.]])
        test_x = np.array([[-1.2e308, 0., 0., 0.]])
        result = near_duplicate_sample(train_x, test_x, train_x, test_x, [0], [1], 1.3e308, 42)
        self.assertEqual(result["near_duplicate_pairs_found"], 1)
        self.assertAlmostEqual(result["examples"][0]["scaled_rms_distance"] / 1e308, 1.2)

    def test_near_duplicate_cli_avoids_indexing_a_rare_binary_feature(self):
        rows = ["rare,sequence,observed,target"]
        rows.extend(f"{int(i == 0)},{i},2026-01-01,{i % 2}" for i in range(250))
        rows.extend(f"0,{230.025 if i == 200 else 1000 + i},2026-01-02,{i % 2}" for i in range(250))
        run = subprocess.run(
            [sys.executable, "audit.py", "-", "--target", "target", "--time-column", "observed",
             "--near-duplicate-threshold", ".001", "--fail-on-leakage"],
            input=("\n".join(rows) + "\n").encode(), capture_output=True,
        )
        self.assertEqual(run.returncode, 1, run.stderr)
        near = json.loads(run.stdout)["split"]["near_duplicate_check"]
        self.assertEqual(near["near_duplicate_pairs_found"], 1)
        self.assertTrue(near["sampled"])
        self.assertEqual((near["examples"][0]["training_row"], near["examples"][0]["holdout_row"]), (231, 451))

    def test_cli_bounds_input_reads_for_both_file_and_stdin(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "oversize.csv"
            path.write_bytes(INPUT)
            for source in (str(path), "-"):
                with self.subTest(source=source):
                    stream = io.TextIOWrapper(io.BytesIO(INPUT), encoding="utf-8")
                    with patch("sys.stdin", stream), patch("audit.MAX_CSV_BYTES", 16), (
                            contextlib.redirect_stderr(io.StringIO())) as stderr, (
                            contextlib.redirect_stdout(io.StringIO())) as stdout:
                        with self.assertRaises(SystemExit) as cm:
                            main([source, "--target", "target"])
                    self.assertEqual(cm.exception.code, 2)
                    self.assertIn("exceeds 32 MiB", stderr.getvalue())
                    self.assertEqual(stdout.getvalue(), "")
                    self.assertFalse(stream.closed)
                    if source == "-":
                        self.assertEqual(stream.buffer.tell(), 17)

    def test_binary_metrics_reject_invalid_predictions_without_broadcasting(self):
        valid = score([0, 1], [False, True], ["no", "yes"])
        self.assertEqual(valid["accuracy"], 1)
        for actual, predictions in (([0, 1], [0]), ([0, 1], [2, 1]), ([], [])):
            with self.subTest(actual=actual, predictions=predictions), self.assertRaisesRegex(ValueError, "score requires"):
                score(actual, predictions, ["no", "yes"])
        with self.assertRaisesRegex(ValueError, "class names"):
            score([0, 1], [0, 1], ["same", "same"])

    def test_exclusion_iterators_are_used_by_validation_parsing_and_receipt(self):
        data = INPUT
        expected = build_receipt(data, "target", ["post_status"])
        receipt = build_receipt(data, "target", iter(["post_status"]))
        self.assertEqual(receipt, expected)
        self.assertEqual(receipt["features"]["excluded_by_request"], ["post_status"])
        with self.assertRaisesRegex(ValueError, "cannot include the target"):
            build_receipt(data, "target", iter(["post_status", "target"]))

    def test_temporal_cli_rejects_out_of_range_utc_offset_minutes(self):
        data = TEMPORAL.replace(b"2026-01-04T00:00Z", b"2026-01-04T00:00+00:99")
        run = subprocess.run(
            [sys.executable, "audit.py", "-", "--target", "target", "--time-column", "observed",
             "--exclude", "entity"], input=data, capture_output=True,
        )
        self.assertEqual(run.returncode, 2)
        self.assertEqual(run.stdout, b"")
        self.assertIn(b"line 2", run.stderr)
        self.assertIn(b"ISO-8601", run.stderr)

    def test_leakage_gate_reports_flagged_matches_and_preserves_receipt(self):
        args = [sys.executable, "audit.py", "-", "--target", "target", "--exclude", "entity",
                "--time-column", "observed", "--near-duplicate-threshold", ".01", "--holdout", ".2"]
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                result = subprocess.run(args + (["--fail-on-leakage"] if enabled else []),
                                        input=TEMPORAL, capture_output=True)
                self.assertEqual(result.returncode, int(enabled))
                receipt = json.loads(result.stdout)
                if enabled:
                    self.assertEqual(receipt["leakage_gate"], {"passed": False, "exact_groups_found": 1,
                                     "near_pairs_found": 1, "near_check_status": "potential_leakage"})
                else:
                    self.assertNotIn("leakage_gate", receipt)
        clean = subprocess.run([sys.executable, "audit.py", "-", "--target", "target", "--fail-on-leakage"],
                               input=INPUT, capture_output=True)
        self.assertEqual(clean.returncode, 0, clean.stderr)
        self.assertTrue(json.loads(clean.stdout)["leakage_gate"]["passed"])

    def test_scaling_preserves_tiny_and_huge_training_variation(self):
        train = np.array([[-1e-200, -1e200, 4], [1e-200, 1e200, 4]])
        fit, holdout = scale_from_train(train, np.array([[.5e-200, .5e200, 6]]))
        np.testing.assert_allclose(fit, [[-1, -1, 0], [1, 1, 0]])
        np.testing.assert_allclose(holdout, [[.5, .5, 2]])

    def test_temporal_chooses_nearest_entity_safe_cut(self):
        data = (b"x,time,entity,y\n1,2026-01-01,a,no\n2,2026-01-02,b,yes\n"
                b"3,2026-01-03,c,no\n4,2026-01-04,shared,yes\n"
                b"5,2026-01-05,shared,no\n6,2026-01-06,d,yes\n"
                b"7,2026-01-07,e,no\n8,2026-01-08,f,yes\n")
        result = build_receipt(data, "y", group_by="entity", time_column="time", test_fraction=.5)
        self.assertEqual(result["rows"]["training"], 3)
        self.assertEqual(result["split"]["entity_groups_crossing"], 0)
        self.assertEqual(result["split"]["holdout_start_utc"], "2026-01-04T00:00:00+00:00")

    def test_temporal_cli_keeps_equal_instants_together_and_reports_overlaps(self):
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve().parents[1] / "audit.py"), "-", "--target", "target",
             "--time-column", "observed", "--exclude", "entity", "--holdout", "0.2",
             "--near-duplicate-threshold", "0.01"],
            input=TEMPORAL, capture_output=True, check=True,
        )
        receipt = json.loads(result.stdout)
        split = receipt["split"]
        self.assertEqual(receipt["rows"], {"total": 6, "training": 4, "holdout": 2})
        self.assertEqual(receipt["features"]["used"], ["x"])
        self.assertEqual(split["training_end_utc"], "2026-01-02T00:00:00+00:00")
        self.assertEqual(split["holdout_start_utc"], "2026-01-04T00:00:00+00:00")
        self.assertEqual(split["identical_feature_groups_crossing"], 1)
        self.assertEqual(split["exact_duplicate_check"], "potential_leakage")
        near = split["near_duplicate_check"]
        self.assertEqual((near["pairs_checked"], near["near_duplicate_pairs_found"]), (8, 1))
        self.assertEqual((near["examples"][0]["training_row"], near["examples"][0]["holdout_row"]), (2, 1))
        self.assertAlmostEqual(near["examples"][0]["scaled_rms_distance"], 0.05 / np.sqrt(125.0))

    def test_temporal_rejects_shared_entity_and_invalid_dates(self):
        with self.assertRaisesRegex(ValueError, "entity groups cross"):
            build_receipt(TEMPORAL, "target", group_by="entity", time_column="observed")
        with self.assertRaisesRegex(ValueError, "line 2.*ISO-8601"):
            build_receipt(TEMPORAL.replace(b"2026-01-04T00:00Z", b"01/04/2026"),
                          "target", ["entity"], time_column="observed")
        with self.assertRaisesRegex(ValueError, "no chronological split"):
            build_receipt(b"x,time,y\n1,2026-01-01,no\n2,2026-01-01,yes\n",
                          "y", time_column="time")

    def test_near_duplicate_budget_is_deterministic_and_reports_partial_coverage(self):
        train = np.arange(300.0).reshape(-1, 1)
        test = train + 1000.5
        test[187] = 42.025  # One near neighbor in a pair space larger than the scan budget.
        args = (train, test, train, test, np.arange(300), np.arange(300, 600), 0.1, 42)
        first = near_duplicate_sample(*args)
        self.assertEqual(first, near_duplicate_sample(*args))
        self.assertEqual((first["candidate_pairs"], first["pairs_checked"]), (90_000, 2_400))
        self.assertEqual(first["search_strategy"], "sorted_feature_candidates")
        self.assertEqual(first["status"], "potential_leakage")
        self.assertEqual(first["near_duplicate_pairs_found"], 1)
        self.assertEqual(first["examples"][0]["training_row"], 43)
        self.assertEqual(first["examples"][0]["holdout_row"], 488)
        with self.assertRaisesRegex(ValueError, "threshold must be finite"):
            build_receipt(INPUT, "target", near_duplicate_threshold=float("inf"))

    def test_malformed_csv_points_to_physical_source_line(self):
        cases = (
            (b'"malformed"x,target\n', "line 1: malformed CSV header"),
            (b'x,target\n1,no\n"broken\ncontinued"x,yes\n', "line 4: malformed CSV record"),
        )
        for raw, diagnostic in cases:
            with self.subTest(raw=raw), self.assertRaisesRegex(ValueError, diagnostic):
                build_receipt(raw, "target")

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

    def test_entity_split_keeps_transitive_feature_duplicates_together(self):
        X = np.array([[0], [1], [1], [2], [3], [4], [5], [6]])
        y = np.array([0, 1, 1, 0, 0, 1, 0, 1])
        entities = ["a", "a", "b", "b", "c", "c", "d", "d"]
        for seed in range(10):
            train, holdout, repeats, groups = entity_holdout(X, y, entities, 0.25, seed)
            again = entity_holdout(X, y, entities, 0.25, seed)
            np.testing.assert_array_equal(train, again[0])
            np.testing.assert_array_equal(holdout, again[1])
            self.assertEqual((repeats, groups), (1, 3))
            self.assertFalse(set(X[train, 0]) & set(X[holdout, 0]))
            self.assertFalse({entities[i] for i in train} & {entities[i] for i in holdout})
            self.assertEqual(set(y[train]), {0, 1})
            self.assertEqual(set(y[holdout]), {0, 1})
            self.assertEqual(sorted([*train, *holdout]), list(range(8)))

    def test_entity_split_supports_pure_groups_and_rejects_impossible_splits(self):
        X = np.arange(8).reshape(-1, 1)
        y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        train, holdout, _, _ = entity_holdout(X, y, list("aabbccdd"), 0.5, 42)
        self.assertEqual(set(y[train]), {0, 1})
        self.assertEqual(set(y[holdout]), {0, 1})
        with self.assertRaisesRegex(ValueError, "too few independent groups"):
            entity_holdout(X, y, list("aaaaccdd"), 0.5, 42)
        with self.assertRaisesRegex(ValueError, "conflicting labels"):
            entity_holdout(np.zeros((8, 1)), y, list("aabbccdd"), 0.5, 42)

    def test_cli_entity_ids_are_excluded_and_not_written_to_receipt(self):
        counts = b"x,account,target\n0,private-a,no\n1,private-a,yes\n2,private-b,no\n3,private-b,yes\n4,private-c,no\n5,private-c,yes\n"
        stream = io.TextIOWrapper(io.BytesIO(counts), encoding="utf-8")
        output = io.StringIO()
        with patch("sys.stdin", stream), contextlib.redirect_stdout(output):
            status = main(["-", "--target", "target", "--group-by", "account"])
        self.assertEqual(status, 0)
        self.assertNotIn("private-", output.getvalue())
        report = json.loads(output.getvalue())
        self.assertEqual(report["features"]["used"], ["x"])
        self.assertEqual(report["split"]["group_column"], "account")
        self.assertEqual(report["split"]["connected_groups"], 3)
        self.assertEqual(report["split"]["strategy"], "seeded_entity_and_exact_feature_groups")
        with self.assertRaisesRegex(ValueError, "is empty"):
            build_receipt(counts.replace(b"private-a", b" "), "target", group_by="account")
        for disallowed in ("missing", "target"):
            with self.subTest(group_by=disallowed), self.assertRaisesRegex(ValueError, "group column"):
                build_receipt(counts, "target", group_by=disallowed)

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

    def test_blank_data_lines_keep_metrics_and_physical_line_numbers(self):
        spaced = INPUT.replace(b"1,1,10,no\n", b"1,1,10,no\n\n", 1) + b"\n"
        original = build_receipt(INPUT, "target")
        candidate = build_receipt(spaced, "target")
        self.assertNotEqual(original.pop("input_sha256"), candidate.pop("input_sha256"))
        self.assertEqual(original, candidate)

        malformed = b"x,target\n1,no\n\n2,no,extra\n"
        with self.assertRaisesRegex(ValueError, "line 4: expected 2 fields"):
            build_receipt(malformed, "target")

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

    def test_gain_gate_adds_matched_baseline_to_receipt(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "input.csv"
            source.write_bytes(INPUT)
            for threshold, expected in (("0", 0), ("0.1", 1)):
                with self.subTest(threshold=threshold):
                    stdout, stderr = io.StringIO(), io.StringIO()
                    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                        status = main([str(source), "--target", "target", "--gate-model", "majority",
                                       "--min-macro-f1", "0", "--min-macro-f1-gain", threshold])
                    report = json.loads(stdout.getvalue())
                    gate = report["quality_gate"]
                    self.assertEqual(gate["majority_macro_f1"], report["metrics"]["majority"]["macro_f1"])
                    self.assertEqual(gate["measured_macro_f1_gain"], 0)
                    self.assertEqual(gate["minimum_macro_f1_gain"], float(threshold))
                    self.assertEqual(gate["passed"], expected == 0)
                    self.assertEqual(status, expected)
                    self.assertEqual("gain over majority" in stderr.getvalue(), expected == 1)

    def test_gain_gate_works_without_an_absolute_threshold(self):
        stream = io.TextIOWrapper(io.BytesIO(INPUT), encoding="utf-8")
        output = io.StringIO()
        with patch("sys.stdin", stream), contextlib.redirect_stdout(output):
            status = main(["-", "--target", "target", "--min-macro-f1-gain", "0"])
        gate = json.loads(output.getvalue())["quality_gate"]
        self.assertEqual(gate["model"], "logistic_regression")
        self.assertNotIn("minimum_macro_f1", gate)
        self.assertEqual(gate["measured_macro_f1_gain"], gate["measured_macro_f1"] - gate["majority_macro_f1"])
        self.assertEqual(status, 0)

    def test_quality_gate_rejects_invalid_threshold_or_orphaned_model(self):
        for args in (["--min-macro-f1", "nan"], ["--min-macro-f1", "1.01"],
                     ["--min-macro-f1", "-0.01"], ["--min-macro-f1-gain", "inf"],
                     ["--min-macro-f1-gain", "-0.01"], ["--min-class-recall", "nan"], ["--min-class-recall", "1.01"],
                     ["--gate-model", "majority"]):
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as exc:
                    main(["unused.csv", "--target", "target", *args])
                self.assertEqual(exc.exception.code, 2)

    def test_class_recall_gate_catches_a_class_the_model_never_detects(self):
        for threshold, expected in (("0", 0), ("0.1", 1)):
            with self.subTest(threshold=threshold):
                stream = io.TextIOWrapper(io.BytesIO(INPUT), encoding="utf-8")
                output, error = io.StringIO(), io.StringIO()
                with patch("sys.stdin", stream), contextlib.redirect_stdout(output), contextlib.redirect_stderr(error):
                    status = main(["-", "--target", "target", "--gate-model", "majority",
                                   "--min-class-recall", threshold])
                gate = json.loads(output.getvalue())["quality_gate"]
                self.assertEqual(sorted(gate["measured_class_recalls"].values()), [0.0, 1.0])
                self.assertEqual(gate["minimum_class_recall"], float(threshold))
                self.assertEqual(gate["passed"], expected == 0)
                self.assertEqual("recall for class" in error.getvalue(), expected == 1)
                self.assertEqual(status, expected)

    def test_cli_invalid_schema_exits_nonzero(self):
        stream = io.TextIOWrapper(io.BytesIO(INPUT), encoding="utf-8")
        stderr = io.StringIO()
        with patch("sys.stdin", stream), contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as exc:
            main(["-", "--target", "nonexisting"])
        self.assertEqual(exc.exception.code, 2)
        self.assertIn("target column", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()

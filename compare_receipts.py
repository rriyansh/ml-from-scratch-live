"""Compare model metrics on the same audit dataset, split and feature cohort."""
import argparse
import json
import math
from pathlib import Path
import re
import sys


MODELS = ("majority", "logistic_regression", "decision_tree")
MAX_RECEIPT_BYTES = 4 * 1024 * 1024
SHA256 = re.compile(r"[0-9a-f]{64}")


def unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate receipt field {key!r}")
        obj[key] = value
    return obj


def load_receipt(path):
    with path.open("rb") as handle:
        data = handle.read(MAX_RECEIPT_BYTES + 1)
    if len(data) > MAX_RECEIPT_BYTES:
        raise ValueError(f"{path}: receipt exceeds 4 MiB")
    obj = json.loads(data, object_pairs_hook=unique_object)
    if not isinstance(obj, dict) or type(obj.get("schema_version")) is not int or obj["schema_version"] != 1:
        raise ValueError(f"{path}: expected an audit receipt with schema version 1")
    return obj


def compatibility(receipt):
    split, features = receipt.get("split"), receipt.get("features")
    classes = receipt.get("classes")
    if not isinstance(split, dict) or not isinstance(features, dict):
        raise ValueError("receipt is missing split or feature metadata")
    for value, label in ((receipt.get("input_sha256"), "input SHA-256"),
                         (split.get("partition_sha256"), "partition SHA-256")):
        if not isinstance(value, str) or SHA256.fullmatch(value) is None:
            raise ValueError(f"receipt is missing a valid {label}; regenerate it with the current auditor")
    used = features.get("used")
    if (not isinstance(classes, list) or len(classes) != 2 or
            not all(isinstance(v, str) and v for v in classes) or classes[0] == classes[1] or
            not isinstance(used, list) or not used or not all(isinstance(v, str) and v for v in used) or
            not all(isinstance(v, str) and v for v in (receipt.get("target"), split.get("strategy"),
                                                      features.get("scaling")))):
        raise ValueError("receipt has invalid target, class, split or feature metadata")
    return {
        "input SHA-256": receipt["input_sha256"],
        "target and ordered classes": (receipt["target"], classes),
        "split protocol": tuple(split.get(key) for key in
                                ("strategy", "time_column", "group_column", "requested_holdout_start_utc")),
        "partition SHA-256": split["partition_sha256"],
        "feature cohort and scaling": (used, features["scaling"]),
    }


def macro_f1(receipt, model):
    try:
        metrics = receipt["metrics"][model]
        value, matrix = metrics["macro_f1"], metrics["confusion_matrix"]
        classes = receipt["classes"]
        class_counts = receipt["split"]["holdout_per_class"]
        holdout_total = receipt["rows"]["holdout"]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"receipt is missing {model} macro F1 or holdout evidence") from exc
    if type(value) not in (float, int) or not 0 <= value <= 1:
        raise ValueError(f"receipt has invalid {model} macro F1")
    if (not isinstance(matrix, list) or len(matrix) != 2
            or not all(isinstance(row, list) and len(row) == 2 for row in matrix)
            or any(type(count) is not int or count < 0 for row in matrix for count in row)):
        raise ValueError(f"receipt has invalid {model} confusion matrix")
    actual = [sum(row) for row in matrix]
    if (not isinstance(class_counts, dict) or set(class_counts) != set(classes)
            or any(type(count) is not int or count < 1 for count in class_counts.values())
            or actual != [class_counts[label] for label in classes]
            or type(holdout_total) is not int or sum(actual) != holdout_total):
        raise ValueError(f"receipt {model} confusion matrix does not match holdout support")
    called = [sum(row[i] for row in matrix) for i in range(2)]
    derived = sum(2 * matrix[i][i] / (actual[i] + called[i]) for i in range(2)) / 2
    if not math.isclose(value, derived, rel_tol=1e-12, abs_tol=0):
        raise ValueError(f"receipt {model} macro F1 does not match its confusion matrix")
    return derived


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--model", choices=MODELS, default="logistic_regression")
    parser.add_argument("--max-macro-f1-drop", type=float, default=0.0,
                        help="maximum allowed absolute drop on a 0–1 scale (default: 0)")
    args = parser.parse_args(argv)
    limit = args.max_macro_f1_drop
    if not 0 <= limit <= 1:
        parser.error("--max-macro-f1-drop must be a finite number from 0 to 1")
    try:
        baseline, candidate = load_receipt(args.baseline), load_receipt(args.candidate)
        before, after = compatibility(baseline), compatibility(candidate)
        mismatches = [label for label in before if before[label] != after[label]]
        if mismatches:
            raise ValueError("incomparable audit receipts: " + ", ".join(mismatches))
        old, new = macro_f1(baseline, args.model), macro_f1(candidate, args.model)
        delta = new - old
        passed = -delta <= limit or math.isclose(-delta, limit, rel_tol=0, abs_tol=1e-12)
        result = {"model": args.model, "baseline_macro_f1": old, "candidate_macro_f1": new,
                  "macro_f1_delta": delta, "max_macro_f1_drop": limit, "passed": passed}
    except (OSError, ValueError) as exc:
        parser.exit(2, f"compare receipts: {exc}\n")
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())

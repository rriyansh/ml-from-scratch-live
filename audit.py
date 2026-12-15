"""Audit a numeric binary-classification CSV and emit a reproducible receipt."""
import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np

from ml import DecisionTreeClassifier, LogisticRegression


def load_table(text, target, exclusions):
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    try:
        headers = [name.strip() for name in next(reader)]
    except StopIteration as exc:
        raise ValueError("CSV is empty") from exc
    if not headers or any(not name for name in headers) or len(set(headers)) != len(headers):
        raise ValueError("CSV headers must be nonempty and unique")
    if target not in headers:
        raise ValueError(f"target column {target!r} is missing")
    if target in exclusions or not set(exclusions) <= set(headers):
        raise ValueError("excluded columns must be present and cannot include the target")
    features = [name for name in headers if name != target and name not in exclusions]
    if not features:
        raise ValueError("at least one numeric feature is required")
    x_indices, label_index = [headers.index(name) for name in features], headers.index(target)
    rows, labels = [], []
    for record in reader:
        line = reader.line_num
        if len(record) != len(headers):
            raise ValueError(f"line {line}: expected {len(headers)} fields, got {len(record)}")
        label = record[label_index].strip()
        if not label:
            raise ValueError(f"line {line}: target is empty")
        values = []
        for name, column in zip(features, x_indices):
            try:
                value = float(record[column])
            except ValueError as exc:
                raise ValueError(f"line {line}: feature {name!r} must be numeric; use --exclude if appropriate") from exc
            if not np.isfinite(value):
                raise ValueError(f"line {line}: feature {name!r} must be finite")
            values.append(value)
        rows.append(values)
        labels.append(label)
    classes = sorted(set(labels))
    if len(classes) != 2:
        raise ValueError("target must contain exactly two distinct labels")
    return np.asarray(rows), np.asarray([label == classes[1] for label in labels], dtype=int), features, classes


def grouped_holdout(X, y, fraction, seed):
    """Keep identical feature rows together; shuffle pure-label groups within class."""
    if not 0 < fraction < 1:
        raise ValueError("test fraction must be between 0 and 1")
    if seed < 0:
        raise ValueError("seed must be nonnegative")
    groups = {}
    for i, row in enumerate(X):
        groups.setdefault(tuple(row), []).append(i)
    partitions = [[], []]
    for group in groups.values():
        labels = set(y[group])
        if len(labels) != 1:
            raise ValueError("identical feature rows have conflicting labels; review observations before auditing")
        partitions[int(y[group[0]])].append(group)
    rng = np.random.default_rng(seed)
    train, holdout = [], []
    for label_groups in partitions:
        if len(label_groups) < 2:
            raise ValueError("each class needs at least two distinct feature rows for an independent holdout")
        order = rng.permutation(len(label_groups))
        sizes = np.cumsum([len(label_groups[i]) for i in order])
        goal = sizes[-1] * fraction
        stop = 1 + int(np.abs(sizes[:-1] - goal).argmin())
        for i in order[:stop]:
            holdout.extend(label_groups[i])
        for i in order[stop:]:
            train.extend(label_groups[i])
    return (np.array(sorted(train)), np.array(sorted(holdout)),
            sum(len(group) > 1 for group in groups.values()))


def label_copies(train_x, train_y):
    """Find binary columns that exactly encode the training labels in either direction."""
    same_label = train_y == train_y[0]
    return [i for i, column in enumerate(train_x.T)
            if np.unique(column).size == 2 and np.array_equal(column == column[0], same_label)]


def scale_from_train(train_x, test_x):
    """Apply only training means and standard deviations to both partitions."""
    with np.errstate(over="ignore", invalid="ignore"):
        mean = train_x.mean(axis=0)
        std = train_x.std(axis=0)
        scale = np.where(std == 0, 1, std)
        a, b = (train_x - mean) / scale, (test_x - mean) / scale
    if not all(np.isfinite(v).all() for v in (mean, scale, a, b)):
        raise ValueError("features exceed safe numerical scale; rescale values before auditing")
    return a, b


def score(y, predicted, classes):
    counts = np.bincount(2 * y + predicted, minlength=4).reshape(2, 2)
    per_class = {}
    for i, label in enumerate(classes):
        true = int(counts[i, i])
        attempted = int(counts[:, i].sum())
        support = int(counts[i].sum())
        precision = true / attempted if attempted else 0.0
        recall = true / support if support else 0.0
        f1 = 2 * true / (attempted + support) if attempted + support else 0.0
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1, "support": support}
    return {"accuracy": float(np.trace(counts) / len(y)),
            "macro_f1": sum(details["f1"] for details in per_class.values()) / 2,
            "confusion_matrix": counts.tolist(), "per_class": per_class}


def build_receipt(csv_bytes, target, exclusions=(), test_fraction=0.25, seed=42):
    X, y, features, classes = load_table(csv_bytes.decode("utf-8-sig"), target, exclusions)
    train, test, duplicate_groups = grouped_holdout(X, y, test_fraction, seed)
    suspected = label_copies(X[train], y[train])
    keep = [i for i in range(len(features)) if i not in suspected]
    if not keep:
        raise ValueError("all features look like exact label encodings in training; provide independent features")
    X = X[:, keep]
    crossings = set(map(tuple, X[train])) & set(map(tuple, X[test]))
    if crossings:
        fields = ", ".join(features[i] for i in suspected)
        raise ValueError(f"removing suspected columns ({fields}) creates cross-split duplicates; rerun with --exclude for each")
    fit, evaluate = scale_from_train(X[train], X[test])
    majority = int(np.argmax(np.bincount(y[train], minlength=2)))
    models = {
        "majority": np.full(len(test), majority, dtype=int),
        "logistic_regression": LogisticRegression(epochs=400).fit(fit, y[train]).predict(evaluate),
        "decision_tree": DecisionTreeClassifier(max_depth=3, min_samples_leaf=2).fit(fit, y[train]).predict(evaluate),
    }
    return {
        "schema_version": 1, "input_sha256": hashlib.sha256(csv_bytes).hexdigest(),
        "target": target, "classes": classes, "seed": seed, "target_holdout_fraction": test_fraction,
        "rows": {"total": len(y), "training": len(train), "holdout": len(test)},
        "split": {"strategy": "seeded_class_stratified_exact_feature_groups",
                  "duplicate_groups": duplicate_groups, "identical_feature_groups_crossing": len(crossings),
                  "training_per_class": dict(zip(classes, np.bincount(y[train], minlength=2).tolist())),
                  "holdout_per_class": dict(zip(classes, np.bincount(y[test], minlength=2).tolist()))},
        "features": {"used": [features[i] for i in keep], "excluded_by_request": sorted(set(exclusions)),
                     "excluded_as_training_label_encodings": [features[i] for i in suspected],
                     "scaling": "training_mean_and_std"},
        "metrics": {name: score(y[test], p, classes) for name, p in models.items()},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", help="CSV path, or - for standard input")
    parser.add_argument("--target", required=True, help="binary outcome column")
    parser.add_argument("--exclude", action="append", default=[], help="skip a feature column; repeat as needed")
    parser.add_argument("--holdout", type=float, default=0.25, help="approximate holdout fraction (0 to 1)")
    parser.add_argument("--seed", type=int, default=42, help="nonnegative split seed")
    parser.add_argument("--output", type=Path, help="write the JSON receipt to a file rather than standard output")
    parser.add_argument("--min-macro-f1", type=float, metavar="SCORE",
                        help="require holdout macro F1 at least SCORE (0–1); exit 1 on a miss")
    parser.add_argument("--gate-model", choices=("logistic_regression", "decision_tree", "majority"),
                        help="model to gate with --min-macro-f1 (default: logistic_regression)")
    args = parser.parse_args(argv)
    if args.gate_model is not None and args.min_macro_f1 is None:
        parser.error("--gate-model requires --min-macro-f1")
    if args.min_macro_f1 is not None and not 0 <= args.min_macro_f1 <= 1:
        parser.error("--min-macro-f1 must be a finite number from 0 to 1")
    try:
        data = sys.stdin.buffer.read() if args.csv == "-" else Path(args.csv).read_bytes()
        receipt = build_receipt(data, args.target, args.exclude, args.holdout, args.seed)
        gate = None
        if args.min_macro_f1 is not None:
            model = args.gate_model or "logistic_regression"
            measured = receipt["metrics"][model]["macro_f1"]
            gate = {"model": model, "minimum_macro_f1": args.min_macro_f1,
                    "measured_macro_f1": measured, "passed": measured >= args.min_macro_f1}
            receipt["quality_gate"] = gate
        result = json.dumps(receipt, indent=2, allow_nan=False) + "\n"
        if args.output:
            try:
                with args.output.open("x", encoding="utf-8") as handle:
                    handle.write(result)
            except FileExistsError as exc:
                raise ValueError(f"refusing to overwrite existing output: {args.output}") from exc
        else:
            sys.stdout.write(result)
        if gate is not None and not gate["passed"]:
            print(f"audit: {model} macro F1 {measured:.6g} is below {args.min_macro_f1:.6g}",
                  file=sys.stderr)
            return 1
        return 0
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"audit: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())

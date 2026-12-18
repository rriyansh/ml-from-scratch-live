"""Audit a numeric binary-classification CSV and emit a reproducible receipt."""
import argparse
import csv
import hashlib
import io
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
import re

import numpy as np

from ml import DecisionTreeClassifier, LogisticRegression


MAX_CSV_BYTES = 32 * 1024 * 1024


def _load_table(text, target, exclusions, group_by, time_column=None):
    exclusions = frozenset(exclusions)
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    try:
        headers = [name.strip() for name in next(reader)]
    except StopIteration as exc:
        raise ValueError("CSV is empty") from exc
    except csv.Error as exc:
        raise ValueError(f"line {max(1, reader.line_num)}: malformed CSV header: {exc}") from exc
    if not headers or any(not name for name in headers) or len(set(headers)) != len(headers):
        raise ValueError("CSV headers must be nonempty and unique")
    if target not in headers:
        raise ValueError(f"target column {target!r} is missing")
    if target in exclusions or not exclusions <= set(headers):
        raise ValueError("excluded columns must be present and cannot include the target")
    if group_by is not None and (group_by not in headers or group_by == target):
        raise ValueError("group column must be present and cannot be the target")
    if time_column is not None and (time_column not in headers or time_column in (target, group_by)):
        raise ValueError("time column must be present and distinct from the target and group columns")
    features = [name for name in headers if name not in (target, group_by, time_column) and name not in exclusions]
    if not features:
        raise ValueError("at least one numeric feature is required")
    x_indices, label_index = [headers.index(name) for name in features], headers.index(target)
    group_index = headers.index(group_by) if group_by is not None else None
    time_index = headers.index(time_column) if time_column is not None else None
    timestamps = [] if time_index is not None else None
    rows, labels = [], []
    entities = [] if group_index is not None else None
    while True:
        try:
            record = next(reader)
        except StopIteration:
            break
        except csv.Error as exc:
            raise ValueError(f"line {reader.line_num}: malformed CSV record: {exc}") from exc
        if not record:
            continue
        line = reader.line_num
        if len(record) != len(headers):
            raise ValueError(f"line {line}: expected {len(headers)} fields, got {len(record)}")
        label = record[label_index].strip()
        if not label:
            raise ValueError(f"line {line}: target is empty")
        if group_index is not None:
            entity = record[group_index].strip()
            if not entity:
                raise ValueError(f"line {line}: group column {group_by!r} is empty")
            entities.append(entity)
        if time_index is not None:
            try:
                timestamps.append(parse_timestamp(record[time_index].strip()))
            except (ValueError, OverflowError) as exc:
                raise ValueError(f"line {line}: time column {time_column!r} requires an ISO-8601 date or timestamp") from exc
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
    return (np.asarray(rows), np.asarray([label == classes[1] for label in labels], dtype=int),
            features, classes, entities, timestamps)


def load_table(text, target, exclusions):
    """Read numeric features and binary labels without an entity column."""
    return _load_table(text, target, exclusions, None)[:4]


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


def entity_holdout(X, y, entities, fraction, seed):
    """Split connected groups linked by entity or exact feature duplicates."""
    if not 0 < fraction < 1:
        raise ValueError("test fraction must be between 0 and 1")
    if seed < 0:
        raise ValueError("seed must be nonnegative")

    parent = list(range(len(y)))
    sizes = [1] * len(y)

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i, j):
        i, j = root(i), root(j)
        if i == j:
            return
        if sizes[i] < sizes[j]:
            i, j = j, i
        parent[j] = i
        sizes[i] += sizes[j]

    first_entity, first_row = {}, {}
    repeated_rows = set()
    for i, (row, entity) in enumerate(zip(X, entities)):
        join(i, first_entity.setdefault(entity, i))
        key = tuple(row)
        first = first_row.setdefault(key, i)
        if first != i:
            if y[first] != y[i]:
                raise ValueError("identical feature rows have conflicting labels; review observations before auditing")
            join(i, first)
            repeated_rows.add(key)

    components = {}
    for i in range(len(y)):
        components.setdefault(root(i), []).append(i)
    groups = list(components.values())
    counts = np.asarray([np.bincount(y[group], minlength=2) for group in groups])
    represented = counts > 0
    if (represented.sum(axis=0) < 2).any():
        raise ValueError("entity and duplicate links leave too few independent groups to put each class in both partitions")

    # Seed both holdout labels without taking the last training group of either.
    # A mixed component is sufficient on its own; otherwise take a pure group from each class.
    order = np.random.default_rng(seed).permutation(len(groups)).tolist()
    totals = counts.sum(axis=0)
    goal = totals * fraction

    def cost(holdout):
        return np.abs((holdout - goal) / totals).sum()

    candidates = [{i} for i in order if represented[i].all()]
    pure = [[i for i in order if represented[i, label] and not represented[i, 1 - label]]
            for label in range(2)]
    if all(pure):
        candidates.append({min(pure[label], key=lambda i: abs(counts[i, label] - goal[label]))
                           for label in range(2)})
    chosen = min(candidates, key=lambda indexes: cost(counts[sorted(indexes)].sum(axis=0)))
    held = counts[sorted(chosen)].sum(axis=0)

    for i in order:
        if i not in chosen:
            candidate = held + counts[i]
            if (candidate < totals).all() and cost(candidate) < cost(held):
                held = candidate
                chosen.add(i)

    train = sorted(row for i, group in enumerate(groups) if i not in chosen for row in group)
    holdout = sorted(row for i in chosen for row in groups[i])
    return np.array(train), np.array(holdout), len(repeated_rows), len(groups)


def parse_timestamp(value):
    """Accept ISO dates or timestamps, treating zone-less values as UTC."""
    if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}(?:T[0-9]{2}:[0-9]{2}(?::[0-9]{2}(?:\.[0-9]{1,6})?)?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])?)?", value):
        raise ValueError("expected ISO-8601 date or timestamp")
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)


def temporal_holdout(timestamps, y, fraction, entities=None):
    """Pick the nearest chronological cut that keeps ties intact and both classes present."""
    order = sorted(range(len(y)), key=timestamps.__getitem__)
    totals = np.bincount(y, minlength=2)
    earlier = np.cumsum(np.eye(2, dtype=int)[y[order]], axis=0)
    cuts = [i for i in range(1, len(order))
            if timestamps[order[i - 1]] < timestamps[order[i]]
            and (earlier[i - 1] > 0).all() and (earlier[i - 1] < totals).all()]
    if not cuts:
        raise ValueError("no chronological split keeps equal timestamps together and both labels on each side")
    if entities is not None:
        # A cut splits an entity exactly when it lies between its first
        # and last sorted positions. Mark those intervals in linear time.
        spans = {}
        for pos, row in enumerate(order):
            span = spans.setdefault(entities[row], [pos, pos])
            span[1] = pos
        deltas = np.zeros(len(order) + 1, dtype=int)
        for first, last in spans.values():
            deltas[first + 1] += 1
            deltas[last + 1] -= 1
        crossings = np.cumsum(deltas)
        cuts = [i for i in cuts if crossings[i] == 0]
        if not cuts:
            raise ValueError("entity groups cross all eligible chronological cutoffs; use disjoint entities or omit --group-by explicitly")
    cut = min(cuts, key=lambda i: abs(len(order) - i - len(order) * fraction))
    return np.asarray(sorted(order[:cut])), np.asarray(sorted(order[cut:])), timestamps[order[cut - 1]], timestamps[order[cut]]


def temporal_holdout_at(timestamps, y, cutoff, entities=None):
    """Respect a predetermined boundary: training < cutoff <= holdout."""
    train = np.array([i for i, stamp in enumerate(timestamps) if stamp < cutoff], dtype=int)
    test = np.array([i for i, stamp in enumerate(timestamps) if stamp >= cutoff], dtype=int)
    if np.unique(y[train]).size != 2 or np.unique(y[test]).size != 2:
        raise ValueError("fixed holdout start must leave both labels in training and holdout")
    if entities is not None and {entities[i] for i in train} & {entities[i] for i in test}:
        raise ValueError("entity groups cross the fixed holdout boundary")
    return train, test, max(timestamps[i] for i in train), min(timestamps[i] for i in test)


def near_duplicate_sample(train_x, test_x, raw_train, raw_test, train, test, threshold, seed):
    """Check cross-split pairs only, using a bounded feature index for larger inputs."""
    # Limit both the number of pairs and total feature-distance work.
    budget = min(50_000, max(1, 2_000_000 // train_x.shape[1]))
    population = len(train) * len(test)
    if population <= budget:
        sampled = np.arange(population)
        strategy = "exhaustive"
    else:
        # The greatest range can belong to a sparse binary feature, leaving
        # almost every row tied and only the first few rows searchable.
        # Probe distinct values in a bounded subset of training data only.
        with np.errstate(over="ignore"):
            spans = np.ptp(train_x, axis=0)
        short_list = np.argsort(-spans, kind="stable")[:8].tolist()
        probe_rows = np.linspace(0, len(train_x) - 1, min(257, len(train_x)), dtype=int)
        axis = max(short_list, key=lambda column: np.unique(train_x[probe_rows, column]).size)
        order = np.argsort(train_x[:, axis], kind="stable")
        width = min(len(train), 8, max(1, budget // len(test)))
        queries = min(len(test), budget // width)
        holdout = (np.arange(len(test)) if queries == len(test)
                   else np.sort(np.random.default_rng(seed).choice(len(test), queries, replace=False, shuffle=False)))
        projection = train_x[order, axis]
        projected_queries = test_x[holdout, axis]
        right = np.searchsorted(projection, projected_queries, side="left")
        left = right - 1
        candidates = np.empty((queries, width), dtype=int)
        # Merge the two sorted sides by distance; a symmetric slice around
        # insertion spends half its budget on the far side of a large gap.
        with np.errstate(over="ignore"):
            for slot in range(width):
                left_gap = projected_queries - projection[left.clip(0, len(train) - 1)]
                right_gap = projection[right.clip(0, len(train) - 1)] - projected_queries
                take_left = (left >= 0) & ((right == len(train)) | (left_gap <= right_gap))
                candidates[:, slot] = np.where(take_left, left, right)
                left -= take_left
                right += ~take_left
        sampled = (order[candidates] * len(test) + holdout[:, None]).ravel()
        strategy = "sorted_feature_candidates"
    sample_size = len(sampled)
    flags, examples = 0, []
    block_size = min(512, max(1, 32_768 // train_x.shape[1]))
    for offset in range(0, sample_size, block_size):
        i, j = np.divmod(sampled[offset:offset + block_size], len(test))
        exact = np.all(raw_train[i] == raw_test[j], axis=1)
        with np.errstate(over="ignore", invalid="ignore"):
            a, b = train_x[i], test_x[j]
            normalization = np.sqrt(train_x.shape[1])
            delta = a - b
            scaled = delta / normalization
            # A coordinate gap may overflow even though its RMS contribution
            # is finite. Normalize the endpoints first for those gaps only.
            overflowed = ~np.isfinite(delta)
            scaled[overflowed] = a[overflowed] / normalization - b[overflowed] / normalization
            distances = np.hypot.reduce(scaled, axis=1)
        for k in np.flatnonzero(~exact & (distances <= threshold)):
            flags += 1
            if len(examples) < 10:
                examples.append({"training_row": int(train[i[k]]) + 1, "holdout_row": int(test[j[k]]) + 1,
                                 "scaled_rms_distance": float(distances[k])})
    return {"metric": "training_scaled_rms", "threshold": threshold, "candidate_pairs": population,
            "pairs_checked": sample_size, "search_strategy": strategy, "sampled": sample_size < population,
            "status": "potential_leakage" if flags else ("none_in_sample" if sample_size < population else "none"),
            "near_duplicate_pairs_found": flags, "examples": examples}


def label_copies(train_x, train_y):
    """Find binary columns that exactly encode the training labels in either direction."""
    same_label = train_y == train_y[0]
    return [i for i, column in enumerate(train_x.T)
            if np.unique(column).size == 2 and np.array_equal(column == column[0], same_label)]


def scale_from_train(train_x, test_x):
    """Apply only training means and standard deviations to both partitions."""
    with np.errstate(over="ignore", invalid="ignore"):
        # Retain ordinary NumPy scaling where its original-unit operations
        # are reliable, then normalize only unsafe columns below.
        direct_mean = train_x.mean(axis=0)
        direct_std = train_x.std(axis=0)
        constant = np.all(train_x == train_x[0], axis=0)
        reliable = np.isfinite(direct_mean) & np.isfinite(direct_std) & ((direct_std > 0) | constant)

        # Stabilize variance without learning any scale from held-out values.
        magnitude = np.max(np.abs(train_x), axis=0)
        safe_magnitude = np.where(magnitude == 0, 1, magnitude)
        normalized = train_x / safe_magnitude
        offset = normalized.mean(axis=0)
        std = normalized.std(axis=0)
        active = std > 0
        a = np.zeros_like(normalized)
        b = np.empty(test_x.shape, dtype=float)
        a[:, active] = (normalized[:, active] - offset[active]) / std[active]
        # Subtract the original-unit offset first when representable to
        # preserve small differences between similarly large values.
        mean = offset[active] * safe_magnitude[active]
        delta = test_x[:, active] - mean
        delta_scaled = np.where(np.isfinite(delta), delta / safe_magnitude[active],
                                test_x[:, active] / safe_magnitude[active] - offset[active])
        b[:, active] = delta_scaled / std[active]
        b[:, ~active] = test_x[:, ~active] - train_x[0, ~active]
        scale = np.where(direct_std[reliable] == 0, 1, direct_std[reliable])
        direct_a = (train_x[:, reliable] - direct_mean[reliable]) / scale
        direct_b = (test_x[:, reliable] - direct_mean[reliable]) / scale
        finite = np.isfinite(direct_a).all(axis=0) & np.isfinite(direct_b).all(axis=0)
        cols = np.flatnonzero(reliable)[finite]
        a[:, cols], b[:, cols] = direct_a[:, finite], direct_b[:, finite]
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("features exceed safe numerical scale; rescale values before auditing")
    return a, b


def score(y, predicted, classes):
    y, predicted = np.asarray(y), np.asarray(predicted)
    if y.ndim != 1 or y.shape != predicted.shape or not y.size:
        raise ValueError("score requires aligned, nonempty vectors")
    if len(classes) != 2 or classes[0] == classes[1] or not (
            np.isin(y, [0, 1]).all() and np.isin(predicted, [0, 1]).all()):
        raise ValueError("score requires two class names and labels encoded as 0 or 1")
    counts = np.bincount(2 * y.astype(int) + predicted.astype(int), minlength=4).reshape(2, 2)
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


def feature_drift_report(train_x, holdout_x, feature_names):
    """Descriptive marginal drift; the training distribution is the reference."""
    report = {}
    for index, name in enumerate(feature_names):
        reference = np.sort(train_x[:, index])
        observed = np.sort(holdout_x[:, index])
        below = int(np.searchsorted(observed, reference[0], side="left"))
        above = int(len(observed) - np.searchsorted(observed, reference[-1], side="right"))
        # Right-continuous empirical CDFs, evaluated at all observed jumps.
        # Evaluating both after equal values avoids false drift from ties.
        points = np.unique(np.concatenate((reference, observed)))
        train_cdf = np.searchsorted(reference, points, side="right") / len(reference)
        holdout_cdf = np.searchsorted(observed, points, side="right") / len(observed)
        report[name] = {"ks_distance": float(np.max(np.abs(train_cdf - holdout_cdf))),
                        "train_constant": bool(reference[0] == reference[-1]),
                        "holdout_below_train_range": below,
                        "holdout_above_train_range": above,
                        "holdout_outside_train_range_fraction": (below + above) / len(observed)}
    return report


def partition_fingerprint(train, holdout):
    digest = hashlib.sha256(b"tabular-model-audit/partition/v1\0")
    for rows in (train, holdout):
        digest.update(len(rows).to_bytes(8, "little"))
        digest.update(np.asarray(rows, dtype="<u8").tobytes())
    return digest.hexdigest()


def build_receipt(csv_bytes, target, exclusions=(), test_fraction=None, seed=42, *, group_by=None,
                  time_column=None, near_duplicate_threshold=None, holdout_start=None, feature_drift=False):
    fixed_cutoff = None
    if holdout_start is not None:
        if time_column is None or test_fraction is not None:
            raise ValueError("--holdout-start requires --time-column and cannot be combined with --holdout")
        try:
            fixed_cutoff = parse_timestamp(holdout_start)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("--holdout-start requires an ISO-8601 date or timestamp") from exc
    else:
        test_fraction = 0.25 if test_fraction is None else test_fraction
        if not 0 < test_fraction < 1:
            raise ValueError("test fraction must be between 0 and 1")
    if seed < 0:
        raise ValueError("seed must be nonnegative")
    if near_duplicate_threshold is not None and (not np.isfinite(near_duplicate_threshold) or near_duplicate_threshold <= 0):
        raise ValueError("near-duplicate threshold must be finite and greater than 0")
    exclusions = frozenset(exclusions)
    X, y, features, classes, entities, timestamps = _load_table(csv_bytes.decode("utf-8-sig"), target, exclusions, group_by, time_column)
    split_details = {"strategy": "seeded_class_stratified_exact_feature_groups"}
    if timestamps is not None:
        if fixed_cutoff is None:
            train, test, train_end, test_start = temporal_holdout(timestamps, y, test_fraction, entities)
        else:
            train, test, train_end, test_start = temporal_holdout_at(timestamps, y, fixed_cutoff, entities)
        _, duplicate_counts = np.unique(X, axis=0, return_counts=True)
        duplicate_groups = int((duplicate_counts > 1).sum())
        split_details = {"strategy": "chronological", "time_column": time_column,
                         "training_end_utc": train_end.isoformat(), "holdout_start_utc": test_start.isoformat()}
        if fixed_cutoff is not None:
            split_details.update(strategy="chronological_fixed_cutoff",
                                 requested_holdout_start_utc=fixed_cutoff.isoformat())
        if group_by is not None:
            split_details.update(group_column=group_by, entity_groups_crossing=0)
    elif entities is None:
        train, test, duplicate_groups = grouped_holdout(X, y, test_fraction, seed)
    else:
        train, test, duplicate_groups, components = entity_holdout(X, y, entities, test_fraction, seed)
        split_details = {"strategy": "seeded_entity_and_exact_feature_groups",
                         "group_column": group_by, "connected_groups": components}
    suspected = label_copies(X[train], y[train])
    keep = [i for i in range(len(features)) if i not in suspected]
    if not keep:
        raise ValueError("all features look like exact label encodings in training; provide independent features")
    X = X[:, keep]
    crossings = set(map(tuple, X[train])) & set(map(tuple, X[test]))
    if crossings and timestamps is None:
        fields = ", ".join(features[i] for i in suspected)
        raise ValueError(f"removing suspected columns ({fields}) creates cross-split duplicates; rerun with --exclude for each")
    retained = [features[i] for i in keep]
    drift = {"feature_drift": feature_drift_report(X[train], X[test], retained)} if feature_drift else {}
    fit, evaluate = scale_from_train(X[train], X[test])
    if timestamps is not None:
        split_details["exact_duplicate_check"] = "potential_leakage" if crossings else "none"
    if near_duplicate_threshold is not None:
        split_details["near_duplicate_check"] = near_duplicate_sample(
            fit, evaluate, X[train], X[test], train, test, near_duplicate_threshold, seed)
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
        "split": {**split_details, "partition_sha256": partition_fingerprint(train, test),
                  "duplicate_groups": duplicate_groups, "identical_feature_groups_crossing": len(crossings),
                  "training_per_class": dict(zip(classes, np.bincount(y[train], minlength=2).tolist())),
                  "holdout_per_class": dict(zip(classes, np.bincount(y[test], minlength=2).tolist()))},
        **drift,
        "features": {"used": retained, "excluded_by_request": sorted(set(exclusions)),
                     "excluded_as_training_label_encodings": [features[i] for i in suspected],
                     "scaling": "training_mean_and_std"},
        "metrics": {name: score(y[test], p, classes) for name, p in models.items()},
    }


def read_csv_input(source):
    stream = sys.stdin.buffer if source == "-" else Path(source).open("rb")
    try:
        data = stream.read(MAX_CSV_BYTES + 1)
    finally:
        if source != "-":
            stream.close()
    if len(data) > MAX_CSV_BYTES:
        raise ValueError("CSV input exceeds 32 MiB; reduce it before auditing")
    return data


def write_new_receipt(path, content):
    """Publish a complete receipt without replacing an existing path."""
    with tempfile.TemporaryDirectory(prefix=".audit-receipt-", dir=path.parent) as directory:
        staged = Path(directory) / "receipt.json"
        staged.write_text(content, encoding="utf-8")
        try:
            os.link(staged, path)
        except FileExistsError as exc:
            raise ValueError(f"refusing to overwrite existing output: {path}") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", help="CSV path, or - for standard input")
    parser.add_argument("--target", required=True, help="binary outcome column")
    parser.add_argument("--exclude", action="append", default=[], help="skip a feature column; repeat as needed")
    parser.add_argument("--group-by", metavar="COLUMN",
                        help="keep rows sharing this entity ID or identical features in one partition")
    parser.add_argument("--time-column", metavar="COLUMN",
                        help="use ISO-8601 dates/timestamps for a strict chronological holdout")
    parser.add_argument("--feature-drift", action="store_true",
                        help="report per-feature distribution distances and holdout range coverage")
    parser.add_argument("--near-duplicate-threshold", type=float, metavar="DISTANCE",
                        help="flag cross-split neighbors within this training-scaled RMS distance")
    split_options = parser.add_mutually_exclusive_group()
    split_options.add_argument("--holdout", type=float, help="approximate holdout fraction (default: 0.25)")
    split_options.add_argument("--holdout-start", metavar="ISO_DATE_OR_TIME",
                               help="fixed inclusive holdout start; requires --time-column")
    parser.add_argument("--seed", type=int, default=42, help="nonnegative split seed")
    parser.add_argument("--output", type=Path, help="write the JSON receipt to a file rather than standard output")
    parser.add_argument("--min-macro-f1", type=float, metavar="SCORE",
                        help="require holdout macro F1 at least SCORE (0–1); exit 1 on a miss")
    parser.add_argument("--min-macro-f1-gain", type=float, metavar="SCORE",
                        help="require an absolute holdout macro-F1 gain over majority (0–1)")
    parser.add_argument("--min-holdout-per-class", type=int, metavar="ROWS",
                        help="exit 1 when any holdout class has fewer than ROWS observations")
    parser.add_argument("--min-class-recall", type=float, metavar="SCORE",
                        help="require recall of at least SCORE (0–1) for each holdout class")
    parser.add_argument("--fail-on-leakage", action="store_true",
                        help="exit 1 when a cross-split exact or near-duplicate is flagged")
    parser.add_argument("--gate-model", choices=("logistic_regression", "decision_tree", "majority"),
                        help="model for the quality gates (default: logistic_regression)")
    args = parser.parse_args(argv)
    if args.holdout_start is not None and args.time_column is None:
        parser.error("--holdout-start requires --time-column")
    if args.min_holdout_per_class is not None and args.min_holdout_per_class < 1:
        parser.error("--min-holdout-per-class must be a positive integer")
    gate_options = ("min_macro_f1", "min_macro_f1_gain", "min_class_recall")
    gate_enabled = any(getattr(args, option) is not None for option in gate_options)
    if args.gate_model is not None and not gate_enabled:
        parser.error("--gate-model requires --min-macro-f1, --min-macro-f1-gain, or --min-class-recall")
    for option in gate_options:
        value = getattr(args, option)
        if value is not None and not 0 <= value <= 1:
            parser.error(f"--{option.replace('_', '-')} must be a finite number from 0 to 1")
    try:
        data = read_csv_input(args.csv)
        receipt = build_receipt(data, args.target, args.exclude, args.holdout, args.seed, group_by=args.group_by,
                                time_column=args.time_column, near_duplicate_threshold=args.near_duplicate_threshold,
                                holdout_start=args.holdout_start, feature_drift=args.feature_drift)
        failures = []
        if gate_enabled:
            model = args.gate_model or "logistic_regression"
            measured = receipt["metrics"][model]["macro_f1"]
            gate = {"model": model, "measured_macro_f1": measured}
            if args.min_macro_f1 is not None:
                gate["minimum_macro_f1"] = args.min_macro_f1
                if measured < args.min_macro_f1:
                    failures.append(f"{model} macro F1 {measured:.6g} is below {args.min_macro_f1:.6g}")
            if args.min_macro_f1_gain is not None:
                baseline = receipt["metrics"]["majority"]["macro_f1"]
                gain = measured - baseline
                gate.update(majority_macro_f1=baseline, measured_macro_f1_gain=gain,
                            minimum_macro_f1_gain=args.min_macro_f1_gain)
                if gain < args.min_macro_f1_gain:
                    failures.append(f"{model} macro F1 gain over majority {gain:.6g} is below "
                                    f"{args.min_macro_f1_gain:.6g}")
            if args.min_class_recall is not None:
                recalls = {label: details["recall"]
                           for label, details in receipt["metrics"][model]["per_class"].items()}
                gate.update(minimum_class_recall=args.min_class_recall, measured_class_recalls=recalls)
                for label, recall in recalls.items():
                    if recall < args.min_class_recall:
                        failures.append(f"{model} recall for class {label!r} {recall:.6g} is below "
                                        f"{args.min_class_recall:.6g}")
            gate["passed"] = not failures
            receipt["quality_gate"] = gate
        if args.min_holdout_per_class is not None:
            minimum = args.min_holdout_per_class
            support = receipt["split"]["holdout_per_class"]
            shortfall = {name: count for name, count in support.items() if count < minimum}
            receipt["holdout_support_gate"] = {"minimum_per_class": minimum,
                                               "rows_per_class": support, "passed": not shortfall}
            for name, count in shortfall.items():
                failures.append(f"holdout class {name!r} has {count} rows, below the required {minimum}")
        if args.fail_on_leakage:
            split = receipt["split"]
            exact = split["identical_feature_groups_crossing"]
            near = split.get("near_duplicate_check")
            near_count = near["near_duplicate_pairs_found"] if near is not None else None
            if exact:
                failures.append(f"cross-split exact feature groups found: {exact}")
            if near_count:
                failures.append(f"cross-split near-duplicate pairs found: {near_count}")
            receipt["leakage_gate"] = {"passed": not (exact or near_count),
                                       "exact_groups_found": exact, "near_pairs_found": near_count,
                                       "near_check_status": near["status"] if near is not None else "not_requested"}
        result = json.dumps(receipt, indent=2, allow_nan=False) + "\n"
        if args.output:
            write_new_receipt(args.output, result)
        else:
            sys.stdout.write(result)
        if failures:
            for message in failures:
                print(f"audit: {message}", file=sys.stderr)
            return 1
        return 0
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"audit: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())

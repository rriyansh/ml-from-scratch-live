# Tabular Model Audit

Audit a numeric binary-classification CSV before investing in model tuning. One command compares a majority baseline, logistic regression, and a shallow decision tree on the same holdout, then writes a JSON receipt showing exactly what went into the comparison. Python and NumPy only.

## Quick start

```sh
python -m pip install -r requirements.txt
python audit.py examples/support-escalation.csv --target escalated --output audit.json
python -m unittest discover -v
```

The bundled CSV is synthetic support-ticket data, not customer data. It contains 48 rows, four groups of exact duplicate features, and an exported status that encodes the outcome. The default run holds out 12 rows, keeps each duplicate group together, excludes the status column after inspecting training rows, and reports zero groups crossing the split. Held-out macro-F1 on that example is 0.3333 for the majority baseline, 1.0000 for logistic regression, and 0.8333 for the decision tree. This is demonstration output, not a benchmark.

For your own CSV:

```sh
python audit.py tickets.csv --target escalated --exclude ticket_id --exclude resolved_at --seed 42
```

Standard output is JSON unless you pass `--output`. Use `-` instead of a filename to read CSV from standard input. Inputs are limited to 32 MiB in both modes. Input needs a header, exactly two nonempty target labels, finite numeric feature columns, and at least two distinct feature groups per class. Use `--exclude` for identifiers, free text, and fields unavailable at prediction time. Invalid input exits with code 2 and an error on standard error. Use a fresh output path for each run; the CLI will not overwrite an existing file. To publish a complete receipt without overwriting another run, the output directory must support hard links. On a filesystem that does not, omit `--output` and consume the JSON from standard output.

## Optional CI quality gate

```sh
python audit.py examples/support-escalation.csv --target escalated --min-macro-f1 0.8
```

The default gate checks logistic regression. Use `--gate-model` to select another model. The command still writes or prints the JSON receipt if the quality gate fails and exits with code 1, so CI can keep the evidence.

To keep a failed gate's evidence in GitHub Actions, give the gate a new output
filename and upload that receipt in a separate `if: always()` step. Preserve the
audit's exit code: exit 1 leaves a usable receipt for an unmet threshold;
exit 2 means the input was invalid or the receipt could not be written.

Guard against a metric based on too few examples: `--min-holdout-per-class 5`
requires at least five holdout observations for **each** class. It writes the
per-class counts to the receipt and exits 1 on a miss, independently of model
performance or leakage gates.

A high raw score is less useful if a majority baseline scores almost as well.
Use `--min-macro-f1-gain` for an absolute improvement over that baseline on the
same holdout. In this example, both the raw score and the gain must pass:

```sh
python audit.py examples/support-escalation.csv --target escalated --min-macro-f1 0.8 --min-macro-f1-gain 0.10
```

A gain of 0.10 means 0.10 macro-F1 points, not a 10 percent relative increase.
The quality-gate receipt includes the baseline score and the measured and
required gains when the gain gate is enabled.

Use `--min-class-recall` if missing either class is unacceptable, even when aggregate metrics pass. For example, `--min-class-recall 0.60` requires the selected model to detect at least 60% of the holdout examples within each class. The gate records each measured recall and can be combined with either macro-F1 gate.

### Keep customer or entity rows together

For observations of the same customers, households, or devices, pass the ID column explicitly:

```sh
python audit.py tickets.csv --target escalated --group-by customer_id --holdout 0.25
```

This keeps shared IDs and exact-feature duplicates together, including duplicate links between different IDs. The ID column is not a model feature, and only the column name and combined group count appear in the split report, not ID values. IDs are trimmed, matched exactly, and must not be blank. The holdout is approximate: connected groups cannot be broken, and both partitions must contain both labels. If that is impossible, the command exits with code 2 rather than reporting a misleading score. Omit the flag to keep the original duplicate-only split.

## Temporal splits and near-duplicate checks

```sh
python audit.py tickets.csv --target escalated --time-column opened_at --near-duplicate-threshold 0.05
```

`--time-column` excludes that column from features and creates a holdout strictly later than the training period. Use ISO-8601 dates (`2026-01-02`) or timestamps (`2026-01-02T14:30:00+05:30`); dates and zone-less times are interpreted as UTC. Equal instants stay together. The cut closest to the requested size must contain both labels on each side. The receipt gives the UTC boundary and reports any exact feature overlap as potential leakage; it does not move rows across time to hide it. If you also specify `--group-by`, the nearest eligible cutoff must keep every entity on one side. The command refuses the split only if no cutoff satisfies both constraints.

Pin a calendar boundary for repeatable comparisons across dataset snapshots:

```sh
python audit.py tickets.csv --target escalated --time-column opened_at --holdout-start 2026-02-01
```

The boundary is inclusive for holdout; all earlier rows are training. It uses
the same ISO-8601 and UTC rules as the time column. The receipt distinguishes
the requested cutoff from the first observed holdout timestamp. Do not combine
this option with `--holdout`. If a class is absent on either side, or an
explicit `--group-by` entity crosses the boundary, the audit rejects the
cutoff rather than silently moving it.

`--near-duplicate-threshold` checks only cross-split pairs after leakage-column exclusion and training-only scaling. Distance is root-mean-square across retained feature differences; exact matches are counted separately. Large inputs choose a sorted training feature with fewer projection ties among sampled training rows and check up to eight closest candidates on that projection per queried holdout row, at most 50,000 pairs or roughly 2 million feature-distance components. If the budget cannot cover every holdout row, the seed selects which rows to check. Ties in the indexed feature and its limited neighborhood can hide neighbors. The receipt shows coverage, flags, and up to ten examples using one-based data-record positions (excluding the header and blank rows). A flag is a review signal, not proof of leakage. `none_in_sample` does not rule out unsampled neighbors. Choose the distance for your domain; there is no universal cutoff. These checks report findings without changing the exit code by default. Add `--fail-on-leakage` to exit 1 after emitting the receipt when either check flags a cross-split match. This independent gate does not turn a partial scan into proof that no unseen matches exist.

## Compare audit receipts in CI

```sh
python compare_receipts.py baseline.json candidate.json --model logistic_regression --max-macro-f1-drop 0.02
```

This compares the selected model on the **same** input bytes, target, ordered
classes, split protocol, exact training/holdout records, and feature set.
It validates that each selected model’s confusion matrix matches holdout class
counts and recomputes macro F1 before reporting the change. This is a consistency
check, not proof of receipt authenticity. It prints the change as JSON and exits 1 if the drop exceeds the
allowance (absolute points on the 0–1 scale, default 0). Exit 2 means the
receipts are invalid or incomparable; no metric delta is reported. Older
receipts without a partition fingerprint must be regenerated using the
current auditor. The fingerprint does not expose row values or entity IDs.

To verify the comparison setup itself before changing a model, create two
receipts from the bundled fixture and compare them with a zero-drop budget.
The command should pass with a macro-F1 delta of zero:

```sh
run_dir=$(mktemp -d)
python audit.py examples/support-escalation.csv --target escalated --output "$run_dir/baseline.json"
python audit.py examples/support-escalation.csv --target escalated --output "$run_dir/repeat.json"
python compare_receipts.py "$run_dir/baseline.json" "$run_dir/repeat.json" --model logistic_regression
```

## Inspect feature drift across the split

```sh
python audit.py tickets.csv --target escalated --time-column opened_at --feature-drift
```

For each retained feature, `--feature-drift` adds the empirical CDF distance
(two-sample KS distance, 0 for identical distributions and up to 1), whether
the reference was constant during training, and the number and fraction of
holdout values outside the training range. IDs, feature values, and row records
are not included in the drift section. The metrics use the original feature
units to compare the distributions before scaling. They are descriptive and
marginal: they do not test statistical significance, detect interactions, or
change any CI gate or model result.

## How the audit works

1. Validate the file and record its SHA-256 digest, requested holdout fraction, and seed.
2. Group identical feature rows instead of letting duplicate examples land in both partitions. Split groups by class with a seeded permutation; actual row counts may differ from the requested fraction.
3. Screen training data for binary columns that reproduce the label, including inverted encodings. Drop flagged columns, then check that the retained features still have no exact matches across partitions. The CLI refuses to report model scores if they do.
4. Fit scaling using training averages and standard deviations only. Compare three models on the same holdout. The receipt includes row and class counts, features retained and excluded, accuracy, per-class precision/recall/F1, macro-F1, and a confusion matrix. Matrix rows are actual labels, columns are predictions, and order follows the report's `classes` array.

## When to use it

[AutoGluon Tabular](https://auto.gluon.ai/stable/tutorials/tabular/tabular-quick-start.html) is appropriate when you want automated model training across many model families. Scikit-learn offers a [majority-style baseline](https://scikit-learn.org/stable/modules/generated/sklearn.dummy.DummyClassifier.html) and [pipelines](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html) for training-time preprocessing. This project is narrower: a single local receipt for comparing simple models and checking two concrete leakage risks without configuring a pipeline or an AutoML run.

A high score is not proof of clean data. The default exact-match checks won't find near duplicates, proxies, overlapping customers with different rows unless you provide their ID column, or information recorded after the prediction cutoff. A genuinely predictive binary feature can also trigger the copy heuristic by chance on small data. Use domain-aware feature exclusions and an entity-aware or temporal validation design where appropriate; use a fresh final evaluation set if you tune based on this report. Identical rows with conflicting labels are rejected because the current holdout operates on class-pure groups.

## Optional terminal walkthrough

Run `python demo.py --no-delay` to watch the NumPy estimators on tiny synthetic datasets. This demo is separate from the CSV audit. The [algorithm notes](docs/algorithm-notes.md) cover the math and the interpretation of each score.

MIT licensed.

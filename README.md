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

Standard output is JSON unless you pass `--output`. Use `-` instead of a filename to read CSV from standard input. Input needs a header, exactly two nonempty target labels, finite numeric feature columns, and at least two distinct feature groups per class. Use `--exclude` for identifiers, free text, and fields unavailable at prediction time. Invalid input exits with code 2 and an error on standard error.

## How the audit works

1. Validate the file and record its SHA-256 digest, requested holdout fraction, and seed.
2. Group identical feature rows instead of letting duplicate examples land in both partitions. Split groups by class with a seeded permutation; actual row counts may differ from the requested fraction.
3. Screen training data for binary columns that reproduce the label, including inverted encodings. Drop flagged columns, then check that the retained features still have no exact matches across partitions. The CLI refuses to report model scores if they do.
4. Fit scaling using training averages and standard deviations only. Compare three models on the same holdout. The receipt includes row and class counts, features retained and excluded, accuracy, per-class precision/recall/F1, macro-F1, and a confusion matrix. Matrix rows are actual labels, columns are predictions, and order follows the report's `classes` array.

## When to use it

[AutoGluon Tabular](https://auto.gluon.ai/stable/tutorials/tabular/tabular-quick-start.html) is appropriate when you want automated model training across many model families. Scikit-learn offers a [majority-style baseline](https://scikit-learn.org/stable/modules/generated/sklearn.dummy.DummyClassifier.html) and [pipelines](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html) for training-time preprocessing. This project is narrower: a single local receipt for comparing simple models and checking two concrete leakage risks without configuring a pipeline or an AutoML run.

A high score is not proof of clean data. The exact-match checks won't find near duplicates, proxies, overlapping customers with different rows, or information recorded after the prediction cutoff. A genuinely predictive binary feature can also trigger the copy heuristic by chance on small data. Use domain-aware feature exclusions and an entity-aware or temporal validation design where appropriate; use a fresh final evaluation set if you tune based on this report. Identical rows with conflicting labels are rejected because the current holdout operates on class-pure groups.

## Migration from ML From Scratch Live

The NumPy estimators and `python demo.py` lesson are still available. Start with the [algorithm notes](docs/algorithm-notes.md) if you want the math, or `audit.py` if you want to check a CSV. If an existing clone still uses the old repository name, update its Git remote:

```sh
git remote set-url origin https://github.com/rriyansh/tabular-model-audit.git
```

MIT licensed.

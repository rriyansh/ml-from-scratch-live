# Tabular Model Audit

Compare a majority baseline, logistic regression, and a shallow decision tree on the same numeric binary-classification holdout. The audit records what was split and what was removed, so a high score can be investigated instead of taken at face value.

## Start with the right revision

The default branch currently contains this landing README. The CSV workflow and its sample data are in the [audit revision](https://github.com/rriyansh/tabular-model-audit/tree/de3484ab108b004e467f5d7d2a5738eb04aa7394); the standalone algorithms, terminal walkthrough, and learning notes are being reviewed separately.

To try the audited workflow without waiting for those branches to be integrated:

~~~sh
git clone https://github.com/rriyansh/tabular-model-audit.git
cd tabular-model-audit
git switch --detach de3484ab108b004e467f5d7d2a5738eb04aa7394
python -m pip install numpy
python audit.py examples/support-escalation.csv --target escalated --output audit.json
~~~

The bundled rows are synthetic. For a different dataset, pass a CSV with exactly two nonempty target labels and finite numeric features. Repeat `--exclude` for IDs, free text, and columns unavailable at prediction time. The receipt records the file digest and split seed, excluded columns, and model scores on the same holdout. In the confusion matrices, rows are actual labels and columns are predictions.

Exact duplicate checks and binary label-copy checks do not detect all leakage. Use entity-based or time-based evaluation if rows from the same customer or period should stay together.

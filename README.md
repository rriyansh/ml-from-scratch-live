# ML from scratch, live

Learn four classic machine learning algorithms in NumPy. Follow training in a plain terminal, then open the source and trace the same operations. No datasets to download and no scikit-learn dependency.

## Run

```sh
python -m pip install -r requirements.txt
python demo.py
python -m unittest discover -v
```

Use `python demo.py --interactive` to pause between models, or `--no-delay` to remove the intentional pause while rendering. The demo redraws the progress line in an interactive terminal and prints plain milestones if output is redirected. For each gradient-descent model it shows the initial parameters and then the new weights every ten epochs.

## What the code computes

| Model | Working rule | What `score` returns |
|---|---|---|
| Linear regression | Minimize mean squared residuals with a least-squares solve or batch gradient descent | R² |
| Logistic regression | Use a sigmoid to turn logits into 0/1 probabilities; update weights against binary cross-entropy | Accuracy |
| K-means | Seed with k-means++, then alternate nearest-center assignment and arithmetic means | Negative within-cluster sum of squares |
| Decision tree | Greedily split numeric features at observed boundaries to reduce weighted Gini impurity | Accuracy |

### Linear regression

Add a column of ones to the feature matrix to learn an intercept, writing the result as A. OLS minimizes `||Aw − y||²`. The normal equation is `AᵀAw = Aᵀy`; the implementation solves the equation with `numpy.linalg.solve` on well-conditioned, full-rank designs. Forming `AᵀA` squares the condition number, so a direct `numpy.linalg.lstsq` solve handles unstable or rank-deficient inputs. The iterative alternative updates `w ← w − η · (2/n) Aᵀ(Aw − y)` each epoch.

### Logistic regression

For logit `z = Aw`, the positive-class probability is `p = 1/(1 + exp(−z))`. For binary y, the negative log likelihood equals `log(1 + exp((1 − 2y)z))`, computed using `logaddexp` to stay stable for large logits. The gradient averaged across rows is `Aᵀ(p − y)/n`. Classification thresholds the result at 0.5.

### K-means

After the first seeded random center, each new center is sampled with probability proportional to its squared distance to the nearest center already chosen. Each Lloyd step assigns points to their nearest center, then replaces each center with its cluster mean. An empty cluster is reseeded from a distant point. Given point i, the silhouette is `(b − a) / max(a, b)`: a is its average distance to its own cluster peers, and b is the minimum average distance to another cluster. Singletons contribute zero.

### Decision tree

Each node chooses the feature and split with the best reduction in `Gini = 1 − Σ p(c)²`, weighted by the left and right sample counts. We stop at pure leaves, the depth limit, or when no split improves impurity. Try `max_depth=0` and watch every prediction become the root majority label.

## Try changing one thing

- Increase the linear model's learning rate and inspect the loss curve for signs of divergence.
- Change the K-means seed and inspect cluster labels and inertia. Label numbers themselves do not carry meaning.
- Compare a shallow tree and a deep tree on samples with flipped labels. Train and evaluate on different rows for a fair comparison.

The included demo reports training metrics on tiny synthetic data, not benchmarks or expected performance on new data. These implementations favor readability over throughput. Scale numeric inputs before gradient descent; the silhouette calculation takes quadratic time in the number of rows.

## Further reading

- [ML From Scratch](https://github.com/eriklindernoren/ML-From-Scratch) illustrates small NumPy-native estimators.
- [3Blue1Brown’s gradient descent lesson](https://www.3blue1brown.com/lessons/gradient-descent) explains how to read a learning curve.

Licensed under MIT.

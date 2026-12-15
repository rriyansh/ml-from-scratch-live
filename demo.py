"""Watch seeded toy models learn; press Enter between examples in interactive mode."""
import argparse
import sys
import time

import numpy as np

from ml import DecisionTreeClassifier, KMeans, LinearRegression, LogisticRegression, silhouette_score


class TerminalProgress:
    def __init__(self, label, total, delay=0.025):
        self.label, self.total, self.delay = label, total, delay
        self.history = []
        self.tty = sys.stdout.isatty()

    def __call__(self, epoch, loss, weights, accuracy=None):
        self.history.append(loss)
        complete = min(20, epoch * 20 // self.total)
        bar = "#" * complete + "." * (20 - complete)
        extra = f" accuracy={accuracy:.3f}" if accuracy is not None else ""
        line = f"{self.label:12} [{bar}] epoch={epoch:03d} loss={loss:.5f}{extra}"
        report = epoch == 1 or epoch % 10 == 0 or epoch == self.total
        if self.tty:
            print("\r\x1b[36m" + line + "\x1b[0m\x1b[K", end="", flush=True)
        if report:
            print(("" if self.tty else line) + f" weights={np.array2string(weights, precision=3, max_line_width=1000).replace(chr(10), ' ')}", flush=True)
        if self.tty and self.delay:
            time.sleep(self.delay)

    def finish(self):
        if self.tty:
            print()
        values = np.asarray(self.history)
        sampled = values[np.linspace(0, len(values) - 1, min(40, len(values)), dtype=int)]
        low, high = values.min(), values.max()
        levels = np.rint((sampled - low) * 7 / (high - low)).astype(int) if high > low else np.zeros(len(sampled), dtype=int)
        print(f"loss curve: {''.join('._:-=+*#'[level] for level in levels)} ({high:.5f} high, {low:.5f} low)")


def pause(enabled):
    if enabled and sys.stdin.isatty():
        input("Press Enter for the next model: ")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interactive", action="store_true", help="pause between models")
    parser.add_argument("--no-delay", action="store_true", help="animate without an artificial delay")
    args = parser.parse_args()
    delay = 0 if args.no_delay else 0.025
    print("ML from scratch | seeded toy datasets")

    X = np.linspace(-1, 1, 70).reshape(-1, 1)
    y = 1.25 + 2.5 * X[:, 0]
    exact = LinearRegression().fit(X, y)
    print(f"OLS R²={exact.score(X, y):.4f}")
    linear = TerminalProgress("linear GD", 60, delay)
    gd = LinearRegression(method="gd", learning_rate=0.15, epochs=60).fit(X, y, callback=linear)
    linear.finish()
    print(f"Linear GD R²={gd.score(X, y):.4f}")
    pause(args.interactive)

    target = (X[:, 0] > 0).astype(int)
    logistic = TerminalProgress("logistic GD", 60, delay)

    def show_classifier(epoch, loss, w):
        predicted = (w[0] + X @ w[1:] >= 0).astype(int)
        logistic(epoch, loss, w, float(np.mean(predicted == target)))

    model = LogisticRegression(learning_rate=0.6, epochs=60).fit(X, target, callback=show_classifier)
    logistic.finish()
    print(f"Logistic accuracy={model.score(X, target):.3f}")
    pause(args.interactive)

    rng = np.random.default_rng(4)
    blobs = np.vstack([rng.normal(offset, 0.23, (16, 2)) for offset in (-1.5, 1.5)])
    print("K-means | Lloyd steps")
    progress = TerminalProgress("k-means", 8, delay)
    clusters = KMeans(max_iter=8).fit(blobs, callback=progress)
    progress.finish()
    print(f"K-means silhouette={silhouette_score(blobs, clusters.labels_):.3f}")
    pause(args.interactive)

    tree = DecisionTreeClassifier(max_depth=2).fit(X, target)
    print(f"CART accuracy={tree.score(X, target):.3f} (depth limit 2, Gini impurity)")


if __name__ == "__main__":
    main()

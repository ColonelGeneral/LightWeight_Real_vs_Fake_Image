"""
Fit a tiny logistic regression on your own real/ and screen/ photos.

Usage:
    python train.py --real real/ --screen screen/ --out weights.json

This is intentionally NOT a deep model: it's 10 handcrafted features
(see features.py) feeding a single logistic regression, trained with
plain-numpy gradient descent (no sklearn / torch / tensorflow needed).
That keeps predict.py's runtime dependency footprint to numpy + Pillow,
and inference at well under a millisecond of compute for the classifier
itself (FFT feature extraction dominates the latency, see README note).

Outputs weights.json: {"mean": [...], "std": [...], "weights": [...], "bias": ...}
predict.py will automatically pick this up if it's present next to it.
"""

import argparse
import glob
import json
import os
import sys

import numpy as np

from features import FEATURE_NAMES, feature_vector


def load_dataset(real_dir, screen_dir):
    def _list(folder):
        seen = set()
        out = []
        for f in os.listdir(folder):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                p = os.path.join(folder, f)
                k = os.path.normcase(p)
                if k not in seen:
                    seen.add(k)
                    out.append(p)
        return sorted(out)
    real_paths = _list(real_dir)
    screen_paths = _list(screen_dir)

    if len(real_paths) == 0 or len(screen_paths) == 0:
        sys.exit(
            f"Found {len(real_paths)} real/ images and {len(screen_paths)} "
            f"screen/ images. Need at least a handful of each."
        )

    X, y, paths = [], [], []
    for p in real_paths:
        X.append(feature_vector(p))
        y.append(0.0)
        paths.append(p)
    for p in screen_paths:
        X.append(feature_vector(p))
        y.append(1.0)
        paths.append(p)

    return np.array(X), np.array(y), paths


def train_logreg(X, y, epochs=3000, lr=0.5, l2=1e-3):
    mean = X.mean(axis=0)
    std = X.std(axis=0) + 1e-8
    Xn = (X - mean) / std

    n, d = Xn.shape
    w = np.zeros(d)
    b = 0.0

    for _ in range(epochs):
        z = Xn @ w + b
        p = 1.0 / (1.0 + np.exp(-z))
        grad_w = Xn.T @ (p - y) / n + l2 * w
        grad_b = (p - y).mean()
        w -= lr * grad_w
        b -= lr * grad_b

    return w, b, mean, std


def evaluate(X, y, w, b, mean, std, paths):
    Xn = (X - mean) / std
    z = Xn @ w + b
    p = 1.0 / (1.0 + np.exp(-z))
    pred = (p >= 0.5).astype(float)
    acc = (pred == y).mean()
    print(f"Train accuracy (on the same data used to fit -- expect this "
          f"to be optimistic): {acc * 100:.1f}%")
    wrong = [(paths[i], y[i], p[i]) for i in range(len(y)) if pred[i] != y[i]]
    if wrong:
        print("Misclassified:")
        for path, true_y, score in wrong:
            print(f"  {path}: true={'screen' if true_y else 'real'} score={score:.2f}")
    return acc


def kfold_accuracy(X, y, k=5, **train_kwargs):
    """Honest-ish estimate: k-fold cross validation instead of train==test."""
    n = len(y)
    idx = np.random.RandomState(0).permutation(n)
    folds = np.array_split(idx, k)
    accs = []
    for i in range(k):
        test_idx = folds[i]
        train_idx = np.concatenate([folds[j] for j in range(k) if j != i])
        w, b, mean, std = train_logreg(X[train_idx], y[train_idx], **train_kwargs)
        Xn = (X[test_idx] - mean) / std
        p = 1.0 / (1.0 + np.exp(-(Xn @ w + b)))
        pred = (p >= 0.5).astype(float)
        accs.append((pred == y[test_idx]).mean())
    return float(np.mean(accs)), float(np.std(accs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default="real")
    ap.add_argument("--screen", default="screen")
    ap.add_argument("--out", default="weights.json")
    args = ap.parse_args()

    print("Extracting features...")
    X, y, paths = load_dataset(args.real, args.screen)
    print(f"Loaded {len(paths)} images ({int((y==0).sum())} real, {int((y==1).sum())} screen)")

    print("\nRunning 5-fold cross-validation for an honest accuracy estimate...")
    cv_mean, cv_std = kfold_accuracy(X, y, k=5)
    print(f"Cross-val accuracy: {cv_mean*100:.1f}% (+/- {cv_std*100:.1f}%)")

    print("\nFitting final model on all data...")
    w, b, mean, std = train_logreg(X, y)
    evaluate(X, y, w, b, mean, std, paths)

    out = {
        "feature_names": FEATURE_NAMES,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "weights": w.tolist(),
        "bias": float(b),
        "cv_accuracy": cv_mean,
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved weights to {args.out}")

if __name__ == "__main__":
    main()
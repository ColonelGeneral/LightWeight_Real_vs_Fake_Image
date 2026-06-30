"""
Evaluate accuracy of a trained model on a labeled test set.

Usage:
    python evaluate.py --real test_real/ --screen test_screen/

"""

import argparse
import glob
import os

import numpy as np

from predict import predict, _MODEL


def list_images(folder):
    seen = set()
    paths = []
    for f in os.listdir(folder):
        if f.lower().endswith((".jpg", ".jpeg", ".png")):
            abs_path = os.path.join(folder, f)
            key = os.path.normcase(abs_path)
            if key not in seen:
                seen.add(key)
                paths.append(abs_path)
    return sorted(paths)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", required=True, help="folder of real photos (label 0)")
    ap.add_argument("--screen", required=True, help="folder of screen/recapture photos (label 1)")
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    if not _MODEL["trained"]:
        print("[warning] weights.json not found next to predict.py -- "
              "you're evaluating the untrained fallback heuristic, not a "
              "real model. Run train.py first.\n")

    real_paths = list_images(args.real)
    screen_paths = list_images(args.screen)

    if not real_paths or not screen_paths:
        raise SystemExit(f"Found {len(real_paths)} real images and "
                          f"{len(screen_paths)} screen images -- check paths.")

    rows = []
    for p in real_paths:
        rows.append((p, 0, predict(p)))
    for p in screen_paths:
        rows.append((p, 1, predict(p)))

    y_true = np.array([r[1] for r in rows])
    y_score = np.array([r[2] for r in rows])
    y_pred = (y_score >= args.threshold).astype(int)

    acc = (y_pred == y_true).mean()

    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())  # real flagged as screen
    fn = int(((y_pred == 0) & (y_true == 1)).sum())  # screen missed as real

    print(f"Images: {len(rows)} ({len(real_paths)} real, {len(screen_paths)} screen)")
    print(f"Threshold: {args.threshold}")
    print(f"\nAccuracy: {acc*100:.1f}%\n")
    print("Confusion matrix:")
    print(f"                 predicted real   predicted screen")
    print(f"  actual real        {tn:4d}              {fp:4d}")
    print(f"  actual screen      {fn:4d}              {tp:4d}")

    print(f"\nFalse positive rate (real flagged as screen): {fp/(fp+tn+1e-8)*100:.1f}%")
    print(f"False negative rate (screen missed as real):   {fn/(fn+tp+1e-8)*100:.1f}%")

    wrong = [(p, t, s) for p, t, s in rows if (s >= args.threshold) != bool(t)]
    if wrong:
        print(f"\nMisclassified ({len(wrong)}):")
        for p, t, s in wrong:
            print(f"  {p}: true={'screen' if t else 'real'} score={s:.3f}")


if __name__ == "__main__":
    main()
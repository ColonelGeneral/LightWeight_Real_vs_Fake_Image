"""
Usage:
    python predict.py some_image.jpg
Prints ONE number from 0 to 1:
    0 = real photo,  1 = photo of a screen (recapture / fraud)

How it works
------------
Extracts ~10 cheap handcrafted features (FFT/moire energy, blur, color
cast, glare -- see features.py) and feeds them through a tiny logistic
regression. If weights.json (produced by train.py on your own real/ and
screen/ photos) is present next to this file, it's used. Otherwise this
falls back to a hand-set heuristic so the script never crashes -- but you
should run `python train.py` on your collected photos before relying on
the accuracy number.

Dependencies: numpy, Pillow only -- no model file, no GPU, no cloud call.
"""

import json
import os
import sys
import time

import numpy as np

from features import FEATURE_NAMES, feature_vector

_HERE = os.path.dirname(os.path.abspath(__file__))
_WEIGHTS_PATH = os.path.join(_HERE, "weights.json")

# Fallback heuristic, used only if weights.json doesn't exist yet.
# Hand-picked signs/rough magnitudes based on the feature intuition in
# features.py (positive weight -> pushes toward "screen").
_FALLBACK_WEIGHTS = {
    "blue_bias":          1.5,
    "hist_roughness":    -0.8,
    "local_contrast_var": -0.3,
    "gray_world_dev":     0.8,
    "laplacian_var":     -0.5,
    "saturation_std":    -0.5,
    "glare_frac":         1.0,
    "saturation_mean":    0.5,
}


def _sigmoid(x):
    x = np.clip(x, -50, 50)
    return 1.0 / (1.0 + np.exp(-x))


def _load_model():
    if os.path.exists(_WEIGHTS_PATH):
        with open(_WEIGHTS_PATH) as f:
            data = json.load(f)
        return {
            "mean": np.array(data["mean"]),
            "std": np.array(data["std"]),
            "weights": np.array(data["weights"]),
            "bias": data["bias"],
            "trained": True,
        }
   
    w = np.array([_FALLBACK_WEIGHTS[name] for name in FEATURE_NAMES])
    return {
        "mean": np.zeros(len(FEATURE_NAMES)),
        "std": np.ones(len(FEATURE_NAMES)),
        "weights": w,
        "bias": -1.0,
        "trained": False,
    }


_MODEL = _load_model()


def predict(image_path: str) -> float:
    x = feature_vector(image_path)
    xn = (x - _MODEL["mean"]) / _MODEL["std"]
    z = float(xn @ _MODEL["weights"] + _MODEL["bias"])
    return float(_sigmoid(z))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: python predict.py some_image.jpg")

    if not _MODEL["trained"]:
        sys.stderr.write(
            "[warning] weights.json not found -- using an untrained "
            "heuristic fallback. Run `python train.py` on your real/ and "
            "screen/ photos first for a real accuracy number.\n"
        )

    t0 = time.perf_counter()
    score = predict(sys.argv[1])
    elapsed_ms = (time.perf_counter() - t0) * 1000

    print(round(score, 4))
    sys.stderr.write(f"[latency] {elapsed_ms:.1f} ms\n")
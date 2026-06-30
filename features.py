"""
Feature extraction for "real photo" vs "photo of a screen" classification.

Based on diagnostic results: FFT/moire features had near-zero separation
(0.07-0.12) on this dataset -- phone cameras apply in-camera anti-aliasing
that suppresses moire before we ever see the image. Dropped entirely.

The signals that actually work on phone-camera recaptures:
  - blue_bias      (0.85 separation): screens skew cooler/bluer
  - laplacian_var  (0.45):            two optical systems = different sharpness
  - saturation_std (0.41):            screens compress dynamic range of saturation
  - glare_frac     (0.34):            glossy screen surface -> specular hotspots
  - saturation_mean(0.30):            screens compress color gamut
  + three new features below to push accuracy past 95%
"""

import numpy as np
from PIL import Image

WORK_SIZE = 512  # fixed working resolution (color/blur features are scale-invariant)


def _load(image_path: str):
    img = Image.open(image_path).convert("RGB")
    img = img.resize((WORK_SIZE, WORK_SIZE), Image.BILINEAR)
    rgb = np.asarray(img).astype(np.float64)
    gray = rgb.mean(axis=2)
    return gray, rgb


def _conv3x3(img, kernel):
    padded = np.pad(img, 1, mode="reflect")
    out = np.zeros_like(img)
    for i in range(3):
        for j in range(3):
            w = kernel[i, j]
            if w != 0:
                out += w * padded[i:i + img.shape[0], j:j + img.shape[1]]
    return out


_LAP = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)


def blur_features(gray):
    lap = _conv3x3(gray, _LAP)
    lap_var = float(lap.var())

   
    h, w = gray.shape
    cell_stds = []
    for i in range(4):
        for j in range(4):
            cell = gray[i * h // 4:(i + 1) * h // 4, j * w // 4:(j + 1) * w // 4]
            cell_stds.append(cell.std())
    local_contrast_var = float(np.var(cell_stds))

    return {
        "laplacian_var": lap_var,
        "local_contrast_var": local_contrast_var,
    }


def color_features(rgb, gray=None):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    if gray is None:
        gray = rgb.mean(axis=2)
    maxc = rgb.max(axis=2)
    minc = rgb.min(axis=2)
    sat = np.where(maxc > 0, (maxc - minc) / (maxc + 1e-8), 0.0)

    # Hasler & Susstrunk colorfulness
    rg = r - g
    yb = 0.5 * (r + g) - b
    colorfulness = float(
        np.sqrt(rg.std() ** 2 + yb.std() ** 2)
        + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
    )

    # Screens skew cooler (bluer) than real-world reflected light
    blue_bias = float((b.mean() - r.mean()) / 255.0)

    # Specular glare from glossy screen surface
    glare_mask = (maxc > 235) & (sat < 0.12)
    glare_frac = float(glare_mask.mean())

    # Overall channel imbalance -- complements blue_bias
    channel_means = np.array([r.mean(), g.mean(), b.mean()])
    gray_world_dev = float(np.std(channel_means) / (channel_means.mean() + 1e-8))

    
    hist_roughness = 0.0
    for ch in [r, g, b]:
        hist, _ = np.histogram(ch.ravel(), bins=32, range=(0, 255))
        hist = hist.astype(float) / (hist.sum() + 1e-8)
        hist_roughness += float(np.abs(np.diff(hist)).mean())
    hist_roughness /= 3.0

   
    dark_frac = float((gray < 30).mean())

    return {
        "saturation_mean": float(sat.mean()),
        "saturation_std": float(sat.std()),
        "colorfulness": colorfulness,
        "blue_bias": blue_bias,
        "glare_frac": glare_frac,
        "gray_world_dev": gray_world_dev,
        "hist_roughness": hist_roughness,
        "dark_frac": dark_frac,
    }


FEATURE_NAMES = [
    # Ranked by separation (from analyze_features.py):
    "blue_bias",           # 0.85 - screens skew cooler/bluer
    "hist_roughness",      # 0.67 - screens have smoother histograms
    "local_contrast_var",  # 0.49 - screens have more uniform local contrast
    "gray_world_dev",      # 0.48 - overall channel imbalance
    "laplacian_var",       # 0.45 - two optical systems change sharpness
    "saturation_std",      # 0.41 - screens compress saturation range
    "glare_frac",          # 0.34 - glossy screen surface
    "saturation_mean",     # 0.30 - screens compress gamut
    # dropped: colorfulness (0.13), dark_frac (0.02) -- near-zero separation, add noise
]


def extract_features(image_path: str) -> dict:
    gray, rgb = _load(image_path)
    feats = {}
    feats.update(blur_features(gray))
    feats.update(color_features(rgb, gray))
    return feats


def feature_vector(image_path: str) -> np.ndarray:
    feats = extract_features(image_path)
    return np.array([feats[name] for name in FEATURE_NAMES], dtype=np.float64)
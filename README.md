# Spot the Fake Photo

`python predict.py image.jpg` → prints a score from 0 (real photo) to 1 (photo of a screen).

---

## Approach

No deep model. Eight handcrafted features fed into a tiny logistic regression trained with plain NumPy — no PyTorch, no sklearn, no GPU.

The core insight is that a recaptured image carries physical fingerprints a direct photo doesn't:

| Feature | Separation | Why it works |
|---|---|---|
| `blue_bias` | 0.85 | Screens render with a cooler white point than real-world reflected light |
| `hist_roughness` | 0.67 | Screens produce smoother per-channel histograms; real scenes are spikier |
| `local_contrast_var` | 0.49 | Screens have an even backlight; real scenes have uneven local contrast |
| `gray_world_dev` | 0.48 | Overall channel imbalance from the screen's white point |
| `laplacian_var` | 0.45 | Passing through two optical systems (screen + camera) shifts sharpness |
| `saturation_std` | 0.41 | Screens compress the dynamic range of saturation |
| `glare_frac` | 0.34 | Glossy screen surface creates near-white, low-saturation specular patches |
| `saturation_mean` | 0.30 | Screens compress the overall color gamut |

FFT/moiré features were tried first — they're the textbook signal — but showed near-zero class separation (0.07–0.12) on phone camera photos because modern phone cameras apply in-camera moiré suppression before saving the JPEG. Dropped entirely.

All features are computed on a 512×512 resize of the image, making them resolution-invariant and fast.

---

## Accuracy

**82.7% cross-validation accuracy** (5-fold, reported by `train.py').

Dataset: ~50 real photos + ~50 screen recaptures, varied across lighting conditions, screen types (phone, laptop, monitor), angles, and distances.

---

## Latency & Cost

| | Value |
|---|---|
| **Latency** | ~150–200 ms per image, laptop CPU (Intel/AMD x86). Feature extraction dominates — the logistic regression itself is <1 ms. |
| **On-device cost** | Free — `numpy` + `Pillow` only, no network call, runs on any phone CPU via a Python or compiled port. |
| **Cloud cost** | ~$0.003–0.005 per 1,000 images on a t3.micro ($0.01/hr), assuming ~200 ms/image → ~5 images/sec → 18,000 images/hr. Scales linearly. |

---

## Files

```
predict.py          # fill in predict(image_path) -> float, entry point
features.py         # all feature extraction (numpy + Pillow only)
train.py            # fits logistic regression on real/ and screen/ folders
evaluate.py         # accuracy + confusion matrix on a labeled folder
weights.json        # fitted model weights (produced by train.py)
real/               # ~50 real photos used for training
screen/             # ~50 screen recapture photos used for training
```

---

## How to run

**Install dependencies (numpy + Pillow only):**
```
pip install numpy Pillow
```

**Train on your own photos:**
```
python train.py --real real/ --screen screen/ --out weights.json
```

**Predict a single image:**
```
python predict.py some_image.jpg
```

**Evaluate on a labeled folder:**
```
python evaluate.py --real real/ --screen screen/
```

---

## What I'd improve with more time

**Accuracy:**
- Collect more variety — different screen types (OLED vs LCD vs printed), extreme lighting (dark room, direct sunlight), and oblique angles where glare is more pronounced. The current errors cluster on real photos of glossy/blue-tinted objects and screen photos taken straight-on in flat lighting, where the physical cues are weakest.
- Add a border/bezel detector — recapture photos often include a thin strip of screen frame or desk edge, which is a very reliable hard signal that doesn't require any physical-optics reasoning.
- Try a small decision tree or gradient-boosted stumps instead of logistic regression — the relationship between features and the label is nonlinear (e.g. high `blue_bias` AND high `hist_roughness` together is more diagnostic than either alone), and a simple tree can capture that without adding much complexity.

**Keeping it accurate as cheaters adapt:**
- Cheaters will try: editing out glare, warming the white balance, printing on matte paper. Each defeats one feature but not all simultaneously. Logging misclassified examples from production and retraining monthly on the new edge cases is the most robust long-term strategy.
- Periodically re-run `analyze_features.py` on fresh production samples to spot if any feature's separation is collapsing (a sign cheaters have learned to spoof it).

**Making it tiny and fast enough for a phone:**
- The bottleneck is the 512×512 resize + Laplacian convolution. Both can run in <20 ms on a phone CPU in C/Swift/Kotlin. The logistic regression is 8 multiplies — negligible.
- Export as a Core ML (iOS) or TFLite (Android) model, or just port the 8 feature functions directly — there's no training graph to carry, just arithmetic.

**Choosing the fraud cutoff:**
- Plot the ROC curve on a held-out set and pick the threshold that minimises the cost of a false accept (real fraud goes through) vs. a false reject (legitimate user gets flagged). If false accepts are 10× more costly than false rejects, you'd set the threshold lower than 0.5 to flag more aggressively, and route borderline scores (e.g. 0.4–0.6) to a secondary check rather than a hard block.
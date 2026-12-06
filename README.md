# GSR — Geometric Shape Recognition System

A web application that detects and classifies **geometric shapes in images**
using only classical Digital Image Processing and OpenCV. No pretrained deep
learning models, no external AI services — every decision is transparent,
configurable and reproducible.

Built for a university Digital Image Processing lab assignment.

---

## Features

- **Upload an image, capture one from your webcam, or pick a built-in demo sample.**
- **Adjustable pipeline** — threshold method (Otsu / Adaptive / Manual), blur
  kernel, morphology, Canny, min area, polygon approximation epsilon, and every
  classification tolerance, all in the browser.
- **Every DIP stage is visualised** — original, grayscale, blurred, threshold,
  morphology, edges, contours, and the final annotated result.
- **Side-by-side / slider comparison** of intermediate stages.
- **Exports** — annotated PNG, binary mask PNG, original PNG, CSV and JSON with
  the full per-detection reasoning.
- **Built-in evaluation workflow** — a small dataset with verified ground truth,
  per-class precision / recall / F1, confusion matrix, detection-level metrics,
  timing, and a preprocessing-method comparison, rendered as plots.
- **96 passing tests** covering preprocessing, contours, watershed, the
  classifier and the API.

## Supported shape categories

Circle, Ellipse, Triangle, Square, Rectangle, Pentagon, Hexagon, Heptagon,
Octagon, Star, Rhombus (diamond), Trapezoid, Parallelogram, Irregular Polygon,
Unknown.

## Setup

Requires Python 3.10+ (developed on 3.14). Uses only `flask`, `numpy`,
`opencv-python`, `matplotlib`, `pillow`.

```powershell
# 1. Create a virtual environment (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate the demo samples and the evaluation dataset (do this once)
python scripts/generate_samples.py

# 4. Run
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

> **Webcam note:** the browser requests camera permission (`getUserMedia`).
> Use `localhost` and allow the prompt; in some browsers the camera only works
> over a secure context. If you block the prompt, upload a file instead.

## Quick start

1. Go to the **Workspace** page.
2. Click **Load demo image** and pick `multiple_shapes`, or drag in your own photo.
3. Click **Process image**. The annotated image appears on the left with the
   detection list on the right.
4. Click any stage tab or the comparison slider to inspect the pipeline.
5. Download results with the export buttons.
6. Visit **Evaluation** for the full metrics report.

## How it works

The pipeline, step by step:

1. **Load & validate** — decode and check the file (rejects broken or wrong-type images).
2. **Resize** — longest side capped at 1600 px, aspect ratio preserved.
3. **Grayscale** — convert BGR → single luminance channel.
4. **Gaussian blur** — remove sensor noise and fine texture.
5. **Threshold** — Otsu (automatic), adaptive (uneven lighting), or manual.
   Polarity is auto-corrected from the image border (dark-on-light and light-on-dark
   both work), which keeps dense sheets from collapsing into one background blob.
6. **Morphology** — opening removes specks, closing repairs gaps.
7. **Canny** — optional edge-based mask with adjustable hysteresis thresholds.
8. **Contours** — hierarchy-aware (`RETR_CCOMP`) extraction that keeps only
   top-level component outlines, so a border frame is rejected (page/frame
   remnant) while the shapes nested inside it are still recovered; optional
   watershed split for lightly touching shapes. Small, colourless blobs
   (caption text, specks) are dropped by a conservative `suppress_labels`
   filter. Stage counts are logged and returned as `summary.contours`.
9. **approxPolyDP** — simplify each contour into vertices for every candidate n-gon.
10. **Descriptors** — area, perimeter, circularity, aspect ratio, extent,
    solidity, convexity, vertices, convexity defects, ellipse axis ratio.
11. **Classify** — a rule-based classifier picks the best label.
12. **De-duplicate** — nested / overlapping contours are merged or dropped.
13. **Annotate** — colors, boxes, ids and collision-avoiding labels.

### Colour segmentation (optional)

Colourful charts can optionally be processed with the **Segmentation** selector
in the workspace sidebar (or `segmentation = "color"` in the API) in place of the
default grayscale mask. It detects saturated, coloured pixels from the HSV colour
space (`color_sat_min` / `color_val_min`, also tunable in the sidebar) and
therefore ignores neutral page frames and caption text. It is *not* a
replacement for grayscale — white, black or grey shapes carry no colour and are
missed — so grayscale stays the default. Load the **Colorful Shapes** demo sample
to see the difference: grayscale misses the light yellow pentagon, colour
segmentation recovers all six shapes.

### Classification rules (transparent, explainable)

- **Star** — deep, *regular* convexity defects + low solidity.
- **Circle vs Ellipse** — circle and ellipse models compete; the ellipse axis
  ratio decides between them.
- **Triangle / Pentagon / Hexagon / Heptagon / Octagon** — best-fitting n-gon
  wins, preferring the simplest polygon that fits.
- **Square vs Rectangle** — side equality + right angles on the rotation-invariant
  minimum-area rectangle.
- **Rhombus / Parallelogram / Trapezoid** — which pairs of opposite sides are
  parallel and equal.
- **Irregular / Unknown** — when nothing fits confidently, instead of guessing.

All tolerances are tunable in the workspace sidebar.

## Evaluation

```powershell
python scripts/run_evaluation.py
```

Generates the dataset metrics and plots into `data/evaluation/results/`:

- **classification accuracy**, detection precision / recall
- per-class **precision, recall, F1**
- **confusion matrix**
- **preprocessing-method comparison** (Otsu vs Adaptive vs Manual vs Otsu+Edge)

With the shipped dataset the pipeline reaches **100% classification accuracy**
and **100% detection recall**.

## Tests

```powershell
python -m pytest tests -q
```

Covers preprocessing, contour extraction + watershed, the classifier, the full
pipeline, and the HTTP API.

## Project layout

```
app.py                       # Flask application and API routes
config.py                    # parameters, tolerances, paths
gsr/
  preprocessing.py           # load / resize / threshold / morphology / edges
  contour_detection.py       # hierarchy-aware contours, deduplication, watershed
  metrics.py                 # shape descriptors
  shape_classifier.py        # rule-based classifier
  pipeline.py                # run_pipeline orchestration + serialization
  annotation.py              # colored annotation overlay
  sample_generator.py        # demo samples + evaluation dataset
  evaluation.py              # metrics, confusion matrix, plots
  utils.py                   # helpers
templates/  static/          # Bootstrap 5 frontend
scripts/                     # sample + evaluation entry points
tests/                       # pytest suite
data/evaluation/             # generated dataset + results (gitignored)
```

## README / methodology

See [docs/METHODOLOGY.md](docs/METHODOLOGY.md) for the full technical report
(lengthier write-up suitable for the lab submission).
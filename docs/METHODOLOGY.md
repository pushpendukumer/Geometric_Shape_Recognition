# Methodology

> Geometric Shape Recognition System (GSR) — technical report for the
> Digital Image Processing lab assignment.

## 1. Goal

Detect **geometric shapes** in digital images and label each one with a shape
category, using only *classical* image processing: filtering, thresholding,
morphology, contour analysis, geometric descriptors and a rule-based
classifier. The work deliberately avoids deep learning and pre-trained models
so that (a) it can be explained fully, and (b) every result is reproducible.

The system is a small web application (Flask + OpenCV + NumPy + Bootstrap 5)
with three working modes: **file upload**, **webcam capture**, and **built-in
demo samples**, plus an **evaluation workflow** that quantifies accuracy against
verified ground truth.

## 2. Supported categories

Circle, Ellipse, Triangle, Square, Rectangle, Pentagon, Hexagon, Heptagon,
Octagon, Star, Rhombus/Diamond, Trapezoid, Parallelogram, Irregular Polygon,
Unknown.

Notes on the choice of categories:

- A **rotated square is still a square** — orientation is not a shape feature,
  so classification is rotation-invariant (achieved with the minimum-area
  rectangle and side/angle computations, not axis-aligned bounding boxes).
- **Rhombus/Diamond** is distinguished from Square by its angles (a diamond is
  a "tilted" square only when its angles are 90°).
- **Trapezoid** is a quadrilateral with exactly one pair of parallel sides.
- **Unknown** is used only when no category is a confident fit, so the system
  never fabricates a label.

## 3. Pipeline

Each input goes through the same deterministic chain.

### 3.1 Load and validate

The uploaded bytes are decoded via `cv2.imdecode`. Invalid/non-image content is
rejected before any processing. A whitelist of extensions is enforced on the
server (`config.py -> ALLOWED_EXTENSIONS`).

### 3.2 Resize

To keep processing bounded, the longest side is capped at 1600 px while the
aspect ratio is preserved (`gsr/preprocessing.py -> resize_image`). Contours
and descriptors are computed on the resized image; the annotated overlay is
scaled back to the original size before export.

### 3.3 Grayscale

`cv2.cvtColor(BGR -> GRAY)` extracts the luminance channel used by every
subsequent stage.

### 3.4 Gaussian blur

A small Gaussian kernel (default 3×3, configurable 0–11) suppresses sensor
noise and fine texture so thresholding does not fragment shapes.

### 3.5 Threshold (binarization)

Three selectable strategies:

- **Otsu** — automatic global threshold that minimizes the intra-class
  variance. Best default for even lighting.
- **Adaptive** — per-window threshold (Gaussian mean) for uneven illumination.
- **Manual** — user-supplied fixed threshold.

Because users bring **dark shapes on a light background** (or vice versa), a
polarity correction step (`fix_polarity`) decides which side is the page. The
early heuristic used the global foreground fraction (`> 0.5`), which fails on a
**dense** sheet whose content sits right around half the frame: the bright page
stayed foreground, so every shape became a *hole* and the whole image collapsed
into a single image-sized blob. The current rule combines two cues:

- **Border fraction** — if most of the image border is white, that white is the
  page and the image is inverted. The border is a much more stable cue than the
  global area.
- **Global area** — as a fallback, a foreground fraction `> 0.5` still triggers
  inversion.

Both were needed: border alone fails for a full-bleed collage, area alone fails
for a half-covered page. Either firing yields white shapes on a black
background. A second safety net, `is_image_frame` in the contour stage, drops a
contour only when it **simultaneously** hugs the border (≥60% of points on an
edge), spans ≥90% of both image dimensions, and covers ≥50% of the image area —
so a legitimately large interior shape is never removed.

### 3.6 Morphology

Opening (erosion then dilation) removes specks and hairlines; closing
(dilation then erosion) repairs small gaps in shapes. Kernel sizes are exposed
in the UI.

### 3.7 Canny (optional edge mask)

An alternative mask source: `cv2.Canny` with configurable low/high hysteresis.
A large connected component from the edges can be filled to obtain a mask. This
helps when intensity-based thresholding fails (heavy gradient shading).

### 3.8 Contour extraction

`cv2.findContours` runs with `RETR_CCOMP` and only **top-level** contours (each
foreground component's outer boundary) are kept; hole boundaries are skipped so
a ring or a hollow letter is never counted twice. This also fixes the
**border-frame case**: when a dark frame surrounds the content, thresholding
inverts and the frame becomes a foreground ring whose interior is one big hole —
the shapes inside that hole are separate foreground components, so they remain
top-level and are found, whereas `RETR_EXTERNAL` returned only the ring (which
`is_image_frame`, section 3.5, then dropped) and detected nothing.

A `min_area` filter discards specks; `max_shapes` is a safety cap. Contours that
hug the border and cover almost the whole image are dropped as page/background
remnants (`is_image_frame`). Finally `suppress_labels` drops *tiny* (area <
`label_area_frac` of the image) **and** *colourless* (mean HSV saturation <
`label_sat_max`) blobs — a conservative filter for caption text and specks that
never touches large or coloured shapes.

Every filtering stage logs its counts to the `gsr.contours` logger
(`top-level -> >=min_area -> frame_removed -> kept`) and the final counts are
returned in `summary["contours"]` (`found`, `above_min_area`, `frame_removed`,
`labels_removed`, `after_dedup`), so the UI and the API can show exactly where
detections were lost. `summary["foreground_fraction"]` reports how much of the
mask was foreground after polarity correction.

**Debug mode.** Setting the `save_debug_frames` parameter to `true` makes the
pipeline write every stage (original, grayscale, blurred, threshold, morphology,
canny, contours, annotated) plus a `<timestamp>_counts.txt` into
`data/debug/`, which is invaluable for diagnosing a miscount offline.

**Colour segmentation.** Selecting the **Segmentation → Colour** option in the
workspace (equivalent to `segmentation = "color"`) swaps the grayscale mask for
an HSV saturation mask (`build_color_mask`), isolating saturated, coloured
pixels (`color_sat_min` / `color_val_min`, both tunable in the sidebar). It
ignores neutral frames, pages and text, but misses achromatic shapes, which is
why grayscale remains the default and colour is an opt-in for colourful charts.

An optional **watershed split** (`separate_touching`) handles *lightly touching*
shapes:

1. distance transform of the mask;
2. **local maxima** of the distance map are detected as seeds (this is more
   robust than a single global threshold, which fails for overlapping circles —
   see section 6);
3. background is marked by dilation;
4. `cv2.watershed` grows each seed to its catchment basin.

Heavily overlapping objects that form a single mass remain unsplit — an honest,
documented limitation of marker-free classical segmentation.

### 3.9 Polygon approximation

Each contour is simplified with `cv2.approxPolyDP` over a range of epsilon
values to produce *candidate n-gons* (3 through 12 sides). Each candidate is
stored with a normalized fit error so the best polygon (and the simplest that
is "close enough") can be selected later.

### 3.10 Descriptors

Per contour (`gsr/metrics.py -> compute_descriptors`):

- **area** `cv2.contourArea`, **perimeter** `cv2.arcLength`
- **circularity** = 4π·area / perimeter² (1.0 ⇒ perfect circle)
- **aspect ratio** from the minimum-area rectangle (rotation invariant;
  long side / short side)
- **extent** = area / bbox area
- **solidity** = area / convex-hull area (1.0 ⇒ convex)
- **convexity** = hull perimeter / contour perimeter
- **hull vertices** = vertex count of the simplified convex hull
- **convexity defects** — count and *normalized depths* of concave valleys
  (`cv2.convexityDefects`; OpenCV ≤4 returned shape `(N,1,4)`, OpenCV 5 returns
  `(N,4)` — the code reshapes to a canonical form)
- **ellipse axis ratio** — `cv2.fitEllipse`, major/minor
- **vertices** — from the default approximation

### 3.11 Classification (rule-based)

Order of checks in `gsr/shape_classifier.py -> classify`:

1. **Star** — requires `defect_count >= star_min_defects`, `solidity <=
   star_solidity_max`, and the defects to match the number of hull vertices
   (one notch between every pair of tips) with **low depth variance**
   (`star_depth_cv_max`). The last two checks reject irregular blobs that
   merely look star-like.
2. **Circle / Ellipse** (only if circularity and the round-model fit gates
   pass) — a least-squares circle model (`cv2.fitCircle`) and an ellipse model
   compete; the ellipse axis ratio (`ellipse_axis_ratio` tolerance) decides
   between the two labels.
3. **Polygon family** — the simplest n-gon whose fit error is within
   `global_min * 1.25 + 0.012` of the global minimum is chosen. The absolute
   +0.012 term matters: a *perfect* square can be approximated by an 8-gon whose
   extra vertices lie on the edges (zero-fit-error), so the "simplest close
   polygon wins" rule is what keeps a square a square.
4. **Quadrilateral refinement** (`_classify_quad`) — using
   - *opposite-side parallelism* (direction vectors within `parallel_angle_tol`)
   - *right angles* (interior angles within a tightened 60% of
     `right_angle_tol`, so skewed parallelograms do not become rectangles)
   - *side equality* (relative difference within `side_equal_tol`, tightened to
     35% of it for the Rhombus branch)

   Decision tree:

   | both pairs parallel | right angles | all sides equal | label |
   |---|---|---|---|
   | yes | yes | yes (aspect≈1) | **Square** |
   | yes | yes | no | **Rectangle** |
   | yes | no | yes | **Rhombus** |
   | yes | no | no | **Parallelogram** |
   | exactly one pair | — | — | **Trapezoid** |
   | none | — | — | **Irregular Polygon** |

5. **Irregular rejection** for n-gons (n ≥ 5): vertices must be regularly
   spaced around the centroid (`std(radius)/mean(radius) <= 0.16`) and side
   lengths must be regular (`regularity >= 0.6`). Random blobs that approxPolyDP
   happens to fit as a hexagon or heptagon are thus reported as *Irregular
   Polygon* instead of being fabricated into a regular polygon.
6. **min-confidence backstop** — if the winning label's confidence is below
   `min_confidence`, the result becomes **Unknown** (except Irregular Polygon,
   which is kept — "no confident label" is its honest answer).

A human-readable `reason` string is attached to every detection, which is what
makes the results explainable in the UI and in the CSV/JSON exports.

### 3.12 De-duplication

Nested contours (a hole-in-a-shape count, star-shaped concavities, edge noise)
are merged: contours that are largely inside an already-kept contour are
dropped (`deduplicate_contours`).

### 3.13 Annotation

Each detection is drawn with a color keyed to its label, an id badge, a
minimum-area-rectangle box, and a label placed with a small collision-avoiding
lattice search so overlapping shapes do not produce unreadable labels.

## 4. Frontend / UX

Bootstrap 5 "glass" theme. The workspace page reads the user's parameter
choices, POSTs them to `/api/process`, and renders:

- the annotated image,
- a detection table (label, confidence %, id, area, perimeter, aspect ratio,
  circularity, solidity, vertices, reason),
- tabbed DIP-stage viewers (grayscale / threshold / morphology / edges /
  contours) as data-URL PNGs,
- a before/after comparison slider,
- download links for annotated / mask / original / CSV / JSON.

Webcam capture uses `navigator.mediaDevices.getUserMedia`, draws a frame onto a
canvas, and sends a data-URL to the same API. The upload path also accepts
drag-and-drop files.

## 5. Evaluation

The evaluation workflow (`gsr/evaluation.py`, `scripts/run_evaluation.py`)
generates a small dataset of synthetic-but-realistic images whose ground truth
is generated *by construction* (`gsr/sample_generator.py`) and saved to
`data/evaluation/ground_truth.json`.

Two images per category (one clean, one with Gaussian noise) with randomized
position, size and rotation → 28 images. Metrics:

- ground-truth detection and prediction are matched **by nearest centroid**
  within a distance threshold;
- per-class **precision, recall, F1** and support, from the confusion matrix;
- detection-level **precision / recall**;
- **classification accuracy**;
- mean processing time per image;
- a **preprocessing-method comparison** (Otsu, Adaptive, Manual 127,
  Otsu+Edge) re-running the whole evaluation for each method.

With the shipped dataset the classifier reaches **100% accuracy / 100%
detection recall** (Otsu, Adaptive and Manual each; Otsu+Edge slightly lower on
the noise variants). Plots (confusion matrix, per-class metrics, method
comparison) are saved to `data/evaluation/results/` and shown on the
Evaluation page.

## 6. Notable implementation findings

These are the non-obvious issues chased during development:

1. **OpenCV 5 API change.** `cv2.convexityDefects` returns `(N,4)` instead of
   `(N,1,4)`. The code `defects.reshape(-1, 4)` makes it version-proof.

2. **Zero-fit-error polygons.** A perfect square is also a perfect 8-gon
   (vertices along the edges). The "prefer simplest close polygon" rule with a
   small absolute margin solves this without weakening legitimate 6/7/8-gon
   detection.

3. **Distance-transform watershed needs local maxima, not a threshold.** A
   global threshold on the distance map fails to separate overlapping circles:
   the union's interior distance stays high right across the "waist", so the
   sure-foreground stayed one connected component. Using local maxima as seeds
   (each bulge of the distance surface = one shape center) splits touching
   circles correctly and leaves a true single blob unsplit.

4. **Rotated-square / diamond ambiguity.** A 45°-rotated square *is* a square.
   To keep the Rhombus category meaningful, the demo dataset draws true
   rhombi (unequal angles) — the classifier then needs both sides-parallel
   checks and strict side-equality to separate Rhombus from Square from
   Parallelogram.

5. **Werkzeug test-client uploads.** In recent Werkzeug, file tuples in test
   uploads must wrap bytes in `io.BytesIO`; plain `(bytes, filename)` is
   treated as a form field. Tests use `(io.BytesIO(content), "name.png")`.

6. **Star vs blob.** Concavity alone (defect count) cannot separate a star from
   a noisy blob. Adding "defect count ≈ hull vertices" and "defect depths have
   low variance" eliminated the false stars.

## 7. Limitations

- Natural photos rarely contain clean geometric contours; the detector is
  designed for document/capture-like images with flat regions.
- Very low contrast or heavy noise degrades thresholding (adaptive threshold
  and the Canny mask path mitigate, not fix, this).
- Heavily overlapping shapes may remain a single blob (classical segmentation
  limitation, no training data).
- A 4-point star and a cross are both concave and can confuse a rule-based
  classifier.
- The evaluation dataset is synthetic; a real-camera label set would be a
  natural next step.

## 8. Reproducibility & file map

- `config.py` — all default parameters, tolerances and paths in one place.
- `gsr/preprocessing.py` — load/resize/gray/blur/threshold/morphology/Canny.
- `gsr/contour_detection.py` — contours, deduplication, watershed.
- `gsr/metrics.py` — descriptors.
- `gsr/shape_classifier.py` — the rule-based classifier.
- `gsr/pipeline.py` — `run_pipeline`, the single entry point.
- `gsr/sample_generator.py` — deterministic (seeded) dataset generation.
- `gsr/evaluation.py` — metrics + plots.
- `tests/` — 78 tests; run with `python -m pytest tests -q`.
- `scripts/generate_samples.py`, `scripts/run_evaluation.py` — entry points.

Results (generated images, outputs, plots) live under `data/` and are
gitignored; everything can be regenerated with the two scripts.
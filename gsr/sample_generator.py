"""
Synthetic sample and evaluation-dataset generator.

Everything here is pure OpenCV drawing - no external assets are required.
The generated files give the demo something to work with out of the box and
provide a small dataset with *known* ground truth for the evaluation workflow.

Ground-truth records have the form:
    {"label": "Circle", "center": [x, y], "bbox": [x, y, w, h], "size": s}
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

# Dark shapes on a light background work best with Otsu thresholding.
FG = (35, 35, 35)


def _polygon_points(center, radius, n, rotation_deg=0.0):
    """Return `n` evenly spaced points on a circle (a regular polygon)."""
    cx, cy = center
    pts = []
    for i in range(n):
        angle = math.radians(rotation_deg + 360.0 * i / n - 90.0)
        pts.append([int(round(cx + radius * math.cos(angle))),
                    int(round(cy + radius * math.sin(angle)))])
    return np.array(pts, dtype=np.int32)


def _star_points(center, radius, points=5, inner_ratio=0.42, rotation_deg=0.0):
    """Return the vertices of a pointed star."""
    cx, cy = center
    pts = []
    for i in range(points * 2):
        r = radius if i % 2 == 0 else radius * inner_ratio
        angle = math.radians(rotation_deg + 180.0 * i / points - 90.0)
        pts.append([int(round(cx + r * math.cos(angle))),
                    int(round(cy + r * math.sin(angle)))])
    return np.array(pts, dtype=np.int32)


def _draw_irregular(canvas, center, size, rng):
    """Draw a random irregular blob (blurred noise) and return a GT record."""
    cx, cy = int(center[0]), int(center[1])
    r = int(size)
    # Elongated, asymmetric blob: cluster few blobs around a skewed ellipse so
    # the result is clearly *not* a circle or a regular polygon.
    sx = r * 1.5
    sy = r * 0.85
    base = np.zeros((4 * r + 8, 6 * r + 8), np.float32)
    cx0, cy0 = base.shape[1] // 2, base.shape[0] // 2
    while True:
        base[:] = 0
        for _ in range(int(rng.integers(3, 5))):
            t = rng.uniform(0, 2 * math.pi)
            rad = rng.uniform(0.55, 1.0)
            x = int(cx0 + sx * rad * math.cos(t) + rng.normal(0, r * 0.15))
            y = int(cy0 + sy * rad * math.sin(t) + rng.normal(0, r * 0.15))
            rad2 = int(rng.integers(r // 4, r // 2))
            cv2.circle(base, (x, y), max(2, rad2), 1.0, -1)
        for _ in range(int(rng.integers(6, 10))):
            x = int(rng.normal(cx0, sx * 0.8))
            y = int(rng.normal(cy0, sy * 0.8))
            cv2.circle(base, (x, y), int(rng.integers(2, max(3, r // 8))), 1.0, -1)
        base = cv2.GaussianBlur(base, (0, 0), r * 0.12)
        blob = (base > 0.15).astype(np.uint8) * 255
        if cv2.countNonZero(blob) > (r * r):
            break
    blob = cv2.morphologyEx(blob, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    cnt, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnt:
        cnt = [np.array([[[cx0, cy0]]], dtype=np.int32)]
    big = max(cnt, key=cv2.contourArea)

    # Centre the blob's bounding box on (cx, cy); clipping is handled for us.
    rx, ry, rw, rh = cv2.boundingRect(big)
    ox = cx - (rx + rw // 2)
    oy = cy - (ry + rh // 2)
    drawn = big + np.array([[ox, oy]], np.int32)
    cv2.drawContours(canvas, [drawn], -1, FG, thickness=-1)

    # Ground truth from the actually-visible pixels (already clipped to image).
    drawn_mask = np.zeros(canvas.shape[:2], np.uint8)
    cv2.drawContours(drawn_mask, [drawn], -1, 255, thickness=-1)
    if cv2.countNonZero(drawn_mask) == 0:
        drawn_mask[cy, cx] = 255
    moments = cv2.moments(drawn_mask)
    if moments["m00"] > 0:
        gx = moments["m10"] / moments["m00"]
        gy = moments["m01"] / moments["m00"]
    else:
        gx, gy = cx, cy
    bbox = cv2.boundingRect(drawn_mask)
    return {"label": "Irregular Polygon", "center": [int(gx), int(gy)],
            "bbox": [int(v) for v in bbox], "size": r}


def draw_shape(canvas, label, center, size, angle=0.0, color=FG):
    """Draw a filled shape and return its ground-truth record, or None."""
    cx, cy = int(center[0]), int(center[1])
    r = int(size)
    pts = None

    if label == "Circle":
        cv2.circle(canvas, (cx, cy), r, color, -1)
        bbox = [cx - r, cy - r, 2 * r, 2 * r]
    elif label == "Ellipse":
        axes = (r, max(3, int(r * 0.55)))
        cv2.ellipse(canvas, (cx, cy), axes, angle, 0, 360, color, -1)
        bbox = [cx - axes[0], cy - axes[1], 2 * axes[0], 2 * axes[1]]
    elif label == "Triangle":
        pts = _polygon_points((cx, cy), r, 3, angle)
    elif label in ("Square", "Rectangle", "Diamond", "Rhombus"):
        if label == "Rectangle":
            box = cv2.boxPoints(((cx, cy), (r * 1.8, r * 1.0), angle))
            pts = box.astype(np.int32)
        elif label in ("Diamond", "Rhombus"):
            # A true rhombus: four equal sides but non-perpendicular angles.
            a, b = r * 1.05, r * 0.72
            pts = np.array([[cx, cy - a], [cx + b, cy], [cx, cy + a], [cx - b, cy]],
                           dtype=np.int32)
        else:  # Square
            box = cv2.boxPoints(((cx, cy), (r * 1.5, r * 1.5), angle))
            pts = box.astype(np.int32)
    elif label in ("Pentagon", "Hexagon", "Heptagon", "Octagon"):
        n = {"Pentagon": 5, "Hexagon": 6, "Heptagon": 7, "Octagon": 8}[label]
        pts = _polygon_points((cx, cy), r, n, angle)
    elif label == "Star":
        pts = _star_points((cx, cy), r, 5, 0.42, angle)
    elif label == "Trapezoid":
        w, h = r * 1.6, r * 1.2
        pts = np.array([
            [cx - w / 2, cy + h / 2],
            [cx + w / 2, cy + h / 2],
            [cx + w / 4, cy - h / 2],
            [cx - w / 4, cy - h / 2],
        ], dtype=np.int32)
    elif label == "Parallelogram":
        w, h, lean = r * 1.6, r * 1.1, r * 0.45
        pts = np.array([
            [cx - w / 2 + lean, cy + h / 2],
            [cx + w / 2 + lean, cy + h / 2],
            [cx + w / 2 - lean, cy - h / 2],
            [cx - w / 2 - lean, cy - h / 2],
        ], dtype=np.int32)
    else:
        return None

    if pts is not None:
        cv2.fillPoly(canvas, [pts], color)
        x, y, w, h = cv2.boundingRect(pts)
        bbox = [int(x), int(y), int(w), int(h)]

    return {"label": label, "center": [cx, cy], "bbox": [int(v) for v in bbox], "size": r}


def make_background(width, height, kind="plain"):
    """Create a background: plain white, gradient, or textured."""
    if kind == "gradient":
        ramp = np.linspace(210, 255, width, dtype=np.uint8)
        bg = np.tile(ramp, (height, 1))
        return cv2.cvtColor(bg, cv2.COLOR_GRAY2BGR)
    if kind == "textured":
        bg = np.full((height, width, 3), 240, np.uint8)
        rng = np.random.default_rng(7)
        for _ in range(25):
            x, y = rng.integers(0, width), rng.integers(0, height)
            w, h = rng.integers(20, 80), rng.integers(20, 80)
            shade = int(rng.integers(215, 250))
            cv2.rectangle(bg, (x, y), (x + w, y + h), (shade, shade, shade), -1)
        return cv2.GaussianBlur(bg, (5, 5), 0)
    return np.full((height, width, 3), 255, np.uint8)


def add_noise(image, sigma=12):
    """Add mild Gaussian noise (realistic for phone cameras)."""
    rng = np.random.default_rng(3)
    noise = rng.normal(0, sigma, image.shape).astype(np.float32)
    noisy = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return noisy


def _scene(width, height, shapes, background="plain", noise=0):
    """Compose one scene from a list of (label, center, size, angle)."""
    img = make_background(width, height, background)
    gt = []
    for label, center, size, angle in shapes:
        rec = draw_shape(img, label, center, size, angle)
        if rec:
            gt.append(rec)
    if noise:
        img = add_noise(img, noise)
    return img, gt


# ---------------------------------------------------------------------------
# Curated demo samples shown in the UI
# ---------------------------------------------------------------------------
def build_demo_samples() -> list[tuple[str, np.ndarray, list]]:
    """Return a list of (name, image, ground_truth) demo samples."""
    samples = []

    samples.append(("single_circle", *_scene(520, 400, [("Circle", (260, 200), 120, 0)])))
    samples.append(("single_triangle", *_scene(520, 400, [("Triangle", (260, 210), 140, 0)])))
    samples.append(("square_vs_rectangle", *_scene(
        640, 360,
        [("Square", (170, 180), 100, 0), ("Rectangle", (460, 180), 110, 0)])))
    samples.append(("polygons_row", *_scene(
        760, 300,
        [("Pentagon", (110, 150), 70, 0), ("Hexagon", (290, 150), 70, 0),
         ("Heptagon", (470, 150), 70, 0), ("Octagon", (650, 150), 70, 0)])))
    samples.append(("star_and_diamond", *_scene(
        620, 360,
        [("Star", (170, 190), 110, 0), ("Diamond", (450, 190), 100, 0)])))
    samples.append(("rotated_shapes", *_scene(
        680, 420,
        [("Square", (170, 150), 95, 35), ("Rectangle", (470, 300), 110, 30),
         ("Ellipse", (490, 130), 90, 40)])))
    samples.append(("multiple_shapes", *_scene(
        760, 460,
        [("Circle", (120, 120), 70, 0), ("Triangle", (350, 110), 75, 0),
         ("Square", (600, 120), 70, 0), ("Hexagon", (200, 330), 75, 0),
         ("Star", (460, 330), 80, 0), ("Rectangle", (650, 330), 80, 0)])))
    samples.append(("touching_shapes", *_scene(
        680, 360,
        [("Circle", (200, 180), 95, 0), ("Circle", (350, 180), 95, 0),
         ("Square", (520, 180), 100, 0)])))
    samples.append(("noisy_shapes", *_scene(
        640, 360,
        [("Triangle", (160, 180), 90, 0), ("Circle", (450, 180), 85, 0)],
        noise=22)))
    samples.append(("low_contrast", None, None))
    samples.append(("textured_background", *_scene(
        680, 400,
        [("Pentagon", (200, 200), 95, 0), ("Star", (470, 200), 100, 0)],
        background="textured")))

    # Low-contrast sample: light-grey shapes on white.
    img = make_background(640, 360)
    for label, center, size, angle in [("Circle", (180, 180), 90, 0),
                                       ("Square", (470, 180), 100, 0)]:
        draw_shape(img, label, center, size, angle, color=(150, 150, 150))
    gts = [{"label": "Circle", "center": [180, 180], "bbox": [90, 90, 180, 180], "size": 90},
           {"label": "Square", "center": [470, 180], "bbox": [395, 105, 150, 150], "size": 100}]
    samples[9] = ("low_contrast", img, gts)

    # Colourful sample: strongly saturated shapes in several hues. The light
    # yellow and cyan shapes merge with the white page under Otsu, so the
    # grayscale pipeline misses them; the optional colour segmentation (HSV
    # saturation) recovers all six. Demonstrates the "color" mode in the UI.
    img = make_background(680, 400)
    colorful = [
        ("Circle", (110, 130), 68, 0, (60, 40, 220)),    # red
        ("Triangle", (300, 130), 78, 0, (40, 190, 40)),  # green
        ("Square", (500, 130), 66, 0, (230, 130, 20)),   # blue
        ("Pentagon", (170, 300), 70, 0, (0, 230, 230)),  # yellow (light)
        ("Star", (370, 300), 78, 0, (200, 40, 190)),     # magenta
        ("Hexagon", (560, 300), 66, 0, (230, 230, 0)),   # cyan (light)
    ]
    gt = []
    for label, center, size, angle, color in colorful:
        rec = draw_shape(img, label, center, size, angle, color=color)
        if rec:
            gt.append(rec)
    samples.append(("colorful_shapes", img, gt))

    return samples


def write_demo_samples(directory: Path) -> list[dict]:
    """Write demo samples to disk and return metadata for the API."""
    directory.mkdir(parents=True, exist_ok=True)
    meta = []
    for name, image, _gt in build_demo_samples():
        path = directory / f"{name}.png"
        cv2.imwrite(str(path), image)
        meta.append({"name": name, "file": f"{name}.png",
                     "description": name.replace("_", " ").title()})
    return meta


# ---------------------------------------------------------------------------
# Evaluation dataset
# ---------------------------------------------------------------------------
def build_evaluation_dataset(output_dir: Path, count_per_shape: int = 2, seed: int = 42):
    """
    Generate a small evaluation dataset with one primary shape per image and
    record ground truth. Returns the ground-truth list and writes images.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    labels = ["Circle", "Ellipse", "Triangle", "Square", "Rectangle",
              "Pentagon", "Hexagon", "Heptagon", "Octagon", "Star",
              "Rhombus", "Trapezoid", "Parallelogram", "Irregular Polygon"]

    ground_truth = []
    index = 0
    for label in labels:
        for variant in range(count_per_shape):
            w, h = 480, 360
            cx = 150 + int(rng.integers(0, 120))
            cy = 150 + int(rng.integers(0, 60))
            size = 80 + int(rng.integers(0, 30))
            angle = float(rng.integers(0, 360))
            img = make_background(w, h)
            if label == "Irregular Polygon":
                rec = _draw_irregular(img, (cx, cy), size, rng)
            else:
                rec = draw_shape(img, label, (cx, cy), size, angle)
            if variant % 2 == 1:
                img = add_noise(img, sigma=10)
            filename = f"{index:03d}_{label.lower().replace(' ', '_')}.png"
            cv2.imwrite(str(output_dir / filename), img)
            ground_truth.append({
                "image": filename,
                "shapes": [{"label": label, "center": rec["center"],
                            "bbox": rec["bbox"], "size": rec["size"]}],
            })
            index += 1

    gt_path = output_dir.parent / "ground_truth.json"
    gt_path.write_text(json.dumps(ground_truth, indent=2), encoding="utf-8")
    return ground_truth


if __name__ == "__main__":  # pragma: no cover - manual utility
    from config import get_config

    cfg = get_config()
    cfg.ensure_directories()
    meta = write_demo_samples(cfg.STATIC_SAMPLE_DIR)
    print(f"Wrote {len(meta)} demo samples to {cfg.STATIC_SAMPLE_DIR}")
    build_evaluation_dataset(cfg.EVAL_IMAGE_DIR)
    print(f"Wrote evaluation dataset to {cfg.EVAL_IMAGE_DIR}")

"""
Rule-based geometric shape classifier.

This module contains NO machine learning. Every decision is an explicit,
readable rule based on the classical descriptors computed in `metrics.py`.
Reasoning is done in this order, from most specific to most general:

    1. Star            - detected from strong concavity (convexity defects)
    2. Circle / Ellipse- model-fitting comparison (circle vs best polygon)
    3. Polygons        - best-fit regular n-gon for n = 3..8
    4. Irregular/Unknown- fallback when nothing fits confidently

The thresholds come from the `tolerances` dictionary so they can be tuned
from the UI and explained in the report.
"""

from __future__ import annotations

import math
from typing import Optional

import cv2
import numpy as np

from .utils import clamp, interior_angles, polygon_sides

# Canonical labels (must match utils.CLASS_COLORS keys / frontend categories).
LABEL_CIRCLE = "Circle"
LABEL_ELLIPSE = "Ellipse"
LABEL_TRIANGLE = "Triangle"
LABEL_SQUARE = "Square"
LABEL_RECTANGLE = "Rectangle"
LABEL_PENTAGON = "Pentagon"
LABEL_HEXAGON = "Hexagon"
LABEL_HEPTAGON = "Heptagon"
LABEL_OCTAGON = "Octagon"
LABEL_STAR = "Star"
LABEL_RHOMBUS = "Rhombus"
LABEL_TRAPEZOID = "Trapezoid"
LABEL_PARALLELOGRAM = "Parallelogram"
LABEL_IRREGULAR = "Irregular Polygon"
LABEL_UNKNOWN = "Unknown"

# Human-friendly display names (e.g. for the UI / CSV export).
DISPLAY_NAMES = {
    LABEL_RHOMBUS: "Diamond / Rhombus",
}

POLYGON_LABELS = {
    3: LABEL_TRIANGLE,
    5: LABEL_PENTAGON,
    6: LABEL_HEXAGON,
    7: LABEL_HEPTAGON,
    8: LABEL_OCTAGON,
}

# ---------------------------------------------------------------------------
# Low level geometry helpers
# ---------------------------------------------------------------------------
def _subsample(points: np.ndarray, target: int = 120) -> np.ndarray:
    """Reduce the number of points so distance computations stay fast."""
    pts = points.reshape(-1, 2)
    if len(pts) <= target:
        return pts.astype(np.float64)
    step = max(1, len(pts) // target)
    return pts[::step].astype(np.float64)


def _polygon_fit_error(contour: np.ndarray, model_points: np.ndarray) -> float:
    """
    Mean distance from the contour points to a model polygon boundary,
    normalised by sqrt(area) so it is scale independent. 0 == perfect fit.
    """
    area = float(cv2.contourArea(contour))
    norm = math.sqrt(area) if area > 1.0 else 1.0
    pts = _subsample(contour)
    model = model_points.reshape(-1, 1, 2).astype(np.float32)
    dists = []
    for p in pts:
        d = cv2.pointPolygonTest(model, (float(p[0]), float(p[1])), True)
        dists.append(abs(d))
    return float(np.mean(dists) / norm) if dists else 1e9


def _ngon_candidates(contour: np.ndarray, perimeter: float) -> dict[int, tuple]:
    """
    Try many epsilon values in approxPolyDP and keep, for every vertex count
    from 3 to 12, the tightest (lowest error) polygon approximation.
    """
    candidates: dict[int, tuple] = {}
    for e in np.linspace(0.002, 0.09, 90):
        approx = cv2.approxPolyDP(contour, float(e * perimeter), True)
        n = len(approx)
        if 3 <= n <= 12:
            err = _polygon_fit_error(contour, approx)
            if n not in candidates or err < candidates[n][1]:
                candidates[n] = (approx, err)
    return candidates


def _kasa_circle(points: np.ndarray) -> Optional[tuple[float, float, float]]:
    """Least-squares (Kasa) circle fit -> (cx, cy, r)."""
    pts = points.reshape(-1, 2).astype(np.float64)
    x, y = pts[:, 0], pts[:, 1]
    A = np.column_stack([2 * x, 2 * y, np.ones_like(x)])
    b = x ** 2 + y ** 2
    try:
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    cx, cy, c = sol
    r_sq = c + cx ** 2 + cy ** 2
    if r_sq <= 0:
        return None
    return float(cx), float(cy), float(math.sqrt(r_sq))


def _circle_error(contour: np.ndarray, shape: tuple) -> Optional[float]:
    """Fit a circle and return its normalised fit error."""
    fit = _kasa_circle(contour)
    if fit is None:
        return None
    cx, cy, r = fit
    area = float(cv2.contourArea(contour))
    norm = math.sqrt(area) if area > 1.0 else 1.0
    pts = _subsample(contour)
    dists = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r)
    return float(np.mean(dists) / norm)


def _ellipse_model_points(contour: np.ndarray, samples: int = 120) -> Optional[np.ndarray]:
    """Fit an ellipse and return a dense polyline approximating it."""
    if len(contour) < 5:
        return None
    try:
        (cx, cy), (axis_a, axis_b), angle = cv2.fitEllipse(contour)
    except cv2.error:
        return None
    t = np.linspace(0, 2 * np.pi, samples, endpoint=False)
    a, b = axis_a / 2.0, axis_b / 2.0
    rad = math.radians(angle)
    xs = a * np.cos(t)
    ys = b * np.sin(t)
    xr = xs * math.cos(rad) - ys * math.sin(rad) + cx
    yr = xs * math.sin(rad) + ys * math.cos(rad) + cy
    return np.column_stack([xr, yr]).reshape(-1, 1, 2)


def _ellipse_error(contour: np.ndarray) -> Optional[float]:
    """Fit an ellipse and return its normalised fit error."""
    model = _ellipse_model_points(contour)
    if model is None:
        return None
    return _polygon_fit_error(contour, model)


def _angle_between_lines(d1: np.ndarray, d2: np.ndarray) -> float:
    """Smallest angle (degrees, 0..90) between two direction vectors."""
    n1, n2 = np.linalg.norm(d1), np.linalg.norm(d2)
    if n1 < 1e-6 or n2 < 1e-6:
        return 90.0
    cos_a = abs(float(np.dot(d1, d2) / (n1 * n2)))
    cos_a = clamp(cos_a, -1.0, 1.0)
    deg = math.degrees(math.acos(cos_a))
    return min(deg, 180.0 - deg)


# ---------------------------------------------------------------------------
# Classifier pieces
# ---------------------------------------------------------------------------
def _classify_star(desc: dict, tol: dict) -> Optional[dict]:
    """Detect stars from deep convexity defects + low solidity."""
    defect_count = desc.get("defect_count", 0)
    hull_vertices = desc.get("hull_vertices", 0)
    if (
        defect_count >= tol["star_min_defects"]
        and desc["solidity"] <= tol["star_solidity_max"]
        and hull_vertices >= 4
        # A pointed star has exactly one notch between each pair of tips, so
        # the defect count matches the number of hull vertices.
        and abs(defect_count - hull_vertices) <= 1
    ):
        # The notches of a real star are all roughly the same depth. Irregular
        # blobs produce very uneven defect depths, so we reject those.
        depths = [float(d) for d in desc.get("defect_depths", [])]
        deep = [d for d in depths if d >= 5.0]
        if len(deep) >= 2:
            mean_depth = float(np.mean(deep))
            if mean_depth < 1e-6:
                return None
            cv = float(np.std(deep) / mean_depth)
            if cv > tol.get("star_depth_cv_max", 0.45):
                return None
        depth_score = clamp(defect_count / 6.0, 0.0, 1.0)
        concavity = clamp(1.0 - desc["solidity"], 0.0, 1.0)
        confidence = clamp(0.5 + 0.4 * depth_score + 0.3 * concavity, 0.0, 0.97)
        return {
            "label": LABEL_STAR,
            "confidence": confidence,
            "reason": (
                f"Concave boundary with {defect_count} regular convexity "
                f"defect(s) and solidity {desc['solidity']:.2f}"
            ),
        }
    return None


def _classify_quad(desc: dict, tol: dict) -> dict:
    """Refine a 4-vertex contour into square/rectangle/rhombus/parallelogram/etc."""
    quad = desc["_quad_points"].reshape(-1, 2).astype(np.float64)
    sides = polygon_sides(quad)
    angles = interior_angles(quad)
    side_equal_tol = tol["side_equal_tol"]

    mean_side = float(np.mean(sides)) if sides else 1.0
    if mean_side < 1e-6:
        mean_side = 1.0

    def close(a, b):
        return abs(a - b) <= side_equal_tol * max(a, b)

    # Opposite side pairs: (0,2) and (1,3)
    pair_a_equal = close(sides[0], sides[2])
    pair_b_equal = close(sides[1], sides[3])
    # Rhombus needs genuinely equal sides (stricter than plain "roughly equal").
    max_side = max(sides)
    all_equal = (max_side - min(sides)) <= (side_equal_tol * 0.35) * max_side

    # Direction vectors of the four sides.
    d0 = quad[1] - quad[0]
    d1 = quad[2] - quad[1]
    d2 = quad[3] - quad[2]
    d3 = quad[0] - quad[3]
    par_a = _angle_between_lines(d0, d2) <= tol["parallel_angle_tol"]
    par_b = _angle_between_lines(d1, d3) <= tol["parallel_angle_tol"]

    all_right = all(abs(a - 90.0) <= tol["right_angle_tol"] for a in angles)
    # A square/rectangle needs RIGHT angles specifically. Using a tight check
    # keeps skewed parallelograms (e.g. 70/110 angles) away from rectangles.
    right = all(abs(a - 90.0) <= (tol["right_angle_tol"] * 0.6) for a in angles)
    angle_dev = float(np.mean([abs(a - 90.0) for a in angles]))
    aspect = desc["aspect_ratio"]

    if par_a and par_b:
        if right and all_equal and abs(aspect - 1.0) <= tol["square_aspect_tol"]:
            conf = clamp(0.7 + 0.3 * (1 - abs(aspect - 1.0)), 0.0, 0.98)
            return {"label": LABEL_SQUARE, "confidence": conf,
                    "reason": "Four equal sides with four right angles"}
        if right:
            conf = clamp(0.75 + 0.2 * (1 - clamp(angle_dev / 30.0, 0, 1)), 0.0, 0.97)
            return {"label": LABEL_RECTANGLE, "confidence": conf,
                    "reason": f"Four right angles with unequal sides (aspect {aspect:.2f})"}
        if all_equal:
            conf = clamp(0.6 + 0.3 * (1 - clamp(angle_dev / 60.0, 0, 1)), 0.0, 0.95)
            return {"label": LABEL_RHOMBUS, "confidence": conf,
                    "reason": "Four equal sides that are not perpendicular (rhombus/diamond)"}
        conf = clamp(0.6 + 0.35 * (1 - clamp(angle_dev / 60.0, 0, 1)), 0.0, 0.95)
        return {"label": LABEL_PARALLELOGRAM, "confidence": conf,
                "reason": "Two pairs of parallel opposite sides, no right angle"}

    if par_a or par_b:
        return {"label": LABEL_TRAPEZOID, "confidence": 0.72,
                "reason": "Exactly one pair of parallel sides"}

    if (pair_a_equal or pair_b_equal) and not all_right:
        # A kite-like quadrilateral that is not in the core category list.
        return {"label": LABEL_UNKNOWN, "confidence": 0.5,
                "reason": "Four-sided shape not matching a known quadrilateral"}

    return {"label": LABEL_IRREGULAR, "confidence": 0.45,
            "reason": "Four-sided shape with no parallel sides"}


def _vertex_radius_variation(poly: np.ndarray, centroid: tuple) -> float:
    """
    Relative variation of the distances from the polygon vertices to their
    centroid. A *regular* polygon has near-zero variation; an irregular blob
    scatters its vertices and gets a high value. This rejects blobs whose
    approxPolyDP happens to produce 5..8 vertices.
    """
    cx, cy = centroid
    pts = poly.reshape(-1, 2)
    radii = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
    mean = float(np.mean(radii)) if radii.size else 0.0
    if mean < 1e-6:
        return 1.0
    return float(np.std(radii) / mean)


def _classify_polygon(n: int, desc: dict, tol: dict) -> dict:
    """Classify an n-gon (n >= 3, n != 4) using fit quality and regularity."""
    candidates = desc["_candidates"]
    poly, err = candidates[n]
    sides = polygon_sides(poly)
    regularity = 0.0
    if len(sides) >= 3 and np.mean(sides) > 1e-6:
        regularity = float(1.0 - clamp(np.std(sides) / np.mean(sides), 0.0, 1.0))

    if n == 3:
        conf = clamp(0.8 + 0.2 * regularity - err, 0.0, 0.97)
        return {"label": LABEL_TRIANGLE, "confidence": conf,
                "reason": "Contour best fits a three-sided polygon"}

    # For n >= 5, reject outlines that only "look like" a polygon: irregular
    # blobs have poorly spaced vertices around the centroid.
    cx, cy = desc.get("centroid", (0.0, 0.0))
    radii_var = _vertex_radius_variation(poly, (cx, cy))
    if regularity < 0.6 or radii_var > 0.16:
        return {"label": LABEL_IRREGULAR, "confidence": 0.5,
                "reason": (f"{n}-sided outline is irregular "
                           f"(side regularity {regularity:.2f}, "
                           f"vertex spread {radii_var:.2f})")}

    label = POLYGON_LABELS.get(n, LABEL_IRREGULAR)
    conf = clamp(0.55 + 0.4 * regularity - err, 0.0, 0.95)
    return {"label": label, "confidence": conf,
            "reason": f"Best-fitting polygon has {n} sides with regularity {regularity:.2f}"}


def _classify_round(desc: dict, tol: dict) -> dict:
    """Decide circle vs ellipse using the fitted axis ratios."""
    axis_ratio = desc.get("ellipse_axis_ratio")
    aspect = desc["aspect_ratio"]
    ratio = axis_ratio if axis_ratio else aspect
    circularity = desc["circularity"]

    if ratio <= tol["ellipse_axis_ratio"]:
        conf = clamp(0.55 + 0.4 * clamp((circularity - 0.8) / 0.2, 0, 1), 0.0, 0.97)
        return {"label": LABEL_CIRCLE, "confidence": conf,
                "reason": f"Round with low axis ratio {ratio:.2f} and circularity {circularity:.2f}"}

    conf = clamp(0.55 + 0.4 * clamp((ratio - 1.0) / 1.0, 0, 1), 0.0, 0.95)
    return {"label": LABEL_ELLIPSE, "confidence": conf,
            "reason": f"Ellipse-like with axis ratio {ratio:.2f}"}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def classify(desc: dict, tolerances: dict) -> dict:
    """
    Classify one shape from its descriptor dictionary.

    Returns: {label, confidence, reason}
    """
    tol = tolerances

    # 1. Stars first: strong concavity is a very specific signature.
    star = _classify_star(desc, tol)
    if star is not None:
        return _finalize(star, tol)

    # Ensure we have polygon candidates available (computed once upstream when
    # possible, otherwise compute here for standalone use).
    if "_candidates" not in desc:
        perimeter = desc["perimeter"]
        desc["_candidates"] = _ngon_candidates(desc["_contour"], perimeter)

    if "centroid" not in desc:
        moments = cv2.moments(desc["_contour"])
        if abs(moments["m00"]) < 1e-6:
            desc["centroid"] = (0.0, 0.0)
        else:
            desc["centroid"] = (moments["m10"] / moments["m00"],
                                moments["m01"] / moments["m00"])

    candidates: dict = desc["_candidates"]
    if not candidates:
        return _finalize(
            {"label": LABEL_UNKNOWN, "confidence": 0.0,
             "reason": "No stable polygon approximation found"}, tol)

    # 2. Compare smooth models (circle / ellipse) against the best polygon.
    poly_best_n = min(candidates, key=lambda k: candidates[k][1])
    poly_best_err = candidates[poly_best_n][1]

    circle_err = _circle_error(desc["_contour"], desc.get("shape", (0, 0)))
    ellipse_err = _ellipse_error(desc["_contour"])
    model_err = min([e for e in (circle_err, ellipse_err) if e is not None] or [1e9])

    smooth_gate = desc["circularity"] >= 0.70
    if smooth_gate and poly_best_n >= 5 and model_err < poly_best_err * 0.90:
        return _finalize(_classify_round(desc, tol), tol)

    # 3. Polygon family.  Prefer the simplest polygon that is close to the
    #    best fit (avoids over-fitting a slightly noisy outline). The absolute
    #    margin matters because a perfect square can also be approximated by
    #    an 8-gon whose extra vertices sit on the edges (zero fit error).
    global_min = min(err for _, err in candidates.values())
    threshold = global_min * 1.25 + 0.012
    chosen_n = None
    for n in range(3, 9):
        if n in candidates and candidates[n][1] <= threshold:
            chosen_n = n
            break
    if chosen_n is None:
        # No simple polygon fits -> treat as smooth or irregular.
        if desc["circularity"] >= 0.75:
            return _finalize(_classify_round(desc, tol), tol)
        return _finalize(
            {"label": LABEL_IRREGULAR, "confidence": 0.4,
             "reason": "Outline does not match any simple polygon"}, tol)

    if chosen_n == 4:
        desc["_quad_points"] = candidates[4][0]
        return _finalize(_classify_quad(desc, tol), tol)

    return _finalize(_classify_polygon(chosen_n, desc, tol), tol)


def _finalize(result: dict, tol: dict) -> dict:
    """Apply the minimum-confidence rule and normalise the confidence value."""
    label = result["label"]
    confidence = clamp(float(result.get("confidence", 0.0)), 0.0, 0.99)
    if confidence < tol["min_confidence"] and label not in (LABEL_UNKNOWN, LABEL_IRREGULAR):
        return {
            "label": LABEL_UNKNOWN,
            "confidence": confidence,
            "reason": (result.get("reason", "") +
                       f" | low confidence ({confidence:.2f}) -> treated as Unknown"),
        }
    result["confidence"] = confidence
    return result

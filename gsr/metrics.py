"""
Shape descriptor (feature) computation.

For every candidate contour we measure a set of classical geometric
descriptors. These numbers are what the rule-based classifier reasons about.

Descriptors computed:
    area              - contour area in pixels
    perimeter         - contour length in pixels
    circularity       - 4*pi*area / perimeter^2  (1.0 == perfect circle)
    aspect_ratio      - long side / short side of the rotated bounding box
    bbox              - axis-aligned (x, y, w, h)
    min_area_rect     - rotated (w, h, angle) - rotation invariant
    extent            - area / axis-aligned bbox area
    solidity          - area / convex hull area (1.0 == fully convex)
    convexity         - hull perimeter / contour perimeter
    vertices          - number of approxPolyDP vertices
    approx            - the approximated polygon points
    hull_vertices     - number of vertices on the convex hull
    ellipse_axis_ratio- major / minor axis after ellipse fitting
    defect_count      - number of deep convexity defects (star indicator)
"""

from __future__ import annotations

import math
from typing import Optional

import cv2
import numpy as np

from .utils import polygon_sides


def contour_centroid(contour: np.ndarray) -> tuple[float, float]:
    """Return the centroid (cx, cy) of a contour."""
    moments = cv2.moments(contour)
    if abs(moments["m00"]) < 1e-6:
        x, y, w, h = cv2.boundingRect(contour)
        return x + w / 2.0, y + h / 2.0
    return moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]


def _approx_polygon(contour: np.ndarray, epsilon_pct: float) -> np.ndarray:
    """Approximate a contour with a polygon using a % of its perimeter."""
    perimeter = cv2.arcLength(contour, True)
    epsilon = max(1e-3, (epsilon_pct / 100.0) * perimeter)
    return cv2.approxPolyDP(contour, epsilon, True)


def _convexity_defect_stats(contour: np.ndarray) -> np.ndarray:
    """
    Return the *normalized* depths of all convexity defects (pixels) for a
    contour, or an empty array. Used to detect pointed stars and to measure
    how regular their notches are.
    """
    hull_indices = cv2.convexHull(contour, returnPoints=False)
    if hull_indices is None or len(hull_indices) < 4:
        return np.array([], dtype=np.float64)
    try:
        defects = cv2.convexityDefects(contour, hull_indices)
    except cv2.error:
        return np.array([], dtype=np.float64)
    if defects is None:
        return np.array([], dtype=np.float64)
    # OpenCV returns shape (N, 1, 4) in some versions and (N, 4) in others.
    defects = defects.reshape(-1, 4)
    # The 4th element (depth) is in 1/256 pixel units.
    return defects[:, 3].astype(np.float64) / 256.0


def _count_convexity_defects(contour: np.ndarray, min_depth: float) -> int:
    """Count *deep* convexity defects (star indicator)."""
    depths = _convexity_defect_stats(contour)
    return int(np.count_nonzero(depths >= min_depth))


def _ellipse_axis_ratio(contour: np.ndarray) -> Optional[float]:
    """Fit an ellipse and return major/minor axis ratio, or None on failure."""
    if len(contour) < 5:
        return None
    try:
        (_, _), (axis_a, axis_b), _ = cv2.fitEllipse(contour)
    except cv2.error:
        return None
    major, minor = max(axis_a, axis_b), min(axis_a, axis_b)
    if minor < 1e-6:
        return None
    return float(major / minor)


def compute_descriptors(
    contour: np.ndarray,
    approx_epsilon_pct: float = 2.0,
    min_defect_depth: float = 5.0,
) -> dict:
    """Compute the full descriptor dictionary for one contour."""
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))

    # --- Circularity: how close the boundary is to a perfect circle --------
    if perimeter > 1e-6:
        circularity = float(4.0 * math.pi * area / (perimeter ** 2))
    else:
        circularity = 0.0
    circularity = max(0.0, min(1.0, circularity))

    # --- Rotated (minimum area) bounding box ------------------------------
    min_rect = cv2.minAreaRect(contour)
    (_, _), (rw, rh), angle = min_rect
    long_side, short_side = max(rw, rh), min(rw, rh)
    if short_side < 1e-6:
        aspect_ratio = float("inf")
    else:
        aspect_ratio = float(long_side / short_side)

    # --- Axis-aligned bounding box + extent -------------------------------
    bx, by, bw, bh = cv2.boundingRect(contour)
    extent = float(area / (bw * bh)) if bw * bh > 0 else 0.0

    # --- Convex hull based descriptors ------------------------------------
    hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull))
    solidity = float(area / hull_area) if hull_area > 1e-6 else 0.0
    hull_perimeter = float(cv2.arcLength(hull, True))
    convexity = float(hull_perimeter / perimeter) if perimeter > 1e-6 else 0.0

    # --- Polygon approximation --------------------------------------------
    approx = _approx_polygon(contour, approx_epsilon_pct)
    vertices = int(len(approx))

    hull_approx = cv2.approxPolyDP(hull, max(1e-3, 0.02 * cv2.arcLength(hull, True)), True)
    hull_vertices = int(len(hull_approx))

    sides = polygon_sides(approx) if vertices >= 3 else []

    return {
        "area": area,
        "perimeter": perimeter,
        "circularity": circularity,
        "aspect_ratio": aspect_ratio,
        "bbox": [int(bx), int(by), int(bw), int(bh)],
        "min_area_rect": {
            "width": float(rw),
            "height": float(rh),
            "angle": float(angle),
        },
        "extent": extent,
        "solidity": solidity,
        "convexity": convexity,
        "vertices": vertices,
        "approx": approx,
        "hull_vertices": hull_vertices,
        "ellipse_axis_ratio": _ellipse_axis_ratio(contour),
        "defect_count": _count_convexity_defects(contour, min_defect_depth),

        # Normalized depths of every convexity defect (for star regularity).
        "defect_depths": _convexity_defect_stats(contour),
        "sides": sides,
    }

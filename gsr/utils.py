"""
Small helpers shared across the GSR package.

Keeping encoding, colour and geometry helpers in one place avoids repeating
the same little snippets in every module.
"""

from __future__ import annotations

import base64
import math
from typing import Iterable, Sequence, Tuple

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Colour palette
# ---------------------------------------------------------------------------
# OpenCV works in BGR order. Each predicted shape class gets its own colour so
# annotations are easy to tell apart at a glance.
CLASS_COLORS: dict[str, Tuple[int, int, int]] = {
    "Circle": (60, 76, 231),        # red-ish
    "Ellipse": (200, 120, 40),      # blue-ish
    "Triangle": (40, 200, 40),      # green
    "Square": (0, 165, 255),        # orange
    "Rectangle": (180, 105, 255),   # pink
    "Pentagon": (255, 144, 30),     # sky blue
    "Hexagon": (128, 0, 128),       # purple
    "Heptagon": (0, 128, 128),      # teal
    "Octagon": (0, 255, 255),       # yellow
    "Star": (0, 215, 255),          # gold
    "Diamond": (255, 0, 128),       # magenta
    "Rhombus": (255, 0, 128),       # magenta (same family as diamond)
    "Trapezoid": (19, 69, 139),     # brown
    "Parallelogram": (170, 170, 0), # cyan-ish
    "Irregular Polygon": (150, 150, 150),
    "Unknown": (120, 120, 120),
}

DEFAULT_COLOR: Tuple[int, int, int] = (200, 200, 200)

# Contrasting text colour used on top of a coloured label background.
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)


def color_for(label: str) -> Tuple[int, int, int]:
    """Return the BGR colour associated with a shape label."""
    return CLASS_COLORS.get(label, DEFAULT_COLOR)


# ---------------------------------------------------------------------------
# Image encoding helpers
# ---------------------------------------------------------------------------
def encode_image_png(image: np.ndarray) -> bytes:
    """Encode a BGR or grayscale image as PNG bytes."""
    ok, buffer = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("Failed to encode image as PNG")
    return buffer.tobytes()


def image_to_data_url(image: np.ndarray) -> str:
    """Encode an image and wrap it in a base64 `data:` URL for the browser."""
    png_bytes = encode_image_png(image)
    encoded = base64.b64encode(png_bytes).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def to_bgr(image: np.ndarray) -> np.ndarray:
    """Guarantee a 3-channel 8-bit BGR image."""
    if image is None:
        raise ValueError("Image is None")
    if image.dtype != np.uint8:
        image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def euclidean_distance(p1: Sequence[float], p2: Sequence[float]) -> float:
    """Distance between two 2D points."""
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def polygon_sides(points: np.ndarray) -> list[float]:
    """Return the length of every side of a closed polygon (list of points)."""
    pts = points.reshape(-1, 2)
    sides = []
    n = len(pts)
    for i in range(n):
        p1 = pts[i]
        p2 = pts[(i + 1) % n]
        sides.append(euclidean_distance(p1, p2))
    return sides


def interior_angles(points: np.ndarray) -> list[float]:
    """
    Return the interior angle (degrees) at every vertex of a polygon.

    The polygon is assumed to be given as an ordered list of points.
    """
    pts = points.reshape(-1, 2).astype(np.float64)
    n = len(pts)
    angles = []
    for i in range(n):
        prev_pt = pts[(i - 1) % n]
        cur_pt = pts[i]
        next_pt = pts[(i + 1) % n]

        v1 = prev_pt - cur_pt
        v2 = next_pt - cur_pt
        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)
        if norm1 < 1e-6 or norm2 < 1e-6:
            angles.append(0.0)
            continue
        cos_angle = float(np.dot(v1, v2) / (norm1 * norm2))
        cos_angle = max(-1.0, min(1.0, cos_angle))
        angles.append(math.degrees(math.acos(cos_angle)))
    return angles


def clamp(value: float, low: float, high: float) -> float:
    """Clamp a value into the inclusive [low, high] range."""
    return max(low, min(high, value))


# ---------------------------------------------------------------------------
# Validation helper
# ---------------------------------------------------------------------------
def is_readable_image(image: np.ndarray) -> bool:
    """Return True when the array looks like a decodable image."""
    return (
        isinstance(image, np.ndarray)
        and image.size > 0
        and image.ndim in (2, 3)
        and image.shape[0] > 0
        and image.shape[1] > 0
    )

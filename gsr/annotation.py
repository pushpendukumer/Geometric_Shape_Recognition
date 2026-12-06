"""
Annotation / drawing utilities.

Turns a list of detections into a clean, readable annotated image:
    * a coloured contour traced on the shape,
    * a thin bounding box,
    * a label chip with the detection id and predicted class,
    * basic geometry (area / dimensions) if requested.

Labels are placed with a simple collision-avoidance pass so that several
nearby shapes do not produce an unreadable pile of text.
"""

from __future__ import annotations

import cv2
import numpy as np

from .shape_classifier import DISPLAY_NAMES
from .utils import BLACK, WHITE, color_for

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.5
FONT_THICK = 1
LABEL_PAD = 4


def _display_name(label: str) -> str:
    return DISPLAY_NAMES.get(label, label)


def _rects_overlap(a: tuple, b: tuple, pad: int = 2) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return not (
        ax + aw + pad < bx
        or bx + bw + pad < ax
        or ay + ah + pad < by
        or by + bh + pad < ay
    )


def _place_label(
    image_shape: tuple,
    bbox: tuple,
    text: str,
    placed: list[tuple],
) -> tuple:
    """
    Choose a label position near the bounding box that does not overlap
    previously placed labels and stays inside the image.
    """
    (tw, th), baseline = cv2.getTextSize(text, FONT, FONT_SCALE, FONT_THICK)
    lw, lh = tw + 2 * LABEL_PAD, th + baseline + 2 * LABEL_PAD
    x, y, w, h = bbox
    img_h, img_w = image_shape[:2]

    candidates = [
        (x, y - lh - 2),            # above the box
        (x, y + h + 2),             # below the box
        (x, y),                     # top-left inside
        (x + w - lw, y),            # top-right inside
        (x - lw - 2, y),            # left of the box
        (x + w + 2, y),             # right of the box
    ]

    for cx, cy in candidates:
        cx = max(0, min(cx, img_w - lw))
        cy = max(0, min(cy, img_h - lh))
        if not any(_rects_overlap((cx, cy, lw, lh), r) for r in placed):
            placed.append((cx, cy, lw, lh))
            return cx, cy, lw, lh, (tw, th), baseline

    # Fall back to the first candidate (clamped) if everything overlaps.
    cx = max(0, min(candidates[0][0], img_w - lw))
    cy = max(0, min(candidates[0][1], img_h - lh))
    placed.append((cx, cy, lw, lh))
    return cx, cy, lw, lh, (tw, th), baseline


def draw_detections(
    image: np.ndarray,
    detections: list[dict],
    show_area: bool = False,
) -> np.ndarray:
    """
    Return a copy of `image` with every detection annotated.

    `detections` items must contain: id, label, contour, bbox.
    Optional: confidence.
    """
    canvas = image.copy()
    placed: list[tuple] = []

    # Draw shape outlines and boxes first so labels always sit on top.
    for det in detections:
        color = color_for(det["label"])
        contour = det.get("contour")
        if contour is not None:
            cv2.drawContours(canvas, [contour], -1, color, 2)
        if det.get("bbox"):
            x, y, w, h = det["bbox"]
            cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 1)

    for det in detections:
        color = color_for(det["label"])
        text = f"#{det['id']} {_display_name(det['label'])}"
        if show_area and det.get("area"):
            text += f" A={int(det['area'])}"
        bbox = det.get("bbox") or (0, 0, 1, 1)
        cx, cy, lw, lh, (tw, th), baseline = _place_label(
            canvas.shape, bbox, text, placed
        )
        # Filled chip + contrasting text for readability on any background.
        cv2.rectangle(canvas, (cx, cy), (cx + lw, cy + lh), color, cv2.FILLED)
        text_color = BLACK if sum(color) > 380 else WHITE
        cv2.putText(
            canvas,
            text,
            (cx + LABEL_PAD, cy + LABEL_PAD + th),
            FONT,
            FONT_SCALE,
            text_color,
            FONT_THICK,
            cv2.LINE_AA,
        )

    return canvas


def draw_contour_overlay(
    image: np.ndarray, contours: list[np.ndarray]
) -> np.ndarray:
    """Draw raw contours on a copy of the image (used by the DIP panel)."""
    canvas = image.copy()
    cv2.drawContours(canvas, contours, -1, (0, 215, 255), 2)
    return canvas

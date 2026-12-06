"""
Contour extraction, de-duplication and (optional) separation of touching
shapes.

Design notes
------------
* Contours are extracted with `RETR_CCOMP` and we keep only *top-level*
  contours: the outer boundary of each foreground component. Hole boundaries
  are skipped, which avoids double-counting the inside of a ring or the hollow
  of a letter.
* Using the hierarchy (instead of `RETR_EXTERNAL`) also recovers shapes that
  live inside a border/frame. A page or picture frame is a top-level ring whose
  interior is a hole; shapes inside that hole are separate foreground
  components, so they remain top-level and are returned instead of being
  hidden. Frame-like contours are then dropped by `is_image_frame`.
* `de-duplicate` removes contours that overlap heavily or sit entirely inside
  a larger one. This cleans up the double edges Canny produces around a thick
  line and any annotation marks that survive thresholding.
* `watershed_split` implements the classical distance-transform + watershed
  method to attempt to split shapes that touch or overlap. It is optional
  because it can over-segment, and its limitations are documented in the README.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np

logger = logging.getLogger("gsr.contours")


def _edge_fraction(contour: np.ndarray, image_shape: tuple, tolerance: int = 3) -> float:
    """Fraction of contour points lying on (or within `tolerance` of) an image edge."""
    h, w = image_shape[:2]
    pts = contour.reshape(-1, 2)
    if len(pts) == 0:
        return 0.0
    on_edge = (
        (pts[:, 0] <= tolerance)
        | (pts[:, 0] >= w - 1 - tolerance)
        | (pts[:, 1] <= tolerance)
        | (pts[:, 1] >= h - 1 - tolerance)
    )
    return float(np.mean(on_edge))


def is_image_frame(
    contour: np.ndarray,
    image_shape: tuple,
    edge_fraction: float = 0.6,
    min_area_ratio: float = 0.5,
) -> tuple[bool, str]:
    """
    Decide whether a contour is the *image frame / page background* rather than
    a real shape.

    A genuine geometric shape -- however large -- sits inside the image and has
    (almost) no points on the image border. The page remnant produced by a bad
    polarity decision hugs the border and spans nearly the whole image. We only
    reject a contour when **all three** hold, so a legitimate large shape is
    never removed:

    * >= `edge_fraction` of its points lie on an image edge,
    * it spans >= 90% of the width AND height, and
    * its area is >= `min_area_ratio` of the whole image.
    """
    h, w = image_shape[:2]
    img_area = float(h * w)
    if img_area <= 0:
        return False, ""
    area = float(cv2.contourArea(contour))
    frac = _edge_fraction(contour, image_shape)
    _x, _y, bw, bh = cv2.boundingRect(contour)
    spans_both = (bw >= 0.9 * w) and (bh >= 0.9 * h)
    if frac >= edge_fraction and spans_both and area >= min_area_ratio * img_area:
        reason = (
            f"frame-hugging contour (edge {frac:.2f}, "
            f"bbox {bw}x{bh}, area {area / img_area:.2f} of image)"
        )
        return True, reason
    return False, ""


def find_contours(
    mask: np.ndarray,
    min_area: float = 300.0,
    max_shapes: int = 60,
    reject_frame: bool = True,
    stats: dict | None = None,
) -> list[np.ndarray]:
    """
    Extract shape contours larger than `min_area`.

    Extraction is hierarchy-aware (`RETR_CCOMP`):

    * Only **top-level** contours are kept (the outer boundary of each
      foreground component). Hole boundaries are ignored, so a ring or a hollow
      letter is counted once.
    * Because shapes nested inside a border frame are separate foreground
      components, they remain top-level and are therefore found even when a
      frame surrounds them.
    * Contours that hug the image border and cover ~the whole image are treated
      as page/frame remnants and dropped (`is_image_frame`), so a framing border
      cannot dominate or hide the result.

    The result is sorted by area (largest first) and capped at `max_shapes`.

    `stats`, when provided, is filled with counts so callers can log/summarise
    every filtering stage.
    """
    raw_contours, hierarchy = cv2.findContours(
        mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    # Top-level contours: components with no parent (holes have a parent).
    if hierarchy is None:
        top_level = list(raw_contours)
    else:
        hierarchy = hierarchy[0]
        top_level = [c for i, c in enumerate(raw_contours) if hierarchy[i][3] == -1]

    area_kept = [c for c in top_level if cv2.contourArea(c) >= min_area]
    frames_removed = 0
    kept: list[np.ndarray] = []
    for c in area_kept:
        if reject_frame:
            frame, reason = is_image_frame(c, mask.shape)
            if frame:
                frames_removed += 1
                logger.info("Dropped image-frame contour: %s", reason)
                continue
        kept.append(c)

    kept.sort(key=cv2.contourArea, reverse=True)
    kept = kept[:max_shapes]

    if stats is not None:
        stats["raw"] = stats.get("raw", 0) + len(top_level)
        stats["holes_skipped"] = stats.get("holes_skipped", 0) + (
            len(raw_contours) - len(top_level)
        )
        stats["after_min_area"] = stats.get("after_min_area", 0) + len(area_kept)
        stats["frame_removed"] = stats.get("frame_removed", 0) + frames_removed
        stats["kept"] = stats.get("kept", 0) + len(kept)

    logger.info(
        "contours: top-level=%d, >=min_area(%g)=%d, frame_removed=%d, kept=%d",
        len(top_level), min_area, len(area_kept), frames_removed, len(kept),
    )
    return kept


# ---------------------------------------------------------------------------
# De-duplication
# ---------------------------------------------------------------------------
def _iou(a: tuple, b: tuple) -> float:
    """Intersection-over-Union of two axis-aligned boxes (x, y, w, h)."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    iw, ih = max(0, x2 - x1), max(0, y2 - y1)
    inter = float(iw * ih)
    union = float(aw * ah + bw * bh) - inter
    return inter / union if union > 0 else 0.0


def _is_contained(inner: tuple, outer: tuple, margin: float = 0.15) -> bool:
    """True when `inner` box lies (mostly) inside the `outer` box."""
    ix, iy, iw, ih = inner
    ox, oy, ow, oh = outer
    return (
        ix >= ox - margin * ow
        and iy >= oy - margin * oh
        and ix + iw <= ox + ow + margin * ow
        and iy + ih <= oy + oh + margin * oh
    )


def deduplicate_contours(
    contours: list[np.ndarray],
    iou_threshold: float = 0.55,
) -> list[np.ndarray]:
    """
    Remove overlapping and nested contours, keeping the larger/likely-real one.
    """
    boxes = [cv2.boundingRect(c) for c in contours]
    areas = [cv2.contourArea(c) for c in contours]
    keep = [True] * len(contours)

    for i in range(len(contours)):
        if not keep[i]:
            continue
        for j in range(i + 1, len(contours)):
            if not keep[j]:
                continue
            # j is always the smaller contour because input is area-sorted.
            if _iou(boxes[i], boxes[j]) >= iou_threshold:
                keep[j] = False
            elif _is_contained(boxes[j], boxes[i]) and areas[j] < 0.7 * areas[i]:
                keep[j] = False

    result = [c for c, k in zip(contours, keep) if k]
    logger.info("deduplicate: %d -> %d contours", len(contours), len(result))
    return result


# ---------------------------------------------------------------------------
# Optional: separate touching / overlapping shapes with watershed
# ---------------------------------------------------------------------------
def watershed_split(mask: np.ndarray) -> list[np.ndarray]:
    """
    Split a binary mask into individual regions using the distance transform
    and the watershed algorithm.

    Returns a list of single-channel uint8 masks (one per region). The seeds
    (markers) are the *local maxima* of the distance transform, which are more
    reliable than a single global threshold when several overlapping shapes
    form one connected blob. Watershed then grows each seed to its catchment
    basin. This works well when each shape has a clear interior bulge; a blob
    that is genuinely a single mass stays unsplit (a fair outcome).
    """
    if mask.dtype != np.uint8:
        mask = mask.astype(np.uint8)
    binary = (mask > 0).astype(np.uint8) * 255
    if cv2.countNonZero(binary) == 0:
        return []

    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    if dist.max() <= 0:
        return []

    # Local maxima of the distance transform = likely shape centres.
    dist_f = dist.astype(np.float32)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    dilated = cv2.dilate(dist_f, kernel)
    peaks = ((dilated - dist_f) <= 0.5) & (dist_f > 2.0)
    peaks = peaks.astype(np.uint8)

    # Dilate each peak to a compact seed region.
    seed_kernel = np.ones((5, 5), np.uint8)
    seeds = cv2.dilate(peaks, seed_kernel, iterations=1)
    seeds = cv2.erode(seeds, seed_kernel, iterations=1)

    n_labels, markers = cv2.connectedComponents(seeds)
    if n_labels <= 1:
        # No local maxima found: fall back to threshold-based seeding.
        _, seeds = cv2.threshold(dist, 0.5 * dist.max(), 255, 0)
        seeds = seeds.astype(np.uint8)
        n_labels, markers = cv2.connectedComponents(seeds)

    sure_bg = cv2.dilate(binary, np.ones((3, 3), np.uint8), iterations=3)
    unknown = cv2.subtract(sure_bg, seeds)

    markers = markers + 1          # background becomes 1, not 0
    markers[unknown == 255] = 0    # unknown region

    color = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
    cv2.watershed(color, markers)

    regions = []
    for label in range(2, n_labels + 1):
        region = np.zeros_like(binary)
        region[markers == label] = 255
        if cv2.countNonZero(region) > 0:
            regions.append(region)
    return regions

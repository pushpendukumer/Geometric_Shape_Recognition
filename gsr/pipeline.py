"""
End-to-end detection pipeline.

`run_pipeline` glues the DIP modules together and returns every intermediate
image the DIP Analysis Panel needs, plus the list of detections and a summary.

Pipeline order:
    original -> resize -> grayscale -> blur -> threshold -> morphology
             -> canny -> contours -> descriptors -> classify -> annotate
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import annotation as ann
from . import contour_detection as cd
from . import metrics as mt
from . import preprocessing as pp
from .shape_classifier import DISPLAY_NAMES, classify

logger = logging.getLogger("gsr.pipeline")

# Labels used by the frontend / exports; order matters for the UI.
ALL_LABELS = [
    "Circle",
    "Ellipse",
    "Triangle",
    "Square",
    "Rectangle",
    "Pentagon",
    "Hexagon",
    "Heptagon",
    "Octagon",
    "Star",
    "Rhombus",
    "Trapezoid",
    "Parallelogram",
    "Irregular Polygon",
    "Unknown",
]


@dataclass
class PipelineResult:
    """Container for everything the API needs to return."""

    images: dict = field(default_factory=dict)
    mask: np.ndarray | None = None
    detections: list = field(default_factory=list)
    summary: dict = field(default_factory=dict)
    scale: float = 1.0

    def detections_json(self) -> list:
        """Serialise detections to plain Python types (no numpy)."""
        return [detection_to_json(d) for d in self.detections]


def _merge_params(params: dict | None) -> dict:
    """Merge user params over the defaults so missing keys never crash."""
    from config import get_config

    merged = dict(get_config().DEFAULT_PARAMS)
    if params:
        merged.update({k: v for k, v in params.items() if v is not None})
    return merged


def _merge_tolerances(tolerances: dict | None) -> dict:
    from config import get_config

    merged = dict(get_config().DEFAULT_TOLERANCES)
    if tolerances:
        merged.update({k: v for k, v in tolerances.items() if v is not None})
    return merged


def detection_to_json(det: dict) -> dict:
    """Convert one detection to JSON-safe primitives.

    Coordinates are reported both in the processed (resized) space and mapped
    back to the original image via the stored scale, so exported data keeps
    accurate original-image coordinates.
    """
    scale = float(det.get("_scale", 1.0)) or 1.0
    bbox = [int(v) for v in det.get("bbox", [0, 0, 0, 0])]
    centroid = [float(v) for v in det.get("centroid", (0.0, 0.0))]
    return {
        "id": int(det["id"]),
        "label": det["label"],
        "display_label": DISPLAY_NAMES.get(det["label"], det["label"]),
        "confidence": round(float(det.get("confidence", 0.0)), 3),
        "reason": det.get("reason", ""),
        "area": round(float(det.get("area", 0.0)), 1),
        "perimeter": round(float(det.get("perimeter", 0.0)), 1),
        "bbox": bbox,
        "centroid": [round(v, 1) for v in centroid],
        "width": bbox[2],
        "height": bbox[3],
        "bbox_original": [int(round(v / scale)) for v in bbox],
        "centroid_original": [round(v / scale, 1) for v in centroid],
        "aspect_ratio": round(float(det.get("aspect_ratio", 0.0)), 3),
        "circularity": round(float(det.get("circularity", 0.0)), 3),
        "solidity": round(float(det.get("solidity", 0.0)), 3),
        "vertices": int(det.get("vertices", 0)),
    }


def _suppress_labels(
    contours: list[np.ndarray], image: np.ndarray, params: dict
) -> tuple[list[np.ndarray], int]:
    """
    Drop tiny, colourless blobs that are almost always caption text or specks
    rather than shapes.

    A contour is removed only when **both** hold:
        * its area is below ``label_area_frac`` of the image (i.e. it is tiny), and
        * its mean HSV saturation is below ``label_sat_max`` (i.e. it is grey).

    A large grey shape (e.g. a black circle) or a small *coloured* shape is
    never removed, so this is a conservative filter. It can be disabled with
    ``suppress_labels = False``.
    """
    if not contours:
        return contours, 0
    h, w = image.shape[:2]
    area_floor = float(params.get("label_area_frac", 0.001)) * float(h * w)
    sat_max = float(params.get("label_sat_max", 40))
    saturation = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1]
    kept, removed = [], 0
    for c in contours:
        area = float(cv2.contourArea(c))
        if (area < area_floor
                and pp.contour_mean_saturation(c, image, saturation) < sat_max):
            removed += 1
            continue
        kept.append(c)
    return kept, removed


def run_pipeline(
    image: np.ndarray,
    params: dict | None = None,
    tolerances: dict | None = None,
) -> PipelineResult:
    """Run the full detection pipeline on a BGR image."""
    start = time.perf_counter()

    params = _merge_params(params)
    tolerances = _merge_tolerances(tolerances)

    # --- 1-2. Resize (preserve aspect ratio) ------------------------------
    from config import get_config

    max_dim = int(params.get("max_dim", get_config().MAX_IMAGE_DIM))
    resized, scale = pp.resize_image(image, max_dim)

    # --- 3-4. Grayscale + blur -------------------------------------------
    gray = pp.to_grayscale(resized)
    blurred = pp.apply_gaussian_blur(gray, params.get("blur_kernel", 5))

    # --- 5-7. Threshold / morphology / edges -----------------------------
    stages = pp.build_binary_mask(blurred, params, color_image=resized)
    threshold_img, mask, edges = stages["threshold"], stages["mask"], stages["edges"]
    foreground_fraction = pp.foreground_fraction(mask)

    # --- 8. Contour extraction (+ optional watershed split) --------------
    min_area = float(params.get("min_area", 300))
    max_shapes = int(params.get("max_shapes", 60))

    if params.get("separate_touching", False):
        regions = cd.watershed_split(mask)
        source_masks = regions if regions else [mask]
    else:
        source_masks = [mask]

    contours: list[np.ndarray] = []
    contour_stats: dict = {}
    for m in source_masks:
        contours.extend(
            cd.find_contours(m, min_area=min_area, max_shapes=max_shapes,
                             stats=contour_stats)
        )

    # --- 12. Filter duplicates / nested / noise contours -----------------
    before_dedup = len(contours)
    contours = cd.deduplicate_contours(contours)

    # --- 12b. Drop tiny colourless blobs (caption text, specks) ----------
    labels_removed = 0
    if params.get("suppress_labels", False):
        contours, labels_removed = _suppress_labels(contours, resized, params)

    logger.info(
        "pipeline contours: found=%d, frame_removed=%d, labels_removed=%d, "
        "after_dedup=%d",
        contour_stats.get("raw", before_dedup),
        contour_stats.get("frame_removed", 0),
        labels_removed,
        len(contours),
    )

    # --- 9-11. Descriptors + classification ------------------------------
    detections = []
    for contour in contours:
        desc = mt.compute_descriptors(
            contour, approx_epsilon_pct=float(params.get("approx_epsilon", 2.0))
        )
        desc["_contour"] = contour
        result = classify(desc, tolerances)

        cents = mt.contour_centroid(contour)
        detections.append(
            {
                "id": 0,  # assigned after sorting
                "label": result["label"],
                "confidence": result["confidence"],
                "reason": result["reason"],
                "area": desc["area"],
                "perimeter": desc["perimeter"],
                "bbox": desc["bbox"],
                "centroid": cents,
                "aspect_ratio": desc["aspect_ratio"],
                "circularity": desc["circularity"],
                "solidity": desc["solidity"],
                "vertices": desc["vertices"],
                "contour": contour,
                "_scale": scale,
            }
        )

    # Sort largest-first and assign stable ids.
    detections.sort(key=lambda d: d["area"], reverse=True)
    for i, det in enumerate(detections, start=1):
        det["id"] = i

    # --- 13. Annotation ---------------------------------------------------
    contour_overlay = ann.draw_contour_overlay(resized, contours)
    annotated = ann.draw_detections(
        resized, detections, show_area=params.get("show_area", False)
    )

    # --- 14. Summary ------------------------------------------------------
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    by_class = {label: 0 for label in ALL_LABELS}
    for det in detections:
        by_class[det["label"]] = by_class.get(det["label"], 0) + 1
    by_class = {k: v for k, v in by_class.items() if v > 0}

    mean_conf = (
        float(np.mean([d["confidence"] for d in detections])) if detections else 0.0
    )
    orig_h, orig_w = image.shape[:2]
    proc_h, proc_w = resized.shape[:2]

    summary = {
        "total": len(detections),
        "by_class": by_class,
        "processing_time_ms": round(elapsed_ms, 2),
        "original_size": [int(orig_w), int(orig_h)],
        "processed_size": [int(proc_w), int(proc_h)],
        "scale": round(float(scale), 4),
        "mean_confidence": round(mean_conf, 3),
        "segmentation": str(params.get("segmentation", "grayscale")),
        "foreground_fraction": round(float(foreground_fraction), 4),
        "contours": {
            "found": int(contour_stats.get("raw", before_dedup)),
            "above_min_area": int(contour_stats.get("after_min_area", 0)),
            "frame_removed": int(contour_stats.get("frame_removed", 0)),
            "labels_removed": int(labels_removed),
            "after_dedup": int(len(contours)),
        },
        "parameters": {k: v for k, v in params.items() if k != "max_dim"},
    }

    images = {
        # Keep the untouched original (full resolution) for faithful downloads.
        "original": image,
        "grayscale": gray,
        "blurred": blurred,
        "threshold": threshold_img,
        "morphology": mask,
        "canny": edges,
        "contours": contour_overlay,
        "annotated": annotated,
    }

    if params.get("save_debug_frames", False):
        _write_debug_frames(images, summary)

    return PipelineResult(
        images=images,
        mask=mask,
        detections=detections,
        summary=summary,
        scale=scale,
    )


def _write_debug_frames(images: dict, summary: dict) -> None:
    """Persist every pipeline stage to disk for offline inspection."""
    from config import get_config

    debug_dir = get_config().DEBUG_DIR
    debug_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for key, img in images.items():
        if img is None:
            continue
        cv2.imwrite(str(debug_dir / f"{stamp}_{key}.png"), img)
    (debug_dir / f"{stamp}_counts.txt").write_text(
        "contour stage counts:\n"
        + "\n".join(f"  {k}: {v}" for k, v in summary["contours"].items())
        + f"\n  detections: {summary['total']}"
        + f"\n  by_class: {summary['by_class']}"
        + f"\n  segmentation: {summary.get('segmentation')}"
        + f"\n  foreground_fraction: {summary.get('foreground_fraction')}\n",
        encoding="utf-8",
    )
    logger.info("Debug frames written to %s (prefix %s)", debug_dir, stamp)

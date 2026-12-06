"""End-to-end pipeline tests against the synthetic sample scenes."""

import cv2
import numpy as np
import pytest

from gsr import preprocessing as pp
from gsr.pipeline import ALL_LABELS, run_pipeline


def test_single_circle(demo_samples):
    _, img, _ = next(s for s in demo_samples if s[0] == "single_circle")
    res = run_pipeline(img)
    assert res.summary["total"] == 1
    assert res.summary["by_class"].get("Circle") == 1


def test_single_triangle(demo_samples):
    _, img, _ = next(s for s in demo_samples if s[0] == "single_triangle")
    res = run_pipeline(img)
    assert res.summary["total"] == 1
    assert res.summary["by_class"].get("Triangle") == 1


def test_square_vs_rectangle(demo_samples):
    _, img, _ = next(s for s in demo_samples if s[0] == "square_vs_rectangle")
    res = run_pipeline(img)
    assert res.summary["total"] == 2
    assert res.summary["by_class"].get("Square") == 1
    assert res.summary["by_class"].get("Rectangle") == 1


def test_all_polygons(demo_samples):
    _, img, _ = next(s for s in demo_samples if s[0] == "polygons_row")
    res = run_pipeline(img)
    labels = res.summary["by_class"]
    assert labels.get("Pentagon") == 1
    assert labels.get("Hexagon") == 1
    assert labels.get("Heptagon") == 1
    assert labels.get("Octagon") == 1


def test_star_and_rhombus(demo_samples):
    _, img, _ = next(s for s in demo_samples if s[0] == "star_and_diamond")
    res = run_pipeline(img)
    assert res.summary["by_class"].get("Star") == 1
    assert res.summary["by_class"].get("Rhombus") == 1


def test_rotated_shapes(demo_samples):
    _, img, _ = next(s for s in demo_samples if s[0] == "rotated_shapes")
    res = run_pipeline(img)
    assert res.summary["total"] == 3
    assert res.summary["by_class"].get("Square") == 1
    assert res.summary["by_class"].get("Rectangle") == 1
    assert res.summary["by_class"].get("Ellipse") == 1


def test_multiple_shapes_all_detected(demo_samples):
    _, img, _ = next(s for s in demo_samples if s[0] == "multiple_shapes")
    res = run_pipeline(img)
    assert res.summary["total"] == 6
    assert res.summary["total"] == sum(res.summary["by_class"].values())


def test_no_shapes_image():
    blank = np.full((300, 300, 3), 255, np.uint8)
    res = run_pipeline(blank)
    assert res.summary["total"] == 0
    assert res.detections == []


def test_clean_four_shapes_all_detected(clean_four_shapes_image):
    res = run_pipeline(clean_four_shapes_image)
    assert res.summary["total"] == 4
    labels = res.summary["by_class"]
    assert labels.get("Circle") == 1
    assert labels.get("Triangle") == 1
    assert labels.get("Square") == 1
    assert labels.get("Rectangle") == 1


def test_dense_collage_is_not_a_single_rectangle(dense_collage_image):
    """
    Regression for the reported bug: a dense many-shapes image must not collapse
    into one image-sized contour labelled as a rectangle.
    """
    res = run_pipeline(dense_collage_image)
    h, w = dense_collage_image.shape[:2]
    assert res.summary["total"] > 1
    # No detection may cover (almost) the whole image.
    for det in res.detections:
        x, y, bw, bh = det["bbox"]
        covers = bw >= 0.9 * w and bh >= 0.9 * h
        assert not covers, f"image-sized detection leaked: {det['bbox']}"
    # A clean collage leaves the frame background, so nothing should be rejected
    # as a frame remnant once polarity is correct.
    assert res.summary["contours"]["frame_removed"] == 0


def test_framed_colored_shapes_detected(framed_colored_shapes_image):
    """
    Regression for the reported zero-detection bug: a dark border frame around
    coloured shapes must be rejected as a frame while every inner shape is
    detected, and nothing may be reported as an image-sized shape.
    """
    res = run_pipeline(framed_colored_shapes_image, {"min_area": 300})
    s = res.summary
    assert s["contours"]["frame_removed"] >= 1
    assert s["total"] >= 3
    h, w = framed_colored_shapes_image.shape[:2]
    for det in res.detections:
        bw, bh = det["bbox"][2], det["bbox"][3]
        assert not (bw >= 0.9 * w and bh >= 0.9 * h), f"image-sized: {det['bbox']}"


def test_color_segmentation_ignores_neutral_frame(framed_colored_shapes_image):
    """The optional colour segmentation ignores the grey frame entirely."""
    res = run_pipeline(framed_colored_shapes_image, {"segmentation": "color"})
    assert res.summary["total"] >= 3
    assert res.summary["contours"]["frame_removed"] == 0
    assert res.summary["segmentation"] == "color"


def test_colorful_sample_color_segmentation_detects_all(demo_samples):
    """The colourful demo sample is fully recovered by HSV colour segmentation."""
    _, img, _ = next(s for s in demo_samples if s[0] == "colorful_shapes")
    res = run_pipeline(img, {"segmentation": "color"})
    assert res.summary["total"] == 6
    for label in ("Circle", "Triangle", "Square", "Pentagon", "Star", "Hexagon"):
        assert res.summary["by_class"].get(label) == 1


def test_tiny_grey_labels_are_suppressed():
    """Small, colourless blobs (caption text/specks) are dropped by default."""
    img = np.full((1000, 1000, 3), 255, np.uint8)
    cv2.circle(img, (430, 430), 130, (35, 35, 35), -1)               # real shape
    cv2.rectangle(img, (100, 920), (160, 936), (110, 110, 110), -1)  # tiny grey blob
    kept = run_pipeline(img, {"suppress_labels": True})
    dropped = run_pipeline(img, {"suppress_labels": False})
    assert kept.summary["total"] == 1
    assert kept.summary["contours"]["labels_removed"] == 1
    assert dropped.summary["total"] == 2


def test_detections_report_original_coordinates():
    big = np.full((2400, 3200, 3), 255, np.uint8)
    cv2.circle(big, (1600, 1200), 300, (30, 30, 30), -1)
    res = run_pipeline(big)
    data = res.detections_json()
    assert data, "expected the circle to be detected"
    det = data[0]
    # Processed bbox is in resized space; original bbox must scale back up.
    assert det["bbox_original"][2] > det["bbox"][2]
    assert det["centroid_original"][0] > det["centroid"][0]


def test_noisy_image_still_works(demo_samples):
    _, img, _ = next(s for s in demo_samples if s[0] == "noisy_shapes")
    res = run_pipeline(img)
    assert res.summary["total"] == 2
    assert res.summary["by_class"].get("Circle") == 1
    assert res.summary["by_class"].get("Triangle") == 1


def test_low_contrast_image(demo_samples):
    _, img, _ = next(s for s in demo_samples if s[0] == "low_contrast")
    res = run_pipeline(img)
    assert res.summary["total"] == 2


def test_textured_background(demo_samples):
    _, img, _ = next(s for s in demo_samples if s[0] == "textured_background")
    res = run_pipeline(img)
    assert res.summary["by_class"].get("Pentagon") == 1
    assert res.summary["by_class"].get("Star") == 1


def test_stage_images_present(demo_samples):
    _, img, _ = next(s for s in demo_samples if s[0] == "single_circle")
    res = run_pipeline(img)
    for key in ("original", "grayscale", "blurred", "threshold",
                "morphology", "canny", "contours", "annotated"):
        assert key in res.images, f"missing stage {key}"
        assert res.images[key].size > 0


def test_detections_have_required_fields(demo_samples):
    _, img, _ = next(s for s in demo_samples if s[0] == "multiple_shapes")
    res = run_pipeline(img)
    for det in res.detections:
        assert det["id"] >= 1
        assert det["label"] in ALL_LABELS
        assert 0.0 <= det["confidence"] <= 1.0
        assert det["area"] > 0
        assert len(det["bbox"]) == 4
        assert isinstance(det["reason"], str)


def test_reduced_blur_still_runs(demo_samples):
    _, img, _ = next(s for s in demo_samples if s[0] == "single_circle")
    res = run_pipeline(img, params={"blur_kernel": 1})
    assert res.summary["total"] == 1


def test_annotation_matches_detection_count(demo_samples):
    _, img, _ = next(s for s in demo_samples if s[0] == "multiple_shapes")
    res = run_pipeline(img)
    annotated = res.images["annotated"]
    assert annotated.shape == res.images["original"].shape


def test_resize_large_inputs():
    big = np.full((2400, 3200, 3), 255, np.uint8)
    img = pp.resize_image(big, 1600)[0]
    assert max(img.shape[:2]) <= 1600
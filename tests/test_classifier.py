"""Tests for the rule-based shape classifier and descriptor computation."""

import cv2
import numpy as np
import pytest

from gsr import metrics as mt
from gsr import preprocessing as pp
from gsr.shape_classifier import classify


@pytest.fixture(scope="module")
def tolerances():
    from config import get_config
    return get_config().DEFAULT_TOLERANCES


def classify_single(image, tolerances):
    """Extract the largest contour of an image and classify it."""
    gray = pp.to_grayscale(image)
    blur = pp.apply_gaussian_blur(gray, 5)
    binary = pp.apply_threshold(blur, method="otsu")
    binary = pp.apply_morphology(binary, 3, do_close=True)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None
    contour = max(contours, key=cv2.contourArea)
    desc = mt.compute_descriptors(contour, approx_epsilon_pct=2.0)
    desc["_contour"] = contour
    return classify(desc, tolerances), desc


def _canvas(w, h):
    return np.full((h, w, 3), 255, np.uint8)


SINGLE_SHAPES = [
    "Circle", "Ellipse", "Triangle", "Square", "Rectangle",
    "Pentagon", "Hexagon", "Heptagon", "Octagon", "Star",
    "Diamond", "Trapezoid", "Parallelogram",
]


@pytest.mark.parametrize("label", SINGLE_SHAPES)
def test_clean_single_shapes(label, tolerances):
    from gsr import sample_generator as sg

    img = _canvas(420, 360)
    sg.draw_shape(img, label, (210, 180), 100)
    result, _ = classify_single(img, tolerances)

    expected = {  # diamond generator produces a real rhombus
        "Diamond": "Rhombus",
    }.get(label, label)
    assert result is not None, f"{label} produced no contour"
    assert result["label"] == expected, \
        f"{label}: got {result['label']} ({result['reason']})"


def test_rotated_square_is_square(tolerances):
    from gsr import sample_generator as sg

    img = _canvas(420, 360)
    sg.draw_shape(img, "Square", (210, 180), 100, angle=33)
    result, _ = classify_single(img, tolerances)
    assert result["label"] == "Square"


def test_rotated_rectangle_is_rectangle(tolerances):
    from gsr import sample_generator as sg

    img = _canvas(460, 360)
    sg.draw_shape(img, "Rectangle", (230, 180), 110, angle=30)
    result, _ = classify_single(img, tolerances)
    assert result["label"] == "Rectangle"


def test_square_not_rectangle_side_ratio(tolerances):
    """A square must not be at two different aspect ratios."""
    from gsr import sample_generator as sg

    img = _canvas(420, 360)
    sg.draw_shape(img, "Square", (210, 180), 100)
    result, desc = classify_single(img, tolerances)
    assert desc["aspect_ratio"] < 1.3
    assert result["label"] == "Square"


def test_no_shapes_returns_none(tolerances):
    result, _ = classify_single(np.full((200, 200, 3), 255, np.uint8), tolerances)
    assert result is None


def test_circle_and_ellipse_differ(tolerances):
    from gsr import sample_generator as sg

    circle_img = _canvas(420, 360)
    sg.draw_shape(circle_img, "Circle", (210, 180), 100)
    ellipse_img = _canvas(420, 360)
    sg.draw_shape(ellipse_img, "Ellipse", (210, 180), 100)

    circle_res, _ = classify_single(circle_img, tolerances)
    ellipse_res, _ = classify_single(ellipse_img, tolerances)
    assert circle_res["label"] == "Circle"
    assert ellipse_res["label"] == "Ellipse"


def test_star_uses_concavity(tolerances):
    """Star detection relies on convexity defects, not just vertex count."""
    from gsr import sample_generator as sg

    img = _canvas(420, 360)
    sg.draw_shape(img, "Star", (210, 180), 100)
    result, desc = classify_single(img, tolerances)
    assert desc["defect_count"] >= 3
    assert desc["solidity"] < 0.80
    assert result["label"] == "Star"


def test_irregular_polygon_is_not_fabricated(tolerances):
    """A random blob should not be forced into a confident class."""
    rng = np.random.default_rng(5)
    blob = rng.integers(0, 35, (40, 2)).astype(np.float32)
    blob[:, 0] += 120
    blob[:, 1] += 60
    img = np.full((240, 360, 3), 255, np.uint8)
    cv2.fillPoly(img, [blob.astype(np.int32)], (35, 35, 35))
    result, _ = classify_single(img, tolerances)
    assert result["label"] in ("Irregular Polygon", "Unknown")


def test_descriptors_are_sane(circle_image):
    gray = pp.to_grayscale(circle_image)
    binary = pp.apply_threshold(gray, method="otsu")
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    desc = mt.compute_descriptors(max(contours, key=cv2.contourArea))
    assert desc["area"] > 0
    assert desc["perimeter"] > 0
    assert 0 < desc["circularity"] <= 1.0
    assert desc["aspect_ratio"] >= 1.0
    assert 0 < desc["solidity"] <= 1.0
    assert desc["vertices"] >= 3
    assert desc["extent"] > 0
"""Shared fixtures for the GSR test suite."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

# Make the project importable from anywhere.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app as app_module  # noqa: E402
from gsr import sample_generator  # noqa: E402


@pytest.fixture(scope="session")
def client():
    """A Flask test client for API tests."""
    application = app_module.create_app()
    application.config["TESTING"] = True
    with application.test_client() as test_client:
        yield test_client


@pytest.fixture(scope="session")
def demo_samples():
    """The curated sample scenes with known ground truth."""
    return sample_generator.build_demo_samples()


@pytest.fixture()
def circle_image():
    """A clean synthetic single circle."""
    img = np.full((300, 300, 3), 255, np.uint8)
    sample_generator.draw_shape(img, "Circle", (150, 150), 90)
    return img


@pytest.fixture()
def clean_four_shapes_image():
    """A clean image with a circle, triangle, square and rectangle, well apart."""
    img = np.full((400, 600, 3), 255, np.uint8)
    sample_generator.draw_shape(img, "Circle", (140, 110), 75)
    sample_generator.draw_shape(img, "Triangle", (450, 110), 80)
    sample_generator.draw_shape(img, "Square", (140, 300), 70)
    sample_generator.draw_shape(img, "Rectangle", (450, 300), 70)
    return img


@pytest.fixture()
def dense_collage_image():
    """
    A dense "many shapes" sheet whose foreground covers roughly half the frame.
    This is the case the old area-ratio polarity heuristic got wrong: the bright
    page was kept as foreground, collapsing everything into one image-sized
    rectangle.
    """
    img = np.full((640, 640, 3), 245, np.uint8)
    placements = [
        ("Circle", (90, 90), 70), ("Ellipse", (230, 90), 90),
        ("Triangle", (400, 80), 90), ("Square", (560, 90), 85),
        ("Pentagon", (240, 250), 85), ("Hexagon", (400, 250), 85),
        ("Heptagon", (560, 250), 85), ("Octagon", (90, 410), 85),
        ("Star", (240, 430), 90), ("Rhombus", (420, 430), 90),
        ("Trapezoid", (560, 430), 85), ("Parallelogram", (150, 570), 85),
        ("Circle", (340, 580), 80), ("Rectangle", (520, 580), 50),
    ]
    for label, center, size in placements:
        sample_generator.draw_shape(img, label, center, size)
    return img


@pytest.fixture()
def framed_colored_shapes_image():
    """
    A light page wrapped in a dark border frame, with coloured shapes inside.

    Regression scene for the reported zero-detection bug: Otsu sees a white
    interior (>50% of pixels) so polarity is inverted; the dark frame then
    becomes a foreground ring that hugs every image edge and the real shapes sit
    inside its hole. `RETR_EXTERNAL` returned only the ring (dropped as a frame),
    so nothing was detected.
    """
    img = np.full((420, 420, 3), 225, np.uint8)
    cv2.rectangle(img, (0, 0), (419, 419), (30, 30, 30), 10)  # dark border frame
    sample_generator.draw_shape(img, "Circle", (130, 135), 55, color=(40, 40, 200))
    sample_generator.draw_shape(img, "Square", (295, 135), 50, color=(40, 180, 40))
    sample_generator.draw_shape(img, "Triangle", (210, 305), 60, color=(200, 60, 40))
    return img


def image_bytes(image: np.ndarray, ext: str = "png") -> bytes:
    """Encode an image into bytes for upload tests."""
    ok, buffer = cv2.imencode("." + ext, image)
    assert ok
    return buffer.tobytes()
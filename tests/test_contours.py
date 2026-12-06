"""Tests for contour extraction, de-duplication and watershed splitting."""

import cv2
import numpy as np
import pytest

from gsr import contour_detection as cd


def _mask_with_circles(count, radius=20, spacing=55, width=720):
    mask = np.zeros((140, width), np.uint8)
    for i in range(count):
        cv2.circle(mask, (30 + i * spacing, 70), radius, 255, -1)
    return mask


def test_find_contours_counts_shapes():
    mask = _mask_with_circles(3)
    contours = cd.find_contours(mask, min_area=10)
    assert len(contours) == 3


def test_min_area_filter():
    mask = _mask_with_circles(2, radius=30, spacing=150)
    mask_small = np.zeros_like(mask)
    cv2.circle(mask_small, (100, 70), 4, 255, -1)
    combined = cv2.bitwise_or(mask, mask_small)
    contours = cd.find_contours(combined, min_area=500)
    assert len(contours) == 2


def test_max_shapes_cap():
    mask = _mask_with_circles(12)
    contours = cd.find_contours(mask, min_area=10, max_shapes=5)
    assert len(contours) == 5


def test_deduplicate_removes_nested():
    outer = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], dtype=np.int32).reshape(-1, 1, 2)
    inner = np.array([[30, 30], [70, 30], [70, 70], [30, 70]], dtype=np.int32).reshape(-1, 1, 2)
    kept = cd.deduplicate_contours([outer, inner])
    assert len(kept) == 1
    assert cv2.contourArea(kept[0]) == pytest.approx(10000.0)


def test_deduplicate_keeps_separate_shapes():
    a = np.array([[0, 0], [50, 0], [50, 50], [0, 50]], dtype=np.int32).reshape(-1, 1, 2)
    b = np.array([[200, 0], [250, 0], [250, 50], [200, 50]], dtype=np.int32).reshape(-1, 1, 2)
    assert len(cd.deduplicate_contours([a, b])) == 2


def test_frame_hugging_contour_is_rejected():
    """
    Regression: a page/background remnant that fills the image and hugs its
    border must not be returned as a shape.
    """
    mask = np.full((300, 300), 255, np.uint8)  # the whole image as one blob
    assert cd.find_contours(mask, min_area=300) == []


def test_large_inset_shape_is_not_rejected():
    """A legitimate large shape that does not hug the border must survive."""
    mask = np.zeros((300, 300), np.uint8)
    cv2.rectangle(mask, (10, 10), (289, 289), 255, -1)  # big square, 10px margin
    contours = cd.find_contours(mask, min_area=300)
    assert len(contours) == 1


def test_is_image_frame_detects_full_page():
    frame = np.array([[[0, 0]], [[299, 0]], [[299, 299]], [[0, 299]]],
                     dtype=np.int32)
    is_frame, reason = cd.is_image_frame(frame, (300, 300))
    assert is_frame is True
    assert "frame" in reason


def test_shapes_inside_border_frame_are_recovered():
    """
    A border ring hugging the image edges must be dropped as a frame, while the
    shapes living inside the ring's hole must still be returned. This is the
    regression for the zero-detection chart bug (RETR_EXTERNAL saw only the ring).
    """
    mask = np.zeros((320, 320), np.uint8)
    cv2.rectangle(mask, (4, 4), (315, 315), 255, 6)  # frame ring hugging edges
    for cx, cy in [(110, 110), (210, 140), (150, 220)]:
        cv2.circle(mask, (cx, cy), 26, 255, -1)
    contours = cd.find_contours(mask, min_area=300)
    assert len(contours) == 3


def test_shape_inside_a_ring_is_recovered():
    """
    Hierarchy-aware extraction must find a shape enclosed by a ring that is NOT
    a page frame. RETR_EXTERNAL would have returned only the ring and lost the
    inner shape as a separate component.
    """
    mask = np.zeros((300, 300), np.uint8)
    cv2.rectangle(mask, (40, 40), (260, 260), 255, 8)  # ring well inside
    cv2.circle(mask, (150, 150), 30, 255, -1)          # shape in the hole
    contours = cd.find_contours(mask, min_area=300)
    assert len(contours) == 2
    areas = sorted(cv2.contourArea(c) for c in contours)
    assert areas[0] == pytest.approx(3.14159 * 30 * 30, rel=0.1)


def test_watershed_split_everything_when_convex_enough():
    # Two overlapping circles: their union touches, watershed should split them.
    mask = np.zeros((200, 300), np.uint8)
    cv2.circle(mask, (100, 100), 45, 255, -1)
    cv2.circle(mask, (165, 100), 45, 255, -1)
    regions = cd.watershed_split(mask)
    # Might be 2 or more (over-splitting is possible) but must be > 1.
    assert len(regions) >= 2


def test_watershed_keeps_single_blob_unsplit():
    mask = np.zeros((200, 300), np.uint8)
    cv2.circle(mask, (130, 100), 40, 255, -1)
    regions = cd.watershed_split(mask)
    assert len(regions) == 1


def test_watershed_empty_mask_returns_empty():
    assert cd.watershed_split(np.zeros((50, 50), np.uint8)) == []


def test_watershed_nonzero_input():
    mask = np.zeros((100, 100), np.uint8)
    cv2.circle(mask, (50, 50), 30, 255, -1)
    regions = cd.watershed_split(mask)
    assert len(regions) >= 1
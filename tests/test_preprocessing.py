"""Tests for the preprocessing module."""

import cv2
import numpy as np
import pytest

from gsr import preprocessing as pp


def test_load_image_from_bytes_invalid():
    with pytest.raises(ValueError):
        pp.load_image_from_bytes(b"not an image at all")


def test_load_image_from_bytes_empty():
    with pytest.raises(ValueError):
        pp.load_image_from_bytes(b"")


def test_load_image_from_bytes_valid(circle_image):
    ok, buffer = cv2.imencode(".png", circle_image)
    img = pp.load_image_from_bytes(buffer.tobytes())
    assert img.ndim == 3
    assert img.dtype == np.uint8


def test_resize_preserves_aspect_ratio():
    img = np.zeros((600, 300, 3), np.uint8)  # 300px wide, 600px tall
    resized, scale = pp.resize_image(img, 150)
    assert resized.shape[0] == 150
    assert resized.shape[1] == 75
    assert scale == pytest.approx(0.25)


def test_resize_small_image_unchanged():
    img = np.zeros((100, 100, 3), np.uint8)
    resized, scale = pp.resize_image(img, 200)
    assert resized.shape == img.shape
    assert scale == 1.0


def test_grayscale_is_single_channel(circle_image):
    gray = pp.to_grayscale(circle_image)
    assert gray.ndim == 2
    assert gray.dtype == np.uint8


def test_blur_odd_kernel():
    gray = np.zeros((100, 100), np.uint8)
    assert pp.apply_gaussian_blur(gray, 4).shape == gray.shape
    assert pp.apply_gaussian_blur(gray, 7).shape == gray.shape
    assert pp.apply_gaussian_blur(gray, 0).shape == gray.shape


def test_threshold_methods(circle_image):
    gray = pp.to_grayscale(circle_image)
    for method in ("otsu", "adaptive", "manual"):
        binary = pp.apply_threshold(gray, method=method, manual_threshold=100)
        assert set(np.unique(binary)).issubset({0, 255})


def test_polarity_correction_dark_shape_on_white():
    """Dark shape on white: foreground must become the white blob."""
    img = np.full((200, 200, 3), 255, np.uint8)
    cv2.circle(img, (100, 100), 60, (30, 30, 30), -1)
    gray = pp.to_grayscale(img)
    binary = pp.apply_threshold(gray, method="otsu")
    # Shape blob must be foreground (white) and smaller than half the image.
    fg = cv2.countNonZero(binary)
    assert 0 < fg < binary.size / 2


def test_manual_invert_flips_polarity():
    img = np.full((200, 200), 200, np.uint8)
    cv2.circle(img, (100, 100), 50, 30, -1)
    normal = pp.fix_polarity(img, invert=False, auto=False)
    flipped = pp.fix_polarity(img, invert=True)
    assert np.array_equal(normal, cv2.bitwise_not(flipped))


def test_polarity_uses_border_when_area_is_ambiguous():
    """
    Regression: a page that is *just over / just under* half the frame must be
    judged by the image border, not by the global area ratio. Here the white
    region covers 60% and reaches the top edge -> it is the background, so the
    bright border must be flipped to black.
    """
    binary = np.zeros((100, 100), np.uint8)
    binary[:60, :] = 255  # 60% white, white touches the top border
    out = pp.fix_polarity(binary, auto=True)
    assert out[0, :].max() == 0        # border flipped to background
    assert out[-1, :].max() == 255     # the shape became foreground


def test_polarity_keeps_dark_background():
    """Light shapes on a dark background must not be inverted."""
    binary = np.zeros((100, 100), np.uint8)
    binary[40:60, 40:60] = 255  # small bright shape, dark border
    out = pp.fix_polarity(binary, auto=True)
    assert out[50, 50] == 255
    assert out[0, 0] == 0


def test_morphology_open_close(circle_image):
    gray = pp.to_grayscale(circle_image)
    binary = pp.apply_threshold(gray, method="otsu")
    out = pp.apply_morphology(binary, kernel_size=3, do_open=True, do_close=True)
    assert out.shape == binary.shape
    assert pp.apply_morphology(binary, 0).shape == binary.shape


def test_canny_returns_edges(circle_image):
    gray = pp.to_grayscale(circle_image)
    edges = pp.apply_canny(gray, 50, 150)
    assert edges.shape == gray.shape
    assert np.count_nonzero(edges) > 0


def test_build_color_mask_keeps_only_saturated_pixels():
    img = np.full((200, 200, 3), 255, np.uint8)
    cv2.circle(img, (70, 100), 40, (40, 40, 200), -1)     # red circle (coloured)
    cv2.circle(img, (150, 100), 40, (110, 110, 110), -1)  # grey circle (neutral)
    stages = pp.build_color_mask(img, {"color_sat_min": 60, "color_val_min": 40})
    mask = stages["mask"]
    # The red circle is inside the mask, the grey one is not.
    assert np.count_nonzero(mask[100, 40:110]) > 0   # red row has saturated px
    assert np.count_nonzero(mask[100, 150:170]) == 0  # grey row excluded
    assert set(np.unique(mask)).issubset({0, 255})


def test_color_segmentation_via_build_binary_mask():
    img = np.full((200, 200, 3), 255, np.uint8)
    cv2.circle(img, (100, 100), 45, (30, 140, 30), -1)
    gray = pp.to_grayscale(img)
    stages = pp.build_binary_mask(
        gray, {"segmentation": "color"}, color_image=img
    )
    assert stages["mask"].shape == gray.shape


def test_color_segmentation_requires_color_image():
    gray = np.full((50, 50), 255, np.uint8)
    with pytest.raises(ValueError):
        pp.build_binary_mask(gray, {"segmentation": "color"})


def test_foreground_fraction():
    binary = np.zeros((100, 100), np.uint8)
    binary[:50, :] = 255
    assert pp.foreground_fraction(binary) == pytest.approx(0.5)
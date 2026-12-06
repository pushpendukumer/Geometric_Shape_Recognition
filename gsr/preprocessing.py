"""
Image preprocessing for the GSR pipeline.

Stages implemented here (in pipeline order):
    1. load / validate
    2. resize (preserve aspect ratio)
    3. BGR -> grayscale
    4. Gaussian blur
    5. threshold (Otsu / Adaptive / Manual, invertible)
    6. morphological open / close
    7. Canny edge detection

Every function is deliberately small and documented so a beginner can follow
exactly what happens to the pixels.
"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

from .utils import is_readable_image, to_bgr

# ---------------------------------------------------------------------------
# 1. Loading & validation
# ---------------------------------------------------------------------------
def load_image_from_bytes(data: bytes) -> np.ndarray:
    """
    Decode raw file bytes into a BGR image.

    Raises ValueError when the bytes are not a readable image, which lets the
    API return a clean 400 error instead of crashing.
    """
    if not data:
        raise ValueError("Empty file")
    buffer = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if not is_readable_image(image):
        raise ValueError("File is not a valid or readable image")
    return image


def load_image_from_path(path: str) -> np.ndarray:
    """Load an image from disk as BGR, raising ValueError on failure."""
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if not is_readable_image(image):
        raise ValueError(f"Could not read image: {path}")
    return image


# ---------------------------------------------------------------------------
# 2. Resize
# ---------------------------------------------------------------------------
def resize_image(image: np.ndarray, max_dim: int = 1600) -> Tuple[np.ndarray, float]:
    """
    Downscale an image so its longest side is at most `max_dim`.

    Aspect ratio is preserved. Returns the (possibly new) image and the scale
    factor actually applied (1.0 means unchanged). Coordinates measured on the
    resized image must be divided by this scale to map back to the original.
    """
    if max_dim <= 0:
        return image, 1.0
    h, w = image.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return image, 1.0
    scale = max_dim / float(longest)
    new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    resized = cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)
    return resized, scale


# ---------------------------------------------------------------------------
# 3. Grayscale
# ---------------------------------------------------------------------------
def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a BGR image to a single-channel 8-bit grayscale image."""
    image = to_bgr(image)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


# ---------------------------------------------------------------------------
# 4. Gaussian blur
# ---------------------------------------------------------------------------
def _odd(kernel: int) -> int:
    """Force a kernel size to be a positive odd integer (OpenCV requirement)."""
    kernel = int(round(kernel))
    if kernel < 1:
        return 0
    if kernel % 2 == 0:
        kernel += 1
    return kernel


def apply_gaussian_blur(gray: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """Smooth the image to reduce sensor noise and fine texture."""
    k = _odd(kernel_size)
    if k <= 1:
        return gray.copy()
    return cv2.GaussianBlur(gray, (k, k), 0)


# ---------------------------------------------------------------------------
# 5. Thresholding
# ---------------------------------------------------------------------------
def _foreground_fraction(binary: np.ndarray) -> float:
    """Fraction of pixels that are foreground (non-zero)."""
    return cv2.countNonZero(binary) / float(binary.size or 1)


def foreground_fraction(binary: np.ndarray) -> float:
    """Public wrapper: fraction of pixels that are foreground (non-zero)."""
    return _foreground_fraction(binary)


def _border_foreground_fraction(binary: np.ndarray, band: int | None = None) -> float:
    """
    Fraction of the image *frame* (a thin band along all four edges) that is
    foreground. The image frame almost always samples the background, so this
    is a far more reliable polarity cue than the global area ratio.
    """
    h, w = binary.shape[:2]
    if band is None:
        band = max(2, min(8, h // 10, w // 10))
    band = max(1, min(band, h // 2, w // 2))
    frame = np.concatenate([
        binary[0:band, :].ravel(),
        binary[h - band:h, :].ravel(),
        binary[:, 0:band].ravel(),
        binary[:, w - band:w].ravel(),
    ])
    return float(np.mean(frame > 0)) if frame.size else 0.0


def fix_polarity(
    binary: np.ndarray, invert: bool = False, auto: bool = True
) -> np.ndarray:
    """
    Make sure the *shapes of interest* are the white (foreground) pixels.

    Dark shapes on a light page binarise so the whole page becomes the white
    foreground. We detect this from two independent cues and flip when either
    says the current white pixels are the background:

    * the image **frame** is mostly white (the page/background reaches the
      edges) -- the primary cue, and robust even when the shapes cover most of
      the image; and
    * the foreground covers more than half the image (fallback for images whose
      content touches the frame).

    A manual ``invert=True`` always flips, and ``auto=False`` disables the
    heuristic. Using the border first is what keeps dense "many shapes" images
    from collapsing into a single page-sized rectangle.
    """
    if invert:
        return cv2.bitwise_not(binary)
    if auto:
        border_fg = _border_foreground_fraction(binary)
        area_fg = _foreground_fraction(binary)
        if border_fg > 0.5 or area_fg > 0.5:
            return cv2.bitwise_not(binary)
    return binary


def apply_threshold(
    gray: np.ndarray,
    method: str = "otsu",
    manual_threshold: int = 127,
    invert: bool = False,
    block_size: int = 35,
    c_constant: int = 5,
    auto_invert: bool = True,
) -> np.ndarray:
    """
    Binarise a grayscale image.

    method:
        - "otsu"     : automatic global threshold chosen by Otsu's method.
        - "adaptive" : local threshold, good for uneven illumination.
        - "manual"   : fixed threshold supplied by the user.
    invert:
        When True the foreground/background polarity is swapped.
    auto_invert:
        When True the polarity is corrected automatically so shapes become the
        white foreground (see `fix_polarity`).
    """
    method = (method or "otsu").lower()

    if method == "manual":
        _, binary = cv2.threshold(
            gray, int(manual_threshold), 255, cv2.THRESH_BINARY
        )
    elif method == "adaptive":
        block = _odd(block_size)
        if block <= 1:
            block = 35
        binary = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            block,
            int(c_constant),
        )
    else:  # default -> Otsu
        _, binary = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

    return fix_polarity(binary, invert=invert, auto=auto_invert)


# ---------------------------------------------------------------------------
# 6. Morphology
# ---------------------------------------------------------------------------
def apply_morphology(
    binary: np.ndarray,
    kernel_size: int = 3,
    do_open: bool = False,
    do_close: bool = True,
) -> np.ndarray:
    """
    Remove speckle noise (opening) and repair small gaps (closing).

    A kernel size of 0 disables morphology entirely.
    """
    k = _odd(kernel_size)
    if k <= 1:
        return binary.copy()
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    result = binary
    if do_open:
        result = cv2.morphologyEx(result, cv2.MORPH_OPEN, kernel)
    if do_close:
        result = cv2.morphologyEx(result, cv2.MORPH_CLOSE, kernel)
    return result


# ---------------------------------------------------------------------------
# 7. Canny edges
# ---------------------------------------------------------------------------
def apply_canny(
    gray: np.ndarray, low: int = 50, high: int = 150
) -> np.ndarray:
    """Run Canny edge detection with user-adjustable hysteresis thresholds."""
    low = int(max(0, low))
    high = int(max(low + 1, high))
    return cv2.Canny(gray, low, high)


# ---------------------------------------------------------------------------
# Color-aware segmentation (optional complement to the grayscale pipeline)
# ---------------------------------------------------------------------------
def build_color_mask(image_bgr: np.ndarray, params: dict) -> dict:
    """
    Segment *saturated, coloured* shapes using the HSV colour space.

    This is an **optional** strategy for colourful charts. It isolates strongly
    coloured pixels (high saturation S and enough brightness V) and therefore
    ignores neutral elements such as a black/white page, a grey picture frame
    or grey caption text. It is NOT a replacement for the grayscale pipeline:
    white, black or grey shapes carry little colour information and are missed
    here, which is exactly why the default stays grayscale.

    Returns a dict with the same keys as `build_binary_mask`:
        threshold - raw colour mask (before morphology)
        mask      - colour mask after morphology
        edges     - Canny edge map of the grayscale image (for the DIP panel)
    """
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    sat_min = int(params.get("color_sat_min", 60))
    val_min = int(params.get("color_val_min", 40))
    colored = ((hsv[:, :, 1] >= sat_min) & (hsv[:, :, 2] >= val_min))
    raw = (colored.astype(np.uint8)) * 255

    gray = to_grayscale(image_bgr)
    edges = apply_canny(gray, params.get("canny_low", 50), params.get("canny_high", 150))

    mask = apply_morphology(
        raw,
        kernel_size=params.get("morph_kernel", 3),
        do_open=params.get("morph_open", False),
        do_close=params.get("morph_close", True),
    )
    return {"threshold": raw, "mask": mask, "edges": edges}


def contour_mean_saturation(contour: np.ndarray, image_bgr: np.ndarray,
                            saturation: np.ndarray | None = None) -> float:
    """Mean HSV saturation of the pixels inside a filled contour (0..255)."""
    if image_bgr is None or image_bgr.ndim != 3:
        return 255.0
    if saturation is None:
        saturation = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)[:, :, 1]
    stamp = np.zeros(saturation.shape, np.uint8)
    cv2.drawContours(stamp, [contour], -1, 255, thickness=cv2.FILLED)
    selected = stamp > 0
    if not selected.any():
        return 255.0
    return float(saturation[selected].mean())


# ---------------------------------------------------------------------------
# Convenience: build the binary mask used for contour extraction
# ---------------------------------------------------------------------------
def build_binary_mask(gray: np.ndarray, params: dict,
                      color_image: np.ndarray | None = None) -> dict:
    """
    Produce every binary intermediate used by the pipeline.

    Three strategies are supported through `params`:
        - ``segmentation == "color"``: HSV saturation masking (see
          `build_color_mask`). Best for colourful charts; ignores neutral
          frames and text but misses achromatic shapes.
        - ``use_edge_detection == True``: Canny edges are dilated and filled so
          that edge outlines become solid blobs. Helpful for line drawings.
        - otherwise (default): threshold then morphology -> solid filled
          regions. Best for clean drawings and high-contrast shapes.

    `color_image` (the resized BGR image) is only needed for colour
    segmentation; it is optional so existing callers keep working.

    Returns a dict with:
        threshold - raw binary image (before morphology)
        mask      - final mask handed to contour detection
        edges     - Canny edge map
    """
    edges = apply_canny(
        gray, params.get("canny_low", 50), params.get("canny_high", 150)
    )

    if str(params.get("segmentation", "grayscale")).lower() == "color":
        if color_image is None:
            raise ValueError("Color segmentation requires the colour image.")
        return build_color_mask(color_image, params)

    if params.get("use_edge_detection", False):
        k = _odd(params.get("morph_kernel", 3)) or 3
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k + 2, k + 2))
        binary = cv2.dilate(edges, kernel, iterations=1)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
        # Fill enclosed regions so contour area reflects the whole shape.
        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        mask = np.zeros_like(binary)
        cv2.drawContours(mask, contours, -1, 255, thickness=cv2.FILLED)
        return {"threshold": binary, "mask": mask, "edges": edges}

    binary = apply_threshold(
        gray,
        method=params.get("threshold_method", "otsu"),
        manual_threshold=params.get("manual_threshold", 127),
        invert=params.get("threshold_invert", False),
        block_size=params.get("adaptive_block", 35),
        c_constant=params.get("adaptive_c", 5),
        auto_invert=params.get("auto_invert", True),
    )
    mask = apply_morphology(
        binary,
        kernel_size=params.get("morph_kernel", 3),
        do_open=params.get("morph_open", False),
        do_close=params.get("morph_close", True),
    )
    return {"threshold": binary, "mask": mask, "edges": edges}

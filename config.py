"""
Application configuration for the Geometric Shape Recognition System (GSR).

All tunable, environment-independent settings live here. Values can be
overridden with environment variables so the same code can run in a lab
demo and in a slightly different deployment without edits.
"""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


class Config:
    """Base configuration shared by every environment."""

    # --- Flask core -------------------------------------------------------
    SECRET_KEY = os.environ.get("GSR_SECRET_KEY", "gsr-dev-secret-change-me")
    # Debug MUST stay off for any real deployment. Enabled only when the
    # GSR_DEBUG environment variable is explicitly set to "1".
    DEBUG = os.environ.get("GSR_DEBUG", "0") == "1"

    # --- File locations ---------------------------------------------------
    DATA_DIR = BASE_DIR / "data"
    UPLOAD_DIR = DATA_DIR / "uploads"
    OUTPUT_DIR = DATA_DIR / "outputs"
    DEBUG_DIR = DATA_DIR / "debug"
    SAMPLE_DIR = DATA_DIR / "samples"
    STATIC_SAMPLE_DIR = BASE_DIR / "static" / "samples"
    EVAL_DIR = DATA_DIR / "evaluation"
    EVAL_IMAGE_DIR = EVAL_DIR / "images"
    EVAL_RESULT_DIR = EVAL_DIR / "results"

    # --- Upload rules -----------------------------------------------------
    # 16 MB is generous for a lab demo but still protects the server.
    MAX_CONTENT_LENGTH = int(os.environ.get("GSR_MAX_UPLOAD_MB", "16")) * 1024 * 1024
    ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "bmp", "webp"}

    # Largest side after resizing. Keeps processing fast and the UI usable.
    MAX_IMAGE_DIM = int(os.environ.get("GSR_MAX_DIM", "1600"))

    # Delete uploads/outputs older than this many seconds on startup.
    TEMP_FILE_MAX_AGE = int(os.environ.get("GSR_TEMP_MAX_AGE", str(24 * 3600)))

    # --- Detection defaults (overridable per-request) ---------------------
    DEFAULT_PARAMS = {
        "threshold_method": "otsu",      # otsu | adaptive | manual
        "manual_threshold": 127,          # used only by manual method
        "threshold_invert": False,        # force swap of foreground/background
        "auto_invert": True,              # auto-correct polarity so shapes are white
        "blur_kernel": 5,                 # Gaussian kernel (odd, >=1)
        "morph_kernel": 3,                # morphology kernel size (odd, >=0)
        "morph_open": False,              # remove small specks
        "morph_close": True,              # repair small gaps
        "canny_low": 50,                  # Canny lower threshold
        "canny_high": 150,                # Canny upper threshold
        "min_area": 300,                  # ignore contours smaller than this
        "approx_epsilon": 2.0,            # % of perimeter for approxPolyDP
        "max_shapes": 60,                 # safety cap on detections
        "separate_touching": False,       # watershed split of touching shapes
        "use_edge_detection": False,      # build mask from Canny instead of threshold
        "segmentation": "grayscale",      # grayscale | color (HSV saturation)
        "color_sat_min": 60,              # min HSV saturation for colour segmentation
        "color_val_min": 40,              # min HSV value (skip near-black) for colour
        "suppress_labels": True,          # drop tiny, colourless blobs (caption text)
        "label_area_frac": 0.001,         # "tiny" = area < this * image pixels
        "label_sat_max": 40,              # "colourless" = mean saturation below this
        "save_debug_frames": False,       # write every pipeline stage to data/debug
    }

    # --- Classification tolerances (overridable) --------------------------
    DEFAULT_TOLERANCES = {
        "circularity_circle": 0.85,       # >= this (and round) => circle
        "ellipse_axis_ratio": 1.20,       # > this => ellipse, else circle
        "square_aspect_tol": 0.18,        # |aspect-1| <= tol => square
        "side_equal_tol": 0.20,           # relative side-length equality
        "right_angle_tol": 20.0,          # degrees from 90 for "right angle"
        "parallel_angle_tol": 12.0,       # degrees for "parallel sides"
        "star_solidity_max": 0.80,        # star must be this concave
        "star_min_defects": 3,            # significant convexity defects
        "star_depth_cv_max": 0.45,        # max CV of defect depths (star notches are regular)
        "polygon_vertex_tol": 0.50,       # approx-vertex acceptance band
        "min_confidence": 0.45,           # below this => Unknown/Uncertain
    }

    @classmethod
    def ensure_directories(cls):
        """Create runtime directories if they do not already exist."""
        for directory in (
            cls.DATA_DIR,
            cls.UPLOAD_DIR,
            cls.OUTPUT_DIR,
            cls.DEBUG_DIR,
            cls.SAMPLE_DIR,
            cls.STATIC_SAMPLE_DIR,
            cls.EVAL_DIR,
            cls.EVAL_IMAGE_DIR,
            cls.EVAL_RESULT_DIR,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def get_config():
    """Return the active configuration class."""
    return Config

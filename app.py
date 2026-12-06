"""
GSR Flask application.

Routes
------
    GET  /                     Landing / dashboard page
    GET  /workspace            Image workspace + results + DIP analysis
    GET  /evaluation           Evaluation dashboard
    GET  /about                Methodology / documentation page
    GET  /api/samples          List available demo samples
    POST /api/process          Process an uploaded or captured image
    POST /api/process-sample   Process a built-in sample by name
    GET  /api/download/<rid>/<kind>  Download annotated/mask/original/csv/json
    GET  /api/evaluation       Run the evaluation workflow and return metrics

Security notes
--------------
* Uploads are size-limited (MAX_CONTENT_LENGTH) and extension-checked.
* The real image content is verified by decoding it, not just by extension.
* Download requests use an opaque 32-char hex id, never a filesystem path.
* Debug mode is off unless GSR_DEBUG=1 is set explicitly.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import os
import re
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from flask import (
    Flask,
    Response,
    jsonify,
    render_template,
    request,
    send_file,
    url_for,
)

from config import get_config
from gsr import sample_generator
from gsr.evaluation import run_full_evaluation
from gsr.pipeline import ALL_LABELS, detection_to_json, run_pipeline
from gsr.preprocessing import load_image_from_bytes, load_image_from_path
from gsr.utils import image_to_data_url

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
config = get_config()
config.ensure_directories()

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = config.MAX_CONTENT_LENGTH
app.config["SECRET_KEY"] = config.SECRET_KEY

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("gsr")

RID_PATTERN = re.compile(r"^[0-9a-f]{32}$")
# Map of stage key -> (label, filename suffix) used when saving results.
STAGE_KEYS = ["original", "grayscale", "blurred", "threshold",
              "morphology", "canny", "contours", "annotated"]


def _ensure_samples() -> list:
    """Make sure demo samples exist on disk; generate them if needed."""
    existing = sorted(config.STATIC_SAMPLE_DIR.glob("*.png"))
    if not existing:
        logger.info("Generating demo samples ...")
        sample_generator.write_demo_samples(config.STATIC_SAMPLE_DIR)
    meta = []
    for path in sorted(config.STATIC_SAMPLE_DIR.glob("*.png")):
        name = path.stem
        meta.append({
            "name": name,
            "url": "/static/samples/" + path.name,
            "description": name.replace("_", " ").title(),
        })
    return meta


def _cleanup_old_files() -> None:
    """Delete stale upload/output files so the folders do not grow forever."""
    cutoff = time.time() - config.TEMP_FILE_MAX_AGE
    for directory in (config.UPLOAD_DIR, config.OUTPUT_DIR):
        for path in directory.glob("*"):
            try:
                if path.is_file() and path.stat().st_mtime < cutoff:
                    path.unlink()
            except OSError:
                pass


def _parse_json_field(name: str) -> dict:
    """Read an optional JSON object from a form/query field."""
    raw = request.form.get(name) or request.args.get(name)
    if not raw:
        return {}
    try:
        value = json.loads(raw)
        return value if isinstance(value, dict) else {}
    except (ValueError, TypeError):
        return {}


def _allowed_extension(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in config.ALLOWED_EXTENSIONS


def _save_result_images(rid: str, result) -> dict:
    """Persist every pipeline image for later download."""
    paths = {}
    for key in STAGE_KEYS:
        image = result.images.get(key)
        if image is None:
            continue
        path = config.OUTPUT_DIR / f"{rid}_{key}.png"
        cv2.imwrite(str(path), image)
        paths[key] = path
    # The binary mask is the morphology stage; alias it for the "mask" download.
    if "morphology" in paths and "mask" not in paths:
        mask_path = config.OUTPUT_DIR / f"{rid}_mask.png"
        cv2.imwrite(str(mask_path), result.images["morphology"])
        paths["mask"] = mask_path
    # Structured results (used by the CSV/JSON export endpoints).
    payload = {
        "summary": result.summary,
        "detections": result.detections_json(),
    }
    (config.OUTPUT_DIR / f"{rid}_results.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    return paths


def _herror(message: str, code: int = 400):
    """Return a consistent JSON error response."""
    return jsonify({"ok": False, "error": message}), code


def _process_image(image: np.ndarray, params: dict, tolerances: dict):
    """Shared processing + serialisation for every input source."""
    result = run_pipeline(image, params=params, tolerances=tolerances)

    rid = uuid.uuid4().hex
    _save_result_images(rid, result)

    stages = {key: image_to_data_url(result.images[key])
              for key in STAGE_KEYS if result.images.get(key) is not None}

    def dl(kind):
        return url_for("download", rid=rid, kind=kind)

    return jsonify({
        "ok": True,
        "result_id": rid,
        "summary": result.summary,
        "detections": result.detections_json(),
        "stages": stages,
        "downloads": {
            "annotated": dl("annotated"),
            "mask": dl("mask"),
            "original": dl("original"),
            "csv": dl("csv"),
            "json": dl("json"),
        },
    })


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    samples = _ensure_samples()
    return render_template("index.html", samples=samples, labels=ALL_LABELS)


@app.route("/workspace")
def workspace():
    samples = _ensure_samples()
    return render_template("workspace.html", samples=samples, labels=ALL_LABELS,
                           defaults=config.DEFAULT_PARAMS,
                           tolerances=config.DEFAULT_TOLERANCES)


@app.route("/evaluation")
def evaluation_page():
    return render_template("evaluation.html")


@app.route("/about")
def about():
    return render_template("about.html", labels=ALL_LABELS)


# ---------------------------------------------------------------------------
# API: samples
# ---------------------------------------------------------------------------
@app.route("/api/samples")
def api_samples():
    return jsonify({"ok": True, "samples": _ensure_samples()})


# ---------------------------------------------------------------------------
# API: process uploaded / captured image
# ---------------------------------------------------------------------------
@app.route("/api/process", methods=["POST"])
def api_process():
    params = _parse_json_field("params")
    tolerances = _parse_json_field("tolerances")

    try:
        if "image" in request.files and request.files["image"].filename:
            upload = request.files["image"]
            if not _allowed_extension(upload.filename):
                return _herror(
                    "Unsupported file type. Allowed: "
                    + ", ".join(sorted(config.ALLOWED_EXTENSIONS))
                )
            data = upload.read()
            if len(data) > config.MAX_CONTENT_LENGTH:
                return _herror("File is too large.", 413)
            image = load_image_from_bytes(data)
        elif request.form.get("image_base64"):
            raw = request.form["image_base64"]
            if "," in raw and raw.strip().startswith("data:"):
                raw = raw.split(",", 1)[1]
            import base64
            try:
                data = base64.b64decode(raw)
            except (ValueError, TypeError):
                return _herror("Invalid base64 image data.")
            image = load_image_from_bytes(data)
        else:
            return _herror("No image provided. Upload a file or capture one.")

        return _process_image(image, params, tolerances)
    except ValueError as exc:
        return _herror(str(exc))
    except Exception:  # pragma: no cover - safety net
        logger.exception("Processing failed")
        return _herror("Failed to process the image.", 500)


@app.route("/api/process-sample", methods=["POST"])
def api_process_sample():
    body = request.get_json(silent=True) or {}
    name = body.get("name", "")
    params = body.get("params") or {}
    tolerances = body.get("tolerances") or {}

    if not name or "/" in name or "\\" in name or ".." in name:
        return _herror("Invalid sample name.")

    path = config.STATIC_SAMPLE_DIR / f"{Path(name).stem}.png"
    if not path.exists():
        return _herror("Sample not found.", 404)

    try:
        image = load_image_from_path(str(path))
        return _process_image(image, params, tolerances)
    except ValueError as exc:
        return _herror(str(exc))
    except Exception:  # pragma: no cover
        logger.exception("Sample processing failed")
        return _herror("Failed to process the sample.", 500)


# ---------------------------------------------------------------------------
# API: downloads
# ---------------------------------------------------------------------------
@app.route("/api/download/<rid>/<kind>")
def download(rid: str, kind: str):
    if not RID_PATTERN.match(rid or ""):
        return _herror("Invalid result id.")

    if kind in ("annotated", "mask", "original"):
        path = config.OUTPUT_DIR / f"{rid}_{kind}.png"
        if not path.exists():
            return _herror("File not found.", 404)
        return send_file(str(path), mimetype="image/png",
                         as_attachment=True, download_name=f"gsr_{kind}.png")

    results_path = config.OUTPUT_DIR / f"{rid}_results.json"
    if not results_path.exists():
        return _herror("Result not found.", 404)
    payload = json.loads(results_path.read_text(encoding="utf-8"))

    if kind == "json":
        return Response(
            json.dumps(payload, indent=2), mimetype="application/json",
            headers={"Content-Disposition": "attachment; filename=gsr_results.json"},
        )

    if kind == "csv":
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(["id", "label", "confidence", "area", "perimeter",
                         "x", "y", "width", "height", "aspect_ratio",
                         "circularity", "solidity", "vertices", "reason"])
        for det in payload.get("detections", []):
            x, y, w, h = det["bbox"]
            writer.writerow([det["id"], det["display_label"], det["confidence"],
                             det["area"], det["perimeter"], x, y, w, h,
                             det["aspect_ratio"], det["circularity"],
                             det["solidity"], det["vertices"], det["reason"]])
        return Response(
            buffer.getvalue(), mimetype="text/csv",
            headers={"Content-Disposition": "attachment; filename=gsr_results.csv"},
        )

    return _herror("Unknown download type.", 404)


# ---------------------------------------------------------------------------
# API: evaluation
# ---------------------------------------------------------------------------
@app.route("/api/evaluation")
def api_evaluation():
    try:
        outcome = run_full_evaluation(config)
    except FileNotFoundError as exc:
        return _herror(str(exc), 404)
    except Exception:  # pragma: no cover
        logger.exception("Evaluation failed")
        return _herror("Evaluation failed.", 500)

    plot_urls = {
        name: url_for("eval_plot", filename=filename)
        for name, filename in outcome["plots"].items()
    }
    return jsonify({
        "ok": True,
        "metrics": outcome["metrics"],
        "comparison": outcome["comparison"],
        "plots": plot_urls,
    })


@app.route("/api/evaluation/plot/<path:filename>")
def eval_plot(filename: str):
    # filename comes only from our own plot generator.
    if "/" in filename or "\\" in filename or ".." in filename:
        return _herror("Invalid plot name.", 404)
    path = config.EVAL_RESULT_DIR / filename
    if not path.exists():
        return _herror("Plot not found.", 404)
    return send_file(str(path), mimetype="image/png")


# ---------------------------------------------------------------------------
# Error handlers
# ---------------------------------------------------------------------------
@app.errorhandler(413)
def too_large(_e):
    limit_mb = config.MAX_CONTENT_LENGTH // (1024 * 1024)
    return _herror(f"File is too large. Maximum size is {limit_mb} MB.", 413)


@app.errorhandler(404)
def not_found(_e):
    if request.path.startswith("/api/"):
        return _herror("Endpoint not found.", 404)
    return render_template("error.html", code=404,
                           message="We couldn't find that page."), 404


@app.errorhandler(500)
def server_error(_e):  # pragma: no cover
    return render_template("error.html", code=500,
                           message="Something went wrong on the server."), 500


def create_app():
    """Factory used by tests and by `flask run`."""
    _cleanup_old_files()
    with app.app_context():
        _ensure_samples()
    return app


if __name__ == "__main__":
    _cleanup_old_files()
    with app.app_context():
        _ensure_samples()
    # host 127.0.0.1 + a normal HTTP port works for uploads; browsers allow
    # getUserMedia (webcam) on localhost without HTTPS. Use an SSL context or
    # a tunnel for access from other devices.
    app.run(host="127.0.0.1", port=5000, debug=config.DEBUG)

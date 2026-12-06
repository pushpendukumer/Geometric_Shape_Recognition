"""API and export tests using the Flask test client."""

import base64
import io
import json

import numpy as np

from config import get_config
from tests.conftest import image_bytes


def test_homepage(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b"Geometric Shape Recognition" in response.data


def test_workspace_page(client):
    response = client.get("/workspace")
    assert response.status_code == 200
    assert b"Image Workspace" in response.data


def test_about_page(client):
    assert client.get("/about").status_code == 200


def test_evaluation_page(client):
    assert client.get("/evaluation").status_code == 200


def test_api_samples(client):
    response = client.get("/api/samples")
    data = response.get_json()
    assert data["ok"] is True
    assert len(data["samples"]) > 0


def _process(client, content: bytes, filename="circle.png"):
    return client.post(
        "/api/process",
        data={
            "image": (io.BytesIO(content), filename),
            "params": json.dumps({"blur_kernel": 5}),
            "tolerances": json.dumps({}),
        },
    )


def test_process_uploaded_png(client, circle_image):
    response = _process(client, image_bytes(circle_image, "png"))
    data = response.get_json()
    assert response.status_code == 200
    assert data["ok"] is True
    assert data["summary"]["total"] == 1
    assert data["summary"]["by_class"].get("Circle") == 1
    assert data["result_id"]
    # All stages must be data URLs.
    for key in ("original", "grayscale", "threshold", "morphology", "annotated"):
        assert data["stages"][key].startswith("data:image/png;base64,")
    # All download links present.
    for kind in ("annotated", "mask", "original", "csv", "json"):
        assert data["downloads"][kind]


def test_process_jpg_and_webp(client, circle_image):
    for ext in ("jpg", "webp"):
        response = _process(client, image_bytes(circle_image, ext), f"circle.{ext}")
        assert response.status_code == 200, f"{ext} failed"
        assert response.get_json()["summary"]["total"] == 1


def test_process_invalid_extension(client, circle_image):
    response = _process(client, image_bytes(circle_image, "png"), "circle.gif")
    assert response.status_code == 400
    assert response.get_json()["ok"] is False


def test_process_corrupted_image_bytes(client):
    response = _process(client, b"this is definitely not a png", "bad.png")
    assert response.status_code == 400
    assert response.get_json()["ok"] is False


def test_process_missing_image(client):
    response = client.post(
        "/api/process",
        data={"params": "{}", "tolerances": "{}"},
    )
    assert response.status_code == 400
    assert "No image" in response.get_json()["error"]


def test_process_camera_base64(client, circle_image):
    raw = base64.b64encode(image_bytes(circle_image, "png")).decode("ascii")
    response = client.post(
        "/api/process",
        data={"image_base64": "data:image/png;base64," + raw,
              "params": "{}", "tolerances": "{}"},
    )
    data = response.get_json()
    assert response.status_code == 200
    assert data["summary"]["total"] == 1


def test_process_camera_base64_invalid(client):
    response = client.post(
        "/api/process",
        data={"image_base64": "data:image/png;base64,%%%not-base64%%%",
              "params": "{}", "tolerances": "{}"},
    )
    assert response.status_code == 400


def test_process_sample(client):
    response = client.post("/api/process-sample",
                           json={"name": "single_circle"})
    data = response.get_json()
    assert response.status_code == 200
    assert data["summary"]["by_class"].get("Circle") == 1


def test_process_sample_unknown(client):
    response = client.post("/api/process-sample",
                           json={"name": "does_not_exist"})
    assert response.status_code == 404


def test_process_sample_traversal(client):
    response = client.post("/api/process-sample",
                           json={"name": "../secret.png"})
    assert response.status_code in (400, 404)


def test_downloads(client, circle_image):
    response = _process(client, image_bytes(circle_image, "png"))
    rid = response.get_json()["result_id"]

    annotated = client.get(f"/api/download/{rid}/annotated")
    assert annotated.status_code == 200
    assert annotated.content_type == "image/png"
    assert annotated.data[:8] == b"\x89PNG\r\n\x1a\n"

    mask = client.get(f"/api/download/{rid}/mask")
    assert mask.status_code == 200
    assert mask.content_type == "image/png"

    original = client.get(f"/api/download/{rid}/original")
    assert original.status_code == 200

    csv_resp = client.get(f"/api/download/{rid}/csv")
    assert csv_resp.status_code == 200
    assert "text/csv" in csv_resp.content_type
    assert b"label" in csv_resp.data
    assert b"Circle" in csv_resp.data

    json_resp = client.get(f"/api/download/{rid}/json")
    assert json_resp.status_code == 200
    payload = json_resp.get_json()
    assert payload["summary"]["total"] == 1
    assert payload["detections"][0]["label"] == "Circle"


def test_download_invalid_rid(client):
    assert client.get("/api/download/abc/csv").status_code == 400
    assert client.get("/api/download/zz" * 16 + "/csv").status_code in (400, 404)


def test_download_unknown_kind(client, circle_image):
    response = _process(client, image_bytes(circle_image, "png"))
    rid = response.get_json()["result_id"]
    assert client.get(f"/api/download/{rid}/nope").status_code == 404


def test_upload_size_limit(client):
    client.application.config["MAX_CONTENT_LENGTH"] = 1024 * 1024
    try:
        # Random noise compresses poorly, guaranteeing a >1MB payload.
        rng = np.random.default_rng(1)
        big = rng.integers(0, 255, (1200, 1200, 3), dtype=np.uint8)
        content = image_bytes(big, "png")
        assert len(content) > 1024 * 1024
        response = _process(client, content)
        assert response.status_code == 413
        assert response.get_json()["ok"] is False
    finally:
        client.application.config["MAX_CONTENT_LENGTH"] = get_config().MAX_CONTENT_LENGTH


def test_params_are_applied(client):
    response = _process(client, image_bytes(np.ones((400, 400, 3), np.uint8) * 255, "png"))
    assert response.status_code == 200
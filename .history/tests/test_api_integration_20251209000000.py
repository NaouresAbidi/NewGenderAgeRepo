# tests/test_api_integration.py
import io
import numpy as np
import cv2
import tensorflow as tf

from src.api.app import app


def _make_fake_jpeg():
    img = np.random.randint(0, 255, (240, 240, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return io.BytesIO(buf.tobytes())


def test_health_endpoint():
    client = app.test_client()
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert "status" in data


def test_predict_multipart():
    client = app.test_client()

    fake_img = _make_fake_jpeg()
    data = {
        "image": (fake_img, "fake.jpg"),
    }
    resp = client.post("/predict", data=data, content_type="multipart/form-data")

    # We accept either normal prediction 200 or 422 low_quality
    assert resp.status_code in (200, 422)
    data = resp.get_json()
    assert isinstance(data, dict)

import io
import numpy as np
import cv2
import tensorflow as tf

from src.api.app import app


def _make_fake_jpeg():
    img = np.random.randint(0, 255, (240, 240, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return io.BytesIO(buf.tobytes())


def test_health_endpoint():
    client = app.test_client()
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert "status" in data


def test_predict_multipart():
    client = app.test_client()

    fake_img = _make_fake_jpeg()
    data = {
        "image": (fake_img, "fake.jpg"),
    }
    resp = client.post("/predict", data=data, content_type="multipart/form-data")

    # We accept either normal prediction 200 or 422 low_quality
    assert resp.status_code in (200, 422)
    data = resp.get_json()
    assert isinstance(data, dict)

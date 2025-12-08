import os
from src.api.app import app

def test_health_endpoint():
    client = app.test_client()
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] in ("ok", "error")

def test_predict_with_local_path():
    client = app.test_client()
    img_path = os.path.join("tests", "child.jpg")
    assert os.path.exists(img_path)

    resp = client.post("/predict", json={"image_path": img_path})
    assert resp.status_code in (200, 422)  # 422 if low-quality based on thresholds
    data = resp.get_json()
    assert "status" in data or "age" in data  # either prediction or low_quality status

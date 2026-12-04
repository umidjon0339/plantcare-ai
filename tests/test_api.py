from __future__ import annotations

from backend.app.api import routes
from tests.conftest import TEST_CLASSES, image_bytes


def upload(client, data: bytes, content_type: str = "image/jpeg", name: str = "leaf.jpg"):
    return client.post("/predict", files={"file": (name, data, content_type)})


def test_health_reports_model_loaded(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}


def test_health_without_model(client_without_model):
    assert client_without_model.get("/health").json() == {"status": "ok", "model_loaded": False}


def test_model_info(client):
    info = client.get("/model-info").json()
    assert info["model_ready"] is True
    assert info["architecture"] == "simple_cnn"
    assert info["num_classes"] == len(TEST_CLASSES)
    assert info["class_names"] == TEST_CLASSES
    assert info["image_size"] == 32


def test_model_info_without_model(client_without_model):
    info = client_without_model.get("/model-info").json()
    assert info["model_ready"] is False
    assert info["architecture"] is None
    assert info["class_names"] == []


def test_predict_valid_upload(client):
    response = upload(client, image_bytes("JPEG"))
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["prediction"]["class_name"] in TEST_CLASSES
    assert body["prediction"]["plant"] == "Tomato"
    assert 0 <= body["prediction"]["confidence"] <= 1
    assert len(body["alternatives"]) == 2
    assert body["inference_time_ms"] > 0
    assert body["model_id"] == "simple_cnn-test"
    assert body["disease_info"] is not None
    assert body["warning"]  # Untrained test model => low confidence.


def test_predict_png_upload(client):
    assert upload(client, image_bytes("PNG"), "image/png", "leaf.png").status_code == 200


def test_predict_rejects_wrong_content_type(client):
    response = upload(client, b"hello", "text/plain", "notes.txt")
    assert response.status_code == 415
    assert response.json()["success"] is False


def test_predict_rejects_fake_image_with_image_content_type(client):
    response = upload(client, b"not really a jpeg", "image/jpeg")
    assert response.status_code == 422
    assert "not a recognised image" in response.json()["detail"]


def test_predict_rejects_empty_file(client):
    response = upload(client, b"")
    assert response.status_code == 422
    assert "empty" in response.json()["detail"]


def test_predict_rejects_oversized_upload(client, monkeypatch):
    monkeypatch.setattr(routes, "MAX_UPLOAD_BYTES", 100)
    response = upload(client, image_bytes("PNG", size=(200, 200)), "image/png")
    assert response.status_code == 413
    assert response.json()["success"] is False


def test_predict_requires_file(client):
    response = client.post("/predict")
    assert response.status_code == 422
    assert "No file uploaded" in response.json()["detail"]


def test_predict_without_model_returns_503(client_without_model):
    response = upload(client_without_model, image_bytes())
    assert response.status_code == 503
    assert "not ready" in response.json()["detail"]


def test_unknown_route_uses_error_shape(client):
    response = client.get("/does-not-exist")
    assert response.status_code == 404
    assert response.json()["success"] is False


def test_cors_allows_local_frontend(client):
    response = client.options("/predict", headers={
        "Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST"})
    assert response.headers.get("access-control-allow-origin") == "http://localhost:3000"


def test_cors_rejects_unknown_origin(client):
    response = client.options("/predict", headers={
        "Origin": "http://evil.example", "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in response.headers


def test_predict_in_uzbek(client):
    response = client.post("/predict?lang=uz", files={"file": ("leaf.jpg", image_bytes("JPEG"), "image/jpeg")})
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"]["plant"] == "Pomidor"
    assert all(a["plant"] == "Pomidor" for a in body["alternatives"])
    assert body["disease_info"]["prevention"]


def test_model_info_lists_localized_classes(client):
    classes = client.get("/model-info?lang=uz").json()["classes"]
    assert [c["class_name"] for c in classes] == TEST_CLASSES
    assert all(c["plant"] == "Pomidor" for c in classes)


def test_rejects_unknown_language(client):
    response = client.get("/model-info?lang=fr")
    assert response.status_code == 422
    assert response.json()["success"] is False

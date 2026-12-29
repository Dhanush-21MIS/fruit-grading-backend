from io import BytesIO
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

import app as app_module

client = TestClient(app_module.app)


def _make_png_bytes(color=(220, 40, 40), size=(64, 64)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def test_root():
    response = client.get("/")
    assert response.status_code == 200
    body = response.json()
    assert "message" in body


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_rejects_non_image_content_type():
    response = client.post(
        "/predict",
        files={"file": ("notes.txt", b"not an image", "text/plain")},
    )
    assert response.status_code == 400
    assert "image" in response.json()["detail"].lower()


def test_predict_rejects_empty_file():
    response = client.post(
        "/predict",
        files={"file": ("empty.png", b"", "image/png")},
    )
    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_predict_rejects_corrupt_image_bytes():
    response = client.post(
        "/predict",
        files={"file": ("bad.png", b"not-real-png-data", "image/png")},
    )
    assert response.status_code == 400
    assert "not a valid image" in response.json()["detail"].lower()


def test_predict_rejects_oversized_upload():
    oversized = b"\x00" * (app_module.MAX_IMAGE_SIZE + 1)
    response = client.post(
        "/predict",
        files={"file": ("huge.png", oversized, "image/png")},
    )
    assert response.status_code == 413
    assert "10 mb" in response.json()["detail"].lower()


def test_predict_valid_image():
    mock_result = {
        "fruit": "Apple",
        "predicted_fruit_before_filter": "Apple",
        "fruit_confidence": 82.5,
        "quality": "good",
        "quality_confidence": 88.1,
        "entropy": 0.65,
        "best_model": "ConvNeXt",
        "model_disagreement": False,
        "device": "cpu",
        "time_taken_seconds": 0.12,
        "individual_predictions": {
            "EfficientNet": {
                "fruit": "Apple",
                "fruit_confidence": 80.0,
                "quality": "good",
                "quality_confidence": 85.0,
            },
            "ConvNeXt": {
                "fruit": "Apple",
                "fruit_confidence": 86.0,
                "quality": "good",
                "quality_confidence": 91.0,
            },
            "Swin": {
                "fruit": "Apple",
                "fruit_confidence": 81.5,
                "quality": "good",
                "quality_confidence": 88.3,
            },
        },
    }

    with patch.object(app_module, "predict_image", return_value=mock_result):
        response = client.post(
            "/predict",
            files={"file": ("apple.png", _make_png_bytes(), "image/png")},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["fruit"] == "Apple"
    assert body["quality"] == "good"
    assert body["model_disagreement"] is False
    assert set(body["individual_predictions"].keys()) == {
        "EfficientNet",
        "ConvNeXt",
        "Swin",
    }


import sys
import os
import pytest
import torch

from PIL import Image
from fastapi.testclient import TestClient

sys.path.insert(0, "/kaggle/working/p2-api")

import app as app_module

SAMPLE_IMAGE = "/kaggle/input/datasets/paultimothymooney/chest-xray-pneumonia/chest_xray/test/NORMAL/IM-0001-0001.jpeg"


@pytest.fixture
def client():
    with TestClient(app_module.app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


def test_predict_schema_and_probabilities(client):
    with open(SAMPLE_IMAGE, "rb") as f:
        response = client.post(
            "/predict",
            files={"file": ("sample.jpeg", f, "image/jpeg")}
        )

    assert response.status_code == 200
    body = response.json()

    assert body["prediction"] in ["Normal", "Pneumonia"]
    assert "Normal" in body["probabilities"]
    assert "Pneumonia" in body["probabilities"]
    assert abs(sum(body["probabilities"].values()) - 1.0) < 1e-4
    assert "latency_ms" in body


def test_parity_with_direct_model(client):
    with open(SAMPLE_IMAGE, "rb") as f:
        response = client.post(
            "/predict",
            files={"file": ("sample.jpeg", f, "image/jpeg")}
        )

    api_probability = response.json()["probabilities"]["Pneumonia"]

    image = Image.open(SAMPLE_IMAGE).convert("RGB")
    tensor = app_module.transform(image).unsqueeze(0)

    with torch.no_grad():
        output = app_module.image_model(tensor)
        direct_probability = torch.sigmoid(output).item()

    assert abs(api_probability - direct_probability) < 1e-3


def test_rejects_wrong_type(client):
    response = client.post(
        "/predict",
        files={"file": ("sample.txt", b"hello", "text/plain")}
    )
    assert response.status_code == 415


def test_rejects_too_large(client):
    large_data = b"x" * (5 * 1024 * 1024 + 1)

    response = client.post(
        "/predict",
        files={"file": ("large.jpeg", large_data, "image/jpeg")}
    )
    assert response.status_code == 413


def test_rejects_corrupt_image(client):
    response = client.post(
        "/predict",
        files={"file": ("broken.jpeg", b"not an image", "image/jpeg")}
    )
    assert response.status_code == 400


def test_missing_file_is_422(client):
    response = client.post("/predict")
    assert response.status_code == 422


def test_analyze_masks_pii(client):
    note = "Contact: test@example.com, Phone: 03001234567, CNIC: 12345-1234567-1"

    with open(SAMPLE_IMAGE, "rb") as f:
        response = client.post(
            "/analyze",
            files={"file": ("sample.jpeg", f, "image/jpeg")},
            data={"note": note}
        )

    assert response.status_code == 200
    body = response.json()
    returned_text = str(body)

    assert "test@example.com" not in returned_text
    assert "03001234567" not in returned_text
    assert "12345-1234567-1" not in returned_text

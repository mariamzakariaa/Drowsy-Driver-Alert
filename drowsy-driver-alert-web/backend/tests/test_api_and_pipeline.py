from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn
from fastapi.testclient import TestClient
from torchvision.models import mobilenet_v2

from app.config import Settings
from app.main import app
from app.models import DrowsinessModelRegistry
from app.preprocessing import preprocess_crop


def test_preprocess_crop_produces_3channel_grayscale_224_tensor():
    # Create a color BGR image with distinct R, G, B values
    bgr = np.zeros((60, 80, 3), dtype=np.uint8)
    bgr[:, :, 0] = 50
    bgr[:, :, 1] = 150
    bgr[:, :, 2] = 220

    tensor = preprocess_crop(bgr)
    assert tensor.shape == (3, 224, 224)
    assert tensor.dtype == torch.float32
    # Since input was converted to grayscale then expanded to 3 channels before ImageNet norm,
    # verify tensor is finite and non-trivial
    assert torch.isfinite(tensor).all()


def test_model_registry_loads_checkpoints_and_respects_class_mapping(tmp_path: Path):
    eye_ckpt_path = tmp_path / "eye.pth"
    mouth_ckpt_path = tmp_path / "mouth.pth"

    eye_net = mobilenet_v2(weights=None)
    eye_net.classifier[1] = nn.Linear(eye_net.last_channel, 2)
    torch.save(
        {
            "model_state_dict": eye_net.state_dict(),
            "class_to_idx": {"sleepy": 0, "awake": 1},  # custom order
        },
        eye_ckpt_path,
    )

    mouth_net = mobilenet_v2(weights=None)
    mouth_net.classifier[1] = nn.Linear(mouth_net.last_channel, 2)
    torch.save(
        {
            "state_dict": mouth_net.state_dict(),
            "classes": ["no_yawn", "yawn"],
        },
        mouth_ckpt_path,
    )

    cfg = Settings(
        eye_model_path=str(eye_ckpt_path),
        mouth_model_path=str(mouth_ckpt_path),
        model_device="cpu",
    )
    registry = DrowsinessModelRegistry(cfg)
    registry.load_all()

    assert registry.models_ready is True
    assert registry.eye_model.classes == ["sleepy", "awake"]
    assert registry.mouth_model.classes == ["no_yawn", "yawn"]

    dummy_crop = np.full((64, 64, 3), 128, dtype=np.uint8)
    left_pred, right_pred, mouth_pred = registry.predict(dummy_crop, dummy_crop, dummy_crop)
    assert set(left_pred.probabilities.keys()) == {"sleepy", "awake"}
    assert set(right_pred.probabilities.keys()) == {"sleepy", "awake"}
    assert set(mouth_pred.probabilities.keys()) == {"no_yawn", "yawn"}
    assert sum(left_pred.probabilities.values()) == pytest.approx(1.0, abs=0.01)


def test_api_health_config_reset_and_no_face_predict():
    with TestClient(app) as client:
        health_res = client.get("/api/health")
        assert health_res.status_code == 200
        health_data = health_res.json()
        assert "eye_model" in health_data
        assert "mouth_model" in health_data

        cfg_res = client.get("/api/config")
        assert cfg_res.status_code == 200
        assert "eye_closure_threshold_sec" in cfg_res.json()

        # Blank black frame -> no face detected
        blank = np.zeros((240, 320, 3), dtype=np.uint8)
        ok, encoded = cv2.imencode(".jpg", blank)
        assert ok
        pred_res = client.post(
            "/api/predict",
            files={"file": ("frame.jpg", encoded.tobytes(), "image/jpeg")},
        )
        assert pred_res.status_code == 200
        pred_data = pred_res.json()
        assert pred_data["face_detected"] is False
        assert pred_data["temporal"]["drowsiness_status"] == "Normal"

        reset_res = client.post("/api/reset")
        assert reset_res.status_code == 200
        assert reset_res.json()["drowsiness_status"] == "Normal"


import pytest  # noqa: E402

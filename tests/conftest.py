"""Shared fixtures.

Synthetic images and a tiny *untrained* checkpoint are used only to exercise the
software pipeline. They say nothing about model quality.
"""

from __future__ import annotations

import io
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.main import create_app
from backend.app.ml.model import build_model, save_checkpoint
from backend.app.ml.preprocessing import IMAGENET_MEAN, IMAGENET_STD

TEST_CLASSES = ["Tomato_Early_blight", "Tomato_Late_blight", "Tomato_healthy"]
TEST_IMAGE_SIZE = 32


def image_bytes(fmt: str = "JPEG", size: tuple[int, int] = (64, 48), color=(40, 140, 60)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format=fmt)
    return buffer.getvalue()


@pytest.fixture
def checkpoint(tmp_path: Path) -> Path:
    torch.manual_seed(0)
    path = tmp_path / "model.pth"
    model = build_model("simple_cnn", num_classes=len(TEST_CLASSES))
    save_checkpoint(path, model, {
        "architecture": "simple_cnn", "class_names": TEST_CLASSES, "image_size": TEST_IMAGE_SIZE,
        "mean": IMAGENET_MEAN, "std": IMAGENET_STD, "model_id": "simple_cnn-test",
    })
    return path


@pytest.fixture
def client(checkpoint: Path):
    with TestClient(create_app(checkpoint)) as c:
        yield c


@pytest.fixture
def client_without_model(tmp_path: Path):
    with TestClient(create_app(tmp_path / "missing.pth")) as c:
        yield c

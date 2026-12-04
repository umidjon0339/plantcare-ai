from __future__ import annotations

import pytest
import torch
from PIL import Image

from backend.app.ml import preprocessing
from backend.app.ml.preprocessing import (
    InvalidImageError,
    build_eval_transform,
    build_train_transform,
    load_image,
)
from tests.conftest import image_bytes


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP"])
def test_load_image_accepts_supported_formats(fmt):
    image = load_image(image_bytes(fmt))
    assert image.mode == "RGB"
    assert image.size == (64, 48)


def test_load_image_converts_rgba_to_rgb():
    import io
    buffer = io.BytesIO()
    Image.new("RGBA", (10, 10), (0, 255, 0, 128)).save(buffer, format="PNG")
    assert load_image(buffer.getvalue()).mode == "RGB"


def test_load_image_rejects_empty_input():
    with pytest.raises(InvalidImageError, match="empty"):
        load_image(b"")


def test_load_image_rejects_non_image_bytes():
    with pytest.raises(InvalidImageError, match="not a recognised image"):
        load_image(b"this is definitely not an image")


def test_load_image_rejects_truncated_image():
    data = image_bytes("PNG", size=(200, 200))
    with pytest.raises(InvalidImageError):
        load_image(data[: len(data) // 2])


def test_load_image_rejects_unsupported_format():
    with pytest.raises(InvalidImageError, match="Unsupported image format 'GIF'"):
        load_image(image_bytes("GIF"))


def test_load_image_rejects_oversized_image(monkeypatch):
    monkeypatch.setattr(preprocessing, "MAX_IMAGE_PIXELS", 100)
    with pytest.raises(InvalidImageError, match="too large"):
        load_image(image_bytes(size=(20, 20)))


def test_eval_transform_shape_and_determinism():
    image = Image.new("RGB", (300, 200), (120, 80, 40))
    transform = build_eval_transform(64)
    a, b = transform(image), transform(image)
    assert a.shape == (3, 64, 64)
    assert torch.equal(a, b)


def test_eval_transform_applies_normalization():
    # A pixel equal to the mean colour must map to ~0 after normalisation.
    mean_pixel = tuple(round(m * 255) for m in preprocessing.IMAGENET_MEAN)
    tensor = build_eval_transform(16)(Image.new("RGB", (16, 16), mean_pixel))
    assert tensor.abs().max() < 0.02


def test_train_transform_output_shape():
    tensor = build_train_transform(64)(Image.new("RGB", (256, 256), (10, 200, 30)))
    assert tensor.shape == (3, 64, 64)

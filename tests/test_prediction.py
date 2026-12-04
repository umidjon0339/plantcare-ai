from __future__ import annotations

import pytest
import torch
from PIL import Image

from backend.app.ml.model import ARCHITECTURES, build_model, load_checkpoint, save_checkpoint
from backend.app.ml.predict import LOW_CONFIDENCE_THRESHOLD, Predictor
from tests.conftest import TEST_CLASSES


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_model_output_dimensions(architecture):
    model = build_model(architecture, num_classes=7).eval()
    with torch.inference_mode():
        logits = model(torch.randn(2, 3, 64, 64))
    assert logits.shape == (2, 7)


def test_build_model_rejects_unknown_architecture():
    with pytest.raises(ValueError, match="Unknown architecture"):
        build_model("vgg_huge", num_classes=3)


def test_checkpoint_roundtrip_preserves_weights_and_mapping(checkpoint):
    model, meta = load_checkpoint(checkpoint)
    assert meta["class_names"] == TEST_CLASSES
    assert meta["class_to_idx"] == {name: i for i, name in enumerate(TEST_CLASSES)}
    assert not model.training

    reloaded, _ = load_checkpoint(checkpoint)
    x = torch.randn(1, 3, 32, 32)
    with torch.inference_mode():
        assert torch.allclose(model(x), reloaded(x))


def test_load_checkpoint_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path / "nope.pth")


def test_load_checkpoint_rejects_inconsistent_class_mapping(checkpoint):
    payload = torch.load(checkpoint, weights_only=True)
    payload["class_to_idx"] = {name: 0 for name in TEST_CLASSES}
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="inconsistent class mapping"):
        load_checkpoint(checkpoint)


def test_save_checkpoint_requires_preprocessing_metadata(tmp_path):
    with pytest.raises(ValueError, match="missing"):
        save_checkpoint(tmp_path / "x.pth", build_model("simple_cnn", 3), {"architecture": "simple_cnn"})


def test_predictor_output_structure(checkpoint):
    result = Predictor(checkpoint).predict(Image.new("RGB", (100, 80), (50, 120, 40)), top_k=3)

    scores = [result.prediction, *result.alternatives]
    assert [s.class_name for s in scores] != []
    assert {s.class_name for s in scores} <= set(TEST_CLASSES)
    assert len(result.alternatives) == 2
    assert all(0.0 <= s.confidence <= 1.0 for s in scores)
    assert [s.confidence for s in scores] == sorted((s.confidence for s in scores), reverse=True)
    assert sum(s.confidence for s in scores) == pytest.approx(1.0, abs=1e-3)
    assert result.inference_time_ms > 0
    assert result.model_id == "simple_cnn-test"


def test_predictor_warns_on_low_confidence(checkpoint):
    # An untrained 3-class model is near-uniform, so confidence is far below the threshold.
    result = Predictor(checkpoint).predict(Image.new("RGB", (32, 32)))
    assert result.prediction.confidence < LOW_CONFIDENCE_THRESHOLD
    assert result.warning and "Low confidence" in result.warning


def test_predictor_clamps_top_k(checkpoint):
    result = Predictor(checkpoint).predict(Image.new("RGB", (32, 32)), top_k=50)
    assert len(result.alternatives) == len(TEST_CLASSES) - 1


def test_predictor_rejects_non_image_input(checkpoint):
    with pytest.raises(TypeError):
        Predictor(checkpoint).predict(b"raw bytes")  # type: ignore[arg-type]

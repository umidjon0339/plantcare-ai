"""Inference on single images with a trained checkpoint."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image

from backend.app.ml.model import load_checkpoint
from backend.app.ml.preprocessing import build_eval_transform

# Below this top-1 softmax probability the UI shows an uncertainty warning. It
# is a conservative UX threshold, not a calibrated guarantee: on clean test
# images almost every prediction is far above it, so falling below it signals
# an input unlike the training data.
LOW_CONFIDENCE_THRESHOLD = 0.60
DEFAULT_TOP_K = 3


@dataclass(frozen=True)
class ClassScore:
    class_name: str
    confidence: float


@dataclass(frozen=True)
class PredictionResult:
    prediction: ClassScore
    alternatives: list[ClassScore]
    warning: str | None
    inference_time_ms: float
    model_id: str


class Predictor:
    """Loads a checkpoint once and serves predictions from it."""

    def __init__(self, checkpoint_path: Path) -> None:
        self.model, metadata = load_checkpoint(checkpoint_path)
        self.metadata = metadata
        self.architecture: str = metadata["architecture"]
        self.class_names: list[str] = metadata["class_names"]
        self.image_size: int = int(metadata["image_size"])
        self.model_id: str = metadata.get("model_id", self.architecture)
        self.transform = build_eval_transform(
            self.image_size, tuple(metadata["mean"]), tuple(metadata["std"])
        )

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    def predict(self, image: Image.Image, top_k: int = DEFAULT_TOP_K) -> PredictionResult:
        if not isinstance(image, Image.Image):
            raise TypeError("predict() expects a PIL image")
        top_k = max(1, min(top_k, self.num_classes))

        start = time.perf_counter()
        batch = self.transform(image.convert("RGB")).unsqueeze(0)
        with torch.inference_mode():
            probabilities = torch.softmax(self.model(batch), dim=1)[0]
        scores, indices = probabilities.topk(top_k)
        elapsed_ms = (time.perf_counter() - start) * 1000

        ranked = [
            ClassScore(self.class_names[i], round(float(s), 4))
            for s, i in zip(scores.tolist(), indices.tolist())
        ]
        top = ranked[0]
        warning = None
        if top.confidence < LOW_CONFIDENCE_THRESHOLD:
            warning = (
                f"Low confidence ({top.confidence:.0%}). The image may be unclear, show "
                "several leaves, or show a plant or disease the model was not trained on. "
                "Treat this result with caution."
            )
        return PredictionResult(
            prediction=top,
            alternatives=ranked[1:],
            warning=warning,
            inference_time_ms=round(elapsed_ms, 1),
            model_id=self.model_id,
        )

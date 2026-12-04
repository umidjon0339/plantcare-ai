"""Model architectures and checkpoint (de)serialisation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
from torchvision import models

ARCHITECTURES = ("simple_cnn", "resnet18", "mobilenet_v3_large")
CHECKPOINT_FORMAT_VERSION = 1


class SimpleCNN(nn.Module):
    """Small baseline CNN trained from scratch.

    Five conv -> batch-norm -> ReLU -> max-pool blocks widen the channels while
    halving the resolution; global average pooling then makes the classifier
    independent of input size. One conv per block keeps CPU training fast.
    """

    def __init__(self, num_classes: int, dropout: float = 0.3) -> None:
        super().__init__()
        channels = (3, 32, 64, 128, 256, 256)
        blocks: list[nn.Module] = []
        for in_ch, out_ch in zip(channels[:-1], channels[1:]):
            blocks += [
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout), nn.Linear(channels[-1], num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(x)))  # Raw logits.


def build_model(architecture: str, num_classes: int, pretrained: bool = False) -> nn.Module:
    """Create a model whose output layer matches ``num_classes``.

    ``pretrained`` downloads ImageNet weights (training only). For inference the
    weights come from our checkpoint, so nothing is downloaded.
    """
    if num_classes < 2:
        raise ValueError(f"num_classes must be at least 2, got {num_classes}")

    if architecture == "simple_cnn":
        return SimpleCNN(num_classes)
    if architecture == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if architecture == "mobilenet_v3_large":
        weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.mobilenet_v3_large(weights=weights)
        last = model.classifier[-1]
        model.classifier[-1] = nn.Linear(last.in_features, num_classes)
        return model
    raise ValueError(f"Unknown architecture '{architecture}'. Choose from {ARCHITECTURES}.")


def classifier_head(model: nn.Module, architecture: str) -> nn.Module:
    """Return the newly initialised classification layer(s) of a model."""
    if architecture == "resnet18":
        return model.fc
    if architecture in ("mobilenet_v3_large", "simple_cnn"):
        return model.classifier
    raise ValueError(f"Unknown architecture '{architecture}'.")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def save_checkpoint(path: Path, model: nn.Module, metadata: dict[str, Any]) -> None:
    """Save weights plus everything inference needs to reproduce preprocessing.

    ``metadata`` must contain: architecture, class_names, image_size, mean, std.
    """
    required = {"architecture", "class_names", "image_size", "mean", "std"}
    missing = required - metadata.keys()
    if missing:
        raise ValueError(f"Checkpoint metadata is missing {sorted(missing)}")
    class_names = list(metadata["class_names"])
    payload = {
        **metadata,
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "class_names": class_names,
        "class_to_idx": {name: i for i, name in enumerate(class_names)},
        "mean": list(metadata["mean"]),
        "std": list(metadata["std"]),
        "state_dict": model.state_dict(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)  # Atomic: an interrupted save never corrupts the best model.


def load_checkpoint(path: Path) -> tuple[nn.Module, dict[str, Any]]:
    """Load a checkpoint into an eval-mode CPU model. Returns (model, metadata)."""
    if not path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {path}")

    # weights_only=True refuses arbitrary pickled objects, so loading is safe.
    payload = torch.load(path, map_location="cpu", weights_only=True)
    state_dict = payload.pop("state_dict", None)
    if state_dict is None:
        raise ValueError(f"{path} does not contain a 'state_dict'.")

    class_names = payload.get("class_names")
    class_to_idx = payload.get("class_to_idx")
    if not class_names or not class_to_idx:
        raise ValueError(f"{path} has no class mapping.")
    if any(class_to_idx.get(name) != i for i, name in enumerate(class_names)):
        raise ValueError(f"{path} has an inconsistent class mapping.")

    model = build_model(payload["architecture"], num_classes=len(class_names))
    model.load_state_dict(state_dict)  # strict: shape mismatches raise immediately.
    model.eval()
    return model, payload

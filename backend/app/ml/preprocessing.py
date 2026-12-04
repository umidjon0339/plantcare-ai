"""Image loading and tensor transforms shared by training, evaluation and inference.

Keeping these in one module guarantees that the model sees identically
preprocessed pixels at training time and at serving time.
"""

from __future__ import annotations

import io

from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import transforms

# ImageNet statistics: the pretrained backbones were trained with these, and the
# scratch CNN uses them too so every architecture shares one input pipeline.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Formats accepted from users. Pillow identifies the real format from the file
# bytes, so a renamed file cannot slip through on its extension alone.
SUPPORTED_FORMATS = {"JPEG", "PNG", "WEBP"}

# Refuse decoding anything above ~40 megapixels (e.g. 8000x5000). Larger inputs
# are almost certainly not leaf photos and would cost a lot of RAM to decode.
MAX_IMAGE_PIXELS = 40_000_000


class InvalidImageError(ValueError):
    """Raised when input bytes are not a usable image."""


def load_image(data: bytes) -> Image.Image:
    """Decode user-supplied bytes into an RGB PIL image, validating them first."""
    if not data:
        raise InvalidImageError("The uploaded file is empty.")

    try:
        with Image.open(io.BytesIO(data)) as probe:
            image_format = probe.format
            width, height = probe.size
            probe.verify()  # Detects truncated / corrupted files without a full decode.
    except UnidentifiedImageError as exc:
        raise InvalidImageError("The file is not a recognised image.") from exc
    except (OSError, SyntaxError) as exc:
        raise InvalidImageError("The image file is corrupted or truncated.") from exc

    if image_format not in SUPPORTED_FORMATS:
        raise InvalidImageError(
            f"Unsupported image format '{image_format}'. Use JPEG, PNG or WebP."
        )
    if width * height > MAX_IMAGE_PIXELS:
        raise InvalidImageError(
            f"Image is too large ({width}x{height}). Maximum is {MAX_IMAGE_PIXELS:,} pixels."
        )

    # verify() leaves the image unusable, so it must be reopened for decoding.
    try:
        image = Image.open(io.BytesIO(data))
        image = ImageOps.exif_transpose(image)  # Respect phone camera orientation.
        return image.convert("RGB")
    except OSError as exc:
        raise InvalidImageError("The image could not be decoded.") from exc


def build_eval_transform(
    image_size: int,
    mean: tuple[float, ...] = IMAGENET_MEAN,
    std: tuple[float, ...] = IMAGENET_STD,
) -> transforms.Compose:
    """Deterministic transform for validation, test and inference.

    The shorter side is resized to ``image_size`` and the centre is cropped, so
    square dataset images are kept whole and non-square photos are not distorted.
    """
    return transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )


def build_train_transform(
    image_size: int,
    mean: tuple[float, ...] = IMAGENET_MEAN,
    std: tuple[float, ...] = IMAGENET_STD,
) -> transforms.Compose:
    """Moderate augmentation for training only.

    Leaves have no canonical orientation, so both flips and small rotations are
    safe. Hue jitter is kept tiny because colour (yellowing, browning) is itself a
    disease symptom.
    """
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.75, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )

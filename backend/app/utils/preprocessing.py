"""Shared image preparation for classifier training and inference."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Union

import cv2
import numpy as np
from PIL import Image, ImageOps

if TYPE_CHECKING:
    import torch

IMAGE_SIZE = (224, 224)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
ImageInput = Union[str, Path, Image.Image, np.ndarray]


def prepare_rgb_image(
    image: ImageInput,
    size: tuple[int, int] = IMAGE_SIZE,
) -> Image.Image:
    """Convert a path, Pillow image, or OpenCV BGR array to a resized RGB image."""
    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            rgb_image = ImageOps.exif_transpose(opened).convert("RGB")
    elif isinstance(image, Image.Image):
        rgb_image = ImageOps.exif_transpose(image).convert("RGB")
    elif isinstance(image, np.ndarray):
        if image.dtype != np.uint8:
            raise TypeError("OpenCV input arrays must use uint8 pixel values.")
        if image.ndim != 3 or image.shape[2] not in (3, 4):
            raise ValueError("OpenCV input arrays must have three BGR or four BGRA channels.")
        conversion = cv2.COLOR_BGRA2RGB if image.shape[2] == 4 else cv2.COLOR_BGR2RGB
        rgb_array = cv2.cvtColor(image, conversion)
        rgb_image = Image.fromarray(rgb_array)
    else:
        raise TypeError("image must be a path, Pillow image, or OpenCV BGR array.")

    if len(size) != 2 or any(dimension <= 0 for dimension in size):
        raise ValueError("size must contain two positive dimensions.")
    return rgb_image.resize(size, Image.Resampling.BILINEAR)


def preprocess_mobilenetv2_numpy(
    image: ImageInput,
    size: tuple[int, int] = IMAGE_SIZE,
) -> np.ndarray:
    """Return a float32 HWC array normalized with ImageNet channel statistics."""
    rgb = np.asarray(prepare_rgb_image(image, size=size), dtype=np.float32) / 255.0
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)
    std = np.asarray(IMAGENET_STD, dtype=np.float32)
    return (rgb - mean) / std


def preprocess_mobilenetv2(
    image: ImageInput,
    device: str | torch.device | None = None,
    size: tuple[int, int] = IMAGE_SIZE,
) -> torch.Tensor:
    """Return a normalized PyTorch CHW tensor, optionally placed on a device."""
    import torch

    array = preprocess_mobilenetv2_numpy(image, size=size)
    tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
    if device is not None:
        tensor = tensor.to(device)
    return tensor


def prepare_yolo_image(image: ImageInput) -> Image.Image:
    """Return a resized RGB Pillow image without classifier normalization."""
    return prepare_rgb_image(image)

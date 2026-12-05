"""Bounded RGB JPEG codec shared by foreground requests and replay upload."""

from __future__ import annotations

from io import BytesIO
from typing import Any

import numpy as np
from PIL import Image

EXPECTED_IMAGE_SHAPE = (480, 640, 3)
MAX_JPEG_BYTES = 1_000_000


def _validate_rgb_image(image: Any, *, name: str) -> np.ndarray:
    array = np.asarray(image)
    if array.shape != EXPECTED_IMAGE_SHAPE:
        raise ValueError(f"{name} must have shape {EXPECTED_IMAGE_SHAPE}, got {array.shape}")
    if array.dtype != np.uint8:
        raise TypeError(f"{name} must be uint8 RGB, got {array.dtype}")
    return np.ascontiguousarray(array)


def encode_jpeg_rgb(image: Any, *, quality: int) -> bytes:
    """Encode an RGB uint8 HWC image without changing its geometry."""

    if not 50 <= quality <= 100:
        raise ValueError("JPEG quality must be in [50, 100]")
    array = _validate_rgb_image(image, name="image")
    output = BytesIO()
    Image.fromarray(array, mode="RGB").save(
        output,
        format="JPEG",
        quality=quality,
        subsampling=2,
        optimize=False,
    )
    payload = output.getvalue()
    if not payload or len(payload) > MAX_JPEG_BYTES:
        raise ValueError(f"Encoded JPEG size is invalid: {len(payload)} bytes")
    return payload


def decode_jpeg_rgb(payload: Any, *, name: str) -> np.ndarray:
    """Decode a bounded JPEG payload to contiguous RGB uint8 HWC."""

    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise TypeError(f"{name} must be JPEG bytes, got {type(payload).__name__}")
    payload = bytes(payload)
    if not payload or len(payload) > MAX_JPEG_BYTES:
        raise ValueError(f"{name} has invalid compressed size: {len(payload)} bytes")
    with Image.open(BytesIO(payload)) as image:
        if image.format != "JPEG":
            raise ValueError(f"{name} is not a JPEG payload (format={image.format!r})")
        if image.size != (EXPECTED_IMAGE_SHAPE[1], EXPECTED_IMAGE_SHAPE[0]):
            raise ValueError(f"{name} decoded size must be 640x480, got {image.size[0]}x{image.size[1]}")
        if image.mode != "RGB":
            raise ValueError(f"{name} must decode as RGB, got JPEG mode {image.mode!r}")
        image.load()
        decoded = np.array(image, dtype=np.uint8, copy=True, order="C")
    if decoded.shape != EXPECTED_IMAGE_SHAPE:
        raise ValueError(f"{name} decoded to unexpected shape {decoded.shape}")
    return decoded

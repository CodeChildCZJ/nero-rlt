"""Versioned RGB JPEG envelope for RLT; geometry and numeric fields unchanged."""

from __future__ import annotations
import time
from typing import Any
from .jpeg_transport import encode_jpeg_rgb, decode_jpeg_rgb

MARKER = "_rlt_jpeg"
CAPABILITY = {
    "version": 1,
    "codec": "jpeg",
    "color_space": "RGB",
    "shape": [480, 640, 3],
    "image_keys": ["fixed", "wrist"],
}


def encode_request(value: dict[str, Any], quality: int, request_id: int) -> tuple[dict, dict]:
    if value.get("command") != "infer":
        return dict(value), {}
    start = time.perf_counter()
    wire = dict(value)
    size = 0
    for key in CAPABILITY["image_keys"]:
        wire[key] = encode_jpeg_rgb(value[key], quality=quality)
        size += len(wire[key])
    wire[MARKER] = {**CAPABILITY, "quality": quality, "request_id": request_id}
    return wire, {
        "codec": "jpeg",
        "quality": quality,
        "raw_image_bytes": 1843200,
        "image_bytes": size,
        "encode_s": time.perf_counter() - start,
    }


def decode_request(value: dict[str, Any]) -> tuple[dict, dict]:
    if MARKER not in value:
        return value, {"codec": "raw"}
    marker = value[MARKER]
    if value.get("command") != "infer" or not isinstance(marker, dict):
        raise ValueError("JPEG envelope only allowed for infer")
    for key, expected in CAPABILITY.items():
        if marker.get(key) != expected:
            raise ValueError(f"RLT JPEG contract mismatch: {key}")
    if type(marker.get("quality")) is not int or not 50 <= marker["quality"] <= 100:
        raise ValueError("Invalid JPEG quality")
    if type(marker.get("request_id")) is not int or marker["request_id"] < 0:
        raise ValueError("Invalid JPEG request id")
    start = time.perf_counter()
    decoded = dict(value)
    decoded.pop(MARKER)
    size = 0
    for key in CAPABILITY["image_keys"]:
        decoded[key] = decode_jpeg_rgb(value[key], name=key)
        size += len(value[key])
    return decoded, {
        "codec": "jpeg",
        "request_id": marker["request_id"],
        "image_bytes": size,
        "decode_s": time.perf_counter() - start,
    }

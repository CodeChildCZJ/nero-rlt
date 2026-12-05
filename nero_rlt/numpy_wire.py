"""Numeric MessagePack envelopes compatible with OpenPI's NumPy wire format.

Implements the protocol directly so clients need not inherit OpenPI's package
dependency pins. Object/structured/complex arrays are intentionally unsupported.
"""

import msgpack
import numpy as np


def _dtype(value):
    dtype = np.dtype(value)
    if dtype.kind not in "biufSU":
        raise ValueError(f"Unsupported wire dtype: {dtype}")
    return dtype


def _encode(value):
    if isinstance(value, np.ndarray):
        dtype = _dtype(value.dtype)
        return {
            b"__ndarray__": True,
            b"data": value.tobytes(order="C"),
            b"dtype": dtype.str,
            b"shape": list(value.shape),
        }
    if isinstance(value, np.generic):
        dtype = _dtype(value.dtype)
        return {b"__npgeneric__": True, b"data": value.item(), b"dtype": dtype.str}
    raise TypeError(f"Unsupported wire value: {type(value).__name__}")


def _decode(value):
    if b"__ndarray__" in value:
        dtype = _dtype(value[b"dtype"])
        data, shape = value[b"data"], value[b"shape"]
        if not isinstance(data, bytes) or not isinstance(shape, (list, tuple)):
            raise ValueError("Invalid array envelope")
        count = 1
        for size in shape:
            if type(size) is not int or size < 0:
                raise ValueError("Invalid array shape")
            count *= size
        if count * dtype.itemsize != len(data):
            raise ValueError("Array payload size does not match shape and dtype")
        return np.frombuffer(data, dtype=dtype).reshape(shape)
    if b"__npgeneric__" in value:
        return _dtype(value[b"dtype"]).type(value[b"data"])
    return value


def packb(value):
    return msgpack.packb(value, default=_encode)


def unpackb(value):
    return msgpack.unpackb(value, object_hook=_decode)

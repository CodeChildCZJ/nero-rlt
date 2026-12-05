"""Bounded retries for Windows sharing violations; never invent replay status."""

import json
import os
from pathlib import Path
import time
import uuid


def _retry(operation):
    for attempt in range(8):
        try:
            return operation()
        except (PermissionError, FileNotFoundError, json.JSONDecodeError):
            if attempt == 7:
                raise
            time.sleep(min(0.025 * (attempt + 1), 0.15))


def read_json(path):
    def read():
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError(f"Expected JSON object: {path}")
        return value

    return _retry(read)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        _retry(lambda: os.replace(temporary, path))
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except PermissionError:
            pass  # Do not hide the original error; original destination is intact.

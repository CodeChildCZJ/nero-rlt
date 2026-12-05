"""MessagePack/Numpy transport for a private SSH-forwarded pi0.5 RLT service."""

from __future__ import annotations

import threading
import time
from typing import Any
from .wire import CAPABILITY, encode_request


class RemoteRLTTransport:
    def __init__(self, endpoint: str, image_transport: str = "auto", jpeg_quality: int = 85,
                 allow_lan: bool = False):
        # LAN endpoints (e.g. ws://<lan-host>:<port>) only when explicitly allowed; default = SSH tunnel.
        if not endpoint.startswith("ws://"):
            raise ValueError("RLT endpoint must be a ws:// URL")
        if not allow_lan and not endpoint.startswith(("ws://127.0.0.1:", "ws://localhost:")):
            raise ValueError("RLT endpoint must be loopback (SSH tunnel) unless allow_lan=True")
        self.endpoint = endpoint
        if image_transport not in {"auto", "jpeg", "raw"} or not 50 <= jpeg_quality <= 100:
            raise ValueError("Invalid image transport or JPEG quality")
        self.image_transport = image_transport
        self.jpeg_quality = jpeg_quality
        self._metadata: dict = {}
        self._request_id = 0
        self._client: Any | None = None
        self._lock = threading.Lock()

    def _connect(self) -> Any:
        from . import numpy_wire as msgpack_numpy
        import websockets.sync.client

        connection = websockets.sync.client.connect(
            self.endpoint,
            compression=None,
            proxy=None,
            max_size=64 * 1024 * 1024,
            open_timeout=10,
            close_timeout=1,
            ping_interval=20,
            ping_timeout=30,
        )
        try:
            self._metadata = msgpack_numpy.unpackb(connection.recv(timeout=10))
            if self.image_transport == "jpeg" and self._metadata.get("rlt_jpeg") != CAPABILITY:
                raise RuntimeError("Service lacks negotiated RLT JPEG support")
        except BaseException:
            connection.close()
            raise
        return connection

    def request(self, value: dict[str, Any]) -> dict[str, Any]:
        from . import numpy_wire as msgpack_numpy

        with self._lock:
            start = time.perf_counter()
            if self._client is None:
                self._client = self._connect()
            self._request_id += 1
            request_id = self._request_id
            use_jpeg = self.image_transport != "raw" and self._metadata.get("rlt_jpeg") == CAPABILITY
            wire, diagnostics = (
                encode_request(value, self.jpeg_quality, self._request_id)
                if use_jpeg
                else (dict(value), {"codec": "raw"})
            )
            timeout = 600 if value.get("command") in {"commit_phase_episode", "bootstrap"} else 45
            retry = value.get("command") in {
                "metadata",
                "status",
                "replay_begin",
                "replay_upload",
                "replay_release",
                "replay_seal",
                "replay_job_status",
                "replay_jobs",
                "replay_abort",
            } or (value.get("command") == "commit_phase_episode" and bool(value.get("commit_id")))
            payload = msgpack_numpy.packb(wire)
            for attempt in range(2 if retry else 1):
                try:
                    self._client.send(payload)
                    frame = self._client.recv(timeout=timeout)
                    if isinstance(frame, str):
                        raise RuntimeError(f"Service returned text error: {frame}")
                    response = msgpack_numpy.unpackb(frame)
                    break
                except BaseException:
                    self._client.close()
                    self._client = None
                    # Never silently repeat infer/bootstrap/activate after an
                    # uncertain send. Only explicit idempotent commands retry.
                    if not retry or attempt:
                        raise
                    self._client = self._connect()
        if not isinstance(response, dict):
            raise TypeError(f"Remote RLT response must be a dict, got {type(response).__name__}")
        if not response.get("ok", False):
            raise RuntimeError(
                f"Remote RLT service failed: {response.get('error_type')}: {response.get('error')}"
            )
        if use_jpeg and value.get("command") == "infer":
            if response.get("wire_timing", {}).get("request_id") != request_id:
                raise RuntimeError("JPEG response request id mismatch")
        if value.get("command") == "infer" and response.get("sequence_id") != value.get("sequence_id"):
            raise RuntimeError("Inference sequence id mismatch")
        response["client_timing"] = {
            **diagnostics,
            "request_bytes": len(payload),
            "rtt_s": time.perf_counter() - start,
        }
        return response


_TRANSPORTS: dict[tuple[str, str, int], RemoteRLTTransport] = {}
_REGISTRY_LOCK = threading.Lock()


def remote_service_request(
    endpoint: str, request: dict[str, Any], *, image_transport: str = "auto", jpeg_quality: int = 85
) -> dict[str, Any]:
    key = (endpoint, image_transport, jpeg_quality)
    with _REGISTRY_LOCK:
        transport = _TRANSPORTS.setdefault(key, RemoteRLTTransport(*key))
    return transport.request(request)

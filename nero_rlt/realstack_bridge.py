"""realstack <-> RLT bridge (Windows client side). Never imports torch/openpi; owns no hardware itself.

The robot keeps running through the unchanged realstack ControlLoop (safety chain, HOLD/FAULT, leader-mirror
takeover t/b, streaming backend, RunRecord). RLT plugs in through realstack's existing extension points only:

* ``RltContract``       contract (registered "rlt_nero"): obs = full-size RGB pair + state8 (deg/mm); decode deg/mm.
* ``RltPolicyClient``   PolicyClient: adds phase / collection_mode / sequence / velocity / exploration, talks to the
                        RLT service and returns ``selected_actions`` (C x 8, deg/mm). Used with executor ``sync``
                        and control.horizon = C -> stop-and-go chunks exactly like so101-pi05-rlt control_loop.
* ``RltKeySource``      wraps the keyboard intervention source: phase labels (1 / 2 = phase success, f = failure,
                        q = abort) are consumed here, every other key (t/b/h/g/x/a/z) goes to realstack unchanged.
* ``RltRecorder``       TickLogger wrapper around RunRecord: builds the phase-local stride-2 trajectory (executed
                        safe targets + autonomous/human source + real observations at even action indices) and the
                        so101-pi05-rlt replay spool (JPEG92 files + manifest) for the durable uploader.

Mapping to 145 so101-pi05-rlt LoopIO: capture/record -> RltRecorder (from the loop's own snapshot), send -> the
realstack safety chain + motion backend, leader/relative -> realstack TeleopSource (leader mirror), keys -> here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import queue
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from .spec import RobotSpec

RAD2DEG = 180.0 / np.pi
COLLECTING_MODES = {"warmup", "online"}
POLICY_SOURCES = {"policy"}
HUMAN_SOURCES = {"teleop", "blend"}


# ---------------------------------------------------------------------------------------------------------------
# episode state shared by client / keys / recorder
# ---------------------------------------------------------------------------------------------------------------
@dataclass
class Observation:
    index: int
    timestamp: float
    state: np.ndarray
    fixed_path: Path
    wrist_path: Path


@dataclass
class PhaseTrajectory:
    """Same attribute contract as so101-pi05-rlt's client trajectories (consumed by replay_spool.seal_spool)."""

    actions: list = field(default_factory=list)
    sources: list = field(default_factory=list)
    observations: dict = field(default_factory=dict)
    terminal: Observation | None = None
    outcome: bool | None = None


class RltEpisode:
    def __init__(self, spec: RobotSpec, mode: str, run_dir: Path | None, jpeg_quality: int = 92):
        self.spec = spec
        self.mode = mode
        self.run_dir = None if run_dir is None else Path(run_dir)
        self.jpeg_quality = int(jpeg_quality)
        self.phase_index = 0
        self.trajectories = {phase: PhaseTrajectory() for phase in spec.phases}
        self.finished = False
        self.aborted = False
        self.loop = None
        self.sequence = 0
        self.lock = threading.RLock()
        self.events: list[dict] = []
        self._writer: _ImageWriter | None = None
        if self.collecting:
            (self.run_dir / "stride2_images").mkdir(parents=True, exist_ok=True)
            self._writer = _ImageWriter(self.jpeg_quality)

    @property
    def collecting(self) -> bool:
        return self.mode in COLLECTING_MODES and self.run_dir is not None

    @property
    def phase(self) -> str:
        return self.spec.phases[min(self.phase_index, len(self.spec.phases) - 1)]

    def bind(self, loop) -> None:
        self.loop = loop

    def log(self, kind: str, **data) -> None:
        item = {"t": time.monotonic(), "kind": kind, "phase": self.phase, **data}
        self.events.append(item)
        print(f"[rlt] {kind} {data}", flush=True)

    # ---- images ----
    def image_paths(self, phase: str, kind: str) -> tuple[Path, Path]:
        root = self.run_dir / "stride2_images"
        return root / f"{phase}_{kind}_fixed.jpg", root / f"{phase}_{kind}_wrist.jpg"

    def write_images(self, phase: str, kind: str, fixed: np.ndarray, wrist: np.ndarray) -> tuple[Path, Path]:
        fixed_path, wrist_path = self.image_paths(phase, kind)
        self._writer.put(fixed_path, fixed)
        self._writer.put(wrist_path, wrist)
        return fixed_path, wrist_path

    def flush_images(self) -> None:
        if self._writer is not None:
            self._writer.close()

    # ---- labels ----
    def label(self, success: bool) -> None:
        """Operator terminal label for the active phase (145: G/S = success, F = failure)."""
        with self.lock:
            if self.finished:
                return
            phase = self.phase
            trajectory = self.trajectories[phase]
            trajectory.outcome = bool(success)
            if self.collecting:
                snap = getattr(self.loop, "last_snapshot", None)
                if snap is not None and trajectory.actions:
                    state, fixed, wrist, stamp = snapshot_obs(snap)
                    index = len(trajectory.actions)
                    fixed_path, wrist_path = self.write_images(phase, "terminal", fixed, wrist)
                    stamp = max(stamp, _last_timestamp(trajectory) + 1e-6)
                    trajectory.terminal = Observation(index, stamp, state, fixed_path, wrist_path)
            self.log("phase_label", success=success, actions=len(trajectory.actions))
            last = self.phase_index >= len(self.spec.phases) - 1
            if success and not last:
                self.phase_index += 1
                self._reset_policy("phase_transition")
                print(f"[rlt] PHASE {phase.upper()} SUCCESS -> active phase {self.phase.upper()} "
                      f"(key {self.spec.success_keys[self.phase_index]} = success, "
                      f"{self.spec.failure_key} = failure)", flush=True)
            else:
                self.finished = True
                print(f"[rlt] episode finished ({'success' if success else 'failure'} in {phase}); stopping",
                      flush=True)
                if self.loop is not None:
                    self.loop.request_stop()

    def abort(self) -> None:
        with self.lock:
            self.aborted = True
            self.finished = True
            self.log("abort")
            print("[rlt] ABORT: this episode will not enter replay", flush=True)
            if self.loop is not None:
                self.loop.request_stop()

    def _reset_policy(self, reason: str) -> None:
        """New phase -> drop the current chunk and request a fresh one with the new phase (145 invalidate)."""
        if self.loop is None:
            return
        try:
            from realstack.core.types import Source

            source = self.loop.parts.arbiter.sources.get(Source.POLICY)
            if source is not None:
                source.reset()
        except Exception as exc:  # noqa: BLE001
            print(f"[rlt] warning: policy reset failed ({exc!r})", flush=True)
        self.log("plan_invalidated", reason=reason)

    def complete_phases(self) -> dict[str, PhaseTrajectory]:
        return {p: t for p, t in self.trajectories.items()
                if t.outcome is not None and t.actions and t.terminal is not None}


def _last_timestamp(trajectory: PhaseTrajectory) -> float:
    if not trajectory.observations:
        return -1e18
    return max(o.timestamp for o in trajectory.observations.values())


class _ImageWriter:
    """Background JPEG writer: the control loop only enqueues arrays (no encode in the 33 ms tick)."""

    def __init__(self, quality: int):
        self.quality = quality
        self.queue: queue.Queue = queue.Queue()
        self.error: BaseException | None = None
        self.thread = threading.Thread(target=self._run, name="rlt-jpeg-writer", daemon=True)
        self.thread.start()

    def put(self, path: Path, rgb: np.ndarray) -> None:
        if self.error is not None:
            raise RuntimeError(f"RLT image writer failed: {self.error!r}")
        self.queue.put((Path(path), np.array(rgb, dtype=np.uint8, copy=True)))

    def _run(self) -> None:
        import cv2

        while True:
            item = self.queue.get()
            if item is None:
                return
            path, rgb = item
            try:
                temporary = path.with_name(path.stem + ".writing.jpg")
                ok = cv2.imwrite(str(temporary), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                                 [int(cv2.IMWRITE_JPEG_QUALITY), self.quality])
                if not ok:
                    raise OSError(f"cv2.imwrite failed for {temporary}")
                temporary.replace(path)
            except BaseException as exc:  # noqa: BLE001
                self.error = exc

    def close(self) -> None:
        self.queue.put(None)
        self.thread.join()
        if self.error is not None:
            raise RuntimeError(f"RLT image writer failed: {self.error!r}")


def snapshot_obs(snap) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """realstack SensorSnapshot -> (state8 deg/mm, high RGB, wrist RGB, arm stamp)."""
    from realstack.perception.contracts.base import CAM_HIGH, CAM_WRIST, encode_state8

    state = np.asarray(encode_state8(snap), dtype=np.float32)
    fixed = np.asarray(snap.images[CAM_HIGH].value.rgb, dtype=np.uint8)
    wrist = np.asarray(snap.images[CAM_WRIST].value.rgb, dtype=np.uint8)
    stamp = float(snap.t)  # loop clock (monotonic) of this snapshot
    return state, fixed, wrist, stamp


# ---------------------------------------------------------------------------------------------------------------
# realstack contract
# ---------------------------------------------------------------------------------------------------------------
def register_contract():
    from realstack.perception.contracts.base import (CAM_HIGH, CAM_WRIST, check_conditioning, contract_registry,
                                                     decode_deg_mm, encode_state8)

    if "rlt_nero" in contract_registry._items:
        return contract_registry._items["rlt_nero"]

    class RltContract:
        """Full-size RGB (480x640) + state8 deg/mm; actions deg/mm (same wire units as agilex_b8)."""

        name = "rlt_nero"
        supported_conditioning = frozenset()
        action_dim = 8
        wire_units = "deg_mm"

        def encode(self, snap, prompt: str, conditioning: dict) -> dict:
            check_conditioning(self, conditioning)
            return {
                "state": encode_state8(snap),
                "fixed": np.array(snap.images[CAM_HIGH].value.rgb, dtype=np.uint8),
                "wrist": np.array(snap.images[CAM_WRIST].value.rgb, dtype=np.uint8),
                "prompt": prompt,
            }

        def decode(self, actions: np.ndarray):
            return decode_deg_mm(actions)

    contract_registry.register("rlt_nero")(RltContract)
    return RltContract


# ---------------------------------------------------------------------------------------------------------------
# policy client
# ---------------------------------------------------------------------------------------------------------------
class RltPolicyClient:
    """realstack PolicyClient for the RLT service (PolicySource -> SyncDispatcher -> infer)."""

    def __init__(self, transport, episode: RltEpisode, spec: RobotSpec, *, exploration_scale: float = 0.0,
                 chunk_size: int):
        self.transport = transport
        self.episode = episode
        self.spec = spec
        self.exploration_scale = float(exploration_scale)
        self.chunk_size = int(chunk_size)
        self.armed = False  # False -> held-shadow (startup probe): nothing it returns is executed
        self._last: tuple[str, np.ndarray, float] | None = None
        self._metadata: dict | None = None
        self.last_response: dict | None = None

    def metadata(self) -> dict:
        if self._metadata is None:
            self._metadata = self.transport.request({"command": "metadata"})["metadata"]
        return self._metadata

    def infer(self, req) -> np.ndarray:
        obs = req.obs
        state = np.asarray(obs["state"], dtype=np.float32)
        now = time.monotonic()
        phase = self.episode.phase
        if self._last is None or self._last[0] != phase:
            velocity = np.zeros(self.spec.action_dim, dtype=np.float32)
        else:
            velocity = ((state - self._last[1]) / max(1e-3, now - self._last[2])).astype(np.float32)
        self._last = (phase, state.copy(), now)
        mode = self.episode.mode if self.armed else "held-shadow"
        sequence = self.episode.sequence
        self.episode.sequence += 1
        explore = mode == "online" and self.exploration_scale > 0
        response = self.transport.request({
            "command": "infer",
            "phase": phase,
            "collection_mode": mode,
            "sequence_id": sequence,
            "state": state,
            "velocity": velocity,
            "fixed": np.asarray(obs["fixed"], dtype=np.uint8),
            "wrist": np.asarray(obs["wrist"], dtype=np.uint8),
            "explore": explore,
            "exploration_std_scale": self.exploration_scale if explore else 0.0,
        })
        if response.get("phase") != phase or response.get("collection_mode") != mode:
            raise RuntimeError("RLT plan phase/mode mismatch")
        actions = np.asarray(response["selected_actions"], dtype=np.float32)
        if actions.shape != (self.chunk_size, self.spec.action_dim) or not np.isfinite(actions).all():
            raise RuntimeError(f"RLT plan must be finite ({self.chunk_size},{self.spec.action_dim}), "
                               f"got {actions.shape}")
        self.last_response = {k: response.get(k) for k in ("actor_version", "actor_selected", "rl_phase",
                                                            "exploration_applied", "timing", "client_timing")}
        return actions


# ---------------------------------------------------------------------------------------------------------------
# keys
# ---------------------------------------------------------------------------------------------------------------
class RltKeySource:
    """Intercept RLT label keys; forward everything else to the wrapped realstack intervention source."""

    def __init__(self, inner, episode: RltEpisode, spec: RobotSpec):
        self.inner = inner
        self.episode = episode
        self.spec = spec

    def poll(self):
        events = self.inner.poll() if self.inner is not None else []
        passed = []
        for event in events:
            key = getattr(event, "key", None)
            if key in self.spec.success_keys:
                expected = self.spec.success_keys[self.episode.phase_index]
                if key == expected:
                    self.episode.label(True)
                else:
                    print(f"[rlt] key {key!r} ignored: active phase is {self.episode.phase} (success = "
                          f"{expected!r}, failure = {self.spec.failure_key!r})", flush=True)
                continue
            if key == self.spec.failure_key:
                self.episode.label(False)
                continue
            if key == self.spec.abort_key:
                self.episode.abort()
                continue
            passed.append(event)
        return passed

    def close(self) -> None:
        close = getattr(self.inner, "close", None)
        if close is not None:
            close()


# ---------------------------------------------------------------------------------------------------------------
# recorder
# ---------------------------------------------------------------------------------------------------------------
class RltRecorder:
    """TickLogger: forwards to RunRecord, and records the phase-local stride-2 trajectory."""

    def __init__(self, inner, episode: RltEpisode, spec: RobotSpec):
        self.inner = inner
        self.episode = episode
        self.spec = spec
        self.counts = {"policy": 0, "human": 0, "skipped": 0}

    # EventSink
    def emit(self, event) -> None:
        if self.inner is not None:
            self.inner.emit(event)

    def add_frame(self, high_rgb, wrist_rgb) -> None:
        if self.inner is not None:
            self.inner.add_frame(high_rgb, wrist_rgb)

    def log_tick(self, rec) -> None:
        if self.inner is not None:
            self.inner.log_tick(rec)
        episode = self.episode
        if not episode.collecting or episode.finished:
            return
        source = str(getattr(rec.source, "value", rec.source))
        if rec.safety_mode != "RUNNING" or source not in POLICY_SOURCES | HUMAN_SOURCES:
            self.counts["skipped"] += 1
            return
        if rec.safe_grip is None:
            self.counts["skipped"] += 1
            return
        snap = getattr(episode.loop, "last_snapshot", None)
        if snap is None or getattr(snap, "tick", rec.tick) != rec.tick:
            self.counts["skipped"] += 1
            return
        with episode.lock:
            phase = episode.phase
            trajectory = episode.trajectories[phase]
            index = len(trajectory.actions)
            if index % 2 == 0:  # 145: record the real observation at even phase-local action indices
                state, fixed, wrist, stamp = snapshot_obs(snap)
                stamp = max(float(rec.t), _last_timestamp(trajectory) + 1e-6)
                fixed_path, wrist_path = episode.write_images(phase, f"step_{index:05d}", fixed, wrist)
                trajectory.observations[index] = Observation(index, stamp, state, fixed_path, wrist_path)
            sent = np.concatenate((np.asarray(rec.safe_q, dtype=np.float64) * RAD2DEG,
                                   [float(rec.safe_grip) * 1000.0])).astype(np.float32)
            trajectory.actions.append(sent)
            trajectory.sources.append("autonomous" if source in POLICY_SOURCES else "human")
            self.counts["policy" if source in POLICY_SOURCES else "human"] += 1

    def close(self, status: str, error: str | None = None, extra: dict | None = None) -> None:
        if self.inner is not None:
            merged = dict(extra or {})
            merged["rlt"] = {
                "mode": self.episode.mode,
                "phase_reached": self.episode.phase,
                "aborted": self.episode.aborted,
                "outcomes": {p: t.outcome for p, t in self.episode.trajectories.items()},
                "actions": {p: len(t.actions) for p, t in self.episode.trajectories.items()},
                "counts": dict(self.counts),
            }
            self.inner.close(status, error, extra=merged)

    def __getattr__(self, name: str) -> Any:  # dir, fps, ... of RunRecord
        return getattr(self.inner, name)


def image_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

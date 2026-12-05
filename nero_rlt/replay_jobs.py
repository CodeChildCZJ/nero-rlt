"""Durable remote stride-2 jobs (NERO fork: phases/dims/image shape from RobotSpec). No robot APIs; one GPU worker.

Only sealed (hardware-released) episodes can enter replay. Unsealed uploads
are inert. One observation is the background GPU scheduling quantum.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import threading
import time
import traceback

import numpy as np
from .replay import build_stride2_batch
from .spec import NERO_SOCKET, RobotSpec

CAPABILITY = {
    "version": 1,
    "codec": "jpeg-files",
    "stride": 2,
    "online_barrier": "episode",
    "background_quantum": "one-observation",
}
TERMINAL = {"done", "failed", "aborted"}
HEADER_KEYS = ("checkpoint_id", "checkpoint_contract_digest", "rl_chunk_size", "robot_spec_digest")


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(value: dict) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def safe_id(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,110}", value):
        raise ValueError("Invalid replay job id")
    return value


def safe_image(value: str, phases: tuple[str, ...] | None = None) -> str:
    match = isinstance(value, str) and re.fullmatch(
        r"([a-z][a-z0-9]{0,15})_(step_[0-9]{5}|terminal)_(fixed|wrist)\.jpg", value
    )
    if not match or (phases is not None and match.group(1) not in phases):
        raise ValueError("Invalid replay image name")
    return value


class PriorityGate:
    """Serialize the model, preferring waiting live requests over background work."""

    def __init__(self):
        self.condition = threading.Condition()
        self.busy = False
        self.foreground = 0

    @contextmanager
    def use(self, *, background=False):
        with self.condition:
            if not background:
                self.foreground += 1
            try:
                while self.busy or (background and self.foreground):
                    self.condition.wait()
                self.busy = True
            finally:
                if not background:
                    self.foreground -= 1
        try:
            yield
        finally:
            with self.condition:
                self.busy = False
                self.condition.notify_all()


class ReplayJobs:
    def __init__(
        self,
        root,
        metadata,
        gate,
        encode,
        commit,
        *,
        min_free_gib=90,
        start=True,
        before_online_commit=None,
        after_online_commit=None,
        spec: RobotSpec = NERO_SOCKET,
    ):
        self.spec = spec
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.metadata, self.gate = metadata, gate
        self.encode, self.commit = encode, commit
        self.before_online_commit = before_online_commit
        self.after_online_commit = after_online_commit
        self.min_free = int(min_free_gib * 1024**3)
        self.lock = threading.RLock()
        self.wakeup = threading.Event()
        self.stop = threading.Event()
        self.thread = None
        for path in self.root.glob("*/status.json"):
            status = read_json(path)
            if status["state"] in {"encoding", "committing", "queued"}:
                if status["state"] == "committing" and status["mode"] == "online":
                    # A crash during an optimizer burst is not safe to retry blindly.
                    status.update(
                        state="failed",
                        error="Interrupted online commit: inspect learner checkpoint before recovery",
                    )
                else:
                    status["state"] = "queued"
                atomic_json(path, status)
        if start:
            self.thread = threading.Thread(target=self._run, name="replay-encoder", daemon=True)
            self.thread.start()

    def space(self, extra=0):
        if shutil.disk_usage(self.root).free - extra < self.min_free:
            raise RuntimeError("Replay paused: disk would fall below 90 GiB free")

    def directory(self, job):
        return self.root / safe_id(job)

    def statuses(self):
        with self.lock:
            return [read_json(p) for p in sorted(self.root.glob("*/status.json"))]

    def status(self, job):
        with self.lock:
            return read_json(self.directory(job) / "status.json")

    def update(self, job, **fields):
        with self.lock:
            status = self.status(job)
            status.update(fields, updated_at=time.time())
            atomic_json(self.directory(job) / "status.json", status)
            return status

    def assert_begin(self):
        blockers = [
            s["job_id"]
            for s in self.statuses()
            if s["state"] == "collecting" or (s["mode"] == "online" and s["state"] not in {"done", "aborted"})
        ]
        if blockers:
            raise RuntimeError(f"Previous episode has not released/finished: {blockers}")

    def assert_admin_idle(self):
        blockers = [s["job_id"] for s in self.statuses() if s["state"] not in TERMINAL]
        if blockers:
            raise RuntimeError(f"Wait for replay jobs before bootstrap/activate: {blockers}")

    def begin(self, job, header):
        with self.lock:
            directory = self.directory(job)
            mode = header.get("mode")
            if mode not in {"warmup", "online"}:
                raise ValueError("Only warmup/online episodes can be staged")
            if type(header.get("audit_only", False)) is not bool:
                raise ValueError("audit_only must be boolean")
            if header.get("audit_only") and (mode != "warmup" or not job.startswith("audit_")):
                raise ValueError("Dry-run jobs require audit_ prefix and warmup mode")
            for key in HEADER_KEYS:
                if header.get(key) != self.metadata[key]:
                    raise ValueError(f"Replay contract mismatch: {key}")
            if (directory / "header.json").exists():
                if read_json(directory / "header.json") != header:
                    raise ValueError("Job id reused with a different header")
                return self.status(job)
            self.assert_begin()
            if sum(s["state"] not in TERMINAL for s in self.statuses()) >= 16:
                raise RuntimeError("Replay backlog reached 16 episodes; wait before collecting")
            self.space()
            directory.mkdir(parents=True, exist_ok=True)
            atomic_json(directory / "header.json", header)
            atomic_json(
                directory / "status.json",
                {
                    "job_id": job,
                    "mode": mode,
                    "state": "collecting",
                    "encoded": 0,
                    "total": 0,
                    "results": {},
                    "audit_only": header.get("audit_only", False),
                    "created_at": time.time(),
                    "updated_at": time.time(),
                },
            )
            return self.status(job)

    def upload(self, job, files):
        with self.lock:
            directory = self.directory(job)
            status = self.status(job)
            if status["state"] not in {"collecting", "uploading"}:
                raise ValueError("Uploads only allowed before sealing")
            if not isinstance(files, list) or not 1 <= len(files) <= 16:
                raise ValueError("Upload requires 1..16 JPEG files")
            if sum(len(f["data"]) for f in files) > 2 * 1024**2:
                raise ValueError("Upload batch exceeds 2 MiB")
            acknowledged = {}
            for item in files:
                name, data = safe_image(item["name"], self.spec.phases), item["data"]
                if not isinstance(data, bytes) or not 1 <= len(data) <= 1024**2:
                    raise ValueError("Invalid JPEG payload")
                sha = digest(data)
                if sha != item["sha256"]:
                    raise ValueError("JPEG checksum mismatch")
                target = directory / name
                if target.exists():
                    if digest(target.read_bytes()) != sha:
                        raise ValueError("Image name reused with different bytes")
                else:
                    self.space(len(data) + 1024**2)
                    temporary = target.with_suffix(".tmp")
                    with temporary.open("wb") as stream:
                        stream.write(data)
                        stream.flush()
                        os.fsync(stream.fileno())
                    os.replace(temporary, target)
                acknowledged[name] = sha
            return acknowledged

    def validate_manifest(self, job, manifest):
        directory = self.directory(job)
        header = read_json(directory / "header.json")
        if manifest.get("hardware_released") is not True or manifest.get("mode") != header["mode"]:
            raise ValueError("Only safely released episodes may be sealed")
        phases = manifest.get("phases")
        if not isinstance(phases, dict) or not phases or not set(phases) <= set(self.spec.phases):
            raise ValueError("Invalid phase manifest")
        for phase, value in phases.items():
            actions = np.asarray(value["actions"], dtype=np.float32)
            sources, records = value["sources"], value["records"]
            if actions.ndim != 2 or actions.shape[1] != self.spec.action_dim or not 1 <= len(actions) <= 108000:
                raise ValueError("Invalid action shape/count")
            if (
                not np.isfinite(actions).all()
                or len(sources) != len(actions)
                or any(s not in {"human", "autonomous"} for s in sources)
            ):
                raise ValueError("Invalid actions or sources")
            if type(value["success"]) is not bool:
                raise ValueError("Explicit boolean outcome required")
            exclude = value.get("exclude")
            if exclude is not None and (len(exclude) != len(actions) or any(type(x) is not bool for x in exclude)):
                raise ValueError("exclude must be one boolean per action")
            expected = list(range(0, len(actions), 2)) + [len(actions)]
            if [r["index"] for r in records] != expected:
                raise ValueError("Stride-2 observation coverage mismatch")
            previous = None
            for number, record in enumerate(records):
                state = np.asarray(record["state"], dtype=np.float32)
                timestamp = record["timestamp"]
                if state.shape != (self.spec.action_dim,) or not np.isfinite(state).all() or not np.isfinite(timestamp):
                    raise ValueError("Invalid observation")
                if previous is not None and timestamp <= previous:
                    raise ValueError("Observation timestamps must increase")
                previous = timestamp
                kind = "terminal" if number == len(records) - 1 else f"step_{record['index']:05d}"
                for camera in ("fixed", "wrist"):
                    image = record[camera]
                    name = safe_image(image["name"], self.spec.phases)
                    if name != f"{phase}_{kind}_{camera}.jpg":
                        raise ValueError("Camera/phase/index mapping mismatch")
                    path = directory / name
                    if not path.is_file() or digest(path.read_bytes()) != image["sha256"]:
                        raise ValueError(f"Missing or corrupt staged image {name}")

    def seal(self, job, manifest):
        with self.lock:
            directory = self.directory(job)
            path = directory / "manifest.json"
            if path.exists():
                if canonical(read_json(path)) != canonical(manifest):
                    raise ValueError("Sealed job content cannot change")
                return self.status(job)
            if self.status(job)["state"] != "uploading":
                raise ValueError("Cannot seal this job")
            self.validate_manifest(job, manifest)
            self.space(10 * 1024**2)
            atomic_json(path, manifest)
            result = self.update(
                job, state="queued", total=sum(len(p["records"]) for p in manifest["phases"].values())
            )
            self.wakeup.set()
            return result

    def abort(self, job):
        with self.lock:
            status = self.status(job)
            if status["state"] not in {"collecting", "uploading", "aborted"}:
                raise ValueError("Cannot abort a sealed episode")
            return self.update(job, state="aborted")

    def dispatch(self, request):
        command, job = request["command"], request.get("job_id")
        if command == "replay_jobs":
            return {"ok": True, "jobs": self.statuses()}
        if command == "replay_begin":
            return {"ok": True, "job": self.begin(job, request["header"])}
        if command == "replay_upload":
            return {"ok": True, "files": self.upload(job, request["files"])}
        if command == "replay_release":
            if request.get("hardware_released") is not True:
                raise ValueError("Hardware release acknowledgement required")
            status = self.status(job)
            if status["state"] == "collecting":
                status = self.update(job, state="uploading")
            return {"ok": True, "job": status}
        if command == "replay_seal":
            return {"ok": True, "job": self.seal(job, request["manifest"])}
        if command == "replay_job_status":
            return {"ok": True, "job": self.status(job)}
        if command == "replay_abort":
            return {"ok": True, "job": self.abort(job)}
        raise ValueError("Unknown replay command")

    def _run(self):
        while not self.stop.is_set():
            queued = [s for s in self.statuses() if s["state"] == "queued"]
            if queued:
                self.process(queued[0]["job_id"])
            else:
                self.wakeup.wait(0.5)
                self.wakeup.clear()

    def process(self, job):
        """Resume feature caches; commit each phase with original stable commit id."""
        started = time.monotonic()
        directory = self.directory(job)
        try:
            manifest = read_json(directory / "manifest.json")
            self.validate_manifest(job, manifest)
            self.update(job, state="encoding")
            completed = 0
            for phase, value in manifest["phases"].items():
                encoded, previous = {}, None
                for record in value["records"]:
                    if self.stop.is_set():
                        self.update(job, state="queued")
                        return
                    cache = directory / f"{phase}_encoded_{record['index']:06d}.npz"
                    if cache.exists():
                        with np.load(cache, allow_pickle=False) as data:
                            feature = {key: data[key].copy() for key in ("state_feature", "reference")}
                    else:
                        self.space(1024**2)
                        state = np.asarray(record["state"], dtype=np.float32)
                        velocity = (
                            np.zeros(self.spec.action_dim, dtype=np.float32)
                            if previous is None
                            else (state - np.asarray(previous["state"], dtype=np.float32))
                            / max(1e-3, record["timestamp"] - previous["timestamp"])
                        )
                        import cv2

                        images = {}
                        for camera in ("fixed", "wrist"):
                            bgr = cv2.imread(str(directory / record[camera]["name"]))
                            if bgr is None or bgr.shape != tuple(self.spec.image_shape):
                                raise ValueError(f"Replay JPEG shape must be {tuple(self.spec.image_shape)} RGB")
                            images[camera] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        with self.gate.use(background=True):
                            feature = self.encode(state=state, velocity=velocity, **images)
                        temporary = cache.with_suffix(".tmp")
                        with temporary.open("wb") as stream:
                            np.savez_compressed(stream, **feature)
                        os.replace(temporary, cache)
                        # Give incoming network requests an opportunity to queue.
                        time.sleep(0.01)
                    encoded[record["index"]] = feature
                    previous = record
                    completed += 1
                    self.update(job, encoded=completed, active_phase=phase)
                batch, audit = build_stride2_batch(
                    actions_absolute=np.asarray(value["actions"], dtype=np.float32),
                    sources=value["sources"],
                    encoded=encoded,
                    terminal_pose=np.asarray(value["records"][-1]["state"], dtype=np.float32),
                    success=value["success"],
                    chunk_size=self.metadata["rl_chunk_size"],
                    spec=self.spec,
                    exclude=value.get("exclude"),
                )
                self.space(sum(a.nbytes for a in batch.values()) + 512 * 1024**2)
                target = directory / f"{phase}_replay_batch.npz"
                with target.with_suffix(".tmp").open("wb") as stream:
                    np.savez_compressed(stream, **batch)
                os.replace(target.with_suffix(".tmp"), target)
                atomic_json(directory / f"{phase}_stride_audit.json", audit)
            # Finish encoding BOTH phases before any online optimizer changes.
            if manifest["mode"] == "online" and self.before_online_commit is not None:
                # Both phases are captured together before replay/optimizer mutation.
                with self.gate.use(background=True):
                    history = self.before_online_commit(job)
                self.update(job, pre_update_checkpoint=history)
            self.update(job, state="committing")
            for phase, value in manifest["phases"].items():
                status = self.status(job)
                if phase in status["results"]:
                    continue
                with np.load(directory / f"{phase}_replay_batch.npz", allow_pickle=False) as data:
                    batch = {key: data[key].copy() for key in data.files}
                audit = read_json(directory / f"{phase}_stride_audit.json")
                if self.status(job)["audit_only"]:
                    result = {"ok": True, "audit_only": True, "updates_completed": 0, "stride_audit": audit}
                else:
                    with self.gate.use(background=True):
                        result = self.commit(
                            {
                                "phase": phase,
                                "command": "commit_phase_episode",
                                "commit_id": f"{job}:{phase}",
                                "collection_mode": manifest["mode"],
                                "success": value["success"],
                                "batch": batch,
                                "stride_audit": audit,
                                "operator_note": f"hardware_run={job}; remote-background-v1",
                            }
                        )
                results = self.status(job)["results"]
                results[phase] = result
                self.update(job, results=results)
            self.update(job, state="done", processing_s=time.monotonic() - started)
            if manifest["mode"] == "online" and self.after_online_commit is not None:
                try:
                    with self.gate.use(background=True):
                        retention = self.after_online_commit()
                    self.update(job, checkpoint_retention=retention)
                except Exception as exc:
                    # A cleanup problem must NOT relabel a committed/trained job as failed.
                    self.update(job, checkpoint_retention_warning=f"{type(exc).__name__}: {exc}")
                    traceback.print_exc()
        except Exception as exc:
            self.update(
                job, state="failed", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()
            )
            traceback.print_exc()

    def close(self):
        self.stop.set()
        self.wakeup.set()
        if self.thread:
            self.thread.join()

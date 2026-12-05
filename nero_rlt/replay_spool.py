"""Windows durable JPEG uploader (NERO fork). Separate process; never accesses hardware.

It can outlive the collection command. Sealed manifests are retried without
duplicating replay. A collecting/aborted manifest can never authorize commit.
"""

from __future__ import annotations
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .replay_jobs import HEADER_KEYS, safe_image
from .local_io import atomic_json, read_json
from .transport import RemoteRLTTransport

SPOOL = "remote_replay_spool.json"
PROGRESS = "remote_replay_progress.json"


def header_for(args, metadata):
    return {
        "mode": args.mode,
        **{key: metadata[key] for key in HEADER_KEYS},
    }


DEFERRED = "deferred"


def create_spool(args, run_dir, metadata, job_id=None, origin=None):
    """metadata=None -> deferred spool (NERO fork): collected without an RLT service (e.g. warmup against the plain
    VLA server). The uploader binds it to the first service it talks to; the service re-encodes reference + token
    from the stored observations, so the data does not depend on which base produced the actions."""
    deferred = metadata is None
    header = {"mode": args.mode, DEFERRED: True} if deferred else header_for(args, metadata)
    atomic_json(
        run_dir / SPOOL,
        {
            "version": 1,
            "state": "collecting",
            "endpoint": DEFERRED if deferred else args.service_endpoint,
            "header": header,
            "job_id": job_id or run_dir.name,
            "origin": origin or "live",
            "created_at": time.time(),
        },
    )


def seal_spool(args, run_dir, trajectories):
    phases = {}
    for phase, trajectory in trajectories.items():
        if trajectory.outcome is None or not trajectory.actions or trajectory.terminal is None:
            continue
        records = []
        for obs in [trajectory.observations[k] for k in sorted(trajectory.observations)] + [
            trajectory.terminal
        ]:
            value = {"index": obs.index, "timestamp": obs.timestamp, "state": obs.state.tolist()}
            for camera, path in (("fixed", obs.fixed_path), ("wrist", obs.wrist_path)):
                data = path.read_bytes()
                value[camera] = {"name": safe_image(path.name), "sha256": hashlib.sha256(data).hexdigest()}
            records.append(value)
        phases[phase] = {
            "actions": [a.tolist() for a in trajectory.actions],
            "sources": trajectory.sources,
            "records": records,
            "success": bool(trajectory.outcome),
        }
        exclude = getattr(trajectory, "exclude", None)
        if exclude is not None and any(exclude):
            if len(exclude) != len(trajectory.actions):
                raise ValueError(f"{phase}: exclude length mismatch")
            phases[phase]["exclude"] = [bool(x) for x in exclude]
    if not phases:
        raise RuntimeError("No complete phase to enqueue")
    spool = read_json(run_dir / SPOOL)
    spool.update(state="sealed", manifest={"mode": args.mode, "hardware_released": True, "phases": phases})
    atomic_json(run_dir / SPOOL, spool)


def abort_spool(run_dir):
    path = run_dir / SPOOL
    if path.exists():
        spool = read_json(path)
        if spool["state"] == "collecting":
            spool["state"] = "aborted"
            atomic_json(path, spool)


def launch_uploader(args):
    log = args.runs_root / "replay_uploader.log"
    with log.open("ab") as stream:
        subprocess.Popen(
            [
                sys.executable,
                "-m",
                "nero_rlt.replay_spool",
                "--runs-root",
                str(args.runs_root),
                "--endpoint",
                args.service_endpoint,
            ],
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=stream,
            close_fds=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )


def wait_for_job(run_dir, *, timeout=1800):
    started, last, last_warning = time.monotonic(), None, -float("inf")
    while True:
        if time.monotonic() - started > timeout:
            raise TimeoutError(f"Replay still pending; files preserved at {run_dir}")
        path = run_dir / PROGRESS
        try:
            progress = read_json(path) if path.exists() else {"state": "waiting-for-uploader"}
        except (PermissionError, FileNotFoundError, json.JSONDecodeError) as exc:
            if time.monotonic() - last_warning > 5:
                print(
                    f"Replay progress temporarily unreadable; retrying, NOT assuming completion: {exc}",
                    flush=True,
                )
                last_warning = time.monotonic()
            time.sleep(0.25)
            continue
        summary = (
            progress.get("state"),
            progress.get("uploaded_files"),
            progress.get("encoded"),
            progress.get("total"),
            progress.get("error"),
        )
        if summary != last:
            print(f"Replay {run_dir.name}: {summary}", flush=True)
            last = summary
        if progress.get("state") == "done":
            return progress
        if progress.get("state") in {"failed", "aborted"}:
            raise RuntimeError(f"Replay job not completed: {progress}")
        if time.monotonic() - started > timeout:
            raise TimeoutError(f"Replay still pending; files preserved at {run_dir}")
        time.sleep(1)


def spool_paths(root):
    """run dirs (*/SPOOL), multi-attempt runs (*/rlt_attempt_*/SPOOL) and import roots (*/*/SPOOL)."""
    root = Path(root)
    seen = {p.resolve(): p for p in root.glob(f"*/{SPOOL}")}
    for p in root.glob(f"*/*/{SPOOL}"):
        seen.setdefault(p.resolve(), p)
    return [seen[k] for k in sorted(seen) if "_discarded" not in seen[k].relative_to(root).parts]


def pending_local(root, endpoint):
    result = []
    for path in spool_paths(root):
        try:
            spool = read_json(path)
            if spool["endpoint"] not in {endpoint, DEFERRED}:
                continue
            progress_path = path.parent / PROGRESS
            progress = read_json(progress_path) if progress_path.exists() else {}
        except (PermissionError, FileNotFoundError, json.JSONDecodeError) as exc:
            print(f"Replay scan deferred for {path.parent.name}: {exc}", flush=True)
            continue
        if progress.get("state") not in {"done", "aborted"}:
            result.append((path.parent, spool, progress))
    return result


class Uploader:
    def __init__(self, root, endpoint, request=None):
        self.root, self.endpoint = Path(root), endpoint
        self.transport = RemoteRLTTransport(endpoint, "raw", allow_lan=True) if request is None else None
        self.request = request or self.transport.request
        self.ack = {}
        self.released = set()
        self.finished = set()
        self.max_active = 12  # < the service backlog cap of 16 non-terminal jobs

    def wire_image(self, path):
        # Preserve original q92 files. Reproduce the previous replay wire
        # codec (decode local JPEG -> Pillow q85) once in this CPU worker,
        # cache it, and upload its bytes directly. No work on the control loop.
        target = path.parent.parent / "stride2_upload85" / path.name
        if not target.exists():
            import cv2
            from .jpeg_transport import encode_jpeg_rgb

            bgr = cv2.imread(str(path))
            if bgr is None or bgr.shape != (480, 640, 3):
                raise ValueError(f"Invalid local replay image {path}")
            data = encode_jpeg_rgb(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), quality=85)
            target.parent.mkdir(exist_ok=True)
            temporary = target.with_suffix(".tmp")
            temporary.write_bytes(data)
            os.replace(temporary, target)
        return target.read_bytes()

    def wire_manifest(self, directory, manifest):
        value = copy.deepcopy(manifest)
        value["replay_image_codec"] = "source-jpeg92-to-pillow-jpeg85"
        for phase in value["phases"].values():
            for record in phase["records"]:
                for camera in ("fixed", "wrist"):
                    image = record[camera]
                    image["source_sha256"] = image["sha256"]
                    image["sha256"] = hashlib.sha256(
                        self.wire_image(directory / "stride2_images" / image["name"])
                    ).hexdigest()
        atomic_json(directory / "remote_replay_wire_manifest.json", value)
        return value

    def foreground_busy(self):
        path = self.root / ".replay_live_infer"
        try:
            return time.time() - path.stat().st_mtime < 60
        except FileNotFoundError:
            return False

    def step(self, directory, spool, progress):
        job = spool["job_id"]

        def call(command, **fields):
            return self.request({"command": command, "job_id": job, **fields})

        if self.foreground_busy():
            return
        if spool.get("header", {}).get(DEFERRED):
            if spool["state"] == "aborted":
                atomic_json(directory / PROGRESS, {"state": "aborted", "job_id": spool["job_id"],
                                                   "updated_at": time.time()})
                return
            if spool["state"] != "sealed":
                return  # still collecting locally: nothing to bind yet
            metadata = self.request({"command": "metadata"})["metadata"]
            header = {"mode": spool["header"]["mode"], **{key: metadata[key] for key in HEADER_KEYS}}
            spool = {**spool, "endpoint": self.endpoint, "header": header, "bound_at": time.time()}
            atomic_json(directory / SPOOL, spool)
        try:
            # This also validates model identity before any bytes are sent.
            if job not in self.ack and len(self.ack.keys() - self.finished) >= self.max_active:
                return  # service backlog cap (16): only open a new job when an earlier one has finished
            if job not in self.ack:
                status = call("replay_begin", header=spool["header"])["job"]
                self.ack[job] = {}
                if status["state"] != "collecting":
                    self.released.add(job)
            else:
                status = None
            if spool["state"] == "aborted":
                status = call("replay_abort")["job"]
            elif progress.get("state") in {"queued", "encoding", "committing", "failed", "done"} or (
                status and status["state"] in {"queued", "encoding", "committing", "failed", "done"}
            ):
                status = call("replay_job_status")["job"]
            else:
                if spool["state"] == "sealed" and job not in self.released:
                    call("replay_release", hardware_released=True)
                    self.released.add(job)
                files, size = [], 0
                # Small bounded writes while live; bigger batches after release.
                live = any(read_json(p).get("state") == "collecting" for p in spool_paths(self.root))
                budget = 256 * 1024 if live else 1536 * 1024
                for path in sorted((directory / "stride2_images").glob("*.jpg")):
                    if path.name.endswith(".writing.jpg"):
                        continue
                    name = safe_image(path.name)
                    if name in self.ack[job]:
                        continue
                    data = self.wire_image(path)
                    sha = hashlib.sha256(data).hexdigest()
                    if files and (size + len(data) > budget or len(files) >= 16):
                        break
                    files.append({"name": name, "sha256": sha, "data": data})
                    size += len(data)
                if files:
                    if self.foreground_busy():
                        return
                    response = call("replay_upload", files=files)
                    if response["files"] != {f["name"]: f["sha256"] for f in files}:
                        raise RuntimeError("Remote upload acknowledgement mismatch")
                    self.ack[job].update(response["files"])
                    status = {
                        "state": "uploading",
                        "uploaded_files": len(self.ack[job]),
                        "last_upload_bytes": size,
                        "last_upload_timing": response.get("client_timing", {}),
                        "last_upload_server_timing": response.get("server_timing", {}),
                    }
                elif spool["state"] == "sealed":
                    status = call("replay_seal", manifest=self.wire_manifest(directory, spool["manifest"]))[
                        "job"
                    ]
                else:
                    status = {"state": "collecting", "uploaded_files": len(self.ack[job])}
            if status.get("state") in {"done", "failed", "aborted"}:
                self.finished.add(job)
            atomic_json(directory / PROGRESS, {**status, "job_id": job, "updated_at": time.time()})
        except Exception as exc:
            # Preserve the last server state. Retrying upload/status/seal is safe;
            # the remote server never automatically replays an uncertain update.
            atomic_json(
                directory / PROGRESS,
                {
                    **progress,
                    "job_id": job,
                    "error": f"{type(exc).__name__}: {exc}",
                    "updated_at": time.time(),
                },
            )
            print(f"{job}: retryable transport/staging error: {exc}", flush=True)
            time.sleep(2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--idle-exit-seconds", type=float, default=120)
    args = parser.parse_args()
    args.runs_root.mkdir(parents=True, exist_ok=True)
    lock_path = args.runs_root / ".replay_uploader.lock"
    # OS releases this lock after a crash, unlike a stale PID file.
    with lock_path.open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt

            if lock_path.stat().st_size == 0:
                lock.write(b"0")
                lock.flush()
            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                return 0
        else:
            import fcntl

            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                return 0
        uploader = Uploader(args.runs_root, args.endpoint)
        idle = time.monotonic()
        while True:
            pending = pending_local(args.runs_root, args.endpoint)
            if not pending:
                if time.monotonic() - idle > args.idle_exit_seconds:
                    return 0
            else:
                idle = time.monotonic()
                # jobs the service already opened first (e.g. after an uploader restart), so a fresh job never
                # waits behind the service backlog cap while opened ones sit idle
                pending.sort(key=lambda item: 0 if item[2].get("state") or item[2].get("uploaded_files") else 1)
                for directory, spool, progress in pending:
                    try:
                        uploader.step(directory, spool, progress)
                    except (PermissionError, FileNotFoundError) as exc:
                        print(
                            f"Replay local I/O deferred; worker will retry {directory.name}: {exc}",
                            flush=True,
                        )
            time.sleep(0.25)


if __name__ == "__main__":
    raise SystemExit(main())

"""Three episode-level pre-update checkpoint pairs, plus explicitly pinned pairs.

No camera/network/GPU inference. Caller holds the existing learner gate, and
capture runs only after hardware release, before either phase is committed.
"""

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os
import re
import shutil
import uuid

import torch


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())


def safe_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,110}", value):
        raise ValueError("Invalid checkpoint episode id")
    return value


class CheckpointHistory:
    def __init__(self, run_root, metadata, *, keep=3, min_free_gib=90, phases=("grasp", "insert")):
        self.phases = tuple(phases)
        self.run_root = Path(run_root).resolve()
        self.root = self.run_root / "checkpoint_history"
        self.rolling = self.root / "rolling"
        self.pinned = self.root / "pinned"
        self.keep = keep
        self.min_free = int(min_free_gib * 1024**3)
        self.metadata = metadata
        if keep < 1:
            raise ValueError("keep must be positive")
        for folder in (self.rolling, self.pinned):
            folder.mkdir(parents=True, exist_ok=True)

    def _space(self, extra):
        if shutil.disk_usage(self.root).free - extra - 16 * 1024**2 < self.min_free:
            raise RuntimeError("Checkpoint history would breach disk reserve; no learning started")

    def _entries(self, root):
        result = []
        for path in root.glob("*/manifest.json"):
            if path.parent.name.startswith(".") or path.parent.is_symlink():
                continue
            item = read(path)
            if item.get("schema") == "pi05-preupdate-pair-v1" and item.get("job_id") == path.parent.name:
                result.append((path.parent, item))
        return sorted(result, key=lambda p: (p[1]["captured_at"], p[0].name))

    def list(self):
        def compact(entry):
            path, m = entry
            return {
                "job_id": m["job_id"],
                "captured_at": m["captured_at"],
                "path": str(path),
                "actor_versions": {p: m["phases"][p]["summary"]["actor_version"] for p in self.phases},
                "update_steps": {p: m["phases"][p]["summary"]["update_step"] for p in self.phases},
                "kind": m["kind"],
            }

        return {
            "keep_completed_rounds": self.keep,
            "rolling": [compact(x) for x in self._entries(self.rolling)],
            "pinned": [compact(x) for x in self._entries(self.pinned)],
        }

    def _verify_files(self, directory, manifest):
        for phase in self.phases:
            if digest(directory / f"{phase}.pt") != manifest["phases"][phase]["sha256"]:
                raise RuntimeError("Historical checkpoint checksum mismatch")

    def capture(self, job_id, learners):
        """Idempotent pre-update save. Does not prune or mutate any learner."""
        job_id = safe_id(job_id)
        target = self.rolling / job_id
        summaries = {p: learners[p].summary() for p in self.phases}
        if target.exists():
            m = read(target / "manifest.json")
            if any(m["phases"][p]["summary"] != summaries[p] for p in summaries):
                raise RuntimeError("Episode history already exists with different learner state")
            self._verify_files(target, m)
            return {
                "job_id": job_id,
                "path": str(target),
                "duplicate": True,
                "actor_versions": {p: summaries[p]["actor_version"] for p in summaries},
            }
        files = {p: learners[p].checkpoint_root / "latest.pt" for p in summaries}
        self._space(sum(p.stat().st_size for p in files.values()))
        staging = self.rolling / (".pending_" + uuid.uuid4().hex)
        staging.mkdir(exist_ok=False)
        m = {
            "schema": "pi05-preupdate-pair-v1",
            "kind": "rollout_weights_before_episode_update",
            "job_id": job_id,
            "captured_at": datetime.now(timezone.utc).isoformat(),
            "source_run_root": str(self.run_root),
            "metadata": self.metadata,
            "rng_state_saved": False,
            "phases": {},
        }
        for phase, source in files.items():
            copied = staging / f"{phase}.pt"
            shutil.copy2(source, copied)
            checkpoint = torch.load(copied, map_location="cpu", weights_only=False)
            summary = summaries[phase]
            if (
                checkpoint["phase"] != phase
                or checkpoint["summary"] != summary
                or checkpoint["agent"]["update_step"] != summary["update_step"]
            ):
                raise RuntimeError("Saved checkpoint differs from live pre-update learner")
            required = (
                "actor",
                "actor_target",
                "q1",
                "q2",
                "q1_target",
                "q2_target",
                "actor_optimizer",
                "critic_optimizer",
                "config",
            )
            if not all(k in checkpoint["agent"] for k in required):
                raise RuntimeError("Incomplete actor/critic/optimizer checkpoint")
            episodes = [dict(e) for e in learners[phase].episodes]
            if len(episodes) != summary["episodes"]:
                raise RuntimeError("Replay count drift")
            # Original replay NPZ files are immutable and are NOT pruned here.
            m["phases"][phase] = {
                "file": copied.name,
                "sha256": digest(copied),
                "summary": summary,
                "replay_manifest_prefix": episodes,
            }
        write(staging / "manifest.json", m)
        os.replace(staging, target)
        return {
            "job_id": job_id,
            "path": str(target),
            "duplicate": False,
            "actor_versions": {p: summaries[p]["actor_version"] for p in summaries},
        }

    def prune(self):
        """Only oldest complete, unpinned history pairs; never live/milestone files.

        Called AFTER a successful episode update. Failed transactions keep their
        pre-update evidence even if that temporarily exceeds the three-pair cap.
        """
        entries = self._entries(self.rolling)
        removed = []
        for directory, _ in entries[: -self.keep]:
            safe_id(directory.name)
            if directory.is_symlink() or directory.resolve().parent != self.rolling.resolve():
                raise RuntimeError("Refusing history prune outside its exact root")
            children = list(directory.iterdir())
            if {p.name for p in children} != {"manifest.json", *(f"{p}.pt" for p in self.phases)}:
                raise RuntimeError("Unexpected historical files; preserving directory")
            if any(p.is_symlink() or not p.is_file() for p in children):
                raise RuntimeError("Refusing to remove non-regular history files")
            # Exact owned files only; no recursive deletion or glob deletion.
            for path in children:
                path.unlink()
            directory.rmdir()
            removed.append(directory.name)
        return {"removed_rolling_episodes": removed, "retained": len(self._entries(self.rolling))}

    def pin(self, job_id):
        job_id = safe_id(job_id)
        target = self.pinned / job_id
        if target.exists():
            m = read(target / "manifest.json")
            self._verify_files(target, m)
            return {"job_id": job_id, "path": str(target), "already_pinned": True}
        source = self.rolling / job_id
        if not source.is_dir() or source.is_symlink():
            raise ValueError("Requested round is not in retained history")
        m = read(source / "manifest.json")
        self._verify_files(source, m)
        self._space(sum((source / f"{p}.pt").stat().st_size for p in self.phases))
        staging = self.pinned / (".pending_" + uuid.uuid4().hex)
        shutil.copytree(source, staging)
        self._verify_files(staging, m)
        os.replace(staging, target)
        return {
            "job_id": job_id,
            "path": str(target),
            "already_pinned": False,
            "actor_versions": {p: m["phases"][p]["summary"]["actor_version"] for p in self.phases},
        }

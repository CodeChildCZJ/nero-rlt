from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import threading
from typing import Any

import numpy as np
import torch

from .agent import OnlineRLTAgent, OnlineRLTConfig
from .common import (
    atomic_json,
    atomic_torch_save,
    jsonable,
    read_json,
    replay_batch_sha256,
    sha256_file,
)


def logged_training_metrics(value: dict[str, Any], policy_delay: int) -> dict[str, Any]:
    """Encode delayed actor metrics as null while rejecting real NaN/Inf."""
    result = jsonable(value)
    step = float(result["update_step"])
    if not math.isfinite(step) or not step.is_integer() or step < 1 or policy_delay < 1:
        raise ValueError("Invalid optimizer step / policy delay")
    actor_updated = int(step) % policy_delay == 0
    actor_keys = {"actor_loss", "actor_q_mean", "bc_loss"}
    for key in ("critic_loss", "q1_mean", "q2_mean", "target_q_mean", *sorted(actor_keys)):
        metric = result[key]
        skipped = key in actor_keys and not actor_updated
        if skipped and (metric is None or math.isnan(float(metric))):
            result[key] = None
        elif metric is None or not math.isfinite(float(metric)):
            raise FloatingPointError(f"Nonfinite training metric {key} at update {int(step)}")
    result["actor_updated"] = actor_updated
    json.dumps(result, allow_nan=False)
    return result


class PhaseLearner:
    """Durable replay and learner state for one independently rewarded phase."""

    def __init__(self, phase: str, root: Path, config: OnlineRLTConfig, args: argparse.Namespace,
                 phase_index: int = 0):
        self.phase = phase
        # NERO fork: one lock serializes actor inference and optimizer steps (needed by update_mode="async",
        # where a background thread trains while the robot keeps collecting).
        self.lock = threading.RLock()
        self.pending_updates = 0
        self.args = args
        self.root = root / phase
        self.replay_root = self.root / "replay"
        self.checkpoint_root = self.root / "checkpoints"
        self.training_log = self.root / "training.jsonl"
        self.status_path = self.root / "status.json"
        self.replay_root.mkdir(parents=True, exist_ok=True)
        self.checkpoint_root.mkdir(parents=True, exist_ok=True)
        phase_seed = int(getattr(args, "seed", 1000)) + 1000 * int(phase_index)
        self.agent = OnlineRLTAgent(config, device=args.device, seed=phase_seed)
        self.online_enabled = False
        self.bootstrap_completed = False
        self.episodes: list[dict[str, Any]] = []
        self._load()
        self.write_status()

    def _load(self) -> None:
        manifests = sorted(self.replay_root.glob("episode_*.json"))
        files = sorted(self.replay_root.glob("episode_*.npz"))
        if len(manifests) != len(files):
            raise RuntimeError(f"{self.phase}: replay npz/json count mismatch")
        for data_path, manifest_path in zip(files, manifests, strict=True):
            if data_path.stem != manifest_path.stem:
                raise RuntimeError(f"{self.phase}: replay ordering mismatch")
            with np.load(data_path, allow_pickle=False) as data:
                batch = {key: data[key] for key in self.agent.replay.REQUIRED}
            self.agent.replay.add_batch(batch)
            self.episodes.append(read_json(manifest_path))
        latest = self.checkpoint_root / "latest.pt"
        if latest.is_file():
            value = torch.load(latest, map_location="cpu", weights_only=False)
            if value.get("phase") != self.phase:
                raise RuntimeError(f"{self.phase}: checkpoint phase drift")
            self.agent.load_checkpoint(value["agent"])
            self.online_enabled = bool(value.get("online_enabled", False))
            self.bootstrap_completed = bool(value.get("bootstrap_completed", False))

    def summary(self) -> dict[str, Any]:
        warmup = [item for item in self.episodes if item["collection_mode"] == "warmup"]
        result = {
            "phase": self.phase,
            "online_enabled": self.online_enabled,
            "episodes": len(self.episodes),
            "warmup_episodes": len(warmup),
            "warmup_successes": sum(bool(item["success"]) for item in warmup),
            "transitions": len(self.agent.replay),
            "update_step": self.agent.update_step,
            "actor_version": self.agent.update_step // self.agent.config.policy_delay,
            "bootstrap_completed": self.bootstrap_completed,
            "beta": self.agent.config.beta,
            "actor_mode": self.agent.config.actor_mode,
            "update_mode": getattr(self.args, "update_mode", "episode"),
            "pending_updates": int(self.pending_updates),
            "warmup_requirements": {
                "episodes": self.args.warmup_episodes,
                "successes": self.args.warmup_successes,
                "transitions": self.args.warmup_transitions,
            },
        }
        result["warmup_ready"] = (
            result["warmup_episodes"] >= self.args.warmup_episodes
            and result["warmup_successes"] >= self.args.warmup_successes
            and result["transitions"] >= self.args.warmup_transitions
        )
        result["bootstrap_ready"] = result["warmup_ready"] and not self.bootstrap_completed
        return result

    def write_status(self) -> None:
        atomic_json(
            self.status_path,
            {"schema_version": 1, "updated_at": datetime.now().astimezone().isoformat(), **self.summary()},
        )

    def save(self) -> None:
        atomic_torch_save(
            self.checkpoint_root / "latest.pt",
            {
                "schema_version": 1,
                "phase": self.phase,
                "saved_at": datetime.now().astimezone().isoformat(),
                "online_enabled": self.online_enabled,
                "bootstrap_completed": self.bootstrap_completed,
                "agent": self.agent.checkpoint(),
                "summary": self.summary(),
            },
        )
        self.write_status()

    def _commit_locked(self, request: dict[str, Any]) -> dict[str, Any]:
        mode = str(request.get("collection_mode"))
        if mode not in {"warmup", "online"}:
            raise ValueError("collection_mode must be warmup or online")
        success = bool(request.get("success"))
        raw = request.get("batch")
        if not isinstance(raw, dict):
            raise TypeError("commit_phase_episode requires a batch dictionary")
        batch = {key: np.asarray(raw[key], dtype=np.float32) for key in self.agent.replay.REQUIRED}
        count = int(batch["state"].shape[0])
        if count <= 0:
            raise ValueError("Refusing empty phase replay")
        expected_shapes = {
            "state": (count, self.agent.config.state_dim),
            "action": (count, self.agent.config.chunk_size, self.agent.config.action_dim),
            "reference": (count, self.agent.config.chunk_size, self.agent.config.action_dim),
            "reward": (count,),
            "next_state": (count, self.agent.config.state_dim),
            "next_reference": (count, self.agent.config.chunk_size, self.agent.config.action_dim),
            "done": (count,),
            "intervention": (count,),
        }
        for key, expected_shape in expected_shapes.items():
            if batch[key].shape != expected_shape:
                raise ValueError(
                    f"{self.phase}: replay {key} must be {expected_shape}, got {batch[key].shape}"
                )
            if not np.isfinite(batch[key]).all():
                raise ValueError(f"{self.phase}: replay {key} contains NaN or Inf")
        for key in ("done", "intervention"):
            if not np.all(np.isin(batch[key], (0.0, 1.0))):
                raise ValueError(f"{self.phase}: replay {key} must be binary")
        done = batch["done"] > 0.5
        if not np.any(done):
            raise ValueError("At least one terminal window is required")
        first_done = int(np.flatnonzero(done)[0])
        if not np.all(done[first_done:]) or np.any(done[:first_done]):
            raise ValueError("Terminal windows must form a final suffix")
        expected_reward = done.astype(np.float32) if success else np.zeros_like(batch["reward"])
        if not np.array_equal(batch["reward"], expected_reward):
            raise ValueError("Replay rewards do not match the phase outcome")

        commit_id = str(request.get("commit_id", "")).strip()
        if not commit_id:
            raise ValueError("A stable commit_id is required")
        digest = replay_batch_sha256(batch, self.agent.replay.REQUIRED)
        for previous in self.episodes:
            if previous["commit_id"] != commit_id:
                continue
            if previous["batch_sha256"] != digest:
                raise RuntimeError(f"Commit id {commit_id!r} was reused with different data")
            return {
                "ok": True,
                "duplicate": True,
                "phase": self.phase,
                "episode": previous,
                "status": self.summary(),
                "updates_completed": 0,
            }

        index = len(self.episodes)
        stem = f"episode_{index:06d}"
        data_path = self.replay_root / f"{stem}.npz"
        temporary = self.replay_root / f".{stem}.{os.getpid()}.npz.tmp"
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **batch)
        os.replace(temporary, data_path)
        manifest = {
            "schema_version": 1,
            "phase": self.phase,
            "episode_index": index,
            "created_at": datetime.now().astimezone().isoformat(),
            "collection_mode": mode,
            "success": success,
            "transitions": count,
            "terminal_windows": int(np.count_nonzero(done)),
            "intervention_transitions": int(np.count_nonzero(batch["intervention"] > 0.5)),
            "commit_id": commit_id,
            "batch_sha256": digest,
            "npz": data_path.name,
            "npz_sha256": sha256_file(data_path),
            "stride_audit": request.get("stride_audit"),
            "operator_note": str(request.get("operator_note", "")),
        }
        atomic_json(self.replay_root / f"{stem}.json", manifest)
        self.agent.replay.add_batch(batch)
        self.episodes.append(manifest)

        metrics: list[dict[str, Any]] = []
        if self.online_enabled and mode == "online" and getattr(self.args, "update_mode", "episode") == "async":
            # Paper: rollouts and learning run asynchronously. The budget is the same new_transitions x UTD,
            # spent by the server's learner thread (run_pending) while the next episode is collected.
            self.pending_updates += count * self.args.utd
        elif self.online_enabled and mode == "online":
            for _ in range(count * self.args.utd):
                value = self.agent.train_step()
                if value is not None:
                    metrics.append(logged_training_metrics(value, self.agent.config.policy_delay))
            if metrics:
                with self.training_log.open("a", encoding="utf-8") as stream:
                    for value in metrics:
                        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
        self.save()
        return {
            "ok": True,
            "phase": self.phase,
            "episode": manifest,
            "status": self.summary(),
            "updates_completed": len(metrics),
            "last_metrics": metrics[-1] if metrics else None,
        }

    def act(self, feature, reference, *, explore: bool, exploration_std_scale: float):
        with self.lock:
            return self.agent.act(feature, reference, explore=explore, exploration_std_scale=exploration_std_scale)

    def run_pending(self, max_steps: int = 25) -> int:
        """Async mode: spend up to max_steps of the queued update budget (each step holds the lock briefly)."""
        done = 0
        metrics = []
        while done < max_steps and self.pending_updates > 0:
            with self.lock:
                value = self.agent.train_step()
                self.pending_updates -= 1
            if value is None:
                self.pending_updates = 0
                break
            metrics.append(logged_training_metrics(value, self.agent.config.policy_delay))
            done += 1
        if metrics:
            with self.training_log.open("a", encoding="utf-8") as stream:
                for value in metrics:
                    stream.write(json.dumps({"async": True, **value}, ensure_ascii=False, allow_nan=False) + "\n")
        if done and self.pending_updates == 0:
            with self.lock:
                self.save()
        return done

    def _bootstrap_locked(self, count: int) -> dict[str, Any]:
        summary = self.summary()
        if self.online_enabled:
            raise RuntimeError(f"{self.phase}: refusing bootstrap after activation")
        if not summary["warmup_ready"]:
            raise RuntimeError(f"{self.phase}: warmup is incomplete: {summary}")
        if self.bootstrap_completed:
            return {"ok": True, "phase": self.phase, "already_completed": True, "status": summary}
        requested = count if count > 0 else len(self.agent.replay) * self.args.utd
        completed = 0
        last = None
        with self.training_log.open("a", encoding="utf-8") as stream:
            for _ in range(requested):
                value = self.agent.train_step()
                if value is None:
                    break
                value = logged_training_metrics(value, self.agent.config.policy_delay)
                completed += 1
                last = value
                stream.write(json.dumps({"phase": "bootstrap", **value}, allow_nan=False) + "\n")
        if completed != requested:
            raise RuntimeError(f"{self.phase}: bootstrap stopped at {completed}/{requested}")
        self.bootstrap_completed = True
        self.save()
        return {
            "ok": True,
            "phase": self.phase,
            "completed": completed,
            "last_metrics": last,
            "status": self.summary(),
        }

    def _activate_locked(self) -> dict[str, Any]:
        status = self.summary()
        if not status["warmup_ready"] or not self.bootstrap_completed:
            raise RuntimeError(f"{self.phase}: warmup/bootstrap is incomplete: {status}")
        self.online_enabled = True
        self.save()
        return {"ok": True, "phase": self.phase, "activated": True, "status": self.summary()}


def _locked(name):
    def method(self, *args, **kwargs):
        with self.lock:
            return getattr(self, f"_{name}_locked")(*args, **kwargs)

    method.__name__ = name
    return method


for _name in ("commit", "bootstrap", "activate"):
    setattr(PhaseLearner, _name, _locked(_name))

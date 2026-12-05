#!/usr/bin/env python3
"""NERO pi0.5 + multi-phase RLT service (fork of so101-pi05-rlt server.py, Apache-2.0).

Defaults follow the 145 so101-pi05-rlt recipe (frozen base, residual actor, per-phase learners, episode update
barrier, no exploration). Paper (arXiv 2604.23073) behaviours are switches, all off by default:

  --actor-mode direct        actor outputs the whole chunk (Eq. 4), reference is an input only
  --update-mode async        learner trains in a background thread while the next episode is collected
  --rl-phases insert         RL acts only in the listed (critical) phases; other phases always execute the VLA
                             reference (their data is still recorded so a phase can be enabled later)
  --max-exploration-scale X  clients may request Gaussian exploration std = 0.03 * scale (paper: small fixed std)
  (VLA co-fine-tuning with the token, alpha > 0, belongs to token training, not to this service.)

No robot driver lives here; the Windows realstack client owns hardware. Wire units = the `*_serve` config's
(deg + mm), absolute targets.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import threading
import time
import traceback
from typing import Any

import numpy as np

from .agent import OnlineRLTConfig
from .checkpoint_history import CheckpointHistory
from .common import atomic_json, jsonable, read_json
from .openpi_runtime import MockNeroRLTBackend, OpenPiNeroRLTBackend
from .phase_learner import PhaseLearner
from .replay_jobs import CAPABILITY as REPLAY_CAPABILITY, PriorityGate, ReplayJobs
from .spec import RobotSpec, make_state_feature, spec_for
from .wire import CAPABILITY, decode_request

PROTOCOL = "nero-pi05-rlt-multiphase-stride2-v1"
DEFAULT_RL_CHUNK_SIZE = 10
DEFAULT_BETAS = {"grasp": 100.0, "place": 30.0, "insert": 30.0}  # 145 recipe: grasp 100 / place 30
COLLECTION_MODES = {"held-shadow", "warmup", "online", "evaluation"}


def validate_observation(spec: RobotSpec, request: dict[str, Any]):
    state = np.asarray(request.get("state"), dtype=np.float32)
    velocity = np.asarray(request.get("velocity"), dtype=np.float32)
    fixed = np.asarray(request.get("fixed"))
    wrist = np.asarray(request.get("wrist"))
    if state.shape != (spec.action_dim,) or velocity.shape != (spec.action_dim,):
        raise ValueError(f"state and velocity must be ({spec.action_dim},)")
    shape = tuple(spec.image_shape)
    if fixed.shape != shape or wrist.shape != shape:
        raise ValueError(f"fixed/wrist images must be {shape}")
    if fixed.dtype != np.uint8 or wrist.dtype != np.uint8:
        raise TypeError("fixed/wrist images must be uint8 RGB")
    if not np.isfinite(state).all() or not np.isfinite(velocity).all():
        raise ValueError("state/velocity contain NaN or Inf")
    return state, velocity, fixed, wrist


def parse_phase_values(items: list[str] | None, phases: tuple[str, ...], default: dict[str, float] | float,
                       name: str) -> dict[str, float]:
    if isinstance(default, dict):
        result = {p: float(default.get(p, 30.0)) for p in phases}
    else:
        result = {p: float(default) for p in phases}
    for item in items or []:
        phase, sep, value = item.partition("=")
        if not sep or phase not in phases:
            raise ValueError(f"--{name} expects phase=value with phase in {phases}, got {item!r}")
        result[phase] = float(value)
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="socket", help="robot/task spec: socket (grasp,insert) | block")
    parser.add_argument("--backend", choices=("openpi", "mock"), default="openpi")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--allow-lan", action="store_true",
                        help="bind a non-loopback host (the service has NO authentication; prefer an SSH tunnel)")
    parser.add_argument("--port", type=int, default=18505)
    parser.add_argument("--openpi-root", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--checkpoint-id")
    parser.add_argument("--config", help="openpi *_serve config (deg+mm wire units)")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--token-checkpoint", type=Path)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--token-device", default="cuda")
    parser.add_argument("--learner-device", default="cuda")
    parser.add_argument("--flow-steps", type=int, default=10)
    parser.add_argument("--rlt-chunk-size", type=int, default=DEFAULT_RL_CHUNK_SIZE)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--replay-capacity", type=int, default=100000)
    parser.add_argument("--min-free-gib", type=float, default=90)
    parser.add_argument("--beta", action="append", metavar="PHASE=VALUE",
                        help="reference-regularization beta per phase (default grasp 100, place/insert 30)")
    parser.add_argument("--residual-limit", type=float, default=None,
                        help="145-style scalar bound in normalized units for every dim (overrides the wire limits)")
    parser.add_argument("--residual-limit-wire", action="append", metavar="DIM=VALUE",
                        help="per-dim bound in deg/mm, e.g. j1=1.5 gripper=5 (default: spec.residual_limit_wire)")
    parser.add_argument("--actor-mode", choices=("residual", "direct"), default="residual")
    parser.add_argument("--update-mode", choices=("episode", "async"), default="episode")
    parser.add_argument("--rl-phases", default="all", help="comma list of phases where the actor acts, or all")
    parser.add_argument("--max-exploration-scale", type=float, default=1.0)
    parser.add_argument("--warmup-episodes", type=int, default=20)
    parser.add_argument("--warmup-successes", type=int, default=8)
    parser.add_argument("--warmup-transitions", type=int, default=400)
    parser.add_argument("--utd", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--evaluation-only", action="store_true",
                        help="Serve frozen actors; reject every replay/learner mutation.")
    parser.add_argument("--evaluation-label", default="")
    return parser.parse_args(argv)


class ResidentNeroRLT:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.spec = spec_for(args.task)
        phases = self.spec.phases
        args.device = args.learner_device  # PhaseLearner reads ``device``
        if args.rl_phases == "all":
            self.rl_phases = tuple(phases)
        else:
            self.rl_phases = tuple(p.strip() for p in args.rl_phases.split(",") if p.strip())
            if not self.rl_phases or not set(self.rl_phases) <= set(phases):
                raise ValueError(f"--rl-phases must be a subset of {phases}")
        if not 0.0 <= args.max_exploration_scale <= 1.0:
            raise ValueError("--max-exploration-scale must be in [0,1]")
        if args.residual_limit is not None:
            normalized = (float(args.residual_limit),) * self.spec.action_dim
            wire = None
        else:
            wire = list(self.spec.residual_limit_wire)
            for item in args.residual_limit_wire or []:
                dim, sep, value = item.partition("=")
                if not sep or dim not in self.spec.dim_names:
                    raise ValueError(f"--residual-limit-wire expects dim=value with dim in {self.spec.dim_names}")
                wire[self.spec.dim_names.index(dim)] = float(value)
            normalized = self.spec.residual_limits_normalized(tuple(wire))
        limits = {phase: normalized for phase in phases}
        self.residual_limit_wire = None if wire is None else dict(zip(self.spec.dim_names, wire))
        betas = parse_phase_values(args.beta, phases, DEFAULT_BETAS, "beta")
        self.run_root = args.run_root.resolve()
        self.run_root.mkdir(parents=True, exist_ok=True)
        if args.backend == "mock":
            self.backend = MockNeroRLTBackend(self.spec)
        else:
            missing = [n for n in ("openpi_root", "checkpoint", "checkpoint_id", "config", "token_checkpoint")
                       if getattr(args, n) is None]
            if missing:
                raise ValueError(f"openpi backend requires {missing}")
            self.backend = OpenPiNeroRLTBackend(
                openpi_root=args.openpi_root.resolve(strict=True),
                checkpoint=args.checkpoint.resolve(strict=True),
                config_name=args.config,
                checkpoint_id=args.checkpoint_id,
                token_checkpoint=args.token_checkpoint.resolve(strict=True),
                prompt=args.prompt,
                token_device=args.token_device,
                flow_steps=args.flow_steps,
                spec=self.spec,
            )
        if not 1 <= args.rlt_chunk_size <= self.backend.action_horizon:
            raise ValueError(f"rlt-chunk-size must be in [1,{self.backend.action_horizon}]")
        if args.rlt_chunk_size % 2:
            raise ValueError("rlt-chunk-size must be even (stride-2 replay)")
        common = dict(
            token_dim=self.backend.token_dim,
            proprio_dim=self.spec.proprio_dim,
            action_dim=self.spec.action_dim,
            chunk_size=args.rlt_chunk_size,
            hidden_dim=256,
            actor_layers=2,
            critic_layers=2,
            batch_size=args.batch_size,
            reference_dropout=0.5,
            fixed_std=0.03,
            policy_delay=2,
            replay_capacity=args.replay_capacity,
            actor_mode=args.actor_mode,
        )
        self.learners = {
            phase: PhaseLearner(
                phase, self.run_root,
                OnlineRLTConfig(**common, beta=betas[phase], residual_limit=limits[phase]),
                args, phase_index=index,
            )
            for index, phase in enumerate(phases)
        }
        self.metadata = {
            "protocol": PROTOCOL,
            "backend": args.backend,
            "checkpoint_id": self.backend.checkpoint_id,
            "checkpoint_contract_digest": self.backend.contract_digest,
            "openpi_config": self.backend.config_name,
            "openpi_revision": self.backend.openpi_revision,
            "prompt": args.prompt,
            "base_action_horizon": self.backend.action_horizon,
            "rl_chunk_size": args.rlt_chunk_size,
            "action_dim": self.spec.action_dim,
            "token_dim": self.backend.token_dim,
            "state_dim": self.backend.token_dim + self.spec.proprio_dim,
            "stride": 2,
            "utd": args.utd,
            "phases": list(phases),
            "rl_phases": list(self.rl_phases),
            "robot_spec": self.spec.to_dict(),
            "robot_spec_digest": self.spec.digest(),
            "wire_units": self.spec.wire_units,
            "actor_mode": args.actor_mode,
            "update_mode": args.update_mode,
            "max_exploration_scale": args.max_exploration_scale,
            "phase_residual_limits": {p: list(v) for p, v in limits.items()},
            "residual_limit_wire": self.residual_limit_wire,
            "phase_betas": betas,
            "learner_device": args.learner_device,
            "token_device": args.token_device,
            "output_semantics": "absolute_joint_deg_gripper_mm",
            "mock_forbidden_on_robot": args.backend == "mock",
            "evaluation_only": bool(args.evaluation_only),
            "evaluation_label": str(args.evaluation_label),
        }
        contract = self.run_root / "run_contract.json"
        value = {"schema_version": 1, "metadata": self.metadata}
        if contract.is_file():
            saved = read_json(contract)
            expected = json.loads(json.dumps(value))
            for item in (saved, expected):  # switches that may legitimately differ between sessions of one run
                for key in ("evaluation_only", "evaluation_label", "update_mode", "rl_phases",
                            "max_exploration_scale", "learner_device", "token_device"):
                    item["metadata"].pop(key, None)
            if saved != expected:
                raise RuntimeError("Run-root contract drift; use a new --run-root")
        if not contract.exists():
            atomic_json(contract, value)
        self.gate = PriorityGate()
        disk_floor = args.min_free_gib if args.backend != "mock" else 0
        self.checkpoint_history = CheckpointHistory(
            self.run_root, self.metadata, keep=3, min_free_gib=disk_floor, phases=phases
        )
        self.jobs = ReplayJobs(
            self.run_root / "background_replay",
            self.metadata,
            self.gate,
            self.encode_replay,
            lambda request: self.learners[request["phase"]].commit(request),
            min_free_gib=disk_floor,
            start=not args.evaluation_only,
            before_online_commit=lambda job: self.checkpoint_history.capture(job, self.learners),
            after_online_commit=self.checkpoint_history.prune,
            spec=self.spec,
        )
        self._stop = threading.Event()
        self._learner_thread = None
        if args.update_mode == "async" and not args.evaluation_only:
            self._learner_thread = threading.Thread(target=self._learn_forever, name="rlt-async-learner",
                                                    daemon=True)
            self._learner_thread.start()

    def _learn_forever(self) -> None:
        while not self._stop.is_set():
            worked = 0
            for learner in self.learners.values():
                try:
                    worked += learner.run_pending(max_steps=25)
                except Exception:  # noqa: BLE001 - keep serving; the error is in the log
                    traceback.print_exc()
                    learner.pending_updates = 0
            if not worked:
                self._stop.wait(0.05)

    def encode_replay(self, *, state, velocity, fixed, wrist):
        actions, token, _timing = self.backend.infer_reference_and_token(state=state, fixed=fixed, wrist=wrist)
        return {
            "state_feature": make_state_feature(self.spec, token, state, velocity, self.backend.token_dim),
            "reference": self.spec.normalize_positions(actions[: self.args.rlt_chunk_size]),
        }

    def status(self) -> dict[str, Any]:
        return {phase: learner.summary() for phase, learner in self.learners.items()}

    def infer(self, request: dict[str, Any]) -> dict[str, Any]:
        phase = str(request.get("phase", ""))
        if phase not in self.learners:
            raise ValueError(f"phase must be one of {self.spec.phases}")
        mode = str(request.get("collection_mode", ""))
        if mode not in COLLECTION_MODES:
            raise ValueError(f"collection_mode must be one of {sorted(COLLECTION_MODES)}")
        if mode == "evaluation" and not self.args.evaluation_only:
            raise RuntimeError("Evaluation requests require an --evaluation-only service")
        if self.args.evaluation_only and mode not in {"evaluation", "held-shadow"}:
            raise RuntimeError("Evaluation-only service accepts evaluation or held-shadow inference")
        rl_phase = phase in self.rl_phases
        learner = self.learners[phase]
        if mode == "online" and rl_phase and not learner.online_enabled:
            raise RuntimeError(f"Activate phase {phase!r} after warmup/bootstrap before online inference")
        state, velocity, fixed, wrist = validate_observation(self.spec, request)
        started = time.perf_counter()
        reference_h, token, backend_timing = self.backend.infer_reference_and_token(
            state=state, fixed=fixed, wrist=wrist
        )
        reference = reference_h[: self.args.rlt_chunk_size]
        reference_norm = self.spec.normalize_positions(reference)
        feature = make_state_feature(self.spec, token, state, velocity, self.backend.token_dim)
        scale = min(float(request.get("exploration_std_scale", 0.0)), self.args.max_exploration_scale)
        explore = bool(request.get("explore", False)) and mode == "online" and rl_phase and scale > 0
        action_norm, mean_norm = learner.act(feature, reference_norm, explore=explore,
                                             exploration_std_scale=scale)
        actor_selected = mode in {"online", "evaluation"} and rl_phase
        selected = self.spec.denormalize_positions(action_norm) if actor_selected else reference
        return {
            "ok": True,
            "phase": phase,
            "collection_mode": mode,
            "rl_phase": rl_phase,
            "actor_selected": actor_selected,
            "state_feature": feature,
            "reference_actions": reference,
            "reference_actions_normalized": reference_norm,
            "policy_actions": self.spec.denormalize_positions(action_norm),
            "policy_mean_actions": self.spec.denormalize_positions(mean_norm),
            "policy_actions_normalized": action_norm,
            "policy_mean_actions_normalized": mean_norm,
            "selected_actions": np.asarray(selected, dtype=np.float32),
            "actor_version": learner.agent.update_step // learner.agent.config.policy_delay,
            "online_enabled": learner.online_enabled,
            "exploration_applied": explore,
            "sequence_id": request.get("sequence_id"),
            "timing": {**backend_timing, "service_total_s": time.perf_counter() - started},
        }

    def dispatch(self, request: dict[str, Any]) -> dict[str, Any]:
        if str(request.get("command", "")).startswith("replay_"):
            if self.args.evaluation_only:
                raise RuntimeError("Replay commands are disabled by --evaluation-only")
            return self.jobs.dispatch(request)
        with self.gate.use():
            return self._dispatch_foreground(request)

    def _dispatch_foreground(self, request: dict[str, Any]) -> dict[str, Any]:
        command = request.get("command")
        phase = str(request.get("phase", ""))
        if command == "metadata":
            return {"ok": True, "metadata": self.full_metadata, "status": self.status()}
        if command == "status":
            return {"ok": True, "status": self.status()}
        if command == "checkpoint_history":
            return {"ok": True, "checkpoint_history": self.checkpoint_history.list()}
        if command == "checkpoint_pin":
            return {"ok": True, "checkpoint": self.checkpoint_history.pin(request.get("job_id"))}
        if command == "reset":
            return {"ok": True, "reset": True}
        if command == "infer":
            if self.args.update_mode == "episode" and any(
                s["mode"] == "online" and s["state"] not in {"collecting", "done", "aborted"}
                for s in self.jobs.statuses()
            ):
                raise RuntimeError("Online episode update barrier pending; wait for replay completion")
            decoded, wire_timing = decode_request(request)
            result = self.infer(decoded)
            result["wire_timing"] = wire_timing
            return result
        if phase not in self.learners:
            raise ValueError(f"phase must be one of {self.spec.phases}")
        if command in {"commit_phase_episode", "bootstrap", "activate"} and self.args.evaluation_only:
            raise RuntimeError(f"{command} is disabled by --evaluation-only")
        if command == "commit_phase_episode":
            self.jobs.assert_admin_idle()
            return self.learners[phase].commit(request)
        if command == "bootstrap":
            self.jobs.assert_admin_idle()
            return self.learners[phase].bootstrap(int(request.get("count", 0)))
        if command == "activate":
            self.jobs.assert_admin_idle()
            return self.learners[phase].activate()
        raise ValueError(f"Unknown command {command!r}")

    @property
    def full_metadata(self) -> dict[str, Any]:
        return {**self.metadata, "rlt_jpeg": CAPABILITY, "background_replay": REPLAY_CAPABILITY}

    def close(self) -> None:
        self._stop.set()
        if self._learner_thread is not None:
            self._learner_thread.join(timeout=30)
        self.jobs.close()
        if not self.args.evaluation_only:
            for learner in self.learners.values():
                with learner.lock:
                    learner.save()


class ServicePolicy:
    def __init__(self, resident: ResidentNeroRLT):
        self.resident = resident

    @property
    def metadata(self) -> dict[str, Any]:
        return self.resident.full_metadata

    def infer(self, request: dict[str, Any]) -> dict[str, Any]:
        try:
            if not isinstance(request, dict):
                raise TypeError("Request must be a dictionary")
            return self.resident.dispatch(request)
        except BaseException as exc:  # noqa: BLE001 - always answer the client
            traceback.print_exc()
            return {"ok": False, "error_type": type(exc).__name__, "error": str(exc),
                    "traceback": traceback.format_exc()}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.host not in {"127.0.0.1", "localhost"} and not args.allow_lan:
        raise ValueError("RLT service binds loopback unless --allow-lan (no authentication); use an SSH tunnel")
    if not 1024 <= args.port <= 65535:
        raise ValueError("port must be in [1024,65535]")
    if not 1 <= args.flow_steps <= 100:
        raise ValueError("flow-steps must be in [1,100]")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    from openpi.serving import websocket_policy_server

    resident = ResidentNeroRLT(args)

    def graceful_shutdown(_signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, graceful_shutdown)
    print(json.dumps(jsonable(resident.metadata), ensure_ascii=False, indent=2), flush=True)
    print(json.dumps(jsonable(resident.status()), ensure_ascii=False, indent=2), flush=True)
    try:
        websocket_policy_server.WebsocketPolicyServer(
            policy=ServicePolicy(resident), host=args.host, port=args.port, metadata=resident.full_metadata,
        ).serve_forever()
    except KeyboardInterrupt:
        print("Graceful shutdown requested; saving all phase learners.", flush=True)
    finally:
        resident.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

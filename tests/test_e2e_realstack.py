"""End-to-end (no robot, no GPU): realstack ControlLoop with fake hardware + RLT bridge + mock RLT service.

warmup episode (with a takeover segment) -> stride-2 spool -> uploader -> remote encode -> per-phase replay ->
bootstrap -> activate -> online episode executes actor targets -> online replay triggers learner updates.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("realstack")

from realstack.apps.run import assemble_loop, video_fps  # noqa: E402
from realstack.config.loader import load_profile, profile_snapshot  # noqa: E402
from realstack.core.clock import FakeClock  # noqa: E402
from realstack.core.errors import HardwareReadError  # noqa: E402
from realstack.core.types import ArmState, Stamped  # noqa: E402
from realstack.eval.record import RunRecord  # noqa: E402
from realstack.flywheel.keyboard import KeyboardInterventionSource  # noqa: E402
from realstack.hw.fake.arm import FakeArm, FakeGripper  # noqa: E402
from realstack.hw.fake.camera import FakeCamera  # noqa: E402

from nero_rlt.realstack_bridge import (RltEpisode, RltKeySource, RltPolicyClient, RltRecorder,  # noqa: E402
                                       register_contract)
from nero_rlt.replay_spool import PROGRESS, Uploader, create_spool, pending_local, seal_spool  # noqa: E402
from nero_rlt.rlt_run import check_metadata, forced_overrides  # noqa: E402
from nero_rlt.server import ResidentNeroRLT, parse_args  # noqa: E402
from nero_rlt.spec import NERO_SOCKET  # noqa: E402


class FakeLeader:
    """Minimal LeaderArm test double (avoids importing realstack.tests from wheel installs)."""

    def __init__(self, q, grip=0.04, clock=None):
        self.q = np.asarray(q, np.float64)
        self.grip = grip
        self.fail: str | None = None
        self.clock = clock
        self.reads = 0

    def read(self):
        self.reads += 1
        if self.fail:
            raise HardwareReadError(self.fail)
        t = self.clock.now() if self.clock is not None else 0.0
        return Stamped(
            ArmState(q=self.q.copy(), gripper=self.grip, status={}),
            t_capture=t,
            t_receive=t,
            seq=self.reads,
        )


class ScriptKeys:
    """Minimal KeyReader test double returning scripted keys on tick n."""

    def __init__(self, script: dict | None = None, fn=None):
        self.script = dict(script or {})
        self.fn = fn
        self.n = 0
        self.closed = False

    def read_available(self):
        n, self.n = self.n, self.n + 1
        if self.fn is not None:
            return list(self.fn(n))
        return list(self.script.get(n, []))

    def close(self):
        self.closed = True

ENDPOINT = "ws://127.0.0.1:18505"
DEG = np.pi / 180


class InProcessTransport:
    """RemoteRLTTransport stand-in: same request() contract, calls the resident service directly."""

    def __init__(self, service):
        self.service = service

    def request(self, value):
        response = self.service.dispatch(dict(value))
        if not response.get("ok", False):
            raise RuntimeError(f"{response.get('error_type')}: {response.get('error')}")
        return response


def make_service(root: Path, *extra: str) -> ResidentNeroRLT:
    args = parse_args([
        "--backend", "mock", "--run-root", str(root / "service"), "--prompt", "plug it",
        "--learner-device", "cpu", "--token-device", "cpu", "--replay-capacity", "4096", "--batch-size", "8",
        "--warmup-episodes", "1", "--warmup-successes", "1", "--warmup-transitions", "4", "--min-free-gib", "0",
        *extra,
    ])
    return ResidentNeroRLT(args)


def cams(clock):
    frame = np.full((480, 640, 3), 90, np.uint8)
    out = {n: FakeCamera(name=n, frames=[frame], clock=clock) for n in ("high", "wrist")}
    for cam in out.values():
        cam.open()
    return out


def run_episode(root: Path, service, mode: str, keys: dict, n_ticks: int = 160, explore: float = 0.0):
    register_contract()
    transport = InProcessTransport(service)
    meta = transport.request({"command": "metadata"})["metadata"]
    check_metadata(meta, NERO_SOCKET, mode=mode, dry_run=True)
    chunk = int(meta["rl_chunk_size"])
    runs_root = root / "runs"
    overrides = ["control.backend=movej", "teleop.leader_mirror.enabled=false", "policy.prompt=plug it",
                 "hardware.startup_home=send_only", *forced_overrides(chunk, runs_root)]
    profile = load_profile("main", overrides)
    clock = FakeClock()
    record = RunRecord(profile.logging.root, "rlt", profile_snapshot(profile), video=False, fps=video_fps(profile),
                       clock=clock)
    run_dir = Path(record.dir)
    episode = RltEpisode(NERO_SOCKET, mode, run_dir)
    recorder = RltRecorder(record, episode, NERO_SOCKET)
    spool_args = argparse.Namespace(mode=mode, service_endpoint=ENDPOINT, runs_root=runs_root)
    create_spool(spool_args, run_dir, meta)
    keyboard = KeyboardInterventionSource(profile.intervention.keymap, reader=ScriptKeys(keys), clock=clock)
    client = RltPolicyClient(transport, episode, NERO_SOCKET, exploration_scale=explore, chunk_size=chunk)
    leader = FakeLeader(np.r_[1.0, 0.5, 0, -0.5, 0, 0.5, 0] * DEG, grip=0.043, clock=clock)
    loop = assemble_loop(profile, arm=FakeArm(clock=clock), gripper=FakeGripper(width0=0.04, clock=clock),
                         cameras=cams(clock), client=client, clock=clock, record=recorder,
                         intervention=RltKeySource(keyboard, episode, NERO_SOCKET), probe=True, home=False,
                         stale_after_s=float("inf"), leader=leader)
    episode.bind(loop)
    client.armed = True
    status = loop.run(max_steps=n_ticks)
    episode.flush_images()
    return episode, status, run_dir, spool_args, client, recorder


def upload_until_done(service, runs_root: Path, timeout: float = 60.0) -> dict:
    uploader = Uploader(runs_root, ENDPOINT, request=InProcessTransport(service).request)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        pending = pending_local(runs_root, ENDPOINT)
        if not pending:
            break
        for directory, spool, progress in pending:
            uploader.step(directory, spool, progress)
        time.sleep(0.05)
    import json

    progresses = [json.loads(p.read_text(encoding="utf-8")) for p in runs_root.glob(f"**/{PROGRESS}")]
    assert progresses and all(p["state"] == "done" for p in progresses), progresses
    return progresses[-1]


def test_warmup_bootstrap_activate_online(tmp_path):
    service = make_service(tmp_path)
    try:
        # warmup: grasp until tick 40 (takeover 20..30), insert until tick 90
        keys = {20: ["t"], 30: ["b"], 40: ["1"], 90: ["2"]}
        episode, status, run_dir, spool_args, client, recorder = run_episode(tmp_path, service, "warmup", keys)
        assert status in {"ok", "hold"}, status
        assert episode.finished and not episode.aborted
        grasp, insert = episode.trajectories["grasp"], episode.trajectories["insert"]
        assert grasp.outcome is True and insert.outcome is True
        assert "human" in grasp.sources and "autonomous" in grasp.sources
        assert sorted(grasp.observations) == list(range(0, len(grasp.actions), 2))
        assert grasp.terminal is not None and grasp.terminal.index == len(grasp.actions)
        assert all(a.shape == (8,) for a in grasp.actions)
        seal_spool(spool_args, run_dir, episode.complete_phases())
        progress = upload_until_done(service, spool_args.runs_root)
        assert set(progress["results"]) == {"grasp", "insert"}
        status_all = service.status()
        assert status_all["grasp"]["transitions"] > 0 and status_all["insert"]["transitions"] > 0
        assert status_all["grasp"]["warmup_ready"] and status_all["insert"]["warmup_ready"]

        for phase in ("grasp", "insert"):
            out = service.dispatch({"command": "bootstrap", "phase": phase, "count": 20})
            assert out["ok"] and out["completed"] == 20, out
            assert service.dispatch({"command": "activate", "phase": phase})["ok"]

        before = service.status()["insert"]["update_step"]
        episode2, status2, run_dir2, spool_args2, client2, _ = run_episode(
            tmp_path, service, "online", {40: ["1"], 80: ["2"]}, explore=0.5)
        assert status2 in {"ok", "hold"}, status2
        assert client2.last_response["actor_selected"] is True
        assert client2.last_response["exploration_applied"] is True
        seal_spool(spool_args2, run_dir2, episode2.complete_phases())
        upload_until_done(service, spool_args2.runs_root)
        assert service.status()["insert"]["update_step"] > before
    finally:
        service.close()


def test_failure_label_and_abort(tmp_path):
    service = make_service(tmp_path)
    try:
        episode, status, *_ = run_episode(tmp_path, service, "warmup", {30: ["f"]}, n_ticks=80)
        assert episode.finished and episode.trajectories["grasp"].outcome is False
        assert set(episode.complete_phases()) == {"grasp"}
        episode, status, *_ = run_episode(tmp_path, service, "warmup", {10: ["q"]}, n_ticks=80)
        assert episode.aborted
        # wrong-phase key is ignored, realstack keys pass through
        episode, status, *_ = run_episode(tmp_path, service, "warmup", {5: ["2"], 10: ["h"], 15: ["g"], 30: ["1"],
                                                                         60: ["f"]}, n_ticks=120)
        assert episode.trajectories["grasp"].outcome is True and episode.trajectories["insert"].outcome is False
    finally:
        service.close()


def test_paper_switches_rl_phase_subset_and_async(tmp_path):
    service = make_service(tmp_path, "--rl-phases", "insert", "--update-mode", "async", "--actor-mode", "direct")
    try:
        meta = service.full_metadata
        assert meta["rl_phases"] == ["insert"] and meta["actor_mode"] == "direct" and meta["update_mode"] == "async"
        episode, status, run_dir, spool_args, client, _ = run_episode(
            tmp_path, service, "warmup", {40: ["1"], 90: ["2"]})
        seal_spool(spool_args, run_dir, episode.complete_phases())
        upload_until_done(service, spool_args.runs_root)
        service.dispatch({"command": "bootstrap", "phase": "insert", "count": 10})
        service.dispatch({"command": "activate", "phase": "insert"})
        # grasp is not an RL phase: online inference there executes the VLA reference without activation
        episode2, status2, run_dir2, spool_args2, client2, _ = run_episode(
            tmp_path, service, "online", {40: ["1"], 80: ["2"]})
        assert client2.last_response["rl_phase"] is True  # last request happened in insert
        seal_spool(spool_args2, run_dir2, episode2.complete_phases())
        upload_until_done(service, spool_args2.runs_root)
        deadline = time.monotonic() + 30
        while service.status()["insert"]["pending_updates"] and time.monotonic() < deadline:
            time.sleep(0.05)
        assert service.status()["insert"]["pending_updates"] == 0
        assert service.status()["insert"]["update_step"] > 10
    finally:
        service.close()

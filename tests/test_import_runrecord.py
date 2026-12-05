"""Synthetic DAgger RunRecord -> prefill -> reviewed labels -> deferred spool -> upload -> server replay."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from nero_rlt.import_runrecord import prefill_run, load_run, spool_from_labels
from test_e2e_realstack import ENDPOINT, InProcessTransport, make_service, upload_until_done

HOME = np.radians([0.0, -99.5, 2.0, 126.0, 0.4, -4.2, 95.9])
FAR = HOME + np.radians([30, 40, 0, -60, 0, 20, 0])


def synthetic_run(root: Path) -> Path:
    run = root / "20261122_000000_dag_s1_99"
    run.mkdir(parents=True)
    plan = (
        [("policy", 0.0, HOME, 0.0)] * 20  # at home
        + [("policy", s, None, 0.0) for s in np.linspace(0, 1, 60)]  # leave home
        + [("policy", 1.0, None, 10.0)] * 80  # closing on the charger: reading 20, command 10
        + [("teleop", 1.0, None, 10.0)] * 40  # takeover (z-discarded below)
        + [("policy", 1.0, None, 10.0)] * 40
        + [("policy", 1.0, None, 80.0)] * 40  # release
        + [("policy", s, None, 0.0) for s in np.linspace(1, 0, 60)]  # back home
        + [("policy", 0.0, None, 0.0)] * 30
    )
    T = len(plan)
    q = np.stack([HOME + (FAR - HOME) * s for _, s, _, _ in plan])
    cmd = np.array([c for *_, c in plan]) / 1000.0
    reading = np.where((cmd > 0.005) & (cmd < 0.02), 0.020, cmd)
    tel = {
        "tick": np.arange(T), "t": 100.0 + np.arange(T) / 30.0, "state_q": q, "state_grip": reading,
        "safe_q": q, "safe_grip": cmd, "source": np.array([s for s, *_ in plan]),
        "safety_mode": np.array(["RUNNING"] * T),
    }
    np.savez(run / "telemetry.npz", **tel)
    teleop_start = 20 + 60 + 80
    events = [{"tick": -1, "kind": "safety_baseline", "data": {"q": HOME.tolist(), "gripper": 0.0}},
              {"tick": teleop_start + 45, "kind": "intervention", "data": {"key": "z", "action": "discard_last"}}]
    (run / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events), encoding="utf-8")
    (run / "meta.json").write_text(json.dumps({"tag": "dag_s1_99"}), encoding="utf-8")
    writer = cv2.VideoWriter(str(run / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (1280, 480))
    for i in range(T):
        frame = np.zeros((480, 1280, 3), np.uint8)
        frame[:, :640] = i % 255
        frame[:, 640:] = 255 - i % 255
        writer.write(frame)
    writer.release()
    np.save(run / "video_ticks.npy", np.arange(T))
    return run


def test_prefill_finds_attempt_grasp_release_and_z(tmp_path):
    run = synthetic_run(tmp_path)
    entry = prefill_run(load_run(run))
    assert len(entry["attempts"]) == 1
    a = entry["attempts"][0]
    assert 20 <= a["start_tick"] <= 35 and a["grasp"]["outcome"] is None
    assert 80 <= a["boundary_tick"] <= 85
    assert a["stats"]["release_tick"] == 240
    assert a["insert"]["terminal_tick"] == a["stats"]["release_tick"] + 30
    assert [160, 199] in a["exclude"] and "operator_z" in a["exclude_reasons"]


def test_reviewed_labels_spool_upload_to_service(tmp_path):
    run = synthetic_run(tmp_path)
    entry = prefill_run(load_run(run))
    for a in entry["attempts"]:
        a["grasp"]["outcome"] = True
        a["insert"]["outcome"] = False
    runs_root = tmp_path / "import"
    made = spool_from_labels([entry], runs_root)
    assert made and set(made[0]["phases"]) == {"grasp", "insert"}
    spool = json.loads(next(runs_root.glob("*/*/remote_replay_spool.json")).read_text(encoding="utf-8"))
    assert spool["endpoint"] == "deferred" and spool["state"] == "sealed"
    insert = spool["manifest"]["phases"]["insert"]
    assert insert["success"] is False and any(insert["exclude"])
    service = make_service(tmp_path)
    try:
        progress = upload_until_done(service, runs_root)
        status = InProcessTransport(service).request({"command": "status"})["status"]
        assert progress["state"] == "done"
        text = json.dumps(status)
        assert "insert" in text and "grasp" in text
    finally:
        close = getattr(service, "close", None)
        if close is not None:
            close()


def _add_events(run: Path, extra: list[dict]) -> None:
    path = run / "events.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines() + [json.dumps(e) for e in extra]
    path.write_text("\n".join(lines), encoding="utf-8")


def _key(tick, key):
    return {"tick": tick, "kind": "intervention", "data": {"key": key, "action": "unmapped"}}


def test_live_keys_fill_outcomes(tmp_path):
    run = synthetic_run(tmp_path)
    _add_events(run, [_key(120, "1"), _key(230, "f")])
    a = prefill_run(load_run(run))["attempts"][0]
    assert a["label_source"] == "live_keys"
    assert a["grasp"] == {"outcome": True, "terminal_tick": a["boundary_tick"]} and a["boundary_tick"] <= 120
    assert a["insert"] == {"outcome": False, "terminal_tick": 230}


def test_live_key_grasp_failure(tmp_path):
    run = synthetic_run(tmp_path)
    _add_events(run, [_key(70, "f")])
    a = prefill_run(load_run(run))["attempts"][0]
    assert a["grasp"] == {"outcome": False, "terminal_tick": 70} and a["insert"]["outcome"] is None


def test_exclude_attempt_and_takeover_as_failure(tmp_path):
    run = synthetic_run(tmp_path)
    entry = prefill_run(load_run(run))
    a = entry["attempts"][0]
    a["grasp"]["outcome"], a["insert"]["outcome"] = True, True
    made = spool_from_labels([entry], tmp_path / "x", dry_run=True, takeover_as_failure=True)
    jobs = {m["job_id"]: m["phases"] for m in made}
    extra = [j for j in jobs if "_t" in j.rsplit("_a", 1)[1]]
    assert len(extra) == 1 and jobs[extra[0]]["insert"][2] is False and jobs[extra[0]]["insert"][1] == 160
    assert len(spool_from_labels([entry], tmp_path / "y", dry_run=True)) == 1
    a["exclude_attempt"] = True
    assert spool_from_labels([entry], tmp_path / "z", dry_run=True) == []


def synthetic_demo(root: Path) -> Path:
    from nero_rlt.import_runrecord import HOLD_TICKS

    ep = root / "episode_0"
    for sub in ("camera/color/cam_high", "camera/color/cam_wrist", "arm/jointState/master", "arm/jointState/puppet"):
        (ep / sub).mkdir(parents=True)
    T = 150
    for i in range(T):
        t = 1000.0 + i / 30.0
        cmd = 0.0 if i < 30 else (10.0 if i < 30 + HOLD_TICKS + 40 else 80.0)
        reading = 20.0 if 5 < cmd < 20 else cmd
        joints = [0.1 * i, -99.0, 2.0, 126.0, 0.0, -4.0, 96.0]
        for name, grip in (("master", cmd), ("puppet", reading)):
            (ep / f"arm/jointState/{name}/{t:.6f}.json").write_text(
                json.dumps({"position": joints + [grip], "velocity": [0] * 8, "effort": [0] * 8}))
        for cam in ("cam_high", "cam_wrist"):
            cv2.imwrite(str(ep / f"camera/color/{cam}/{t + 0.001:.6f}.jpg"), np.full((480, 640, 3), i, np.uint8))
    return ep


def test_demo_prefill_and_spool(tmp_path):
    from nero_rlt.import_runrecord import prefill_demo

    ep = synthetic_demo(tmp_path)
    entry = prefill_demo(ep)
    a = entry["attempts"][0]
    assert a["grasp"]["outcome"] is True and a["insert"]["outcome"] is True
    assert 28 <= a["boundary_tick"] <= 32 and a["insert"]["terminal_tick"] > a["boundary_tick"]
    made = spool_from_labels([entry], tmp_path / "demo_out")
    assert made and next((tmp_path / "demo_out" / "demo").glob("*/remote_replay_spool.json"))


def test_collect_wraps_dagger_with_forced_sets(tmp_path, monkeypatch):
    from nero_rlt import collect

    seen = {}

    def fake_run(argv):
        seen["argv"] = argv
        from realstack.flywheel.keyboard import KeyboardInterventionSource
        assert KeyboardInterventionSource._rlt_echo
        return "ok"

    rc = collect.main(["t1", "--runs-root", str(tmp_path), "--port", "9999"], run_fn=fake_run, ask=lambda _: "")
    argv = seen["argv"]
    assert "teleop.leader_mirror.grip_ref=command" in argv and "policy.port=9999" in argv
    assert argv[argv.index("--tag") + 1] == "dag_t1_01"
    assert rc == 1  # fake run produced no run dir


def test_offline_bootstrap_and_report(tmp_path):
    import subprocess
    import sys

    run = synthetic_run(tmp_path)
    entry = prefill_run(load_run(run))
    good = entry["attempts"][0]
    good["grasp"]["outcome"], good["insert"]["outcome"] = True, True
    bad = json.loads(json.dumps(good))
    bad["insert"]["outcome"] = False
    entry["attempts"] = [good, bad, json.loads(json.dumps(good)), json.loads(json.dumps(bad))]
    runs_root = tmp_path / "import"
    spool_from_labels([entry], runs_root)
    service = make_service(tmp_path, "--rl-phases", "insert")
    try:
        upload_until_done(service, runs_root)
    finally:
        close = getattr(service, "close", None)
        if close is not None:
            close()
    root = Path(__file__).resolve().parents[1]
    proc = subprocess.run([sys.executable, str(root / "tools/offline_bootstrap.py"), str(tmp_path / "service"),
                           "--phase", "insert", "--holdout", "2", "--steps", "30", "--eval-every", "10", "--tag", "t",
                           "--set", "beta=10", "--device", "cpu"], capture_output=True, text=True, cwd=root)
    assert proc.returncode == 0, proc.stdout[-1500:] + proc.stderr[-2000:]
    rows = [json.loads(x) for x in (tmp_path / "service/insert/offline/t/eval.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == [10, 20, 30] and "train" in rows[-1]
    proc = subprocess.run([sys.executable, str(root / "tools/offline_bootstrap.py"), str(tmp_path / "service"),
                           "--phase", "insert", "--final", "--count", "20", "--device", "cpu", "--warmup-episodes", "1",
                           "--warmup-successes", "1", "--warmup-transitions", "4", "--set", "beta=10"],
                          capture_output=True, text=True, cwd=root)
    assert proc.returncode == 0 and '"completed": 20' in proc.stdout, proc.stdout[-1500:] + proc.stderr[-2000:]
    out = tmp_path / "report.json"
    proc = subprocess.run([sys.executable, str(root / "tools/bootstrap_report.py"), str(tmp_path / "service/insert"),
                           "--device", "cpu", "--out", str(out)], capture_output=True, text=True, cwd=root)
    assert proc.returncode == 0, proc.stderr[-2000:]
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["episodes"]["success"] == 2 and report["episodes"]["failure"] == 2
    assert report["bootstrap_completed"] and report["q_separation"]["auc_q_first"] is not None

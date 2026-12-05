"""Import realstack RunRecords (DAgger) and the socket/v1 demos into NERO RLT replay spools.

    # 1) heuristic label prefill (multi-attempt schema) -> a JSON file a human reviews against the video
    python -m nero_rlt.import_runrecord prefill RUN_DIR [RUN_DIR ...] --out labels.json
    # 2) reviewed labels -> one deferred spool per labelled phase-attempt (uploaded later by nero_rlt.replay_spool)
    python -m nero_rlt.import_runrecord spool --labels labels.json --out OUT_ROOT
    python -m nero_rlt.import_runrecord demos DEMO_ROOT --out OUT_ROOT [--episodes 0-59]

Label schema (one entry per run; outcome null = not reviewed yet = not imported):

    {"run": "<run dir name>", "run_dir": "...", "home_q_deg": [...], "attempts": [
        {"start_tick": int, "boundary_tick": int | null, "end_tick": int,
         "grasp":  {"outcome": true | false | null, "terminal_tick": int | null},
         "insert": {"outcome": true | false | null, "terminal_tick": int | null},
         "exclude": [[a, b], ...],            # inclusive tick ranges never used as replay actions
         "notes": [...]}]}

grasp covers [start_tick, grasp.terminal_tick); insert covers [boundary_tick, insert.terminal_tick). The terminal
observation is the frame at terminal_tick. Actions are the executed safe_q/safe_grip (deg/mm) at every tick;
observations are taken at even phase-local indices (145 stride-2), the same layout the live RltRecorder writes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np

RAD2DEG = 180.0 / np.pi
POLICY = {"policy", "blend"}
HUMAN = {"teleop"}

# ---- prefill heuristics (tuned on dag_s1_08; review is mandatory) ---------------------------------------------
HOME_DEG = 11.0  # max |q - home| (deg) counted as "at home"
LEAVE_DEG = 15.0  # leaving home once above this
HOME_DWELL = 15  # ticks at home that close an attempt
HOLD_MIN_MM, HOLD_MAX_MM = 12.0, 30.0  # gripper reading while holding the charger
HOLD_MARGIN_MM = 1.5  # command below the reading by this much = squeezing an object
HOLD_TICKS = 30  # sustained
RELEASE_MM = 50.0  # command above this after a hold = released
TERMINAL_AFTER_RELEASE = 30  # ~1 s at 30 Hz
LIVE_KEYS = ("1", "2", "f")  # nero_rlt.collect label keys

# 11-23 a5: leader gripper was loose in these takeover segments (before b3111ee grip_ref=command) -> exclude
KNOWN_LOOSE = {"dag_s1_02": [639], "dag_s1_04": [703, 1761, 3789, 4178], "dag_s1_05": [540, 1763]}


def _runs_of(mask: np.ndarray) -> list[tuple[int, int]]:
    out, a = [], None
    for i, v in enumerate(list(mask) + [False]):
        if v and a is None:
            a = i
        elif not v and a is not None:
            out.append((a, i))
            a = None
    return out


def load_run(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    tel = dict(np.load(run_dir / "telemetry.npz", allow_pickle=False))
    events = []
    path = run_dir / "events.jsonl"
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    return {"dir": run_dir, "tel": tel, "events": events, "meta": meta}


def _home_q(run: dict) -> np.ndarray:
    for e in run["events"]:
        if e.get("kind") == "safety_baseline":
            return np.asarray(e["data"]["q"], np.float64)
    return np.asarray(run["tel"]["state_q"][0], np.float64)


def teleop_segments(tel: dict) -> list[tuple[int, int]]:
    """[a, b) row ranges of contiguous RUNNING teleop ticks (realstack flywheel.export semantics)."""
    source = tel["source"].astype(str)
    mode = tel["safety_mode"].astype(str)
    return _runs_of((source == "teleop") & (mode == "RUNNING"))


def discarded_segments(run: dict) -> list[tuple[int, int]]:
    """Teleop segments removed by the operator's z key (same rule as flywheel.export.apply_discards)."""
    tel = run["tel"]
    ticks = tel["tick"]
    segments = teleop_segments(tel)
    starts = [int(ticks[a]) for a, _ in segments]
    presses = [int(e.get("tick", -1)) for e in run["events"]
               if e.get("kind") == "intervention" and (e.get("data") or {}).get("action") == "discard_last"]
    gone: set[int] = set()
    for press in presses:
        cand = [i for i, s in enumerate(starts) if s <= press and i not in gone]
        if cand:
            gone.add(max(cand, key=lambda i: starts[i]))
    return [segments[i] for i in sorted(gone)]


def _tag(run: dict) -> str:
    return str(run["meta"].get("tag") or re.sub(r"^\d{8}_\d{6}_", "", run["dir"].name))


def label_keys(run: dict) -> list[tuple[int, str]]:
    """Live RLT label keys (nero_rlt.collect): realstack logs them as intervention/unmapped with their tick."""
    out = []
    for e in run["events"]:
        data = e.get("data") or {}
        if e.get("kind") == "intervention" and data.get("action") == "unmapped" and data.get("key") in LIVE_KEYS:
            out.append((int(e.get("tick", -1)), data["key"]))
    return sorted(out)


def apply_live_keys(attempts: list[dict], keys: list[tuple[int, str]]) -> None:
    """Operator keys fill outcomes. A key belongs to the attempt whose window [start, next start) contains it.
    1 = grasp success (boundary = heuristic hold start if before the key, else the key tick),
    2 = insert success at the key tick, f = failure of the active phase at the key tick."""
    for n, attempt in enumerate(attempts):
        lo = attempt["start_tick"]
        hi = attempts[n + 1]["start_tick"] if n + 1 < len(attempts) else 1 << 62
        mine = [(t, k) for t, k in keys if lo <= t < hi]
        if not mine:
            continue
        attempt["label_source"] = "live_keys"
        attempt.setdefault("notes", []).append("keys: " + " ".join(f"{k}@{t}" for t, k in mine))
        grasped = False
        for tick, key in mine:
            tick = min(tick, attempt["end_tick"])
            if key == "1" and not grasped:
                grasped = True
                hold = attempt["grasp"].get("terminal_tick")
                boundary = hold if hold is not None and hold <= tick else tick
                attempt["grasp"] = {"outcome": True, "terminal_tick": boundary}
                attempt["boundary_tick"] = boundary
                attempt["insert"] = {"outcome": None, "terminal_tick": None}
            elif key == "2" and grasped:
                attempt["insert"] = {"outcome": True, "terminal_tick": tick}
                break
            elif key == "f":
                if grasped:
                    attempt["insert"] = {"outcome": False, "terminal_tick": tick}
                else:
                    attempt["grasp"] = {"outcome": False, "terminal_tick": tick}
                    attempt["boundary_tick"] = None
                    attempt["insert"] = {"outcome": None, "terminal_tick": None}
                break


def prefill_run(run: dict) -> dict:
    tel = run["tel"]
    ticks = tel["tick"].astype(int)
    source = tel["source"].astype(str)
    mode = tel["safety_mode"].astype(str)
    q = tel["state_q"][:, :7].astype(np.float64)
    home = _home_q(run)
    dhome = np.degrees(np.abs(q - home)).max(axis=1)
    reading = tel["state_grip"].astype(np.float64) * 1000.0
    command = tel["safe_grip"].astype(np.float64) * 1000.0
    T = len(ticks)

    # attempts: leave home under policy ... back home (dwell) / run end
    attempts = []
    i = 0
    while i < T:
        if dhome[i] > LEAVE_DEG and source[i] in POLICY:
            start = i
            while start > 0 and dhome[start - 1] > HOME_DEG:
                start -= 1
            j, dwell = i, 0
            while j < T:
                dwell = dwell + 1 if dhome[j] < HOME_DEG else 0
                if dwell >= HOME_DWELL:
                    break
                j += 1
            end = min(T - 1, j - dwell + 1) if j < T else T - 1
            attempts.append((start, end, j >= T))
            i = j + 1
        else:
            i += 1

    exclude_rows = []
    for a, b in discarded_segments(run):
        exclude_rows.append((a, b - 1, "operator_z"))
    loose = KNOWN_LOOSE.get(_tag(run), [])
    for a, b in teleop_segments(tel):
        if any(int(ticks[a]) <= t < int(ticks[b - 1]) + 1 for t in loose):
            exclude_rows.append((a, b - 1, "loose_leader_gripper"))
    for a, b in _runs_of(mode != "RUNNING"):
        exclude_rows.append((a, b - 1, f"safety_{mode[a]}"))

    hold = ((reading >= HOLD_MIN_MM) & (reading <= HOLD_MAX_MM) & (command < reading - HOLD_MARGIN_MM))
    out = []
    for start, end, open_end in attempts:
        notes = []
        holds = [(a, b) for a, b in _runs_of(hold[start:end + 1]) if b - a >= HOLD_TICKS]
        holds = [(start + a, start + b) for a, b in holds]
        grasp_terminal = insert_terminal = None
        release = None
        if holds:
            # merge holds separated only by brief flicker (no release in between)
            merged = [list(holds[0])]
            for a, b in holds[1:]:
                if not (command[merged[-1][1]:a] > RELEASE_MM).any():
                    merged[-1][1] = b
                else:
                    merged.append([a, b])
            releases = []
            for a, b in merged:
                after = np.nonzero(command[b:end + 1] > RELEASE_MM)[0]
                releases.append(None if after.size == 0 else b + int(after[0]))
            if len(merged) > 1:
                notes.append(f"{len(merged)} grasp holds (regrasp?): ticks "
                             + ", ".join(f"{int(ticks[a])}-{int(ticks[b - 1])}" for a, b in merged)
                             + "; prefilled the last one")
            a, _ = merged[-1]
            release = releases[-1]
            grasp_terminal = a
            if release is not None:
                insert_terminal = min(end, release + TERMINAL_AFTER_RELEASE)
            else:
                notes.append("no release after the grasp" + (" (run ended mid-attempt)" if open_end else ""))
        else:
            notes.append("no grasp hold found")
        if open_end:
            notes.append("run ends before the arm is back home")
        excl = [[int(ticks[a]), int(ticks[b]), why] for a, b, why in exclude_rows if b >= start and a <= end]
        human = int(np.isin(source[start:end + 1], list(HUMAN)).sum())
        out.append({
            "start_tick": int(ticks[start]),
            "boundary_tick": None if grasp_terminal is None else int(ticks[grasp_terminal]),
            "end_tick": int(ticks[end]),
            "grasp": {"outcome": None,
                      "terminal_tick": None if grasp_terminal is None else int(ticks[grasp_terminal])},
            "insert": {"outcome": None,
                       "terminal_tick": None if insert_terminal is None else int(ticks[insert_terminal])},
            "exclude": [[a, b] for a, b, _ in excl],
            "exclude_reasons": [why for _, _, why in excl],
            "notes": notes,
            "stats": {"ticks": int(end - start + 1), "teleop_ticks": human,
                      "release_tick": None if release is None else int(ticks[release])},
        })
    apply_live_keys(out, label_keys(run))
    return {"run": run["dir"].name, "run_dir": str(run["dir"]), "tag": _tag(run),
            "home_q_deg": [round(float(x), 3) for x in home * RAD2DEG], "ticks": int(T),
            "heuristic": "nero_rlt.import_runrecord.prefill v1 (dag_s1_08 tuned)", "attempts": out}


# ---------------------------------------------------------------------------------------------------------------
# spool writing
# ---------------------------------------------------------------------------------------------------------------
class _Trajectory:
    """Attribute contract of realstack_bridge.PhaseTrajectory (+ exclude) consumed by replay_spool.seal_spool."""

    def __init__(self):
        self.actions, self.sources, self.observations, self.exclude = [], [], {}, []
        self.terminal = None
        self.outcome = None


class VideoFrames:
    """RunRecord video.mp4 = [high | wrist] side by side (1280x480); video_ticks.npy maps frame -> tick."""

    def __init__(self, run_dir: Path):
        import cv2

        self.cv2 = cv2
        self.ticks = np.load(Path(run_dir) / "video_ticks.npy").astype(int)
        self.cap = cv2.VideoCapture(str(Path(run_dir) / "video.mp4"))
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open {run_dir}/video.mp4")
        self.position = 0
        self.frame = None

    def at_tick(self, tick: int) -> tuple[np.ndarray, np.ndarray]:
        index = int(np.searchsorted(self.ticks, tick, side="right") - 1)
        if index < 0:
            index = 0
        if index < self.position - 1 or index > self.position + 300:
            self.cap.set(self.cv2.CAP_PROP_POS_FRAMES, index)
            self.position, self.frame = index, None
        while self.position <= index:
            ok, frame = self.cap.read()
            if not ok:
                raise RuntimeError(f"video ended before frame {index}")
            self.frame, self.position = frame, self.position + 1
        rgb = self.cv2.cvtColor(self.frame, self.cv2.COLOR_BGR2RGB)
        width = rgb.shape[1] // 2
        return np.ascontiguousarray(rgb[:, :width]), np.ascontiguousarray(rgb[:, width:])

    def close(self):
        self.cap.release()


def _write_jpeg(path: Path, rgb: np.ndarray, quality: int = 92) -> None:
    import cv2

    tmp = path.with_name(path.stem + ".writing.jpg")
    if not cv2.imwrite(str(tmp), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), quality]):
        raise OSError(f"imwrite failed {tmp}")
    tmp.replace(path)


def _ranges_mask(ticks: np.ndarray, ranges) -> np.ndarray:
    mask = np.zeros(len(ticks), bool)
    for a, b in ranges:
        mask |= (ticks >= a) & (ticks <= b)
    return mask


def build_phase(rows: np.ndarray, terminal_row: int, *, tel: dict, frames, image_dir: Path, phase: str,
                outcome: bool, excluded: np.ndarray):
    from .realstack_bridge import Observation

    trajectory = _Trajectory()
    trajectory.outcome = bool(outcome)
    image_dir.mkdir(parents=True, exist_ok=True)
    for index, row in enumerate(rows):
        source = str(tel["source"][row])
        action = np.concatenate((tel["safe_q"][row, :7] * RAD2DEG, [tel["safe_grip"][row] * 1000.0]))
        trajectory.actions.append(action.astype(np.float32))
        trajectory.sources.append("autonomous" if source in POLICY else "human")
        trajectory.exclude.append(bool(excluded[row] or source not in POLICY | HUMAN
                                       or str(tel["safety_mode"][row]) != "RUNNING"))
        if index % 2 == 0:
            trajectory.observations[index] = _observation(index, row, tel, frames, image_dir,
                                                          f"{phase}_step_{index:05d}", Observation)
    trajectory.terminal = _observation(len(rows), terminal_row, tel, frames, image_dir, f"{phase}_terminal",
                                       Observation)
    last = max(o.timestamp for o in trajectory.observations.values())
    if trajectory.terminal.timestamp <= last:
        trajectory.terminal.timestamp = last + 1e-6
    return trajectory


def _observation(index, row, tel, frames, image_dir, stem, Observation):
    fixed, wrist = frames.at_tick(int(tel["tick"][row]))
    state = np.concatenate((tel["state_q"][row, :7] * RAD2DEG, [tel["state_grip"][row] * 1000.0])).astype(np.float32)
    fixed_path, wrist_path = image_dir / f"{stem}_fixed.jpg", image_dir / f"{stem}_wrist.jpg"
    _write_jpeg(fixed_path, fixed)
    _write_jpeg(wrist_path, wrist)
    return Observation(index, float(tel["t"][row]), state, fixed_path, wrist_path)


def takeover_failure_spans(tel: dict, a: int, b: int, min_ticks: int = 20) -> list[tuple[int, int]]:
    """HIL-SERL style (switch, default OFF): every autonomous stretch inside [a, b) that ends in an operator
    takeover becomes an extra failed trajectory [stretch start, takeover tick) of the same phase."""
    ticks = tel["tick"].astype(int)
    source = tel["source"].astype(str)
    inside = (ticks >= a) & (ticks < b)
    out = []
    for s, e in _runs_of(inside & np.isin(source, list(POLICY))):
        if e < len(source) and source[e] == "teleop" and inside[e] and e - s >= min_ticks:
            out.append((int(ticks[s]), int(ticks[e])))
    return out


def _source_of(entry: dict):
    """(telemetry dict, frames factory) for a RunRecord or a raw demo episode."""
    if entry.get("kind") == "demo":
        demo = load_demo(Path(entry["run_dir"]))
        return demo_telemetry(demo), (lambda: DemoFrames(demo))
    run = load_run(Path(entry["run_dir"]))
    return run["tel"], (lambda: VideoFrames(run["dir"]))


def spool_from_labels(labels: list[dict], out_root: Path, *, phases=("grasp", "insert"), origin=None,
                      dry_run: bool = False, takeover_as_failure: bool = False) -> list[dict]:
    """One deferred spool per attempt (both phases inside, each only if its outcome is reviewed).

    Skips attempts with `exclude_attempt: true`. With `takeover_as_failure`, each autonomous stretch that ended in
    a takeover is spooled again as a separate failed trajectory (job suffix _tNN)."""
    from .replay_spool import create_spool, seal_spool

    made = []
    for entry in labels:
        kind = origin or ("demo" if entry.get("kind") == "demo" else "retrofit_dagger")
        tel, make_frames = _source_of(entry)
        ticks = tel["tick"].astype(int)
        frames = None

        def emit(job, phase_spans, excluded, meta):
            nonlocal frames
            made.append({"job_id": job, "phases": {p: [int(a), int(b), o] for p, (a, b, o) in phase_spans.items()}})
            if dry_run:
                return
            if frames is None:
                frames = make_frames()
            attempt_dir = Path(out_root) / kind / job
            trajectories = {}
            for phase, (a, b, outcome) in phase_spans.items():
                rows = np.nonzero((ticks >= a) & (ticks < b))[0]
                terminal = np.nonzero(ticks == b)[0]
                if rows.size < 2 or terminal.size == 0:
                    continue
                trajectories[phase] = build_phase(rows, int(terminal[0]), tel=tel, frames=frames,
                                                  image_dir=attempt_dir / "stride2_images", phase=phase,
                                                  outcome=outcome, excluded=excluded)
            if not trajectories:
                made.pop()
                return
            args = argparse.Namespace(mode="warmup", service_endpoint=None, runs_root=Path(out_root))
            create_spool(args, attempt_dir, None, job_id=job, origin={"kind": kind, "run": entry["run"], **meta})
            seal_spool(args, attempt_dir, trajectories)

        try:
            for n, attempt in enumerate(entry["attempts"]):
                if attempt.get("exclude_attempt"):
                    continue
                spans = {p: s for p, s in _phase_spans(attempt).items() if p in phases}
                if not spans:
                    continue
                excluded = _ranges_mask(ticks, attempt.get("exclude", []))
                emit(f"{entry['run']}_a{n:02d}", spans, excluded, {"attempt": n})
                if takeover_as_failure:
                    k = 0
                    for phase, (a, b, _) in spans.items():
                        for s, e in takeover_failure_spans(tel, a, b):
                            emit(f"{entry['run']}_a{n:02d}_t{k:02d}", {phase: (s, e, False)}, excluded,
                                 {"attempt": n, "takeover_as_failure": True})
                            k += 1
        finally:
            if frames is not None:
                frames.close()
    return made


def _phase_spans(attempt: dict) -> dict[str, tuple[int, int, bool]]:
    spans = {}
    grasp, insert = attempt.get("grasp") or {}, attempt.get("insert") or {}
    if grasp.get("outcome") is not None and grasp.get("terminal_tick") is not None:
        spans["grasp"] = (attempt["start_tick"], grasp["terminal_tick"], bool(grasp["outcome"]))
    if (grasp.get("outcome") and insert.get("outcome") is not None and insert.get("terminal_tick") is not None
            and attempt.get("boundary_tick") is not None):
        spans["insert"] = (attempt["boundary_tick"], insert["terminal_tick"], bool(insert["outcome"]))
    return spans


# ---------------------------------------------------------------------------------------------------------------
# socket/v1 demos (raw B format)
# ---------------------------------------------------------------------------------------------------------------
def _stamped(directory: Path, suffix: str) -> list[tuple[float, Path]]:
    items = []
    for path in Path(directory).glob(f"*{suffix}"):
        try:
            items.append((float(path.stem), path))
        except ValueError:
            continue
    return sorted(items)


def _joint_json(path: Path) -> np.ndarray:
    """{"position": [j1..j7 deg, gripper mm], "velocity": [...], "effort": [...]}"""
    value = json.loads(path.read_text(encoding="utf-8"))
    position = value.get("position")
    if position is None or len(position) != 8:
        raise ValueError(f"unknown jointState schema in {path}: keys {sorted(value)}")
    return np.asarray(position, np.float32)


def demo_telemetry(demo: dict) -> dict:
    """Raw demo -> RunRecord-like telemetry (rad / m, source teleop) so prefill/spool share one code path.
    Action = master (leader command) = what the follower was told, like RunRecord safe_q/safe_grip."""
    T = len(demo["t"])
    return {"tick": np.arange(T), "t": np.asarray(demo["t"], np.float64),
            "state_q": np.radians(demo["state"][:, :7].astype(np.float64)),
            "state_grip": demo["state"][:, 7].astype(np.float64) / 1000.0,
            "safe_q": np.radians(demo["action"][:, :7].astype(np.float64)),
            "safe_grip": demo["action"][:, 7].astype(np.float64) / 1000.0,
            "source": np.array(["teleop"] * T), "safety_mode": np.array(["RUNNING"] * T)}


class DemoFrames:
    def __init__(self, demo: dict):
        import cv2

        self.cv2, self.demo = cv2, demo

    def at_tick(self, tick: int):
        out = []
        for key in ("high", "wrist"):
            bgr = self.cv2.imread(str(self.demo[key][int(tick)]))
            if bgr is None:
                raise RuntimeError(f"cannot read {self.demo[key][int(tick)]}")
            out.append(np.ascontiguousarray(self.cv2.cvtColor(bgr, self.cv2.COLOR_BGR2RGB)))
        return out[0], out[1]

    def close(self):
        pass


def prefill_demo(episode_dir: Path) -> dict:
    """Demos are successful teleop episodes: grasp = start .. last grasp hold, insert = hold .. release + 1 s."""
    demo = load_demo(episode_dir)
    tel = demo_telemetry(demo)
    T = len(tel["tick"])
    reading, command = tel["state_grip"] * 1000.0, tel["safe_grip"] * 1000.0
    hold = (reading >= HOLD_MIN_MM) & (reading <= HOLD_MAX_MM) & (command < reading - HOLD_MARGIN_MM)
    holds = [(a, b) for a, b in _runs_of(hold) if b - a >= HOLD_TICKS]
    notes, boundary, terminal = [], None, None
    if holds:
        boundary = holds[-1][0]
        after = np.nonzero(command[holds[-1][1]:] > RELEASE_MM)[0]
        release = None if after.size == 0 else holds[-1][1] + int(after[0])
        terminal = min(T - 1, (release if release is not None else T - 1) + TERMINAL_AFTER_RELEASE)
        if release is None:
            notes.append("no release; insert terminal = last frame")
        if len(holds) > 1:
            notes.append(f"{len(holds)} holds; prefilled the last one")
    else:
        notes.append("no grasp hold found")
    ok = boundary is not None and boundary > 1 and terminal - boundary > 1
    return {"run": f"demo_{Path(episode_dir).name}", "run_dir": str(episode_dir), "kind": "demo", "tag": "demo",
            "ticks": T, "heuristic": "prefill_demo v1 (auto: demos assumed successful)",
            "attempts": [{"start_tick": 0, "boundary_tick": boundary if ok else None, "end_tick": T - 1,
                          "grasp": {"outcome": True if ok else None, "terminal_tick": boundary if ok else None},
                          "insert": {"outcome": True if ok else None, "terminal_tick": terminal if ok else None},
                          "exclude": [], "notes": notes}]}


def load_demo(episode_dir: Path, hz: float = 30.0) -> dict:
    """camera/color/{cam_high,cam_wrist}/<ts>.jpg + arm/jointState/{master,puppet}/<ts>.json (deg + mm)."""
    root = Path(episode_dir)
    high = _stamped(root / "camera/color/cam_high", ".jpg")
    wrist = _stamped(root / "camera/color/cam_wrist", ".jpg")
    master = _stamped(root / "arm/jointState/master", ".json")
    puppet = _stamped(root / "arm/jointState/puppet", ".json")
    if not (high and wrist and master and puppet):
        raise ValueError(f"{root}: missing streams")
    t0 = max(high[0][0], wrist[0][0], master[0][0], puppet[0][0])
    t1 = min(high[-1][0], wrist[-1][0], master[-1][0], puppet[-1][0])
    grid = np.arange(t0, t1, 1.0 / hz)

    def nearest(stream, t):
        stamps = np.asarray([s for s, _ in stream])
        return [stream[int(i)][1] for i in np.clip(np.searchsorted(stamps, t), 0, len(stream) - 1)]

    return {"t": grid, "high": nearest(high, grid), "wrist": nearest(wrist, grid),
            "action": np.stack([_joint_json(p) for p in nearest(master, grid)]),
            "state": np.stack([_joint_json(p) for p in nearest(puppet, grid)])}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m nero_rlt.import_runrecord")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prefill", help="RunRecords -> heuristic multi-attempt labels (review before spooling)")
    p.add_argument("runs", nargs="+")
    p.add_argument("--out", required=True)
    d = sub.add_parser("demos", help="raw socket/v1 demo episodes -> auto labels (all successful)")
    d.add_argument("root")
    d.add_argument("--episodes", default=None, help="e.g. 0-59 (default: all episode_* dirs)")
    d.add_argument("--out", required=True)
    s = sub.add_parser("spool", help="reviewed labels -> deferred replay spools")
    s.add_argument("--labels", required=True, nargs="+")
    s.add_argument("--out", required=True)
    s.add_argument("--phases", default="grasp,insert")
    s.add_argument("--takeover-as-failure", action="store_true",
                   help="HIL-SERL: autonomous stretch ending in a takeover = extra failed trajectory (default off)")
    s.add_argument("--run-root", default=None,
                   help="re-root every label run_dir to RUN_ROOT/<basename> (labels made on another machine)")
    s.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "prefill":
        labels = [prefill_run(load_run(Path(r))) for r in args.runs]
        Path(args.out).write_text(json.dumps(labels, indent=1, ensure_ascii=False), encoding="utf-8")
        for entry in labels:
            print(f"{entry['tag']}: {len(entry['attempts'])} attempts")
            for n, a in enumerate(entry["attempts"]):
                print(f"   a{n:02d} {a['start_tick']}-{a['end_tick']} grasp@{a['grasp']['terminal_tick']} "
                      f"insert_end@{a['insert']['terminal_tick']} excl={a['exclude']} {'; '.join(a['notes'])}")
        return 0
    if args.command == "demos":
        root = Path(args.root)
        if args.episodes:
            from .cache_embeddings import parse_episodes

            dirs = [root / f"episode_{i}" for i in parse_episodes(args.episodes)]
        else:
            dirs = sorted(root.glob("episode_*"), key=lambda p: int(p.name.split("_")[1]))
        labels = [prefill_demo(x) for x in dirs]
        Path(args.out).write_text(json.dumps(labels, indent=1, ensure_ascii=False), encoding="utf-8")
        bad = [e["run"] for e in labels if e["attempts"][0]["insert"]["outcome"] is None]
        print(f"{len(labels)} demos, {len(labels) - len(bad)} with grasp+insert spans; unlabelled: {bad}")
        return 0
    labels = []
    for path in args.labels:
        labels += json.loads(Path(path).read_text(encoding="utf-8"))
    if args.run_root:
        from pathlib import PureWindowsPath

        for entry in labels:
            entry["run_dir"] = str(Path(args.run_root) / PureWindowsPath(entry["run_dir"]).name)
    made = spool_from_labels(labels, Path(args.out), phases=tuple(args.phases.split(",")), dry_run=args.dry_run,
                             takeover_as_failure=args.takeover_as_failure)
    count = {}
    for m in made:
        for phase, (_, _, ok) in m["phases"].items():
            count.setdefault(phase, [0, 0])[0 if ok else 1] += 1
    print(json.dumps({"spools": len(made), "phase_success_failure": count}))
    return 0


if __name__ == "__main__":
    sys.exit(main())

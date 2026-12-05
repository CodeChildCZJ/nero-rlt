"""Unified RLT data collection = realstack DAgger run + live RLT label keys (no RLT service needed).

    python -m nero_rlt.collect r1                 # tag dag_r1_NN (auto), socket task, VLA port 9246
    python -m nero_rlt.collect r1 --port 9247     # another VLA server
    python -m nero_rlt.collect r1 --set control.speed_percent=40

The VLA executes exactly like `python -m realstack dagger` (profile executor / RTC / horizon, leader mirror with
`teleop.leader_mirror.grip_ref=command`, t takeover / b handback / z discard the last takeover segment, h / g,
Ctrl+C to end, then Enter = keep / d = discard the whole run). On top of that, the RLT label keys:

    1 = grasp success (charger held, lifted, upright)      2 = insert success (pressed fully home, flush)
    f = failure of the active phase (grasp before 1, insert after 1)
    A run can hold many attempts: after an attempt ends (the arm is back home), the next one starts by itself.

The keys are written into the RunRecord (events.jsonl, intervention/unmapped + tick); nothing is spooled live.
Afterwards the same import path as for retrofitted DAgger runs turns the run into replay:

    python -m nero_rlt.import_runrecord prefill <run dirs> --out labels.json   # key labels + gripper heuristics
    (review)  ->  python -m nero_rlt.import_runrecord spool --labels labels.json --out <root>

Why deferred: the VLA reference chunk and the RL token are recomputed from the stored observations when the RLT
service ingests the replay, so collection runs against the normal VLA server.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

LABEL_KEYS = {"1": "grasp success", "2": "insert success", "f": "failure (active phase)"}
FORCED_SETS = ["teleop.leader_mirror.grip_ref=command", "intervention.enabled=true"]


def _ensure_realstack_importable() -> None:
    """Allow an explicit NERO_STACK_ROOT override when running without pip install."""
    env_root = os.environ.get("NERO_STACK_ROOT")
    if env_root:
        stack = Path(env_root).expanduser().resolve()
        if (stack / "realstack").is_dir() and str(stack) not in sys.path:
            sys.path.insert(0, str(stack))


def _install_echo() -> None:
    from realstack.flywheel import keyboard

    cls = keyboard.KeyboardInterventionSource
    if getattr(cls, "_rlt_echo", False):
        return
    original_init = cls.__init__
    original_poll = cls.poll

    def __init__(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._rlt_phase = "grasp"

    def poll(self):
        events = original_poll(self)
        self._rlt_phase = _echo(events, getattr(self, "_rlt_phase", "grasp"))
        return events

    cls.__init__, cls.poll, cls._rlt_echo = __init__, poll, True


def _echo(events, phase: str) -> str:
    for event in events:
        key = getattr(event, "key", None)
        if key == "1":
            phase = "insert"
            print("[rlt] 1 = GRASP SUCCESS -> active phase INSERT (2 = success, f = failure)", flush=True)
        elif key == "2":
            print("[rlt] 2 = INSERT SUCCESS (next attempt starts when the arm leaves home)", flush=True)
            phase = "grasp"
        elif key == "f":
            print(f"[rlt] f = {phase.upper()} FAILURE (next attempt starts when the arm leaves home)", flush=True)
            phase = "grasp"
    return phase


def main(argv: list[str] | None = None, run_fn=None, ask=input) -> int:
    _ensure_realstack_importable()
    from realstack.apps import dagger_run

    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0].startswith("-"):
        raise SystemExit("usage: python -m nero_rlt.collect ROUND [--port P] [--set K=V ...]")
    from realstack.config.loader import load_profile

    clash = set(LABEL_KEYS) & set(load_profile("main", []).intervention.keymap)
    if clash:
        raise SystemExit(f"RLT label keys {sorted(clash)} are mapped in the realstack keymap")
    _install_echo()
    print("[rlt] label keys: " + ", ".join(f"{k} = {v}" for k, v in LABEL_KEYS.items()))
    return dagger_run.main([*argv, "--set", *FORCED_SETS], run_fn=run_fn, ask=ask)


if __name__ == "__main__":
    sys.exit(main())

"""One real-robot RLT episode through realstack (Windows client).

    python -m nero_rlt.rlt_run --mode warmup            # VLA reference executes; data -> replay (warmup)
    python -m nero_rlt.rlt_run --mode online            # actor executes in RL phases; replay -> learner update
    python -m nero_rlt.rlt_run --mode held-shadow       # NullArm (no motion): checks shapes/latency/actor output
    python -m nero_rlt.rlt_run --mode evaluation        # frozen actor, no replay (server --evaluation-only)
    python -m nero_rlt.rlt_run status | bootstrap PHASE | activate PHASE | jobs

Tag: omitted -> auto rlt_<mode>_<base>_NN (eval/shadow/warmup/online; numbers count runs in _discarded too); at
the end Enter = keep, d = move the run to <runs-root>/_discarded (+ a one-line round summary). --no-ask skips it.
Prompt defaults to the service's; teleop.leader_mirror.grip_ref=command is forced.

Keys during the episode (console):  1 = grasp success -> insert phase, 2 = insert success (episode done),
f = failure of the active phase, q = abort (no replay). realstack keys unchanged: t takeover / b handback (leader
mirror), h hold, g resume, x clear fault, a align leader. Ctrl+C = stop without labels (no replay).

The realstack profile is loaded as usual (default `main`) and then FORCED to the RLT execution contract:
contract rlt_nero (full-size RGB + state8 deg/mm), executor sync (stop-and-go C-step chunks, no RTC),
control.horizon = C from the service, no policy shapers, no action_hz decoupling. Everything else (safety chain,
leader mirror, speed 30 %, gripper force, home) is the profile's.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path


def _realstack_path() -> None:
    """Allow an explicit NERO_STACK_ROOT override when running without pip install."""
    env_root = os.environ.get("NERO_STACK_ROOT")
    if env_root:
        stack = Path(env_root).expanduser().resolve()
        if (stack / "realstack").is_dir() and str(stack) not in sys.path:
            sys.path.insert(0, str(stack))


def default_rlt_runs_root() -> Path:
    """Portable default runs root: NERO_RLT_RUNS_ROOT > realstack default_runs_root()/rlt > cwd/runs/rlt."""
    env = os.environ.get("NERO_RLT_RUNS_ROOT")
    if env:
        return Path(env).expanduser()
    _realstack_path()
    try:
        from realstack.apps.dagger_run import default_runs_root

        return default_runs_root() / "rlt"
    except Exception:
        return Path.cwd() / "runs" / "rlt"


def _transport(args, image_transport: str = "jpeg"):
    from .transport import RemoteRLTTransport

    if args.allow_lan:
        from realstack.policy.transport import ensure_no_proxy

        host = args.endpoint.split("//", 1)[1].rsplit(":", 1)[0]
        ensure_no_proxy(host)
    return RemoteRLTTransport(args.endpoint, image_transport, 85, allow_lan=args.allow_lan)


def check_metadata(meta: dict, spec, *, mode: str, dry_run: bool) -> None:
    if meta.get("robot_spec_digest") != spec.digest():
        raise SystemExit(f"robot spec mismatch: service {meta.get('robot_spec', {}).get('name')} "
                         f"(digest {str(meta.get('robot_spec_digest'))[:12]}) != local {spec.name} "
                         f"({spec.digest()[:12]})")
    if meta.get("wire_units") != "deg_mm":
        raise SystemExit(f"service wire units {meta.get('wire_units')!r} != deg_mm")
    if meta.get("mock_forbidden_on_robot") and not dry_run:
        raise SystemExit("mock RLT backend: robot motion is forbidden (use --mode held-shadow / --dry-run)")
    if mode == "evaluation" and not meta.get("evaluation_only"):
        raise SystemExit("--mode evaluation needs a service started with --evaluation-only")


MODE_SHORT = {"warmup": "warmup", "online": "online", "held-shadow": "shadow", "evaluation": "eval"}


def base_short(checkpoint_id: str) -> str:
    """socket_v1_dag1_5999 -> dag1_5999; socket_v1_29999 -> v1_29999 (tag-safe)."""
    value = re.sub(r"^socket_", "", str(checkpoint_id))
    value = re.sub(r"^v1_(?=dag)", "", value)
    return re.sub(r"[^A-Za-z0-9_]+", "_", value)


def tag_prefix(mode: str, checkpoint_id: str) -> str:
    return f"rlt_{MODE_SHORT[mode]}_{base_short(checkpoint_id)}"


def next_index(runs_root: Path, prefix: str) -> int:
    """Max NN + 1 over runs_root and runs_root/_discarded (discarded runs keep their number), like dagger_run."""
    pattern = re.compile(rf"_{re.escape(prefix)}_(\d+)$")
    best = 0
    for root in (runs_root, runs_root / "_discarded"):
        if root.is_dir():
            for path in root.iterdir():
                match = pattern.search(path.name)
                if match and path.is_dir():
                    best = max(best, int(match.group(1)))
    return best + 1


def round_summary(runs_root: Path, prefix: str) -> str:
    """One line over the kept runs of this prefix: count, labelled outcomes, discarded count."""
    pattern = re.compile(rf"_{re.escape(prefix)}_\d+$")
    kept = [p for p in sorted(runs_root.glob("*")) if p.is_dir() and pattern.search(p.name)]
    discarded = [p for p in sorted((runs_root / "_discarded").glob("*")) if p.is_dir() and pattern.search(p.name)]
    counts = {}
    for run in kept:
        try:
            outcomes = json.loads((run / "meta.json").read_text(encoding="utf-8")).get("rlt", {}).get("outcomes", {})
        except (OSError, ValueError):
            outcomes = {}
        for phase, value in outcomes.items():
            key = f"{phase}_{'ok' if value else 'fail' if value is False else 'unlabelled'}"
            counts[key] = counts.get(key, 0) + 1
    detail = ", ".join(f"{k} {v}" for k, v in sorted(counts.items())) or "no labels"
    return f"round {prefix}: kept {len(kept)} run(s) ({detail}); discarded {len(discarded)}"


def keep_or_discard(run_dir: Path, runs_root: Path, ask, before_move=None) -> bool:
    """Enter = keep, d = move the whole run to runs_root/_discarded (not deleted). Returns True if kept."""
    try:
        answer = ask("[rlt] Enter = keep this run, d = discard (move to _discarded): ").strip().lower()
    except EOFError:
        answer = ""
    if answer != "d":
        return True
    if before_move is not None:
        before_move()  # e.g. abort the replay spool, so the uploader never picks the run up from _discarded
    target = runs_root / "_discarded" / run_dir.name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(run_dir), str(target))
    print(f"[rlt] moved to {target} (not deleted; move it back to keep it)")
    return False


def forced_overrides(chunk_size: int, runs_root: Path) -> list[str]:
    return [
        "policy.contract=rlt_nero",
        "policy.executor=sync",
        f"control.horizon={int(chunk_size)}",
        "policy.allowed_conditioning=[]",
        "policy.image_resize=null",
        "policy.shapers=[]",
        "policy.action_hz=null",
        f"logging.root={runs_root.as_posix()}",
        "intervention.enabled=true",
        "teleop.leader_mirror.grip_ref=command",  # b3111ee, same as nero_rlt.collect / dagger collection
    ]


def run_episode(args, ask=input) -> int:
    _realstack_path()
    from realstack.apps.run import assemble_loop, build_leader, video_fps
    from realstack.config.loader import load_profile, profile_snapshot
    from realstack.core.clock import MonotonicClock
    from realstack.core.types import Source
    from realstack.eval.record import RunRecord
    from realstack.flywheel.keyboard import KeyboardInterventionSource
    from realstack.hw.session import HardwareSession

    from .realstack_bridge import RltEpisode, RltKeySource, RltPolicyClient, RltRecorder, register_contract
    from .replay_spool import abort_spool, create_spool, launch_uploader, seal_spool, wait_for_job
    from .spec import spec_for

    register_contract()
    spec = spec_for(args.task)
    dry_run = args.dry_run or args.mode == "held-shadow"
    transport = _transport(args)
    meta = transport.request({"command": "metadata"})["metadata"]
    check_metadata(meta, spec, mode=args.mode, dry_run=dry_run)
    chunk = int(meta["rl_chunk_size"])
    runs_root = Path(args.runs_root).resolve()
    runs_root.mkdir(parents=True, exist_ok=True)
    prefix = tag_prefix(args.mode, meta["checkpoint_id"])
    if args.tag is None:
        args.tag = f"{prefix}_{next_index(runs_root, prefix):02d}"
        print(f"[rlt] tag={args.tag} (auto)")
    else:
        prefix = None
    user = [kv for group in args.overrides for kv in group]
    # the service prompt is authoritative (the main profile defaults to another task); an explicit --set wins
    prompt = [] if any(kv.startswith("policy.prompt=") for kv in user) else [f"policy.prompt={meta['prompt']}"]
    overrides = prompt + user + forced_overrides(chunk, runs_root)
    profile = load_profile(args.profile, overrides)
    if profile.policy.prompt != meta["prompt"]:
        raise SystemExit(f"prompt mismatch: profile {profile.policy.prompt!r} != service {meta['prompt']!r} "
                         f"(pass --set \"policy.prompt=...\")")
    if profile.policy.executor != "sync" or profile.control.horizon != chunk:
        raise SystemExit("internal: RLT execution contract not applied")
    print(f"[rlt] service {args.endpoint}: base {meta['checkpoint_id']} H{meta['base_action_horizon']} "
          f"C{chunk} phases={meta['phases']} rl_phases={meta['rl_phases']} actor={meta['actor_mode']} "
          f"update={meta['update_mode']} mode={args.mode} dry_run={dry_run}")
    print(f"[rlt] keys: {' / '.join(f'{k}={p} success' for k, p in zip(spec.success_keys, spec.phases))}, "
          f"{spec.failure_key}=failure, {spec.abort_key}=abort; t/b takeover/handback, h hold, g resume")

    clock = MonotonicClock()
    record = RunRecord(profile.logging.root, args.tag, profile_snapshot(profile), video=profile.logging.video,
                       fps=video_fps(profile), clock=clock,
                       extra_meta={"collect_mode": f"rlt_{args.mode}", "rlt_metadata": meta,
                                   "leader_gripper_scale": float(profile.teleop.leader_gripper_scale)})
    run_dir = Path(record.dir)
    episode = RltEpisode(spec, args.mode, run_dir if args.mode in {"warmup", "online"} else None)
    recorder = RltRecorder(record, episode, spec)
    spool_args = argparse.Namespace(mode=args.mode, service_endpoint=args.endpoint, runs_root=runs_root)
    if episode.collecting:
        transport.request({"command": "status"})
        create_spool(spool_args, run_dir, meta)
    keyboard = KeyboardInterventionSource(profile.intervention.keymap, clock=clock)
    keys = RltKeySource(keyboard, episode, spec)
    client = RltPolicyClient(transport, episode, spec, exploration_scale=args.explore_scale, chunk_size=chunk)
    session = HardwareSession.from_profile(profile, dry_run, clock)
    status = "error"
    try:
        with session:
            leader, sniffer = build_leader(profile, session.arm, clock)
            try:
                loop = assemble_loop(profile, arm=session.arm, gripper=session.gripper, cameras=session.cameras,
                                     client=client, clock=clock, record=recorder, intervention=keys,
                                     leader=leader)
                episode.bind(loop)
                client.armed = True
                print(f"[rlt] ACTIVE PHASE: {episode.phase.upper()}", flush=True)
                try:
                    status = loop.run(max_steps=args.max_steps)
                finally:
                    close = getattr(loop.parts.arbiter.sources.get(Source.POLICY), "close", None)
                    if close is not None:
                        close()
            finally:
                mirror = getattr(leader, "mirror", None)
                if mirror is not None:
                    mirror.close()
                if sniffer is not None:
                    sniffer.stop()
    except KeyboardInterrupt:
        status = "interrupted"
        record.close("interrupted")
    finally:
        keys.close()
        episode.flush_images()
    # hardware is released here (session exited)
    print(f"[rlt] loop ended: {status}; run dir {run_dir}")
    kept = args.no_ask or keep_or_discard(
        run_dir, runs_root, ask, before_move=(lambda: abort_spool(run_dir)) if episode.collecting else None)
    if prefix is not None:
        print("[rlt] " + round_summary(runs_root, prefix))
    if not kept:
        if episode.collecting:
            print("[rlt] discarded: no replay for this episode")
        return 0
    if not episode.collecting:
        return 0
    complete = episode.complete_phases()
    if episode.aborted or not complete or status not in {"ok", "hold"}:
        abort_spool(run_dir)
        print(f"[rlt] no replay for this episode (aborted={episode.aborted}, labelled phases={list(complete)}, "
              f"status={status})")
        return 1 if episode.aborted else 0
    seal_spool(spool_args, run_dir, complete)
    launch_uploader(spool_args)
    print(f"[rlt] sealed {list(complete)} -> background uploader ({runs_root / 'replay_uploader.log'})")
    if args.mode == "online" or args.wait:
        progress = wait_for_job(run_dir, timeout=args.wait_timeout)
        print(f"[rlt] replay job done: {json.dumps(progress.get('results', {}), default=str)[:600]}")
    return 0


def admin(args) -> int:
    transport = _transport(args, image_transport="raw")
    if args.command == "status":
        value = transport.request({"command": "status"})["status"]
    elif args.command == "jobs":
        value = transport.request({"command": "replay_jobs"})["jobs"]
    elif args.command == "metadata":
        value = transport.request({"command": "metadata"})["metadata"]
    elif args.command == "bootstrap":
        value = transport.request({"command": "bootstrap", "phase": args.phase, "count": args.count})
    elif args.command == "activate":
        value = transport.request({"command": "activate", "phase": args.phase})
    else:
        raise SystemExit(f"unknown command {args.command}")
    print(json.dumps(value, indent=2, ensure_ascii=False, default=str))
    return 0


def main(argv: list[str] | None = None, ask=input) -> int:
    parser = argparse.ArgumentParser(prog="python -m nero_rlt.rlt_run", description=__doc__.splitlines()[0])
    parser.add_argument("command", nargs="?", default="episode",
                        choices=("episode", "status", "jobs", "metadata", "bootstrap", "activate"))
    parser.add_argument("phase", nargs="?", default=None)
    parser.add_argument("--mode", default="warmup", choices=("warmup", "online", "held-shadow", "evaluation"))
    parser.add_argument("--task", default="socket")
    parser.add_argument("--endpoint", default="ws://127.0.0.1:18505",
                        help="RLT service (default: loopback SSH tunnel). LAN URLs need --allow-lan")
    parser.add_argument("--allow-lan", action="store_true")
    parser.add_argument("--profile", default="main")
    parser.add_argument("--tag", default=None,
                        help="default: auto rlt_<mode>_<base>_NN (numbers include runs in _discarded)")
    parser.add_argument("--no-ask", action="store_true", help="do not ask keep/discard at the end")
    parser.add_argument("--set", dest="overrides", action="append", nargs="+", default=[], metavar="K=V")
    parser.add_argument("--runs-root", default=None,
                        help="runs output root (default: NERO_RLT_RUNS_ROOT or <realstack runs>/rlt)")
    parser.add_argument("--dry-run", action="store_true", help="NullArm (no motion); cameras + service real")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--explore-scale", type=float, default=0.0,
                        help="online Gaussian exploration std = 0.03 * scale (paper: small fixed std; 145: 0)")
    parser.add_argument("--wait", action="store_true", help="also wait for warmup replay jobs")
    parser.add_argument("--wait-timeout", type=float, default=1800)
    parser.add_argument("--count", type=int, default=0, help="bootstrap optimizer steps (0 = replay x UTD)")
    args = parser.parse_args(argv)
    if args.runs_root is None:
        args.runs_root = str(default_rlt_runs_root())
    _realstack_path()
    if args.command == "episode":
        return run_episode(args, ask=ask)
    if args.command in {"bootstrap", "activate"} and not args.phase:
        parser.error(f"{args.command} needs a phase")
    return admin(args)


if __name__ == "__main__":
    raise SystemExit(main())

"""Offline bootstrap of one phase learner straight from its durable replay (no service, no robot).

    # tuning: episode-level held-out split, periodic val metrics, separate output dir (learner untouched)
    python tools/offline_bootstrap.py RUN_ROOT --phase insert --holdout 4 --steps 40000 --tag b30 --set beta=30
    # final: all episodes, same code path as the service command `bootstrap PHASE`, writes the learner
    python tools/offline_bootstrap.py RUN_ROOT --phase insert --final [--count 0]

The learner config is the one the service saved with the replay (checkpoints/latest.pt); `--set k=v` overrides
OnlineRLTConfig fields (beta, tau, actor_lr, critic_lr, gamma, batch_size, ...). In --final mode an override that
changes the config re-initialises the learner with it (the service must later be started with matching flags).
Stop the service first (one writer per run root).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def parse_sets(items):
    out = {}
    for item in items or []:
        key, _, value = item.partition("=")
        try:
            out[key] = json.loads(value)
        except json.JSONDecodeError:
            out[key] = value
    return out


def load_episodes(replay_root: Path):
    episodes = []
    for manifest_path in sorted(replay_root.glob("episode_*.json")):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        with np.load(replay_root / manifest["npz"], allow_pickle=False) as data:
            batch = {k: data[k] for k in data.files}
        job = re.search(r"hardware_run=([^;]+)", manifest.get("operator_note", ""))
        job = job.group(1) if job else manifest_path.stem
        episodes.append({"manifest": manifest, "batch": batch, "job": job,
                         "source": "demo" if job.startswith("demo_") else "dagger",
                         "success": bool(manifest["success"])})
    return episodes


def split_holdout(episodes, k: int, seed: int):
    """Stratified (success x source) episode-level split: every k-th episode of each stratum (shuffled) -> val."""
    rng = np.random.default_rng(seed)
    val = set()
    for success in (True, False):
        for source in ("demo", "dagger"):
            idx = [i for i, e in enumerate(episodes) if e["success"] == success and e["source"] == source]
            if len(idx) < 2:
                continue  # never move a stratum's only episode out of training
            rng.shuffle(idx)
            val |= set(idx[: min(len(idx) - 1, max(1, round(len(idx) / k)))])
    return [e for i, e in enumerate(episodes) if i not in val], [e for i, e in enumerate(episodes) if i in val]


def split_fold(episodes, folds: int, fold: int, seed: int):
    """Stratified (success x source) k-fold: each stratum is shuffled and dealt round-robin to the folds."""
    rng = np.random.default_rng(seed)
    val = set()
    for success in (True, False):
        for source in ("demo", "dagger"):
            idx = [i for i, e in enumerate(episodes) if e["success"] == success and e["source"] == source]
            rng.shuffle(idx)
            val |= {i for n, i in enumerate(idx) if n % folds == fold}
    return [e for i, e in enumerate(episodes) if i not in val], [e for i, e in enumerate(episodes) if i in val]


def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return None
    pos, neg = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float((pos > neg).mean() + 0.5 * (pos == neg).mean())


def evaluate(agent, episodes, spec, device):
    import torch

    half = (np.asarray(spec.high) - np.asarray(spec.low)) / 2.0
    limits = np.asarray(agent.config.residual_limits, np.float32)
    td, q_terminal, q_first, res, at_lim, mse_act, mse_ref, q_max = [], {True: [], False: []}, {True: [], False: []}, [], [], [], [], []
    groups = {g: {"actor": [], "ref": []} for g in ("human", "policy", "demo")}
    q_gain = []
    for m in (agent.actor, agent.q1, agent.q2):
        m.eval()
    with torch.no_grad():
        for e in episodes:
            t = {k: torch.as_tensor(v, dtype=torch.float32, device=device) for k, v in e["batch"].items()}
            q = torch.minimum(agent.q1(t["state"], t["action"]), agent.q2(t["state"], t["action"]))
            na = agent.actor_target.mean(t["next_state"], t["next_reference"])
            qn = torch.minimum(agent.q1_target(t["next_state"], na), agent.q2_target(t["next_state"], na))
            target = t["reward"] + (1 - t["done"]) * agent.config.chunk_discount * qn
            td.append((agent.q1(t["state"], t["action"]) - target).abs().cpu().numpy())
            q = q.cpu().numpy()
            q_max.append(float(np.abs(q).max()))
            done = e["batch"]["done"] > 0.5
            q_terminal[e["success"]].append(float(q[done].mean() if done.any() else q[-1]))
            q_first[e["success"]].append(float(q[0]))
            act = agent.actor.mean(t["state"], t["reference"])
            r = (act - t["reference"]).cpu().numpy().reshape(-1, spec.action_dim)
            res.append(np.abs(r) * half)
            at_lim.append(np.abs(r) >= limits * 0.98)
            # Human windows store reference := executed correction (145/paper). Recover the frozen VLA reference
            # of window k from next_reference of window k-1 when the windows are contiguous (state continuity).
            human = e["batch"]["intervention"] > 0.5
            vla_ref = t["reference"].clone()
            known = np.ones(len(human), dtype=bool)
            state_np, next_np = e["batch"]["state"], e["batch"]["next_state"]
            # next_state of the window starting C actions earlier is this window's state (stride-2, overlapping)
            by_next = {row.tobytes(): j for j, row in enumerate(next_np)}
            for k in np.nonzero(human)[0]:
                j = by_next.get(state_np[k].tobytes())
                if j is not None:
                    vla_ref[k] = t["next_reference"][j]
                else:
                    known[k] = False
            act_vla = agent.actor.mean(t["state"], vla_ref)
            q_act = torch.minimum(agent.q1(t["state"], act_vla), agent.q2(t["state"], act_vla))
            q_ref = torch.minimum(agent.q1(t["state"], vla_ref), agent.q2(t["state"], vla_ref))
            q_gain.append((q_act - q_ref).cpu().numpy()[known])
            if e["success"]:
                a = t["action"]
                mse_act.append(float(((act - a) ** 2).mean()))
                mse_ref.append(float(((t["reference"] - a) ** 2).mean()))
                # a5: only human corrections carry signal -> split per executor, against the VLA reference
                err_act = ((act_vla - a) ** 2).mean(dim=(1, 2)).cpu().numpy()
                err_ref = ((vla_ref - a) ** 2).mean(dim=(1, 2)).cpu().numpy()
                if e["source"] == "demo":
                    masks = {"demo": known}
                else:
                    masks = {"human": human & known, "policy": ~human}
                for g, m in masks.items():
                    groups[g]["actor"].append(err_act[m])
                    groups[g]["ref"].append(err_ref[m])
    for m in (agent.actor, agent.q1, agent.q2):
        m.train()
    if not episodes:
        return {"episodes": 0}
    res, at_lim = np.concatenate(res), np.concatenate(at_lim)
    return {
        "td_abs_mean": float(np.concatenate(td).mean()), "td_abs_p90": float(np.percentile(np.concatenate(td), 90)),
        "auc_terminal_q": auc(q_terminal[True], q_terminal[False]),
        "auc_first_q": auc(q_first[True], q_first[False]),
        "q_terminal_success_mean": float(np.mean(q_terminal[True])) if q_terminal[True] else None,
        "q_terminal_failure_mean": float(np.mean(q_terminal[False])) if q_terminal[False] else None,
        "q_abs_max": float(max(q_max)),
        "residual_wire_mean": [round(float(x), 4) for x in res.mean(axis=0)],
        "residual_wire_p90": [round(float(x), 4) for x in np.percentile(res, 90, axis=0)],
        "frac_at_limit": [round(float(x), 4) for x in at_lim.mean(axis=0)],
        "success_mse_actor_vs_action": float(np.mean(mse_act)) if mse_act else None,
        "success_mse_ref_vs_action": float(np.mean(mse_ref)) if mse_ref else None,
        "success_mse_by_group": {
            g: (lambda a, r: {"windows": int(a.size), "actor": float(a.mean()), "ref": float(r.mean()),
                              "rel_improvement_pct": float(100 * (r.mean() - a.mean()) / max(r.mean(), 1e-12))}
                if a.size else {"windows": 0})(np.concatenate(v["actor"]) if v["actor"] else np.zeros(0),
                                               np.concatenate(v["ref"]) if v["ref"] else np.zeros(0))
            for g, v in groups.items()},
        "human_windows_ref_recovered": int(sum(g.size for g in groups["human"]["actor"])),
        "q_actor_minus_ref_mean": float(np.concatenate(q_gain).mean()),
        "q_actor_minus_ref_frac_pos": float((np.concatenate(q_gain) > 0).mean()),
        "episodes": len(episodes), "failures": len(q_terminal[False]),
    }


def main() -> int:
    import torch

    from nero_rlt.agent import OnlineRLTAgent, OnlineRLTConfig
    from nero_rlt.phase_learner import PhaseLearner
    from nero_rlt.spec import spec_for

    parser = argparse.ArgumentParser()
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--phase", default="insert")
    parser.add_argument("--task", default="socket")
    parser.add_argument("--final", action="store_true", help="all episodes, write the learner (latest.pt)")
    parser.add_argument("--holdout", type=int, default=4, help="tuning: 1/k of each stratum held out")
    parser.add_argument("--folds", type=int, default=0, help="k-fold CV (with --fold); overrides --holdout")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--steps", type=int, default=0, help="tuning steps (0 = train transitions x UTD)")
    parser.add_argument("--count", type=int, default=0, help="final: optimizer steps (0 = replay x UTD)")
    parser.add_argument("--eval-every", type=int, default=2000)
    parser.add_argument("--tag", default="default")
    parser.add_argument("--set", dest="sets", action="append", default=[], metavar="K=V")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--utd", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--phase-index", type=int, default=1, help="seed offset; socket: grasp 0, insert 1")
    parser.add_argument("--warmup-episodes", type=int, default=20)
    parser.add_argument("--warmup-successes", type=int, default=8)
    parser.add_argument("--warmup-transitions", type=int, default=400)
    args = parser.parse_args()
    phase_root = args.run_root / args.phase
    latest = phase_root / "checkpoints/latest.pt"
    saved = torch.load(latest, map_location="cpu", weights_only=False)
    base = saved["agent"]["config"]
    overrides = parse_sets(args.sets)
    config = OnlineRLTConfig.from_dict({**base, **overrides})
    spec = spec_for(args.task)
    seed = args.seed + 1000 * args.phase_index

    if args.final:
        if saved.get("bootstrap_completed"):
            print(json.dumps({"already_completed": True}), flush=True)
            return 0
        if config != OnlineRLTConfig.from_dict(base):
            backup = latest.with_name(f"latest.pre_override_{time.strftime('%H%M%S')}.pt")
            latest.rename(backup)
            print(f"config override {overrides}: re-initialising learner (old init kept at {backup.name})")
        ns = argparse.Namespace(device=args.device, utd=args.utd, seed=args.seed, update_mode="episode",
                                warmup_episodes=args.warmup_episodes, warmup_successes=args.warmup_successes,
                                warmup_transitions=args.warmup_transitions)
        learner = PhaseLearner(args.phase, args.run_root, config, ns, phase_index=args.phase_index)
        started = time.monotonic()
        result = learner.bootstrap(args.count)
        metrics = evaluate(learner.agent, load_episodes(phase_root / "replay"), spec, args.device)
        out = {"mode": "final", "seconds": round(time.monotonic() - started, 1), "completed": result.get("completed"),
               "overrides": overrides, "in_sample": metrics, "last_metrics": result.get("last_metrics")}
        (phase_root / "final_bootstrap.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(json.dumps(out), flush=True)
        return 0

    episodes = load_episodes(phase_root / "replay")
    if args.folds:
        train, val = split_fold(episodes, args.folds, args.fold, args.seed)
    else:
        train, val = split_holdout(episodes, args.holdout, args.seed)
    agent = OnlineRLTAgent(config, device=args.device, seed=seed)
    for e in train:
        agent.replay.add_batch({k: e["batch"][k] for k in agent.replay.REQUIRED})
    steps = args.steps or len(agent.replay) * args.utd
    out_dir = phase_root / "offline" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    split = {"train": [e["job"] for e in train], "val": [e["job"] for e in val]}
    (out_dir / "split.json").write_text(json.dumps(split, indent=1), encoding="utf-8")
    log = (out_dir / "eval.jsonl").open("w", encoding="utf-8")
    print(json.dumps({"tag": args.tag, "overrides": overrides, "train_episodes": len(train), "val_episodes": len(val),
                      "train_transitions": len(agent.replay), "steps": steps}), flush=True)
    started = time.monotonic()
    last = None
    for step in range(1, steps + 1):
        value = agent.train_step()
        if value is not None:
            last = value
        if step % args.eval_every == 0 or step == steps:
            row = {"step": step, "seconds": round(time.monotonic() - started, 1),
                   "critic_loss": last and last["critic_loss"], "bc_loss": last and last["bc_loss"],
                   "val": evaluate(agent, val, spec, args.device)}
            if step == steps:
                row["train"] = evaluate(agent, train, spec, args.device)
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(json.dumps(row), flush=True)
            qmax = row["val"].get("q_abs_max", 0.0)
            if not np.isfinite(qmax) or qmax > 10:
                print("Q blow-up; stopping", flush=True)
                break
    torch.save({"config": config.to_dict(), "agent": agent.checkpoint(), "overrides": overrides, "split": split},
               out_dir / "agent.pt")
    return 0


if __name__ == "__main__":
    sys.exit(main())

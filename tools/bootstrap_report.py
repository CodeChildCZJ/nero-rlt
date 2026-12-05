"""Offline-bootstrap diagnostics for one phase learner (run on the service host, after `bootstrap PHASE`).

    python tools/bootstrap_report.py RUN_ROOT/insert [--device cuda] [--out report.json]

Reports, from the learner checkpoint + its replay episodes:
  - training curve (critic loss, Q, BC loss) from training.jsonl
  - Q on the replay data per episode, split success / failure (and demo / DAgger by job name); separation AUC
  - TD residual on replay (in-sample; there is no held-out set during bootstrap)
  - actor vs reference: |actor - ref| per dim in wire units (deg / mm) and fraction at the residual limit
  - Q(actor) - Q(ref), the critic's own claim of improvement (off-data -> optimistic; see notes)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def auc(pos: np.ndarray, neg: np.ndarray) -> float | None:
    if len(pos) == 0 or len(neg) == 0:
        return None
    pos, neg = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float((pos > neg).mean() + 0.5 * (pos == neg).mean())


def quantiles(x) -> dict:
    x = np.asarray(x, np.float64)
    if x.size == 0:
        return {}
    return {k: round(float(v), 4) for k, v in zip(("min", "p10", "p50", "p90", "max"),
                                                np.percentile(x, [0, 10, 50, 90, 100]))} | {
        "mean": round(float(x.mean()), 4)}


def main() -> int:
    import torch

    from nero_rlt.agent import OnlineRLTAgent, OnlineRLTConfig
    from nero_rlt.spec import spec_for

    parser = argparse.ArgumentParser()
    parser.add_argument("phase_root", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--task", default="socket")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    root = args.phase_root
    ckpt = torch.load(root / "checkpoints/latest.pt", map_location="cpu", weights_only=False)
    config = OnlineRLTConfig.from_dict(ckpt["agent"]["config"])
    agent = OnlineRLTAgent(config, device=args.device)
    agent.load_checkpoint(ckpt["agent"])
    for m in (agent.actor, agent.q1, agent.q2):
        m.eval()
    spec = spec_for(args.task)
    half = (np.asarray(spec.high) - np.asarray(spec.low)) / 2.0

    curve = []
    log = root / "training.jsonl"
    if log.is_file():
        rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
        step = max(1, len(rows) // 20)
        for row in rows[::step] + rows[-1:]:
            curve.append({k: row.get(k) for k in ("update_step", "critic_loss", "q1_mean", "target_q_mean",
                                                   "actor_q_mean", "bc_loss")})

    per_episode = []
    all_td, all_res, all_gain, at_limit = [], [], [], []
    limits = np.asarray(config.residual_limits, np.float32)
    for manifest_path in sorted((root / "replay").glob("episode_*.json")):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        data = np.load(root / "replay" / manifest["npz"])
        t = {k: torch.as_tensor(data[k], dtype=torch.float32, device=args.device) for k in data.files}
        with torch.no_grad():
            q_data = torch.minimum(agent.q1(t["state"], t["action"]), agent.q2(t["state"], t["action"]))
            q_ref = torch.minimum(agent.q1(t["state"], t["reference"]), agent.q2(t["state"], t["reference"]))
            act = agent.actor.mean(t["state"], t["reference"])
            q_act = torch.minimum(agent.q1(t["state"], act), agent.q2(t["state"], act))
            next_act = agent.actor_target.mean(t["next_state"], t["next_reference"])
            q_next = torch.minimum(agent.q1_target(t["next_state"], next_act),
                                   agent.q2_target(t["next_state"], next_act))
            target = t["reward"] + (1 - t["done"]) * config.chunk_discount * q_next
            td = (agent.q1(t["state"], t["action"]) - target).abs()
        residual = (act - t["reference"]).cpu().numpy()  # normalized
        res_wire = np.abs(residual) * half
        all_res.append(res_wire.reshape(-1, spec.action_dim))
        at_limit.append((np.abs(residual).reshape(-1, spec.action_dim) >= limits * 0.98).mean(axis=0))
        all_td.append(td.cpu().numpy())
        all_gain.append((q_act - q_ref).cpu().numpy())
        note = manifest.get("operator_note", "")
        job = re.search(r"hardware_run=([^;]+)", note)
        job = job.group(1) if job else manifest_path.stem
        q = q_data.cpu().numpy()
        per_episode.append({"episode": manifest["episode_index"], "job": job, "success": manifest["success"],
                            "source": "demo" if job.startswith("demo_") else "dagger",
                            "transitions": manifest["transitions"], "q_first": float(q[0]),
                            "q_last": float(q[-1]), "q_mean": float(q.mean())})

    succ = [e for e in per_episode if e["success"]]
    fail = [e for e in per_episode if not e["success"]]
    res = np.concatenate(all_res) if all_res else np.zeros((0, spec.action_dim))
    report = {
        "phase_root": str(root), "phase": ckpt.get("phase"), "bootstrap_completed": ckpt.get("bootstrap_completed"),
        "update_step": ckpt["agent"].get("update_step"), "config": ckpt["agent"]["config"],
        "episodes": {"total": len(per_episode), "success": len(succ), "failure": len(fail),
                     "demo": sum(e["source"] == "demo" for e in per_episode)},
        "training_curve": curve,
        "q_separation": {
            "auc_q_first": auc([e["q_first"] for e in succ], [e["q_first"] for e in fail]),
            "auc_q_mean": auc([e["q_mean"] for e in succ], [e["q_mean"] for e in fail]),
            "q_first_success": quantiles([e["q_first"] for e in succ]),
            "q_first_failure": quantiles([e["q_first"] for e in fail]),
            "q_last_success": quantiles([e["q_last"] for e in succ]),
            "q_last_failure": quantiles([e["q_last"] for e in fail]),
        },
        "td_abs_error": quantiles(np.concatenate(all_td)) if all_td else {},
        "actor_minus_reference_wire": {
            name: {"mean": round(float(res[:, i].mean()), 4), "p90": round(float(np.percentile(res[:, i], 90)), 4),
                   "limit": round(float(spec.residual_limit_wire[i]), 3),
                   "frac_at_limit": round(float(np.mean([a[i] for a in at_limit])), 4)}
            for i, name in enumerate(spec.dim_names)} if len(res) else {},
        "q_actor_minus_q_reference": quantiles(np.concatenate(all_gain)) if all_gain else {},
        "per_episode": per_episode,
        "notes": [
            "Offline only: all quantities are on the training replay (no held-out set, no robot).",
            "Q(actor)-Q(ref) > 0 is the critic's own claim and is optimistic off the data (no conservative term).",
            "AUC = P(Q of a success episode > Q of a failure episode); ~0.5 = critic cannot tell outcomes apart.",
        ],
    }
    text = json.dumps(report, indent=1, default=float)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    summary = {k: report[k] for k in ("episodes", "q_separation", "td_abs_error", "q_actor_minus_q_reference")}
    print(json.dumps(summary, indent=1, default=float))
    print(json.dumps(report["actor_minus_reference_wire"], default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Summarise offline_bootstrap tuning runs: python tools/sweep_summary.py PHASE_ROOT [PHASE_ROOT ...] [--tags a,b]"""

from __future__ import annotations

import json
from pathlib import Path
import sys


def fmt(row):
    v = row["val"]
    rel = 100 * (v["success_mse_ref_vs_action"] - v["success_mse_actor_vs_action"]) / v["success_mse_ref_vs_action"]
    return (f'{row["step"]:>5} td={v["td_abs_mean"]:.3f} aucT={v["auc_terminal_q"]} auc1={v["auc_first_q"]:.2f} '
            f'qmax={v["q_abs_max"]:.2f} lim={max(v["frac_at_limit"]):.3f} rel={rel:+.2f}%'
            + "".join(f' {g[0]}={d["rel_improvement_pct"]:+.2f}%' for g, d in v.get("success_mse_by_group", {}).items()
                      if d.get("windows"))
            + (f' dQ={v["q_actor_minus_ref_mean"]:+.4f}/{100 * v["q_actor_minus_ref_frac_pos"]:.0f}%'
               if "q_actor_minus_ref_mean" in v else ""))


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--tags")]
    tags = None
    for a in sys.argv[1:]:
        if a.startswith("--tags="):
            tags = a.split("=", 1)[1].split(",")
    for root in map(Path, args):
        for run in sorted((root / "offline").iterdir()):
            if tags and run.name not in tags:
                continue
            path = run / "eval.jsonl"
            if not path.is_file():
                continue
            rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            if not rows:
                continue
            pick = [rows[0], rows[len(rows) // 2], rows[-1]]
            done = "done" if (run / "agent.pt").is_file() else "running"
            print(f"{root.parent.name} {run.name} [{done} {len(rows)}] " + " | ".join(fmt(r) for r in pick))
    return 0


if __name__ == "__main__":
    sys.exit(main())

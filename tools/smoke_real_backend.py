#!/usr/bin/env python3
"""Server-side smoke on 223 with the REAL base checkpoint (no robot, no dataset needed).

1. writes an UNTRAINED random RL-token checkpoint bound to the base checkpoint (schema nero-rlt-token-v1,
   marked "untrained_smoke_only") - only to exercise loading + the identity guard; never serve it to a robot;
2. builds the resident service (openpi backend, serve config) in-process;
3. runs held-shadow / warmup inference with synthetic 480x640 images and reports shapes, units and latency.

    TMPDIR=... CUDA_VISIBLE_DEVICES=3 .venv/bin/python tools/smoke_real_backend.py \
        --openpi-root ... --checkpoint .../15000 --checkpoint-id socket_v1_15000 \
        --native-config pi05_nero_b3_socket_v1 --serve-config pi05_nero_b3_socket_v1_serve --out /tmp/x
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nero_rlt.openpi_runtime import checkpoint_contract_digest  # noqa: E402
from nero_rlt.server import ResidentNeroRLT, parse_args  # noqa: E402
from nero_rlt.token_model import Pi05RLTokenConfig, Pi05RLTokenModel  # noqa: E402

PROMPT = "plug the white charger into the socket closest to the power cord"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--openpi-root", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--checkpoint-id", required=True)
    ap.add_argument("--native-config", required=True)
    ap.add_argument("--serve-config", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--n", type=int, default=8)
    a = ap.parse_args()

    token_dir = a.out / "token_untrained"
    token_dir.mkdir(parents=True, exist_ok=True)
    config = Pi05RLTokenConfig(max_tokens=768, encoder_layers=2, decoder_layers=2)
    torch.manual_seed(0)
    torch.save(Pi05RLTokenModel(config).state_dict(), token_dir / "model.pt")
    (token_dir / "manifest.json").write_text(json.dumps({
        "schema": "nero-rlt-token-v1",
        "untrained_smoke_only": True,
        "token_config": config.to_dict(),
        "base_policy": {
            "checkpoint_id": a.checkpoint_id,
            "config": a.native_config,
            "contract_digest": checkpoint_contract_digest(a.checkpoint.resolve(), a.native_config, a.checkpoint_id),
        },
    }, indent=2), encoding="utf-8")

    args = parse_args([
        "--backend", "openpi", "--openpi-root", str(a.openpi_root), "--checkpoint", str(a.checkpoint),
        "--checkpoint-id", a.checkpoint_id, "--config", a.serve_config, "--prompt", a.prompt,
        "--token-checkpoint", str(token_dir), "--run-root", str(a.out / "run"), "--min-free-gib", "20",
    ])
    started = time.perf_counter()
    service = ResidentNeroRLT(args)
    load_s = time.perf_counter() - started
    try:
        meta = service.full_metadata
        rng = np.random.default_rng(0)
        # a plausible NERO pose in wire units (deg + mm): safe-home-like
        state = np.asarray([0.0, -60.0, 0.0, 100.0, 0.0, 20.0, 0.0, 60.0], np.float32)
        timings, shapes = [], None
        for i in range(a.n):
            request = {
                "command": "infer", "phase": "grasp", "collection_mode": "held-shadow" if i % 2 else "warmup",
                "sequence_id": i, "state": state, "velocity": np.zeros(8, np.float32),
                "fixed": rng.integers(0, 255, (480, 640, 3), dtype=np.uint8),
                "wrist": rng.integers(0, 255, (480, 640, 3), dtype=np.uint8),
            }
            t0 = time.perf_counter()
            out = service.dispatch(request)
            if not out.get("ok", True) or "selected_actions" not in out:
                raise RuntimeError(out)
            timings.append(time.perf_counter() - t0)
            shapes = {k: list(np.asarray(out[k]).shape) for k in ("selected_actions", "reference_actions",
                                                                     "state_feature")}
        ref = np.asarray(out["reference_actions"])
        report = {
            "load_s": round(load_s, 1),
            "base_action_horizon": meta["base_action_horizon"], "rl_chunk_size": meta["rl_chunk_size"],
            "phases": meta["phases"], "wire_units": meta["wire_units"], "token_dim": meta["token_dim"],
            "shapes": shapes,
            "first_call_s": round(timings[0], 2),
            "hot_call_s_median": round(float(np.median(timings[1:])), 3),
            "server_timing_last": out["timing"],
            "reference_first_row_deg_mm": [round(float(x), 2) for x in ref[0]],
            "selected_equals_reference_in_warmup": bool(np.allclose(out["selected_actions"], ref)),
        }
        print(json.dumps(report, indent=2), flush=True)
    finally:
        service.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

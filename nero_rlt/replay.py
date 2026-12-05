"""Pure phase-local stride-2 replay construction (NERO fork of so101-pi05-rlt replay.py).

Differences from upstream: dimensions, normalization and static thresholds come from a RobotSpec (wire units
deg/mm, 8 dims) instead of SO-101 constants; chunk size defaults to C10 (paper) instead of C20.
Original upstream description:

This module has no robot, camera, or GPU dependencies.  The hardware client
records real 30 Hz actions and observations at phase-local indices 0,2,4,... .
After torque-off, the frozen policy/RL-token service encodes those observations
and this module builds overlapping C20 transitions without inventing missing
visual states.
"""

from __future__ import annotations

from typing import Any

import numpy as np


from .spec import NERO_SOCKET, RobotSpec

CHUNK_SIZE = 10
STRIDE = 2


def build_stride2_batch(
    *,
    actions_absolute: np.ndarray,
    sources: list[str],
    encoded: dict[int, dict[str, np.ndarray]],
    terminal_pose: np.ndarray,
    success: bool,
    chunk_size: int = CHUNK_SIZE,
    spec: RobotSpec = NERO_SOCKET,
    exclude: np.ndarray | list[bool] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Build homogeneous-source overlapping C20 transitions.

    ``encoded`` must contain every even action index and the terminal index.
    Each value contains ``state_feature`` (token_dim+12,) and ``reference`` (C,6),
    both generated from that index's real observation.  Windows crossing a
    human/autonomous source switch are excluded.  Human windows replace the
    frozen policy reference with the executed correction.
    """

    if chunk_size <= 0 or chunk_size % STRIDE:
        raise ValueError("chunk_size must be positive and divisible by observation stride")
    ACTION_DIM = spec.action_dim
    body = spec.body_mask
    actions = np.asarray(actions_absolute, dtype=np.float32)
    terminal = np.asarray(terminal_pose, dtype=np.float32)
    if actions.ndim != 2 or actions.shape[1] != ACTION_DIM or len(actions) == 0:
        raise ValueError(f"actions_absolute must be non-empty [T,{ACTION_DIM}], got {actions.shape}")
    if len(sources) != len(actions) or any(item not in {"autonomous", "human"} for item in sources):
        raise ValueError("sources must contain one autonomous/human label per action")
    if terminal.shape != (ACTION_DIM,) or not np.isfinite(terminal).all():
        raise ValueError("terminal_pose must be finite (6,)")
    if not np.isfinite(actions).all():
        raise ValueError("actions contain NaN or Inf")

    total = len(actions)
    excluded = np.zeros(total, dtype=bool) if exclude is None else np.asarray(exclude, dtype=bool)
    if excluded.shape != (total,):
        raise ValueError("exclude must have one flag per action")
    required = set(range(0, total, STRIDE)) | {total}
    missing = sorted(required - set(encoded))
    if missing:
        raise ValueError(f"Missing real encoded observations at indices {missing}")

    normalized_actions = spec.normalize_positions(actions)
    normalized_terminal = spec.normalize_positions(terminal)
    transitions: list[dict[str, Any]] = []
    dropped_mixed: list[int] = []
    dropped_static: list[int] = []
    dropped_excluded: list[int] = []

    for start in range(0, total, STRIDE):
        physical_end = min(start + chunk_size, total)
        window_sources = sources[start:physical_end]
        if not window_sources or len(set(window_sources)) != 1:
            dropped_mixed.append(start)
            continue
        if excluded[start:physical_end].any():  # NERO fork: reviewed-out spans (z-undo, bad labels)
            dropped_excluded.append(start)
            continue
        source = window_sources[0]
        physical_action = actions[start:physical_end]
        action = normalized_actions[start:physical_end]
        next_index = min(start + chunk_size, total)
        body_range = np.ptp(physical_action[:, body], axis=0)
        gripper_range = float(np.ptp(physical_action[:, spec.gripper_index]))
        if np.all(body_range <= spec.static_joint_range) and (gripper_range <= spec.static_gripper_range):
            dropped_static.append(start)
            continue
        pad = chunk_size - len(action)
        if pad:
            action = np.concatenate((action, np.repeat(normalized_terminal[None, :], pad, axis=0)), axis=0)
        if action.shape != (chunk_size, ACTION_DIM):
            raise RuntimeError(f"Internal action-window shape drift at {start}: {action.shape}")
        current = encoded[start]
        following = encoded[next_index]
        state = np.asarray(current["state_feature"], dtype=np.float32)
        next_state = np.asarray(following["state_feature"], dtype=np.float32)
        act_reference = np.asarray(current["reference"], dtype=np.float32)
        next_reference = np.asarray(following["reference"], dtype=np.float32)
        if state.ndim != 1 or next_state.ndim != 1 or state.shape != next_state.shape or state.size == 0:
            raise ValueError(
                f"Encoded state shape drift at {start}/{next_index}: {state.shape}/{next_state.shape}"
            )
        if act_reference.shape != (chunk_size, ACTION_DIM) or next_reference.shape != (
            chunk_size,
            ACTION_DIM,
        ):
            raise ValueError(f"Encoded reference shape drift at {start}/{next_index}")
        transitions.append(
            {
                "start_index": start,
                "source": source,
                "state": state,
                "action": action.astype(np.float32),
                "reference": action.astype(np.float32) if source == "human" else act_reference,
                "reward": 0.0,
                "next_state": next_state,
                "next_reference": next_reference,
                "done": 0.0,
                "intervention": float(source == "human"),
            }
        )

    if not transitions:
        raise RuntimeError("Stride-2 processing produced no valid transitions")
    # G/S/F may be pressed after an arbitrarily long stationary hold.  The
    # hold itself is discarded; phase credit is attached to the most recent
    # valid moving chunk, whose successor is replaced with the real terminal
    # observation.  This creates one terminal transition rather than ten
    # highly correlated padded terminal windows.
    terminal_transition = transitions[-1]
    terminal_transition["next_state"] = np.asarray(encoded[total]["state_feature"], dtype=np.float32)
    terminal_transition["next_reference"] = np.asarray(encoded[total]["reference"], dtype=np.float32)
    terminal_transition["done"] = 1.0
    terminal_transition["reward"] = float(success)
    keys = (
        "state",
        "action",
        "reference",
        "reward",
        "next_state",
        "next_reference",
        "done",
        "intervention",
    )
    batch = {key: np.asarray([item[key] for item in transitions], dtype=np.float32) for key in keys}
    audit = {
        "schema_version": 3,
        "name": f"phase_local_stride2_c{chunk_size}",
        "robot_spec": spec.name,
        "physical_steps": total,
        "candidate_windows": len(range(0, total, STRIDE)),
        "kept_windows": len(transitions),
        "terminal_windows": 1,
        "terminal_anchor_start": int(terminal_transition["start_index"]),
        "terminal_anchor_source": str(terminal_transition["source"]),
        "dropped_mixed_source_starts": dropped_mixed,
        "dropped_static_starts": dropped_static,
        "dropped_excluded_starts": dropped_excluded,
        "static_thresholds": {
            "body_range_wire_units": spec.static_joint_range,
            "gripper_range_wire_units": spec.static_gripper_range,
        },
        "terminal_strategy": "drop_static_and_promote_last_valid_moving_window",
        "kept_start_indices": [int(item["start_index"]) for item in transitions],
        "stride": STRIDE,
        "chunk_size": chunk_size,
    }
    return batch, audit

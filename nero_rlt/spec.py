"""Robot/task contract for NERO RLT (replaces the SO-101 constants of upstream so101-pi05-rlt).

Upstream hard-codes a 6-dim SO-101 action (`/100`, gripper `/50-1`), phases ("grasp","place"), 480x640 images and
an H50 base. Here one frozen, checkpointed `RobotSpec` carries all of that, and every module takes it from the
spec. Wire units are the ones the NERO `*_serve` openpi configs and realstack `agilex_b8` already use:
7 joints in degrees + gripper in millimetres ("deg_mm"), absolute targets.

RL space: each dimension is mapped affinely from [low, high] to [-1, 1] (joints by the realstack joint-limit table
`calib/joint_limits_spec.yaml`, gripper 0..100 mm) and clipped. Velocity is divided by `velocity_scale` and clipped.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from typing import Any

import numpy as np

# realstack/calib/joint_limits_spec.yaml (2026-11-11, = follower firmware table), deg
NERO_JOINT_LIMITS_DEG = (
    (-157.0, 157.0),
    (-100.5, 104.2),
    (-160.7, 160.0),
    (-60.0, 126.0),
    (-160.7, 160.0),
    (-43.5, 55.0),
    (-97.4, 98.1),
)
NERO_GRIPPER_RANGE_MM = (0.0, 100.0)  # g100 / socket configs: gripper / 100 (grip_open_mm=100)


@dataclass(frozen=True)
class RobotSpec:
    name: str = "nero-8dof-deg-mm"
    dim_names: tuple[str, ...] = ("j1", "j2", "j3", "j4", "j5", "j6", "j7", "gripper")
    low: tuple[float, ...] = tuple(lo for lo, _ in NERO_JOINT_LIMITS_DEG) + (NERO_GRIPPER_RANGE_MM[0],)
    high: tuple[float, ...] = tuple(hi for _, hi in NERO_JOINT_LIMITS_DEG) + (NERO_GRIPPER_RANGE_MM[1],)
    # deg/s for joints, mm/s for the gripper (NERO firmware max 180-225 deg/s; teleop peaks ~120 deg/s)
    velocity_scale: tuple[float, ...] = (120.0,) * 7 + (100.0,)
    gripper_index: int = 7
    phases: tuple[str, ...] = ("grasp", "insert")
    # operator keys -> phase success (one per phase, in order); failure / abort keys
    success_keys: tuple[str, ...] = ("1", "2")
    failure_key: str = "f"
    abort_key: str = "q"
    image_shape: tuple[int, int, int] = (480, 640, 3)
    camera_keys: tuple[str, ...] = ("fixed", "wrist")  # fixed = realstack "high", wrist = realstack "wrist"
    wire_units: str = "deg_mm"
    # replay "static window" thresholds in wire units (upstream: 0.05 / 0.10 calibrated SO-101 units)
    static_joint_range: float = 0.05  # deg
    static_gripper_range: float = 0.10  # mm
    # max |actor - VLA reference| per dim in wire units (deg / mm). 11-23 (czj -> a5 proposal): proximal joints
    # swing the tool tip most (j1 1.5 deg ~ 1 cm at 40 cm), insertion needs mm-level corrections.
    residual_limit_wire: tuple[float, ...] = (1.5, 1.5, 1.5, 1.5, 3.0, 3.0, 3.0, 5.0)
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = len(self.dim_names)
        if not (len(self.low) == len(self.high) == len(self.velocity_scale) == n) or n == 0:
            raise ValueError("RobotSpec low/high/velocity_scale must match dim_names")
        if any(not hi > lo for lo, hi in zip(self.low, self.high)):
            raise ValueError("RobotSpec needs high > low for every dimension")
        if any(not s > 0 for s in self.velocity_scale):
            raise ValueError("velocity_scale must be positive")
        if not 0 <= self.gripper_index < n:
            raise ValueError("gripper_index out of range")
        if len(self.phases) < 1 or len(set(self.phases)) != len(self.phases):
            raise ValueError("phases must be a non-empty unique tuple")
        if len(self.success_keys) != len(self.phases):
            raise ValueError("one success key per phase is required")
        keys = (*self.success_keys, self.failure_key, self.abort_key)
        if len(set(keys)) != len(keys):
            raise ValueError("operator keys must be distinct")
        if len(self.residual_limit_wire) != n or any(not x > 0 for x in self.residual_limit_wire):
            raise ValueError("residual_limit_wire needs one positive bound per dim")
        if len(self.camera_keys) != 2 or len(self.image_shape) != 3 or self.image_shape[2] != 3:
            raise ValueError("NERO RLT uses exactly two RGB cameras")

    # ---- dims ---------------------------------------------------------------------------------------------
    @property
    def action_dim(self) -> int:
        return len(self.dim_names)

    @property
    def proprio_dim(self) -> int:
        return 2 * self.action_dim  # positions + velocities

    @property
    def body_mask(self) -> np.ndarray:
        mask = np.ones(self.action_dim, dtype=bool)
        mask[self.gripper_index] = False
        return mask

    # ---- normalization ------------------------------------------------------------------------------------
    def _center_half(self) -> tuple[np.ndarray, np.ndarray]:
        low, high = np.asarray(self.low, np.float32), np.asarray(self.high, np.float32)
        return (low + high) / 2.0, (high - low) / 2.0

    def check_last_dim(self, value: np.ndarray) -> np.ndarray:
        value = np.asarray(value, dtype=np.float32)
        if value.shape[-1] != self.action_dim:
            raise ValueError(f"Expected a final dimension of {self.action_dim}, got {value.shape}")
        return value

    def normalize_positions(self, values: np.ndarray) -> np.ndarray:
        value = self.check_last_dim(values)
        center, half = self._center_half()
        return np.clip((value - center) / half, -1.0, 1.0).astype(np.float32)

    def denormalize_positions(self, values: np.ndarray) -> np.ndarray:
        value = self.check_last_dim(values)
        center, half = self._center_half()
        return (np.clip(value, -1.0, 1.0) * half + center).astype(np.float32)

    def normalize_velocity(self, values: np.ndarray) -> np.ndarray:
        value = self.check_last_dim(values)
        return np.clip(value / np.asarray(self.velocity_scale, np.float32), -1.0, 1.0).astype(np.float32)

    def residual_limits_normalized(self, wire: tuple[float, ...] | None = None) -> tuple[float, ...]:
        _, half = self._center_half()
        values = np.asarray(self.residual_limit_wire if wire is None else wire, np.float32) / half
        return tuple(float(min(1.0, v)) for v in values)

    def clip_wire(self, values: np.ndarray) -> np.ndarray:
        value = self.check_last_dim(values)
        return np.clip(value, np.asarray(self.low, np.float32), np.asarray(self.high, np.float32))

    # ---- identity -----------------------------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        for key, item in list(value.items()):
            if isinstance(item, tuple):
                value[key] = list(item)
        return value

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "RobotSpec":
        kwargs = {}
        for key in cls.__dataclass_fields__:
            if key not in value:
                continue
            item = value[key]
            if isinstance(item, list):
                item = tuple(tuple(x) if isinstance(x, list) else x for x in item)
            kwargs[key] = item
        return cls(**kwargs)

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()


def make_state_feature(spec: RobotSpec, token: np.ndarray, position: np.ndarray, velocity: np.ndarray,
                       token_dim: int | None = None) -> np.ndarray:
    """token ++ normalized position ++ normalized velocity (upstream: token[2048] + 6 + 6)."""
    token_value = np.asarray(token, dtype=np.float32).reshape(-1)
    if token_value.size == 0 or not np.isfinite(token_value).all():
        raise ValueError(f"RL token must be a non-empty finite vector, got {token_value.shape}")
    if token_dim is not None and token_value.shape != (token_dim,):
        raise ValueError(f"token must be ({token_dim},), got {token_value.shape}")
    position = np.asarray(position, dtype=np.float32)
    velocity = np.asarray(velocity, dtype=np.float32)
    if position.shape != (spec.action_dim,) or velocity.shape != (spec.action_dim,):
        raise ValueError(f"position and velocity must be ({spec.action_dim},)")
    feature = np.concatenate(
        (token_value, spec.normalize_positions(position), spec.normalize_velocity(velocity))
    ).astype(np.float32, copy=False)
    if feature.shape != (token_value.size + spec.proprio_dim,) or not np.isfinite(feature).all():
        raise ValueError(f"State feature contract drift: {feature.shape}")
    return feature


NERO_SOCKET = RobotSpec()
NERO_BLOCK = RobotSpec(name="nero-8dof-deg-mm-block", phases=("grasp", "place"))
SPECS = {"socket": NERO_SOCKET, "block": NERO_BLOCK}


def spec_for(task: str) -> RobotSpec:
    try:
        return SPECS[task]
    except KeyError as exc:
        raise ValueError(f"unknown RLT task {task!r}; choose one of {sorted(SPECS)}") from exc

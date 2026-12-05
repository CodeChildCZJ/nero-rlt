from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class OnlineRLTConfig:
    """Public, checkpointed contract for the lightweight online RLT learner."""

    token_dim: int = 2048
    proprio_dim: int = 16  # NERO: eight positions plus eight finite-difference velocities
    action_dim: int = 8
    chunk_size: int = 10  # paper C=10; must be <= base action horizon (socket_v1: H30)
    hidden_dim: int = 256
    actor_layers: int = 2
    critic_layers: int = 2
    gamma: float = 0.99
    tau: float = 0.005
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    beta: float = 1.0
    fixed_std: float = 0.03
    reference_dropout: float = 0.5
    # scalar (145: 0.05 in normalized units for every dim) or one normalized bound per action dim (NERO default
    # derives it from per-joint degree limits, see spec.residual_limit_wire)
    residual_limit: float | tuple[float, ...] = 0.05
    batch_size: int = 256
    policy_delay: int = 2  # two critic updates for each actor update
    replay_capacity: int = 100_000
    # "residual" (145 so101-pi05-rlt default): mean = clip(ref + limit*tanh(MLP)), zero-init -> version 0 == VLA.
    # "direct" (paper Eq. 4): mean = tanh(MLP(x, ref)) - the actor outputs the whole chunk, the reference is an
    # input ("pass-through") and the beta*||a - ref||^2 term keeps it close. Not equal to the VLA at version 0, so
    # it must only be activated after bootstrap.
    actor_mode: str = "residual"

    def __post_init__(self) -> None:
        if self.actor_mode not in {"residual", "direct"}:
            raise ValueError("actor_mode must be 'residual' or 'direct'")
        if self.proprio_dim != 2 * self.action_dim:
            raise ValueError("proprio_dim must be 2 * action_dim (positions + velocities)")
        limits = self.residual_limits
        if len(limits) != self.action_dim or any(not 0 < x <= 1 for x in limits):
            raise ValueError("residual limits must be in (0,1], one per action dim")

    @property
    def residual_limits(self) -> tuple[float, ...]:
        if isinstance(self.residual_limit, (int, float)):
            return (float(self.residual_limit),) * self.action_dim
        return tuple(float(x) for x in self.residual_limit)

    @property
    def state_dim(self) -> int:
        return self.token_dim + self.proprio_dim

    @property
    def flat_action_dim(self) -> int:
        return self.chunk_size * self.action_dim

    @property
    def chunk_discount(self) -> float:
        return self.gamma**self.chunk_size

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["state_dim"] = self.state_dim
        result["flat_action_dim"] = self.flat_action_dim
        result["chunk_discount"] = self.chunk_discount
        return result

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "OnlineRLTConfig":
        fields = cls.__dataclass_fields__
        kwargs = {key: value[key] for key in fields if key in value}
        if isinstance(kwargs.get("residual_limit"), list):
            kwargs["residual_limit"] = tuple(kwargs["residual_limit"])
        return cls(**kwargs)


def _mlp(input_dim: int, hidden_dim: int, hidden_layers: int, output_dim: int) -> nn.Sequential:
    if hidden_layers < 1:
        raise ValueError("At least one hidden layer is required")
    modules: list[nn.Module] = []
    width = input_dim
    for _ in range(hidden_layers):
        modules.extend((nn.Linear(width, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU()))
        width = hidden_dim
    modules.append(nn.Linear(width, output_dim))
    return nn.Sequential(*modules)


class ResidualChunkActor(nn.Module):
    """RLT-aligned reference-conditioned actor (residual = zero-residual start; direct = paper Eq. 4).

    The actor is parameterized as reference + bounded residual and its final
    layer is zero-initialized, so version zero exactly preserves the frozen
    reference policy.
    """

    def __init__(self, config: OnlineRLTConfig):
        super().__init__()
        self.config = config
        self.token_norm = nn.LayerNorm(config.token_dim)
        self.net = _mlp(
            config.state_dim + config.flat_action_dim,
            config.hidden_dim,
            config.actor_layers,
            config.flat_action_dim,
        )
        output = self.net[-1]
        if not isinstance(output, nn.Linear):
            raise RuntimeError("Actor output layer contract drift")
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)
        limit = torch.tensor(config.residual_limits, dtype=torch.float32).repeat(config.chunk_size)
        self.register_buffer("residual_scale", limit, persistent=False)  # (C*D,), chunk-major like the flat ref

    def _state(self, state: torch.Tensor) -> torch.Tensor:
        token = self.token_norm(state[..., : self.config.token_dim])
        proprio = state[..., self.config.token_dim :]
        return torch.cat((token, proprio), dim=-1)

    def mean(
        self,
        state: torch.Tensor,
        reference: torch.Tensor,
        *,
        apply_reference_dropout: bool = False,
    ) -> torch.Tensor:
        flat_reference = reference.reshape(reference.shape[0], -1)
        network_reference = flat_reference
        if apply_reference_dropout and self.training and self.config.reference_dropout > 0:
            keep = (
                torch.rand((reference.shape[0], 1), device=reference.device) >= self.config.reference_dropout
            )
            network_reference = network_reference * keep
        raw = self.net(torch.cat((self._state(state), network_reference), dim=-1))
        if self.config.actor_mode == "direct":
            return torch.tanh(raw).reshape_as(reference)
        residual = torch.tanh(raw) * self.residual_scale
        return torch.clamp(flat_reference + residual, -1.0, 1.0).reshape_as(reference)

    def sample(
        self,
        state: torch.Tensor,
        reference: torch.Tensor,
        *,
        explore: bool,
        apply_reference_dropout: bool = False,
        exploration_std_scale: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not 0.0 <= exploration_std_scale <= 1.0:
            raise ValueError("exploration_std_scale must be in [0, 1]")
        mean = self.mean(state, reference, apply_reference_dropout=apply_reference_dropout)
        if explore and self.config.fixed_std > 0:
            action = mean + torch.randn_like(mean) * self.config.fixed_std * exploration_std_scale
        else:
            action = mean
        return torch.clamp(action, -1.0, 1.0), mean


class ChunkCritic(nn.Module):
    def __init__(self, config: OnlineRLTConfig):
        super().__init__()
        self.config = config
        self.token_norm = nn.LayerNorm(config.token_dim)
        self.net = _mlp(
            config.state_dim + config.flat_action_dim,
            config.hidden_dim,
            config.critic_layers,
            1,
        )

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        token = self.token_norm(state[..., : self.config.token_dim])
        proprio = state[..., self.config.token_dim :]
        flat_action = action.reshape(action.shape[0], -1)
        return self.net(torch.cat((token, proprio, flat_action), dim=-1)).squeeze(-1)


class UniformReplayBuffer:
    """Simple uniform replay; no behavior-policy importance weights are used."""

    REQUIRED = (
        "state",
        "action",
        "reference",
        "reward",
        "next_state",
        "next_reference",
        "done",
        "intervention",
    )

    def __init__(self, config: OnlineRLTConfig):
        self.config = config
        capacity = config.replay_capacity
        self.state = np.empty((capacity, config.state_dim), dtype=np.float32)
        self.action = np.empty((capacity, config.chunk_size, config.action_dim), dtype=np.float32)
        self.reference = np.empty_like(self.action)
        self.reward = np.empty((capacity,), dtype=np.float32)
        self.next_state = np.empty_like(self.state)
        self.next_reference = np.empty_like(self.action)
        self.done = np.empty((capacity,), dtype=np.float32)
        self.intervention = np.empty((capacity,), dtype=np.float32)
        self.size = 0
        self.position = 0

    def __len__(self) -> int:
        return self.size

    def add_batch(self, batch: dict[str, np.ndarray]) -> int:
        missing = set(self.REQUIRED) - set(batch)
        if missing:
            raise ValueError(f"Replay batch is missing {sorted(missing)}")
        values = {key: np.asarray(batch[key]) for key in self.REQUIRED}
        count = int(values["state"].shape[0])
        expected = {
            "state": (count, self.config.state_dim),
            "action": (count, self.config.chunk_size, self.config.action_dim),
            "reference": (count, self.config.chunk_size, self.config.action_dim),
            "reward": (count,),
            "next_state": (count, self.config.state_dim),
            "next_reference": (count, self.config.chunk_size, self.config.action_dim),
            "done": (count,),
            "intervention": (count,),
        }
        for key, shape in expected.items():
            if values[key].shape != shape:
                raise ValueError(f"Replay {key} must be {shape}, got {values[key].shape}")
            if not np.isfinite(values[key]).all():
                raise ValueError(f"Replay {key} contains NaN or Inf")
        if count == 0:
            return 0
        if count > self.config.replay_capacity:
            values = {key: value[-self.config.replay_capacity :] for key, value in values.items()}
            count = self.config.replay_capacity
        indices = (np.arange(count) + self.position) % self.config.replay_capacity
        for key in self.REQUIRED:
            getattr(self, key)[indices] = values[key].astype(np.float32, copy=False)
        self.position = int((self.position + count) % self.config.replay_capacity)
        self.size = min(self.config.replay_capacity, self.size + count)
        return count

    def sample(self, batch_size: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
        if self.size < batch_size:
            raise RuntimeError(f"Replay has {self.size} transitions, need {batch_size}")
        indices = rng.integers(0, self.size, size=batch_size)
        return {key: getattr(self, key)[indices] for key in self.REQUIRED}

    def export(self) -> dict[str, np.ndarray]:
        return {key: getattr(self, key)[: self.size].copy() for key in self.REQUIRED}


class OnlineRLTAgent:
    def __init__(self, config: OnlineRLTConfig, device: str = "cuda", seed: int = 1000):
        self.config = config
        self.device = torch.device(device)
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.actor = ResidualChunkActor(config).to(self.device)
        self.actor_target = copy.deepcopy(self.actor).eval()
        self.q1 = ChunkCritic(config).to(self.device)
        self.q2 = ChunkCritic(config).to(self.device)
        self.q1_target = copy.deepcopy(self.q1).eval()
        self.q2_target = copy.deepcopy(self.q2).eval()
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=config.actor_lr)
        self.critic_optimizer = torch.optim.Adam(
            list(self.q1.parameters()) + list(self.q2.parameters()), lr=config.critic_lr
        )
        self.replay = UniformReplayBuffer(config)
        self.update_step = 0

    @torch.inference_mode()
    def act(
        self,
        state: np.ndarray,
        reference: np.ndarray,
        *,
        explore: bool,
        exploration_std_scale: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        self.actor.eval()
        state_tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device).reshape(1, -1)
        reference_tensor = torch.as_tensor(reference, dtype=torch.float32, device=self.device).reshape(
            1, self.config.chunk_size, self.config.action_dim
        )
        action, mean = self.actor.sample(
            state_tensor,
            reference_tensor,
            explore=explore,
            exploration_std_scale=exploration_std_scale,
        )
        return (
            action.squeeze(0).cpu().numpy().astype(np.float32),
            mean.squeeze(0).cpu().numpy().astype(np.float32),
        )

    @staticmethod
    def _soft_update(source: nn.Module, target: nn.Module, tau: float) -> None:
        with torch.no_grad():
            for source_parameter, target_parameter in zip(
                source.parameters(), target.parameters(), strict=True
            ):
                target_parameter.lerp_(source_parameter, tau)

    def train_step(self) -> dict[str, float] | None:
        if len(self.replay) < self.config.batch_size:
            return None
        batch = self.replay.sample(self.config.batch_size, self.rng)
        tensors = {
            key: torch.as_tensor(value, dtype=torch.float32, device=self.device)
            for key, value in batch.items()
        }
        self.actor.train()
        self.q1.train()
        self.q2.train()
        with torch.no_grad():
            next_action, _ = self.actor_target.sample(
                tensors["next_state"], tensors["next_reference"], explore=True
            )
            target_q = torch.minimum(
                self.q1_target(tensors["next_state"], next_action),
                self.q2_target(tensors["next_state"], next_action),
            )
            target = tensors["reward"] + (1.0 - tensors["done"]) * self.config.chunk_discount * target_q

        q1 = self.q1(tensors["state"], tensors["action"])
        q2 = self.q2(tensors["state"], tensors["action"])
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(list(self.q1.parameters()) + list(self.q2.parameters()), 10.0)
        self.critic_optimizer.step()

        self.update_step += 1
        actor_loss_value = float("nan")
        actor_q_value = float("nan")
        bc_value = float("nan")
        if self.update_step % self.config.policy_delay == 0:
            action_mean = self.actor.mean(
                tensors["state"],
                tensors["reference"],
                apply_reference_dropout=True,
            )
            actor_q = self.q1(tensors["state"], action_mean)
            bc = F.mse_loss(action_mean, tensors["reference"])
            actor_loss = -actor_q.mean() + self.config.beta * bc
            self.actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
            self.actor_optimizer.step()
            self._soft_update(self.actor, self.actor_target, self.config.tau)
            actor_loss_value = float(actor_loss.detach())
            actor_q_value = float(actor_q.mean().detach())
            bc_value = float(bc.detach())

        self._soft_update(self.q1, self.q1_target, self.config.tau)
        self._soft_update(self.q2, self.q2_target, self.config.tau)
        return {
            "update_step": float(self.update_step),
            "critic_loss": float(critic_loss.detach()),
            "q1_mean": float(q1.mean().detach()),
            "q2_mean": float(q2.mean().detach()),
            "target_q_mean": float(target.mean().detach()),
            "actor_loss": actor_loss_value,
            "actor_q_mean": actor_q_value,
            "bc_loss": bc_value,
        }

    def checkpoint(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "config": self.config.to_dict(),
            "actor": self.actor.state_dict(),
            "actor_target": self.actor_target.state_dict(),
            "q1": self.q1.state_dict(),
            "q2": self.q2.state_dict(),
            "q1_target": self.q1_target.state_dict(),
            "q2_target": self.q2_target.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "update_step": self.update_step,
        }

    def load_checkpoint(self, value: dict[str, Any]) -> None:
        if value.get("schema_version") != 1:
            raise RuntimeError("Unsupported online RLT checkpoint schema")
        loaded_config = OnlineRLTConfig.from_dict(value["config"])
        if loaded_config != self.config:
            raise RuntimeError("Online RLT checkpoint configuration drift")
        for key, module in (
            ("actor", self.actor),
            ("actor_target", self.actor_target),
            ("q1", self.q1),
            ("q2", self.q2),
            ("q1_target", self.q1_target),
            ("q2_target", self.q2_target),
        ):
            module.load_state_dict(value[key], strict=True)
        self.actor_optimizer.load_state_dict(value["actor_optimizer"])
        self.critic_optimizer.load_state_dict(value["critic_optimizer"])
        self.update_step = int(value["update_step"])

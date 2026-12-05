"""Frozen OpenPI pi0.5 reference policy + RL-token extractor, NERO flavour.

Fork of so101-pi05-rlt openpi_runtime.py (Apache-2.0). The image-prefix hook `_extract_image_prefix` is kept
verbatim (it only touches observation.images / image_masks / tokenized_prompt and PaliGemma). Replaced:

* observation keys: NERO `nero_policy.NeroInputs` reads `observation/image` (cam_high), `observation/wrist_image`
  (cam_wrist) and an 8-dim `observation/state` - upstream used `observation/fixed_image` and a 6-dim state.
* the H50 gate is dropped: NERO bases are H10/H30; the RL chunk only needs C <= H (checked by the server).
* the reference is the first `action_dim` (8) columns of the base output, in the serve config's wire units
  (deg + mm for `*_serve` configs).
* the token manifest records the config used to BUILD THE CACHE (native rad/[0,1] training config), while the
  server runs the `*_serve` config of the same checkpoint. The identity digest is therefore recomputed with the
  manifest's config name (as nero-rltoken/serve_token.py did); this is sound because the token is a function of
  images + prompt only, and the guard still fires if the checkpoint files or checkpoint_id differ.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import time
import types
from typing import Any

import numpy as np
import torch

from .spec import NERO_SOCKET, RobotSpec
from .token_model import Pi05RLTokenConfig, Pi05RLTokenModel

TOKEN_SCHEMAS = {"so101-pi05-rlt-token-v1", "nero-rlt-token-v1"}


def _git_revision(path: Path) -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=path, check=True, capture_output=True, text=True, timeout=5
        ).stdout.strip()
    except Exception:
        return "unavailable"


INFERENCE_EXCLUDE = ("train_state/",)  # optimizer state: not loaded for inference, often not copied to serve hosts


def checkpoint_contract_digest(checkpoint: Path, config_name: str, checkpoint_id: str,
                               inference_only: bool = False) -> str:
    """Cheap identity digest; it intentionally avoids rereading multi-GB parameters.

    inference_only=True hashes only what inference loads (params/, assets/, ...; not train_state/), so a serving
    copy without optimizer state keeps the same identity."""

    rows = [config_name, checkpoint_id]
    for path in sorted(checkpoint.rglob("*")):
        rel = path.relative_to(checkpoint).as_posix()
        if inference_only and rel.startswith(INFERENCE_EXCLUDE):
            continue
        if path.is_file():
            stat = path.stat()
            rows.append(f"{path.relative_to(checkpoint).as_posix()}\0{stat.st_size}")
    return hashlib.sha256("\n".join(rows).encode()).hexdigest()


def _extract_image_prefix(self: Any, observation: Any) -> tuple[Any, Any]:
    """Return final-layer image tokens only; prompt tokens are deliberately dropped (upstream, verbatim)."""

    import einops
    import jax.numpy as jnp

    from openpi.models import model as model_module
    from openpi.models.pi0 import make_attn_mask

    observation = model_module.preprocess_observation(None, observation, train=False)
    tokens = []
    masks = []
    ar_mask: list[bool] = []
    image_token_count = 0
    for name in observation.images:
        image_tokens, _ = self.PaliGemma.img(observation.images[name], train=False)
        tokens.append(image_tokens)
        masks.append(einops.repeat(observation.image_masks[name], "b -> b s", s=image_tokens.shape[1]))
        ar_mask += [False] * image_tokens.shape[1]
        image_token_count += image_tokens.shape[1]
    if observation.tokenized_prompt is not None:
        prompt = self.PaliGemma.llm(observation.tokenized_prompt, method="embed")
        tokens.append(prompt)
        masks.append(observation.tokenized_prompt_mask)
        ar_mask += [False] * prompt.shape[1]
    prefix = jnp.concatenate(tokens, axis=1)
    valid = jnp.concatenate(masks, axis=1)
    attention = make_attn_mask(valid, jnp.asarray(ar_mask))
    positions = jnp.cumsum(valid, axis=1) - 1
    (hidden, _), _ = self.PaliGemma.llm([prefix, None], mask=attention, positions=positions)
    return hidden[:, :image_token_count], valid[:, :image_token_count]


def nero_observation(state: np.ndarray, fixed: np.ndarray, wrist: np.ndarray, prompt: str) -> dict[str, Any]:
    return {
        "observation/state": np.asarray(state, dtype=np.float32),
        "observation/image": np.asarray(fixed, dtype=np.uint8),
        "observation/wrist_image": np.asarray(wrist, dtype=np.uint8),
        "prompt": prompt,
    }


class _OpenPiPolicy:
    """Shared loader: trained policy + jitted prefix hook."""

    def __init__(self, *, openpi_root: Path, checkpoint: Path, config_name: str, checkpoint_id: str, prompt: str,
                 flow_steps: int):
        import jax
        import jax.numpy as jnp

        from openpi.models import model as model_module
        from openpi.policies import policy_config
        from openpi.shared import nnx_utils
        from openpi.training import config as training_config

        self.jax, self.jnp, self.model_module = jax, jnp, model_module
        self.prompt = prompt
        self.checkpoint = Path(checkpoint).resolve(strict=True)
        self.checkpoint_id = checkpoint_id
        self.config_name = config_name
        self.openpi_revision = _git_revision(Path(openpi_root))
        self.contract_digest = checkpoint_contract_digest(self.checkpoint, config_name, checkpoint_id)
        config = training_config.get_config(config_name)
        self.action_horizon = int(config.model.action_horizon)
        self.policy = policy_config.create_trained_policy(
            config, self.checkpoint, sample_kwargs={"num_steps": flow_steps}, default_prompt=prompt
        )
        if getattr(self.policy, "_is_pytorch_model", False):
            raise RuntimeError("The RL-token feature hook requires the JAX OpenPI model")
        self._extract = nnx_utils.module_jit(types.MethodType(_extract_image_prefix, self.policy._model))

    def _transformed(self, observation: dict[str, Any]) -> Any:
        inputs = self.jax.tree.map(lambda x: x, observation)
        inputs = self.policy._input_transform(inputs)
        inputs = self.jax.tree.map(lambda x: self.jnp.asarray(x)[None, ...], inputs)
        return self.model_module.Observation.from_dict(inputs)

    def embeddings(self, observation: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        embeddings, valid = self._extract(self._transformed(observation))
        value = np.array(embeddings[0], dtype=np.float32, copy=True)
        mask = np.array(valid[0], dtype=bool, copy=True)
        if value.ndim != 2 or value.shape[0] != mask.shape[0] or not np.isfinite(value).all() or not mask.any():
            raise RuntimeError("OpenPI feature extraction contract failed")
        return value, mask


class NeroEmbeddingSource(_OpenPiPolicy):
    """Frozen feature source used while building the RL-token cache (native training config)."""

    def extract(self, *, state: np.ndarray, fixed: np.ndarray, wrist: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.embeddings(nero_observation(state, fixed, wrist, self.prompt))


class OpenPiNeroRLTBackend(_OpenPiPolicy):
    """Frozen NERO pi0.5 (serve config, wire units) + frozen encoder-decoder RL token."""

    def __init__(self, *, openpi_root: Path, checkpoint: Path, config_name: str, checkpoint_id: str,
                 token_checkpoint: Path, prompt: str, token_device: str, flow_steps: int,
                 spec: RobotSpec = NERO_SOCKET):
        super().__init__(openpi_root=openpi_root, checkpoint=checkpoint, config_name=config_name,
                         checkpoint_id=checkpoint_id, prompt=prompt, flow_steps=flow_steps)
        self.spec = spec
        self.action_dim = spec.action_dim
        token_checkpoint = Path(token_checkpoint).resolve(strict=True)
        manifest = json.loads((token_checkpoint / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("schema") not in TOKEN_SCHEMAS:
            raise RuntimeError(f"Unsupported RL-token checkpoint schema {manifest.get('schema')!r}")
        expected = manifest.get("base_policy", {})
        token_config_name = expected.get("config", config_name)
        actual = {
            "checkpoint_id": checkpoint_id,
            "config": token_config_name,
            "contract_digest": checkpoint_contract_digest(self.checkpoint, token_config_name, checkpoint_id),
        }
        if expected != actual:
            # Serving copies often drop train_state/. Accept when the inference-file digest recorded for this token
            # (tools/attest_inference_digest.py, run on the training host) matches this checkpoint.
            recorded = expected.get("inference_digest")
            local = checkpoint_contract_digest(self.checkpoint, token_config_name, checkpoint_id, inference_only=True)
            same_id = {k: expected.get(k) for k in ("checkpoint_id", "config")} == {
                k: actual[k] for k in ("checkpoint_id", "config")}
            if not (same_id and recorded and recorded == local):
                raise RuntimeError(f"RL-token/base-policy contract drift: {expected} != {actual} "
                                   f"(inference digest recorded={recorded} local={local})")
            print(f"[rlt] checkpoint file set differs from the token's (e.g. no train_state/); inference digest "
                  f"{local[:12]} matches the attested one -> accepted", flush=True)
            actual = {**actual, "contract_digest": expected["contract_digest"], "inference_digest": local}
        self.token_base = actual
        token_config = Pi05RLTokenConfig.from_dict(manifest["token_config"])
        self.token_device = torch.device(token_device)
        self.token_model = Pi05RLTokenModel(token_config).to(self.token_device)
        state = torch.load(token_checkpoint / "model.pt", map_location=self.token_device, weights_only=True)
        self.token_model.load_state_dict(state, strict=True)
        self.token_model.eval().requires_grad_(False)
        self.token_dim = token_config.token_dim

    @torch.inference_mode()
    def infer_reference_and_token(self, *, state: np.ndarray, fixed: np.ndarray, wrist: np.ndarray
                                  ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        observation = nero_observation(state, fixed, wrist, self.prompt)
        total_started = time.perf_counter()
        started = time.perf_counter()
        result = self.policy.infer(observation)
        reference_s = time.perf_counter() - started
        actions = np.asarray(result["actions"], dtype=np.float32)
        if actions.ndim != 2 or actions.shape[0] != self.action_horizon or actions.shape[1] < self.action_dim:
            raise RuntimeError(f"pi0.5 reference must be (H={self.action_horizon}, >={self.action_dim}), "
                               f"got {actions.shape}")
        actions = actions[:, : self.action_dim]
        if not np.isfinite(actions).all():
            raise RuntimeError("pi0.5 reference contains NaN/Inf")
        started = time.perf_counter()
        embeddings, valid = self.embeddings(observation)
        embedding_s = time.perf_counter() - started
        token = self.token_model.encode(
            torch.from_numpy(embeddings)[None].to(self.token_device),
            torch.from_numpy(valid)[None].to(self.token_device),
        )[0]
        token_np = token.float().cpu().numpy().astype(np.float32)
        if token_np.shape != (self.token_dim,) or not np.isfinite(token_np).all():
            raise RuntimeError("RL-token output contract failed")
        return actions, token_np, {
            "reference_s": reference_s,
            "embedding_s": embedding_s,
            "total_s": time.perf_counter() - total_started,
        }


class MockNeroRLTBackend:
    """Deterministic no-model backend used only for protocol/replay tests (never on the robot)."""

    token_dim = 32
    checkpoint_id = "mock-do-not-use-on-robot"
    contract_digest = "mock"
    config_name = "mock"
    openpi_revision = "mock"

    def __init__(self, spec: RobotSpec = NERO_SOCKET, action_horizon: int = 30):
        self.spec = spec
        self.action_dim = spec.action_dim
        self.action_horizon = action_horizon

    def infer_reference_and_token(self, *, state: np.ndarray, fixed: np.ndarray, wrist: np.ndarray
                                  ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        state = np.asarray(state, dtype=np.float32)
        # a slow j1 ramp (0.3 deg/step) so replay windows are not "static" and get dropped
        steps = np.arange(1, self.action_horizon + 1, dtype=np.float32)[:, None]
        ramp = np.zeros((1, self.action_dim), dtype=np.float32)
        ramp[0, 0] = 0.3
        reference = self.spec.clip_wire(state[None] + steps * ramp)
        image_stats = np.asarray([fixed.mean(), fixed.std(), wrist.mean(), wrist.std()], dtype=np.float32) / 255.0
        token = np.resize(np.concatenate((self.spec.normalize_positions(state), image_stats)),
                          self.token_dim).astype(np.float32)
        return reference, token, {"reference_s": 0.0, "embedding_s": 0.0, "total_s": 0.0}

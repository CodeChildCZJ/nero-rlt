"""Encoder-decoder RL-token bottleneck from the RLT paper.

The online actor only uses :meth:`encode`.  The autoregressive decoder exists
solely to train the bottleneck to reconstruct frozen final-layer VLA input
embeddings.  No action or action-expert feature is accepted here, preventing
future-action leakage into the RL state.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class Pi05RLTokenConfig:
    input_dim: int = 2048
    token_dim: int = 2048
    max_tokens: int = 640
    encoder_layers: int = 1
    decoder_layers: int = 1
    heads: int = 8
    feedforward_dim: int = 4096
    dropout: float = 0.0

    def __post_init__(self) -> None:
        if self.input_dim != self.token_dim:
            raise ValueError("Strict RLT currently requires input_dim == token_dim")
        if self.token_dim % self.heads:
            raise ValueError("token_dim must be divisible by heads")
        if (
            min(
                self.input_dim,
                self.max_tokens,
                self.encoder_layers,
                self.decoder_layers,
                self.heads,
                self.feedforward_dim,
            )
            <= 0
        ):
            raise ValueError("RL-token dimensions and layer counts must be positive")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Pi05RLTokenConfig":
        return cls(**{key: value[key] for key in cls.__dataclass_fields__ if key in value})


class Pi05RLTokenModel(nn.Module):
    """One learned token plus a lightweight transformer autoencoder."""

    def __init__(self, config: Pi05RLTokenConfig):
        super().__init__()
        self.config = config
        layer = nn.TransformerEncoderLayer(
            d_model=config.token_dim,
            nhead=config.heads,
            dim_feedforward=config.feedforward_dim,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=config.encoder_layers)
        decoder_layer = nn.TransformerEncoderLayer(
            d_model=config.token_dim,
            nhead=config.heads,
            dim_feedforward=config.feedforward_dim,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerEncoder(decoder_layer, num_layers=config.decoder_layers)
        self.rl_embedding = nn.Parameter(torch.zeros(1, 1, config.token_dim))
        self.encoder_position = nn.Parameter(torch.zeros(1, config.max_tokens + 1, config.token_dim))
        self.decoder_position = nn.Parameter(torch.zeros(1, config.max_tokens, config.token_dim))
        self.input_norm = nn.LayerNorm(config.input_dim)
        self.output_projection = nn.Linear(config.token_dim, config.input_dim)
        nn.init.normal_(self.rl_embedding, std=0.02)
        nn.init.normal_(self.encoder_position, std=0.01)
        nn.init.normal_(self.decoder_position, std=0.01)

    def _validate(self, embeddings: torch.Tensor, valid: torch.Tensor) -> None:
        if embeddings.ndim != 3 or embeddings.shape[-1] != self.config.input_dim:
            raise ValueError(
                f"embeddings must be [B,M,{self.config.input_dim}], got {tuple(embeddings.shape)}"
            )
        if valid.shape != embeddings.shape[:2] or valid.dtype != torch.bool:
            raise ValueError("valid must be bool [B,M]")
        if embeddings.shape[1] > self.config.max_tokens:
            raise ValueError("embedding sequence exceeds max_tokens")
        if not torch.isfinite(embeddings).all():
            raise ValueError("embeddings contain NaN or Inf")
        if not torch.all(valid.any(dim=1)):
            raise ValueError("every sample needs at least one valid VLA token")

    def encode(self, embeddings: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        self._validate(embeddings, valid)
        batch, length, _ = embeddings.shape
        inputs = self.input_norm(embeddings)
        token = self.rl_embedding.expand(batch, -1, -1)
        sequence = torch.cat((inputs, token), dim=1)
        sequence = sequence + self.encoder_position[:, : length + 1]
        padding = torch.cat(
            (torch.logical_not(valid), torch.zeros((batch, 1), dtype=torch.bool, device=valid.device)),
            dim=1,
        )
        return self.encoder(sequence, src_key_padding_mask=padding)[:, -1]

    def reconstruct(self, embeddings: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        token = self.encode(embeddings, valid)
        return self.decode_from_token(token, embeddings), token

    def decode_from_token(self, token: torch.Tensor, embeddings: torch.Tensor) -> torch.Tensor:
        """Decode from an explicit token for bottleneck-dependence audits."""
        if embeddings.ndim != 3 or embeddings.shape[-1] != self.config.input_dim:
            raise ValueError(
                f"embeddings must be [B,M,{self.config.input_dim}], got {tuple(embeddings.shape)}"
            )
        if token.shape != (embeddings.shape[0], self.config.token_dim):
            raise ValueError(f"token must be [B,{self.config.token_dim}], got {tuple(token.shape)}")
        batch, length, _ = embeddings.shape
        teacher = self.input_norm(embeddings.detach())
        decoder_inputs = torch.cat((token[:, None], teacher[:, :-1]), dim=1)
        decoder_inputs = decoder_inputs + self.decoder_position[:, :length]
        causal = torch.triu(
            torch.ones((length, length), dtype=torch.bool, device=embeddings.device), diagonal=1
        )
        decoded = self.decoder(decoder_inputs, mask=causal)
        return self.output_projection(decoded)

    def reconstruction_loss(
        self, embeddings: torch.Tensor, valid: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, float]]:
        prediction, token = self.reconstruct(embeddings, valid)
        target = embeddings.detach()
        per_token = F.mse_loss(prediction.float(), target.float(), reduction="none").mean(-1)
        weights = valid.float()
        loss = (per_token * weights).sum() / weights.sum().clamp_min(1.0)
        metrics = {
            "loss": float(loss.detach()),
            "cosine_distance": float(
                1.0 - F.cosine_similarity(prediction.detach().float(), target.float(), dim=-1)[valid].mean()
            ),
            "token_rms": float(torch.sqrt(torch.mean(token.detach().float().square()))),
            "target_rms": float(torch.sqrt(torch.mean(target.float().square()))),
            "valid_tokens": float(weights.sum()),
        }
        return loss, metrics

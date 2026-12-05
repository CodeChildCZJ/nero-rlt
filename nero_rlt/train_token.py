#!/usr/bin/env python3
"""Train and export the strict pi0.5 encoder-decoder RL token."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import shutil

import numpy as np
import torch

from .token_model import Pi05RLTokenConfig, Pi05RLTokenModel


class Cache:
    def __init__(self, root: Path):
        self.root = root.resolve(strict=True)
        self.manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        if self.manifest.get("schema") != "so101-pi05-rlt-embedding-cache-v1":
            raise RuntimeError("Unsupported embedding cache")
        self.shards = [self.root / item["file"] for item in self.manifest["shards"]]
        self.rows: list[tuple[int, int]] = []
        self._loaded: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for shard_index, item in enumerate(self.manifest["shards"]):
            self.rows.extend((shard_index, row) for row in range(int(item["samples"])))
        # NERO: random row order hits a different compressed shard almost every sample, so a 2-shard window makes
        # training CPU-bound on npz decompression. Keep every shard decoded when the cache fits the RAM budget.
        shape = self.manifest.get("sequence_shape", [1, 1])
        total = len(self.rows) * int(shape[0]) * int(shape[1]) * 2
        budget = float(os.environ.get("RLT_CACHE_RAM_GIB", "48")) * 2**30
        self.max_loaded = len(self.shards) if total <= budget else 2

    def __len__(self) -> int:
        return len(self.rows)

    def get(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        shard_index, row = self.rows[index]
        if shard_index not in self._loaded:
            with np.load(self.shards[shard_index], allow_pickle=False) as data:
                self._loaded[shard_index] = (data["embedding"].copy(), data["valid"].copy())
            if len(self._loaded) > self.max_loaded:
                self._loaded.pop(next(iter(self._loaded)))
        embedding, valid = self._loaded[shard_index]
        return embedding[row], valid[row]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument(
        "--validation-cache",
        type=Path,
        help="Episode-disjoint held-out cache. If omitted, retain the legacy deterministic row split.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--encoder-layers", type=int, default=1)
    parser.add_argument("--decoder-layers", type=int, default=1)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--feedforward-dim", type=int, default=4096)
    parser.add_argument("--min-free-gib", type=float, default=90.0)
    parser.add_argument("--all-rows", action="store_true",
                        help="final token: train on every cached row (no holdout); the gate is evaluated on an "
                             "in-sample 10%% subset and the LAST eligible eval step is exported")
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.eval_every) <= 0 or args.lr <= 0:
        parser.error("invalid training arguments")
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output.parent).free < (args.min_free_gib + 1.0) * 2**30:
        raise RuntimeError("Refusing token training: free space is below the configured floor plus 1 GiB")
    building = output.with_name(f".{output.name}.building-{os.getpid()}")
    building.mkdir(parents=True)
    cache = Cache(args.cache)
    if len(cache) < 10:
        raise RuntimeError("RL-token cache is too small")
    validation_cache = Cache(args.validation_cache) if args.validation_cache else None
    if validation_cache is not None:
        for key in ("base_policy", "sequence_shape", "prompt"):
            if cache.manifest.get(key) != validation_cache.manifest.get(key):
                raise RuntimeError(f"Training/validation cache contract mismatch for {key}")
        if set(cache.manifest.get("episodes", ())) & set(validation_cache.manifest.get("episodes", ())):
            raise RuntimeError("Training and validation cache episodes overlap")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    order = np.random.default_rng(args.seed).permutation(len(cache))
    if args.all_rows:
        if validation_cache is not None:
            raise RuntimeError("--all-rows takes no --validation-cache")
        validation = list(int(item) for item in order[: max(1, len(cache) // 10)])
        training = [int(item) for item in order]
        validation_source = cache
        split_mode = "all_rows_in_sample_gate"
    elif validation_cache is None:
        validation = list(int(item) for item in order[: max(1, len(cache) // 10)])
        held_out = set(validation)
        training = [int(item) for item in order if int(item) not in held_out]
        validation_source = cache
        split_mode = "deterministic_random_rows"
    else:
        validation = list(range(len(validation_cache)))
        training = [int(item) for item in order]
        validation_source = validation_cache
        split_mode = "explicit_episode_disjoint_caches"
    shape = cache.manifest["sequence_shape"]
    config = Pi05RLTokenConfig(
        input_dim=int(shape[1]),
        token_dim=int(shape[1]),
        max_tokens=int(shape[0]),
        encoder_layers=args.encoder_layers,
        decoder_layers=args.decoder_layers,
        heads=args.heads,
        feedforward_dim=args.feedforward_dim,
    )
    device = torch.device(args.device)
    model = Pi05RLTokenModel(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-6)
    scaler_enabled = device.type == "cuda"
    rng = np.random.default_rng(args.seed + 1)
    best = float("inf")
    best_step: int | None = None
    log_path = building / "training.jsonl"

    def batch(source: Cache, indices: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        rows = [source.get(index) for index in indices]
        embedding = torch.from_numpy(np.stack([item[0] for item in rows])).to(device)
        valid = torch.from_numpy(np.stack([item[1] for item in rows])).to(device)
        return embedding, valid

    def evaluate() -> dict[str, float]:
        model.eval()
        values: list[float] = []
        cosine_distances: list[float] = []
        zero_values: list[float] = []
        tokens: list[np.ndarray] = []
        with torch.inference_mode():
            for index in validation:
                embedding, valid = batch(validation_source, [index])
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=scaler_enabled):
                    prediction, token = model.reconstruct(embedding, valid)
                    target = embedding.detach()
                    per_token = torch.nn.functional.mse_loss(
                        prediction.float(), target.float(), reduction="none"
                    ).mean(-1)
                    weights = valid.float()
                    loss = (per_token * weights).sum() / weights.sum().clamp_min(1.0)
                    cosine = (
                        1.0
                        - torch.nn.functional.cosine_similarity(prediction.float(), target.float(), dim=-1)[
                            valid
                        ].mean()
                    )
                    zero_prediction = model.decode_from_token(torch.zeros_like(token), embedding)
                    zero_per_token = torch.nn.functional.mse_loss(
                        zero_prediction.float(), target.float(), reduction="none"
                    ).mean(-1)
                    zero_loss = (zero_per_token * weights).sum() / weights.sum().clamp_min(1.0)
                values.append(float(loss))
                cosine_distances.append(float(cosine))
                zero_values.append(float(zero_loss))
                tokens.append(token.detach().float().cpu().numpy()[0])
        token_array = np.stack(tokens)
        val_loss = float(np.mean(values))
        zero_loss = float(np.mean(zero_values))
        return {
            "validation_loss": val_loss,
            "validation_cosine_distance": float(np.mean(cosine_distances)),
            "validation_zero_token_loss": zero_loss,
            "validation_zero_token_loss_ratio": zero_loss / max(val_loss, 1e-12),
            "validation_token_feature_std_mean": float(token_array.std(axis=0).mean()),
            "validation_token_rms": float(np.sqrt(np.mean(np.square(token_array)))),
        }

    for step in range(1, args.steps + 1):
        indices = rng.choice(training, size=args.batch_size, replace=len(training) < args.batch_size).tolist()
        embedding, valid = batch(cache, indices)
        model.train()
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=scaler_enabled):
            loss, metrics = model.reconstruction_loss(embedding, valid)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        row = {"step": step, **metrics, "grad_norm": float(grad_norm), "lr": args.lr}
        if step % args.eval_every == 0 or step == args.steps:
            row.update(evaluate())
            row["checkpoint_eligible"] = bool(
                row["validation_zero_token_loss_ratio"] >= 1.05
                and row["validation_token_feature_std_mean"] > 1e-5
            )
            if row["checkpoint_eligible"] and (args.all_rows or row["validation_loss"] < best):
                best = row["validation_loss"]
                best_step = step
                torch.save(model.state_dict(), building / "model.pt")
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")
        if step % 10 == 0:
            print(json.dumps(row), flush=True)
    if best_step is None or not (building / "model.pt").is_file():
        raise RuntimeError("No non-collapsed validation checkpoint satisfied the export gate")
    manifest = {
        "schema": "so101-pi05-rlt-token-v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "token_config": config.to_dict(),
        "base_policy": cache.manifest["base_policy"],
        "openpi_revision": cache.manifest["openpi_revision"],
        "cache_manifest": str(cache.root / "manifest.json"),
        "train_samples": len(training),
        "validation_samples": len(validation),
        "steps": args.steps,
        "best_validation_loss": best,
        "best_step": best_step,
        "export_gate": "zero-token loss ratio >= 1.05 and token feature std mean > 1e-5",
        "split_mode": split_mode,
        "train_episodes": cache.manifest.get("episodes"),
        "validation_episodes": validation_source.manifest.get("episodes"),
        "objective": "autoregressive_stop_gradient_final_image_embedding_reconstruction",
        "future_action_leakage": False,
    }
    (building / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(building, output)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

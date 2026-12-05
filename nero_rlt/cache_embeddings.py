#!/usr/bin/env python3
"""Cache frozen NERO pi0.5 final-layer image tokens for RL-token training.

Merges so101-pi05-rlt cache_embeddings.py with the 145 nero-rltoken port (cache_nero.py / nero_dataset.py):
LeRobot v2.1 layout with `observation.images.cam_high` / `cam_wrist` and an 8-dim `observation.state`, read with
PyArrow + PyAV (no lerobot import, the openpi venv stays pinned). Shards are written atomically.

Use the NATIVE training config (rad + gripper [0,1], i.e. the dataset's own space), not `*_serve`: the serve
input transform would convert the dataset state a second time. The token only depends on images + prompt; the
manifest records this config so the server can re-derive the identity digest.

The output keeps the upstream `so101-pi05-rlt-embedding-cache-v1` schema, so `nero_rlt.train_token` (= upstream
train_token, unmodified logic) consumes it.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
from typing import Any, Iterator

import numpy as np

STATE_DIM = 8
FIXED_COLUMN = "observation.images.cam_high"
WRIST_COLUMN = "observation.images.cam_wrist"
IMAGE_SHAPE = (480, 640, 3)


def _decode_selected_rgb(path: Path, selected: set[int]) -> tuple[dict[int, np.ndarray], int]:
    """Decode a LeRobot episode video without importing the LeRobot package (upstream)."""

    import av

    result: dict[int, np.ndarray] = {}
    count = 0
    with av.open(str(path)) as container:
        for index, frame in enumerate(container.decode(video=0)):
            if index in selected:
                result[index] = frame.to_ndarray(format="rgb24")
            count = index + 1
    return result, count


def image_uint8_hwc(value: Any) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim == 3 and array.shape[0] == 3:
        array = np.transpose(array, (1, 2, 0))
    if array.dtype != np.uint8:
        if float(np.max(array)) <= 1.5:
            array = array * 255.0
        array = np.clip(np.rint(array), 0, 255).astype(np.uint8)
    if array.shape != IMAGE_SHAPE:
        raise ValueError(f"camera frame must be {IMAGE_SHAPE}, got {array.shape}")
    return array


def nero_state(value) -> np.ndarray:
    result = np.asarray(value, dtype=np.float32).reshape(-1)
    if result.shape != (STATE_DIM,) or not np.isfinite(result).all():
        raise ValueError(f"NERO state must be finite {STATE_DIM}D, got {result.shape}")
    return result


def episode_paths(root: Path, episode: int) -> tuple[Path, Path, Path]:
    chunk = episode // 1000
    return (
        root / f"data/chunk-{chunk:03d}/episode_{episode:06d}.parquet",
        root / f"videos/chunk-{chunk:03d}/{FIXED_COLUMN}/episode_{episode:06d}.mp4",
        root / f"videos/chunk-{chunk:03d}/{WRIST_COLUMN}/episode_{episode:06d}.mp4",
    )


def nero_lerobot_samples(root: Path, episodes: list[int], frame_stride: int) -> Iterator[dict]:
    """Yield stride-sampled real observations; never fabricates a missing frame."""

    import pyarrow.parquet as pq

    for episode in episodes:
        parquet, fixed_path, wrist_path = episode_paths(root, episode)
        for path in (parquet, fixed_path, wrist_path):
            if not path.is_file():
                raise FileNotFoundError(path)
        table = pq.read_table(parquet)
        states = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
        frame_indices = np.asarray(table["frame_index"].to_pylist(), dtype=np.int64)
        row_count = int(table.num_rows)
        if states.shape != (row_count, STATE_DIM) or frame_indices.shape != (row_count,):
            raise RuntimeError(f"Episode {episode}: expected state ({row_count},{STATE_DIM}), got {states.shape}")
        selected_rows = list(range(0, row_count, frame_stride))
        selected_set = set(selected_rows)
        fixed, fixed_count = _decode_selected_rgb(fixed_path, selected_set)
        wrist, wrist_count = _decode_selected_rgb(wrist_path, selected_set)
        if fixed_count != row_count or wrist_count != row_count:
            raise RuntimeError(f"Episode {episode} frame mismatch: parquet={row_count}, "
                               f"cam_high={fixed_count}, cam_wrist={wrist_count}")
        for row in selected_rows:
            yield {
                "episode_index": int(episode),
                "frame_index": int(frame_indices[row]),
                "state": states[row],
                "image": fixed[row],
                "wrist_image": wrist[row],
            }


def flush(root: Path, index: int, rows: list[dict[str, Any]]) -> dict[str, Any]:
    embeddings = np.stack([row["embedding"] for row in rows]).astype(np.float16)
    valid = np.stack([row["valid"] for row in rows]).astype(bool)
    episodes = np.asarray([row["episode"] for row in rows], dtype=np.int64)
    frames = np.asarray([row["frame"] for row in rows], dtype=np.int64)
    path = root / "shards" / f"shard-{index:05d}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, embedding=embeddings, valid=valid, episode=episodes, frame=frames)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    return {
        "file": path.relative_to(root).as_posix(),
        "samples": len(rows),
        "bytes": path.stat().st_size,
        "first": [int(episodes[0]), int(frames[0])],
        "last": [int(episodes[-1]), int(frames[-1])],
    }


def parse_episodes(value: str) -> list[int]:
    """Accept ``0,1,2`` and inclusive ranges ``0-109``, mixed."""
    result: list[int] = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        if "-" in item.lstrip("-"):
            start, _, end = item.partition("-")
            lo, hi = int(start), int(end)
            if hi < lo:
                raise ValueError(f"Invalid episode range {item!r}")
            result.extend(range(lo, hi + 1))
        else:
            result.append(int(item))
    if not result or len(set(result)) != len(result):
        raise ValueError("episodes must be a non-empty unique list")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--openpi-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-id", required=True)
    parser.add_argument("--config", required=True, help="native training config, NOT *_serve")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--episodes", required=True, help="e.g. 0-49 or 0,1,2")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frame-stride", type=int, default=10)
    parser.add_argument("--max-samples", type=int, default=1000)
    parser.add_argument("--shard-size", type=int, default=16)
    parser.add_argument("--min-free-gib", type=float, default=90.0)
    parser.add_argument("--progress-every", type=int, default=25)
    args = parser.parse_args(argv)
    if args.config.endswith("_serve"):
        parser.error("use the native training config for the cache (the *_serve transform double-converts state)")
    if min(args.frame_stride, args.max_samples, args.shard_size) <= 0:
        parser.error("frame-stride, max-samples, and shard-size must be positive")
    episodes = parse_episodes(args.episodes)

    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    required_free = args.min_free_gib * 2**30 + args.max_samples * 4 * 2**20
    if shutil.disk_usage(output.parent).free < required_free:
        raise RuntimeError("Refusing cache build: would violate the configured free-space floor")
    building = output.with_name(f".{output.name}.building-{os.getpid()}")
    building.mkdir(parents=True)

    from .openpi_runtime import NeroEmbeddingSource

    dataset_root = args.dataset_root.resolve(strict=True)
    source = NeroEmbeddingSource(
        openpi_root=args.openpi_root.resolve(strict=True),
        checkpoint=args.checkpoint.resolve(strict=True),
        config_name=args.config,
        checkpoint_id=args.checkpoint_id,
        prompt=args.prompt,
        flow_steps=10,
    )
    print(json.dumps({"config": args.config, "action_horizon": source.action_horizon,
                      "contract_digest": source.contract_digest[:16],
                      "openpi_revision": source.openpi_revision[:12], "episodes": len(episodes)}), flush=True)

    rows: list[dict[str, Any]] = []
    shards: list[dict[str, Any]] = []
    total = 0
    sequence_shape = None
    for sample in nero_lerobot_samples(dataset_root, episodes, args.frame_stride):
        embedding, valid = source.extract(
            state=nero_state(sample["state"]),
            fixed=image_uint8_hwc(sample["image"]),
            wrist=image_uint8_hwc(sample["wrist_image"]),
        )
        if sequence_shape is None:
            sequence_shape = list(embedding.shape)
            print(f"sequence_shape={sequence_shape} valid={int(valid.sum())}/{valid.size}", flush=True)
        if list(embedding.shape) != sequence_shape:
            raise RuntimeError("pi0.5 image-token sequence shape changed")
        rows.append({"embedding": embedding, "valid": valid, "episode": sample["episode_index"],
                     "frame": sample["frame_index"]})
        total += 1
        if len(rows) == args.shard_size:
            shards.append(flush(building, len(shards), rows))
            rows = []
        if total % args.progress_every == 0 or total == args.max_samples:
            print(f"cached {total}/{args.max_samples}", flush=True)
        if total >= args.max_samples:
            break
    if rows:
        shards.append(flush(building, len(shards), rows))
    if total == 0 or sequence_shape is None:
        raise RuntimeError("No RL-token embeddings were cached")

    manifest = {
        "schema": "so101-pi05-rlt-embedding-cache-v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "feature": "frozen_pi05_final_layer_image_tokens_only",
        "future_action_leakage": False,
        "robot": "nero-8dof",
        "prompt": args.prompt,
        "repo_id": args.repo_id,
        "episodes": episodes,
        "frame_stride": args.frame_stride,
        "samples": total,
        "min_free_gib": args.min_free_gib,
        "sequence_shape": sequence_shape,
        "dtype": "float16",
        "base_policy": {"checkpoint_id": args.checkpoint_id, "config": args.config,
                        "contract_digest": source.contract_digest},
        "base_action_horizon": source.action_horizon,
        "openpi_revision": source.openpi_revision,
        "shards": shards,
    }
    (building / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(building, output)
    print(json.dumps({k: v for k, v in manifest.items() if k != "shards"}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

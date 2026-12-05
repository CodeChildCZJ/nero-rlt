"""Merge embedding caches (same base / prompt / shape) into one manifest whose shards point at the originals.

    python tools/merge_cache.py OUT_DIR CACHE_A CACHE_B ...
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys


def main() -> int:
    out = Path(sys.argv[1])
    sources = [Path(p).resolve() for p in sys.argv[2:]]
    manifests = [json.loads((s / "manifest.json").read_text(encoding="utf-8")) for s in sources]
    for key in ("schema", "base_policy", "sequence_shape", "prompt", "dtype", "frame_stride"):
        if any(m.get(key) != manifests[0].get(key) for m in manifests):
            raise SystemExit(f"cache contract mismatch for {key}")
    episodes = [e for m in manifests for e in m["episodes"]]
    if len(set(episodes)) != len(episodes):
        raise SystemExit("caches overlap in episodes")
    out.mkdir(parents=True, exist_ok=False)
    merged = dict(manifests[0])
    merged["episodes"] = sorted(episodes)
    merged["samples"] = sum(int(m["samples"]) for m in manifests)
    merged["merged_from"] = [str(s) for s in sources]
    merged["shards"] = [{**item, "file": os.path.relpath(src / item["file"], out)}
                        for src, m in zip(sources, manifests) for item in m["shards"]]
    (out / "manifest.json").write_text(json.dumps(merged, indent=1), encoding="utf-8")
    print(f"merged {len(sources)} caches -> {out}: {merged['samples']} samples, {len(episodes)} episodes")
    return 0


if __name__ == "__main__":
    sys.exit(main())

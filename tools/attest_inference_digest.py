"""Record the inference-file digest of a token's base checkpoint in the token manifest (run where it was trained).

    python tools/attest_inference_digest.py TOKEN_DIR CHECKPOINT_DIR        # verifies the full digest first
    python tools/attest_inference_digest.py TOKEN_DIR --digest HEX          # write a digest computed elsewhere
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> int:
    from nero_rlt.openpi_runtime import checkpoint_contract_digest

    parser = argparse.ArgumentParser()
    parser.add_argument("token", type=Path)
    parser.add_argument("checkpoint", type=Path, nargs="?")
    parser.add_argument("--digest", default=None)
    args = parser.parse_args()
    path = args.token / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    base = manifest["base_policy"]
    if args.checkpoint is not None:
        full = checkpoint_contract_digest(args.checkpoint, base["config"], base["checkpoint_id"])
        if full != base["contract_digest"]:
            raise SystemExit(f"{args.checkpoint} is not the token's base checkpoint ({full} != {base['contract_digest']})")
        digest = checkpoint_contract_digest(args.checkpoint, base["config"], base["checkpoint_id"], inference_only=True)
    elif args.digest:
        digest = args.digest
    else:
        raise SystemExit("give CHECKPOINT_DIR (verified) or --digest")
    if base.get("inference_digest") not in (None, digest):
        raise SystemExit(f"manifest already records a different inference_digest {base['inference_digest']}")
    base["inference_digest"] = digest
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(digest)
    return 0


if __name__ == "__main__":
    sys.exit(main())

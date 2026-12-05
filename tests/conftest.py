"""Test configuration: rely on installed nero-stack/realstack without hardcoded sibling paths."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_stack_env = os.environ.get("NERO_STACK_ROOT")
if _stack_env:
    _stack = Path(_stack_env).expanduser().resolve()
    if (_stack / "realstack").is_dir() and str(_stack) not in sys.path:
        sys.path.insert(0, str(_stack))

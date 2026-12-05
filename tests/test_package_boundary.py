"""Verify nero-rlt package boundaries, portability, and NeroStack plugin integration."""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_no_private_agent_or_ros_imports():
    forbidden = {"loom", "rpent", "robots", "nero_runtime", "nero_loom", "rclpy", "moveit_msgs"}
    bad = []
    for path in (ROOT / "nero_rlt").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [node.module or ""]
            for name in names:
                if name.split(".")[0] in forbidden:
                    bad.append(f"{path.relative_to(ROOT)}: {name}")
    assert not bad, "\n".join(bad)


def test_no_hardcoded_host_paths_or_lan_ips():
    pattern = re.compile(
        r"G:\\VLA|G:/VLA|/home2/czj|/home/czj|10\.82\.1\.|parents\[2\]\s*/\s*[\"']real_machine[\"']|ROOT\.parent\s*/\s*[\"']real_machine[\"']"
    )
    bad = []
    for folder in ("nero_rlt", "serve", "tools", "tests"):
        for path in (ROOT / folder).rglob("*"):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            if path.name == Path(__file__).name:
                continue
            if path.suffix not in {".py", ".sh", ".toml", ".md"}:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            for lineno, line in enumerate(text.splitlines(), 1):
                if pattern.search(line):
                    bad.append(f"{path.relative_to(ROOT)}:{lineno}: {line.strip()}")
    assert not bad, "\n".join(bad)


def test_realstack_cli_discovers_installed_nero_rlt_from_any_cwd(tmp_path):
    """Installed nero-stack + nero-rlt connect via realstack rlt-collect / rlt without NERO_RLT_ROOT."""
    env = dict(os.environ)
    env.pop("NERO_RLT_ROOT", None)
    env.pop("NERO_STACK_ROOT", None)
    for subcmd in ("rlt", "rlt-collect"):
        if subcmd == "rlt":
            argv = [sys.executable, "-I", "-m", "realstack", "rlt", "--help"]
            expected_rc = 0
        else:
            # rlt-collect prints usage and exits with SystemExit when called with --help / no round
            argv = [sys.executable, "-I", "-m", "realstack", "rlt-collect"]
            expected_rc = 1
        result = subprocess.run(
            argv,
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        combined = (result.stdout or "") + (result.stderr or "")
        assert "未安装可选扩展包" not in combined, combined
        assert "找不到 nero_rlt" not in combined, combined
        assert result.returncode == expected_rc, f"rc={result.returncode}\n{combined}"

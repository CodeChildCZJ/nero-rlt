"""rlt_run auto tag / keep-discard / round summary (dagger_run-style)."""

from __future__ import annotations

import json
from pathlib import Path

from nero_rlt.rlt_run import base_short, keep_or_discard, next_index, round_summary, tag_prefix
from nero_rlt.replay_spool import SPOOL, spool_paths


def _run(root: Path, name: str, outcomes=None) -> Path:
    path = root / name
    path.mkdir(parents=True)
    (path / "meta.json").write_text(json.dumps({"rlt": {"outcomes": outcomes or {}}}), encoding="utf-8")
    return path


def test_prefix_and_base_short():
    assert base_short("socket_v1_dag1_5999") == "dag1_5999"
    assert base_short("socket_v1_29999") == "v1_29999"
    assert tag_prefix("evaluation", "socket_v1_dag1_5999") == "rlt_eval_dag1_5999"
    assert tag_prefix("held-shadow", "socket_v1_29999") == "rlt_shadow_v1_29999"


def test_next_index_counts_discarded_and_ignores_other_prefixes(tmp_path):
    p = "rlt_eval_dag1_5999"
    assert next_index(tmp_path, p) == 1
    _run(tmp_path, f"20261123_100000_{p}_01")
    _run(tmp_path / "_discarded", f"20261123_100500_{p}_02")
    _run(tmp_path, "20261123_101000_rlt_eval_v1_29999_07")
    _run(tmp_path, f"20261123_101500_{p}_03x")  # not a numbered tag
    assert next_index(tmp_path, p) == 3


def test_keep_or_discard_and_summary(tmp_path):
    p = "rlt_eval_dag1_5999"
    a = _run(tmp_path, f"20261123_100000_{p}_01", {"grasp": True, "insert": True})
    b = _run(tmp_path, f"20261123_100500_{p}_02", {"grasp": True, "insert": False})
    called = []
    assert keep_or_discard(a, tmp_path, lambda _: "") is True and a.is_dir()
    assert keep_or_discard(b, tmp_path, lambda _: "d", before_move=lambda: called.append(1)) is False
    assert called == [1] and not b.exists() and (tmp_path / "_discarded" / b.name).is_dir()
    line = round_summary(tmp_path, p)
    assert "kept 1 run(s)" in line and "insert_ok 1" in line and "discarded 1" in line
    assert next_index(tmp_path, p) == 3


def test_uploader_never_scans_discarded(tmp_path):
    for parent in (tmp_path, tmp_path / "_discarded"):
        run = parent / "20261123_100000_rlt_warmup_dag1_5999_01"
        run.mkdir(parents=True)
        (run / SPOOL).write_text("{}", encoding="utf-8")
    found = spool_paths(tmp_path)
    assert len(found) == 1 and "_discarded" not in found[0].parts

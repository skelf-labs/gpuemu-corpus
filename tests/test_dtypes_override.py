"""Tests for --dtypes validation and missing-tolerance handling (#16)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from drivers import _p1lib  # noqa: E402

DRIVER = ROOT / "drivers" / "p1_llm_kernels.py"


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(DRIVER), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_tol_raises_when_dtype_missing():
    ops = _p1lib.load_corpus(ROOT / "gpuemu_corpus" / "data", ["matmul"])
    assert len(ops) == 1
    with pytest.raises(KeyError, match="no float16 tolerance in meta.json"):
        ops[0].tol("float16")


def test_dtypes_missing_tolerance_goes_to_not_run(tmp_path):
    out_dir = tmp_path / "out"
    res = _run(
        "--run-id", "test-missing-tol",
        "--oracle", "local",
        "--kernels", "matmul",
        "--dtypes", "float16",
        "--iters", "2",
        "--out", str(out_dir),
    )
    assert res.returncode == 0, res.stderr
    summary = json.loads((out_dir / "summary.json").read_text())
    assert summary["not_run"]["matmul"] == "no float16 tolerance in meta.json"
    assert summary["kernels"] == []
    assert (out_dir / "results.jsonl").read_text() == ""


def test_unknown_dtype_exits_2_and_lists_supported(tmp_path):
    out_dir = tmp_path / "out"
    res = _run(
        "--run-id", "test-bad-dtype",
        "--oracle", "local",
        "--kernels", "matmul",
        "--dtypes", "bfloat16",
        "--out", str(out_dir),
    )
    assert res.returncode == 2
    assert "bfloat16" in res.stderr
    for dtype in _p1lib.SUPPORTED_DTYPES:
        assert dtype in res.stderr


def test_dtypes_float32_matmul_still_runs(tmp_path):
    out_dir = tmp_path / "out"
    res = _run(
        "--run-id", "test-f32",
        "--oracle", "local",
        "--kernels", "matmul",
        "--dtypes", "float32",
        "--iters", "2",
        "--out", str(out_dir),
    )
    assert res.returncode == 0, res.stderr
    summary = json.loads((out_dir / "summary.json").read_text())
    assert "not_run" not in summary
    assert len(summary["kernels"]) == 1
    assert summary["kernels"][0]["kernel"] == "matmul"
    assert summary["kernels"][0]["failed"] == 0

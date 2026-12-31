"""Tests for layernorm_llm_buggy: passes benchmark shape, fails on near-constant rows."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "drivers"))

import _p1lib as lib  # noqa: E402
from gpuemu_corpus import corpus_dir  # noqa: E402


def test_layernorm_llm_buggy_passes_benchmark_shape_and_fails_near_constant():
    control, buggy = lib.load_corpus(corpus_dir(), ["layernorm", "layernorm_llm_buggy"])
    tol = buggy.tol("float32")

    # Benchmark-like uniform [-10, 10] inputs at [8, 128, 256]: passes across 5 seeds.
    for seed in range(5):
        rng = np.random.default_rng(seed)
        x = rng.uniform(-10.0, 10.0, size=(8, 128, 256)).astype(np.float32)
        inputs = {"input": x}
        ref = lib.run_reference(buggy.ref_script, inputs)
        assert lib.compare(control.run(inputs), ref, tol)["passed"]
        assert lib.compare(buggy.run(inputs), ref, tol)["passed"]

    # Small H=2 row with tiny variance exposes eps outside sqrt.
    near_const = {"input": np.array([[[1.0, 1.0 + 1e-4]]], dtype=np.float32)}
    ref = lib.run_reference(buggy.ref_script, near_const)
    assert lib.compare(control.run(near_const), ref, tol)["passed"]
    res = lib.compare(buggy.run(near_const), ref, tol)
    assert not res["passed"]
    assert res["failure_kind"] == "tolerance"

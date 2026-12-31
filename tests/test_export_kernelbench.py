"""KernelBench export (#37): every op is written, every file defines the
KernelBench names, and (with torch, CPU only) the exported reference equals the
corpus reference script and the numpy kernels behave as labelled."""

from __future__ import annotations

import ast
import base64
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from gpuemu_corpus import corpus_dir, list_ops, meta
from gpuemu_corpus.export import export_kernelbench, main

# The corpus kernels that are numpy stand-ins and run on a CPU; every other
# kernel is Triton and needs a CUDA GPU.
CPU_KERNELS = {
    "softmax",
    "layernorm",
    "layernorm_llm_buggy",
    "matmul",
    "softmax_llm_buggy",
    "log_softmax",
    "log_softmax_llm_buggy",
}


@pytest.fixture(scope="module")
def export(tmp_path_factory):
    out = tmp_path_factory.mktemp("kernelbench")
    return out, export_kernelbench(out)


def _defs(path: Path) -> set:
    tree = ast.parse(path.read_text())
    return {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}


def test_every_op_is_exported_with_a_manifest_entry(export):
    out, manifest = export
    probs = manifest["problems"]
    assert [p["op"] for p in probs] == sorted(list_ops())
    assert sum(p["label"] == "buggy" for p in probs) == 12
    assert sum(p["label"] == "control" for p in probs) == 17
    assert json.loads((out / "manifest.json").read_text()) == manifest
    for p in probs:
        m = meta(p["op"])
        assert (out / p["problem"]).is_file() and (out / p["solution"]).is_file()
        assert p["requires_gpu"] == (p["op"] not in CPU_KERNELS)
        assert p["dtypes"] == m["dtypes"] and p["tolerances"] == m["tolerances"]
        # A buggy op shares its control's reference.
        assert (corpus_dir() / p["reference_op"] / "ref_fp64.py").is_file()


def test_files_define_the_kernelbench_names(export):
    out, manifest = export
    for p in manifest["problems"]:
        assert {"Model", "get_inputs", "get_init_inputs"} <= _defs(out / p["problem"]), p["op"]
        assert "ModelNew" in _defs(out / p["solution"]), p["op"]


def test_solution_embeds_the_corpus_kernel_verbatim(export):
    out, manifest = export
    for p in manifest["problems"]:
        kernel = (corpus_dir() / meta(p["op"])["kernel"]).read_text().rstrip("\n")
        assert (out / p["solution"]).read_text().startswith(kernel + "\n")


def test_cli_rejects_unknown_ops(tmp_path, capsys):
    assert main(["kernelbench", "--out", str(tmp_path), "--ops", "softmax,nope"]) == 2
    assert "nope" in capsys.readouterr().err


def test_cli_subset(tmp_path):
    assert main(["kernelbench", "--out", str(tmp_path), "--ops", "relu_triton"]) == 0
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert [p["op"] for p in manifest["problems"]] == ["relu_triton"]


# ---- with torch (CPU): load the files the way KernelBench does ----

def _load_problem(path: Path) -> dict:
    """KernelBench's load_original_model_and_inputs: exec into a fresh dict."""
    context: dict = {}
    exec(path.read_text(), context)
    return context


def _load_solution(path: Path):
    """KernelBench's tempfile loader for Triton solutions: import the file."""
    spec = importlib.util.spec_from_file_location(f"kb_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.ModelNew


def _run_ref_script(op: str, arrays: dict) -> np.ndarray:
    """The corpus reference exactly as the gpuemu daemon runs it."""
    payload = {"inputs": {n: {"shape": list(a.shape), "dtype": str(a.dtype),
                              "data": base64.b64encode(a.tobytes()).decode()}
                          for n, a in arrays.items()}}
    ref = corpus_dir() / meta(op)["reference"]
    proc = subprocess.run([sys.executable, str(ref)], input=json.dumps(payload),
                          capture_output=True, text=True, check=True)
    o = json.loads(proc.stdout)
    return np.frombuffer(base64.b64decode(o["data"]), dtype=o["dtype"]).reshape(o["shape"])


def test_exported_reference_equals_the_reference_script(export):
    torch = pytest.importorskip("torch")
    out, manifest = export
    for p in manifest["problems"]:
        ctx = _load_problem(out / p["problem"])
        assert ctx["get_init_inputs"]() == []
        inputs = ctx["get_inputs"]()
        assert [list(t.shape) for t in inputs] == [p["input_shapes"][n] for n in p["input_names"]]
        assert all(t.dtype == torch.float32 for t in inputs)
        # Deterministic inputs.
        assert all(torch.equal(a, b) for a, b in zip(inputs, ctx["get_inputs"]()))
        got = ctx["Model"](*ctx["get_init_inputs"]())(*inputs).numpy()
        want = _run_ref_script(p["op"], {n: t.numpy() for n, t in zip(p["input_names"], inputs)})
        np.testing.assert_array_equal(got, want, err_msg=p["op"])


def test_cpu_kernels_under_kernelbench_rule_on_exported_inputs(export):
    """KernelBench's fp32 check (allclose, atol = rtol = 1e-4) on the exported
    inputs, for the corpus kernels that run on a CPU."""
    torch = pytest.importorskip("torch")
    out, manifest = export
    for p in manifest["problems"]:
        if p["op"] not in CPU_KERNELS:
            continue
        ctx = _load_problem(out / p["problem"])
        inputs = ctx["get_inputs"]()
        ref = ctx["Model"]()(*inputs)
        new = _load_solution(out / p["solution"])()(*inputs)
        assert new.shape == ref.shape and new.dtype == ref.dtype
        ok = torch.allclose(new, ref, atol=1e-4, rtol=1e-4)
        # softmax_llm_buggy leaks padding into the denominator because the
        # exported H (1025) is not a multiple of its 128-wide block.
        # The exported logits are too close for log(softmax) to underflow.
        assert ok == (p["op"] != "softmax_llm_buggy"), p["op"]


def test_triton_solutions_load_and_ask_for_a_gpu_on_cpu(export):
    torch = pytest.importorskip("torch")
    if torch.cuda.is_available():
        pytest.skip("CUDA present: the Triton kernels would run")
    out, manifest = export
    for p in manifest["problems"]:
        if p["op"] in CPU_KERNELS:
            continue
        ctx = _load_problem(out / p["problem"])
        model_new = _load_solution(out / p["solution"])()
        with pytest.raises(RuntimeError, match="CUDA"):
            model_new(*ctx["get_inputs"]())

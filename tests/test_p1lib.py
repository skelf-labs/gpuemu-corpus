"""CPU-only checks for the driver verdicts and schema sampling."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("_p1lib", ROOT / "drivers" / "_p1lib.py")
p1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p1)


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_ulp_neighbors_and_signed_zero(dtype):
    # Like gpuemu's f32_ulp, the ordered keys intentionally put -0 just below +0.
    values = np.array([1, -1, 0.0, 2], dtype=dtype)
    other = np.array([
        np.nextafter(dtype(1), dtype(2)),
        np.nextafter(dtype(-1), dtype(-2)),
        -0.0,
        2,
    ], dtype=dtype)
    np.testing.assert_array_equal(p1._ulp(values, other, dtype), [1, 1, 1, 0])
    np.testing.assert_array_equal(p1._ulp(other, values, dtype), [1, 1, 1, 0])


def test_raw_ulp_uses_sentinel_even_for_matching_nonfinite_values():
    a = np.array([np.nan, 1, np.inf, -np.inf, np.nan], dtype=np.float32)
    b = np.array([1, -np.inf, np.inf, 2, np.nan], dtype=np.float32)
    np.testing.assert_array_equal(p1._ulp(a, b, a.dtype), np.full(a.shape, 2**64 - 1, np.uint64))


def test_error_stats_exclude_zero_reference_from_relative_error():
    reference = np.array([0, 2, 4, 8], dtype=np.float32)
    output = np.array([4, 2, 3, 10], dtype=np.float32)
    stats = p1.error_stats(output, reference, output.dtype, tol=1)
    # Sorted absolute errors: 0, 1, 2, 4. Only the last two exceed 1.
    assert stats["max_abs"] == 4
    assert stats["num_exceeding"] == 2
    assert stats["p50_abs"] == 1.5
    assert stats["max_rel"] == 0.25


@pytest.mark.parametrize("output, kind", [
    ([[1, 2]], "shape"),
    ([1, np.nan], "nan"),
    ([1, np.inf], "inf"),
    ([1, -np.inf], "inf"),
    ([1.25, 1.5], None),
    ([1, 2.75], "tolerance"),
])
def test_compare(output, kind):
    reference = np.array([1, 2], dtype=np.float32)
    result = p1.compare(np.array(output, dtype=np.float32), reference, tol=0.5)
    assert result["passed"] is (kind is None)
    assert result["failure_kind"] == kind


def test_matmul_samples_link_dimensions_and_repeat_with_the_same_seed():
    op, = p1.load_corpus(ROOT / "gpuemu_corpus" / "data", ["matmul"])
    rng = np.random.default_rng(42)
    replay = np.random.default_rng(42)
    for _ in range(100):
        case = p1.sample_case(op, "float32", rng)
        a, b = case["shapes"]["a"], case["shapes"]["b"]
        assert a[1] == b[0]
        assert case["repr_shape"] == [a[0], b[1]]
        assert case == p1.sample_case(op, "float32", replay)

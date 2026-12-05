"""Equivalence of each Numba kernel with its NumPy reference (plan point A.3.2).

The same tests also run in a subprocess with ``NUMBA_DISABLE_JIT=1`` (the kernels then run as
plain Python), so that a kernel and its reference are checked in both modes.
"""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest

from pyxtabond2.kernels import instruments as k
from pyxtabond2.kernels import sweep as ksweep
from pyxtabond2.kernels.reference import instruments as ref
from pyxtabond2.kernels.reference import sweep as ref_sweep
from pyxtabond2.kernels.reference.transforms import _fod_group_python
from pyxtabond2.kernels.transforms import _fod_group_numba

RNG = np.random.default_rng(20261204)


def grid(T: int, p_missing: float) -> np.ndarray:
    x = RNG.normal(size=T)
    x[RNG.random(T) < p_missing] = np.nan
    return x


CASES = [(T, p) for T in (1, 2, 3, 5, 10, 17) for p in (0.0, 0.3, 0.8)]


@pytest.mark.parametrize(("T", "p"), CASES)
def test_fod(T: int, p: float) -> None:
    for _ in range(5):
        x = grid(T, p)
        np.testing.assert_allclose(_fod_group_numba(x), _fod_group_python(x), rtol=1e-14, atol=0)


@pytest.mark.parametrize(("T", "p"), CASES)
@pytest.mark.parametrize(("l_min", "l_max"), [(1, 1), (1, 3), (2, 2), (2, 8), (0, 2)])
def test_block_a(T: int, p: float, l_min: int, l_max: int) -> None:
    x = grid(T, p)
    n_coll = l_max - l_min + 1
    a, b = np.zeros((2 * T, n_coll)), np.zeros((2 * T, n_coll))
    k._fill_block_a_collapse(a, x, l_min, l_max)
    ref._fill_block_a_collapse_py(b, x, l_min, l_max)
    np.testing.assert_array_equal(a, b)
    n_std = sum(max(0, min(l_max, r) - l_min + 1) for r in range(1, T))
    a, b = np.zeros((2 * T, n_std + 1)), np.zeros((2 * T, n_std + 1))
    k._fill_block_a_standard(a, x, l_min, l_max)
    ref._fill_block_a_standard_py(b, x, l_min, l_max)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize(("T", "p"), CASES)
@pytest.mark.parametrize("dlag", [0, 1, 2])
def test_block_b(T: int, p: float, dlag: int) -> None:
    x = grid(T, p)
    n_diff = 3
    for fill, fill_ref in [
        (k._fill_block_b_collapse, ref._fill_block_b_collapse_py),
        (k._fill_block_b_standard, ref._fill_block_b_standard_py),
    ]:
        a, b = np.zeros((2 * T, n_diff + T)), np.zeros((2 * T, n_diff + T))
        fill(a, x, T, n_diff, dlag)
        fill_ref(b, x, T, n_diff, dlag)
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize(("T", "p"), CASES)
def test_iv(T: int, p: float) -> None:
    x = grid(T, p)
    for fill, fill_ref in [
        (k._fill_iv_diff, ref._fill_iv_diff_py),
        (k._fill_iv_level, ref._fill_iv_level_py),
    ]:
        a, b = np.zeros(T), np.zeros(T)
        fill(a, x)
        fill_ref(b, x)
        np.testing.assert_array_equal(a, b)


@pytest.mark.skipif(os.environ.get("NUMBA_DISABLE_JIT") == "1", reason="already without JIT")
def test_same_without_jit() -> None:
    env = {**os.environ, "NUMBA_DISABLE_JIT": "1"}
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]


@pytest.mark.parametrize("n", [1, 2, 5, 12])
@pytest.mark.parametrize("rank_drop", [0, 1, 2])
def test_sweep(n: int, rank_drop: int) -> None:
    x = RNG.normal(size=(3 * n, n))
    if rank_drop and n > rank_drop:
        x[:, :rank_drop] = x[:, rank_drop : 2 * rank_drop] * 2.0
    a = x.T @ x
    floor = np.maximum(1e-9 * np.diag(a), 9e-20)
    inv_k, dropped_k = ksweep.sweep(a, floor)
    inv_r, dropped_r = ref_sweep.sweep(a, floor)
    np.testing.assert_array_equal(dropped_k, dropped_r)
    np.testing.assert_allclose(inv_k, inv_r, rtol=1e-10, atol=1e-12)

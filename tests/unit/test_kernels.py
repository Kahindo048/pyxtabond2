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

from pyxtabond2.core.partition import Partition
from pyxtabond2.data.panel import Panel
from pyxtabond2.data.transforms import _diff_group, _fod_group, _lag_group
from pyxtabond2.kernels import instruments as k
from pyxtabond2.kernels import moments as km
from pyxtabond2.kernels import sweep as ksweep
from pyxtabond2.kernels import transforms as kt
from pyxtabond2.kernels.reference import instruments as ref
from pyxtabond2.kernels.reference import moments as ref_m
from pyxtabond2.kernels.reference import sweep as ref_sweep
from pyxtabond2.kernels.reference import transforms as ref_t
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


def gappy_panel(n_units: int, T: int, p_gap: float, p_missing: float) -> tuple[np.ndarray, ...]:
    """Values, offsets and periods of an unbalanced panel with gaps and missing values."""
    sizes, times = [], []
    for _ in range(n_units):
        t = np.flatnonzero(RNG.random(T) >= p_gap)
        sizes.append(len(t))
        times.append(t)
    offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    time = np.concatenate(times).astype(np.int64)
    vals = RNG.normal(size=len(time))
    vals[RNG.random(len(time)) < p_missing] = np.nan
    return vals, offsets, time


PANELS = [(n, T, g, p) for n in (1, 7) for T in (1, 2, 9) for g in (0.0, 0.3) for p in (0.0, 0.2)]


@pytest.mark.parametrize(("n", "T", "p_gap", "p"), PANELS)
def test_panel_transforms(n: int, T: int, p_gap: float, p: float) -> None:
    vals, offsets, time = gappy_panel(n, T, p_gap, p)
    for lags in (1, 2, 3):
        np.testing.assert_array_equal(
            kt.lag_panel(vals, offsets, time, lags),
            ref_t.lag_panel_python(vals, offsets, time, lags),
        )
    np.testing.assert_array_equal(
        kt.diff_panel(vals, offsets, time), ref_t.diff_panel_python(vals, offsets, time)
    )
    np.testing.assert_allclose(
        kt.fod_panel(vals, offsets), ref_t.fod_panel_python(vals, offsets), rtol=1e-12, atol=1e-13
    )


@pytest.mark.parametrize(("n", "T", "p_gap", "p"), PANELS)
def test_panel_transforms_bits_as_per_unit(n: int, T: int, p_gap: float, p: float) -> None:
    """Whole-panel kernels give, bit for bit, the per-unit functions of 0.0.4."""
    vals, offsets, time = gappy_panel(n, T, p_gap, p)
    units = [slice(offsets[g], offsets[g + 1]) for g in range(n)]
    for lags in (1, 2):
        per_unit = np.concatenate([_lag_group(vals[u], time[u], lags) for u in units])
        np.testing.assert_array_equal(kt.lag_panel(vals, offsets, time, lags), per_unit)
    per_unit = np.concatenate([_diff_group(vals[u], time[u]) for u in units])
    np.testing.assert_array_equal(kt.diff_panel(vals, offsets, time), per_unit)
    per_unit = np.concatenate([_fod_group(vals[u]) for u in units])
    np.testing.assert_array_equal(kt.fod_panel(vals, offsets), per_unit)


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


def _partition(n_groups: int, sizes_max: int, shuffled: bool) -> tuple[Partition, int]:
    """Groups of 0 to ``sizes_max`` rows, contiguous or interleaved (clusters)."""
    sizes = RNG.integers(0, sizes_max + 1, size=n_groups)
    labels = np.repeat(np.arange(n_groups), sizes)
    if shuffled:
        labels = RNG.permutation(labels)
    return Partition.from_labels(labels), len(labels)


@pytest.mark.parametrize("shuffled", [False, True])
@pytest.mark.parametrize(("n_groups", "sizes_max", "m"), [(1, 6, 3), (7, 4, 5), (40, 12, 9)])
def test_weighted_group_sums(shuffled: bool, n_groups: int, sizes_max: int, m: int) -> None:
    part, n = _partition(n_groups, sizes_max, shuffled)
    values, weights = RNG.normal(size=(n, m)), RNG.normal(size=n)
    got = km.weighted_group_sums(values, weights, part.offsets, part.kernel_order)
    want = ref_m.weighted_group_sums_python(values, weights, part.offsets, part.kernel_order)
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("shuffled", [False, True])
@pytest.mark.parametrize(("n_groups", "sizes_max", "m"), [(1, 6, 3), (7, 4, 5), (40, 12, 9)])
def test_block_h_product(shuffled: bool, n_groups: int, sizes_max: int, m: int) -> None:
    part, n = _partition(n_groups, sizes_max, shuffled)
    q = 2 * sizes_max
    H = RNG.normal(size=(q, q))
    H[RNG.random(size=(q, q)) < 0.4] = 0.0
    Z, t_index = RNG.normal(size=(n, m)), RNG.integers(0, q, size=n)
    got = km.block_h_product(Z, part.offsets, part.kernel_order, t_index, H)
    want = ref_m.block_h_product_python(Z, part.offsets, part.kernel_order, t_index, H)
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)


def _sparse(n: int, m: int) -> np.ndarray:
    Z = RNG.normal(size=(n, m))
    Z[RNG.random(size=(n, m)) < 0.8] = 0.0
    return Z


def test_row_nonzeros() -> None:
    Z = _sparse(50, 7)
    Z[3] = 0.0
    for got, want in zip(km.row_nonzeros(Z), ref_m.row_nonzeros_python(Z), strict=True):
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("use_h", [False, True])
@pytest.mark.parametrize("shuffled", [False, True])
@pytest.mark.parametrize(("n_groups", "sizes_max", "m", "chunks"), [(1, 6, 3, 1), (40, 12, 9, 7)])
def test_sparse_h_gram(  # noqa: PLR0913
    use_h: bool, shuffled: bool, n_groups: int, sizes_max: int, m: int, chunks: int
) -> None:
    part, n = _partition(n_groups, sizes_max, shuffled)
    q = 2 * sizes_max
    H = RNG.normal(size=(q, q))
    H[RNG.random(size=(q, q)) < 0.4] = 0.0
    Z, t_index = _sparse(n, m), RNG.integers(0, q, size=n)
    chunks = min(chunks, n_groups)
    got = km.sparse_h_gram(
        *km.row_nonzeros(Z), m, part.offsets, part.kernel_order, t_index, H, use_h, chunks
    )
    want = ref_m.sparse_h_gram_python(Z, part.offsets, part.kernel_order, t_index, H, use_h)
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)


def test_take_block() -> None:
    Z = RNG.normal(size=(30, 8))
    rows, cols = np.array([0, 2, 3, 29]), np.array([1, 4, 7])
    np.testing.assert_array_equal(
        km.take_block(Z, rows, cols), ref_m.take_block_python(Z, rows, cols)
    )


@pytest.mark.parametrize("p_nan", [0.0, 0.05, 0.5])
def test_complete_rows(p_nan: float) -> None:
    y, X, Z = RNG.normal(size=200), RNG.normal(size=(200, 3)), RNG.normal(size=(300, 6))
    for a in (y, X, Z):
        a[RNG.random(a.shape) < p_nan] = np.nan
    z_rows = RNG.permutation(300)[:200].astype(np.int64)
    np.testing.assert_array_equal(
        km.complete_rows(y, X, Z, z_rows), ref_m.complete_rows_python(y, X, Z, z_rows)
    )


@pytest.mark.parametrize("n_chunks", [1, 3, 16, 400])
def test_nonzero_columns(n_chunks: int) -> None:
    Z = RNG.normal(size=(300, 9))
    Z[:, [0, 4]] = 0.0
    Z[::2, 7] = 0.0  # non-zero on odd rows only
    Z[5, 8], Z[:, 8] = 0.0, 0.0
    Z[6, 8] = -0.0
    for rows in (np.arange(300), np.arange(0, 300, 2), np.array([], dtype=np.int64)):
        np.testing.assert_array_equal(
            km.nonzero_columns(Z, rows, n_chunks), ref_m.nonzero_columns_python(Z, rows, n_chunks)
        )


@pytest.mark.parametrize("shuffled", [False, True])
def test_group_of_rows(shuffled: bool) -> None:
    part, n = _partition(20, 5, shuffled)
    owner = part.group_of_rows()
    for g in range(part.n_groups):
        np.testing.assert_array_equal(np.flatnonzero(owner == g), np.sort(part.rows(g)))
    assert len(owner) == n


@pytest.mark.parametrize(("n", "T", "p_gap", "p"), PANELS)
def test_panel_grids(n: int, T: int, p_gap: float, p: float) -> None:
    vals, offsets, time = gappy_panel(n, T, p_gap, p)
    panel = Panel(offsets, time, 0, T)
    for shift in (0, 1):
        want = np.array([panel.grid(vals, panel.rows(g), shift) for g in range(n)])
        np.testing.assert_array_equal(panel.grids(vals, shift), want.reshape(n, T))
    want = np.array([panel.diff_grid(vals, panel.rows(g)) for g in range(n)])
    np.testing.assert_array_equal(panel.diff_grids(vals), want.reshape(n, T))


@pytest.mark.parametrize(("n", "T", "p_gap", "p"), [c for c in PANELS if c[1] > 1])
@pytest.mark.parametrize("collapse", [False, True])
@pytest.mark.parametrize("lag", [(2, None), (1, 2), (3, 3)])
def test_gmm_panel(n: int, T: int, p_gap: float, p: float, collapse: bool, lag: tuple) -> None:
    from pyxtabond2.instruments.builder import gmm_columns

    vals, offsets, time = gappy_panel(n, T, p_gap, p)
    panel = Panel(offsets, time, 0, T)
    l_min, l_max, n_diff, n_level = gmm_columns(T, lag, collapse)
    args = (panel.grids(vals), panel.diff_grids(vals), l_min, l_max, collapse, n_diff, l_min - 1)
    got = np.zeros((n * 2 * T, n_diff + n_level))
    want = got.copy()
    k.gmm_panel(got, *args)
    ref.gmm_panel_py(want, *args)
    np.testing.assert_array_equal(got, want)
    # One equation only, written into a column slice of a wider matrix (F.2).
    full = want
    for fill_diff, fill_level, part in (
        (True, False, slice(0, n_diff)),
        (False, True, slice(n_diff, None)),
    ):
        level_col = n_diff if fill_diff else 0
        args_part = (*args[:5], level_col, l_min - 1, fill_diff, fill_level)
        width = full[:, part].shape[1]
        got = np.zeros((n * 2 * T, width + 3))
        want = got.copy()
        k.gmm_panel(got[:, 2 : 2 + width], *args_part)
        ref.gmm_panel_py(want[:, 2 : 2 + width], *args_part)
        np.testing.assert_array_equal(got, want)
        np.testing.assert_array_equal(got[:, 2 : 2 + width], full[:, part])


def test_openmp_wait_policy() -> None:
    """F.4.1: OpenMP threads sleep between kernels, unless the user chose otherwise."""
    env = {**os.environ}
    env.pop("OMP_WAIT_POLICY", None)
    code = "import os, pyxtabond2.kernels._jit; print(os.environ['OMP_WAIT_POLICY'])"
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert out.stdout.strip() == "PASSIVE"
    env["OMP_WAIT_POLICY"] = "ACTIVE"
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert out.stdout.strip() == "ACTIVE"

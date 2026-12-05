"""Vectorised NumPy versions of the instrument kernels, for the equivalence tests.

They are written independently of the loops of :mod:`pyxtabond2.kernels.instruments` (index
arrays instead of nested loops), so that agreement between the two checks both.
"""

from __future__ import annotations

import numpy as np


def _put(Z: np.ndarray, rows: np.ndarray, cols: np.ndarray | int, vals: np.ndarray) -> None:
    """Write ``vals`` at ``(rows, cols)`` where they are not missing."""
    ok = ~np.isnan(vals)
    Z[rows[ok], cols if isinstance(cols, int) else cols[ok]] = vals[ok]


def _fill_block_a_collapse_py(
    Z_g: np.ndarray, level_grid: np.ndarray, l_min: int, l_max: int
) -> None:
    """Do the same as :func:`pyxtabond2.kernels.instruments._fill_block_a_collapse`."""
    T_span = len(level_grid)
    for col, lag in enumerate(range(l_min, l_max + 1)):
        rows = np.arange(max(1, lag), T_span)
        _put(Z_g, rows, col, level_grid[rows - lag])


def _fill_block_a_standard_py(
    Z_g: np.ndarray, level_grid: np.ndarray, l_min: int, l_max: int
) -> None:
    """Do the same as :func:`pyxtabond2.kernels.instruments._fill_block_a_standard`."""
    T_span = len(level_grid)
    row_ids = np.arange(1, T_span)
    per_row = np.maximum(0, np.minimum(l_max, row_ids) - l_min + 1)
    rows = np.repeat(row_ids, per_row)
    starts = np.repeat(np.cumsum(per_row) - per_row, per_row)
    cols = np.arange(len(rows))
    src = rows - (l_min + cols - starts)
    ok = src >= 0
    _put(Z_g, rows[ok], cols[ok], level_grid[src[ok]])


def _fill_block_b_collapse_py(
    Z_g: np.ndarray, diff_grid: np.ndarray, T_span: int, n_cols_diff: int, dlag: int
) -> None:
    """Do the same as :func:`pyxtabond2.kernels.instruments._fill_block_b_collapse`."""
    rows = np.arange(max(1, dlag), T_span)
    _put(Z_g, T_span + rows, n_cols_diff, diff_grid[rows - dlag])


def _fill_block_b_standard_py(
    Z_g: np.ndarray, diff_grid: np.ndarray, T_span: int, n_cols_diff: int, dlag: int
) -> None:
    """Do the same as :func:`pyxtabond2.kernels.instruments._fill_block_b_standard`."""
    rows = np.arange(max(1, dlag), T_span)
    _put(Z_g, T_span + rows, n_cols_diff + rows - 1, diff_grid[rows - dlag])


def _fill_iv_diff_py(z_diff: np.ndarray, diff_grid: np.ndarray) -> None:
    """Do the same as :func:`pyxtabond2.kernels.instruments._fill_iv_diff`."""
    src = diff_grid[1 : len(z_diff)]
    ok = ~np.isnan(src)
    z_diff[1:][ok] = src[ok]


def _fill_iv_level_py(z_level: np.ndarray, level_grid: np.ndarray) -> None:
    """Do the same as :func:`pyxtabond2.kernels.instruments._fill_iv_level`."""
    src = level_grid[1 : len(z_level)]
    ok = ~np.isnan(src)
    z_level[1:][ok] = src[ok]


def gmm_panel_py(
    Z: np.ndarray,
    level_grids: np.ndarray,
    diff_grids: np.ndarray,
    l_min: int,
    l_max: int,
    collapse: bool,
    n_cols_diff: int,
    dlag: int,
    fill_diff: bool = True,
    fill_level: bool = True,
) -> None:
    """Do the same as :func:`pyxtabond2.kernels.instruments.gmm_panel`."""
    n_units, T_span = level_grids.shape
    fill_a = _fill_block_a_collapse_py if collapse else _fill_block_a_standard_py
    fill_b = _fill_block_b_collapse_py if collapse else _fill_block_b_standard_py
    for g in range(n_units):
        Z_g = Z[g * 2 * T_span : (g + 1) * 2 * T_span]
        if fill_diff:
            fill_a(Z_g, level_grids[g], l_min, l_max)
        if fill_level:
            fill_b(Z_g, diff_grids[g], T_span, n_cols_diff, dlag)

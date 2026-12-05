"""Numba kernels filling the GMM-style and IV-style instrument blocks of one group.

Each kernel writes into a zero-initialised block in place. A group's rows are laid out on its
calendar grid of length ``T_span``: rows ``0..T_span-1`` are the transformed (difference)
equation, rows ``T_span..2*T_span-1`` the levels equation of system GMM. Row 0 of each equation
is never filled (no transformed value exists for the first period). Missing sources (NaN) leave
the cell at zero, as Stata does.
"""

from __future__ import annotations

import numpy as np

from ._jit import njit, pjit, prange

#: Always ``True`` since Numba is required (A.3.3); kept because 0.0.4 exposed it in
#: ``pyxtabond2.gmm_builder``.
_HAS_NUMBA = True


@njit
def _fill_block_a_collapse(Z_g: np.ndarray, level_grid: np.ndarray, l_min: int, l_max: int) -> None:
    """Fill the collapsed GMM instruments of the transformed equation (one column per lag).

    Stata: xtabond2.mata:1284-1305 (``_MakeGMMinsts``, ``collapse``).

    Parameters
    ----------
    Z_g : ndarray of float64, shape (rows, cols)
        The group's instrument block, written in place from column 0.
    level_grid : ndarray of float64, shape (T_span,)
        The base variable in levels on the group's calendar grid.
    l_min, l_max : int
        The lag limits.
    """
    T_span = len(level_grid)
    for col_idx, lag in enumerate(range(l_min, l_max + 1)):
        for row_idx in range(1, T_span):
            t_source_idx = row_idx - lag
            if t_source_idx >= 0:
                v = level_grid[t_source_idx]
                if not np.isnan(v):
                    Z_g[row_idx, col_idx] = v


@njit
def _fill_block_a_standard(Z_g: np.ndarray, level_grid: np.ndarray, l_min: int, l_max: int) -> None:
    """Fill the uncollapsed GMM instruments of the transformed equation.

    One column per lag and period.

    Stata: xtabond2.mata:1284-1305 (``_MakeGMMinsts``).

    Parameters
    ----------
    Z_g : ndarray of float64, shape (rows, cols)
        The group's instrument block, written in place from column 0.
    level_grid : ndarray of float64, shape (T_span,)
        The base variable in levels on the group's calendar grid.
    l_min, l_max : int
        The lag limits; the deepest lag is capped at the row index.
    """
    T_span = len(level_grid)
    col_idx = 0
    for row_idx in range(1, T_span):
        actual_l_max = min(l_max, row_idx)
        for lag in range(l_min, actual_l_max + 1):
            t_source_idx = row_idx - lag
            if t_source_idx >= 0:
                v = level_grid[t_source_idx]
                if not np.isnan(v):
                    Z_g[row_idx, col_idx] = v
            col_idx += 1


@njit
def _fill_block_b_collapse(
    Z_g: np.ndarray, diff_grid: np.ndarray, T_span: int, n_cols_diff: int, dlag: int
) -> None:
    """Fill the collapsed differenced instruments of the levels equation (one column).

    Stata: xtabond2.mata:1306-1336 (``_MakeGMMinsts``, levels equation, ``collapse``).

    Parameters
    ----------
    Z_g : ndarray of float64, shape (2 * T_span, cols)
        The group's instrument block, written in place at column ``n_cols_diff``.
    diff_grid : ndarray of float64, shape (T_span,)
        The differenced base variable on the group's calendar grid.
    T_span : int
        The length of the calendar grid.
    n_cols_diff : int
        The number of columns already used by the transformed equation.
    dlag : int
        The lag of the differenced instrument.
    """
    col_idx = n_cols_diff
    for row_idx in range(1, T_span):
        z_row = T_span + row_idx
        t_source_idx = row_idx - dlag
        if t_source_idx >= 0:
            v = diff_grid[t_source_idx]
            if not np.isnan(v):
                Z_g[z_row, col_idx] = v


@njit
def _fill_block_b_standard(
    Z_g: np.ndarray, diff_grid: np.ndarray, T_span: int, n_cols_diff: int, dlag: int
) -> None:
    """Fill the uncollapsed differenced instruments of the levels equation.

    One column per period.

    Stata: xtabond2.mata:1306-1336 (``_MakeGMMinsts``, levels equation).

    Parameters
    ----------
    Z_g : ndarray of float64, shape (2 * T_span, cols)
        The group's instrument block, written in place from column ``n_cols_diff``.
    diff_grid : ndarray of float64, shape (T_span,)
        The differenced base variable on the group's calendar grid.
    T_span : int
        The length of the calendar grid.
    n_cols_diff : int
        The number of columns already used by the transformed equation.
    dlag : int
        The lag of the differenced instrument.
    """
    col_idx = n_cols_diff
    for row_idx in range(1, T_span):
        z_row = T_span + row_idx
        t_source_idx = row_idx - dlag
        if t_source_idx >= 0:
            v = diff_grid[t_source_idx]
            if not np.isnan(v):
                Z_g[z_row, col_idx] = v
        col_idx += 1


@njit
def _fill_iv_diff(z_diff: np.ndarray, diff_grid: np.ndarray) -> None:
    """Copy an IV-style instrument into the transformed equation, rows 1 onwards.

    Stata: xtabond2.mata:1081-1084 (``_MakeIVinsts``, transformed equation).

    Parameters
    ----------
    z_diff : ndarray of float64, shape (T_span,)
        The instrument column of the transformed equation, written in place.
    diff_grid : ndarray of float64, shape (T_span,)
        The transformed instrument on the group's calendar grid.
    """
    for row_idx in range(1, len(z_diff)):
        v = diff_grid[row_idx]
        if not np.isnan(v):
            z_diff[row_idx] = v


@njit
def _fill_iv_level(z_level: np.ndarray, level_grid: np.ndarray) -> None:
    """Copy an IV-style instrument into the levels equation, rows 1 onwards.

    Stata: xtabond2.mata:1085-1086 (``_MakeIVinsts``, levels equation).

    Parameters
    ----------
    z_level : ndarray of float64, shape (T_span,)
        The instrument column of the levels equation, written in place.
    level_grid : ndarray of float64, shape (T_span,)
        The instrument in levels on the group's calendar grid.
    """
    for row_idx in range(1, len(z_level)):
        v = level_grid[row_idx]
        if not np.isnan(v):
            z_level[row_idx] = v


@pjit
def gmm_panel(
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
    """Fill the GMM instruments of one variable for every unit, in place.

    Unit g owns rows ``g * 2 * T_span`` to ``(g + 1) * 2 * T_span`` of ``Z``; its block is
    filled as the four ``_fill_block_*`` kernels fill one group's block. ``Z`` may be a column
    slice of the whole instrument matrix (F.2): only the equations asked for are written.

    Stata: xtabond2.mata:1284-1336 (``_MakeGMMinsts``).

    Parameters
    ----------
    Z : ndarray of float64, shape (n_units * 2 * T_span, cols)
        Zero-initialised instruments of the variable, written in place.
    level_grids, diff_grids : ndarray of float64, shape (n_units, T_span)
        The variable in levels and differenced, on every unit's calendar grid.
    l_min, l_max : int
        The lag limits.
    collapse : bool
        One column per lag instead of one per lag and period.
    n_cols_diff : int
        The column where the levels equation's instruments start (the number of columns of the
        transformed equation, or 0 when ``fill_diff`` is false).
    dlag : int
        The lag of the differenced instrument of the levels equation.
    fill_diff, fill_level : bool
        Write the transformed equation's instruments, the levels equation's.
    """
    n_units, T_span = level_grids.shape
    for g in prange(n_units):
        Z_g = Z[g * 2 * T_span : (g + 1) * 2 * T_span]
        if collapse:
            if fill_diff:
                _fill_block_a_collapse(Z_g, level_grids[g], l_min, l_max)
            if fill_level:
                _fill_block_b_collapse(Z_g, diff_grids[g], T_span, n_cols_diff, dlag)
        else:
            if fill_diff:
                _fill_block_a_standard(Z_g, level_grids[g], l_min, l_max)
            if fill_level:
                _fill_block_b_standard(Z_g, diff_grids[g], T_span, n_cols_diff, dlag)

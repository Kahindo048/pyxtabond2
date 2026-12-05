"""GMM-style and IV-style instrument blocks, one ``2 x T_span``-row block per unit.

Rows ``0..T_span-1`` of a unit's block are the transformed equation, rows
``T_span..2*T_span-1`` the levels equation (system GMM), both on the unit's calendar grid. The
blocks are stacked unit after unit; :mod:`~pyxtabond2.instruments.stack` then keeps the rows
that are observed. The values are copied by the Numba kernels of
:mod:`pyxtabond2.kernels.instruments`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from ..data.panel import Panel
from ..kernels.instruments import (
    _fill_block_a_collapse,
    _fill_block_a_standard,
    _fill_block_b_collapse,
    _fill_block_b_standard,
    _fill_iv_diff,
    _fill_iv_level,
)
from .styles import GMMStyle, IVStyle


def n_cols_diff_standard(T_span: int, l_min: int, l_max: int) -> int:
    """Count the uncollapsed GMM columns of the transformed equation."""
    # Stata: xtabond2.mata:1284-1305
    return sum(max(0, min(l_max, row) - l_min + 1) for row in range(1, T_span))


def missing_fod_error(var: str) -> ValueError:
    """Error for an IV-style variable whose FOD transform was not computed (0.0.4 message)."""
    return ValueError(
        f"Please calculate FOD_{var} using panel.get_fod('{var}') prior to estimation."
    )


def gmm_columns(T_span: int, lag: tuple, collapse: bool) -> tuple[int, int, int, int]:
    """``(l_min, l_max, n_cols_diff, n_cols_level)`` of one GMM-style variable."""
    l_min, l_max = lag
    if l_max is None:
        l_max = T_span - 1
    if collapse:
        return l_min, l_max, l_max - l_min + 1, 1
    return l_min, l_max, n_cols_diff_standard(T_span, l_min, l_max), T_span - 1


def gmm_instruments(
    panel: Panel,
    level: np.ndarray,
    diff: np.ndarray | None,
    lag: tuple = (2, None),
    collapse: bool = False,
) -> np.ndarray:
    """Arellano-Bond lag instruments of one variable, for both equations of system GMM.

    ``level`` is the variable, ``diff`` its first difference (``None``: differenced row to
    row here, see :meth:`Panel.diff_grid`). Columns: the transformed equation's lags of
    ``level``, then the levels equation's lagged differences.
    """
    # Stata: xtabond2.mata:1284-1336 (_MakeGMMinsts)
    T_span = panel.T_span
    l_min, l_max, n_cols_diff, n_cols_level = gmm_columns(T_span, lag, collapse)
    n_cols_total = n_cols_diff + n_cols_level
    dlag = l_min - 1

    blocks = []
    for rows in panel.units():
        Z_g = np.zeros((2 * T_span, n_cols_total), dtype=np.float64)
        level_grid = panel.grid(level, rows)
        diff_grid = panel.grid(diff, rows) if diff is not None else panel.diff_grid(level, rows)
        if collapse:
            _fill_block_a_collapse(Z_g, level_grid, l_min, l_max)
            _fill_block_b_collapse(Z_g, diff_grid, T_span, n_cols_diff, dlag)
        else:
            _fill_block_a_standard(Z_g, level_grid, l_min, l_max)
            _fill_block_b_standard(Z_g, diff_grid, T_span, n_cols_diff, dlag)
        blocks.append(Z_g)
    return np.vstack(blocks)


def iv_instruments(
    panel: Panel,
    level: np.ndarray | None,
    transformed: np.ndarray | None,
    *,
    include_in_diff: bool,
    include_in_level: bool,
    shift: int = 0,
) -> np.ndarray:
    """IV-style instrument of one variable: one column per equation it enters.

    ``level`` is ``None`` for the constant (1 in the levels equation, 0 in the transformed
    one). ``transformed`` is the variable in the transformed equation (``None``: differenced row
    to row here).
    """
    # Stata: xtabond2.mata:1081-1086 (_MakeIVinsts)
    n_cols = int(include_in_diff) + int(include_in_level)
    if n_cols == 0:
        raise ValueError(
            "The instrument must be included in at least one equation (diff or level)."
        )
    T_span = panel.T_span
    blocks = []
    for rows in panel.units():
        Z_g = np.zeros((2 * T_span, n_cols), dtype=np.float64)
        col_idx = 0
        if include_in_diff:
            z_diff = np.zeros(T_span, dtype=np.float64)
            if level is not None:
                if transformed is not None:
                    diff_grid = panel.grid(transformed, rows, shift)
                else:
                    diff_grid = panel.diff_grid(level, rows)
                _fill_iv_diff(z_diff, diff_grid)
            Z_g[:T_span, col_idx] = z_diff
            col_idx += 1
        if include_in_level:
            z_level = np.zeros(T_span, dtype=np.float64)
            if level is None:
                z_level[:] = 1.0
            else:
                _fill_iv_level(z_level, panel.grid(level, rows))
            Z_g[T_span:, col_idx] = z_level
        blocks.append(Z_g)
    return np.vstack(blocks)


def instrument_matrix(
    panel: Panel,
    columns: Mapping[str, np.ndarray],
    gmm_styles: Sequence[GMMStyle],
    iv_styles: Sequence[IVStyle],
    *,
    system: bool,
    orthogonal: bool,
) -> np.ndarray:
    """Full instrument matrix Z on every unit's ``2 x T_span`` grid, columns in xtabond2 order.

    GMM-style groups first (each variable's columns, cut to the equations the group enters),
    then IV-style groups, then the constant of the levels equation (system GMM, unless the
    user lists ``_cons`` among the IV variables). ``columns`` holds every variable with its
    ``D_`` (and ``FOD_`` when ``orthogonal``) transform.
    """
    # Stata: xtabond2.mata:225-300 (instrument blocks in the order of the options)
    T_span = panel.T_span
    Z_list = []
    for grp in gmm_styles:
        n_cols_level = 1 if grp.collapse else (T_span - 1)
        for gvar in grp.variables:
            Z_full = gmm_instruments(
                panel, columns[gvar], columns.get(f"D_{gvar}"), grp.lag, grp.collapse
            )
            if not system or grp.equation == "diff":
                Z_list.append(Z_full[:, :-n_cols_level])
            elif grp.equation == "level":
                Z_list.append(Z_full[:, -n_cols_level:])
            else:
                Z_list.append(Z_full)

    trans_prefix = "FOD_" if orthogonal else "D_"
    iv_vars = [v for grp in iv_styles for v in grp.variables]
    for igrp in iv_styles:
        include_diff = igrp.equation in ("both", "diff")
        include_lvl = system and igrp.equation in ("both", "level")
        for ivar in igrp.variables:
            transformed = columns.get(trans_prefix + ivar)
            if include_diff and ivar != "_cons" and transformed is None and orthogonal:
                raise missing_fod_error(ivar)
            Z_iv = iv_instruments(
                panel,
                None if ivar == "_cons" else columns[ivar],
                transformed,
                include_in_diff=include_diff,
                include_in_level=include_lvl,
                # Stata: xtabond2.mata:1409 (the deviation of period t is row t+1)
                shift=1 if orthogonal else 0,
            )
            # In system GMM an iv() variable entering both equations is one column.
            if include_lvl and include_diff and Z_iv.shape[1] > 1:
                Z_iv = np.sum(Z_iv, axis=1, keepdims=True)
            Z_list.append(Z_iv)

    if "_cons" not in iv_vars and system:
        Z_list.append(
            iv_instruments(panel, None, None, include_in_diff=False, include_in_level=True)
        )
    return np.hstack(Z_list)

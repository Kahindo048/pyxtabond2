"""The stacked GMM system: y, X and Z of the observed rows, unit after unit.

For each unit, the transformed-equation rows, then (system GMM) the levels-equation rows, in
calendar order (the estimation then drops rows with a missing value and all-zero instrument
columns). With ``orthogonal`` the deviation of period t is the transformed equation's row t+1,
as in Stata (``xtabond2.mata:1409``), gap or not: its ``gmm()`` lags count from t+1.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from ..data.panel import Panel
from .builder import ZColumns
from .styles import IVStyle


@dataclass(frozen=True)
class GMMSystem:
    """Stacked system and its row labels.

    ``t_index`` is the row's period on the calendar grid, offset by ``T_span`` for the levels
    equation. ``y_lvl`` / ``X_lvl`` (one dense ``T_span``-row array per unit) are built only
    for ``orthogonal``, whose AR test re-differences the levels residuals; empty otherwise.
    ``z_rows`` given, ``Z`` is the instruments' grid and row i of the system is its row
    ``z_rows[i]``: the fit copies the rows it keeps once, instead of a stacked copy first (F.2).
    """

    y: np.ndarray
    X: np.ndarray
    Z: np.ndarray
    group_ids: np.ndarray
    is_level: np.ndarray
    t_index: np.ndarray
    cluster_ids: np.ndarray | None
    y_lvl: list
    X_lvl: list
    T_span: int
    z_columns: ZColumns | None = None
    z_rows: np.ndarray | None = None


def _observed(
    columns: Mapping[str, np.ndarray],
    iv_styles: Sequence[IVStyle],
    base: np.ndarray,
    equations: tuple[str, ...],
    prefix: str,
) -> np.ndarray:
    """Restrict ``base`` to the rows where every iv() variable of these equations is observed.

    A missing iv() variable drops the whole equation row (xtabond2.mata:260, rowmissing(Z_IV));
    a missing gmm() source only zeroes its own cell (done in the instrument kernels).
    """
    mask = base.copy()
    for iv_grp in iv_styles:
        if iv_grp.equation in equations:
            for ivar in iv_grp.variables:
                mask &= ~np.isnan(columns[prefix + ivar])
    return mask


def _regressors(
    columns: Mapping[str, np.ndarray], names: Sequence[str], rows: np.ndarray, const: float | None
) -> np.ndarray:
    """Regressors of the stacked rows, then the constant column (``None``: no constant)."""
    cols = [columns[x][rows] for x in names]
    if const is not None:
        cols.append(np.full(len(rows), const))
    return np.column_stack(cols) if cols else np.zeros((len(rows), 0))


def build_system(
    *,
    panel: Panel,
    Z_full: np.ndarray,
    columns: Mapping[str, np.ndarray],
    dep_var: str,
    x_vars: Sequence[str],
    iv_styles: Sequence[IVStyle],
    system: bool,
    orthogonal: bool,
    unit_labels: np.ndarray,
    cluster_codes: np.ndarray | None,
    z_columns: ZColumns | None = None,
    touse: np.ndarray | None = None,
) -> GMMSystem:
    """Stack the observed rows of every unit (``unit_labels``: the panel id of each row).

    One pass of index arithmetic over all rows (F.2.2): each unit's transformed-equation rows,
    then its levels-equation rows, are taken from the columns and from Z's grid by position.
    A unit can miss whole periods: rows are placed on Z's grid by their period, never by
    position in the unit. ``touse`` (Stata's ``if``, one flag per panel row) keeps the rows
    whose source row it flags, in both equations (``xtabond2.mata:249``).
    """
    # Stata: xtabond2.mata:225-300 (touse: rows with the equation's IV variables observed)
    T_span = panel.T_span
    trans_prefix = "FOD_" if orthogonal else "D_"
    time = panel.time
    unit = np.repeat(np.arange(panel.n_units, dtype=np.int64), np.diff(panel.offsets))
    shift = 1 if orthogonal else 0

    # Source rows of the transformed equation: a first difference needs t >= 1; the deviation
    # of period t sits at t+1, which must lie on the grid.
    base_diff = (time + 1 < T_span) if orthogonal else (time >= 1)
    base_level = time >= 1
    if touse is not None:
        base_diff = base_diff & touse
        base_level = base_level & touse
    d_rows = np.flatnonzero(
        _observed(columns, iv_styles, base_diff, ("both", "diff"), trans_prefix)
    )
    d_grid = unit[d_rows] * 2 * T_span + time[d_rows] + shift
    const_diff = 0.0 if system else None
    y_parts = [columns[trans_prefix + dep_var][d_rows]]
    X_parts = [_regressors(columns, [trans_prefix + x for x in x_vars], d_rows, const_diff)]
    t_parts = [time[d_rows] + shift]
    if system:
        mask_level = _observed(columns, iv_styles, base_level, ("both", "level"), "")
        l_rows = np.flatnonzero(mask_level)
        l_grid = unit[l_rows] * 2 * T_span + T_span + time[l_rows]
        y_parts.append(columns[dep_var][l_rows])
        X_parts.append(_regressors(columns, x_vars, l_rows, 1.0))
        t_parts.append(time[l_rows] + T_span)
    else:
        l_rows = np.zeros(0, dtype=np.int64)
        l_grid = l_rows
    # Unit after unit, the transformed equation before the levels one, rows in time order.
    n_d = len(d_rows)
    is_level = np.r_[np.zeros(n_d, dtype=bool), np.ones(len(l_rows), dtype=bool)]
    rows = np.r_[d_rows, l_rows]
    perm = np.argsort(unit[rows] * 2 + is_level, kind="stable")
    rows = rows[perm]

    group_ids = unit_labels[rows]
    if group_ids.dtype == object:  # as np.array() of the labels, the 0.0.4 construction
        group_ids = np.array(group_ids.tolist())
    y_lvl: list = []
    X_lvl: list = []
    if orthogonal:
        # The AR test re-differences the levels residuals (Mata's Y0, X0: every row).
        Y_grid = np.full((panel.n_units, T_span), np.nan)
        Y_grid[unit, time] = columns[dep_var]
        X_grid = np.full((panel.n_units, T_span, len(x_vars)), np.nan)
        for j, x in enumerate(x_vars):
            X_grid[unit, time, j] = columns[x]
        y_lvl = [Y_grid[g].reshape(-1, 1).copy() for g in range(panel.n_units)]
        X_lvl = [X_grid[g].copy() for g in range(panel.n_units)]

    return GMMSystem(
        y=np.concatenate(y_parts)[perm].reshape(-1, 1),
        X=np.concatenate(X_parts)[perm],
        Z=Z_full,
        group_ids=group_ids,
        is_level=is_level[perm],
        t_index=np.concatenate(t_parts)[perm],
        cluster_ids=cluster_codes[rows] if cluster_codes is not None else None,
        y_lvl=y_lvl,
        X_lvl=X_lvl,
        T_span=T_span,
        z_columns=z_columns,
        z_rows=np.r_[d_grid, l_grid][perm].astype(np.int64),
    )

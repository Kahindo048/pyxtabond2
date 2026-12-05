"""GMM-style and IV-style instrument blocks, one ``2 x T_span``-row block per unit.

Rows ``0..T_span-1`` of a unit's block are the transformed equation, rows
``T_span..2*T_span-1`` the levels equation (system GMM), both on the unit's calendar grid. The
blocks are stacked unit after unit; :mod:`~pyxtabond2.instruments.stack` then keeps the rows
that are observed. The values are copied from every unit's calendar grid at once
(:meth:`Panel.grids`), by the Numba kernel :func:`~pyxtabond2.kernels.instruments.gmm_panel`
for the GMM-style blocks (F.3.4).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial

import numpy as np

from ..data.panel import Panel
from ..kernels.instruments import gmm_panel
from .styles import GMMStyle, IVStyle


@dataclass(frozen=True)
class ZColumns:
    """The instrument subsets of the difference-in-Hansen tests, as Mata forms them.

    ``names[i]`` is the i-th test, in the order of Stata's ``e(diffsargan)``: "GMM instruments
    for levels" (system GMM with ``gmm()`` options), every ``gmm()`` option, then every ``iv()``
    option, each in the order given. ``exclude[i, c]`` tells whether that test drops column c
    of Z.
    """

    names: tuple[str, ...]
    exclude: np.ndarray


@dataclass
class _GMMLayout:
    """Where one ``gmm()`` option's columns sit among Mata's GMM instruments.

    ``index[c]`` is the 0-based position of the option's c-th column (in the order of Z) among
    the columns Mata writes for the option, -1 for a column Mata does not make (always zero).
    ``budget`` is Mata's ``NumInsts`` (``_GMMinstPerBaseVar``), ``written`` the number of
    columns ``_MakeGMMinsts`` writes, ``levels_budget`` the part of ``budget`` kept by the
    test of the levels instruments (None: none of it).
    """

    index: list[np.ndarray]
    budget: int
    written: int
    levels_budget: int | None


def _diff_index(
    T_span: int, l_min: int, l_max: int, collapse: bool, v: int, n_vars: int
) -> tuple[np.ndarray, int]:
    """Mata's position of each transformed-equation column of variable ``v`` (0-based)."""
    # Stata: xtabond2.mata:1284-1305 (lag outer, then base period, then variable)
    l_top = min(l_max, T_span - 1)
    if collapse:
        return np.array(
            [(lag - l_min) * n_vars + v if lag <= l_top else -1 for lag in range(l_min, l_max + 1)],
            dtype=np.int64,
        ), max(0, l_top - l_min + 1) * n_vars
    first_row = {lag: max(lag, 1) for lag in range(l_min, l_top + 1)}
    offset, start = 0, {}
    for lag in range(l_min, l_top + 1):
        start[lag] = offset
        offset += (T_span - first_row[lag]) * n_vars
    out = [
        start[lag] + (row - first_row[lag]) * n_vars + v
        for row in range(1, T_span)
        for lag in range(l_min, min(l_max, row) + 1)
    ]
    return np.array(out, dtype=np.int64), offset


def _level_index(T_span: int, first: int, v: int, n_vars: int, collapse: bool) -> np.ndarray:
    """Mata's position of each levels-equation column of variable ``v``, from row ``first``."""
    if collapse:
        return np.array([v], dtype=np.int64)
    rows = np.arange(1, T_span)
    return np.where(rows >= first, (rows - first) * n_vars + v, -1).astype(np.int64)


def _gmm_layout(grp: GMMStyle, T_span: int, system: bool) -> _GMMLayout:
    """Mata's column layout of one ``gmm()`` option (see :class:`_GMMLayout`)."""
    # Stata: xtabond2.mata:1225-1251 (_GMMinstPerBaseVar), 1284-1336 (_MakeGMMinsts)
    l_min, l_max, _, _ = gmm_columns(T_span, grp.lag, grp.collapse)
    n_vars = len(grp.variables)
    equation = grp.equation if system else "diff"
    if equation == "level":
        # The levels instruments of 0.0.4's eq(level) are Mata's eq(level) lag(l_min-1 l_min-1).
        dlag = l_min - 1
        index = [_level_index(T_span, dlag + 1, v, n_vars, grp.collapse) for v in range(n_vars)]
        n = n_vars if grp.collapse else max(0, T_span - 1 - dlag) * n_vars
        return _GMMLayout(index, n, n, None)
    index, n_diff = [], 0
    for v in range(n_vars):
        idx, n_diff = _diff_index(T_span, l_min, l_max, grp.collapse, v, n_vars)
        index.append(idx)
    if equation == "diff":
        return _GMMLayout(index, n_diff, n_diff, n_diff if system else None)
    # Extra levels instruments of system GMM: Mata budgets T per variable (1 if collapsed) and
    # writes them from lag l_min - 1, one period fewer per lag of depth.
    lag0 = l_min - 1 if l_min > 0 else 0
    if grp.collapse:
        budget_extra = written_extra = n_vars
    else:
        budget_extra, written_extra = T_span * n_vars, (T_span - lag0) * n_vars
    for v in range(n_vars):
        lvl = _level_index(T_span, lag0, v, n_vars, grp.collapse)
        index[v] = np.concatenate([index[v], np.where(lvl >= 0, lvl + n_diff, -1)])
    return _GMMLayout(index, n_diff + budget_extra, n_diff + written_extra, n_diff)


def _diff_sargan_subsets(
    layouts: list[_GMMLayout],
    gmm_cols: list[list[np.ndarray]],
    iv_cols: list[np.ndarray],
    names_gmm: list[str],
    names_iv: list[str],
    n_cols: int,
    *,
    system: bool,
) -> ZColumns:
    """Build the column subsets of Mata's difference-in-Hansen tests.

    Mata excludes, for each ``gmm()`` option, the window of ``budget`` columns that starts
    after the budgets of the options before it, but writes only ``written`` columns per
    option: when an option writes fewer columns than it budgets (uncollapsed system GMM), the
    windows of the next options shift onto the neighbouring columns. Reproduced as is.
    """
    # Stata: xtabond2.mata:224-243 (InstOptInd), 1065-1090 (_MakeIVinsts)
    pos = np.full(n_cols, -1, dtype=np.int64)
    windows = []
    budget_start = written_start = 0
    # Mata's list of gmm() options is in reverse order of the command line.
    for k in reversed(range(len(layouts))):
        lay = layouts[k]
        for cols, idx in zip(gmm_cols[k], lay.index, strict=True):
            live = idx >= 0
            pos[cols[live]] = written_start + idx[live]
        windows.append((k, budget_start, budget_start + lay.budget))
        budget_start += lay.budget
        written_start += lay.written
    is_gmm = np.zeros(n_cols, dtype=bool)
    for cols_k in gmm_cols:
        for cols in cols_k:
            is_gmm[cols] = True
    levels_keep = np.zeros(n_cols, dtype=bool)
    budget_start = 0
    for k in reversed(range(len(layouts))):
        lay = layouts[k]
        if lay.levels_budget:
            levels_keep |= (pos >= budget_start) & (pos < budget_start + lay.levels_budget)
        budget_start += lay.budget
    names, rows = [], []
    if system and layouts:
        names.append("GMM instruments for levels")
        rows.append(is_gmm & ~levels_keep)
    by_option = {k: (pos >= a) & (pos < b) for k, a, b in windows}
    for k, name in enumerate(names_gmm):
        names.append(name)
        rows.append(by_option[k])
    for cols, name in zip(iv_cols, names_iv, strict=True):
        mask = np.zeros(n_cols, dtype=bool)
        mask[cols] = True
        names.append(name)
        rows.append(mask)
    exclude = np.array(rows, dtype=bool).reshape(len(rows), n_cols)
    return ZColumns(tuple(names), exclude)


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
    _, _, n_cols_diff, n_cols_level = gmm_columns(panel.T_span, lag, collapse)
    Z = np.zeros((panel.n_units * 2 * panel.T_span, n_cols_diff + n_cols_level), dtype=np.float64)
    _fill_gmm(Z, panel, level, diff, lag, collapse, fill_diff=True, fill_level=True)
    return Z


def _gmm_width(T_span: int, lag: tuple, collapse: bool, fill_diff: bool, fill_level: bool) -> int:
    _, _, n_cols_diff, n_cols_level = gmm_columns(T_span, lag, collapse)
    return n_cols_diff * fill_diff + n_cols_level * fill_level


def _fill_gmm(
    Z: np.ndarray,
    panel: Panel,
    level: np.ndarray,
    diff: np.ndarray | None,
    lag: tuple,
    collapse: bool,
    *,
    fill_diff: bool,
    fill_level: bool,
) -> None:
    """Write the GMM instruments of one variable into the zero columns ``Z``, in place.

    Only the equations asked for are written, side by side (see :func:`gmm_instruments`).
    """
    l_min, l_max, n_cols_diff, _ = gmm_columns(panel.T_span, lag, collapse)
    level_grids = panel.grids(level)
    if not fill_level:
        diff_grids = level_grids  # not read
    elif diff is not None:
        diff_grids = panel.grids(diff)
    else:
        diff_grids = panel.diff_grids(level)
    level_col = n_cols_diff if fill_diff else 0
    gmm_panel(
        Z,
        level_grids,
        diff_grids,
        l_min,
        l_max,
        collapse,
        level_col,
        l_min - 1,
        fill_diff,
        fill_level,
    )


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
    Z = np.zeros((panel.n_units, 2 * T_span, n_cols), dtype=np.float64)
    col_idx = 0
    # Row 0 of each equation stays zero, and so does a missing value (_fill_iv_diff/_level).
    if include_in_diff:
        if level is not None:
            if transformed is not None:
                grids = panel.grids(transformed, shift)
            else:
                grids = panel.diff_grids(level)
            Z[:, 1:T_span, col_idx] = np.where(np.isnan(grids[:, 1:]), 0.0, grids[:, 1:])
        col_idx += 1
    if include_in_level:
        if level is None:
            Z[:, T_span:, col_idx] = 1.0
        else:
            grids = panel.grids(level)
            Z[:, T_span + 1 :, col_idx] = np.where(np.isnan(grids[:, 1:]), 0.0, grids[:, 1:])
    return Z.reshape(panel.n_units * 2 * T_span, n_cols)


def instrument_matrix(
    panel: Panel,
    columns: Mapping[str, np.ndarray],
    gmm_styles: Sequence[GMMStyle],
    iv_styles: Sequence[IVStyle],
    *,
    system: bool,
    orthogonal: bool,
) -> tuple[np.ndarray, ZColumns]:
    """Full instrument matrix Z on every unit's ``2 x T_span`` grid, and its Hansen-test subsets.

    GMM-style groups first (each variable's columns, cut to the equations the group enters),
    then IV-style groups, then the constant of the levels equation (system GMM, unless the
    user lists ``_cons`` among the IV variables). ``columns`` holds every variable with its
    ``D_`` (and ``FOD_`` when ``orthogonal``) transform.
    """
    # Stata: xtabond2.mata:225-300 (instrument blocks in the order of the options)
    # Z is allocated once and every block written in its own columns (F.2): no copy of Z.
    T_span = panel.T_span
    jobs: list[tuple[int, Callable[[np.ndarray], None]]] = []
    n_cols = 0
    layouts: list[_GMMLayout] = []
    gmm_cols: list[list[np.ndarray]] = []
    iv_cols: list[np.ndarray] = []
    names_gmm: list[str] = []
    names_iv: list[str] = []

    def add(width: int, fill: Callable[[np.ndarray], None]) -> np.ndarray:
        nonlocal n_cols
        jobs.append((width, fill))
        cols = np.arange(n_cols, n_cols + width)
        n_cols += width
        return cols

    for grp in gmm_styles:
        names_gmm.append(f"gmm({' '.join(grp.variables)})")
        layouts.append(_gmm_layout(grp, T_span, system))
        fill_diff = not system or grp.equation != "level"
        fill_level = system and grp.equation != "diff"
        width = _gmm_width(T_span, grp.lag, grp.collapse, fill_diff, fill_level)
        fill_var = partial(
            _fill_gmm,
            panel=panel,
            lag=grp.lag,
            collapse=grp.collapse,
            fill_diff=fill_diff,
            fill_level=fill_level,
        )
        var_cols = [
            add(width, partial(fill_var, level=columns[gvar], diff=columns.get(f"D_{gvar}")))
            for gvar in grp.variables
        ]
        gmm_cols.append(var_cols)

    trans_prefix = "FOD_" if orthogonal else "D_"
    iv_vars = [v for grp in iv_styles for v in grp.variables]
    for igrp in iv_styles:
        include_diff = igrp.equation in ("both", "diff")
        include_lvl = system and igrp.equation in ("both", "level")
        names_iv.append(f"iv({' '.join(igrp.variables)})")
        fill_iv = partial(
            _fill_iv,
            panel=panel,
            columns=columns,
            include_diff=include_diff,
            include_lvl=include_lvl,
            orthogonal=orthogonal,
        )
        # In system GMM an iv() variable entering both equations is one column.
        grp_cols = [
            add(1, partial(fill_iv, ivar=ivar, transformed=columns.get(trans_prefix + ivar)))
            for ivar in igrp.variables
        ]
        iv_cols.append(np.concatenate(grp_cols))

    if "_cons" not in iv_vars and system:
        add(
            1,
            partial(
                _fill_iv,
                panel=panel,
                columns=columns,
                ivar="_cons",
                transformed=None,
                include_diff=False,
                include_lvl=True,
                orthogonal=orthogonal,
            ),
        )
    cols = _diff_sargan_subsets(
        layouts, gmm_cols, iv_cols, names_gmm, names_iv, n_cols, system=system
    )
    Z = np.zeros((panel.n_units * 2 * T_span, n_cols), dtype=np.float64)
    start = 0
    for width, fill in jobs:
        fill(Z[:, start : start + width])
        start += width
    return Z, cols


def _fill_iv(
    Z: np.ndarray,
    *,
    panel: Panel,
    columns: Mapping[str, np.ndarray],
    ivar: str,
    transformed: np.ndarray | None,
    include_diff: bool,
    include_lvl: bool,
    orthogonal: bool,
) -> None:
    """Write the IV-style instrument of one variable into its column ``Z``, in place."""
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
    if Z_iv.shape[1] > 1:
        Z_iv = np.sum(Z_iv, axis=1, keepdims=True)
    Z[:] = Z_iv

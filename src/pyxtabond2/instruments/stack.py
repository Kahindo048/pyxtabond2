"""The stacked GMM system: y, X and Z of the observed rows, unit after unit.

For each unit, the transformed-equation rows, then (system GMM) the levels-equation rows, in
calendar order; rows are those of 0.0.4, in the same order (the engine then drops rows with a
missing value and all-zero instrument columns).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from ..data.panel import Panel
from ..data.transforms import scatter_to_grid
from .styles import IVStyle


@dataclass(frozen=True)
class GMMSystem:
    """Stacked system and its row labels.

    ``t_index`` is the row's period on the calendar grid, offset by ``T_span`` for the levels
    equation. ``y_lvl`` / ``X_lvl`` (one dense ``T_span``-row array per unit) are built only
    for ``orthogonal``, whose AR test re-differences the levels residuals; empty otherwise.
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


def build_system(  # noqa: C901, PLR0912, PLR0915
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
) -> GMMSystem:
    """Stack the observed rows of every unit (``unit_labels``: the panel id of each row)."""
    # Stata: xtabond2.mata:225-300 (touse: rows with the equation's IV variables observed)
    T_span = panel.T_span
    trans_prefix = "FOD_" if orthogonal else "D_"
    dep_trans = trans_prefix + dep_var
    n_x = len(x_vars)
    time_off = panel.time

    Y_stacked, X_stacked, Z_stacked = [], [], []
    Y_lvl_list: list = []
    X_lvl_list: list = []
    group_ids_list: list = []
    is_level_list: list = []
    t_idx_list: list = []
    cluster_ids_list: list | None = [] if cluster_codes is not None else None

    for gi, sl in enumerate(panel.units()):
        g = unit_labels[sl.start]
        t_off_g = time_off[sl]

        # A unit can miss whole periods: rows are placed on Z's grid by their period
        # (t_off_g[mask]), never by position. A missing iv() variable drops the whole
        # equation row (xtabond2.mata:260, rowmissing(Z_IV)); a missing gmm() source only
        # zeroes its own cell (done in the instrument kernels).
        mask_diff = t_off_g >= 1
        for iv_grp in iv_styles:
            if iv_grp.equation in ("both", "diff"):
                for ivar in iv_grp.variables:
                    mask_diff &= ~np.isnan(columns[trans_prefix + ivar][sl])
        cluster_off_g = cluster_codes[sl] if cluster_codes is not None else None

        y_diff = columns[dep_trans][sl][mask_diff].reshape(-1, 1)
        t_diff = t_off_g[mask_diff]

        if orthogonal:
            if not system:
                y_lvl_g = scatter_to_grid(
                    columns[dep_var][sl][mask_diff], t_off_g[mask_diff], T_span
                ).reshape(-1, 1)
                X_lvl_g = (
                    np.column_stack(
                        [
                            scatter_to_grid(columns[x][sl][mask_diff], t_off_g[mask_diff], T_span)
                            for x in x_vars
                        ]
                    )
                    if n_x
                    else np.zeros((T_span, 0))
                )
            else:
                y_lvl_g = scatter_to_grid(columns[dep_var][sl], t_off_g, T_span).reshape(-1, 1)
                X_lvl_g = (
                    np.column_stack(
                        [scatter_to_grid(columns[x][sl], t_off_g, T_span) for x in x_vars]
                    )
                    if n_x
                    else np.zeros((T_span, 0))
                )
            Y_lvl_list.append(y_lvl_g)
            X_lvl_list.append(X_lvl_g)

        z_base = gi * 2 * T_span
        Z_block = Z_full[z_base : z_base + 2 * T_span]

        if system:
            n_d = int(np.sum(mask_diff))
            if n_x:
                X_diff = np.column_stack(
                    [columns[trans_prefix + x][sl][mask_diff] for x in x_vars] + [np.zeros(n_d)]
                )
            else:
                X_diff = np.zeros((n_d, 1))

            # Same rows as mask_diff, gated by the iv() variables of the levels equation.
            mask_level = t_off_g >= 1
            for iv_grp in iv_styles:
                if iv_grp.equation in ("both", "level"):
                    for ivar in iv_grp.variables:
                        mask_level &= ~np.isnan(columns[ivar][sl])
            y_level = columns[dep_var][sl][mask_level].reshape(-1, 1)
            n_l = int(np.sum(mask_level))
            if n_x:
                X_level = np.column_stack(
                    [columns[x][sl][mask_level] for x in x_vars] + [np.ones(n_l)]
                )
            else:
                X_level = np.ones((n_l, 1))
            t_level = t_off_g[mask_level]

            Z_g_diff = Z_block[:T_span][t_off_g[mask_diff]]
            Z_g_level = Z_block[T_span:][t_off_g[mask_level]]

            Y_stacked.append(np.vstack([y_diff, y_level]))
            X_stacked.append(np.vstack([X_diff, X_level]))
            Z_stacked.append(np.vstack([Z_g_diff, Z_g_level]))

            group_ids_list.extend([g] * (n_d + n_l))
            is_level_list.extend([False] * n_d + [True] * n_l)
            t_idx_list.extend(t_diff)
            t_idx_list.extend(t_level + T_span)
            if cluster_ids_list is not None:
                assert cluster_off_g is not None
                cluster_ids_list.extend(cluster_off_g[mask_diff])
                cluster_ids_list.extend(cluster_off_g[mask_level])
        else:
            X_diff = (
                np.column_stack([columns[trans_prefix + x][sl][mask_diff] for x in x_vars])
                if n_x
                else np.zeros((len(y_diff), 0))
            )
            Z_g_diff = Z_block[:T_span][t_off_g[mask_diff]]
            n_d = len(y_diff)
            Y_stacked.append(y_diff)
            X_stacked.append(X_diff)
            Z_stacked.append(Z_g_diff)
            group_ids_list.extend([g] * n_d)
            is_level_list.extend([False] * n_d)
            t_idx_list.extend(t_diff)
            if cluster_ids_list is not None:
                assert cluster_off_g is not None
                cluster_ids_list.extend(cluster_off_g[mask_diff])

    return GMMSystem(
        y=np.vstack(Y_stacked),
        X=np.vstack(X_stacked),
        Z=np.vstack(Z_stacked),
        group_ids=np.array(group_ids_list),
        is_level=np.array(is_level_list),
        t_index=np.array(t_idx_list),
        cluster_ids=np.array(cluster_ids_list) if cluster_ids_list is not None else None,
        y_lvl=Y_lvl_list,
        X_lvl=X_lvl_list,
        T_span=T_span,
    )

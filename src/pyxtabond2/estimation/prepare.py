"""From the sorted panel to the stacked GMM system of one model.

Stata's operators in the names are expanded to columns, the transformed variables computed
(first differences or forward orthogonal deviations), the instrument matrix built and the system
stacked. The ``PyXtabond2`` façade and the lag selection (``selection``) share this path.

``touse`` is Stata's ``if`` qualifier: a mask over the panel's rows. Mata applies it after the
transforms and the instruments, which still read every row of the units it keeps
(``xtabond2.mata:249-261``): a levels row is used when ``touse`` holds at its period, a
transformed row when it holds at the period of its source row.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .._errors import SpecificationError
from ..data.checks import check_variables
from ..data.operators import expand_names, ts_values
from ..data.panel import Panel, numeric_columns
from ..instruments.builder import instrument_matrix
from ..instruments.stack import GMMSystem, build_system
from ..instruments.styles import GMMStyle, IVStyle
from .spec import Xtabond2Spec

__all__ = ["Prepared", "prepare"]


@dataclass(frozen=True)
class Prepared:
    """A model ready to fit: its stacked system and its specification, operators expanded.

    ``x_names`` are the regressors' names in the results (``_cons`` last in system GMM).
    """

    system: GMMSystem
    spec: Xtabond2Spec
    x_names: list[str]
    T_span: int


def prepare(
    df_clean: pd.DataFrame,
    layout: Panel,
    spec: Xtabond2Spec,
    *,
    touse: np.ndarray | None = None,
) -> Prepared:
    """Build the stacked system of ``spec`` on ``df_clean`` (rows sorted by unit and period).

    ``df_clean`` gains the operator, constant and transformed columns (in place, as the 0.0.4
    fit did). ``touse``: rows of ``df_clean`` that may enter the estimation (Stata's ``if``).
    """
    t_min = df_clean.index.get_level_values(spec.time_col).min()
    t_max = df_clean.index.get_level_values(spec.time_col).max()
    T_span = t_max - t_min + 1

    # Stata's operators in names (L.y, L(1/2).y, D.x): columns computed by period, under
    # Stata's names; the model's attributes keep the names as typed.
    names = _resolve_operators(
        df_clean, layout, spec.dep_var, list(spec.x_vars), list(spec.gmm), list(spec.iv)
    )
    dep_var = names.dep_var
    x_vars, gmm_styles, iv_styles = names.x_vars, names.gmm_styles, names.iv_styles
    gmm_vars = [v for grp in gmm_styles for v in grp.variables]
    iv_vars = [v for grp in iv_styles for v in grp.variables]

    check_variables(
        df_clean, [dep_var, *x_vars, *gmm_vars, *iv_vars], sample_defining=[dep_var, *x_vars]
    )
    df_clean["_cons"] = 1.0
    df_clean["D__cons"] = 0.0
    if spec.orthogonal:
        df_clean["FOD__cons"] = 0.0

    trans_prefix = "FOD_" if spec.orthogonal else "D_"
    all_vars = {dep_var, *x_vars, *gmm_vars, *iv_vars}
    all_vars.discard("_cons")

    # Stata: xtabond2.mata:204 (Complete: dependent variable and regressors observed)
    regs = [dep_var] + [x for x in x_vars if x != "_cons"]
    complete = ~df_clean[regs].isna().any(axis=1).to_numpy() if spec.orthogonal else None

    def first_difference(v: str) -> np.ndarray:
        # 0.0.4's PanelData.get_first_difference, message included
        if v not in df_clean.columns:
            raise KeyError(f"The variable '{v}' does not exist in the panel.")
        return layout.diff(df_clean[v].to_numpy(dtype=np.float64, copy=False))

    for v in all_vars:
        if trans_prefix + v not in df_clean.columns:
            if complete is not None:
                df_clean[trans_prefix + v] = layout.fod(
                    df_clean[v].to_numpy(dtype=np.float64), complete
                )
            else:
                df_clean[trans_prefix + v] = first_difference(v)
        if "D_" + v not in df_clean.columns:
            df_clean["D_" + v] = first_difference(v)

    columns = numeric_columns(df_clean)
    Z_sys_full, z_columns = instrument_matrix(
        layout, columns, gmm_styles, iv_styles, system=spec.system, orthogonal=spec.orthogonal
    )

    cluster_codes = None
    if spec.cluster is not None:
        # The clustering variable may be a regular column, or the panel
        # id/time itself (moved into the MultiIndex by PanelData).
        if spec.cluster in df_clean.columns:
            cluster_raw = df_clean[spec.cluster]
        else:
            cluster_raw = df_clean.index.get_level_values(spec.cluster)
        # Factorize to integer codes so it can be numeric or string-valued.
        cluster_codes, _ = pd.factorize(cluster_raw, sort=False)

    gmm_system = build_system(
        panel=layout,
        Z_full=Z_sys_full,
        columns=columns,
        dep_var=dep_var,
        x_vars=x_vars,
        iv_styles=iv_styles,
        system=spec.system,
        orthogonal=spec.orthogonal,
        unit_labels=df_clean.index.get_level_values(0).to_numpy(),
        cluster_codes=cluster_codes,
        z_columns=z_columns,
        touse=touse,
    )
    expanded = replace(
        spec, dep_var=dep_var, x_vars=tuple(x_vars), gmm=tuple(gmm_styles), iv=tuple(iv_styles)
    )
    x_names = [*x_vars, "_cons"] if spec.system else list(x_vars)
    return Prepared(gmm_system, expanded, x_names, int(T_span))


@dataclass(frozen=True)
class _Names:
    """Variable names of one fit, Stata's operators expanded to columns."""

    dep_var: str
    x_vars: list[str]
    gmm_styles: list[GMMStyle]
    iv_styles: list[IVStyle]


def _resolve_operators(
    df_clean: pd.DataFrame,
    layout: Panel,
    dep_var: str,
    x_vars: list[str],
    gmm_styles: list[GMMStyle],
    iv_styles: list[IVStyle],
) -> _Names:
    """Expand ``L.``/``D.`` names and add their columns to ``df_clean`` (in place).

    Names that are columns, and names without operators, are returned as they are: without
    any operator this is the identity, and the fit is that of 0.0.4.
    """
    columns = set(df_clean.columns)
    dep, dep_ops = expand_names([dep_var], columns)
    if len(dep) != 1:
        raise SpecificationError(f"dep_var {dep_var!r} must name a single variable.")
    x_new, ops = expand_names(x_vars, columns)
    ops = list(dict.fromkeys(dep_ops + ops))

    def styles(groups: list) -> list:
        out = []
        for grp in groups:
            grp_names, grp_ops = expand_names(grp.variables, columns)
            ops.extend(op for op in grp_ops if op not in ops)
            out.append(grp if grp_names == grp.variables else replace(grp, variables=grp_names))
        return out

    gmm_new, iv_new = styles(gmm_styles), styles(iv_styles)
    for op in ops:
        if op.var not in columns:
            raise KeyError(f"The variable '{op.var}' does not exist in the panel.")
        check_variables(df_clean, [op.var])
        df_clean[op.name] = ts_values(layout, df_clean[op.var].to_numpy(dtype=np.float64), op)
    return _Names(dep[0], x_new, gmm_new, iv_new)

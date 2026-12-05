"""
High-level orchestration for PyXtabond2.

Defines :class:`PyXtabond2`, the main estimator class mirroring Stata's
``xtabond2`` options. It builds the instruments and the stacked system
(:mod:`pyxtabond2.instruments`), fits it with :func:`pyxtabond2.estimation.fit.fit`
and the tests of :mod:`pyxtabond2.estimation`, and returns
:class:`~pyxtabond2.results.PyXtabond2Results` (with the 0.0.4
:class:`~pyxtabond2.engine.GMMEngine` view of the fit as ``res.engine``).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .._errors import DataError, SpecificationError, warn_user
from ..data.checks import check_variables
from ..data.operators import expand_names, ts_values
from ..data.panel import numeric_columns
from ..estimation.diff_sargan import diff_in_hansen, full_statistic
from ..estimation.fit import fit as fit_model
from ..estimation.notices import fit_notices
from ..estimation.spec import Xtabond2Spec, validate_options
from ..estimation.tests import diagnose
from ..instruments.builder import instrument_matrix
from ..instruments.stack import build_system
from ..instruments.styles import normalize_gmm_styles, normalize_iv_styles
from .engine import GMMEngine
from .panel import PanelData
from .results import PyXtabond2Results


class PyXtabond2:
    """
    Main user interface for PyXtabond2, replicating the options of Stata's `xtabond2`.

    This class orchestrates data preparation, instrument building, and model
    estimation for Difference and System Dynamic Panel GMM.

    Parameters
    ----------
    df : pd.DataFrame
        The panel dataset.
    id_col : str
        The name of the column identifying the panel groups.
    time_col : str
        The name of the column identifying time periods.
    dep_var : str
        The dependent variable.
    x_vars : list of str
        The list of strictly exogenous variables to be included as standard regressors.
    gmm_vars : list of str
        The list of endogenous/predetermined variables to be instrumented GMM-style.
        Shortcut for a single :class:`~pyxtabond2.specs.GMMStyle` group sharing
        ``lag_limits_diff``/``collapse``; ignored if ``gmm`` is given.
    iv_vars : list of str
        The list of exogenous variables to be used as standard IV instruments.
        Shortcut for a single :class:`~pyxtabond2.specs.IVStyle` group;
        ignored if ``iv`` is given.
    model_type : str, optional
        'difference' for Arellano-Bond, or 'system' for Arellano-Bover/Blundell-Bond. Default is 'difference'.
    twostep : bool, optional
        If True, estimates the two-step GMM. Default is False (one-step).
    robust : bool, optional
        If True, computes robust standard errors (Windmeijer corrected for two-step). Default is False.
    lag_limits_diff : tuple, optional
        The lag limits for GMM instruments (e.g., `(2, None)` means lags 2 to maximum).
        Applies to all of ``gmm_vars``; for per-variable-group lag limits use ``gmm``.
    collapse : bool, optional
        If True, limits instrument proliferation by collapsing the instrument matrix.
        Applies to all of ``gmm_vars``; for per-variable-group collapse use ``gmm``.
    gmm : list of GMMStyle, optional
        Advanced, per-group control mirroring Stata's repeated ``gmm()``
        option: each :class:`~pyxtabond2.specs.GMMStyle` is one group of
        variables with its own ``lag``/``collapse``/``equation``. Takes
        precedence over ``gmm_vars``/``lag_limits_diff``/``collapse`` if given.
    iv : list of IVStyle, optional
        Advanced, per-group control mirroring Stata's repeated ``iv()``
        option: each :class:`~pyxtabond2.specs.IVStyle` is one group with its
        own ``equation``. Takes precedence over ``iv_vars`` if given.
    orthogonal : bool, optional
        If True, uses Forward Orthogonal Deviations (FOD) instead of first differences.
    small : bool, optional
        If True, applies small-sample degree-of-freedom corrections to covariance matrices and test statistics.
    h : int, optional
        Stata's ``h()`` option (1, 2, or 3) selecting the one-step weighting
        matrix structure. Default is 3 (Stata's default: models the known
        cross-covariance between the transformed and levels equations).
        h=2 assumes no such covariance; h=1 assumes no serial-correlation
        structure at all. h=1/h=2 are rarely needed in practice.
    artests : int, optional
        Highest-order Arellano-Bond AR(l) serial-correlation test to report
        (Stata's ``artests()`` option). Default is 2 (AR(1) and AR(2)).
    arlevels : bool, optional
        If True, the AR(l) tests target the levels-equation residuals
        instead of the differenced/orthogonal-deviations residuals (Stata's
        ``arlevels`` option). Only valid for ``model_type='system'``.
        Default is False.
    cluster : str, optional
        Name of a column to cluster the robust/two-step variance matrix by,
        instead of the default panel id (Stata's ``cluster()`` option).
        Only a single clustering variable is supported (not Stata's
        multi-way ``cluster(var1 var2)`` combinatorial clustering).
        Default is None (cluster by the panel id, i.e. ``robust``'s default).
        Note: if the number of clusters is smaller than the number of
        instruments (a coarser ``cluster()`` combined with ``twostep``/
        ``robust``), the moment covariance matrix becomes exactly
        rank-deficient and its generalised inverse is Mata's ``invsym``, as in
        Stata (Stata warns about it too).

    Raises
    ------
    ValueError
        If `model_type` is not 'difference' or 'system'.
    """
    def __init__(self, df: pd.DataFrame, id_col: str, time_col: str,
                 dep_var: str, x_vars: list, gmm_vars: list | None = None, iv_vars: list | None = None,
                 model_type: str = 'difference',  # 'difference' or 'system'
                 twostep: bool = False,        # False = One-step, True = Two-step
                 robust: bool = False,         # Robust variance matrix
                 lag_limits_diff: tuple = (2, None),
                 collapse: bool = False,
                 gmm: list | None = None,
                 iv: list | None = None,
                 orthogonal: bool = False,
                 small: bool = False,
                 h: int = 3,
                 artests: int = 2,
                 arlevels: bool = False,
                 cluster: str | None = None):

        validate_options(model_type=model_type, h=h, artests=artests, arlevels=arlevels)
        if cluster is not None and cluster not in df.columns:
            raise DataError(f"cluster column {cluster!r} not found in df.")

        self.df = df.copy()
        self.id_col = id_col
        self.time_col = time_col
        self.dep_var = dep_var
        self.x_vars = x_vars.copy()

        self._gmm_styles = normalize_gmm_styles(gmm_vars, lag_limits_diff, collapse, gmm)
        self._iv_styles = normalize_iv_styles(iv_vars, iv)
        # Flattened variable lists, kept for internal reuse and for display
        # (PyXtabond2Results.summary()).
        self.gmm_vars = [v for grp in self._gmm_styles for v in grp.variables]
        self.iv_vars = [v for grp in self._iv_styles for v in grp.variables]
        self.model_type = model_type
        self.twostep = twostep
        self.robust = robust
        self.lag_limits_diff = lag_limits_diff
        self.collapse = collapse
        self.orthogonal = orthogonal
        self.small = small
        self.h = h
        self.artests = artests
        self.arlevels = arlevels
        self.cluster = cluster

    def __repr__(self) -> str:
        step = "two-step" if self.twostep else "one-step"
        cov = "robust" if self.robust else "classical"
        return (f"<PyXtabond2 (unfitted): {self.model_type} GMM, {step}, {cov}, "
                f"dep_var='{self.dep_var}', gmm_vars={self.gmm_vars}, "
                f"iv_vars={self.iv_vars}, collapse={self.collapse}. "
                f"Call .fit() to estimate.>")

    __str__ = __repr__

    def summary(self) -> None:
        """
        Print the model specification before fitting: variables, lag
        limits, and estimation options -- the same information
        :meth:`~pyxtabond2.results.PyXtabond2Results.summary` reports once
        the model has actually been estimated, so a spec can be checked
        before paying for a fit.

        Examples
        --------
        >>> model = PyXtabond2(df, id_col='id', time_col='year', dep_var='y',
        ...                     x_vars=['x1'], gmm_vars=['y'])
        >>> model.summary()
        """
        lines = [
            "=" * 60,
            "PyXtabond2 specification (unfitted)",
            "=" * 60,
            f"Model type      : {self.model_type}",
            f"Dependent var   : {self.dep_var}",
            f"Step            : {'two-step' if self.twostep else 'one-step'}",
            f"Robust          : {self.robust}",
            f"Small-sample    : {self.small}",
            f"Transform       : {'FOD (orthogonal)' if self.orthogonal else 'first differences'}",
            f"x_vars          : {', '.join(self.x_vars) if self.x_vars else 'None'}",
            f"GMM-style vars  : {', '.join(self.gmm_vars) if self.gmm_vars else 'None'} "
            f"(lags {self.lag_limits_diff})",
            f"IV-style vars   : {', '.join(self.iv_vars) if self.iv_vars else 'None'}",
            f"Collapse        : {self.collapse}",
            f"Cluster         : {self.cluster or f'panel id ({self.id_col})'}",
            "=" * 60,
            "Call .fit() to estimate; the returned PyXtabond2Results object",
            "has its own .summary() with coefficients and diagnostic tests.",
        ]
        print("\n".join(lines))

    def fit(self):
        """
        Estimate the model (Difference or System GMM).

        Returns
        -------
        PyXtabond2Results
            The structured estimation results.
        """
        return self._fit_base(self.df, self.dep_var)

    def _fit_base(self, df_custom, dep_var_custom, panel_cache=None, full_diagnostics=True):
        """
        Prepares data, builds instruments according to model type, and estimates.

        ``panel_cache``, if given, is a previously-built :class:`PanelData`
        whose sort order and group slices are reused via
        :meth:`PanelData.rebuild_fast` -- valid only when ``df_custom`` has
        the same rows in the same order (repeated fits on one panel layout).

        ``full_diagnostics=False`` skips the Hansen/Sargan/AR/Wald/Diff-Sargan
        diagnostics (and, in the one-step+robust branch, the extra Hansen-only
        "Roodman's trick" refit) and returns early with an empty ``diag``.
        ``beta``/``se`` are unaffected -- they never depend on this block.
        Meant for internal repeated fits that only read ``.beta``/``.se``.
        """
        if panel_cache is not None:
            panel = PanelData.rebuild_fast(panel_cache, df_custom)
        else:
            panel = PanelData(df_custom, self.id_col, self.time_col)
        df_clean = panel.data
        t_min = df_clean.index.get_level_values(self.time_col).min()
        t_max = df_clean.index.get_level_values(self.time_col).max()
        T_span = t_max - t_min + 1

        # Stata's operators in names (L.y, L(1/2).y, D.x): columns computed by period, under
        # Stata's names; the model's attributes keep the names as typed.
        names = _resolve_operators(
            df_clean, panel._layout, dep_var_custom, self.x_vars,
            self._gmm_styles, self._iv_styles,
        )
        dep_var_custom = names.dep_var
        x_vars, gmm_styles, iv_styles = names.x_vars, names.gmm_styles, names.iv_styles
        # Without operators these are the attributes themselves, as in 0.0.4.
        gmm_vars = (self.gmm_vars if gmm_styles == self._gmm_styles
                    else [v for grp in gmm_styles for v in grp.variables])
        iv_vars = (self.iv_vars if iv_styles == self._iv_styles
                   else [v for grp in iv_styles for v in grp.variables])

        check_variables(
            df_clean, [dep_var_custom, *x_vars, *gmm_vars, *iv_vars],
            sample_defining=[dep_var_custom, *x_vars],
        )
        df_clean['_cons'] = 1.0
        df_clean['D__cons'] = 0.0
        if self.orthogonal: df_clean['FOD__cons'] = 0.0

        trans_prefix = 'FOD_' if self.orthogonal else 'D_'
        all_vars = set([dep_var_custom] + x_vars + gmm_vars + iv_vars)
        if '_cons' in all_vars: all_vars.remove('_cons')
        layout = panel._layout

        complete = None
        if self.orthogonal:
            # Stata: xtabond2.mata:204 (Complete: dependent variable and regressors observed)
            regs = [dep_var_custom] + [x for x in x_vars if x != '_cons']
            complete = ~df_clean[regs].isna().any(axis=1).to_numpy()
        for v in all_vars:
            if trans_prefix + v not in df_clean.columns:
                if self.orthogonal:
                    df_clean[trans_prefix + v] = layout.fod(
                        df_clean[v].to_numpy(dtype=np.float64), complete
                    )
                else:
                    df_clean[trans_prefix + v] = panel.get_first_difference(v)
            if 'D_' + v not in df_clean.columns:
                df_clean['D_' + v] = panel.get_first_difference(v)

        columns = numeric_columns(df_clean)
        Z_sys_full, z_columns = instrument_matrix(
            layout, columns, gmm_styles, iv_styles,
            system=self.model_type == 'system', orthogonal=self.orthogonal,
        )

        cluster_codes = None
        if self.cluster is not None:
            # The clustering variable may be a regular column, or the panel
            # id/time itself (moved into the MultiIndex by PanelData).
            if self.cluster in df_clean.columns:
                cluster_raw = df_clean[self.cluster]
            else:
                cluster_raw = df_clean.index.get_level_values(self.cluster)
            # Factorize to integer codes so it can be numeric or string-valued.
            cluster_codes, _ = pd.factorize(cluster_raw, sort=False)

        x_names_final = x_vars + ['_cons'] if self.model_type == 'system' else x_vars
        gmm_system = build_system(
            panel=layout, Z_full=Z_sys_full, columns=columns,
            dep_var=dep_var_custom, x_vars=x_vars, iv_styles=iv_styles,
            system=self.model_type == 'system', orthogonal=self.orthogonal,
            unit_labels=df_clean.index.get_level_values(0).to_numpy(),
            cluster_codes=cluster_codes, z_columns=z_columns,
        )

        # 3. Estimation: stateless fit on the stacked system, then the 0.0.4 engine view.
        spec = self._spec(dep_var_custom, x_vars, gmm_styles, iv_styles)
        result = fit_model(spec, gmm_system, full_diagnostics=full_diagnostics)
        engine = GMMEngine._from_fit(
            result, small=self.small, orthogonal=self.orthogonal,
            h=self.h, artests=self.artests, arlevels=self.arlevels,
        )
        engine.T_span = T_span
        beta, se = result.beta, result.se

        m_name = "system GMM" if self.model_type == 'system' else "difference GMM"
        s_name = "two-step" if self.twostep else "one-step"

        diag = {}
        if full_diagnostics:
            # --- DIFFERENCE-IN-SARGAN / HANSEN TESTS ---
            df_full_c = result.n_instruments - result.k_vars
            stat_full_c = full_statistic(
                result, twostep=self.twostep, robust=self.robust, h=self.h,
                orthogonal=self.orthogonal,
            )
            diff_sargan_results = diff_in_hansen(
                result, system=spec.system, iv_vars=iv_vars,
                twostep=self.twostep, robust=self.robust, h=self.h, orthogonal=self.orthogonal,
                stat_full=stat_full_c, df_full=df_full_c,
                test_names=z_columns.names,
            )
            diag = diagnose(
                result, small=self.small, h=self.h, orthogonal=self.orthogonal,
                arlevels=self.arlevels, artests=self.artests, diff_sargan=diff_sargan_results,
            ).as_dict()
            # Stata's estimation warnings (new in 0.1.0, hence warnings and not print)
            for notice in fit_notices(
                result, twostep=self.twostep, robust=self.robust,
                diff_tests=bool(diff_sargan_results),
            ):
                warn_user(notice)
        # else: PyXtabond2Results.__init__ only reads engine/beta/se to build coefficients,
        # t-stats, p-values and CIs; diag is read by summary()/export only, so an empty dict
        # is safe for the internal repeated fits, which only read .beta/.se.

        return PyXtabond2Results(
            beta, se, engine, diag, x_names_final, dep_var_custom, m_name, s_name,
            gmm_vars=gmm_vars,
            iv_vars=iv_vars,
            lag_limits=self.lag_limits_diff,
            collapse=self.collapse,
            orthogonal=self.orthogonal,
            id_col=self.id_col,
            time_col=self.time_col
        )

    def _spec(self, dep_var, x_vars=None, gmm_styles=None, iv_styles=None):
        """The model as an :class:`Xtabond2Spec`, from the attributes as they are now.

        Built at each fit, never stored: 0.0.4 read its attributes at fit time, so a model
        changed after construction (``model.twostep = True``) is fitted as changed. The
        variable lists default to the attributes; the fit passes them with operators expanded.
        """
        x_vars = self.x_vars if x_vars is None else x_vars
        gmm_styles = self._gmm_styles if gmm_styles is None else gmm_styles
        iv_styles = self._iv_styles if iv_styles is None else iv_styles
        return Xtabond2Spec(
            id_col=self.id_col, time_col=self.time_col, dep_var=dep_var,
            x_vars=tuple(x_vars), gmm=tuple(gmm_styles), iv=tuple(iv_styles),
            model_type=self.model_type, twostep=self.twostep, robust=self.robust,
            lag_limits_diff=self.lag_limits_diff, collapse=self.collapse,
            orthogonal=self.orthogonal, small=self.small, h=self.h, artests=self.artests,
            arlevels=self.arlevels, cluster=self.cluster,
        )


@dataclass(frozen=True)
class _Names:
    """Variable names of one fit, Stata's operators expanded to columns."""

    dep_var: str
    x_vars: list
    gmm_styles: list
    iv_styles: list


def _resolve_operators(df_clean, layout, dep_var, x_vars, gmm_styles, iv_styles) -> _Names:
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
            names, grp_ops = expand_names(grp.variables, columns)
            ops.extend(op for op in grp_ops if op not in ops)
            out.append(grp if names == grp.variables else replace(grp, variables=names))
        return out

    gmm_new, iv_new = styles(gmm_styles), styles(iv_styles)
    for op in ops:
        if op.var not in columns:
            raise KeyError(f"The variable '{op.var}' does not exist in the panel.")
        check_variables(df_clean, [op.var])
        df_clean[op.name] = ts_values(layout, df_clean[op.var].to_numpy(dtype=np.float64), op)
    return _Names(dep[0], x_new, gmm_new, iv_new)

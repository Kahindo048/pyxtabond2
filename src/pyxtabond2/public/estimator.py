"""
High-level orchestration for PyXtabond2.

Defines :class:`PyXtabond2`, the main estimator class mirroring Stata's
``xtabond2`` options. It builds instruments and stacks the panel via
:class:`~pyxtabond2.gmm_builder.SystemGMMBuilder`, delegates the linear
algebra to :class:`~pyxtabond2.engine.GMMEngine`, and returns
:class:`~pyxtabond2.results.PyXtabond2Results`.
"""

import pandas as pd
import numpy as np

from ..estimation import tests as spec_tests
from ..estimation.fit import accumulate_S, gmm_solve
from ..estimation.variance import onestep_robust_variance
from ..data.panel import numeric_columns
from ..instruments.builder import instrument_matrix
from ..instruments.stack import build_system
from ..instruments.styles import normalize_gmm_styles, normalize_iv_styles
from .diff_sargan import compute_diff_sargan_tests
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
        rank-deficient; see the comment on ``GMMEngine.estimate_two_step_robust``
        for why point estimates can then diverge from Stata in that regime.

    Raises
    ------
    ValueError
        If `model_type` is not 'difference' or 'system'.
    """
    def __init__(self, df: pd.DataFrame, id_col: str, time_col: str,
                 dep_var: str, x_vars: list, gmm_vars: list = None, iv_vars: list = None,
                 model_type: str = 'difference',  # 'difference' or 'system'
                 twostep: bool = False,        # False = One-step, True = Two-step
                 robust: bool = False,         # Robust variance matrix
                 lag_limits_diff: tuple = (2, None),
                 collapse: bool = False,
                 gmm: list = None,
                 iv: list = None,
                 orthogonal: bool = False,
                 small: bool = False,
                 h: int = 3,
                 artests: int = 2,
                 arlevels: bool = False,
                 cluster: str = None):

        if model_type not in ['difference', 'system']:
            raise ValueError("model_type must be 'difference' or 'system'")
        if h not in (1, 2, 3):
            raise ValueError("h must be 1, 2, or 3 (Stata's h() option; default 3).")
        if artests < 1:
            raise ValueError("artests must be >= 1 (Stata's artests() option; default 2).")
        if arlevels and model_type != 'system':
            raise ValueError("arlevels is only valid for model_type='system' (invalid for Difference GMM).")
        if cluster is not None and cluster not in df.columns:
            raise ValueError(f"cluster column {cluster!r} not found in df.")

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

        df_clean['_cons'] = 1.0
        df_clean['D__cons'] = 0.0
        if self.orthogonal: df_clean['FOD__cons'] = 0.0

        trans_prefix = 'FOD_' if self.orthogonal else 'D_'
        all_vars = set([dep_var_custom] + self.x_vars + self.gmm_vars + self.iv_vars)
        if '_cons' in all_vars: all_vars.remove('_cons')

        for v in all_vars:
            if trans_prefix + v not in df_clean.columns:
                df_clean[trans_prefix + v] = panel.get_fod(v) if self.orthogonal else panel.get_first_difference(v)
            if 'D_' + v not in df_clean.columns:
                df_clean['D_' + v] = panel.get_first_difference(v)

        columns = numeric_columns(df_clean)
        layout = panel._layout
        Z_sys_full = instrument_matrix(
            layout, columns, self._gmm_styles, self._iv_styles,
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

        x_names_final = self.x_vars + ['_cons'] if self.model_type == 'system' else self.x_vars
        gmm_system = build_system(
            panel=layout, Z_full=Z_sys_full, columns=columns,
            dep_var=dep_var_custom, x_vars=self.x_vars, iv_styles=self._iv_styles,
            system=self.model_type == 'system', orthogonal=self.orthogonal,
            unit_labels=df_clean.index.get_level_values(0).to_numpy(),
            cluster_codes=cluster_codes,
        )

        # 3. Launching the Engine with correct options
        engine = GMMEngine(
            gmm_system.y, gmm_system.X, gmm_system.Z,
            group_ids=gmm_system.group_ids, is_level=gmm_system.is_level,
            small=self.small, orthogonal=self.orthogonal,
            t_index=gmm_system.t_index, T_span=T_span,
            y_lvl=gmm_system.y_lvl, X_lvl=gmm_system.X_lvl,
            h=self.h, artests=self.artests, arlevels=self.arlevels,
            cluster_ids=gmm_system.cluster_ids,
        )

        if self.twostep:
            if self.robust:
                beta, se, _ = engine.estimate_two_step_robust()
            else:
                # Non-robust Two-step (Rarely used, but Stata allows it)
                engine.estimate_two_step_robust() # Called to populate beta2
                beta = engine.beta2
                se = np.sqrt(np.diag(engine.V2)).reshape(-1, 1)
                delattr(engine, 'V2_robust')
        else:
            # One-step
            beta = engine.estimate_one_step()
            if self.robust:
                S1_robust = accumulate_S(engine.Z, engine.e1, engine._clusters)
                V1_rob = onestep_robust_variance(engine.X, engine.Z, engine.W1, engine.V1, S1_robust)

                if self.small:
                    # xtabond2.mata:562-566 -- one-step-robust (like two-step) uses
                    # (NObs-1)/(NObs-k), not NObs/(NObs-k) (that's the one-step
                    # *non-robust* case only, handled in the `else` branch below).
                    # The N_clusters/(N_clusters-1) factor is itself dropped when
                    # an explicit cluster() is given (xtabond2.mata:564) -- see
                    # GMMEngine._cluster_qc_factor.
                    N_obs = np.sum(engine.is_level) if self.model_type == 'system' else len(engine.y)
                    qc = ((N_obs - 1.0) / (N_obs - engine.k_vars)) * engine._cluster_qc_factor()
                    V1_rob *= qc
                se = np.sqrt(np.diag(V1_rob)).reshape(-1, 1)
                engine.V2_robust = V1_rob # Trick for Wald test to use it

                if full_diagnostics:
                    # --- ROODMAN'S TRICK (xtabond2.ado) ---
                    # Silent execution of Step 2 just to compute the Hansen test.
                    # Diagnostic-only (never feeds beta/se above) -- skipped
                    # entirely when full_diagnostics=False.
                    W2_hansen = np.linalg.pinv(S1_robust)
                    _, _, e2_hansen = gmm_solve(engine.X, engine.Z, engine.y, W2_hansen)
                    hansen_stat = spec_tests.j_statistic(e2_hansen, engine.Z, W2_hansen)
                    df_tests = engine.n_instruments - engine.k_vars
                    hansen_p = spec_tests.chi2_p(hansen_stat, df_tests)
                    engine.hansen_1step_robust = (hansen_stat, hansen_p)
            else:
                # Non-Robust One-Step (Homoscedastic)
                # h=1 assumes no serial-correlation structure (H=I, diagonal 1),
                # unlike h=2/h=3's diff-transform diagonal of 2 -- xtabond2.mata::_H.
                divisor = 1.0 if (self.orthogonal or self.h == 1) else 2.0

                # --- STATA CORRECTION: sig2_v based exclusively on differences ---
                if self.model_type == 'system':
                    # xtabond2.mata:201 `ErrorEq = (h!=1\h==1)#J(T,1,1)` -- "dummy
                    # for equation whose errors to use for sig2 ... transformed
                    # eq unless h=1": sig2 comes from the diff/transformed
                    # residuals when h>1, but from the *levels* residuals when
                    # h==1 (h=1 assumes no differencing-induced structure at all).
                    if self.h == 1:
                        e1_for_sig2 = engine.e1[engine.is_level]
                        N_obs = np.sum(engine.is_level)
                    else:
                        e1_for_sig2 = engine.e1[~engine.is_level]
                        N_obs = np.sum(~engine.is_level)
                    sum_sq = np.sum(e1_for_sig2**2)
                else:
                    sum_sq = np.sum(engine.e1**2)
                    N_obs = engine.n_obs

                denom = (N_obs - engine.k_vars) if self.small else N_obs
                sig2_v = sum_sq / denom / divisor

                # Crucial save of this exact scale for AR() tests
                engine.sig2_v_1step = sig2_v

                engine.V1 = engine.V1 * sig2_v
                se = np.sqrt(np.diag(engine.V1)).reshape(-1, 1)

        m_name = "system GMM" if self.model_type == 'system' else "difference GMM"
        s_name = "two-step" if self.twostep else "one-step"

        if not full_diagnostics:
            # PyXtabond2Results.__init__ only reads engine/beta/se to build
            # coefficients, t-stats, p-values, and CIs -- diag is stored
            # unread until summary()/export are called, so an empty dict is
            # safe here (internal repeated fits only read .beta/.se).
            return PyXtabond2Results(
                beta, se, engine, {}, x_names_final, dep_var_custom, m_name, s_name,
                gmm_vars=self.gmm_vars,
                iv_vars=self.iv_vars,
                lag_limits=self.lag_limits_diff,
                collapse=self.collapse,
                orthogonal=self.orthogonal,
                id_col=self.id_col,
                time_col=self.time_col
            )

        # --- DIFFERENCE-IN-SARGAN / HANSEN TESTS ---
        df_full_c = engine.n_instruments - engine.k_vars

        if self.twostep:
            stat_full_c = (engine.e2.T @ engine.Z @ engine.W2 @ engine.Z.T @ engine.e2)[0, 0]
        elif self.robust:
            stat_full_c = engine.hansen_1step_robust[0]
        else:
            if self.h == 1:
                e1_diff_c = engine.e1[engine.is_level]
                N_obs_diff_c = np.sum(engine.is_level)
            else:
                e1_diff_c = engine.e1[~engine.is_level]
                N_obs_diff_c = np.sum(~engine.is_level)
            divisor_c = 1.0 if (self.orthogonal or self.h == 1) else 2.0
            sig2_c = np.sum(e1_diff_c ** 2) / N_obs_diff_c / divisor_c if N_obs_diff_c > 0 else 1.0
            stat_full_c = (engine.e1.T @ engine.Z @ engine.W1 @ engine.Z.T @ engine.e1)[0, 0] / sig2_c

        diff_sargan_results = compute_diff_sargan_tests(
            engine,
            model_type=self.model_type, iv_vars=self.iv_vars,
            twostep=self.twostep, robust=self.robust, small=self.small, orthogonal=self.orthogonal,
            stat_full_c=stat_full_c, df_full_c=df_full_c, h=self.h,
        )

        diag = engine.get_diagnostics()
        diag['diff_sargan'] = diff_sargan_results

        return PyXtabond2Results(
            beta, se, engine, diag, x_names_final, dep_var_custom, m_name, s_name,
            gmm_vars=self.gmm_vars,
            iv_vars=self.iv_vars,
            lag_limits=self.lag_limits_diff,
            collapse=self.collapse,
            orthogonal=self.orthogonal,
            id_col=self.id_col,
            time_col=self.time_col
        )

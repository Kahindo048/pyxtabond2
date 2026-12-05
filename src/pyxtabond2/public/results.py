"""
:class:`PyXtabond2Results`: formatted summary display and LaTeX/Word export
of GMM estimation output.
"""

import numpy as np
from ..estimation.distributions import norm_cdf, norm_ppf, t_cdf, t_ppf
from datetime import datetime
from dataclasses import replace as _dc_replace

from ..reporting.latex import _escape_latex  # noqa: F401 (0.0.4 path pyxtabond2.results._escape_latex)
from ..reporting.latex import diagnostics_frame, results_frame, results_to_latex
from ..reporting.selection import plot_criteria, selection_frame, selection_latex, selection_text
from ..reporting.summary import header_table, params_table, summary_text
from ..reporting.word import results_to_word


class PyXtabond2Results:
    """
    A class to store, format, and display the results of a GMM estimation.

    This class handles the presentation of coefficients, standard errors,
    and diagnostic tests (Arellano-Bond AR, Sargan/Hansen, Difference-in-Sargan).
    It also provides export functionalities to LaTeX and Word.
    """
    def __init__(self, beta, se, engine, diag, x_names, dep_var, model_name, step_name,
                 gmm_vars=None, iv_vars=None, lag_limits=None, collapse=False, orthogonal=False, id_col=str, time_col=str):
        self.beta = beta
        self.se = se
        self.engine = engine
        self.diag = diag
        self.x_names = x_names
        self.dep_var = dep_var
        self.small = engine.small
        self.model_name = model_name
        self.step_name = step_name

        self.gmm_vars = gmm_vars or []
        self.iv_vars = iv_vars or []
        self.lag_limits = lag_limits or (1, None)
        self.collapse = collapse
        self.orthogonal = orthogonal

        self.id_col = id_col
        self.time_col = time_col

        self.t_stats = self.beta / self.se

        if self.small:
            is_robust_or_2step = (step_name == "two-step") or hasattr(engine, 'V2_robust')
            self.df_resid = (engine.N_clusters - 1) if is_robust_or_2step else (engine.n_obs - engine.k_vars)

            self.p_values = 2.0 * (1.0 - t_cdf(np.abs(self.t_stats), self.df_resid))
            self.ci_crit = t_ppf(0.975, self.df_resid)
        else:
            self.p_values = 2.0 * (1.0 - norm_cdf(np.abs(self.t_stats)))
            self.ci_crit = norm_ppf(0.975)

        self.ci_lower = self.beta - self.ci_crit * self.se
        self.ci_upper = self.beta + self.ci_crit * self.se

    def __repr__(self) -> str:
        return (f"<PyXtabond2Results: {self.model_name}, {self.step_name}, "
                f"dep_var='{self.dep_var}', N groups={self.engine.N_groups}, "
                f"instruments={self.engine.n_instruments}. "
                f"Call .summary() for coefficients and diagnostic tests.>")

    __str__ = __repr__

    def summary(self):
        """
        Displays the estimation results with clear, aligned typography.
        Replicates the visual structure of Stata's output.
        """
        # --- PREPARE GLOBAL STATISTICS ---
        if self.model_name == "system GMM":
            n_obs = int(np.sum(self.engine.is_level))
        else:
            n_obs = self.engine.n_obs

        n_groups = self.engine.N_groups
        n_instr = self.engine.n_instruments
        wald_stat, wald_df, wald_p, wald_type = self.diag['wald']
        is_robust_or_2step = (self.step_name == "two-step") or hasattr(self.engine, 'V2_robust')

        cov_type = "Standard"
        if hasattr(self.engine, 'V2_robust'):
            cov_type = "Windmeijer" if self.step_name == "two-step" else "Robust"

        gmm_str = ", ".join(self.gmm_vars) if self.gmm_vars else "None"
        iv_str = ", ".join(self.iv_vars) if self.iv_vars else "None"
        lag_max = self.lag_limits[1] if self.lag_limits[1] is not None else 'Max'
        lags_str = f"({self.lag_limits[0]}, {lag_max})"

        now = datetime.now()

        if wald_type == 'F':
            is_const = '_cons' in self.x_names
            if is_robust_or_2step:
                df_resid = self.engine.N_clusters - (1 if is_const else 0)
            else:
                df_resid = self.engine.n_obs - self.engine.k_vars

            stat_name = f'F-statistic ({int(wald_df)}, {int(df_resid)})'
        else:
            stat_name = f'Wald chi2({int(wald_df)})'

        prob_format = f"{wald_p:.4e}" if wald_p < 0.001 else f"{wald_p:.4f}"

        top_left = [
            ('Dep. Variable:', self.dep_var),
            ('Model:', f"GMM ({self.model_name.capitalize()})"),
            ('Method:', self.step_name.title()),
            ('Date:', now.strftime('%a, %d %b %Y')),
            ('Time:', now.strftime('%H:%M:%S')),
            ('No. Observations:', str(n_obs)),
            ('No. Groups:', str(n_groups)),
            ('Obs per group:', f"{n_obs/n_groups:.2f}"),
            ('No. Instruments:', str(n_instr)),
            ('Covariance Type:', cov_type)
        ]

        top_right = [
            (stat_name + ':', f"{wald_stat:.2f}"),
            ('Prob (Stat):', prob_format),
            ('Group Variable:', str(self.id_col)),
            ('Time variable:', str(self.time_col)),
            ('GMM Variables:', gmm_str),
            ('IV Variables:', iv_str),
            ('Lag Limits:', lags_str),
            ('Collapse:', "Yes" if self.collapse else "No"),
            ('Transform (FOD):', "Yes" if self.orthogonal else "No (FD)"),
            ('Sample Correction:', "Yes" if self.small else "No")
        ]

        # 1. The header table alone fixes the width of the diagnostic tables
        header = header_table("PyXtabond2 Estimation Results", top_left, top_right)
        header_w = max(len(line.rstrip()) for line in header)

        # 2. Add the coefficients (free to stretch)
        params = params_table(
            self.x_names, self.beta.flatten(), self.se.flatten(), self.t_stats.flatten(),
            self.p_values.flatten(), self.ci_lower.flatten(), self.ci_upper.flatten(),
            use_t=self.small,
        )
        final_lines = [line.rstrip() for line in summary_text(header, params).split('\n')]

        # --- PREPARE RAW DIAGNOSTIC DATA ---
        diag_data = [["Diagnostic Test", "Statistic", "P-value"]]
        for lag, (ar_stat, ar_p) in self.diag['ar'].items():
            diag_data.append([f"Arellano-Bond AR({lag})", f"z = {ar_stat:.2f}", f"Pr > z = {ar_p:.3f}"])
        diag_data.append(["Sargan test of overid.", f"chi2({int(self.diag['df'])}) = {self.diag['sargan'][0]:.2f}", f"Pr > chi2 = {self.diag['sargan'][1]:.3f}"])

        if not np.isnan(self.diag['hansen'][0]):
            diag_data.append(["Hansen test of overid.", f"chi2({int(self.diag['df'])}) = {self.diag['hansen'][0]:.2f}", f"Pr > chi2 = {self.diag['hansen'][1]:.3f}"])
        elif hasattr(self.engine, 'hansen_1step_robust'):
            h_stat, h_p = self.engine.hansen_1step_robust
            diag_data.append(["Hansen test of overid.", f"chi2({int(self.diag['df'])}) = {h_stat:.2f}", f"Pr > chi2 = {h_p:.3f}"])

        diff_tests = self.diag.get('diff_sargan', [])
        diff_data = [["Test", "Statistic", "P-value"]]
        if diff_tests:
            for res in diff_tests:
                diff_data.append([f"{res['name']} (Excl. group)", f"chi2({int(res['df_rest'])}) = {res['stat_rest']:.2f}", f"{res['p_rest']:.3f}"])
                diff_data.append(["  Difference", f"chi2({int(res['diff_df'])}) = {res['diff_stat']:.2f}", f"{res['diff_p']:.3f}"])

        # --- ALIGNMENT LOGIC WITH GENEROUS SPACING ---
        def build_matched_table(data_rows, title, target_w):
            c3_max = max(len(str(r[2])) for r in data_rows)
            c2_max = max(len(str(r[1])) for r in data_rows)

            col3_w = max(20, c3_max + 1)
            col2_w = max(20, c2_max + 2)

            col1_w = target_w - col2_w - col3_w

            c1_max = max(len(str(r[0])) for r in data_rows)
            if col1_w < c1_max:
                col1_w = c1_max
                rem = target_w - col1_w
                col3_w = max(10, rem // 2)
                col2_w = rem - col3_w

            lines = []
            lines.append("")
            lines.append(title.center(target_w))
            lines.append('=' * target_w)

            lines.append(f"{str(data_rows[0][0]):<{col1_w}}{str(data_rows[0][1]):>{col2_w}}{str(data_rows[0][2]):>{col3_w}}")
            lines.append('-' * target_w)

            for row in data_rows[1:]:
                lines.append(f"{str(row[0]):<{col1_w}}{str(row[1]):>{col2_w}}{str(row[2]):>{col3_w}}")

            return lines

        # 3. Inject tables
        final_lines.extend(build_matched_table(diag_data, "Diagnostic Tests", header_w))
        final_lines.append('=' * header_w)

        if diff_tests:
            test_type = "Hansen" if hasattr(self.engine, 'V2_robust') or self.step_name == "two-step" else "Sargan"
            final_lines.extend(build_matched_table(diff_data, f"Difference-in-{test_type} Tests", header_w))
            final_lines.append('=' * header_w)

        # Terminal output
        print("\n".join(final_lines))

    # ==========================================
    # --- EXPORT METHODS (LATEX & WORD) ---
    # ==========================================

    def _get_results_df(self):
        """Utility method to structure coefficients in a DataFrame."""
        return results_frame(self)

    def _get_diagnostics_df(self):
        """Utility method to structure diagnostic tests in a DataFrame."""
        return diagnostics_frame(self)

    def to_latex(self, filepath=None, full_output=False):
        """
        Generates a LaTeX export of the estimation results.

        Parameters
        ----------
        filepath : str, optional
            If provided, writes the LaTeX output to this file path.
        full_output : bool, optional
            If True, exports the raw console output in a verbatim environment
            (ideal for appendices). If False, generates a clean academic table
            using booktabs style. Default is False.

        Returns
        -------
        str
            The generated LaTeX string.
        """
        return results_to_latex(self, filepath=filepath, full_output=full_output)

    def to_word(self, filepath="xtabond2_results.docx", full_output=False):
        """
        Exports the estimation results to a Word document (.docx).

        Requires the 'python-docx' library.

        Parameters
        ----------
        filepath : str, optional
            The file path where the document will be saved. Default is "xtabond2_results.docx".
        full_output : bool, optional
            If True, exports the raw console output in a monospace font.
            If False, generates minimalist academic tables. Default is False.
        """
        results_to_word(self, filepath=filepath, full_output=full_output)


class LagSelectionResult:
    """
    Result of :func:`~pyxtabond2.select_lags`: every candidate and the choice of each criterion.

    Attributes
    ----------
    fit : LagSelectionFit
        The candidates as computed (orders, sample, J, AR tests, criteria, flags).
    criterion : str
        The criterion of ``selected`` and ``best_model()``.
    table : pandas.DataFrame
        One row per candidate (see :meth:`summary`).
    selected : dict or None
        Lag orders chosen by ``criterion``, by variable (``None``: no eligible candidate).
    choices : dict
        Lag orders chosen by each criterion (``bic``, ``hqic``, ``aic``, ``sequential``).
    selected_gmm : list of GMMStyle or None
        GMM-style instrument groups of the chosen candidate (with ``instrument_lags``, their
        chosen lag ranges), ready for ``PyXtabond2(..., gmm=...)``.
    """

    def __init__(self, fit, refit, gmm_styles=()):
        self.fit = fit
        self.criterion = fit.criterion
        self._refit = refit
        self._gmm_styles = tuple(gmm_styles)

    def __repr__(self) -> str:
        return (f"<LagSelectionResult: {len(self.fit.candidates)} candidates for "
                f"{self.fit.dep_var}, {self.criterion} selects {self._orders(self.fit.selected)}>")

    __str__ = __repr__

    def _orders(self, index):
        return None if index is None else dict(self.fit.candidates[index].orders)

    def _gmm_of(self, cand):
        """The candidate's GMM-style groups (their lag ranges as the candidate used them)."""
        if not cand.gmm_lags:
            return [_dc_replace(g) for g in self._gmm_styles]
        return [_dc_replace(g, lag=lag) for g, lag in zip(self._gmm_styles, cand.gmm_lags)]

    @property
    def table(self):
        """One row per candidate: orders, sample, J, AR(1)/AR(2) p-values, MMSC, flags, choice."""
        return selection_frame(self.fit)

    @property
    def selected(self):
        """Lag orders chosen by ``criterion`` (``None`` when no candidate is eligible)."""
        return self._orders(self.fit.selected)

    @property
    def choices(self):
        """Lag orders chosen by each criterion: ``bic``, ``hqic``, ``aic``, ``sequential``."""
        return {name: self._orders(i) for name, i in self.fit.choices.items()}

    @property
    def selected_regressors(self):
        """Regressors of the chosen candidate, as passed to ``PyXtabond2`` (``x_vars``)."""
        index = self.fit.selected
        return None if index is None else list(self.fit.candidates[index].regressors)

    @property
    def selected_gmm(self):
        """GMM-style groups of the chosen candidate, its instrument lags included (or None)."""
        index = self.fit.selected
        return None if index is None else self._gmm_of(self.fit.candidates[index])

    def summary(self) -> None:
        """Print the candidates table and the choice of every criterion."""
        print(selection_text(self.fit))

    def to_latex(self, filepath=None):
        """
        Return the candidates table as a LaTeX (booktabs) table, written to ``filepath`` if given.
        """
        tex = selection_latex(self.fit)
        if filepath is not None:
            with open(filepath, "w", encoding="utf-8") as fh:
                fh.write(tex)
        return tex

    def best_model(self, criterion=None):
        """
        Re-estimate the chosen candidate on its full sample, with every diagnostic.

        The criteria compare the candidates on their common sample; the model returned here
        uses every observation available to it, so its estimates can differ from those of
        the selection (as Stata's ``xtabond2`` run again without ``if`` would).

        Parameters
        ----------
        criterion : str, optional
            'bic', 'hqic', 'aic' or 'sequential'; default: the selection's criterion.

        Returns
        -------
        PyXtabond2Results
        """
        name = self.criterion if criterion is None else criterion
        if name not in self.fit.choices:
            raise ValueError(f"criterion must be one of {', '.join(self.fit.choices)}.")
        index = self.fit.choices[name]
        if index is None:
            raise ValueError(f"No eligible candidate for criterion {name!r}.")
        cand = self.fit.candidates[index]
        if self.fit.instrument_lags:
            return self._refit(cand.regressors, self._gmm_of(cand))
        return self._refit(cand.regressors)

    def plot(self, ax=None):
        """Plot the MMSC of every candidate (needs matplotlib); return the axes."""
        return plot_criteria(self.fit, ax=ax)

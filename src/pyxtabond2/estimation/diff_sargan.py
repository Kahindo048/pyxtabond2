"""Difference-in-Sargan/Hansen tests of instrument subsets.

The model is refitted without one subset at a time (the system-GMM "instruments for levels",
the ``iv()`` instruments) and its overidentification statistic is compared with that of the
full instrument set. Stateless port of 0.0.4's ``compute_diff_sargan_tests``, arithmetic
unchanged.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .._containers import GMMFit
from ..core.gmm import accumulate_S, gmm_solve
from ..core.linalg import moment_weight
from .fit import initial_weight
from .tests import chi2_p, j_statistic, sargan_sigma2

__all__ = ["diff_in_hansen", "full_statistic"]

_TOL = 1e-10


def _sargan_sigma2(fit: GMMFit, h: int, orthogonal: bool) -> float:
    """sigma^2 of the Sargan test, before the ``small`` factor (NaN when undefined)."""
    is_level = fit.is_level if fit.is_level is not None else np.zeros(fit.n_obs, dtype=bool)
    sig2 = sargan_sigma2(fit.e1, is_level, h, orthogonal)
    return np.nan if sig2 is None else sig2


def full_statistic(fit: GMMFit, *, twostep: bool, robust: bool, h: int, orthogonal: bool) -> float:
    """Overidentification statistic of the full instrument set.

    Hansen when it exists (two-step, or one-step robust); otherwise the reported Sargan,
    since Mata computes no Hansen in the non-robust one-step model (``hansen == .``).
    """
    # Stata: xtabond2.mata:415-426,525,603
    if twostep:
        assert fit.e2 is not None and fit.W2 is not None
        return (fit.e2.T @ fit.Z @ fit.W2 @ fit.Z.T @ fit.e2)[0, 0]
    if robust:
        assert fit.hansen_1step_robust is not None
        return fit.hansen_1step_robust[0]
    return j_statistic(fit.e1, fit.Z, fit.W1) / _sargan_sigma2(fit, h, orthogonal)


def _restricted_statistic(
    fit: GMMFit, keep: np.ndarray, *, twostep: bool, robust: bool, h: int, orthogonal: bool
) -> float | None:
    """Overidentification statistic with only the instrument columns ``keep``."""
    # Stata: xtabond2.mata:1050-1090 (Diff-in-Sargan: refit on the remaining instruments)
    # C order, as the 0.0.4 refit got it (row-filtered copy): BLAS sums depend on layout.
    Z_rest = np.ascontiguousarray(fit.Z[:, keep])
    if twostep or robust:
        S_rest = accumulate_S(Z_rest, fit.e1, fit.clusters)
        if fit.S_scale != 1.0:
            S_rest = S_rest * fit.S_scale
        try:
            W2_rest = moment_weight(S_rest)
        except np.linalg.LinAlgError:
            return None
        _, _, e2_rest = gmm_solve(fit.X, Z_rest, fit.y, W2_rest)
        return j_statistic(e2_rest, Z_rest, W2_rest)
    W1_rest = initial_weight(
        Z_rest,
        fit.units,
        system=fit.is_level is not None,
        h=h,
        T_span=fit.T_span,
        orthogonal=orthogonal,
        t_index=fit.t_index,
    )
    _, _, e1_rest = gmm_solve(fit.X, Z_rest, fit.y, W1_rest)
    # Stata: xtabond2.mata:417,427-428 (S = S * sig2, sigma^2 before the small factor)
    return j_statistic(e1_rest, Z_rest, W1_rest) / _sargan_sigma2(fit, h, orthogonal)


def diff_in_hansen(  # noqa: PLR0913
    fit: GMMFit,
    *,
    system: bool,
    iv_vars: list[str],
    twostep: bool,
    robust: bool,
    h: int,
    orthogonal: bool,
    stat_full: float,
    df_full: int,
) -> list[dict[str, Any]]:
    """One entry per tested subset: ``name``, ``stat_rest``, ``df_rest``, ``p_rest``,
    ``diff_stat``, ``diff_df``, ``diff_p``.
    """  # noqa: D205
    results: list[dict[str, Any]] = []

    def test(exclude: np.ndarray, name: str) -> None:
        if not np.any(exclude):
            return
        keep = ~exclude
        n_rest = int(np.sum(keep))
        if n_rest < fit.k_vars:
            return
        df_rest = n_rest - fit.k_vars
        stat_rest = _restricted_statistic(
            fit, keep, twostep=twostep, robust=robust, h=h, orthogonal=orthogonal
        )
        if stat_rest is None:
            return
        diff_stat = stat_full - stat_rest
        diff_df = df_full - df_rest
        results.append(
            {
                "name": name,
                "stat_rest": stat_rest,
                "df_rest": df_rest,
                "p_rest": chi2_p(stat_rest, df_rest),
                "diff_stat": diff_stat,
                "diff_df": diff_df,
                "diff_p": chi2_p(diff_stat, diff_df),
            }
        )

    if system:
        # Level instruments: zero on every transformed row; the constant is 1 on every
        # levels row and is not tested.
        assert fit.is_level is not None
        diff_rows, level_rows = ~fit.is_level, fit.is_level
        is_level_inst = np.all(np.abs(fit.Z[diff_rows, :]) < _TOL, axis=0)
        is_cons_inst = is_level_inst & np.all(np.abs(fit.Z[level_rows, :] - 1.0) < _TOL, axis=0)
        test(is_level_inst & ~is_cons_inst, "GMM instruments for levels")

    if iv_vars:
        # iv() instruments are the last columns of Z, before the constant in system GMM.
        n_iv = len(iv_vars)
        iv_mask = np.zeros(fit.n_instruments, dtype=bool)
        if system:
            iv_mask[-(n_iv + 1) : -1] = True
        else:
            iv_mask[-n_iv:] = True
        test(iv_mask, f"iv({' '.join(iv_vars)})")

    return results

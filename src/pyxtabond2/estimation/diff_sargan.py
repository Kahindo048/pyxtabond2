"""Difference-in-Sargan/Hansen tests of instrument subsets.

The model is refitted without one subset at a time (the system-GMM "instruments for levels",
each ``gmm()`` and ``iv()`` option, over Mata's column windows: see
``instruments.builder.ZColumns``) and its overidentification statistic is compared with that of
the full instrument set. Every matrix of a restricted model is a submatrix of the full model's
(S, Z'HZ, X'Z, Z'y): they are formed once, and each test only inverts and solves on its
columns (F.2.4). The residuals of every restricted model then go through Z in one product.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .._containers import GMMFit
from ..core.gmm import accumulate_S, gmm_solve_cross, z_cross
from ..core.linalg import _inv_or_pinv, invsym_dropped, moment_weight
from .fit import initial_moments
from .tests import chi2_p, j_form, j_statistic, sargan_sigma2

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
        if fit.Ze2 is not None:
            return j_form(fit.Ze2, fit.W2)
        return j_statistic(fit.e2, fit.Z, fit.W2)
    if robust:
        assert fit.hansen_1step_robust is not None
        return fit.hansen_1step_robust[0]
    Ze1 = fit.Ze1 if fit.Ze1 is not None else z_cross(fit.Z, fit.e1)
    return j_form(Ze1, fit.W1) / _sargan_sigma2(fit, h, orthogonal)


def _unidentified(XZ: np.ndarray, W: np.ndarray) -> int:
    """Count the parameters invsym leaves unidentified with cross products X'Z and weight W."""
    return invsym_dropped(XZ @ W @ XZ.T)[1]


@dataclass
class _FullModel:
    """Matrices of the full instrument set, of which each restricted model takes a submatrix.

    ``S``: the robust moment covariance from the one-step residuals (two-step or robust);
    ``A1``: sum of Z_i'H_iZ_i (non-robust one-step). ``unidentified``: parameters invsym leaves
    unidentified in the full model (computed on first use).
    """

    XZ: np.ndarray
    Zy: np.ndarray
    S: np.ndarray | None
    A1: np.ndarray | None
    unidentified: int | None = None


def _full_model(
    fit: GMMFit, *, twostep: bool, robust: bool, h: int, orthogonal: bool
) -> _FullModel:
    S = A1 = None
    if twostep or robust:
        S = fit.S
        if S is None:
            S = accumulate_S(fit.Z, fit.e1, fit.clusters)
            if fit.S_scale != 1.0:
                S = S * fit.S_scale
    elif fit.A1 is not None:
        A1 = fit.A1
    else:
        A1 = initial_moments(
            fit.Z,
            fit.units,
            system=fit.is_level is not None,
            h=h,
            T_span=fit.T_span,
            orthogonal=orthogonal,
            t_index=fit.t_index,
        )
    XZ = fit.XZ if fit.XZ is not None else fit.X.T @ fit.Z
    Zy = fit.Zy if fit.Zy is not None else fit.Z.T @ fit.y
    return _FullModel(XZ, Zy, S, A1)


@dataclass
class _Restricted:
    """A restricted model solved, its statistic still to compute (:func:`_statistics`)."""

    cols: np.ndarray
    W: np.ndarray
    beta: np.ndarray


def _restricted_model(
    fit: GMMFit,
    full: _FullModel,
    keep: np.ndarray,
    *,
    check_identified: bool = False,
) -> _Restricted | None:
    """Solve the model with only the instrument columns ``keep``.

    ``check_identified``: None when the restriction leaves a parameter unidentified that the
    full model identifies (Mata: ``diag0cnt(_V) == diag0cnt(*pV)``, xtabond2.mata:600).
    """
    # Stata: xtabond2.mata:1050-1090 (Diff-in-Sargan: refit on the remaining instruments)
    cols = np.flatnonzero(keep)
    block = np.ix_(cols, cols)
    if full.S is not None:
        try:
            W_rest = moment_weight(full.S[block])
        except np.linalg.LinAlgError:
            return None
    else:
        assert full.A1 is not None
        W_rest = _inv_or_pinv(full.A1[block])
    XZ_rest = full.XZ[:, cols]
    if check_identified and _identification_lost(fit, full, XZ_rest, W_rest):
        return None
    _, beta = gmm_solve_cross(XZ_rest, full.Zy[cols], W_rest)
    return _Restricted(cols, W_rest, beta)


def _statistics(
    fit: GMMFit, full: _FullModel, models: Sequence[_Restricted], *, h: int, orthogonal: bool
) -> list[float]:
    """Overidentification statistic of each restricted model, with one pass over Z."""
    if not models:
        return []
    B = np.hstack([m.beta for m in models])
    Ze = z_cross(fit.Z, fit.y - fit.X @ B)  # the residuals of every model, as columns
    sig2 = 1.0 if full.S is not None else _sargan_sigma2(fit, h, orthogonal)
    stats: list[float] = []
    for j, m in enumerate(models):
        stat = j_form(Ze[m.cols, j : j + 1], m.W)
        # Stata: xtabond2.mata:417,427-428 (S = S * sig2, sigma^2 before the small factor)
        stats.append(stat if full.S is not None else stat / sig2)
    return stats


def _identification_lost(
    fit: GMMFit, full: _FullModel, XZ_rest: np.ndarray, W_rest: np.ndarray
) -> bool:
    """Tell whether the restricted model leaves more parameters unidentified than the full one."""
    if full.unidentified is None:
        W_full = fit.W2 if fit.W2 is not None else fit.W1
        full.unidentified = _unidentified(full.XZ, W_full)
    return _unidentified(XZ_rest, W_rest) != full.unidentified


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
    test_names: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """One entry per tested subset: ``name``, ``stat_rest``, ``df_rest``, ``p_rest``,
    ``diff_stat``, ``diff_df``, ``diff_p``.

    With the subsets of the instrument builder (``fit.z_tests``, ``test_names``), the tests
    are Stata's: "GMM instruments for levels" (system GMM), then every ``gmm()`` option, then
    every ``iv()`` option, with Mata's column windows. Without them (an engine driven by hand),
    the 0.0.4 subsets: the levels instruments and the last ``iv_vars`` columns.
    """  # noqa: D205
    by_option = fit.z_tests is not None and test_names is not None
    full = _full_model(fit, twostep=twostep, robust=robust, h=h, orthogonal=orthogonal)
    tests: list[tuple[str, int, _Restricted]] = []

    def test(exclude: np.ndarray, name: str) -> None:
        if not np.any(exclude):
            return
        keep = ~exclude
        n_rest = int(np.sum(keep))
        if n_rest < fit.k_vars:
            return
        model = _restricted_model(fit, full, keep, check_identified=by_option)
        if model is not None:
            tests.append((name, n_rest - fit.k_vars, model))

    if by_option:
        # Stata: xtabond2.mata:221-243,585-611,1081-1088
        assert fit.z_tests is not None and test_names is not None
        for exclude, name in zip(fit.z_tests, test_names, strict=True):
            test(exclude, name)
    else:
        _tests_0_0_4(fit, test, system=system, iv_vars=iv_vars)

    stats = _statistics(fit, full, [m for _, _, m in tests], h=h, orthogonal=orthogonal)
    results: list[dict[str, Any]] = []
    for (name, df_rest, _), stat_rest in zip(tests, stats, strict=True):
        diff_stat = stat_full - stat_rest
        # Stata: xtabond2.mata:603-604 (the parameters the second step leaves unidentified
        # come off the difference's degrees of freedom, which can then be negative)
        diff_df = df_full - df_rest - fit.V2_omitted
        df_rest = df_full - diff_df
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
    return results


def _tests_0_0_4(
    fit: GMMFit, test: Callable[[np.ndarray, str], None], *, system: bool, iv_vars: list[str]
) -> None:
    """Run the 0.0.4 subsets (an engine driven by hand): levels instruments, ``iv_vars``."""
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

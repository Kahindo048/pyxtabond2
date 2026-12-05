"""Specification tests: Sargan, Hansen, Wald, Arellano-Bond AR(l).

Stateless: every input is passed explicitly. The arithmetic is that of 0.0.4's
``GMMEngine.get_diagnostics`` and ``get_wald_test``, moved without change;
:func:`diagnose` runs them all on a :class:`~pyxtabond2._containers.GMMFit`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.linalg
import scipy.stats as stats

from .._containers import Diagnostics, GMMFit
from ..core.hmatrix import _build_H_diff, _xform_matrix
from ..core.partition import Partition
from ..data.transforms import scatter_to_grid


def chi2_p(stat: float, df: int) -> float:
    """Upper-tail chi-squared p-value, NaN without degrees of freedom."""
    return 1.0 - stats.chi2.cdf(stat, df) if df > 0 else np.nan


def j_statistic(e: np.ndarray, Z: np.ndarray, W: np.ndarray) -> np.float64:
    """Return the quadratic form e'Z W Z'e (Hansen with W2, Sargan before scaling by sigma^2)."""
    # Stata: xtabond2.mata:420-426,525
    return (e.T @ Z @ W @ Z.T @ e)[0, 0]


def sargan_sigma2(
    e1: np.ndarray, is_level: np.ndarray, h: int, orthogonal: bool
) -> np.float64 | None:
    """sigma^2 of the one-step residuals for the Sargan test.

    ``None`` when no residual of the error equation is left (Sargan undefined).
    """
    # Stata: xtabond2.mata:201,415-419 (ErrorEq: transformed residuals unless h=1)
    if h > 1:
        e_err = e1[~is_level]
        n = int(np.sum(~is_level))
    elif np.any(is_level):
        e_err = e1[is_level]
        n = int(np.sum(is_level))
    else:
        e_err = e1
        n = len(e1)
    divisor = 1.0 if (orthogonal or h == 1) else 2.0
    if n <= 0:
        return None
    return np.sum(e_err**2) / n / divisor


def wald_test(
    beta: np.ndarray,
    V: np.ndarray,
    X: np.ndarray,
    is_level: np.ndarray | None,
    *,
    small: bool,
    robust_or_twostep: bool,
    n_clusters: int,
) -> tuple[float, int, float, str]:
    """Joint significance of the slopes: ``(stat, df, p, 'chi2' or 'F')``."""
    # Stata: xtabond2.mata:568-584
    if is_level is not None:
        is_const = np.all(X[is_level, -1] == 1) and np.all(X[~is_level, -1] == 0)
    else:
        is_const = np.all(X[:, -1] == X[0, -1])
    k_vars = X.shape[1]
    k_indep = k_vars - 1 if is_const else k_vars
    if k_indep <= 0:
        return np.nan, 0, np.nan, "chi2"

    U, s, Vh = scipy.linalg.svd(V)
    tol = 1e-12
    s_inv = np.zeros_like(s)
    valid_idx = s > (tol * s.max())
    s_inv[valid_idx] = 1.0 / s[valid_idx]
    V_inv = (Vh.T * s_inv) @ U.T
    wald_stat = (beta.T @ V_inv @ beta)[0, 0]

    if small:
        f_stat = wald_stat / k_indep
        df_resid = n_clusters - (1 if is_const else 0) if robust_or_twostep else X.shape[0] - k_vars
        return f_stat, k_indep, 1.0 - stats.f.cdf(f_stat, k_indep, df_resid), "F"
    return wald_stat, k_indep, 1.0 - stats.chi2.cdf(wald_stat, k_indep), "chi2"


def fit_wald(fit: GMMFit, *, small: bool) -> tuple[float, int, float, str]:
    """Wald test of the reported estimates of ``fit`` (last step, reported variance)."""
    # Stata: xtabond2.mata:568-584
    beta = fit.beta2 if fit.beta2 is not None else fit.beta1
    V = next(v for v in (fit.V2_robust, fit.V2, fit.V1) if v is not None)
    return wald_test(
        beta,
        V,
        fit.X,
        fit.is_level,
        small=small,
        robust_or_twostep=fit.e2 is not None or fit.V2_robust is not None,
        n_clusters=fit.N_clusters,
    )


def diagnose(
    fit: GMMFit,
    *,
    small: bool,
    h: int,
    orthogonal: bool,
    arlevels: bool,
    artests: int,
    diff_sargan: list | None = None,
) -> Diagnostics:
    """Sargan, Hansen, AR(1..artests) and Wald tests of a fitted model.

    Hansen is NaN without a second step (the one-step robust Hansen is ``fit.hansen_1step_robust``,
    read by the results as in 0.0.4).
    """
    # Stata: xtabond2.mata:415-426,525,568-584,1098-1169
    df_tests = fit.n_instruments - fit.k_vars
    is_level = fit.is_level if fit.is_level is not None else np.zeros(fit.n_obs, dtype=bool)

    hansen_stat: float
    sargan_stat: float
    if fit.e2 is not None:
        assert fit.W2 is not None
        hansen_stat = j_statistic(fit.e2, fit.Z, fit.W2)
        hansen_p = chi2_p(hansen_stat, df_tests)
    else:
        hansen_stat, hansen_p = np.nan, np.nan

    sig2 = sargan_sigma2(fit.e1, is_level, h, orthogonal)
    if sig2 is not None:
        sargan_stat = j_statistic(fit.e1, fit.Z, fit.W1) / sig2
        sargan_p = chi2_p(sargan_stat, df_tests)
    else:
        sargan_stat, sargan_p = np.nan, np.nan

    inputs = _ar_inputs(fit, is_level, h=h, orthogonal=orthogonal, arlevels=arlevels)
    ar = {lag: ar_test(inputs, lag) for lag in range(1, artests + 1)}
    return Diagnostics(
        df=df_tests,
        sargan=(sargan_stat, sargan_p),
        hansen=(hansen_stat, hansen_p),
        ar=ar,
        wald=fit_wald(fit, small=small),
        diff_sargan=diff_sargan,
    )


def _ar_inputs(
    fit: GMMFit, is_level: np.ndarray, *, h: int, orthogonal: bool, arlevels: bool
) -> ARInputs:
    """State of the fitted model that the AR(l) tests read.

    Mata's ``m2VZXA = -2 V X'Z A`` uses the non-robust variance and the weight of the final
    step, and ``*pV`` the reported variance, both *before* the ``small`` factor
    (``fit.V_unscaled``); in the non-robust one-step model ``V1 * sig2`` and ``A1 / sig2``
    cancel out, and H is scaled by sigma^2 *after* it (``sig2_v_1step``).
    """
    # Stata: xtabond2.mata:549-565,1111-1112,1165
    two_step_done = fit.beta2 is not None
    has_robust = fit.V2_robust is not None
    nonrobust_onestep = not two_step_done and not has_robust
    sig2 = 1.0
    if nonrobust_onestep and fit.sig2_v_1step is not None:
        sig2 = fit.sig2_v_1step
    V = fit.V2 if fit.V2 is not None else fit.V1
    if two_step_done and not has_robust and fit.V_unscaled is not None:
        V = fit.V_unscaled  # the reported V2 carries the small factor
    if fit.V_unscaled is not None:
        V_robust = fit.V_unscaled
    else:  # an engine driven by hand: no small factor was applied by the façade
        V_robust = fit.V2_robust if fit.V2_robust is not None else V
    W_final = fit.W2 if fit.W2 is not None else fit.W1
    W = fit.W1 / sig2 if nonrobust_onestep else W_final
    assert fit.T_span is not None, "the AR tests need T_span"
    return ARInputs(
        e=fit.e2 if fit.e2 is not None else fit.e1,
        X=fit.X,
        Z=fit.Z,
        is_level=is_level,
        t_index=fit.t_index,
        T_span=fit.T_span,
        units=fit.units,
        h=h,
        orthogonal=orthogonal,
        arlevels=arlevels,
        nonrobust_onestep=nonrobust_onestep,
        sig2=sig2,
        W=W,
        V=V,
        V_robust=V_robust,
        beta=fit.beta2 if fit.beta2 is not None else fit.beta1,
        y_lvl=fit.y_lvl,
        X_lvl=fit.X_lvl,
    )


@dataclass(frozen=True)
class ARInputs:
    """Everything the Arellano-Bond AR(l) statistic reads.

    ``V`` (with ``W``) gives Mata's ``m2VZXA`` and ``V_robust`` is Mata's ``*pV``, the reported
    variance before the ``small`` factor; ``W`` is the weight of the final step (W1/sig2 for
    the non-robust one-step model); ``sig2`` scales H in that model (1 otherwise).
    """

    e: np.ndarray
    X: np.ndarray
    Z: np.ndarray
    is_level: np.ndarray
    t_index: np.ndarray | None
    T_span: int
    units: Partition
    h: int
    orthogonal: bool
    arlevels: bool
    nonrobust_onestep: bool
    sig2: float
    W: np.ndarray
    V: np.ndarray
    V_robust: np.ndarray
    beta: np.ndarray
    y_lvl: list | None
    X_lvl: list | None


def ar_test(inp: ARInputs, lag: int) -> tuple[float, float]:
    """Arellano-Bond test for autocorrelation of order ``lag``: ``(z, p)``."""
    # Stata: xtabond2.mata:1098-1169
    if lag >= inp.T_span:
        return np.nan, np.nan
    k_vars, n_instr = inp.X.shape[1], inp.Z.shape[1]
    acc = _ARSums(np.zeros((1, k_vars)), np.zeros((1, n_instr)))
    if inp.arlevels:
        _ar_sums_levels(inp, lag, acc)
    elif inp.orthogonal:
        _ar_sums_orthogonal(inp, lag, acc)
    else:
        _ar_sums_diff(inp, lag, acc)

    m2VZXA = -2.0 * inp.V @ inp.X.T @ inp.Z @ inp.W
    d = acc.wHw + acc.Xw @ (m2VZXA @ acc.ZHw.T + inp.V_robust @ acc.Xw.T)
    if d[0, 0] <= 0:
        return np.nan, np.nan
    ar_stat = acc.ew / np.sqrt(d[0, 0])
    return ar_stat, 2.0 * stats.norm.cdf(-np.abs(ar_stat))


class _ARSums:
    """Running sums of the AR statistic over units."""

    def __init__(self, Xw: np.ndarray, ZHw: np.ndarray) -> None:
        self.ew = 0.0
        self.wHw: float | np.ndarray = 0.0
        self.Xw = Xw
        self.ZHw = ZHw


def _dense_unit(
    e_rows: np.ndarray, X_rows: np.ndarray, Z_rows: np.ndarray, t_rows: np.ndarray, T: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Residuals, regressors and instruments of a unit on the T-long calendar grid (NaN gaps)."""
    e_dense = scatter_to_grid(e_rows, t_rows, T)
    X_dense = np.full((T, X_rows.shape[1]), np.nan)
    X_dense[t_rows] = X_rows
    Z_dense = np.full((T, Z_rows.shape[1]), np.nan)
    Z_dense[t_rows] = Z_rows
    return e_dense, X_dense, Z_dense


def _add_unit(
    inp: ARInputs,
    acc: _ARSums,
    lag: int,
    grids: tuple[np.ndarray, np.ndarray, np.ndarray],
    H: np.ndarray,
    C: np.ndarray,
    e_unit: np.ndarray,
    Z_unit: np.ndarray,
) -> None:
    """Add one unit's terms (the diff and levels cases share this arithmetic)."""
    e_dense, X_dense, Z_dense = grids
    T = inp.T_span
    w_i = np.full(T, np.nan)
    if lag < T:
        w_i[lag:] = e_dense[:-lag]
    valid = ~np.isnan(w_i) & ~np.isnan(e_dense)
    if np.sum(valid) <= 0:
        return
    ew_i = np.sum(w_i[valid] * e_dense[valid])
    acc.ew += ew_i
    acc.Xw = acc.Xw + w_i[valid].reshape(1, -1) @ X_dense[valid]
    if inp.nonrobust_onestep:
        H_scaled = H * inp.sig2
        C_scaled = C * inp.sig2
        w_val = w_i[valid].reshape(-1, 1)
        H_val = H_scaled[np.ix_(valid, valid)]
        C_cross = C_scaled[valid, :]
        acc.wHw = acc.wHw + (w_val.T @ H_val @ w_val)[0, 0]
        # Zero, not NaN: an absent period still has a (zero) column in C_cross
        # (xtabond2.mata zeroes the rows outside touse2).
        acc.ZHw = acc.ZHw + (w_val.T @ C_cross @ np.nan_to_num(Z_dense))
    else:
        acc.wHw = acc.wHw + ew_i**2
        acc.ZHw = acc.ZHw + ew_i * (e_unit.reshape(1, -1) @ Z_unit)


def _ar_sums_levels(inp: ARInputs, lag: int, acc: _ARSums) -> None:
    """``arlevels``: levels residuals, H forced to the identity (psi keeps the model's h)."""
    # Stata: xtabond2.mata:1111-1113 (H = _H(arlevels?1:h, ...), psit = _H(h, ...))
    T = inp.T_span
    H = np.eye(T, dtype=np.float64)
    C = H if inp.h == 1 else _build_H_diff(T)
    for g in range(inp.units.n_groups):
        rows = inp.units.rows(g)
        e_g = inp.e[rows].flatten()
        Z_g = inp.Z[rows]
        lev = inp.is_level[rows]
        assert inp.t_index is not None
        t_lev = (inp.t_index[rows][lev] - T).astype(np.int64)
        grids = _dense_unit(e_g[lev], inp.X[rows][lev], Z_g[lev], t_lev, T)
        _add_unit(inp, acc, lag, grids, H, C, e_g, Z_g)


def _ar_sums_diff(inp: ARInputs, lag: int, acc: _ARSums) -> None:
    """First-difference residuals (the default)."""
    T = inp.T_span
    H = np.eye(T, dtype=np.float64) if inp.h == 1 else _build_H_diff(T)
    for g in range(inp.units.n_groups):
        rows = inp.units.rows(g)
        e_g = inp.e[rows].flatten()
        Z_g = inp.Z[rows]
        dif = ~inp.is_level[rows]
        assert inp.t_index is not None
        t_dif = inp.t_index[rows][dif].astype(np.int64)
        grids = _dense_unit(e_g[dif], inp.X[rows][dif], Z_g[dif], t_dif, T)
        _add_unit(inp, acc, lag, grids, H, H, e_g, Z_g)


def _ar_sums_orthogonal(inp: ARInputs, lag: int, acc: _ARSums) -> None:  # noqa: C901
    """``orthogonal``: the AR test differences the levels residuals (Mata's FOD branch)."""
    # Stata: xtabond2.mata:1098-1169 (orthogonal: residuals re-differenced from levels)
    T = inp.T_span
    k_vars, n_instr = inp.X.shape[1], inp.Z.shape[1]
    Ml, Mr = _xform_matrix(0, T), _xform_matrix(1, T)
    H_full = Ml.T @ Ml
    if inp.nonrobust_onestep:
        H_full = H_full * inp.sig2
    assert inp.y_lvl is not None and inp.X_lvl is not None
    beta = inp.beta
    for g in range(inp.units.n_groups):
        rows = inp.units.rows(g)
        y_lvl_g = inp.y_lvl[g].flatten()
        X_lvl_g = inp.X_lvl[g]
        if len(beta) > X_lvl_g.shape[1]:
            e_lvl_g = y_lvl_g - X_lvl_g @ beta[:-1].flatten() - beta[-1]
        else:
            e_lvl_g = y_lvl_g - X_lvl_g @ beta.flatten()

        e_diff_full = np.zeros(T, dtype=np.float64)
        diff_raw = e_lvl_g[1:] - e_lvl_g[:-1]
        if len(diff_raw) > 0:
            e_diff_full[-len(diff_raw) :] = np.nan_to_num(diff_raw)

        touse = np.zeros(T, dtype=bool)
        dif = ~inp.is_level[rows]
        Z_diff_g = inp.Z[rows][dif]
        t_idx_g: np.ndarray | None = None
        if inp.t_index is not None:
            t_idx_g = inp.t_index[rows][dif].astype(np.int64)
            valid_z = t_idx_g < T
            t_idx_g = t_idx_g[valid_z]
            touse[t_idx_g] = True
            Z_aligned = Z_diff_g[valid_z]
        else:
            n_valid = int(np.sum(dif))
            if n_valid > 0:
                touse[-n_valid:] = True
            Z_aligned = Z_diff_g

        w = e_diff_full * touse
        wl = np.zeros(T, dtype=np.float64)
        if lag < T:
            wl[lag:] = e_diff_full[:-lag]
        wl = wl * touse
        ew_i = np.sum(w * wl)
        acc.ew += ew_i

        X_diff_full = np.zeros((T, k_vars), dtype=np.float64)
        X_lvl_diff = X_lvl_g[1:] - X_lvl_g[:-1]
        if len(X_lvl_diff) > 0:
            if X_lvl_g.shape[1] == k_vars - 1:
                X_diff_full[-len(X_lvl_diff) :, :-1] = np.nan_to_num(X_lvl_diff)
            else:
                X_diff_full[-len(X_lvl_diff) :] = np.nan_to_num(X_lvl_diff)
        acc.Xw = acc.Xw + wl.reshape(1, -1) @ X_diff_full

        if inp.nonrobust_onestep:
            acc.wHw = acc.wHw + (wl.T @ H_full @ wl)
            psiw = (Mr.T @ Ml) @ wl * inp.sig2
            Z_diff_full = np.zeros((T, n_instr), dtype=np.float64)
            if t_idx_g is not None and len(Z_aligned) > 0:
                Z_diff_full[t_idx_g] = Z_aligned
            elif len(Z_aligned) > 0:
                Z_diff_full[-len(Z_aligned) :] = Z_aligned
            acc.ZHw = acc.ZHw + (Z_diff_full.T @ psiw).reshape(1, -1)
        else:
            acc.wHw = acc.wHw + ew_i**2
            acc.ZHw = acc.ZHw + ew_i * (inp.e[rows].flatten().reshape(1, -1) @ inp.Z[rows])

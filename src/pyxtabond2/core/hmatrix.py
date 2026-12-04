"""H matrices of the one-step weighting matrix (difference, FOD, system) and FOD transforms."""

import numpy as np


def _build_H_diff_block(T_span: int) -> np.ndarray:
    """Stata h=3 differenced-equation covariance block."""
    H_diff = np.eye(T_span, dtype=np.float64) * 2.0
    if T_span > 1:
        i = np.arange(T_span - 1)
        H_diff[i, i + 1] = -1.0
        H_diff[i + 1, i] = -1.0
    H_diff[0, 0] = 1.0
    return H_diff


def _build_H_full_system(T_span: int, orthogonal: bool) -> np.ndarray:
    """Full 2T x 2T H matrix for system GMM."""
    H_full = np.eye(2 * T_span, dtype=np.float64)
    if orthogonal:
        for t_d in range(1, T_span):
            t_source = t_d - 1
            future_count = T_span - 1 - t_source
            if future_count > 0:
                c_val = np.sqrt(future_count / (future_count + 1.0))
                H_full[t_d, T_span + t_source] = c_val
                H_full[T_span + t_source, t_d] = c_val
                inv_fc = -c_val / future_count
                for k in range(t_source + 1, T_span):
                    H_full[t_d, T_span + k] = inv_fc
                    H_full[T_span + k, t_d] = inv_fc
    else:
        H_diff = _build_H_diff_block(T_span)
        H_full[:T_span, :T_span] = H_diff
        i = np.arange(T_span)
        H_full[i, T_span + i] = 1.0
        H_full[T_span + i, i] = 1.0
        if T_span > 1:
            i2 = np.arange(T_span - 1)
            H_full[i2 + 1, T_span + i2] = -1.0
            H_full[T_span + i2, i2 + 1] = -1.0
    return H_full


def _build_H(h: int, T_span: int, orthogonal: bool) -> np.ndarray:
    """
    General h(#) weighting-matrix construction, matching Stata's
    ``xtabond2.mata::_H``. Always returns the full 2*T_span x 2*T_span
    matrix; for a Difference GMM model only the top-left T_span x T_span
    block is ever indexed into (via ``t_index``), so this single
    construction serves both model types -- exactly as the existing h=3
    default already did via :func:`_build_H_full_system`.

    h=3 (default) models the known cross-covariance between the
    differenced/orthogonal-deviations equation and the levels equation.
    h=2 assumes that covariance is zero (block-diagonal). h=1 assumes no
    serial-correlation structure at all (identity). h=2 and h=3 coincide
    for a pure Difference GMM model.
    """
    if h == 1:
        return np.eye(2 * T_span, dtype=np.float64)
    if h == 3:
        return _build_H_full_system(T_span, orthogonal)

    # h == 2: zero out the h=3 cross-covariance between the two blocks.
    top = np.eye(T_span, dtype=np.float64) if orthogonal else _build_H_diff_block(T_span)
    H_full = np.eye(2 * T_span, dtype=np.float64)
    H_full[:T_span, :T_span] = top
    return H_full


def _build_H_diff(n_diff: int) -> np.ndarray:
    H = np.eye(n_diff, dtype=np.float64) * 2.0
    if n_diff > 1:
        i = np.arange(n_diff - 1)
        H[i, i + 1] = -1.0
        H[i + 1, i] = -1.0
    return H


def _xform_matrix(xform_type: int, T: int) -> np.ndarray:
    M = np.eye(T, dtype=np.float64)
    if xform_type == 1:
        M_lag = np.zeros((T, T), dtype=np.float64)
        M_lag[:-1, :] = M[1:, :]
        M = M_lag
        for r in range(T - 1, 0, -1):
            M[r:, r] = -1.0 / (T - r)
        col_norms = np.sqrt(np.sum(M ** 2, axis=0))
        col_norms[col_norms == 0] = 1.0
        return M / col_norms
    M_lag = np.zeros((T, T), dtype=np.float64)
    M_lag[:-1, :] = M[1:, :]
    M = M - M_lag
    M[0, 0] = 0.0
    return M

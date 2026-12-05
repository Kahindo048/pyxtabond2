"""GMM building blocks: moment accumulation, one-step weight, GMM solve, Windmeijer.

Pure functions on arrays and :class:`~pyxtabond2.core.partition.Partition` objects, without
any notion of panel options. The arithmetic follows 0.0.4 operation for operation (block E is
a move, checked bit for bit); the speed-ups come in block F.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .linalg import _inv_or_pinv
from .partition import Partition


def _accumulate_ZeZe(Z: np.ndarray, e: np.ndarray, group_masks: Sequence[np.ndarray]) -> np.ndarray:  # noqa: N802
    """Sum of the group outer products (Z_g'e_g)(Z_g'e_g)' over boolean masks (0.0.4 helper).

    Kept for the 0.0.4 import paths; the package itself uses :func:`accumulate_S`.
    """
    n_instr = Z.shape[1]
    S = np.zeros((n_instr, n_instr), dtype=np.float64)
    e_flat = e.reshape(-1)
    for mask in group_masks:
        Ze = Z[mask].T @ e_flat[mask]
        S += np.outer(Ze, Ze)
    return S


def accumulate_S(Z: np.ndarray, e: np.ndarray, groups: Partition) -> np.ndarray:  # noqa: N802
    """Robust moment covariance, the sum over groups of (Z_g'e_g)(Z_g'e_g)'.

    Groups are units (``robust``, two-step) or clusters (``cluster()``).
    """
    # Stata: xtabond2.mata:428-460
    n_instr = Z.shape[1]
    S = np.zeros((n_instr, n_instr), dtype=np.float64)
    e_flat = e.reshape(-1)
    for g in range(groups.n_groups):
        rows = groups.rows(g)
        Ze = Z[rows].T @ e_flat[rows]
        S += np.outer(Ze, Ze)
    return S


def one_step_weight(
    Z: np.ndarray,
    units: Partition,
    H_full: np.ndarray | None,
    t_index: np.ndarray | None,
) -> np.ndarray:
    """One-step weight A1 = (sum over units of Z_i' H_i Z_i)^-1.

    ``H_full`` is the 2T x 2T matrix of ``h()`` (``None``: Z_i'Z_i, the 0.0.4 path for a
    system without equation labels); ``H_i`` is its submatrix at the unit's ``t_index``
    (identity when ``t_index`` is ``None``).
    """
    # Stata: xtabond2.mata:382-412
    n_instr = Z.shape[1]
    S1 = np.zeros((n_instr, n_instr), dtype=np.float64)
    if H_full is None:
        for g in range(units.n_groups):
            Z_g = Z[units.rows(g)]
            S1 += Z_g.T @ Z_g
        return _inv_or_pinv(S1)
    for g in range(units.n_groups):
        rows = units.rows(g)
        Z_g = Z[rows]
        if t_index is not None:
            t_idx_g = t_index[rows].astype(np.int64)
            H_g = H_full[np.ix_(t_idx_g, t_idx_g)]
        else:
            H_g = np.eye(len(Z_g), dtype=np.float64)
        S1 += Z_g.T @ H_g @ Z_g
    return _inv_or_pinv(S1)


def gmm_solve(
    X: np.ndarray, Z: np.ndarray, y: np.ndarray, W: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """GMM estimate for weight ``W``: ``(V, beta, e)`` with V = (X'Z W Z'X)^+ (symmetrised)."""
    # Stata: xtabond2.mata:412-414,465-468
    XZ = X.T @ Z
    Zy = Z.T @ y
    XZ_W_ZX = XZ @ W @ XZ.T
    V = np.linalg.pinv((XZ_W_ZX + XZ_W_ZX.T) / 2.0)
    beta = V @ XZ @ W @ Zy
    e = y - X @ beta
    return V, beta, e


def windmeijer(
    X: np.ndarray,
    Z: np.ndarray,
    W1: np.ndarray,
    V1: np.ndarray,
    e1: np.ndarray,
    S2: np.ndarray,
    W2: np.ndarray,
    V2: np.ndarray,
    e2: np.ndarray,
    clusters: Partition,
    scale: float = 1.0,
) -> np.ndarray:
    """Windmeijer (2005) corrected two-step variance, symmetrised, before ``small``.

    ``scale`` multiplies each cluster's term of D as it multiplies S2 (``small`` with
    ``cluster()``: N_c/(N_c - 1)).
    """
    # Stata: xtabond2.mata:486-523
    XZ = X.T @ Z
    VZXA1 = V1 @ XZ @ W1
    V1_robust = VZXA1 @ S2 @ VZXA1.T
    V1_robust = (V1_robust + V1_robust.T) / 2.0

    D_sum = np.zeros((Z.shape[1], X.shape[1]), dtype=np.float64)
    A2Ze = W2 @ Z.T @ e2
    for g in range(clusters.n_groups):
        rows = clusters.rows(g)
        Z_g = Z[rows]
        X_g = X[rows]
        e1_g = e1[rows]
        Ze1 = e1_g.T @ Z_g
        ZXi = Z_g.T @ X_g
        scalar_part = (Ze1 @ A2Ze)[0, 0]
        D_sum += scalar_part * ZXi + (Ze1.T @ A2Ze.T) @ ZXi
    if scale != 1.0:
        # Stata: xtabond2.mata:499,508
        D_sum = D_sum * scale

    D = V2 @ XZ @ W2 @ D_sum
    V2_robust = V2 + D @ V1_robust @ D.T + 2.0 * (D @ V2)
    return (V2_robust + V2_robust.T) / 2.0

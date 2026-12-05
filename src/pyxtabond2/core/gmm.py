"""GMM building blocks: moment accumulation, one-step weight, GMM solve, Windmeijer.

Pure functions on arrays and :class:`~pyxtabond2.core.partition.Partition` objects, without
any notion of panel options. The sums over groups are taken in one pass by the kernels of
:mod:`pyxtabond2.kernels.moments`, then turned into k x k matrices by a single product
(F.2.1): the same sums as 0.0.4's loop over groups, added in another order (last bits only).
Z'Z and Z'HZ skip the zero entries of Z when it is sparse enough (F.2.6), as Z is when its
GMM-style instruments are not collapsed.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..kernels.moments import block_h_product, row_nonzeros, sparse_h_gram, weighted_group_sums
from .linalg import _inv_or_pinv, invsym_dropped
from .partition import Partition


def _symmetric(A: np.ndarray) -> np.ndarray:
    return (A + A.T) / 2.0


def group_moments(Z: np.ndarray, e: np.ndarray, groups: Partition) -> np.ndarray:
    """Z_g'e_g of every group, one row per group (G x k)."""
    return weighted_group_sums(
        np.ascontiguousarray(Z, dtype=np.float64),
        np.ascontiguousarray(e.reshape(-1), dtype=np.float64),
        groups.offsets,
        groups.kernel_order,
    )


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
    M = group_moments(Z, e, groups)
    return _symmetric(M.T @ M)


# Below this share of non-zero entries, Z'Z and Z'HZ go through the non-zero entries of Z
# rather than a dense product (measured crossing well above it; the dense product wins on
# collapsed instruments, a third of Z or more).
_SPARSE_DENSITY = 0.1
# Groups are summed in at most this many blocks, each into its own matrix...
_GRAM_CHUNKS = 16
# ...that hold together at most this many bytes.
_GRAM_BYTES = 1 << 28


def _sparse_rows(Z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Z by rows (:func:`row_nonzeros`) when its density, on a sample of rows, is low.

    The sample is made of blocks of consecutive rows, each covering whole units: rows taken
    at a fixed step can fall on the same period of every unit (the step a multiple of the
    rows of a unit), whose instruments are not those of the others.
    """
    n, m = Z.shape
    if n == 0 or m == 0:
        return None
    block = 256
    starts = np.unique(np.linspace(0, max(0, n - block), 8).astype(np.int64))
    nonzero = sum(np.count_nonzero(Z[s : s + block]) for s in starts)
    size = sum(min(block, n - s) for s in starts) * m
    if nonzero >= _SPARSE_DENSITY * size:
        return None
    return row_nonzeros(np.ascontiguousarray(Z, dtype=np.float64))


def _n_chunks(n_groups: int, m: int) -> int:
    return max(1, min(_GRAM_CHUNKS, n_groups, _GRAM_BYTES // (8 * m * m)))


def gram(Z: np.ndarray) -> np.ndarray:
    """Z'Z, symmetric."""
    rows = _sparse_rows(Z)
    if rows is None:
        return _symmetric(Z.T @ Z)
    n, m = Z.shape
    chunks = _n_chunks(n, m)
    offsets = (np.arange(chunks + 1, dtype=np.int64) * n) // chunks
    empty = np.zeros(0, dtype=np.int64)
    G = sparse_h_gram(*rows, m, offsets, empty, empty, np.zeros((0, 0)), False, chunks)
    return _symmetric(G)


def one_step_moments(
    Z: np.ndarray,
    units: Partition,
    H_full: np.ndarray | None,
    t_index: np.ndarray | None,
) -> np.ndarray:
    """Sum over units of Z_i' H_i Z_i, the matrix that :func:`one_step_weight` inverts."""
    # Stata: xtabond2.mata:382-412
    if H_full is None or t_index is None:
        return gram(Z)
    rows = _sparse_rows(Z)
    if rows is not None:
        G = sparse_h_gram(
            *rows,
            Z.shape[1],
            units.offsets,
            units.kernel_order,
            np.ascontiguousarray(t_index, dtype=np.int64),
            np.ascontiguousarray(H_full, dtype=np.float64),
            True,
            _n_chunks(units.n_groups, Z.shape[1]),
        )
        return _symmetric(G)
    HZ = block_h_product(
        np.ascontiguousarray(Z, dtype=np.float64),
        units.offsets,
        units.kernel_order,
        np.ascontiguousarray(t_index, dtype=np.int64),
        np.ascontiguousarray(H_full),
    )
    return _symmetric(Z.T @ HZ)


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
    return _inv_or_pinv(one_step_moments(Z, units, H_full, t_index))


def z_cross(Z: np.ndarray, *blocks: np.ndarray) -> np.ndarray:
    """Z'[B_1 ... B_k] in one pass over Z: ``m x (columns of the blocks)``.

    Each block is an n-vector or an ``n x j`` matrix. The blocks go into one matrix of at least
    two columns (a single vector gets a zero column): OpenBLAS computes Z'v for one vector on
    a single thread, a product with two columns on all of them, 2.5 times faster on the same
    data (F.2; 27 ms against 11 ms for Z of 370000 x 40). The products of the fit and of its
    tests are grouped that way, which changes last bits only.
    """
    n = Z.shape[0]
    cols = [b.reshape(n, -1) for b in blocks]
    width = sum(c.shape[1] for c in cols)
    B = np.zeros((n, max(width, 2)), dtype=np.float64, order="F")
    start = 0
    for c in cols:
        B[:, start : start + c.shape[1]] = c
        start += c.shape[1]
    return (Z.T @ B)[:, :width]


def gmm_solve_cross(XZ: np.ndarray, Zy: np.ndarray, W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """GMM estimate from the cross products X'Z and Z'y: ``(V, beta)``.

    V is Mata's ``invsym(X'Z W Z'X)`` when that drops a pivot: the coefficient of each dropped
    column is 0 with a zero row and column of V, what Stata reports as "(omitted)" (a
    two-step weight from fewer clusters than regressors, for instance). Otherwise the matrix
    is regular and ``pinv`` keeps the results of 0.0.4 to the last bit.
    """
    # Stata: xtabond2.mata:412-414,476-477
    XZ_W_ZX = XZ @ W @ XZ.T
    XZ_W_ZX = (XZ_W_ZX + XZ_W_ZX.T) / 2.0
    V, dropped = invsym_dropped(XZ_W_ZX)
    if not dropped:
        V = np.linalg.pinv(XZ_W_ZX)
    beta = V @ XZ @ W @ Zy
    return V, beta


def gmm_solve(
    X: np.ndarray, Z: np.ndarray, y: np.ndarray, W: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """GMM estimate for weight ``W``: ``(V, beta, e)`` with V = (X'Z W Z'X)^+ (symmetrised)."""
    # Stata: xtabond2.mata:412-414,465-468
    V, beta = gmm_solve_cross(X.T @ Z, Z.T @ y, W)
    return V, beta, y - X @ beta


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
    *,
    XZ: np.ndarray | None = None,
    M1: np.ndarray | None = None,
    Ze2: np.ndarray | None = None,
) -> np.ndarray:
    """Windmeijer (2005) corrected two-step variance, symmetrised, before ``small``.

    ``scale`` multiplies each cluster's term of D as it multiplies S2 (``small`` with
    ``cluster()``: N_c/(N_c - 1)). ``XZ`` (X'Z), ``M1`` (``group_moments(Z, e1, clusters)``,
    the rows behind S2) and ``Ze2`` (Z'e2) are computed when not given.
    """
    # Stata: xtabond2.mata:486-523
    if XZ is None:
        XZ = X.T @ Z
    VZXA1 = V1 @ XZ @ W1
    V1_robust = VZXA1 @ S2 @ VZXA1.T
    V1_robust = (V1_robust + V1_robust.T) / 2.0

    # D_sum = sum over clusters of (Z_g'e1_g . a) Z_g'X_g + (Z_g'e1_g) (a' Z_g'X_g), a = A2 Z'e2:
    # the first term weights each row by its cluster's scalar, the second sums (Z_g a)' X_g.
    if Ze2 is None:
        Ze2 = z_cross(Z, e2)
    A2Ze = W2 @ Ze2  # not (W2 @ Z.T) @ e2, a k x n product
    a = A2Ze.reshape(-1)
    if M1 is None:
        M1 = group_moments(Z, e1, clusters)
    s_row = (M1 @ a)[clusters.group_of_rows()]
    Q = weighted_group_sums(
        np.ascontiguousarray(X, dtype=np.float64), Z @ a, clusters.offsets, clusters.kernel_order
    )
    D_sum = Z.T @ (X * s_row[:, None]) + M1.T @ Q
    if scale != 1.0:
        # Stata: xtabond2.mata:499,508
        D_sum = D_sum * scale

    D = V2 @ XZ @ W2 @ D_sum
    V2_robust = V2 + D @ V1_robust @ D.T + 2.0 * (D @ V2)
    return (V2_robust + V2_robust.T) / 2.0

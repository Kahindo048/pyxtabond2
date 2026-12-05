"""Per-group sums of the GMM moments, in one pass over the rows (plan points E.3.2 and F.2.1).

Rows are split into groups (panel units or clusters) as a
:class:`~pyxtabond2.core.partition.Partition` stores them: group ``g`` holds the rows
``order[offsets[g]:offsets[g + 1]]``, or the range ``offsets[g]:offsets[g + 1]`` when ``order``
is empty (rows already stored group after group). Each kernel writes the output of a group
from one thread, in row order, so its results do not depend on the number of threads.
"""

from __future__ import annotations

import numpy as np

from ._jit import pjit, prange


@pjit
def weighted_group_sums(
    values: np.ndarray, weights: np.ndarray, offsets: np.ndarray, order: np.ndarray
) -> np.ndarray:
    """Sum over the rows r of each group of ``weights[r] * values[r]``.

    Stata: xtabond2.mata:428-460 (per-group Z_i'e_i of the robust moment covariance).

    Parameters
    ----------
    values : ndarray of float64, shape (n, m)
        One row per observation.
    weights : ndarray of float64, shape (n,)
        Weight of each row.
    offsets : ndarray of int64, shape (G + 1,)
        Group ``g`` spans positions ``offsets[g]:offsets[g + 1]``.
    order : ndarray of int64, shape (n,) or (0,)
        Row at each position; empty when position and row coincide.

    Returns
    -------
    ndarray of float64, shape (G, m)
        Row ``g`` is the weighted sum of the rows of group ``g``.
    """
    n_groups = len(offsets) - 1
    m = values.shape[1]
    contiguous = len(order) == 0
    out = np.zeros((n_groups, m), dtype=np.float64)
    for g in prange(n_groups):
        for p in range(offsets[g], offsets[g + 1]):
            r = p if contiguous else order[p]
            w = weights[r]
            for j in range(m):
                out[g, j] += w * values[r, j]
    return out


@pjit
def block_h_product(
    Z: np.ndarray, offsets: np.ndarray, order: np.ndarray, t_index: np.ndarray, H: np.ndarray
) -> np.ndarray:
    """Rows of diag(H_1, ..., H_G) Z, where H_g = H[t_g, t_g] for the periods t_g of group g.

    Row r of group g becomes the sum over the rows s of g of ``H[t_index[r], t_index[s]] * Z[s]``
    (terms with a zero entry of H are skipped: Z is finite).

    Stata: xtabond2.mata:382-412 (Z_i' H_i Z_i of the one-step weight).

    Parameters
    ----------
    Z : ndarray of float64, shape (n, m)
        Instruments, one row per observation.
    offsets, order : ndarray of int64
        The groups, as in :func:`weighted_group_sums`.
    t_index : ndarray of int64, shape (n,)
        Row and column of H of each observation.
    H : ndarray of float64, shape (q, q)
        The h() matrix on the calendar grid.

    Returns
    -------
    ndarray of float64, shape (n, m)
        H_g Z_g in the rows of each group.
    """
    n_groups = len(offsets) - 1
    m = Z.shape[1]
    contiguous = len(order) == 0
    out = np.zeros(Z.shape, dtype=np.float64)
    for g in prange(n_groups):
        for p in range(offsets[g], offsets[g + 1]):
            r = p if contiguous else order[p]
            tr = t_index[r]
            for q in range(offsets[g], offsets[g + 1]):
                s = q if contiguous else order[q]
                h = H[tr, t_index[s]]
                if h != 0.0:
                    for j in range(m):
                        out[r, j] += h * Z[s, j]
    return out


@pjit
def row_nonzeros(Z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Non-zero entries of Z row by row, in compressed sparse row form.

    Stata: xtabond2.mata:382-412 (Z, whose GMM-style columns are mostly zero).

    Parameters
    ----------
    Z : ndarray of float64, shape (n, m)

    Returns
    -------
    indptr : ndarray of int64, shape (n + 1,)
        Row r's entries are at positions ``indptr[r]:indptr[r + 1]``.
    indices : ndarray of int64
        Column of each entry, increasing within a row.
    values : ndarray of float64
        Value of each entry.
    """
    n, m = Z.shape
    counts = np.zeros(n + 1, dtype=np.int64)
    for r in prange(n):
        c = 0
        for j in range(m):
            if Z[r, j] != 0.0:
                c += 1
        counts[r + 1] = c
    indptr = np.cumsum(counts)
    indices = np.empty(indptr[n], dtype=np.int64)
    values = np.empty(indptr[n], dtype=np.float64)
    for r in prange(n):
        p = indptr[r]
        for j in range(m):
            v = Z[r, j]
            if v != 0.0:
                indices[p] = j
                values[p] = v
                p += 1
    return indptr, indices, values


@pjit
def sparse_h_gram(
    indptr: np.ndarray,
    indices: np.ndarray,
    values: np.ndarray,
    m: int,
    offsets: np.ndarray,
    order: np.ndarray,
    t_index: np.ndarray,
    H: np.ndarray,
    use_h: bool,
    n_chunks: int,
) -> np.ndarray:
    """Sum over groups of Z_g' H_g Z_g (``use_h``) or Z'Z, from the rows of :func:`row_nonzeros`.

    Each pair of rows r, s of a group with ``h = H[t_index[r], t_index[s]] != 0`` adds
    ``h * z_r z_s'``, entry by entry over their non-zero columns. Groups are split into
    ``n_chunks`` consecutive blocks, each summed into its own matrix; the blocks are then added
    in order, so the result depends on ``n_chunks`` but not on the number of threads.

    Stata: xtabond2.mata:382-412 (Z_i' H_i Z_i of the one-step weight).

    Parameters
    ----------
    indptr, indices, values : ndarray
        Z by rows, as :func:`row_nonzeros` returns it.
    m : int
        Number of columns of Z.
    offsets, order : ndarray of int64
        The groups, as in :func:`weighted_group_sums`.
    t_index : ndarray of int64, shape (n,)
        Row and column of H of each observation (unused without ``use_h``).
    H : ndarray of float64, shape (q, q)
        The h() matrix on the calendar grid (unused without ``use_h``).
    use_h : bool
        False: H_g is the identity, the sum is Z'Z.
    n_chunks : int
        Number of blocks of groups, at least 1.

    Returns
    -------
    ndarray of float64, shape (m, m)
    """
    n_groups = len(offsets) - 1
    contiguous = len(order) == 0
    partial = np.zeros((n_chunks, m, m), dtype=np.float64)
    for c in prange(n_chunks):
        acc = partial[c]
        for g in range(c * n_groups // n_chunks, (c + 1) * n_groups // n_chunks):
            for p in range(offsets[g], offsets[g + 1]):
                r = p if contiguous else order[p]
                if not use_h:
                    for a in range(indptr[r], indptr[r + 1]):
                        ia = indices[a]
                        va = values[a]
                        for b in range(indptr[r], indptr[r + 1]):
                            acc[ia, indices[b]] += va * values[b]
                    continue
                tr = t_index[r]
                for q in range(offsets[g], offsets[g + 1]):
                    s = q if contiguous else order[q]
                    h = H[tr, t_index[s]]
                    if h == 0.0:
                        continue
                    for a in range(indptr[r], indptr[r + 1]):
                        ia = indices[a]
                        va = h * values[a]
                        for b in range(indptr[s], indptr[s + 1]):
                            acc[ia, indices[b]] += va * values[b]
    out = np.zeros((m, m), dtype=np.float64)
    for c in range(n_chunks):
        out += partial[c]
    return out


@pjit
def take_block(Z: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """``Z[np.ix_(rows, cols)]``, copied row by row in parallel.

    Stata: xtabond2.mata:300-310 (Z on the estimation sample, without its all-zero columns).

    Parameters
    ----------
    Z : ndarray of float64, shape (n, m)
    rows, cols : ndarray of int64
        Rows and columns kept, in their output order.

    Returns
    -------
    ndarray of float64, shape (len(rows), len(cols))
    """
    out = np.empty((len(rows), len(cols)), dtype=np.float64)
    for i in prange(len(rows)):
        r = rows[i]
        for j in range(len(cols)):
            out[i, j] = Z[r, cols[j]]
    return out


@pjit
def complete_rows(y: np.ndarray, X: np.ndarray, Z: np.ndarray, z_rows: np.ndarray) -> np.ndarray:
    """Rows with no missing value in y, X or Z, in one parallel pass.

    Stata: xtabond2.mata:225-260 (``touse``: the estimation sample).

    Parameters
    ----------
    y : ndarray of float64, shape (n,)
    X : ndarray of float64, shape (n, k)
    Z : ndarray of float64, shape (n_z, m)
    z_rows : ndarray of int64, shape (n,)
        The row of ``Z`` of each row of y and X.

    Returns
    -------
    ndarray of bool, shape (n,)
    """
    n = len(y)
    out = np.empty(n, dtype=np.bool_)
    for i in prange(n):
        ok = not np.isnan(y[i])
        j = 0
        while ok and j < X.shape[1]:
            ok = not np.isnan(X[i, j])
            j += 1
        j = 0
        r = z_rows[i]
        while ok and j < Z.shape[1]:
            ok = not np.isnan(Z[r, j])
            j += 1
        out[i] = ok
    return out


@pjit
def nonzero_columns(Z: np.ndarray, rows: np.ndarray, n_chunks: int) -> np.ndarray:
    """Columns of ``Z`` with a non-zero value on ``rows``: ``np.any(Z[rows] != 0, axis=0)``.

    The rows are cut into ``n_chunks`` fixed blocks, each flagged by one thread, then the
    flags are combined (a logical or: the same result for any number of threads).

    Stata: xtabond2.mata:300-310 (instruments with no non-zero value are dropped).

    Parameters
    ----------
    Z : ndarray of float64, shape (n, m)
    rows : ndarray of int64
        The rows looked at.
    n_chunks : int
        The number of blocks of rows.

    Returns
    -------
    ndarray of bool, shape (m,)
    """
    n, m = len(rows), Z.shape[1]
    flags = np.zeros((n_chunks, m), dtype=np.bool_)
    for c in prange(n_chunks):
        for i in range(c * n // n_chunks, (c + 1) * n // n_chunks):
            r = rows[i]
            for j in range(m):
                if Z[r, j] != 0.0:
                    flags[c, j] = True
    out = np.zeros(m, dtype=np.bool_)
    for c in range(n_chunks):
        for j in range(m):
            out[j] = out[j] or flags[c, j]
    return out

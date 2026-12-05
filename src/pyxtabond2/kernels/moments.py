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

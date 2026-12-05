"""NumPy versions of the moment kernels, for the equivalence tests."""

from __future__ import annotations

import numpy as np


def _rows(offsets: np.ndarray, order: np.ndarray, g: int) -> np.ndarray:
    start, end = int(offsets[g]), int(offsets[g + 1])
    return np.arange(start, end) if len(order) == 0 else order[start:end]


def weighted_group_sums_python(
    values: np.ndarray, weights: np.ndarray, offsets: np.ndarray, order: np.ndarray
) -> np.ndarray:
    """Do the same as :func:`pyxtabond2.kernels.moments.weighted_group_sums`."""
    out = np.zeros((len(offsets) - 1, values.shape[1]))
    for g in range(len(offsets) - 1):
        rows = _rows(offsets, order, g)
        out[g] = weights[rows] @ values[rows]
    return out


def block_h_product_python(
    Z: np.ndarray, offsets: np.ndarray, order: np.ndarray, t_index: np.ndarray, H: np.ndarray
) -> np.ndarray:
    """Do the same as :func:`pyxtabond2.kernels.moments.block_h_product`."""
    out = np.zeros(Z.shape)
    for g in range(len(offsets) - 1):
        rows = _rows(offsets, order, g)
        t = t_index[rows]
        out[rows] = H[np.ix_(t, t)] @ Z[rows]
    return out


def row_nonzeros_python(Z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Do the same as :func:`pyxtabond2.kernels.moments.row_nonzeros`."""
    rows, cols = np.nonzero(Z)
    indptr = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=Z.shape[0]))])
    return indptr.astype(np.int64), cols.astype(np.int64), Z[rows, cols]


def sparse_h_gram_python(
    Z: np.ndarray,
    offsets: np.ndarray,
    order: np.ndarray,
    t_index: np.ndarray,
    H: np.ndarray,
    use_h: bool,
) -> np.ndarray:
    """Do the same as :func:`pyxtabond2.kernels.moments.sparse_h_gram`, from Z itself."""
    if not use_h:
        return Z.T @ Z
    return Z.T @ block_h_product_python(Z, offsets, order, t_index, H)


def take_block_python(Z: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Do the same as :func:`pyxtabond2.kernels.moments.take_block`."""
    return Z[np.ix_(rows, cols)]


def complete_rows_python(
    y: np.ndarray, X: np.ndarray, Z: np.ndarray, z_rows: np.ndarray
) -> np.ndarray:
    """Do the same as :func:`pyxtabond2.kernels.moments.complete_rows`."""
    return ~np.isnan(y) & ~np.isnan(X).any(axis=1) & ~np.isnan(Z[z_rows]).any(axis=1)


def nonzero_columns_python(Z: np.ndarray, rows: np.ndarray, n_chunks: int) -> np.ndarray:
    """Do the same as :func:`pyxtabond2.kernels.moments.nonzero_columns`."""
    return np.any(Z[rows] != 0, axis=0)

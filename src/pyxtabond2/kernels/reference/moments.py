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

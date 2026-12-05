"""NumPy version of the forward orthogonal deviations kernel, for the equivalence tests."""

from __future__ import annotations

import numpy as np


def _fod_group_python(vals: np.ndarray) -> np.ndarray:
    """Do the same as :func:`pyxtabond2.kernels.transforms._fod_group_numba`.

    Parameters
    ----------
    vals : ndarray of float64, shape (T,)
        The group's values in time order, NaN where missing.

    Returns
    -------
    ndarray of float64, shape (T,)
        The forward orthogonal deviations, missing values handled casewise.
    """
    T = len(vals)
    fod_vals = np.full(T, np.nan, dtype=np.float64)
    for i in range(T - 1):
        future_vals = vals[i + 1 :]
        valid_future = future_vals[~np.isnan(future_vals)]
        T_it = len(valid_future)
        if T_it > 0 and not np.isnan(vals[i]):
            c_t = np.sqrt(T_it / (T_it + 1.0))
            fod_vals[i] = c_t * (vals[i] - np.mean(valid_future))
    return fod_vals


def lag_panel_python(
    vals: np.ndarray, offsets: np.ndarray, time: np.ndarray, lags: int
) -> np.ndarray:
    """Do the same as :func:`pyxtabond2.kernels.transforms.lag_panel` (search per row)."""
    out = np.full(len(vals), np.nan, dtype=np.float64)
    for g in range(len(offsets) - 1):
        start, end = int(offsets[g]), int(offsets[g + 1])
        t = time[start:end]
        for i in range(start, end):
            hit = np.flatnonzero(t == time[i] - lags)
            if hit.size:
                out[i] = vals[start + hit[0]]
    return out


def diff_panel_python(vals: np.ndarray, offsets: np.ndarray, time: np.ndarray) -> np.ndarray:
    """Do the same as :func:`pyxtabond2.kernels.transforms.diff_panel`."""
    return vals - lag_panel_python(vals, offsets, time, 1)


def fod_panel_python(vals: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Do the same as :func:`pyxtabond2.kernels.transforms.fod_panel` (to rounding)."""
    out = np.empty(len(vals), dtype=np.float64)
    for g in range(len(offsets) - 1):
        start, end = int(offsets[g]), int(offsets[g + 1])
        out[start:end] = _fod_group_python(vals[start:end])
    return out

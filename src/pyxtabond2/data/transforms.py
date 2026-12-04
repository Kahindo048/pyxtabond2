"""Within-group temporal operators: FOD, calendar lags, first differences, time grid."""

import numpy as np

from ..kernels.transforms import _fod_group_numba


def _fod_group_vectorized(vals: np.ndarray) -> np.ndarray:
    """Vectorized FOD for groups without missing values."""
    T = len(vals)
    fod_vals = np.full(T, np.nan, dtype=np.float64)
    if T <= 1:
        return fod_vals
    total = np.cumsum(vals)
    n_future = np.arange(T - 1, 0, -1, dtype=np.float64)
    suffix_sum = total[-1] - total[: T - 1]
    mean_future = suffix_sum / n_future
    c_t = np.sqrt(n_future / (n_future + 1.0))
    fod_vals[: T - 1] = c_t * (vals[: T - 1] - mean_future)
    return fod_vals


def _fod_group(vals: np.ndarray) -> np.ndarray:
    if np.any(np.isnan(vals)):
        return _fod_group_numba(vals)
    return _fod_group_vectorized(vals)


def scatter_to_grid(vals: np.ndarray, t_off: np.ndarray, T_span: int) -> np.ndarray:
    """Scatter a group's sparse values onto a dense length-``T_span`` array,
    indexed by absolute time offset; unobserved cells are NaN. Mirrors
    Stata xtabond2's internal ``Fill``/``tsfill``-replacement grid
    (``xtabond2.mata:118-172``): position in the returned array always
    equals absolute calendar time, gap or not.
    """
    grid = np.full(T_span, np.nan, dtype=np.float64)
    grid[t_off] = vals
    return grid


def _lag_group(vals: np.ndarray, t_off: np.ndarray, lags: int) -> np.ndarray:
    """Lag by exactly `lags` calendar periods, wherever that source row sits
    in this (possibly gapped) group's own row list -- not just `lags` rows
    earlier positionally, which only equals true calendar adjacency when the
    group has no gap before the target row. A plain fixed-offset shift would
    miss a valid source that a gap has pushed further back in the row list
    than `lags` positions (e.g. lags=2 with one interior gap before the
    target); searchsorted finds it regardless of how many rows back it sits.
    `t_off` is strictly increasing (PanelData sorts by time), so a single
    per-group binary search suffices.

    Fast path: if this group has no gap anywhere (t_off advances by exactly
    1 every row, e.g. a balanced panel, or a group that starts late/ends
    early but is contiguous in between), row position and calendar offset
    move in lockstep, so a plain positional shift already *is* the exact
    calendar-time lag -- mathematically identical to the general path below,
    just without paying for a search. This is the common case (most panels
    have no interior gaps), and it runs for every D_/L1_-style column on
    every fit, so it's worth short-circuiting.
    """
    n = len(t_off)
    if n > 0 and t_off[-1] - t_off[0] == n - 1:
        out = np.full_like(vals, np.nan, dtype=np.float64)
        if lags < n:
            out[lags:] = vals[:-lags]
        return out
    target = t_off - lags
    idx = np.clip(np.searchsorted(t_off, target), 0, len(t_off) - 1)
    found = t_off[idx] == target
    out = np.full_like(vals, np.nan, dtype=np.float64)
    out[found] = vals[idx[found]]
    return out


def _diff_group(vals: np.ndarray, t_off: np.ndarray) -> np.ndarray:
    return vals - _lag_group(vals, t_off, 1)

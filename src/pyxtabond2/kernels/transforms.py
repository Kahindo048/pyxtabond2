"""Numba kernel for forward orthogonal deviations of one group."""

from __future__ import annotations

import numpy as np

from ._jit import njit

#: Always ``True`` since Numba is required (A.3.3); kept because 0.0.4 exposed it in
#: ``pyxtabond2.data_utils`` and ``pyxtabond2.gmm_builder``.
_HAS_NUMBA = True


@njit
def _fod_group_numba(vals: np.ndarray) -> np.ndarray:
    """Forward orthogonal deviations of one group, missing values handled casewise.

    Row ``i`` becomes ``sqrt(n / (n + 1)) * (vals[i] - mean of the n later non-missing
    values)``; it is missing when ``vals[i]`` is missing or no later value exists.

    Stata: xtabond2.mata:1399-1417 (``_Orthog``).

    Parameters
    ----------
    vals : ndarray of float64, shape (T,)
        The group's values in time order, NaN where missing.

    Returns
    -------
    ndarray of float64, shape (T,)
        The transformed values.
    """
    T = len(vals)
    fod_vals = np.empty(T, dtype=np.float64)
    for i in range(T):
        fod_vals[i] = np.nan
    for i in range(T - 1):
        s = 0.0
        count = 0
        for j in range(i + 1, T):
            if not np.isnan(vals[j]):
                s += vals[j]
                count += 1
        if count > 0:
            c_t = np.sqrt(count / (count + 1.0))
            vi = vals[i]
            if not np.isnan(vi):
                fod_vals[i] = c_t * (vi - s / count)
    return fod_vals


@njit
def lag_panel(vals: np.ndarray, offsets: np.ndarray, time: np.ndarray, lags: int) -> np.ndarray:
    """Lag of ``lags >= 1`` calendar periods of every row, unit by unit (NaN across a gap).

    Rows are sorted by (unit, time); unit ``g`` holds rows ``offsets[g]:offsets[g + 1]`` and
    ``time`` is each row's period. The source row of row i is the row of the same unit at
    period ``time[i] - lags``; one forward pointer per unit finds it, since both increase.

    Stata: the ``L#.`` operator of ``tsset`` data (lookup by period, not by row).
    """
    out = np.empty(len(vals), dtype=np.float64)
    for g in range(len(offsets) - 1):
        start, end = offsets[g], offsets[g + 1]
        j = start
        for i in range(start, end):
            target = time[i] - lags
            while j < i and time[j] < target:
                j += 1
            out[i] = vals[j] if (j < i and time[j] == target) else np.nan
    return out


@njit
def diff_panel(vals: np.ndarray, offsets: np.ndarray, time: np.ndarray) -> np.ndarray:
    """First difference by calendar period of every row (``vals - lag_panel(vals, ..., 1)``).

    Stata: the ``D.`` operator of ``tsset`` data.
    """
    lagged = lag_panel(vals, offsets, time, 1)
    out = np.empty(len(vals), dtype=np.float64)
    for i in range(len(vals)):
        out[i] = vals[i] - lagged[i]
    return out


@njit
def fod_panel(vals: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Forward orthogonal deviations of every unit, row order (``_fod_group`` unit by unit).

    A unit without missing value takes the cumulative-sum formula of ``_fod_group_vectorized``
    (same operations in the same order, hence the same bits); a unit with one takes
    :func:`_fod_group_numba`.

    Stata: xtabond2.mata:1399-1417 (``_Orthog``).
    """
    out = np.empty(len(vals), dtype=np.float64)
    for g in range(len(offsets) - 1):
        start, end = offsets[g], offsets[g + 1]
        T = end - start
        unit = vals[start:end]
        has_nan = False
        for i in range(T):
            if np.isnan(unit[i]):
                has_nan = True
                break
        if has_nan:
            out[start:end] = _fod_group_numba(unit)
            continue
        if T == 0:
            continue
        out[end - 1] = np.nan
        if T == 1:
            continue
        total = np.cumsum(unit)
        for i in range(T - 1):
            n_future = float(T - 1 - i)
            mean_future = (total[T - 1] - total[i]) / n_future
            c_t = np.sqrt(n_future / (n_future + 1.0))
            out[start + i] = c_t * (unit[i] - mean_future)
    return out

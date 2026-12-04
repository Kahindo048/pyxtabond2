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

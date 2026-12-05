"""Distribution functions of the tests, from :mod:`scipy.special` (plan point F.2).

The same values as ``scipy.stats.<law>.cdf`` and ``.ppf``, bit for bit (checked in
``tests/unit/test_distributions.py``), without the argument checking of ``scipy.stats``, which
cost about 0.4 ms a call: some ten calls a fit, a tenth of a small fit. The conventions of
``scipy.stats`` are kept: NaN when the degrees of freedom are not positive, 0 below the support.
Like them, each returns a NumPy scalar for a scalar argument and an array otherwise (``Any``).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import special

__all__ = ["chi2_cdf", "f_cdf", "norm_cdf", "norm_ppf", "t_cdf", "t_ppf"]


def _nan_unless(df_ok: object, value: np.ndarray) -> Any:
    return np.where(df_ok, value, np.nan)[()]


def chi2_cdf(x: np.ndarray | float, df: float) -> Any:
    """``scipy.stats.chi2.cdf(x, df)``."""
    return _nan_unless(np.asarray(df) > 0, special.chdtr(df, np.maximum(x, 0.0)))


def f_cdf(x: np.ndarray | float, dfn: float, dfd: float) -> Any:
    """``scipy.stats.f.cdf(x, dfn, dfd)``."""
    ok = (np.asarray(dfn) > 0) & (np.asarray(dfd) > 0)
    return _nan_unless(ok, special.fdtr(dfn, dfd, np.maximum(x, 0.0)))


def norm_cdf(x: np.ndarray | float) -> Any:
    """``scipy.stats.norm.cdf(x)``."""
    return special.ndtr(x)


def norm_ppf(q: float) -> Any:
    """``scipy.stats.norm.ppf(q)``."""
    return special.ndtri(q)


def t_cdf(x: np.ndarray | float, df: float) -> Any:
    """``scipy.stats.t.cdf(x, df)``."""
    return _nan_unless(np.asarray(df) > 0, special.stdtr(df, x))


def t_ppf(q: float, df: float) -> Any:
    """``scipy.stats.t.ppf(q, df)``."""
    return _nan_unless(np.asarray(df) > 0, special.stdtrit(df, q))

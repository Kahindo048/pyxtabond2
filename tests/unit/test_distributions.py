"""The distribution functions of estimation/distributions.py equal scipy.stats bit for bit."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from pyxtabond2.estimation import distributions as d

RNG = np.random.default_rng(7)
X = np.concatenate([RNG.gamma(2.0, 5.0, size=2000), [-3.0, -0.0, 0.0, 1e-300, 1e4, np.inf, np.nan]])
Z = np.concatenate([RNG.normal(scale=4.0, size=2000), [-40.0, 0.0, np.inf, -np.inf, np.nan]])
DFS = [0, -1, 1, 2, 7, 16.5, 83, 1000]


def _same(a: object, b: object) -> None:
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("df", DFS)
def test_chi2_t(df: float) -> None:
    _same(d.chi2_cdf(X, df), stats.chi2.cdf(X, df))
    _same(d.t_cdf(Z, df), stats.t.cdf(Z, df))
    _same(d.t_ppf(0.975, df), stats.t.ppf(0.975, df))
    _same(d.chi2_cdf(3.5, df), stats.chi2.cdf(3.5, df))


@pytest.mark.parametrize("dfn", [0, 1, 6, 40])
@pytest.mark.parametrize("dfd", [0, 5, 93, 5000])
def test_f(dfn: float, dfd: float) -> None:
    _same(d.f_cdf(X / 10.0, dfn, dfd), stats.f.cdf(X / 10.0, dfn, dfd))


def test_norm() -> None:
    _same(d.norm_cdf(Z), stats.norm.cdf(Z))
    _same(d.norm_cdf(-1.7), stats.norm.cdf(-1.7))
    _same(d.norm_ppf(0.975), stats.norm.ppf(0.975))


def test_scalar_type() -> None:
    assert isinstance(d.chi2_cdf(3.0, 2), np.float64)
    assert isinstance(d.norm_cdf(1.0), np.float64)


def test_upper_p() -> None:
    # 1 - cdf below one rounding unit is 0, whatever the scipy version's last bit of the cdf
    from pyxtabond2.estimation.tests import upper_p

    assert upper_p(1.0) == 0.0
    assert upper_p(1.0 - 2.0**-53) == 0.0
    assert upper_p(0.25) == 0.75
    assert np.isnan(upper_p(np.nan))

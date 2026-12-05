"""
Full-pipeline (PyXtabond2.fit) regression tests for a genuinely unbalanced
panel -- a real (id, time) row absent from the input, not just a missing
value within a present row (which GMMEngine.__init__'s existing
``valid_rows`` already handled correctly).

Before this fix, dropping even a single row for a single individual (at a
panel boundary or mid-panel) crashed estimator.py::_fit_base with
``IndexError: boolean index did not match indexed array along axis 0`` for
both model types -- confirmed by direct testing,
not a hypothetical. These tests lock that crash fixed, and pin down (by
hand-verified arithmetic, see each test's comment) exactly how many
observations survive so a future change can't silently alter the row-
selection logic without a test failing.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyxtabond2 import PanelData, PyXtabond2, load_dataset

COMMON_KW = dict(
    id_col="Country",
    time_col="Year",
    dep_var="Growth",
    x_vars=["L1_Growth", "Capital", "Labor", "Wage", "Investment", "Ide"],
    gmm_vars=["Growth", "Capital"],
    iv_vars=["Ide"],
)


@pytest.fixture(scope="module")
def df_raw():
    """Raw panel, L1_Growth *not* precomputed -- each test recomputes it
    after dropping a row, matching a real user's workflow (drop/clean the
    raw data, *then* compute lags) and matching what Stata's own L.Growth
    does dynamically. Precomputing on the full data and dropping afterward
    would leave a stale, pre-drop value at the row right after a gap (it
    would silently keep referencing the now-absent period), understating
    which rows a gap actually invalidates -- exactly the discrepancy that
    surfaced comparing an earlier draft of this fixture against real Stata.
    """
    return load_dataset("df_panel.csv")


@pytest.fixture(scope="module")
def country0(df_raw):
    return sorted(df_raw["Country"].unique())[0]


def _prep(df_raw, country0=None, year=None):
    d = df_raw.copy()
    if country0 is not None:
        d = d[~((d["Country"] == country0) & (d["Year"] == year))].copy()
    panel = PanelData(d, id_col="Country", time_col="Year")
    panel.data["L1_Growth"] = panel.get_lag("Growth", 1)
    return panel.data.reset_index()


@pytest.mark.parametrize("model_type", ["difference", "system"])
@pytest.mark.parametrize("dropped_year", [9, 5], ids=["boundary_truncation", "interior_gap"])
def test_dropped_row_no_longer_crashes(df_raw, country0, model_type, dropped_year):
    data = _prep(df_raw, country0, dropped_year)
    model = PyXtabond2(data, model_type=model_type, twostep=False, **COMMON_KW)
    result = model.fit()
    assert np.all(np.isfinite(result.beta))
    assert np.all(np.isfinite(result.se))
    assert np.all(result.se > 0)


def test_dropped_row_observation_count_matches_hand_derivation(df_raw, country0):
    """Difference GMM, full sample: 200 countries x 8 valid diff periods
    (t=2..9 survive L1_Growth's own double lag-truncation at t=0,1) = 1600.

    Dropping country0's *last* year (boundary truncation) removes exactly
    one of its own 8 candidate periods (t=9) -> 199*8 + 7 = 1599.

    Dropping country0's *year 5* (interior gap) removes three of its own 8
    candidate periods, not just one: t=5 itself (no longer a row at all),
    t=6 (D_Growth/D_L1_Growth need Growth[5], now absent), and t=7 (its own
    D_L1_Growth needs L1_Growth[6], itself undefined per the previous point
    -- the gap's "shadow" extends one period further for a regressor that
    is already once-lagged) -> only {2,3,4,8,9} survive: 199*8 + 5 = 1597.
    """
    model_full = PyXtabond2(_prep(df_raw), model_type="difference", twostep=False, **COMMON_KW)
    assert model_full.fit().engine.n_obs == 1600

    model_boundary = PyXtabond2(
        _prep(df_raw, country0, 9), model_type="difference", twostep=False, **COMMON_KW
    )
    assert model_boundary.fit().engine.n_obs == 1599

    model_gap = PyXtabond2(
        _prep(df_raw, country0, 5), model_type="difference", twostep=False, **COMMON_KW
    )
    assert model_gap.fit().engine.n_obs == 1597


# The former test_matches_real_stata_on_unbalanced_panel (stata_validation cases 7-8) is now
# covered, on every exported object, by the golden cases v7_gap and v8_late (tests/golden).


@pytest.mark.parametrize("orthogonal", [False, True], ids=["diff", "fod"])
@pytest.mark.parametrize("arlevels", [False, True])
def test_ar_test_finite_with_gap_across_all_branches(df_raw, country0, orthogonal, arlevels):
    """Exercises all 3 compute_ar branches (default, orthogonal, arlevels)
    on a genuinely gapped panel -- each had its own positional-lag bug,
    fixed independently (see engine.py::compute_ar)."""
    if arlevels and not orthogonal:
        pytest.skip("arlevels forces model_type='system'; combine freely with orthogonal only")
    data = _prep(df_raw, country0, 5)
    model = PyXtabond2(
        data,
        model_type="system",
        twostep=False,
        robust=True,
        orthogonal=orthogonal,
        arlevels=arlevels,
        collapse=orthogonal,
        **COMMON_KW,
    )
    result = model.fit()
    ar1, ar2 = result.diag["ar"][1], result.diag["ar"][2]
    assert np.isfinite(ar1[0]) and np.isfinite(ar1[1])
    assert np.isfinite(ar2[0]) and np.isfinite(ar2[1])


def test_balanced_panel_ar_test_unchanged_by_compute_ar_rewrite(df_raw):
    """Hard no-op gate: on the (unmodified) balanced dataset, compute_ar's
    dense-reconstruction rewrite must reduce to the exact previous
    computation -- checked here against a value pinned from the pre-rewrite
    code (git commit 6cd45e1), not re-derived from the current code.

    Re-pinned on 5 December 2026 (E.3.4, ``fod-lag``): with ``orthogonal`` the
    deviation of period t is now the transformed equation's row t+1, as in
    Stata, which changes the instruments and hence these statistics (the
    orthogonal golden cases of D.2 agree with Stata to four decimals)."""
    model = PyXtabond2(
        _prep(df_raw),
        model_type="system",
        twostep=False,
        robust=True,
        orthogonal=True,
        collapse=True,
        **COMMON_KW,
    )
    ar1, ar2 = model.fit().diag["ar"][1], model.fit().diag["ar"][2]
    assert ar1[0] == pytest.approx(-2.6397549286, abs=1e-9)
    assert ar2[0] == pytest.approx(1.8132498673, abs=1e-9)

"""Stata's estimation warnings, issued as :class:`PyXtabond2Warning` (plan point E.4.3).

Checked on the 73 cases of ``validation/cases.py`` against the Stata log: Stata also reports a
singular moment covariance whenever an instrument column is zero over the whole sample (Mata
keeps such columns; pyxtabond2 drops them), so only a genuinely singular S is reported here.
"""

from __future__ import annotations

import warnings
from dataclasses import replace

import pytest

from pyxtabond2._errors import PyXtabond2Warning
from pyxtabond2.estimation.notices import fit_notices
from validation.cases import CASES
from validation.runner import _dataset

_BY_TAG = {c.tag: c for c in CASES}


def _notices(tag: str) -> list[str]:
    from pyxtabond2 import PyXtabond2

    case = _BY_TAG[tag]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        PyXtabond2(_dataset(case.data).copy(), **case.python_kwargs()).fit()
    return [str(w.message) for w in caught if issubclass(w.category, PyXtabond2Warning)]


def test_one_step_is_silent() -> None:
    assert _notices("p_d1") == []


def test_uncorrected_two_step() -> None:
    assert _notices("p_d2") == ["Uncorrected two-step standard errors are unreliable."]


def test_singular_moments_with_coarse_clusters() -> None:
    # cluster(region_id): fewer clusters than instruments, S is singular (as in Stata).
    (text,) = _notices("p_sclreg1")
    assert text.startswith("Two-step estimated covariance matrix of moments is singular.")
    assert "robust weighting matrix for Hansen test" in text
    assert text.endswith("Difference-in-Sargan/Hansen statistics may be negative.")


def test_omitted_coefficients() -> None:
    # two clusters: the two-step weight has rank 2, Stata reports 4 slopes as "(omitted)"
    texts = _notices("cl2_d2rc")
    assert texts[0].startswith("Two-step estimated covariance matrix of moments is singular.")
    assert texts[1] == (
        "4 coefficient(s) not identified by the two-step weighting matrix: "
        "reported as 0, as Stata's (omitted)."
    )


def test_warning_points_at_the_caller() -> None:
    from pyxtabond2 import PyXtabond2

    case = _BY_TAG["p_d2"]
    model = PyXtabond2(_dataset(case.data).copy(), **case.python_kwargs())
    with pytest.warns(PyXtabond2Warning) as caught:
        model.fit()
    assert caught[0].filename == __file__


def test_many_instruments() -> None:
    from pyxtabond2 import PyXtabond2

    case = _BY_TAG["p_d1"]
    res = PyXtabond2(_dataset(case.data).copy(), **case.python_kwargs()).fit()
    fit = res.engine._as_fit()
    crowded = replace(fit, z_rank=fit.N_groups + 1)
    (text,) = fit_notices(crowded, twostep=False, robust=False, diff_tests=True)
    assert text.startswith("Number of instruments may be large relative to number of observations")

"""
Frozen public API (plan point A.5.6).

The user-facing API of pyxtabond2 must not change during the 0.1.0 overhaul:
names, signatures, defaults, importable modules, result/engine attributes
and printed text all stay as they were in 0.0.4 (minus the IFE-GMM options,
the only approved removal). The reference was captured once, on 0.0.4, by
``python tests/api/api_baseline.py capture``; never recapture it to make this
test pass -- an intended change must first be approved and written into
the plan.
"""

from __future__ import annotations

import json

import pytest

from .api_baseline import (
    API_PATH,
    OUT_PATH,
    api_breaks,
    collect_api,
    collect_outputs,
    compare_numbers,
)

NUMERIC_KEYS = ("beta", "se", "t_stats", "p_values", "ci_lower", "ci_upper", "diag")


@pytest.fixture(scope="module")
def outputs():
    return collect_outputs()


@pytest.fixture(scope="module")
def reference_outputs():
    return json.loads(OUT_PATH.read_text(encoding="utf-8"))


def test_public_api_unchanged():
    reference = json.loads(API_PATH.read_text(encoding="utf-8"))
    # Additions are allowed (new names, new methods); removals and changes are not.
    breaks = api_breaks(reference, collect_api())
    assert not breaks, breaks


def test_numbers_unchanged(outputs, reference_outputs):
    ref = {k: {f: v[f] for f in NUMERIC_KEYS} for k, v in reference_outputs.items()}
    new = {k: {f: v[f] for f in NUMERIC_KEYS} for k, v in outputs.items()}
    # 1e-8 relative: block F sums over units in another order (kernels/moments.py), which
    # moves the last bits, and the BLAS of another machine moves them too (OpenBLAS kernels
    # differ by processor); a Wald test on a near-singular covariance (clusters on a few
    # regions) turns that into 2e-10 on Linux. The plan's gate is Stata to four decimals
    # (F.5.1, tests/golden); `api_baseline.py compare` still reports the 1e-10 count.
    # 1e-20 absolute: statistics that are zero up to rounding (1e-29 against 1e-28).
    _, _, bad = compare_numbers(ref, new, rel=1e-8, abs_=1e-20)
    assert not bad, bad[:10]


@pytest.mark.parametrize(
    "field",
    [
        "model_repr",
        "result_repr",
        "spec_summary",
        "fit_and_summary_text",
        "to_latex",
        "to_latex_full",
        "x_names",
        "result_attrs",
        "engine_attrs",
    ],
)
def test_texts_and_attributes_unchanged(outputs, reference_outputs, field):
    for case, ref in reference_outputs.items():
        assert outputs[case][field] == ref[field], f"{case}: {field} changed"

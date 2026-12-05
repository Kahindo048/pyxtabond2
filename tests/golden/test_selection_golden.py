"""Lag selection against the frozen Stata results (plan points G.3.1 and G.3.2).

Every candidate of every case of ``validation/selection_cases.py`` agrees with
``xtabond2 ... if pyx_common`` (the common sample built by Stata's own operators) to four
decimals: coefficients, standard errors, N, groups, instruments, parameters, J, its p-value,
MMSC-BIC, -HQIC, -AIC (recomputed in Stata) and the AR(1), AR(2) tests.
"""

from __future__ import annotations

import pytest

from validation.compare import compare_case, report
from validation.selection_cases import SEL_CASES, python_outputs, stata_outputs


@pytest.mark.golden
@pytest.mark.parametrize("sc", SEL_CASES, ids=[sc.tag for sc in SEL_CASES])
def test_selection_case(sc: object) -> None:
    python, stata = python_outputs(sc), stata_outputs(sc, golden=True)  # type: ignore[arg-type]
    failures = []
    for tag, expected in stata.items():
        diffs = compare_case(python[tag], expected)
        if not all(d.ok for d in diffs):
            failures.append(report(tag, diffs))
    assert not failures, "\n".join(failures)


@pytest.mark.golden
@pytest.mark.parametrize("sc", SEL_CASES, ids=[sc.tag for sc in SEL_CASES])
def test_common_sample(sc: object) -> None:
    """Every candidate of a case uses the same observations (Stata's N and groups)."""
    stata = stata_outputs(sc, golden=True)  # type: ignore[arg-type]
    samples = {(objs["scal"][0, 0], objs["scal"][1, 0]) for objs in stata.values()}
    assert len(samples) == 1, samples

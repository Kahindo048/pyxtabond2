"""Python against the frozen Stata results (plan points D.2.4 and H.1.2).

Every case of ``validation/cases.py`` must agree with ``xtabond2`` to four decimals (absolute
5e-5 or relative 1e-6, ``validation/compare.py``). The known deviations of
``validation/deviations.py`` are expected failures with ``strict=True``: once a fix makes one
agree, the test fails until the case is removed from that list.
"""

from __future__ import annotations

import numpy as np
import pytest

from validation.cases import CASES
from validation.compare import compare_case, report
from validation.deviations import KNOWN
from validation.freeze import load_golden
from validation.runner import run

GOLDEN = load_golden()


def _param(tag: str) -> object:
    if tag in KNOWN:
        return pytest.param(tag, marks=pytest.mark.xfail(reason=KNOWN[tag], strict=True))
    return tag


@pytest.mark.golden
@pytest.mark.parametrize("tag", [_param(c.tag) for c in CASES])
def test_case(tag: str) -> None:
    stata = {k: np.array(v, dtype=float) for k, v in GOLDEN["cases"][tag].items()}
    diffs = compare_case(run(tag), stata)
    assert all(d.ok for d in diffs), report(tag, diffs)


def test_meta() -> None:
    meta = GOLDEN["meta"]
    assert meta["xtabond2"].startswith("xtabond2 3.7.2")
    assert {c.tag for c in CASES} == set(GOLDEN["cases"])

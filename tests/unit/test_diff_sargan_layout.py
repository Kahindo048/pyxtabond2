"""Mata's column layout of the gmm() options, behind the difference-in-Hansen subsets.

The end-to-end check is the golden case ``v4_groups`` (tests/golden); these pin the counts of
``_GMMinstPerBaseVar`` and ``_MakeGMMinsts`` (xtabond2.mata:1225-1336) on which it rests.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyxtabond2.instruments.builder import _gmm_layout
from pyxtabond2.instruments.styles import GMMStyle

T = 10


@pytest.mark.parametrize(
    ("style", "budget", "written", "levels_budget"),
    [
        # lag(2 .): 8+7+...+1 = 36 lag columns; T budgeted for the levels, T-1 written.
        (GMMStyle("x", (2, None)), 36 + T, 36 + T - 1, 36),
        # lag(3 .): the levels instruments start at lag 2, so two columns fewer are written.
        (GMMStyle("x", (3, None)), 28 + T, 28 + T - 2, 28),
        (GMMStyle("x", (2, 4), collapse=True), 3 + 1, 3 + 1, 3),
        (GMMStyle(["x", "z"], (2, 4), collapse=True), 6 + 2, 6 + 2, 6),
        (GMMStyle(["x", "z"], (2, None)), 72 + 2 * T, 72 + 2 * (T - 1), 72),
        (GMMStyle("x", (2, None), equation="diff"), 36, 36, 36),
    ],
)
def test_budget_and_written(style, budget, written, levels_budget):
    lay = _gmm_layout(style, T, system=True)
    assert (lay.budget, lay.written, lay.levels_budget) == (budget, written, levels_budget)
    # Every written column has exactly one column of Z, in some order.
    idx = np.concatenate(lay.index)
    live = np.sort(idx[idx >= 0])
    np.testing.assert_array_equal(live, np.arange(lay.written))


def test_difference_gmm_has_no_levels_columns():
    lay = _gmm_layout(GMMStyle("x", (2, None)), T, system=False)
    assert (lay.budget, lay.written, lay.levels_budget) == (36, 36, None)

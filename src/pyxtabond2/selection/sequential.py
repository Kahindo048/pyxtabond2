"""Sequential (general-to-specific) choice of the lag orders (plan point G.1.3).

Start from the most general candidate (every variable at its largest order). Test the deepest
lag of each variable that can still lose one, with the coefficient's own test (the Wald test of
that coefficient alone: the p-value of the coefficient table, robust when the model is). When
every one of them is significant at ``alpha``, stop; otherwise remove the deepest lag of the
least significant variable (the largest p-value, the first variable on ties) and go on from that
candidate. A coefficient without a p-value (dropped as collinear) counts as not significant.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from .._containers import CandidateFit
from .candidates import LagGrid

__all__ = ["sequential_choice"]


def sequential_choice(
    grid: LagGrid, candidates: Sequence[CandidateFit], alpha: float
) -> tuple[int | None, tuple[int, ...]]:
    """Index of the chosen candidate (``None`` if one on the way failed) and the path taken."""
    position = {tuple(c.orders[v] for v in grid.variables): i for i, c in enumerate(candidates)}
    current = grid.largest()
    path: list[int] = []
    while True:
        i = position[tuple(current[v] for v in grid.variables)]
        path.append(i)
        cand = candidates[i]
        if cand.error is not None:
            return None, tuple(path)
        reducible = [v for v in grid.variables if current[v] > grid.ranges[v][0]]
        p_values = {
            v: 1.0 if math.isnan(cand.last_lag_p[v]) else cand.last_lag_p[v] for v in reducible
        }
        if not p_values:
            return i, tuple(path)
        weakest = max(p_values, key=lambda v: p_values[v])
        if p_values[weakest] < alpha:
            return i, tuple(path)
        orders = grid.ranges[weakest]
        current[weakest] = orders[orders.index(current[weakest]) - 1]

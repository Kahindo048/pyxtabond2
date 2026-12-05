"""Candidate lag orders and the sample they share (plan points G.1.1 and G.1.4).

A candidate gives each selected variable a number of lags: p lags of the dependent variable
(``L(1/p).y``, none for p = 0), lags 0 to q of a regressor (``L(0/q).x``). The candidates are
every combination of the orders to try, the first variable varying slowest.

**Common sample.** Overidentification statistics are only comparable on the same observations.
A panel row enters the common sample when every candidate has both of its equation rows there:
the dependent variable and every regressor of the largest candidate observed at that period and,
with first differences, at the period before (the difference needs it); with forward orthogonal
deviations, observed at some later period of the unit (the deviation needs one). Every
candidate is then estimated with this mask as Stata's ``if`` qualifier: the same rows in both
equations, whatever its lags.

**Instrument lags** (decision D1, option b). The selection can also try several depths of the
GMM-style instruments: depth m gives each GMM-style group starting at lag a the range
``lag(a, a+m-1)`` (``None``: every available lag). Each group keeps its own first lag, so the
predetermined and endogenous variables keep their timing; only the number of instrumenting
lags, the source of instrument proliferation, varies. The sample does not depend on it.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .._errors import SpecificationError
from ..data.operators import TSOp, expand_names, ts_values
from ..data.panel import Panel
from ..instruments.styles import GMMStyle

__all__ = ["LagGrid", "common_sample", "instrument_depths", "with_depth"]


@dataclass(frozen=True)
class LagGrid:
    """The orders to try for each selected variable, in the order given."""

    dep_var: str
    ranges: dict[str, tuple[int, ...]]

    @classmethod
    def build(cls, dep_var: str, lags: Mapping[str, Iterable[int] | int]) -> LagGrid:
        """Check and normalise ``lags`` (variable -> orders to try)."""
        if not lags:
            raise SpecificationError("lags must name at least one variable and its lag orders.")
        ranges: dict[str, tuple[int, ...]] = {}
        for var, orders in lags.items():
            seq = range(orders + 1) if isinstance(orders, int) else orders  # an int m: 0 to m
            values = tuple(sorted(dict.fromkeys(int(o) for o in seq)))
            if not values:
                raise SpecificationError(f"lags[{var!r}] holds no lag order.")
            if values[0] < 0:
                raise SpecificationError(f"lags[{var!r}]: lag orders must be >= 0.")
            ranges[str(var)] = values
        return cls(dep_var, ranges)

    @property
    def variables(self) -> tuple[str, ...]:
        """The selected variables."""
        return tuple(self.ranges)

    def candidates(self) -> list[dict[str, int]]:
        """Every combination of orders, the first variable varying slowest."""
        names = self.variables
        return [
            dict(zip(names, combo, strict=True))
            for combo in itertools.product(*(self.ranges[v] for v in names))
        ]

    def largest(self) -> dict[str, int]:
        """Return the candidate with every variable at its largest order."""
        return {v: orders[-1] for v, orders in self.ranges.items()}

    def regressors(self, orders: Mapping[str, int]) -> list[str]:
        """Return the regressors of a candidate, as Stata's operator names."""
        out = []
        for var in self.variables:
            order = orders[var]
            if var == self.dep_var:
                if order == 1:
                    out.append(f"L.{var}")
                elif order > 1:
                    out.append(f"L(1/{order}).{var}")
            else:
                out.append(var if order == 0 else f"L(0/{order}).{var}")
        return out

    def last_lag(self, var: str, order: int) -> str | None:
        """Name of the coefficient of ``var``'s deepest lag (``None``: no coefficient)."""
        if var == self.dep_var and order == 0:
            return None
        return TSOp(var, order, 0).name


def common_sample(
    df_clean: pd.DataFrame,
    layout: Panel,
    variables: Sequence[str],
    *,
    orthogonal: bool,
) -> np.ndarray:
    """Rows of the common sample (see the module docstring); ``variables`` may use operators.

    ``variables``: the dependent variable and every regressor of the largest candidate.
    """
    columns = set(df_clean.columns)
    names, ops = expand_names([v for v in variables if v != "_cons"], columns)
    observed = np.ones(len(df_clean), dtype=bool)
    computed = {op.name: op for op in ops}
    for name in dict.fromkeys(names):
        if name in computed:
            op = computed[name]
            if op.var not in columns:
                raise KeyError(f"The variable '{op.var}' does not exist in the panel.")
            source = df_clean[op.var].to_numpy(dtype=np.float64)
            values = ts_values(layout, source, op)
        else:
            if name not in columns:
                raise KeyError(f"The variable '{name}' does not exist in the panel.")
            values = df_clean[name].to_numpy(dtype=np.float64)
        observed &= ~np.isnan(values)
    if orthogonal:
        # some later row of the unit observed: rows sorted by unit and period
        count = np.cumsum(observed)
        last = layout.offsets[1:] - 1
        unit_total = np.where(np.diff(layout.offsets) > 0, count[np.maximum(last, 0)], 0)
        later = unit_total[layout.unit] - count > 0
        return observed & later
    before = ts_values(layout, observed.astype(np.float64), TSOp("", 1, 0))
    return observed & (before == 1.0)


def instrument_depths(values: Iterable[int | None]) -> tuple[int | None, ...]:
    """Check the instrument depths to try (``None``: every lag); keep their order, once each."""
    depths: list[int | None] = []
    for value in values:
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1
        ):
            raise SpecificationError(
                f"instrument_lags: {value!r} is not a number of lags (an integer >= 1, "
                "or None for every available lag)."
            )
        depth = None if value is None else int(value)
        if depth not in depths:
            depths.append(depth)
    if not depths:
        raise SpecificationError("instrument_lags is empty.")
    return tuple(depths)


def with_depth(gmm: Sequence[GMMStyle], depth: int | None) -> tuple[GMMStyle, ...]:
    """GMM-style groups with ``depth`` lags each, from their own first lag."""
    out = []
    for grp in gmm:
        first = grp.lag[0]
        out.append(replace(grp, lag=(first, None if depth is None else first + depth - 1)))
    return tuple(out)

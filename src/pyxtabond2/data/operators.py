"""Stata's time-series operators in variable names: ``L.y``, ``L2.y``, ``L(1/3).y``, ``D.x``...

A name such as ``"L(0/1).w"`` stands for the columns ``w`` and ``L.w``, computed on the panel by
period (``L.x`` at period t is x at t - 1 of the same unit, missing across a gap), under the
names Stata gives them in ``e(b)``: the lag, then the difference (``LD.k`` for ``DL.k``), the
order written only above 1 (``L2.n``), the variable alone at lag 0. A column of the data frame
always wins over this reading: ``L1_y`` columns computed by the user, as in 0.0.4, and even a
column literally named ``"L.y"``, are used as they are.

Only the lag (``L``) and difference (``D``) operators are read; ``F`` (lead) and ``S`` (seasonal
difference) raise an error naming the expression.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Container, Iterable
from dataclasses import dataclass
from math import comb

import numpy as np

from .._errors import SpecificationError
from .panel import Panel

__all__ = ["TSOp", "expand_name", "expand_names", "ts_values"]

# One operator token of Stata (L, D, F, S in either case), then an order, a range "(a/b)", or
# nothing (order 1). Any other letter means the name is not an operator expression.
_ORDER = r"(\d+|\(\s*\d+\s*/\s*\d+\s*\))?"
_TOKEN = re.compile(r"([LDFSldfs])" + _ORDER)
# The operator prefix of a name: tokens joined by optional dots, then a dot, then the variable.
_EXPR = re.compile(r"^((?:[LDFSldfs]" + _ORDER.replace("(", "(?:", 1) + r"\.?)+)\.([^.]+)$")


@dataclass(frozen=True)
class TSOp:
    """``var`` lagged ``lag`` periods after ``diff`` first differences: L^lag (1 - L)^diff."""

    var: str
    lag: int
    diff: int

    @property
    def name(self) -> str:
        """Stata's name of the column (``L2D.k``, ``D.k``, ``L.n``, ``n``)."""
        if self.lag == 0 and self.diff == 0:
            return self.var
        lag = "" if self.lag == 0 else "L" if self.lag == 1 else f"L{self.lag}"
        diff = "" if self.diff == 0 else "D" if self.diff == 1 else f"D{self.diff}"
        return f"{lag}{diff}.{self.var}"


def _orders(token: str, order: str | None) -> range:
    if order is None:
        return range(1, 2)
    if order.startswith("("):
        lo, hi = (int(part) for part in order.strip("()").split("/"))
        if hi < lo:
            raise SpecificationError(f"Operator {token}{order} is an empty range.")
        return range(lo, hi + 1)
    return range(int(order), int(order) + 1)


def expand_name(name: str) -> list[TSOp] | None:
    """Return the columns a name with operators stands for, ``None`` without an operator."""
    match = _EXPR.match(name)
    if match is None:
        return None
    prefix, var = match.groups()
    choices: list[tuple[str, range]] = []
    for token in _TOKEN.finditer(prefix.replace(".", "")):
        op, order = token.group(1), token.group(2)
        if op.upper() not in ("L", "D"):
            raise SpecificationError(
                f"Operator {op}{order or ''} in {name!r} is not supported: only L (lag) and "
                "D (difference) are."
            )
        choices.append((op.upper(), _orders(op, order)))
    ops = []
    for combo in itertools.product(*(orders for _, orders in choices)):
        lag = sum(n for (op, _), n in zip(choices, combo, strict=True) if op == "L")
        diff = sum(n for (op, _), n in zip(choices, combo, strict=True) if op == "D")
        ops.append(TSOp(var, lag, diff))
    return list(dict.fromkeys(ops))


def expand_names(names: Iterable[str], columns: Container[str]) -> tuple[list[str], list[TSOp]]:
    """Names as columns (operators expanded, columns of ``columns`` kept), and the ops to compute.

    The second list holds each operator column once, in order of first appearance.
    """
    out: list[str] = []
    ops: list[TSOp] = []
    for name in names:
        expanded = None if name in columns else expand_name(name)
        if expanded is None:
            out.append(name)
            continue
        for op in expanded:
            out.append(op.name)
            if op.name not in columns and (op.lag or op.diff) and op not in ops:
                ops.append(op)
    return out, ops


def ts_values(panel: Panel, values: np.ndarray, op: TSOp) -> np.ndarray:
    """``op`` applied to a column on ``panel``, by calendar period (NaN across a gap)."""
    # Stata: tsrevar / the L. and D. operators of tsset data (lookup by period, not by row)
    unit = np.repeat(np.arange(panel.n_units), np.diff(panel.offsets))
    grid = np.full((panel.n_units, panel.T_span), np.nan)
    grid[unit, panel.time] = values
    out = np.zeros(len(values))
    for j in range(op.diff + 1):
        t = panel.time - (op.lag + j)
        shifted = np.where(t >= 0, grid[unit, np.maximum(t, 0)], np.nan)
        out += (-1) ** j * comb(op.diff, j) * shifted
    return out

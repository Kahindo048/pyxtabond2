"""Panel layout: rows sorted by (unit, time), units delimited by offsets.

:class:`Panel` holds only the layout (where each unit's rows are, and each row's calendar
period); the values stay in plain float arrays keyed by column name (:func:`numeric_columns`).
The 0.0.4 :class:`~pyxtabond2.public.panel.PanelData` builds one from its sorted MultiIndex.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import pandas as pd

from ..kernels.transforms import diff_panel, fod_panel, lag_panel
from .transforms import scatter_to_grid

# Stata: xtabond2.mata:118-172 (panelsetup() and the per-unit calendar grid)


@dataclass(frozen=True)
class Panel:
    """Unit ``g`` holds rows ``offsets[g]:offsets[g + 1]``; ``time`` is period - ``t_min``."""

    offsets: np.ndarray
    time: np.ndarray
    t_min: int
    T_span: int

    @classmethod
    def from_sizes(cls, unit_sizes: np.ndarray, times: np.ndarray) -> Panel:
        """Layout of rows already sorted by (unit, time), from each unit's row count."""
        offsets = np.zeros(len(unit_sizes) + 1, dtype=np.int64)
        np.cumsum(np.asarray(unit_sizes, dtype=np.int64), out=offsets[1:])
        t_min = int(times.min())
        T_span = int(times.max()) - t_min + 1
        return cls(offsets, (times - t_min).astype(np.int64), t_min, T_span)

    @property
    def n_units(self) -> int:
        """Number of units."""
        return len(self.offsets) - 1

    def rows(self, g: int) -> slice:
        """Rows of unit ``g``."""
        return slice(int(self.offsets[g]), int(self.offsets[g + 1]))

    def units(self) -> Iterator[slice]:
        """Rows of every unit, in order."""
        for g in range(self.n_units):
            yield self.rows(g)

    def grid(self, values: np.ndarray, rows: slice, shift: int = 0) -> np.ndarray:
        """One unit's values on its calendar grid of length ``T_span`` (NaN where absent).

        ``shift`` places the value of period t at period t + shift (dropped past the grid).
        """
        if shift == 0:
            return scatter_to_grid(values[rows], self.time[rows], self.T_span)
        times = self.time[rows] + shift
        keep = times < self.T_span
        return scatter_to_grid(values[rows][keep], times[keep], self.T_span)

    @cached_property
    def unit(self) -> np.ndarray:
        """Unit of each row."""
        return np.repeat(np.arange(self.n_units, dtype=np.int64), np.diff(self.offsets))

    def grids(self, values: np.ndarray, shift: int = 0) -> np.ndarray:
        """Every unit's values on its calendar grid, one row per unit (NaN where absent).

        Row g is :meth:`grid` of unit g: ``shift`` places period t at t + shift.
        """
        out = np.full((self.n_units, self.T_span), np.nan, dtype=np.float64)
        t = self.time + shift
        keep = t < self.T_span
        out[self.unit[keep], t[keep]] = values[keep]
        return out

    def diff_grids(self, values: np.ndarray) -> np.ndarray:
        """Every unit's :meth:`diff_grid`, one row per unit."""
        out = np.full((self.n_units, self.T_span), np.nan, dtype=np.float64)
        later = np.ones(len(self.time), dtype=bool)
        later[self.offsets[:-1][np.diff(self.offsets) > 0]] = False  # first row of each unit
        rows = np.flatnonzero(later)
        out[self.unit[rows], self.time[rows]] = values[rows] - values[rows - 1]
        return out

    def lag(self, values: np.ndarray, lags: int) -> np.ndarray:
        """Every row's value ``lags >= 1`` periods earlier in its unit (NaN across a gap)."""
        return lag_panel(np.ascontiguousarray(values, dtype=np.float64), self.offsets,
                         self.time, int(lags))  # fmt: skip

    def diff(self, values: np.ndarray) -> np.ndarray:
        """First difference by calendar period (NaN when the previous period is absent)."""
        return diff_panel(np.ascontiguousarray(values, dtype=np.float64), self.offsets, self.time)

    def fod_rows(self, values: np.ndarray) -> np.ndarray:
        """Forward orthogonal deviations unit by unit, missing values handled casewise."""
        return fod_panel(np.ascontiguousarray(values, dtype=np.float64), self.offsets)

    def fod(self, values: np.ndarray, complete: np.ndarray) -> np.ndarray:
        """Forward orthogonal deviations, over the ``complete`` rows only (NaN elsewhere).

        Stata's ``_Orthog`` averages the later *complete* periods (dependent variable and every
        regressor observed), whatever the variable; a row that is not complete cannot enter the
        transformed equation anyway.
        """
        # Stata: xtabond2.mata:204,1399-1417
        return self.fod_rows(np.where(complete, values, np.nan))

    def diff_grid(self, values: np.ndarray, rows: slice) -> np.ndarray:
        """First difference row to row of one unit, on the calendar grid.

        Each row minus the unit's previous row, placed at the later row's period: the 0.0.4
        fallback when no ``D_`` column was computed (it does not check that the two rows are
        adjacent periods).
        """
        offsets = self.time[rows]
        vals = values[rows]
        grid = np.full(self.T_span, np.nan, dtype=np.float64)
        if len(vals) > 1:
            grid[offsets[1:]] = vals[1:] - vals[:-1]
        return grid


def numeric_columns(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Columns of ``df`` as float64 arrays, without copy; non-numeric columns are left out.

    A string ``cluster()`` variable riding along in the frame is never read by name as a
    number, so a failed conversion only means "not used here".
    """
    out: dict[str, np.ndarray] = {}
    for col in df.columns:
        try:
            out[col] = df[col].to_numpy(dtype=np.float64, copy=False)
        except (ValueError, TypeError):  # noqa: PERF203  (once per column)
            continue
    return out

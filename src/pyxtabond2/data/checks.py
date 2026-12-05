"""Input checks whose messages name the faulty column (plan point E.2.1).

They only replace errors that 0.0.4 left to pandas or NumPy (``KeyError: 'Foo'``, "could not
convert string to float"); every message 0.0.4 wrote itself is kept. The exception types stay
compatible with those raised before: a missing column is still a :class:`KeyError`, a column
that cannot be read as numbers a :class:`ValueError` (and a :class:`TypeError` for the time
variable, which failed with one).
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from .._errors import DataError, MissingColumnError, TimeVariableError

__all__ = ["check_integer_periods", "check_panel_columns", "check_variables", "repeated_periods"]


def check_panel_columns(df: pd.DataFrame, id_col: str, time_col: str) -> None:
    """Check that the panel and time variables exist and that the time variable is numeric."""
    # Stata: xtabond2.ado:255-266 (tsset panel and time variables)
    for role, col in (("id_col", id_col), ("time_col", time_col)):
        if col not in df.columns:
            hint = (
                " (it is an index level: call reset_index() first)"
                if col in (df.index.names or ())
                else ""
            )
            raise MissingColumnError(f"{role} {col!r} is not a column of the data frame{hint}.")
    times = df[time_col]
    numeric = pd.api.types.is_numeric_dtype(times) or pd.api.types.infer_dtype(
        times, skipna=True
    ) in {"integer", "floating", "mixed-integer-float", "empty"}
    if not numeric:
        raise TimeVariableError(
            f"time_col {time_col!r} must hold numeric periods (found dtype {df[time_col].dtype})."
        )


def check_integer_periods(times: pd.Series, time_col: str) -> None:
    """Check that the (non-missing) periods are whole numbers, as ``tsset`` requires.

    0.0.4 truncated 2000.5 to 2000 without a word, which put two periods on one date.
    """
    # Stata: tsset refuses a time variable with non-integer values
    values = times.to_numpy(dtype=np.float64)
    fractional = values != np.floor(values)
    if fractional.any():
        raise TimeVariableError(
            f"time_col {time_col!r} must hold whole periods "
            f"(found {values[fractional][0]!r}); Stata's tsset refuses non-integer times."
        )


def check_variables(
    df: pd.DataFrame, variables: Iterable[str], *, sample_defining: Iterable[str] = ()
) -> None:
    """Check that every used variable reads as numbers and that y and the regressors are observed.

    A name absent from ``df`` is left to :class:`~pyxtabond2.public.panel.PanelData`, whose
    0.0.4 message already names it.
    """
    for var in dict.fromkeys(variables):
        if var not in df.columns:
            continue
        try:
            df[var].to_numpy(dtype=np.float64, copy=False)
        except (ValueError, TypeError) as exc:
            raise DataError(
                f"Variable {var!r} cannot be read as numbers (dtype {df[var].dtype}): {exc}"
            ) from exc
    for var in dict.fromkeys(sample_defining):
        if var in df.columns and not df[var].notna().any():
            raise DataError(
                f"Variable {var!r} has no non-missing value: the estimation sample is empty."
            )


def repeated_periods(index: pd.MultiIndex) -> str | None:
    """Message for (unit, period) pairs that occur more than once, ``None`` when there are none."""
    # Stata: tsset refuses "repeated time values within panel"
    if index.is_unique:
        return None
    dup = index[index.duplicated()]
    unit, period = dup[0]
    names = index.names
    return (
        f"{len(dup)} rows repeat a ({names[0]}, {names[1]}) pair already present "
        f"(first: {names[0]}={unit}, {names[1]}={period}); Stata's tsset refuses repeated "
        "time values within a panel, and lags and differences of such rows are ill-defined."
    )

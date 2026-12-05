"""Errors that name the faulty column (plan point E.2.1).

0.0.4 left these cases to pandas or NumPy ("KeyError: 'Foo'", "could not convert string to
float"); the exception types stay those that ``except`` clauses written for 0.0.4 catch.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from pyxtabond2 import PanelData, PyXtabond2
from pyxtabond2._errors import PyXtabond2Warning
from validation.runner import _dataset

BASE = {
    "id_col": "country_id",
    "time_col": "Year",
    "dep_var": "Growth",
    "x_vars": ["L1_Growth", "Capital", "Ide"],
    "gmm_vars": ["Growth"],
    "iv_vars": ["Ide"],
}


def _fit(df: pd.DataFrame, **kw: object) -> object:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PyXtabond2(df, **{**BASE, **kw}).fit()


@pytest.fixture
def df() -> pd.DataFrame:
    return _dataset("panel").copy()


@pytest.mark.parametrize("role", ["id_col", "time_col"])
def test_missing_panel_column(df: pd.DataFrame, role: str) -> None:
    with pytest.raises(KeyError, match=rf"^{role} 'Foo' is not a column of the data frame\.$"):
        _fit(df, **{role: "Foo"})


def test_panel_column_in_the_index(df: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="index level: call reset_index"):
        PanelData(df.set_index(["country_id", "Year"]), "country_id", "Year")


def test_time_not_numeric(df: pd.DataFrame) -> None:
    df["Year"] = df["Year"].astype(str) + "y"
    with pytest.raises(TypeError, match="time_col 'Year' must hold numeric periods"):
        _fit(df)


def test_time_not_whole(df: pd.DataFrame) -> None:
    df["Year"] = df["Year"] + 0.5
    with pytest.raises(ValueError, match="time_col 'Year' must hold whole periods"):
        _fit(df)


def test_time_as_whole_floats_still_works(df: pd.DataFrame) -> None:
    ref = _fit(df.copy())
    df["Year"] = df["Year"].astype(float)
    np.testing.assert_array_equal(_fit(df).beta, ref.beta)


def test_time_as_object_integers_still_works(df: pd.DataFrame) -> None:
    ref = _fit(df.copy())
    df["Year"] = df["Year"].astype(object)
    np.testing.assert_array_equal(_fit(df).beta, ref.beta)


@pytest.mark.parametrize("var", ["Growth", "Capital", "Ide"])
def test_variable_not_numeric(df: pd.DataFrame, var: str) -> None:
    df[var] = df[var].astype(str) + "a"
    with pytest.raises(ValueError, match=rf"^Variable '{var}' cannot be read as numbers"):
        _fit(df)


def test_regressor_never_observed(df: pd.DataFrame) -> None:
    df["Capital"] = np.nan
    with pytest.raises(ValueError, match="^Variable 'Capital' has no non-missing value"):
        _fit(df)


def test_missing_variable_keeps_its_0_0_4_message(df: pd.DataFrame) -> None:
    with pytest.raises(KeyError, match="The variable 'Foo' does not exist in the panel."):
        _fit(df, x_vars=["L1_Growth", "Foo"])


def test_repeated_periods_warn(df: pd.DataFrame) -> None:
    twice = pd.concat([df, df.iloc[3:5]])
    with pytest.warns(PyXtabond2Warning, match=r"^2 rows repeat a \(country_id, Year\) pair"):
        PanelData(twice, "country_id", "Year")

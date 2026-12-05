"""Stata's ``L.`` and ``D.`` operators in variable names (plan point E.1.2).

Against Stata, end to end: golden cases ``ops_ab`` and ``ops_gap``. Here: the names, the
values by period across gaps, and the precedence of existing columns.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from pyxtabond2 import GMMStyle, PanelData, PyXtabond2
from pyxtabond2._errors import SpecificationError
from pyxtabond2.data.operators import TSOp, expand_name, ts_values


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("L.n", ["L.n"]),
        ("L2.n", ["L2.n"]),
        ("l.n", ["L.n"]),
        ("L(0/1).w", ["w", "L.w"]),
        ("L(1/3).y", ["L.y", "L2.y", "L3.y"]),
        ("D.k", ["D.k"]),
        ("D2.k", ["D2.k"]),
        ("LD.k", ["LD.k"]),
        ("DL.k", ["LD.k"]),
        ("L.D.k", ["LD.k"]),
        ("L2D.k", ["L2D.k"]),
        ("L(1/2)D.y", ["LD.y", "L2D.y"]),
    ],
)
def test_stata_names(name: str, expected: list[str]) -> None:
    ops = expand_name(name)
    assert ops is not None
    assert [op.name for op in ops] == expected


@pytest.mark.parametrize("name", ["n", "gdp.pc", "log.x", "L1_n"])
def test_not_an_operator(name: str) -> None:
    assert expand_name(name) is None


@pytest.mark.parametrize("name", ["F.n", "S2.n"])
def test_unsupported_operator(name: str) -> None:
    with pytest.raises(SpecificationError, match="only L \\(lag\\) and D \\(difference\\)"):
        expand_name(name)


def _gappy() -> pd.DataFrame:
    # Unit 1 skips period 3; unit 2 starts at period 2.
    return pd.DataFrame(
        {
            "id": [1, 1, 1, 1, 2, 2, 2],
            "t": [1, 2, 4, 5, 2, 3, 4],
            "x": [1.0, 2.0, 4.0, 7.0, 10.0, 20.0, 40.0],
        }
    )


@pytest.mark.parametrize(
    ("op", "expected"),
    [
        (TSOp("x", 1, 0), [np.nan, 1, np.nan, 4, np.nan, 10, 20]),
        (TSOp("x", 2, 0), [np.nan, np.nan, 2, np.nan, np.nan, np.nan, 10]),
        (TSOp("x", 0, 1), [np.nan, 1, np.nan, 3, np.nan, 10, 20]),
        (TSOp("x", 0, 2), [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 10]),
        (TSOp("x", 1, 1), [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 10]),
    ],
)
def test_values_by_period(op: TSOp, expected: list[float]) -> None:
    panel = PanelData(_gappy(), "id", "t")
    out = ts_values(panel._layout, panel.data["x"].to_numpy(), op)
    np.testing.assert_array_equal(out, np.array(expected, dtype=float))


def _sim(n: int = 60, t: int = 8, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "id": np.repeat(np.arange(n), t),
            "t": np.tile(np.arange(t), n),
            "y": rng.normal(size=n * t),
            "x": rng.normal(size=n * t),
        }
    )
    p = PanelData(df, "id", "t")
    p.data["L1_y"] = p.get_lag("y", 1)
    return p.data.reset_index()


def _fit(df: pd.DataFrame, x_vars: list[str], gmm: str) -> object:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PyXtabond2(df, "id", "t", "y", x_vars, gmm=[GMMStyle(gmm)], iv_vars=["x"]).fit()


def test_operator_equals_precomputed_column() -> None:
    df = _sim()
    ref = _fit(df, ["L1_y", "x"], "y")
    res = _fit(df, ["L.y", "x"], "y")
    np.testing.assert_array_equal(res.beta, ref.beta)
    assert res.x_names == ["L.y", "x"]


def test_column_wins_over_operator() -> None:
    df = _sim()
    df["L.y"] = df["L1_y"] * 2.0
    res = _fit(df, ["L.y", "x"], "y")
    ref = _fit(df.assign(L1_y=df["L1_y"] * 2.0), ["L1_y", "x"], "y")
    np.testing.assert_array_equal(res.beta, ref.beta)


def test_fit_leaves_the_model_as_typed() -> None:
    df = _sim()
    model = PyXtabond2(df, "id", "t", "y", ["L(1/2).y", "x"], gmm=[GMMStyle("L.y", (1, 3))])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = model.fit()
    assert res.x_names == ["L.y", "L2.y", "x"]
    assert model.x_vars == ["L(1/2).y", "x"]
    assert model.gmm_vars == ["L.y"]
    assert "L.y" not in model.df.columns


def test_missing_base_variable() -> None:
    with pytest.raises(KeyError, match="The variable 'z' does not exist in the panel."):
        _fit(_sim(), ["L.z", "x"], "y")


def test_range_as_dependent_variable() -> None:
    model = PyXtabond2(_sim(), "id", "t", "L(0/1).y", ["x"], gmm_vars=["y"])
    with pytest.raises(SpecificationError, match="must name a single variable"):
        model.fit()

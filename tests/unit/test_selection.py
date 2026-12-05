"""Lag selection (plan block G): grid, common sample, criteria, sequential method, façade."""

from __future__ import annotations

import math
import warnings
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import pyxtabond2 as pyx
from pyxtabond2._containers import CandidateFit
from pyxtabond2._errors import PyXtabond2Warning, SpecificationError
from pyxtabond2.estimation.spec import Xtabond2Spec
from pyxtabond2.public.panel import PanelData
from pyxtabond2.selection import select as sel_mod
from pyxtabond2.selection.candidates import (
    LagGrid,
    common_sample,
    instrument_depths,
    with_depth,
)
from pyxtabond2.selection.criteria import mmsc
from pyxtabond2.selection.sequential import sequential_choice
from validation import data

MODEL = {
    "gmm_vars": ["y", "x"],
    "iv_vars": ["w"],
    "x_vars": ["w"],
    "model_type": "system",
    "twostep": True,
    "robust": True,
    "collapse": True,
}
LAGS = {"y": range(1, 3), "x": range(0, 2)}


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    return data.load("bench_200_10")


@pytest.fixture(scope="module")
def sel(df: pd.DataFrame) -> pyx.LagSelectionResult:
    return pyx.select_lags(df, "id", "t", "y", lags=LAGS, **MODEL)


# ----------------------------------------------------------------------- grid
def test_grid_orders_and_names() -> None:
    grid = LagGrid.build("y", {"y": [3, 1, 1], "x": 2})
    assert grid.ranges == {"y": (1, 3), "x": (0, 1, 2)}
    assert grid.candidates()[:3] == [{"y": 1, "x": 0}, {"y": 1, "x": 1}, {"y": 1, "x": 2}]
    assert grid.largest() == {"y": 3, "x": 2}
    assert grid.regressors({"y": 1, "x": 0}) == ["L.y", "x"]
    assert grid.regressors({"y": 3, "x": 2}) == ["L(1/3).y", "L(0/2).x"]
    assert grid.regressors({"y": 0, "x": 1}) == ["L(0/1).x"]
    assert grid.last_lag("y", 2) == "L2.y"
    assert grid.last_lag("x", 0) == "x"
    assert grid.last_lag("y", 0) is None


@pytest.mark.parametrize("lags", [{}, {"y": []}, {"y": [-1, 1]}])
def test_grid_rejects(lags: dict) -> None:
    with pytest.raises(SpecificationError):
        LagGrid.build("y", lags)


# -------------------------------------------------------------- common sample
def _panel() -> PanelData:
    # unit 1: periods 1-5; unit 2: periods 1, 2, 4, 5 (gap at 3); x missing at unit 1, t=4
    frame = pd.DataFrame(
        {
            "id": [1] * 5 + [2] * 4,
            "t": [1, 2, 3, 4, 5, 1, 2, 4, 5],
            "y": np.arange(9.0),
            "x": [1.0, 2.0, 3.0, np.nan, 5.0, 1.0, 2.0, 3.0, 4.0],
        }
    )
    return PanelData(frame, "id", "t")


def test_common_sample_first_differences() -> None:
    panel = _panel()
    mask = common_sample(panel.data, panel._layout, ["y", "L.y", "x"], orthogonal=False)
    # y, L.y, x observed at t and at t-1. Unit 1: t=3 only (L.y misses at t=1, x at t=4).
    # Unit 2: none (t=2 needs t=1, where L.y misses; t=4 follows the gap; t=5 needs t=4,
    # whose L.y falls in the gap).
    assert mask.tolist() == [False, False, True, False, False, False, False, False, False]


def test_common_sample_orthogonal_needs_a_later_row() -> None:
    panel = _panel()
    mask = common_sample(panel.data, panel._layout, ["y", "x"], orthogonal=True)
    # observed rows, except the last observed one of each unit
    assert mask.tolist() == [True, True, True, False, False, True, True, True, False]


# ------------------------------------------------------------------ criteria
def test_mmsc() -> None:
    out = mmsc(10.0, 12, 4, 100)
    assert out["bic"] == pytest.approx(10.0 - 8 * math.log(100))
    assert out["hqic"] == pytest.approx(10.0 - 2.1 * 8 * math.log(math.log(100)))
    assert out["aic"] == pytest.approx(10.0 - 16.0)
    assert all(math.isnan(v) for v in mmsc(1.0, 3, 1, 1).values())


# ---------------------------------------------------------------- sequential
def _cand(orders: dict, last_p: dict, error: str | None = None) -> CandidateFit:
    nan = math.nan
    return CandidateFit(
        orders=orders,
        regressors=(),
        x_names=(),
        n_obs=1,
        n_groups=1,
        n_instruments=1,
        k=1,
        j_stat=nan,
        j_p=nan,
        ar={},
        beta=np.zeros(0),
        se=np.zeros(0),
        last_lag_p=last_p,
        criteria={"bic": nan, "hqic": nan, "aic": nan},
        error=error,
    )


def test_sequential_drops_the_least_significant_last_lag() -> None:
    grid = LagGrid.build("y", {"y": (1, 2), "x": (0, 1)})
    p = {  # (y, x) -> p-values of the last lags
        (1, 0): {"y": 0.00, "x": 0.00},
        (1, 1): {"y": 0.00, "x": 0.01},
        (2, 0): {"y": 0.90, "x": 0.00},
        (2, 1): {"y": 0.30, "x": 0.60},
    }
    cands = [_cand(o, p[(o["y"], o["x"])]) for o in grid.candidates()]
    choice, path = sequential_choice(grid, cands, 0.05)
    # (2,1): x least significant -> (2,0): y insignificant -> (1,0): all significant
    assert [cands[i].orders for i in path] == [
        {"y": 2, "x": 1},
        {"y": 2, "x": 0},
        {"y": 1, "x": 0},
    ]
    assert choice == path[-1]


def test_sequential_stops_on_a_failed_candidate() -> None:
    grid = LagGrid.build("y", {"y": (1, 2)})
    cands = [_cand({"y": 1}, {"y": 0.0}), _cand({"y": 2}, {"y": math.nan}, error="boom")]
    assert sequential_choice(grid, cands, 0.05) == (None, (1,))


# ------------------------------------------------------------------ the loop
def test_shared_system_equals_one_system_per_candidate(df: pd.DataFrame) -> None:
    spec = Xtabond2Spec.build(id_col="id", time_col="t", dep_var="y", **MODEL)
    grid = LagGrid.build("y", LAGS)
    panel = PanelData(df, "id", "t")
    shared = sel_mod.select(panel.data, panel._layout, spec, grid)
    regs = [spec.dep_var, *grid.regressors(grid.largest()), *spec.x_vars]
    touse = common_sample(panel.data, panel._layout, regs, orthogonal=False)
    for cand, orders in zip(shared.candidates, grid.candidates(), strict=True):
        regressors = (*grid.regressors(orders), *spec.x_vars)
        prepared = sel_mod.prepare(
            panel.data.copy(), panel._layout, replace(spec, x_vars=regressors), touse=touse
        )
        own = sel_mod._candidate(prepared, grid, orders, regressors, 0.05)
        np.testing.assert_allclose(cand.beta, own.beta, rtol=1e-10)
        np.testing.assert_allclose(cand.se, own.se, rtol=1e-10)
        assert cand.j_stat == pytest.approx(own.j_stat, rel=1e-10)
        assert cand.n_obs == own.n_obs


def test_selection_result(sel: pyx.LagSelectionResult) -> None:
    fit = sel.fit
    assert len(fit.candidates) == 4
    assert len({(c.n_obs, c.n_groups) for c in fit.candidates}) == 1  # common sample
    table = sel.table
    assert list(table.columns[:2]) == ["y", "x"]
    assert {"Hansen", "Hansen p", "AR(2) p", "MMSC-BIC", "chosen by"} <= set(table.columns)
    best = int(np.nanargmin(table["MMSC-BIC"]))
    assert fit.choices["bic"] == best
    assert sel.selected == fit.candidates[best].orders
    assert set(sel.choices) == {"bic", "hqic", "aic", "sequential"}
    assert "bic selects" in repr(sel)


def test_best_model_is_the_full_sample_fit(df: pd.DataFrame, sel: pyx.LagSelectionResult) -> None:
    res = sel.best_model()
    direct = pyx.PyXtabond2(
        df,
        "id",
        "t",
        "y",
        x_vars=sel.selected_regressors,
        **{k: v for k, v in MODEL.items() if k != "x_vars"},
    ).fit()
    np.testing.assert_array_equal(res.beta, direct.beta)
    with pytest.raises(ValueError, match="criterion"):
        sel.best_model("nope")


def test_summary_and_latex(sel: pyx.LagSelectionResult, capsys, tmp_path) -> None:  # noqa: ANN001
    sel.summary()
    text = capsys.readouterr().out
    assert "Andrews and Lu" in text and "MMSC-BIC" in text and "common to every" in text
    path = tmp_path / "sel.tex"
    tex = sel.to_latex(path)
    assert tex.startswith(r"\begin{table}") and path.read_text(encoding="utf-8") == tex


def test_method_on_the_model(df: pd.DataFrame, sel: pyx.LagSelectionResult) -> None:
    model = pyx.PyXtabond2(df, "id", "t", "y", **MODEL)
    via_method = model.select_lags(LAGS)
    for a, b in zip(via_method.fit.candidates, sel.fit.candidates, strict=True):
        np.testing.assert_array_equal(a.beta, b.beta)


def test_require_excludes_flagged_candidates(df: pd.DataFrame) -> None:
    sel = pyx.select_lags(df, "id", "t", "y", lags=LAGS, require=("ar2",), alpha=0.5, **MODEL)
    for name in ("bic", "hqic", "aic"):
        index = sel.fit.choices[name]
        assert index is None or "ar2" not in sel.fit.candidates[index].flags


def test_unidentified_candidate_is_reported_not_raised(df: pd.DataFrame) -> None:
    # two instruments only: the candidates with more than two regressors cannot be fitted
    sel = pyx.select_lags(
        df, "id", "t", "y", lags={"y": (1, 2, 3)}, gmm_vars=["y"], iv_vars=[],
        lag_limits_diff=(2, 3), collapse=True, twostep=True, robust=True,
    )  # fmt: skip
    errors = [c.error for c in sel.fit.candidates]
    assert errors[0] is None and errors[-1] is not None
    assert "not estimated" in sel.table["flags"].iloc[-1]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"criterion": "bad"}, "criterion"),
        ({"require": ("nope",)}, "require"),
        ({"alpha": 1.5}, "alpha"),
        ({"x_vars": ["w", "L.y"]}, "x_vars"),
        ({"instrument_lags": [0]}, "instrument_lags"),
        ({"instrument_lags": []}, "instrument_lags"),
        ({"instrument_lags": [2], "gmm_vars": None}, "GMM-style"),
    ],
)
def test_select_lags_rejects(df: pd.DataFrame, kwargs: dict, match: str) -> None:
    args = {**MODEL, **kwargs}
    with pytest.raises(SpecificationError, match=match):
        pyx.select_lags(df, "id", "t", "y", lags=LAGS, **args)


def test_warnings(df: pd.DataFrame) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pyx.select_lags(
            df, "id", "t", "y", lags={"y": (1, 2)}, gmm_vars=["y"], iv_vars=["w"],
            x_vars=["w"], common_sample=False,
        )  # fmt: skip
    messages = [str(w.message) for w in caught if issubclass(w.category, PyXtabond2Warning)]
    assert any("common_sample=False" in m for m in messages)
    assert any("Sargan" in m for m in messages)


class _Axes:
    """Stands for matplotlib's axes: records the calls."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple, dict]] = []

    def __getattr__(self, name: str):  # noqa: ANN204
        def record(*args: object, **kwargs: object) -> object:
            self.calls.append((name, args, kwargs))
            return (_Line(),) if name == "plot" else None

        return record


class _Line:
    def get_color(self) -> str:
        return "k"


def test_plot_marks_each_minimum(sel: pyx.LagSelectionResult) -> None:
    ax = _Axes()
    assert sel.plot(ax=ax) is ax
    lines = [c for c in ax.calls if c[0] == "plot"]
    labelled = [c for c in lines if "label" in c[2]]
    assert [c[2]["label"] for c in labelled] == ["MMSC-BIC", "MMSC-HQIC", "MMSC-AIC"]
    stars = [c for c in lines if c[2].get("marker") == "*"]
    assert [s[1][0] for s in stars] == [[sel.fit.choices[n]] for n in ("bic", "hqic", "aic")]


# ------------------------------------------------------- instrument lags (D1, b)
def test_instrument_depths_and_ranges() -> None:
    assert instrument_depths([2, None, 2, 1]) == (2, None, 1)
    for bad in ([0], [1.5], [True], []):
        with pytest.raises(SpecificationError, match="instrument_lags"):
            instrument_depths(bad)
    groups = with_depth([pyx.GMMStyle("y", (2, None)), pyx.GMMStyle("x", (1, 4))], 2)
    assert [g.lag for g in groups] == [(2, 3), (1, 2)]
    assert [g.lag for g in with_depth(groups, None)] == [(2, None), (1, None)]


@pytest.fixture(scope="module")
def sel_depth(df: pd.DataFrame) -> pyx.LagSelectionResult:
    return pyx.select_lags(df, "id", "t", "y", lags=LAGS, instrument_lags=[1, None], **MODEL)


def test_instrument_lags_candidates(sel: pyx.LagSelectionResult, sel_depth) -> None:  # noqa: ANN001
    fit = sel_depth.fit
    assert fit.instrument_lags == (1, None) and len(fit.candidates) == 8
    assert [c.instrument_lags for c in fit.candidates] == [1] * 4 + [None] * 4
    assert fit.candidates[0].gmm_lags == ((2, 2),)
    # depth "every lag" is the model as given: the same candidates as without the option
    for a, b in zip(fit.candidates[4:], sel.fit.candidates, strict=True):
        np.testing.assert_array_equal(a.beta, b.beta)
        assert a.criteria == b.criteria
    assert fit.candidates[0].n_instruments < fit.candidates[4].n_instruments
    assert len({(c.n_obs, c.n_groups) for c in fit.candidates}) == 1
    assert max(fit.sequential_path) < 4  # the sequential method stays on the first depth
    assert list(sel_depth.table["instr. lags"]) == ["1"] * 4 + ["all"] * 4
    assert "Instrument lags    : 1, all" in _summary(sel_depth)


def _summary(sel: pyx.LagSelectionResult) -> str:
    import contextlib
    import io

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        sel.summary()
    return buf.getvalue()


def test_instrument_lags_best_model(df: pd.DataFrame, sel_depth) -> None:  # noqa: ANN001
    for name in ("bic", "aic"):
        index = sel_depth.fit.choices[name]
        cand = sel_depth.fit.candidates[index]
        gmm = sel_depth._gmm_of(cand)
        assert [g.lag for g in gmm] == list(cand.gmm_lags)
        res = sel_depth.best_model(name)
        direct = pyx.PyXtabond2(
            df,
            "id",
            "t",
            "y",
            x_vars=list(cand.regressors),
            gmm=gmm,
            **{k: v for k, v in MODEL.items() if k not in ("x_vars", "gmm_vars")},
        ).fit()
        np.testing.assert_array_equal(res.beta, direct.beta)
    assert sel_depth.selected_gmm == sel_depth._gmm_of(
        sel_depth.fit.candidates[sel_depth.fit.selected]
    )


def test_parallel_loop_equals_serial(df: pd.DataFrame, monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.setattr(sel_mod.os, "cpu_count", lambda: 8)
    parallel = pyx.select_lags(df, "id", "t", "y", lags=LAGS, instrument_lags=[1, None], **MODEL)
    monkeypatch.setattr(sel_mod, "concurrent_calls_safe", lambda: False)
    serial = pyx.select_lags(df, "id", "t", "y", lags=LAGS, instrument_lags=[1, None], **MODEL)
    for a, b in zip(parallel.fit.candidates, serial.fit.candidates, strict=True):
        assert a.orders == b.orders and a.instrument_lags == b.instrument_lags
        np.testing.assert_array_equal(a.beta, b.beta)
        np.testing.assert_array_equal(a.se, b.se)
        assert a.criteria == b.criteria

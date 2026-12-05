"""The 0.0.4 classes kept as façades (plan point H.1.1): driven by hand, they give the fit's values.

``GMMEngine`` rebuilt from the matrices of a fit, ``compute_diff_sargan_tests`` on it,
``SystemGMMBuilder`` and ``PanelData`` on a panel small enough to check by hand, and the bundled
datasets.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from pyxtabond2 import PyXtabond2, list_datasets, load_dataset
from pyxtabond2._errors import SpecificationError
from pyxtabond2.core.partition import Partition
from pyxtabond2.data_utils import PanelData
from pyxtabond2.diagnostics import compute_diff_sargan_tests
from pyxtabond2.engine import GMMEngine
from pyxtabond2.estimation import variance
from pyxtabond2.gmm_builder import SystemGMMBuilder

MODEL = {
    "id_col": "Country",
    "time_col": "Year",
    "dep_var": "Growth",
    "x_vars": ["L.Growth", "Capital"],
    "gmm_vars": ["Growth", "Capital"],
    "iv_vars": ["Labor"],
    "model_type": "system",
    "collapse": True,
}


def _fit(**options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PyXtabond2(load_dataset("df_panel.csv"), **{**MODEL, **options}).fit()


@pytest.fixture(scope="module")
def two_step():
    return _fit(twostep=True, robust=True)


def _engine_like(e, **kwargs):
    """A GMMEngine built by hand from the matrices of the fitted engine ``e``."""
    return GMMEngine(
        e.y,
        e.X,
        e.Z,
        group_ids=e.group_ids,
        is_level=e.is_level,
        t_index=e.t_index,
        T_span=e.T_span,
        y_lvl=e.y_lvl,
        X_lvl=e.X_lvl,
        **kwargs,
    )


# ----------------------------------------------------------------------------- GMMEngine


def test_engine_by_hand_equals_fit(two_step):
    e = two_step.engine
    eng = _engine_like(e)
    beta, se, V = eng.estimate_two_step_robust()
    np.testing.assert_array_equal(beta, two_step.beta)
    np.testing.assert_array_equal(V, e.V2_robust)
    np.testing.assert_array_equal(se.ravel(), np.sqrt(np.diag(V)))
    assert eng.get_wald_test() == e.get_wald_test()
    mine, theirs = eng.get_diagnostics(), e.get_diagnostics()
    assert mine.keys() == theirs.keys()
    assert mine["hansen"] == theirs["hansen"]
    assert mine["ar"] == theirs["ar"]


def test_engine_one_step_and_small():
    res = _fit(small=True)
    e = res.engine
    eng = _engine_like(e, small=True)
    np.testing.assert_array_equal(eng.estimate_one_step(), e.beta1)
    stat, df, p, kind = eng.get_wald_test()
    assert kind == "F" and df == e.k_vars - 1 and 0.0 <= p <= 1.0  # the constant is not tested
    # small two-step: the variance is scaled by (N-1)/(N-k) and the cluster factor
    small2 = _engine_like(_fit(twostep=True, robust=True, small=True).engine, small=True)
    plain2 = _engine_like(_fit(twostep=True, robust=True).engine)
    _, _, v_small = small2.estimate_two_step_robust()
    _, _, v_plain = plain2.estimate_two_step_robust()
    n = int(np.sum(small2.is_level))
    factor = (n - 1.0) / (n - small2.k_vars) * small2.N_clusters / (small2.N_clusters - 1.0)
    np.testing.assert_allclose(v_small, v_plain * factor, rtol=1e-12)


def test_engine_group_structure_reused(two_step):
    e = two_step.engine
    reference = _engine_like(e).estimate_two_step_robust()[0]
    groups = np.unique(e.group_ids)
    masks = [e.group_ids == g for g in groups]
    from_pair = _engine_like(e, group_structure=(groups, masks))
    np.testing.assert_array_equal(from_pair.estimate_two_step_robust()[0], reference)
    from_partition = _engine_like(e, group_structure=Partition.from_labels(e.group_ids))
    np.testing.assert_array_equal(from_partition.estimate_two_step_robust()[0], reference)


def test_engine_clusters_coarser_than_units(two_step):
    e = two_step.engine
    codes = pd.factorize(e.group_ids)[0]
    regions = codes % 7
    eng = _engine_like(e, cluster_ids=regions)
    assert eng.N_clusters == 7 and eng.N_groups == e.N_groups
    eng.estimate_two_step_robust()
    assert eng._cluster_qc_factor() == 1.0  # cluster() coarsens the panel: no N/(N-1)
    same = _engine_like(e, cluster_ids=codes * 10 + 3)  # same partition, other labels
    assert same._cluster_qc_factor() == same.N_clusters / (same.N_clusters - 1.0)
    assert GMMEngine._same_partition(e.group_ids, codes * 10 + 3)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"h": 4}, r"h\(4\) invalid"),
        ({"artests": 0}, r"artests\(0\) invalid"),
        ({"arlevels": True, "is_level": None}, "arlevels is only valid"),
    ],
)
def test_engine_rejects(two_step, kwargs, message):
    e = two_step.engine
    args = {"group_ids": e.group_ids, "is_level": e.is_level, **kwargs}
    with pytest.raises(SpecificationError, match=message):
        GMMEngine(e.y, e.X, e.Z, **args)


def test_engine_without_rank_check(two_step):
    e = two_step.engine
    eng = _engine_like(e, check_rank=False)
    assert eng.z_rank == eng.n_instruments


# ----------------------------------------------------------------- diff-in-Hansen façade


def test_diff_sargan_facade_equals_fit(two_step):
    e = two_step.engine
    hansen_stat = two_step.diag["hansen"][0]
    df_full = e.n_instruments - e.k_vars
    tests = compute_diff_sargan_tests(
        e,
        model_type="system",
        iv_vars=["Labor"],
        twostep=True,
        robust=True,
        small=False,
        orthogonal=False,
        stat_full_c=hansen_stat,
        df_full_c=df_full,
    )
    assert [t["name"] for t in tests] == ["GMM instruments for levels", "iv(Labor)"]
    by_stat = {round(t["stat_rest"], 10): t for t in two_step.diag["diff_sargan"]}
    for t in tests:
        fit_test = by_stat[round(t["stat_rest"], 10)]
        assert t["df_rest"] == fit_test["df_rest"]
        assert t["diff_stat"] == pytest.approx(fit_test["diff_stat"], rel=1e-12)
        assert t["diff_p"] == pytest.approx(fit_test["diff_p"], rel=1e-10, abs=1e-15)


# ------------------------------------------------------------ SystemGMMBuilder, PanelData

SMALL = pd.DataFrame(
    {
        "id": [1] * 4 + [2] * 4,
        "t": [1, 2, 3, 4] * 2,
        "y": [1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0],
        "x": [5.0, 6.0, 7.0, 8.0, 1.0, 1.0, 2.0, 3.0],
    }
)


@pytest.fixture
def small_panel():
    panel = PanelData(SMALL, "id", "t")
    panel.data["D_y"] = panel.get_first_difference("y")
    panel.data["D_x"] = panel.get_first_difference("x")
    return panel


def test_builder_gmm_instruments_by_hand(small_panel):
    b = SystemGMMBuilder(small_panel)
    assert (b.t_min, b.t_max, b.T_span) == (1, 4, 4)
    Z = b.build_system_instruments("y", (2, None), collapse=True)
    # rows: unit 1 (4 differenced rows, 4 levels rows), then unit 2; columns: L2.y, L3.y in
    # the differenced equation, L.D.y in the levels equation
    unit1 = [[0, 0, 0], [0, 0, 0], [1, 0, 0], [2, 1, 0], [0, 0, 0], [0, 0, 0], [0, 0, 1], [0, 0, 1]]
    np.testing.assert_array_equal(Z[:8], unit1)
    np.testing.assert_array_equal(Z[8:], np.array(unit1) * 10)


def test_builder_iv_instruments(small_panel):
    b = SystemGMMBuilder(small_panel)
    Z = b.build_iv_instruments("x")
    np.testing.assert_array_equal(Z[1:4, 0], [1, 1, 1])  # D.x, unit 1
    np.testing.assert_array_equal(Z[5:8, 1], [6, 7, 8])  # x in levels, unit 1
    np.testing.assert_array_equal(Z[13:16, 1], [1, 2, 3])  # unit 2
    cons = b.build_iv_instruments("_cons", include_in_diff=False)
    np.testing.assert_array_equal(cons.ravel(), ([0] * 4 + [1] * 4) * 2)
    with pytest.raises(ValueError, match="at least one equation"):
        b.build_iv_instruments("x", include_in_diff=False, include_in_level=False)


def test_panel_data_operators(small_panel, capsys):
    assert repr(small_panel).startswith("<PanelData: 8 obs, 2 groups on 'id'")
    assert "(balanced)" in repr(small_panel)
    small_panel.summary()
    out = capsys.readouterr().out
    assert "Balanced        : Yes" in out and "Variables (4): y, x, D_y, D_x" in out
    lag2 = small_panel.get_lag("y", 2).to_numpy()
    np.testing.assert_array_equal(lag2[:4], [np.nan, np.nan, 1, 2])
    fod = small_panel.get_fod("x").to_numpy()
    # x_t - mean(future x), scaled by sqrt(T_rest / (T_rest + 1)): unit 1, t = 1
    assert fod[0] == pytest.approx(np.sqrt(3 / 4) * (5.0 - 7.0))
    for method in ("get_lag", "get_first_difference", "get_fod"):
        with pytest.raises(KeyError, match="does not exist"):
            getattr(small_panel, method)("nope")


def test_panel_data_unbalanced_and_rebuild(capsys):
    df = SMALL.copy()
    df.loc[2, "id"] = np.nan  # one missing id: dropped with a message
    panel = PanelData(df, "id", "t")
    assert "1 observations were dropped" in capsys.readouterr().out
    assert "unbalanced, 7/8 obs" in repr(panel)
    panel.summary()
    assert "Balanced        : No" in capsys.readouterr().out
    # rebuild_fast: same layout, new values of the other columns
    reference = PanelData(SMALL, "id", "t")
    changed = SMALL.assign(y=SMALL["y"] * 2)
    rebuilt = PanelData.rebuild_fast(reference, changed)
    np.testing.assert_array_equal(rebuilt.data["y"], reference.data["y"] * 2)
    np.testing.assert_array_equal(rebuilt.get_lag("y").to_numpy(), reference.get_lag("y") * 2)
    with pytest.raises(ValueError, match="No valid observations"):
        PanelData(SMALL.assign(id=np.nan), "id", "t")


# ------------------------------------------------------------------- datasets, variance


def test_datasets(capsys, monkeypatch):
    assert list_datasets() == ["df_panel.csv"]
    assert "df_panel.csv" in capsys.readouterr().out
    assert load_dataset("df_panel.csv").shape == (2000, 8)
    with pytest.raises(FileNotFoundError, match="could not be found"):
        load_dataset("missing.csv")
    monkeypatch.setattr("os.path.exists", lambda path: True)
    monkeypatch.setattr(pd, "read_stata", lambda path: "stata")
    monkeypatch.setattr(pd, "read_excel", lambda path: "excel")
    assert load_dataset("a.dta") == "stata"
    assert load_dataset("a.xlsx") == "excel"
    with pytest.raises(ValueError, match="Unsupported file format"):
        load_dataset("a.txt")


def test_datasets_missing_directory(capsys, monkeypatch):
    monkeypatch.setattr("os.path.exists", lambda path: False)
    assert list_datasets() == []
    assert "No datasets" in capsys.readouterr().out


def test_variance_pieces():
    a = np.array([1, 1, 2, 2, 3])
    assert variance.same_partition(a, a * 5 + 1)
    assert not variance.same_partition(a, np.array([1, 1, 2, 3, 3]))  # same count, other split
    assert not variance.same_partition(a, np.array([1, 1, 1, 1, 2]))  # fewer groups
    assert not variance.same_partition(a, a[:4])
    assert variance.cluster_qc_factor(3, None, a) == 1.5
    assert variance.cluster_qc_factor(2, np.array([1, 1, 1, 2, 2]), a) == 1.0
    assert variance.effective_obs(np.array([False, True, True]), 3) == 2
    assert variance.effective_obs(None, 3) == 3
    rng = np.random.default_rng(0)
    X, Z = rng.normal(size=(20, 2)), rng.normal(size=(20, 4))
    W1, S1, V1 = np.eye(4), np.diag([1.0, 2.0, 3.0, 4.0]), np.array([[2.0, 0.1], [0.1, 1.0]])
    expected = V1 @ (X.T @ Z @ W1 @ S1 @ W1 @ Z.T @ X) @ V1
    np.testing.assert_allclose(variance.onestep_robust_variance(X, Z, W1, V1, S1), expected)
    np.testing.assert_allclose(
        variance.onestep_robust_variance(X, Z, W1, V1, S1, XZ=X.T @ Z), expected
    )

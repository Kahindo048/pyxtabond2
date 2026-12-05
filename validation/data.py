"""Validation datasets (plan point D.1.3).

Every dataset is built here once and written to ``validation/data/<name>.dta`` for Stata; the
Python side reads the same rows through :func:`load`. Lagged regressors are computed by calendar
time (``L{k}_{var}`` is the value at ``t - k`` of the same unit, missing when that period is
absent), which is what Stata's ``L{k}.var`` gives on ``xtset`` data, so the do-files can use the
operator while Python uses the column.

* ``panel``: the bundled ``df_panel.csv`` (200 countries x 10 years), numeric ``country_id``,
  a coarser ``region_id`` (20 regions of 10 countries) and a very coarse ``bloc_id`` (2 blocs of
  100 countries) for ``cluster()``.
* ``panel_unb``: the same panel without every seventh row (gaps inside and at the edges).
* ``panel_gap`` and ``panel_late``: the panel without one interior row (country 1, year 5)
  or without the first row of country 1 (cases 7 and 8 of the former ``stata_validation/``).
* ``panel_t3``: the first three years of the panel, so that the differenced equation has a
  single usable period.
* ``abdata``: Arellano and Bond (1991), from Stata's ``webuse abdata`` (unbalanced, 140 firms,
  7 to 9 years); written by ``stata/prepare.do``.
* ``sim2000`` and ``sim10000``: simulated dynamic panels (N units x 10 years, seed fixed).

Usage::

    python -m validation.data      # writes the .dta files that Stata reads
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"

#: ``name -> (unit id column, time column)``.
PANELS = {
    "panel": ("country_id", "Year"),
    "panel_unb": ("country_id", "Year"),
    "panel_gap": ("country_id", "Year"),
    "panel_late": ("country_id", "Year"),
    "panel_t3": ("country_id", "Year"),
    "abdata": ("id", "year"),
    "sim2000": ("id", "t"),
    "sim10000": ("id", "t"),
}

#: Lagged columns added to each dataset: ``var -> lags``.
LAGS = {
    "panel": {"Growth": (1,)},
    "panel_unb": {"Growth": (1,)},
    "panel_gap": {"Growth": (1,)},
    "panel_late": {"Growth": (1,)},
    "panel_t3": {"Growth": (1,)},
    "abdata": {"n": (1, 2), "w": (1,), "k": (1, 2), "ys": (1, 2)},
    "sim2000": {"y": (1,)},
    "sim10000": {"y": (1,)},
}


def calendar_lag(df: pd.DataFrame, unit: str, time: str, var: str, k: int) -> np.ndarray:
    """Value of ``var`` at ``t - k`` for the same unit (NaN when that row does not exist)."""
    values = df.set_index([unit, time])[var]
    wanted = pd.MultiIndex.from_arrays([df[unit], df[time] - k])
    return values.reindex(wanted).to_numpy(dtype=np.float64)


def add_lags(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Add the ``L{k}_{var}`` columns of :data:`LAGS` to a copy of ``df``."""
    unit, time = PANELS[name]
    out = df.copy()
    for var, lags in LAGS[name].items():
        for k in lags:
            out[f"L{k}_{var}"] = calendar_lag(out, unit, time, var, k)
    return out


def _panel() -> pd.DataFrame:
    from pyxtabond2 import load_dataset

    df = load_dataset("df_panel.csv").sort_values(["Country", "Year"]).reset_index(drop=True)
    countries = sorted(df["Country"].unique())
    df["country_id"] = df["Country"].map({c: i + 1 for i, c in enumerate(countries)})
    df["region_id"] = df["Country"].map({c: i // 10 + 1 for i, c in enumerate(countries)})
    df["bloc_id"] = df["Country"].map({c: i // 100 + 1 for i, c in enumerate(countries)})
    return df


def _panel_unb() -> pd.DataFrame:
    df = _panel()
    return df[np.arange(len(df)) % 7 != 3].reset_index(drop=True)


def _panel_without(country_id: int, year: int) -> pd.DataFrame:
    df = _panel()
    return df[~((df["country_id"] == country_id) & (df["Year"] == year))].reset_index(drop=True)


def simulate(n_units: int, n_years: int = 10, seed: int = 20261204, burn: int = 20) -> pd.DataFrame:
    """Dynamic panel ``y = 0.5 L.y + 0.4 x - 0.2 w + mu + e``, ``x`` correlated with ``mu``.

    ``x`` is predetermined (``x = 0.6 L.x + 0.4 mu + 0.3 L.e + v``) and ``w`` strictly
    exogenous. ``burn`` initial periods are dropped.
    """
    rng = np.random.default_rng(seed)
    total = n_years + burn
    mu = rng.normal(size=n_units)
    y = np.zeros((n_units, total))
    x = np.zeros((n_units, total))
    w = rng.normal(size=(n_units, total))
    e = rng.normal(size=(n_units, total))
    v = rng.normal(size=(n_units, total))
    for t in range(1, total):
        x[:, t] = 0.6 * x[:, t - 1] + 0.4 * mu + 0.3 * e[:, t - 1] + v[:, t]
        y[:, t] = 0.5 * y[:, t - 1] + 0.4 * x[:, t] - 0.2 * w[:, t] + mu + e[:, t]
    keep = slice(burn, total)
    return pd.DataFrame(
        {
            "id": np.repeat(np.arange(1, n_units + 1), n_years),
            "t": np.tile(np.arange(1, n_years + 1), n_units),
            "y": y[:, keep].ravel(),
            "x": x[:, keep].ravel(),
            "w": w[:, keep].ravel(),
        }
    )


def _abdata() -> pd.DataFrame:
    path = DATA_DIR / "abdata.dta"
    if not path.exists():
        raise FileNotFoundError(f"{path}: run validation/stata/prepare.do (webuse abdata) first")
    df = pd.read_stata(path, convert_categoricals=False)
    df["id"] = df["id"].astype("int64")
    df["year"] = df["year"].astype("int64")
    return df.sort_values(["id", "year"]).reset_index(drop=True)


_BUILDERS = {
    "panel": _panel,
    "panel_unb": _panel_unb,
    "panel_gap": lambda: _panel_without(1, 5),
    "panel_late": lambda: _panel_without(1, 0),
    "panel_t3": lambda: _panel()[lambda d: d["Year"] <= 2].reset_index(drop=True),
    "abdata": _abdata,
    "sim2000": lambda: simulate(2000),
    "sim10000": lambda: simulate(10000),
}


#: Timing panels of plan point D.3.1, ``bench_{N}_{T}``: :func:`simulate` with N units, T years.
BENCH = {f"bench_{n}_{t}": (n, t) for n in (200, 1000, 5000, 10000) for t in (10, 20)}
for _name, (_n, _t) in BENCH.items():
    PANELS[_name] = ("id", "t")
    LAGS[_name] = {"y": (1,)}
    _BUILDERS[_name] = lambda n=_n, t=_t: simulate(n, n_years=t)


def load(name: str) -> pd.DataFrame:
    """The dataset ``name`` with its lagged columns, as both Python and Stata see it."""
    return add_lags(_BUILDERS[name](), name)


STATA_FILES = (
    "panel", "panel_unb", "panel_gap", "panel_late", "panel_t3", "sim2000", "sim10000",
)  # fmt: skip


def write_all(names: tuple[str, ...] = STATA_FILES) -> None:
    """Write the datasets Stata reads (``abdata`` comes from Stata itself)."""
    DATA_DIR.mkdir(exist_ok=True)
    for name in names:
        df = load(name).drop(columns=["Country"], errors="ignore")
        df.to_stata(DATA_DIR / f"{name}.dta", write_index=False, version=118)
        print(f"{name}.dta: {len(df)} rows, {df[PANELS[name][0]].nunique()} units")


if __name__ == "__main__":
    write_all()

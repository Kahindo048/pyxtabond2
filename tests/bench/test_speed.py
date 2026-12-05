"""Speed non-regression (F.5.3), against Stata and against a saved run.

Run on the machine of ``docs/performance/point_de_depart.json``, where Stata was timed::

    pytest -m bench                                   # targets against Stata
    pytest -m bench --benchmark-autosave              # keep this run as a reference
    pytest -m bench --benchmark-compare --benchmark-compare-fail=median:25%

Each configuration of the bench grid (``validation.bench_cases``) is fitted as the grid times
it (a fresh copy of the data each round), and its median must beat Stata's median by the plan's
target (F.5.2): at least as fast below N = 2000 units, five times as fast from N = 2000.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import pytest

from validation import data
from validation.bench_cases import BY_KEY, BenchCase

pytestmark = pytest.mark.bench

ROOT = Path(__file__).resolve().parents[2]
STATA = json.loads((ROOT / "docs" / "performance" / "point_de_depart.json").read_text("utf-8"))
KEYS = (
    "N200_T10_c_2r",
    "N1000_T10_nc_2r",
    "N1000_T20_c_2r",
    "N5000_T10_c_2r",
    "N5000_T20_c_2r",
    "N10000_T10_c_1",
    "N10000_T20_c_2r",
)


def _target(n_units: int) -> float:
    return 5.0 if n_units >= 2000 else 1.0


@pytest.fixture(scope="module", autouse=True)
def _warm() -> None:
    """Compile the kernels and fill the caches before timing (dense and sparse paths)."""
    from pyxtabond2 import PyXtabond2

    warnings.simplefilter("ignore")
    for collapse in (True, False):
        warm = BenchCase(200, 10, collapse, True).case()
        PyXtabond2(data.load(warm.data), **warm.python_kwargs()).fit()


@pytest.mark.parametrize("key", KEYS)
def test_fit_speed(benchmark: Any, key: str) -> None:
    from pyxtabond2 import PyXtabond2

    b = BY_KEY[key]
    df, kwargs = data.load(b.data), b.case().python_kwargs()
    warnings.simplefilter("ignore")
    benchmark.pedantic(
        lambda frame: PyXtabond2(frame, **kwargs).fit(),
        setup=lambda: ((df.copy(),), {}),
        rounds=5,
        warmup_rounds=1,
    )
    stata = STATA["rows"][key]["stata"]["median"]
    python = benchmark.stats.stats.median
    target = _target(b.n)
    benchmark.extra_info.update(stata_median=stata, speedup=stata / python, target=target)
    assert stata / python >= target, f"{key}: {stata / python:.2f}x Stata, target {target}x"

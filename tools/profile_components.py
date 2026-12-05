"""Time of one fit by component, on the grid of D.3.1 (plan point F.1.1).

Each component is a set of package functions, wrapped for the run by a timer: when one calls
another (``diff_in_hansen`` refits through ``gmm_solve``), the time goes to the outermost one,
so the shares add up to the fit's time; what no component covers is "other" (results objects,
pandas bookkeeping). The fit is the one ``validation.bench_cases`` times: Numba is warmed up
first, the data are already in memory.

Usage::

    python tools/profile_components.py                   # whole grid -> validation/out
    python tools/profile_components.py N5000_T10_nc_2r   # some configurations, printed only
"""

from __future__ import annotations

import functools
import json
import sys
import time
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from validation import data  # noqa: E402
from validation.bench_cases import BY_KEY, GRID, BenchCase  # noqa: E402

OUT = ROOT / "validation" / "out" / "profile_components.json"

# Component -> "module:qualified name" of the functions it covers.
COMPONENTS: dict[str, tuple[str, ...]] = {
    "panel": ("pyxtabond2.public.panel:PanelData.__init__",),
    "names, checks": (
        "pyxtabond2.public.estimator:_resolve_operators",
        "pyxtabond2.data.checks:check_variables",
    ),
    "transforms": (
        "pyxtabond2.public.panel:PanelData.get_first_difference",
        "pyxtabond2.data.panel:Panel.fod",
    ),
    "instruments (Z)": ("pyxtabond2.instruments.builder:instrument_matrix",),
    "stacking": ("pyxtabond2.instruments.stack:build_system",),
    "zero columns, rank": (
        "pyxtabond2.estimation.fit:_usable_block",
        "pyxtabond2.estimation.fit:check_identification",
    ),
    "W1 (Z'HZ)": ("pyxtabond2.core.gmm:one_step_moments",),
    "solve": ("pyxtabond2.core.gmm:gmm_solve",),
    "S (Z'ee'Z)": ("pyxtabond2.core.gmm:accumulate_S",),
    "inverse of S": ("pyxtabond2.core.linalg:moment_weight_dropped",),
    "Windmeijer": ("pyxtabond2.core.gmm:windmeijer",),
    "one-step robust V": ("pyxtabond2.estimation.variance:onestep_robust_variance",),
    "AR tests": (
        "pyxtabond2.estimation.tests:_ar_sums",
        "pyxtabond2.estimation.tests:_ar_finish",
    ),
    "Sargan, Hansen": (
        "pyxtabond2.estimation.tests:j_statistic",
        "pyxtabond2.estimation.tests:j_form",
        "pyxtabond2.estimation.tests:sargan_sigma2",
    ),
    "Z'v products": ("pyxtabond2.core.gmm:z_cross",),
    "diff-in-Hansen": (
        "pyxtabond2.estimation.diff_sargan:diff_in_hansen",
        "pyxtabond2.estimation.diff_sargan:full_statistic",
    ),
}


class _Clock:
    """Seconds by component, the outermost wrapped call taking the time of nested ones."""

    def __init__(self) -> None:
        self.seconds: dict[str, float] = dict.fromkeys(COMPONENTS, 0.0)
        self.depth = 0

    def wrap(self, label: str, fn: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(fn)
        def timed(*args: Any, **kwargs: Any) -> Any:
            if self.depth:
                return fn(*args, **kwargs)
            self.depth += 1
            start = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                self.seconds[label] += time.perf_counter() - start
                self.depth -= 1

        return timed


def _install(clock: _Clock) -> Callable[[], None]:
    """Wrap every component function wherever the package refers to it; return the undo."""
    import importlib

    undo: list[tuple[object, str, object]] = []
    for label, targets in COMPONENTS.items():
        for target in targets:
            module_name, qualname = target.split(":")
            owner: Any = importlib.import_module(module_name)
            *path, attr = qualname.split(".")
            for part in path:
                owner = getattr(owner, part)
            original = owner.__dict__[attr]
            timed = clock.wrap(label, original)
            # The defining module or class, and every package module that imported the name.
            holders = [owner] + [
                m
                for name, m in list(sys.modules.items())
                if name.startswith("pyxtabond2") and m is not owner and not path
            ]
            for holder in holders:
                if getattr(holder, "__dict__", {}).get(attr) is original:
                    undo.append((holder, attr, original))
                    setattr(holder, attr, timed)

    def restore() -> None:
        for holder, attr, original in reversed(undo):
            setattr(holder, attr, original)

    return restore


def profile(key: str) -> dict[str, Any]:
    """Seconds of one fit of ``key``, total and by component."""
    from pyxtabond2 import PyXtabond2

    warnings.simplefilter("ignore")
    for collapse in (True, False):  # dense and sparse instrument paths (F.2.6)
        warm = BenchCase(200, 10, collapse, True).case()
        PyXtabond2(data.load(warm.data), **warm.python_kwargs()).fit()
    b = BY_KEY[key]
    df, kwargs = data.load(b.data), b.case().python_kwargs()
    clock = _Clock()
    undo = _install(clock)
    try:
        start = time.perf_counter()
        PyXtabond2(df.copy(), **kwargs).fit()
        total = time.perf_counter() - start
    finally:
        undo()
    parts = {k: v for k, v in clock.seconds.items() if v > 0}
    parts["other"] = total - sum(parts.values())
    return {"total": total, "components": parts}


def _print(key: str, result: dict[str, Any]) -> None:
    total = result["total"]
    print(f"{key}: {total:.3f} s")
    for label, sec in sorted(result["components"].items(), key=lambda kv: -kv[1]):
        print(f"  {label:<20} {sec:8.3f} s  {100 * sec / total:5.1f} %")


def main(argv: list[str]) -> None:
    """Profile the given configurations, or the whole grid into ``validation/out``."""
    keys = argv or [b.key for b in GRID]
    results = {}
    for key in keys:
        results[key] = profile(key)
        _print(key, results[key])
    if not argv:
        OUT.parent.mkdir(exist_ok=True)
        OUT.write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])

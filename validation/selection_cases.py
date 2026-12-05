"""Validation of the lag selection against Stata (plan points G.3.1 and G.3.2).

Each case is a ``select_lags`` call. Stata builds the common sample itself, with its own
operators (``pyx_common``), then runs every candidate as ``xtabond2 ... if pyx_common`` and
recomputes the three MMSC from ``e(hansen)`` (or ``e(sargan)``), ``e(j)``, ``colsof(e(b))`` and
``e(N_g)``. Each candidate is compared like a validation case: coefficients, standard errors,
N, groups, instruments, parameters, J and its p-value, the criteria, AR(1) and AR(2).

Usage::

    python -m validation.selection_cases do        # writes validation/stata/selection.do
    # PowerShell: & .\\validation\\run_stata.ps1 -Do validation\\stata\\selection.do
    python -m validation.selection_cases report    # compare (from validation/out)
    python -m validation.selection_cases freeze    # -> tests/golden/selection_master.json
"""

from __future__ import annotations

import json
import sys
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from validation import data
from validation.cases import _MATA, OUT_DIR, STATA_DIR, Case, Group
from validation.compare import compare_case, load_stata, report

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests" / "golden" / "selection_master.json"

#: Rows of ``<tag>_scal.csv`` of a candidate.
SCALARS = ("N", "N_g", "j", "k", "J", "J_p", "bic", "hqic", "aic")


@dataclass(frozen=True)
class SelCase:
    """One ``select_lags`` call: a model (``case``, its ``x`` the fixed regressors) and ``lags``."""

    tag: str
    case: Case
    lags: tuple[tuple[str, tuple[int, ...]], ...]
    instrument_lags: tuple[int | None, ...] = ()
    note: str = field(default="", compare=False)

    @property
    def lags_dict(self) -> dict[str, tuple[int, ...]]:
        return dict(self.lags)

    def python_kwargs(self) -> dict[str, Any]:
        kw = self.case.python_kwargs()
        kw["lags"] = self.lags_dict
        if self.instrument_lags:
            kw["instrument_lags"] = list(self.instrument_lags)
        return kw

    def models(self) -> list[tuple[Case, dict[str, int]]]:
        """Each candidate as a model (its instruments) and its orders, in the selection's order."""
        out = []
        for depth in self.instrument_lags or (None,):
            case = self.case
            if self.instrument_lags:
                groups = tuple(
                    g if g.style != "gmm" else replace(g, lag=_depth(g.lag[0], depth))
                    for g in case.groups
                )
                case = replace(case, groups=groups)
            out += [(case, orders) for orders in _grid(self).candidates()]
        return out

    def selection(self) -> Any:
        """``select_lags(...)`` of the case."""
        from pyxtabond2 import select_lags

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return select_lags(data.load(self.case.data), **self.python_kwargs())


def _depth(first: int, depth: int | None) -> tuple[int, int | None]:
    return (first, None if depth is None else first + depth - 1)


def _grid(sc: SelCase) -> Any:
    from pyxtabond2.selection.candidates import LagGrid

    return LagGrid.build(sc.case.y, sc.lags_dict)


def _names(regressors: list[str]) -> list[str]:
    """Stata's names of the columns behind operator names (``L(0/2).x`` -> x, L.x, L2.x)."""
    from pyxtabond2.data.operators import expand_name

    out = []
    for name in regressors:
        ops = expand_name(name)
        out += [name] if ops is None else [op.name for op in ops]
    return out


# --------------------------------------------------------------------- cases
_SIM_GROUPS = (Group("gmm", ("y", "x"), (2, None), collapse=True), Group("iv", ("w",)))
_AB_IV = ("w", "L.w", "k", "L.k", "L2.k", "yr1980", "yr1981", "yr1982", "yr1983", "yr1984")

SEL_CASES: tuple[SelCase, ...] = (
    # system, two-step robust, collapsed; first differences: one shared system
    SelCase(
        "sel_sim_s2rc",
        Case(
            tag="",
            data="bench_200_10",
            y="y",
            x=("w",),
            groups=_SIM_GROUPS,
            system=True,
            twostep=True,
            robust=True,
        ),
        (("y", (1, 2, 3)), ("x", (0, 1, 2))),
    ),
    # difference GMM, two-step robust, panel with gaps (abdata), time dummies fixed
    SelCase(
        "sel_ab_d2r",
        Case(
            tag="",
            data="abdata",
            y="n",
            x=("yr1980", "yr1981", "yr1982", "yr1983", "yr1984"),
            groups=(Group("gmm", ("n",), (2, None)), Group("iv", _AB_IV)),
            twostep=True,
            robust=True,
        ),
        (("n", (1, 2)), ("w", (0, 1)), ("k", (0, 1, 2))),
    ),
    # system, one-step non-robust (Sargan), forward orthogonal deviations, unbalanced panel
    SelCase(
        "sel_unb_sfod1",
        Case(
            tag="",
            data="panel_unb",
            y="Growth",
            x=("Labor",),
            groups=(Group("gmm", ("Growth", "Capital"), (2, 4)), Group("iv", ("Labor",))),
            system=True,
            orthogonal=True,
        ),
        (("Growth", (1, 2)), ("Capital", (0, 1))),
    ),
    # system, one-step robust small (Hansen of Roodman's trick, t p-values), panel with a gap
    SelCase(
        "sel_gap_s1rs",
        Case(
            tag="",
            data="panel_gap",
            y="Growth",
            x=("Labor", "Ide"),
            groups=(
                Group("gmm", ("Growth",), (2, 3), collapse=True),
                Group("gmm", ("Capital",), (1, 3), collapse=True),
                Group("iv", ("Labor", "Ide")),
            ),
            system=True,
            robust=True,
            small=True,
        ),
        (("Growth", (1, 2, 3)), ("Capital", (0, 1))),
    ),
    # difference GMM, forward orthogonal deviations, two-step robust, abdata
    SelCase(
        "sel_ab_dfod2r",
        Case(
            tag="",
            data="abdata",
            y="n",
            x=("w", "yr1980", "yr1981", "yr1982", "yr1983", "yr1984"),
            groups=(Group("gmm", ("n",), (2, 4)), Group("iv", _AB_IV)),
            twostep=True,
            robust=True,
            orthogonal=True,
        ),
        (("n", (1, 2)), ("k", (0, 1, 2))),
    ),
    # instrument lags selected too (D1, option b): difference GMM, two-step robust, abdata
    SelCase(
        "sel_ab_dil2r",
        Case(
            tag="",
            data="abdata",
            y="n",
            x=("yr1980", "yr1981", "yr1982", "yr1983", "yr1984"),
            groups=(
                Group("gmm", ("n", "w"), (2, None)),
                Group("iv", ("yr1980", "yr1981", "yr1982", "yr1983", "yr1984")),
            ),
            twostep=True,
            robust=True,
        ),
        (("n", (1, 2)), ("w", (0, 1))),
        instrument_lags=(1, 2, None),
    ),
    # instrument lags with system GMM, collapsed, one-step robust, predetermined x (lag 1)
    SelCase(
        "sel_sim_sil1rc",
        Case(
            tag="",
            data="bench_200_10",
            y="y",
            x=("w",),
            groups=(
                Group("gmm", ("y",), (2, None), collapse=True),
                Group("gmm", ("x",), (1, None), collapse=True),
                Group("iv", ("w",)),
            ),
            system=True,
            robust=True,
        ),
        (("y", (1, 2)), ("x", (0, 1))),
        instrument_lags=(1, 3, None),
    ),
)
BY_TAG = {sc.tag: sc for sc in SEL_CASES}


# --------------------------------------------------------------------- Stata
_SAVE = """\
mata:
real colvector pyx_sel_scal(real scalar sargan)
{
    real scalar J, Jp, j, k, n
    J = sargan ? pyx_get("e(sargan)") : pyx_get("e(hansen)")
    Jp = sargan ? pyx_get("e(sarganp)") : pyx_get("e(hansenp)")
    j = pyx_get("e(j)")
    k = cols(st_matrix("e(b)"))
    n = pyx_get("e(N_g)")
    return(pyx_get("e(N)") \\ n \\ j \\ k \\ J \\ Jp \\
        J - (j - k) * ln(n) \\ J - 2.1 * (j - k) * ln(ln(n)) \\ J - 2 * (j - k))
}
end

program define pyx_save_sel
    args tag sargan
    mata: pyx_export("../out/`tag'_b.csv", st_matrix("e(b)")')
    mata: pyx_export("../out/`tag'_se.csv", sqrt(diagonal(st_matrix("e(V)"))))
    mata: pyx_export("../out/`tag'_scal.csv", pyx_sel_scal(`sargan'))
    mata: pyx_export("../out/`tag'_ar.csv", pyx_ar()[|1, 1 \\ 2, 2|])
end
"""


def _common_lines(sc: SelCase) -> list[str]:
    """Stata lines that build ``pyx_common`` (see ``pyxtabond2.selection.candidates``)."""
    grid = _grid(sc)
    unit, time = data.PANELS[sc.case.data]
    names = _names([sc.case.y, *grid.regressors(grid.largest()), *sc.case.x])
    lines = [
        "capture drop pyx_*",
        f"gen byte pyx_obs = !missing({', '.join(dict.fromkeys(names))})",
    ]
    if sc.case.orthogonal:
        lines += [
            f"bysort {unit} ({time}): gen long pyx_cum = sum(pyx_obs)",
            f"by {unit}: gen long pyx_tot = pyx_cum[_N]",
            "gen byte pyx_common = pyx_obs & pyx_tot > pyx_cum",
            f"xtset {unit} {time}",
        ]
    else:
        lines.append("gen byte pyx_common = pyx_obs & L.pyx_obs == 1")
    return lines


def candidate_command(sc: SelCase, orders: dict[str, int], case: Case | None = None) -> str:
    """``xtabond2 ... if pyx_common, ...`` of one candidate (``case``: its instruments)."""
    grid = _grid(sc)
    x = tuple(_names([*grid.regressors(orders), *sc.case.x]))
    command = replace(case or sc.case, x=x).stata_command()
    head, options = command.split(", ", 1)
    return f"{head} if pyx_common, {options}"


def render_do() -> str:
    lines = [
        "version 17",
        "set more off",
        "clear all",
        "capture log close",
        "mata: mata set matafavor speed",
        "",
        _MATA,
        _SAVE,
        "which xtabond2",
    ]
    for sc in SEL_CASES:
        unit, time = data.PANELS[sc.case.data]
        lines += ["", f'use "../data/{sc.case.data}.dta", clear', f"xtset {unit} {time}"]
        lines += _common_lines(sc)
        sargan = int(not (sc.case.twostep or sc.case.robust))
        for i, (case, orders) in enumerate(sc.models()):
            tag = f"{sc.tag}_c{i}"
            lines += [
                f'di as txt _n "=== {tag} ==="',
                f"capture noisily {candidate_command(sc, orders, case)}",
                f'if _rc di as err "case {tag} failed: " _rc',
                f"else pyx_save_sel {tag} {sargan}",
            ]
    lines.append("exit, clear")
    return "\n".join(lines) + "\n"


# -------------------------------------------------------------------- Python
def python_outputs(sc: SelCase) -> dict[str, dict[str, np.ndarray]]:
    """Each candidate's results, under the names of the Stata exports."""
    sel = sc.selection()
    out = {}
    for i, c in enumerate(sel.fit.candidates):
        scal = [c.n_obs, c.n_groups, c.n_instruments, c.k, c.j_stat, c.j_p]
        scal += [c.criteria[name] for name in ("bic", "hqic", "aic")]
        out[f"{sc.tag}_c{i}"] = {
            "b": c.beta.reshape(-1, 1),
            "se": c.se.reshape(-1, 1),
            "scal": np.array(scal, dtype=float).reshape(-1, 1),
            "ar": np.array([c.ar[1], c.ar[2]], dtype=float),
        }
    return out


def stata_outputs(sc: SelCase, golden: bool = False) -> dict[str, dict[str, np.ndarray]]:
    n = len(sc.models())
    tags = [f"{sc.tag}_c{i}" for i in range(n)]
    if golden:
        master = json.loads(GOLDEN.read_text(encoding="utf-8"))["cases"]
        return {t: {k: np.array(v, dtype=float) for k, v in master[t].items()} for t in tags}
    return {t: load_stata(OUT_DIR, t) for t in tags}


def main(argv: list[str]) -> int:
    cmd = argv[0] if argv else "report"
    if cmd == "do":
        path = STATA_DIR / "selection.do"
        path.write_text(render_do(), encoding="ascii", newline="\n")
        print("wrote", path.relative_to(ROOT))
        return 0
    if cmd == "freeze":
        from validation.freeze import xtabond2_version

        cases = {}
        for sc in SEL_CASES:
            for tag, objs in stata_outputs(sc).items():
                cases[tag] = {k: v.tolist() for k, v in objs.items()}
        master = {
            "meta": {
                "xtabond2": xtabond2_version(STATA_DIR / "_run_selection.log"),
                "objects": "b, se, scal (validation.selection_cases.SCALARS), ar (AR1, AR2: z, p)",
            },
            "cases": cases,
        }
        GOLDEN.write_text(json.dumps(master, indent=1), encoding="utf-8", newline="\n")
        print(f"Frozen {len(cases)} candidate(s) -> {GOLDEN}")
        return 0
    golden = "--golden" in argv
    n_fail = n_all = 0
    for sc in SEL_CASES:
        py, st = python_outputs(sc), stata_outputs(sc, golden)
        for tag in st:
            diffs = compare_case(py[tag], st[tag])
            n_all += 1
            if all(d.ok for d in diffs):
                print(f"[PASS] case {tag}")
            else:
                n_fail += 1
                print(report(tag, diffs))
    print(f"\n{n_all - n_fail} pass, {n_fail} fail, out of {n_all} candidates.")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

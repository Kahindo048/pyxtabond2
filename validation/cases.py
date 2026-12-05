"""Validation cases and the Stata do-files that run them (plan points D.2.1 and D.2.2).

Each case is described once. The same description gives the ``PyXtabond2`` arguments and the
``xtabond2`` command line, so both sides always use the same data, sample and options.

Usage::

    python -m validation.cases     # writes validation/stata/cases.do
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from validation.data import PANELS

ROOT = Path(__file__).resolve().parent
STATA_DIR = ROOT / "stata"
OUT_DIR = ROOT / "out"

Lag = tuple[int, int | None]


@dataclass(frozen=True)
class Group:
    """One ``gmm()`` group (``style="gmm"``) or ``iv()`` group (``style="iv"``)."""

    style: str
    variables: tuple[str, ...]
    lag: Lag = (2, None)
    collapse: bool = False
    equation: str = "both"


@dataclass(frozen=True)
class Case:
    """One ``xtabond2`` specification on one dataset."""

    tag: str
    data: str
    y: str
    x: tuple[str, ...]
    gmm_vars: tuple[str, ...] = ()
    iv_vars: tuple[str, ...] = ()
    groups: tuple[Group, ...] = ()
    system: bool = False
    twostep: bool = False
    robust: bool = False
    small: bool = False
    collapse: bool = False
    lag: Lag = (2, None)
    orthogonal: bool = False
    h: int = 3
    artests: int = 2
    arlevels: bool = False
    cluster: str | None = None
    note: str = field(default="", compare=False)

    # ------------------------------------------------------------------ Python
    def python_kwargs(self) -> dict[str, Any]:
        """Arguments of ``PyXtabond2(df, **kwargs)``."""
        from pyxtabond2 import GMMStyle, IVStyle

        unit, time = PANELS[self.data]
        kw: dict[str, Any] = {
            "id_col": unit,
            "time_col": time,
            "dep_var": self.y,
            "x_vars": list(self.x),
            "model_type": "system" if self.system else "difference",
            "twostep": self.twostep,
            "robust": self.robust,
            "small": self.small,
            "orthogonal": self.orthogonal,
            "h": self.h,
            "artests": self.artests,
            "arlevels": self.arlevels,
            "cluster": self.cluster,
        }
        if self.groups:
            kw["gmm"] = [
                GMMStyle(list(g.variables), lag=g.lag, collapse=g.collapse, equation=g.equation)
                for g in self.groups
                if g.style == "gmm"
            ]
            kw["iv"] = [
                IVStyle(list(g.variables), equation=g.equation)
                for g in self.groups
                if g.style == "iv"
            ]
        else:
            kw.update(
                gmm_vars=list(self.gmm_vars),
                iv_vars=list(self.iv_vars),
                collapse=self.collapse,
                lag_limits_diff=self.lag,
            )
        return kw

    # ------------------------------------------------------------------- Stata
    def stata_command(self) -> str:
        """The ``xtabond2`` command line, as typed in Stata."""
        parts = ["xtabond2", self.y, *(_stata_var(v) for v in self.x)]
        groups = self.groups or (
            Group("gmm", self.gmm_vars, self.lag, self.collapse),
            *((Group("iv", self.iv_vars),) if self.iv_vars else ()),
        )
        opts = [_stata_group(g) for g in groups]
        if not self.system:
            opts.append("noleveleq")
        flags = ("twostep", "robust", "small", "orthogonal", "arlevels")
        opts += [flag for flag in flags if getattr(self, flag)]
        if self.h != 3:
            opts.append(f"h({self.h})")
        if self.artests != 2:
            opts.append(f"artests({self.artests})")
        if self.cluster:
            opts.append(f"cluster({self.cluster})")
        return " ".join(parts) + ", " + " ".join(opts)


def _stata_var(name: str) -> str:
    """``L2_n`` -> ``L2.n`` (the lag operator); other names unchanged."""
    m = re.fullmatch(r"L(\d+)_(\w+)", name)
    return f"L{m.group(1)}.{m.group(2)}" if m else name


def _stata_group(g: Group) -> str:
    sub = []
    if g.style == "gmm":
        hi = "." if g.lag[1] is None else str(g.lag[1])
        sub.append(f"lag({g.lag[0]} {hi})")
        if g.collapse:
            sub.append("collapse")
    if g.equation != "both":
        sub.append(f"eq({g.equation})")
    body = " ".join(_stata_var(v) for v in g.variables)
    return f"{g.style}({body}{', ' + ' '.join(sub) if sub else ''})"


# --------------------------------------------------------------------- cases
_PANEL = {
    "y": "Growth",
    "x": ("L1_Growth", "Capital", "Labor", "Wage", "Investment", "Ide"),
    "gmm_vars": ("Growth", "Capital"),
    "iv_vars": ("Ide",),
}

#: Options shared by the balanced and the unbalanced panel: ``suffix -> options``.
_PANEL_SPECS: dict[str, dict[str, Any]] = {
    "d1": {},
    "d1r": {"robust": True},
    "d1s": {"small": True},
    "d2": {"twostep": True},
    "d2r": {"twostep": True, "robust": True},
    "d2rs": {"twostep": True, "robust": True, "small": True},
    "d2s": {"twostep": True, "small": True},  # E.3.5
    "dcol24": {"collapse": True, "lag": (2, 4)},
    "dfod2r": {"orthogonal": True, "twostep": True, "robust": True},
    "dh1": {"h": 1},
    "dh2r": {"h": 2, "robust": True},
    "s1": {"system": True},
    "s1rs": {"system": True, "robust": True, "small": True},
    "s2": {"system": True, "twostep": True},
    "s2r": {"system": True, "twostep": True, "robust": True},
    "s2s": {"system": True, "twostep": True, "small": True},  # E.3.5
    "s2rsc": {"system": True, "twostep": True, "robust": True, "small": True, "collapse": True},
    "sfod1": {"system": True, "orthogonal": True},
    "sfod2rs": {"system": True, "orthogonal": True, "twostep": True, "robust": True, "small": True},
    "sh1": {"system": True, "h": 1},
    "sh2r": {"system": True, "h": 2, "robust": True},
    "sar4": {"system": True, "twostep": True, "robust": True, "artests": 4},
    "sarlev": {"system": True, "twostep": True, "robust": True, "arlevels": True},
    "sclid": {
        "system": True,
        "twostep": True,
        "robust": True,
        "small": True,
        "cluster": "country_id",
    },  # fmt: skip
    "sclreg1": {"system": True, "robust": True, "small": True, "cluster": "region_id"},
    "sclreg2": {
        "system": True,
        "twostep": True,
        "robust": True,
        "collapse": True,
        "cluster": "region_id",
    },  # fmt: skip
}

_PANEL_GROUPS = (
    Group("gmm", ("Growth",), (2, 3), collapse=True),
    Group("gmm", ("Capital",), (1, 2), equation="diff"),
    Group("iv", ("Ide",), equation="level"),
    Group("iv", ("Labor",)),
)

_AB = {
    "y": "n",
    "x": (
        "L1_n",
        "L2_n",
        "w",
        "L1_w",
        "k",
        "L1_k",
        "L2_k",
        "ys",
        "L1_ys",
        "L2_ys",
        "yr1980",
        "yr1981",
        "yr1982",
        "yr1983",
        "yr1984",
    ),  # fmt: skip
    "gmm_vars": ("n",),
    "iv_vars": (
        "w",
        "L1_w",
        "k",
        "L1_k",
        "L2_k",
        "ys",
        "L1_ys",
        "L2_ys",
        "yr1980",
        "yr1981",
        "yr1982",
        "yr1983",
        "yr1984",
    ),  # fmt: skip
}

_SIM = {"y": "y", "x": ("L1_y", "x", "w"), "gmm_vars": ("y", "x"), "iv_vars": ("w",)}


def _build() -> tuple[Case, ...]:
    cases = []
    for data, prefix in (("panel", "p"), ("panel_unb", "u")):
        for suffix, opts in _PANEL_SPECS.items():
            cases.append(Case(tag=f"{prefix}_{suffix}", data=data, **_PANEL, **opts))
        cases.append(
            Case(
                tag=f"{prefix}_sgroups",
                data=data,
                y=_PANEL["y"],
                x=_PANEL["x"],
                groups=_PANEL_GROUPS,
                system=True,
                twostep=True,
                robust=True,
            )
        )
    ab = {
        "ab_d1r": {"robust": True},
        "ab_d2r": {"twostep": True, "robust": True},
        "ab_s1": {"system": True},
        "ab_s2rs": {"system": True, "twostep": True, "robust": True, "small": True},
        "ab_s2rcfod": {
            "system": True,
            "twostep": True,
            "robust": True,
            "collapse": True,
            "orthogonal": True,
        },  # fmt: skip
        "ab_dl3": {"twostep": True, "robust": True, "lag": (2, 3)},
    }
    cases += [Case(tag=t, data="abdata", **_AB, **o) for t, o in ab.items()]
    # Cases of the former stata_validation/validate_new_features.do (D.2.5), same numbering.
    old = {
        "v1a_h1": ("panel", {"system": True, "h": 1}),
        "v1b_h2": ("panel", {"system": True, "h": 2}),
        "v1c_h3": ("panel", {"system": True}),
        "v2_ar4": ("panel", {"system": True, "artests": 4}),
        "v3_arlev": ("panel", {"system": True, "arlevels": True}),
        "v5_clreg": (
            "panel",
            {
                "system": True,
                "twostep": True,
                "robust": True,
                "small": True,
                "cluster": "region_id",
            },  # fmt: skip
        ),
        "v6_s1rs": ("panel", {"system": True, "robust": True, "small": True}),
        "v7_gap": ("panel_gap", {"system": True}),
        "v8_late": ("panel_late", {"system": True}),
        "v9a_s2rs": ("panel", {"system": True, "twostep": True, "robust": True, "small": True}),
    }
    cases += [Case(tag=t, data=d, **_PANEL, **o) for t, (d, o) in old.items()]
    cases.append(
        Case(
            tag="v4_groups",
            data="panel",
            y=_PANEL["y"],
            x=_PANEL["x"],
            groups=(
                Group("gmm", ("Growth",), (2, 4), collapse=True),
                Group("gmm", ("Capital",), (2, None)),
                Group("iv", ("Ide",)),
            ),
            system=True,
        )
    )
    sim = {
        "sim_d2r": {"twostep": True, "robust": True},
        "sim_s2rc": {"system": True, "twostep": True, "robust": True, "collapse": True},
    }
    cases += [Case(tag=t, data="sim2000", **_SIM, **o) for t, o in sim.items()]
    # Stata's time-series operators in the names (E.1.2), on panels with gaps.
    cases += [
        Case(
            tag="ops_ab",
            data="abdata",
            y="n",
            x=("L.n", "L(0/1).w", "D.k", "LD.k"),
            groups=(
                Group("gmm", ("L.n",), (1, 3)),
                Group("iv", ("L(0/1).w", "D.k", "LD.k")),
            ),
            twostep=True,
            robust=True,
        ),
        Case(
            tag="ops_gap",
            data="panel_gap",
            y="Growth",
            x=("L(1/2).Growth", "Capital", "D.Labor"),
            groups=(
                Group("gmm", ("L.Growth",), (1, 3), collapse=True),
                Group("gmm", ("Capital",), (2, None)),
                Group("iv", ("D.Labor",)),
            ),
            system=True,
            twostep=True,
            robust=True,
        ),
    ]
    return tuple(cases) + _edge_cases()


def _edge_cases() -> tuple[Case, ...]:
    """Limit cases of plan point H.1.2 (the unbalanced panels are the ``u_*`` and ``ab_*``)."""
    one_period = {
        "y": "Growth",
        "x": ("L1_Growth", "Capital", "Labor"),
        "groups": (
            Group("gmm", ("Growth",), (2, None)),
            Group("gmm", ("Capital",), (1, None)),
            Group("iv", ("Labor",)),
        ),
    }
    under = {
        "y": "Growth",
        "x": ("L1_Growth", "Capital", "Labor", "Wage"),
        "gmm_vars": ("Growth",),
        "iv_vars": ("Labor",),
        "collapse": True,
        "lag": (2, 2),
    }
    t3, ui, cl = "panel_t3", "under-identified: Stata stops with r(481)", "two clusters"
    return (
        # a single usable period in the differenced equation: no AR test can be computed
        Case(tag="t3_d1", data=t3, **one_period),
        Case(tag="t3_d2r", data=t3, twostep=True, robust=True, **one_period),
        Case(tag="t3_s2r", data=t3, system=True, twostep=True, robust=True, **one_period),
        # fewer instruments than regressors
        Case(tag="ui_d1", data="panel", note=ui, **under),
        Case(tag="ui_d2r", data="panel", twostep=True, robust=True, note=ui, **under),
        # two clusters: S has rank 2, far below the number of instruments
        Case(
            tag="cl2_s1r",
            data="panel",
            system=True,
            robust=True,
            cluster="bloc_id",
            note=cl,
            **_PANEL,
        ),
        Case(
            tag="cl2_s2rs",
            data="panel",
            system=True,
            twostep=True,
            robust=True,
            small=True,
            cluster="bloc_id",
            note=cl,
            **_PANEL,
        ),
        Case(
            tag="cl2_d2rc",
            data="panel",
            twostep=True,
            robust=True,
            collapse=True,
            cluster="bloc_id",
            note=cl,
            **_PANEL,
        ),
    )


CASES: tuple[Case, ...] = _build()
BY_TAG = {c.tag: c for c in CASES}

# ------------------------------------------------------------------ do-files
_MATA = """\
mata:
void pyx_export(string scalar fname, real matrix M)
{
    real scalar fh, i, j
    string scalar line
    if (fileexists(fname)) unlink(fname)
    fh = fopen(fname, "w")
    for (i = 1; i <= rows(M); i++) {
        line = strofreal(M[i,1], "%21.15g")
        for (j = 2; j <= cols(M); j++) line = line + "," + strofreal(M[i,j], "%21.15g")
        fput(fh, line)
    }
    fclose(fh)
}
real scalar pyx_get(string scalar name)
{
    real matrix v
    v = st_numscalar(name)
    return(rows(v) ? v : .)
}
real colvector pyx_scal()
{
    real scalar F
    F = pyx_get("e(F)") < .
    return(pyx_get("e(N)") \\ pyx_get("e(N_g)") \\ pyx_get("e(j)") \\
        pyx_get("e(sargan)") \\ pyx_get("e(sar_df)") \\ pyx_get("e(sarganp)") \\
        pyx_get("e(hansen)") \\ pyx_get("e(hansenp)") \\
        (F ? pyx_get("e(F)") : pyx_get("e(chi2)")) \\ pyx_get("e(df_m)") \\
        (F ? pyx_get("e(F_p)") : pyx_get("e(chi2p)")))
}
real matrix pyx_ar()
{
    real scalar i, K
    real matrix A
    K = pyx_get("e(artests)")
    A = J(K, 2, .)
    for (i = 1; i <= K; i++) {
        A[i, 1] = pyx_get("e(ar" + strofreal(i) + ")")
        A[i, 2] = pyx_get("e(ar" + strofreal(i) + "p)")
    }
    return(A)
}
end

program define pyx_fail
    args tag rc
    mata: pyx_export("../out/`tag'_rc.csv", `rc')
end

program define pyx_save
    args tag
    mata: pyx_export("../out/`tag'_b.csv", st_matrix("e(b)")')
    mata: pyx_export("../out/`tag'_V.csv", st_matrix("e(V)"))
    mata: pyx_export("../out/`tag'_scal.csv", pyx_scal())
    mata: pyx_export("../out/`tag'_ar.csv", pyx_ar())
    tempname d
    capture matrix `d' = e(diffsargan)
    if !_rc mata: pyx_export("../out/`tag'_diffsargan.csv", st_matrix("e(diffsargan)"))
end
"""

#: Rows of ``<tag>_scal.csv``.
SCALARS = (
    "N", "N_g", "j", "sargan", "sar_df", "sarganp", "hansen", "hansenp", "wald", "wald_df",
    "wald_p",
)  # fmt: skip


def render_do(cases: tuple[Case, ...] = CASES) -> str:
    """Do-file that runs ``cases`` in Stata and exports their results to ``validation/out``."""
    lines = [
        "version 17",
        "set more off",
        "clear all",
        "capture log close",
        "* cluster() needs Mata's speed-favoring mode (session only)",
        "mata: mata set matafavor speed",
        "",
        _MATA,
        "which xtabond2",
    ]
    current = None
    for c in cases:
        if c.data != current:
            unit, time = PANELS[c.data]
            lines += ["", f'use "../data/{c.data}.dta", clear', f"xtset {unit} {time}"]
            current = c.data
        lines += [
            f'di as txt _n "=== {c.tag} ==="',
            f"capture noisily {c.stata_command()}",
            "local rc = _rc",
            f"if `rc' di as err \"case {c.tag} failed: \" `rc'",
            f"if `rc' pyx_fail {c.tag} `rc'",
            f"else pyx_save {c.tag}",
        ]
    lines.append("exit, clear")
    return "\n".join(lines) + "\n"


PREPARE_DO = """\
version 17
set more off
clear all
* Version of xtabond2 used for the golden masters (plan point D.1.2)
which xtabond2
webuse abdata, clear
save "../data/abdata.dta", replace
exit, clear
"""


def write_do_files() -> list[Path]:
    """Write ``validation/stata/prepare.do`` and ``validation/stata/cases.do``."""
    STATA_DIR.mkdir(exist_ok=True)
    paths = []
    for name, text in (("prepare.do", PREPARE_DO), ("cases.do", render_do())):
        path = STATA_DIR / name
        path.write_text(text, encoding="ascii", newline="\n")
        paths.append(path)
    return paths


if __name__ == "__main__":
    for p in write_do_files():
        print("wrote", p.relative_to(ROOT.parent))
    print(f"{len(CASES)} cases")

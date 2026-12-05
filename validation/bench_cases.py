"""Reference timings of ``xtabond2`` in Stata and of the package (plan points D.3.1 to D.3.3).

The grid crosses N in {200, 1 000, 5 000, 10 000} units, T in {10, 20} years, ``collapse`` or
not, one-step or two-step robust: 32 configurations of the same system GMM model on the
simulated panels ``bench_{N}_{T}`` (:data:`validation.data.BENCH`)::

    xtabond2 y L.y x w, gmm(y x, lag(2 .)) iv(w) [collapse] [twostep robust]

Both sides time the estimation alone, data already in memory: Stata's ``timer`` around
``xtabond2`` (after ``xtset``), Python's ``perf_counter`` around ``PyXtabond2(df, ...).fit()``
(after a warm-up fit, so Numba's compilation is not counted). Stata repeats each configuration
5 times up to N = 1 000 and 3 times above; Python does the same but stops after a repetition
longer than :data:`LONG`. Each Python configuration runs in its own process, which bounds its
time and memory; a configuration whose projected peak memory or time (from the same
configuration at the previous N: memory linear and time quadratic in N, as measured on the 0.0.4
code) exceeds :data:`MEMORY_LIMIT` or :data:`TIME_LIMIT` is not run and its projection is kept.

Usage::

    python -m validation.bench_cases do        # .dta files and stata/bench*.do
    # PowerShell only, from validation/: ./run_stata.ps1 -Do stata/bench_cases.do -TimeoutSec 14400
    python -m validation.bench_cases python    # package timings -> out/bench_python.json
    python -m validation.bench_cases report    # docs/performance/point_de_depart.{json,md}
    # PowerShell only, D.3.3: powershell -File tools/paired_bench.ps1
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from validation import data
from validation.cases import _SIM, OUT_DIR, ROOT, STATA_DIR, Case

DOCS = ROOT.parent / "docs" / "performance"
STATA_CSV = OUT_DIR / "bench_stata.csv"
PYTHON_JSON = OUT_DIR / "bench_python.json"
PAIRED_CSV = OUT_DIR / "bench_paired.csv"

LONG = 60.0  # seconds: no further repetition after a longer one
TIME_LIMIT = 900.0  # seconds: projected single-fit time above which Python is not run
MEMORY_LIMIT = 12e9  # bytes: projected peak memory above which Python is not run (16 GB machine)
PAIRED = ("N1000_T10_nc_2r", "N5000_T10_c_2r", "N10000_T10_c_2r")  # D.3.3 subset
# F.5.2: the D.3.3 subset, the smallest N and the slowest Stata configurations.
PAIRED_F = (
    "N200_T10_c_2r",
    *PAIRED,
    "N5000_T20_nc_2r",
    "N10000_T20_nc_2r",
    "N10000_T20_c_2r",
)


def python_json(stage: str | None = None) -> Path:
    """Python timings of the starting point (``stage`` None) or of a later stage (``"F"``)."""
    return PYTHON_JSON if stage is None else OUT_DIR / f"bench_python_{stage}.json"


def paired_csv(stage: str | None = None) -> Path:
    """Paired timings of the starting point or of a later stage."""
    return PAIRED_CSV if stage is None else OUT_DIR / f"bench_paired_{stage}.csv"


def pair_do_name(key: str, stage: str | None = None) -> str:
    """Do-file of one paired Stata fit."""
    return f"bench_pair_{key}.do" if stage is None else f"bench_pair_{stage}_{key}.do"


@dataclass(frozen=True)
class BenchCase:
    """One timed configuration of the grid."""

    n: int
    t: int
    collapse: bool
    twostep: bool

    @property
    def key(self) -> str:
        col, step = "c" if self.collapse else "nc", "2r" if self.twostep else "1"
        return f"N{self.n}_T{self.t}_{col}_{step}"

    @property
    def data(self) -> str:
        return f"bench_{self.n}_{self.t}"

    @property
    def reps(self) -> int:
        return 5 if self.n <= 1000 else 3

    def case(self) -> Case:
        return Case(
            tag=self.key,
            data=self.data,
            system=True,
            collapse=self.collapse,
            twostep=self.twostep,
            robust=self.twostep,
            **_SIM,  # type: ignore[arg-type]
        )

    @property
    def family(self) -> tuple[int, bool, bool]:
        """Configurations that differ only by N."""
        return (self.t, self.collapse, self.twostep)


GRID: tuple[BenchCase, ...] = tuple(
    BenchCase(n, t, c, s)
    for n in (200, 1000, 5000, 10000)
    for t in (10, 20)
    for c in (False, True)
    for s in (False, True)
)
BY_KEY = {b.key: b for b in GRID}


# --------------------------------------------------------------------------- Stata
def _timed(b: BenchCase, fh: str, rep: str) -> list[str]:
    """Do-file lines that time one fit of ``b`` and append ``key,rep,seconds`` to ``fh``."""
    return [
        "timer clear 1",
        "timer on 1",
        f"capture quietly {b.case().stata_command()}",
        "timer off 1",
        f'if _rc file write {fh} "{b.key},{rep},." _n',
        "else {",
        "    quietly timer list 1",
        f'    file write {fh} "{b.key},{rep}," %12.6f (r(t1)) _n',
        "}",
    ]


def _header() -> list[str]:
    warm = BenchCase(200, 10, True, True)
    return [
        "version 17",
        "set more off",
        "clear all",
        "mata: mata set matafavor speed",
        "which xtabond2",
        'di "processors: " c(processors) " / machine: " c(processors_mach)',
        "* warm-up (loads the Mata library)",
        f'use "../data/{warm.data}.dta", clear',
        "xtset id t",
        f"quietly {warm.case().stata_command()}",
    ]


def render_do() -> str:
    """Do-file that times the whole grid and writes ``out/bench_stata.csv``."""
    out = _header()
    out += [
        'file open pyxfh using "../out/bench_stata.csv", write replace text',
        'file write pyxfh "key,rep,seconds" _n',
    ]
    current = None
    for b in GRID:
        if b.data != current:
            out += ["", f'use "../data/{b.data}.dta", clear', "xtset id t"]
            current = b.data
        out += [f'di as txt "{b.key}"', f"forvalues r = 1/{b.reps} {{"]
        out += ["    " + line for line in _timed(b, "pyxfh", "`r'")]
        out.append("}")
    out += ["file close pyxfh", "exit, clear"]
    return "\n".join(out) + "\n"


def render_pair_do(key: str, stage: str | None = None) -> str:
    """Do-file that times one fit of ``key`` and appends it to :func:`paired_csv`."""
    b = BY_KEY[key]
    out = _header()
    out += [
        f'use "../data/{b.data}.dta", clear',
        "xtset id t",
        f'file open pyxfh using "../out/{paired_csv(stage).name}", write append text',
        *_timed(b, "pyxfh", "stata"),
        "file close pyxfh",
        "exit, clear",
    ]
    return "\n".join(out) + "\n"


def write_do() -> list[Path]:
    """Write the timing datasets and ``stata/bench_cases.do`` plus the paired do-files."""
    data.write_all(tuple(sorted({b.data for b in GRID})))
    files = {"bench_cases.do": render_do()}
    files.update({pair_do_name(k): render_pair_do(k) for k in PAIRED})
    files.update({pair_do_name(k, "F"): render_pair_do(k, "F") for k in PAIRED_F})
    paths = []
    for name, text in files.items():
        path = STATA_DIR / name
        path.write_text(text, encoding="ascii", newline="\n")
        paths.append(path)
    return paths


def stata_times(path: Path = STATA_CSV) -> dict[str, list[float]]:
    """Seconds of each Stata repetition, by configuration (failed fits are left out)."""
    times: dict[str, list[float]] = {}
    with path.open(encoding="ascii") as fh:
        for row in csv.DictReader(fh):
            if row["seconds"].strip() not in ("", "."):
                times.setdefault(row["key"], []).append(float(row["seconds"]))
    return times


# -------------------------------------------------------------------------- Python
def _peak_memory() -> float:
    """Peak resident memory of this process, in bytes."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL("kernel32")  # type: ignore[attr-defined]
        psapi = ctypes.WinDLL("psapi")  # type: ignore[attr-defined]
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(Counters),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        c = Counters()
        c.cb = ctypes.sizeof(c)
        if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(c), c.cb):
            raise OSError(ctypes.get_last_error(), "GetProcessMemoryInfo failed")
        return float(c.PeakWorkingSetSize)
    import resource

    scale = 1 if sys.platform == "darwin" else 1024
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale)


def time_one(key: str) -> dict[str, Any]:
    """Time ``key`` in this process: seconds of each repetition and peak memory."""
    from pyxtabond2 import PyXtabond2

    warnings.simplefilter("ignore")
    for collapse in (True, False):  # Numba, caches; dense and sparse instruments (F.2.6)
        warm = BenchCase(200, 10, collapse, True).case()
        PyXtabond2(data.load(warm.data), **warm.python_kwargs()).fit()
    b = BY_KEY[key]
    df, kwargs = data.load(b.data), b.case().python_kwargs()
    runs = []
    for _ in range(b.reps):
        frame = df.copy()
        start = time.perf_counter()
        PyXtabond2(frame, **kwargs).fit()
        runs.append(time.perf_counter() - start)
        if runs[-1] > LONG:
            break
    return {"seconds": runs, "peak_memory": _peak_memory()}


def _subprocess(key: str, timeout: float) -> dict[str, Any]:
    cmd = [sys.executable, "-m", "validation.bench_cases", "one", key]
    env = {**os.environ, "PYTHONPATH": str(ROOT.parent), "PYTHONWARNINGS": "ignore"}
    try:
        out = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, env=env, cwd=ROOT.parent
        )
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "limit": timeout}
    if out.returncode != 0:
        return {"status": "error", "stderr": out.stderr.strip().splitlines()[-1:]}
    return {"status": "ok", **json.loads(out.stdout.strip().splitlines()[-1])}


def python_times(
    keys: tuple[str, ...] | None = None, stage: str | None = None
) -> dict[str, dict[str, Any]]:
    """Time the grid configuration by configuration, projecting what would not fit."""
    out_json = python_json(stage)
    results: dict[str, dict[str, Any]] = (
        json.loads(out_json.read_text(encoding="utf-8")) if out_json.exists() else {}
    )
    last: dict[tuple[int, bool, bool], BenchCase] = {}
    for b in GRID:  # N grows along the grid, so the previous N of a family is known
        prev = last.get(b.family)
        prev_status = results.get(prev.key, {}).get("status") if prev is not None else None
        if prev is not None and prev_status in ("timeout", "error", "skipped"):
            results[b.key] = {"status": "skipped", "after": prev.key}
            last[b.family] = b
            print(f"{b.key}: skipped ({prev.key} {prev_status})")
            continue
        if prev is not None and prev_status in ("ok", "projected"):
            r = results[prev.key]
            ratio = b.n / prev.n
            t_prev = min(r["seconds"]) if r["status"] == "ok" else r["projected_seconds"]
            m_prev = r["peak_memory"] if r["status"] == "ok" else r["projected_memory"]
            proj_t, proj_m = t_prev * ratio**2, m_prev * ratio
            if proj_t > TIME_LIMIT or proj_m > MEMORY_LIMIT:
                results[b.key] = {
                    "status": "projected",
                    "projected_seconds": proj_t,
                    "projected_memory": proj_m,
                    "from": prev.key,
                }
                last[b.family] = b
                print(f"{b.key}: not run (projected {proj_t:.0f} s, {proj_m / 1e9:.1f} GB)")
                continue
        if keys is None or b.key in keys:
            if results.get(b.key, {}).get("status") != "ok":
                results[b.key] = _subprocess(b.key, timeout=3 * TIME_LIMIT)
                out_json.parent.mkdir(exist_ok=True)
                out_json.write_text(json.dumps(results, indent=1), encoding="utf-8")
            r = results[b.key]
            if r["status"] == "ok":
                print(f"{b.key}: {min(r['seconds']):.3f} s, {r['peak_memory'] / 1e9:.2f} GB")
            else:
                print(f"{b.key}: {r['status']}")
        last[b.family] = b
    out_json.write_text(json.dumps(results, indent=1), encoding="utf-8")
    return results


# -------------------------------------------------------------------------- report
def _spread(values: list[float]) -> dict[str, Any]:
    return {"median": statistics.median(values), "min": min(values), "max": max(values)}


def summarise(stata: dict[str, list[float]], python: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Per configuration: Stata and Python medians and ranges, and the speed-up (Stata / Python).

    The speed-up range pairs the extremes (slowest Stata over fastest Python and the reverse).
    """
    rows: dict[str, Any] = {}
    for b in GRID:
        row: dict[str, Any] = {"n": b.n, "t": b.t, "collapse": b.collapse, "twostep": b.twostep}
        s, p = stata.get(b.key), python.get(b.key, {"status": "missing"})
        if s:
            row["stata"] = _spread(s)
        row["python_status"] = p["status"]
        if p["status"] == "ok":
            row["python"] = _spread(p["seconds"])
            row["python_passes"] = p.get("passes", 1)
            row["python_peak_memory"] = p["peak_memory"]
            if s:
                row["speedup"] = statistics.median(s) / statistics.median(p["seconds"])
                row["speedup_range"] = [min(s) / max(p["seconds"]), max(s) / min(p["seconds"])]
        elif p["status"] == "projected":
            row["python_projected"] = {
                "seconds": p["projected_seconds"],
                "memory": p["projected_memory"],
                "from": p["from"],
            }
            if s:
                row["speedup_projected"] = statistics.median(s) / p["projected_seconds"]
        rows[b.key] = row
    return rows


def _fmt(sec: float) -> str:
    return f"{sec:.3f}" if sec < 10 else f"{sec:.1f}"


def _findings(rows: dict[str, Any]) -> list[str]:
    """Summary of the grid, computed from the rows (starting point of block F)."""
    timed = {k: r for k, r in rows.items() if "speedup" in r}
    if not timed:
        return []
    slower = sum(r["speedup"] < 1 for r in timed.values())
    worst = min(timed, key=lambda k: timed[k]["speedup"])
    best = max(timed, key=lambda k: timed[k]["speedup"])
    big = {k: r for k, r in timed.items() if r["n"] >= 2000}
    need_big = max(5 / r["speedup"] for r in big.values()) if big else float("nan")
    need_all = max(1 / r["speedup"] for r in timed.values())
    mem = max(rows.values(), key=lambda r: r.get("python_peak_memory", 0.0))
    out = [
        "## Constats",
        "",
        f"- Python est plus lent que Stata dans {slower} configurations sur {len(timed)} ; "
        f"gain le plus faible {timed[worst]['speedup']:.3f} (`{worst}`), le plus élevé "
        f"{timed[best]['speedup']:.2f} (`{best}`).",
    ]
    a, b = rows.get("N1000_T10_c_2r"), rows.get("N10000_T10_c_2r")
    if a and b and "python" in a and "python" in b and "stata" in a and "stata" in b:
        out.append(
            "- De N = 1 000 à N = 10 000 (T = 10, collapse, deux pas robuste), Python est "
            f"multiplié par {b['python']['median'] / a['python']['median']:.0f} et Stata par "
            f"{b['stata']['median'] / a['stata']['median']:.0f} : le coût de 0.0.4 croît plus "
            "vite que N (masques booléens par unité, plan F.2.1)."
        )
    out += [
        f"- Pic mémoire Python : {mem['python_peak_memory'] / 1e9:.1f} Go (N = {mem['n']}, "
        f"T = {mem['t']}, {'collapse' if mem['collapse'] else 'sans collapse'}) ; la matrice "
        "des instruments est empilée en entier, en dense.",
        f"- Cibles du plan (F.5.2) : ≥ 1× partout demande de gagner jusqu'à un facteur "
        f"{need_all:.0f} ; ≥ 5× dès N ≥ 2 000 demande jusqu'à un facteur {need_big:.0f}.",
        "",
    ]
    return out


def _findings_stage(rows: dict[str, Any], paired: dict[str, Any] | None) -> list[str]:
    """Targets of F.5.2 on the grid: at least 1x everywhere, 5x from N = 2 000."""
    timed = {k: r for k, r in rows.items() if "speedup" in r}
    if not timed:
        return []
    worst = min(timed, key=lambda k: timed[k]["speedup"])
    best = max(timed, key=lambda k: timed[k]["speedup"])
    big = {k: r for k, r in timed.items() if r["n"] >= 2000}
    below_1 = sorted(k for k, r in timed.items() if r["speedup"] < 1)
    below_5 = sorted(k for k, r in big.items() if r["speedup"] < 5)
    mem = max(rows.values(), key=lambda r: r.get("python_peak_memory", 0.0))
    out = [
        "## Constats",
        "",
        f"- Gain le plus faible {timed[worst]['speedup']:.2f} (`{worst}`), le plus élevé "
        f"{timed[best]['speedup']:.1f} (`{best}`), sur {len(timed)} configurations.",
        "- Cible ≥ 1× partout : "
        + ("atteinte." if not below_1 else "manquée pour " + ", ".join(f"`{k}`" for k in below_1))
        + (" (grille, passes à des charges différentes)" if below_1 else ""),
        "- Cible ≥ 5× dès N ≥ 2 000 : "
        + ("atteinte." if not below_5 else "manquée pour " + ", ".join(f"`{k}`" for k in below_5)),
        f"- Pic mémoire Python : {mem['python_peak_memory'] / 1e9:.1f} Go (N = {mem['n']}, "
        f"T = {mem['t']}, {'collapse' if mem['collapse'] else 'sans collapse'}).",
    ]
    if paired:
        gains = [r["speedup"] for r in paired.values() if "speedup" in r]
        if gains:
            out.append(
                f"- Mesure appariée (même charge) : gain de {min(gains):.2f} à {max(gains):.1f}."
            )
    return [*out, ""]


def render_markdown(result: dict[str, Any]) -> str:
    meta, rows, stage = result["meta"], result["rows"], result.get("stage")
    if stage is None:
        title = "# Point de départ : `xtabond2` contre pyxtabond2 0.0.4 (plan D.3.2)"
        code = "code de la branche `refonte` identique à 0.0.4 pour les nombres."
    else:
        title = f"# Après le bloc {stage} : `xtabond2` contre pyxtabond2 (plan {stage}.5.2)"
        code = (
            f"code de la branche `refonte` à la fin du bloc {stage}. Temps Stata de la grille : "
            "ceux du point de départ (même poste, même Stata)."
        )
    lines = [
        title,
        "",
        f"Mesuré le {meta['date']} sur {meta['machine']}. Stata : {meta['stata']}, "
        f"`{meta['xtabond2']}`. Python {meta['python']}, NumPy {meta['numpy']}, {code}",
        "",
        "Modèle (GMM système, panel simulé `validation/data.py`) : "
        "`xtabond2 y L.y x w, gmm(y x, lag(2 .)) iv(w) [collapse] [twostep robust]`. "
        "Temps de l'estimation seule, données en mémoire ; médiane de 5 répétitions "
        "(3 au-delà de N = 1 000), entre crochets le plus court et le plus long. "
        "Gain = Stata / Python (> 1 : Python plus rapide). Reproduire : "
        "`validation/bench_cases.py`.",
        "",
        "| N | T | collapse | estimation | Stata (s) | Python (s) | gain | mémoire Python |",
        "|---:|---:|:---:|---|---:|---:|---:|---:|",
    ]
    for row in rows.values():
        st = row.get("stata")
        st_txt = f"{_fmt(st['median'])} [{_fmt(st['min'])}-{_fmt(st['max'])}]" if st else "échec"
        if row["python_status"] == "ok":
            p = row["python"]
            py_txt = f"{_fmt(p['median'])} [{_fmt(p['min'])}-{_fmt(p['max'])}]"
            gain = f"{row['speedup']:.2f}" if "speedup" in row else "—"
            peak = row["python_peak_memory"]
            mem = f"{peak / 1e9:.2f} Go" if peak > 0 else "—"
        elif row["python_status"] == "projected":
            pr = row["python_projected"]
            py_txt = f"≈ {_fmt(pr['seconds'])} (projeté)"
            gain = f"≈ {row['speedup_projected']:.3f}" if "speedup_projected" in row else "—"
            mem = f"≈ {pr['memory'] / 1e9:.1f} Go (projeté)"
        else:
            py_txt, gain, mem = row["python_status"], "—", "—"
        lines.append(
            f"| {row['n']} | {row['t']} | {'oui' if row['collapse'] else 'non'} | "
            f"{'deux pas robuste' if row['twostep'] else 'un pas'} | {st_txt} | {py_txt} | "
            f"{gain} | {mem} |"
        )
    lines.append("")
    passes = max((r.get("python_passes", 1) for r in rows.values()), default=1)
    if passes > 1:
        lines += [
            f"Les répétitions Python regroupent {passes} passes de la grille faites à des moments "
            "où la charge de la machine différait (jusqu'à un facteur 2 sur les petits N) : "
            "d'où des écarts larges entre crochets. Le rapport Stata / Python sous une même "
            "charge est celui de la mesure appariée ci-dessous.",
            "",
        ]
    if any(r["python_status"] == "projected" for r in rows.values()):
        lines += [
            "« Projeté » : configuration non lancée parce que sa mémoire ou sa durée projetée "
            f"dépasse {MEMORY_LIMIT / 1e9:.1f} Go ou {TIME_LIMIT:.0f} s sur ce poste ; la "
            "projection part de la même configuration au N précédent (mémoire proportionnelle "
            "à N, temps à N²).",
            "",
        ]
    lines += _findings(rows) if stage is None else _findings_stage(rows, result.get("paired"))
    if result.get("paired"):
        lines += [
            "## Mesure appariée (plan D.3.3)" if stage is None else "## Mesure appariée",
            "",
            "Un ajustement Stata puis un ajustement Python, en alternance, pour que les deux "
            "voient la même charge de la machine (`tools/paired_bench.ps1`). Médianes.",
            "",
            "| configuration | répétitions | Stata (s) | Python (s) | gain |",
            "|---|---:|---:|---:|---:|",
        ]
        for key, r in result["paired"].items():
            if r["stata"] and r["python"]:
                lines.append(
                    f"| `{key}` | {min(len(r['stata']), len(r['python']))} | "
                    f"{_fmt(statistics.median(r['stata']))} | "
                    f"{_fmt(statistics.median(r['python']))} | {r['speedup']:.3f} |"
                )
        lines.append("")
    return "\n".join(lines)


def _meta() -> dict[str, str]:
    import numpy as np

    log = STATA_DIR / "_run_bench_cases.log"
    text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
    xt = next((ln[3:].strip() for ln in text.splitlines() if ln.startswith("*! xtabond2")), "?")
    procs = next((ln.strip() for ln in text.splitlines() if ln.startswith("processors:")), "")
    return {
        "date": dt.date.today().isoformat(),
        "machine": f"{platform.processor() or platform.machine()}, {os.cpu_count()} fils",
        "stata": f"Stata 17 MP ({procs})" if procs else "Stata 17 MP",
        "xtabond2": xt,
        "python": platform.python_version(),
        "numpy": np.__version__,
    }


def report(stage: str | None = None) -> dict[str, Any]:
    """Write ``docs/performance/point_de_depart.{json,md}``, or ``apres_{stage}`` for a stage.

    Stata's grid times are those of D.3.1 in both; the paired runs are the stage's own.
    """
    result: dict[str, Any] = {
        "meta": _meta(),
        "stage": stage,
        "rows": summarise(stata_times(), python_times_saved(stage)),
    }
    if paired_csv(stage).exists():
        result["paired"] = paired_summary(stage)
    name = "point_de_depart" if stage is None else f"apres_{stage}"
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / f"{name}.json").write_text(json.dumps(result, indent=1), encoding="utf-8", newline="\n")
    (DOCS / f"{name}.md").write_text(render_markdown(result), encoding="utf-8", newline="\n")
    return result


def python_times_saved(stage: str | None = None) -> dict[str, dict[str, Any]]:
    """Python results of every saved pass, repetitions pooled.

    The starting point pools ``out/bench_python.json`` and ``out/bench_python_pass*.json``
    (the grid was timed again, the machine load differs from one pass to the next); a stage
    has its own file only. The peak memory kept is the largest measured.
    """
    if stage is None:
        paths = [PYTHON_JSON, *sorted(OUT_DIR.glob("bench_python_pass*.json"))]
    else:
        paths = [python_json(stage)]
    pooled: dict[str, dict[str, Any]] = {}
    for path in paths:
        if not path.exists():
            continue
        for key, r in json.loads(path.read_text(encoding="utf-8")).items():
            if r["status"] != "ok":
                pooled.setdefault(key, r)
                continue
            p = pooled.get(key)
            if p is None or p["status"] != "ok":
                pooled[key] = {"status": "ok", "seconds": [], "peak_memory": 0.0, "passes": 0}
            q = pooled[key]
            q["seconds"] = q["seconds"] + list(r["seconds"])
            q["peak_memory"] = max(q["peak_memory"], r.get("peak_memory", 0.0))
            q["passes"] += 1
    return pooled


# -------------------------------------------------------------------------- paired
def pair_python(key: str, stage: str | None = None) -> None:
    """Append one Python fit of ``key`` to :func:`paired_csv` (D.3.3, F.5.2)."""
    r = _subprocess(key, timeout=3 * TIME_LIMIT)
    sec = f"{r['seconds'][0]:.6f}" if r["status"] == "ok" else "."
    with paired_csv(stage).open("a", encoding="ascii") as fh:
        fh.write(f"{key},python,{sec}\n")


def paired_summary(stage: str | None = None) -> dict[str, Any]:
    """Median Stata and Python seconds of the paired runs, and their ratio."""
    times: dict[str, dict[str, list[float]]] = {}
    with paired_csv(stage).open(encoding="ascii") as fh:
        for row in csv.DictReader(fh):
            if row["seconds"].strip() not in ("", "."):
                times.setdefault(row["key"], {}).setdefault(row["rep"].strip(), []).append(
                    float(row["seconds"])
                )
    out = {}
    for key, t in times.items():
        s, p = t.get("stata", []), t.get("python", [])
        out[key] = {"stata": s, "python": p}
        if s and p:
            out[key]["speedup"] = statistics.median(s) / statistics.median(p)
    return out


def _stage(args: list[str]) -> tuple[list[str], str | None]:
    """``args`` without ``--stage NAME``, and NAME (None when absent)."""
    if "--stage" not in args:
        return args, None
    i = args.index("--stage")
    return args[:i] + args[i + 2 :], args[i + 1]


if __name__ == "__main__":
    cmd, *args = sys.argv[1:] or ["do"]
    args, stage = _stage(args)
    if cmd == "do":
        for path in write_do():
            print("wrote", path.relative_to(ROOT.parent))
    elif cmd == "one":
        print(json.dumps(time_one(args[0])))
    elif cmd == "python":
        python_times(tuple(args) or None, stage)
    elif cmd == "report":
        print(render_markdown(report(stage)))
    elif cmd == "pair-python":
        pair_python(args[0], stage)
    elif cmd == "paired":
        print(json.dumps(paired_summary(stage), indent=1))
    else:
        raise SystemExit(__doc__)

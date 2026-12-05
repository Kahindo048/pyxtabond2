"""
Public-API and numerical baseline of pyxtabond2 (plan points A.5.6 and B.1.6).

``collect_api()`` describes everything a user can touch: exported names,
importable modules, signatures and defaults, public methods, result and
engine attributes. ``collect_outputs()`` runs a fixed grid of specifications
and records coefficients, standard errors, diagnostics (as exact float hex)
and the printed/exported text of ``summary()`` and ``to_latex()``.

Both were captured on version 0.0.4, *minus* the IFE-GMM options, whose
removal is the only approved API change. Run this file as a script to
(re)write the fixtures -- only ever on purpose:

    python tests/api/api_baseline.py capture
    python tests/api/api_baseline.py compare     # report: bit-identical count, 1e-10 gate
    python tests/api/api_baseline.py recapture SPEC...   # E.3.4: rewrite these specs only

``recapture`` rewrites the outputs of the named specifications (every dataset) and refuses to
write anything if another specification changed: the corrections of the known deviations
from Stata (E.3.4, approved on 4 December 2026) must move only the cases they concern.
"""

from __future__ import annotations

import contextlib
import importlib
import inspect
import io
import json
import re
import sys
from pathlib import Path

import numpy as np

FIXTURES = Path(__file__).resolve().parent / "fixtures"
API_PATH = FIXTURES / "public_api.json"
OUT_PATH = FIXTURES / "baseline_outputs.json"

# Modules a user can import today (ife / numfac excluded: IFE-GMM, removed).
PUBLIC_MODULES = [
    "pyxtabond2",
    "pyxtabond2.estimator",
    "pyxtabond2.results",
    "pyxtabond2.engine",
    "pyxtabond2.data_utils",
    "pyxtabond2.gmm_builder",
    "pyxtabond2.diagnostics",
    "pyxtabond2.specs",
    "pyxtabond2.exporter",
    "pyxtabond2.load_data",
]

# The only approved removals (IFE-GMM).
IFE_PARAMS = {"r", "r_max", "ife_max_iter", "ife_tol", "bias_correction", "time_dummy_vars"}
IFE_NAMES = {
    "IFEMixin",
    "plot_factor_selection",
    "estimate_num_factors",
    "show_factor_selection",
    "em_pca_imputation",
}
IFE_ATTRS = {
    "r",
    "r_max",
    "ife_max_iter",
    "ife_tol",
    "bias_correction",
    "time_dummy_vars",
    "iteration",
    "df_pca",
    "fac_results",
}
IFE_SUMMARY_LINE = re.compile(r"^IFE factors \(r\).*$\n?", re.M)

_MASK_DATE = re.compile(r"(Date:\s+)\S.*?(\s{2,}|$)", re.M)
_MASK_TIME = re.compile(r"(Time:\s+)\d\d:\d\d:\d\d")


# ---------------------------------------------------------------------------
# API description
# ---------------------------------------------------------------------------


def _sig(obj) -> list:
    try:
        sig = inspect.signature(obj)
    except (TypeError, ValueError):
        return []
    out = []
    for p in sig.parameters.values():
        if p.name in IFE_PARAMS:
            continue
        default = None if p.default is inspect.Parameter.empty else repr(p.default)
        out.append([p.name, str(p.kind), default])
    return out


def _own(module, name, obj) -> bool:
    return getattr(obj, "__module__", "").startswith("pyxtabond2")


def collect_api() -> dict:
    api = {}
    for modname in PUBLIC_MODULES:
        mod = importlib.import_module(modname)
        entry = {}
        names = getattr(mod, "__all__", None) or [n for n in dir(mod) if not n.startswith("_")]
        for name in sorted(names):
            if name in IFE_NAMES:
                continue
            obj = getattr(mod, name)
            if inspect.isclass(obj) and _own(mod, name, obj):
                methods = {}
                for mname, member in inspect.getmembers(obj):
                    if mname.startswith("_") and mname not in ("__init__", "__repr__", "__str__"):
                        continue
                    if mname in IFE_NAMES:
                        continue
                    if inspect.isfunction(member) or inspect.ismethod(member):
                        methods[mname] = _sig(member)
                    elif isinstance(member, property):
                        methods[mname] = "property"
                entry[name] = {"kind": "class", "methods": methods}
            elif inspect.isfunction(obj) and _own(mod, name, obj):
                entry[name] = {"kind": "function", "signature": _sig(obj)}
            elif name == "__version__":
                entry[name] = {"kind": "value"}
        api[modname] = entry
    return api


def api_breaks(reference: dict, current: dict) -> list[str]:
    """Removals and changes of ``reference`` in ``current``; additions are allowed.

    A class may gain methods (``PyXtabond2.select_lags``, plan decision D5); every method it
    had keeps its signature.
    """
    breaks = []
    for module, names in reference.items():
        if module not in current:
            breaks.append(f"module {module} no longer importable")
            continue
        for name, desc in names.items():
            now = current[module].get(name)
            if now is None:
                breaks.append(f"{module}.{name} removed")
            elif desc.get("kind") == "class" and now.get("kind") == "class":
                for mname, sig in desc["methods"].items():
                    if now["methods"].get(mname) != sig:
                        breaks.append(f"{module}.{name}.{mname} removed or changed")
            elif now != desc:
                breaks.append(f"{module}.{name} changed")
    return breaks


# ---------------------------------------------------------------------------
# Numerical and text outputs
# ---------------------------------------------------------------------------


def _data():
    from pyxtabond2 import PanelData, load_dataset

    df = load_dataset("df_panel.csv")
    panel = PanelData(df, id_col="Country", time_col="Year")
    panel.data["L1_Growth"] = panel.get_lag("Growth", 1)
    balanced = panel.data.reset_index()
    # Deterministic unbalanced variant: drop interior and edge rows.
    unbalanced = balanced.drop(
        index=balanced.index[(np.arange(len(balanced)) % 7) == 3]
    ).reset_index(drop=True)
    balanced["region"] = balanced["Country"].astype("category").cat.codes % 12
    unbalanced["region"] = unbalanced["Country"].astype("category").cat.codes % 12
    return {"balanced": balanced, "unbalanced": unbalanced}


def _specs():
    from pyxtabond2 import GMMStyle, IVStyle

    base = dict(
        id_col="Country",
        time_col="Year",
        dep_var="Growth",
        x_vars=["L1_Growth", "Capital", "Labor", "Wage", "Investment", "Ide"],
        gmm_vars=["Growth", "Capital"],
        iv_vars=["Ide"],
    )
    S = {
        "diff_1step": dict(model_type="difference"),
        "diff_1step_robust": dict(model_type="difference", robust=True),
        "diff_2step": dict(model_type="difference", twostep=True),
        "diff_2step_robust_small": dict(
            model_type="difference", twostep=True, robust=True, small=True
        ),
        "diff_collapse_lag24": dict(model_type="difference", collapse=True, lag_limits_diff=(2, 4)),
        "diff_fod_2step_robust": dict(
            model_type="difference", orthogonal=True, twostep=True, robust=True
        ),
        "diff_h1": dict(model_type="difference", h=1),
        "sys_1step": dict(model_type="system"),
        "sys_1step_robust_small": dict(model_type="system", robust=True, small=True),
        "sys_2step": dict(model_type="system", twostep=True),
        "sys_2step_robust": dict(model_type="system", twostep=True, robust=True),
        "sys_2step_robust_small_collapse": dict(
            model_type="system", twostep=True, robust=True, small=True, collapse=True
        ),
        "sys_fod_1step": dict(model_type="system", orthogonal=True),
        "sys_fod_2step_robust_small": dict(
            model_type="system", orthogonal=True, twostep=True, robust=True, small=True
        ),
        "sys_h1": dict(model_type="system", h=1),
        "sys_h2_robust": dict(model_type="system", h=2, robust=True),
        "sys_artests4": dict(model_type="system", twostep=True, robust=True, artests=4),
        "sys_arlevels": dict(model_type="system", twostep=True, robust=True, arlevels=True),
        "sys_cluster_region": dict(
            model_type="system", twostep=True, robust=True, collapse=True, cluster="region"
        ),
        "sys_groups": dict(
            model_type="system",
            twostep=True,
            robust=True,
            gmm=[
                GMMStyle("Growth", lag=(2, 3), collapse=True),
                GMMStyle(["Capital"], lag=(1, 2), equation="diff"),
            ],
            iv=[IVStyle("Ide", equation="level"), IVStyle(["Labor"], equation="both")],
        ),
    }
    return base, S


def _hex(x) -> list:
    return [float(v).hex() for v in np.asarray(x, dtype=np.float64).ravel()]


def _diag_to_jsonable(d):
    if isinstance(d, dict):
        return {str(k): _diag_to_jsonable(v) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [_diag_to_jsonable(v) for v in d]
    if isinstance(d, (float, np.floating)):
        return float(d).hex()
    if isinstance(d, (int, np.integer)):
        return int(d)
    return d


def _mask(text: str) -> str:
    text = _MASK_DATE.sub(lambda m: m.group(1) + "<DATE>" + m.group(2), text)
    return _MASK_TIME.sub(lambda m: m.group(1) + "<TIME>", text)


def _public_attrs(obj) -> list:
    return sorted(k for k in vars(obj) if not k.startswith("_") and k not in IFE_ATTRS)


def collect_outputs() -> dict:
    from pyxtabond2 import PyXtabond2

    data = _data()
    base, specs = _specs()
    out = {}
    for dname, df in data.items():
        for sname, kw in specs.items():
            model = PyXtabond2(df, **base, **kw)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                model.summary()
            spec_text = IFE_SUMMARY_LINE.sub("", buf.getvalue())
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                res = model.fit()
                res.summary()
            summary_text = buf.getvalue()
            latex = res.to_latex()
            latex_full = res.to_latex(full_output=True)
            out[f"{dname}/{sname}"] = {
                "beta": _hex(res.beta),
                "se": _hex(res.se),
                "t_stats": _hex(res.t_stats),
                "p_values": _hex(res.p_values),
                "ci_lower": _hex(res.ci_lower),
                "ci_upper": _hex(res.ci_upper),
                "x_names": list(res.x_names),
                "diag": _diag_to_jsonable(res.diag),
                "model_repr": repr(model),
                "result_repr": repr(res),
                "spec_summary": spec_text,
                "fit_and_summary_text": _mask(summary_text),
                "to_latex": latex,
                "to_latex_full": _mask(latex_full),
                "result_attrs": _public_attrs(res),
                "engine_attrs": _public_attrs(res.engine),
            }
    return out


# ---------------------------------------------------------------------------
# Comparison helpers (used by tests/api/test_public_api.py and by the gate)
# ---------------------------------------------------------------------------


def _is_number(a) -> bool:
    return isinstance(a, str) and a.startswith(("0x", "-0x", "nan", "inf", "-inf"))


def _full_statistic(d: dict) -> float:
    """|stat_rest| + |diff_stat| of a difference-in-Hansen entry, 0 for any other dict."""
    if not {"diff_stat", "stat_rest"} <= set(d):
        return 0.0
    return abs(float.fromhex(d["stat_rest"])) + abs(float.fromhex(d["diff_stat"]))


def compare_numbers(ref, new, rel=0.0, abs_=0.0):
    """Return (n_values, n_bit_identical, list of mismatches beyond ``rel`` and ``abs_``).

    A difference-in-Hansen statistic is the full statistic minus the restricted one: ``rel``
    applies to the full one (``stat_rest + diff_stat``), as the subtraction can cancel most
    digits (113.91 - 113.89).
    """
    total = same = 0
    bad = []

    def walk(a, b, path, scale=0.0):
        nonlocal total, same
        if isinstance(a, dict):
            if set(a) != set(b):
                bad.append((path, "keys", sorted(set(a) ^ set(b))))
                return
            full = _full_statistic(a)
            for k in a:
                walk(a[k], b[k], f"{path}/{k}", full if k == "diff_stat" else 0.0)
        elif isinstance(a, list):
            if len(a) != len(b):
                bad.append((path, "length", (len(a), len(b))))
                return
            for i, (x, y) in enumerate(zip(a, b, strict=True)):
                walk(x, y, f"{path}[{i}]")
        elif _is_number(a) and isinstance(b, str):
            total += 1
            fa, fb = float.fromhex(a), float.fromhex(b)
            if a == b or (np.isnan(fa) and np.isnan(fb)):
                same += 1
            elif not (abs(fa - fb) <= max(rel * max(abs(fa), abs(fb), scale), abs_)):
                bad.append((path, a, b))
        elif a != b:
            bad.append((path, "value", (a, b)))

    walk(ref, new, "")
    return total, same, bad


def _changed(ref: dict, new: dict) -> bool:
    """Tell whether one specification moved beyond the gate of ``compare``.

    Numbers beyond 1e-10 relative, or any text: block F changed last bits everywhere.
    """
    _, _, bad = compare_numbers(ref, new, rel=1e-10, abs_=1e-20)
    return bool(bad)


def _recapture(ref_out: dict, specs: set) -> int:
    """Rewrite the outputs of ``specs`` only; refuse if any other specification changed."""
    new_out = collect_outputs()
    changed = sorted(k for k in ref_out if _changed(ref_out[k], new_out[k]))
    unexpected = [k for k in changed if k.split("/", 1)[1] not in specs]
    if unexpected:
        print("refused, outside the named specifications:", *unexpected, sep="\n  ")
        return 1
    for k in changed:
        ref_out[k] = new_out[k]
    OUT_PATH.write_text(json.dumps(ref_out, indent=1, sort_keys=True), encoding="utf-8")
    print(f"rewritten {len(changed)} entries:", *changed, sep="\n  ")
    return 0


def main(argv):
    mode = argv[1] if len(argv) > 1 else "compare"
    if mode == "capture":
        FIXTURES.mkdir(exist_ok=True)
        API_PATH.write_text(json.dumps(collect_api(), indent=1, sort_keys=True), encoding="utf-8")
        OUT_PATH.write_text(
            json.dumps(collect_outputs(), indent=1, sort_keys=True), encoding="utf-8"
        )
        print(f"written {API_PATH.name}, {OUT_PATH.name}")
        return 0
    ref_api = json.loads(API_PATH.read_text(encoding="utf-8"))
    ref_out = json.loads(OUT_PATH.read_text(encoding="utf-8"))
    if mode == "recapture":
        return _recapture(ref_out, set(argv[2:]))
    api_ok = not api_breaks(ref_api, collect_api())
    numeric_keys = ("beta", "se", "t_stats", "p_values", "ci_lower", "ci_upper", "diag")
    new_out = collect_outputs()
    ref_num = {k: {f: v[f] for f in numeric_keys} for k, v in ref_out.items()}
    new_num = {k: {f: v[f] for f in numeric_keys} for k, v in new_out.items()}
    total, same, _ = compare_numbers(ref_num, new_num)
    # Block F changes the order of the sums over units: last bits only (see test_public_api).
    _, _, bad = compare_numbers(ref_num, new_num, rel=1e-10, abs_=1e-20)
    text_bad = [
        (k, f)
        for k in ref_out
        for f in ref_out[k]
        if f not in numeric_keys and ref_out[k][f] != new_out.get(k, {}).get(f)
    ]
    print(f"API unchanged (additions allowed): {api_ok}")
    print(f"numbers: {same}/{total} bit-identical; {len(bad)} differ beyond 1e-10 relative")
    print(f"texts/attributes differing: {len(text_bad)}")
    for item in (bad + text_bad)[:20]:
        print("  ", item)
    return 0 if (api_ok and not bad and not text_bad) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))

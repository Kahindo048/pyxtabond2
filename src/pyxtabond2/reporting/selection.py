"""Table, summary text, LaTeX and plot of a lag selection (plan point G.2.3).

Reads :class:`~pyxtabond2._containers.LagSelectionFit` only; matplotlib is loaded by
:func:`plot_criteria` alone, on demand (extra ``plot``).
"""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

from .._containers import CandidateFit, LagSelectionFit

__all__ = ["plot_criteria", "selection_frame", "selection_latex", "selection_text"]

_CRITERION_LABEL = {
    "bic": "MMSC-BIC",
    "hqic": "MMSC-HQIC",
    "aic": "MMSC-AIC",
    "sequential": "sequential",
}
_SHORT_LABEL = {"bic": "BIC", "hqic": "HQIC", "aic": "AIC", "sequential": "seq."}
_FILTER_LABEL = {"ar2": "AR(2)", "hansen": "J", "instruments": "instr>groups"}


def depth_text(depth: int | None) -> str:
    """Write a number of lags of the GMM-style instruments (``all``: every available lag)."""
    return "all" if depth is None else str(depth)


def orders_text(fit: LagSelectionFit, index: int | None) -> str:
    """``y=2, x=1`` for a candidate (``none`` when there is no choice)."""
    if index is None:
        return "none"
    cand = fit.candidates[index]
    text = ", ".join(f"{v}={cand.orders[v]}" for v in fit.variables)
    if fit.instrument_lags:
        text += f"; instrument lags {depth_text(cand.instrument_lags)}"
    return text


def selection_frame(fit: LagSelectionFit) -> pd.DataFrame:
    """One row per candidate: its orders, sample, J, AR tests, criteria, flags and choices."""
    chosen: dict[int, list[str]] = {}
    for name, index in fit.choices.items():
        if index is not None:
            chosen.setdefault(index, []).append(_SHORT_LABEL[name])
    rows = []
    for i, c in enumerate(fit.candidates):
        row: dict[str, Any] = {v: c.orders[v] for v in fit.variables}
        if fit.instrument_lags:
            row["instr. lags"] = depth_text(c.instrument_lags)
        row.update(
            {
                "N": c.n_obs,
                "groups": c.n_groups,
                "instruments": c.n_instruments,
                "parameters": c.k,
                fit.j_name: c.j_stat,
                f"{fit.j_name} p": c.j_p,
                "AR(1) p": c.ar.get(1, (math.nan, math.nan))[1],
                "AR(2) p": c.ar.get(2, (math.nan, math.nan))[1],
                "MMSC-BIC": c.criteria["bic"],
                "MMSC-HQIC": c.criteria["hqic"],
                "MMSC-AIC": c.criteria["aic"],
                "flags": _flags(c),
                "chosen by": ", ".join(chosen.get(i, [])),
            }
        )
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame.index.name = "candidate"
    return frame


def _flags(c: CandidateFit) -> str:
    if c.error is not None:
        return "not estimated"
    return ", ".join(_FILTER_LABEL[f] for f in c.flags)


def _ranges_text(fit: LagSelectionFit) -> str:
    parts = []
    for v in fit.variables:
        orders = fit.ranges[v]
        first = "1" if v == fit.dep_var else "0"
        kept = f"lags {first}..p" if v == fit.dep_var else f"lags {first}..q"
        parts.append(f"{v}: {', '.join(str(o) for o in orders)} ({kept})")
    return "; ".join(parts)


def selection_text(fit: LagSelectionFit) -> str:
    """Return the text of ``LagSelectionResult.summary()``."""
    frame = selection_frame(fit)
    done = [c for c in fit.candidates if c.error is None]
    if fit.common_sample and done:
        sample = f"common to every candidate (N = {done[0].n_obs}, {done[0].n_groups} groups)"
    else:
        sample = "each candidate on its own sample (criteria not strictly comparable)"
    excluded = ", ".join(_FILTER_LABEL[f] for f in fit.require) or "none"
    width = 78
    lines = [
        "=" * width,
        "Lag selection: moment and model selection criteria (Andrews and Lu, 2001)",
        "=" * width,
        f"Dependent variable : {fit.dep_var}",
        f"Orders tried       : {_ranges_text(fit)}",
        *(
            [
                "Instrument lags    : "
                + ", ".join(depth_text(d) for d in fit.instrument_lags)
                + " (GMM-style groups: lag(a, a+m-1); sequential: the first)"
            ]
            if fit.instrument_lags
            else []
        ),
        f"Candidates         : {len(fit.candidates)}",
        f"Sample             : {sample}",
        f"Statistic J        : {fit.j_name}",
        f"Validity flags     : AR(2) p < {fit.alpha:g}, {fit.j_name} p < {fit.alpha:g}, "
        "instruments > groups",
        f"Excluded if flagged: {excluded}",
        "-" * width,
        frame.to_string(
            float_format=lambda x: f"{x:.3f}", na_rep=".", max_colwidth=24, justify="right"
        ),
        "-" * width,
    ]
    for name in ("bic", "hqic", "aic", "sequential"):
        label = _CRITERION_LABEL[name]
        if name == "sequential":
            label += f" (alpha = {fit.alpha:g})"
        lines.append(f"{label:<28}: {orders_text(fit, fit.choices[name])}")
    lines += [
        "-" * width,
        f"Selected ({_CRITERION_LABEL[fit.criterion]}): {orders_text(fit, fit.selected)}",
        "best_model() re-estimates it on its full sample (not the common one).",
        "=" * width,
    ]
    return "\n".join(lines)


def _escape(text: Any) -> str:
    return str(text).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


def selection_latex(fit: LagSelectionFit) -> str:
    """Return a booktabs table of the candidates (``LagSelectionResult.to_latex()``)."""
    frame = selection_frame(fit).drop(columns=["flags"])
    cols = list(frame.columns)
    header = " & ".join(["\\#", *(_escape(c) for c in cols)]) + r" \\"
    body = []
    for i, row in frame.iterrows():
        cells = [str(i)]
        for c in cols:
            value = row[c]
            if isinstance(value, float):
                cells.append("." if math.isnan(value) else f"{value:.3f}")
            else:
                cells.append(_escape(value))
        body.append(" & ".join(cells) + r" \\")
    spec = "r" * (len(cols)) + "r"
    return "\n".join(
        [
            r"\begin{table}[htbp]",
            r"\centering",
            r"\caption{Lag selection (MMSC, Andrews and Lu 2001)}",
            rf"\begin{{tabular}}{{{spec}}}",
            r"\toprule",
            header,
            r"\midrule",
            *body,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ]
    )


def plot_criteria(fit: LagSelectionFit, ax: Any = None) -> Any:
    """Plot the three MMSC of every candidate, the minimum of each marked; return the axes.

    matplotlib is imported only to create the axes when ``ax`` is not given.
    """
    if ax is None:
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ImportError(
                "plot() needs matplotlib: pip install 'pyxtabond2[plot]' (or matplotlib)."
            ) from exc
        _, ax = plt.subplots(figsize=(max(6.0, 0.6 * len(fit.candidates)), 4.0))
    labels = []
    for c in fit.candidates:
        parts = [str(c.orders[v]) for v in fit.variables]
        if fit.instrument_lags:
            parts.append("m=" + depth_text(c.instrument_lags))
        labels.append("(" + ",".join(parts) + ")")
    positions = range(len(fit.candidates))
    for name in ("bic", "hqic", "aic"):
        values = [c.criteria[name] for c in fit.candidates]
        (line,) = ax.plot(positions, values, marker="o", label=_CRITERION_LABEL[name])
        best = fit.choices[name]
        if best is not None:
            ax.plot([best], [values[best]], marker="*", markersize=14, color=line.get_color())
    ax.set_xticks(list(positions))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    names = [*fit.variables, *(["instrument lags"] if fit.instrument_lags else [])]
    ax.set_xlabel("lag orders (" + ", ".join(names) + ")")
    ax.set_ylabel("criterion (smaller is better)")
    ax.legend()
    return ax

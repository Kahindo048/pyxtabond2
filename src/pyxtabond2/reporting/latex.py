"""LaTeX export of one estimation result (``PyXtabond2Results.to_latex``), as in 0.0.4."""

from __future__ import annotations

import contextlib
import io
import re
from typing import Any

import numpy as np
import pandas as pd

__all__ = ["diagnostics_frame", "results_frame", "results_to_latex", "summary_as_text"]

_LATEX_SPECIAL_CHARS = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}
_LATEX_SPECIAL_RE = re.compile("|".join(re.escape(c) for c in _LATEX_SPECIAL_CHARS))


def _escape_latex(text: Any) -> str:
    """Escape LaTeX special characters in a free-text label before a raw LaTeX table row.

    A variable or test name with one of these characters -- most commonly an underscore, as
    in ``_cons`` or ``L1_Growth`` -- otherwise breaks compilation (a bare ``_`` outside math
    mode). Only the LaTeX exports use it: the Word exports keep the names as they are.
    """
    return _LATEX_SPECIAL_RE.sub(lambda m: _LATEX_SPECIAL_CHARS[m.group()], str(text))


def summary_as_text(res: Any) -> str:
    """Return the text ``res.summary()`` prints."""
    capture = io.StringIO()
    with contextlib.redirect_stdout(capture):
        res.summary()
    return capture.getvalue()


def results_frame(res: Any) -> pd.DataFrame:
    """Coefficients, standard errors, statistics, p-values and confidence bounds."""
    stat_name = "t" if res.small else "z"
    return pd.DataFrame(
        {
            "Coefficient": res.beta.flatten(),
            "Std. Error": res.se.flatten(),
            stat_name: res.t_stats.flatten(),
            f"P>|{stat_name}|": res.p_values.flatten(),
            "CI Lower": res.ci_lower.flatten(),
            "CI Upper": res.ci_upper.flatten(),
        },
        index=res.x_names,
    )


def diagnostics_frame(res: Any) -> pd.DataFrame:
    """AR, Sargan, Hansen and difference-in-Sargan tests, formatted as in 0.0.4."""
    diag = res.diag
    diag_data = [
        [f"Arellano-Bond AR({lag})", f"{ar_stat:.2f}", f"{ar_p:.3f}"]
        for lag, (ar_stat, ar_p) in diag["ar"].items()
    ]
    diag_data.append(["Sargan test", f"{diag['sargan'][0]:.2f}", f"{diag['sargan'][1]:.3f}"])
    if not np.isnan(diag["hansen"][0]):
        diag_data.append(["Hansen test", f"{diag['hansen'][0]:.2f}", f"{diag['hansen'][1]:.3f}"])
    elif hasattr(res.engine, "hansen_1step_robust"):
        h_stat, h_p = res.engine.hansen_1step_robust
        diag_data.append(["Hansen test", f"{h_stat:.2f}", f"{h_p:.3f}"])
    diag_data.extend(
        [f"Diff-in-Sargan: {d['name']}", f"{d['diff_stat']:.2f}", f"{d['diff_p']:.3f}"]
        for d in diag.get("diff_sargan", [])
    )
    return pd.DataFrame(diag_data, columns=["Test", "Statistic", "P-value"])


def results_to_latex(res: Any, filepath: str | None = None, full_output: bool = False) -> str:
    """LaTeX of ``res``: the ``summary()`` text verbatim, or booktabs tables (see ``to_latex``)."""
    if full_output:
        latex_str = "% Exact raw output from PyXtabond2 estimation\n"
        latex_str += "\\begin{verbatim}\n"
        latex_str += summary_as_text(res)
        latex_str += "\\end{verbatim}\n"
    else:
        # The frames are shared with the Word export, where names stay unescaped.
        res_df = results_frame(res).rename(index=_escape_latex)
        diag_df = diagnostics_frame(res)
        diag_df["Test"] = diag_df["Test"].map(_escape_latex)

        latex_str = (
            "\\begin{table}[htbp]\n\\centering\n\\caption{GMM Estimation Results ("
            + res.model_name
            + ")}\n"
        )
        # booktabs (\usepackage{booktabs} in the main document)
        try:
            latex_str += res_df.style.format(precision=4).to_latex(hrules=True)
        except AttributeError:  # pandas < 1.3
            latex_str += res_df.to_latex(float_format="%.4f", escape=False)
        latex_str += "\n\\vspace{0.5cm}\n"
        try:
            latex_str += diag_df.style.hide(axis="index").to_latex(hrules=True)
        except AttributeError:  # pandas < 1.4
            latex_str += diag_df.to_latex(index=False, escape=False)
        latex_str += "\\end{table}"

    if filepath:
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(latex_str)
        mode_str = "raw (verbatim)" if full_output else "academic (booktabs)"
        print(f"LaTeX output {mode_str} successfully saved to: {filepath}")
    return latex_str

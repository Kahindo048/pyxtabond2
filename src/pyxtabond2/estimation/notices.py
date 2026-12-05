"""Stata's estimation warnings, as text: the public layer issues them through ``warnings``.

0.0.4 printed none of them; they are new messages, hence :class:`~pyxtabond2.PyXtabond2Warning`
rather than ``print`` (the messages 0.0.4 printed are kept as they were).
"""

from __future__ import annotations

from .._containers import GMMFit

__all__ = ["fit_notices"]


def fit_notices(fit: GMMFit, *, twostep: bool, robust: bool, diff_tests: bool) -> list[str]:
    """Warnings xtabond2 displays for this fit, in Stata's order and wording."""
    notices = []
    # Stata: xtabond2.mata:420-422 (j0: instruments net of collinear ones, against NGroups)
    if fit.z_rank > fit.N_groups:
        notices.append(
            "Number of instruments may be large relative to number of observations "
            f"({fit.z_rank} instruments, {fit.N_groups} groups)."
        )
    # Stata: xtabond2.mata:466-471
    if fit.S_dropped:
        target = (
            "optimal weighting matrix for two-step estimation"
            if twostep
            else "robust weighting matrix for Hansen test"
        )
        text = (
            "Two-step estimated covariance matrix of moments is singular.\n"
            f"  Using a generalized inverse to calculate {target}."
        )
        if diff_tests:
            text += "\n  Difference-in-Sargan/Hansen statistics may be negative."
        notices.append(text)
    # Stata: xtabond2.mata:476 (invsym); Stata marks these rows "(omitted)" in its table
    if twostep and fit.V2_omitted:
        notices.append(
            f"{fit.V2_omitted} coefficient(s) not identified by the two-step weighting matrix: "
            "reported as 0, as Stata's (omitted)."
        )
    # Stata: xtabond2.ado:94-96
    if twostep and not robust:
        notices.append("Uncorrected two-step standard errors are unreliable.")
    return notices

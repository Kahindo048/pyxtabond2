"""Moment and model selection criteria of Andrews and Lu (2001), MMSC (plan point G.1.2).

For a candidate with J its overidentification statistic (Hansen, or Sargan in the one-step
non-robust model), c instruments, b parameters and n units::

    MMSC-BIC  = J - (c - b) ln n
    MMSC-HQIC = J - Q (c - b) ln ln n,   Q = 2.1
    MMSC-AIC  = J - 2 (c - b)

The candidate with the smallest value is chosen. BIC and HQIC are consistent (they pick the
true model with probability going to one), AIC is not. Andrews, D. W. K. and Lu, B. (2001),
"Consistent model and moment selection procedures for GMM estimation with application to
dynamic panel data models", Journal of Econometrics 101(1), 123-164.
"""

from __future__ import annotations

import math

__all__ = ["CRITERIA", "HQIC_Q", "mmsc"]

#: Names of the criteria, in the order they are reported.
CRITERIA = ("bic", "hqic", "aic")
#: Andrews and Lu's constant of the Hannan-Quinn criterion.
HQIC_Q = 2.1


def mmsc(j_stat: float, n_instruments: int, k: int, n_units: int) -> dict[str, float]:
    """MMSC-BIC, -HQIC and -AIC of one candidate (NaN when J is, or with fewer than 2 units)."""
    if n_units < 2:  # noqa: PLR2004 (ln ln n needs n > 1)
        return dict.fromkeys(CRITERIA, math.nan)
    overid = n_instruments - k
    return {
        "bic": j_stat - overid * math.log(n_units),
        "hqic": j_stat - HQIC_Q * overid * math.log(math.log(n_units)),
        "aic": j_stat - 2.0 * overid,
    }

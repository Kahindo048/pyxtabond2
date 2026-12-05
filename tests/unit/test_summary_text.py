"""``reporting.summary`` against ``statsmodels``' ``Summary``, character for character.

``statsmodels`` laid out 0.0.4's ``summary()``; these random tables check that the replacement
writes the same text (skipped when ``statsmodels`` is not installed).
"""

from __future__ import annotations

import numpy as np
import pytest

from pyxtabond2.reporting.summary import header_table, params_table, summary_text

sm_summary = pytest.importorskip("statsmodels.iolib.summary")

_WORDS = ["Growth", "L1_Growth", "_cons", "x", "a_rather_long_variable_name_here", "Ide", "k"]


def _number(rng: np.random.Generator) -> float:
    kind = rng.integers(6)
    if kind == 0:
        return 0.0
    if kind == 1:
        return float("nan")
    scale = 10.0 ** rng.integers(-7, 8)
    return float(rng.normal() * scale)


def _statsmodels_text(title, left, right, names, cols, use_t):
    params, bse, tv, pv, lo, hi = (np.asarray(c, dtype=float) for c in cols)

    class _Model:
        endog_names = "y"
        exog_names = names

    class _Res:
        model = _Model()

        def __init__(self):
            self.params, self.bse, self.tvalues, self.pvalues = params, bse, tv, pv

        def conf_int(self, alpha=0.05):
            return np.column_stack((lo, hi))

    res = _Res()
    smry = sm_summary.Summary()
    smry.add_table_2cols(
        res, gleft=[(k, [v]) for k, v in left], gright=[(k, [v]) for k, v in right], title=title
    )
    header_only = smry.as_text()
    smry.add_table_params(res, xname=names, yname="y", use_t=use_t)
    return header_only, smry.as_text()


@pytest.mark.parametrize("seed", range(60))
def test_same_text_as_statsmodels(seed):
    rng = np.random.default_rng(seed)
    n_left, n_right = int(rng.integers(1, 12)), int(rng.integers(0, 12))

    def pairs(n):
        return [
            (
                str(rng.choice(_WORDS))[: int(rng.integers(1, 30))] + ":",
                str(rng.choice(_WORDS)) * int(rng.integers(1, 3)),
            )
            for _ in range(n)
        ]

    left, right = pairs(n_left), pairs(n_right)
    k = int(rng.integers(1, 9))
    names = [str(rng.choice(_WORDS)) * int(rng.integers(1, 3)) for _ in range(k)]
    cols = [[_number(rng) for _ in range(k)] for _ in range(6)]
    cols[3] = [float(rng.uniform()) if rng.uniform() > 0.1 else float("nan") for _ in range(k)]
    title = "PyXtabond2 Estimation Results"
    use_t = bool(rng.integers(2))

    header_only, full = _statsmodels_text(title, left, right, names, cols, use_t)
    head = header_table(title, left, right)
    params = params_table(names, *cols, use_t=use_t)
    assert "\n".join([*head, "=" * len(head[-1])]) == header_only
    assert summary_text(head, params) == full

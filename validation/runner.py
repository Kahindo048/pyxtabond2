"""Run a validation case with the Python package, in the shape of the Stata exports.

The objects match the files written by ``pyx_save`` (``validation/cases.py``): ``b``, ``V``,
``scal`` (rows :data:`validation.cases.SCALARS`), ``ar`` (z and p of each AR test) and
``diffsargan`` (Stata's ``e(diffsargan)``: unrestricted statistic, difference, instruments of
the group, unrestricted p, difference p; one column per group).
"""

from __future__ import annotations

import warnings
from functools import cache
from typing import Any

import numpy as np
import pandas as pd

from validation import data
from validation.cases import BY_TAG, Case


@cache
def _dataset(name: str) -> pd.DataFrame:
    return data.load(name)


def fit_case(case: Case) -> Any:
    """``PyXtabond2(...).fit()`` of one case."""
    from pyxtabond2 import PyXtabond2

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PyXtabond2(_dataset(case.data).copy(), **case.python_kwargs()).fit()


def covariance(res: Any, case: Case) -> np.ndarray:
    """The covariance matrix whose diagonal gives the reported standard errors."""
    eng = res.engine
    if case.twostep:
        return np.asarray(eng.V2_robust if case.robust else eng.V2)
    return np.asarray(eng.V2_robust if case.robust else eng.V1)


def python_outputs(case: Case) -> dict[str, np.ndarray]:
    """The Python results of ``case`` under the names of the Stata exports.

    A model Stata refuses gives ``{"rc": [[code]]}``, as ``pyx_fail`` exports it: an
    under-identified model is Stata's ``r(481)``.
    """
    from pyxtabond2._errors import IdentificationError

    try:
        res = fit_case(case)
    except IdentificationError:
        return {"rc": np.array([[481.0]])}
    eng, diag = res.engine, res.diag
    n_obs = int(np.sum(eng.is_level)) if case.system else int(eng.n_obs)
    wald = diag["wald"]
    hansen = diag.get("hansen") or (np.nan, np.nan)
    if np.isnan(hansen[0]) and hasattr(eng, "hansen_1step_robust"):
        hansen = eng.hansen_1step_robust  # what summary() prints in one-step robust
    scal = [
        n_obs,
        eng.N_groups,
        eng.n_instruments,
        diag["sargan"][0],
        diag["df"],
        diag["sargan"][1],
        hansen[0],
        hansen[1],
        wald[0],
        wald[1],
        wald[2],
    ]
    out = {
        "b": np.asarray(res.beta, dtype=float).reshape(-1, 1),
        "V": covariance(res, case),
        "scal": np.array(scal, dtype=float).reshape(-1, 1),
        "ar": np.array([diag["ar"][lag] for lag in sorted(diag["ar"])], dtype=float),
    }
    if diag.get("diff_sargan"):
        out["diffsargan"] = np.array(
            [
                [d["stat_rest"], d["diff_stat"], d["diff_df"], d["p_rest"], d["diff_p"]]
                for d in diag["diff_sargan"]
            ],
            dtype=float,
        ).T
    return out


def run(tag: str) -> dict[str, np.ndarray]:
    """Python outputs of the case ``tag``."""
    return python_outputs(BY_TAG[tag])

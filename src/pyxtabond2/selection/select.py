"""Fit every candidate and choose its lag orders (plan points G.2.1 and G.2.2).

Each candidate is the model of the base specification with its own regressors, estimated with
the common sample as Stata's ``if`` (``candidates.common_sample``): its estimates and tests are
those of ``xtabond2 ... if common``. With first differences and the common sample, the
candidates share everything but their regressors (the transforms do not depend on which rows
are complete, the instruments and the rows are the same): the system is built once, for the
largest candidate, and each candidate takes its columns of X. With forward orthogonal
deviations, a deviation averages the later rows where *that* candidate's regressors are
observed, so each candidate builds its own system. With several instrument depths
(``instrument_lags``), the candidates of each depth share their own system.

**Parallel loop** (plan point G.2.2). The fits are independent and the kernels release the
GIL, so the candidates run in a pool of threads (half the logical cores, at most one per
candidate) once the first one, run alone, has started Numba's threading layer, provided that
layer accepts concurrent calls (``omp``, ``tbb``; otherwise serially). Measured on 4 cores and
8 threads, 9 candidates, system two-step robust: N = 1 000, T = 10, not collapsed, 1.63 s
serially against 0.44 s with 4 threads; N = 5 000, T = 20, collapsed, 3.9-4.3 s against
2.5-2.9 s. Each fit does the same operations in either case: the results are the same bit for bit.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd

from .._containers import CandidateFit, GMMFit, LagSelectionFit
from .._errors import PyXtabond2Error, warn_user
from ..data.operators import expand_names
from ..data.panel import Panel
from ..estimation.distributions import norm_cdf, t_cdf
from ..estimation.fit import fit
from ..estimation.prepare import Prepared, prepare
from ..estimation.spec import Xtabond2Spec
from ..estimation.tests import diagnose
from ..kernels._jit import concurrent_calls_safe
from .candidates import LagGrid, common_sample, with_depth
from .criteria import CRITERIA, mmsc
from .sequential import sequential_choice

__all__ = ["FILTERS", "select"]

#: Validity filters a candidate can fail.
FILTERS = ("ar2", "hansen", "instruments")


def select(  # noqa: PLR0913
    df_clean: pd.DataFrame,
    layout: Panel,
    base: Xtabond2Spec,
    grid: LagGrid,
    *,
    criterion: str = "bic",
    use_common_sample: bool = True,
    alpha: float = 0.05,
    require: Sequence[str] = (),
    instrument_lags: Sequence[int | None] = (),
) -> LagSelectionFit:
    """Fit the candidates of ``grid`` on ``base`` (its ``x_vars``: regressors in every candidate).

    ``instrument_lags``: depths of the GMM-style instruments to try (empty: ``base``'s own).
    ``df_clean`` is left as it is (each preparation works on a copy).
    """
    largest = [*grid.regressors(grid.largest()), *base.x_vars]
    touse = None
    if use_common_sample:
        touse = common_sample(
            df_clean, layout, [base.dep_var, *largest], orthogonal=base.orthogonal
        )
    columns = set(df_clean.columns)
    jobs: list[Callable[[], CandidateFit]] = []
    first_block = len(grid.candidates())
    for depth in instrument_lags or (None,):
        spec_d = replace(base, gmm=with_depth(base.gmm, depth)) if instrument_lags else base
        shared = None
        if touse is not None and not base.orthogonal:
            spec_big = replace(spec_d, x_vars=tuple(largest))
            shared = prepare(df_clean.copy(), layout, spec_big, touse=touse)
        for orders in grid.candidates():

            def job(
                orders: dict[str, int] = orders,
                spec_d: Xtabond2Spec = spec_d,
                shared: Prepared | None = shared,
                depth: int | None = depth,
            ) -> CandidateFit:
                regressors = (*grid.regressors(orders), *base.x_vars)
                try:
                    if shared is not None:
                        prepared = _columns_of(shared, expand_names(regressors, columns)[0])
                    else:
                        spec = replace(spec_d, x_vars=regressors)
                        prepared = prepare(df_clean.copy(), layout, spec, touse=touse)
                    cand = _candidate(prepared, grid, orders, regressors, alpha)
                except (PyXtabond2Error, np.linalg.LinAlgError) as exc:
                    cand = _failed(orders, regressors, str(exc))
                gmm_lags = tuple((g.lag[0], g.lag[1]) for g in spec_d.gmm)
                return replace(cand, gmm_lags=gmm_lags, instrument_lags=depth)

            jobs.append(job)
    fits = _run(jobs)

    done = [c for c in fits if c.error is None]
    if use_common_sample and len({(c.n_obs, c.n_groups) for c in done}) > 1:
        warn_user(
            "The candidates were not all estimated on the same observations (missing "
            "instrument values or empty instrument columns differ between them): their "
            "criteria are not strictly comparable."
        )
    choices: dict[str, int | None] = {name: _argmin(fits, name, require) for name in CRITERIA}
    # the Wald tests of the last lags do not rank instrument sets: first depth only
    seq, path = sequential_choice(grid, fits[:first_block], alpha)
    choices["sequential"] = seq
    return LagSelectionFit(
        dep_var=base.dep_var,
        variables=grid.variables,
        ranges=dict(grid.ranges),
        candidates=tuple(fits),
        criterion=criterion,
        choices=choices,
        sequential_path=path,
        common_sample=use_common_sample,
        j_name=_j_name(base),
        alpha=alpha,
        require=tuple(require),
        instrument_lags=tuple(instrument_lags),
    )


def _run(jobs: Sequence[Callable[[], CandidateFit]]) -> list[CandidateFit]:
    """Run the candidates' fits, in a pool of threads when it is safe and useful."""
    if not jobs:
        return []
    first = jobs[0]()
    workers = min(len(jobs) - 1, (os.cpu_count() or 1) // 2)
    if workers < 2 or not concurrent_calls_safe():
        return [first, *(job() for job in jobs[1:])]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return [first, *pool.map(lambda job: job(), jobs[1:])]


def _columns_of(shared: Prepared, names: list[str]) -> Prepared:
    """Restrict the largest candidate's system to the regressors ``names``."""
    all_names = shared.x_names
    index = [all_names.index(n) for n in names]
    x_names = list(names)
    if shared.spec.system:  # the constant, last column
        index.append(len(all_names) - 1)
        x_names.append("_cons")
    system = replace(shared.system, X=shared.system.X[:, index])
    spec = replace(shared.spec, x_vars=tuple(names))
    return Prepared(system, spec, x_names, shared.T_span)


def _j_name(spec: Xtabond2Spec) -> str:
    return "Hansen" if spec.twostep or spec.robust else "Sargan"


def _candidate(
    prepared: Prepared,
    grid: LagGrid,
    orders: dict[str, int],
    regressors: tuple[str, ...],
    alpha: float,
) -> CandidateFit:
    spec = prepared.spec
    result = fit(spec, prepared.system)
    diag = diagnose(
        result,
        small=spec.small,
        h=spec.h,
        orthogonal=spec.orthogonal,
        arlevels=spec.arlevels,
        artests=max(spec.artests, 2),
    )
    if spec.twostep:
        j_stat, j_p = diag.hansen
    elif spec.robust:
        assert result.hansen_1step_robust is not None
        j_stat, j_p = result.hansen_1step_robust
    else:
        j_stat, j_p = diag.sargan
    assert result.beta is not None and result.se is not None
    beta = np.asarray(result.beta, dtype=float).reshape(-1)
    se = np.asarray(result.se, dtype=float).reshape(-1)
    p_values = _p_values(result, spec, beta, se)
    last_lag_p = {}
    for var in grid.variables:
        name = grid.last_lag(var, orders[var])
        last_lag_p[var] = (
            math.nan if name is None else float(p_values[prepared.x_names.index(name)])
        )
    flags = []
    if diag.ar[2][1] < alpha:
        flags.append("ar2")
    if j_p < alpha:
        flags.append("hansen")
    if result.n_instruments > result.N_groups:
        flags.append("instruments")
    return CandidateFit(
        orders=dict(orders),
        regressors=regressors,
        x_names=tuple(prepared.x_names),
        n_obs=_n_obs(result),
        n_groups=result.N_groups,
        n_instruments=result.n_instruments,
        k=result.k_vars,
        j_stat=float(j_stat),
        j_p=float(j_p),
        ar={lag: (float(z), float(p)) for lag, (z, p) in diag.ar.items()},
        beta=beta,
        se=se,
        last_lag_p=last_lag_p,
        criteria=mmsc(float(j_stat), result.n_instruments, result.k_vars, result.N_groups),
        flags=tuple(flags),
    )


def _n_obs(result: GMMFit) -> int:
    """Observations as Stata reports them (``e(N)``: the levels rows in system GMM)."""
    if result.is_level is not None and result.is_level.any():
        return int(np.sum(result.is_level))
    return result.n_obs


def _p_values(result: GMMFit, spec: Xtabond2Spec, beta: np.ndarray, se: np.ndarray) -> np.ndarray:
    """p-values of the coefficient table (``PyXtabond2Results``): z, or t with ``small``."""
    with np.errstate(divide="ignore", invalid="ignore"):
        t_stats = np.abs(beta / se)
    if spec.small:
        robust_or_2step = spec.twostep or result.V2_robust is not None
        df_resid = result.N_clusters - 1 if robust_or_2step else result.n_obs - result.k_vars
        return np.asarray(2.0 * (1.0 - t_cdf(t_stats, df_resid)), dtype=float)
    return np.asarray(2.0 * (1.0 - norm_cdf(t_stats)), dtype=float)


def _failed(orders: dict[str, int], regressors: tuple[str, ...], error: str) -> CandidateFit:
    nan = math.nan
    return CandidateFit(
        orders=dict(orders),
        regressors=regressors,
        x_names=(),
        n_obs=0,
        n_groups=0,
        n_instruments=0,
        k=0,
        j_stat=nan,
        j_p=nan,
        ar={},
        beta=np.zeros(0),
        se=np.zeros(0),
        last_lag_p=dict.fromkeys(orders, nan),
        criteria=dict.fromkeys(CRITERIA, nan),
        error=error,
    )


def _argmin(fits: Sequence[CandidateFit], name: str, require: Sequence[str]) -> int | None:
    """Return the eligible candidate with the smallest criterion (the first one on ties)."""
    best, best_value = None, math.inf
    for i, cand in enumerate(fits):
        value = cand.criteria[name]
        if cand.error is not None or math.isnan(value) or set(cand.flags) & set(require):
            continue
        if value < best_value:
            best, best_value = i, value
    return best

"""``select_lags``: choice of the lag orders of a dynamic panel GMM model (new in 0.1.0).

The candidates are the model given by the ``PyXtabond2`` arguments, with p lags of the dependent
variable and lags 0 to q of each other selected variable added to its regressors, every
combination of the orders in ``lags``. They share the instruments given (``gmm_vars``,
``iv_vars``, ``gmm``, ``iv``: the same set for every candidate) and, by default, one common
sample. Andrews and Lu's (2001) MMSC-BIC, -HQIC and -AIC rank them; a sequential
general-to-specific method is reported too. ``instrument_lags`` adds the number of lags of the
GMM-style instruments to the choice (decision D1, option b).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import pandas as pd

from .._errors import DataError, SpecificationError, warn_user
from ..data.operators import expand_name
from ..estimation.spec import Xtabond2Spec
from ..selection.candidates import LagGrid, instrument_depths
from ..selection.criteria import CRITERIA
from ..selection.select import FILTERS, select
from .panel import PanelData
from .results import LagSelectionResult

if TYPE_CHECKING:
    from .results import PyXtabond2Results

__all__ = ["select_lags"]

_CRITERIA = (*CRITERIA, "sequential")


def select_lags(  # noqa: PLR0913
    df: pd.DataFrame,
    id_col: str,
    time_col: str,
    dep_var: str,
    lags: Mapping[str, Iterable[int] | int],
    x_vars: list | None = None,
    gmm_vars: list | None = None,
    iv_vars: list | None = None,
    model_type: str = "difference",
    twostep: bool = False,
    robust: bool = False,
    lag_limits_diff: tuple = (2, None),
    collapse: bool = False,
    gmm: list | None = None,
    iv: list | None = None,
    orthogonal: bool = False,
    small: bool = False,
    h: int = 3,
    artests: int = 2,
    arlevels: bool = False,
    cluster: str | None = None,
    *,
    criterion: str = "bic",
    common_sample: bool = True,
    require: Sequence[str] = (),
    alpha: float = 0.05,
    instrument_lags: Iterable[int | None] | None = None,
) -> LagSelectionResult:
    """
    Choose the number of lags of the dependent variable and of the regressors.

    Every combination of the lag orders in ``lags`` is estimated with the options of
    :class:`~pyxtabond2.PyXtabond2` and ranked by the moment and model selection criteria
    (MMSC) of Andrews and Lu (2001): ``J - (c - b) ln n`` (BIC), ``J - 2.1 (c - b) ln ln n``
    (HQIC) and ``J - 2 (c - b)`` (AIC), with J the Hansen statistic (Sargan in the one-step
    non-robust model), c instruments, b parameters and n groups. The smallest value wins.

    Parameters
    ----------
    df, id_col, time_col, dep_var
        As in :class:`~pyxtabond2.PyXtabond2`.
    lags : dict
        Lag orders to try, by variable. For the dependent variable an order p adds its lags
        1 to p (``L(1/p).y``; p = 0 adds none); for another variable an order q adds lags 0
        to q (``L(0/q).x``). Values are iterables of orders (``range(1, 4)``) or a single
        integer m, meaning 0 to m. Example: ``{"y": range(1, 4), "x": range(0, 3)}``.
    x_vars : list of str, optional
        Regressors present in every candidate (exogenous controls, time dummies). A variable
        of ``lags`` must not appear in them.
    gmm_vars, iv_vars, model_type, twostep, robust, lag_limits_diff, collapse, gmm, iv,
    orthogonal, small, h, artests, arlevels, cluster
        As in :class:`~pyxtabond2.PyXtabond2`. The instruments are the same for every
        candidate.
    criterion : {'bic', 'hqic', 'aic', 'sequential'}, optional
        The choice reported by ``selected`` and ``best_model()``. Default 'bic' (consistent).
        Every criterion's choice is reported by ``summary()`` and ``choices``.
    common_sample : bool, optional
        Estimate every candidate on the same observations (default True): the rows where
        the largest candidate has both equations, used as Stata's ``if``. Without it the J
        statistics, hence the criteria, are not comparable (a warning says so).
    require : sequence of {'ar2', 'hansen', 'instruments'}, optional
        Validity filters that exclude a candidate from the criteria's choice: AR(2) test
        rejecting at ``alpha`` (residual autocorrelation, a sign of a missing lag), J test
        rejecting at ``alpha``, more instruments than groups. Every flag is shown either way.
        Default: none excluded.
    alpha : float, optional
        Level of the validity flags and of the sequential method's tests. Default 0.05.
    instrument_lags : iterable of int or None, optional
        Numbers of lags of the GMM-style instruments to try as well: m gives each GMM-style
        group starting at lag a the range ``lag(a, a+m-1)``, None every available lag (each
        group keeps its first lag). The candidates are then every depth by every combination
        of ``lags``; the criteria compare them all (Andrews and Lu's criteria select moments
        too), the sequential method uses the first depth. Example: ``[1, 2, 3, None]``.
        Default: the instruments as given, for every candidate.

    Returns
    -------
    LagSelectionResult
        ``summary()``, ``table``, ``selected``, ``choices``, ``best_model()``, ``to_latex()``,
        ``plot()``; ``selected_gmm`` with ``instrument_lags``.

    Examples
    --------
    >>> sel = select_lags(df, "id", "year", "y", lags={"y": range(1, 4), "x": range(0, 3)},
    ...                   gmm_vars=["y", "x"], iv_vars=["w"], x_vars=["w"],
    ...                   model_type="system", twostep=True, robust=True, collapse=True)
    >>> sel.summary()
    >>> res = sel.best_model()
    """
    spec = Xtabond2Spec.build(
        id_col=id_col,
        time_col=time_col,
        dep_var=dep_var,
        x_vars=list(x_vars or []),
        gmm_vars=gmm_vars,
        iv_vars=iv_vars,
        model_type=model_type,
        twostep=twostep,
        robust=robust,
        lag_limits_diff=lag_limits_diff,
        collapse=collapse,
        gmm=gmm,
        iv=iv,
        orthogonal=orthogonal,
        small=small,
        h=h,
        artests=artests,
        arlevels=arlevels,
        cluster=cluster,
    )
    model_args: dict[str, Any] = {
        "id_col": id_col,
        "time_col": time_col,
        "dep_var": dep_var,
        "gmm_vars": gmm_vars,
        "iv_vars": iv_vars,
        "model_type": model_type,
        "twostep": twostep,
        "robust": robust,
        "lag_limits_diff": lag_limits_diff,
        "collapse": collapse,
        "gmm": gmm,
        "iv": iv,
        "orthogonal": orthogonal,
        "small": small,
        "h": h,
        "artests": artests,
        "arlevels": arlevels,
        "cluster": cluster,
    }
    return run_selection(
        df,
        spec,
        lags,
        model_args,
        criterion=criterion,
        common_sample=common_sample,
        require=require,
        alpha=alpha,
        instrument_lags=instrument_lags,
    )


def run_selection(  # noqa: PLR0913
    df: pd.DataFrame,
    spec: Xtabond2Spec,
    lags: Mapping[str, Iterable[int] | int],
    model_args: dict[str, Any],
    *,
    criterion: str,
    common_sample: bool,
    require: Sequence[str],
    alpha: float,
    instrument_lags: Iterable[int | None] | None = None,
) -> LagSelectionResult:
    """Check the selection options, run it, and wrap it (``model_args``: for ``best_model``)."""
    if criterion not in _CRITERIA:
        raise SpecificationError(f"criterion must be one of {', '.join(_CRITERIA)}.")
    unknown = [f for f in require if f not in FILTERS]
    if unknown:
        raise SpecificationError(
            f"require: unknown filter(s) {unknown}; choose among {', '.join(FILTERS)}."
        )
    if not 0.0 < alpha < 1.0:
        raise SpecificationError("alpha must lie strictly between 0 and 1.")
    if spec.cluster is not None and spec.cluster not in df.columns:
        raise DataError(f"cluster column {spec.cluster!r} not found in df.")
    grid = LagGrid.build(spec.dep_var, lags)
    depths: tuple[int | None, ...] = ()
    if instrument_lags is not None:
        depths = instrument_depths(instrument_lags)
        if not spec.gmm:
            raise SpecificationError(
                "instrument_lags needs GMM-style instruments (gmm_vars or gmm)."
            )
    for name in spec.x_vars:
        ops = expand_name(name)
        base = {op.var for op in ops} if ops is not None else {name}
        clash = base & set(grid.variables)
        if clash:
            raise SpecificationError(
                f"x_vars entry {name!r} uses {sorted(clash)[0]!r}, whose lags are selected: "
                "remove it from x_vars (lags adds its lags to every candidate)."
            )
    if not common_sample:
        warn_user(
            "common_sample=False: each candidate is estimated on its own sample, so their J "
            "statistics and selection criteria are not comparable."
        )
    if not (spec.twostep or spec.robust):
        warn_user(
            "One-step non-robust model: the criteria use the Sargan statistic, which is not "
            "robust to heteroskedasticity; twostep=True or robust=True uses Hansen's."
        )
    panel = PanelData(df, spec.id_col, spec.time_col)
    fit = select(
        panel.data,
        panel._layout,
        spec,
        grid,
        criterion=criterion,
        use_common_sample=common_sample,
        alpha=alpha,
        require=tuple(require),
        instrument_lags=depths,
    )
    return LagSelectionResult(fit, _refit(df, model_args), spec.gmm)


def _refit(
    df: pd.DataFrame, model_args: dict[str, Any]
) -> Callable[..., PyXtabond2Results]:
    """Function that fits one candidate on its full sample (``best_model``).

    ``gmm``: the candidate's GMM-style groups, when the selection chose their lags.
    """

    def refit(regressors: Sequence[str], gmm: Sequence[Any] | None = None) -> PyXtabond2Results:
        from .estimator import PyXtabond2

        args = dict(model_args)
        if gmm is not None:
            args.update(gmm=list(gmm), gmm_vars=None)
        return PyXtabond2(df, x_vars=list(regressors), **args).fit()

    return refit

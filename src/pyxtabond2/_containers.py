"""Frozen result containers: no computation, no formatting.

:class:`GMMFit` holds everything the estimation produced (the arrays actually used, the
one-step and two-step estimates and the variances), enough to rebuild every attribute of the
0.0.4 ``res.engine``; :class:`Diagnostics` holds the specification tests. :class:`CandidateFit`
and :class:`LagSelectionFit` hold a lag selection (plan block G).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = ["CandidateFit", "Diagnostics", "GMMFit", "LagSelectionFit"]


@dataclass(frozen=True)
class GMMFit:
    """A fitted GMM model.

    ``y``, ``X``, ``Z`` and the row labels are those of the estimation sample (rows with a
    missing value and all-zero instrument columns removed). ``units`` and ``clusters`` are
    :class:`~pyxtabond2.core.partition.Partition` objects. The fields of a step that did not
    run are ``None``; ``V1`` is scaled by ``sig2_v_1step`` in the non-robust one-step model.
    ``V2_robust`` is the reported robust variance (one-step robust sandwich or two-step
    Windmeijer, ``small`` applied), ``None`` for a non-robust model. ``V_unscaled`` is the
    reported variance *before* the ``small`` factor (Mata's ``*pV``, which the AR tests read).
    ``S_scale`` multiplies every cluster's contribution to the robust S (N_c/(N_c - 1) with
    ``small`` and ``cluster()``, 1 otherwise). ``beta`` and ``se`` are the reported estimates
    (``None`` in a view built from a ``GMMEngine``). ``z_tests[i, c]`` tells whether the i-th
    difference-in-Hansen test drops column c of ``Z`` (``instruments.builder.ZColumns``).
    ``S_dropped`` counts the pivots ``invsym`` dropped when inverting the robust moment
    covariance (two-step S2, or the one-step robust S behind the Hansen test): S was singular.
    ``V2_omitted`` counts the parameters the second step leaves unidentified (Mata's
    ``diag0cnt(V2)``, the coefficients Stata reports as omitted), 0 without a second step.
    ``XZ`` (X'Z), ``Zy`` (Z'y) and ``S`` (that robust moment covariance, ``S_scale`` applied)
    are kept so that the tests do not compute them again, as are ``Ze1`` and ``Ze2`` (Z'e1,
    Z'e2) when the fit computed them, and ``A1`` (the sum of Z_i'H_iZ_i that ``W1`` inverts).
    All are ``None`` in a view built from a ``GMMEngine``: they are then computed where needed.
    """

    y: np.ndarray
    X: np.ndarray
    Z: np.ndarray
    group_ids: np.ndarray | None
    is_level: np.ndarray | None
    t_index: np.ndarray | None
    cluster_ids: np.ndarray | None
    y_lvl: list | None
    X_lvl: list | None
    T_span: int | None
    units: Any
    clusters: Any
    z_rank: int
    N_groups: int
    N_clusters: int
    W1: np.ndarray
    V1: np.ndarray
    beta1: np.ndarray
    e1: np.ndarray
    beta: np.ndarray | None = None
    se: np.ndarray | None = None
    W2: np.ndarray | None = None
    V2: np.ndarray | None = None
    beta2: np.ndarray | None = None
    e2: np.ndarray | None = None
    V2_robust: np.ndarray | None = None
    sig2_v_1step: float | None = None
    hansen_1step_robust: tuple[float, float] | None = None
    V_unscaled: np.ndarray | None = None
    S_scale: float = 1.0
    z_tests: np.ndarray | None = None
    S_dropped: int = 0
    V2_omitted: int = 0
    XZ: np.ndarray | None = None
    Zy: np.ndarray | None = None
    S: np.ndarray | None = None
    Ze1: np.ndarray | None = None
    Ze2: np.ndarray | None = None
    A1: np.ndarray | None = None

    @property
    def n_obs(self) -> int:
        """Rows of the estimation sample (both equations in system GMM)."""
        return int(self.X.shape[0])

    @property
    def k_vars(self) -> int:
        """Number of regressors."""
        return int(self.X.shape[1])

    @property
    def n_instruments(self) -> int:
        """Number of instrument columns used."""
        return int(self.Z.shape[1])


@dataclass(frozen=True)
class Diagnostics:
    """Specification tests: ``(statistic, p-value)`` pairs, AR(l) by order, Wald, Diff-in-Hansen.

    ``wald`` is ``(statistic, df, p-value, 'chi2' or 'F')``; ``diff_sargan`` is ``None`` when the
    tests were not run (``GMMEngine.get_diagnostics``).
    """

    df: int
    sargan: tuple[float, float]
    hansen: tuple[float, float]
    ar: dict[int, tuple[float, float]]
    wald: tuple[float, int, float, str]
    diff_sargan: list[dict[str, Any]] | None = None

    def as_dict(self) -> dict[str, Any]:
        """Return the 0.0.4 ``res.diag`` dictionary (same keys, same order)."""
        out: dict[str, Any] = {
            "df": self.df,
            "sargan": self.sargan,
            "hansen": self.hansen,
            "ar": self.ar,
            "wald": self.wald,
        }
        if self.diff_sargan is not None:
            out["diff_sargan"] = self.diff_sargan
        return out


@dataclass(frozen=True)
class CandidateFit:
    """One candidate of a lag selection: its lag orders, sample, overidentification and AR tests.

    ``orders`` maps each selected variable to its number of lags (lags 1 to p of the dependent
    variable, 0 to q of a regressor). ``regressors`` are the names passed to the model (Stata's
    operators, ``L(1/2).y``), ``x_names`` the coefficients' names. ``j_stat`` / ``j_p``: Hansen
    (two-step, one-step robust) or Sargan (one-step); ``criteria``: the MMSC values by name
    (``bic``, ``hqic``, ``aic``). ``last_lag_p``: p-value of each variable's deepest lag, as in
    the coefficient table. ``flags``: reasons the candidate fails a validity filter (``ar2``,
    ``hansen``, ``instruments``); ``error``: why it could not be estimated (then every number
    is NaN). ``gmm_lags``: the lag range of each GMM-style instrument group; ``instrument_lags``:
    the depth tried (when the selection tries several, ``LagSelectionFit.instrument_lags``).
    """

    orders: dict[str, int]
    regressors: tuple[str, ...]
    x_names: tuple[str, ...]
    n_obs: int
    n_groups: int
    n_instruments: int
    k: int
    j_stat: float
    j_p: float
    ar: dict[int, tuple[float, float]]
    beta: np.ndarray
    se: np.ndarray
    last_lag_p: dict[str, float]
    criteria: dict[str, float]
    flags: tuple[str, ...] = ()
    error: str | None = None
    gmm_lags: tuple[tuple[int, int | None], ...] = ()
    instrument_lags: int | None = None

    @property
    def valid(self) -> bool:
        """Estimated and passing every validity filter."""
        return self.error is None and not self.flags


@dataclass(frozen=True)
class LagSelectionFit:
    """A lag selection: every candidate and the choice of each criterion.

    ``choices`` maps ``bic``, ``hqic``, ``aic`` and ``sequential`` to the index of the chosen
    candidate (``None`` when no candidate is eligible); ``criterion`` names the one reported
    as *the* choice. ``sequential_path``: the candidates the sequential method went through,
    from the most general. ``j_name``: ``"Hansen"`` or ``"Sargan"``. ``require``: the filters
    that exclude a candidate from the choice. ``instrument_lags``: the depths of the GMM-style
    instruments tried (``None``: every lag), empty when they are not selected; the candidates
    are then every depth (slowest) by every combination of orders, and the sequential method
    runs on the first depth.
    """

    dep_var: str
    variables: tuple[str, ...]
    ranges: dict[str, tuple[int, ...]]
    candidates: tuple[CandidateFit, ...]
    criterion: str
    choices: dict[str, int | None]
    sequential_path: tuple[int, ...]
    common_sample: bool
    j_name: str
    alpha: float
    require: tuple[str, ...]
    instrument_lags: tuple[int | None, ...] = ()

    @property
    def selected(self) -> int | None:
        """Index of the candidate chosen by ``criterion``."""
        return self.choices[self.criterion]

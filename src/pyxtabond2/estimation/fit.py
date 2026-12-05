"""Fitting an xtabond2 model: ``fit(spec, system) -> GMMFit``.

Stateless functions over arrays and :class:`~pyxtabond2.core.partition.Partition` objects. The
0.0.4 ``GMMEngine`` façade calls the same pieces (sample, one-step weight, two-step). The
arithmetic is that of 0.0.4, moved without change (checked bit for bit by
``tests/api/api_baseline.py``).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .._containers import GMMFit
from .._errors import IdentificationError
from ..core.gmm import (
    _symmetric,
    accumulate_S,
    gmm_solve,
    gmm_solve_cross,
    gram,
    group_moments,
    one_step_moments,
    windmeijer,
    z_cross,
)
from ..core.hmatrix import _build_H
from ..core.linalg import _inv_or_pinv, moment_weight_dropped
from ..core.partition import Partition
from ..instruments.stack import GMMSystem
from ..kernels.moments import complete_rows, nonzero_columns, take_block
from . import tests as spec_tests
from .spec import Xtabond2Spec
from .variance import effective_obs, onestep_robust_variance

__all__ = [
    "Partition",
    "TwoStep",
    "accumulate_S",
    "check_identification",
    "drop_zero_columns",
    "fit",
    "gmm_solve",
    "initial_moments",
    "initial_weight",
    "partition_of",
    "two_step",
    "usable_rows",
]


_ROW_CHUNKS = 16  # fixed blocks of rows for nonzero_columns, whatever the number of threads


def usable_rows(
    y: np.ndarray, X: np.ndarray, Z: np.ndarray, z_rows: np.ndarray | None = None
) -> np.ndarray:
    """Rows with no missing value in y, X or Z (row i of Z: ``z_rows[i]``, by default i)."""
    # Stata: xtabond2.mata:225-260 (touse)
    if z_rows is None:
        z_rows = np.arange(len(y), dtype=np.int64)
    return complete_rows(_float64(y).reshape(-1), _float64(X), _float64(Z), z_rows)


def _float64(a: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float64)


def drop_zero_columns(Z: np.ndarray) -> np.ndarray:
    """Z without its all-zero columns (Z itself when there is none)."""
    return _drop_zero_columns(Z)[0]


def _drop_zero_columns(Z: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """Z without its all-zero columns, and the mask of the columns kept (None: all kept)."""
    # Stata: xtabond2.mata:300-310 (instruments with no non-zero value are dropped)
    kept = np.any(Z != 0, axis=0)
    if kept.all():
        return Z, None
    # take() on integer columns: a boolean mask on axis 1 copies several times slower.
    return np.take(Z, np.flatnonzero(kept), axis=1), kept


def _usable_block(
    Z: np.ndarray, valid: np.ndarray, z_rows: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray | None]:
    """``_drop_zero_columns(Z[z_rows][valid])`` in one copy: the rows and kept columns at once."""
    Z = _float64(Z)
    rows = np.flatnonzero(valid).astype(np.int64)
    if z_rows is not None:
        rows = z_rows[rows]
    kept = nonzero_columns(Z, rows, _ROW_CHUNKS)
    cols = np.arange(Z.shape[1], dtype=np.int64) if kept.all() else np.flatnonzero(kept)
    block = take_block(Z, rows, cols.astype(np.int64))
    return block, (None if kept.all() else kept)


def check_identification(Z: np.ndarray, k_vars: int) -> int:
    """Rank of Z; :class:`IdentificationError` when it is below the number of regressors.

    rank(Z) = rank(Z'Z), far cheaper through the Gram matrix when there are many more rows
    than instruments; ``hermitian=True`` uses eigh. The two differ only for smallest singular
    values around 1e-7 to 1e-11, where the Gram version flags rank deficiency first.
    """
    z_rank = int(np.linalg.matrix_rank(gram(Z), hermitian=True))
    if z_rank < k_vars:
        raise IdentificationError(
            f"Under-identified model: {z_rank} valid instruments for {k_vars} regressors."
        )
    return z_rank


def partition_of(labels: np.ndarray | None, n_rows: int) -> Partition:
    """Rows grouped by label (units or clusters), one group when there are no labels."""
    if labels is None:
        return Partition.single(n_rows)
    return Partition.from_labels(labels)


def initial_moments(
    Z: np.ndarray,
    units: Partition,
    *,
    system: bool,
    h: int,
    T_span: int | None,
    orthogonal: bool,
    t_index: np.ndarray | None,
) -> np.ndarray:
    """Sum over units of Z_i' H_i Z_i for ``h()``, the matrix the one-step weight inverts."""
    # Stata: xtabond2.mata:382-412
    H_full = None
    if system:
        assert T_span is not None, "a system needs T_span"
        H_full = _build_H(h, T_span, orthogonal)
    return one_step_moments(Z, units, H_full, t_index)


def initial_weight(
    Z: np.ndarray,
    units: Partition,
    *,
    system: bool,
    h: int,
    T_span: int | None,
    orthogonal: bool,
    t_index: np.ndarray | None,
) -> np.ndarray:
    """One-step weight A1 from ``h()``: (sum over units of Z_i' H_i Z_i)^-1."""
    # Stata: xtabond2.mata:382-412
    A = initial_moments(
        Z, units, system=system, h=h, T_span=T_span, orthogonal=orthogonal, t_index=t_index
    )
    return _inv_or_pinv(A)


@dataclass(frozen=True)
class TwoStep:
    """Two-step estimate: moments covariance, weight, variance (plain and Windmeijer), fit."""

    S2: np.ndarray
    W2: np.ndarray
    V2: np.ndarray
    beta2: np.ndarray
    e2: np.ndarray
    V2_robust: np.ndarray
    S2_dropped: int = 0
    Ze1: np.ndarray | None = None
    Ze2: np.ndarray | None = None


def two_step(  # noqa: PLR0913
    X: np.ndarray,
    Z: np.ndarray,
    y: np.ndarray,
    W1: np.ndarray,
    V1: np.ndarray,
    e1: np.ndarray,
    clusters: Partition,
    scale: float = 1.0,
    *,
    XZ: np.ndarray | None = None,
    Zy: np.ndarray | None = None,
) -> TwoStep:
    """Two-step GMM from the one-step residuals, with the Windmeijer variance (before small).

    W2 is Mata's ``invsym(S2)``: when instruments outnumber clusters S2 is singular and that
    generalised inverse is not the Moore-Penrose one. ``scale`` multiplies S2 (and D), see
    :func:`moment_scale`. ``XZ`` (X'Z) and ``Zy`` (Z'y) are computed when not given. Z'e1 and
    Z'e2 come out of one product, for Windmeijer and the Sargan and Hansen tests.
    """
    # Stata: xtabond2.mata:428-523
    if XZ is None:
        XZ = X.T @ Z
    if Zy is None:
        Zy = Z.T @ y
    M1 = group_moments(Z, e1, clusters)  # S2 and Windmeijer's D share the cluster sums
    S2 = _symmetric(M1.T @ M1)
    if scale != 1.0:
        S2 = S2 * scale
    W2, dropped = moment_weight_dropped(S2)
    V2, beta2 = gmm_solve_cross(XZ, Zy, W2)
    e2 = y - X @ beta2
    Ze = z_cross(Z, e1, e2)
    Ze1, Ze2 = Ze[:, :1], Ze[:, 1:]
    V2_robust = windmeijer(X, Z, W1, V1, e1, S2, W2, V2, e2, clusters, scale, XZ=XZ, M1=M1, Ze2=Ze2)
    return TwoStep(S2, W2, V2, beta2, e2, V2_robust, dropped, Ze1, Ze2)


def moment_scale(spec: Xtabond2Spec, n_clusters: int) -> float:
    """Factor on each cluster's contribution to the robust S: N_c/(N_c - 1) with ``small`` and
    ``cluster()``, 1 otherwise (without ``cluster()`` the factor goes into V instead).
    """  # noqa: D205
    # Stata: xtabond2.mata:438,447,499,508
    if spec.small and spec.cluster is not None:
        return n_clusters / (n_clusters - 1.0)
    return 1.0


def _v_group_scale(spec: Xtabond2Spec, n_groups: int) -> float:
    """``small`` factor N_G/(N_G - 1) of V, only without ``cluster()``."""
    # Stata: xtabond2.mata:563 (rows(clusts)? (NObs-1)/(NObs-k) : ... * NGroups/(NGroups-1))
    return n_groups / (n_groups - 1.0) if spec.cluster is None else 1.0


def _se(V: np.ndarray) -> np.ndarray:
    return np.sqrt(np.diag(V)).reshape(-1, 1)


def fit(spec: Xtabond2Spec, system: GMMSystem, *, full_diagnostics: bool = True) -> GMMFit:
    """Estimate the model of ``spec`` on the stacked ``system``.

    ``full_diagnostics=False`` skips the Hansen test of the one-step robust model (the
    "Roodman trick" refit); the estimates never depend on it.
    """
    # Stata: xtabond2.mata:380-566
    valid = usable_rows(system.y, system.X, system.Z, system.z_rows)
    y = system.y[valid]
    X = system.X[valid]
    Z, kept = _usable_block(system.Z, valid, system.z_rows)
    z_tests = None
    if system.z_columns is not None:
        z_tests = system.z_columns.exclude
        if kept is not None:
            z_tests = z_tests[:, kept]
    group_ids = system.group_ids[valid]
    is_level = system.is_level[valid]
    t_index = system.t_index[valid]
    cluster_ids = system.cluster_ids[valid] if system.cluster_ids is not None else None
    z_rank = check_identification(Z, X.shape[1])

    units = Partition.from_labels(group_ids)
    clusters = Partition.from_labels(cluster_ids) if cluster_ids is not None else units
    A1 = initial_moments(
        Z,
        units,
        system=True,
        h=spec.h,
        T_span=system.T_span,
        orthogonal=spec.orthogonal,
        t_index=t_index,
    )
    W1 = _inv_or_pinv(A1)  # initial_weight, keeping A1 for the difference-in-Sargan tests
    # Once for the fit and its tests. Not one product Z'[X y]: Z'y by another order of sums
    # moves results by 1e-10 relative where S is singular (fewer clusters than instruments).
    XZ, Zy = X.T @ Z, Z.T @ y
    V1, beta1 = gmm_solve_cross(XZ, Zy, W1)
    e1 = y - X @ beta1
    base = GMMFit(
        y=y,
        X=X,
        Z=Z,
        group_ids=group_ids,
        is_level=is_level,
        t_index=t_index,
        cluster_ids=cluster_ids,
        y_lvl=system.y_lvl,
        X_lvl=system.X_lvl,
        T_span=system.T_span,
        units=units,
        clusters=clusters,
        z_rank=z_rank,
        N_groups=units.n_groups,
        N_clusters=clusters.n_groups,
        S_scale=moment_scale(spec, clusters.n_groups),
        z_tests=z_tests,
        W1=W1,
        V1=V1,
        beta1=beta1,
        e1=e1,
        XZ=XZ,
        Zy=Zy,
        A1=A1,
    )
    if spec.twostep:
        return _two_step_fit(spec, base)
    if spec.robust:
        return _one_step_robust_fit(spec, base, full_diagnostics)
    return _one_step_fit(spec, base)


def _omitted(V: np.ndarray) -> int:
    """Mata's ``diag0cnt(V)``: parameters ``invsym`` left unidentified (zero on the diagonal)."""
    # Stata: xtabond2.mata:603
    return int(np.count_nonzero(np.diag(V) == 0.0))


def _two_step_fit(spec: Xtabond2Spec, base: GMMFit) -> GMMFit:
    """Two-step: Windmeijer variance when robust, the plain two-step one otherwise."""
    step = two_step(
        base.X,
        base.Z,
        base.y,
        base.W1,
        base.V1,
        base.e1,
        base.clusters,
        base.S_scale,
        XZ=base.XZ,
        Zy=base.Zy,
    )
    base = replace(
        base,
        W2=step.W2,
        V2=step.V2,
        beta2=step.beta2,
        e2=step.e2,
        S_dropped=step.S2_dropped,
        V2_omitted=_omitted(step.V2),
        S=step.S2,
        Ze1=step.Ze1,
        Ze2=step.Ze2,
    )
    qc = 1.0
    if spec.small:
        # Stata: xtabond2.mata:562-564 (the same factor, robust or not)
        N_obs_eff = effective_obs(base.is_level, base.n_obs)
        qc = (N_obs_eff - 1.0) / (N_obs_eff - base.k_vars) * _v_group_scale(spec, base.N_clusters)
    if not spec.robust:
        V2 = step.V2 * qc if spec.small else step.V2
        return replace(base, V2=V2, beta=step.beta2, se=_se(V2), V_unscaled=step.V2)
    V2_robust = step.V2_robust * qc if spec.small else step.V2_robust
    return replace(
        base, V2_robust=V2_robust, beta=step.beta2, se=_se(V2_robust), V_unscaled=step.V2_robust
    )


def _one_step_robust_fit(spec: Xtabond2Spec, base: GMMFit, full_diagnostics: bool) -> GMMFit:
    """One-step robust sandwich; the Hansen test comes from a silent second step."""
    S1_robust = accumulate_S(base.Z, base.e1, base.clusters)
    if base.S_scale != 1.0:
        S1_robust = S1_robust * base.S_scale
    V1_rob = onestep_robust_variance(base.X, base.Z, base.W1, base.V1, S1_robust, base.XZ)
    V1_rob_unscaled = V1_rob
    if spec.small:
        # xtabond2.mata:562-566: (NObs-1)/(NObs-k), as in two-step, times the cluster factor
        # (dropped when cluster() coarsens the panel).
        assert base.is_level is not None
        N_obs = np.sum(base.is_level) if spec.system else len(base.y)
        qc = ((N_obs - 1.0) / (N_obs - base.k_vars)) * _v_group_scale(spec, base.N_clusters)
        V1_rob = V1_rob * qc
    hansen = None
    dropped = omitted = 0
    Ze1 = None
    if full_diagnostics:
        # Roodman's trick (xtabond2.ado): a second step run only for the Hansen test.
        W2_hansen, dropped = moment_weight_dropped(S1_robust)
        assert base.XZ is not None and base.Zy is not None
        V2_hansen, beta2_hansen = gmm_solve_cross(base.XZ, base.Zy, W2_hansen)
        omitted = _omitted(V2_hansen)
        e2_hansen = base.y - base.X @ beta2_hansen
        Ze = z_cross(base.Z, base.e1, e2_hansen)  # Z'e1 for the Sargan test
        Ze1 = Ze[:, :1]
        hansen_stat = spec_tests.j_form(Ze[:, 1:], W2_hansen)
        hansen = (hansen_stat, spec_tests.chi2_p(hansen_stat, base.n_instruments - base.k_vars))
    return replace(
        base,
        V2_robust=V1_rob,
        hansen_1step_robust=hansen,
        S_dropped=dropped,
        V2_omitted=omitted,
        S=S1_robust,
        Ze1=Ze1,
        beta=base.beta1,
        se=_se(V1_rob),
        V_unscaled=V1_rob_unscaled,
    )


def _one_step_fit(spec: Xtabond2Spec, base: GMMFit) -> GMMFit:
    """Non-robust one-step: V1 scaled by sigma^2 of the error equation."""
    # Stata: xtabond2.mata:201 (ErrorEq: transformed equation, or levels when h=1, which has
    # no differencing structure, hence divisor 1)
    divisor = 1.0 if (spec.orthogonal or spec.h == 1) else 2.0
    e1 = base.e1
    if spec.system:
        assert base.is_level is not None
        if spec.h == 1:
            e1_for_sig2 = e1[base.is_level]
            N_obs = np.sum(base.is_level)
        else:
            e1_for_sig2 = e1[~base.is_level]
            N_obs = np.sum(~base.is_level)
        sum_sq = np.sum(e1_for_sig2**2)
    else:
        sum_sq = np.sum(e1**2)
        N_obs = base.n_obs
    denom = (N_obs - base.k_vars) if spec.small else N_obs
    sig2_v = sum_sq / denom / divisor
    V1 = base.V1 * sig2_v
    # Stata: xtabond2.mata:419,563-565 (the AR tests read V1 * sig2 before the small factor)
    V_unscaled = base.V1 * (sum_sq / N_obs / divisor) if spec.small else V1
    return replace(
        base, V1=V1, sig2_v_1step=sig2_v, beta=base.beta1, se=_se(V1), V_unscaled=V_unscaled
    )

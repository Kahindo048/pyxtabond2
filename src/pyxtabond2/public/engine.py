"""GMM estimation engine for dynamic panel models.

Implements one-step and two-step GMM, the Windmeijer (2005) variance correction,
and diagnostic tests (Sargan, Hansen, Arellano-Bond AR) following the algorithm
in Stata's ``xtabond2`` (Roodman, 2009).

The 0.0.4 class is kept as a façade with the same attributes; the computations live in
:mod:`pyxtabond2.estimation` (``fit``, ``variance``, ``tests``).
"""

from __future__ import annotations

import numpy as np

from .._containers import GMMFit
from .._errors import SpecificationError
from ..estimation import tests as spec_tests
from ..estimation.fit import (
    Partition,
    check_identification,
    drop_zero_columns,
    gmm_solve,
    initial_weight,
    partition_of,
    two_step,
    usable_rows,
)
from ..estimation.variance import cluster_qc_factor, effective_obs, same_partition


class GMMEngine:
    """Generalized Method of Moments (GMM) estimation engine for dynamic panels.

    Replicates the matrix logic, Windmeijer finite-sample correction, and
    diagnostics of Stata's `xtabond2`.

    Parameters
    ----------
    check_rank : bool, optional
        If False, skips the instrument-rank identification check and trusts the
        caller. Stata's own Diff-in-Sargan computation (``xtabond2.mata``) does
        not re-check identification when refitting on an instrument subset
        either; use this for secondary/diagnostic refits of an already-validated
        specification, not for primary estimation.
    group_structure : Partition or tuple(np.ndarray, list), optional
        Precomputed grouping of the rows by panel unit, reused instead of being
        recomputed: a :class:`~pyxtabond2.core.partition.Partition`, or the 0.0.4
        ``(unique_groups, group_masks)`` pair. Only valid when ``y``/``X``/``Z``
        come from a prior :class:`GMMEngine` with the *same* ``group_ids`` and no
        additional NaN-driven row filtering occurs here (e.g. Z is a column
        subset of an already NaN-filtered Z).
    h : int, optional
        Stata's ``h()`` option (1, 2, or 3) selecting the one-step weighting
        matrix / GLS structure. Default 3 (Stata's default). Also threaded
        through the Sargan and Arellano-Bond AR(l) test statistics, matching
        ``xtabond2.mata``'s ``_H``/``_ARTests``.
    artests : int, optional
        Highest-order Arellano-Bond AR(l) serial-correlation test to compute
        (Stata's ``artests()`` option, default 2, i.e. AR(1) and AR(2)).
    arlevels : bool, optional
        If True, the AR(l) tests target the *levels* residuals instead of
        the differenced/orthogonal-deviations residuals (Stata's
        ``arlevels`` option), with the AR-test weighting forced to the
        identity regardless of ``h``. Only valid for System GMM
        (``is_level`` must contain at least one True).
    """

    #: Reported variance before the ``small`` factor, which the AR tests read (set by the fit).
    _V_unscaled: np.ndarray | None = None

    def __init__(  # noqa: C901, PLR0912, PLR0913, PLR0915
        self,
        y: np.ndarray,
        X: np.ndarray,
        Z: np.ndarray,
        group_ids: np.ndarray | None = None,
        is_level: np.ndarray | None = None,
        small: bool = False,
        orthogonal: bool = False,
        t_index: np.ndarray | None = None,
        T_span: int | None = None,
        y_lvl: list | None = None,
        X_lvl: list | None = None,
        check_rank: bool = True,
        group_structure: Partition | tuple | None = None,
        h: int = 3,
        artests: int = 2,
        arlevels: bool = False,
        cluster_ids: np.ndarray | None = None,
    ) -> None:
        if h not in (1, 2, 3):
            raise SpecificationError(f"h({h}) invalid: must be 1, 2, or 3.")
        if artests < 1:
            raise SpecificationError(f"artests({artests}) invalid: must be >= 1.")
        if arlevels and not (is_level is not None and np.any(is_level)):
            raise SpecificationError(
                "arlevels is only valid for System GMM (invalid for Difference GMM)."
            )

        self.small = small
        self.orthogonal = orthogonal
        self.T_span = T_span
        self.h = h
        self.artests = artests
        self.arlevels = arlevels
        self.y_lvl = y_lvl
        self.X_lvl = X_lvl

        valid_rows = usable_rows(y, X, Z)

        self.y = y[valid_rows]
        self.X = X[valid_rows]
        self.Z = Z[valid_rows]

        # Attributes set only when given, as in 0.0.4 (callers test them with hasattr).
        if group_ids is not None:
            self.group_ids = group_ids[valid_rows]
        if is_level is not None:
            self.is_level = is_level[valid_rows]
        if t_index is not None:
            self.t_index = t_index[valid_rows]
        if cluster_ids is not None:
            cluster_ids = cluster_ids[valid_rows]
        self.cluster_ids = cluster_ids

        self.Z = drop_zero_columns(self.Z)
        self.n_obs, self.k_vars = self.X.shape
        self.n_instruments = self.Z.shape[1]
        self.z_rank = check_identification(self.Z, self.k_vars) if check_rank else self.n_instruments

        groups = getattr(self, "group_ids", None)
        if isinstance(group_structure, Partition):
            self._groups = group_structure
        elif group_structure is not None:
            unique_groups, group_masks = group_structure
            self._groups = Partition.from_masks(unique_groups, group_masks)
        else:
            self._groups = partition_of(groups, self.n_obs)
        self.N_groups = self._groups.n_groups if groups is not None else 1

        # Clusters for robust/two-step inference (meat matrix, Windmeijer D, small-sample
        # factors, Wald/F df): the panel units unless cluster() is given. The unit grouping
        # itself stays panel-based, since it drives the H matrix, not inference.
        if cluster_ids is not None:
            self._clusters = Partition.from_labels(cluster_ids)
        else:
            self._clusters = self._groups
        self.N_clusters = self._clusters.n_groups

        self.W1 = initial_weight(
            self.Z,
            self._groups,
            system=getattr(self, "is_level", None) is not None,
            h=self.h,
            T_span=self.T_span,
            orthogonal=self.orthogonal,
            t_index=getattr(self, "t_index", None),
        )

    @classmethod
    def _from_fit(  # noqa: PLR0913
        cls,
        fit: GMMFit,
        *,
        small: bool,
        orthogonal: bool,
        h: int,
        artests: int,
        arlevels: bool,
    ) -> GMMEngine:
        """The engine 0.0.4 left behind after this fit (same attributes, same values)."""
        engine = cls.__new__(cls)
        engine.small = small
        engine.orthogonal = orthogonal
        engine.T_span = fit.T_span
        engine.h = h
        engine.artests = artests
        engine.arlevels = arlevels
        engine.y_lvl = fit.y_lvl
        engine.X_lvl = fit.X_lvl
        engine.y, engine.X, engine.Z = fit.y, fit.X, fit.Z
        if fit.group_ids is not None:
            engine.group_ids = fit.group_ids
        if fit.is_level is not None:
            engine.is_level = fit.is_level
        if fit.t_index is not None:
            engine.t_index = fit.t_index
        engine.cluster_ids = fit.cluster_ids
        engine.n_obs, engine.k_vars, engine.n_instruments = fit.n_obs, fit.k_vars, fit.n_instruments
        engine.z_rank = fit.z_rank
        engine._groups, engine.N_groups = fit.units, fit.N_groups
        engine._clusters, engine.N_clusters = fit.clusters, fit.N_clusters
        engine.W1, engine.V1, engine.beta1, engine.e1 = fit.W1, fit.V1, fit.beta1, fit.e1
        optional = (
            "W2",
            "V2",
            "beta2",
            "e2",
            "V2_robust",
            "sig2_v_1step",
            "hansen_1step_robust",
        )
        for name in optional:
            value = getattr(fit, name)
            if value is not None:
                setattr(engine, name, value)
        engine._V_unscaled = fit.V_unscaled
        return engine

    def _as_fit(self) -> GMMFit:
        """The fitted state as a :class:`GMMFit` (one-step estimate required)."""
        state = vars(self)
        return GMMFit(
            y=self.y,
            X=self.X,
            Z=self.Z,
            group_ids=state.get("group_ids"),
            is_level=state.get("is_level"),
            t_index=state.get("t_index"),
            cluster_ids=self.cluster_ids,
            y_lvl=self.y_lvl,
            X_lvl=self.X_lvl,
            T_span=self.T_span,
            units=self._groups,
            clusters=self._clusters,
            z_rank=self.z_rank,
            N_groups=self.N_groups,
            N_clusters=self.N_clusters,
            W1=self.W1,
            V1=self.V1,
            beta1=self.beta1,
            e1=self.e1,
            W2=state.get("W2"),
            V2=state.get("V2"),
            beta2=state.get("beta2"),
            e2=state.get("e2"),
            V2_robust=state.get("V2_robust"),
            sig2_v_1step=state.get("sig2_v_1step"),
            hansen_1step_robust=state.get("hansen_1step_robust"),
            V_unscaled=state.get("_V_unscaled"),
        )

    def _cluster_qc_factor(self) -> float:
        """Small-sample cluster factor N_clusters/(N_clusters-1) (xtabond2.mata:564).

        Applied whenever the clustering variable induces the same partition of the sample as
        the panel id (no ``cluster()``, or a ``cluster()`` matching the panel id one for one);
        dropped only when ``cluster()`` genuinely coarsens the panel.
        """
        return cluster_qc_factor(self.N_clusters, self.cluster_ids, getattr(self, "group_ids", None))

    @staticmethod
    def _same_partition(a: np.ndarray, b: np.ndarray) -> bool:
        """True iff two equal-length label arrays induce the same partition of the rows."""
        return same_partition(a, b)

    def estimate_one_step(self) -> np.ndarray:
        """Perform the one-step GMM estimation.

        Saves the matrices (W1, V1, e1) needed by step 2 and the diagnostics.

        Returns
        -------
        np.ndarray
            The estimated coefficient vector (beta1).
        """
        self.V1, self.beta1, self.e1 = gmm_solve(self.X, self.Z, self.y, self.W1)
        return self.beta1

    def estimate_two_step_robust(self) -> tuple:
        """Perform the two-step GMM estimation with a robust weight matrix.

        Applies the Windmeijer (2005) variance correction and the 'small' option.
        When instruments outnumber clusters S2 is singular, and the Moore-Penrose
        inverse used here differs from Mata's ``invsym``: estimates can then differ
        from Stata (collapse instruments, or reduce their count, to avoid it).

        Returns
        -------
        tuple
            A tuple containing (beta2, se2_robust, V2_robust).
        """
        self.estimate_one_step()
        step = two_step(self.X, self.Z, self.y, self.W1, self.V1, self.e1, self._clusters)
        self.W2 = step.W2
        self.V2 = step.V2
        self.beta2 = step.beta2
        self.e2 = step.e2
        self.V2_robust = step.V2_robust
        self._V_unscaled = step.V2_robust  # what the AR tests read (before small)

        if getattr(self, "small", False):
            N_obs_eff = effective_obs(getattr(self, "is_level", None), self.n_obs)
            qc1 = (N_obs_eff - 1.0) / (N_obs_eff - self.k_vars)
            qc2 = self._cluster_qc_factor()
            self.V2_robust = self.V2_robust * (qc1 * qc2)

        se2_robust = np.sqrt(np.diag(self.V2_robust)).reshape(-1, 1)
        return self.beta2, se2_robust, self.V2_robust

    def get_wald_test(self) -> tuple:
        """Wald test of joint significance (one-step or two-step, with or without a constant).

        Returns
        -------
        tuple
            (wald_stat, wald_df, p_val, test_type) where test_type is 'F' or 'chi2'.
        """
        return spec_tests.fit_wald(self._as_fit(), small=getattr(self, "small", False))

    def get_diagnostics(self) -> dict:
        """All diagnostic tests (Sargan, Hansen, AR(1..artests), Wald).

        Adapts to the estimation done (one-step or two-step, robust or not).

        Returns
        -------
        dict
            Dictionary containing test statistics, p-values, and degrees of freedom.
        """
        return spec_tests.diagnose(
            self._as_fit(),
            small=getattr(self, "small", False),
            h=self.h,
            orthogonal=getattr(self, "orthogonal", False),
            arlevels=getattr(self, "arlevels", False),
            artests=self.artests,
        ).as_dict()

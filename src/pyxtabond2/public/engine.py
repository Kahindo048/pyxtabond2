"""GMM estimation engine for dynamic panel models.

Implements one-step and two-step GMM, the Windmeijer (2005) variance correction,
and diagnostic tests (Sargan, Hansen, Arellano-Bond AR) following the algorithm
in Stata's ``xtabond2`` (Roodman, 2009).

The 0.0.4 class is kept as a façade with the same attributes; the computations live in
:mod:`pyxtabond2.estimation` (``fit``, ``variance``, ``tests``).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..estimation import tests as spec_tests
from ..estimation.fit import Partition, gmm_solve, initial_weight, partition_of, two_step
from ..estimation.variance import (
    ar_variances,
    cluster_qc_factor,
    effective_obs,
    same_partition,
)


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
            raise ValueError(f"h({h}) invalid: must be 1, 2, or 3.")
        if artests < 1:
            raise ValueError(f"artests({artests}) invalid: must be >= 1.")
        if arlevels and not (is_level is not None and np.any(is_level)):
            raise ValueError("arlevels is only valid for System GMM (invalid for Difference GMM).")

        self.small = small
        self.orthogonal = orthogonal
        self.T_span = T_span
        self.h = h
        self.artests = artests
        self.arlevels = arlevels
        self.y_lvl = y_lvl
        self.X_lvl = X_lvl

        valid_rows = ~np.isnan(y).flatten() & ~np.isnan(X).any(axis=1) & ~np.isnan(Z).any(axis=1)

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

        non_zero_cols = ~np.all(self.Z == 0, axis=0)
        if np.any(~non_zero_cols):
            self.Z = self.Z[:, non_zero_cols]

        self.n_obs, self.k_vars = self.X.shape
        self.n_instruments = self.Z.shape[1]

        if check_rank:
            # rank(Z) == rank(Z'Z), far cheaper through the (n_instruments x n_instruments)
            # Gram matrix when n_obs >> n_instruments; hermitian=True uses eigh. The two
            # computations disagree only for smallest singular values around 1e-7 to 1e-11,
            # where the Gram version flags rank deficiency first (never the other way).
            self.z_rank = np.linalg.matrix_rank(self.Z.T @ self.Z, hermitian=True)
            if self.z_rank < self.k_vars:
                raise ValueError(
                    f"Under-identified model: {self.z_rank} valid instruments "
                    f"for {self.k_vars} regressors."
                )
        else:
            self.z_rank = self.n_instruments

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
        beta: Any = getattr(self, "beta2", getattr(self, "beta1", None))
        V: Any = getattr(self, "V2_robust", getattr(self, "V2", getattr(self, "V1", None)))
        return spec_tests.wald_test(
            beta,
            V,
            self.X,
            getattr(self, "is_level", None),
            small=getattr(self, "small", False),
            robust_or_twostep=hasattr(self, "e2") or hasattr(self, "V2_robust"),
            n_clusters=self.N_clusters,
        )

    def get_diagnostics(self) -> dict:
        """All diagnostic tests (Sargan, Hansen, AR(1..artests), Wald).

        Adapts to the estimation done (one-step or two-step, robust or not).

        Returns
        -------
        dict
            Dictionary containing test statistics, p-values, and degrees of freedom.
        """
        df_tests = self.n_instruments - self.k_vars
        is_level = getattr(self, "is_level", None)
        if is_level is None:
            is_level = np.zeros(self.n_obs, dtype=bool)

        hansen_stat: float
        sargan_stat: float
        has_two_step = hasattr(self, "e2")
        if has_two_step:
            hansen_stat = spec_tests.j_statistic(self.e2, self.Z, self.W2)
            hansen_p = spec_tests.chi2_p(hansen_stat, df_tests)
        else:
            hansen_stat, hansen_p = np.nan, np.nan

        sig2 = spec_tests.sargan_sigma2(self.e1, is_level, self.h, getattr(self, "orthogonal", False))
        if sig2 is not None:
            sargan_stat = spec_tests.j_statistic(self.e1, self.Z, self.W1) / sig2
            sargan_p = spec_tests.chi2_p(sargan_stat, df_tests)
        else:
            sargan_stat, sargan_p = np.nan, np.nan

        ar_inputs = self._ar_inputs(is_level)
        ar_results = {lag: spec_tests.ar_test(ar_inputs, lag) for lag in range(1, self.artests + 1)}
        wald_stat, wald_df, wald_p, wald_type = self.get_wald_test()

        return {
            "df": df_tests,
            "sargan": (sargan_stat, sargan_p),
            "hansen": (hansen_stat, hansen_p),
            "ar": ar_results,
            "wald": (wald_stat, wald_df, wald_p, wald_type),
        }

    def _ar_inputs(self, is_level: np.ndarray) -> spec_tests.ARInputs:
        """State of the fitted model that the AR(l) tests read."""
        two_step_done = hasattr(self, "beta2")
        has_robust = hasattr(self, "V2_robust")
        nonrobust_onestep = not two_step_done and not has_robust
        sig2 = getattr(self, "sig2_v_1step", 1.0) if nonrobust_onestep else 1.0
        V_final = getattr(self, "V2", self.V1)
        V, V_robust = ar_variances(
            V_final,
            getattr(self, "V2_robust", V_final),
            small=getattr(self, "small", False),
            nonrobust_onestep=nonrobust_onestep,
            two_step=two_step_done,
            has_robust=has_robust,
            orthogonal=getattr(self, "orthogonal", False),
            n_obs_eff=effective_obs(getattr(self, "is_level", None), self.n_obs),
            k_vars=self.k_vars,
            qc_cluster=self._cluster_qc_factor() if getattr(self, "small", False) else 1.0,
        )
        W: Any = self.W1 / sig2 if nonrobust_onestep else getattr(self, "W2", self.W1)
        return spec_tests.ARInputs(
            e=self.e2 if hasattr(self, "e2") else self.e1,
            X=self.X,
            Z=self.Z,
            is_level=is_level,
            t_index=getattr(self, "t_index", None),
            T_span=self.T_span,  # type: ignore[arg-type]
            units=self._groups,
            h=self.h,
            orthogonal=getattr(self, "orthogonal", False),
            arlevels=getattr(self, "arlevels", False),
            nonrobust_onestep=nonrobust_onestep,
            sig2=sig2,
            W=W,
            V=V,
            V_robust=V_robust,
            beta=getattr(self, "beta2", getattr(self, "beta1", None)),  # type: ignore[arg-type]
            y_lvl=self.y_lvl,
            X_lvl=self.X_lvl,
        )

"""Variance pieces: one-step robust sandwich, ``small`` corrections, cluster factor.

The arithmetic is that of 0.0.4 (``public/engine.py`` and ``public/estimator.py``), moved
without change.
"""

from __future__ import annotations

import numpy as np


def same_partition(a: np.ndarray, b: np.ndarray) -> bool:
    """Tell whether two label arrays of equal length split the rows into the same groups."""
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape[0] != b.shape[0]:
        return False
    n_a = len(np.unique(a))
    n_b = len(np.unique(b))
    if n_a != n_b:
        return False
    pairs = np.stack([a, b], axis=1)
    return len(np.unique(pairs, axis=0)) == n_a


def cluster_qc_factor(
    n_clusters: int, cluster_ids: np.ndarray | None, group_ids: np.ndarray | None
) -> float:
    """Small-sample cluster factor N_c/(N_c - 1).

    Applied whenever the clustering splits the sample like the panel id (no ``cluster()``, or a
    ``cluster()`` variable that matches the panel id one for one); 1 when ``cluster()`` really
    coarsens the panel.
    """
    # Stata: xtabond2.mata:562-566
    if cluster_ids is None or group_ids is None or same_partition(cluster_ids, group_ids):
        return n_clusters / (n_clusters - 1.0)
    return 1.0


def effective_obs(is_level: np.ndarray | None, n_obs: int) -> int:
    """Observation count of the ``small`` corrections: the levels rows in a system, else all."""
    # Stata: xtabond2.mata:562 (NObs counts the levels equation in system GMM)
    if is_level is not None and np.any(is_level):
        return int(np.sum(is_level))
    return n_obs


def onestep_robust_variance(
    X: np.ndarray, Z: np.ndarray, W1: np.ndarray, V1: np.ndarray, S1: np.ndarray
) -> np.ndarray:
    """One-step robust sandwich V1 (X'Z A1 S1 A1 Z'X) V1, before ``small``."""
    # Stata: xtabond2.mata:470-480
    XZ = X.T @ Z
    meat = XZ @ W1 @ S1 @ W1 @ XZ.T
    return V1 @ meat @ V1


def ar_variances(
    V: np.ndarray,
    V_robust: np.ndarray,
    *,
    small: bool,
    nonrobust_onestep: bool,
    two_step: bool,
    has_robust: bool,
    orthogonal: bool,
    n_obs_eff: int,
    k_vars: int,
    qc_cluster: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Variances the AR(l) statistic uses, the ``small`` scaling of the final step undone."""
    # Stata: xtabond2.mata:1098-1169 (_ARTests reads the variance before small)
    V = V.copy()
    V_robust = V_robust.copy()
    if not small:
        return V, V_robust
    N_obs = n_obs_eff
    if nonrobust_onestep:
        qc = N_obs / (N_obs - k_vars)
        return V / qc, V_robust / qc
    V = V / qc_cluster
    if orthogonal and not has_robust:
        qc_1step = (N_obs / (N_obs - k_vars)) * qc_cluster
        return V, V_robust * qc_1step
    qc1 = (N_obs - 1.0) / (N_obs - k_vars) if two_step else (N_obs / (N_obs - k_vars))
    return V, V_robust / (qc1 * qc_cluster)

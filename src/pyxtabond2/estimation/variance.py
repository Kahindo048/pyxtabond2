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
    X: np.ndarray,
    Z: np.ndarray,
    W1: np.ndarray,
    V1: np.ndarray,
    S1: np.ndarray,
    XZ: np.ndarray | None = None,
) -> np.ndarray:
    """One-step robust sandwich V1 (X'Z A1 S1 A1 Z'X) V1, before ``small``.

    ``XZ``: X'Z when already computed.
    """
    # Stata: xtabond2.mata:470-480
    if XZ is None:
        XZ = X.T @ Z
    meat = XZ @ W1 @ S1 @ W1 @ XZ.T
    return V1 @ meat @ V1

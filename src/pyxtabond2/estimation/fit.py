"""GMM steps on a stacked system: one-step weight, one-step and two-step estimates.

Stateless functions over arrays and :class:`~pyxtabond2.core.partition.Partition` objects; the
0.0.4 ``GMMEngine`` keeps its state and calls them. The arithmetic is that of 0.0.4, moved
without change (checked bit for bit by ``tests/api/api_baseline.py``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.gmm import accumulate_S, gmm_solve, one_step_weight, windmeijer
from ..core.hmatrix import _build_H
from ..core.partition import Partition

__all__ = [
    "Partition",
    "TwoStep",
    "accumulate_S",
    "gmm_solve",
    "initial_weight",
    "partition_of",
    "two_step",
]


def partition_of(labels: np.ndarray | None, n_rows: int) -> Partition:
    """Rows grouped by label (units or clusters), one group when there are no labels."""
    if labels is None:
        return Partition.single(n_rows)
    return Partition.from_labels(labels)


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
    H_full = None
    if system:
        assert T_span is not None, "a system needs T_span"
        H_full = _build_H(h, T_span, orthogonal)
    return one_step_weight(Z, units, H_full, t_index)


@dataclass(frozen=True)
class TwoStep:
    """Two-step estimate: moments covariance, weight, variance (plain and Windmeijer), fit."""

    S2: np.ndarray
    W2: np.ndarray
    V2: np.ndarray
    beta2: np.ndarray
    e2: np.ndarray
    V2_robust: np.ndarray


def two_step(
    X: np.ndarray,
    Z: np.ndarray,
    y: np.ndarray,
    W1: np.ndarray,
    V1: np.ndarray,
    e1: np.ndarray,
    clusters: Partition,
) -> TwoStep:
    """Two-step GMM from the one-step residuals, with the Windmeijer variance (before small).

    W2 is the Moore-Penrose inverse of S2. When instruments outnumber clusters S2 is singular
    and Mata's ``invsym`` picks another generalized inverse, so estimates can differ from Stata
    there (known deviation ``singular-S2``, fixed in E.3.3).
    """
    # Stata: xtabond2.mata:428-523
    S2 = accumulate_S(Z, e1, clusters)
    W2 = np.linalg.pinv(S2)
    V2, beta2, e2 = gmm_solve(X, Z, y, W2)
    V2_robust = windmeijer(X, Z, W1, V1, e1, S2, W2, V2, e2, clusters)
    return TwoStep(S2, W2, V2, beta2, e2, V2_robust)

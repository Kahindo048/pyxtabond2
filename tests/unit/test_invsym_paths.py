"""Mata's invsym in the coefficient step and the Wald test (deviation ``singular-V``).

A regular matrix keeps the 0.0.4 inverse to the last bit; a singular or indefinite one gets
Mata's generalised inverse, as in Stata (golden cases ``cl2_*``).
"""

from __future__ import annotations

import numpy as np

from pyxtabond2.core.gmm import gmm_solve_cross
from pyxtabond2.core.linalg import invsym
from pyxtabond2.estimation.tests import wald_test


def _cross(rng: np.random.Generator, k: int, m: int) -> tuple[np.ndarray, np.ndarray]:
    return rng.normal(size=(k, m)), rng.normal(size=(m, 1))


def test_regular_normal_matrix_keeps_pinv() -> None:
    rng = np.random.default_rng(1)
    XZ, Zy = _cross(rng, 3, 6)
    W = np.eye(6)
    V, beta = gmm_solve_cross(XZ, Zy, W)
    M = XZ @ W @ XZ.T
    expected = np.linalg.pinv((M + M.T) / 2.0)
    assert np.array_equal(V, expected)
    assert np.array_equal(beta, expected @ XZ @ W @ Zy)


def test_singular_normal_matrix_omits_coefficients() -> None:
    rng = np.random.default_rng(2)
    XZ, Zy = _cross(rng, 3, 6)
    XZ[2] = XZ[0] + XZ[1]  # third regressor collinear with the first two in the moments
    V, beta = gmm_solve_cross(XZ, Zy, np.eye(6))
    assert np.count_nonzero(np.diag(V) == 0.0) == 1
    dropped = int(np.flatnonzero(np.diag(V) == 0.0)[0])
    assert beta[dropped, 0] == 0.0
    assert np.all(V[dropped] == 0.0) and np.all(V[:, dropped] == 0.0)


def _wald(beta: np.ndarray, V: np.ndarray) -> float:
    X = np.ones((5, beta.shape[0]))  # constant last column: the slopes count, df = k - 1
    stat, _, _, _ = wald_test(beta, V, X, None, small=False, robust_or_twostep=True, n_clusters=5)
    return float(stat)


def test_wald_regular_v_unchanged() -> None:
    beta = np.array([[0.5], [-1.0], [2.0]])
    V = np.array([[2.0, 0.3, 0.1], [0.3, 1.0, 0.2], [0.1, 0.2, 0.5]])
    assert np.isclose(_wald(beta, V), (beta.T @ np.linalg.inv(V) @ beta).item(), rtol=1e-12)


def test_wald_indefinite_v_uses_invsym() -> None:
    # a Windmeijer-corrected V can be indefinite: invsym drops the negative pivot
    beta = np.array([[0.5], [-1.0], [2.0]])
    V = np.array([[2.0, 0.3, 0.1], [0.3, 1.0, 0.2], [0.1, 0.2, -0.05]])
    expected = (beta.T @ invsym(V) @ beta).item()
    assert np.isclose(_wald(beta, V), expected, rtol=1e-12)
    assert not np.isclose(expected, (beta.T @ np.linalg.pinv(V) @ beta).item())

"""Linear algebra with the semantics of Stata's Mata.

Mata's ``invsym()``, which ``xtabond2.mata`` uses for every inverse (A1, A2, V1, V2, Wald,
Diff-in-Hansen), is a sweep-operator inverse that silently turns a symmetric matrix that is
singular, or not positive semidefinite, into a *generalised* inverse: every pivot that is too
small, or negative, is dropped and its row and column of the result are set to zero. It differs
from the Moore-Penrose inverse (``numpy.linalg.pinv``) exactly when the matrix is singular, as S2
is when instruments outnumber clusters.

Taken from ``pyxtdpthresh`` (``core/linalg.py``, same author, MIT), where it was measured on
Stata 17 MP (golden results in ``tests/golden/invsym_stata.json``):

* ``invsym`` reads only the upper triangle of its argument;
* the sweep pivots on the largest remaining diagonal element, so for a singular matrix the
  dropped variable is not always the last one;
* the pivot is dropped when it is at most ``INVSYM_REL_TOL`` times the *original* diagonal
  element, at most ``INVSYM_ABS_FLOOR``, or negative.

For a well-conditioned positive definite matrix no pivot can be dropped in any order, so a
Cholesky factorisation gives the inverse directly; the explicit sweep is only needed when the
smallest eigenvalue cannot be bounded safely away from the tolerance.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve

from ..kernels.sweep import sweep

__all__ = [
    "INVSYM_ABS_FLOOR",
    "INVSYM_REL_TOL",
    "_inv_or_pinv",
    "invsym",
    "invsym_dropped",
    "moment_weight",
]

#: Relative pivot tolerance of ``invsym``: Stata drops a pivot at 8.8e-10 times the original
#: diagonal element and keeps it at 1.17e-9 times, so 1e-9 is adopted.
INVSYM_REL_TOL = 1e-9
#: Absolute pivot floor of ``invsym`` (bracketed between 10^-19.125 and 10^-19).
INVSYM_ABS_FLOOR = 9e-20


def _inv_or_pinv(S: np.ndarray) -> np.ndarray:
    """Inverse of a matrix expected to be generically full-rank, else its pseudo-inverse.

    ``np.linalg.inv`` (LU) is markedly cheaper than ``np.linalg.pinv`` (SVD) and gives the same
    result to machine precision for an invertible matrix. Only for matrices like ``S1`` (a sum
    of per-group quadratic forms Z_g'HZ_g, generically full rank), NOT for matrices that are
    structurally rank-deficient whenever instruments outnumber groups or clusters (the S of
    the two-step, robust and cluster() weights), where ``inv`` would just fail first.
    """
    # Stata: none (0.0.4 helper; Mata's invsym is :func:`invsym`)
    try:
        return np.linalg.inv(S)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(S)


# STATA-QUIRK: invsym reads only the upper triangle of its argument (measured on Stata 17).
def _upper_sym(a: np.ndarray) -> np.ndarray:
    """Symmetric matrix built from the upper triangle of ``a`` (what ``invsym`` reads)."""
    return np.asarray(np.triu(a) + np.triu(a, 1).T, dtype=np.float64)


def _pivot_floor(diag: np.ndarray) -> np.ndarray:
    """Smallest pivot kept at each position, from the original diagonal."""
    return np.maximum(INVSYM_REL_TOL * np.maximum(diag, 0.0), INVSYM_ABS_FLOOR)


def _safe_without_drop(diag: np.ndarray, trace_inv: float) -> bool:
    """Tell whether no pivot can be dropped, whatever the sweep order.

    Every pivot of a positive definite matrix is at least its smallest eigenvalue, which is at
    least ``1 / trace(inverse)``; a factor 10 absorbs rounding in the inverse.
    """
    return bool(1.0 / trace_inv > 10.0 * _pivot_floor(np.max(diag)))


def _invsym(a: np.ndarray) -> tuple[np.ndarray, int]:
    """Core of :func:`invsym`: the inverse and the number of dropped pivots."""
    # Stata: none (Mata built-in invsym, used at xtabond2.mata:412-413,465,475,580-582,598-599)
    sym = _upper_sym(a)
    n = sym.shape[0]
    if n == 0:
        return sym, 0
    if not np.all(np.isfinite(sym)):
        return np.full(sym.shape, np.nan), 0
    try:
        factor = cho_factor(sym, lower=True, check_finite=False)
    except LinAlgError:
        inv, dropped = sweep(sym, _pivot_floor(np.diag(sym)))
        return inv, int(dropped.sum())
    inv = cho_solve(factor, np.eye(n), check_finite=False)
    if _safe_without_drop(np.diag(sym), float(np.trace(inv))):
        return (inv + inv.T) / 2.0, 0
    inv, dropped = sweep(sym, _pivot_floor(np.diag(sym)))
    return inv, int(dropped.sum())


def invsym(a: np.ndarray) -> np.ndarray:
    """Inverse of a symmetric matrix with Mata's ``invsym()`` semantics.

    Only the upper triangle of ``a`` is read. Returns the inverse when ``a`` is positive
    definite, otherwise a generalised inverse whose rows and columns of dropped pivots are zero.
    """
    # Stata: none (Mata built-in invsym)
    return _invsym(np.asarray(a, dtype=np.float64))[0]


def invsym_dropped(a: np.ndarray) -> tuple[np.ndarray, int]:
    """Return :func:`invsym` together with the number of dropped pivots.

    The count equals Mata's ``diag0cnt(invsym(a))``.
    """
    # Stata: none (Mata built-in invsym and diag0cnt)
    return _invsym(np.asarray(a, dtype=np.float64))


def moment_weight(S: np.ndarray) -> np.ndarray:
    """Weight matrix from a robust moment covariance S: Mata's ``A = invsym(S)``.

    When S is singular (instruments outnumber clusters) this is Mata's generalised inverse,
    which differs from the Moore-Penrose one. When no pivot is dropped the two are the same
    inverse, and ``pinv`` is kept so that results stay those of 0.0.4 to the last bit (F.2.5
    replaces it by the Cholesky inverse).
    """
    # Stata: xtabond2.mata:465,598
    return moment_weight_dropped(S)[0]


def moment_weight_dropped(S: np.ndarray) -> tuple[np.ndarray, int]:
    """Return :func:`moment_weight` together with the number of pivots ``invsym`` dropped.

    A positive count is Mata's ``diag0cnt(A2)``: S is singular (xtabond2.mata:467).
    """
    # Stata: xtabond2.mata:465-471
    W, dropped = invsym_dropped(S)
    if dropped:
        return W, dropped
    return np.linalg.pinv(S), 0

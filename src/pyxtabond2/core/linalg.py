"""Linear algebra helpers."""

import numpy as np


def _inv_or_pinv(S: np.ndarray) -> np.ndarray:
    """
    Inverse of a matrix expected to be generically full-rank, falling back to
    the (much slower, SVD-based) Moore-Penrose pseudo-inverse if it isn't.

    ``np.linalg.inv`` (LU) is markedly cheaper than ``np.linalg.pinv`` (SVD)
    and gives the same result to machine precision for an invertible matrix.
    Only use this for matrices like ``S1`` in ``_compute_W1`` (a sum of
    per-group quadratic forms Z_g'HZ_g, generically full rank) -- NOT for
    matrices that are structurally rank-deficient whenever instruments
    outnumber groups/clusters (e.g. ``_accumulate_ZeZe`` outputs used in the
    two-step/robust/cluster() weighting matrices), where ``inv`` would just
    fail (wasting the LU attempt) before falling back to the same ``pinv``
    already used there directly.
    """
    try:
        return np.linalg.inv(S)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(S)

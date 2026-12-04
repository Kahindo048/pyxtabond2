"""GMM moment accumulation."""

import numpy as np


def _accumulate_ZeZe(Z: np.ndarray, e: np.ndarray, group_masks: list) -> np.ndarray:
    """
    Accumulate group-wise outer products Z_g' e_g e_g' Z_g.

    Uses the identity Z' e e' Z = (Z' e)(Z' e)' for numerical efficiency.
    Called internally by the engine and the high-level API.
    """
    n_instr = Z.shape[1]
    S = np.zeros((n_instr, n_instr), dtype=np.float64)
    e_flat = e.reshape(-1)
    for mask in group_masks:
        Ze = Z[mask].T @ e_flat[mask]
        S += np.outer(Ze, Ze)
    return S

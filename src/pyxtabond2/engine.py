"""
GMM estimation engine for dynamic panel models (compatibility module).

This module keeps the 0.0.4 import path working; the code lives in the
layered package (see ARCHITECTURE.md). Pure re-exports, no logic.
"""

from .core.gmm import _accumulate_ZeZe  # noqa: F401  (0.0.4 private helpers)
from .core.hmatrix import (  # noqa: F401
    _build_H,
    _build_H_diff,
    _build_H_diff_block,
    _build_H_full_system,
    _xform_matrix,
)
from .core.linalg import _inv_or_pinv  # noqa: F401
from .public.engine import GMMEngine
from .public.panel import scatter_to_grid

__all__ = [
    "GMMEngine",
    "scatter_to_grid",
]

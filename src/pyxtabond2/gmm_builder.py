"""
Construction of GMM instrument matrices (compatibility module).

This module keeps the 0.0.4 import path working; the code lives in the
layered package (see ARCHITECTURE.md). Pure re-exports, no logic.
"""

from .kernels.instruments import _HAS_NUMBA  # noqa: F401  (0.0.4 private helpers)
from .public.builder import SystemGMMBuilder, _n_cols_diff_standard  # noqa: F401
from .public.panel import PanelData, scatter_to_grid

__all__ = [
    "SystemGMMBuilder",
    "PanelData",
    "scatter_to_grid",
]

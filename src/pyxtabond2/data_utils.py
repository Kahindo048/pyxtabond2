"""
Panel data preparation for dynamic GMM estimation (compatibility module).

This module keeps the 0.0.4 import path working; the code lives in the
layered package (see ARCHITECTURE.md). Pure re-exports, no logic.
"""

from .data.transforms import (  # noqa: F401  (0.0.4 private helpers)
    _diff_group,
    _fod_group,
    _fod_group_vectorized,
    _lag_group,
)
from .kernels.reference.transforms import _fod_group_python  # noqa: F401
from .kernels.transforms import _HAS_NUMBA  # noqa: F401
from .public.panel import PanelData, scatter_to_grid

__all__ = [
    "PanelData",
    "scatter_to_grid",
]

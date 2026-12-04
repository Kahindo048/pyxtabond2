"""
High-level orchestration for PyXtabond2 (compatibility module).

This module keeps the 0.0.4 import path working; the code lives in the
layered package (see ARCHITECTURE.md). Pure re-exports, no logic.
"""

from .core.gmm import _accumulate_ZeZe  # noqa: F401  (0.0.4 private helper)
from .public.builder import SystemGMMBuilder
from .public.diff_sargan import compute_diff_sargan_tests
from .public.engine import GMMEngine
from .public.estimator import PyXtabond2, normalize_gmm_styles, normalize_iv_styles
from .public.panel import PanelData, scatter_to_grid
from .public.results import PyXtabond2Results

__all__ = [
    "PyXtabond2",
    "PyXtabond2Results",
    "PanelData",
    "SystemGMMBuilder",
    "GMMEngine",
    "compute_diff_sargan_tests",
    "normalize_gmm_styles",
    "normalize_iv_styles",
    "scatter_to_grid",
]

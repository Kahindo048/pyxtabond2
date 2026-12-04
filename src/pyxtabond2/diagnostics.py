"""
Difference-in-Sargan/Hansen instrument-exogeneity tests (compatibility module).

This module keeps the 0.0.4 import path working; the code lives in the
layered package (see ARCHITECTURE.md). Pure re-exports, no logic.
"""

from .core.gmm import _accumulate_ZeZe  # noqa: F401  (0.0.4 private helper)
from .public.diff_sargan import compute_diff_sargan_tests
from .public.engine import GMMEngine

__all__ = [
    "compute_diff_sargan_tests",
    "GMMEngine",
]

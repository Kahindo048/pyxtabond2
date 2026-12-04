"""
Per-group instrument specifications (GMMStyle, IVStyle) (compatibility module).

This module keeps the 0.0.4 import path working; the code lives in the
layered package (see ARCHITECTURE.md). Pure re-exports, no logic.
"""

from .instruments.styles import (
    _VALID_EQUATIONS,  # noqa: F401  (0.0.4 private constant)
    GMMStyle,
    IVStyle,
    normalize_gmm_styles,
    normalize_iv_styles,
)

__all__ = [
    "GMMStyle",
    "IVStyle",
    "normalize_gmm_styles",
    "normalize_iv_styles",
]

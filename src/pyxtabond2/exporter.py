"""
Publication-ready comparison tables (GMMStargazer) (compatibility module).

This module keeps the 0.0.4 import path working; the code lives in the
layered package (see ARCHITECTURE.md). Pure re-exports, no logic.
"""

from .reporting.stargazer import GMMStargazer, _escape_latex  # noqa: F401

__all__ = [
    "GMMStargazer",
]

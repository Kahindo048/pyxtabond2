"""
Bundled example datasets (compatibility module).

This module keeps the 0.0.4 import path working; the code lives in the
layered package (see ARCHITECTURE.md). Pure re-exports, no logic.
"""

from .data.io import list_datasets, load_dataset

__all__ = [
    "list_datasets",
    "load_dataset",
]

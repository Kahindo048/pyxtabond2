"""
PyXtabond2 — Dynamic panel GMM estimation for Python.

This package replicates the core econometric functionality of Stata's
``xtabond2`` (Roodman, 2009), including:

* Difference and System GMM (Arellano-Bond / Blundell-Bond)
* Two-step estimation with Windmeijer (2005) finite-sample correction
* Forward orthogonal deviations (Arellano & Bover, 1995)
* Collapsed instruments and per-group instrument options (``GMMStyle``/``IVStyle``)
* Choice of the lag orders by Andrews and Lu's (2001) criteria (:func:`select_lags`)
* Publication-ready tables via :class:`~pyxtabond2.exporter.GMMStargazer`

References
----------
.. [1] Roodman, D. (2009). How to do xtabond2. *Stata Journal*, 9(1), 86-136.
.. [2] Windmeijer, F. (2005). A finite sample correction for the variance
       of linear efficient two-step GMM estimators. *Journal of Econometrics*,
       126(1), 25-51.
.. [3] Arellano, M., & Bover, O. (1995). Another look at the instrumental
       variable estimation of error-components models. *Journal of Econometrics*,
       68(1), 29-51.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from ._version import __version__

__author__ = "Frederick Kahindo"

__all__ = [
    "PyXtabond2",
    "PyXtabond2Results",
    "LagSelectionResult",
    "select_lags",
    "PanelData",
    "GMMStargazer",
    "GMMStyle",
    "IVStyle",
    "load_dataset",
    "list_datasets",
    "__version__",
]

# Public names are loaded on first use (PEP 562): ``import pyxtabond2`` stays
# light and loads neither Numba nor SciPy until they are needed.
_LAZY_NAMES = {
    "PyXtabond2": "pyxtabond2.public.estimator",
    "PyXtabond2Results": "pyxtabond2.public.results",
    "LagSelectionResult": "pyxtabond2.public.results",
    "select_lags": "pyxtabond2.public.select_lags",
    "PanelData": "pyxtabond2.public.panel",
    "GMMStargazer": "pyxtabond2.reporting.stargazer",
    "GMMStyle": "pyxtabond2.instruments.styles",
    "IVStyle": "pyxtabond2.instruments.styles",
    "load_dataset": "pyxtabond2.data.io",
    "list_datasets": "pyxtabond2.data.io",
}

# 0.0.4 imported every submodule eagerly, so ``pyxtabond2.engine`` worked
# after a bare ``import pyxtabond2``; keep that working.
_SUBMODULES = frozenset(
    {
        "data_utils",
        "diagnostics",
        "engine",
        "estimator",
        "exporter",
        "gmm_builder",
        "load_data",
        "results",
        "specs",
    }
)


def __getattr__(name: str) -> Any:
    if name in _LAZY_NAMES:
        value = getattr(importlib.import_module(_LAZY_NAMES[name]), name)
        globals()[name] = value
        return value
    if name in _SUBMODULES:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | _SUBMODULES)


if TYPE_CHECKING:
    from .data.io import list_datasets, load_dataset
    from .instruments.styles import GMMStyle, IVStyle
    from .public.estimator import PyXtabond2
    from .public.panel import PanelData
    from .public.results import LagSelectionResult, PyXtabond2Results
    from .public.select_lags import select_lags
    from .reporting.stargazer import GMMStargazer

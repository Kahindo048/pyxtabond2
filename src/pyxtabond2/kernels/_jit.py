"""Common settings of the Numba kernels (ARCHITECTURE.md, rule 5; plan point A.3.1).

Every kernel is compiled with the same options:

* on-disk cache (the compilation cost is paid once per machine);
* ``nogil`` (a kernel can run in a thread while Python code runs in another);
* no ``fastmath``: agreement with Stata to four decimals matters more than the last few percent
  of speed, and reassociated sums would change the results bit for bit;
* NumPy error semantics: a division by zero gives ``inf`` or ``nan`` as in Mata instead of
  raising.

The callers (layers 2 and up) pass ``float64`` arrays and ``int64`` integers, so that each kernel
compiles one signature only.

This module and the rest of ``kernels/`` are the only places that import Numba (import-linter
contract ``numba-in-kernels``). Numba is a required dependency: there is no silent pure-Python
fallback (plan point A.3.3); the pure NumPy versions in ``kernels/reference/`` serve the
equivalence tests, also run with ``NUMBA_DISABLE_JIT=1``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numba

#: Decorator for a serial kernel.
njit: Callable[..., Any] = numba.njit(cache=True, nogil=True, fastmath=False, error_model="numpy")
#: Decorator for a kernel that uses ``prange`` over independent iterations.
pjit: Callable[..., Any] = numba.njit(
    cache=True, nogil=True, fastmath=False, error_model="numpy", parallel=True
)
#: Parallel range, to be used inside a :data:`pjit` kernel.
prange = numba.prange

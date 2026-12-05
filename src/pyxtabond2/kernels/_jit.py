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

import os
from collections.abc import Callable
from typing import Any

# OpenMP threads that wait for work sleep instead of spinning (plan point F.4.1). Numba's
# default threading layer is OpenMP; after each parallel kernel its threads otherwise spin for
# a while, taking the cores from the Python thread and from BLAS: measured on 4 cores and 8
# threads, a fit of N = 200 took 27-40 ms instead of 15-17 ms, N = 5 000 (T = 10, collapse)
# 0.32 s instead of 0.18 s, with no loss on the largest fits. ``setdefault``: a value set by the
# user wins; it applies from the first parallel kernel, when Numba starts its OpenMP runtime.
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import numba  # noqa: E402

#: Decorator for a serial kernel.
njit: Callable[..., Any] = numba.njit(cache=True, nogil=True, fastmath=False, error_model="numpy")
#: Decorator for a kernel that uses ``prange`` over independent iterations.
pjit: Callable[..., Any] = numba.njit(
    cache=True, nogil=True, fastmath=False, error_model="numpy", parallel=True
)
#: Parallel range, to be used inside a :data:`pjit` kernel.
prange = numba.prange


def concurrent_calls_safe() -> bool:
    """Whether parallel kernels may be called from several Python threads at once.

    Numba's ``omp`` and ``tbb`` threading layers allow it; ``workqueue`` (Numba's fallback
    when neither OpenMP nor TBB is available) does not. Known only once a parallel kernel has
    run: before that, and with ``NUMBA_DISABLE_JIT=1``, the answer is False.
    """
    try:
        return numba.threading_layer() in ("omp", "tbb")
    except ValueError:
        return False

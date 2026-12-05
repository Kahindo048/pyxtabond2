"""Known and explained deviations of the current code from Stata (plan point D.2.6).

Found by the first full comparison (4 December 2026, 69 cases, ``xtabond2`` 3.7.2). Each is a
defect of the 0.0.4 code inherited unchanged, root-caused against ``xtabond2.mata``; they are
corrected in block E (stateless estimation), where the golden tests of these cases switch from
``xfail`` to passing (``strict=True``: a fix that makes one pass must remove it from here).

Corrected on 5 December 2026 (E.3.4), and removed from here: ``small-ar`` (the AR tests read the
variance before the ``small`` factor), ``small-onestep`` (difference-in-Sargan with sigma^2
before it), ``h1-diffsargan`` (the full statistic is the reported Sargan), ``cluster-small-S``
and ``cluster-small-onestep`` (with ``small`` and ``cluster()``, N_c/(N_c-1) multiplies each
cluster's term of S and of the Windmeijer D, and V only gets (N-1)/(N-k)), ``singular-S2`` (the
weight is Mata's ``invsym(S)`` when S is singular), ``fod-lag`` (the forward orthogonal deviation
of period t is the transformed equation's row t+1 of the calendar grid, gap or not, averaging the
later complete periods only), ``groups-diffsargan`` (one test per gmm()/iv() option, plus the
levels instruments, over Mata's column windows: an uncollapsed system gmm() option budgets one
column per variable more than it writes, which shifts the windows of the options after it).

Found on 5 December 2026 by the limit cases of H.1.2 (two clusters, far fewer than the
instruments) and corrected the same day: ``singular-V`` (Mata inverts X'Z A Z'X and the Wald
test's V with ``invsym``, which zeroes the pivots of a singular or indefinite matrix: the
coefficients Stata reports as omitted are 0, the Wald statistic is b' invsym(V) b and the
difference-in-Hansen degrees of freedom are net of ``diag0cnt(V2)``).

No deviation is known any more; the structure stays for the next comparisons.

``FAMILIES`` explains each family once; ``KNOWN`` maps each case to its family.
"""

from __future__ import annotations

FAMILIES: dict[str, str] = {}

_BY_FAMILY: dict[str, tuple[str, ...]] = {}

KNOWN: dict[str, str] = {
    tag: f"{family}: {FAMILIES[family]}" for family, tags in _BY_FAMILY.items() for tag in tags
}

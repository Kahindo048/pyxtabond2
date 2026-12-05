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
weight is Mata's ``invsym(S)`` when S is singular).

``FAMILIES`` explains each family once; ``KNOWN`` maps each case to its family.
"""

from __future__ import annotations

FAMILIES: dict[str, str] = {
    "fod-lag": (
        "orthogonal: Stata stores the forward orthogonal deviation of period t in row t+1 "
        "(xtabond2.mata:1409, X2[_it + forward]), so its gmm() lag(a b) counts from t+1; "
        "Python counts from t. Python lag (a-1, b-1) gives exactly Stata's lag(a b) "
        "(checked on p_dfod2r: b, V, j, Sargan, Hansen identical)."
    ),
    "groups-diffsargan": (
        "several gmm()/iv() groups: Stata tests every group whose removal keeps the model "
        "identified, iv groups separately, and counts only the levels-equation gmm columns "
        "in 'GMM instruments for levels' (:585-611); Python merges the iv groups, counts "
        "iv(eq(level)) among the levels instruments and skips the gmm groups."
    ),
}

_BY_FAMILY: dict[str, tuple[str, ...]] = {
    "fod-lag": (
        "p_dfod2r",
        "p_sfod1",
        "p_sfod2rs",
        "u_dfod2r",
        "u_sfod1",
        "u_sfod2rs",
        "ab_s2rcfod",
    ),  # fmt: skip
    "groups-diffsargan": ("p_sgroups", "u_sgroups", "v4_groups"),
}

KNOWN: dict[str, str] = {
    tag: f"{family}: {FAMILIES[family]}" for family, tags in _BY_FAMILY.items() for tag in tags
}

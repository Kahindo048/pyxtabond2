"""Known and explained deviations of the current code from Stata (plan point D.2.6).

Found by the first full comparison (4 December 2026, 69 cases, ``xtabond2`` 3.7.2). Each is a
defect of the 0.0.4 code inherited unchanged, root-caused against ``xtabond2.mata``; they are
corrected in block E (stateless estimation), where the golden tests of these cases switch from
``xfail`` to passing (``strict=True``: a fix that makes one pass must remove it from here).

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
    "small-ar": (
        "small: the AR tests use the variances before the small-sample factor "
        "(xtabond2.mata:549-563: V is rescaled, *pV and m2VZXA are not; :614 passes pV). "
        "Python rescales and then divides the factor back out in compute_ar, which does not "
        "land on the same matrices (V2 divided by a cluster factor it never had)."
    ),
    "small-onestep": (
        "small, one-step non-robust: Stata computes Sargan and the difference-in-Sargan "
        "S = H*sig2 with sig2 before the small factor (:417-431), and the AR tests with "
        "H*sig2 after it (:565, :1111) but V1 before it (:419); Python uses one sig2 for all."
    ),
    "h1-diffsargan": (
        "h(1) difference GMM: the unrestricted statistic agrees, but the difference uses "
        "another full statistic than the reported Sargan (Stata: sargan - unrestricted, "
        "xtabond2.mata:603)."
    ),
    "groups-diffsargan": (
        "several gmm()/iv() groups: Stata tests every group whose removal keeps the model "
        "identified, iv groups separately, and counts only the levels-equation gmm columns "
        "in 'GMM instruments for levels' (:585-611); Python merges the iv groups, counts "
        "iv(eq(level)) among the levels instruments and skips the gmm groups."
    ),
    "cluster-small-S": (
        "small with cluster(): Stata multiplies each cluster's contribution to S by "
        "N_c/(N_c-1) (xtabond2.mata:438, :447, :499, :508), which rescales Hansen, the "
        "difference-in-Hansen and the AR tests; Python leaves S unscaled (b and V agree)."
    ),
    "cluster-small-onestep": (
        "small, one-step robust, cluster() coarser than the panel: V misses the N_c/(N_c-1) "
        "factor of :438 (Python V = Stata V x (N_c-1)/N_c exactly); the Hansen test also "
        "meets the singular S (20 clusters, 90 instruments): pinv against Mata's invsym."
    ),
    "singular-S2": (
        "two-step with cluster() coarser than the panel (20 clusters, 90 instruments): S2 has "
        "rank <= 20, and NumPy's pinv and Mata's invsym are different generalised inverses, so "
        "b differs (known since 0.0.4, former stata_validation case 5; F.2.5 brings invsym)."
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
    "small-ar": (
        "p_d2rs",
        "p_s1rs",
        "p_s2rsc",
        "u_d2rs",
        "u_s2rsc",
        "ab_s2rs",
        "v6_s1rs",
        "v9a_s2rs",
    ),  # fmt: skip
    "small-onestep": ("p_d1s", "u_d1s"),
    "h1-diffsargan": ("p_dh1", "u_dh1"),
    "groups-diffsargan": ("p_sgroups", "u_sgroups", "v4_groups"),
    "cluster-small-S": ("p_sclid", "u_sclid"),
    "cluster-small-onestep": ("p_sclreg1", "u_sclreg1"),
    "singular-S2": ("v5_clreg",),
}

KNOWN: dict[str, str] = {
    tag: f"{family}: {FAMILIES[family]}" for family, tags in _BY_FAMILY.items() for tag in tags
}

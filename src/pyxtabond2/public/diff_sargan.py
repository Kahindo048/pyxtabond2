"""
Difference-in-Sargan/Hansen instrument-exogeneity tests.

Re-estimates the model excluding one instrument subset at a time (e.g. the
System GMM "instruments for levels", or a standard ``iv()`` block) and
compares its overidentification statistic to the full-instrument-set
statistic, following Stata's ``xtabond2`` (Roodman, 2009). The computation is
:func:`pyxtabond2.estimation.diff_sargan.diff_in_hansen`.
"""

from ..estimation.diff_sargan import diff_in_hansen


def compute_diff_sargan_tests(engine, *, model_type, iv_vars, twostep, robust, small, orthogonal,
                               stat_full_c, df_full_c, h=3):
    """
    Run the Diff-in-Sargan/Hansen tests for the "GMM instruments for levels"
    (System GMM only) and "iv(...)" instrument groups.

    Parameters
    ----------
    engine : GMMEngine
        The fitted engine for the full instrument set.
    stat_full_c : float
        Overidentification statistic (Sargan or Hansen, as applicable) for
        the full instrument set.
    df_full_c : int
        Its degrees of freedom (n_instruments - k_vars).

    Returns
    -------
    list of dict
        One entry per tested instrument group, with keys ``name``,
        ``stat_rest``, ``df_rest``, ``p_rest``, ``diff_stat``, ``diff_df``,
        ``diff_p``.
    """
    del small  # the refits never read it (0.0.4 passed it to an engine that did not use it)
    return diff_in_hansen(
        engine._as_fit(),
        system=model_type == 'system', iv_vars=list(iv_vars or []),
        twostep=twostep, robust=robust, h=h, orthogonal=orthogonal,
        stat_full=stat_full_c, df_full=df_full_c,
    )

"""
Choosing the lag orders of a dynamic panel GMM model with ``select_lags``.

Every combination of the lag orders tried is estimated on one common sample, with the same
instruments, and ranked by the moment and model selection criteria of Andrews and Lu (2001):
MMSC-BIC (the default, consistent), -HQIC and -AIC. A sequential general-to-specific rule is
reported too. The chosen model is then re-estimated on its full sample.

Run from the repository root: ``python examples/02_lag_selection.py``.
"""

from pyxtabond2 import PyXtabond2, load_dataset, select_lags

MODEL = {
    "id_col": "Country",
    "time_col": "Year",
    "dep_var": "Growth",
    "x_vars": ["Labor"],  # in every candidate
    "gmm_vars": ["Growth", "Capital"],
    "iv_vars": ["Labor"],
    "model_type": "system",
    "twostep": True,
    "robust": True,
    "collapse": True,
}


def main():
    df = load_dataset("df_panel.csv")

    # 1. Lags 1 to 3 of Growth, lags 0 to 2 of Capital: 9 candidates.
    sel = select_lags(df, lags={"Growth": range(1, 4), "Capital": range(0, 3)}, **MODEL)
    sel.summary()
    print("Chosen by MMSC-BIC:", sel.selected)
    print("Chosen by each rule:", sel.choices)

    # 2. The chosen model, on its full sample, with every diagnostic.
    best = sel.best_model()
    best.summary()
    # ...which is the model one would write by hand:
    by_hand = PyXtabond2(df, **{**MODEL, "x_vars": sel.selected_regressors}).fit()
    assert (by_hand.beta == best.beta).all()

    # 3. The same choice from a model already specified.
    model = PyXtabond2(df, **MODEL)
    sel_from_model = model.select_lags({"Growth": 3, "Capital": 2})  # an integer m: orders 0..m
    print(sel_from_model)

    # 4. Choose the number of instrumenting lags too, and exclude the candidates whose AR(2)
    #    test rejects at 5% (require=("ar2", "hansen") would also exclude a rejecting J test;
    #    when every candidate is excluded, no rule but the sequential one chooses).
    sel_iv = select_lags(
        df,
        lags={"Growth": range(1, 4), "Capital": range(0, 3)},
        instrument_lags=[2, 3, None],  # None: every available lag
        require=("ar2",),
        **MODEL,
    )
    sel_iv.summary()
    print("GMM-style groups chosen:", sel_iv.selected_gmm)

    # 5. LaTeX table, and a plot of the criteria if matplotlib is installed.
    print(sel.to_latex())
    try:
        ax = sel.plot()
        ax.figure.savefig("lag_selection.png", dpi=150, bbox_inches="tight")
        print("Plot written to lag_selection.png")
    except ImportError:
        print("matplotlib is not installed: pip install 'pyxtabond2[plot]' for sel.plot().")


if __name__ == "__main__":
    main()

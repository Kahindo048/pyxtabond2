# PyXtabond2: Dynamic Panel Data Estimation in Python

`pyxtabond2` is a Python package for estimating dynamic panel data models using the Generalized Method of Moments (GMM). It replicates the matrix algebra, options, and diagnostics of Stata's `xtabond2` (David Roodman).

Ideal for applied econometrics and macroeconomic research, this package bridges the gap between Python's data science ecosystem and dynamic panel methodologies.

📖 **Full documentation**: [`docs/latex/user_manual.pdf`](https://github.com/Kahindo048/pyxtabond2/blob/main/docs/latex/user_manual.pdf) (every option, Stata mapping, diagnostics) and [`docs/latex/methodological_note.pdf`](https://github.com/Kahindo048/pyxtabond2/blob/main/docs/latex/methodological_note.pdf) (full econometric derivations and validation record).

---
## 🌟 Key Features

* **Difference GMM (Arellano-Bond 1991)** and **System GMM (Blundell-Bond 1998)**, one-step and two-step, with all four robust/non-robust combinations Stata supports.
* **Windmeijer (2005) correction:** exact finite-sample correction for two-step robust standard errors.
* **Forward Orthogonal Deviations (FOD):** Arellano-Bover (1995) transformation, maximizing sample size in unbalanced panels with gaps.
* **Instrument collapsing** and **per-variable-group instrument suboptions** (`lag()`, `collapse`, `eq()` via `GMMStyle`/`IVStyle`) to control instrument proliferation.
* **Generalized `h()`, `artests()`, `arlevels`, and `cluster()`** options, matching `xtabond2.mata`.
* **Comprehensive diagnostics:** Arellano-Bond AR(ℓ) tests, Sargan/Hansen J-tests, and Difference-in-Sargan/Hansen tests for instrument exogeneity.
* **Direct export:** publication-ready tables to LaTeX or Microsoft Word, including multi-model comparison tables (`GMMStargazer`).

---
## 📦 Installation

```bash
pip install pyxtabond2
```

For Word export:

```bash
pip install "pyxtabond2[export]"
```

Development install from source:

```bash
git clone https://github.com/Kahindo048/pyxtabond2.git
cd pyxtabond2
pip install -e ".[dev,export]"
```

## 🚀 Quick Start

`pyxtabond2` comes with integrated example datasets so you can start experimenting immediately.

```python
from pyxtabond2 import PanelData, PyXtabond2, load_dataset

# 1. Loading the data
df = load_dataset('df_panel.csv')

# 2. Data preparation
panel = PanelData(df, id_col='Country', time_col='Year')
panel.data['L1_Growth'] = panel.get_lag('Growth', 1)
df_ready = panel.data.reset_index()

modele = PyXtabond2(df_ready,
                    id_col='Country',       # Group identifier (country, firm)
                    time_col='Year',        # Time identifier
                    dep_var='Growth',       # Dependent variable
                    x_vars=['L1_Growth', 'Capital', 'Labor', 'Wage', 'Investment'],
                    gmm_vars=['Growth', 'Capital'],  # Arellano-Bond instruments
                    iv_vars=['Ide'],                 # Standard IV instruments
                    model_type='system', twostep=True, robust=True, small=True)

# 3. Estimation
result = modele.fit()
result.summary()

# 4. Export results for publication
result.to_latex("gmm_results.tex", full_output=False)
result.to_word("gmm_results.docx", full_output=False)
```

See `examples/examples.py` for a full workflow with four specifications and comparative export, and the User Manual for the complete option reference.

## Performance

`pyxtabond2` vectorizes the panel transforms, instrument construction, and GMM engine with NumPy/Numba. Always prefer `collapse=True` for simulation-heavy designs (see the User Manual's performance notes for parallelization guidance).

## Known limitations

Weights (`pweight`/`aweight`/`fweight`) and Stata's multi-way `cluster(var1 var2)` are not implemented; a few narrow numerical edge cases (documented in the Methodological Note) can diverge from Stata. See the User Manual's "Known Limitations" section for the complete, current list.

---
## 📖 References & Methodology

This package implements the algorithms and corrections outlined in the following seminal papers (see `docs/latex/methodological_note.pdf` for the complete bibliography and full derivations):

Arellano, M., & Bond, S. (1991). Some tests of specification for panel data: Monte Carlo evidence and an application to employment equations. *The Review of Economic Studies*.

Arellano, M., & Bover, O. (1995). Another look at the instrumental variable estimation of error-components models. *Journal of Econometrics*.

Blundell, R., & Bond, S. (1998). Initial conditions and moment restrictions in dynamic panel data models. *Journal of Econometrics*.

Windmeijer, F. (2005). A finite sample correction for the variance of linear efficient two-step GMM estimators. *Journal of Econometrics*.

Roodman, D. (2009). How to do xtabond2: An introduction to difference and system GMM in Stata. *The Stata Journal*.

---
## 🤝 Contributing
Contributions, issues, and feature requests are welcome! Feel free to check the issues page on the GitHub repository.

## License

MIT License. See `LICENSE`.

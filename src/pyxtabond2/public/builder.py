"""
Construction of GMM instrument matrices (block-diagonal Z).

Generates Arellano-Bond style lag instruments and standard IV columns for
difference and system GMM, including collapsed specifications.
"""


import numpy as np

from ..data.panel import numeric_columns
from ..instruments.builder import gmm_instruments, iv_instruments, missing_fod_error
from ..instruments.builder import n_cols_diff_standard as _n_cols_diff_standard  # noqa: F401  (0.0.4 name)
from .panel import PanelData


class SystemGMMBuilder:
    """
    Builder for the GMM instrument matrix (the Z matrix).
    
    This class handles the complex task of generating the block-diagonal (staircase) 
    instrument matrices for dynamic panel data models. It accurately replicates the 
    matrix creation logic found in the Mata source code of Stata's 'xtabond2'.

    Parameters
    ----------
    panel : PanelData
        An instance of the PanelData class containing the cleaned, sorted, 
        and MultiIndexed panel dataset.
    """
    
    def __init__(self, panel: PanelData):
        self.panel = panel
        self._layout = panel._layout
        self.t_min = self._layout.t_min
        self.t_max = self.t_min + self._layout.T_span - 1
        self.T_span = self._layout.T_span
        self._time_offsets = self._layout.time
        self._group_slices = panel._group_slices
        self._column_arrays = numeric_columns(panel.data)

    def build_system_instruments(self, var_name: str, lag_limits_diff: tuple = (2, None), collapse: bool = False) -> np.ndarray:
        """
        Builds "Arellano-Bond" style GMM instruments for a System GMM model.
        
        This method generates lagged instruments in levels for the differenced equation, 
        and lagged differenced instruments for the levels equation. It effectively 
        creates the classic block-diagonal instrument matrix.

        Parameters
        ----------
        var_name : str
            The name of the endogenous or predetermined variable (e.g., 'lagged_y').
        lag_limits_diff : tuple, optional
            A tuple `(min_lag, max_lag)` specifying which lags to use as instruments 
            for the differenced equation. Default is (2, None), meaning lag 2 to the maximum available.
        collapse : bool, optional
            If True, "collapses" the instrument matrix. Instead of creating a new column 
            for each time period and lag, it creates one column per lag distance. This is 
            highly recommended to avoid instrument proliferation (the "too many instruments" problem).
            Default is False.

        Returns
        -------
        np.ndarray
            The stacked Z_gmm matrix (2*T rows x varying instrument columns) for all groups.

        Examples
        --------
        >>> builder = SystemGMMBuilder(panel_data)
        >>> # Standard expanding instrument matrix (lags 2 to end)
        >>> Z_gmm_std = builder.build_system_instruments('gdp', lag_limits_diff=(2, None))
        >>> # Collapsed instrument matrix to save degrees of freedom
        >>> Z_gmm_collapsed = builder.build_system_instruments('gdp', lag_limits_diff=(2, 4), collapse=True)
        """
        return gmm_instruments(
            self._layout,
            self._column_arrays[var_name],
            self._column_arrays.get(f"D_{var_name}"),
            lag_limits_diff,
            collapse,
        )

    def build_iv_instruments(self, var_name: str, include_in_diff: bool = True, include_in_level: bool = True, orthogonal: bool = False) -> np.ndarray:
        """
        Builds standard Instrumental Variable (IV) matrices for strictly exogenous regressors.
        
        Unlike Arellano-Bond instruments, standard IVs typically instrument themselves. 
        This method formats the exogenous variables correctly for the stacked System GMM equations.

        Parameters
        ----------
        var_name : str
            The name of the exogenous variable (use '_cons' for the intercept).
        include_in_diff : bool, optional
            Whether to include the instrument in the transformed (Differenced/FOD) equation. Default is True.
        include_in_level : bool, optional
            Whether to include the instrument in the level equation. Default is True.
        orthogonal : bool, optional
            If True, adapts the transformation to use Forward Orthogonal Deviations (FOD). Default is False.

        Returns
        -------
        np.ndarray
            The stacked Z_iv matrix for all groups.

        Raises
        ------
        ValueError
            If the instrument is not included in either the difference or level equation, or if 
            the required FOD transformation has not been pre-calculated.

        Examples
        --------
        >>> builder = SystemGMMBuilder(panel_data)
        >>> # Standard IV for an exogenous control variable
        >>> Z_iv_control = builder.build_iv_instruments('inflation', include_in_diff=True, include_in_level=True)
        >>> # IV for the constant term (only applicable to the levels equation in System GMM)
        >>> Z_iv_cons = builder.build_iv_instruments('_cons', include_in_diff=False, include_in_level=True)
        """
        if not (include_in_diff or include_in_level):
            raise ValueError("The instrument must be included in at least one equation (diff or level).")
        diff_col = f"FOD_{var_name}" if orthogonal else f"D_{var_name}"
        transformed = self._column_arrays.get(diff_col)
        is_cons = var_name == "_cons"
        if include_in_diff and not is_cons and transformed is None and orthogonal and self._layout.n_units:
            raise missing_fod_error(var_name)
        return iv_instruments(
            self._layout,
            None if is_cons else self._column_arrays[var_name],
            transformed,
            include_in_diff=include_in_diff,
            include_in_level=include_in_level,
        )

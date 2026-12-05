"""
Panel data preparation for dynamic GMM estimation.

:class:`PanelData` replicates Stata's ``tsset`` logic: sorting, indexing, and
within-group temporal operators (lags, first differences, forward orthogonal
deviations). Heavy operators use vectorized NumPy and Numba where appropriate.
"""


import pandas as pd
import numpy as np

from .._errors import warn_user
from ..data.checks import check_integer_periods, check_panel_columns, repeated_periods
from ..data.panel import Panel
from ..data.transforms import _diff_group, _fod_group, _lag_group  # noqa: F401 (0.0.4 paths)
from ..data.transforms import scatter_to_grid  # noqa: F401  (re-exported, 0.0.4 path)


class PanelData:
    """
    A foundational class to manage and structure panel data for dynamic GMM estimation.
    
    This class replicates the core functionality of Stata's `tsset` command, ensuring 
    that data is properly sorted, indexed, and that temporal operations (like lags and 
    differences) strictly respect group boundaries.

    Parameters
    ----------
    df : pd.DataFrame
        The raw DataFrame containing the panel data.
    id_col : str
        The name of the column containing the cross-sectional group identifiers (e.g., 'country_id', 'firm_id').
    time_col : str
        The name of the column containing the time variable (e.g., 'year', 'quarter').

    Attributes
    ----------
    data : pd.DataFrame
        The cleaned, sorted, and MultiIndexed DataFrame ready for temporal operations.

    Raises
    ------
    ValueError
        If the DataFrame is empty after dropping missing identifiers or time periods.

    Examples
    --------
    >>> import pandas as pd
    >>> from pyxtabond2.core.data_utils import PanelData
    >>> df = pd.DataFrame({
    ...     'id': [1, 1, 1, 2, 2, 2], 
    ...     'year': [2000, 2001, 2002, 2000, 2001, 2002], 
    ...     'gdp': [5.5, 5.8, 6.1, 3.2, 3.1, 3.4]
    ... })
    >>> panel = PanelData(df, id_col='id', time_col='year')
    >>> print(panel.data.index.names)
    ['id', 'year']
    """

    _group_slices_cache: list[slice] | None
    
    def __init__(self, df: pd.DataFrame, id_col: str, time_col: str):
        self.id_col = id_col
        self.time_col = time_col

        # Track each row's original position through sort/dropna/reindex so a
        # later value-only mutated copy of the same dataframe can be rebuilt
        # via rebuild_fast() without repeating this pandas processing.
        check_panel_columns(df, id_col, time_col)
        df = df.copy()
        df['__pyxtabond2_pos__'] = np.arange(len(df))

        # Sort values strictly by group and time to prevent cross-contamination of lags
        df = df.sort_values(by=[self.id_col, self.time_col])

        # Clean data: Equivalent to Stata's "count if `t' >= ."
        # Drops rows where the identifier or the time variable is missing
        initial_obs = len(df)
        df_clean = df.dropna(subset=[self.time_col, self.id_col]).copy()

        if len(df_clean) == 0:
            raise ValueError("No valid observations remain after filtering missing IDs and time periods.")
        elif len(df_clean) < initial_obs:
            print(f"Warning: {initial_obs - len(df_clean)} observations were dropped due to missing ID or time values.")
        check_integer_periods(df_clean[self.time_col], self.time_col)

        # Create the MultiIndex (equivalent to 'tsset') and enforce strict sorting
        df_clean = df_clean.set_index([self.id_col, self.time_col]).sort_index(level=[0, 1])
        repeated = repeated_periods(df_clean.index)
        if repeated is not None:
            warn_user(repeated)

        self._sort_perm = df_clean.pop('__pyxtabond2_pos__').to_numpy()
        self.data = df_clean
        self._init_group_slices()

    def __repr__(self) -> str:
        n_groups = self.data.index.get_level_values(self.id_col).nunique()
        times = self.data.index.get_level_values(self.time_col)
        t_min, t_max = times.min(), times.max()
        n_obs = len(self.data)
        max_obs = n_groups * (t_max - t_min + 1) if n_groups else 0
        balance = "balanced" if n_obs == max_obs else f"unbalanced, {n_obs}/{max_obs} obs"
        return (f"<PanelData: {n_obs} obs, {n_groups} groups on '{self.id_col}', "
                f"{self.data.shape[1]} variables, '{self.time_col}' in "
                f"[{t_min}, {t_max}] ({balance})>")

    __str__ = __repr__

    def summary(self) -> None:
        """
        Print a structural summary of the panel: group balance, per-group
        observation counts, and the variables currently available.

        Complements ``__repr__`` (one line, shown by ``print(panel)``) with
        the fuller picture needed to sanity-check a panel before fitting
        (e.g. spotting an unexpectedly unbalanced panel, or a group with
        very few observations).

        Examples
        --------
        >>> panel = PanelData(df, id_col='id', time_col='year')
        >>> panel.summary()
        """
        n_groups = self.data.index.get_level_values(self.id_col).nunique()
        times = self.data.index.get_level_values(self.time_col)
        t_min, t_max = times.min(), times.max()
        n_obs = len(self.data)
        obs_per_group = self.data.groupby(level=0, sort=False).size()
        full_length = (t_max - t_min + 1)
        is_balanced = obs_per_group.nunique() == 1 and obs_per_group.iloc[0] == full_length

        lines = [
            "=" * 60,
            "PanelData summary",
            "=" * 60,
            f"Panel id        : {self.id_col} ({n_groups} groups)",
            f"Time variable   : {self.time_col} ({t_min} to {t_max})",
            f"Observations    : {n_obs}",
            f"Obs. per group  : min={obs_per_group.min()}, "
            f"max={obs_per_group.max()}, mean={obs_per_group.mean():.2f}",
            f"Balanced        : {'Yes' if is_balanced else 'No'}",
            f"Variables ({self.data.shape[1]}): {', '.join(self.data.columns)}",
            "=" * 60,
        ]
        print("\n".join(lines))

    @classmethod
    def rebuild_fast(cls, reference: "PanelData", df_new: pd.DataFrame) -> "PanelData":
        """
        Rebuild for ``df_new``, reusing the row selection/sort order and
        group slices already computed for ``reference`` instead of repeating
        the ``sort_values``/``dropna``/``groupby`` cost.

        Only valid when ``df_new`` has the same length and row order as the
        dataframe ``reference`` was built from, with identical ``id_col``/
        ``time_col`` values (i.e. only *other* columns were mutated) -- the
        case of repeated fits on one panel layout, where the panel structure
        never changes, only variable values do.
        """
        obj = cls.__new__(cls)
        obj.id_col = reference.id_col
        obj.time_col = reference.time_col
        df_sorted = df_new.iloc[reference._sort_perm].drop(columns=[reference.id_col, reference.time_col])
        df_sorted.index = reference.data.index
        obj.data = df_sorted
        obj._sort_perm = reference._sort_perm
        obj._layout = reference._layout
        obj._group_slices_cache = reference.__dict__.get("_group_slices_cache")
        obj._time_offsets = reference._time_offsets
        return obj

    def _init_group_slices(self) -> None:
        """Build the row layout: one contiguous slice per group, each row's time offset.

        ``_time_offsets`` (0 = the panel's global t_min) lets _lag_group/_diff_group
        check true calendar adjacency instead of assuming gap-free groups.
        """
        sizes = self.data.groupby(level=0, sort=False).size().to_numpy(dtype=np.int64)
        times = self.data.index.get_level_values(self.time_col).to_numpy()
        self._layout = Panel.from_sizes(sizes, times)
        self._time_offsets = self._layout.time

    @property
    def _group_slices(self) -> list[slice]:
        """One slice of rows per group, built on first use (F.2: most fits never read it)."""
        cache = self.__dict__.get("_group_slices_cache")
        if cache is None:
            cache = list(self._layout.units())
            self._group_slices_cache = cache
        return cache

    def _transform_per_group(self, var_name: str, func) -> pd.Series:
        vals = self.data[var_name].to_numpy(dtype=np.float64, copy=False)
        out = np.empty_like(vals)
        for sl in self._group_slices:
            out[sl] = func(vals[sl], self._time_offsets[sl])
        return pd.Series(out, index=self.data.index, dtype=float)

    def _whole_panel(self, var_name: str, transform) -> pd.Series:
        """One pass over every unit through a ``Panel`` method (rows sorted by unit and time)."""
        vals = self.data[var_name].to_numpy(dtype=np.float64, copy=False)
        return pd.Series(transform(vals), index=self.data.index, dtype=float)

    def get_lag(self, var_name: str, lags: int = 1) -> pd.Series:
        """
        Generates the temporal lag of a variable within its group.
        
        This method is the equivalent of Stata's `L.var` or `L2.var` operators. 
        It uses a group-by operation to guarantee that lags do not cross over 
        from one individual/group to the next.

        Parameters
        ----------
        var_name : str
            The name of the variable to lag.
        lags : int, optional
            The number of periods to lag. Default is 1.

        Returns
        -------
        pd.Series
            A Series containing the lagged values, retaining the original MultiIndex.

        Raises
        ------
        KeyError
            If the specified variable does not exist in the panel data.

        Examples
        --------
        >>> panel.data['lagged_gdp'] = panel.get_lag('gdp', lags=1)
        """
        if var_name not in self.data.columns:
            raise KeyError(f"The variable '{var_name}' does not exist in the panel.")
        if lags >= 1:
            return self._whole_panel(var_name, lambda v: self._layout.lag(v, lags))
        # lags < 1 keeps 0.0.4's per-group path, behaviour included.
        return self._transform_per_group(var_name, lambda v, t: _lag_group(v, t, lags))

    def get_first_difference(self, var_name: str) -> pd.Series:
        """
        Generates the first temporal difference of a variable within its group.
        
        This method is the equivalent of Stata's `D.var` operator.

        Parameters
        ----------
        var_name : str
            The name of the variable to difference.

        Returns
        -------
        pd.Series
            A Series containing the first-differenced values, retaining the original MultiIndex.

        Raises
        ------
        KeyError
            If the specified variable does not exist in the panel data.

        Examples
        --------
        >>> panel.data['diff_gdp'] = panel.get_first_difference('gdp')
        """
        if var_name not in self.data.columns:
            raise KeyError(f"The variable '{var_name}' does not exist in the panel.")
        return self._whole_panel(var_name, self._layout.diff)

    def get_fod(self, var_name: str) -> pd.Series:
        """
        Calculates the Forward Orthogonal Deviations (FOD) for a variable.
        
        This implements the Arellano-Bover (1995) transformation used by the 'orthogonal' 
        option in `xtabond2`. Unlike first differences, which subtract the previous observation, 
        FOD subtracts the average of all available future observations. This minimizes data 
        loss in panels with gaps.

        Parameters
        ----------
        var_name : str
            The name of the variable to transform.

        Returns
        -------
        pd.Series
            A Series containing the orthogonally deviated values.

        Raises
        ------
        KeyError
            If the specified variable does not exist in the panel data.

        Examples
        --------
        >>> panel.data['fod_gdp'] = panel.get_fod('gdp')
        """
        if var_name not in self.data.columns:
            raise KeyError(f"The variable '{var_name}' does not exist in the panel.")
        # FOD only counts how many future values remain, never their calendar spacing.
        return self._whole_panel(var_name, self._layout.fod_rows)

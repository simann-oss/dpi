# pylint: disable=unused-import
# type: ignore
"""Computations for plot_diff([df1, df2, ..., dfn])."""

from collections import UserList, OrderedDict, defaultdict
from typing import Any, Callable, Dict, List, Tuple, Union, Optional

import math
import pandas as pd
import numpy as np
import dask.dataframe as dd
from pandas.api.types import is_integer_dtype
from ...intermediate import Intermediate
from ...dtypes import (
    Nominal,
    Continuous,
    DateTime,
    DTypeDef,
)
from ...configs import Config


class Dfs(UserList):
    """
    This class implements a sequence of DataFrames
    """

    # pylint: disable=too-many-ancestors
    def __init__(self, dfs: List[dd.DataFrame]) -> None:
        super().__init__(dfs)

    def __getattr__(self, attr: str) -> UserList:
        output = []
        for df in self.data:
            output.append(getattr(df, attr))
        return Dfs(output)

    def apply(self, method: str, *params: Optional[Any], **kwargs: Optional[Any]) -> UserList:
        """
        Apply the same method for all elements in the list.
        """
        output = []
        for df in self.data:
            output.append(getattr(df, method)(*params, **kwargs))

        return Dfs(output)

    def getidx(self, ind: Union[str, int]) -> List[Any]:
        """
        Get the specified index for all elements in the list.
        """
        output = []
        for data in self.data:
            output.append(data[ind])
        return output

    def self_map(self, func: Callable[[dd.Series], Any], **kwargs: Any) -> List[Any]:
        """
        Map the data to the given function.
        """
        return [func(df, **kwargs) for df in self.data]


class Srs(UserList):
    """
    This class **separates** the columns with the same name into individual series.
    """

    # pylint: disable=too-many-ancestors, eval-used, too-many-locals
    def __init__(self, srs: Union[dd.DataFrame, List[Any]], agg: bool = False) -> None:
        super().__init__()
        if agg:
            self.data = srs
        else:
            if len(srs.shape) > 1:
                self.data: List[dd.Series] = [srs.iloc[:, loc] for loc in range(srs.shape[1])]
            else:
                self.data: List[dd.Series] = [srs]

    def __getattr__(self, attr: str) -> UserList:
        output = []
        for srs in self.data:
            output.append(getattr(srs, attr))
        return Srs(output, agg=True)

    def apply(self, method: str, *params: Optional[Any], **kwargs: Optional[Any]) -> UserList:
        """
        Apply the same method for all elements in the list.
        """
        output = []
        for srs in self.data:
            output.append(getattr(srs, method)(*params, **kwargs))

        return Srs(output, agg=True)

    def getidx(self, ind: Union[str, int]) -> List[Any]:
        """
        Get the specified index for all elements in the list.
        """
        output = []
        for data in self.data:
            output.append(data[ind])

        return output

    def getmask(
        self, mask: Union[List[dd.Series], UserList], inverse: bool = False
    ) -> List[dd.Series]:
        """
        Return rows based on a boolean mask.
        """
        output = []
        for data, cond in zip(self.data, mask):
            if inverse:
                output.append(data[~cond])
            else:
                output.append(data[cond])

        return output

    def self_map(
        self,
        func: Callable[[dd.Series], Any],
        condition: Optional[List[bool]] = None,
        **kwargs: Any,
    ) -> List[Any]:
        """
        Map the data to the given function.
        """
        if condition:
            rslt = []
            for cond, data in zip(condition, self.data):
                if not cond:
                    rslt.append(func(data, **kwargs))
                else:
                    rslt.append(None)
            return rslt
        return [func(srs, **kwargs) for srs in self.data]


def _to_pandas(df: Union[dd.DataFrame, pd.DataFrame]) -> pd.DataFrame:
    if isinstance(df, dd.DataFrame):
        return df.compute()
    return df.copy()


def _is_numeric_series(srs: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(srs)


def _histogram_for_series(
    srs: pd.Series, bins: int, hist_range: Tuple[float, float]
) -> Tuple[np.ndarray, np.ndarray]:
    values = pd.to_numeric(srs, errors="coerce").dropna()
    values = values[~values.isin({np.inf, -np.inf})]
    return np.histogram(values.to_numpy(dtype=float), bins=bins, range=hist_range)


def _safe_hist_range(series_list: List[pd.Series]) -> Tuple[float, float]:
    values = []
    for srs in series_list:
        numeric = pd.to_numeric(srs, errors="coerce").dropna()
        numeric = numeric[~numeric.isin({np.inf, -np.inf})]
        if len(numeric):
            values.extend(numeric.to_numpy(dtype=float))

    if not values:
        return (0.0, 1.0)

    minimum = float(np.min(values))
    maximum = float(np.max(values))
    if math.isclose(minimum, maximum):
        return (minimum - 0.5, maximum + 0.5)
    return (minimum, maximum)


def compare_multiple_df(
    df_list: List[dd.DataFrame], cfg: Config, dtype: Optional[DTypeDef]
) -> Intermediate:
    """
    Compute function for plot_diff([df...])
    """
    pdf_list = [_to_pandas(df) for df in df_list]
    for pdf in pdf_list:
        pdf.columns = pdf.columns.astype(str)

    labels = cfg.diff.label or [f"df{i+1}" for i in range(len(pdf_list))]
    baseline = cfg.diff.baseline

    cols_by_df = [list(pdf.columns) for pdf in pdf_list]
    uniq_cols = list(OrderedDict.fromkeys(sum(cols_by_df, [])))

    stats = calc_stats_from_pandas(pdf_list, cfg)
    plot_data: List[Tuple[str, DTypeDef, Any, List[str]]] = []

    for col in uniq_cols:
        available_pairs = [(idx, pdf[col]) for idx, pdf in enumerate(pdf_list) if col in pdf.columns]

        # The comparison grid renderer expects at least two sources for each variable.
        # Columns that exist in only one input dataframe are intentionally skipped here.
        if len(available_pairs) < 2:
            continue

        available = [srs for _, srs in available_pairs]
        present_indices = [idx for idx, _ in available_pairs]
        orig = [labels[idx] for idx in present_indices]

        is_numeric = all(_is_numeric_series(srs) for srs in available)
        if is_numeric and cfg.hist.enable:
            hist_range = _safe_hist_range(available)
            histograms = [
                _histogram_for_series(srs, cfg.hist.bins, hist_range)
                for srs in available
            ]
            if cfg.diff.density:
                plot_data.append((col, Continuous(), (None, histograms), orig))
            else:
                plot_data.append((col, Continuous(), histograms, orig))
        elif cfg.bar.enable:
            counts_by_df = []
            baseline_counts = None
            nuniq = 0

            for idx, srs in available_pairs:
                counts = srs.dropna().astype(str).value_counts(sort=False)
                counts.name = col
                if idx == baseline or baseline_counts is None:
                    baseline_counts = counts
                    nuniq = len(counts)
                counts_by_df.append(counts)

            if baseline_counts is not None:
                selected_index = (
                    baseline_counts.nlargest(cfg.bar.bars).index
                    if cfg.bar.sort_descending
                    else baseline_counts.nsmallest(cfg.bar.bars).index
                )
                counts_by_df = [
                    counts.reindex(selected_index, fill_value=0)
                    for counts in counts_by_df
                ]
                plot_data.append((col, Nominal(), (counts_by_df, nuniq), orig))

    return Intermediate(data=plot_data, stats=stats, visual_type="comparison_grid")


def _is_all_int(df_list: List[Union[dd.DataFrame, pd.DataFrame]], col: str) -> bool:
    """
    Check whether the col in all dataframes are all integer type.
    """
    for df in df_list:
        if col in df.columns:
            srs = df[col]
            if isinstance(srs, (dd.DataFrame, pd.DataFrame)):
                for dtype in srs.dtypes:
                    if not is_integer_dtype(dtype):
                        return False
            elif isinstance(srs, (dd.Series, pd.Series)):
                if not is_integer_dtype(srs.dtype):
                    return False
            else:
                raise ValueError(f"unprocessed type of data:{type(srs)}")
    return True


def calc_stats_from_pandas(dfs: List[pd.DataFrame], cfg: Config) -> Dict[str, List[Any]]:
    stats: Dict[str, List[Any]] = {"nrows": [len(df) for df in dfs]}

    if cfg.stats.enable:
        stats["ncols"] = [df.shape[1] for df in dfs]
        stats["npresent_cells"] = [int(df.count().sum()) for df in dfs]
        stats["nrows_wo_dups"] = [int(df.drop_duplicates().shape[0]) for df in dfs]
        stats["mem_use"] = [int(df.memory_usage(deep=True).sum()) for df in dfs]

        dtype_cnts = []
        for df in dfs:
            cnts = defaultdict(int)
            for _, dtype in df.dtypes.items():
                if pd.api.types.is_numeric_dtype(dtype):
                    cnts["Numerical"] += 1
                elif pd.api.types.is_datetime64_any_dtype(dtype):
                    cnts["DateTime"] += 1
                else:
                    cnts["Categorical"] += 1
            dtype_cnts.append(dict(cnts))
        stats["dtype_cnts"] = dtype_cnts

    return stats


def calc_stats(dfs: Dfs, cfg: Config, dtype: Optional[DTypeDef]) -> Dict[str, List[str]]:
    """
    Calculate the statistics for plot_diff([df1, df2, ..., dfn])
    """
    pandas_dfs = [_to_pandas(df) for df in dfs.data]
    return calc_stats_from_pandas(pandas_dfs, cfg)


def _cont_calcs(srs: Srs, cfg: Config) -> Dict[str, List[Any]]:
    """
    Computations for a continuous column in plot_diff([df1, df2, ..., dfn])
    """
    pandas_series = [
        series.compute() if isinstance(series, dd.Series) else series
        for series in srs.data
    ]
    hist_range = _safe_hist_range(pandas_series)
    return {
        "hist": [
            _histogram_for_series(series, cfg.hist.bins, hist_range)
            for series in pandas_series
        ]
    }


def _nom_calcs(srs: Srs, cfg: Config) -> Dict[str, List[Any]]:
    """
    Computations for a nominal column in plot_diff([df1, df2, ..., dfn])
    """
    counts = []
    for series in srs.data:
        psrs = series.compute() if isinstance(series, dd.Series) else series
        vc = psrs.dropna().astype(str).value_counts(sort=False)
        vc.name = psrs.name
        counts.append(vc)

    baseline = cfg.diff.baseline
    if counts:
        baseline = min(baseline, len(counts) - 1)
        selected = (
            counts[baseline].nlargest(cfg.bar.bars).index
            if cfg.bar.sort_descending
            else counts[baseline].nsmallest(cfg.bar.bars).index
        )
        counts = [vc.reindex(selected, fill_value=0) for vc in counts]

    return {"bar": counts, "nuniq": len(counts[baseline]) if counts else 0}


def _dask_group_by_time_series(dd: dd.DataFrame, key: str, freq: str) -> dd.DataFrame:
    df = dd.compute()
    gb_df = df.groupby(pd.Grouper(key=key, freq=freq)).size().reset_index()
    return dd.from_pandas(gb_df, npartitions=1)


def _calc_line_dt(srs: Srs, x: str, unit: str) -> Tuple[List[pd.DataFrame], str]:
    """
    Placeholder datetime comparison implementation.
    """
    return ([], unit)

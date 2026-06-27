# pylint: disable=unused-import
# type: ignore
"""Computations for plot_diff([df1, df2, ..., dfn]，x)."""
from collections import UserList, defaultdict
from typing import Any, Callable, Dict, List, Union, Optional, Tuple

import math
import pandas as pd
import numpy as np
import dask.dataframe as dd

from ...intermediate import Intermediate
from ...dtypes import Continuous, Nominal
from ...configs import Config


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
        multi_args: Optional[Any] = None,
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
        elif multi_args:
            rslt = []
            for args, data in zip(multi_args, self.data):
                rslt.append(func(data, args, **kwargs))
            return rslt
        else:
            return [func(srs, **kwargs) for srs in self.data]


def _to_pandas(df: Union[dd.DataFrame, pd.DataFrame]) -> pd.DataFrame:
    if isinstance(df, dd.DataFrame):
        return df.compute()
    return df.copy()


def _hist_range(series_list: List[pd.Series]) -> tuple:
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


def _histogram(srs: pd.Series, bins: int, hist_range: tuple) -> tuple:
    numeric = pd.to_numeric(srs, errors="coerce").dropna()
    numeric = numeric[~numeric.isin({np.inf, -np.inf})]
    return np.histogram(numeric.to_numpy(dtype=float), bins=bins, range=hist_range)


def _calc_grid_stats(pdf_list: List[pd.DataFrame], cfg: Config) -> Dict[str, List[Any]]:
    stats: Dict[str, List[Any]] = {"nrows": [len(df) for df in pdf_list]}

    if cfg.stats.enable:
        stats["ncols"] = [df.shape[1] for df in pdf_list]
        stats["npresent_cells"] = [int(df.count().sum()) for df in pdf_list]
        stats["nrows_wo_dups"] = [int(df.drop_duplicates().shape[0]) for df in pdf_list]
        stats["mem_use"] = [int(df.memory_usage(deep=True).sum()) for df in pdf_list]

        dtype_cnts = []
        for df in pdf_list:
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


def compare_multiple_col(
    df_list: List[dd.DataFrame],
    x: str,
    cfg: Config,
) -> Intermediate:
    """
    Compute function for plot_diff([df...],x)
    """
    pdf_list = [_to_pandas(df) for df in df_list]
    for pdf in pdf_list:
        pdf.columns = pdf.columns.astype(str)

    present = [(idx, pdf[x]) for idx, pdf in enumerate(pdf_list) if x in pdf.columns]
    if len(present) < 2:
        return Intermediate(
            data=[],
            stats=_calc_grid_stats(pdf_list, cfg),
            visual_type="comparison_grid",
        )

    indices = [idx for idx, _ in present]
    series_list = [srs for _, srs in present]
    orig = [cfg.diff.label[idx] for idx in indices] if cfg.diff.label else [f"df{idx+1}" for idx in indices]

    if all(pd.api.types.is_numeric_dtype(srs) for srs in series_list):
        hist_range = _hist_range(series_list)
        histograms = [_histogram(srs, cfg.hist.bins, hist_range) for srs in series_list]
        stats = _calc_grid_stats([pdf_list[idx] for idx in indices], cfg)
        return Intermediate(
            data=[(x, Continuous(), histograms, orig)],
            stats=stats,
            visual_type="comparison_grid",
        )

    baseline_pos = 0
    if cfg.diff.baseline in indices:
        baseline_pos = indices.index(cfg.diff.baseline)

    counts = [srs.dropna().astype(str).value_counts(sort=False) for srs in series_list]
    selected = (
        counts[baseline_pos].nlargest(cfg.bar.bars).index
        if cfg.bar.sort_descending
        else counts[baseline_pos].nsmallest(cfg.bar.bars).index
    )
    counts = [count.reindex(selected, fill_value=0).rename(x) for count in counts]
    stats = _calc_grid_stats([pdf_list[idx] for idx in indices], cfg)

    return Intermediate(
        data=[(x, Nominal(), (counts, len(counts[baseline_pos])), orig)],
        stats=stats,
        visual_type="comparison_grid",
    )


def _cont_calcs_from_pandas(series_list: List[pd.Series], cfg: Config) -> Dict[str, List[Any]]:
    """
    Eager computations for a continuous column in plot_diff([df...], x).
    """
    hist_range = _hist_range(series_list)
    data: Dict[str, List[Any]] = {}

    if cfg.hist.enable:
        data["hist"] = [_histogram(srs, cfg.hist.bins, hist_range) for srs in series_list]

    if cfg.kde.enable:
        data["dens"] = [_histogram(srs, cfg.kde.bins, hist_range) for srs in series_list]
        data["kde"] = None

    if cfg.box.enable:
        data["box"] = []
        for srs in series_list:
            numeric = pd.to_numeric(srs, errors="coerce").dropna()
            qntls = numeric.quantile([0.25, 0.5, 0.75])
            q1, q2, q3 = qntls.loc[0.25], qntls.loc[0.5], qntls.loc[0.75]
            iqr = q3 - q1
            inliers = numeric[numeric.between(q1 - 1.5 * iqr, q3 + 1.5 * iqr)]
            outliers = numeric[~numeric.between(q1 - 1.5 * iqr, q3 + 1.5 * iqr)]
            data["box"].append(
                {
                    "qrtl1": q1,
                    "qrtl2": q2,
                    "qrtl3": q3,
                    "lw": inliers.min() if len(inliers) else np.nan,
                    "uw": inliers.max() if len(inliers) else np.nan,
                    "otlrs": outliers.to_numpy(),
                    "notlrs": len(outliers),
                }
            )

    if cfg.correlations.enable:
        data["corr"] = []

    if cfg.value_table.enable:
        data["value_table"] = [
            srs.value_counts(sort=False).nlargest(cfg.value_table.ngroups)
            for srs in series_list
        ]

    return data


def _cont_calcs(srs: Srs, cfg: Config, df_list: List[dd.DataFrame], x: str) -> Dict[str, List[Any]]:
    """
    Computations for a continuous column in plot_diff([df...],x)
    """
    series_list = [
        series.compute() if isinstance(series, dd.Series) else series
        for series in srs.data
    ]
    return _cont_calcs_from_pandas(series_list, cfg)


def calc_stats_cont_from_pandas(series_list: List[pd.Series], cfg: Config) -> Dict[str, List[Any]]:
    stats: Dict[str, List[Any]] = {"nrows": [len(srs) for srs in series_list]}

    if cfg.stats.enable:
        cleaned = []
        for srs in series_list:
            numeric = pd.to_numeric(srs, errors="coerce")
            present = numeric.dropna()
            real = present[~present.isin({np.inf, -np.inf})]
            cleaned.append((numeric, present, real))

        stats["npres"] = [len(present) for _, present, _ in cleaned]
        stats["qntls"] = [real.quantile([0.05, 0.25, 0.5, 0.75, 0.95]) for _, _, real in cleaned]
        stats["skew"] = [real.skew() if len(real) else np.nan for _, _, real in cleaned]
        stats["mean"] = [real.mean() if len(real) else np.nan for _, _, real in cleaned]
        stats["std"] = [real.std() if len(real) else np.nan for _, _, real in cleaned]
        stats["min"] = [real.min() if len(real) else np.nan for _, _, real in cleaned]
        stats["max"] = [real.max() if len(real) else np.nan for _, _, real in cleaned]
        stats["nreals"] = [len(real) for _, _, real in cleaned]
        stats["nzero"] = [int((real == 0).sum()) for _, _, real in cleaned]
        stats["nneg"] = [int((real < 0).sum()) for _, _, real in cleaned]
        stats["kurt"] = [real.kurt() if len(real) else np.nan for _, _, real in cleaned]
        stats["mem_use"] = [int(real.memory_usage(deep=True)) for _, _, real in cleaned]
        stats["nuniq"] = [int(real.nunique()) for _, _, real in cleaned]

    return stats


def calc_stats_cont(srs: Srs, cfg: Config) -> Dict[str, List[str]]:
    """
    Calculate the statistics for plot_diff([df1, df2, ..., dfn],x)
    """
    series_list = [
        series.compute() if isinstance(series, dd.Series) else series
        for series in srs.data
    ]
    return calc_stats_cont_from_pandas(series_list, cfg)

"""This module implements the plot_missing(df) function's
calculating intermediate part
"""

from typing import Any, Callable, Dict, Generator, List, Optional, Tuple

import dask.array as da
import dask.dataframe as dd
import numpy as np
import pandas as pd
from dask import delayed
from scipy.cluster import hierarchy

from ...configs import Config
from ...eda_frame import EDAFrame
from ...intermediate import Intermediate
from ...staged import staged
from ...utils import cut_long_name


def _flatten_values(value: Any) -> List[Any]:
    """Flatten nested scalar/list/array/pandas values into a flat list."""
    if isinstance(value, dict):
        flattened: List[Any] = []
        for item in value.values():
            flattened.extend(_flatten_values(item))
        return flattened

    if isinstance(value, pd.Series):
        return _flatten_values(value.to_numpy())

    if isinstance(value, pd.DataFrame):
        return _flatten_values(value.to_numpy())

    if isinstance(value, np.ndarray):
        if value.shape == ():
            return [value.item()]
        flattened = []
        for item in value.reshape(-1):
            flattened.extend(_flatten_values(item))
        return flattened

    if isinstance(value, (list, tuple)):
        flattened = []
        for item in value:
            flattened.extend(_flatten_values(item))
        return flattened

    return [value]


def _as_scalar(value: Any) -> Any:
    """Convert computed scalar-like Dask/numpy values to plain Python scalars."""
    flattened = _flatten_values(value)

    if len(flattened) == 0:
        return 0

    if len(flattened) == 1:
        item = flattened[0]
        if isinstance(item, np.generic):
            return item.item()
        return item

    numeric_values = []
    for item in flattened:
        try:
            numeric_values.append(float(item))
        except (TypeError, ValueError):
            return flattened

    return float(np.sum(numeric_values))


def _as_numeric_scalar(value: Any) -> float:
    """Convert a computed value into one numeric scalar."""
    scalar = _as_scalar(value)

    if isinstance(scalar, list):
        numeric_values = []
        for item in scalar:
            try:
                numeric_values.append(float(item))
            except (TypeError, ValueError):
                continue
        return float(np.sum(numeric_values)) if numeric_values else 0.0

    try:
        return float(scalar)
    except (TypeError, ValueError):
        return 0.0


def _as_array(value: Any) -> np.ndarray:
    """Convert computed array-like values to NumPy arrays."""
    if isinstance(value, pd.Series):
        return value.to_numpy()
    if isinstance(value, pd.DataFrame):
        return value.to_numpy()
    return np.asarray(value)


def _compute_missing_nullivariate(df: EDAFrame, cfg: Config) -> Generator[Any, Any, Intermediate]:
    """Calculate the data for visualizing the plot_missing(df).
    This contains the missing spectrum, missing bar chart and missing heatmap."""
    # pylint: disable=too-many-locals

    most_show = 5

    nullity = df.nulls
    null_cnts = nullity.sum(axis=0)
    nrows = df.shape[0]
    ncols = df.shape[1]
    null_perc = null_cnts / nrows
    miss_perc = nullity.sum() / (nrows * ncols)
    avg_row = nullity.sum() / nrows
    avg_col = nullity.sum() / ncols

    tasks = (
        missing_spectrum(df, cfg.spectrum.bins) if cfg.spectrum.enable else None,
        null_perc if cfg.spectrum.enable or cfg.heatmap.enable else None,
        missing_bars(null_cnts, df.columns.values, nrows) if cfg.bar.enable else None,
        missing_heatmap(df) if cfg.heatmap.enable else None,
        missing_dendrogram(df) if cfg.dendro.enable and ncols > 1 else None,
        nullity.sum() if cfg.stats.enable else None,
        missing_col_cnt(df) if cfg.stats.enable else None,
        missing_row_cnt(df) if cfg.stats.enable else None,
        missing_most_col(df) if cfg.insight.enable else None,
        missing_most_row(df) if cfg.insight.enable else None,
        miss_perc if cfg.stats.enable else None,
        avg_row if cfg.stats.enable else None,
        avg_col if cfg.stats.enable else None,
    )

    (
        spectrum,
        null_perc,
        bars,
        heatmap,
        dendrogram,
        cnt,
        col_cnt,
        row_cnt,
        most_col,
        most_row,
        miss_perc,
        avg_row,
        avg_col,
    ) = yield tasks

    if cfg.heatmap.enable:
        null_perc_array = _as_array(null_perc)
        if null_perc_array.ndim == 0:
            null_perc_array = np.full(ncols, float(null_perc_array))
        sel = ~((null_perc_array == 0) | (null_perc_array == 1))

        if heatmap is None:
            heatmap_array = np.empty((ncols, ncols))
        else:
            heatmap_array = np.asarray(heatmap)

        if heatmap_array.ndim == 0:
            heatmap_array = np.empty((ncols, ncols))

        if heatmap_array.shape != (ncols, ncols):
            heatmap_array = np.empty((ncols, ncols))

        heatmap = pd.DataFrame(
            data=heatmap_array[:, sel][sel, :],
            columns=df.columns[sel],
            index=df.columns[sel],
        )

    if cfg.stats.enable:
        cnt = _as_scalar(cnt)
        col_cnt = _as_scalar(col_cnt)
        row_cnt = _as_scalar(row_cnt)
        miss_perc = _as_numeric_scalar(miss_perc)
        avg_row = _as_numeric_scalar(avg_row)
        avg_col = _as_numeric_scalar(avg_col)

        missing_stat = {
            "Missing Cells": cnt,
            "Missing Cells (%)": str(round(miss_perc * 100, 1)) + "%",
            "Missing Columns": col_cnt,
            "Missing Rows": row_cnt,
            "Avg Missing Cells per Column": round(avg_col, 2),
            "Avg Missing Cells per Row": round(avg_row, 2),
        }

    if cfg.insight.enable:
        most_col = (
            _as_scalar(most_col[0]),
            _as_numeric_scalar(most_col[1]),
            _as_array(most_col[2]).astype(int),
        )
        most_row = (
            _as_scalar(most_row[0]),
            _as_numeric_scalar(most_row[1]),
            _as_array(most_row[2]).astype(int),
        )

        suffix_col = "" if most_col[0] <= most_show else ", ..."
        suffix_row = "" if most_row[0] <= most_show else ", ..."

        top_miss_col = (
            str(most_col[0])
            + " col(s): "
            + str(
                "("
                + ", ".join(cut_long_name(df.columns[e]) for e in most_col[2][:most_show])
                + suffix_col
                + ")"
            )
        )

        top_miss_row = (
            str(most_row[0])
            + " row(s): "
            + str("(" + ", ".join(str(e) for e in most_row[2][:most_show]) + suffix_row + ")")
        )

        insights = (
            {
                "Bar Chart": [
                    top_miss_col
                    + " contain the most missing values with rate "
                    + str(round(float(most_col[1]) * 100, 1))
                    + "%",
                    top_miss_row
                    + " contain the most missing columns with rate "
                    + str(round(float(most_row[1]) * 100, 1))
                    + "%",
                ]
            },
        )

    data_total_missing = {}
    if cfg.spectrum.enable:
        null_perc_array = _as_array(null_perc)
        if null_perc_array.ndim == 0:
            null_perc_array = np.full(ncols, float(null_perc_array))
        data_total_missing = {
            col: _as_scalar(null_perc_array[i]) for i, col in enumerate(df.columns)
        }

    return Intermediate(
        data_total_missing=data_total_missing,
        data_spectrum=pd.DataFrame(spectrum) if spectrum else spectrum,
        data_bars=bars,
        data_heatmap=heatmap,
        data_dendrogram=dendrogram,
        visual_type="missing_impact",
        missing_stat=missing_stat if cfg.stats.enable else {},
        insights=insights if cfg.insight.enable else {},
        ncols=ncols,
    )


compute_missing_nullivariate = staged(_compute_missing_nullivariate)


def missing_perc_blockwise(bin_size: int) -> Callable[[np.ndarray], np.ndarray]:
    """Compute the missing percentage in a block."""

    def imp(block: np.ndarray) -> np.ndarray:
        nbins = block.shape[0] // bin_size

        sep = nbins * bin_size
        block1 = block[:sep].reshape((bin_size, nbins, *block.shape[1:]))
        ret = block1.sum(axis=0) / bin_size

        if block.shape[0] != sep:
            ret_remainder = block[sep:].sum(axis=0, keepdims=True) / (block.shape[0] - sep)
            ret = np.concatenate([ret, ret_remainder], axis=0)

        return ret

    return imp


def missing_spectrum(
    df: EDAFrame, bins: int
) -> Dict[str, da.Array]:
    """Calculate a missing spectrum for each column."""

    nrows, ncols = df.shape
    data = df.nulls

    if nrows > 1:
        num_bins = min(bins, nrows - 1)
        bin_size = nrows // num_bins
        chunk_size = min(
            1024 * 1024 * 128, nrows * ncols
        )
        nbins_per_chunk = max(chunk_size // (bin_size * data.shape[1]), 1)
        chunk_size = nbins_per_chunk * bin_size
        data = data.rechunk((chunk_size, None))
        sep = nrows // chunk_size * chunk_size
    else:
        bin_size = 1
        nbins_per_chunk = 1
        chunk_size = 1
        data = data.rechunk((chunk_size, None))
        sep = 1

    spectrum_missing_percs = data[:sep].map_blocks(
        missing_perc_blockwise(bin_size),
        chunks=(nbins_per_chunk, *data.chunksize[1:]),
        dtype=float,
    )

    if sep != nrows:
        spectrum_missing_percs_remain = data[sep:].map_blocks(
            missing_perc_blockwise(bin_size),
            chunks=(int(np.ceil((nrows - sep) / bin_size)), *data.shape[1:]),
            dtype=float,
        )
        spectrum_missing_percs = da.concatenate(
            [spectrum_missing_percs, spectrum_missing_percs_remain], axis=0
        )

    num_bins = spectrum_missing_percs.shape[0]

    locs0 = da.arange(num_bins) * bin_size
    locs1 = da.minimum(locs0 + bin_size, nrows)
    locs_middle = locs0 + bin_size / 2

    return {
        "column": da.repeat(da.from_array(df.columns.values, (1,)), num_bins),
        "location": da.tile(locs_middle, ncols),
        "missing_rate": spectrum_missing_percs.T.ravel().rechunk(locs_middle.shape[0]),
        "loc_start": da.tile(locs0, ncols),
        "loc_end": da.tile(locs1, ncols),
    }


def missing_bars(
    null_cnts: da.Array, cols: np.ndarray, nrows: dd.core.Scalar
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calculate a bar chart visualization of nullity correlation
    in the given DataFrame."""
    return nrows - null_cnts, null_cnts, cols


def missing_heatmap(df: EDAFrame) -> Optional[pd.DataFrame]:
    """Calculate a heatmap visualization of nullity correlation
    in the given DataFrame."""

    return da.corrcoef(df.nulls, rowvar=False)


def missing_dendrogram(df: EDAFrame) -> Any:
    """Calculate a missing values dendrogram."""
    linkage_matrix = delayed(hierarchy.linkage)(df.nulls.T, "average")

    dendrogram = delayed(hierarchy.dendrogram)(
        Z=linkage_matrix,
        orientation="bottom",
        labels=df.columns,
        distance_sort="descending",
        no_plot=True,
    )

    return dendrogram


def missing_col_cnt(df: EDAFrame) -> Any:
    """Calculate how many columns contain missing values."""
    nulls = df.nulls
    rst = nulls.sum(0)
    rst = rst[rst > 0]

    return (rst > 0).sum()


def missing_row_cnt(df: EDAFrame) -> Any:
    """Calculate how many rows contain missing values."""
    nulls = df.nulls
    rst = nulls.sum(1)
    rst = rst[rst > 0]

    return (rst > 0).sum()


def missing_most_col(df: EDAFrame) -> Tuple[int, float, List[Any]]:
    """Find which column has the most number of missing values."""
    nulls = df.nulls
    col_sum = nulls.sum(axis=0)
    maximum = col_sum.max()
    rate = maximum / df.shape[0]
    cnt = (col_sum == maximum).sum()
    rst = da.where(col_sum == maximum)[0]

    return cnt, rate, rst


def missing_most_row(df: EDAFrame) -> Tuple[int, float, List[Any]]:
    """Find which row has the most number of missing values."""
    nulls = df.nulls
    row_sum = nulls.sum(axis=1)
    maximum = row_sum.max()
    rate = maximum / df.shape[1]
    cnt = (row_sum == maximum).sum()
    rst = da.where(row_sum == maximum)[0]

    return cnt, rate, rst

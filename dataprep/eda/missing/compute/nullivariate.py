"""This module implements the plot_missing(df) function's
calculating intermediate part
"""

from typing import Any, Callable, Dict, Generator, List, Optional, Tuple

import dask.array as da
import dask.dataframe as dd
import numpy as np
import pandas as pd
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


def _nullity_to_numpy(df: EDAFrame) -> np.ndarray:
    """Return nullity as a two-dimensional NumPy array."""
    nullity = df.nulls
    if hasattr(nullity, "compute"):
        nullity = nullity.compute()

    nullity_array = np.asarray(nullity, dtype=bool)

    if nullity_array.ndim == 0:
        nullity_array = nullity_array.reshape(1, 1)
    elif nullity_array.ndim == 1:
        if df.shape[1] == 1:
            nullity_array = nullity_array.reshape(-1, 1)
        else:
            nullity_array = nullity_array.reshape(1, -1)

    nrows, ncols = df.shape
    if nullity_array.shape != (nrows, ncols):
        try:
            nullity_array = nullity_array.reshape(nrows, ncols)
        except ValueError:
            nullity_array = np.zeros((nrows, ncols), dtype=bool)

    return nullity_array


def _build_missing_spectrum(
    nullity: np.ndarray,
    columns: pd.Index,
    bins: int,
) -> Dict[str, List[Any]]:
    """Build spectrum data eagerly to avoid scalar-shaped Dask edge cases."""
    nrows, ncols = nullity.shape
    if nrows == 0 or ncols == 0:
        return {
            "column": [],
            "location": [],
            "missing_rate": [],
            "loc_start": [],
            "loc_end": [],
        }

    num_bins = max(1, min(bins, nrows))
    edges = np.linspace(0, nrows, num_bins + 1, dtype=int)
    edges = np.unique(edges)
    if len(edges) < 2:
        edges = np.asarray([0, nrows], dtype=int)

    result: Dict[str, List[Any]] = {
        "column": [],
        "location": [],
        "missing_rate": [],
        "loc_start": [],
        "loc_end": [],
    }

    for col_idx, col in enumerate(columns):
        for start, end in zip(edges[:-1], edges[1:]):
            if end <= start:
                continue

            block = nullity[start:end, col_idx]
            result["column"].append(col)
            result["loc_start"].append(start)
            result["loc_end"].append(end)
            result["location"].append(start + (end - start) / 2)
            result["missing_rate"].append(float(block.mean()) if block.size else 0.0)

    return result


def _build_heatmap(nullity: np.ndarray, columns: pd.Index, null_perc: np.ndarray) -> pd.DataFrame:
    """Build a safe missingness-correlation heatmap."""
    nrows, ncols = nullity.shape
    if ncols == 0:
        return pd.DataFrame()

    sel = ~((null_perc == 0) | (null_perc == 1))
    selected_columns = columns[sel]

    if len(selected_columns) <= 1 or nrows <= 1:
        return pd.DataFrame(index=selected_columns, columns=selected_columns, dtype=float)

    selected_nullity = nullity[:, sel].astype(float)

    try:
        heatmap = np.corrcoef(selected_nullity, rowvar=False)
    except Exception:
        heatmap = np.empty((len(selected_columns), len(selected_columns)))
        heatmap[:] = np.nan

    heatmap = np.asarray(heatmap)
    if heatmap.ndim == 0:
        heatmap = np.empty((len(selected_columns), len(selected_columns)))
        heatmap[:] = np.nan
    elif heatmap.shape != (len(selected_columns), len(selected_columns)):
        heatmap = np.empty((len(selected_columns), len(selected_columns)))
        heatmap[:] = np.nan

    return pd.DataFrame(heatmap, columns=selected_columns, index=selected_columns)


def _build_dendrogram(nullity: np.ndarray, columns: pd.Index) -> Any:
    """Build a missing-values dendrogram, returning None when it cannot be built."""
    if nullity.shape[1] <= 1:
        return None

    try:
        linkage_matrix = hierarchy.linkage(nullity.T, "average")
        return hierarchy.dendrogram(
            Z=linkage_matrix,
            orientation="bottom",
            labels=columns,
            distance_sort="descending",
            no_plot=True,
        )
    except Exception:
        return None


def _compute_missing_nullivariate(df: EDAFrame, cfg: Config) -> Generator[Any, Any, Intermediate]:
    """Calculate the data for visualizing the plot_missing(df).

    This eager implementation avoids modern Dask scalar/array shape edge cases while preserving
    the staged API used by create_report.
    """
    # pylint: disable=too-many-locals

    nullity = _nullity_to_numpy(df)
    nrows, ncols = nullity.shape

    null_cnts = nullity.sum(axis=0) if ncols else np.asarray([], dtype=int)
    null_perc = null_cnts / nrows if nrows else np.zeros(ncols, dtype=float)
    miss_cells = int(nullity.sum())
    miss_perc = miss_cells / (nrows * ncols) if nrows and ncols else 0.0
    avg_row = miss_cells / nrows if nrows else 0.0
    avg_col = miss_cells / ncols if ncols else 0.0

    spectrum = _build_missing_spectrum(nullity, df.columns, cfg.spectrum.bins) if cfg.spectrum.enable else None
    bars = (nrows - null_cnts, null_cnts, df.columns.values) if cfg.bar.enable else None
    heatmap = _build_heatmap(nullity, df.columns, null_perc) if cfg.heatmap.enable else None
    dendrogram = _build_dendrogram(nullity, df.columns) if cfg.dendro.enable and ncols > 1 else None

    if cfg.stats.enable:
        col_cnt = int((null_cnts > 0).sum())
        row_cnt = int((nullity.sum(axis=1) > 0).sum()) if nrows else 0
        missing_stat = {
            "Missing Cells": miss_cells,
            "Missing Cells (%)": str(round(miss_perc * 100, 1)) + "%",
            "Missing Columns": col_cnt,
            "Missing Rows": row_cnt,
            "Avg Missing Cells per Column": round(avg_col, 2),
            "Avg Missing Cells per Row": round(avg_row, 2),
        }
    else:
        missing_stat = {}

    if cfg.insight.enable and ncols:
        most_show = 5

        col_sum = null_cnts
        row_sum = nullity.sum(axis=1) if nrows else np.asarray([], dtype=int)

        max_col = int(col_sum.max()) if col_sum.size else 0
        max_row = int(row_sum.max()) if row_sum.size else 0

        most_col_idx = np.where(col_sum == max_col)[0] if col_sum.size else np.asarray([], dtype=int)
        most_row_idx = np.where(row_sum == max_row)[0] if row_sum.size else np.asarray([], dtype=int)

        most_col_rate = max_col / nrows if nrows else 0.0
        most_row_rate = max_row / ncols if ncols else 0.0

        suffix_col = "" if len(most_col_idx) <= most_show else ", ..."
        suffix_row = "" if len(most_row_idx) <= most_show else ", ..."

        top_miss_col = (
            str(len(most_col_idx))
            + " col(s): "
            + str(
                "("
                + ", ".join(cut_long_name(df.columns[e]) for e in most_col_idx[:most_show])
                + suffix_col
                + ")"
            )
        )

        top_miss_row = (
            str(len(most_row_idx))
            + " row(s): "
            + str("(" + ", ".join(str(e) for e in most_row_idx[:most_show]) + suffix_row + ")")
        )

        insights = (
            {
                "Bar Chart": [
                    top_miss_col
                    + " contain the most missing values with rate "
                    + str(round(most_col_rate * 100, 1))
                    + "%",
                    top_miss_row
                    + " contain the most missing columns with rate "
                    + str(round(most_row_rate * 100, 1))
                    + "%",
                ]
            },
        )
    else:
        insights = {}

    data_total_missing = {}
    if cfg.spectrum.enable:
        data_total_missing = {col: float(null_perc[i]) for i, col in enumerate(df.columns)}

    yield None

    return Intermediate(
        data_total_missing=data_total_missing,
        data_spectrum=pd.DataFrame(spectrum) if spectrum else spectrum,
        data_bars=bars,
        data_heatmap=heatmap,
        data_dendrogram=dendrogram,
        visual_type="missing_impact",
        missing_stat=missing_stat,
        insights=insights,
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
    try:
        nullity = _nullity_to_numpy(df)
        return _build_dendrogram(nullity, df.columns)
    except Exception:
        return None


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

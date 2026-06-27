"""Common parts for compute missing."""

from typing import Optional, Tuple

import dask.array as da
import dask.dataframe as dd
import numpy as np
import pandas as pd

from ...configs import Config
from ...dtypes_v2 import Continuous, Nominal, GeoGraphy, SmallCardNum, DateTime, DType

LABELS = ["Orignal data", "After drop missing values"]


def _to_numpy_1d(values) -> np.ndarray:
    """Convert Dask/pandas/numpy inputs to a flat NumPy array."""
    if hasattr(values, "compute"):
        values = values.compute()
    if isinstance(values, (pd.Series, pd.Index)):
        values = values.to_numpy()
    arr = np.asarray(values)
    if arr.ndim == 0:
        return arr.reshape(1)
    return arr.reshape(-1)


def _numeric_histogram(values, bins: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute a safe numerical histogram and return counts, centers, edges."""
    arr = pd.to_numeric(pd.Series(_to_numpy_1d(values)), errors="coerce").dropna().to_numpy()
    arr = arr[~np.isin(arr, [np.inf, -np.inf])]

    if arr.size == 0:
        edges = np.linspace(0.0, 1.0, bins + 1)
        counts = np.zeros(bins, dtype=int)
    else:
        minimum = float(np.min(arr))
        maximum = float(np.max(arr))
        if np.isclose(minimum, maximum):
            minimum -= 0.5
            maximum += 0.5
        counts, edges = np.histogram(arr.astype(float), bins=bins, range=(minimum, maximum))

    centers = (edges[:-1] + edges[1:]) / 2
    return counts, centers, edges


def uni_histogram(
    srs: dd.Series,
    srs_dtype: DType,
    cfg: Config,
) -> Tuple[np.ndarray, ...]:
    """Calculate "histogram" for both numerical and categorical."""

    if isinstance(srs_dtype, Continuous):
        return _numeric_histogram(srs, cfg.hist.bins)

    elif isinstance(srs_dtype, (Nominal, GeoGraphy, SmallCardNum, DateTime)):
        if isinstance(srs, dd.Series):
            psrs = srs.compute()
        else:
            psrs = srs
        value_counts = pd.Series(psrs).dropna().value_counts(sort=False)

        counts = value_counts.to_numpy()
        centers = value_counts.index.to_numpy()

        return (counts, centers)
    else:
        raise ValueError(f"Unsupported dtype {srs.dtype}")


def histogram(
    arr: da.Array,
    eda_dtype: DType,
    bins: Optional[int] = None,
    return_edges: bool = True,
    range: Optional[Tuple[int, int]] = None,  # pylint: disable=redefined-builtin
) -> Tuple[np.ndarray, ...]:
    """Calculate "histogram" for both numerical and categorical."""
    values = _to_numpy_1d(arr)

    if isinstance(eda_dtype, Continuous):
        if bins is None:
            raise ValueError("num_bins cannot be None if calculating numerical histograms.")

        if range is not None:
            minimum, maximum = range
            numeric = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy()
            numeric = numeric[~np.isin(numeric, [np.inf, -np.inf])]
            counts, edges = np.histogram(numeric.astype(float), bins=bins, range=(minimum, maximum))
            centers = (edges[:-1] + edges[1:]) / 2
        else:
            counts, centers, edges = _numeric_histogram(values, bins)

        if not return_edges:
            return counts, centers
        return counts, centers, edges

    elif isinstance(eda_dtype, (Nominal, GeoGraphy, SmallCardNum, DateTime)):
        value_counts = pd.Series(values).dropna().value_counts(sort=False)

        counts = value_counts.to_numpy()
        centers = value_counts.index.to_numpy()

        return (counts, centers)
    else:
        raise ValueError(f"Unsupported dtype {eda_dtype}")

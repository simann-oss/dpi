"""Computations for plot(df)"""

from itertools import combinations
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple, Union, DefaultDict

import dask
import dask.dataframe as dd
import numpy as np
import pandas as pd
from scipy.stats import chisquare as scipy_chisquare

from ...configs import Config
from ...dtypes_v2 import (
    Continuous,
    DateTime,
    SmallCardNum,
    GeoPoint,
    DType,
    DTypeDef,
    Nominal,
    GeoGraphy,
)
from ...eda_frame import EDAFrame
from ...utils import _calc_line_dt, ks_2samp, normaltest, skewtest
from ...intermediate import Intermediate


def compute_overview(
    df: Union[pd.DataFrame, dd.DataFrame], cfg: Config, dtype: Optional[DTypeDef]
) -> Intermediate:
    """
    Compute functions for plot(df)
    """
    frame = EDAFrame(df, dtype=dtype)

    data: List[Tuple[str, DType, Any]] = []
    for col in frame.columns:
        col_dtype = frame.get_eda_dtype(col)
        if isinstance(col_dtype, Continuous) and (cfg.hist.enable or cfg.insight.enable):
            data.append((col, col_dtype, _cont_calcs(frame.frame[col].dropna(), cfg)))
        elif isinstance(col_dtype, (Nominal, GeoGraphy, GeoPoint, SmallCardNum)) and (
            cfg.bar.enable or cfg.insight.enable
        ):
            srs = frame.get_col_as_str(col).dropna()
            if frame.get_missing_cnt(col) == frame.shape[0]:
                srs = srs.astype(str)
            data.append((col, col_dtype, _nom_calcs(srs, cfg)))
        elif isinstance(col_dtype, DateTime) and (cfg.line.enable or cfg.insight.enable):
            data.append(
                (col, col_dtype, dask.delayed(_calc_line_dt)(frame.frame[[col]], cfg.line.unit))
            )

    ov_stats = calc_stats(frame, cfg)
    data, ov_stats = dask.compute(data, ov_stats)

    plot_data: List[Tuple[str, DType, Any]] = []
    col_insights: Dict[str, List[str]] = {}
    all_ins = _format_ov_ins(ov_stats, cfg) if cfg.insight.enable else []

    for col, dtp, dat in data:
        if isinstance(dtp, Continuous):
            if cfg.insight.enable:
                col_ins, ins = _format_cont_ins(col, dat, ov_stats["nrows"], cfg)
            if cfg.hist.enable:
                plot_data.append((col, dtp, dat["hist"]))
        elif isinstance(dtp, (Nominal, GeoGraphy, SmallCardNum, GeoPoint)):
            if cfg.insight.enable:
                col_ins, ins = _format_nom_ins(col, dat, ov_stats["nrows"], cfg)
            if cfg.bar.enable:
                plot_data.append((col, dtp, (dat["bar"].to_frame(), dat["nuniq"])))
        elif isinstance(dtp, DateTime):
            plot_data.append((col, dtp, dat))
            continue

        if cfg.insight.enable:
            if col_ins:
                col_insights[col] = col_ins
            all_ins += ins
    return Intermediate(
        data=plot_data,
        stats=ov_stats,
        column_insights=col_insights,
        overview_insights=_insight_pagination(all_ins),
        visual_type="distribution_grid",
    )


def _to_pandas_series(srs: Union[dd.Series, pd.Series]) -> pd.Series:
    if isinstance(srs, dd.Series):
        return srs.compute()
    return srs


def _cont_calcs(srs: dd.Series, cfg: Config) -> Dict[str, Any]:
    """
    Computations for a continuous column in plot(df)
    """
    data: Dict[str, Any] = {}

    psrs = pd.to_numeric(_to_pandas_series(srs), errors="coerce")
    if cfg.insight.enable:
        data["npres"] = int(psrs.notna().sum())

    psrs = psrs.dropna()
    psrs = psrs[~psrs.isin({np.inf, -np.inf})]

    if len(psrs) == 0:
        values = np.array([], dtype=float)
        hist_range = (0.0, 1.0)
    else:
        values = psrs.to_numpy(dtype=float)
        minv = float(np.min(values))
        maxv = float(np.max(values))
        hist_range = (minv - 0.5, maxv + 0.5) if np.isclose(minv, maxv) else (minv, maxv)

    data["hist"] = np.histogram(values, bins=cfg.hist.bins, range=hist_range)

    if cfg.insight.enable:
        data["chisq"] = scipy_chisquare(data["hist"][0]) if data["hist"][0].sum() else (np.nan, np.nan)
        data["norm"] = normaltest(data["hist"][0])
        data["skew"] = skewtest(data["hist"][0])
        data["nneg"] = int((psrs < 0).sum())
        data["nuniq"] = int(psrs.nunique())
        data["nzero"] = int((psrs == 0).sum())
        data["nreals"] = len(psrs)
    return data


def _nom_calcs(srs: dd.Series, cfg: Config) -> Dict[str, Any]:
    """
    Computations for a nominal column in plot(df). Assume srs is string column.
    """
    data: Dict[str, Any] = {}

    psrs = _to_pandas_series(srs).dropna().astype(str)
    grps = psrs.value_counts(sort=False)
    grps.name = psrs.name

    if cfg.bar.enable:
        data["bar"] = (
            grps.nlargest(cfg.bar.bars) if cfg.bar.sort_descending else grps.nsmallest(cfg.bar.bars)
        )
        data["nuniq"] = len(grps)

    if cfg.insight.enable:
        data["chisq"] = scipy_chisquare(grps.values) if len(grps) else (np.nan, np.nan)
        data["nuniq"] = len(grps)
        data["npres"] = int(grps.sum())
        data["min_len"] = psrs.str.len().min()
        data["max_len"] = psrs.str.len().max()

    return data


def _get_dtype_cnts_and_num_cols(
    frame: EDAFrame,
) -> Tuple[Dict[str, int], List[str]]:
    """
    Get the count of each dtype in a dataframe
    """

    dtype_cnts: DefaultDict[str, int] = defaultdict(int)
    num_cols: List[str] = []
    for col in frame.columns:
        col_dtype = frame.get_eda_dtype(col)
        if isinstance(col_dtype, (Nominal, SmallCardNum)):
            dtype_cnts["Categorical"] += 1
        elif isinstance(col_dtype, Continuous):
            dtype_cnts["Numerical"] += 1
            num_cols.append(col)
        elif isinstance(col_dtype, DateTime):
            dtype_cnts["DateTime"] += 1
        elif isinstance(col_dtype, GeoGraphy):
            dtype_cnts["GeoGraphy"] += 1
        elif isinstance(col_dtype, GeoPoint):
            dtype_cnts["GeoPoint"] += 1
        else:
            dtype_cnts["Categorical"] += 1
    return dtype_cnts, num_cols


def calc_stats(frame: EDAFrame, cfg: Config) -> Dict[str, Any]:
    """
    Calculate the statistics for plot(df)
    """
    stats: Dict[str, Any] = {"nrows": frame.shape[0]}

    if cfg.stats.enable or cfg.insight.enable:
        dtype_cnts, num_cols = _get_dtype_cnts_and_num_cols(frame)

    df: dd.DataFrame = frame.frame
    if isinstance(df, dd.DataFrame):
        pdf = df.compute()
    else:
        pdf = df

    if cfg.stats.enable:
        stats["ncols"] = pdf.shape[1]
        stats["npresent_cells"] = int(pdf.count().sum())
        stats["nrows_wo_dups"] = int(pdf.drop_duplicates().shape[0])
        stats["mem_use"] = int(pdf.memory_usage(deep=True).sum())
        stats["dtype_cnts"] = dtype_cnts

    if not cfg.stats.enable and cfg.insight.enable:
        stats["nrows_wo_dups"] = int(pdf.drop_duplicates().shape[0])

    if cfg.insight.enable:
        df_smp = pdf.sample(min(1000, len(pdf)), random_state=0) if len(pdf) else pdf
        stats["ks_tests"] = []
        for col1, col2 in combinations(num_cols, 2):
            stats["ks_tests"].append((col1, col2, ks_2samp(df_smp[col1], df_smp[col2])[1]))

    return stats


def _format_ov_ins(data: Dict[str, Any], cfg: Config) -> List[Dict[str, str]]:
    """
    Determine and format the overview insights for plot(df)
    """
    ins: List[Dict[str, str]] = []

    pdup = round((1 - data["nrows_wo_dups"] / data["nrows"]) * 100, 2) if data["nrows"] else 0
    if pdup > cfg.insight.duplicates__threshold:
        ndup = data["nrows"] - data["nrows_wo_dups"]
        ins.append({"Duplicates": f"Dataset has {ndup} ({pdup}%) duplicate rows"})

    for *cols, test_result in data.get("ks_tests", []):
        if test_result > cfg.insight.similar_distribution__threshold:
            msg = f"/*start*/{cols[0]}/*end*/ and /*start*/{cols[1]}/*end*/ have similar distributions"
            ins.append({"Similar Distribution": msg})

    data.pop("ks_tests", None)

    return ins


def _get_pvalue(value: Any) -> float:
    try:
        return float(value[1])
    except Exception:
        try:
            return float(getattr(value, "pvalue"))
        except Exception:
            return float("nan")


def _format_cont_ins(col: str, data: Dict[str, Any], nrows: int, cfg: Config) -> Any:
    """
    Determine and format the insights for a continuous column
    """
    ins: List[Dict[str, str]] = []

    if _get_pvalue(data["chisq"]) > cfg.insight.uniform__threshold:
        ins.append({"Uniform": f"/*start*/{col}/*end*/ is uniformly distributed"})

    pmiss = round((1 - (data["npres"] / nrows)) * 100, 2) if nrows else 0
    if pmiss > cfg.insight.missing__threshold:
        nmiss = nrows - data["npres"]
        ins.append({"Missing": f"/*start*/{col}/*end*/ has {nmiss} ({pmiss}%) missing values"})

    if _get_pvalue(data["skew"]) < cfg.insight.skewed__threshold:
        ins.append({"Skewed": f"/*start*/{col}/*end*/ is skewed"})

    pinf = round((data["npres"] - data["nreals"]) / nrows * 100, 2) if nrows else 0
    if pinf >= cfg.insight.infinity__threshold:
        ninf = data["npres"] - data["nreals"]
        ins.append({"Infinity": f"/*start*/{col}/*end*/ has {ninf} ({pinf}%) infinite values"})

    pzero = round(data["nzero"] / nrows * 100, 2) if nrows else 0
    if pzero > cfg.insight.zeros__threshold:
        nzero = data["nzero"]
        ins.append({"Zeros": f"/*start*/{col}/*end*/ has {nzero} ({pzero}%) zeros"})

    pneg = round(data["nneg"] / nrows * 100, 2) if nrows else 0
    if pneg > cfg.insight.negatives__threshold:
        nneg = data["nneg"]
        ins.append({"Negatives": f"/*start*/{col}/*end*/ has {nneg} ({pneg}%) negatives"})

    if _get_pvalue(data["norm"]) > cfg.insight.normal__threshold:
        ins.append({"Normal": f"/*start*/{col}/*end*/ is normally distributed"})

    ins_msg_list = [list(insight.values())[0] for insight in ins]

    return ins_msg_list, ins


def _format_nom_ins(col: str, data: Dict[str, Any], nrows: int, cfg: Config) -> Any:
    """
    Determine and format the insights for a nominal column
    """
    ins: List[Dict[str, str]] = []

    if _get_pvalue(data["chisq"]) > cfg.insight.uniform__threshold:
        ins.append({"Uniform": f"/*start*/{col}/*end*/ is uniformly distributed"})

    pmiss = round((1 - (data["npres"] / nrows)) * 100, 2) if nrows else 0
    if pmiss > cfg.insight.missing__threshold:
        nmiss = nrows - data["npres"]
        ins.append({"Missing": f"/*start*/{col}/*end*/ has {nmiss} ({pmiss}%) missing values"})

    if data["nuniq"] > cfg.insight.high_cardinality__threshold:
        uniq = data["nuniq"]
        msg = f"/*start*/{col}/*end*/ has a high cardinality: {uniq} distinct values"
        ins.append({"High Cardinality": msg})

    if data["nuniq"] == cfg.insight.constant__threshold and "bar" in data and len(data["bar"]) > 0:
        val = data["bar"].index[0]
        ins.append({"Constant": f'/*start*/{col}/*end*/ has constant value "{val}"'})

    if data["min_len"] == data["max_len"]:
        length = data["min_len"]
        ins.append({"Constant Length": f"/*start*/{col}/*end*/ has constant length {length}"})

    if data["nuniq"] == data["npres"]:
        ins.append({"Unique": f"/*start*/{col}/*end*/ has all distinct values"})

    ins_msg_list = [list(ins.values())[0] for ins in ins]

    return ins_msg_list, ins


def _insight_pagination(ins: List[Dict[str, str]]) -> Dict[int, List[Dict[str, str]]]:
    """
    Set the insight display order and paginate the insights
    """
    ins_order = [
        "Uniform",
        "Similar Distribution",
        "Missing",
        "Skewed",
        "Infinity",
        "Duplicates",
        "Normal",
        "High Cardinality",
        "Constant",
        "Constant Length",
        "Unique",
        "Negatives",
        "Zeros",
    ]
    ins.sort(key=lambda x: ins_order.index(list(x.keys())[0]))
    page_count = int(np.ceil(len(ins) / 10))
    paginated_ins: Dict[int, List[Dict[str, str]]] = dict()
    for i in range(1, page_count + 1):
        paginated_ins[i] = ins[(i - 1) * 10 : i * 10]

    return paginated_ins

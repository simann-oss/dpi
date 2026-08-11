"""
Computations for plot(df, x)
"""

from typing import Any, Dict, List, Optional, Union

import math
import dask
import dask.array as da
import dask.dataframe as dd
import numpy as np
import pandas as pd
from scipy.stats import chisquare as scipy_chisquare
from scipy.stats import kurtosis as scipy_kurtosis
from scipy.stats import normaltest as scipy_normaltest
from scipy.stats import skew as scipy_skew
from nltk.stem import PorterStemmer, WordNetLemmatizer

from ....assets.english_stopwords import english_stopwords as ess
from ...configs import Config
from ...dtypes_v2 import (
    Continuous,
    DateTime,
    DTypeDef,
    Nominal,
    SmallCardNum,
    GeoGraphy,
    GeoPoint,
    LatLong,
)
from ...intermediate import Intermediate
from ...eda_frame import EDAFrame
from .common import gen_new_df_with_used_cols
from ...utils import _calc_line_dt, gaussian_kde


def compute_univariate(
    df: Union[dd.DataFrame, pd.DataFrame],
    col: Union[str, LatLong],
    cfg: Config,
    dtype: Optional[DTypeDef],
) -> Intermediate:
    """
    Compute functions for plot(df, x)
    """

    new_col_names, ndf = gen_new_df_with_used_cols(df, col, None, None)
    x = new_col_names[col]
    if x is None:
        raise ValueError

    frame = EDAFrame(ndf, dtype)
    col_dtype = frame.get_eda_dtype(x)

    if isinstance(col_dtype, (Nominal, GeoPoint, SmallCardNum)):
        srs = frame.get_col_as_str(x)
        (data,) = dask.compute(nom_comps(srs, cfg))
        return Intermediate(col=x, data=data, visual_type="categorical_column")

    elif isinstance(col_dtype, Continuous):
        (data,) = dask.compute(cont_comps(frame.frame[x], cfg))
        return Intermediate(col=x, data=data, visual_type="numerical_column")

    elif isinstance(col_dtype, DateTime):
        data_dt: List[Any] = []
        data_dt.append(dask.delayed(calc_stats_dt)(frame.frame[x]))
        if cfg.line.enable:
            data_dt.append(dask.delayed(_calc_line_dt)(frame.frame[[x]], cfg.line.unit))
            data, line = dask.compute(*data_dt)
        else:
            data = dask.compute(*data_dt)[0]
            line = []
        return Intermediate(
            col=x,
            data=data,
            line=line,
            visual_type="datetime_column",
        )
    elif isinstance(col_dtype, GeoGraphy):
        (data,) = dask.compute(nom_comps(frame.frame[x], cfg))
        return Intermediate(col=x, data=data, visual_type="geography_column")
    else:
        raise ValueError(f"unprocessed type. col:{x}, type:{col_dtype}")


def _to_pandas_series(srs: Union[dd.Series, pd.Series]) -> pd.Series:
    """Convert a Dask or pandas Series to a pandas Series."""
    if isinstance(srs, dd.Series):
        return srs.compute()
    return srs


def _safe_normaltest(values: np.ndarray) -> Any:
    """Run scipy normaltest, returning nan values when the sample is too small."""
    if len(values) < 8:
        return (np.nan, np.nan)
    return scipy_normaltest(values)


def nom_comps(srs: dd.Series, cfg: Config) -> Dict[str, Any]:
    """
    All computations required for plot(df, Nominal). Assume srs is string column.
    """
    data: Dict[str, Any] = dict()

    psrs = _to_pandas_series(srs)
    data["nrows"] = len(psrs)
    psrs = psrs.dropna().astype(str)

    grps = psrs.value_counts(sort=False)
    grps.name = psrs.name
    data["geo"] = grps
    data["nuniq"] = len(grps)

    if cfg.bar.enable or cfg.pie.enable or cfg.value_table.enable:
        data["bar"] = (
            grps.nlargest(cfg.bar.bars) if cfg.bar.sort_descending else grps.nsmallest(cfg.bar.bars)
        )

        if cfg.bar.bars == cfg.pie.slices and cfg.bar.sort_descending == cfg.pie.sort_descending:
            data["pie"] = data["bar"]
        else:
            data["pie"] = (
                grps.nlargest(cfg.pie.slices)
                if cfg.pie.sort_descending
                else grps.nsmallest(cfg.pie.slices)
            )

        if cfg.bar.bars == cfg.value_table.ngroups and cfg.bar.sort_descending:
            data["value_table"] = data["bar"]
        elif cfg.pie.slices == cfg.value_table.ngroups and cfg.pie.sort_descending:
            data["value_table"] = data["pie"]
        else:
            data["value_table"] = grps.nlargest(cfg.value_table.ngroups)

        if cfg.insight.enable:
            data["chisq"] = scipy_chisquare(grps.values) if len(grps) else (np.nan, np.nan)

    # Rename counts so reset_index() doesn't collide with the index name
    df = grps.rename("cnt").reset_index()
    if cfg.stats.enable or cfg.value_table.enable:
        data.update(_calc_nom_stats(psrs, df, data["nrows"], data["nuniq"]))
    elif cfg.wordfreq.enable and cfg.insight.enable:
        data["len_stats"] = {"Minimum": psrs.str.len().min(), "Maximum": psrs.str.len().max()}
    if cfg.wordlen.enable:
        lens = psrs.str.len()
        if len(lens) == 0 or lens.min() == lens.max():
            bins = np.linspace(0, max(float(lens.max()) if len(lens) else 1.0, 1.0), cfg.wordlen.bins + 1)
            counts = np.zeros(cfg.wordlen.bins, dtype=int)
        else:
            counts, bins = np.histogram(lens, cfg.wordlen.bins, (lens.min(), lens.max()))
        data["len_hist"] = (counts, bins)
    if cfg.wordcloud.enable or cfg.wordfreq.enable:
        if all(
            getattr(cfg.wordcloud, att) == getattr(cfg.wordfreq, att)
            for att in ("top_words", "stopword", "stem", "lemmatize")
        ):
            word_freqs = _calc_word_freq(
                df,
                cfg.wordfreq.top_words,
                cfg.wordfreq.stopword,
                cfg.wordfreq.lemmatize,
                cfg.wordfreq.stem,
            )
            data["word_cnts_cloud"] = word_freqs["word_cnts"]
            data["nuniq_words_cloud"] = word_freqs["nuniq_words"]
        else:
            word_freqs = _calc_word_freq(
                df.copy(),
                cfg.wordfreq.top_words,
                cfg.wordfreq.stopword,
                cfg.wordfreq.lemmatize,
                cfg.wordfreq.stem,
            )
            word_freqs_cloud = _calc_word_freq(
                df,
                cfg.wordcloud.top_words,
                cfg.wordcloud.stopword,
                cfg.wordcloud.lemmatize,
                cfg.wordcloud.stem,
            )
            data["word_cnts_cloud"] = word_freqs_cloud["word_cnts"]
            data["nuniq_words_cloud"] = word_freqs_cloud["nuniq_words"]

        data["word_cnts_freq"] = word_freqs["word_cnts"]
        data["nwords_freq"] = word_freqs["nwords"]

    return data


def cont_comps(srs: dd.Series, cfg: Config) -> Dict[str, Any]:
    """
    All computations required for plot(df, Continuous)
    """
    data: Dict[str, Any] = {}

    psrs = pd.to_numeric(_to_pandas_series(srs), errors="coerce")
    data["nrows"] = len(psrs)
    psrs = psrs.dropna()
    data["npres"] = len(psrs)
    psrs = psrs[~psrs.isin({np.inf, -np.inf})]

    if len(psrs) == 0:
        hist_range = (0.0, 1.0)
        hist_values = np.array([], dtype=float)
    else:
        minv = float(psrs.min())
        maxv = float(psrs.max())
        if math.isclose(minv, maxv):
            hist_range = (minv - 0.5, maxv + 0.5)
        else:
            hist_range = (minv, maxv)
        hist_values = psrs.to_numpy(dtype=float)

    if cfg.hist.enable or cfg.qqnorm.enable and cfg.insight.enable:
        data["hist"] = np.histogram(hist_values, cfg.hist.bins, hist_range)
        if cfg.insight.enable:
            data["norm"] = _safe_normaltest(data["hist"][0])
    if cfg.hist.enable and cfg.insight.enable:
        data["chisq"] = scipy_chisquare(data["hist"][0]) if data["hist"][0].sum() else (np.nan, np.nan)

    if cfg.qqnorm.enable:
        data["qntls"] = psrs.quantile(np.linspace(0.01, 0.99, 99))
    elif cfg.stats.enable:
        data["qntls"] = psrs.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    elif cfg.box.enable:
        data["qntls"] = psrs.quantile([0.25, 0.5, 0.75])
    if cfg.stats.enable or cfg.hist.enable and cfg.insight.enable:
        data["skew"] = scipy_skew(hist_values) if len(hist_values) else np.nan
    if cfg.stats.enable or cfg.qqnorm.enable:
        data["mean"] = float(psrs.mean()) if len(psrs) else np.nan
        data["std"] = float(psrs.std()) if len(psrs) else np.nan
    if cfg.stats.enable:
        data["min"] = float(psrs.min()) if len(psrs) else np.nan
        data["max"] = float(psrs.max()) if len(psrs) else np.nan
        data["nreals"] = len(psrs)
        data["nzero"] = int((psrs == 0).sum())
        data["nneg"] = int((psrs < 0).sum())
        data["kurt"] = scipy_kurtosis(hist_values) if len(hist_values) else np.nan
        data["mem_use"] = int(psrs.memory_usage(deep=True))
    if cfg.kde.enable:
        if len(psrs) > 1 and not math.isclose(float(psrs.min()), float(psrs.max())):
            data["dens"] = np.histogram(hist_values, cfg.kde.bins, hist_range, density=True)
            data["kde"] = gaussian_kde(psrs.sample(min(1000, len(psrs)), random_state=0).to_numpy())
        else:
            data["kde"] = None
    if cfg.box.enable:
        data.update(_calc_box(psrs, data["qntls"], cfg))
    if cfg.value_table.enable:
        value_counts = psrs.value_counts(sort=False)
        data["nuniq"] = len(value_counts)
        data["value_table"] = value_counts.nlargest(cfg.value_table.ngroups)
    elif cfg.stats.enable:
        data["nuniq"] = int(psrs.nunique())

    return data


def _calc_box(srs: Union[dd.Series, pd.Series], qntls: Any, cfg: Config) -> Dict[str, Any]:
    """
    Box plot calculations
    """
    psrs = _to_pandas_series(srs) if isinstance(srs, dd.Series) else srs
    psrs = pd.to_numeric(psrs, errors="coerce").dropna()

    data = {f"qrtl{i + 1}": qntls.loc[qnt] for i, qnt in enumerate((0.25, 0.5, 0.75))}

    iqr = data["qrtl3"] - data["qrtl1"]
    srs_iqr = psrs[psrs.between(data["qrtl1"] - 1.5 * iqr, data["qrtl3"] + 1.5 * iqr)]
    data["lw"], data["uw"] = srs_iqr.min(), srs_iqr.max()

    otlrs = psrs[~psrs.between(data["qrtl1"] - 1.5 * iqr, data["qrtl3"] + 1.5 * iqr)]
    data["otlrs"] = otlrs.sample(min(100, len(otlrs)), random_state=0).values if len(otlrs) else np.array([])
    if cfg.insight.enable:
        data["notlrs"] = len(otlrs)

    return data


def _calc_word_freq(
    df: pd.DataFrame,
    top_words: int,
    stopword: bool,
    lemmatize: bool,
    stem: bool,
) -> Dict[str, Any]:
    """
    Parse a categorical column of text data into words, then compute
    the frequency distribution of words and the total number of words.
    """
    if df.empty:
        return {"word_cnts": pd.Series(dtype=float), "nwords": 0, "nuniq_words": 0}

    col = df.columns[0]
    cnt_col = df.columns[1]

    regex = rf"\b(?:{'|'.join(ess)})\b|[^\w+ ]" if stopword else r"[^\w+ ]"
    df[col] = df[col].astype(str).str.replace(regex, "", regex=True).str.lower().str.split()
    df = df.explode(col)
    df = df.dropna(subset=[col])

    if lemmatize:
        df[col] = df[col].apply(WordNetLemmatizer().lemmatize)
    if stem:
        df[col] = df[col].apply(PorterStemmer().stem)

    word_cnts = df.groupby(col)[cnt_col].sum()
    nwords = word_cnts.sum()
    nuniq_words = len(word_cnts)
    fnl_word_cnts = word_cnts.nlargest(top_words)

    return {"word_cnts": fnl_word_cnts, "nwords": nwords, "nuniq_words": nuniq_words}


def _calc_nom_stats(
    srs: pd.Series,
    df: pd.DataFrame,
    nrows: int,
    nuniq: int,
) -> Dict[str, Any]:
    """
    Calculate statistics for a nominal column
    """
    stats = {
        "nrows": nrows,
        "npres": len(srs),
        "nuniq": nuniq,
        "mem_use": int(srs.memory_usage(deep=True)),
        "first_rows": srs.reset_index(drop=True).loc[:4],
    }
    leng = {
        "Mean": srs.str.len().mean(),
        "Standard Deviation": srs.str.len().std(),
        "Median": srs.str.len().quantile(0.5),
        "Minimum": srs.str.len().min(),
        "Maximum": srs.str.len().max(),
    }
    grp, col = df.columns
    df[grp] = df[grp].astype(str)
    lc_cnt = (df[grp].str.count(r"[a-z]") * df[col]).sum()
    uc_cnt = (df[grp].str.count(r"[A-Z]") * df[col]).sum()
    letter = {
        "Count": lc_cnt + uc_cnt,
        "Lowercase Letter": lc_cnt,
        "Space Separator": (df[grp].str.count(r"[ ]") * df[col]).sum(),
        "Uppercase Letter": uc_cnt,
        "Dash Punctuation": (df[grp].str.count(r"[-]") * df[col]).sum(),
        "Decimal Number": (df[grp].str.count(r"[0-9]") * df[col]).sum(),
    }

    return {"stats": stats, "len_stats": leng, "letter_stats": letter}


def calc_stats_dt(srs: dd.Series) -> Dict[str, str]:
    """
    Calculate stats from a datetime column
    """
    psrs = _to_pandas_series(srs)
    size = len(psrs)
    count = psrs.count()
    uniq_count = psrs.nunique()
    overview_dict = {
        "Distinct Count": uniq_count,
        "Approximate Unique (%)": uniq_count / count if count else np.nan,
        "Missing": size - count,
        "Missing (%)": 1 - (count / size) if size else np.nan,
        "Memory Size": int(psrs.memory_usage(deep=True)),
        "Minimum": psrs.min(),
        "Maximum": psrs.max(),
    }

    return overview_dict

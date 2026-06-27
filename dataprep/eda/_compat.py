"""
Compatibility helpers for modern dependency versions.

This module keeps the existing DataPrep EDA code working across the supported
modern dependency range without forcing broad changes through every renderer at
once. It is imported early from dataprep.eda.__init__ before modules import
Bokeh models directly.
"""

from __future__ import annotations

import importlib
import sys
import types
from typing import Any, Dict, Iterable, Optional, Tuple, Union


def install() -> None:
    """Install runtime compatibility shims for supported dependency versions."""
    _install_numpy_compat()
    _install_pandas_compat()
    _install_dask_compat()
    _install_bokeh_compat()


def _coerce_lazy_scalar(value: Any) -> Any:
    """Compute Dask scalar-like values when they are used by eager APIs."""
    if hasattr(value, "compute"):
        return value.compute()

    return value


def _coerce_histogram_range(range_value: Any) -> Any:
    """Compute lazy histogram range bounds for NumPy/Dask histogram compatibility."""
    if not isinstance(range_value, (tuple, list)) or len(range_value) != 2:
        return range_value

    left, right = range_value
    if hasattr(left, "compute") or hasattr(right, "compute"):
        try:
            import dask

            left, right = dask.compute(left, right)
        except Exception:
            left = _coerce_lazy_scalar(left)
            right = _coerce_lazy_scalar(right)

    return (left, right)


def _install_numpy_compat() -> None:
    """Restore a few removed NumPy aliases used by older DataPrep code paths."""
    try:
        import numpy as np
    except ImportError:
        return

    aliases: Dict[str, Any] = {
        "Inf": np.inf,
        "Infinity": np.inf,
        "NaN": np.nan,
        "float_": np.float64,
        "int_": np.int64,
        "complex_": np.complex128,
    }

    for name, value in aliases.items():
        if not hasattr(np, name):
            setattr(np, name, value)

    if not getattr(np, "_dataprep_histogram_patched", False):
        original_histogram = np.histogram

        def _histogram_compat(
            a: Any,
            bins: Any = 10,
            range: Optional[Tuple[Any, Any]] = None,
            density: Optional[bool] = None,
            weights: Any = None,
        ) -> Any:
            return original_histogram(
                a,
                bins=bins,
                range=_coerce_histogram_range(range),
                density=density,
                weights=weights,
            )

        setattr(np, "histogram", _histogram_compat)
        setattr(np, "_dataprep_histogram_patched", True)


def _install_pandas_compat() -> None:
    """Provide pandas append shims removed in pandas 2.0."""
    try:
        import pandas as pd
    except ImportError:
        return

    if not hasattr(pd.DataFrame, "append"):

        def _coerce_dataframe_append_item(item: Any) -> Any:
            if isinstance(item, dict):
                return pd.DataFrame([item])
            if isinstance(item, pd.Series):
                return item.to_frame().T
            return item

        def _dataframe_append(
            self: Any,
            other: Any,
            ignore_index: bool = False,
            verify_integrity: bool = False,
            sort: bool = False,
        ) -> Any:
            if isinstance(other, (list, tuple)):
                pieces = [self] + [_coerce_dataframe_append_item(item) for item in other]
            else:
                pieces = [self, _coerce_dataframe_append_item(other)]

            return pd.concat(
                pieces,
                ignore_index=ignore_index,
                verify_integrity=verify_integrity,
                sort=sort,
            )

        setattr(pd.DataFrame, "append", _dataframe_append)

    if not hasattr(pd.Series, "append"):

        def _series_append(
            self: Any,
            to_append: Union[Any, Iterable[Any]],
            ignore_index: bool = False,
            verify_integrity: bool = False,
        ) -> Any:
            if isinstance(to_append, (list, tuple)):
                pieces = [self] + list(to_append)
            else:
                pieces = [self, to_append]

            return pd.concat(
                pieces,
                ignore_index=ignore_index,
                verify_integrity=verify_integrity,
            )

        setattr(pd.Series, "append", _series_append)


def _install_scalar_compat_method(scalar_cls: Any, name: str, func: Any, force: bool = False) -> None:
    """Patch a scalar class method if it is safe to do so."""
    if scalar_cls is None or scalar_cls is object:
        return

    if not isinstance(scalar_cls, type):
        return

    if hasattr(scalar_cls, name) and not force:
        return

    try:
        setattr(scalar_cls, name, func)
    except TypeError:
        return


def _install_dask_compat() -> None:
    """Provide small Dask compatibility shims for newer dataframe implementations."""
    try:
        import dask

        dask.config.set({"dataframe.convert-string": False})
    except ImportError:
        return

    try:
        import dask.array as da
        import dask.dataframe as dd
    except ImportError:
        return

    if not getattr(da, "_dataprep_histogram_patched", False):
        original_da_histogram = da.histogram

        def _da_histogram_compat(
            a: Any,
            bins: Any = None,
            range: Optional[Tuple[Any, Any]] = None,
            normed: bool = False,
            weights: Any = None,
            density: Optional[bool] = None,
        ) -> Any:
            return original_da_histogram(
                a,
                bins=bins,
                range=_coerce_histogram_range(range),
                normed=normed,
                weights=weights,
                density=density,
            )

        setattr(da, "histogram", _da_histogram_compat)
        setattr(da, "_dataprep_histogram_patched", True)

    core = getattr(dd, "core", None)
    dd_scalar_cls = getattr(dd, "Scalar", None)

    if core is not None and not hasattr(core, "Scalar") and isinstance(dd_scalar_cls, type):
        try:
            setattr(core, "Scalar", dd_scalar_cls)
        except TypeError:
            pass

    scalar_classes = {
        dd_scalar_cls,
        getattr(core, "Scalar", None) if core is not None else None,
    }

    def _unique(self: Any) -> Any:
        return self

    def _any(self: Any, *args: Any, **kwargs: Any) -> Any:
        return self

    for scalar_cls in scalar_classes:
        _install_scalar_compat_method(scalar_cls, "unique", _unique, force=True)
        _install_scalar_compat_method(scalar_cls, "any", _any, force=True)

    series_cls = getattr(dd, "Series", None)
    if series_cls is not None and not hasattr(series_cls, "nunique_approx"):

        def _nunique_approx(self: Any, split_every: Any = None) -> Any:
            try:
                if split_every is not None:
                    return self.nunique(split_every=split_every)
                return self.nunique()
            except TypeError:
                return self.nunique()

        setattr(series_cls, "nunique_approx", _nunique_approx)


def _normalize_figure_kwargs(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Translate Bokeh 2 sizing keyword names to Bokeh 3 names."""
    normalized = dict(kwargs)

    if "plot_width" in normalized:
        plot_width = normalized.pop("plot_width")
        normalized.setdefault("width", plot_width)

    if "plot_height" in normalized:
        plot_height = normalized.pop("plot_height")
        normalized.setdefault("height", plot_height)

    return normalized


def _make_legacy_size_property(new_name: str) -> property:
    def _get(self: Any) -> Any:
        return getattr(self, new_name)

    def _set(self: Any, value: Any) -> None:
        setattr(self, new_name, value)

    return property(_get, _set)


def _install_bokeh_compat() -> None:
    """Patch Bokeh 3 APIs to support the older Bokeh 2 names used in EDA renderers."""
    try:
        import bokeh.models as models
        import bokeh.plotting as plotting
    except ImportError:
        return

    figure_cls = getattr(plotting, "Figure", None)

    try:
        figure_module = importlib.import_module("bokeh.plotting._figure")
        modern_figure_cls = getattr(figure_module, "figure", None)
        if isinstance(modern_figure_cls, type):
            figure_cls = modern_figure_cls
            setattr(plotting, "Figure", figure_cls)
    except ImportError:
        pass

    if isinstance(figure_cls, type):
        if not getattr(figure_cls, "_dataprep_legacy_init_patched", False):
            original_init = figure_cls.__init__

            def _legacy_init(self: Any, *args: Any, **kwargs: Any) -> None:
                original_init(self, *args, **_normalize_figure_kwargs(kwargs))

            setattr(figure_cls, "__init__", _legacy_init)
            setattr(figure_cls, "_dataprep_legacy_init_patched", True)

        if not hasattr(figure_cls, "plot_width"):
            setattr(figure_cls, "plot_width", _make_legacy_size_property("width"))

        if not hasattr(figure_cls, "plot_height"):
            setattr(figure_cls, "plot_height", _make_legacy_size_property("height"))

    original_figure_callable = getattr(plotting, "figure", None)
    if (
        original_figure_callable is not None
        and original_figure_callable is not figure_cls
        and not getattr(plotting, "_dataprep_figure_callable_patched", False)
    ):

        def _legacy_figure(*args: Any, **kwargs: Any) -> Any:
            return original_figure_callable(*args, **_normalize_figure_kwargs(kwargs))

        setattr(plotting, "figure", _legacy_figure)
        setattr(plotting, "_dataprep_figure_callable_patched", True)

    try:
        panel_model = getattr(models, "TabPanel")
    except AttributeError:
        panel_model = getattr(models, "Panel", None)

    if panel_model is not None:
        setattr(models, "Panel", panel_model)

    tabs_model = getattr(models, "Tabs", None)

    widgets_module: Any
    try:
        widgets_module = importlib.import_module("bokeh.models.widgets")
    except ImportError:
        widgets_module = types.ModuleType("bokeh.models.widgets")
        sys.modules["bokeh.models.widgets"] = widgets_module

    if panel_model is not None:
        setattr(widgets_module, "Panel", panel_model)
    if tabs_model is not None:
        setattr(widgets_module, "Tabs", tabs_model)

    if not hasattr(models, "FuncTickFormatter"):
        custom_js_tick_formatter = getattr(models, "CustomJSTickFormatter", None)
        if custom_js_tick_formatter is not None:
            setattr(models, "FuncTickFormatter", custom_js_tick_formatter)


install()

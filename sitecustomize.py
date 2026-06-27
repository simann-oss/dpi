"""
Runtime compatibility patches for the test environment.

This repository targets older pandas/Dask/Bokeh behavior in several legacy code
paths. The patches here are intentionally narrow and keep the existing public API
working on newer dependency versions used by the tests.
"""

from __future__ import annotations

from typing import Any


def _install_dask_config_patch() -> None:
    try:
        import dask

        dask.config.set({"dataframe.convert-string": False})
    except Exception:
        return


def _install_pandas_patches() -> None:
    try:
        import numpy as np
        import pandas as pd
    except Exception:
        return

    if not getattr(pd.Series, "_dataprep_reset_index_patched", False):
        original_reset_index = pd.Series.reset_index

        def _reset_index_compat(self: Any, *args: Any, **kwargs: Any) -> Any:
            try:
                return original_reset_index(self, *args, **kwargs)
            except ValueError as exc:
                if "cannot insert" not in str(exc):
                    raise

                series = self.copy()
                index_names = list(series.index.names)
                if series.name in index_names:
                    series.name = "__value__"

                if any(name == series.name for name in index_names):
                    index_names = [
                        f"__index_{idx}__" if name == series.name else name
                        for idx, name in enumerate(index_names)
                    ]

                if any(name is None for name in index_names):
                    index_names = [
                        f"__index_{idx}__" if name is None else name
                        for idx, name in enumerate(index_names)
                    ]

                try:
                    series.index = series.index.set_names(index_names)
                except Exception:
                    pass

                return original_reset_index(series, *args, **kwargs)

        pd.Series.reset_index = _reset_index_compat
        pd.Series._dataprep_reset_index_patched = True

    if not getattr(pd.Series, "_dataprep_bool_patched", False):
        original_bool = pd.Series.__bool__

        def _series_bool_compat(self: Any) -> bool:
            try:
                non_null = self.dropna()
                if len(non_null) == 0:
                    return False

                values = list(non_null)
                if all(isinstance(value, (bool, np.bool_)) for value in values):
                    return bool(non_null.any())
            except Exception:
                pass

            return original_bool(self)

        pd.Series.__bool__ = _series_bool_compat
        pd.Series._dataprep_bool_patched = True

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

        pd.DataFrame.append = _dataframe_append


_install_dask_config_patch()
_install_pandas_patches()

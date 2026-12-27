"""
Select patches by the labels of their text coordinates.

The index states the smallest and largest label of a text coordinate, in text
order. They rule patches out, and tell all where they are equal. Any other
patch is cut as it loads, so its row states nothing exact of what is left.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from functools import lru_cache

import numpy as np
import pandas as pd

from dascore.exceptions import InvalidSpoolQueryError
from dascore.utils.misc import glob_to_regex


def as_labels(value) -> str | list[str] | re.Pattern | None:
    """The labels or pattern a selector names, or None for any other selector."""
    if isinstance(value, np.ndarray) and value.ndim == 1:
        value = value.tolist()
    if isinstance(value, set | frozenset) and all(isinstance(x, str) for x in value):
        value = sorted(value)
    if isinstance(value, list) and all(isinstance(x, str) for x in value):
        return [str(x) for x in value]
    return value if isinstance(value, str | re.Pattern) else None


def label_names(residuals) -> list[str]:
    """The coordinates of which residual selections take labels."""
    pairs = (x for coords, *_ in residuals for x in coords.items())
    return [name for name, value in pairs if as_labels(value) is not None]


def without_labels(residuals) -> tuple:
    """A view's residual selections less those by label; the same if none is."""
    if not label_names(residuals):
        return residuals
    kept = (
        ({k: v for k, v in coords.items() if as_labels(v) is None}, *flags)
        for coords, *flags in residuals
    )
    return tuple(x for x in kept if x[0])


def left_to_cut(selectors: Mapping, residuals, coords) -> dict:
    """The selectors a manager holds, less those along a dimension labels emptied."""
    sizes = zip(coords.dims, coords.shape, strict=True)
    empty = {x for x, size in sizes if not size} if label_names(residuals) else set()
    held = coords.dim_map
    return {k: v for k, v in selectors.items() if k in held and not empty & {*held[k]}}


def label_query(labels: str | list[str] | re.Pattern) -> str:
    """The labels or pattern as `may_hold_label` takes them."""
    if isinstance(labels, re.Pattern):
        return json.dumps({"pattern": labels.pattern, "flags": labels.flags})
    return json.dumps(labels)


@lru_cache(maxsize=16)
def _tests(query: str) -> tuple[Callable, Callable]:
    """What tells if one label matches, and if any between two others may."""
    value = json.loads(query)
    if isinstance(value, dict):
        return re.compile(**value).search, lambda low, high: True
    if isinstance(value, str) and (parts := re.split(r"[*?[]", value))[1:]:
        start = parts[0]  # which all labels matching a glob share
        size = len(start)
        near = lambda low, high: low[:size] <= start <= high  # noqa: E731
        return glob_to_regex(value).match, near
    names = [value] if isinstance(value, str) else value
    globs = [_tests(json.dumps(x)) for x in names if {*x} & {*"*?["}]
    return (
        lambda low: low in names or any(x(low) for x, _ in globs),
        lambda low, high: (
            any(low <= x <= high for x in names)
            or any(near(low, high) for _, near in globs)
        ),
    )


def may_hold_label(query: str, low: str, high: str | None) -> bool:
    """
    Whether a coordinate from ``low`` to ``high`` may hold a selected label.

    The index's queries call it. It is exact where the ends are equal, and
    true where the last is unknown.
    """
    if high is None:
        return True
    matches, near = _tests(query)
    return bool(matches(low) if low == high else near(low, high))


def _on(df: pd.DataFrame, name: str, dims: str) -> np.ndarray:
    """Whether each row holds ``name`` along one of ``dims``."""
    cells = df.get(f"_{name}_dims", pd.Series(index=df.index, dtype=object))
    wanted = {*dims.split(",")}
    on = {x for x in cells.dropna().unique() if wanted & {*x.split(",")}}
    return cells.isin(on).to_numpy()


def label_cuts(df: pd.DataFrame, residuals) -> dict[str, np.ndarray]:
    """The rows selections by label may cut, by the dimensions they cut."""
    out: dict[str, np.ndarray] = {}
    for name in label_names(residuals):
        if (cells := df.get(f"_{name}_dims")) is None:
            continue
        several = (df[f"{name}_min"] != df[f"{name}_max"]).to_numpy()
        for dims in cells.dropna().unique():
            if (rows := several & (cells == dims).to_numpy()).any():
                out[dims] = out.get(dims, False) | rows
    return out


def check_positions(df: pd.DataFrame, residuals) -> None:
    """Raise where a selection counts from samples only loading can tell."""
    for num, (coords, *flags) in enumerate(residuals):
        cuts = label_cuts(df, residuals[:num]) if any(flags) else {}
        for name in coords:
            if any((_on(df, name, dims) & rows).any() for dims, rows in cuts.items()):
                msg = (
                    f"Cannot select {name!r} with samples=True or relative=True after "
                    "a selection by label which may cut the same dimension. Select by "
                    "label last, or call Spool.load_coords between the two."
                )
                raise InvalidSpoolQueryError(msg)


def with_label_cuts(df: pd.DataFrame, residuals) -> pd.DataFrame:
    """
    State what labels may cut as unknown.

    A dimension keeps its range, which bounds what is left of it.
    """
    # Circular import: chunk planning uses the catalog.
    from dascore.utils._chunk_plan import _forget  # noqa: PLC0415

    cuts = label_cuts(df, residuals)
    names = [x[1:-5] for x in map(str, df) if x[0] == "_" and x.endswith("_dims")]
    for dims, rows in cuts.items():
        df = df.assign(_modified=df.get("_modified", False) | rows)
        for name in names:
            mine = df.index[rows & _on(df, name, dims)]
            if name not in dims.split(","):
                _forget(df, name, mine)
            elif len(mine):
                df.loc[mine, [f"{name}_step", f"_{name}_grid"]] = None
    return df

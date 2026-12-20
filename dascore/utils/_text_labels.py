"""
Select patches by the labels of their text coordinates.

The index states a text coordinate's first and last label and how many it
holds, which often tells what a selection keeps: equal ends are its only label,
two labels are its ends, and none lies outside them. Where that can't tell, the
labels are read from the patch's source, without its data.
"""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from itertools import product
from typing import NamedTuple

import numpy as np
import pandas as pd

from dascore.utils._explicit_ranges import _select_manager, _source_manager

# sorts after every label, in SQLite as in Python
_LAST = chr(0x10FFFF)
# in place of a number of labels, where a selection may have dropped any of them
_FEWER = -1
# what a selection does to a row: from _CUT on, it may drop some of its labels
_GONE, _WHOLE, _CUT, _UNKNOWN = range(4)


def as_labels(value) -> str | list[str] | re.Pattern | None:
    """The labels or pattern a selector names, or None for any other selector."""
    if isinstance(value, np.ndarray) and value.ndim == 1:
        value = value.tolist()
    if isinstance(value, list) and all(isinstance(x, str) for x in value):
        return sorted({str(x) for x in value})
    return value if isinstance(value, str | re.Pattern) else None


def label_bounds(value) -> tuple[str, str]:
    """The least and greatest text a label selector can match."""
    if isinstance(value, str):
        fixed = re.split(r"[*?[]", value, maxsplit=1)[0]
        return fixed, value if fixed == value else fixed + _LAST
    return (value[0], value[-1]) if isinstance(value, list) and value else ("", _LAST)


def split_labels(residuals) -> tuple[tuple, tuple]:
    """Divide a view's residual selections into those by label and the others."""
    out: tuple[list, list] = [], []
    for coords, samples, relative in residuals:
        labels = {k: v for k, v in coords.items() if as_labels(v) is not None}
        others = {k: v for k, v in coords.items() if k not in labels}
        for part, mine in zip(out, (labels, others), strict=True):
            part.extend([(mine, samples, relative)] if mine else [])
    return tuple(out[0]), tuple(out[1])


class _Held(NamedTuple):
    """The labels a patch surely holds, and the ranges any others lie in."""

    labels: frozenset[str]
    spans: frozenset[tuple[str, str]]


def _stated(low, high, count) -> _Held:
    """What its ends and number of labels, if known, say a coordinate holds."""
    if pd.isnull(low):  # a cut left them unknown, or a patch lacks it
        low, high, count = "", _LAST, _FEWER
    if count == 0:
        return _Held(frozenset(), frozenset())
    # the ends of no labels at all are stored as "None"
    if low == high and (count > 0 or low != "None"):
        return _Held(frozenset([low]), frozenset())
    # the ends of fewer labels may be none of them
    ends = frozenset([low, high] if count > 0 else [])
    return _Held(ends, frozenset() if count == 2 else frozenset([(low, high)]))


def _held_labels(rows: pd.DataFrame, name: str, resolver) -> list[_Held]:
    """What each row's patch holds of a coordinate, a plan's as its members state."""
    columns = [rows[f"{name}_min"], rows[f"{name}_max"], rows[f"_{name}_count"]]
    memo: dict[tuple, _Held] = {}
    out = []
    for ends in zip(*(x.tolist() for x in columns), strict=True):
        if (held := memo.get(ends)) is None:
            held = memo[ends] = _stated(*ends)
        out.append(held)
    paths, unsure = rows["source_path"].astype(str), columns[-1].isna()
    for prefix, plan in getattr(resolver, "plan_entries", dict)().items():
        mine = np.flatnonzero(unsure & paths.str.startswith(prefix))
        mine = [x for x in mine if out[x].spans]
        outputs = _output_labels(plan, name) if mine else {}
        for index in mine:
            out[index] = outputs[int(paths.iloc[index].removeprefix(prefix))]
    return out


def _output_labels(plan, name: str) -> dict[int, _Held]:
    """What each of a plan's outputs holds of a coordinate, from its members' rows."""
    rows = plan.member_rows
    dims = rows[f"_{name}_dims"].fillna("").str.split(",")
    joined = [plan.dim in x for x in dims]
    out: dict[int, _Held] = {}
    held = _held_labels(rows, name, plan.loader)
    for output, join, mine in zip(rows["output_id"], joined, held, strict=True):
        had = out.setdefault(output, mine)
        if join:  # else its members are alike, or the first one's is kept
            out[output] = _Held(had.labels | mine.labels, had.spans | mine.spans)
    return out


def _judge(held: _Held, value) -> tuple[int, str | None, str | None]:
    """What selecting ``value`` does to a coordinate, and the ends it surely leaves."""
    # Circular import: coordinates are defined on top of the index's helpers.
    from dascore.core.coords import CoordString  # noqa: PLC0415

    labels, spans = sorted(held.labels), held.spans
    # matched by the coordinate's own rules, as the patch will be
    kept = CoordString(values=labels).select(value)[0].values.tolist() if labels else []
    low, high = label_bounds(value)
    ends = {*labels, *(x for span in spans for x in span)}
    # only a beginning, which matches all between its bounds
    if value == f"{low}*" and ends and all(low <= x <= high for x in ends):
        return _WHOLE, None, None
    if isinstance(value, list) or low == high:
        names = value if isinstance(value, list) else [value]
        inside = (
            names[bisect_left(names, x) : bisect_right(names, y)] for x, y in spans
        )
        unsure = any(not held.labels.issuperset(x) for x in inside)
    else:
        unsure = any(x <= high and low <= y for x, y in spans)
    if unsure:
        return _UNKNOWN, None, None
    if not kept:
        return _GONE, None, None
    if spans or len(kept) < len(labels):
        return _CUT, kept[0], kept[-1]
    return _WHOLE, *((kept[0], kept[0]) if len(kept) == 1 else (None, None))


class LabelCuts(NamedTuple):
    """What a view's selections by label keep of each of its rows."""

    # the rows keeping a label of each, and those which may lose one
    kept: np.ndarray
    cut: np.ndarray
    # by coordinate, the first and last label each row keeps, None if unsure
    ends: dict[str, np.ndarray]


def _dims_of(rows: pd.DataFrame, name: str) -> pd.Series:
    """The dimensions of a coordinate in each row, null where a patch lacks it."""
    blank = pd.Series(None, index=rows.index, dtype=object)
    return rows.get(f"_{name}_dims", blank).astype(object)


def _stating(rows: pd.DataFrame, what: str) -> list[str]:
    """The coordinates whose private ``what`` column the rows hold."""
    end = f"_{what}"
    columns = [str(x) for x in rows if str(x).startswith("_")]
    return [x[1 : -len(end)] for x in columns if x.endswith(end)]


def _share_dim(rows: pd.DataFrame, one: str, two: str) -> np.ndarray:
    """Whether two coordinates lie along a common dimension, in each row."""
    cells = [_dims_of(rows, x).fillna("").tolist() for x in (one, two)]
    pairs = list(zip(*cells, strict=True))
    told = {x: {*x[0].split(",")} & {*x[1].split(",")} - {""} for x in set(pairs)}
    return np.array([bool(told[x]) for x in pairs], dtype=bool)


def _labels_left(source, residuals, names) -> dict:
    """The coordinates ``names`` of a source after its selections, in order."""
    held = [x for x in names if x in source.coord_map]
    dims = {y for x in held for y in source.dim_map[x]}
    for coords, samples, relative in residuals:
        # the others leave each label, and nothing selects from no samples
        mine = {k: v for k, v in coords.items() if dims & {*source.dim_map.get(k, ())}}
        if all(len(source.coord_map[x]) for x in held):
            source = _select_manager(source, ((mine, samples, relative),))
    return {x: source.coord_map[x] for x in held}


def label_cuts(rows: pd.DataFrame, residuals, resolver, files: dict) -> LabelCuts:
    """
    Judge what the selections by label among ``residuals`` keep of each row.

    ``rows`` state their patches before any selection. The sources of those
    the index can't tell are read into ``files``.
    """
    by_label, by_range = split_labels(residuals)
    chosen = [(k, v) for coords, _, _ in by_label for k, v in coords.items()]
    others = {x for coords, _, _ in by_range for x in coords}
    ends = {x: np.full((len(rows), 2), None, dtype=object) for x, _ in chosen}
    kinds = np.full((len(chosen), len(rows)), _WHOLE)
    # whether the patch can be selected by label: `Patch.select` refuses a
    # coordinate with missing labels, or not on one dimension
    able = np.ones(len(rows), dtype=bool)
    for index, (name, value) in enumerate(chosen):
        dims = _dims_of(rows, name)
        # a patch without the coordinate loads as it is
        if not len(held := np.flatnonzero(dims.notna())):
            continue
        mine = rows.iloc[held]
        able[held] &= (mine[f"_{name}_coord_dtype"] != "object").to_numpy()
        able[held] &= [x != "" and "," not in x for x in dims.iloc[held]]
        memo: dict[_Held, tuple] = {}
        for row, labels in zip(held, _held_labels(mine, name, resolver), strict=True):
            if (told := memo.get(labels)) is None:
                told = memo[labels] = _judge(labels, value)
            kinds[index, row] = told[0]
            if told[1] is not None:
                ends[name][row] = told[1:]
    kept, cutting = (kinds != _GONE).all(axis=0), (kinds >= _CUT) | ~able
    unsure = (kinds == _UNKNOWN).any(axis=0)
    # two cuts along one dimension may leave no row in common
    for index, (name, _) in enumerate(chosen):
        for other in others:
            unsure |= cutting[index] & _share_dim(rows, name, other)
        for second, (other, _) in enumerate(chosen[:index]):
            both = cutting[index] & cutting[second]
            unsure |= both & _share_dim(rows, name, other)
    cut = cutting.any(axis=0)
    for row in np.flatnonzero(unsure & kept & able):
        source = _source_manager(resolver, rows.iloc[row].to_dict(), files)
        if source is None:  # loading says what its source lacks
            continue
        found = _labels_left(source, residuals, ends)
        kept[row] = all(len(x) for x in found.values())
        cut[row] = _select_manager(source, by_label).shape != source.shape
        for name, coord in found.items() if kept[row] else ():
            ends[name][row] = str(coord.min()), str(coord.max())
    return LabelCuts(kept, cut, ends)


def with_label_cuts(rows: pd.DataFrame, cuts: LabelCuts) -> pd.DataFrame:
    """
    State the labels left in the rows selections by label cut.

    Their other coordinates along the same dimension are cut too, where only
    the patch can say. One of a single label keeps it; any other is unknown,
    and a dimension keeps its ends, which bound what is left of it.
    """
    # Circular import: chunk planning uses the catalog.
    from dascore.utils._chunk_plan import _forget  # noqa: PLC0415

    at = rows.index.to_numpy()
    cut = cuts.cut[at]
    rows = rows.assign(_modified=rows.get("_modified", False) | cut)
    for name in _stating(rows, "dims"):
        low, high = f"{name}_min", f"{name}_max"
        mine = cut & np.any([_share_dim(rows, name, x) for x in cuts.ends], axis=0)
        if name in cuts.ends:
            ends = cuts.ends[name][at]
            told = pd.notna(ends[:, 0])
            rows.loc[told, [low, high]] = ends[told]
            rows.loc[mine, f"_{name}_def_key"] = None
            continue
        rides = mine & (rows[f"_{name}_dims"] != name).to_numpy()
        alone = (rows[low] == rows[high]).to_numpy() & (f"_{name}_count" in rows)
        _forget(rows, name, rows.index[rides & ~alone])
        rows.loc[rides & alone, f"_{name}_def_key"] = None
        rows.loc[mine & ~rides, [f"{name}_step", f"_{name}_grid"]] = None
    return rows


def cut_along(rows: pd.DataFrame, residuals, dim: str) -> np.ndarray:
    """Whether selections by label may have cut each row along a numeric dimension."""
    out = np.zeros(len(rows), dtype=bool)
    for name in {x for coords, _, _ in split_labels(residuals)[0] for x in coords}:
        out |= _share_dim(rows, name, dim) & rows["_modified"].to_numpy(dtype=bool)
    return out & (f"_{dim}_count" not in rows)


def forget_counts(rows: pd.DataFrame, residuals) -> pd.DataFrame:
    """Say which rows may hold fewer labels than their patch, after a selection."""
    names = {x for coords, _, _ in residuals for x in coords}
    # samples do not mark the rows they cut
    unmarked = any(samples for _, samples, _ in residuals)
    cut = rows.get("_modified", False) | unmarked
    for text, name in product(_stating(rows, "count"), names):
        column = f"_{text}_count"
        along = cut & _share_dim(rows, text, name)
        rows = rows.assign(**{column: rows[column].mask(along, _FEWER)})
    return rows

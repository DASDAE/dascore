"""
Select patches by the labels of their text coordinates.

The index states the smallest and largest label of a text coordinate, in text
order, and how many it holds, which often tell what a selection keeps. Where
they can't, the labels are read from one patch's source, without its data, for
all the patches stating the same coordinates.
"""

from __future__ import annotations

import hashlib
import re
from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Sequence
from typing import NamedTuple

import numpy as np
import pandas as pd

from dascore.utils._explicit_ranges import _select_manager, _source_manager

# what a selection does to a coordinate: it keeps none of its labels, all, or
# some, or the index can't tell
GONE, WHOLE, CUT, UNKNOWN = range(4)
# starts the identity of a dimension labels cut, alike for rows left alike
_CUT_KEY = "cut:"


def as_labels(value) -> str | list[str] | re.Pattern | None:
    """The labels or pattern a selector names, or None for any other selector."""
    if isinstance(value, np.ndarray) and value.ndim == 1:
        value = value.tolist()
    if isinstance(value, list) and all(isinstance(x, str) for x in value):
        return sorted({str(x) for x in value})
    return value if isinstance(value, str | re.Pattern) else None


def split_labels(residuals) -> tuple[tuple, tuple]:
    """Divide a view's residual selections into those by label and the others."""
    out: tuple[list, list] = [], []
    for coords, samples, relative in residuals:
        # a view holds its ranges as tuples
        labels = {
            k for k, v in coords.items() if isinstance(v, str | list | re.Pattern)
        }
        for part, names in zip(out, (labels, coords.keys() - labels), strict=True):
            if mine := {k: v for k, v in coords.items() if k in names}:
                part.append((mine, samples, relative))
    return tuple(out[0]), tuple(out[1])


def judge_labels(stated: Iterable[Sequence], value) -> list[tuple[int, list]]:
    """
    What selecting ``value`` does to each coordinate, and which ends it keeps.

    Coordinates are ``stated`` as the smallest label, the largest, and the
    number of labels. Where the number is null, so may the ends be, and they
    only bound the labels.
    """
    # Circular import: coordinates are defined on top of the index's helpers.
    from dascore.core.coords import CoordString  # noqa: PLC0415

    stated = list(stated)
    ends = sorted({x for row in stated for x in row[:2] if isinstance(x, str)})
    # matched by the coordinate's own rules, as the patch will be
    matched = set(CoordString(values=ends).select(value)[0].values) if ends else ()
    start = re.split(r"[*?[]", value, maxsplit=1)[0] if isinstance(value, str) else ""
    names = [value] if value == start else value if isinstance(value, list) else None

    def judge(low, high, count):
        """Judge one coordinate."""
        if not isinstance(low, str):
            return UNKNOWN, []
        labels = [low] if low == high else [low, high]
        kept = [x for x in labels if x in matched]
        if names is None:
            near, known = (
                high >= start and (low <= start or low.startswith(start)),
                False,
            )
        else:
            inside = names[bisect_left(names, low) : bisect_right(names, high)]
            near, known = bool(inside), pd.notna(count) and {*inside} <= {*labels}
        if not near:
            return GONE, []
        # all between two labels of one beginning share it, and no labels at
        # all are stated as "None"
        alike = value == f"{start}*" and kept == labels
        if alike or count == len(labels) or low == high != "None":
            return WHOLE if kept == labels else CUT if kept else GONE, kept
        return (CUT, kept) if known else (UNKNOWN, [])

    return [judge(*x) for x in stated]


class LabelCuts(NamedTuple):
    """What a view's selections by label leave of its rows."""

    # each row's group, of rows which state the same coordinates
    groups: pd.Series
    # whether each group keeps a sample
    kept: np.ndarray
    # the coordinates each group has cut: the ends left of each, None if unknown
    left: list[dict[str, tuple | None]]
    # what identifies the dimensions each group has cut
    keys: np.ndarray

    @property
    def lost(self) -> set[str]:
        """The coordinates cut in any group left with a sample."""
        held = zip(self.left, self.kept, strict=True)
        return {x for left, kept in held if kept for x in left}


def _stating(rows: pd.DataFrame, what: str) -> list[str]:
    """The coordinates whose private ``what`` column the rows hold."""
    end = f"_{what}"
    columns = [str(x) for x in rows if str(x).startswith("_")]
    return [x[1 : -len(end)] for x in columns if x.endswith(end)]


def _along(rows: pd.DataFrame, names: Iterable[str]) -> list[str]:
    """The coordinates sharing a dimension with one of ``names``, in any row."""
    spans = {x: rows[f"_{x}_dims"].dropna().unique() for x in _stating(rows, "dims")}
    spans = {x: {z for y in ys for z in y.split(",")} for x, ys in spans.items()}
    held = {y for x in names for y in spans.get(x, ())}
    return [x for x, dims in spans.items() if dims & held]


def _labels_left(source, residuals, names: Iterable[str]) -> dict:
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

    ``rows`` state their patches before any selection. Those the index can't
    tell are read into ``files``, one for all stating the same coordinates.
    """
    # Circular import: chunk planning uses the catalog.
    from dascore.utils._chunk_plan import _alike  # noqa: PLC0415

    by_label, by_range = split_labels(residuals)
    ranges = [x for coords, _, _ in by_range for x in coords]
    chosen = [(k, v) for coords, _, _ in by_label for k, v in coords.items()]
    along = _along(rows, dict(chosen))
    stated = [f"_{x}_{y}" for x in along for y in ("dims", "coord_dtype", "def_key")]
    known = np.ones(len(rows), dtype=bool)
    for name in along:  # only some identities tell every label
        told = rows[f"_{name}_def_key"].astype(str).str.startswith("fp:")
        known &= (told | rows[f"_{name}_dims"].isna()).to_numpy()
    paths = rows["source_path"].astype(str) + "#" + rows["source_patch_key"].astype(str)
    sources = paths.where(~known, "").tolist()
    groups, firsts = _alike([np.array(sources), *(rows[x] for x in stated)])
    table = rows.iloc[firsts].to_dict("records")
    judged = []
    for name, value in chosen:
        ends = [f"{name}_min", f"{name}_max", f"_{name}_count"]
        judged.append(judge_labels(([x.get(y) for y in ends] for x in table), value))
    kept, left = np.ones(len(table), dtype=bool), [{} for _ in table]
    keys = np.full(len(table), None, dtype=object)
    for group, row in enumerate(table):
        shape = {x: y for x in along if isinstance(y := row[f"_{x}_dims"], str)}
        ends, cutting = {}, [shape[x] for x in ranges if x in shape]
        for (name, _), answers in zip(chosen, judged, strict=True):
            kind, labels = answers[group]
            if name not in shape:  # a patch without it loads as it is
                continue
            refused = "," in shape[name] or row[f"_{name}_coord_dtype"] == "object"
            if refused or not shape[name]:  # or no sample goes with its labels
                left[group] |= {name: None} if refused or kind != WHOLE else {}
            elif kind == GONE:
                kept[group] = False
            elif kind != WHOLE:
                cutting.append(shape[name])
                ends[name] = (labels[0], labels[-1]) if kind == CUT else None
        if not (kept[group] and ends):
            continue
        # two cuts along one dimension may leave no sample in common
        count = Counter(y for x in cutting for y in x.split(","))
        if None in ends.values() or any(count[shape[x]] > 1 for x in ends):
            # loading says what a source it can't find lacks
            if (source := _source_manager(resolver, row, files)) is not None:
                found = _labels_left(source, residuals, ends)
                kept[group] = all(len(x) for x in found.values())
                if not kept[group] or (
                    _select_manager(source, by_label).shape == source.shape
                ):
                    continue
                ends = {x: (str(y.min()), str(y.max())) for x, y in found.items()}
        dims = {shape[x] for x in ends}
        for name in (x for x in shape if dims & {*shape[x].split(",")}):
            low, high = row.get(f"{name}_min"), row.get(f"{name}_max")
            only = (low, high) if isinstance(low, str) and low == high else None
            left[group][name] = ends.get(name) or only
        said = repr(([row[x] for x in stated], sources[firsts[group]], residuals))
        keys[group] = f"{_CUT_KEY}{hashlib.sha256(said.encode()).hexdigest()[:32]}"
    return LabelCuts(pd.Series(groups, index=rows.index), kept, left, keys)


def with_label_cuts(rows: pd.DataFrame, cuts: LabelCuts) -> pd.DataFrame:
    """
    State what is left of the coordinates selections by label cut.

    Those whose ends only the patch can say are unknown, but a dimension
    keeps its own, which bound what is left of it.
    """
    # Circular import: chunk planning uses the catalog.
    from dascore.utils._chunk_plan import _forget  # noqa: PLC0415

    groups = cuts.groups[rows.index].to_numpy()
    cut = np.array([bool(x) for x in cuts.left], dtype=bool)[groups]
    rows = rows.assign(_modified=rows.get("_modified", False) | cut)
    for name in {x for left in cuts.left for x in left}:
        mine = np.array([name in x for x in cuts.left], dtype=bool)[groups]
        ends = np.array([x.get(name) or (None, None) for x in cuts.left], dtype=object)
        ends, dims = ends[groups], (rows[f"_{name}_dims"] == name).to_numpy()
        told, key = mine & pd.notna(ends[:, 0]), f"_{name}_def_key"
        rows.loc[told, [f"{name}_min", f"{name}_max"]] = ends[told]
        _forget(rows, name, rows.index[mine & ~told & ~dims])
        keys = np.where(dims, cuts.keys[groups], None)
        rows[key] = np.where(mine, keys, rows[key].astype(object))
        rows.loc[mine & dims, [f"{name}_step", f"_{name}_grid"]] = None
    return rows


def labels_cut(rows: pd.DataFrame, dim: str) -> np.ndarray:
    """Whether selections by label cut each row along ``dim``."""
    keys = rows.get(f"_{dim}_def_key", pd.Series("", index=rows.index))
    return keys.astype(str).str.startswith(_CUT_KEY).to_numpy(dtype=bool)


def with_cut_dims(
    rows: pd.DataFrame, planned: Collection[str], read: Callable
) -> tuple[pd.DataFrame, list[str]]:
    """
    The relation with the dimensions labels cut stated as they load, and those read.

    Rows may join where the same labels are left of them. ``read(row)`` gives
    a row's coordinates to tell, once for all cut alike, and not at all if
    every row is, or along the dimensions ``planned``.
    """
    # Circular import: chunk planning uses the catalog.
    from dascore.utils._chunk_plan import _grid_terms, _set_column  # noqa: PLC0415

    told = []
    for dim in sorted({*_stating(rows, "def_key")} - {*planned}):
        keys, cut = rows[f"_{dim}_def_key"], labels_cut(rows, dim)
        if not cut.any() or keys.nunique() < 2:
            continue
        told.append(dim)
        cells: dict[str, dict] = {}
        for index, key in keys[cut].drop_duplicates().items():
            coords = read(rows.loc[index])
            for name, coord in () if coords is None else coords.coord_map.items():
                if dim not in coords.dim_map[name]:
                    continue
                ends = {"min": coord.min(), "max": coord.max(), "step": coord.step}
                grid = _grid_terms(coord) if coord.evenly_sampled else None
                private = {"def_key": f"fp:{coord.data_id}", "grid": grid}
                said = {f"{name}_{x}": y for x, y in ends.items()}
                said |= {f"_{name}_{x}": y for x, y in private.items()}
                for column, value in said.items():
                    cells.setdefault(column, {})[key] = value
        like, rows = rows, rows.copy(deep=False)
        for column, said in cells.items():
            old = like[column].astype(object)
            new = [said.get(x, y) for x, y in zip(keys, old, strict=True)]
            _set_column(rows, column, new, like)
    return rows, told


def without_counts(rows: pd.DataFrame) -> pd.DataFrame:
    """The relation without the number of labels, which only judging them needs."""
    return rows.drop(columns=[f"_{x}_count" for x in _stating(rows, "count")])

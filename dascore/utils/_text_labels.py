"""
Select patches by the labels of their text coordinates.

The index states the smallest and largest label of a text coordinate, in text
order, and how many it holds, which often tell what a selection keeps. Where
they can't, the labels are read from one patch's source, without its data, for
all the patches stating the same coordinates.
"""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import NamedTuple

import numpy as np
import pandas as pd

from dascore.utils._explicit_ranges import _select_manager, _source_manager

# what a selection does to a coordinate: it keeps none of its labels, all, or
# some, or the index can't tell
GONE, WHOLE, CUT, UNKNOWN = range(4)

# the selectors which name labels, as `as_labels` gives them
_NAMING = (str, list, re.Pattern)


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
        labels = {k for k, v in coords.items() if isinstance(v, _NAMING)}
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
            near = high >= start and (low <= start or low.startswith(start))
            known = False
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
    # the coordinates each group has cut: the ends left of each, null if
    # unknown, and the identity of what it was
    left: list[dict[str, tuple]]

    @property
    def lost(self) -> set[str]:
        """The coordinates cut in any group left with a sample."""
        held = zip(self.left, self.kept, strict=True)
        return {x for left, kept in held if kept for x in left}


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
    from dascore.utils._chunk_plan import (  # noqa: PLC0415
        _alike,
        _identified_coords,
        _names_dim,
    )

    by_label, by_range = split_labels(residuals)
    ranges = [x for coords, _, _ in by_range for x in coords]
    chosen = [(k, v) for coords, _, _ in by_label for k, v in coords.items()]
    cells = {x: f"_{x}_dims" for x in sorted(_identified_coords(rows))}
    cells = {x: rows[y] for x, y in cells.items() if y in rows}
    named = [y for x, _ in chosen if x in cells for y in cells[x].dropna().unique()]
    dims = {x for y in named for x in y.split(",")}
    along = [x for x, y in cells.items() if any(_names_dim(y, z).any() for z in dims)]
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
    for group, row in enumerate(table):
        shape = {x: y for x in along if isinstance(y := row[f"_{x}_dims"], str)}
        ends, cutting = {}, [shape[x] for x in ranges if x in shape]
        for (name, _), answers in zip(chosen, judged, strict=True):
            kind, labels = answers[group]
            if name not in shape:  # a patch without it loads as it is
                continue
            refused = "," in shape[name] or row[f"_{name}_coord_dtype"] == "object"
            if refused or not shape[name]:  # or no sample goes with its labels
                if refused or kind != WHOLE:
                    left[group][name] = None, None, None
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
            only = isinstance(low, str) and low == high
            said = ends.get(name) or ((low, high) if only else (None, None))
            key = row[f"_{name}_def_key"]
            left[group][name] = *said, key if isinstance(key, str) else None
    return LabelCuts(pd.Series(groups, index=rows.index), kept, left)


def with_label_cuts(rows: pd.DataFrame, cuts: LabelCuts) -> pd.DataFrame:
    """
    State what is left of the coordinates selections by label cut.

    Those whose ends only the patch can say are unknown, but a dimension
    keeps its own, which bound what is left of it. Each keeps the identity of
    what it was, though an unknown one marks it (see `unknown_riders`).
    """
    # Circular import: chunk planning uses the catalog.
    from dascore.utils._chunk_plan import CUT_KEY, _forget  # noqa: PLC0415

    groups = cuts.groups[rows.index].to_numpy()
    cut = np.array([bool(x) for x in cuts.left], dtype=bool)[groups]
    rows = rows.assign(_modified=rows.get("_modified", False) | cut)
    for name in cuts.lost:
        mine = np.array([name in x for x in cuts.left], dtype=bool)[groups]
        said = [x.get(name, (None, None, None)) for x in cuts.left]
        said = np.array(said, dtype=object)[groups]
        told = mine & pd.notna(said[:, 0])
        rows.loc[told, [f"{name}_min", f"{name}_max"]] = said[told, :2]
        rides = mine & (rows[f"_{name}_dims"] != name).to_numpy()
        rows.loc[mine & ~rides, [f"{name}_step", f"_{name}_grid"]] = None
        unknown = rides & ~told
        _forget(rows, name, rows.index[unknown])
        keys = [f"{CUT_KEY}{x}" if x else None for x in said[unknown, 2]]
        key = rows[f"_{name}_def_key"].astype(object)
        key[unknown] = keys
        rows[f"_{name}_def_key"] = key
    return rows

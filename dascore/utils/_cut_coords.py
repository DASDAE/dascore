"""
State the coordinates a view's selections cut as its patches load them.

A selection waits until a patch loads, so a view's rows keep the identities
of their sources' coordinates, which say nothing of the samples kept. Plans
group patches by those identities, so planning restates the cut ones here,
and a view groups its patches as it would the patches it loads. A coordinate
comes from its patch in memory, from the index where its identity confirms
what the index rebuilds, or from labels read already. Files are read only to
tell apart the samples positions pick from different sources, or a cut of
sources which state no identity, the first only where these hold text, and
where a plan's labels are cut again.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from itertools import accumulate

import numpy as np
import pandas as pd

from dascore.core.coordmanager import get_coord_manager
from dascore.exceptions import DASCoreError
from dascore.io._index.catalog import _residual_cuts_unmarked_rows
from dascore.utils._chunk_plan import (
    _alike,
    _forget,
    _held_coord,
    _identified_coords,
    _names_dim,
)
from dascore.utils._explicit_ranges import (
    _select_manager,
    _source_manager,
    filled_rows,
)
from dascore.utils.patch_assembly import coord_at_stored_unit


def with_cut_coords(
    base: pd.DataFrame,
    working: pd.DataFrame,
    dim: str,
    catalog,
    key: str = "_patch_row",
    read: dict | None = None,
    files: dict | None = None,
    reader: Callable | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Source and planning rows stating the coordinates selections cut as they load.

    Coordinates along ``dim``, the planned dimension, keep their sources'
    identities, which place their samples. A dimension nothing at hand can
    cut shares an identity only with the same cut of the same source, and a
    rider is stated unknown (`unknown_riders`), as is any coordinate on
    several dimensions, for loading to compare. Only the planning rows
    restate riders: what a plan publishes of one is settled as before.

    Parameters
    ----------
    base, working
        The rows members load from and those planned over, row for row.
    dim
        The planned dimension.
    catalog
        The view the rows belong to, with its pending selections.
    key
        The column naming each row's patch in the catalog's index.
    read
        Coordinates read already, as they load, by patch and name, which
        takes those read here.
    files
        The sources read already, as `file_source_coords` holds them.
    reader
        What reads a row's coordinate by name, for a dimension with no step
        whose cut is not known otherwise. Without it, no file is read.
    """
    if not catalog.residuals or working.empty:
        return base, working
    ids = working[key].to_numpy()
    read = {} if read is None else read  # an empty one takes what is read
    files = {} if files is None else files
    cuts = _Cuts(working, dim, catalog, ids, read, files, reader)
    # a range of all the labels a filled output's riders hold marks no row
    cuts.cut = cuts.cut | filled_rows(catalog.resolver, base)
    axes = sorted(cuts.axes() - {dim})
    for axis in axes:
        cuts.restate(axis)
    for name, columns in cuts.columns.items():
        columns = {
            x: pd.Series(y, index=working.index).infer_objects()
            for x, y in columns.items()
        }
        working = working.assign(**columns)
        if name in axes:
            base = base.assign(**columns)
    working = working.copy(deep=False)
    for name, rows in cuts.unknown:
        _forget(working, name, working.index[rows])
    return base, working


def cut_source(row, name: str, selected) -> tuple | None:
    """
    What identifies the coordinates a row's ``name`` is cut and grouped with.

    Rows agreeing on it load equal coordinates on each dimension that
    selections of ``selected`` cut, so one file tells for all. A dimension
    whose coordinates all have a step needs no file. None where a row doesn't
    identify one of them.
    """
    named = [x[1:-8] for x in row.index if str(x).endswith("_def_key")]
    dims = {x: row.get(f"_{x}_dims") for x in named}
    on = {x: y for x, y in dims.items() if y == dims.get(name)}
    for axis in {dims.get(x) for x in selected} - {None}:
        there = {x: y for x, y in dims.items() if y == axis}
        if any(pd.isnull(row.get(f"{x}_step")) for x in there):
            on |= there
    keys = [row.get(f"_{x}_def_key") for x in (name, *on)]
    return None if pd.isnull(keys).any() else (name, *on.items(), *keys)


class _Cuts:
    """The coordinates a view's selections cut, restated one dimension at a time."""

    def __init__(self, rows, dim, catalog, ids, read, files, reader=None):
        self.rows, self.dim, self.catalog, self.ids = rows, dim, catalog, ids
        self.read, self.files, self.reader = read, files, reader
        self.residuals = catalog.residuals
        # every coordinate the rows identify, and where each row holds it
        self.names = [x for x in _identified_coords(rows) if f"_{x}_dims" in rows]
        self.names.sort()
        self.dims = {x: rows[f"_{x}_dims"].to_numpy(object) for x in self.names}
        self.keys = {x: rows[f"_{x}_def_key"].to_numpy(object) for x in self.names}
        named = {name for coords, _, _ in self.residuals for name in coords}
        self.selected = [x for x in self.names if x in named]
        # the rows a selection may cut; samples do not mark the rows they cut
        self.cut = np.ones(len(rows), dtype=bool)
        if "_modified" in rows and not _residual_cuts_unmarked_rows(self.residuals):
            self.cut = rows["_modified"].fillna(False).to_numpy(dtype=bool)
        # each coordinate's restated columns, and the rows riders are unknown in
        self.columns: dict[str, dict[str, np.ndarray]] = {}
        self.unknown: list[tuple[str, np.ndarray]] = []

    def axes(self) -> set[str]:
        """The dimensions a selected coordinate lies on alone, in any row cut."""
        cells = {y for x in self.selected for y in pd.unique(self.dims[x][self.cut])}
        return {x for x in cells if isinstance(x, str) and "," not in x}

    def restate(self, axis: str) -> None:
        """Restate each coordinate on ``axis`` in the rows a selection cuts there."""
        on = {x: y == axis for x, y in self.dims.items() if (y == axis).any()}
        chosen = [x for x in on if x in self.selected]
        rows = np.flatnonzero(self.cut & np.any([on[x] for x in chosen], axis=0))
        for name, dims in self.dims.items():
            # one riding the planned dimension differs row by row by design
            wide = _names_dim(dims[rows], axis) & (dims[rows] != axis)
            wide &= ~_names_dim(dims[rows], self.dim)
            self.unknown.append((name, rows[wide]))
        # Rows of the same source coordinates load the same cut, so it is made
        # once; one whose source states no identity is like no other.
        keys = [np.where(on[x], self.keys[x], "")[rows] for x in on]
        unsure = np.any([pd.isnull(x) for x in keys], axis=0)
        codes, firsts = _alike([*keys, np.where(unsure, rows, -1)])
        firsts = rows[firsts]
        stored, loads = self._stored(firsts), []
        for row in firsts:
            names = [x for x in on if on[x][row]]
            loads.append(self._loaded(stored[self.ids[row]], row, axis, names))
        # samples count alike along any rider
        valued = {
            x for coords, samples, _ in self.residuals for x in coords if not samples
        }
        riders = [x for x in chosen if x != axis and x in valued]
        marks = [self._mark(x, axis, riders) for x in firsts]
        blind = [x for x, y in enumerate(loads) if axis not in y]
        counted = any(y and not {*x}.isdisjoint(on) for x, y, _ in self.residuals)
        text = counted and self._share_text(axis, firsts)
        # not known to be alike, on a dimension (some labels lie on none)
        if axis and (len({*marks}) > 1 or marks.count(None) > 1):
            for num in blind if text or None in marks else ():
                names, row = [x for x in on if on[x][firsts[num]]], firsts[num]
                args = (stored[self.ids[row]], row, axis, names)
                loads[num] = self._loaded(*args, scan=True)
                if axis in loads[num]:
                    self.read[self.ids[row], axis] = loads[num][axis]
        self._share(loads, marks, axis)
        for name, held in on.items():
            known = np.array([name in x for x in loads], dtype=bool)[codes]
            mine, rest = held[rows] & known, held[rows] & ~known
            groups, which = np.unique(codes[mine], return_inverse=True)
            self._write(name, rows[mine], which, [loads[x][name] for x in groups])
            if name != axis:
                self.unknown.append((name, rows[rest]))
                continue
            self._set(axis, f"_{axis}_def_key", rows[rest], codes[rest], marks)

    def _share_text(self, axis: str, rows) -> bool:
        """Whether text labels of two of ``rows`` lie in ranges that meet."""
        if not axis:
            return False
        ends = zip(*(self.rows[f"{axis}_{x}"].iloc[rows] for x in ("min", "max")))
        ends = sorted(x for x in ends if isinstance(x[0], str))
        tops = accumulate((x[1] for x in ends), max)
        return any(low <= top for (low, _), top in zip(ends[1:], tops))

    @staticmethod
    def _share(loads, marks, axis) -> None:
        """
        Let cuts marked alike state one identity, made for each or for none.

        One source may be in memory and in a file, where its cut can't be made.
        """
        alike = {}
        for load, mark in zip(loads, marks):
            alike.setdefault(mark, []).append(load)
        for mark, group in alike.items():
            made = [x[axis] for x in group if axis in x]
            for load in group if 0 < len(made) < len(group) else ():
                if mark is None:  # nothing says these are equal
                    load.pop(axis, None)
                else:
                    load.setdefault(axis, made[0])

    def _stored(self, rows) -> dict:
        """The index's rows for the patches of ``rows``, before any selection."""
        ids = [int(x) for x in self.ids[rows]]
        stored = self.catalog.backend.query(patch_rows=ids)
        return {x["_patch_row"]: x for x in stored.to_dict("records")}

    def _loaded(self, stored: Mapping, row: int, axis: str, names, scan=False) -> dict:
        """
        The coordinates of ``names`` a row loads, where they can be known.

        That takes no file not read already, unless ``scan``.
        """
        # the selections replay on the dimension and what they select by
        needed = {axis, *(x for x in names if x in self.selected)}
        try:
            coords = self._source(stored, row, names, needed, scan)
            on = {x: (axis, y) for x, y in coords.items()} | {axis: coords[axis]}
            manager = get_coord_manager(on, dims=(axis,))
            out = dict(_select_manager(manager, self.residuals).coord_map)
        except (DASCoreError, KeyError, TypeError, ValueError):
            out = {}  # out of reach, or a selection loading refuses by name
        read = {x: self.read.get((self.ids[row], x)) for x in names}
        out |= {x: y for x, y in read.items() if y is not None}
        if self.reader and axis not in out:
            held = self.rows.iloc[row]
            if pd.isnull(held.get(f"{axis}_step")):
                coord = self.reader(held, axis)
                out |= {} if coord is None else {axis: coord}
        return {x: y for x, y in out.items() if len(y)}

    def _source(self, stored: Mapping, row: int, names, needed, scan) -> dict:
        """The uncut coordinates of ``names``; KeyError if one ``needed`` is unknown."""
        resolver, coords = self.catalog.resolver, {}
        if str(stored["source_path"]) not in resolver.live_entries():
            coords = {x: _indexed_coord(stored, x, self.keys[x][row]) for x in names}
            coords = {x: y for x, y in coords.items() if y is not None}
        if not needed <= set(coords):
            args = (resolver, stored, self.files)
            manager = _source_manager(*args, scan=scan, riders=needed)
            held = {} if manager is None else manager.coord_map
            coords = {x: held[x] for x in names if x in held}
        return coords if needed <= set(coords) else {}

    def _write(self, name, rows, which, coords) -> None:
        """State in each of ``rows`` the one of ``coords`` it loads, as ingested."""
        loads = [x.to_summary() for x in coords]
        keys = [f"fp:{x.data_id}" for x in loads]
        self._set(name, f"_{name}_def_key", rows, which, keys)
        for end in ("min", "max", "step"):
            if (column := f"{name}_{end}") in self.rows:
                self._set(name, column, rows, which, [getattr(x, end) for x in loads])

    def _mark(self, row, axis, riders) -> str | None:
        """
        Identify a cut nothing here can make by what is cut, as no other is.

        One view's selections cut equal sources equally. They may leave others
        equal too, but nothing says so. A source stating no identity keeps
        stating none, and loading settles it, as it does one left whole.
        ``riders`` are those whose values a selection goes by.
        """
        # coordinates on no dimension share none which could be marked
        if not axis or pd.isnull(key := self.keys[axis][row]):
            return None
        parts = [key]
        for name in riders:
            if self.dims[name][row] == axis:
                # a rider stating no identity is told by the range it spans
                ends = [str(self.rows[f"{name}_{x}"].iloc[row]) for x in ("min", "max")]
                stated = self.keys[name][row]
                parts += ends if pd.isnull(stated) else [stated]
        return f"cut:{'|'.join(parts)}"

    def _set(self, name, column, rows, which, values) -> None:
        """Set each of ``rows`` of a column of ``name`` to the value it is told."""
        if not len(rows):
            return
        columns = self.columns.setdefault(name, {})
        if (out := columns.get(column)) is None:
            stated = self.rows[column]
            # a column stating nothing yet can hold whatever it is given
            kind = object if stated.isna().all() else None
            out = columns[column] = stated.to_numpy(kind, copy=True)
        held = np.empty(len(values), dtype=object)
        # a frame's column of objects holds times as pandas scalars
        held[:] = [_boxed(x) for x in values] if out.dtype == object else values
        out[rows] = held.astype(out.dtype)[which]


def _boxed(value):
    """A value as a frame's column of objects holds it."""
    if isinstance(value, np.datetime64):
        return pd.Timestamp(value)
    if isinstance(value, np.timedelta64):
        return pd.Timedelta(value)
    return value


def _indexed_coord(row: Mapping, name: str, key):
    """The coordinate an index row states, if the identity ``key`` confirms it."""
    coord = coord_at_stored_unit(_held_coord(row, name), row, name)
    return coord if coord is not None and key == f"fp:{coord.data_id}" else None

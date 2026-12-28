"""
Derived catalogs: chunk/concat plans as first-class catalog rows.

A restructuring operation materializes the current view's membership
into a fresh in-memory catalog whose *patch rows are the plan outputs*;
a `PlanResolver` turns an output row back into a Patch by loading the
member source patches through the parent's resolver and trimming or
merging them (the existing assembly engine). Every catalog operation —
select, order, window, union, equality, serialization — then runs the
identical code path for planned and identity spools.

Single-writer rule: derived catalogs are always fresh in-memory
databases; the on-disk index is only ever written by the directory
syncer, and views never write.
"""

from __future__ import annotations

import secrets
import sqlite3
from collections.abc import Mapping, Set
from dataclasses import replace
from functools import cache, cached_property, partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from upath import UPath

import dascore as dc
from dascore.core.coordmanager import _cell_edge_names
from dascore.core.coords import (
    _EXACT_GRID_FIELDS,
    _FLOAT_GRID_FIELDS,
    CoordSummary,
    Grid,
    _float_grid_terms,
)
from dascore.core.source import ArraySource, _text_offsets
from dascore.exceptions import InvalidIndexError, UnknownFiberFormatError
from dascore.io._index.backend import get_backend
from dascore.io._index.catalog import (
    CompositeResolver,
    FileResolver,
    PatchCatalog,
    PatchResolver,
    _row_source_patch_key,
    apply_exact_residuals,
    directory_decodes,
    read_what_is_kept,
    resolve_texts_against_root,
)
from dascore.io._index.indexer import scan_unit_stats
from dascore.io._index.ingest import (
    CoordRecord,
    PatchRecord,
    SourceRecord,
    TypedValue,
    _coord_record,
    def_key_data_id,
    index_runs,
    stored_runs,
    typed_value,
)
from dascore.io._index.schema import SOURCE_STAT_COLUMNS
from dascore.io.core import FiberIO, _required_resource_type
from dascore.units import convert_units, get_quantity
from dascore.utils._chunk_plan import (
    _SOURCE_COLUMNS,
    PIECE_COLUMNS,
    _carry_grids,
    _concatenated_steps,
    _Cut,
    _cut_to_samples,
    _directions,
    _ensure_patch_row,
    _forget,
    _own_dtypes,
    _Windows,
    grid_between,
    grid_fits,
    only_labels,
    patch_local_adjusted_envelopes,
    stretch_coordinate,
    unknown_riders,
)
from dascore.utils._explicit_ranges import snap_names
from dascore.utils._text_labels import label_names
from dascore.utils.attrs import _is_missing
from dascore.utils.gaps import RunRecord
from dascore.utils.hdf5 import H5Reader
from dascore.utils.io import BinaryReader, LocalPath
from dascore.utils.misc import is_range
from dascore.utils.misc import stated_units as _stated_units
from dascore.utils.patch import concatenate_planned
from dascore.utils.patch_assembly import (
    SOURCE_RANGE_ENDS,
    PatchAssembler,
    _on_stretch_grid,
    fill_on_grid,
    source_range_column,
)
from dascore.utils.paths import PLAN_SCHEME, is_local_path, is_memory_uri
from dascore.utils.time import to_float

# Row columns which name dc.read's own keyword arguments; passing one along
# as a trim hint would collide with the value the loader already supplies.
_READ_KWARGS = ("path", "file_format", "file_version")

# columns that are structural/positional rather than patch attributes
_NON_ATTR = {"output_id", "dims", "coord_names", "patch"}


def _source_units_column(name: str) -> str:
    """Return the private column recording a member's own unit spelling.

    Deliberately not ``_{name}_source_units``: a coordinate may be named
    ``{name}_source``, whose own unit column has exactly that spelling.
    Every coordinate unit column ends in ``_units``, so a name ending in
    ``_source`` instead can never be one.
    """
    return f"_{name}_units_source"


def _is_local(path: str) -> bool:
    """Whether a stored path names a local file this process can stat."""
    try:
        return is_local_path(path)
    except ValueError:
        # a scheme no filesystem here claims is not a local file
        return False


# What a stat column holds where the index recorded none. No file's mtime
# or size can be it, and it is a value rather than a null because the
# column must be read as exact int64; a nullable integer column (the
# planned Arrow move) would hold the null itself and drop the sentinel.
NO_STAT = np.iinfo(np.int64).min


def _stat_column(series: pd.Series) -> np.ndarray:
    """One stat column as exact int64, with what it never measured as NO_STAT."""
    # Never through float64: a nanosecond mtime does not survive it.
    if series.dtype == np.dtype(np.int64):
        return series.to_numpy()
    return series.fillna(NO_STAT).to_numpy(np.int64)


def _row_str(value) -> str:
    """A row cell as a string, with the frame's nulls (None/NaN) as ""."""
    return "" if value is None or pd.isnull(value) else str(value)


def _numeric_dtype_str(stored) -> str:
    """The numeric dtype a row states for a coordinate, else float64."""
    if not isinstance(stored, str) or not stored:
        return "float64"
    # the column is written from a real dtype, as _row_values also assumes
    dtype = np.dtype(stored)
    return str(dtype) if np.issubdtype(dtype, np.number) else "float64"


def _coord_record_from_row(
    row: Mapping,
    name: str,
    dims: tuple[str, ...] | None = None,
    name_is_held: bool = False,
    planned: bool = False,
    identified: bool = True,
) -> CoordRecord | None:
    """
    Build the envelope coord record for one output coordinate.

    Delegates to the ingest converter through a range CoordSummary so
    virtual outputs carry the same identities real patches would: a
    carried ``fp:`` def key survives for non-planned dims, and the
    planned dim's range data_id is reconstructed exactly. ``dims``
    names the dimensions the coordinate rides (itself by default).
    `name_is_held` says the members hold this coordinate, so a record is
    written even when nothing about its values can be stated: the patch
    will carry it, and a catalog which omitted it would deny it.
    `planned` says the row is the plan's own output along ``name``, whose
    grid describes its samples without a def key. `identified` False
    states a range without the identity its ends and step would rebuild.
    """
    dims = (name,) if dims is None else dims
    lo, hi = row.get(f"{name}_min"), row.get(f"{name}_max")
    if lo is None or (pd.isnull(lo) and pd.isnull(hi)):
        # a coordinate without values (a dimension a plan created, or one
        # its members carry blank) has its identity and nothing else, as
        # ingesting it would record. A "cat:" digest — what such a
        # dimension is worth after a concatenation — identifies it here
        # the same way, matching another output only when the members it
        # joined were the same.
        key = row.get(f"_{name}_def_key")
        data_id = def_key_data_id(key)
        if data_id is None and isinstance(key, str) and key.startswith("cat:"):
            data_id = key[4:]
        if data_id is None and not name_is_held:
            return None
        units = row.get(f"_{name}_units")
        if units == "" or (units is not None and pd.isnull(units)):
            units = None
        return CoordRecord(
            coord_name=name,
            value_kind="num",
            dtype="float64",
            coord_dims=",".join(dims),
            length=None,
            units=units,
            data_id=data_id,
        )
    step = row.get(f"{name}_step")
    step = None if step is None or pd.isnull(step) else step
    if isinstance(lo, str):
        # string coords have no range representation; store the
        # lexicographic envelope directly
        key = row.get(f"_{name}_def_key")
        data_id = def_key_data_id(key)
        return CoordRecord(
            coord_name=name,
            value_kind="str",
            dtype="str",
            coord_dims=",".join(dims),
            length=None,
            units=None,
            min_str=str(lo),
            max_str=None if hi is None or pd.isnull(hi) else str(hi),
            data_id=data_id,
        )
    # Only the str envelope above represents a missing max. Every producer
    # writes {name}_min and {name}_max together -- _output_records feeds
    # whole dataframe rows (a missing value is NaN, not None) and the aux
    # info dict always sets both -- so a max cannot be absent past here.
    assert hi is not None
    if isinstance(lo, pd.Timestamp | np.datetime64):
        lo, hi = pd.Timestamp(lo).to_datetime64(), pd.Timestamp(hi).to_datetime64()
        dtype = "datetime64[ns]"
    elif isinstance(lo, pd.Timedelta | np.timedelta64):
        # dascore's converter (unlike Timedelta.to_timedelta64) handles NaT.
        lo, hi = dc.to_timedelta64(lo), dc.to_timedelta64(hi)
        dtype = "timedelta64[ns]"
    else:
        lo, hi = float(lo), float(hi)
        # the sign says which way the coordinate runs, as ingest records it
        step = None if step is None else float(step)
        # The frame holds every numeric envelope as float, but the row
        # says what the values really are. Publishing float64 regardless
        # would make an output rebuilt from its row disagree with the
        # same coordinate on the patches beside it.
        dtype = _numeric_dtype_str(row.get(f"_{name}_coord_dtype"))
    if isinstance(step, pd.Timedelta):
        step = step.to_timedelta64()
    if step is not None and not step and lo != hi:
        # a zero step between different ends is not a range; drop it rather
        # than letting range reconstruction divide by it
        step = None
    # envelope values and the units column are both the coordinate's
    # ORIGINAL spelling, never converted, so reattaching the pivot's
    # unit reconstructs exactly what was ingested
    units = row.get(f"_{name}_units")
    if units == "" or (units is not None and pd.isnull(units)):
        units = None
    length = None
    if step is not None:
        # lo, hi, and step always share a time kind (or are all floats), but
        # ty unions the branch types and rejects the mixed combinations.
        # a zero step is the one sample its equal ends name
        span = (hi - lo) / step if step else 0  # ty: ignore[unsupported-operator]
        length = round(abs(span)) + 1
    key = row.get(f"_{name}_def_key")
    data_id = def_key_data_id(key)
    # the grid is the source's; once the def key (value identity) is gone,
    # so are the values it described, but for the part of a float grid between
    # the row's ends
    grid = row.get(f"_{name}_grid")
    if isinstance(grid, Grid):
        planned = True
        if not grid_fits(grid, lo, hi, dtype):
            grid = grid_between(grid, lo, hi)
    if not (data_id or (planned and grid_fits(grid, lo, hi, dtype))):
        grid = None
    exact = {}
    if isinstance(grid, tuple):
        *terms, length = grid
        exact = dict(zip(_EXACT_GRID_FIELDS, terms))
    elif isinstance(grid, Grid) and (terms := _float_grid_terms(grid, dtype)):
        exact, length = dict(zip(_FLOAT_GRID_FIELDS, terms)), grid.count
    summary = CoordSummary(
        dtype=dtype,
        min=lo,
        max=hi,
        step=step,
        units=units,
        dims=dims,
        len=length,
        data_id=data_id,
        **exact,
    )
    record = _coord_record(name, summary)
    return record if identified or record is None else replace(record, data_id=None)


def _group_extreme(group: pd.Series, how: str):
    """One end of one group's envelope, None where the values do not compare."""
    stated = group.dropna()
    try:
        return getattr(stated, how)() if len(stated) else None
    except TypeError:
        # even within the output the values do not compare
        return None


def _extrema(values: pd.Series, keys: pd.Series, how: str) -> np.ndarray:
    """
    One end of each group's envelope, None where the values do not compare.

    A float, signed-integer or time column aggregates whole. Any other
    may hold more than one kind of value (a name numeric in one output
    and text in another), which pandas cannot aggregate whole, so its
    groups are taken one at a time.
    """
    grouped = values.groupby(keys, sort=True)
    dtype = values.dtype
    if not (isinstance(dtype, np.dtype) and dtype.kind in "fiMm"):
        return np.array([_group_extreme(x, how) for _, x in grouped], dtype=object)
    result = getattr(grouped, how)()
    # tolist boxes as the reduction of one group does (floats, Timestamps)
    out = np.array(result.tolist(), dtype=object)
    out[result.isna().to_numpy()] = None
    raw = values.to_numpy()
    if dtype.kind == "f" and (negative := np.signbit(raw) & (raw == 0)).any():
        # 0.0 and -0.0 tie, and which one wins is the reduction's own
        # order (a def key spells which), so a group holding both is
        # reduced as one group alone is
        zero = raw == 0
        signs = pd.DataFrame({"neg": negative, "pos": zero & ~negative})
        held = signs.groupby(keys.to_numpy(), sort=True).any()
        mixed = np.flatnonzero((held["neg"] & held["pos"]).to_numpy())
        if len(mixed):
            where = pd.Series(np.arange(len(values))).groupby(keys.to_numpy()).indices
            for index in mixed:
                group = values.iloc[where[result.index[index]]]
                out[index] = _group_extreme(group, how)
    return out


def _trim_to_member_windows(
    joined: pd.DataFrame,
    members: pd.DataFrame,
    coord_dims_map: Mapping[str, str],
    source_trimmed: frozenset[str],
) -> pd.DataFrame:
    """
    Trim each member's coordinates to the samples its windows keep.

    A member cut to a window on one coordinate loads only those samples of
    every coordinate on that coordinate's dimension. Only a source row
    describing the whole of that dimension, in the unit the window is in,
    says which samples those are; any other keeps its source envelopes as
    candidacy supersets, but for the riders of a dimension a selection
    trimmed first, which are unknown (`unknown_riders`) where a window
    cuts them.
    """
    windows, blind = [], []
    for x, dims in coord_dims_map.items():
        ends = [f"{x}_min", f"{x}_max"]
        if (
            set(ends) <= set(members.columns)
            and ends[0] in joined
            and "," not in str(dims)
        ):
            (blind if str(dims) in source_trimmed else windows).append(x)
    if not (windows or blind):
        return joined
    cut, whole = joined.copy(deep=False), joined.copy(deep=False)
    for name in blind:
        dim, ends = coord_dims_map[name], [f"{name}_min", f"{name}_max"]
        moved = (members[ends].to_numpy() != joined[ends].to_numpy()).any(axis=1)
        for rider in set(coord_dims_map) - {dim, name}:
            # each member says which dimension its rider rides
            if (dims := joined.get(f"_{rider}_dims")) is not None:
                _forget(cut, rider, joined.index[moved & (dims == dim).to_numpy()])
    for name in windows:
        native = joined.get(_source_units_column(name), joined.get(f"_{name}_units"))
        planned = members.get(f"_{name}_units")
        same = np.ones(len(joined), dtype=bool)
        if native is not None and planned is not None:
            # positional, as the frames' indexes differ. A member stating no
            # unit (stored as null, never "") takes the window as planned;
            # a stated one only in the plan's own unit.
            whole[f"_{name}_units"] = native
            native = pd.Series(native.to_numpy(), dtype=object)
            planned = pd.Series(planned.to_numpy(), dtype=object)
            same = (native.isna() | native.eq(planned)).to_numpy()
        for end, src in zip(("min", "max"), ("low", "high"), strict=True):
            column, source = f"{name}_{end}", source_range_column(name, src)
            window = pd.Series(members[column].to_numpy(), index=joined.index)
            cut[column] = window.where(same, joined[column])
            if source not in joined:
                continue
            # an earlier plan's member is cut from its source but states its
            # riders whole, so its samples count from the source's range
            if (use := same & joined[source].notna().to_numpy()).any():
                whole[column] = joined[column].mask(use, joined[source])
    if not windows:
        return cut
    cuts = []
    for name in windows:
        lows, highs = (cut[f"{name}_{x}"].to_numpy() for x in ("min", "max"))
        ends = (whole[f"{name}_{x}"].to_numpy() for x in ("min", "max"))
        moved = np.any([x != y for x, y in zip((lows, highs), ends)], axis=0)
        cuts.append(_Cut({name: _Windows(lows, highs)}, False, False, moved))
    return _cut_to_samples(whole, cut, cuts)[0]


def _fill_held(members: pd.DataFrame, dim: str):
    """
    Each fill output's samples its members hold (none in a gap), and size.

    One with no grid keeps its labels as recorded, so nothing is filled there.
    """
    specs, ids = members[f"_{dim}_stretch"], members["output_id"]
    sliced = np.array([isinstance(x, tuple) for x in specs], dtype=bool)
    held = members["_held"].where(sliced, 1).groupby(ids, sort=True).sum()
    size = specs.map(lambda x: x[6] if isinstance(x, tuple) else 1)
    return held.to_numpy(), size.groupby(ids, sort=True).first().to_numpy()


def _drops_filled(dtypes: pd.Series) -> bool:
    """Whether members of these dtypes join to a coordinate which can't hold NaN."""
    found = [np.dtype(x) for x in dtypes.dropna().unique()]
    # whole numbers can join to floats
    if found and all(x.kind in "iuf" for x in found):
        found = [np.result_type(*found)]
    return any(x.kind not in "fcMm" for x in found)


def _aux_coord_info(
    source_rows: pd.DataFrame,
    members: pd.DataFrame,
    plan_dim: str,
    coord_dims_map: Mapping[str, str],
    trimmed_dims: frozenset[str] = frozenset(),
    concat: bool = False,
    conflict: str | None = None,
    source_trimmed: frozenset[str] = frozenset(),
    filled=None,
) -> dict[int, dict[str, dict]]:
    """
    Aggregate per-output envelope info for auxiliary coordinates.

    Aggregated from the *member source rows* (authoritative, unlike the
    planner's carried columns), trimmed to the samples each member's
    windows keep (see `_trim_to_member_windows`; ``source_trimmed`` names
    the dimensions the source rows were already trimmed on). A coordinate
    a window trims claims no identity. Structural identity (def key and step,
    which permit value-identity claims) is kept only when every member
    shares one def key and the values provably survive assembly: a
    coordinate riding the planned dimension is trimmed/merged with it,
    so only a lone unmodified member keeps identity there, though a lone
    member's window keeps the rider's step. Envelopes always aggregate —
    the catalog contract is candidacy, with exact values re-established
    at load.

    A concatenation joins a rider's segments rather than merging them, so
    a rider whose members share one step and meet end to end keeps that
    step (its values still differ member by member, so not its identity).

    A merge's `conflict` settles a coordinate the members do not hold
    alike (see `merge_coord_managers`): "drop", or a rider some member
    lacks, leaves it out; "keep_first" describes the first member's.

    A fill (``filled``, from `_fill_held`) gives a rider NaN or NaT, so one
    holding neither is left out of an output it fills.
    """
    out: dict[int, dict[str, dict]] = {}
    if not len(members) or not coord_dims_map:
        return out
    cols = [c for c in ("output_id", "_patch_row", "_modified") if c in members.columns]
    if "_modified" in cols:  # a re-plan's sources are members which state it too
        source_rows = source_rows.drop(columns="_modified", errors="ignore")
    whole = members[cols].merge(source_rows, on="_patch_row", how="left")
    joined = _trim_to_member_windows(whole, members, coord_dims_map, source_trimmed)
    grouped = joined.groupby("output_id", sort=True)
    output_ids = grouped.size().index.to_numpy()
    single = (grouped.size() == 1).to_numpy()
    modified = (
        grouped["_modified"].any().to_numpy()
        if "_modified" in joined.columns
        else np.zeros(len(output_ids), dtype=bool)
    )
    for name, dims_str, stated in _dims_by_output(joined, grouped, coord_dims_map):
        cmin, cmax = f"{name}_min", f"{name}_max"
        if cmin not in joined.columns or name == plan_dim:
            # the planned dimension is described by its output row (a
            # coordinate of that name a concatenation replaces is gone)
            continue
        dims = tuple(d for d in str(dims_str).split(",") if d)
        rides = plan_dim in dims
        # a residual selection trims the dims it rides at load, changing
        # the values of every coordinate on those dims
        trimmed = bool(set(dims) & trimmed_dims)
        key_col, step_col = f"_{name}_def_key", f"{name}_step"
        unit_col, grid_col = f"_{name}_units", f"_{name}_grid"
        lows = _extrema(joined[cmin], joined["output_id"], "min")
        highs = _extrema(joined[cmax], joined["output_id"], "max")
        # a member holding the rider unknown leaves its output's unknown
        lost = pd.Series(unknown_riders(joined, name), index=joined.index)
        unknown = lost.groupby(joined["output_id"], sort=True).any().to_numpy()
        lows[unknown], highs[unknown] = None, None
        # the *_first arrays are only read where their gate is True, and
        # a gate can only be True when its column exists
        no_gate = np.zeros(len(output_ids), dtype=bool)
        keep, key_first = no_gate, None
        grid_first, one_grid, alike = None, no_gate, single
        kinds = [None] * len(output_ids)
        if (kind_col := f"_{name}_coord_dtype") in joined.columns:
            kinds = grouped[kind_col].agg(["nunique", "first"])
            kinds = kinds["first"].where(kinds["nunique"] == 1, None).to_numpy()
        if key_col in joined.columns:
            keep = grouped[key_col].nunique().to_numpy() == 1
            key_first = grouped[key_col].first().to_numpy()
            if grid_col in joined.columns:
                grid_first = grouped[grid_col].first().to_numpy()
                one_grid = grouped[grid_col].nunique(dropna=False).to_numpy() == 1
        keep = keep & (not trimmed)
        # a window cut the values the source's identity describes
        windowed = (joined[cmin] != whole[cmin]) | (joined[cmax] != whole[cmax])
        windowed &= joined[cmin].notna()
        windowed = windowed.groupby(joined["output_id"], sort=True).any().to_numpy()
        keep = keep & ~windowed & ~unknown
        all_null = pd.isnull(lows) & pd.isnull(highs) & ~unknown
        if rides:
            # a rider's values differ member by member, so only a lone
            # member keeps identity — unless nobody states any values,
            # which every member says the same way
            keep = keep & ((single & ~modified) | all_null)
        step_ok, step_first, bare = no_gate, None, no_gate
        if step_col in joined.columns:
            one_step = grouped[step_col].nunique().to_numpy() == 1
            step_ok = keep & one_step
            if not (rides and (trimmed or concat)):
                # a lone member's rider keeps the grid its row states, and
                # so its step, as do members stating one rider of another
                # dimension alike, though not the values its identity
                # describes; a fractional grid's whole-tick step restates
                # no labels
                ends = grouped[[cmin, cmax]].nunique().to_numpy().max(axis=1) == 1
                alike = single if rides else single | ends
                bare = one_step & alike & ~step_ok & ~_fractional(joined, grid_col)
                step_ok = (step_ok | bare) & ~unknown
            step_first = grouped[step_col].first().to_numpy()
            if rides and concat:
                # the joined coordinate is a range when the segments are
                # (the members are already in the order they join in)
                order = {v: i for i, v in enumerate(output_ids)}
                codes = joined["output_id"].map(order).to_numpy()
                step_first = _concatenated_steps(joined, codes, name)
                step_ok = ~pd.isnull(step_first) & (not trimmed)
        unit_ok, unit_first = no_gate, None
        if unit_col in joined.columns:
            unit_ok = grouped[unit_col].nunique().to_numpy() == 1
            unit_first = grouped[unit_col].first().to_numpy()
            # members spelling one coordinate two ways (seconds beside
            # milliseconds) have no envelope in common: the magnitudes mean
            # different things, and only the loaded patch says which
            # spelling wins. No units at all is one spelling, not two.
            undecided = grouped[unit_col].nunique().to_numpy() > 1
            if undecided.any():
                lows = np.array(
                    [None if u else v for v, u in zip(lows, undecided)], dtype=object
                )
                highs = np.array(
                    [None if u else v for v, u in zip(highs, undecided)], dtype=object
                )
                step_ok = step_ok & ~undecided
        # a coordinate no member holds contributes nothing; one the members
        # do hold is always named, even when nothing about its values can
        # be stated — the patch will have it, so the catalog says so
        holds = joined[cmin].notna() | lost
        if key_col in joined.columns:
            holds = holds | joined[key_col].notna()
        by_output = holds.groupby(joined["output_id"], sort=True)
        absent = ~by_output.any().to_numpy()
        if conflict in ("keep_first", "drop") and not concat:
            ends = [c for c in (cmin, cmax, key_col, unit_col) if c in joined]
            lacking = ~by_output.all().to_numpy()
            differs = (grouped[ends].nunique(dropna=False) > 1).any(axis=1)
            settled = lacking if rides else lacking | np.asarray(differs)
            # Falling outputs load from the top down, single samples with no
            # step of their own by their stretch's grid.
            falls = set(
                joined["output_id"][_directions(joined[f"{plan_dim}_step"]) < 0]
            )
            if (spec := f"_{plan_dim}_stretch") in members:
                specs = zip(members["output_id"], members[spec], strict=True)
                falls |= {x for x, y in specs if isinstance(y, tuple) and y[1] < 0}
            falls = joined["output_id"].isin(falls)
            heads = [
                joined[~falls].drop_duplicates("output_id"),
                joined[falls].drop_duplicates("output_id", keep="last"),
            ]
            heads = pd.concat(heads).sort_values("output_id")
            first = heads[ends].to_numpy().T
            gone = ~holds[heads.index].to_numpy() | (conflict == "drop") | rides
            absent |= settled & gone
            lows = np.where(settled, first[0], lows)
            highs = np.where(settled, first[1], highs)
            keep, step_ok = keep & ~settled, step_ok & ~settled
            if unit_col in joined:  # the kept coordinate carries its units
                unit_first = np.where(settled, first[-1], unit_first)
                unit_ok = unit_ok | settled
        if rides and filled is not None:
            held, size = filled
            kind = joined.get(f"_{name}_coord_dtype", pd.Series(None, joined.index))
            drops = kind.groupby(joined["output_id"], sort=True).agg(_drops_filled)
            absent |= (held < size) & drops.to_numpy(dtype=bool)  # per output
            none = np.full(len(held), None, dtype=object)
            lows, highs = (np.where(held > 0, x, none) for x in (lows, highs))
            # a filled sample has no label, so neither step nor identity
            step_ok, keep = step_ok & (held >= size), keep & (held >= size)
        for index in np.flatnonzero(~absent & stated):
            step = step_first[index] if step_first is not None else None
            key = key_first[index] if key_first is not None else None
            unit = unit_first[index] if unit_first is not None else None
            grid = grid_first[index] if grid_first is not None else None
            # members alike state one float grid, though a window cut its samples
            shared = alike[index] and one_grid[index] and isinstance(grid, Grid)
            own = keep[index] or shared
            info = {
                cmin: lows[index],
                cmax: highs[index],
                step_col: step if step_ok[index] else None,
                key_col: key if keep[index] else None,
                grid_col: grid if own else None,
                kind_col: kinds[index],
                unit_col: unit if unit_ok[index] else None,
                "dims": dims,
                "windowed": bool(windowed[index]),
                "identified": not bare[index],
            }
            out.setdefault(int(output_ids[index]), {})[name] = info
    # the grid an output's stretch gives it discards the bounds of its cells
    cells = f"{plan_dim}_start" in coord_dims_map
    if cells and (spec := f"_{plan_dim}_stretch") in members:
        specs = members.groupby("output_id", sort=True)[spec].first()
        outputs = specs.index.to_numpy()
        for num, (output_id, stretch) in enumerate(zip(outputs, specs, strict=True)):
            if not isinstance(stretch, tuple):
                continue
            # a fill's window of one sample keeps that as it is, if it holds one
            lone = filled is not None and stretch[6] == 1 < stretch[3]
            if not (lone and filled[0][num]):
                info = out.get(int(output_id), {})
                for name in _cell_edge_names(plan_dim, info):
                    del info[name]
    return out


def _dims_by_output(joined: pd.DataFrame, grouped, coord_dims_map: Mapping):
    """
    Each coordinate, dims it rides, and the outputs whose members ride them.

    A coordinate can ride other dims in other patches; the map's dims, the
    first patch's, stand in where an output's members state none or
    disagree.
    """
    for name, dims_str in coord_dims_map.items():
        stated = np.full(grouped.ngroups, dims_str, dtype=object)
        if (column := f"_{name}_dims") in joined.columns:
            each = grouped[column]
            stated = each.first().where(each.nunique() == 1, dims_str).to_numpy()
        for dims in pd.unique(stated):
            yield name, dims, stated == dims


def _fractional(joined: pd.DataFrame, grid_col: str) -> np.ndarray:
    """Per output, whether a member states a fractional exact grid."""
    grids = joined.get(grid_col, pd.Series(None, index=joined.index, dtype=object))
    found = grids.map(lambda x: isinstance(x, tuple) and x[1] > 1).astype(bool)
    return found.groupby(joined["output_id"], sort=True).any().to_numpy()


def _with_windowed_dims(outputs: pd.DataFrame, aux_info, plan_dim: str):
    """
    Give each output the envelopes its windows left on its other dimensions.

    A window on a coordinate riding a dimension cuts that dimension too,
    which the output row, carried from its sources, does not say; nor
    can its identity still describe the values.
    """
    spans: dict[str, dict[int, tuple]] = {}
    for output_id, info in aux_info.items():
        for name, values in info.items():
            if name != plan_dim and values["windowed"] and values["dims"] == (name,):
                ends = (values[f"{name}_min"], values[f"{name}_max"])
                spans.setdefault(name, {})[output_id] = ends
    if not spans:
        return outputs
    outputs = outputs.copy(deep=False)
    ids = outputs["output_id"].astype(int)
    for name, ends in spans.items():
        hit = ids.isin(list(ends)).to_numpy()
        for position, end in enumerate(("min", "max")):
            new = ids.map({k: v[position] for k, v in ends.items()})
            outputs[f"{name}_{end}"] = outputs[f"{name}_{end}"].where(~hit, new)
        if (key := f"_{name}_def_key") in outputs:
            outputs[key] = outputs[key].astype(object).where(~hit, None)
    return outputs


def _with_exact_grids(outputs, members, sources, plan_dim: str):
    """
    State the fractional grid of the samples left along each other dimension.

    A row cut in time keeps its source's grid, and its own first label is a
    whole tick, which doesn't say where on that grid it lies. A grid that has
    the row's ends is the row's own. Returns the outputs and the dimensions
    settled so.
    """
    first = members[["output_id", "_patch_row"]].drop_duplicates("output_id")
    settled = set()
    for col in [x for x in outputs if x.startswith("_") and x.endswith("_grid")]:
        name = col[1 : -len("_grid")]
        ends = [f"{name}_min", f"{name}_max"]
        if name == plan_dim or not {*ends, col} <= set(sources):
            continue
        own = outputs[col]
        fractional = own.map(lambda x: isinstance(x, tuple) and x[1] > 1)
        if sources[ends[0]].dtype.kind in "mM" and fractional.any():
            fits = [grid_fits(*x) for x in zip(own, *(outputs[x] for x in ends))]
            held = first.merge(outputs[["output_id", *ends]], on="output_id")
            outputs = _carry_grids(outputs, held, sources, name)
            outputs = outputs.assign(**{col: own.where(fits, outputs[col])})
            settled.add(name)
    return outputs, settled


def _with_segment_grids(members: pd.DataFrame, name: str) -> pd.DataFrame:
    """
    State the part each member holds of the grid of its segment.

    A source of several segments states no grid, and one whose samples a
    selection thinned a finer one. A member cut from either says where the
    segment starts, and on which grid.
    """
    stated = members[grid := f"_{name}_grid"]
    held = members[f"_{name}_source_envelope"]
    held = [x.get(grid) if isinstance(x, dict) else None for x in held]
    # any other keeps its source's grid, which counts from the source's start
    finer = [
        isinstance(x, tuple) and isinstance(y, tuple) and x[:2] != y[:2]
        for x, y in zip(held, stated)
    ]
    stated = stated.where(~np.array(finer, dtype=bool))
    if stated.notna().all():
        return members
    alone = np.arange(len(members))  # each a source, and the output of it
    # a stretch relabels the output, not what the member loads
    rows = members.drop(columns=f"_{name}_stretch", errors="ignore")
    rows = rows.assign(_patch_row=alone, output_id=alone)
    rows[grid] = pd.Series(held, index=rows.index, dtype=object)
    own = _carry_grids(rows, rows, rows, name)[grid]
    return members.assign(**{grid: stated.where(stated.notna(), own)})


def _cell_key(value):
    """A cell as a cache key: a float by its bits, so -0.0 is not 0.0."""
    return value.hex() if isinstance(value, float) else (type(value), value)


@cache
def _record_cells(name: str) -> tuple[str, ...]:
    """The row cells `_coord_record_from_row` reads for coordinate ``name``."""
    ends = tuple(f"{name}_{x}" for x in ("min", "max", "step"))
    private = ("units", "coord_dtype", "def_key", "grid")
    return ends + tuple(f"_{name}_{x}" for x in private)


def _record_once(cache: dict, row: Mapping, name: str, **kwargs):
    """
    `_coord_record_from_row`, built once per distinct coordinate.

    Outputs cut to the same window state the same coordinate, and
    rebuilding a range's identity is the costly part. Records are frozen,
    so outputs can share one. The key is every cell the record reads.
    """
    cells = [_cell_key(row.get(x)) for x in _record_cells(name)]
    key = (name, *sorted(kwargs.items()), *cells)
    if key not in cache:
        cache[key] = _coord_record_from_row(row, name, **kwargs)
    return cache[key]


def _output_records(
    outputs: pd.DataFrame,
    token: str,
    aux_info: Mapping[int, Mapping[str, Mapping]] | None = None,
    sizes: Mapping[int, int] | None = None,
    planned: Set[str] = frozenset(),
    coord_names: Set[str] = frozenset(),
) -> list[SourceRecord]:
    """
    Convert plan output rows into ingestible source records.

    ``sizes`` names the outputs whose sample count is known (see
    `_whole_member_sizes`); every other output states none. ``planned``
    names the dimensions whose grids are the outputs' own, ``coord_names``
    the members' coordinates: a range of one the outputs dropped is no attr.
    """
    sizes = sizes or {}
    records = []
    aux_info = aux_info or {}
    # Envelope columns belong to coordinates actually present in a row;
    # an attr that merely looks envelope-shaped (channel_step with no
    # channel coord) is ordinary metadata and must be preserved. The
    # def-key columns are frame-wide, so the envelope-key sets repeat
    # across rows and the attr columns are cached by (dims, aux coord names).
    base_names = {
        key[1 : -len("_def_key")]
        for key in outputs.columns
        if key.startswith("_") and key.endswith("_def_key")
    }
    base_names |= coord_names | {"time", "distance"}  # the relation always has these
    public = [x for x in outputs.columns if not (x in _NON_ATTR or x.startswith("_"))]
    attr_cache: dict[tuple, list[str]] = {}
    coord_cache: dict[tuple, CoordRecord | None] = {}
    texts: dict[str, TypedValue | None] = {}  # typed values are frozen
    for row in outputs.to_dict("records"):
        output_id = int(row["output_id"])
        dims = str(row.get("dims") or "")
        dim_names = [d for d in dims.split(",") if d]
        aux = aux_info.get(output_id, {})
        coords = []
        for name in dim_names:
            record = _record_once(coord_cache, row, name, planned=name in planned)
            if record is not None:
                coords.append(record)
        # auxiliary (non-dimension) coordinates remain on the assembled
        # patches, so the catalog must keep describing them
        for name, info in aux.items():
            if name in dim_names:
                continue
            record = _record_once(
                coord_cache,
                info,
                name,
                dims=info["dims"],
                name_is_held=True,
                identified=info["identified"],
            )
            if record is not None:
                coords.append(record)
        cache_key = (dims, tuple(aux))
        attr_keys = attr_cache.get(cache_key)
        if attr_keys is None:
            coord_names = set(dim_names) | set(aux) | base_names
            envelope_keys = {
                f"{name}_{sfx}"
                for name in coord_names
                for sfx in ("min", "max", "step", "units")
            }
            attr_keys = [x for x in public if x not in envelope_keys]
            attr_cache[cache_key] = attr_keys
        attrs = {}
        for key in attr_keys:
            value = row[key]
            if type(value) is str:  # the common attr, typed once per spelling
                if value not in texts:
                    texts[value] = typed_value(value)
                typed = texts[value]
            elif value is None or (np.isscalar(value) and pd.isnull(value)):
                continue
            else:
                typed = typed_value(value)
            if typed is not None:
                attrs[key] = typed
        patch = PatchRecord(
            source_patch_key=str(output_id),
            dims=dims,
            # the plan carries the element dtype privately so a chained
            # chunk can still size patches by their memory footprint.
            # NaN is truthy, so `or ""` alone would store the string
            # "nan" and poison every later np.dtype() of this column.
            dtype=_row_str(row.get("_dtype")),
            data_size=sizes.get(output_id),
            attrs=attrs,
            coords=tuple(coords),
            # Plan attributes are resolved through members, not this row.
            attrs_complete=False,
        )
        records.append(
            SourceRecord(
                source_path=f"{PLAN_SCHEME}{token}/{output_id}",
                source_format="plan",
                format_version="",
                patches=(patch,),
            )
        )
    return records


def _decoded_to_open(name: str) -> bool:
    """
    Whether describing a format's patches already reads their data.

    Told by the resource its `get_metadata` asks for: one which is neither a
    path nor a file handle of DASCore's holds what was decoded to make it.
    """
    fiber_io = FiberIO.manager.get_fiberio(format=name)
    kind = _required_resource_type(fiber_io.get_metadata)
    handles = (BinaryReader, H5Reader, LocalPath)
    return hasattr(kind, "get_handle") and not issubclass(kind, handles)


class PlanResolver(PatchResolver):
    """
    Assemble plan-output rows from their member source patches.

    ``member_rows`` carries, per output, the full source row (path,
    format, identity, attrs) with the planned dimension's envelope
    replaced by the member's trim range; loading goes through ``loader``
    (live registry, files, and nested plan rows), applies the parent
    view's residual selections, then trims/merges via the assembly
    engine ("chunk" mode) or concatenates in order ("concat" mode).
    """

    def __init__(
        self,
        *,
        token: str,
        dim: str,
        member_rows: pd.DataFrame,
        loader: PatchResolver,
        merge_kwargs: Mapping,
        parent_residuals: tuple = (),
        mode: str = "chunk",
        aux_coords: frozenset[str] = frozenset(),
        origin_path=None,
        stamped: tuple[str, ...] | Mapping[str, str | None] = (),
        lossy: bool = False,
        trim_dims: tuple[str, ...] = (),
        parent_backend=None,
    ):
        if "output_id" not in member_rows.columns:
            msg = "member_rows must carry an output_id column."
            raise ValueError(msg)
        # plan invariant: outputs without members must never be published
        self.token = token
        self.dim = dim
        self.trim_dims = tuple(trim_dims)  # dims besides `dim` windows trim
        rows = member_rows.reset_index(drop=True)
        # What the index measured of each member's source, held beside
        # the rows rather than in them: every output slices this frame,
        # and a column is charged for at every slice. Row number is the
        # key, which the slices keep.
        self._source_stats = {
            name: _stat_column(rows[name])
            for name in SOURCE_STAT_COLUMNS
            if name in rows.columns
        }
        self.member_rows = rows.drop(columns=list(self._source_stats))
        self.loader = loader
        self.aux_coords = frozenset(aux_coords)
        self.merge_kwargs = dict(merge_kwargs)
        self.parent_residuals = tuple(parent_residuals)
        self.mode = mode
        # informational only: the directory/file the plan derived from
        self.origin_path = origin_path
        # attrs the outputs state about themselves rather than inherit, and
        # the dtypes their catalog presents them in, where it states one
        self.stamped = tuple(stamped)
        self.stamp_dtypes = dict(stamped) if isinstance(stamped, Mapping) else {}
        # Whether the outputs leave samples of their sources out. A lossy
        # plan must never be collapsed: its members do not cover their
        # sources, so re-planning over them would load back what it
        # dropped. See `collapse_working_df`.
        self.lossy = bool(lossy)
        # The index the members' `_index_row` numbers rows of, which only
        # equality consults: a file by its path, so no handle is held on
        # it (one open blocks removing it on Windows), and one in memory
        # as it is.
        self.parent_index = _index_named(parent_backend)

    def __getstate__(self) -> dict:
        """
        Pickle without an index held in memory, which cannot be pickled.

        Without it a member a selection trimmed before planning compares
        by metadata.
        """
        state = dict(self.__dict__)
        for name in (
            "_stored_by_row",
            "_members_by_output",
            "_member_records",
            "_outputs_in_files",
        ):
            state.pop(name, None)
        index = self.parent_index
        return state | {"parent_index": index if isinstance(index, str) else None}

    def live_entries(self) -> dict[str, dc.Patch]:
        """Expose the loader's live registry (for absorption/transfer)."""
        return self.loader.live_entries()

    def plan_entries(self) -> Mapping[str, PlanResolver]:
        """Route plan:// paths with this resolver's token to it."""
        nested = dict(getattr(self.loader, "plan_entries", dict)())
        nested[f"{PLAN_SCHEME}{self.token}/"] = self
        return nested

    def _assembler(self):
        # the fill is written once the members merge (`resolve`), so the
        # merge, and the ids it stamps, never see it
        merge = {k: v for k, v in self.merge_kwargs.items() if k != "fill_value"}
        return PatchAssembler(
            load_patch=self._load_member,
            merge_kwargs=merge,
            plan_dim=self.dim,
            array_source=self._member_array_source,
            can_use_index=self._can_load_member_from_index,
            sources_unchanged=self._sources_unchanged,
            trim_dims=self.trim_dims,
            aux_coords=bool(self.aux_coords),
            stamped=self.stamped,
        )

    def _can_load_member_from_index(self, row: Mapping) -> bool:
        """Whether a member reads as a window of its stored array, reading nothing."""
        if row.get("_modified"):
            # A trim is a window of the source, which is only placeable
            # when the row keeps the source's own range beside it --
            # which `_with_source_range` withholds from every row a
            # residual this plan cannot stand for would trim again.
            if _is_missing(row.get(source_range_column(self.dim, "low"))):
                return False
        else:
            # An unmodified row lies wholly inside any value selection on
            # the plan's dimension; other residuals need the loaded patch.
            for coords, samples, relative in self.parent_residuals:
                if samples or relative or set(coords) - {self.dim}:
                    return False
        return self._array_read_info(row) is not None

    def _sources_unchanged(self, rows: pd.DataFrame, strict=True) -> bool:
        """
        Whether every member source still is what the index recorded.

        A recipe reads the window the index promised rather than the whole
        array, so a file rewritten longer under the same key would come
        back the shape its row predicted and go unnoticed. Only a source
        measured now and found to be what was recorded keeps the recipe:
        a source `changed_sources` cannot measure refuses it too, and sends
        the merge down the patch path. Unless ``strict``, only a source
        measured and found changed counts.
        """
        return self.changed_sources(rows, skip_unmeasured=not strict) == []

    def changed_sources(self, rows: pd.DataFrame, skip_unmeasured=False):
        """
        The member sources which are no longer what the index recorded.

        What the index measured of each source came from the same join as
        the member rows and is held under their row numbers, so the two
        describe one revision of the index however long ago it was planned
        and nothing is asked of the index here. Each distinct source is
        measured once, by the same function the indexer records -- a file
        by its own stat, a directory-format unit by its manifest.

        A remote store is never touched. A path this process cannot stat,
        or one the index recorded nothing for, makes this None, or is left
        out with ``skip_unmeasured``, which also follows a member loading
        another plan's output to that plan's members. A recorded file which
        no longer answers (deleted, unreadable) is listed as changed.
        """
        stats, named = self._source_stats, "source_path" in rows.columns
        changed = self._nested_changes(rows) if skip_unmeasured and named else []
        if len(stats) != len(SOURCE_STAT_COLUMNS) or not named:
            return changed if skip_unmeasured else None
        # the row numbers this slice kept, which is what the stats are under
        taken = rows.index.to_numpy()
        paths = rows["source_path"].to_numpy()
        mtimes = stats[SOURCE_STAT_COLUMNS[0]][taken]
        sizes = stats[SOURCE_STAT_COLUMNS[1]][taken]
        seen = set()
        for path, mtime, size in zip(paths, mtimes, sizes, strict=True):
            path = _row_str(path)
            if path in seen:
                continue
            seen.add(path)
            if not path or not _is_local(path) or NO_STAT in (mtime, size):
                if skip_unmeasured:
                    continue
                return None
            if scan_unit_stats(path) != (int(mtime), int(size)):
                changed.append(path)
        return changed

    def _nested_changes(self, rows: pd.DataFrame) -> list[str]:
        """
        The changed sources of the plans whose outputs these rows load.

        A route which can't list its members (another library's loader,
        routing reads of its own rows) has its sources unmeasured, and they
        are left out, as ``skip_unmeasured`` asks; any route which can, a
        plan or one wrapping a plan, is measured.
        """
        paths = rows["source_path"].map(_row_str)
        changed = []
        for prefix, plan in getattr(self.loader, "plan_entries", dict)().items():
            ids = paths[paths.str.startswith(prefix)].str.removeprefix(prefix)
            if len(ids):
                try:
                    members = plan.member_rows
                except (AttributeError, NotImplementedError):
                    continue
                members = members[members["output_id"].isin(ids.astype(int))]
                changed += plan.changed_sources(members, skip_unmeasured=True)
        return changed

    def source_stats_of(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Put what the index measured back beside these member rows."""
        taken = rows.index.to_numpy()
        return rows.assign(**{k: v[taken] for k, v in self._source_stats.items()})

    @cached_property
    def _stats_by_path(self) -> dict[str, tuple[int, int]]:
        """What the index measured of each member's source, by its stored path."""
        none = np.empty(0, np.int64)  # an index which measured nothing
        stats = [self._source_stats.get(x, none).tolist() for x in SOURCE_STAT_COLUMNS]
        paths = self.member_rows["source_path"].map(_row_str)
        return dict(zip(paths, zip(*stats)))

    def _member_array_source(self, row: Mapping, shape) -> ArraySource | None:
        """
        Name the whole stored array a member is part of; nothing is read.

        The row states the shape its caller passes and the dtype the
        array comes back as, so a source which names the whole of it is
        enough to window the member out of it later. A row which states
        no dtype cannot be named and sends the merge down the patch path.

        A source's origin is the id of the array itself, which is the
        patch's `data_id` -- not the lineage `origin_id` beside it, which
        a processed patch keeps from what it was made of.
        """
        info = self._array_read_info(row)
        assert info is not None, "the preflight resolved every member's reader"
        loader, path, _, key = info
        dtype = row.get("_dtype")
        if not isinstance(dtype, str) or not dtype:
            return None
        origin = row.get("data_id")
        offsets = _row_str(row.get("_data_offsets"))
        unknown = (None, None)
        mtime, size = self._stats_by_path.get(path, unknown) if offsets else unknown
        source = ArraySource(
            path=str(loader.resolve_path(path)),
            format=_row_str(row.get("source_format")),
            version=_row_str(row.get("source_version")),
            key=key,
            origin_id="" if origin is None or pd.isnull(origin) else str(origin),
            offsets=_text_offsets(offsets),
            chunk_rows=int(row["_data_chunk_rows"]) if offsets else 0,
            mtime_ns=mtime,
            size_bytes=size,
        )
        return source.describe(shape, dtype)

    def _load_member(self, kwargs: Mapping) -> dc.Patch:
        """Load one member source patch, applying parent residuals."""
        trim = {}
        if kwargs.get("_modified"):
            # The index already selected the source row. Only coordinate
            # ranges are read hints: attrs may have been overridden by the
            # path and would reject the file before those overrides apply.
            dims = set(str(kwargs.get("dims", "")).split(","))
            trim = {
                k: v
                for k, v in kwargs.items()
                if k in dims
                and not str(k).startswith("_")
                and k not in _SOURCE_COLUMNS
                and k not in _READ_KWARGS
            }
            # Trim magnitudes are in the plan's unit; when the source file
            # spells the coordinate differently, a bare read hint would
            # trim the wrong physical interval, so it is dropped (hints
            # are optional — slower, never wrong) and the exact trim is
            # applied above in plan units.
            plan_units = _stated_units(kwargs.get(f"_{self.dim}_units"))
            source_units = _stated_units(
                kwargs.get(_source_units_column(self.dim), plan_units)
            )
            if plan_units is not None and source_units != plan_units:
                trim.pop(self.dim, None)
        if any(s or r for _, s, r in self.parent_residuals):
            # A patch-local residual resolves against the source patch, so
            # no hint may narrow the member before it runs; otherwise
            # select(time=(1, -1), relative=True).chunk(time=2) would trim
            # a second off each chunk instead of each file. The assembler
            # cuts the plan's window afterwards, on the plan's dimensions.
            trim = {}
        patch = self.loader.resolve(kwargs, **trim)
        patch = apply_exact_residuals(patch, self.parent_residuals)
        return self._in_plan_units(patch, kwargs)

    def _array_read_info(self, row: Mapping):
        """Resolve array-reader metadata without opening the source file."""
        path = _row_str(row.get("source_path"))
        if not path:
            return None
        if is_memory_uri(path) or path.startswith(PLAN_SCHEME):
            return None
        fmt = _row_str(row.get("source_format"))
        version = _row_str(row.get("source_version"))
        if not fmt or not version:
            return None
        loader = self.loader
        if not isinstance(loader, FileResolver):
            loader = getattr(loader, "file", None)
        if not isinstance(loader, FileResolver):
            return None
        try:
            # An exact version is required: without one the manager hands
            # back the newest reader, which may not match this file.
            fiber_io = FiberIO.manager.get_fiberio(format=fmt, version=version)
        except UnknownFiberFormatError:
            return None
        key = _row_source_patch_key(row)
        if key.isdigit():
            # A synthesized positional key binds against the full source
            # read (see FileResolver.resolve); an override which resolves
            # keys natively could match the wrong patch, or nothing.
            return None
        return loader, path, fiber_io, key

    def _in_plan_units(self, patch: dc.Patch, kwargs: Mapping) -> dc.Patch:
        """
        Re-express the chunked dimension in the unit the plan advertises.

        A partition mixing compatible spellings is planned in one of
        them, and the output rows say so, so a member kept in its own
        spelling would make the catalog describe an envelope no patch it
        yields actually has. Merging already converted its members; this
        covers the single-member outputs merging never visits.
        Identity mode is exempt: it promises the untouched patch.
        """
        if self.mode == "identity":
            return patch
        plan_units = _stated_units(kwargs.get(f"_{self.dim}_units"))
        if plan_units is None:
            return patch
        coord = patch.coords.coord_map.get(self.dim)
        current = getattr(coord, "units", None) if coord is not None else None
        # `==`, not `units_match`: the plan asks whether the values are
        # already at the right scale, and `m` and `100 cm` label the same
        # ones. Converting between them would relabel and change nothing.
        if current is None or get_quantity(current) == get_quantity(plan_units):
            return patch
        # raw_function: the conversion serves the plan's own bookkeeping,
        # and a history entry on some members but not others would make
        # the merge warn about histories differing.
        return dc.proc.units.convert_units.raw_function(patch, **{self.dim: plan_units})

    def resolve(self, row: Mapping, **trim) -> dc.Patch:
        """Assemble the output patch a plan row describes."""
        members = self._members_of(row)
        if self._cuts_outputs(members) and self.cuts_unread(row):
            patch = read_what_is_kept(
                lambda: self._assemble(row, members, **trim),
                lambda: self._sources_unchanged(members, strict=False),
            )
        else:
            patch = self._assemble(row, members, **trim)
        # an identity plan's outputs are its members, a file's keep its name
        if self.mode != "identity" and (source := patch._source) is not None:
            patch = patch.update(source=replace(source, planned=True))
        return patch

    def _members_of(self, row: Mapping) -> pd.DataFrame:
        """The member rows of the output a plan row describes."""
        output_id = int(_row_source_patch_key(row))
        return self.member_rows[self.member_rows["output_id"] == output_id]

    def output_unchanged(self, row: Mapping) -> bool:
        """Whether no file an output is made of changed since it was indexed."""
        return self._sources_unchanged(self._members_of(row), strict=False)

    def cuts_unread(self, row: Mapping) -> bool:
        """
        Whether an output can be put together unread, so a cut of it reads less.

        Not a fill's, which places its window's members itself.
        """
        if self.merge_kwargs.get("fill_value") is not None:
            return False
        if self.mode == "identity" and "shared" not in self.merge_kwargs:
            return False
        return int(_row_source_patch_key(row)) in self._outputs_in_files

    def _cuts_outputs(self, members: pd.DataFrame) -> bool:
        """Whether any of an output's members is a part of another plan's output."""
        if not (self.parent_residuals or np.any(members.get("_modified", False))):
            return False
        return members["source_path"].map(_row_str).str.startswith(PLAN_SCHEME).any()

    @cached_property
    def _outputs_in_files(self) -> frozenset[int]:
        """
        The outputs made of local files alone, by plans which can leave them unread.

        Data in memory may be of any library, a remote file is reopened without
        its store's options, a file decoded to be opened would be decoded again
        for its window, and a snap or a pad reads all of what it is given.
        """
        if {"snap", "pad"} & set(self.merge_kwargs):
            return frozenset()
        paths = self.member_rows["source_path"].map(_row_str)
        # live patches, plans and remote files are named by URIs
        held = (paths != "") & ~paths.str.contains("://", regex=False)
        formats = self.member_rows["source_format"].map(_row_str)
        decoded = [x for x in formats[held].unique() if _decoded_to_open(x)]
        held &= ~formats.isin(decoded)
        for name in SOURCE_STAT_COLUMNS:
            # `output_unchanged` passes over a file the index didn't measure
            held &= self._source_stats.get(name, NO_STAT) != NO_STAT
        for prefix, plan in getattr(self.loader, "plan_entries", dict)().items():
            if (nested := paths.str.startswith(prefix)).any():
                ids = paths[nested].str.removeprefix(prefix).astype(int)
                held[nested] = ids.isin(getattr(plan, "_outputs_in_files", ()))
        if self.merge_kwargs.get("fill_value") is not None:
            # a fill loads what states no step, and then forgets its file
            held &= self.member_rows[f"{self.dim}_step"].notna()
        whole = held.groupby(self.member_rows["output_id"]).all()
        return frozenset(whole.index[whole].astype(int))

    def _assemble(self, row: Mapping, members: pd.DataFrame, **trim) -> dc.Patch:
        """Load the members of an output and put them together."""
        output_id = int(_row_source_patch_key(row))
        dim, merge = self.dim, self.merge_kwargs
        if self.mode == "identity":
            # one untouched member per output; residuals apply at load
            assert len(members) == 1
            member = members.iloc[0].to_dict()
            patch = self._load_member(member)
            if (shared := merge.get("shared")) is not None:
                patch = _on_stretch_grid(patch, shared, member)
            if (snap := merge.get("snap")) is not None:
                if (names := snap_names(snap[0], patch.dims)) is not None:
                    patch = patch.snap_coords(*names, **snap[1])
            for name in patch.dims if "pad" in merge else ():
                if isinstance(spec := member.get(f"_{name}_stretch"), tuple):
                    grid = stretch_coordinate(spec, patch.get_coord(name).units)
                    if len(grid) == len(patch.get_coord(name)):  # nothing to fill
                        patch = _on_stretch_grid(patch, name, member)
                    else:
                        patch = fill_on_grid(patch, name, grid, merge["pad"])
        elif self.mode == "concat":
            # the plan decided what fits together; assembly executes it
            # each member trimmed as the plan cut it, as assembly trims one
            load = self._assembler()._load_trimmed_patch
            loaded = [load(x, members) for x in members.to_dict("records")]
            # Joined where the members are: lazy ones stay lazy where they can.
            patch = concatenate_planned(
                loaded,
                dim,
                count=merge.get("count"),
                conflict=merge.get("conflict", "raise"),
            )
        else:
            # one output's members are of one kind, which a plan of several
            # holds as objects
            members = _own_dtypes(members, dim)
            # a fill's members fill onto their output's slice of the
            # stretch's grid, or the part a trim asks for, loading only
            # the members reaching it
            if fill := (merge.get("fill_value") is not None):
                spec = members[f"_{dim}_stretch"].iloc[0]
                units = _stated_units(members[f"_{dim}_units"].iloc[0])
                # a whole stretch keeps the grid its members fill onto themselves
                whole = not isinstance(spec, tuple) or spec[5:7] == (0, spec[3])
                grid = None if whole and not trim else stretch_coordinate(spec, units)
                if (window := trim.get(dim)) is not None:
                    # other policies settle attrs over every member
                    if merge.get("conflict", "raise") == "raise":
                        members = reached(members, dim, *window)
                    grid = None if grid is None else grid.select(tuple(window))[0]
            joined = members.assign(current_index=output_id)
            if fill and grid is not None and len(grid) == 1:
                # a sample read beside a window inside a gap is no sample of
                # it, so it is placed by position below, not relabelled
                joined = joined.assign(**{f"_{dim}_stretch": None})
            (patch,) = self._assembler()._patch_from_instruction_df(joined)
            if fill:
                patch = fill_on_grid(patch, dim, grid, merge, row.get("_dtype"))
        return self._stamp(patch, row)

    def layout_data_id(self, output: int) -> str | None:
        """
        The data id an output of files loads with, reading nothing.

        See `PatchAssembler.layout_data_id`. A member a selection trimmed
        before planning is named from its parent's index row. None for any
        output but a chunk's, one holding a member which is not a file, one
        whose selections name a coordinate beside its dimensions (loading
        derives that select), and one which fills or restates attrs.
        """
        fills = self.merge_kwargs.get("fill_value") is not None
        if self.mode not in ("chunk", "select") or self.stamped or fills:
            return None
        records = self._member_records
        rows = [records[x] for x in self._members_by_output[output]]
        paths = [_row_str(x.get("source_path")) for x in rows]
        if any(is_memory_uri(x) or x.startswith(PLAN_SCHEME) for x in paths):
            return None
        named = {name for coords, _, _ in self.parent_residuals for name in coords}
        if any(named - set(str(x["dims"]).split(",")) for x in rows):
            return None
        stored = [self._stored_by_row.get(_cut_index_row(x)) for x in rows]
        return self._assembler().layout_data_id(rows, stored)

    @cached_property
    def _member_records(self) -> list[dict]:
        """Every member row as a mapping, made once for every output."""
        return self._assembler()._df_to_dict_list(self.member_rows)

    @cached_property
    def _members_by_output(self) -> dict:
        """The positions of each output's member rows, found once."""
        return self.member_rows.groupby("output_id", sort=False).indices

    @cached_property
    def _stored_by_row(self) -> dict:
        """The parent's index rows of every cut member, queried once."""
        rows = (_cut_index_row(x) for x in self._member_records)
        wanted = sorted({x for x in rows if x is not None})
        found = _index_rows(self.parent_index, wanted) if wanted else None
        return {} if found is None else {x["_patch_row"]: x for x in found}

    def _stamp(self, patch: dc.Patch, row: Mapping) -> dc.Patch:
        """
        Apply the attrs the outputs state about themselves, if any.

        An output is assembled from its members, so it carries their
        attrs and knows nothing of why it was cut out. `stamped` is how
        an operation which does know says so -- `Spool.expand_by`
        recording which value each patch was split on -- and it keeps
        the patch which comes out agreeing with the row `get_contents`
        shows for it. Nothing else needs filling: under every `conflict`
        policy the row and the assembled patch reach the same values --
        the members agree, or both take the first member's, or both
        carry nothing.
        """
        if not self.stamped:
            return patch
        dtypes = self.stamp_dtypes
        stamps = {x: _stamp_value(row.get(x), dtypes.get(x)) for x in self.stamped}
        return patch.update_attrs(**stamps)


def _stamp_value(value, dtype: str | None):
    """
    A stamp as its own catalog presents it, from a row of any catalog.

    A union's row may lack the column (the index drops blanks) or widen it
    (float for integers beside an unstated row, object beside other values).
    """
    if dtype is None:
        return value
    if pd.isna(value):
        return "" if dtype == "str" else None
    return int(value) if dtype == "Int64" else value


def _index_named(backend):
    """An index by what reopens it: its file's path, or itself if in memory."""
    path = getattr(backend, "_path", ":memory:")
    return backend if path == ":memory:" else path


def _index_rows(index, patch_rows: list[int]) -> list[dict] | None:
    """
    The rows an index holds under these numbers, or None if it is gone.

    An index file is opened read-only for the query and closed after.
    """
    if index is None or (isinstance(index, str) and not Path(index).is_file()):
        return None
    if not isinstance(index, str):
        return index.query(patch_rows=patch_rows).to_dict("records")
    backend = None
    try:
        backend = get_backend(index, read_only=True)
        return backend.query(patch_rows=patch_rows).to_dict("records")
    except (sqlite3.Error, pd.errors.DatabaseError, InvalidIndexError):
        return None  # rewritten since, by another version, or damaged
    finally:
        if backend is not None:
            backend.close()


def _cut_index_row(member: Mapping) -> int | None:
    """
    The parent's index row of a member cut from its array, else None.

    A member the plan cut, or one a selection cut before planning (which
    states no id until it loads), is part of the array that row states.
    """
    row = member.get("_index_row")
    cut = member.get("_modified") or _is_missing(member.get("data_id"))
    if not cut or row is None or _is_missing(row):
        return None
    return int(row)


def _trimmed_dims(
    residuals, coord_dims_map: Mapping, rows: pd.DataFrame | None = None
) -> frozenset[str]:
    """
    The dimensions a residual (load-time) selection trims.

    With ``rows``, also those a selected coordinate rides in any of them.
    """
    names = {n for coords, _, _ in residuals for n in coords}
    stated = [coord_dims_map.get(n, n) for n in names]
    if rows is not None:
        found = [f"_{n}_dims" for n in names if f"_{n}_dims" in rows.columns]
        stated += [x for column in found for x in rows[column].dropna()]
    return frozenset(d for x in stated for d in str(x).split(",") if d)


def stale_def_keys(residuals, coord_dims_map: Mapping, columns) -> list[str]:
    """
    The def-key columns which describe coordinates a residual will trim.

    A residual selection is applied when a patch is loaded, so until then
    the identity claims (def keys) of coordinates on the trimmed
    dimensions describe the untrimmed values and must not be compared or
    published.
    """
    trimmed = _trimmed_dims(residuals, coord_dims_map)
    return [
        f"_{c}_def_key"
        for c, dims_str in coord_dims_map.items()
        if set(str(dims_str).split(",")) & trimmed and f"_{c}_def_key" in columns
    ]


def _member_residuals(parent: PatchCatalog, sources: pd.DataFrame) -> tuple:
    """
    The selections the source rows load under, which the parent view states.

    A collapsed re-plan (`collapse_working_df`) plans over a plan's members
    rather than its outputs, and they load under that plan's selections
    first, as its outputs did: their trimmed envelopes reach the loader
    only as hints, which a patch in memory ignores.
    """
    resolver = parent.resolver
    if isinstance(resolver, PlanResolver) and "source_path" in sources.columns:
        own = f"{PLAN_SCHEME}{resolver.token}/"
        if not sources["source_path"].astype(str).str.startswith(own).any():
            return (*resolver.parent_residuals, *parent.residuals)
    return tuple(parent.residuals)


def _whole_member_sizes(trims: pd.DataFrame, sources: pd.DataFrame) -> dict[int, int]:
    """
    The sample count of each output which is one whole member.

    Such an output *is* that patch, so it holds the samples the patch
    states. An output assembled from more than one member, or from a
    member a trim cuts down, has a size only the loaded patch knows, and
    states none rather than a member's.
    """
    if trims.empty or "_data_size" not in sources.columns:
        return {}
    counts = trims.groupby("output_id")["_patch_row"].transform("size").to_numpy()
    modified = np.asarray(trims.get("_modified", False), dtype=bool)
    whole = trims[(counts == 1) & ~modified]
    lookup = sources.drop_duplicates("_patch_row").set_index("_patch_row")["_data_size"]
    out = {}
    whole_rows = zip(whole["output_id"], whole["_patch_row"], strict=True)
    for output_id, patch_row in whole_rows:
        size = lookup.get(patch_row)
        if not pd.isnull(size):
            out[int(output_id)] = int(size)
    return out


def _value_residuals_on(residuals, name: str) -> bool:
    """
    Whether every residual is one plain value range on ``name``.

    Such a selection is projected onto the relation's envelopes before
    anything is planned, so a row it narrows says so (`_modified`) and a
    row it leaves whole still states its source's own range. Nothing
    else can: a sample or relative selection resolves against the loaded
    patch, one naming another coordinate trims an axis the row still
    describes whole, one which is not a range never reached the
    envelopes at all, and a unit-bearing one is clipped by a different
    conversion than the patch itself makes.
    """
    for coords, samples, relative in residuals:
        if samples or relative or set(coords) - {name}:
            return False
        value = coords.get(name)
        if getattr(value, "magnitudes", None) is not None or not is_range(value):
            return False
        if any(hasattr(bound, "units") for bound in value):
            return False
    return True


def _with_source_range(sources: pd.DataFrame, name: str, residuals) -> pd.DataFrame:
    """
    Keep each source's own range on the plan dimension beside its trim.

    A member the plan cuts states the window it was cut to, and placing
    that window back on the file's samples takes the range the file
    itself spans. Only a row which describes the whole of its source
    states one: a row a residual selection already trimmed no longer
    does, and neither does one which arrived trimmed for a reason this
    plan cannot name. A residual selection a window cannot stand for
    takes the range from every row, cut or not, leaving where it starts.
    """
    columns = [source_range_column(name, x) for x in SOURCE_RANGE_ENDS]
    if residuals and not _value_residuals_on(residuals, name):
        # Such a residual re-trims whatever the member load returns, so
        # its trimmed rows must not take the recipe; dropping the range
        # is what refuses them (`_can_load_member_from_index`). Its start
        # still places the samples of a plan over the members.
        low = _with_source_range(sources, name, ()).get(columns[0])
        if low is not None:
            low = low.to_frame(f"{name}_min")
            sources = _with_grid_origins(sources, name, low)
        return sources.drop(columns=columns, errors="ignore")
    if set(columns).issubset(sources.columns):
        # already carried: these rows are the members of a plan on this
        # same dimension, and the range beside them is still the file's
        return sources
    envelope = [f"{name}_{x}" for x in ("min", "max", "step")]
    if not set(envelope).issubset(sources.columns):
        return sources
    modified = sources.get("_modified", pd.Series(False, index=sources.index))
    whole = pd.Series(~np.asarray(modified, dtype=bool), index=sources.index)
    values = {
        column: sources[source].where(whole)
        for column, source in zip(columns, envelope, strict=True)
    }
    return sources.assign(**values)


def _with_grid_origins(rows: pd.DataFrame, name: str, whole) -> pd.DataFrame:
    """
    The rows stating where their source's grid on ``name`` starts, from ``whole``.

    The planner places a trimmed row's samples on that grid (see
    `_sample_lattices`); a row already stating where it starts keeps that.
    """
    column = f"_{name}_source_envelope"
    held = rows.get(column, pd.Series(None, index=rows.index, dtype=object))
    origins = [
        old if isinstance(old, dict) or pd.isnull(new[f"{name}_min"]) else new
        for new, old in zip(whole.to_dict("records"), held.to_numpy(), strict=True)
    ]
    return rows.assign(**{column: pd.Series(origins, index=rows.index, dtype=object)})


def with_untrimmed_origins(
    rows: pd.DataFrame, dim: str | None, catalog: PatchCatalog
) -> pd.DataFrame:
    """
    A view's rows, stating where each one's grid on ``dim`` starts.

    A selection on other dimensions marks the rows it cuts trimmed
    (`_modified`) but leaves their labels on ``dim`` their source's own,
    so each row's first label there still places its samples. A plan's
    output counts too, as it does whole: a selection's envelope ends on
    the samples it keeps (#1127). A selection on another coordinate along
    ``dim`` moved that label, and maybe the grid counting from it, so both
    come from the index.
    """
    residuals = catalog.residuals
    if not residuals or dim is None or f"{dim}_min" not in rows.columns:
        return rows
    whole, columns = rows, [f"{dim}_min", f"_{dim}_grid"]
    if dim in _trimmed_dims(residuals, catalog.backend.coord_dims_map()):
        if f"_{dim}_source_envelope" in rows.columns:
            return rows
        ids = rows["_patch_row"].tolist()
        whole = catalog.backend.query(patch_rows=ids).set_index("_patch_row").loc[ids]
    return _with_grid_origins(rows, dim, whole[whole.columns.intersection(columns)])


def derived_catalog(
    *,
    source_rows: pd.DataFrame,
    plan,
    parent: PatchCatalog | None,
    merge_kwargs: Mapping,
    mode: str = "chunk",
    origin_path=None,
    stamped: tuple[str, ...] | Mapping[str, str] = (),
    lossy: bool = False,
    snapped: Mapping[int, Mapping[str, Any]] | None = None,
    restated: tuple[str, ...] | None = None,
) -> PatchCatalog:
    """
    Materialize a plan into a fresh in-memory catalog.

    ``source_rows`` are the full member source rows (path/format/
    identity plus envelopes and attrs) keyed by ``_patch_row`` matching
    ``plan.members``; ``parent`` supplies the resolver (live registry,
    file root, nested plans) and the residual selections its view
    carried, which member loading re-applies; ``stamped`` may map to dtypes.
    ``snapped`` maps outputs to the coordinates a snap gives them at load.
    ``restated`` names the dimensions the rows identify as selections leave
    them, None where `with_cut_coords` restated all.
    """
    token = secrets.token_hex(8)
    name = plan.dim
    # a plan over stamped rows keeps stating the stamps
    stamps = dict(parent._stamps) if parent is not None else {}
    stamps |= stamped if isinstance(stamped, Mapping) else {}
    # a plan's diagnostics describe it; loading never reads them
    trims = plan.members.drop(columns=list(PIECE_COLUMNS), errors="ignore")
    trim_cols = [c for c in trims.columns if c not in ("_patch_row",)]
    # rows re-planned from an earlier chunk's members carry its grid slices
    sources = source_rows.drop(columns=[f"_{name}_stretch"], errors="ignore")
    if "_patch_row" not in sources.columns:
        sources = _ensure_patch_row(sources)
    # Trim magnitudes are in the plan's (partition-normalized) unit; the
    # source's own spelling survives under a renamed column so member
    # loading can tell when a bare read hint would mean the wrong unit.
    unit_col = f"_{name}_units"
    source_unit_col = _source_units_column(name)
    if unit_col in trim_cols and unit_col in sources.columns:
        if source_unit_col in sources.columns:
            # Re-chunking a derived view: these rows already record the
            # file's own spelling, and that — not the previous plan's
            # unit — is what the loader will meet. Renaming again would
            # also duplicate the column, which silently drops one of the
            # two when the rows become load kwargs.
            sources = sources.drop(columns=[unit_col])
        else:
            sources = sources.rename(columns={unit_col: source_unit_col})
    parent_residuals = () if parent is None else _member_residuals(parent, source_rows)
    residuals = tuple(parent_residuals)
    if plan.trim_dims:  # explicit windows' trims act as residuals here
        residuals += ((dict.fromkeys(plan.trim_dims), False, False),)
    sources = _with_source_range(sources, name, residuals)
    # Resolve source paths once before deriving both members and fill anchors.
    root = getattr(parent.resolver, "_root", None) if parent is not None else None
    upaths = {}
    if isinstance(root, UPath) and "source_path" in sources.columns:
        file_resolver = FileResolver(root)
        resolved = [file_resolver.resolve_path(x) for x in sources["source_path"]]
        sources = sources.assign(source_path=[str(x) for x in resolved])
        # a remote root's storage options (e.g. auth headers) live on its
        # UPaths, which the loader reopens the rows by
        upaths = {
            str(x): x for x in resolved if isinstance(x, UPath) and not is_local_path(x)
        }
    elif root is not None and "source_path" in sources.columns:
        # a local root joins plain paths, which reopen without a UPath
        texts = resolve_texts_against_root(sources["source_path"], root)
        sources = sources.assign(source_path=texts)
    member_rows = trims[["_patch_row", *[c for c in trim_cols]]].merge(
        sources.drop(columns=[c for c in trim_cols if c in sources], errors="ignore"),
        on="_patch_row",
        how="left",
    )
    # where a member states no start of its own (the frame held the column
    # only for other rows' segments), its source's places its samples
    origin = f"_{name}_source_envelope"
    if origin in trim_cols and origin in sources:
        stated = sources.drop_duplicates("_patch_row").set_index("_patch_row")[origin]
        held = member_rows[origin]
        fallback = member_rows["_patch_row"].map(stated)
        member_rows[origin] = held.where(held.notna(), fallback)
    if origin in trim_cols and f"_{name}_grid" in member_rows:
        member_rows = _with_segment_grids(member_rows, name)
    # the member's trimmed range replaces the source envelope for loading
    member_rows = member_rows.drop(columns=["_patch_row"])
    loader = CompositeResolver()
    if parent is not None:
        paths = member_rows.get("source_path", pd.Series(dtype=str)).astype(str)
        # live patches and plans are named by URIs; a file path names neither
        member_paths = set(paths[paths.str.contains("://", regex=False)])
        loader.absorb(parent.resolver, paths=member_paths)
        loader.file._upaths.update(upaths)
        # a directory's members read under the decode it scanned them with
        columns = ["source_path", "source_format", "source_version"]
        if set(columns) <= set(member_rows.columns):
            stated = member_rows[columns].drop_duplicates()
            # whole columns as lists: a row at a time is slow for text
            stated = zip(*(stated[x].tolist() for x in columns), strict=True)
            loader.file.hold_decodes(directory_decodes(parent.resolver, stated))
    coord_dims_map = {} if parent is None else parent.backend.coord_dims_map()
    # sources planned anew hold the bounds of cells their parent's join discarded
    for edge in (f"{name}_start", f"{name}_stop"):
        if len(dims := sources.get(f"_{edge}_dims", pd.Series(dtype=object)).dropna()):
            coord_dims_map.setdefault(edge, dims.iloc[0])
    # a coordinate riding a dimension it is not named for, on any member,
    # is associated; the array path rebuilds dimension coordinates only
    aux_coords = frozenset(
        () if parent is None else parent.backend.associated_coord_names()
    )
    resolver = PlanResolver(
        token=token,
        dim=name,
        member_rows=member_rows,
        loader=loader,
        merge_kwargs=merge_kwargs,
        parent_residuals=parent_residuals,
        mode=mode,
        aux_coords=aux_coords,
        origin_path=origin_path,
        stamped={x: stamps.get(x) for x in dict.fromkeys([*stamped, *stamps])},
        lossy=lossy,
        trim_dims=plan.trim_dims,
        parent_backend=None if parent is None else parent.backend,
    )
    backend = get_backend(":memory:")
    # residual selections trim at load; identity claims (def keys) for
    # coordinates on the trimmed dims would describe the untrimmed values
    trimmed_dims = _trimmed_dims(residuals, coord_dims_map, sources)
    outputs = plan.outputs
    if stale_keys := stale_def_keys(residuals, coord_dims_map, outputs.columns):
        cut = {name, *plan.trim_dims}
        # the ends of labels don't tell them apart, so what does is kept
        held = {
            x: outputs[x].where(only_labels(outputs, x[1:-8]) | (restated is not None))
            for x in stale_keys
            if x[1:-8] not in cut and (restated is None or x[1:-8] in restated)
        }
        outputs = outputs.drop(columns=stale_keys).assign(**held)
    fills = merge_kwargs.get("fill_value") is not None
    aux_info = _aux_coord_info(
        sources,
        trims,
        name,
        coord_dims_map,
        trimmed_dims,
        concat=mode == "concat",
        conflict=merge_kwargs.get("conflict"),
        source_trimmed=_trimmed_dims(parent_residuals, coord_dims_map),
        filled=_fill_held(plan.members, name) if fills and len(trims) else None,
    )
    outputs = _with_windowed_dims(outputs, aux_info, name)
    outputs, settled = _with_exact_grids(outputs, trims, sources, name)
    padded = snapped if "pad" in merge_kwargs and snapped else ()
    used = sources[sources["_patch_row"].isin(trims["_patch_row"])].dropna(
        axis=1, how="all"
    )
    records = _output_records(
        outputs,
        token,
        aux_info=aux_info,
        sizes=_whole_member_sizes(trims[~trims["output_id"].isin(padded)], sources),
        planned={name, *settled},
        coord_names={x for x in coord_dims_map if f"_{x}_dims" in used} - {name},
    )
    if parent is not None and "_index_row" in sources.columns:
        records = _with_parent_runs(records, parent.backend, trims, sources, name, mode)
    if snapped:
        records = _with_snapped(records, snapped)
    backend.write_sources(records)
    return PatchCatalog(backend=backend, resolver=resolver, stamps=stamps)


def _with_snapped(records, snapped) -> list:
    """The records with each output's snapped coordinates stated as they load."""
    out = []
    for source in records:
        patches = []
        for patch in source.patches:
            new = snapped.get(int(patch.source_patch_key), {})
            coords = []
            for coord in patch.coords:
                if (snap := new.get(coord.coord_name)) is not None:
                    restated = _coord_record(coord.coord_name, snap.to_summary())
                    assert restated is not None  # a snapped coordinate has a dtype
                    coord = replace(restated, coord_dims=coord.coord_dims)
                coords.append(coord)
            patches.append(replace(patch, coords=tuple(coords)))
        out.append(replace(source, patches=tuple(patches)))
    return out


def _with_parent_runs(
    records, parent_backend, trims, sources, name: str, mode: str = "chunk"
) -> list:
    """
    The records with the runs their members' coordinates hold in the parent.

    An output of one member holds that member's values, perhaps trimmed,
    so it takes the member's runs; the reports clip runs to each row's
    envelope. An output of several takes runs only for a coordinate which
    kept its identity, and so equals each member's. None takes runs along
    the planned dimension, which the plan cut at its holes (or filled),
    except a concatenation's, which keeps each member's runs as segments, and
    windows' (mode "select"), which keep their member's gaps.
    Members find their runs through the parent's patch rows (``_index_row``).
    """
    # whole columns as lists, which box as iterating them does, only faster
    index_rows = dict(
        zip(sources["_patch_row"].tolist(), sources["_index_row"].tolist(), strict=True)
    )
    members: dict[str, list] = {}
    pairs = zip(trims["output_id"].tolist(), trims["_patch_row"].tolist(), strict=True)
    for output_id, patch_row in pairs:
        members.setdefault(str(int(output_id)), []).append(index_rows.get(patch_row))
    known = {x for ids in members.values() for x in ids if pd.notna(x)}
    runs = parent_backend.patch_runs(known)
    concat = mode == "concat"
    if not runs and not concat:
        return records
    rows = trims.groupby("output_id", sort=False)
    out = []
    for source in records:
        patches = []
        for patch in source.patches:
            ids = list(dict.fromkeys(members.get(patch.source_patch_key, [])))
            held = runs.get(ids[0], {}) if ids and pd.notna(ids[0]) else {}
            coords = []
            for coord in patch.coords:
                planned = name in str(coord.coord_dims).split(",") and mode != "select"
                parent = held.get(coord.coord_name)
                several = len(ids) > 1 and not coord.data_id
                if concat and coord.coord_name == name:
                    group = rows.get_group(int(patch.source_patch_key))
                    coord = _segment_runs(coord, group, runs, index_rows, name)
                # without ends a record states no values, whose kind it doesn't know
                unstated = coord.min_float is None and coord.min_int is None
                # one segment of the member's, which its own step and grid place
                single = coord.step_int is not None or coord.step_float is not None
                if parent is None or planned or several or unstated or single:
                    coords.append(coord)
                    continue
                same = (parent.value_kind, parent.is_relative, parent.units)
                assert same == (coord.value_kind, coord.is_relative, coord.units)
                carried = {x: getattr(parent, x) for x in _CARRIED_RUN_FIELDS}
                coords.append(replace(coord, **carried))
            patches.append(replace(patch, coords=tuple(coords)))
        out.append(replace(source, patches=tuple(patches)))
    return out


def _segment_runs(coord, members, runs, index_rows, name: str):
    """A concatenated coordinate's runs: each member's, or the member as one."""
    kind, absolute = coord.value_kind, not coord.is_relative
    # a dimension the concatenation made, or one segment on whole ticks
    if f"{name}_step" not in members or coord.step_int:
        return coord
    records = []
    for row in members.to_dict("records"):
        held = runs.get(index_rows.get(row["_patch_row"]), {}).get(coord.coord_name)
        if held is not None and held.runs:
            # a member in another spelling of the unit states its runs in it
            to = partial(convert_units, to_units=coord.units, from_units=held.units)
            low, high = (row[f"{name}_{x}"] for x in ("min", "max"))
            for run in index_runs(held.runs, kind, absolute):
                if kind == "num" and held.units != coord.units:
                    step = run.step and to(run.min + run.step) - to(run.min)
                    run = replace(run, min=to(run.min), max=to(run.max), step=step)
                if run.max < low or run.min > high:
                    continue  # the member is a window beside it
                start, stop = max(run.min, low), min(run.max, high)
                if (start, stop) != (run.min, run.max):
                    if run.step is None:  # only a read tells its samples now
                        return replace(coord, run_count=held.run_count, runs=())
                    part = (stop - start) / (run.max - run.min) * (run.count - 1)
                    run = RunRecord(round(part) + 1, start, stop, run.step)
                records.append(run)
            continue
        low, high, step = (row[f"{name}_{x}"] for x in ("min", "max", "step"))
        # with no step, or a step of zero, its count is unknown, so its runs are too
        if pd.isnull(step) or not to_float(step):
            return coord
        count = round(to_float(high - low) / abs(to_float(step))) + 1
        if records and (prev := records[-1]).step == step:
            # it continues the grid before it exactly, above or below it
            if (low - prev.max if to_float(step) > 0 else high - prev.min) == step:
                count = records.pop().count + count
                low, high = min(low, prev.min), max(high, prev.max)
        records.append(RunRecord(count, low, high, step))
    if len(records) < 2:
        return coord
    grid = dict.fromkeys(("step_float", "step_int", *_EXACT_GRID_FIELDS))
    runs = stored_runs(records, kind, absolute)
    return replace(coord, **grid, is_exact=False, run_count=len(records), runs=runs)


# What a coordinate's runs say of it, beyond its envelope.
_CARRIED_RUN_FIELDS = (
    "step_float",
    "step_int",
    "run_count",
    "runs",
)


def reached(members: pd.DataFrame, dim: str, start, stop) -> pd.DataFrame:
    """The fill members within half a step of a window, or else the nearest."""
    low, high = members[f"{dim}_min"], members[f"{dim}_max"]
    start, stop = (
        x if y is None else y for x, y in ((low.min(), start), (high.max(), stop))
    )
    half = members[f"{dim}_step"].abs().max() / 2
    if not (reach := (high >= start - half) & (low <= stop + half)).any():
        reach = (low - start).abs() == (low - start).abs().min()
    return members[reach]


def cut_before_plans(catalog: PatchCatalog, dim: str) -> set:
    """
    The patch rows of plan outputs which a selection on ``dim`` cut first.

    Such an output states a coordinate with no step as that selection left
    it stated, unless a chunk along ``dim``, which reads its labels, followed.
    So do windows of a coordinate riding ``dim``; those of ``dim`` itself end
    on labels, and hold what they keep of its runs.
    """
    dims = catalog.backend.coord_dims_map()

    def plans(resolver):
        return getattr(resolver, "plan_entries", dict)()

    def cut(plan, inner=True):
        # a plan over windows plans over their members, which state themselves
        if plan.dim == dim and (
            plan.mode == "chunk" or (inner and plan.mode == "select")
        ):
            return False
        names = {x for coords, _, _ in plan.parent_residuals for x in coords}
        if plan.mode == "select" and not inner:
            on = plan.member_rows.get(f"_{plan.dim}_dims", pd.Series(dtype=object))
            if plan.dim != dim and any(dim in x.split(",") for x in on.dropna()):
                return True
            names.discard(dim)
        if any(dim in dims.get(x, x).split(",") for x in names):
            return True
        parent = plan.loader
        alone = isinstance(parent, PlanResolver)
        return any(map(cut, [parent] if alone else plans(parent).values()))

    found = [x for x, y in plans(catalog.resolver).items() if cut(y, inner=False)]
    if not found:
        return set()
    rows = catalog.to_df()
    planned = rows["source_path"].astype(str).str.startswith(tuple(found))
    return set(rows.loc[planned, "_patch_row"])


def collapse_working_df(catalog: PatchCatalog) -> pd.DataFrame | None:
    """
    Return the re-planning frame for a derived catalog, or None.

    Re-planning the *same* dimension collapses: it plans over the
    current view's *members* — the trimmed source rows — restricted to
    outputs the view still presents, with the view's value residuals
    applied to the envelopes. (Planning a different dimension must keep
    the assembled boundaries, so its caller plans over the output rows
    instead and never collapses.)

    A *lossy* plan is the exception and never collapses. Collapsing is
    sound because the members of a chunk or a subdivision together cover
    their sources, so a re-plan which merges them back is entitled to
    load a source whole. A plan which drops samples — channel selection
    keeping some channels of a patch and not others — breaks exactly
    that, and collapsing it would quietly load back what it removed. A
    plan which *adds* samples, by filling a bridged hole, breaks it the
    same way and is the second exception.
    """
    resolver = catalog.resolver
    if not isinstance(resolver, PlanResolver) or resolver.lossy:
        return None
    # A fill plan is the same exception from the other side: its outputs
    # hold samples no member has, so a re-plan over the members would
    # quietly drop the ones it added.
    if resolver.merge_kwargs.get("fill_value") is not None:
        return None
    # Members state nothing of which samples labels leave them.
    if any(samples or relative for _, samples, relative in catalog.residuals) or (
        label_names(catalog.residuals)
    ):
        return None
    dim, members = resolver.dim, resolver.member_rows
    # Members with no step were joined where they overlapped, which their
    # trims no longer do, and the index can't see where a selection cuts them.
    if (step := members.get(f"{dim}_step")) is not None and step.isna().any():
        cut = any(dim in coords for coords, _, _ in catalog.residuals)
        # a concatenation trims none, and its seams show only in its members
        if resolver.mode != "concat" or cut or cut_before_plans(catalog, dim):
            return None
    # A selection on a coordinate riding the dimension, in any member,
    # trims the dimension as each output loads, which its members'
    # envelopes do not follow.
    riders = {x for coords, _, _ in catalog.residuals for x in coords} - {dim}
    riding = ((dict.fromkeys(riders), False, False),)
    if dim in _trimmed_dims(riding, catalog.backend.coord_dims_map(), members):
        return None
    if catalog.is_view:
        present = {
            int(_row_source_patch_key(row))
            for row in catalog.to_df().to_dict("records")
        }
        members = members[members["output_id"].isin(present)]
    # the outputs left may be of one kind, which a plan of several holds
    # as objects
    members = _own_dtypes(members, resolver.dim)
    # `_modified` carries: it says the member is a *trim* of its source
    # rather than the whole of it, which is exactly what the re-plan needs
    # to know. Dropping it left `_build_members` to assume no source was
    # modified, so a member which was a slice of a file came back marked
    # "load whole" and the loader read all of it.
    # the re-plan builds new member rows from these, so what the index
    # measured of each source has to travel with them
    members = resolver.source_stats_of(members)
    # each member stands in for the output holding it, so its index row is
    # that output's patch in this catalog, which carries the member's runs
    ids = catalog.backend.patch_ids_by_key()
    index_ids = [ids.get(str(int(x))) for x in members["output_id"]]
    working = members.assign(_index_row=pd.array(index_ids, dtype="Int64"))
    working = working.drop(columns=["output_id"])
    working = patch_local_adjusted_envelopes(
        working, catalog.residuals, drop_empty=True
    )
    return working.reset_index(drop=True)

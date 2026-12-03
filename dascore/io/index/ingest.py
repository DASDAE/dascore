"""
Convert patch summaries into normalized index records.

This module is backend-independent: it turns `PatchSummary` objects into
plain records (dicts/dataclasses) using only the four primitive storage
types. Coordinate envelopes are stored in each coordinate's ORIGINAL
units beside the original unit string — never converted — so the index
shows what the patch shows and a bare numeric query means native units.
Unit-bearing attr values are still normalized to pint base SI (one
canonical unit per attr column); unit-bearing queries convert themselves
per stored coordinate unit at query time.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import warnings
from collections.abc import Hashable
from dataclasses import dataclass, field, fields, replace
from functools import lru_cache
from typing import SupportsInt, TypedDict, TypeVar, cast

import numpy as np
import pandas as pd

from dascore.config import get_config
from dascore.constants import MERGE_EXEMPT_ATTRS
from dascore.core.attrs import PatchAttrs
from dascore.core.source import _offsets_text
from dascore.core.summary import PatchSummary, normalize_source_patch_key
from dascore.exceptions import InvalidInventoryError
from dascore.io.index.schema import (
    KINDS,
    RESERVED_ATTR_COLUMNS,
    CoordDefRow,
    CoordRunRow,
    PatchCoordRow,
    PatchRow,
    SourceRow,
)
from dascore.units import get_quantity, get_quantity_str
from dascore.utils.attrs import _is_missing
from dascore.utils.gaps import RunRecord
from dascore.utils.misc import validate_acquisition_key
from dascore.utils.paths import parse_hive_path_attrs
from dascore.utils.pd import iter_rows
from dascore.utils.time import to_datetime64, to_int, to_timedelta64

_SANITIZE_RE = re.compile(r"[^a-z0-9_]+")

# Provenance, dims, and coords are not scalar index columns.
# Index origin_id for patch lookup without loading data, and data_id for
# provenance queries. Exclude both from merge conflicts (see _SOURCE_COLUMNS).
_SKIPPED_ATTRS = frozenset({*MERGE_EXEMPT_ATTRS, "dims", "coords"})


@dataclass(frozen=True)
class TypedValue:
    """A value with its index kind and (canonical) units."""

    kind: str
    value: float | int | str | bool
    units: str | None = None

    def __post_init__(self):
        assert self.kind in KINDS


class _CommonCoordFields(TypedDict):
    """The CoordRecord fields every value kind carries."""

    coord_name: str
    dtype: str
    coord_dims: str
    length: int | None
    units: str | None
    data_id: str | None
    direction: int | None


class _ExactFields(TypedDict):
    """The CoordRecord fields describing a range's grid (ty needs the shape)."""

    is_exact: bool
    step_numerator: int | None
    step_denominator: int | None
    origin_offset: int | None
    grid_origin: float | None
    grid_step: float | None
    grid_count: int | None
    grid_first: int | None
    grid_stride: int | None


def stored_runs(records, kind: str, absolute: bool = True) -> tuple[tuple, ...]:
    """
    The coord_runs columns of run records, past the id and run number.

    Times are stored as nanoseconds and numbers as floats, as a
    definition's envelope is; `index_runs` reads them back.
    """
    out = []
    for record in records or ():
        step = None if pd.isnull(record.step) else record.step
        if kind == "time":
            convert = to_datetime64 if absolute else to_timedelta64
            ends = (None, None, None, _to_ns(convert(record.min)))
            ends += (_to_ns(convert(record.max)),)
            ends += (None if step is None else _to_ns(to_timedelta64(step)),)
        else:
            ends = (float(record.min), float(record.max))
            ends += (None if step is None else float(step), None, None, None)
        out.append((int(record.count), *ends, record.direction))
    return tuple(out)


def index_runs(rows, kind: str, absolute: bool = True) -> tuple[RunRecord, ...]:
    """
    The run records stored coord_runs columns hold, as `stored_runs` wrote them.

    Times come back as nanosecond datetimes (timedeltas when relative) and
    numbers as floats, so a run read from an index compares as one built
    from the coordinate does.
    """
    out = []
    for count, *ends, way in rows:
        if kind == "time":
            ns = ends[3:]
            stamp = "M8[ns]" if absolute else "m8[ns]"
            low, high = (np.asarray(int(x)).astype(stamp)[()] for x in ns[:2])
            step = _null_or(ns[2], lambda x: np.timedelta64(int(x), "ns"))
        else:
            low, high = float(ends[0]), float(ends[1])
            step = _null_or(ends[2], float)
        out.append(RunRecord(int(count), low, high, step, _null_or(way, int)))
    return tuple(out)


def _null_or(value, convert):
    """None for a missing cell, else the value converted."""
    return None if value is None or pd.isnull(value) else convert(value)


@dataclass(frozen=True)
class CoordRecord:
    """One patch-coord entry (typed columns split by kind)."""

    coord_name: str
    value_kind: str
    dtype: str
    coord_dims: str
    length: int | None
    units: str | None
    is_exact: bool = False
    min_float: float | None = None
    max_float: float | None = None
    step_float: float | None = None
    min_int: int | None = None
    max_int: int | None = None
    step_int: int | None = None
    min_str: str | None = None
    max_str: str | None = None
    is_relative: bool | None = None
    step_numerator: int | None = None
    step_denominator: int | None = None
    origin_offset: int | None = None
    grid_origin: float | None = None
    grid_step: float | None = None
    grid_count: int | None = None
    grid_first: int | None = None
    grid_stride: int | None = None
    run_count: int | None = None
    direction: int | None = None
    data_id: str | None = None
    # the coord_runs rows of the definition, past its id and run number
    runs: tuple[tuple, ...] = ()

    @property
    def def_key(self) -> str:
        """
        Deduplication key for the coord definition.

        The coordinate's data_id when available ("fp:" prefix; exact
        value identity, which counts the unit spelling the patch wrote,
        as the stored envelopes do), otherwise a hash of the stored
        summary fields ("sum:" prefix; lossless for the index but too
        weak for value-identity claims). Name and dims are patch-level
        and excluded.
        """
        if self.data_id:
            return f"fp:{self.data_id}"
        fields = tuple(getattr(self, f) for f in (*_COORD_DEF_FIELDS, "runs"))
        digest = hashlib.sha256(repr(fields).encode()).hexdigest()[:32]
        return f"sum:{digest}"


@dataclass(frozen=True)
class PatchRecord:
    """One patch: structural fields, typed attrs, coord rows."""

    source_patch_key: str
    dims: str
    dtype: str
    data_size: int | None
    time_min: int | None
    time_max: int | None
    time_step: int | None
    distance_min: float | None
    distance_max: float | None
    distance_step: float | None
    attrs: dict[str, TypedValue] = field(default_factory=dict)
    coords: tuple[CoordRecord, ...] = ()
    # whether ``attrs`` holds every attr the patch defines
    attrs_complete: bool = True
    attr_dtypes: str | None = None
    attr_defaults: str | None = None
    data_offsets: str | None = None
    data_chunk_rows: int | None = None


@dataclass(frozen=True)
class SourceRecord:
    """One source (scan unit) and the patches it emitted."""

    source_path: str
    source_format: str
    format_version: str
    base_uri: str | None = None
    mtime_ns: int | None = None
    size_bytes: int | None = None
    path_attrs: dict[str, str] | None = None
    patches: tuple[PatchRecord, ...] = ()


def sanitize_attr_name(name: str) -> str:
    """Return a lowercase [a-z0-9_] identifier for an attr name."""
    out = _SANITIZE_RE.sub("_", name.lower()).strip("_")
    if not out or out[0].isdigit():
        out = f"a_{out}"
    return out


def attr_column_name(name: str, kind: str) -> str:
    """Return the attrs-table column for an attr name and kind."""
    return f"{sanitize_attr_name(name)}__{kind}"


def _base_unit_info(value) -> tuple[float, str]:
    """Return an attr quantity's base-unit magnitude and unit string.

    Attrs only: coordinate envelopes store original units untouched.
    """
    quant = get_quantity(value)
    assert quant is not None  # unit-bearing values only
    quant = quant.to_base_units()
    return float(quant.magnitude), str(quant.units)


def _to_ns(value) -> int:
    """
    Return a time or duration as a plain int of nanoseconds.

    `to_int` hands back a numpy scalar. Records hold plain python
    scalars, and CoordRecord.def_key hashes their reprs, so a numpy
    scalar here would give a coord one summary key on a fresh scan and
    another when the same coord is read back out of an index.
    """
    # numpy scalars directly; to_int would route them through arrays
    if isinstance(value, np.datetime64):
        return int(to_datetime64(value).view(np.int64))
    if isinstance(value, np.timedelta64):
        return int(to_timedelta64(value).view(np.int64))
    return int(to_int(value))


def typed_value(value) -> TypedValue | None:
    """
    Classify a python/numpy scalar into a TypedValue, or None to skip.

    Unit-bearing quantities are converted to base SI units; the canonical
    unit string is recorded so queries can convert consistently.
    """
    if type(value) is str:  # the common attr, decided without the checks below
        return TypedValue("str", value) if value else None
    if _is_missing(value):
        return None
    # containers/arrays are complex attrs: never indexable scalars (and
    # they must not reach the datetime fallback, which accepts arrays).
    if isinstance(value, np.ndarray | list | tuple | set | frozenset | dict | bytes):
        return None
    # bool must precede int (bool is a subclass of int).
    if isinstance(value, bool | np.bool_):
        return TypedValue("bool", bool(value))
    if isinstance(value, np.datetime64):
        return TypedValue("time", _to_ns(value))
    if isinstance(value, np.timedelta64):
        return TypedValue("dur", _to_ns(value))
    # pint scalar quantity or unit.
    if hasattr(value, "units"):
        magnitude = getattr(value, "magnitude", 1)
        if isinstance(magnitude, np.ndarray):
            return None  # array quantities are not scalar attrs
        magnitude, base = _base_unit_info(value)
        return TypedValue("num", magnitude, units=base)
    if isinstance(value, int | np.integer | float | np.floating):
        return TypedValue("num", float(value))
    if isinstance(value, str):
        return TypedValue("str", value)
    # datetime/timedelta and anything datetime-like numpy missed.
    try:
        return TypedValue("time", _to_ns(to_datetime64(value)))
    except Exception:
        pass
    return None  # complex attrs (sequences, dicts, ...) are skipped


@lru_cache(maxsize=4096)
def _attr_name_status(name: str) -> str:
    """
    Classify an attr name for indexing: "ok", "skip", or "reserved".

    Structural/underscore names skip silently; names that sanitize to a
    structural storage/contract column are reserved (callers warn).
    Coordinate-envelope-shaped names (e.g. "channel_step") are ordinary
    attrs; a genuine collision with a coord envelope column is handled
    (warn, coord wins) when the flat view is built.
    """
    if name in _SKIPPED_ATTRS or name.startswith("_"):
        return "skip"
    if sanitize_attr_name(name) in RESERVED_ATTR_COLUMNS:
        return "reserved"
    return "ok"


def _extract_attrs(
    summary: PatchSummary,
) -> tuple[dict[str, TypedValue], bool, str | None, str | None]:
    """
    Get indexable typed attrs from a patch summary.

    Also says whether they are all of them: an attr the index cannot hold
    (a value no kind covers, a name a structural column owns) stays on
    the patch, and a row missing one cannot stand in for the patch. A
    vendor model's declared defaults are kept as JSON, if JSON restates them.
    """
    raw = summary.attrs.model_dump()
    out = {}
    fields = type(summary.attrs).model_fields
    defaults = {
        name: fields[name].get_default(call_default_factory=True)
        for name in fields.keys() - PatchAttrs.model_fields.keys()
    }
    # Rows rebuild base PatchAttrs, so a vendor model's declared defaults
    # ride in the row to fill what the row or a merge leaves out.
    complete = all(map(_json_exact, defaults.values()))
    dtypes = {}
    for name, value in raw.items():
        status = _attr_name_status(name)
        if status == "reserved":
            msg = (
                f"Skipping reserved attr name {name!r}; it collides with a "
                "structural index column. The attr stays on the patch but "
                "is not queryable through the spool."
            )
            warnings.warn(msg, UserWarning, stacklevel=2)
            complete = False
        if status != "ok":
            if name not in PatchAttrs.model_fields and not name.startswith("_"):
                complete = False
            continue
        # An empty identity means no recorded operations, not a missing field.
        typed = TypedValue("str", value) if name == "data_id" else typed_value(value)
        if typed is not None:
            out[name] = typed
            if typed.units is not None:
                # The index stores a magnitude, not the original quantity.
                complete = False
            elif typed.kind == "num" and isinstance(value, int | float | np.number):
                dtype = np.asarray(value).dtype
                dtypes[name] = dtype.str
                if (dtype.kind in "iu" and int(typed.value) != int(value)) or (
                    dtype.kind == "f" and typed.value != value
                ):
                    complete = False  # SQL's float lost precision.
        elif name in defaults:
            # The stored default stands in only for the value it equals.
            default = defaults[name]
            complete = complete and type(value) is type(default) and value == default
        elif name not in PatchAttrs.model_fields or not _is_missing(value):
            # Only declared defaults can be recovered from an omitted value.
            # An empty extra attribute still has a name and a representation.
            complete = False
    return (
        out,
        complete,
        json.dumps(dtypes) if dtypes else None,
        json.dumps(defaults, sort_keys=True) if defaults and complete else None,
    )


def _json_exact(value) -> bool:
    """True when JSON hands back the same value of the same type."""
    if type(value) is float:
        return math.isfinite(value)
    return value is None or type(value) in (str, bool, int)


# What a directory name may never claim to be. A path says where data is
# kept, which is how renaming a directory corrects metadata; it does not
# get to say which data it is, or a directory called `origin_id=x` would
# rewrite the identity of everything under it.
_UNCLAIMABLE_BY_PATH = frozenset({"origin_id", "data_id"})


def hive_path_attrs(rel_posix: str, warn: bool = True) -> dict[str, str]:
    """
    Return the indexable hive-style path attrs for a stored relative path.

    Applies the same name rules as file attrs: structural/underscore
    names are dropped silently, reserved column collisions warn and drop.
    A name only the data itself may state is dropped with a warning too.
    """
    out = {}
    for name, value in parse_hive_path_attrs(rel_posix).items():
        if name in _UNCLAIMABLE_BY_PATH:
            if warn:
                msg = (
                    f"Ignoring hive-style path key {name!r} in {rel_posix!r}; "
                    "a path says where data is kept, not which data it is."
                )
                warnings.warn(msg, UserWarning, stacklevel=2)
            continue
        status = _attr_name_status(name)
        if status == "reserved" and warn:
            msg = (
                f"Skipping hive-style path key {name!r} in {rel_posix!r}; "
                "it collides with a structural index column."
            )
            warnings.warn(msg, UserWarning, stacklevel=2)
        if status != "ok":
            continue
        if name == "acquisition_key":
            # The patch validates this on the way in, so a path which
            # cannot produce a legal id would index and then fail at every
            # load; refuse it here, where the fix is to rename a directory.
            try:
                validate_acquisition_key(value)
            except InvalidInventoryError as error:
                if warn:
                    msg = (
                        f"Skipping hive-style path key {name!r} in "
                        f"{rel_posix!r}: {error}"
                    )
                    warnings.warn(msg, UserWarning, stacklevel=2)
                continue
        out[name] = value
    return out


def _states_something_else(existing: TypedValue, path_value: str) -> bool:
    """
    Return True when a path segment changes what an attr says.

    The comparison is on meaning rather than spelling: a directory named
    `gauge_length=10` over a file stating `10.0` restates it, and warning
    there would send someone looking for a disagreement the layout does
    not contain. A path value which cannot be read as the stored kind at
    all does change what the attr says, whatever it then says.
    """
    if existing.kind == "num":
        try:
            return float(path_value) != float(existing.value)
        except ValueError:
            return True
    if existing.kind == "bool":
        return path_value.strip().lower() != str(existing.value).lower()
    if existing.kind in {"time", "dur"}:
        # Stored as integer nanoseconds, which a path segment never spells
        # that way; read the segment as an instant before comparing.
        convert = to_datetime64 if existing.kind == "time" else to_timedelta64
        try:
            stated = typed_value(convert(path_value))
        except (ValueError, TypeError):
            return True
        return stated is None or stated.value != existing.value
    return str(existing.value) != path_value


def hive_typed_attrs(path_attrs: dict[str, str]) -> dict[str, TypedValue]:
    """Wrap hive path attrs as string TypedValues (no type inference)."""
    return {name: TypedValue("str", value) for name, value in path_attrs.items()}


def dump_path_attrs(path_attrs: dict[str, str] | None) -> str | None:
    """Serialize a path-attrs dict for the sources table (None when empty)."""
    return json.dumps(path_attrs, sort_keys=True) if path_attrs else None


def coord_dtype_is_stateable(dtype: str | np.dtype | None) -> bool:
    """Whether a coord of this dtype has an envelope the index can state.

    A coordinate whose dtype no value kind covers (a boolean, say) is
    still recorded by name -- a reader rebuilding a patch has to know the
    patch holds it -- but nothing about its values is, so no query
    predicate can be built against it either.
    """
    if not dtype:
        return False
    dtype = np.dtype(dtype)
    return dtype.kind in "mM" or np.issubdtype(dtype, np.number) or dtype.kind in "USO"


def _coord_record(name: str, summary) -> CoordRecord | None:
    """Convert one CoordSummary into a CoordRecord."""
    data_id = getattr(summary, "data_id", None)
    if data_id is None and getattr(summary, "is_range_like", False):
        # A range summary contains its complete representation, so recover the
        # same exact identity a loaded CoordRange would have produced.
        data_id = summary.to_coord().data_id
    # Stringify the pint Quantity once (a Quantity-keyed cache is unsafe —
    # 1 m == 100 cm with equal hashes but different strings). This is the
    # ORIGINAL unit, cleanly spelled: get_quantity_str drops the "1 " a
    # magnitude-one Quantity would print while a scaled unit keeps its
    # factor, so the string still means exactly what the patch stated.
    units_str = get_quantity_str(summary.units) if summary.units is not None else None
    common = _CommonCoordFields(
        coord_name=name,
        dtype=summary.dtype,
        coord_dims=",".join(summary.dims),
        length=summary.len,
        units=units_str,
        data_id=data_id,
        direction=getattr(summary, "direction", None),
    )
    dtype = np.dtype(summary.dtype) if summary.dtype else None
    if dtype is None:
        return None  # nothing to record: not even a dtype was stated
    # A range's row rebuilds every value, and its grid comes along so a
    # fractional step rebuilds the same labels the file holds.
    exact = _ExactFields(
        is_exact=getattr(summary, "is_range_like", False),
        step_numerator=getattr(summary, "step_numerator", None),
        step_denominator=getattr(summary, "step_denominator", None),
        origin_offset=getattr(summary, "origin_offset", None),
        grid_origin=getattr(summary, "grid_origin", None),
        grid_step=getattr(summary, "grid_step", None),
        grid_count=getattr(summary, "grid_count", None),
        grid_first=getattr(summary, "grid_first", None),
        grid_stride=getattr(summary, "grid_stride", None),
    )
    run_count = getattr(summary, "run_count", None)
    runs = _indexed_runs(summary)
    if dtype.kind in "mM":  # datetime64 ("M") / timedelta64 ("m")
        is_datetime = dtype.kind == "M"
        convert = to_datetime64 if is_datetime else to_timedelta64
        step = summary.step
        return CoordRecord(
            value_kind="time",
            is_relative=not is_datetime,
            min_int=_to_ns(convert(summary.min)),
            max_int=_to_ns(convert(summary.max)),
            step_int=None if pd.isnull(step) else _to_ns(to_timedelta64(step)),
            runs=stored_runs(runs, "time", is_datetime),
            **exact,
            run_count=run_count,
            **common,
        )
    if np.issubdtype(dtype, np.number):
        # Envelopes are stored in the coordinate's ORIGINAL units, never
        # converted, beside the original unit string — what the patch
        # shows is what the index shows, and a bare query means these
        # native magnitudes. Only unit-bearing *queries* convert (per
        # stored unit, in the query layer).
        step = summary.step
        return CoordRecord(
            value_kind="num",
            min_float=float(summary.min),
            max_float=float(summary.max),
            step_float=None if pd.isnull(step) else float(step),
            runs=stored_runs(runs, "num"),
            **exact,
            run_count=run_count,
            **common,
        )
    if dtype.kind in "USO":
        return CoordRecord(
            value_kind="str",
            min_str=str(summary.min),
            max_str=str(summary.max),
            **common,
        )
    # A kind with no envelope representation (a boolean coordinate, say)
    # is still recorded by name: the catalog states that the patch holds
    # it, which is what a reader rebuilding the patch from the index
    # must know, even though nothing about its values can be stated.
    return CoordRecord(value_kind="num", **common)


def _envelope(coords: tuple[CoordRecord, ...], name: str, kind: str):
    """Pull the (min, max, step) envelope for one coord if present."""
    for rec in coords:
        if rec.coord_name != name or rec.value_kind != kind:
            continue
        # the step of a range only, as the patch rows cache it
        if kind == "time" and not rec.is_relative:
            return rec.min_int, rec.max_int, rec.step_int if rec.is_exact else None
        if kind == "num":
            return (
                rec.min_float,
                rec.max_float,
                rec.step_float if rec.is_exact else None,
            )
    return None, None, None


def patch_record(summary: PatchSummary) -> PatchRecord:
    """Convert one PatchSummary into a PatchRecord."""
    coords = []
    for name, csum in summary.coords.items():
        if (rec := _coord_record(name, csum)) is not None:
            coords.append(rec)
    coords = tuple(coords)
    time_min, time_max, time_step = _envelope(coords, "time", "time")
    dist_min, dist_max, dist_step = _envelope(coords, "distance", "num")
    attrs, attrs_complete, attr_dtypes, attr_defaults = _extract_attrs(summary)
    return PatchRecord(
        source_patch_key=normalize_source_patch_key(summary.source_patch_key),
        dims=",".join(summary.dims),
        dtype=str(summary.dtype or ""),
        # A dimensionless, typed summary describes one scalar sample. A
        # missing shape on a dimensional or untyped summary remains unspecified.
        data_size=(
            math.prod(summary.shape)
            if summary.shape or (not summary.dims and summary.dtype)
            else None
        ),
        time_min=time_min,
        time_max=time_max,
        time_step=time_step,
        distance_min=dist_min,
        distance_max=dist_max,
        distance_step=dist_step,
        attrs=attrs,
        coords=coords,
        attrs_complete=attrs_complete,
        attr_dtypes=attr_dtypes,
        attr_defaults=attr_defaults,
        data_offsets=_offsets_text(summary.data_offsets) or None,
        data_chunk_rows=summary.data_chunk_rows or None,
    )


def _indexed_runs(summary):
    """
    The runs a summary states, if no more than the index stores now.

    A summary may be cached from under another `max_index_runs`, so the
    cap is applied where the runs are stored.
    """
    runs = getattr(summary, "runs", None)
    return runs if runs and len(runs) <= get_config().max_index_runs else None


def _warn_unstored_runs(path: str, summary: PatchSummary) -> None:
    """Say which coordinates of a source are stored without their runs."""
    for name, coord in summary.coords.items():
        count = getattr(coord, "run_count", None) or 0
        if count < 2 or _indexed_runs(coord) is not None:
            continue
        msg = (
            f"{path}: coordinate {name!r} holds {count} runs, more than "
            f"dascore.config.max_index_runs ({get_config().max_index_runs}). "
            "The index stores its envelope, so reports and plans read the "
            "coordinate from the file each time they need its runs. Raise "
            "max_index_runs (dc.set_config) or split the file at its holes "
            "(Patch.split_gaps) to index every run."
        )
        warnings.warn(msg, UserWarning, stacklevel=3)


def summaries_to_records(
    summaries: list[PatchSummary],
    base_uri: str | None = None,
    relative_to: str | None = None,
    mtimes_ns: dict[str, int] | None = None,
    sizes_bytes: dict[str, int] | None = None,
) -> list[SourceRecord]:
    """
    Group patch summaries by source and convert to SourceRecords.

    Parameters
    ----------
    summaries
        Patch summaries, e.g. from `dc.scan`.
    base_uri
        Optional common root persisted with each source (remote spools);
        source paths are stored relative to it.
    relative_to
        Optional local spool root: source paths are stored relative to it
        but the root itself is *not* persisted (local directory spools
        resolve against their current root, per the design doc).
    mtimes_ns, sizes_bytes
        Optional maps of source_path -> stat values. A source with no
        value recorded is one nothing can be promised about, so a merge
        reading its windows from the index refuses to.
    """
    # Group by the original (OS-native) source path so the mtimes_ns /
    # sizes_bytes maps, which the caller keys by that same path, still
    # resolve. Index paths themselves are stored as POSIX so comparison
    # and deletion are separator-agnostic across platforms.
    by_source: dict[str, list[PatchSummary]] = {}
    for summary in summaries:
        by_source.setdefault(str(summary.source_path), []).append(summary)
    root = base_uri or relative_to
    root_posix = str(root).replace(os.sep, "/") if root else None
    root_prefix = root_posix.rstrip("/") if root_posix else None
    out = []
    # Names a directory renamed out from under the file which states them,
    # with one path each: the layout is the correction mechanism, so this
    # is legal, but a whole archive silently disagreeing with its own
    # headers is worth hearing about once. Only sources being scanned are
    # compared -- a detected move rewrites the stored attrs without
    # reopening the file, so what the file itself says is not on hand.
    overridden: dict[str, str] = {}
    for path, group in by_source.items():
        first = group[0]
        patches = []
        for num, summary in enumerate(group):
            _warn_unstored_runs(path, summary)
            record = patch_record(summary)
            key = record.source_patch_key
            if len(group) == 1 and key and not key.startswith("/"):
                # The source's only patch needs no key to be read back. An
                # HDF5 dataset path is kept: a lazy read opens it directly
                # rather than scanning the file again to find it.
                record = replace(record, source_patch_key="")
            elif not key and len(group) > 1:
                # positional identity within the source, per design doc
                record = replace(record, source_patch_key=str(num))
            patches.append(record)
        posix_path = path.replace(os.sep, "/")
        store_path = posix_path
        path_attrs = None
        if root_prefix is not None and (
            posix_path == root_prefix or posix_path.startswith(f"{root_prefix}/")
        ):
            # "." (not "") marks a source that IS the root (directory units)
            store_path = posix_path[len(root_prefix) :].lstrip("/") or "."
            # Hive-style key=value directory segments become string attrs
            # that override same-named file attrs (renaming a directory is
            # the user's way of correcting metadata). The source's own
            # name never contributes; see parse_hive_path_attrs.
            path_attrs = hive_path_attrs(store_path) or None
            if path_attrs:
                typed = hive_typed_attrs(path_attrs)
                for patch in patches:
                    for name in typed.keys() & patch.attrs.keys():
                        if _states_something_else(patch.attrs[name], path_attrs[name]):
                            overridden.setdefault(name, store_path)
                patches = [replace(p, attrs={**p.attrs, **typed}) for p in patches]
        out.append(
            SourceRecord(
                source_path=store_path,
                base_uri=base_uri,
                source_format=first.source_format,
                format_version=first.source_version,
                mtime_ns=(mtimes_ns or {}).get(path),
                size_bytes=(sizes_bytes or {}).get(path),
                path_attrs=path_attrs,
                patches=tuple(patches),
            )
        )
    if overridden:
        shown = ", ".join(f"{k!r} (e.g. {v!r})" for k, v in sorted(overridden.items()))
        msg = (
            f"Hive-style path segments override attrs the files themselves "
            f"state: {shown}. The path wins, which is how a directory rename "
            "corrects metadata; check the layout if that was not intended."
        )
        warnings.warn(msg, UserWarning, stacklevel=2)
    return out


# Record fields read straight off an index row of the same name. The
# remaining fields need per-field handling: a coord's name/dims are
# patch-level (they come from the link row, not the shared definition),
# its hash is stored as "data_id", and a patch's id/dims get
# normalized below.
_COORD_DEF_FIELDS = tuple(
    f.name
    for f in fields(CoordRecord)
    if f.name not in ("coord_name", "coord_dims", "data_id", "runs")
)
_PATCH_ROW_FIELDS = tuple(
    f.name
    for f in fields(PatchRecord)
    if f.name not in ("source_patch_key", "dims", "dtype", "attrs", "coords")
)
# Backends with no boolean type hand these columns back as 0/1, which
# def_key would hash differently than the bool a scan produced.
_COORD_DEF_BOOLS = frozenset(
    f.name for f in fields(CoordRecord) if str(f.type).startswith("bool")
)


_Row = TypeVar("_Row")


def _rows_by(frame: pd.DataFrame, row_type: type[_Row], column: str) -> dict:
    """
    A frame's rows grouped by an integral column, as `groupby` groups them.

    One pass over the whole frame: iterating each group's own frame costs
    a namedtuple class and a column lookup per group.
    """
    out: dict[int, list[_Row]] = {}
    for row in iter_rows(frame, row_type):
        out.setdefault(_int_key(getattr(row, column)), []).append(row)
    return out


def _int_key(key: Hashable) -> int:
    """Return a groupby key as an int; the row columns grouped on are integral."""
    return int(cast("SupportsInt", key))


def _py_scalar(value, as_bool: bool = False):
    """Convert a fetched cell to the plain python scalar records use."""
    if value is None or pd.isnull(value):
        return None
    if as_bool or isinstance(value, np.bool_ | bool):
        return bool(value)
    if isinstance(value, np.integer | int):
        return int(value)
    if isinstance(value, np.floating | float):
        return float(value)
    return value


def def_key_data_id(key) -> str | None:
    """
    Recover the coordinate's data_id from a stored def key.

    Value-identity keys are ``fp:{data_id}`` (see CoordRecord.def_key);
    any other prefix names a summary, not the values.
    """
    if not (isinstance(key, str) and key.startswith("fp:")):
        return None
    return key[3:]


def coord_record(link, cdef, runs: tuple[tuple, ...] = ()) -> CoordRecord:
    """
    The coordinate record a stored link, its definition and its runs describe.

    The link's dtype wins over the definition's: definitions are shared
    by value, and a link keeps the dtype its patch stated.
    """
    return CoordRecord(
        coord_name=link.coord_name,
        coord_dims=link.coord_dims,
        data_id=def_key_data_id(cdef.def_key),
        dtype=link.dtype,
        runs=runs,
        **{
            f: _py_scalar(getattr(cdef, f), f in _COORD_DEF_BOOLS)
            for f in _COORD_DEF_FIELDS
            if f != "dtype"
        },
    )


def _runs_by_def(runs: pd.DataFrame) -> dict[int, tuple[tuple, ...]]:
    """Each definition's stored run columns, in run order, by coord row."""
    if runs.empty:
        return {}
    runs = runs.sort_values(["coord_row", "run"])
    columns = list(CoordRunRow._fields[2:])
    return {
        _int_key(key): tuple(
            tuple(_py_scalar(x) for x in row)
            for row in group[columns].itertuples(index=False)
        )
        for key, group in runs.groupby("coord_row")
    }


def assemble_source_records(
    sources: pd.DataFrame,
    patches: pd.DataFrame,
    attrs: pd.DataFrame,
    links: pd.DataFrame,
    defs: pd.DataFrame,
    meta: pd.DataFrame,
    runs: pd.DataFrame | None = None,
) -> list[SourceRecord]:
    """
    Assemble source records from already-fetched index frames.

    This is the transfer format for merging catalogs: feeding the result
    to another backend's `write_sources` re-ingests the metadata with
    fresh ids, coord-def deduplication (def keys are preserved), and
    replace-semantics on (base_uri, source_path) identity. The caller
    (an index backend's export_records) is responsible for narrowing the
    frames — filtering by patch id belongs in SQL, not here.
    """
    if sources.empty:
        return []
    # Records transfer in catalog order: re-ingesting assigns fresh
    # sequential ordinals, so record order IS the ordering contract.
    if "ordinal" in sources.columns:
        sources = sources.sort_values(["ordinal", "source_row"])
    if "patch_row" in patches.columns:
        patches = patches.sort_values("patch_row")
    col_info = {
        column: (name, kind, _py_scalar(units))
        for column, name, kind, units in zip(
            meta["column_name"],
            meta["attr_name"],
            meta["value_kind"],
            meta["units"],
            strict=True,
        )
    }
    def_map = {int(row.coord_row): row for row in iter_rows(defs, CoordDefRow)}
    def_runs = _runs_by_def(pd.DataFrame() if runs is None else runs)
    attr_rows = (
        {int(k): v for k, v in attrs.set_index("patch_row").to_dict("index").items()}
        if not attrs.empty
        else {}
    )
    link_groups = _rows_by(links, PatchCoordRow, "patch_row")
    patches_by_source = _rows_by(patches, PatchRow, "source_row")
    out = []
    for src in iter_rows(sources, SourceRow):
        sub = patches_by_source.get(int(src.source_row))
        if sub is None:
            continue
        patch_records = []
        for patch in sub:
            pid = int(patch.patch_row)
            typed = {}
            for col, value in attr_rows.get(pid, {}).items():
                if col in col_info and not pd.isnull(value):
                    name, kind, units = col_info[col]
                    typed[name] = TypedValue(
                        kind=kind, value=_py_scalar(value), units=units
                    )
            coords = []
            for link in link_groups.get(pid, ()):
                row = int(link.coord_row)
                coords.append(coord_record(link, def_map[row], def_runs.get(row, ())))
            patch_records.append(
                PatchRecord(
                    source_patch_key=normalize_source_patch_key(patch.source_patch_key),
                    dims=_py_scalar(patch.dims) or "",
                    dtype=_py_scalar(patch.dtype) or "",
                    attrs=typed,
                    coords=tuple(coords),
                    **{f: _py_scalar(getattr(patch, f)) for f in _PATCH_ROW_FIELDS},
                )
            )
        raw_path_attrs = _py_scalar(getattr(src, "path_attrs", None))
        out.append(
            SourceRecord(
                source_path=_py_scalar(src.source_path) or "",
                base_uri=_py_scalar(src.base_uri) or None,
                source_format=_py_scalar(src.source_format) or "",
                format_version=_py_scalar(src.format_version) or "",
                mtime_ns=_py_scalar(src.mtime_ns),
                size_bytes=_py_scalar(src.size_bytes),
                path_attrs=json.loads(raw_path_attrs) if raw_path_attrs else None,
                patches=tuple(patch_records),
            )
        )
    return out

"""Module for spools, containers of patches."""

from __future__ import annotations

import numbers
import os
import warnings
from collections.abc import (
    Callable,
    Container,
    Generator,
    Iterator,
    Mapping,
    Sequence,
)
from contextlib import suppress
from dataclasses import replace
from datetime import timedelta
from functools import partial, singledispatch
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Literal,
    NamedTuple,
    Self,
    TypeVar,
    overload,
)

import numpy as np
import pandas as pd
from pandas.errors import (
    PerformanceWarning,
)
from rich.filesize import decimal as format_bytes
from rich.text import Text

import dascore as dc
from dascore.backends import ArrayBackend, LazyBackend, get_backend, reading_onto
from dascore.compat import UPath, is_array
from dascore.constants import (
    _DASCORE_DIR,
    CONFLICT,
    ENRICH_CONFLICT,
    ON_MISSING,
    PROGRESS_LEVELS,
    SOURCE_ATTRS,
    WARN_LEVELS,
    ExecutorType,
    PatchType,
    attr_conflict_description,
    dascore_styles,
    enrich_attrs_description,
    enrich_conflict_description,
    enrich_coords_description,
    enrich_on_missing_description,
    namespace_select_type,
    numeric_types,
    path_types,
    progress_description,
    timeable_types,
)
from dascore.core._spool_inventory import (
    NO_EPOCHS,
    UNPLACEABLE,
    UNRESOLVED_WARNING,
    VALID_ON_UNRESOLVED,
    InventoryRef,
    _fully_open,
    acquisition_conflicts,
    check_stampable,
    combine_inventories,
    drops_samples,
    effective_matches,
    enriched_attr_names,
    get_attr_values,
    glob_filter,
    match_resolved,
    normalize_enrich_kwargs,
    refuse_rows,
    report_unconformed,
    report_unjudged,
    resolution_columns,
    resolve_channel_pieces,
    resolve_contexts,
    resolve_row_epochs,
    resolve_split_pieces,
    stated_channels,
    unjudged_rows,
    unsubdividable,
)
from dascore.core.interfaces import BaseSpool
from dascore.core.inventory import _SYSTEM_FACT_NAMES, Inventory
from dascore.core.inventory_loader import BLESSED_NAME, carries_inventory
from dascore.core.patch import _is_lazy
from dascore.exceptions import (
    CoordError,
    CoordMergeError,
    InsufficientMemoryError,
    InvalidInventoryError,
    InvalidSpoolError,
    InvalidSpoolQueryError,
    MissingPatchError,
    ParameterError,
    RemoteCacheError,
    UnitError,
    UnknownFiberFormatError,
    UnresolvedPatchError,
)
from dascore.units import Quantity
from dascore.utils._chunk_plan import (
    _PATCH_LOCAL_EMPTY,
    _SOURCE_COLUMNS,
    _drop_emptied,
    _ensure_patch_row,
    _kind_codes,
    _narrow,
    _precision,
    _resolve_group_attrs,
    _structural,
    _value_family,
    build_chunk_plan,
    build_concat_plan,
    build_coverage_frame,
    build_gap_frame,
    build_subdivision_plan,
    coalesce_runs,
    stack_plans,
    stretch_coordinate,
    subdivision_pieces,
    unknown_riders,
    unseen_cuts,
    window_plan,
    with_labels,
    with_runs,
)
from dascore.utils._display import (
    _TIME_TYPES,
    ACQUISITION_ATTR,
    NodeRepr,
    Repr,
    elision_text,
    get_header_text,
    get_nice_text,
    group_names,
    range_texts,
    span_text,
    split_block,
)
from dascore.utils._explicit_ranges import (
    ExplicitRanges,
    _one_coordinate,
    _row_coordinate,
    _select_manager,
    _source_manager,
    explicit_windows,
    filled_rows,
    looks_explicit,
    uncut_records,
)
from dascore.utils._shared_snap import grids_of, shared_ranges, shared_snap
from dascore.utils._text_labels import as_labels, label_cuts, label_names
from dascore.utils.chunk import ChunkPlan
from dascore.utils.concurrency import _prefetch
from dascore.utils.docs import compose_docstring, experimental_note
from dascore.utils.downloader import resolve_example_uri
from dascore.utils.gaps import GapTolerance
from dascore.utils.misc import (
    _spool_map,
    available_memory,
    deep_equality_check,
    suppress_warnings,
)
from dascore.utils.namespace import NamespaceOwner
from dascore.utils.patch import (
    get_patch_names,
    stack_patches,
)
from dascore.utils.paths import (
    coerce_to_local_path,
    coerce_to_upath,
    is_local_path,
    is_memory_uri,
)
from dascore.utils.pd import (
    drop_selector_names,
    get_dim_names_from_columns,
    present_columns,
    requested_selector_names,
    resolve_selector_namespaces,
    selector_spec_names,
)
from dascore.utils.remote_io import ensure_local_file
from dascore.utils.time import to_float, to_timedelta64
from dascore.warnings import DASCoreWarning

if TYPE_CHECKING:
    from dascore.io._index.catalog import PatchCatalog

T = TypeVar("T")


class _InventoryQuery(NamedTuple):
    """How one selection call splits between the index and the inventory."""

    # Selectors naming coordinates the inventory defines along the fiber
    # (a bare `...` entry names one without asking anything of it).
    channels: dict
    # The attr names the attached inventory could state.
    selectable: set
    # The attr and coordinate names the index itself knows.
    known_attrs: set
    known_coords: set
    # Every name the call named, in any form.
    requested: set
    # The `_coords` spec and kwargs with the channel names taken out.
    coords: namespace_select_type
    kwargs: dict


# The types a dimension measured in time is stated in, instants and
# offsets alike. Two such ends are a duration apart, which is a fact
# neither end carries; every other dimension states its own magnitude
# in its own units.
_TIMES = _TIME_TYPES


# Stands in for an argument the caller did not pass.
_UNSET: Any = object()


def _warn_snap_coords(snap_coords) -> None:
    """Warn that chunk's `snap_coords`, if passed at all, has no effect."""
    if snap_coords is _UNSET:
        return
    msg = (
        "chunk's snap_coords is deprecated and has no effect from DASCore 1.0, "
        "because chunk fits one grid to each stretch of joined patches. Use "
        "Spool.concatenate to join patches keeping their recorded labels, and "
        "Patch.snap_coords to regularize labels. Drop the argument."
    )
    warnings.warn(msg, DeprecationWarning, stacklevel=3)


class _PendingFill:
    """A `fill_gaps` catalog, built when asked for; `windows` plans a chunk of it."""

    def __init__(self, spool, dim, merge):
        self.spool, self.dim, self.merge = spool, dim, merge
        self.frames = spool._plan_frames(dim)
        self._built = None

    def _real(self):
        """The fill's catalog, merging each stretch, built when first asked for."""
        if self._built is None:
            plan = self.windows(self.merge, {self.dim: None})
            self._built = self.spool._chunked(self.frames[0], plan)._catalog
        return self._built

    def __getattr__(self, name):
        if name.startswith("__") or "merge" not in self.__dict__:
            raise AttributeError(name)
        return getattr(self._real(), name)

    def __len__(self) -> int:
        return len(self._real())

    def __iter__(self):
        return iter(self._real())

    def windows(self, params, dim_kwargs) -> ChunkPlan:
        """A chunk's windows over the fill, each fed by the files it reaches."""
        fill = {x: self.merge[x] for x in ("tolerance", "fill_value", "max_shift")}
        # join patches whatever their steps, so a fill judges each, as a patch's
        with dc.config_context(sampling_group_tolerance=np.inf):
            plan = build_chunk_plan(self.frames[1], **(params | fill), **dim_kwargs)
        return coalesce_runs(plan, self.frames[1])


def _stamp_key(*stamps) -> tuple:
    """A cut output's stamps, however a table spells blanks."""
    return tuple(
        None if pd.isna(x) or x == "" else x if isinstance(x, str) else int(x)
        for x in stamps
    )


def _joined(frame, parts, dim) -> ChunkPlan:
    """Join each part's rows along `dim` as chunk joins, each by its own merge."""
    plans, done = [], np.zeros(len(frame), dtype=bool)
    for rows, merge in parts:
        try:
            plans.append(build_chunk_plan(frame[rows], **merge))
        except UnitError:  # a tolerance with units joins dims of its kind
            plans.append(build_chunk_plan(frame[rows], **(merge | {"tolerance": None})))
        done |= rows
    ends = zip(frame[f"{dim}_min"][~done], frame[f"{dim}_max"][~done])
    plans.append(build_subdivision_plan(frame[~done], [[x] for x in ends], dim))
    return stack_plans(plans)


def _composed(plan, pieces) -> ChunkPlan:
    """A plan joining `pieces`' outputs, restated over their sources."""
    piece = pieces.members.set_index("output_id").loc[plan.members["_patch_row"]]
    piece, members = piece.reset_index(drop=True), plan.members.reset_index(drop=True)
    own = [x for x in piece if x.endswith(("_min", "_max", "_units"))]
    members = members.assign(  # each member is its piece, narrowed along the join
        **{x: members[x].fillna(piece[x]) if x in members else piece[x] for x in own},
        _patch_row=piece["_patch_row"],
        _modified=members["_modified"].to_numpy(bool)
        | piece["_modified"].to_numpy(bool),
    )
    return replace(plan, members=members, trim_dims=pieces.trim_dims)


def _window_rows(kwargs, present) -> list[dict]:
    """Explicit cut windows as one {dim: bounds} per row, refusing other forms."""
    ranges = explicit_windows(kwargs)
    if not kwargs or set(ranges) != set(kwargs):
        got = ", ".join(x for x in kwargs if x not in ranges)
        msg = "cut takes an annotation set or (n, 2) windows, eg time=[[start, stop]]; "
        msg += f"{got} is not an (n, 2) array (wrap one range as [[start, stop]])."
        raise ParameterError(msg if got else msg.split("; ")[0] + "; got no windows.")
    rows = list(zip(*(x.rows for x in ranges.values())))
    windows = [{x: y for x, y in zip(ranges, row) if y != (None, None)} for row in rows]
    if present and (lacking := {x for window in windows for x in window} - present):
        msg = f"cut windows bound dimensions only; no patch has {sorted(lacking)} as "
        raise ParameterError(
            msg + "a dimension (Spool.select takes other coordinates)."
        )
    return windows


def _cut_pad(dim: str, pad, known: bool, timed: bool) -> list:
    """Normalize a cut pad to [before, after], refusing any other spelling."""

    def _text(x):
        return isinstance(x, str) and any(c.isalpha() for c in x)

    def _fine(x):
        if isinstance(x, np.timedelta64 | timedelta) or _text(x):
            return timed
        return isinstance(x, numbers.Real) and not isinstance(x, bool)

    ends = list(pad) if isinstance(pad, tuple | list) else []
    with suppress(ValueError):
        if known and len(ends) == 2 and all(map(_fine, ends)):
            if timed:  # seconds, timedeltas, or strings with units
                ends = [
                    to_timedelta64(pd.Timedelta(x) if _text(x) else x) for x in ends
                ]
            if ends[0] <= ends[1]:
                return ends
    msg = f"cut pad {dim}= must be (before, after), before <= after, along a "
    msg += "dimension of set and spool: numbers or, on a time dimension, "
    msg += "timedeltas or strings with units such as '-1s'."
    raise ParameterError(msg)


def _itemsize(dtype) -> float:
    """Bytes per sample of a stated dtype, or NaN when none is stated."""
    if dtype is None or pd.isna(dtype):  # numpy reads None as float64
        return np.nan
    try:
        return float(np.dtype(dtype).itemsize)
    except TypeError:
        return np.nan


def _ratio_one(low, high, step) -> float:
    """How many steps one row's range spans, or NaN when that cannot be told."""
    try:
        return float(to_float(high - low)) / abs(float(to_float(step)))
    except (TypeError, ValueError, ZeroDivisionError, OverflowError):
        return np.nan


def _dim_counts(low: pd.Series, high: pd.Series, step: pd.Series) -> np.ndarray:
    """
    Samples each row's range holds at its step; NaN where that cannot be told.

    A range counts ``(max - min) / |step| + 1`` samples, as the chunk
    planner counts them. A range which ends between samples counts one
    more than it holds.
    """
    try:
        with np.errstate(all="ignore"):
            span = np.asarray(to_float(high - low), dtype=np.float64)
            ratio = span / np.abs(np.asarray(to_float(step), dtype=np.float64))
    except (TypeError, ValueError, OverflowError):  # text, or several kinds
        rows = zip(low, high, step, strict=True)
        ratio = np.array([_ratio_one(*row) for row in rows], dtype=np.float64)
    counts = np.round(ratio) + 1
    return np.where(np.isfinite(ratio) & (counts > 0), counts, np.nan)


def _estimated_samples(df: pd.DataFrame) -> pd.Series:
    """
    Each row's sample count from its coordinate envelopes; NaN where unknowable.

    A row missing the range or step of one of its dimensions has no count.
    """
    counts = pd.Series(1.0, index=df.index)
    dims = df["dims"].fillna("").astype(str).str.split(",")
    for dim in sorted({d for row in dims for d in row if d}):
        has = dims.map(lambda row: dim in row).to_numpy()
        cols = [f"{dim}_min", f"{dim}_max", f"{dim}_step"]
        if not set(cols).issubset(df.columns):
            counts[has] = np.nan
            continue
        counts[has] *= _dim_counts(*(df[c][has] for c in cols))
    return counts


def _bytes_to_load(df: pd.DataFrame, lazy: Container[str] = frozenset()) -> int:
    """
    About the bytes reading a relation's arrays takes.

    A row stating its sample count is counted exactly; one trimmed by a
    selection or assembled by a plan states none and is estimated from
    its envelopes. A row whose size cannot be told (a dimension with no
    step, or no dtype) counts nothing, nor does a patch already in memory
    presented as it is; `lazy` names the live patches whose arrays are
    not in memory yet.
    """
    if df.empty:
        return 0
    none = pd.Series(np.nan, index=df.index)
    known = pd.to_numeric(df.get("_data_size", none), errors="coerce")
    samples = known.astype(np.float64)
    if (unknown := known.isna()).any():
        samples[unknown] = _estimated_samples(df[unknown])
    if "source_path" in df.columns:
        # a live patch which still states its size is presented as it is
        paths = df["source_path"]
        held = known.notna() & paths.map(is_memory_uri).to_numpy()
        held &= ~paths.map(lambda x: x in lazy).to_numpy()
        samples = samples.where(~held, 0.0)
    itemsize = df.get("_dtype", none).map(_itemsize)
    return int(np.nansum(samples.to_numpy() * itemsize.to_numpy(dtype=float)))


def _loaded(patch: dc.Patch) -> dc.Patch:
    """The patch with its data array in memory; see `Patch.load`."""
    return patch.load()


# What a selection does to a row it trims; the envelopes say where.
_SELECTION = {"mode": "select"}


def _stated_id(value) -> str | None:
    """An id a row or patch states, or None for a blank one."""
    return value if isinstance(value, str) and value else None


class _Loads(NamedTuple):
    """
    What a spool row loads, told without reading a file.

    A patch in memory is the patch; a stored array is its `data_id`; a
    selection or plan is what it does (`recipe`) to which rows (`sources`).
    A row stating none of these is known only once loaded. `load` gives the
    patch of a selection or plan whose sources are all in memory.
    """

    patch: dc.Patch | None = None
    data_id: str | None = None
    recipe: Mapping | None = None
    sources: tuple = ()
    load: Callable[[], dc.Patch] | None = None

    @classmethod
    def of(cls, patch: dc.Patch) -> _Loads:
        """A patch: itself in memory, or its id while its values are unread."""
        held = None if _is_lazy(patch.data) else patch
        return cls(held, _stated_id(patch.attrs.data_id))

    @property
    def in_memory(self) -> bool:
        """Whether everything the row loads is already in memory."""
        if self.recipe is None:
            return self.patch is not None
        return all(x.in_memory for x in self.sources)


class _LoadsReader:
    """Tell what spool rows load, sharing each plan's members between rows."""

    def __init__(self):
        self._members: dict[int, tuple] = {}
        self._routes: dict[int, Mapping] = {}

    def row(
        self, path, data_id, resolver, source_id=None, window_id=None, whole=True
    ) -> _Loads:
        """
        What one row loads through its resolver.

        `source_id` names the source of a row a selection trimmed, and
        `window_id` the samples it keeps of a stored one. Unless `whole`, a
        selection may still trim what the row loads.
        """
        path, stated = str(path), _stated_id(data_id)
        live = resolver.live_entries().get(path) if is_memory_uri(path) else None
        if live is not None:
            source = _Loads.of(live)
        elif (route := self._route(resolver, path)) is not None:
            return self._output(*route, whole=whole)
        elif window_id is not None and not stated:
            return _Loads(data_id=window_id)  # a window of a file
        else:
            source = _Loads(data_id=stated or _stated_id(source_id))
        # A row a selection trimmed states no id: it loads part of its source.
        return source if stated else _Loads(recipe=_SELECTION, sources=(source,))

    def _route(self, resolver, path: str) -> tuple | None:
        """The plan a path names and its output there, or None."""
        if "://" not in path:
            return None  # plans, like live patches, are named by URIs
        if (routes := self._routes.get(id(resolver))) is None:
            routes = getattr(resolver, "plan_entries", dict)()
            self._routes[id(resolver)] = routes
        for prefix, plan in routes.items():
            if path.startswith(prefix):
                return plan, path.removeprefix(prefix)
        return None

    def _output(self, plan, output: str, whole=True) -> _Loads:
        """
        What a plan output loads: its members, put together as planned.

        Unless `whole`, a selection trims the output as it loads, so the
        id of the whole of it names something else.
        """
        if getattr(plan, "mode", None) is None:
            return _Loads()  # a route which is not a plan says nothing of its rows
        if (members := self._members.get(id(plan))) is None:
            rows = plan.member_rows
            ids = rows.get("data_id", pd.Series(None, index=rows.index, dtype=object))
            by_output = rows.groupby("output_id", sort=False).indices
            members = by_output, rows["source_path"].tolist(), ids.tolist()
            self._members[id(plan)] = members
        by_output, paths, ids = members
        # a chunk of files is named by what it does (see `layout_data_id`)
        if whole and (laid := getattr(plan, "layout_data_id", None)) is not None:
            if (data_id := laid(int(output))) is not None:
                return _Loads(data_id=data_id)
        cut = bool(plan.parent_residuals)  # trims the members as they load
        sources = tuple(
            self.row(paths[x], ids[x], plan.loader, whole=not cut)
            for x in by_output[int(output)]
        )
        if plan.mode == "identity" and not plan.merge_kwargs:
            return sources[0]  # one member, untouched but for the view's selection
        recipe = {"mode": plan.mode, "dim": plan.dim, "trim_dims": plan.trim_dims}
        return _Loads(recipe=recipe | plan.merge_kwargs, sources=sources)


def _window_ids(rows: pd.DataFrame, where, stored: pd.DataFrame, residuals) -> dict:
    """
    The id of the window each trimmed row keeps of its file, by its position.

    Only where loading names one: a selection naming a coordinate beside
    a row's dimensions is derived as a select instead.
    """
    # Circular import: patch assembly reads files through the I/O framework.
    from dascore.utils.patch_assembly import stored_window_id  # noqa: PLC0415

    named = {name for coords, _, _ in residuals for name in coords}
    sources = {x["_patch_row"]: x for x in stored.to_dict("records")}
    out = {}
    for index, row in zip(where, rows.to_dict("records"), strict=True):
        source = sources.get(row.get("_patch_row"))
        if source is None or named - set(str(row.get("dims")).split(",")):
            continue
        if (window := stored_window_id(row, source)) is not None:
            out[index] = window
    return out


def _compare(one: _Loads, two: _Loads, memo: dict) -> bool | None:
    """
    Whether two rows load the same data, told from what they load from.

    None where that cannot tell: a selection or plan against a plain row,
    an unstated id, or different selections or plans of patches in memory.
    `memo` keeps patch comparisons, which a source many plan outputs share
    would repeat, with the patches, so their ids are not reused meanwhile.
    """
    if one.recipe is not None and two.recipe is not None:
        if len(one.sources) != len(two.sources) or not deep_equality_check(
            one.recipe, two.recipe
        ):
            return None if one.in_memory and two.in_memory else False
        out = True
        for x, y in zip(one.sources, two.sources, strict=True):
            if (same := _compare(x, y, memo)) is False:
                return False
            out = out if same else None
        return out
    if one.recipe is not None or two.recipe is not None:
        return None
    if one.patch is not None and two.patch is not None:
        key = (id(one.patch), id(two.patch))
        if key not in memo:
            same = one.patch is two.patch or one.patch == two.patch
            memo[key] = (same, one.patch, two.patch)
        return memo[key][0]
    if None in (one.data_id, two.data_id):
        return None
    return one.data_id == two.data_id


def _floats(column: pd.Series) -> np.ndarray:
    """Which cells of a column hold floats (NaN included)."""
    if column.dtype.kind == "f":
        return np.ones(len(column), dtype=bool)
    if column.dtype != object:
        return np.zeros(len(column), dtype=bool)
    return column.map(lambda x: isinstance(x, float | np.floating)).to_numpy(bool)


def _without(rows: pd.DataFrame, cells: Mapping) -> pd.DataFrame:
    """
    The rows with the cells each column's mask in ``cells`` marks blanked.

    A column blanked whole goes, so its dtype (float32 or float64) is not
    compared either.
    """
    whole = [x for x, y in cells.items() if y.all()]
    rest = {x: rows[x].mask(y) for x, y in cells.items() if not y.all()}
    return rows.drop(columns=whole).assign(**rest)


def _same_rows(one: Spool, two: Spool) -> bool:
    """
    Whether two spools' rows (`Spool._eq_state`) state the same.

    A float coordinate's ends match within twice the float allowance, as a
    looked-up value matches a grid label, and less than half a step: a row
    restates the labels it keeps from its ends and step, where a patch cut
    from a longer grid counts them from its parent's start.
    """
    mine, theirs = one._eq_state()["rows"], two._eq_state()["rows"]
    if list(mine.columns) != list(theirs.columns) or len(mine) != len(theirs):
        return False
    # the rows stating each coordinate's ends as floats, in both spools; a
    # coordinate holding other kinds in some patches holds them as objects
    floats = {}
    for name in (x[: -len("_step")] for x in mine.columns if x.endswith("_step")):
        cols = [f"{name}_min", f"{name}_max"]
        if set(cols) <= set(mine.columns):
            cells = [_floats(x[y]) for x in (mine, theirs) for y in cols]
            floats[name] = np.logical_and.reduce(cells)
    blanked = {f"{x}_{end}": y for x, y in floats.items() for end in ("min", "max")}
    if not _without(mine, blanked).equals(_without(theirs, blanked)):
        return False
    for name, held in floats.items():
        cols = [f"{name}_min", f"{name}_max"]
        these = mine.loc[held, cols].to_numpy(dtype=np.float64)
        those = theirs.loc[held, cols].to_numpy(dtype=np.float64)
        step = np.abs(mine.loc[held, f"{name}_step"].to_numpy(dtype=np.float64))
        narrow = (_narrow(one._df, name) | _narrow(two._df, name))[held]
        slack = 2 * _precision(False, step, narrow, *these.T, *those.T)[:, None]
        same = (these == those) | (np.isnan(these) & np.isnan(those))
        # never half a step apart, as on a grid at its dtype's precision
        apart = np.abs(these - those)
        near = (apart <= slack) & ~(apart >= step[:, None] / 2)
        if not (same | near).all():
            return False
    return not _other_labels(one._df, two._df)


def _other_labels(one: pd.DataFrame, two: pd.DataFrame) -> bool:
    """Whether the ids of a text coordinate differ, as its ends may not."""
    from dascore.io._index.ingest import def_key_data_id  # noqa: PLC0415

    keys = {x for x in map(str, one) if x[0] == "_" and x.endswith("_def_key")}
    for key in keys & {*two}:
        text = one[f"{key[1:-8]}_min"].map(lambda x: isinstance(x, str)).to_numpy(bool)
        ids = [[def_key_data_id(y) for y in x[key][text]] for x in (one, two)]
        if any(None not in x and x[0] != x[1] for x in zip(*ids, strict=True)):
            return True
    return False


def _warn_read(names, files: dict) -> None:
    """Warn that planning read ``names``' labels from ``files``, if it read any."""
    if not files:
        return
    msg = (
        f"Planning read the {', '.join(map(repr, sorted(names)))} labels "
        f"of {len(files)} file(s), since the index holds only the ends "
        "of a coordinate with no step. To plan from the index alone, "
        "write the data on a grid, eg snapped with Spool.snap_coords."
    )
    warnings.warn(msg, DASCoreWarning, skip_file_prefixes=(_DASCORE_DIR,))


def _same_loads(one: _Loads, two: _Loads, memo: dict) -> bool:
    """Whether two rows with equal metadata load the same data (see `Spool.__eq__`)."""
    if (same := _compare(one, two, memo)) is not None:
        return same
    # In memory, a row compares as the patch it loads; files are known once read.
    one, two = (_Loads.of(x.load()) if x.load else x for x in (one, two))
    return _compare(one, two, {}) is not False


def _spool_input_message(data) -> str:
    """Say what a spool was handed and what it needed instead."""
    members = data if isinstance(data, list | tuple) else [data]
    if any(
        isinstance(x, dc.PatchMeta) and not isinstance(x, dc.Patch) for x in members
    ):
        return (
            "A spool holds patches, and a PatchMeta holds no data for one to "
            "read; give each one its data with to_patch(data) first."
        )
    if any(isinstance(x, path_types) for x in members):
        return (
            "A sequence given to a spool must hold only patches, or only "
            "paths to files or directories (dc.spool([path1, path2]) opens "
            f"and combines them); got {[type(x).__name__ for x in members]}."
        )
    return (
        "Spool accepts a Patch, a sequence of patches, a sequence of paths, "
        f"or a spool; got {type(data)}."
    )


class Spool(NodeRepr, NamespaceOwner, BaseSpool):
    """
    dascore's container of patches: a view over a `PatchCatalog`.

    Construct directly from in-memory patches, or with
    [`dascore.spool`](`dascore.spool`) from patches, a directory of files,
    or a single file.

    Parameters
    ----------
    data
        A patch or sequence of patches this spool should hold, or
        another spool, whose catalog and provenance the new spool shares
        rather than copies; None creates an empty spool.

    Notes
    -----
    The catalog is the spool's entire state: live patches sit in its
    resolver registry, file-backed patches in its index tables, and
    restructured views (chunk/concat) are derived in-memory catalogs
    whose rows are the plan outputs. Selection, ordering, and windowing
    are lazy specs composed on the catalog; one engine serves every
    construction path.
    """

    _rich_style = "bold"
    _namespace_entry_point_group = "dascore.spool_namespace"
    _namespace_attr_errors: ClassVar[dict[str, str]] = {}
    # synthetic catalog identity columns must not join patch kwargs
    # comparisons or chunk merge-compatibility checks
    _drop_columns = (
        "patch",
        "source_path",
        "source_format",
        "source_version",
        "source_patch_key",
    )
    # The catalog backing this spool; every construction path sets one.
    _catalog: PatchCatalog
    # An attached inventory -- itself, or a reference which reads it when
    # something asks -- the enrich kwargs to apply on extraction (None
    # means attached without automatic enrichment), and what to do with a
    # patch the inventory does not describe.
    _inventory = None
    _enrich_kwargs: dict | None = None
    _on_unresolved: WARN_LEVELS = "warn"
    # Whether this spool has already said its inventory covers only part of
    # it; the warning is worth making once, not once per patch.
    _warned_unresolved: bool = False
    # The backend which makes the array of each patch handed out; see
    # `set_backend`. None hands them out as their readers return them.
    _backend: ArrayBackend | None = None
    # single-file provenance (set by _from_file; drives update())
    _file_path = None
    _file_format = None
    _file_version = None
    _file_snap = None

    def __init__(
        self,
        data: PatchType | Sequence[PatchType] | Spool | None = None,
    ):
        from dascore.io._index.catalog import PatchCatalog  # noqa: PLC0415

        if isinstance(data, Spool):
            # copy-construction: share the catalog and provenance. A
            # subclass which never ran this __init__ has no catalog, and
            # copying its state would defer the failure to some later call.
            if not hasattr(data, "_catalog"):
                msg = f"{type(data).__name__} has no catalog; Spool.__init__ never ran."
                raise InvalidSpoolError(msg)
            self.__dict__.update(data.__dict__)
            return
        if data is None:
            patches = ()
        elif isinstance(data, dc.Patch):
            patches = (data,)
        elif isinstance(data, Sequence) and all(isinstance(x, dc.Patch) for x in data):
            patches = data
        else:
            raise InvalidSpoolError(_spool_input_message(data))
        self._catalog = PatchCatalog.from_patches(patches)

    # --- presented relation --------------------------------------------

    @property
    def _df(self) -> pd.DataFrame:
        """The realized flat relation (cached by the catalog)."""
        return self._catalog.to_df()

    def get_contents(self) -> pd.DataFrame:
        """
        Get a dataframe of the spool contents.

        Notes
        -----
        Each call returns a caller-owned dataframe; mutating it never
        changes the spool. Use ``frame.copy(deep=True)`` when an eager
        block copy is needed.

        The columns the index keeps for itself are not part of the
        frame: everything returned is public, so no column name starts
        with an underscore. A few are private only because the chunk
        planner polices public columns; those are presented under their
        public names rather than dropped (`dascore.utils.pd.PRESENTERS`
        lists them), so the frame states each patch's `dtype` and
        `data_size` -- the samples its data array holds. A row which
        does not know its size states none: a merged or subdivided
        chunk output, or a patch a selection trims. A coordinate's
        `{name}_units` column is object, holding None where a patch
        states no units. An attribute has a column only if one of the
        spool's patches states it, so a selection has none for those only
        the patches it left out state. A text attribute's column is str,
        holding "" where a patch states none.

        Examples
        --------
        >>> import dascore as dc
        >>> spool = dc.get_example_spool("random_das")
        >>> df = spool.get_contents()
        >>> assert not [x for x in df.columns if str(x).startswith("_")]
        >>> assert df["data_size"].iloc[0] == spool[0].size
        """
        # Shallow: copy-on-write is always on from pandas 3, so the
        # caller's frame detaches from the cached one on its first write.
        return present_columns(self._df.copy(deep=False))

    @property
    def unresolved_coords(self) -> tuple[str, ...]:
        """
        The names of coordinates whose range is unknown in some row.

        A selection or chunk window cutting a coordinate along a dimension
        (a rider, such as latitude along distance) states the range it
        keeps where its step or the float grid the index records places
        its labels. Elsewhere the range is unknown, NaN in `get_contents`,
        until [`load_coords`](`dascore.Spool.load_coords`) reads it. This
        reads nothing.

        Examples
        --------
        >>> import numpy as np
        >>> import dascore as dc
        >>> patch = dc.get_example_patch()
        >>> count = len(patch.get_coord("distance"))
        >>> lat = 40 + np.cumsum(np.random.random(count)) / 1000
        >>> patch = patch.update_coords(lat=("distance", lat))
        >>> spool = dc.spool([patch]).select(distance=(10, 20))
        >>> assert spool.unresolved_coords == ("lat",)
        >>> assert np.isnan(spool.get_contents()["lat_min"].iloc[0])
        """
        df, end = self._df, len("_dims")
        columns = [str(x) for x in df.columns]
        names = {x[1:-end] for x in columns if x[:1] == "_" and x.endswith("_dims")}
        return tuple(sorted(x for x in names if unknown_riders(df, x).any()))

    def load_coords(self, *names: str) -> Self:
        """
        Return a view stating coordinates of unknown range exactly.

        Reads the labels of each named coordinate (by default, each of
        `unresolved_coords`) for the
        rows which state its range unknown, from their sources and without
        their data, warning how many files it read. What a selection cut
        along the same dimension is stated with it. Leaves out the patches a
        selection left without samples, if it reads any of these. Returns
        this spool where no row states one unknown.

        Parameters
        ----------
        *names
            The coordinates to state, all unknown ones if none are given.

        Examples
        --------
        >>> import numpy as np
        >>> import dascore as dc
        >>> patch = dc.get_example_patch()
        >>> count = len(patch.get_coord("distance"))
        >>> lat = 40 + np.cumsum(np.random.random(count)) / 1000
        >>> patch = patch.update_coords(lat=("distance", lat))
        >>> spool = dc.spool([patch]).select(distance=(10, 20)).load_coords()
        >>> assert not spool.unresolved_coords
        >>> assert spool.get_contents()["lat_min"].iloc[0] == lat[10]
        """
        if missing := set(names) - self._catalog.coord_names():
            msg = f"Coordinates {sorted(missing)} are not in this spool."
            raise CoordError(msg)
        return self._stating(names)

    def _stating(self, names, filled=False) -> Self:
        """
        The view `load_coords` returns; with ``filled``, those of a fill too.

        Riders of an output holding filled samples stay unknown without it.
        """
        from dascore.io._index.catalog import (  # noqa: PLC0415
            _residual_cuts_unmarked_rows,
        )

        if held := self._selections_beside(names or self.unresolved_coords):
            # what they cut can wait until the labels are stated
            first, later = held
            out = first._stating(names, filled)._catalog
            return self._new_from_catalog(out._view(out._queries, later))
        df = self._df.reset_index(drop=True)
        files, read, named = {}, {}, set()
        left = {x: unknown_riders(df, x) for x in self._catalog.coord_names()}
        lost = [(x, left[x]) for x in names or self.unresolved_coords]
        residuals = self._catalog.residuals
        # one whose samples a flag picked states no step; a range marks its rows
        ranged = df.get("_modified", pd.Series(False, df.index)).fillna(False)
        flags = {x for coords, *_ in residuals for x in coords}
        for name in sorted(x for x in flags if f"_{x}_direction" in df and not names):
            mixed = df[f"_{name}_direction"].eq(0) & ranged.astype(bool)
            for dim in df.loc[mixed, f"_{name}_dims"].dropna().unique():
                if dim != name and f"{dim}_step" in df:
                    rows = mixed & df[f"_{name}_dims"].eq(dim)
                    lost.append((dim, rows & df[f"{dim}_step"].isna()))
        # a dimension labels cut states what it held before
        cuts = label_cuts(df, residuals)
        # what such a coordinate rides is read too where a selection by a rider
        # may leave gaps in it, or where a plan's row no longer identifies it
        for name, rows in lost:
            for dims in set(df.loc[rows, f"_{name}_dims"]) if rows.any() else ():
                if (key := f"_{dims}_def_key") in df:
                    told = df[key].notna().to_numpy() & (not flags - {dims})
                    if (unsure := rows & _structural(df, dims) & ~told).any():
                        cuts[dims] = cuts.get(dims, False) | unsure
        for dims, rows in cuts.items():
            # and so may one that something else cut, or a plan's of no identity
            other = df.get("_modified", False) | _residual_cuts_unmarked_rows(residuals)
            other |= df.get(f"_{dims}_def_key", pd.Series(0, df.index)).isna()
            rows = rows | (np.asarray(other, dtype=bool) & _structural(df, dims))
            lost += [(x, rows) for x in dims.split(",")]
            # the ends of what a selection cut beside it may be the selection's
            beside = [x for x in flags if f"_{x}_dims" in df and x != dims]
            lost += [(x, rows & (df[f"_{x}_dims"] == dims)) for x in beside]
        for name, rows in lost:
            for index in np.flatnonzero(rows):
                if name in (held := read.setdefault(int(index), {})):
                    continue
                args = (df.iloc[index], name, None, files)
                coords = self._read_coords(*args, filled=filled)
                if coords is None or name not in coords.coord_map:
                    cuts.pop(name, None)
                    continue
                named.add(name)
                held[name] = coords.coord_map[name]
                on = set(coords.dim_map[name])  # one cut trims all along these
                for other, dims in coords.dim_map.items():
                    if on & {*dims} and not left[other][index]:
                        held[other] = coords.coord_map[other]
        read = {x: y for x, y in read.items() if y}
        if not read:
            return self
        _warn_read(named, files)
        catalog = self._materialize_lossy(snapped=read, restated=tuple(cuts))
        out = self._new_from_catalog(catalog)
        empty = df.get(_PATCH_LOCAL_EMPTY, pd.Series(False, df.index))
        kept = [
            not x and all(map(len, read.get(num, {}).values()))
            for num, x in enumerate(empty)
        ]
        return out if all(kept) else out[np.array(kept)]  # ty: ignore[invalid-return-type]

    def _selections_beside(self, names) -> tuple[Self, tuple] | None:
        """
        The view without its selections beside what `load_coords` reads, and those.

        A derived catalog states only the ends of what a selection keeps, not
        its gaps, so one on dimensions of which ``names`` read no label is
        applied to the catalog instead. None if there is no such selection.
        """
        from dascore.io._index.planned import _trimmed_dims  # noqa: PLC0415

        catalog, df = self._catalog, self._df
        dims_map = catalog.backend.coord_dims_map()
        rows = {x: unknown_riders(df, x) for x in names}
        cells = [df.loc[y, f"_{x}_dims"] for x, y in rows.items() if y.any()]
        lost = {z for x in cells for y in x.unique() for z in y.split(",")}
        lost |= {y for x in label_cuts(df, catalog.residuals) for y in x.split(",")}
        own, later = [], []
        for coords, *flags in catalog.residuals if lost else ():
            for name, value in coords.items():
                part = ({name: value}, *flags)
                on = _trimmed_dims([part], dims_map, df)
                # what is named may lie on no dimension
                (own if on & lost or name in names else later).append(part)
        if not later:
            return None
        ids = catalog.ordered_rows()
        first = catalog._view(catalog._queries, tuple(own), ids=ids)
        return self._new_from_catalog(first), tuple(later)

    def get_unread_sources(self) -> list[Path | UPath]:
        """
        Get the files a directory spool's index walked but got no patches from.

        These include files no reader recognizes, such as a README, as well
        as fiber files whose scan failed (truncated, damaged, inaccessible,
        or hitting a reader bug), which the scan skipped with a warning.
        The reason a file was skipped is not recorded. Use
        `update(retry_unreadable=True)` to rescan them, such as after
        fixing a file or a reader.

        Returns
        -------
        Sorted paths under the directory the spool derives from, read from
        its whole index, so a selection does not narrow them. Spools not
        backed by a directory index return an empty list.

        Examples
        --------
        >>> import tempfile
        >>> from pathlib import Path
        >>> import dascore as dc
        >>> path = Path(tempfile.mkdtemp())
        >>> _ = dc.get_example_patch().io.write(path / "patch.h5", "dasdae")
        >>> _ = (path / "README.txt").write_text("not fiber data")
        >>> spool = dc.spool(path).update()
        >>> assert spool.get_unread_sources() == [path / "README.txt"]
        """
        return self._catalog.unread_sources()

    def __len__(self) -> int:
        """Return len of spool."""
        # Ordinary counts use SQL; patch-local filters may need the relation.
        return len(self._catalog)

    def _as_selector_array(self, item) -> np.ndarray:
        """Convert an array-like selector to an array which fits the spool."""
        if isinstance(item, pd.Series) and pd.api.types.is_integer_dtype(item):
            # Keep the Series' own integer width: nullable Int64/UInt64 unbox
            # to it (NA raises) and unsigned values can't wrap negative.
            dtype = getattr(item.dtype, "numpy_dtype", item.dtype)
            try:
                array = item.to_numpy(dtype=dtype)
            except ValueError:  # a nullable dtype holding NA has no position
                msg = "An integer selector cannot contain missing values."
                raise ParameterError(msg) from None
        elif isinstance(item, pd.Series) and pd.api.types.is_bool_dtype(item):
            # A mask is applied by position, so it must line up with the frame
            # get_contents returns; one built from a filtered frame would
            # otherwise silently select the wrong patches.
            if not item.index.equals(self._df.index):
                msg = (
                    "The index of a boolean Series selector must match this "
                    "spool's get_contents; build the mask from it, or pass a "
                    "numpy array to select by position."
                )
                raise ParameterError(msg)
            # to_numpy handles nullable boolean dtypes; NA counts as False.
            array = item.to_numpy(dtype=bool, na_value=False)
        else:
            array = np.asarray(item)
            if array.size == 0:  # an empty list selects nothing
                array = array.astype(np.int64)
        if array.ndim != 1:
            msg = f"Spool selectors must be one dimensional, got {array.ndim}D."
            raise ParameterError(msg)
        length = len(self)
        if np.issubdtype(array.dtype, np.bool_):
            if len(array) != length:
                msg = (
                    f"Boolean selector has {len(array)} values but the spool "
                    f"has {length} patches; it must have one per patch."
                )
                raise ParameterError(msg)
        elif np.issubdtype(array.dtype, np.integer):
            # numpy bounds-checks after casting to the platform's index type,
            # which wraps a huge index into range on a 32 bit build.
            if array.size and (array.min() < -length or array.max() >= length):
                msg = f"Integer selector is out of bounds for {length} patches."
                raise IndexError(msg)
        else:
            msg = "Only bool or int dtypes are supported for spool array selection."
            raise ValueError(msg)
        return array

    # An int selects one patch; anything array-like selects a sub-spool.
    @overload
    def __getitem__(self, item: int) -> dc.Patch: ...

    @overload
    def __getitem__(self, item: slice | np.ndarray | pd.Series | list) -> Spool: ...

    def __getitem__(self, item) -> dc.Patch | Spool:
        """
        Return a patch (int index) or a new spool (anything else).

        A slice, an array, a pandas Series, or a list selects patches: with
        booleans, one per patch, True keeps; with integers, by position.
        Boolean masks built from `get_contents` line up with the spool.

        Notes
        -----
        A boolean Series is applied by position, and `get_contents` hands
        out a fresh positional index, so a mask must come from the contents
        of the spool it selects. A mask built from a differently ordered
        view of the same patches has a matching index and selects by its
        own positions rather than raising.
        """
        if isinstance(item, slice):
            # Ordinary windows use SQL ids; patch-local filters first resolve
            # which rows survive, without loading patch data.
            return self._new_from_catalog(self._catalog.window(item))
        if is_array(item) or isinstance(item, pd.Series | list):
            array = self._as_selector_array(item)
            return self._new_from_catalog(self._catalog.restrict(array))
        try:
            patch = self._handed_out(lambda: self._catalog.get_patch(int(item)))
            return self._maybe_enrich(patch)
        except MissingPatchError:
            # MissingPatchError subclasses IndexError for backwards
            # compatibility; it must never masquerade as out-of-bounds
            raise
        except IndexError:
            msg = f"index of [{item}] is out of bounds for spool."
            raise IndexError(msg) from None

    def __iter__(self) -> Iterator[dc.Patch]:
        """
        Iterate through the Patches in the spool.

        Notes
        -----
        Iteration may skip patches in certain cases (e.g., when coordinate
        mismatches occur as described in issue #583). Therefore, the number
        of patches yielded during iteration may differ from len(spool).
        """
        # The catalog snapshots the relation once and skips patches which
        # cannot be resolved (see #583).
        patches = iter(self._catalog)
        while True:
            # A patch at a time: a backend set for the reads of this spool
            # must not be in force while the caller holds a patch.
            try:
                patch = self._handed_out(patches.__next__)
            except StopIteration:
                return
            yield self._maybe_enrich(patch)

    def _handed_out(self, read: Callable[[], dc.Patch]) -> dc.Patch:
        """Return the patch `read` gets, on the backend this spool was set to."""
        backend = self._backend
        if backend is None:
            return read()
        with reading_onto(backend):
            patch = read()
        # Whatever the read made, or the spool held, as the backend's own.
        return patch._with_backend(backend)

    @property
    def backend(self) -> ArrayBackend | None:
        """
        Return the backend the spool was set to, or None if it was set to none.

        Examples
        --------
        >>> import dascore as dc
        >>> from dascore.backends import LazyBackend
        >>>
        >>> spool = dc.get_example_spool("random_das")
        >>> assert spool.backend is None
        >>> assert spool.set_backend("lazy").backend == LazyBackend()
        """
        return self._backend

    def set_backend(self, backend: str | ArrayBackend | None) -> Self:
        """
        Return a spool whose patches hold arrays a backend makes.

        Nothing is read or converted here. Each patch the new spool hands
        out, by indexing or iterating, holds an array of the backend. `load`
        reads every patch into memory, on the backend a lazy one computes
        on. A spool with no backend set hands out whatever its files'
        readers return.

        Parameters
        ----------
        backend
            An [`ArrayBackend`](`dascore.backends.ArrayBackend`), whose
            options are its own, or the name of a registered one with its
            default options: ``"numpy"`` for arrays in memory, the name
            another package registers for arrays on its library, and
            ``"lazy"`` for arrays which are not read until
            [`load`](`dascore.Patch.load`). ``"lazy"`` computes each chunk
            on NumPy, and ``"lazy[<name>]"`` names another backend to
            compute on. Operations on the
            patches run the kernels registered under the backend's name,
            where it has any. None unsets the backend.

        Raises
        ------
        ParameterError
            If the name is no registered backend, or its array library
            cannot be used.

        Examples
        --------
        >>> import dascore as dc
        >>> from dascore._lazy.array import LazyArray
        >>> from dascore.utils.downloader import fetch
        >>>
        >>> spool = dc.spool(fetch("example_dasdae_event_1.h5"))
        >>> lazy = spool.set_backend("lazy")
        >>> patch = lazy[0]
        >>> assert isinstance(patch.data, LazyArray)
        >>> # Operations wait until the data are asked for.
        >>> out = patch.abs().load()
        >>> assert out.equals(spool[0].abs())

        Notes
        -----
        [Lazy operations](`dascore/docs/notes/lazy_operations.qmd`) says
        what a lazy backend reads and when, what cannot be lazy, and how
        the `numpy_fallback` setting decides that.
        """
        if backend is not None:
            backend = get_backend(backend)
            # Refused here and not at the first patch, if it cannot be used.
            backend._check()
        new = self.__class__(self)
        new._backend = backend
        return new

    def load(self) -> Self:
        """
        Read every patch into memory and return a spool holding them.

        Before anything is read, the bytes the arrays take are added up
        from the spool's contents and compared with the memory available,
        so a spool which will not fit is refused rather than read part way.
        The figure is an estimate: a patch which states its sample count
        is counted exactly, one a selection trimmed or a plan assembled is
        counted from its coordinate ranges, and one whose size cannot be
        told counts nothing. Patches already in memory count nothing
        either. Telling what is available needs ``psutil``, which is not a
        dependency; without it the read goes ahead unchecked.

        The loaded patches come back in a new spool, since a spool never
        changes under its holder; the attached inventory comes along, with
        any enrichment already applied to the patches.

        Raises
        ------
        InsufficientMemoryError
            When the arrays need more memory than is available.
            [`select`](`dascore.core.spool.Spool.select`) a part of the
            spool and load that, or iterate the spool and keep only what
            each patch yields.

        Examples
        --------
        >>> import dascore as dc
        >>> spool = dc.get_example_spool("random_das")
        >>> loaded = spool.load()
        >>> assert len(loaded) == len(spool)
        """
        live = self._catalog.resolver.live_entries()
        lazy = {path for path, patch in live.items() if _is_lazy(patch.data)}
        needed = _bytes_to_load(self._df, lazy)
        available = available_memory()
        if available is not None and needed > available:
            msg = (
                f"Loading this spool needs about {format_bytes(needed)} of memory "
                f"but {format_bytes(available)} is available. Load a selection, "
                "or iterate the spool and keep only what each patch yields."
            )
            raise InsufficientMemoryError(msg)
        from dascore.io._index.catalog import _patch_path  # noqa: PLC0415

        # Reading everything is what was asked for, so nothing is read
        # lazily first: a lazy backend's patches are read onto the backend
        # it computes on.
        reader = self
        if isinstance(self._backend, LazyBackend):
            reader = self.set_backend(self._backend.compute)
        patches, seen = [], set()
        for patch in reader:
            patch = _loaded(patch)
            # A spool of patches holds each instance once, and a row
            # presented twice (an explicit window given twice, say) gives
            # one instance twice; a fresh instance of it keeps the position.
            key = _patch_path(patch)
            patches.append(patch.new() if key in seen else patch)
            seen.add(key)
        new = self.__class__(patches)
        new._inventory = self._inventory
        new._on_unresolved = self._on_unresolved
        return new

    def iterate(self, *, max_in_flight: int = 2) -> Generator[dc.Patch, None, None]:
        """
        Yield patches in order while a background thread loads ahead.

        Parameters
        ----------
        max_in_flight
            Maximum number of upcoming patches being loaded or buffered.
            The patch already yielded to the caller is additional. Set to
            zero to iterate in the calling thread without prefetching.

        Notes
        -----
        Loading starts when iteration begins. Selection, chunking, inventory
        enrichment, and skipping unresolvable patches follow ordinary spool
        iteration. The loading thread uses the DASCore configuration active
        when this method was called. Ordinary ``for patch in spool`` stays
        synchronous. A positive window requires thread support; on WebAssembly,
        use ordinary iteration or explicitly set ``max_in_flight=0``. A zero
        window uses the configuration active when each patch is consumed,
        just like ordinary iteration. Threaded
        directory iteration requires a serialized SQLite build
        (``sqlite3.threadsafety == 3``).

        The limit counts patches, not bytes, and does not include patches the
        caller retains. Close the iterator when stopping early: pending reads
        are cancelled and any running read finishes before its thread exits.

        Examples
        --------
        >>> from contextlib import closing
        >>> import dascore as dc
        >>> spool = dc.get_example_spool()
        >>> with closing(spool.iterate(max_in_flight=2)) as patches:
        ...     for patch in patches:
        ...         result = patch.abs()
        """
        if (
            isinstance(max_in_flight, bool)
            or not isinstance(max_in_flight, numbers.Integral)
            or max_in_flight < 0
        ):
            msg = "max_in_flight must be a non-negative integer."
            raise ParameterError(msg)
        return _prefetch(self, int(max_in_flight))

    def __add__(self, other) -> Spool:
        """
        Combine two spools into one containing the patches of both.

        The result is a lazy spool over the union of both spools'
        metadata: file-backed patches stay unloaded, in-memory patches
        are shared (not copied), and the same source appearing in both
        spools keeps a single entry. Selections on the inputs carry over
        by row membership. An attached inventory, and any enrichment set
        up from it, is spool-wide state: the union carries whichever
        operand has one and applies it to every patch it yields, as
        attaching and enriching the union would; two different ones raise.
        So is the backend set by `set_backend`: the union is on the first
        one its operands were set to, and backends which make arrays of
        different array libraries raise.

        Examples
        --------
        >>> import dascore as dc
        >>> sp1 = dc.get_example_spool("random_das")
        >>> sp2 = dc.get_example_spool("diverse_das")
        >>> combined = sp1 + sp2
        >>> assert len(combined) == len(sp1) + len(sp2)
        """
        if not isinstance(other, Spool):
            return NotImplemented
        return Spool._union([self, other])

    @staticmethod
    def _union(spools: Sequence[Spool]) -> Spool:
        """Combine spools as `+` does, in a single catalog union."""
        from dascore.io._index.catalog import PatchCatalog  # noqa: PLC0415

        union = PatchCatalog.union([x._as_union_member() for x in spools])
        new = Spool()
        new._catalog = union
        # The backend the patches are handed out on is the spools' own.
        # A spool with none set takes the other's, so spools gathered onto
        # an empty one keep theirs.
        backends: list[ArrayBackend] = []
        for backend in (x._backend for x in spools):
            if backend is not None and backend not in backends:
                backends.append(backend)
        # Arrays of one library, counting a lazy backend as the one it computes
        # on: the union is on the first backend, whose kernels its patches run.
        inner = [x.compute if isinstance(x, LazyBackend) else x for x in backends]
        kinds = sorted({x._native for x in inner})
        if len(kinds) > 1:
            msg = (
                "Spools whose backends make arrays of different array "
                f"libraries cannot be added: {', '.join(kinds)}. Set them to "
                "one backend first."
            )
            raise ParameterError(msg)
        new._backend = backends[0] if backends else None
        # An attached inventory is part of what a spool yields, so it must
        # survive the union; two different ones have no combined answer.
        new._inventory, enrichment = combine_inventories(*spools)
        if enrichment is not None:
            new._enrich_kwargs, new._on_unresolved = enrichment
        return new

    # --- selection and presentation specs -------------------------------

    def select(
        self,
        *,
        _attrs: namespace_select_type = None,
        _coords: namespace_select_type = None,
        samples: bool = False,
        relative: bool = False,
        **kwargs,
    ) -> Self:
        """
        Sub-select parts of the spool.

        Can be used to specify dimension ranges, or glob matches on
        string attributes, read as SQLite's GLOB reads them. Bare keyword
        names resolve against attributes first, then coordinates; unknown
        names raise, unless the spool was made without patches; a folder's
        raises still, as it may get some.
        ``source_path`` selects like a string attribute,
        matched against the ``source_path`` column of ``get_contents()``
        (relative to the directory for a directory spool, normalised for
        other spools); check that column for the exact spelling.

        Parameters
        ----------
        _attrs
            Attribute selections: a dict of ``name -> selector`` (the
            general form — required when a name cannot be a Python
            keyword) or a name/collection of names tagging bare kwargs
            as attributes (disambiguates names shared with coordinates).
        _coords
            Coordinate selections; same forms as ``_attrs``, validating
            names as coordinates only.
        samples
            If True, selections are coordinate-only and given in sample
            indices; they never exclude patches, but are applied to each
            patch as it loads.
        relative
            If True, coordinate range bounds are relative to each patch:
            positive from its start, negative from its end. Bounds keep
            their lower/upper order; crossed bounds select nothing.
            Patches without the selected coordinate or whose resolved
            window is empty are excluded using the indexed coordinate
            envelopes. Exact sample selection occurs when a patch loads.
        **kwargs
            Specifies query. A coordinate accepts one ``(start, stop)`` range
            or an ``(n, 2)`` array of absolute ranges, in the forms
            [Spool Chunking](`dascore/docs/notes/spool_chunking.qmd`)
            lists; row ``i`` of each array forms one box. Rows select
            independently in input order, each row's pieces in the spool's
            order, so overlaps and duplicates return separate pieces;
            [`Spool.cut`](`dascore.Spool.cut`) joins each row's pieces.
            For many windows of a merged spool, `cut` is the fast way (it says
            how windows are given): `select` puts the merge together anew for
            each window it loads.
            Array ranges do not support ``samples=True`` or
            ``relative=True``. Attribute selectors retain their usual meaning.
            A text coordinate takes a label, a list, set or array of labels,
            a glob, or a compiled pattern, as `Patch.select` does. A patch
            holding several labels, none of them selected, may count in the
            spool and load empty.

        Notes
        -----
        With an inventory attached, a patch that no single inventory context
        describes does not match a name the inventory answers for: one
        straddling an acquisition or optical-path change, reaching outside
        every optical-path epoch, with no physical time to resolve at, or not
        described at all. A straddler's parts could answer differently and
        the others have no answer, and selection judges whole patches, so
        such patches are dropped with one warning per call counting them.
        [`conform_to_inventory`](`dascore.core.spool.Spool.conform_to_inventory`)
        splits patches at optical-path changes first, so the described parts
        can be selected; a patch spanning an acquisition change must instead
        be split by time. Patches that resolve but do not match drop silently.

        Examples
        --------
        >>> import dascore as dc
        >>> spool = dc.get_example_spool("diverse_das")
        >>> # subselect data in a particular time range
        >>> time = ('2020-01-03', '2020-01-03T00:00:10')
        >>> time_spool = spool.select(time=time)
        >>> # subselect based on matching tag parameter
        >>> tag_spool = spool.select(tag='some*')
        >>> import numpy as np
        >>> ranges = np.array([[0, 10], [20, 30]])
        >>> pieces = spool.select(distance=ranges)
        >>> # one box per row on two dimensions; row two's time end is open
        >>> boxes = spool.select(distance=ranges, time=[time, [time[0], None]])
        """
        out, unjudged = self._resolving(_coords, kwargs)._select_counted(
            _attrs=_attrs,
            _coords=_coords,
            samples=samples,
            relative=relative,
            **kwargs,
        )
        report_unjudged(unjudged)
        return out

    def _resolving(self, _coords, kwargs) -> Self:
        """
        The spool, stating exactly the riders a selection needs.

        A selection keeps patches by the labels of a rider it bounds, so
        those some row states unknown are read first. Only a cut (a
        selection or a plan) leaves one unknown.
        """
        catalog = self._catalog
        # a bare name is an attribute's first, as the selection resolves it
        tagged, attrs = selector_spec_names(_coords), catalog.backend.attr_names()
        bounds = {k: v for k, v in kwargs.items() if k in tagged or k not in attrs}
        if isinstance(_coords, Mapping):
            bounds |= {str(k): v for k, v in _coords.items()}
        riders = catalog.backend.associated_coord_names()
        names = {
            k
            for k, v in bounds.items()
            if k in riders and v is not None and v is not ... and not _fully_open(v)
        }
        plans = names and getattr(catalog.resolver, "plan_entries", dict)()
        if not plans:  # labels cut each patch as it loads
            names = {x for x in names if as_labels(bounds[x]) is None}
        if not (names and (catalog.residuals or plans)):
            return self
        unknown = names & set(self.unresolved_coords)
        return self._stating(sorted(unknown), filled=True) if unknown else self

    def _select_counted(
        self,
        *,
        _attrs: namespace_select_type = None,
        _coords: namespace_select_type = None,
        samples: bool = False,
        relative: bool = False,
        **kwargs,
    ) -> tuple[Self, int]:
        """
        Select as `select` does, and count the patches dropped for having
        no single inventory context, so a caller warns once for them all.
        """
        # Explicit windows are independent requests, so they need separate
        # plan outputs even when they name the same source samples.
        raw = dict(kwargs)
        if isinstance(_coords, Mapping):
            raw.update({str(k): v for k, v in _coords.items()})
        coord_names = self._catalog.backend.coord_names()
        attr_names = self._catalog.backend.attr_names()
        tagged = selector_spec_names(_coords)
        # Avoid classifying ordinary selectors before the uncommon window path.
        possible = any(
            (name in tagged or (name in coord_names and name not in attr_names))
            and looks_explicit(value)
            and (not isinstance(value, list | tuple) or bool(value))
            for name, value in raw.items()
        )
        explicit = {}
        if possible:
            query = self._classify_query(_attrs, _coords, kwargs)
            _, coords = resolve_selector_namespaces(
                query.known_attrs | query.selectable,
                query.known_coords,
                _attrs=_attrs,
                _coords=query.coords,
                kwargs=query.kwargs,
            )
            coords = {k: v for k, v in coords.items() if as_labels(v) is None}
            explicit = explicit_windows(coords)
        if explicit:
            if samples or relative:
                msg = "Explicit ranges require samples=False and relative=False."
                raise ParameterError(msg)
            from dascore.io._index.explicit import (  # noqa: PLC0415
                ExplicitSelectCatalog,
            )

            other_coords = drop_selector_names(_coords, set(explicit))
            other_kwargs = {k: v for k, v in kwargs.items() if k not in explicit}
            base, unjudged = self._select_counted(
                _attrs=_attrs,
                _coords=other_coords,
                samples=False,
                relative=False,
                **other_kwargs,
            )
            base = base._with_labels_cut()
            explicit_catalog = ExplicitSelectCatalog(base._catalog, explicit)
            return base._new_from_catalog(explicit_catalog), unjudged
        if self._inventory is None:
            catalog = self._catalog.select(
                _attrs=_attrs,
                _coords=_coords,
                samples=samples,
                relative=relative,
                **kwargs,
            )
            return self._new_from_catalog(catalog), 0
        query = self._classify_query(_attrs, _coords, kwargs)
        channels = stated_channels(query.channels)
        partial = self._partly_stated_coords(_attrs, query)
        # Neither keyword has anything to mean about a value the fiber
        # states: it has no sample numbering of its own -- the channels it
        # describes are the patch's -- and no endpoints to be relative to,
        # since what it says varies from one acquisition to the next.
        # Ignoring either quietly would answer a question nobody asked.
        # Judged against the selectors which actually select something: a
        # bare `...` names a fiber coordinate without asking anything of
        # it, so it must not veto a flag the rest of the query needs.
        for flag, label in ((samples, "samples"), (relative, "relative")):
            if not ((channels or partial) and flag):
                continue
            msg = (
                f"{sorted({**channels, **partial})} name coordinates the inventory "
                f"defines along the fiber, which {label}=True cannot describe: it "
                "asks about the patch's own axis, and these say what is "
                "attached to each channel of it."
            )
            raise InvalidSpoolQueryError(msg)
        _coords = drop_selector_names(query.coords, partial)
        kwargs = {k: v for k, v in query.kwargs.items() if k not in partial}
        attr_query: dict = {}
        # A name the attached inventory could contribute is evaluated per
        # row rather than pushed into SQL: the index states it for some
        # rows and the inventory only fills in the others. samples=True
        # selections are coordinate-only, so an attr among them is an
        # error the index states better than this can.
        if not samples and query.requested & query.selectable:
            attrs, coords = resolve_selector_namespaces(
                query.known_attrs | query.selectable,
                query.known_coords,
                _attrs=_attrs,
                _coords=_coords,
                kwargs=kwargs,
            )
            for name in list(attrs):
                if name not in query.selectable:
                    continue
                value = attrs.pop(name)
                # A bare None or ... selects everything, here as everywhere.
                if value is not None and value is not Ellipsis:
                    attr_query[name] = value
            _attrs, _coords, kwargs = attrs, coords, {}
        catalog = self._catalog.select(
            _attrs=_attrs,
            _coords=_coords,
            samples=samples,
            relative=relative,
            **kwargs,
        )
        out = self._new_from_catalog(catalog)
        # Patches no single inventory context describes cannot be judged,
        # so they are left out; one warning per call counts them.
        unjudged = 0
        if attr_query:
            out, unjudged = out._select_from_inventory(attr_query)
        for name, value in partial.items():
            out, more = out._select_partly_stated(name, value)
            unjudged += more
        if channels:
            out, more = out._select_channels(channels)
            unjudged += more
        return out, unjudged

    def unselect(
        self,
        *,
        _attrs: namespace_select_type = None,
        _coords: namespace_select_type = None,
        samples: bool = False,
        relative: bool = False,
        **kwargs,
    ) -> Self:
        """
        Return the spool without the patches a selection would keep.

        Keywords have the same meaning as in ``select``, but matched content is
        removed. Patch-coordinate selectors are refused because their complement may
        split patches. Inventory coordinates along the fiber are accepted and may
        split patches into unmatched channel ranges. Calling without selectors, or
        with only no-op selectors (``None``, ``...``), raises.

        Parameters
        ----------
        _attrs
            Attribute selections, in the forms
            [`select`](`dascore.core.spool.Spool.select`) accepts.
        _coords
            The patches' own coordinates only to say they are refused; a
            coordinate an attached inventory defines along the fiber is
            accepted and chooses channels. See above.
        samples, relative
            Not supported; True raises.
        **kwargs
            The selection whose matches are removed.

        Examples
        --------
        >>> import dascore as dc
        >>> spool = dc.get_example_spool("diverse_das")
        >>> # everything except the patches tagged 'some_tag'
        >>> rest = spool.unselect(tag='some_tag')
        >>> assert len(rest) + len(spool.select(tag='some_tag')) == len(spool)
        """
        if samples or relative:
            msg = "Spool.unselect does not support samples or relative selections."
            raise ParameterError(msg)
        query = self._classify_query(_attrs, _coords, kwargs)
        attrs, coords = resolve_selector_namespaces(
            query.known_attrs | query.selectable,
            query.known_coords,
            _attrs=_attrs,
            _coords=query.coords,
            kwargs=query.kwargs,
        )
        if coords:
            msg = (
                f"{sorted(coords)} name coordinates of the patches "
                "themselves, which unselect cannot take: removing a range "
                "or labels means cutting every patch into the pieces left "
                "rather than choosing between patches. Select what "
                "to keep instead, or use Patch.unselect on each patch. The "
                "coordinates an inventory defines along the fiber are "
                "different -- removing one of those chooses channels."
            )
            raise InvalidSpoolQueryError(msg)
        # A no-op selector selects everything, so its complement is an
        # empty spool -- and "remove nothing" reads just as naturally.
        stated = {k: v for k, v in attrs.items() if v is not None and v is not Ellipsis}
        if not stated and not stated_channels(query.channels):
            msg = (
                "unselect needs something to remove; "
                f"{sorted(query.requested) or 'nothing'} names no selection. "
                "Naming nothing could mean the whole spool (the complement "
                "of selecting all of it) or none of it, so it says neither."
            )
            raise ParameterError(msg)
        # The complement is taken against select itself rather than by
        # negating each predicate, so the two can never drift apart.
        matched, unjudged = (
            (self, 0) if not stated else self._select_counted(_attrs=stated)
        )
        if not query.channels:
            report_unjudged(unjudged)
            return self._restrict_to_rows(matched._catalog.ordered_rows(), keep=False)
        # With both, the complement is still one set: a patch keeps every
        # channel unless the attrs matched it, and the channels the fiber
        # query did not match when they did. Complementing the two halves
        # apart would drop a patch the whole selection never held.
        out, more = self._select_channels(
            stated_channels(query.channels),
            complement=True,
            applies_to=matched._catalog.ordered_rows(),
        )
        report_unjudged(unjudged + more)
        return out

    def _classify_query(self, _attrs, _coords, kwargs) -> _InventoryQuery:
        """
        Split what a selection call names between the index and the inventory.

        Whether an inventory has anything to say here is settled without
        reading one: the observing-system facts are the models' own, the
        same for every inventory, and a name the index already carries
        keeps the index's meaning even where an inventory could also
        place it on the fiber. So a query about what the index already
        knows leaves a lazily attached inventory unread, and one naming
        anything else is asking a question only the inventory can answer.
        """
        requested = requested_selector_names(_attrs, _coords, kwargs)
        backend = self._catalog.backend
        known_attrs = set(backend.attr_names()) | SOURCE_ATTRS
        known_coords = set(backend.coord_names())
        nameless = known_attrs == SOURCE_ATTRS and not known_coords
        if nameless and not (len(self) or self._catalog.grows):
            # no patches, so any name may be one
            known_attrs, known_coords = known_attrs | requested, set(requested)
        channels: dict = {}
        selectable: set = set()
        if self._inventory is not None:
            # A name the index already uses for a coordinate keeps its
            # meaning; bare names resolve to attrs first, and an inventory
            # must not quietly move one out of the namespace it has always
            # been in.
            selectable = set(_SYSTEM_FACT_NAMES) - known_coords
            outside = (requested - known_attrs - known_coords - selectable) | (
                selector_spec_names(_coords) - known_coords
            )
            if outside:
                # `selectable` rather than the inventory's own attr names,
                # which are the same set: one spelling of what an inventory
                # could state keeps this from deciding to read on one rule
                # and then reading under another.
                channels = self._channel_selectors(
                    requested,
                    known_attrs | known_coords | selectable,
                    known_coords,
                    _coords,
                    kwargs,
                )
        return _InventoryQuery(
            channels,
            selectable,
            known_attrs,
            known_coords,
            requested,
            drop_selector_names(_coords, channels),
            {k: v for k, v in kwargs.items() if k not in channels},
        )

    def _partly_stated_coords(self, _attrs, query: _InventoryQuery) -> dict:
        """
        Return the coordinate selectors some rows cannot answer themselves.

        These name a coordinate the index knows, so `_classify_query`
        leaves them to SQL, but which some rows do not hold and the
        attached inventory defines along the fiber. SQL would drop those
        rows, while enrichment gives them the inventory's projection.
        A no-op selector selects everything either way and is left alone.
        """
        _, coords = resolve_selector_namespaces(
            query.known_attrs | query.selectable,
            query.known_coords,
            _attrs=_attrs,
            _coords=query.coords,
            kwargs=query.kwargs,
        )
        backend = self._catalog.backend
        # Asked of the whole index first, so the usual coordinate every
        # patch holds neither realizes the view nor reads the inventory.
        asked = {
            name: value
            for name, value in stated_channels(coords).items()
            if value is not None and not backend.coord_held_everywhere(name)
        }
        if not asked:
            return {}
        ids = self._catalog.ordered_rows()
        asked = {
            name: value
            for name, value in asked.items()
            if backend.coord_unstated_ids(name, ids)
        }
        if not asked:
            return {}
        names = set(self._resolved_inventory().get_names().coords)
        return {name: value for name, value in asked.items() if name in names}

    def _select_partly_stated(self, name: str, value) -> tuple[Self, int]:
        """
        Select on a coordinate some rows hold and the inventory defines.

        A row holding it is judged by its own values, which enrichment
        never overwrites; any other row by the inventory's projection,
        exactly as when no row holds it at all. Returns the spool and the
        count of unjudged patches, as `_select_channels` does.
        """
        catalog = self._catalog
        ids = np.asarray(catalog.ordered_rows(), dtype=np.int64)
        lacking = np.isin(ids, list(catalog.backend.coord_unstated_ids(name, ids)))
        if lacking.all():
            # No row holds it -- a view can drop every row which did --
            # so there is nothing for the index to judge.
            return self._select_channels({name: value})
        if catalog.number_ranges({name: value}) and catalog.backend.is_text(name):
            # Text holds no number, so only the inventory can answer.
            held = self._restrict_to_rows(ids[lacking])
            return held._select_channels({name: value})
        matched = np.isin(ids, catalog.select(_coords={name: value}).ordered_rows())
        # The trim leaves the rows lacking the coordinate untouched on load.
        trimmed = catalog.trim({name: value}).restrict(matched | lacking, ids=ids)
        out = self._new_from_catalog(trimmed)
        return out._select_channels({name: value}, applies_to=ids[lacking])

    def _channel_selectors(
        self, requested, known, known_coords, _coords, kwargs
    ) -> dict:
        """
        Return the selectors naming coordinates the inventory runs along
        the fiber.

        A name which is also an attr resolves to the attr, as bare names
        always do, so only one the caller put in `_coords` is read as the
        coordinate — a label group may share an acquisition field's
        name, and selecting on the field must keep working. A name the
        index already uses for a coordinate keeps that meaning outright:
        `distance` is the patch's own axis whether or not an inventory
        could also place it on the fiber, and an inventory must not
        quietly move a name out of the namespace it has always been in.
        """
        coord_names = self._resolved_inventory().get_names().coords
        coords = set(coord_names) - known_coords
        candidates = (requested - known) | (selector_spec_names(_coords) & coords)
        wanted = candidates & coords
        if not wanted:
            return {}
        # The tag form of `_coords` designates bare kwargs, so the selector
        # is among them; only the mapping form carries one itself.
        mapped = _coords if isinstance(_coords, Mapping) else {}
        stated = {**mapped, **kwargs}
        if named := sorted(wanted - set(stated)):
            msg = (
                f"{named} name coordinates the attached inventory defines "
                "along the fiber. They are selected as ordinary keywords or "
                "through _coords, not through _attrs, since they describe "
                "channels rather than whole patches."
            )
            raise InvalidSpoolQueryError(msg)
        # Sorted so a query built from a set does not order itself by hash:
        # the masks are combined with AND either way, but which selector a
        # message complains about first should not move between runs.
        return {name: stated[name] for name in sorted(wanted)}

    def _select_channels(self, query: dict, *, complement=False, applies_to=None):
        """
        Trim each patch to the channels the inventory says match.

        Where the matching region is disjoint along the fiber — a track
        which passes in and out of the selection, or an uncovered zone in
        the middle of a path — the patch is subdivided so each contiguous
        run becomes its own patch. Selection therefore changes both the
        shape and the number of patches, which is why it builds a plan
        rather than filtering rows.

        Parameters
        ----------
        query
            The channel-level selectors, by inventory name.
        complement
            Keep the channels the query does *not* match. The mask is one
            dimensional, so unlike a patch's rectangle its complement is
            exactly expressible.
        applies_to
            The rows the query judges; any other row keeps every channel.
            `unselect` uses it to leave a patch its attrs never matched
            whole, which is what makes the two halves one complement.

        Returns
        -------
        The selected spool, and how many judged patches had no single
        inventory context to be judged by.
        """
        source_rows, working = self._plan_frames()
        if not len(working):
            return self, 0
        contexts = self._plan_contexts(working)
        rows = working["_patch_row"].to_numpy()
        judged = np.ones(len(rows), dtype=bool)
        unjudged = unjudged_rows(contexts, along_fiber=True)
        if applies_to is not None:
            # A row the attrs did not match is a row the selection never
            # held, so it is left unjudged rather than judged and kept.
            judged = np.isin(rows, np.asarray(applies_to))
            contexts[~judged] = None
            unjudged &= judged
        count = int(unjudged.sum())
        name, pieces, reasons = resolve_channel_pieces(
            self._resolved_inventory(),
            contexts,
            working,
            query,
            complement=complement,
        )
        refuse_rows(source_rows, reasons, UNPLACEABLE)
        if name is None:
            # No judged row has a fiber to be judged along, so the query
            # matched none of them: only the unjudged rows, or the whole
            # spool complemented.
            out = self if complement else self._restrict_to_rows(rows[~judged])
            return out, count
        bounds = list(zip(working[f"{name}_min"], working[f"{name}_max"], strict=True))
        # An unjudged row keeps every channel whichever half is kept.
        pieces = [
            row if keep else [pair]
            for row, keep, pair in zip(pieces, judged, bounds, strict=True)
        ]
        whole = [
            len(row) == 1 and tuple(row[0]) == pair
            for row, pair in zip(pieces, bounds, strict=True)
        ]
        if all(whole):  # every patch kept entire: nothing to plan
            return self, count
        if all(keep or not row for keep, row in zip(whole, pieces, strict=True)):
            # Every patch is kept whole or dropped, so this is a filter and
            # the relation it presents need not be rebuilt.
            kept = rows[[bool(x) for x in pieces]]
            return self._restrict_to_rows(kept), count
        return self._subdivided(source_rows, working, pieces, name), count

    def _select_from_inventory(self, query: dict) -> tuple[Self, int]:
        """
        Keep rows whose effective inventory-backed values match.

        Explicit row values take precedence unless pending enrichment would replace
        or clear them. Otherwise values are resolved once per inventory epoch. Rows
        unresolved by the inventory do not match. Selection uses the same projection
        and conflict rules as extraction. Also returns how many rows went
        unmatched only because the inventory had to answer for them and could
        not; a row another name already ruled out is not counted.
        """
        ids = np.asarray(self._catalog.ordered_rows(), dtype=np.int64)
        if not len(ids):
            return self, 0
        backend = self._catalog.backend
        known = set(backend.attr_names())
        contexts = None
        mask = np.ones(len(ids), dtype=bool)
        # A row counts as unjudged when some name needed the inventory and
        # found no context, unless another name already ruled it out; that
        # is an ordinary miss.
        unjudged = np.zeros(len(ids), dtype=bool)
        missed = np.zeros(len(ids), dtype=bool)
        # How pending enrichment rewrites a stated header, if at all; the
        # `raise` policy refuses rather than rewrites, and `keep_first`
        # leaves the header standing.
        pending = self._enrich_kwargs or {}
        conflict = pending.get("conflict")
        rewritten = frozenset()
        if conflict is not None and conflict not in ("raise", "keep_first"):
            rewritten = enriched_attr_names(pending["attrs"])
        for name, selector in query.items():
            # Which rows state the name is asked of the index rather than
            # read off the relation, so a spool whose headers state it
            # everywhere is realized only when enrichment will rewrite it.
            stated = np.isin(ids, list(backend.attr_stated_ids(name, patch_rows=ids)))
            # A name no patch states is asked about rather than tried: the
            # index rejects it and the inventory answers for every row, and
            # catching that rejection would catch a malformed selector with
            # it. SQL never matches a row which states nothing, so this is
            # the verdict for the stated rows and False everywhere else.
            index_ids = (
                np.asarray(
                    self._catalog.select(_attrs={name: selector}).ordered_rows(),
                    dtype=np.int64,
                )
                if name in known
                else np.empty(0, dtype=np.int64)
            )
            matched = np.isin(ids, index_ids)
            asked = np.zeros(len(ids), dtype=bool)
            # A stated row is resolved too when enrichment will rewrite it.
            rewriting = name in rewritten
            if not stated.all() or rewriting:
                if contexts is None:
                    contexts = self._row_contexts(ids)
                # A stated row keeps its header where the inventory is silent.
                asked = ~stated & unjudged_rows(contexts)
                answers = get_attr_values(self._resolved_inventory(), contexts, name)
                matched = effective_matches(
                    stated,
                    matched,
                    answers,
                    match_resolved(answers, name, selector, backend.attr_units(name)),
                    self._row_headers(ids, name) if rewriting else None,
                    conflict if rewriting else None,
                )
            mask &= matched
            unjudged |= asked
            missed |= ~matched & ~asked
        out = self._new_from_catalog(self._catalog.restrict(mask, ids=ids))
        return out, int((unjudged & ~missed).sum())

    def _row_contexts(self, ids) -> np.ndarray:
        """
        Resolve each presented row to its inventory context, or to None.

        This is where the relation is realized, which is why it is only
        reached for a name some row leaves unstated or pending enrichment
        will rewrite. Rows resolve as extraction will, so pending
        enrichment's own `acquisition_key` and `time` each stand in where
        a row has none of its own.
        """
        df = self._df
        columns = resolution_columns(df, self._enrich_kwargs)
        if columns is None:
            return np.full(len(ids), None, dtype=object)
        return self._aligned(
            ids, df, resolve_contexts(self._resolved_inventory(), *columns)
        )

    def _row_headers(self, ids, name: str) -> np.ndarray:
        """Each presented row's own value of a name, or None where unstated."""
        df = self._df
        values = (
            df[name].to_numpy(dtype=object)
            if name in df.columns
            else np.full(len(df), None, dtype=object)
        )
        return self._aligned(ids, df, values)

    @staticmethod
    def _aligned(ids, df, values) -> np.ndarray:
        """
        Order per-relation-row values by the presented ids.

        Aligned by id rather than by position: the relation is realized
        by a route of its own and need not present every row the id list
        does, and a row it leaves out is one nothing was resolved for.
        """
        by_id = dict(zip(df["_patch_row"].to_numpy(), values, strict=True))
        out = np.full(len(ids), None, dtype=object)
        for position, patch_row in enumerate(ids):
            out[position] = by_id.get(patch_row)
        return out

    @compose_docstring(experimental=experimental_note)
    def attach_inventory(self, inventory=None) -> Self:
        """
        Attach a DASDAE inventory to this spool.

        {experimental}

        Attaching is lazy and does not modify yielded patches. It replaces any
        previous inventory and clears configured enrichment; call ``enrich`` to copy
        inventory metadata onto extracted patches.

        Parameters
        ----------
        inventory
            The inventory to carry: an `Inventory`, or the path of one
            (an authoring directory or a serialized file), which is read
            at the first question rather than now. None means the one
            the spool's own directory carries, read again.

        Examples
        --------
        >>> import dascore as dc
        >>> from dascore.examples import inventory_patch_pair
        >>>
        >>> patch, inventory = inventory_patch_pair()
        >>> spool = dc.spool(patch).attach_inventory(inventory)
        >>> assert "gauge_length" not in dict(spool[0].attrs)
        >>> assert spool.enrich()[0].attrs.gauge_length == 10.0

        Notes
        -----
        Attaching promises nothing about the spool matching the
        inventory;
        [`conform_to_inventory`](`dascore.core.spool.Spool.conform_to_inventory`)
        is what makes it so. Once attached, the coordinates the
        inventory defines along the fiber become selectable, and
        [`expand_by`](`dascore.core.spool.Spool.expand_by`) can expand the
        spool by the values of one.

        A spool opened on a directory which carries an inventory under
        the name `.inventory` starts out attached to it, so this is
        needed there only to attach a different one — or, with no
        argument, to read that one again after editing it. An inventory
        is read once and held, since it is an input rather than a cache;
        re-reading it is a thing the program says, not something which
        happens behind it.
        """
        if inventory is None:
            inventory = self._blessed_inventory(demanded=True)
        elif isinstance(inventory, str | os.PathLike):
            path = Path(inventory)
            # Eager, though the read is not: a path which is not there is
            # the caller's own mistake, and saying so later would blame
            # whichever call first happened to ask a question.
            if not path.exists():
                msg = f"No inventory at {path}."
                raise InvalidInventoryError(msg)
            inventory = InventoryRef(path)
        elif not isinstance(inventory, Inventory):
            msg = (
                "attach_inventory needs an Inventory or the path of one, "
                f"got {type(inventory)}."
            )
            raise ParameterError(msg)
        new = self.__class__(self)
        new._inventory = inventory
        new._enrich_kwargs = None
        return new

    def _blessed_inventory(self, demanded: bool = False):
        """
        A reference to the inventory this spool's directory carries.

        Whether one is there is settled now, by a stat; which form it
        takes and whether it can be read wait until something asks. When
        `demanded`, having none is an error rather than an answer, since
        the caller asked for that one in particular.
        """
        path = self.spool_path
        on_directory = path is not None and path.is_dir()
        if on_directory and carries_inventory(path):
            return InventoryRef(path, blessed=True)
        if not demanded:
            return None
        where = (
            f"{path} holds nothing named {BLESSED_NAME}"
            if on_directory
            else "this spool was not opened on a directory which could hold one"
        )
        msg = (
            f"This spool carries no inventory of its own: {where}. Pass the "
            "inventory to attach, or the path of one."
        )
        raise InvalidInventoryError(msg)

    @compose_docstring(experimental=experimental_note)
    def remove_inventory(self) -> Self:
        """
        Return a spool carrying no inventory.

        {experimental}

        Any enrichment set up by [`Spool.enrich`](`dascore.core.spool.Spool.enrich`)
        goes with it, since there is nothing left to enrich from. A spool
        with no inventory is returned unchanged in substance; as everywhere
        else, the original spool is left alone.

        Removal sticks, including on a spool which found its inventory in
        its own directory: the slot is filled when the spool is opened
        and nothing fills it again.

        Examples
        --------
        >>> import dascore as dc
        >>> from dascore.examples import inventory_patch_pair
        >>>
        >>> patch, inventory = inventory_patch_pair()
        >>> spool = dc.spool(patch).attach_inventory(inventory).enrich()
        >>> plain = spool.remove_inventory()
        >>> assert "gauge_length" not in dict(plain[0].attrs)
        >>> assert spool[0].attrs.gauge_length == 10.0  # the original stands
        """
        new = self.__class__(self)
        new._inventory = None
        new._enrich_kwargs = None
        return new

    @compose_docstring(
        attrs_desc=enrich_attrs_description,
        coords_desc=enrich_coords_description,
        on_missing_desc=enrich_on_missing_description,
        conflict_desc=enrich_conflict_description,
        experimental=experimental_note,
    )
    def enrich(
        self,
        inventory: Inventory | str | os.PathLike | None = None,
        *,
        attrs: bool | tuple[str, ...] = True,
        coords: bool | tuple[str, ...] = True,
        acquisition_key: str | None = None,
        time=None,
        on_missing: ON_MISSING = "raise",
        conflict: ENRICH_CONFLICT = "raise",
        on_unresolved: WARN_LEVELS = "warn",
    ) -> Self:
        """
        Enrich each patch this spool yields from an inventory.

        {experimental}

        Enrichment runs lazily as patches are extracted and survives subsequent
        spool operations. It never removes patches: ``on_unresolved`` controls
        warnings or errors for unresolved patches. Use ``conform_to_inventory``
        to restrict membership.

        The arguments other than ``inventory`` and ``on_unresolved`` are
        passed to [`Patch.enrich`](`dascore.proc.inventory.enrich`) for
        each extracted patch. The policies, a None `attrs` or `coords`,
        and the shape of `acquisition_key` are checked now; everything
        else is checked as each patch is extracted. Calling `enrich` again
        replaces these arguments rather than adding to them.

        Parameters
        ----------
        inventory
            The inventory to enrich from, or its path, which is attached
            with [`attach_inventory`](`dascore.core.spool.Spool.attach_inventory`).
            None uses the inventory already attached and raises if there
            is none.
        {attrs_desc}
        {coords_desc}
        acquisition_key
            The inventory identity to resolve, for patches which do not
            carry one. Given both, each patch and this argument must agree.
        time
            The instant to resolve at, for patches whose time axis is not
            physical. A patch with a real time coordinate resolves at its
            own time and passing this raises.
        {on_missing_desc}
        {conflict_desc}
        on_unresolved
            What to do with a patch the inventory does not describe — one
            naming no entry, or naming one the inventory does not resolve
            to exactly one of. "warn" (the default) leaves it un-enriched
            and says so, "ignore" leaves it silently, and "raise" fails.
            A patch which *straddles* two epochs is described twice rather
            than not at all, and raises regardless: it needs subdividing.

        Examples
        --------
        >>> import dascore as dc
        >>> from dascore.examples import inventory_patch_pair
        >>>
        >>> patch, inventory = inventory_patch_pair()
        >>> spool = dc.spool(patch).enrich(inventory)
        >>> assert spool[0].attrs.gauge_length == 10.0
        >>>
        >>> # Or name what is wanted, as with Patch.enrich.
        >>> spool = dc.spool(patch).enrich(inventory, coords=False)
        """
        spool = self if inventory is None else self.attach_inventory(inventory)
        enrich_kwargs = normalize_enrich_kwargs(
            attrs=attrs,
            coords=coords,
            acquisition_key=acquisition_key,
            time=time,
            on_missing=on_missing,
            conflict=conflict,
        )
        spool._check_inventory_policy(on_unresolved, "enrich")
        new = spool.__class__(spool)
        new._enrich_kwargs = enrich_kwargs
        new._on_unresolved = on_unresolved
        # What this enrichment leaves unresolved is worth saying once more.
        new._warned_unresolved = False
        return new

    def expand_by(
        self,
        name: str,
        *,
        include: str | Sequence[str] | None = None,
        exclude: str | Sequence[str] | None = None,
        stamp: bool = True,
    ) -> Self:
        """
        Expand the spool into one patch per value of an inventory coordinate.

        Each distinct categorical, membership, or numeric value produces the
        channels carrying that value. The outputs partition the fiber, so a patch
        containing several values may produce several patches.

        A patch no single inventory context describes -- one straddling an
        acquisition or optical-path change, reaching outside every
        optical-path epoch, or not described at all -- produces nothing, and
        one warning per call counts such patches. Run
        [`conform_to_inventory`](`dascore.core.spool.Spool.conform_to_inventory`)
        first to split patches at optical-path changes so the described parts
        can be expanded; it refuses a patch spanning an acquisition change,
        which must be split by time instead.

        Parameters
        ----------
        name
            The inventory-derived coordinate to expand by.
        include, exclude
            Glob patterns matched against each value *written as a
            string*, which is what lets one spelling cover all three
            kinds of group: `"hole_*"` reads a categorical one, `"Tru*"`
            a membership one, and `"1.*"` a numeric one. Selecting on the
            stamp afterwards compares typed values instead, so the two
            are not interchangeable. With `include`, only values matching
            one of them are kept; `exclude` drops the values it matches,
            and wins where both match.
        stamp
            Whether to record the value on each output patch as an attr
            named after the coordinate, so overlapping siblings stay
            distinguishable and later operations can select on it. Pass
            False for a nested expansion, where the second should not
            overwrite the first.

        Examples
        --------
        >>> import dascore as dc
        >>> from dascore.examples import inventory_patch_pair
        >>>
        >>> patch, inventory = inventory_patch_pair()
        >>> spool = dc.spool(patch).attach_inventory(inventory)
        >>>
        >>> # The example path annotates two zones along the fiber.
        >>> zones = spool.expand_by("zone")
        >>> assert len(zones) == 2
        >>> assert set(zones.get_contents()["zone"]) == {"north", "south"}
        >>>
        >>> # Which can be narrowed by a glob over the values.
        >>> assert len(spool.expand_by("zone", include="nor*")) == 1
        """
        if self._inventory is None:
            msg = (
                "Spool.expand_by needs an inventory to expand by: the values "
                "it expands into are the ones an inventory states along the "
                "fiber. Attach one with Spool.attach_inventory."
            )
            raise ParameterError(msg)
        # A name the inventory could not contribute has no values to
        # expand into, so it would quietly give an empty spool. Selection refuses
        # a name it does not know, and a misspelling is no more meaningful
        # here than it is there.
        if name not in set(self._resolved_inventory().get_names().coords):
            msg = (
                f"{name!r} is not a coordinate the attached inventory defines "
                "along the fiber, so there is nothing to expand by. "
                "Inventory.get_names().coords lists the names it could."
            )
            raise InvalidSpoolQueryError(msg)
        source_rows, working = self._plan_frames()
        if stamp:
            check_stampable(name, working)
        contexts = self._plan_contexts(working)
        dim, rows, reasons = resolve_split_pieces(
            self._resolved_inventory(),
            contexts,
            working,
            name,
            glob_filter(include, exclude),
        )
        refuse_rows(source_rows, reasons, UNPLACEABLE)
        report_unjudged(int(unjudged_rows(contexts, along_fiber=True).sum()))
        if dim is None:  # nothing to split: no row has a fiber to split on
            return self._restrict_to_rows([])
        pieces = [[piece for _, piece in row] for row in rows]
        marks = None
        if stamp:
            marks = (name, [value for row in rows for value, _ in row])
        return self._subdivided(source_rows, working, pieces, dim, marks)

    def _plan_contexts(self, working) -> np.ndarray:
        """Resolve each row of a planning frame to its inventory context."""
        columns = resolution_columns(working, self._enrich_kwargs)
        if columns is None:
            return np.full(len(working), None, dtype=object)
        return resolve_contexts(self._resolved_inventory(), *columns)

    @compose_docstring(experimental=experimental_note)
    def conform_to_inventory(
        self,
        *,
        on_unresolved: WARN_LEVELS = "raise",
    ) -> Self:
        """
        Return a spool the inventory describes exactly, patch for patch.

        {experimental}

        This eager metadata step resolves every row, drops unmatched patches, and
        splits rows at optical-path changes without loading patch data. Splits occur
        at sample boundaries without duplicating or losing samples.

        Parameters
        ----------
        on_unresolved
            What to do with a patch the inventory does not describe — one
            carrying no `acquisition_key` (and given none by a pending
            `enrich`), one carrying a key the
            inventory does not resolve to exactly one entry, one reaching
            outside every matching epoch, or one with no instants to
            resolve at because its time axis is not physical. A patch is
            judged over its whole span, so one described at its start but
            not at its end is undescribed. So is one reaching outside
            every epoch of its optical paths, unless its array places no
            path at its location at any time. "raise" (the default)
            fails and names them, "warn" drops them and says so, and
            "ignore" discards them silently, which is what an inventory
            deliberately covering part of an archive wants.

        Raises
        ------
        PatchError
            If a patch spans a change of *acquisition*, or must be
            subdivided but states no time step to find its samples with.
            An acquisition change means the two halves were recorded
            under different configurations, so no subdivision makes it
            one honest patch, and `on_unresolved` does not cover it: the
            inventory describes such a patch twice rather than not at
            all.

        Examples
        --------
        >>> import dascore as dc
        >>> from dascore.examples import inventory_patch_pair
        >>>
        >>> patch, inventory = inventory_patch_pair()
        >>> spool = dc.spool(patch).attach_inventory(inventory)
        >>> assert len(spool.conform_to_inventory()) == 1
        >>>
        >>> # A patch the inventory says nothing about can be dropped.
        >>> other = patch.update_attrs(acquisition_key="DAS.R2D1..OTHER")
        >>> mixed = dc.spool([patch, other]).attach_inventory(inventory)
        >>> assert len(mixed.conform_to_inventory(on_unresolved="ignore")) == 1
        """
        self._check_inventory_policy(on_unresolved, "conform_to_inventory")
        new = self
        source_rows, working = new._plan_frames()
        # The two frames are one relation split by column, so a row of
        # either is the same patch as the row beside it; the messages
        # below name files from one while judging the other.
        assert (source_rows["_patch_row"].to_numpy() == working["_patch_row"]).all()
        columns = resolution_columns(working, new._enrich_kwargs)
        epochs = (
            [NO_EPOCHS] * len(working)
            if columns is None
            else resolve_row_epochs(new._resolved_inventory(), *columns)
        )
        refuse_rows(
            source_rows,
            acquisition_conflicts(epochs),
            "span a change of acquisition, which subdividing cannot "
            "reconcile; select the side you want, or correct the inventory",
        )
        described = np.array([x.described for x in epochs], dtype=bool)
        rows = np.flatnonzero(described)
        candidates = working.iloc[rows].reset_index(drop=True)
        cuts = [epochs[x].cuts for x in rows]
        refuse_rows(
            source_rows.iloc[rows].reset_index(drop=True),
            unsubdividable(candidates, cuts, "time"),
            "must be subdivided at an epoch boundary but state no time step "
            "to find their samples with",
        )
        pieces = subdivision_pieces(candidates, cuts, "time") if any(cuts) else None
        # A piece starting outside every path epoch holds samples no path
        # describes, which leaves its row as undescribed as a lapsed
        # acquisition would.
        for index, row in enumerate(rows):
            starts = [x for x, _ in pieces[index]] if pieces else []
            described[row] = not epochs[row].pathless(starts)
        if not described.all():
            report_unconformed(source_rows[~described], on_unresolved)
        kept = working[described].reset_index(drop=True)
        if pieces is None:  # nothing to subdivide: a filter is the whole job
            return new._restrict_to_rows(kept["_patch_row"].to_numpy())
        sources = source_rows[described].reset_index(drop=True)
        kept_pieces = [pieces[i] for i, row in enumerate(rows) if described[row]]
        return new._subdivided(sources, kept, kept_pieces, "time")

    def _subdivided(self, sources, rows, pieces, name: str, stamp=None) -> Self:
        """
        Return the spool whose patches are the given pieces of these rows.

        The pieces are a plan rather than a rewritten relation, so the
        outputs *are* the contents rows — `len` and `get_contents` stay
        exact — and loading goes through the machinery which already
        trims a member on extraction. `stamp` names an attr to record on
        each output, in the order the pieces were given.

        A plan whose pieces do not cover their rows is marked lossy, so
        that re-planning the same dimension nests rather than collapsing
        onto the sources — which would load back the samples the pieces
        left out.
        """
        plan = build_subdivision_plan(rows, pieces, name)
        lossy = drops_samples(rows, pieces, name)
        return self._chunked(sources, plan, dict([stamp] if stamp else []), lossy=lossy)

    def _check_inventory_policy(self, on_unresolved, method) -> None:
        """
        Refuse an inventory verb's arguments before it does any work.

        Both verbs read the attached inventory and police the same policy
        vocabulary. Sharing the check keeps the two from drifting into
        saying the same refusal differently.
        """
        if on_unresolved not in VALID_ON_UNRESOLVED:
            msg = (
                f"on_unresolved must be one of {VALID_ON_UNRESOLVED}, "
                f"got {on_unresolved!r}."
            )
            raise ParameterError(msg)
        if self._inventory is None:
            msg = (
                f"Spool.{method} needs an inventory; attach one first with "
                "Spool.attach_inventory."
            )
            raise ParameterError(msg)

    def _restrict_to_rows(self, patch_rows, keep: bool = True) -> Self:
        """
        Return the view holding the named rows, or all but them.

        Presentation order is the catalog's throughout, so this narrows
        which rows a spool holds without saying anything about how they
        come out.
        """
        ids = np.asarray(self._catalog.ordered_rows(), dtype=np.int64)
        named = np.isin(ids, np.asarray(patch_rows, dtype=np.int64))
        mask = named if keep else ~named
        if mask.all():
            return self
        return self._new_from_catalog(self._catalog.restrict(mask, ids=ids))

    def _resolved_inventory(self) -> Inventory:
        """
        The attached inventory itself, read now if it has not been.

        Every question answered *from* an inventory goes through here,
        and nothing else reads one -- comparing two attachments, which is
        the other thing a spool does with them, deliberately does not.
        The cheap `self._inventory is None` says whether one is attached
        at all, which is what lets a spool be opened, counted, ordered,
        chunked, and read without a lazily attached inventory ever being
        touched. Data access is never hostage to a metadata file.
        """
        # Every caller is already behind that cheap check, one way or
        # another: asking an inventory question of a spool carrying none
        # is refused where the question is asked, in its own words.
        attached = self._inventory
        assert attached is not None
        return attached.resolve() if isinstance(attached, InventoryRef) else attached

    def _enrichment(self):
        """Return how this spool enriches, or None if it does not."""
        if self._inventory is None or self._enrich_kwargs is None:
            return None
        return self._enrich_kwargs, self._on_unresolved

    def _maybe_enrich(self, patch):
        """Enrich an extracted patch when enrichment is set up."""
        if (enrichment := self._enrichment()) is None:
            return patch
        kwargs, on_unresolved = enrichment
        try:
            return patch.enrich(self._resolved_inventory(), **kwargs)
        except UnresolvedPatchError:
            # The inventory does not describe this patch. Dropping it is
            # conform_to_inventory's job, so it comes out as it went in.
            if on_unresolved == "raise":
                raise
            if on_unresolved == "warn" and not self._warned_unresolved:
                self._warned_unresolved = True
                # Deduped per spool, which is the granularity that means
                # something. Naming the patch would warn once per distinct
                # key -- thousands of them on exactly the partly-covered
                # archive this default exists to serve -- while leaving a
                # constant message to Python's registry would silence every
                # spool after the first in a session.
                warnings.warn_explicit(
                    UNRESOLVED_WARNING, UserWarning, __file__, 0, registry=None
                )
            return patch

    def sort(self, attribute) -> Self:
        """
        Sort the Spool based on a specific attribute.

        Parameters
        ----------
        attribute
            The attribute or coordinate used for sorting. If a coordinate name
            is used, the sorting will be based on the minimum value.

        Examples
        --------
        >>> import dascore as dc
        >>> spool = dc.get_example_spool()
        >>> # sort spool based on values in time coordinate.
        >>> spool_time_sorted = spool.sort("time")
        >>> # sort spool based on values in tag
        >>> spool_tag_sorted = spool.sort("tag")
        """
        # a lazy ORDER BY spec (D2): no copy, no realization; the
        # ordinal contract supplies the deterministic tiebreak
        return self._new_from_catalog(self._catalog.order_by(attribute))

    def split(
        self,
        size: int | None = None,
        count: int | None = None,
    ) -> Generator[Spool, None, None]:
        """
        Yield sub-patches based on specified parameters.

        Parameters
        ----------
        size
            The number of patches desired in each output spool. The last
            spool may have fewer patches. Must be a whole number greater
            than zero.
        count
            The number of spools to include. If count is greater than
            the length of the spool then the output will be smaller than
            count, with one patch per spool. Must be a whole number greater
            than zero.

        Examples
        --------
        >>> import dascore as dc
        >>> spool = dc.get_example_spool("diverse_das")
        >>> # split spool into list of spools each with 3 patches.
        >>> split = spool.split(size=3)
        >>> # split spool into 3 evenly sized (if possible) spools
        >>> split = spool.split(count=3)
        """
        if not ((count is not None) ^ (size is not None)):
            msg = "Spool.split requires exactly one of size or count."
            raise ParameterError(msg)
        name, value = ("count", count) if count is not None else ("size", size)
        assert value is not None  # the check above sets exactly one of them
        # A step of zero or less never advances start, so the loop below
        # would yield forever.
        if value <= 0:
            msg = f"Spool.split requires a positive size or count, got {value}."
            raise ParameterError(msg)
        if not float(value).is_integer():
            msg = f"Spool.split requires {name} to be a whole number, got {value}."
            raise ParameterError(msg)
        length = len(self)
        start = 0
        if count is not None:
            step = int(np.ceil(length / value))
        else:
            step = int(value)
        if not length:
            return
        ids = self._catalog.ordered_rows()
        length = len(ids)
        if count is not None:
            step = int(np.ceil(length / value))
        while start < length:
            catalog = self._catalog.window(slice(start, start + step), ids=ids)
            yield self._new_from_catalog(catalog)
            start += step

    @compose_docstring(progress_desc=progress_description)
    def map(
        self,
        func: Callable[..., T],
        *,
        client: ExecutorType | None = None,
        size: int | None = None,
        progress: PROGRESS_LEVELS = "standard",
        **kwargs,
    ) -> list[T]:
        """
        Map a function of all the contents of the spool.

        Parameters
        ----------
        func
            A callable which takes a patch as its first argument.
        client
            A client, or executor, which has a `map` method.
        size
            The number of patches in each spool mapped to a client.
            If not set, defaults to the number of processors on the host.
            Does nothing unless client is defined.
        {progress_desc}
        **kwargs
            kwargs passed to func.

        Notes
        -----
        When a client is specified, the spool is split then passed to the
        client's map method. This is to avoid serializing loaded patches.
        See [`Spool.split`](`dascore.core.spool.Spool.split`) for more
        details about the `size` and `count` parameters.

        Examples
        --------
        import numpy as np
        import dascore as dc

        spool = dc.get_example_spool("random_das")

        # Calculate the std for each channel in 5 second chunks
        results = (
             spool.chunk(time=5)
             .map(lambda x: np.std(x.data, axis=0))
        )
        # stack back into array. dims are (distance, time chunk)
        out = np.stack(results, axis=-1)
        """
        return _spool_map(
            self,
            func,
            client=client,
            size=size,
            progress=progress,
            **kwargs,
        )

    # Bind get_patch names as a spool method.
    get_patch_names = get_patch_names

    # Add method for stacking (adding the data arrays) patches in spool.
    stack = stack_patches

    def _new_from_catalog(self, catalog) -> Self:
        """Create a spool view over a (possibly derived) catalog."""
        new = self.__class__(self)
        new._catalog = catalog
        return new

    def _as_union_member(self):
        """
        Return the catalog which represents this spool in a union.

        A view whose state a table transfer would lose first bakes it
        into a derived catalog (tables only — no patch data is loaded);
        `PatchCatalog.transfer_is_lossy` is what knows which those are.
        """
        self = self._with_labels_cut()
        catalog = self._catalog
        return self._materialize_lossy() if catalog.transfer_is_lossy() else catalog

    def _with_labels_cut(self) -> Self:
        """The spool, with what labels cut read, for a derived catalog to state."""
        # without a label, this must not realize the relation
        residuals = self._catalog.residuals
        cuts = label_names(residuals) and label_cuts(self._df, residuals)
        return self.load_coords() if cuts else self

    def _materialize_lossy(
        self, stamp=None, dtypes=None, snapped=None, held=None, restated=(), **merge
    ):
        """
        Bake residual trims and presentation order into a derived catalog.

        An identity plan over the view's presented rows: one output per
        row (in presentation order, so ordinals record the order spec),
        with trimmed envelopes as the output envelopes and the trims
        themselves re-applied at load through the plan resolver. `stamp`
        maps attrs to record on every output, `dtypes` their presented dtypes.
        `held` is the columns members keep beside their rows', and `restated`
        the dimensions of which `snapped` holds each coordinate selections cut.
        """
        from dascore.io._index.planned import derived_catalog  # noqa: PLC0415

        rows = self._df.reset_index(drop=True)
        working = rows.reset_index(drop=True)
        if "_patch_row" in working:  # by which outputs keep their segments
            working["_index_row"] = working["_patch_row"]
        ids = np.arange(len(working), dtype=np.int64)
        # outputs are not file rows: source bookkeeping stays on the
        # members (where loading needs it), never on the derived rows
        outputs = working.drop(
            columns=["_patch_row", *_SOURCE_COLUMNS], errors="ignore"
        ).assign(output_id=ids, **(stamp or {}))
        members = pd.DataFrame(
            {
                "output_id": ids,
                "_patch_row": working.get("_patch_row", pd.Series(dtype=object)).values,
                "_modified": False,
                **(held or {}),
            }
        )
        plan = ChunkPlan(outputs, members, "", None, {})
        return derived_catalog(
            source_rows=working,
            plan=plan,
            parent=self._catalog,
            merge_kwargs=merge,
            mode="identity",
            origin_path=self.spool_path,
            stamped=dtypes or tuple(stamp or ()),
            # a re-plan from the members would load them unsnapped
            lossy=bool(merge),
            snapped=snapped,
            restated=restated,
        )

    # --- restructuring (materializing) operations -----------------------

    def _plan_frames(
        self,
        dim: str | None = None,
        *cut_dims: str,
        runs: bool = True,
        labels: bool = False,
        exact: bool = True,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Return (source_rows, working) frames for planning along ``dim``.

        Re-planning the *same* dimension collapses (never nests): a
        derived catalog re-plans from its members — the trimmed source
        rows — restricted to the outputs the current view presents.
        Planning a *different* dimension must keep the already-assembled
        boundaries, so it plans over the current output rows themselves
        (loaded through the plan resolver). Patch-local sample and relative
        residuals adjust the working envelopes so plans reflect the
        loading truth. Rows are cut between their segments along `dim`
        and `cut_dims`, unless not `runs`, and rows stating no step on
        `dim` hold their labels, read from their sources, if `labels`.
        If `exact`, segments whose steps the index rounds are read too.
        """
        from dascore.io._index.planned import (  # noqa: PLC0415
            PlanResolver,
            collapse_working_df,
            with_untrimmed_origins,
        )

        resolver = self._catalog.resolver
        same_dim = isinstance(resolver, PlanResolver) and resolver.dim == dim
        # members load under the plan's sample or relative selections, which
        # a re-plan over them as bare rows would drop
        if same_dim and any(s or r for _, s, r in resolver.parent_residuals):
            same_dim = False
        base = collapse_working_df(self._catalog) if same_dim else None
        # a collapsed member is cut where its output's runs say (eg the
        # segments a concatenation kept), else each row at its own seams
        cut = runs
        if base is None:
            base = self._catalog.to_df().reset_index(drop=True)
            if "_patch_row" in base.columns:
                # the patch row in this catalog's index, which derived
                # catalogs find their members' runs by
                base = base.assign(_index_row=base["_patch_row"])
            base = with_untrimmed_origins(base, dim, self._catalog)
        base, working, read, held, files = self._rows_as_loaded(base, dim)
        for name in (dim, *cut_dims) if dim is not None else ():
            working = self._with_runs(
                working, name, read, modified=True, whole=not cut, exact=exact
            )
        if labels and dim is not None:
            working = with_labels(working, dim, partial(read, name=dim))
        _warn_read({name for _, name in held}, files)
        base = base[base["_patch_row"].isin(working["_patch_row"])]
        return base.reset_index(drop=True), working.reset_index(drop=True)

    def _rows_as_loaded(self, base, dim: str | None, placed: str | None = None):
        """
        Source and planning rows with what a selection cut as patches load it.

        Also returns what read their labels, and the names and files it read,
        as `_warn_read` takes them. No file is read to tell which rows are left
        without a label of ``placed``: `_with_runs` tells it from the index.
        """
        from dascore.utils._cut_coords import with_cut_coords  # noqa: PLC0415

        base = _ensure_patch_row(base)
        working = base.drop(columns=list(self._drop_columns), errors="ignore")
        # the index holds only the ends of a coordinate with no step, so a
        # plan needing its labels reads them
        key = "_index_row" if "_index_row" in working.columns else "_patch_row"
        files, held = {}, {}
        read = self._label_reader(key, files, held)
        # a member a selection emptied holds nothing to plan
        selected = {x for coords, _, _ in self._catalog.residuals for x in coords}
        working = _drop_emptied(
            working, selected, lambda row, x: None if x == placed else read(row, x)
        )
        if dim is not None:  # patches group by what they load, not by their sources
            # the ends of a plan's labels don't tell which of them it still holds
            plans = getattr(self._catalog.resolver, "plan_entries", dict)()
            args = (dim, self._catalog, key, held, files, read if plans else None)
            base, working = with_cut_coords(base.loc[working.index], working, *args)
        return base, working, read, held, files

    def _with_runs(
        self, df, dim: str, read=None, modified=False, whole=False, exact=False
    ):
        """
        The relation with each patch cut at the gaps between its segments.

        The index states a coordinate's runs (see
        `dascore.utils._chunk_plan.with_runs`); one stored
        without them, past `max_index_runs`, or cut by a selection it can't
        follow (`unseen_cuts`), is read from its source, by ``read`` if
        given. ``whole`` leaves the patches in one piece, with the ends of
        what the selections keep of them, and ``exact`` also reads those
        whose steps it rounds.
        """
        from dascore.io._index.planned import cut_before_plans  # noqa: PLC0415

        if df.empty or "_patch_row" not in df.columns:
            return df
        catalog, files, rounded = self._catalog, {}, {}
        key = "_index_row" if "_index_row" in df.columns else "_patch_row"
        indexed = catalog.backend.coord_runs(dim, df[key].dropna().unique())
        planned = cut_before_plans(catalog, dim)
        # a range of all the labels a filled output's riders hold still cuts it
        marked = df.get("_modified", pd.Series(False, index=df.index)).fillna(False)
        filled = self._df[filled_rows(catalog.resolver, self._df)]
        marked = marked.astype(bool) | df[key].isin(filled["_patch_row"])
        args = (dim, catalog.residuals, indexed, key, planned)
        unseen = unseen_cuts(df.assign(_modified=marked), *args)
        if whole:  # an uncut patch states its ends already
            cut = df.get("_modified", pd.Series(False, index=df.index)).fillna(False)
            cut = set(df.loc[cut.astype(bool), key])
            indexed = {x: y for x, y in indexed.items() if x in cut}
        indexed |= dict.fromkeys(unseen)
        read = read or self._label_reader(key, files)

        def held(row):
            if row[key] not in unseen:
                return read(row, dim, rounded)  # no labels the index lacks
            if (coord := read(row, dim)) is None:
                msg = (
                    f"Cannot tell which {dim!r} labels a selection keeps: a "
                    "patch's coordinate metadata is unavailable."
                )
                raise MissingPatchError(msg)
            return coord

        out = with_runs(df, dim, indexed, held, modified, key, whole, exact)
        _warn_read([dim], files)
        return out

    def _label_reader(self, key: str, files: dict, held: dict | None = None):
        """
        What reads a row's coordinate as `_read_coord` does, once for equal ones.

        ``held`` takes each coordinate it gives, by the row's ``key`` and name,
        and ``files`` what it opened, unless a call gives its own.
        """
        from dascore.utils._cut_coords import cut_source  # noqa: PLC0415

        held, alike = {} if held is None else held, {}
        selected = {x for coords, _, _ in self._catalog.residuals for x in coords}
        # a planned row may state a member's identity, not that of what it loads
        plain = not getattr(self._catalog.resolver, "plan_entries", dict)()

        def read(row, name, files=files):
            if (place := (row[key], name)) not in held:
                source = (plain and cut_source(row, name, selected)) or place
                if source not in alike:
                    alike[source] = self._read_coord(row, name, key, files)
                held[place] = alike[source]
            return held[place]

        return read

    def _read_coord(self, row, name: str, key: str | None, files: dict):
        """The row's coordinate, read from its source (see `_read_coords`)."""
        coords = self._read_coords(row, name, key, files)
        return None if coords is None else coords.coord_map.get(name)

    def _read_coords(self, row, name: str, key: str | None, files: dict, filled=True):
        """
        The row's coordinates, read from its source and selected as it loads.

        They are those a selection of ``name`` alone needs, which are all of
        them where one names another.

        ``key`` names the column holding the row's place in this spool's
        relation, None where the row is one of its own. Unless ``filled``,
        one that rides the samples a fill wrote is left out.
        """
        catalog = self._catalog
        residuals, source = catalog.residuals, row
        if key is not None:
            rows = catalog.to_df()
            (place,) = np.flatnonzero(rows["_patch_row"].to_numpy() == row[key])
            source = rows.iloc[place].to_dict()
        (source,) = uncut_records(catalog, [source])
        # a selection on another coordinate needs that one to replay
        whole = any(set(x) - {name} for x, _, _ in residuals)
        projection = None if whole else name
        riders = {x for coords, _, _ in residuals for x in coords}
        how = dict(projection=projection, riders=riders | ({name} if filled else set()))
        coords = _source_manager(catalog.resolver, source, files, **how)
        if coords is None:
            return None
        return _select_manager(coords, residuals)

    def _build_chunk_plan(self, dim_kwargs, **params):
        """Build one plan from this spool's current source rows."""
        if "on_incomplete" in dim_kwargs:
            msg = "chunk's on_incomplete was removed with its explicit windows; drop "
            msg += "it, and pass explicit windows to Spool.cut, which keeps "
            raise ParameterError(msg + "incomplete windows' samples.")
        if "fill_value" in dim_kwargs:
            msg = "chunk takes no fill_value: fill gaps first with Spool.fill_gaps"
            raise ParameterError(msg + ", eg spool.fill_gaps(time=10).chunk(time=60).")
        dim = next(iter(dim_kwargs), None)
        fill = self._catalog  # onto its files, unless the caller's seam test joins it
        own = params["tolerance"] is not None or params["max_shift"] is not None
        if isinstance(fill, _PendingFill) and fill.dim == dim and not own:
            if fill.merge["conflict"] == "raise":  # else attrs need whole stretches
                return fill.frames[0], fill.windows(params, dim_kwargs)
        # windows cut a patch with no step by its labels
        value = dim_kwargs.get(dim)
        source_rows, working = self._plan_frames(
            dim, labels=value is not None and value is not Ellipsis
        )
        plan = build_chunk_plan(working, **params, **dim_kwargs)
        return source_rows, coalesce_runs(plan, working)

    def chunk_plan(
        self,
        overlap: numeric_types | timeable_types | None = None,
        keep_partial: bool = False,
        snap_coords: Any = _UNSET,
        tolerance: float | Quantity | np.timedelta64 | None = None,
        conflict: CONFLICT = "raise",
        group: str | Sequence[str] | None = None,
        on_missing_dim: Literal["raise", "drop"] = "raise",
        max_shift: float | None = None,
        **kwargs,
    ):
        """
        Return the plan `chunk` would execute, without touching any data.

        The returned [`ChunkPlan`](`dascore.utils.chunk.ChunkPlan`) is a
        read-only diagnostic: its `outputs` table describes each patch the
        chunked spool would contain (envelopes, step, carried attributes),
        its `members` table shows exactly which slice of which source patch
        feeds each output, and `params` records every resolved parameter
        (including the group attributes, sampling tolerance and `max_shift`
        in effect). Each member also says why it starts where it does
        (`reason`: "stretch" or "gap" where it opens a stretch of joined
        patches, "window" where a window starts inside it, "seam" or
        "tolerance" for the test which joined it to the piece before), how
        far fitting its stretch's grid moved its labels (`shift`, in steps)
        and how many of its samples an earlier patch's overlap dropped
        (`dropped`).
        Accepts the same arguments as
        [`chunk`](`dascore.Spool.chunk`), so lengths only; explicit
        windows go to [`Spool.cut`](`dascore.Spool.cut`).

        Examples
        --------
        >>> import dascore as dc
        >>> spool = dc.get_example_spool("random_das")
        >>> plan = spool.chunk_plan(time=3)
        >>> assert len(plan.outputs) == len(spool.chunk(time=3))
        >>> # See which sources contribute to the first output patch.
        >>> members = plan.members
        >>> first = members[members["output_id"] == 0]
        >>> # and why each piece starts, and how far the grid moved it
        >>> reasons = members[["reason", "shift", "dropped"]]
        """
        _warn_snap_coords(snap_coords)
        _, plan = self._build_chunk_plan(
            kwargs,
            overlap=overlap,
            keep_partial=keep_partial,
            tolerance=tolerance,
            max_shift=max_shift,
            conflict=conflict,
            group=group,
            on_missing_dim=on_missing_dim,
        )
        return plan

    def _report_relation(self, dim: str) -> pd.DataFrame:
        """
        Return the runs a gap report on ``dim`` reads, of the rows presented.

        Unlike [`_plan_frames`](`dascore.core.spool.Spool._plan_frames`)
        a plan-backed spool is never collapsed to its members. Chunk
        collapses because re-planning a dimension replaces the plan; a
        report describes the patches the spool actually holds, so it
        reads the plan's outputs. The catalog has already replayed residual
        selections into those envelopes; the rows state the rest of what
        they cut as chunk's do.
        """
        base = self._df.reset_index(drop=True)
        _, working, read, held, files = self._rows_as_loaded(base, dim, dim)
        out = self._with_runs(working, dim, read)
        _warn_read({name for _, name in held}, files)
        return out

    def get_gaps(
        self,
        dim: str = "time",
        *,
        tolerance: float | Quantity | np.timedelta64 | None = None,
        max_shift: float | None = None,
        group: str | Sequence[str] | None = None,
        on_missing_dim: Literal["raise", "drop"] = "drop",
    ) -> pd.DataFrame:
        """
        Return a dataframe with one row per gap along a dimension.

        Each row is a seam where ``chunk`` with the same arguments starts a
        new patch: the later patch does not start one step after the
        earlier one ends, give or take ``max_shift`` (nor within
        ``tolerance``). A patch with holes enters a spool as its contiguous
        pieces, so its holes are gaps like any other.

        Parameters
        ----------
        dim
            The dimension to look for gaps along.
        tolerance
            Off by default. A number joins seams up to that many steps
            wide; a quantity or timedelta (eg `1 * s`) joins seams up to
            that width in the coordinate's own units. Same meaning as
            chunk's `tolerance`.
        max_shift
            How far, as a fraction of a step, a seam may be from one step
            wide and still join; None means `dascore.config.max_shift`.
            Same meaning as chunk's `max_shift`.
        group
            Attributes which separate patches into unrelated groups; a gap
            is never reported between two groups. Defaults to the config
            option `patch_kind_attrs`. Sampling rate and coordinate
            structure split groups too, exactly as they do for `chunk`,
            so one attribute value can span several groups. A value
            nobody recorded is a value of its own, so a patch which never
            stated the attribute is not grouped with one which did.
        on_missing_dim
            What to do with patches lacking `dim`: "drop" (the default)
            excludes them, "raise" refuses. Chunk defaults to "raise"
            because it must produce those patches; a report need not.

        Notes
        -----
        `{dim}_min` is the last sample before the gap and `{dim}_max` the
        first sample after it, so `gap_size` is their difference — one
        step wider than the missing extent. Subtract the magnitude of
        the returned `{dim}_step` for the extent itself; the step keeps
        the coordinate's sign, which is negative for a descending one.
        `missing` counts the samples the gap is missing, on the earlier
        patch's step (NaN where it has none): a seam 1.3 steps wide is a
        gap missing none.

        `group_id` names the group each gap belongs to, and is the
        column to join against
        [`get_coverage`](`dascore.core.spool.Spool.get_coverage`).

        Each boundary is measured against the furthest point reached so
        far, not the previous row. An overlapping patch continues from its
        first sample at least one step less `max_shift` past that point,
        so one on the earlier patch's grid opens no gap, while one off it
        (by half a step, say) opens one there.

        Patches whose step is unknown join where they overlap or touch,
        and across a seam only under a tolerance stated as a quantity or
        timedelta; without one, every such seam is a gap.

        See Also
        --------
        [`Spool.get_coverage`](`dascore.core.spool.Spool.get_coverage`)

        [`get_gap_edges`](`dascore.utils.gaps.get_gap_edges`) finds the
        gaps in the values of a coordinate already loaded; this method
        never loads data, and reads only the index unless a selection cut a
        coordinate whose labels it doesn't hold.

        Examples
        --------
        >>> import numpy as np
        >>> from dascore.examples import random_spool
        >>>
        >>> spool = random_spool(time_gap=np.timedelta64(1, "s"), length=3)
        >>> gaps = spool.get_gaps()
        >>> assert len(gaps) == 2
        >>> # A contiguous spool has none.
        >>> assert random_spool().get_gaps().empty
        >>> # A seam 1.3 steps wide is a gap missing no sample, unless a
        >>> # tolerance spans it.
        >>> late = random_spool(time_gap=np.timedelta64(1_200_000, "ns"), length=2)
        >>> assert late.get_gaps()["missing"].tolist() == [0]
        >>> assert late.get_gaps(tolerance=1.5).empty
        """
        out = build_gap_frame(
            self._report_relation(dim),
            dim,
            tolerance=tolerance,
            max_shift=max_shift,
            group=group,
            on_missing_dim=on_missing_dim,
        )
        return present_columns(out)

    def get_coverage(
        self,
        dim: str = "time",
        *,
        tolerance: float | Quantity | np.timedelta64 | None = None,
        max_shift: float | None = None,
        group: str | Sequence[str] | None = None,
        on_missing_dim: Literal["raise", "drop"] = "drop",
    ) -> pd.DataFrame:
        """
        Return a dataframe summarizing how complete the spool is.

        Each row describes one ``chunk`` compatibility group, its extent along
        ``dim``, and the portion of that extent containing data.

        Parameters
        ----------
        dim
            The dimension to measure along.
        tolerance
            Off by default. A number joins seams up to that many steps
            wide; a quantity or timedelta (eg `1 * s`) joins seams up to
            that width in the coordinate's own units. Same meaning as
            chunk's `tolerance`.
        max_shift
            How far, as a fraction of a step, a seam may be from one step
            wide and still join; None means `dascore.config.max_shift`.
        group
            Attributes which separate patches into unrelated groups.
            Defaults to the config option `patch_kind_attrs`; sampling
            and structural differences split groups too, so one
            attribute value can span several rows. A value nobody
            recorded is a value of its own, so a patch which never
            stated the attribute is not grouped with one which did.
        on_missing_dim
            What to do with patches lacking `dim`: "drop" (the default)
            excludes them, "raise" refuses.

        Notes
        -----
        `span` is `{dim}_max - {dim}_min`, `gap_total` is the sum of the
        group's gaps as
        [`get_gaps`](`dascore.core.spool.Spool.get_gaps`) reports them,
        `covered` is the rest, and `coverage` is `covered / span` (1.0
        when the span is zero, meaning a single sample). `missing` sums
        the samples the group's gaps miss (NaN where a gap's step is
        unknown). `group_id` matches the gap frame's, so the two join on
        it.

        Coverage is measured from the envelopes the index records for each
        row, at the seams `chunk` with the same arguments splits at, so a
        `coverage` of 1.0 says "chunk joins all of it", not "nothing
        missing".

        See Also
        --------
        [`Spool.get_gaps`](`dascore.core.spool.Spool.get_gaps`)

        [`get_gap_edges`](`dascore.utils.gaps.get_gap_edges`) finds the
        gaps in the values of a coordinate already loaded; this method
        never loads data, and reads only the index unless a selection cut a
        coordinate whose labels it doesn't hold.

        Examples
        --------
        >>> import numpy as np
        >>> from dascore.examples import random_spool
        >>>
        >>> spool = random_spool(time_gap=np.timedelta64(1, "s"), length=3)
        >>> coverage = spool.get_coverage()
        >>> assert (coverage["coverage"] < 1).all()
        >>> assert (random_spool().get_coverage()["coverage"] == 1).all()
        """
        out = build_coverage_frame(
            self._report_relation(dim),
            dim,
            tolerance=tolerance,
            max_shift=max_shift,
            group=group,
            on_missing_dim=on_missing_dim,
        )
        return present_columns(out)

    @compose_docstring(conflict_desc=attr_conflict_description)
    def chunk(
        self,
        overlap: numeric_types | timeable_types | None = None,
        keep_partial: bool = False,
        snap_coords: Any = _UNSET,
        tolerance: float | Quantity | np.timedelta64 | None = None,
        conflict: CONFLICT = "raise",
        group: str | Sequence[str] | None = None,
        on_missing_dim: Literal["raise", "drop"] = "raise",
        max_shift: float | None = None,
        **kwargs,
    ) -> Self:
        """
        Chunk the data in the spool along specified dimension.

        Parameters
        ----------
        overlap
            The amount of overlap between each segment, starting with the end of
            first patch. Negative values can be used to create gaps.
        keep_partial
            If True, keep the segments which are smaller than chunk size.
            This often occurs because of data gaps or at end of chunks.
        snap_coords
            Deprecated and ignored from DASCore 1.0, with a warning: `chunk`
            always fits one grid to each stretch of joined patches. Use
            [`Spool.concatenate`](`dascore.Spool.concatenate`) to join
            patches keeping their recorded labels, and `Patch.snap_coords`
            to regularize labels.
        tolerance
            Off by default. A number joins seams up to that many steps wide
            as well as those `max_shift` joins, closing each gap by
            refitting the stretch's grid as v0.1.24 did (a seam wider than
            1.5 steps joined this way warns). A quantity or timedelta (eg
            `tolerance=1 * s`) is the widest seam joined, in the
            coordinate's own units; patches with no step join where they
            overlap or touch, and across a seam only under this form. A
            `dascore.utils.gaps.GapTolerance` keeps its own meaning: its
            excess is past one step.
        conflict
            {conflict_desc}
        group
            Attributes which partition patches into separate outputs:
            conflicting values are never an error, the patches simply land
            in different outputs. A missing value (null or "") is a value
            like any other, so patches which never stated an attribute are
            grouped together and apart from those which did. Defaults to
            the config option
            `patch_kind_attrs`; unlike the default, explicitly passed names
            must exist on at least one patch. Dimensions and coordinate
            identities always partition implicitly.
        on_missing_dim
            What to do when patches lack the chunked dimension: "raise"
            (default) or "drop" (exclude them from the output).
        max_shift
            How far, as a fraction of a step, a seam may be from one step
            wide and still join: two patches join when the later starts one
            step (the earlier patch's) after the earlier ends, give or take
            this and the precision labels are stored in. A plain number,
            0 <= max_shift < 0.5; None means `dascore.config.max_shift`
            (0.2). It bounds each seam, not how far labels move in total.
        kwargs
            kwargs are used to specify the dimension along which to chunk, eg:
            `time=10` chunks along the time axis in 10 second increments.
            Windows start at ``start + k * (length - overlap)`` from each
            stretch's first label and are half-open, ``[start, start +
            length)``, holding the samples whose labels on the stretch's
            grid fall inside, so windows without overlap share no sample;
            only a final partial window is dropped, unless
            ``keep_partial=True`` or the stretch has no step.
            The value may also be a quantity: one of the coordinate's own
            units (`time=10 * s`) or a data size (`time=25 * megabytes`),
            which chunks so each patch's data array is about that large.
            `overlap` accepts the same forms. An ``(n, 2)`` array of
            explicit windows is refused: use
            [`Spool.cut`](`dascore.Spool.cut`) to join each window, or
            [`Spool.select`](`dascore.Spool.select`) for each source's
            matching part unjoined.

        Examples
        --------
        >>> import numpy as np
        >>>
        >>> import dascore as dc
        >>> from dascore.units import s, megabytes
        >>>
        >>> spool = dc.get_example_spool("random_das")
        >>> # get spools with time duration of 10 seconds
        >>> time_chunked = spool.chunk(time=10, overlap=1)
        >>> # the same, with the units stated explicitly
        >>> unit_chunked = spool.chunk(time=10 * s)
        >>> # get patches whose data arrays are at most ~1 MB
        >>> size_chunked = spool.chunk(time=1 * megabytes)
        >>> # merge along time axis
        >>> time_merged = spool.chunk(time=...)
        >>> # also join seams up to 1.5 steps wide, as v0.1.24 did by default
        >>> released = spool.chunk(time=..., tolerance=1.5)
        >>> # fill gaps of up to 10 seconds first, then chunk across them
        >>> gapless = spool.fill_gaps(time=10).chunk(time=...)

        Notes
        -----
        Patches join into stretches across seams the seam test passes (see
        `max_shift` and `tolerance`). Where patches overlap, each sample is
        kept once and the earlier patch wins: a later patch continues from
        its first sample at least one step less `max_shift` past the
        earlier one's end, if that sample passes the seam test, and starts
        a new stretch otherwise. Each stretch gets one grid before windows
        are cut: it starts at the stretch's first label, and its step is
        the roundest one its patches state which keeps every patch's first
        and last label within `max_shift` of its numbered position, or
        else the stretch's span spread evenly over its samples, with a
        warning where that moves a label by more than one step. So every
        output is one evenly sampled run, and chunk outputs rejoin exactly,
        except from a stretch holding a patch with no step, which keeps
        its labels as recorded. So does a stretch needing a fractional step
        under 100 ticks, the only one kept for want of a grid: time
        stretches of any practical length get a grid. The index holds only
        the ends of a coordinate with no step, so planning windows over it,
        or any chunk once a selection cuts it, reads its labels from each
        source, with a warning.

        The index holds no `history`, so a patch joined from several files of
        a directory usually has none. `dc.spool(list(spool)).chunk(time=None)`
        loads the patches first and keeps it.

        Data-size chunks measure only the data array and round sample counts down.
        Mixed dtypes are sized after promotion.

        [`Spool.concatenate`](`dascore.Spool.concatenate`) performs a
        similar operation but disregards the coordinate values.

        To inspect what a chunk call will do before running it — which
        output patches it produces and which slice of which source patch
        feeds each one — use
        [`Spool.chunk_plan`](`dascore.core.spool.Spool.chunk_plan`),
        which takes the same arguments and returns the plan without
        touching any data.

        See Also
        --------
        [`Spool.cut`](`dascore.Spool.cut`) joins each of a set of explicit
        windows, as chunk joins.

        [`Spool.fill_gaps`](`dascore.Spool.fill_gaps`) fills gaps, which
        chunk then joins across; chunk itself never fills.

        [`Spool.select`](`dascore.Spool.select`) returns each source's part
        of explicit windows, unjoined.

        Keywords
        --------
        spool, chunking, overlapping chunks, gaps, archive
        """
        _warn_snap_coords(snap_coords)
        source_rows, plan = self._build_chunk_plan(
            kwargs,
            overlap=overlap,
            keep_partial=keep_partial,
            tolerance=tolerance,
            max_shift=max_shift,
            conflict=conflict,
            group=group,
            on_missing_dim=on_missing_dim,
        )
        return self._chunked(source_rows, plan)

    @compose_docstring(conflict_desc=attr_conflict_description)
    def fill_gaps(
        self,
        *args,
        fill_value: Any = np.nan,
        samples: bool = False,
        conflict: CONFLICT = "raise",
        **kwargs,
    ) -> Self:
        """
        Fill the gaps within and between patches along a dimension.

        Lazily joins patches, and each patch's segments, across gaps up to
        the given size into one patch per stretch, filled as
        [`Patch.fill_gaps`](`dascore.Patch.fill_gaps`) fills; wider gaps
        stay. A later [`chunk`](`dascore.Spool.chunk`) or
        [`cut`](`dascore.Spool.cut`) joins across the filled gaps, loading
        only the files each output reaches (every file of its stretch under
        a `conflict` other than "raise", whose attrs depend on them all).

        Parameters
        ----------
        *args, fill_value, samples, **kwargs
            As [`Patch.fill_gaps`](`dascore.Patch.fill_gaps`) takes them; a
            fill value the data cannot hold raises as a patch loads.
        conflict
            {conflict_desc}

        Examples
        --------
        >>> import dascore as dc
        >>> spool = dc.get_example_spool("random_das", time_gap=1)
        >>> filled = spool.fill_gaps(time=2)  # gaps up to 2 s: one patch
        >>> chunks = filled.chunk(time=4)
        """
        if len(args) + len(kwargs) != 1:
            msg = "fill_gaps fills along one dimension, eg fill_gaps(time=10)."
            raise ParameterError(msg)
        dim, size = (args[0], None) if args else next(iter(kwargs.items()))
        if size is None:
            tolerance = GapTolerance(count=np.inf, nearest=True)
        elif samples:
            bad = isinstance(size, bool) or not isinstance(size, numbers.Integral)
            if bad or size < 0:
                msg = f"A sample count must be a non-negative integer, got {size!r}."
                raise ParameterError(msg)
            # a gap's spacing in steps
            tolerance = GapTolerance(count=float(size + 1), nearest=True)
        else:
            tolerance = GapTolerance(excess=size, nearest=True)  # past one step
        fill_value = np.nan if fill_value is None else fill_value  # as a patch's
        # a later segment moves onto the grid by under half a step
        merge = dict(tolerance=tolerance, conflict=conflict, fill_value=fill_value)
        merge["max_shift"] = np.nextafter(0.5, 0)
        return self._new_from_catalog(_PendingFill(self, dim, merge))

    def _chunked(self, source_rows, plan, stamp=None, dtypes=None, lossy=False):
        """
        Return the spool a chunk plan describes.

        `stamp` maps attrs to record to their per-output values, `dtypes`
        them to their presented dtypes.
        """
        from dascore.io._index.planned import derived_catalog  # noqa: PLC0415

        # read from the plan: its values are normalized (eg a dimensionless
        # tolerance is a plain multiple)
        names = ("conflict", "fill_value", "tolerance", "max_shift")
        merge = {x: plan.params[x] for x in names if x in plan.params}
        # windows over a fill's outputs load from its files, in one layer
        base, fill = self, self._catalog
        if isinstance(fill, _PendingFill) and source_rows is fill.frames[0]:
            base = fill.spool
        catalog = derived_catalog(
            source_rows=source_rows,
            plan=replace(plan, outputs=plan.outputs.assign(**(stamp or {}))),
            parent=base._catalog,
            merge_kwargs=merge,
            mode="chunk",
            origin_path=base.spool_path,
            stamped=dtypes or tuple(stamp or ()),
            lossy=lossy,
        )
        return self._new_from_catalog(catalog)

    def snap_coords(
        self, *coords, reverse: bool = False, step=None, max_shift=None, shared=False
    ) -> Self:
        """
        Lazily snap each patch's coordinates, alone or onto one shared grid.

        By default each patch is snapped alone, as `Patch.snap_coords` does,
        as it loads. Planning reads the coordinate of each patch the index
        states no step or a descending one for (every patch, given `step` or
        `reverse`), to state the snapped one, so a `max_shift` it breaks
        raises here.

        With `shared`, patches which started at different fractions of a step
        are put on one grid, so that `concatenate` can join them along another
        dimension. Only labels move: no sample is resampled, dropped or added.

        Parameters
        ----------
        *coords
            As for [`Patch.snap_coords`](`dascore.Patch.snap_coords`); with
            `shared`, exactly one dimension.
        reverse
            As for `Patch.snap_coords`; not with `shared`.
        step
            As for `Patch.snap_coords`. With `shared`, the grid's step, which
            may also be a `fractions.Fraction` (of seconds, for time); by
            default it is the roundest step any patch of the group states.
        max_shift
            If given, raise rather than move any label further than this many
            steps.
        shared
            If True, patches of one kind, with the same dimensions and units
            and steps within `dascore.config.sampling_group_tolerance`, share a
            grid, which runs through the first labels of as many of them as
            possible. Any other value but False is a label the grid runs
            through instead, inside the data or not; with `step` as well, it
            puts spools snapped apart on one grid.

        Notes
        -----
        With `shared`:

        - Each patch's first label goes to the nearest position of the grid (the
          earlier of two equally near) and its samples follow one step apart. So
          a patch on the grid's step moves by up to half a step, and two patches
          by up to one step against each other. How far each moved is the
          difference of `time_min` before and after. Where that matters, as it
          does for correlation or beamforming, put the samples themselves on one
          grid first with [`Patch.interpolate`](`dascore.Patch.interpolate`) and
          `kind=5`, as its default weakens high frequencies.
        - Patches which are descending, in several segments or without a step
          raise, as do those whose own step differs from the grid's by more than
          `dascore.config.max_shift` steps over the patch; the error names each.
          A patch of one sample takes the grid's step.

        Examples
        --------
        >>> import numpy as np
        >>> import dascore as dc
        >>> spool = dc.spool([dc.get_example_patch("wacky_dim_coords_patch")])
        >>> snapped = spool.snap_coords("time")
        >>> assert snapped[0].get_coord("time").evenly_sampled
        >>>
        >>> # Join two nodes, the second started 0.3 samples after the first.
        >>> patches, step = [], np.timedelta64(10, "ms")
        >>> for name, late in {"a": 0, "b": 3}.items():
        ...     start = np.datetime64("2024-01-01", "ns") + np.timedelta64(late, "ms")
        ...     time = dc.get_coord(start=start, step=step, shape=100)
        ...     coords = {"node": np.array([name]), "time": time}
        ...     data = np.random.rand(1, 100)
        ...     patches.append(dc.Patch(data=data, coords=coords, dims=tuple(coords)))
        >>> nodes = dc.spool(patches)
        >>> aligned = nodes.snap_coords("time", shared=True)
        >>> (patch,) = aligned.concatenate(node=None)
        >>> assert patch.shape == (2, 100)
        >>>
        >>> # How far each patch moved.
        >>> starts = [x.get_contents()["time_min"] for x in (nodes, aligned)]
        >>> moved = starts[1] - starts[0]
        >>> assert moved.abs().max() == np.timedelta64(3, "ms")
        """
        self = self._with_labels_cut()
        kwargs = dict(step=step, max_shift=max_shift)
        if shared is not False:
            if len(coords) != 1 or reverse:
                msg = "shared snaps one dimension, given by name, and cannot reverse it"
                raise ParameterError(f"{msg}.")
            return self._snap_shared(*coords, shared=shared, **kwargs)
        rows, files = self._df.reset_index(drop=True), {}
        resolver, residuals = self._catalog.resolver, self._catalog.residuals
        kwargs = dict(reverse=reverse, **kwargs)
        dims = rows["dims"].fillna("").astype(str).str.split(",")
        riders = {x[1:-5]: rows[x] for x in rows if x[:1] == "_" and x[-5:] == "_dims"}
        snapped: dict[int, dict] = {}
        for dim in coords or sorted({x for row in dims for x in row if x}):
            has = self._check_dimension(rows, dims, dim)
            has &= rows[f"{dim}_min"].notna()  # one without labels stays
            # only labels change, and a descending grid, which a snap sorts,
            # unless a step or a reversal is asked for
            steps = rows.loc[has, f"{dim}_step"].infer_objects()
            moves = steps.isna() | (to_float(steps.to_numpy()) < 0) | reverse
            moves |= step is not None
            ways = pd.Series(np.sign(to_float(steps.to_numpy())), steps.index)
            ways = ways.fillna(rows.get(f"_{dim}_direction", np.nan))
            turns = ways != (-1 if reverse else 1)
            for index in steps.index[moves]:
                (row,) = uncut_records(self._catalog, [rows.iloc[index].to_dict()])
                # a selection on another coordinate needs that one to replay
                whole = any(set(x) - {dim} for x, _, _ in residuals)
                # what lies along the dimension alone turns round with it
                on = [x for x, y in riders.items() if turns[index] and y[index] == dim]
                whole |= bool(set(on) - {dim})
                riding = {*on, *(x for y, _, _ in residuals for x in y)}
                args = (resolver, row, files, None if whole else dim)
                manager = _source_manager(*args, riders=riding)
                manager = _select_manager(manager, residuals)
                with suppress_warnings(UserWarning):  # warned as patches load
                    manager = manager.snap(dim, **kwargs)[0]
                held = manager.coord_map
                turned = {x: held[x] for x in on if x in held and len(held[x])}
                snapped.setdefault(int(index), {}).update(turned, **{dim: held[dim]})
        catalog = self._materialize_lossy(snapped=snapped, snap=(coords, kwargs))
        return self._new_from_catalog(catalog)

    @staticmethod
    def _check_dimension(rows: pd.DataFrame, dims: pd.Series, dim: str) -> pd.Series:
        """Which rows have the dimension; raise if no patch of a relation has."""
        has = dims.map(lambda x: dim in x).astype(bool)
        if f"{dim}_step" not in rows or (len(rows) and not has.any()):
            msg = f"Coordinate {dim!r} is not a dimension of this spool."
            raise CoordError(msg)
        return has

    def _row_coords(self) -> tuple:
        """The rows, their dims, and what reads one's coordinate as it loads."""
        # Circular import: patch assembly reads files through the I/O framework.
        from dascore.utils.patch_assembly import coord_at_stored_unit  # noqa: PLC0415

        rows, files = self._df.reset_index(drop=True), {}
        dims = rows["dims"].fillna("").astype(str)
        catalog, residuals = self._catalog, self._catalog.residuals
        # a row cut by a selection says less of its grid than its source's does
        sources = {x["_patch_row"]: x for x in rows.to_dict("records")}
        if residuals:
            cut = catalog.backend.query(patch_rows=list(sources))
            sources = {x["_patch_row"]: x for x in cut.to_dict("records")}
        # only its source tells what a coordinate riding a dimension cuts
        every = {x for row in dims.unique() for x in row.split(",")}
        rides = any(set(x) - every for x, _, _ in residuals)
        riding = {x for coords, _, _ in residuals for x in coords}

        def coord_of(index, dim):
            row = sources[rows["_patch_row"][index]]
            coord = None if rides else _row_coordinate(row, dim)
            if coord is not None:
                coord = coord_at_stored_unit(coord, row, dim) or coord
                manager = _one_coordinate(dim, coord)
            else:
                read = None if rides else dim
                args = (catalog.resolver, row, files, read)
                manager = _source_manager(*args, riders=riding)
            if manager is None or dim not in manager.coord_map:
                raise CoordError(f"spool[{index}] has no known {dim!r} labels.")
            return _select_manager(manager, residuals).coord_map[dim]

        return rows, dims, coord_of

    def _snap_shared(self, dim: str, **kwargs) -> Self:
        """Put each patch's ``dim`` on its group's grid (see `shared_snap`)."""
        from dascore.utils.patch_assembly import on_stretch_grid  # noqa: PLC0415

        rows, dims, coord_of = self._row_coords()
        self._check_dimension(rows, dims.str.split(","), dim)
        kind = _kind_codes(rows, _resolve_group_attrs(None, rows.columns))
        coords, kinds, names = {}, {}, {}
        for index, row in enumerate(rows.to_dict("records")):
            if dim not in dims[index].split(","):
                continue
            if not len(coord := coord_of(index, dim)):
                continue
            coords[index] = coord
            units = (f"_{x}_units" for x in dims[index].split(","))
            units = [str(row.get(x) or "") for x in ("data_units", *units)]
            kinds[index] = (kind[index], dims[index], str(coord.units), *units)
            path = str(row["source_path"] or "")
            where = f", in {path}" if path and "://" not in path else ""
            start = rows[f"{dim}_min"][index]
            names[index] = f"spool[{index}], from {start}{where}"
        column = f"_{dim}_stretch"
        stretches = shared_snap(coords, kinds, names, **kwargs)
        held = [stretches.get(x) for x in range(len(rows))]
        snapped = {}
        for index, coord in coords.items():  # stated as it will load
            manager = _one_coordinate(dim, coord)
            manager = on_stretch_grid(manager, dim, {column: held[index]})
            snapped[index] = {dim: manager.coord_map[dim]}
        held = pd.Series(held, dtype=object)
        catalog = self._materialize_lossy(
            snapped=snapped, held={column: held}, shared=dim
        )
        return self._new_from_catalog(catalog)

    def _pad_shared(self, name: str, fill_value, group) -> Self:
        """Pad patches joined along ``name`` to the range each group shares."""
        from dascore.proc.coords import _fill_scalar  # noqa: PLC0415 (circular)

        rows, dims, coord_of = self._row_coords()
        coords, snapped, held = {}, {}, {}
        full = rows["_data_size"].ne(0).fillna(True)  # an empty patch adds no range
        for index, names in enumerate(dims.str.split(",")):
            found = {x: coord_of(index, x) for x in names if x not in ("", name)}
            if full[index] and all(map(len, found.values())):
                coords[index] = found
        grids = grids_of({(i, x): y for i in coords for x, y in coords[i].items()})
        # planned as if each had the range of its whole grid, to pad only what joins
        keys = [{f"_{x}_def_key": str(grids[i, x]) for x in coords[i]} for i in coords]
        ends = [f"{x}_{y}" for _, x in grids for y in ("min", "max", "step")]
        part = rows.loc[list(coords)].drop(columns=ends, errors="ignore")
        part = part.assign(**pd.DataFrame(keys, part.index), _patch_row=part.index)
        kwargs = {"conflict": "keep_first", "group": group, name: None}
        members = build_concat_plan(part, **kwargs).members.groupby("output_id")
        ranges = shared_ranges(coords, grids, members["_patch_row"].agg(list))
        for dim, specs in ranges.items():
            held[f"_{dim}_stretch"] = pd.Series(specs, dtype=object).reindex(rows.index)
            beside = [x for x in rows if x.endswith("_dims") and x != f"_{dim}_dims"]
            for index, spec in specs.items():
                coord, row = coords[index][dim], rows.loc[index]
                grid = stretch_coordinate(spec, coord.units)
                snapped.setdefault(index, dict(coords[index]))[dim] = grid
                if len(grid) == len(coord):
                    continue
                _fill_scalar(fill_value, row["_dtype"] or float)  # raises if it can't
                if riders := [x[1:-5] for x in beside if dim in str(row[x]).split(",")]:
                    msg = f"Cannot pad along {dim!r}: drop the coordinates {riders}, "
                    raise CoordMergeError(msg + "which run along it, first.")
        if not ranges:
            return self
        pad = dict(fill_value=fill_value, tolerance=GapTolerance(np.inf))
        catalog = self._materialize_lossy(snapped=snapped, held=held, pad=pad)
        return self._new_from_catalog(catalog)

    @compose_docstring(experimental=experimental_note)
    def cut(
        self,
        annotations: dc.AnnotationSet | None = None,
        /,
        *,
        tolerance: float | Quantity | np.timedelta64 | None = None,
        max_shift: float | None = None,
        conflict: CONFLICT = "raise",
        **kwargs,
    ) -> Self:
        """
        Return one lazy patch per window, from explicit windows or annotations.

        {experimental}

        Each window is cut from the sources it reaches and joined across
        them as [`chunk`](`dascore.Spool.chunk`) joins, along every
        dimension except those holding text, so a gap leaves labelled
        fragments. Patches with different text labels stay apart. Windows are either
        `(n, 2)` arrays (`time=windows`, in the forms
        [Spool Chunking](`dascore/docs/notes/spool_chunking.qmd`) lists),
        or the features of an annotation set, lone rows included, cut to
        their bounds (see `AnnotationSet.bounds`). Bounds include both
        ends, so the sample at an annotation range's (half-open) maximum
        is kept. Windows bound dimensions only (`select` also takes other
        coordinates). A window skips any patch lacking a dimension it
        bounds, one holding no samples gives nothing, overlapping windows
        duplicate data, and inside a window an earlier source's samples are
        its own (rule 6). Unlike `chunk`'s windows, no window need be
        complete. Planning reads coordinates but no data arrays.

        Each output states, as attrs and `get_contents` columns, its
        `window` (its row) or, cut by annotations, its `feature_id` (blank
        for a lone row) and `annotation` (a lone row's index label, blank
        for a feature), which join back to the set. A cut replaces these
        labels wherever patches carry them, blanking the other kind's.
        They are written to files like any attribute and differ between
        outputs, so rejoining outputs needs `chunk(..., conflict="drop")`.
        Envelopes are the samples kept, not the window asked for.

        Parameters
        ----------
        annotations
            The set to cut by; without it, keywords give the windows.
        tolerance
            As for `chunk`, along each dimension a window bounds, for that
            window; one with units, along those of its kind only.
        max_shift
            As for `chunk`, along each dimension a window bounds, for that
            window.
        conflict
            As for `chunk`, for the sources each window joins.
        **kwargs
            Without `annotations`, `dim=windows`: an `(n, 2)` array of
            absolute bounds (a dimension named `tolerance` or `max_shift`
            cannot take one). With them, `dim=(before, after)`: offsets
            added to a feature's ends along `dim` which are stated values,
            `before` (usually negative) to its minimum and `after` to its
            maximum; range ends are kept. A feature at a single value needs
            one. Time offsets are timedeltas, strings with units such as
            "-1s", or seconds.

        Examples
        --------
        >>> import numpy as np
        >>> import pandas as pd
        >>> import dascore as dc
        >>> spool = dc.get_example_spool()
        >>> start = spool.get_contents()["time_min"].min()
        >>> second = np.timedelta64(1, "s")
        >>> # two windows, each joined across the files it spans
        >>> windows = np.array([[start, start + 9 * second], [start, start + second]])
        >>> cut = spool.cut(time=windows)
        >>> assert cut.get_contents()["window"].tolist() == [0, 1]
        >>> # or cut around the times an annotation set picks
        >>> frame = pd.DataFrame({"time": [start + pd.Timedelta("10s")]})
        >>> picks = dc.AnnotationSet(frame, dims=("distance", "time"))
        >>> cut = spool.cut(picks, time=("-1s", "3s"))
        >>> assert len(cut) == 1
        """
        present = {x for dims in self._df["dims"] for x in dims.split(",")}
        if annotations is not None and not isinstance(annotations, dc.AnnotationSet):
            msg = "cut's windows are keywords, eg cut(time=windows); its only "
            raise ParameterError(msg + "positional argument is an annotation set.")
        if annotations is None:
            windows = _window_rows(kwargs, present)
            stamps, dtypes = [(x,) for x in range(len(windows))], {"window": "Int64"}
        else:
            windows, stamps = self._annotation_windows(annotations, present, kwargs)
            dtypes = {"feature_id": "str", "annotation": "Int64"}  # as presented
        # a cut replaces every cut label: its own kind's, and the other's blank
        kinds = {"window": "Int64", "feature_id": "str", "annotation": "Int64"}
        blank = {x: y for x, y in kinds.items() if x in self._df and x not in dtypes}
        columns = np.array(stamps, dtype=object).reshape(-1, len(dtypes)).T
        sets = self._df["dims"].map(lambda x: ",".join(sorted(x.split(","))))
        cuts = []  # one plan per set of patch dims, then one merge per dim
        rank = {_stamp_key(*x): i for i, x in enumerate(stamps)}
        for have, rows in self._df["_patch_row"].groupby(sets, sort=False):
            have = [x for x in str(have).split(",") if x]  # "" states no dims
            asks = [i for i, w in enumerate(windows) if have and set(w) <= set(have)]
            if not asks:  # every window bounds a dim these patches lack, or none
                continue
            part = self._restrict_to_rows(rows)
            # text has no order to join along, so only pieces with the same
            # labels can join, as in chunk
            asked_dims = {x for i in asks for x in windows[i]}
            texts = [
                x
                for x in have
                if x not in asked_dims
                and (part._df[f"{x}_min"].map(_value_family) == "text").any()
            ]
            have = [x for x in have if x not in texts]
            # the pieces' first dim is the one with the most distinct starts
            # (ties: the one most windows bound); merges then join every dim
            split = {x: part._df[f"{x}_min"].nunique() for x in have}
            counts = {x: sum(x in windows[i] for i in asks) for x in have}
            main = min(have, key=lambda x: (-split[x], -counts[x]))
            others = [x for x in have if x != main]
            # pieces never span a hole, so only a window in several needs joins
            arrays = {
                x: ExplicitRanges(tuple(windows[i].get(x, (None,) * 2) for i in asks))
                for x in [main, *others]
            }
            source_rows, working = part._plan_frames(main, *others, exact=False)
            joins = {"tolerance": tolerance, "max_shift": max_shift}
            owning = joins | {"conflict": conflict, "others": others}
            working = working.drop(columns=list(kinds), errors="ignore")  # replaced
            plan = window_plan(working, arrays, part._catalog, source_rows, owning)
            if plan.outputs.empty:
                continue
            asked = np.take(asks, plan.outputs["_request_row"])
            stamp = {
                x: pd.array(np.take(y, asked), "Int64") if t == "Int64" else y[asked]
                for (x, t), y in zip(dtypes.items(), columns)
            }
            stamp |= {x: pd.array([None] * len(asked), y) for x, y in blank.items()}
            labels = dtypes | blank
            kinds_seen = _resolve_group_attrs(None, set(working))
            pieces = replace(plan, outputs=plan.outputs.assign(**stamp))
            # the first join goes onto the files, so its windows load by array
            # reads; joins along other dims then join its outputs
            stale = [f"_{x}_def_key" for x in plan.trim_dims]  # their trims say
            frame = pieces.outputs.rename(columns={"output_id": "_patch_row"})
            frame = frame.drop(columns=stale, errors="ignore").assign(_modified=False)
            out, passes = None, [main, *others]
            for num, dim in enumerate(passes):
                if out is not None:
                    source_rows, frame = out._plan_frames(dim, exact=False)
                # only pieces of one window alike on every other dim can join
                beside = [x for x in (*have, *texts) if x != dim]
                alike = [f"{x}_{y}" for x in beside for y in ("min", "max")]
                many = frame[[*labels, *alike]].astype(object).duplicated(keep=False)
                if not many.any():
                    if out is None:
                        out = part._chunked(
                            source_rows, pieces, dtypes=labels, lossy=True
                        )
                    continue
                steps = [f"{x}_step" for x in have if x != dim]
                group = [*kinds_seen, *labels, *alike, *steps]
                merge: dict[str, Any] = dict(
                    group=group, conflict=conflict, **{dim: None}
                )
                # the overrides apply for the windows which bound the dim
                keys = frame[list(dtypes)].astype(object).itertuples(index=False)
                own = np.array(
                    [dim in windows[rank[_stamp_key(*x)]] for x in keys], bool
                )
                parts = [
                    (many.to_numpy() & x, merge | y)
                    for x, y in ((own, joins), (~own, {}))
                ]
                joined = _joined(frame, [x for x in parts if x[0].any()], dim)
                if len(joined.outputs) < len(frame):  # others it made alike may join
                    passes += [
                        x for x in have if x != dim and x not in passes[num + 1 :]
                    ]
                joined = joined if out is not None else _composed(joined, pieces)
                out = (part if out is None else out)._chunked(
                    source_rows, joined, dtypes=labels, lossy=True
                )
            assert out is not None, "the first pass always plans the pieces"
            cuts.append(out)
        if not cuts:
            return self._new_from_catalog(
                self._restrict_to_rows([])._materialize_lossy({}, dtypes)
            )
        out = sum(cuts[1:], cuts[0])
        # back into window order, each window's pieces in coordinate order
        keys = out._df[list(dtypes)].astype(object).itertuples(index=False)
        named = sorted(present - {""})
        ranked = sorted(named, key=lambda x: -self._df[f"{x}_min"].nunique())
        mins = [f"{x}_min" for x in ranked if f"{x}_min" in out._df]
        frame = out._df[mins].assign(_rank=[rank[_stamp_key(*x)] for x in keys])
        frame = frame.reset_index(drop=True).sort_values(["_rank", *mins])
        return out._new_from_catalog(out._catalog.restrict(frame.index.to_numpy()))

    def _annotation_windows(self, annotations, present, pads) -> tuple[list, list]:
        """An annotation set's windows, as {dim: bounds}, and their stamps."""
        bounds, closed = annotations._extents()
        for dim, pad in pads.items():
            known = dim in set(annotations.dims) & present
            timed = known and bounds[f"{dim}_min"].dtype.kind in "mM"
            pads[dim] = _cut_pad(dim, pad, known, timed)
        windows, stamps = [], []  # every refusal comes before any planning
        for number, row in enumerate(bounds.to_dict("records")):
            lone = not pd.isna(row["annotation"])
            name = f"annotation {row['annotation']}" if lone else row["feature_id"]
            window: dict | None = {}
            for dim in annotations.dims:
                low, high = row[f"{dim}_min"], row[f"{dim}_max"]
                if pd.isna(low):  # spanned
                    continue
                if dim not in present:
                    msg = f"{name} constrains {dim!r}, which the spool lacks."
                    raise ParameterError(msg)
                shut = closed[f"{dim}_max"][number]
                if low == high and shut and dim not in pads:
                    msg = f"{name} is a single {dim}; pass {dim}=(before, after)."
                    raise ParameterError(msg)
                if dim in pads:  # extend the ends which are values
                    before, after = pads[dim]
                    low = low + before if closed[f"{dim}_min"][number] else low
                    high = high + after if shut else high
                if window is not None:
                    window = window | {dim: (low, high)} if low < high or shut else None
            if window is not None:  # None: an empty range
                windows.append(window)
                stamps.append((row["feature_id"] or "", row["annotation"]))
        return windows, stamps

    @compose_docstring(conflict_desc=attr_conflict_description)
    def concatenate(
        self,
        check_behavior: WARN_LEVELS | None = None,
        *,
        conflict: CONFLICT = "raise",
        group: str | Sequence[str] | None = None,
        join: Literal["exact", "outer"] = "exact",
        fill_value: Any = np.nan,
        **kwargs,
    ) -> Self:
        """
        Concatenate patches in order along a dimension.

        Patches are partitioned using the compatibility rules from ``chunk``, then
        joined in coordinate order, or spool order when no ordering is available.
        Incompatible patches form separate outputs. A selection counts: patches
        join where planning can tell that the coordinates they will load are equal.
        Conflicting attributes follow ``conflict``; irreconcilable coordinates
        raise when an output loads.

        Parameters
        ----------
        check_behavior
            Deprecated and ignored (kept in its old place for callers who
            passed it positionally): patches which cannot be concatenated
            together are placed in separate outputs rather than skipped.
        conflict
            {conflict_desc}
        group
            Attributes which partition patches into separate outputs,
            instead of the config option `patch_kind_attrs`.
        join
            With "exact", patches whose other dimensions differ stay apart. With
            "outer", those of different ranges join if they are on one ascending
            grid (see [`snap_coords`](`dascore.Spool.snap_coords`)): each is
            padded to the range of them all. It takes only `None` patches.
        fill_value
            What `join="outer"` pads with. Data which can't hold it raise here.
        **kwargs
            One keyword naming the dimension and the number of patches per
            output; `None` puts every patch of a partition in one output. A
            dimension no patch has concatenates along a new one.

        Examples
        --------
        >>> import dascore as dc
        >>> spool = dc.get_example_spool()
        >>>
        >>> # Concatenate every patch along time, contiguous or not.
        >>> merged = spool.concatenate(time=None)
        >>> assert len(merged) == 1
        >>>
        >>> # Concatenate copies of a patch along a new dimension; patches
        >>> # sharing a new dimension must agree on the existing ones.
        >>> patch = dc.get_example_patch()
        >>> stacked = dc.spool([patch, patch.new()]).concatenate(wave_rank=None)
        >>> assert stacked[0].shape[stacked[0].get_axis("wave_rank")] == 2
        >>>
        >>> # Pad patches of different ranges with NaN, so that they join.
        >>> late = dc.spool([patch, patch.select(time=(9, None), samples=True)])
        >>> padded = late.concatenate(wave_rank=None, join="outer")
        >>> assert len(padded) == 1 and len(late.concatenate(wave_rank=None)) == 2

        Notes
        -----
        - With `join="outer"`, select and `chunk` first: every patch, however
          short, is padded to the full range, which `get_contents` shows, and is
          loaded whole. A coordinate along a padded dimension raises.
        - [`Spool.chunk`](`dascore.Spool.chunk`) performs a similar
          operation but accounts for coordinate values.
        """
        from dascore.io._index.planned import derived_catalog  # noqa: PLC0415

        if check_behavior is not None:
            msg = (
                "check_behavior is deprecated and ignored by Spool.concatenate: "
                "patches which cannot be concatenated together are placed in "
                "separate outputs. Drop the argument."
            )
            warnings.warn(msg, DeprecationWarning, stacklevel=2)
        dim = next(iter(kwargs), None)
        if join == "outer" and list(kwargs.values()) in ([None], [...]):
            # patches a selection emptied are dropped, as they are below
            full = self._restrict_to_rows(self._plan_frames()[1]["_patch_row"])
            padded = full._pad_shared(*kwargs, fill_value=fill_value, group=group)
            return padded.concatenate(conflict=conflict, group=group, **kwargs)
        if join != "exact":
            msg = "join must be 'exact', or 'outer' with every patch in one output, eg "
            raise ParameterError(msg + 'concatenate(node=None, join="outer").')
        # each patch joins whole, its segments kept
        source_rows, working = self._plan_frames(dim, runs=False)
        plan = build_concat_plan(working, conflict=conflict, group=group, **kwargs)
        merge_kwargs = {"conflict": conflict, "count": plan.params["count"]}
        catalog = derived_catalog(
            source_rows=source_rows,
            plan=plan,
            parent=self._catalog,
            merge_kwargs=merge_kwargs,
            mode="concat",
            origin_path=self.spool_path,
            # a plan which drops or picks among conflicting metadata must
            # not be re-planned from its members, which still hold it all
            lossy=conflict != "raise",
        )
        return self._new_from_catalog(catalog)

    # --- construction --------------------------------------------------

    @classmethod
    def _from_directory(cls, path, index_path=None, snap=None) -> Self:
        """
        Create a spool over a directory of fiber files.

        The directory's index (created/updated via ``update()``) backs
        the catalog; ``path`` may also be an existing directory indexer.

        A directory which carries an inventory under the name
        ``.inventory`` — the authoring directory ``.inventory/`` or a
        serialized ``.inventory.yaml``, ``.inventory.yml``, or
        ``.inventory.json`` — hands it to the spool, which reads it at
        the first question only an inventory can answer. See
        [`attach_inventory`](`dascore.core.spool.Spool.attach_inventory`).
        """
        from dascore.io._index.catalog import PatchCatalog  # noqa: PLC0415

        out = cls()
        out._catalog = PatchCatalog.from_directory(path, index_path, snap=snap)
        # Filling the slot at the moment the spool is opened is what makes
        # `remove_inventory` stick: nothing refills it afterwards, so no
        # sentinel is needed to tell unset from deliberately emptied.
        out._inventory = out._blessed_inventory()
        return out

    @classmethod
    def _from_index(cls, index, root=None, snap=None) -> Self:
        """
        Create a read-only spool over an existing index.

        The index's relative source paths resolve against `root`, the
        index's parent by default; either may be remote. A remote index
        is downloaded to the remote-file cache, and again once it changes.
        """
        from dascore.io._index.catalog import PatchCatalog  # noqa: PLC0415

        index = coerce_to_upath(index)
        root = index.parent if root is None else root
        # local paths are pinned, so a later chdir or unpickling elsewhere
        # reads the same files
        if is_local_path(root):
            root = coerce_to_local_path(root).absolute()
        local_index = ensure_local_file(index, revalidate=True).absolute()
        out = cls()
        out._catalog = PatchCatalog.from_index(local_index, root, snap=snap)
        return out

    @classmethod
    def _from_file(
        cls,
        path,
        file_format: str | None = None,
        file_version: str | None = None,
        snap=None,
    ) -> Self:
        """
        Create a spool over a single (multi-patch capable) fiber file.

        The file is scanned once; patches load lazily per row.

        Parameters
        ----------
        path
            The file to open.
        file_format
            The format name, sniffed from the file when not given.
        file_version
            The format version, sniffed from the file when not given.
        snap
            The dimensions its patches are read on a grid, as in
            [`read`](`dascore.read`).

        Notes
        -----
        A format and version given together are believed rather than
        checked against the file, as `dc.read` and `dc.scan` believe them.
        Naming the wrong format therefore yields whatever that reader
        makes of the file, which is usually an empty spool.
        """
        path = path if isinstance(path, UPath) else Path(path)
        if not path.exists():
            raise FileNotFoundError(f"{path} does not exist")
        from dascore.io._index.catalog import PatchCatalog  # noqa: PLC0415

        if file_format and file_version:
            # A caller which already knows the format saves opening the
            # file a second time; for a remote source that is a round trip.
            # Resolving the reader canonicalizes the names and still
            # rejects a pair no reader claims.
            fiber_io = dc.io.FiberIO.manager.get_fiberio(
                format=file_format, version=file_version
            )
            _format, _version = fiber_io.name, fiber_io.version
        else:
            _format, _version = dc.get_format(path, file_format, file_version)
        out = cls()
        out._catalog = PatchCatalog.from_file(
            path, file_format=_format, file_version=_version, snap=snap
        )
        out._file_path = path
        out._file_format = _format
        out._file_version = _version
        out._file_snap = snap
        return out

    # --- capabilities --------------------------------------------------

    @property
    def indexer(self):
        """The directory syncer, or None for non-directory spools."""
        return self._catalog.syncer

    @property
    def spool_path(self):
        """The directory or file path this spool derives from, or None."""
        indexer = self.indexer
        if indexer is not None:
            return indexer.path
        if self._file_path is not None:
            return self._file_path
        return getattr(self._catalog.resolver, "origin_path", None)

    @compose_docstring(progress_desc=progress_description)
    def update(
        self,
        progress: PROGRESS_LEVELS = "standard",
        *,
        client: ExecutorType | None = None,
        paths: Sequence[str | Path] | None = None,
        retry_unreadable: bool = False,
        on_error: WARN_LEVELS = "warn",
    ) -> Self:
        """
        Updates the contents of the spool, return the updated spool.

        Only root spools can update. Directory roots re-index, single-file roots
        rescan, and in-memory roots are already current. Derived spools raise; update
        their root and reapply the operations. Spools reading an index read-only
        (see [`spool`](`dascore.spool`)) raise. A directory update writes the
        files it scans a batch at a time, so an interrupted one keeps the
        batches it wrote and the next update scans only the rest.

        Parameters
        ----------
        {progress_desc}
        client
            Optional executor with an ordered ``map`` method. Directory
            updates scan batches of changed sources in its workers; index
            writes stay in the calling thread. None keeps scanning serial.
            The caller owns the executor and may reuse it across updates.
            Single-file and in-memory spools do not use it.
        paths
            Files or directories inside a directory spool, absolute or
            relative to it. Only these are walked: new and changed sources
            under them are scanned and missing ones dropped, so naming newly
            written files (or the folder they land in) avoids walking the
            whole archive, and a new index can be built one folder at a time.
            A source moved out of them disappears until it is named or a full
            update runs; None, the default, walks everything
            and catches removals and moves elsewhere. Paths outside the spool,
            hidden, or inside an indexed source raise ValueError. An index
            DASCore rebuilt, or whose first update never finished, ignores
            paths with a warning and walks everything. Other spools ignore it.
        retry_unreadable
            If True, a directory spool also rescans walked sources that gave
            no patches, whether no reader claimed them or their scan failed,
            so a reader fix takes effect. Otherwise these are rescanned only
            once they change. Other spools ignore it.
        on_error
            What a directory spool does about a source that looks like fiber
            data but cannot be read (damaged, truncated, inaccessible, an
            unsupported version, or a reader error): "warn" (the default)
            skips it with a warning, "raise" raises a
            [`ScanError`](`dascore.exceptions.ScanError`), and "ignore" skips
            it silently. A raise keeps the batches written before it, and
            the next update scans the rest. Skipped sources are listed
            by [`get_unread_sources`](`dascore.core.spool.Spool.get_unread_sources`).
            Other spools ignore it.

        Notes
        -----
        Process pools can parallelize HDF5 scans, whose h5py calls are
        serialized within one process. Reusing a pool avoids paying its
        startup cost on every update. Each worker opens its own sources and
        uses the configuration active when update was called. Warnings raised
        in a worker process, or in a thread where warning filters are
        context-local (free-threaded builds), are replayed in the caller so its
        filters apply; other threads warn directly under the process-wide
        filters.
        Missing optional dependencies are handled per batch, so an unreadable
        batch can raise even if other batches contain readable files. The
        caller is responsible for executor support and initialization.
        Use one writer and no concurrent readers while updating a directory
        spool.
        """
        from dascore.io._index.catalog import LiveResolver  # noqa: PLC0415

        catalog = self._catalog
        if catalog.read_only:
            msg = (
                "A read-only spool cannot update; update its index where the "
                "data is local, then reopen it."
            )
            raise InvalidSpoolError(msg)
        derived_msg = (
            "update() is only allowed on a root spool; this spool is the "
            "result of an operation (select/slice/sort/chunk/combine). "
            "Update the root spool and re-apply the operations, e.g. "
            "root = root.update(); view = root.select(...)."
        )
        if catalog.is_view:
            raise InvalidSpoolError(derived_msg)
        if catalog.syncer is not None:
            catalog.update(
                progress=progress,
                client=client,
                paths=paths,
                retry_unreadable=retry_unreadable,
                on_error=on_error,
            )
            return self._new_from_catalog(catalog)
        if self._file_path is not None:
            from dascore.io.core import FiberIO  # noqa: PLC0415

            formatter = FiberIO.manager.get_fiberio(
                format=self._file_format, version=self._file_version
            )
            getattr(formatter, "index", lambda _: None)(self._file_path)
            # Sniffed rather than reused: noticing that the file changed is
            # what update is for, and it may now hold another version.
            refreshed = self._from_file(self._file_path, snap=self._file_snap)
            # _from_file builds a spool from the file alone, but an attached
            # inventory is the caller's state rather than the file's, and
            # re-reading the file is no reason to stop enriching.
            refreshed._inventory = self._inventory
            refreshed._enrich_kwargs = self._enrich_kwargs
            refreshed._on_unresolved = self._on_unresolved
            # Nor to hand its patches out on another backend.
            refreshed._backend = self._backend
            return refreshed
        if isinstance(catalog.resolver, LiveResolver):
            return self  # in-memory contents are trivially current
        # composite/plan roots are computed spools (unions, chunks)
        raise InvalidSpoolError(derived_msg)

    # --- equality ------------------------------------------------------

    def __eq__(self, other) -> bool:
        """
        Whether two spools would load the same patches, reading no file.

        Rows compare in order: first their metadata (`_eq_state`, float
        coordinate ends within twice the float allowance), then what each
        loads. A patch in memory compares as a patch; a file row,
        or a patch against a file row, compares `data_id`; a selection or
        chunk of files compares the `data_id` its rows say it loads with
        (`stored_window_id`, `PlanResolver.layout_data_id`); any other
        selection or plan compares its sources by the same rules, and what
        it does to them. Where those cannot tell, a row of patches in memory
        compares as the patch it loads, so a view equals its loaded result;
        one of files is known only once read, and compares by metadata alone.
        """
        if self is other:
            return True
        if not isinstance(other, Spool):
            other_dict = getattr(other, "__dict__", {})
            return deep_equality_check(self.__dict__, other_dict)
        # Models compare with ==; deep_equality_check walks their fields,
        # where an unset (NaT) time never equals itself.
        if (self._inventory, self._enrichment(), self._backend) != (
            other._inventory,
            other._enrichment(),
            other._backend,
        ):
            return False
        # views over the same catalog state are equal without realizing
        # the relations (a 200k-row archive must not materialize for ==)
        mine, theirs = self._catalog, other._catalog
        if (
            mine is not None
            and theirs is not None
            and (
                mine is theirs
                or (mine._backend is not None and mine._backend is theirs._backend)
            )
            and mine._queries == theirs._queries
            and mine._residuals == theirs._residuals
            and mine._order == theirs._order
            and mine._ids == theirs._ids
        ):
            return True
        # a range a cut left unknown compares as it loads
        one, two = self.load_coords(), other.load_coords()
        if not _same_rows(one, two):
            return False
        pairs, memo = zip(one._loads(), two._loads(), strict=True), {}
        return all(_same_loads(x, y, memo) for x, y in pairs)

    def _loads(self) -> list[_Loads]:
        """What each row loads, told without reading a file (see `__eq__`)."""
        df, catalog = self._df, self._catalog
        none = pd.Series(None, index=df.index, dtype=object)
        ids, rows = df.get("data_id", none), df.get("_patch_row", none)
        # A row a selection trimmed states no id; the index holds its source's,
        # and the samples the row keeps of it name a window of a file.
        stored, windows = {}, {}
        if (blank := ids.isna()).any() and "data_id" in df:
            found = catalog.backend.query(patch_rows=rows[blank].tolist())
            stored = dict(zip(found["_patch_row"], found.get("data_id", none)))
            where = np.flatnonzero(blank.to_numpy())
            windows = _window_ids(df[blank], where, found, catalog.residuals)
        reader, out = _LoadsReader(), []
        for index, (path, data_id, row) in enumerate(
            zip(df.get("source_path", none), ids, rows, strict=True)
        ):
            loads = reader.row(
                path,
                data_id,
                catalog.resolver,
                stored.get(row),
                windows.get(index),
                whole=not catalog.residuals,
            )
            if loads.recipe is not None and loads.in_memory:
                loads = loads._replace(load=partial(catalog.get_patch, index))
            out.append(loads)
        return out

    def _eq_state(self) -> dict:
        """
        The spool's semantic state, explicitly enumerated for equality.

        Equality is over *effective* rows, never backends or
        representation: same length and order of patch rows, row-wise
        equal semantic columns (source identity like paths and
        live-vs-file backing stripped), with pending residual
        selections folded into the envelopes — a trimmed view equals
        its materialized twin, and spools differing only by a samples
        trim differ in their adjusted envelopes. Whether rows come from
        a live registry, an index file, or a plan is invisible here;
        what each row loads is compared after (`_loads`). Because the
        state is enumerated — never ``__dict__`` — new instance
        attributes cannot silently join equality.
        """
        from dascore.io._index.catalog import _SOURCE_SUFFIX  # noqa: PLC0415
        from dascore.io._index.schema import SOURCE_STAT_COLUMNS  # noqa: PLC0415

        def _private(column, suffix) -> bool:
            # the generated `_<coord><suffix>` column, not an attr which
            # happens to end the same way
            name = str(column)
            return name.startswith("_") and name.endswith(suffix)

        def _strip_identity(df):
            # synthetic per-catalog identities (memorypatch:// paths, ids) and
            # backend provenance (format/version) are not content; equal
            # spools must compare equal without them, and column order
            # (a construction artifact) must not matter. A patch's own
            # ids go too: a plan's outputs and a selection's trimmed rows
            # state none, so `_loads` compares what each row loads
            # instead. Coordinate def keys are representation artifacts.
            drop = [
                "source_path",
                "_patch_row",
                "origin_id",
                "data_id",
                "source_patch_key",
                "source_format",
                "source_version",
                # what hive folders state is in the attrs' own columns
                "_path_attrs",
                "_modified",
                "_patch_local_empty",
                # A plan states no size until its outputs are assembled,
                # and equality holds between a view and its
                # materialization: the envelopes already say what the
                # rows describe, so the sample count adds nothing here.
                "_data_size",
                *[c for c in df.columns if _private(c, "_def_key")],
                *[c for c in df.columns if _private(c, "_grid")],
                # a plan's outputs state a placeholder coordinate dtype
                # for the same reason they state no def key
                *[c for c in df.columns if _private(c, "_coord_dtype")],
                # Direction is planning metadata; the loaded coordinates
                # are compared by `_same_loads` below.
                *[c for c in df.columns if _private(c, "_direction")],
                # what a coordinate spanned before this view trimmed it
                # says how the view reached its envelopes, not what the
                # row describes; the trimmed envelopes are compared
                *[c for c in df.columns if _private(c, _SOURCE_SUFFIX)],
                # whether the index holds every attr a patch defines says
                # what the index can state, not what the patch is
                "_attrs_complete",
                "_attr_dtypes",
                "_attr_defaults",
                # where a file keeps a patch's bytes is not what it is
                "_data_offsets",
                "_data_chunk_rows",
                # when a source was last written and how big it is says
                # what backs the row, not what the row describes
                *SOURCE_STAT_COLUMNS,
            ]
            out = df.drop(columns=drop, errors="ignore")
            return out[sorted(out.columns)]

        rows = self._df
        # Catalog rows already reflect every coordinate residual in call order.
        return {"rows": _strip_identity(rows)}

    def _repr_node(self) -> Repr:
        """
        What the spool is, what it spans, and the tracks it holds.

        Summarizing realizes the index relation, which a spool of many
        patches should not do for a glance; `display_max_patches` says
        how many is too many, and past it the repr states its count and
        path alone.
        """
        count = len(self)
        plural = "" if count == 1 else "es"
        name = f"{self.__class__.__name__} 🧵 ({count:,d} Patch{plural})"
        blocks = [get_header_text(name, style=self._rich_style)]
        if (path := self.spool_path) is not None:
            blocks.append(Text(f"    Path: {path}"))
        # The limit is what it says whatever the spool has been asked
        # before: a repr which summarized only once a frame happened to
        # be built would print two different things for one object.
        limit = dc.get_config().display_max_patches
        if count <= limit:
            # A repr which raises makes an object undebuggable at the
            # one moment someone needs to look at it, so nothing the
            # summary does is allowed to stop the header from printing.
            # Only the summary: counting the spool and asking for its
            # path happen above, and a catalog which cannot answer
            # either of those still raises.
            # Nor is it allowed to warn about how pandas built the
            # frame: a directory index warns once per insert that it is
            # fragmented, a hundred lines of advice about a frame the
            # caller never asked for, from typing a name.
            #
            # Only that category. A realized frame is cached, so the
            # first reader is the only one who ever warns -- suppress
            # anything else here and a repr does not delay it, it eats
            # it, and the `get_contents` after it goes quiet too.
            with suppress(Exception), suppress_warnings(PerformanceWarning):
                blocks.extend(self._summary_blocks())
        else:
            blocks.append(
                Text(
                    f"    Not summarized: {count:,d} patches exceeds "
                    f"display_max_patches={limit:,d}.",
                    style=dascore_styles["keys"],
                )
            )
        header, *rest = blocks
        sections = tuple(split_block(x) for x in rest)
        return Repr(header=header, body=sections)

    def _stated_dims(self, df) -> list[str]:
        """The dimensions this spool's patches actually have."""
        stated = [
            x for x in get_dim_names_from_columns(df) if self._measured(df, x).any()
        ]
        # Time leads where it is one of them: it is the dimension a
        # reader looks for, and the one the tracks are measured along.
        return sorted(stated, key=lambda x: (x != "time", x))

    @staticmethod
    def _measured(df, dim: str):
        """
        Which rows have this dimension as an axis and state both its ends.

        Two things are asked, and the first is asked with the same
        function `get_coverage` asks it with: the relation carries an
        envelope for every coordinate, dimensional or not, and a patch
        may ride a coordinate of this name along a different axis, so
        `dims` is what says whose axis it is, row by row. A track and
        the lane of the same patches have to agree on that, which they
        cannot do from two spellings of one rule.

        Being an axis is not enough on its own: a patch may name one
        whose envelope it never filled in, and an unstated end bounds
        nothing.
        """
        axis = pd.Series(_structural(df, dim), index=df.index)
        return axis & df[f"{dim}_min"].notna() & df[f"{dim}_max"].notna()

    def _comparable(self, df, dim: str) -> bool:
        """Whether this dimension's ends can be measured against each other."""
        measured = df[self._measured(df, dim)]
        # Two kinds do not subtract, and neither do two units: a metre
        # taken from a foot is a number standing for nothing.
        return (
            len(self._value_kinds(measured[f"{dim}_min"])) == 1
            and len(self._dim_units(measured, dim)) <= 1
        )

    @staticmethod
    def _value_kinds(values) -> set[str]:
        """Which kinds of thing an envelope column holds."""
        # One dimension name can be a time on one patch and a number on
        # another. Their envelopes share a column and do not compare, so
        # asking for the extent of the two together raises.
        kinds = set()
        for value in values.dropna():
            # An instant and an offset are both times and still do not
            # compare: a date is not a length, and asking for the
            # smaller of the two raises.
            if isinstance(value, pd.Timestamp | np.datetime64):
                kinds.add("instant")
            elif isinstance(value, pd.Timedelta | np.timedelta64):
                kinds.add("offset")
            elif isinstance(value, numbers.Number):
                kinds.add("number")
            else:
                kinds.add("label")
        return kinds

    def _dims_text(self, df, dims: list[str]) -> Text:
        """The extent this spool covers along each of its dimensions."""
        key_style = dascore_styles["keys"]
        base = Text("➤ ") + Text("Dimensions", style=dascore_styles["dc_blue"])
        base += Text(" (") + Text(", ".join(dims), style="bold") + Text(")")
        width = max(len(x) for x in dims)
        for dim in dims:
            measured = df[self._measured(df, dim)]
            base += Text.assemble("\n    ", Text(f"{dim + ':':<{width + 1}} ", "bold"))
            if len(self._value_kinds(measured[f"{dim}_min"])) > 1:
                # Two kinds do not compare, so there are no two ends to
                # state. Saying so beats the whole summary disappearing.
                base += Text("mixed value kinds", key_style)
                continue
            low, high = measured[f"{dim}_min"].min(), measured[f"{dim}_max"].max()
            units = self._dim_units(measured, dim)
            near, far = range_texts(low, high)
            base += near + Text(" to ", key_style) + far
            if len(units) > 1:
                # Envelopes are stored in the units each patch was read
                # in, so a min and a max from two of them are not two
                # ends of one extent. Say so rather than imply otherwise.
                base += Text(f"  (mixed units: {', '.join(units)})", key_style)
                continue
            # A time states its units in the way it is written; every
            # other dimension is named in what it was measured in.
            if units and not isinstance(low, _TIMES):
                base += Text(" ") + Text(units[0], dascore_styles["units"])
            # How far the two ends lie apart, in what they are measured
            # in: a width said bare beside a max which names its units
            # reads as if it were in others, and the tracks under this
            # line state theirs.
            if (span := span_text(low, high, units[0] if units else None)) is not None:
                base += Text("  ") + span
        return base

    @staticmethod
    def _dim_units(df, dim: str) -> tuple[str, ...]:
        """
        What a dimension is measured in, as its patches state it.

        The units column is private in the relation and renamed only on
        the way out through `present_columns`, so both spellings are
        asked for: a repr reads the frame before that rename.
        """
        stated = df.get(f"{dim}_units", df.get(f"_{dim}_units"))
        # Only a dimension the relation describes is ever asked about,
        # and it describes each of them with a units column, empty or not.
        assert stated is not None, f"the relation states no units for {dim}"
        return tuple(sorted({str(x) for x in stated.dropna().unique() if str(x)}))

    def _span_text(self, low, high, units: tuple[str, ...]) -> Text | None:
        """How wide an extent is, measured in what the dimension is."""
        # A track states its units nowhere else, so the width carries
        # them -- but only where every patch agrees on one, since
        # stating the first of several would label a track in a unit it
        # was not measured in.
        stated = units[0] if len(units) == 1 else None
        return span_text(low, high, stated)

    def _tracks_text(self, df, dim: str) -> Text | None:
        """
        The kinds of patch this spool holds, named as its lanes are named.

        A track is one kind of patch, which is the partition
        [`chunk`](`dascore.Spool.chunk`) starts from. Coverage may cut a
        kind finer still -- two sampling rates are two lanes of one tag
        -- so a lane there is a track here or a part of one, and the two
        are named by one rule rather than given one name.
        """
        # The same resolution chunk does, rather than a second reading
        # of the config which could drift from it. It dedupes, which is
        # what lets the config name an attribute twice: the groupby
        # tolerates that, but reset_index will not put one column back
        # under two labels.
        keys = list(_resolve_group_attrs(None, set(df.columns)))
        if not keys:
            return None
        low, high = f"{dim}_min", f"{dim}_max"
        # A patch which does not have this dimension is not a track along
        # it; get_coverage drops it too rather than report an empty one.
        df = df[self._measured(df, dim)]
        # The dimension came from _stated_dims, which is the set of them
        # some row measures, so something is always left to group.
        assert len(df), f"no patch measures {dim}"
        frame = (
            df.groupby(keys, dropna=False)
            .agg(_n=(low, "size"), _low=(low, "min"), _high=(high, "max"))
            .reset_index()
        )
        # One track is the whole spool, which the dimensions above
        # already state; naming it would only repeat them.
        if len(frame) < 2:
            return None
        units = self._dim_units(df, dim)
        base = Text("➤ ") + Text("Tracks", style=dascore_styles["dc_red"])
        base += Text(f" ({len(frame)} along ") + Text(dim, style="bold") + Text(")")
        limit = dc.get_config().display_max_items
        shown = frame.head(limit)
        names = group_names(
            frame,
            ignore=("_n", "_low", "_high"),
            # The same fallback the plot names a lane by, or a group
            # nothing tells apart is a track called "group 0" and a lane
            # called by its acquisition -- one rule, two names.
            fallback=ACQUISITION_ATTR,
        )[:limit]
        counted = [f"{x:,d} patch{'' if x == 1 else 'es'}" for x in shown["_n"]]
        # The columns are measured over the lines which are drawn: a name
        # elided below should not pad the names above it.
        width = max((len(x) for x in names), default=0)
        held = max((len(x) for x in counted), default=0)
        # iterrows, not itertuples: the aggregate columns are named
        # privately so no attr of that name can collide with them, and
        # itertuples renames a private column to its position.
        for name, count, (_, row) in zip(names, counted, shown.iterrows(), strict=True):
            base += Text.assemble("\n    ", Text(f"{name:<{width}}", "bold"), "  ")
            base += Text(f"{count:>{held}}", dascore_styles["keys"])
            base += Text("  ") + get_nice_text(row["_low"])
            if (span := self._span_text(row["_low"], row["_high"], units)) is not None:
                base += Text(" ") + span
        if (left_out := len(frame) - len(shown)) > 0:
            base += Text("\n    ") + elision_text(left_out)
        base += Text("\n    (coverage: spool.viz.coverage())", dascore_styles["keys"])
        return base

    def _summary_blocks(self) -> list[Text]:
        """The blocks stating what this spool spans and what it holds."""
        df = self._df
        if df is None or not len(df) or "dims" not in df.columns:
            return []
        if not (dims := self._stated_dims(df)):
            return []
        blocks = [self._dims_text(df, dims)]
        # Tracks are measured along one dimension, which has to be one
        # whose ends can be compared.
        measurable = [x for x in dims if self._comparable(df, x)]
        if measurable and (tracks := self._tracks_text(df, measurable[0])) is not None:
            blocks.append(tracks)
        return blocks


def spool(
    obj: path_types
    | Spool
    | PatchType
    | Sequence[PatchType]
    | Sequence[path_types]
    | None = None,
    *,
    index: path_types | None = None,
    **kwargs,
) -> Spool:
    """
    Create a spool from a data source, an index, or both.

    This is the main function for loading in DASCore.

    Parameters
    ----------
    obj
        An object from which a spool can be derived: a path, a sequence of
        paths (each opened as a path is, then combined), a patch, a
        sequence of patches, or a spool. With `index`, the data root of
        the index's relative paths (default: the index's parent).
    index
        Path to a spool index. With a local directory `obj` and a local
        `index`, the directory is indexed at `index` as usual. Otherwise
        (no `obj`, or either one remote, e.g. an HTTP URL) the index opens
        read-only: nothing is scanned, `update` raises, and a `snap` or
        `dascore.config.max_shift` other than the recorded one raises. A
        remote index is cached locally and re-downloaded when it changes.
    **kwargs
        For a path, `file_format` and `file_version` name its format, and
        `snap` chooses which dimensions its patches read on a grid, as in
        [`read`](`dascore.read`). A directory's index records the `snap`,
        and `dascore.config.max_shift`, it was scanned under, and rescans
        when opened with others. `index_path` is the deprecated spelling
        of `index`.

    Examples
    --------
    >>> import dascore as dc
    >>>
    >>> # Get a spool from a single file. An examples:// name refers to a
    >>> # file in DASCore's example data registry; use your own path here.
    >>> file_spool = dc.spool("examples://example_dasdae_event_1.h5")
    >>>
    >>> # get a spool from a directory of files
    >>> directory_path = dc.examples.spool_to_directory(dc.get_example_spool())
    >>> directory_spool = dc.spool(directory_path).update()
    >>>
    >>> # open the directory's index read-only; its data root is the
    >>> # index's directory. An HTTP URL of an index works the same way.
    >>> index = directory_path / ".dascore_index.sqlite3"
    >>> read_only_spool = dc.spool(index=index)
    >>>
    >>> # get a spool from a single patch
    >>> patch = dc.get_example_patch()
    >>> spool = dc.spool(patch)
    >>>
    >>> # get a spool spanning several files
    >>> paths = sorted(directory_path.glob("*.hdf5"))
    >>> several = dc.spool(paths)
    >>> assert len(several) == len(directory_spool)
    """
    if "index_path" in kwargs:
        # index_path still passes through to the directory spool.
        if index is not None:
            msg = "Pass index or the deprecated index_path, not both."
            raise ParameterError(msg)
        msg = "index_path is deprecated; use index."
        warnings.warn(msg, DeprecationWarning, stacklevel=2)
    if index is None:
        if obj is None:
            raise ParameterError("spool needs a data source, an index, or both.")
        return _spool_from_obj(obj, **kwargs)
    if obj is not None and not isinstance(obj, path_types):
        msg = f"index applies only to a data root path, not {type(obj).__name__}."
        raise ParameterError(msg)
    return _spool_from_index(obj, index, **kwargs)


def _spool_from_index(root, index, snap=None) -> Spool:
    """Index a local directory where the index says, else open it read-only."""
    if root is not None:
        root = coerce_to_upath(resolve_example_uri(root))
    if root is not None and is_local_path(root):
        if not root.is_dir():
            msg = f"{root} is not a directory, so it cannot be an index's data root."
            raise InvalidSpoolError(msg)
        if is_local_path(index):
            index = coerce_to_local_path(index)
            return Spool._from_directory(root, index_path=index, snap=snap)
    return Spool._from_index(index, root, snap=snap)


@singledispatch
def _spool_from_obj(obj, **kwargs) -> Spool:
    """Create a spool from an object, dispatched on its type."""
    msg = f"Could not get spool from: {obj}"
    raise ValueError(msg)


# Keep spool's singledispatch hooks so other packages can register types.
spool.register = _spool_from_obj.register  # ty: ignore[unresolved-attribute]
spool.dispatch = _spool_from_obj.dispatch  # ty: ignore[unresolved-attribute]
spool.registry = _spool_from_obj.registry  # ty: ignore[unresolved-attribute]


@_spool_from_obj.register(str)
@_spool_from_obj.register(Path)
@_spool_from_obj.register(UPath)
def _spool_from_str(path, snap=None, **kwargs):
    """Get a spool from a path; its patches read under `snap`."""
    path = coerce_to_upath(resolve_example_uri(path))
    # A local directory was passed; index it.
    if is_local_path(path) and path.is_dir():
        return Spool._from_directory(path, snap=snap, **kwargs)
    # A single file, or a remote directory one reader reads whole (e.g. a
    # zarr store); its patches load lazily. Remote directories of files
    # cannot be indexed.
    elif path.exists():
        try:
            _format, _version = dc.get_format(path, **kwargs)
        except (UnknownFiberFormatError, RemoteCacheError) as exc:
            if path.is_dir():
                msg = (
                    f"{path} is not a single store DASCore reads (e.g. zarr); "
                    "spools of a directory of files need local filesystem paths."
                )
                raise InvalidSpoolError(msg) from exc
            raise
        return Spool._from_file(path, _format, _version, snap=snap)
    else:
        msg = (
            f"could not get spool from argument: {path}. "
            f"If it is a path, it may not exist."
        )
        raise InvalidSpoolError(msg)


@_spool_from_obj.register(BaseSpool)
def _spool_from_spool(spool, **kwargs):
    """Return a spool from a spool."""
    return spool


@_spool_from_obj.register(list)
@_spool_from_obj.register(tuple)
def _spool_from_sequence(items, **kwargs):
    """
    Return a spool from a sequence of patches, or of paths.

    Paths are opened one by one as `dc.spool(path)` opens them (a file
    reads lazily, a local directory is indexed) and the spools are
    combined, so the result spans every path.
    """
    if items and all(isinstance(x, path_types) for x in items):
        spools = [_spool_from_str(x, **kwargs) for x in items]
        # One union of every catalog, not N-1 pairwise ones, each of which
        # would copy all the records gathered so far.
        return Spool._union(spools)
    return Spool(items)


@_spool_from_obj.register(dc.Patch)
def _spool_from_patch(patch):
    """Get a spool from a single patch."""
    return Spool([patch])


@_spool_from_obj.register(dc.PatchMeta)
def _spool_from_patch_meta(patch_meta, **kwargs):
    """Refuse metadata, which a spool has nothing to read from."""
    raise InvalidSpoolError(_spool_input_message(patch_meta))

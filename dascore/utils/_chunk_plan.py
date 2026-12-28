"""
Chunk planning over the flat patch relation.

Implements the "Chunking formalities" spec: the planner consumes the
catalog's flat relation (one row per patch: `{dim}_min/max/step` envelopes,
`_{dim}_def_key` structural identity, attr columns) and produces a
[`ChunkPlan`](`dascore.utils.chunk.ChunkPlan`) — an outputs table (one row
per output patch) plus a members table binding each output to trimmed
slices of source patches. No patch data is touched; assembly happens later.

Portions of the interval/instruction math were ported from the old
`ChunkManager` (now removed) with the spec's adjudicated corrections
applied; `Spool.chunk` runs on these plans.
"""

from __future__ import annotations

import hashlib
import inspect
import math
import numbers
import warnings
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import replace
from datetime import timedelta
from fractions import Fraction
from itertools import pairwise, repeat
from pathlib import Path
from typing import Any, Literal, NamedTuple

import numpy as np
import pandas as pd

import dascore as dc
from dascore.constants import CONFLICT, attr_conflict_description
from dascore.core.coords import (
    _GRID_RTOL,
    _GRID_ULPS,
    _MIN_FRACTION_TICKS,
    Grid,
    _grid_coord,
    _linspace_labels,
    _onto_grid,
    _reaches_end,
    get_coord,
)
from dascore.exceptions import (
    ChunkError,
    CoordError,
    CoordMergeError,
    DASCoreError,
    InvalidSpoolQueryError,
    MissingPatchError,
    ParameterError,
    UnitError,
)
from dascore.units import (
    Quantity,
    convert_units,
    get_byte_count,
    get_quantity,
    is_data_size,
)
from dascore.utils._explicit_ranges import (
    ExplicitRanges,
    explicit_ranges,
    known_coordinates,
)
from dascore.utils.attrs import known_only, validate_conflict
from dascore.utils.chunk import _GRID_SNAP_RTOL, _READ_PAD, ChunkPlan, get_intervals
from dascore.utils.docs import compose_docstring
from dascore.utils.gaps import (
    DEFAULT_TOLERANCE,
    GapTolerance,
    _quantity_to_dim_value,
)
from dascore.utils.misc import (
    _CanonicalRange,
    express_range_for_coord,
    get_middle_value,
    is_range,
    order_range_tuple,
    stated_units,
)
from dascore.utils.pd import (
    adjust_segments,
    get_dim_names_from_columns,
    get_interval_columns,
)
from dascore.utils.time import (
    _MAX_NS,
    is_datetime64,
    is_timedelta64,
    to_datetime64,
    to_float,
    to_int,
    to_timedelta64,
)
from dascore.warnings import DASCoreWarning

# Columns which never participate in conflict policing and never carry to
# outputs: source bookkeeping (outputs are not file rows) and the two
# lineage ids, which every patch states differently and a merged patch
# folds from its members rather than inheriting from any one of them.
_SOURCE_COLUMNS = (
    "source_path",
    "source_format",
    "source_version",
    "source_patch_key",
    "origin_id",
    "data_id",
    # The ids' former names, which attrs pickled before the rename hold.
    "patch_id",
    "processing_id",
)
_PATCH_LOCAL_EMPTY = "_patch_local_empty"


class _NoOutputError(ChunkError):
    """No stretch is long enough to give one output."""


def _exact(run) -> bool:
    """Whether a run record's step, if any, is not rounded off its true spacing."""
    span = run.max - run.min
    rounds = run.step is not None and not isinstance(span, float)
    return not rounds or (run.count - 1) * abs(run.step) == span


def _places(run) -> bool:
    """Whether a run record says where each of its labels is, to the tick."""
    ticks = run.step is not None and not isinstance(run.max - run.min, float)
    return ticks and _exact(run)


def _inside(run, low, high):
    """
    A run's first and last labels from ``low`` to ``high``.

    A bound stands in for a label the run can't place.
    """
    low, high, start = max(run.min, low), min(run.max, high), run.min
    if low > high or run.count < 2 or not _places(run):
        return low, high
    size = abs(run.step)
    first, last = (low - start) // size, (high - start) // size
    first += start + first * size < low
    return start + first * size, start + last * size


def unseen_cuts(df, dim: str, residuals, indexed, key, planned=()) -> set:
    """
    The ``key`` of each row whose labels on ``dim`` only a read can tell.

    The index holds the ends of a coordinate with no step and its runs
    (``indexed``, as for `with_runs`). A row a selection cut states the
    selection's bounds, or what it held before, rather than the ends of
    what it keeps, unless each run cut by a range places its labels.
    ``planned`` names the outputs of plans made after such a cut.
    """
    lo, hi, step = (f"{dim}_{x}" for x in ("min", "max", "step"))
    if not (residuals or planned) or not {lo, hi, step} <= set(df.columns):
        return set()
    trimmed = df.get("_modified", pd.Series(False, index=df.index))
    trimmed = trimmed.fillna(False).to_numpy(dtype=bool)
    stepless = df[step].isna().to_numpy()
    ranged, blind = np.zeros((2, len(df)), dtype=bool)
    if planned:
        blind |= stepless & df[key].isin(planned).to_numpy()
    for coords, samples, relative in residuals:
        local = samples or relative  # marks no row it trims
        for name, value in coords.items():
            if local and type(value[0]) in (int, float) and value == (0, None):
                continue  # it keeps every label
            if name == dim and local:
                blind |= stepless
            elif name == dim:
                ranged |= stepless & trimmed
            elif (dims := df.get(f"_{name}_dims")) is not None:
                on = [x for x in dims.dropna().unique() if dim in x.split(",")]
                unplaced = stepless | df[f"{name}_step"].isna().to_numpy()
                blind |= dims.isin(on).to_numpy() & unplaced & (trimmed | local)
    usable = df[lo].notna().to_numpy() & _structural(df, dim)
    out = set()
    for num in np.flatnonzero((ranged | blind) & usable):
        row = df.iloc[num]
        if isinstance(row[lo], str):
            continue  # text has no runs to place
        runs = None if blind[num] else indexed.get(row[key])
        kept = [x for x in runs or () if x.max >= row[lo] and x.min <= row[hi]]
        cut = [x for x in kept if x.min < row[lo] or x.max > row[hi]]
        # one segment left states its grid, which a rounded step can't
        alone = len(kept) == 1 and not _exact(kept[0])
        if runs is None or alone or not all(map(_places, cut)):
            out.add(row[key])
    return out


def _stretches(df, dim: str, indexed, read, key="_patch_row", loads=False, exact=False):
    """
    The rows cut between their segments, and each segment clipped to its row.

    Returns the positions of the rows cut, and ``(position, low, high,
    step, first, grid)`` for each segment which survives its row's
    envelope, ``first`` being the segment's first label, or None where its
    stated step is rounded off its true spacing, so no lattice counts from
    it. ``loads`` says ``read`` gives a coordinate as its row loads, whose
    segments are the row's own, however few; each states the ``grid`` its
    ends and step round, as the index does for a coordinate of one. With
    ``exact`` it also reads the coordinates whose segments the index rounds.
    """
    lo, hi = f"{dim}_min", f"{dim}_max"
    cut, out = [], []
    if not indexed or df.empty or not {lo, hi, "_patch_row"} <= set(df.columns):
        return cut, out
    candidates = df[key].isin(list(indexed)) & df[lo].notna()
    for index in np.flatnonzero(candidates.to_numpy()):
        row = df.iloc[index]
        stretches, own, runs = indexed[row[key]], False, repeat(None)
        if stretches is not None and not pd.isnull(row.get(f"{dim}_step")):
            continue  # a plan's member which is one segment, on its own grid
        rounded = exact and stretches and not all(map(_exact, stretches))
        coord = read(row) if rounded or stretches is None else None
        if rounded and coord is not None and not (coord.sorted or coord.reverse_sorted):
            coord = None  # patches overlap, whose segments only the index tells apart
        if coord is not None:
            stretches, own = coord._run_records() if len(coord) else (), loads
            runs = coord.runs if own else runs
        if stretches is None or (len(stretches) < 2 and not own):
            continue
        cut.append(index)
        for stretch, run in zip(stretches, runs):
            low, high = stretch.min, stretch.max
            if not own:
                low, high = _inside(stretch, row[lo], row[hi])
            elif rounded:  # a plan's member holds its part of its output's
                low, high = max(low, row[lo]), min(high, row[hi])
            grid = _grid_terms(run)
            first = stretch.min if grid or _exact(stretch) else None
            if low <= high:
                out.append((index, low, high, stretch.step, first, grid))
    return cut, out


def with_runs(
    df,
    dim: str,
    indexed,
    read,
    modified=False,
    key="_patch_row",
    whole=False,
    exact=False,
):
    """
    The relation with each row cut into its coordinate's segments.

    ``indexed`` maps a ``_patch_row`` to the run records its index states
    (None where it can't say which labels the row keeps), and ``read``
    returns a row's coordinate, as it loads, in that case. Each segment is
    the row with the segment's envelope and step, clipped to the row's own
    envelope, so a selection trims it; a row none of whose segments survive
    the clip lies in a gap and is dropped. ``modified`` marks the
    stretches to load as selections of their patch, and `coalesce_runs`
    reads the stretches landing in one output back as one member. ``key``
    names the column ``indexed`` is keyed by. ``whole`` keeps each row in
    one piece, from its first segment to its last, and ``exact`` reads the
    coordinates whose segments the index states rounded.
    """
    cut, stretches = _stretches(df, dim, indexed, read, key, loads=True, exact=exact)
    if not cut:
        return df
    if whole:
        pieces = {}
        for index, low, high, *rest in stretches:
            if index in pieces:  # several segments share no step
                _, a, b, _, first, _ = pieces[index]
                low, high, rest = min(a, low), max(b, high), (None, first, None)
            pieces[index] = (index, low, high, *rest)
        stretches = list(pieces.values())
    split = df.iloc[[x[0] for x in stretches]].copy()
    names = (f"{dim}_min", f"{dim}_max", f"{dim}_step")
    # ends of several kinds, held as objects, keep each segment's step in its kind
    like = df if df[names[0]].dtype != object else df[[]]
    for num, col in enumerate(names, start=1):
        _set_column(split, col, [x[num] for x in stretches], like)
    # each stretch's samples count from its own first label, on its own grid
    grid, grids = f"_{dim}_grid", [x[5] for x in stretches]
    # a series, since a cell may be a tuple
    split[grid] = pd.Series(grids, index=split.index, dtype=object)
    split[f"_{dim}_source_envelope"] = [{names[0]: x[4], grid: x[5]} for x in stretches]
    # a segment is no longer its source's whole range
    ends = [f"_{dim}_src_{x}" for x in ("low", "high", "step")]
    split = split.drop(columns=ends, errors="ignore")
    if modified:
        split["_modified"] = True
    kept = df.drop(index=df.index[cut])
    out = pd.concat([kept, split], ignore_index=True)
    # each row's segments where the row stood, so kinds keep their order
    at = np.delete(np.arange(len(df)), cut).tolist() + [x[0] for x in stretches]
    out = out.iloc[np.argsort(at, kind="stable")].reset_index(drop=True)
    if out[names[0]].dtype.kind in "Mm" and out[names[2]].dtype == object:
        # rows stating no step held objects, so segments' steps join them as
        # objects; hold them as durations, the missing ones as NaT
        out[names[2]] = pd.to_timedelta(out[names[2]])
    if modified:
        out["_modified"] = out["_modified"].astype("boolean").fillna(False).astype(bool)
    return out


def _refuse_text(low: pd.Series, name: str, what: str) -> None:
    """Raise if any of a dimension's envelopes starts with a text label."""
    if low.dtype.kind == "O" and any(isinstance(x, str) for x in low):
        msg = f"{what} numbers or times, but the dimension {name!r} holds text."
        raise ParameterError(msg)


def with_labels(df: pd.DataFrame, dim: str, read) -> pd.DataFrame:
    """
    The relation with each row stating no step on ``dim`` holding its labels.

    The index holds only the ends of such a coordinate, so ``read(row)``
    gives a row's coordinate as it loads, or None where its source can't
    say. The row's labels inside its envelope ride as stored (the dtype
    and order selecting them infers a step in) as ``_{dim}_labels``, its
    envelope narrows to them, and a row holding none, as where its file was
    replaced since the index saw it, is dropped.
    """
    lo, hi, step = (f"{dim}_{x}" for x in ("min", "max", "step"))
    if df.empty or not {lo, hi, step} <= set(df.columns):
        return df
    stepless = (df[step].isna() & df[lo].notna()).to_numpy() & _structural(df, dim)
    if not stepless.any():
        return df
    _refuse_text(df.loc[stepless, lo], dim, "Patches are chunked along")
    held, empty = {}, []
    lows, highs = (df[x].astype(object).to_numpy(copy=True) for x in (lo, hi))
    for num in np.flatnonzero(stepless):
        if (coord := read(df.iloc[num])) is not None:
            values = np.asarray(coord.values)
            values = values[(values >= lows[num]) & (values <= highs[num])]
            held[df.index[num]] = values
            if not len(values):
                empty.append(df.index[num])
                continue
            lows[num], highs[num] = values.min(), values.max()
    out = df.copy()
    _set_column(out, lo, lows, df)
    _set_column(out, hi, highs, df)
    out[f"_{dim}_labels"] = pd.Series(held, index=out.index, dtype=object)
    return out.drop(index=empty)


def clip_to_runs(df: pd.DataFrame, dim: str, indexed, read) -> pd.DataFrame:
    """
    The relation with each row's envelope narrowed to the samples it holds.

    A row whose envelope a selection trimmed may start or end in a hole of
    its coordinate; its envelope shrinks to the stretches the trim reaches,
    and a row reaching none lies in a hole and is dropped. Arguments are as
    for `with_runs`.
    """
    cut, stretches = _stretches(df, dim, indexed, read)
    if not cut:
        return df
    columns = ["row", "low", "high", "step", "first", "grid"]
    reached = pd.DataFrame(stretches, columns=columns)
    bounds = reached.groupby("row").agg(low=("low", "min"), high=("high", "max"))
    out = df.copy(deep=False)
    rows = bounds.index.to_numpy(dtype=np.int64)
    for col, values in ((f"{dim}_min", bounds["low"]), (f"{dim}_max", bounds["high"])):
        column = out[col].astype(object).to_numpy(copy=True)
        # as objects, so times stay times in a column holding several kinds
        column[rows] = values.astype(object).to_numpy()
        _set_column(out, col, column, df)
    empty = sorted(set(cut) - set(rows.tolist()))
    return out.drop(index=out.index[empty])


def _set_column(frame: pd.DataFrame, col: str, values, like: pd.DataFrame) -> None:
    """Set a column of python values, in the dtype ``like`` holds it in."""
    column = pd.Series(list(values), index=frame.index, dtype=object)
    dtype = like[col].dtype if col in like.columns else np.dtype(object)
    frame[col] = column if dtype == np.dtype(object) else column.astype(dtype)


def coalesce_runs(plan: ChunkPlan, working: pd.DataFrame) -> ChunkPlan:
    """
    Merge each output's consecutive members cut from one patch's runs.

    A patch cut by `with_runs` plans stretch by stretch (its rows share one
    `_patch_row`), so a hole can end an output; the stretches landing in
    one output are read from their patch once, as one member spanning
    them.
    """
    members = plan.members
    ids = working["_patch_row"]
    split = set(ids[ids.duplicated(keep=False)])
    if not split or members.empty:
        return plan
    lo, hi = f"{plan.dim}_min", f"{plan.dim}_max"
    out, pid = members["output_id"], members["_patch_row"]
    same = (out == out.shift()) & (pid == pid.shift()) & pid.isin(split)
    if not same.any():
        return plan
    piece = (~same).cumsum()
    merged = members[~same].copy()
    merged[lo] = members.groupby(piece, sort=False)[lo].min().to_numpy()
    merged[hi] = members.groupby(piece, sort=False)[hi].max().to_numpy()
    merged["_held"] = members.groupby(piece, sort=False)["_held"].sum().to_numpy()
    return replace(plan, members=merged.reset_index(drop=True))


def stack_plans(plans: Sequence[ChunkPlan]) -> ChunkPlan:
    """One plan of several plans' outputs, each numbered after those before."""
    # a plan numbers its windows, and skips those holding nothing
    counts = (x.outputs["output_id"].max() + 1 if len(x.outputs) else 0 for x in plans)
    offsets = np.cumsum([0, *list(counts)[:-1]])

    def _stack(attr):
        frames = (getattr(x, attr) for x in plans)
        moved = (
            x.assign(output_id=x["output_id"] + y) for x, y in zip(frames, offsets)
        )
        return pd.concat(moved, ignore_index=True)

    return replace(plans[0], outputs=_stack("outputs"), members=_stack("members"))


def _kind_codes(df: pd.DataFrame, names: Sequence[str]) -> pd.Series:
    """
    Label each row by kind: rows sharing a label hold equal values.

    A plan partitions a whole relation at once, which needs an
    equivalence relation, so kind values are compared for equality: a
    missing value (null or "") is a value like any other, equal to
    another missing one and nothing else. `known_only` is what makes the
    two spellings one value.
    """
    names = list(names)
    if not names or df.empty:
        return pd.Series(0, index=df.index, dtype=np.int64)
    values = known_only(df[names].astype(object))
    return values.groupby(names, dropna=False, sort=False).ngroup()


def _resolve_group_attrs(group, columns) -> tuple[str, ...]:
    """Resolve the group attrs: per-call > config; explicit names must exist."""
    # A name repeated says nothing twice; deduping here keeps it out of the
    # recorded params as well as out of the groupby, which cannot take
    # duplicate labels.
    if group is not None:
        group = (group,) if isinstance(group, str) else tuple(group)
        if missing := [x for x in group if x not in columns]:
            msg = (
                f"group attribute(s) {missing} do not exist on any patch in the spool."
            )
            raise InvalidSpoolQueryError(msg)
        return tuple(dict.fromkeys(group))
    # Config (and default) names are best-effort.
    names = (x for x in dc.get_config().patch_kind_attrs if x in columns)
    return tuple(dict.fromkeys(names))


def _adjust_to_range(df, name, bounds):
    """
    Trim envelopes by one range, keeping whole a row only rounding parts from it.

    `_cut_to_samples` leaves such a row the label at that end.
    """
    out = adjust_segments(df, ignore_bad_kwargs=True, **{name: bounds})
    columns = [f"{name}_min", f"{name}_max", f"{name}_step", f"_{name}_coord_dtype"]
    if len(out) == len(df) or not set(columns) <= set(df):
        return out
    lost, bounds = df[~df.index.isin(out.index)], order_range_tuple(bounds)
    near = [
        any(
            bound is not None and _reaches_end(end, bound, *row)
            for end, bound in zip(row[1::-1], bounds, strict=True)
        )
        for row in zip(*(lost[x] for x in columns), strict=True)
    ]
    if not any(near):
        return out
    return pd.concat([out, lost[near].assign(_modified=True)]).sort_index()


def _adjust_unit_segments(df, name, canonical):
    """Trim envelopes by a canonical range expressed in each row's units."""
    unit_col = f"_{name}_units"
    if df.empty:
        return df
    if unit_col not in df.columns:
        return _adjust_to_range(df, name, canonical.magnitudes)
    pieces = []
    for unit, sub in df.groupby(df[unit_col], dropna=False, sort=False):
        if unit is None or pd.isnull(unit) or unit == "":
            rng = canonical.magnitudes
        else:
            rng = canonical.magnitudes_in(str(unit))
        pieces.append(_adjust_to_range(sub, name, rng))
    return pd.concat(pieces).sort_index()


def _adjust_absolute_envelopes(df, coords):
    """Project one absolute coordinate selection onto relation envelopes."""
    for name, value in coords.items():
        # A row lacking the coordinate loads untrimmed (see
        # `apply_exact_residuals`), so its envelopes stand as they are. The
        # stored dtype marks a held coordinate; the identity key does not,
        # being null for one with no data id.
        column = df.get(f"_{name}_coord_dtype")
        missing = np.zeros(len(df), bool) if column is None else column.isna().values
        lacking = df[missing] if missing.any() else None
        held = df if lacking is None else df[~missing]
        if isinstance(value, _CanonicalRange):
            held = _adjust_unit_segments(held, name, value)
        elif is_range(value):
            held = _adjust_to_range(held, name, value)
        df = held
        if lacking is not None:
            lacking = lacking.assign(_modified=lacking.get("_modified", False))
            df = pd.concat([held, lacking]).sort_index(kind="stable")
    return df


def _sharp(steps, dtypes, *values) -> np.ndarray:
    """
    Whether each float grid's labels are known well inside half a step.

    At its precision, where three float allowances reach half a step,
    loading may take a bound to a label other than its nearest
    (`_onto_grid`), so a row can't state which label loads. ``values``
    give the scale the labels round at.
    """
    narrow = pd.Series(dtypes, dtype=object).astype(str).eq("float32").to_numpy()
    steps = np.abs(np.asarray(steps, dtype=np.float64))
    with np.errstate(invalid="ignore"):
        return 6 * _precision(False, steps, narrow, *values) < steps


def _grid_scales(grids) -> np.ndarray:
    """
    The largest value each row's float `Grid` computes a label from, NaN
    for none: a patch cut from a longer grid rounds at that grid's scale.
    """
    return np.array(
        [
            abs(float(x.origin)) + abs(float(x.step_num)) * (x.parent_count or x.count)
            if isinstance(x, Grid)
            else np.nan
            for x in grids
        ]
    )


def _float_terms(grids) -> list[tuple]:
    """
    The terms of each row's float `Grid`, in arrays by the dtype they compute
    in: the rows, the dtype, then start, step, length, first and stride.
    """
    out = []
    dtypes = np.array([np.asarray(x.origin).dtype.str for x in grids])
    for name in np.unique(dtypes):
        rows = np.flatnonzero(dtypes == name)
        dtype, part = np.dtype(name), [grids[x] for x in rows]
        terms = [
            (x.origin, x.step_num, x.parent_count or x.count, x.k0, x.stride)
            for x in part
        ]
        start, step, num, first, stride = (np.array(x)[:, None] for x in zip(*terms))
        out.append(
            (rows, dtype, start.astype(dtype), step.astype(dtype), num, first, stride)
        )
    return out


def _grid_labels(terms, positions) -> np.ndarray:
    """The labels of each row's float grid (`_float_terms`) at its ``positions``."""
    positions = np.asarray(positions, dtype=np.int64)
    out = np.empty(positions.shape, dtype=np.float64)
    for rows, dtype, start, step, num, first, stride in terms:
        at = first + positions[rows] * stride
        with np.errstate(invalid="ignore", divide="ignore"):
            labels = _linspace_labels(start, step, num.astype(dtype), at, dtype)
        out[rows] = np.where(num == 1, start, labels)
    return out


def _nearest_labels(grids, values) -> np.ndarray:
    """The label of each row's float `Grid` nearest each of ``values``."""
    terms, last = _float_terms(grids), np.array([x.count - 1 for x in grids])
    first, final = _grid_labels(terms, np.stack([0 * last, last], axis=1)).T
    with np.errstate(invalid="ignore", divide="ignore"):
        at = np.nan_to_num((np.asarray(values) - first) * last / (final - first))
    return _grid_labels(terms, np.clip(np.rint(at), 0, last)[:, None])[:, 0]


def _set_cells(frame, column, rows, values) -> None:
    """Set the cells of an object column in ``rows`` to values that may be tuples."""
    cells = frame[column].to_numpy(dtype=object, copy=True)
    for position, value in zip(frame.index.get_indexer(rows), values, strict=True):
        cells[position] = value
    frame[column] = cells


def _grid_terms(run) -> tuple | Grid | None:
    """A run's grid as a relation row states it: none for labels or coarse ticks."""
    if isinstance(run, Grid) and run.exact:
        return (*run.canonical()[1:], run.count)
    floats = isinstance(run, Grid) and isinstance(run.step_num, float | np.floating)
    return run if floats else None


def _alike(columns) -> tuple[np.ndarray, np.ndarray]:
    """
    Group the rows alike in every column.

    Returns each row's group, numbered in the order the groups first
    appear, and the position of each group's first row.
    """
    codes = np.zeros(len(columns[0]), dtype=np.int64)
    for values in columns:
        part, found = pd.factorize(values, use_na_sentinel=False)
        codes = pd.factorize(codes * len(found) + part)[0]
    return codes, np.unique(codes, return_index=True)[1]


def _source_on_grid(row: Mapping, name: str, dtype, units):
    """The whole source of a row already trimmed, or None if it doesn't say."""
    grid = row[f"_{name}_grid"]
    if isinstance(grid, Grid):
        return get_coord(runs=(grid,), dtype=dtype, units=units)
    # an exact grid counts from a label only the source's own ends state
    source = row.get(f"_{name}_source_envelope")
    source = source if isinstance(source, dict) else {}
    low, grid = (source.get(x) for x in (f"{name}_min", f"_{name}_grid"))
    if low is None or not isinstance(grid, tuple):
        return None
    *terms, count = grid
    num, den, phase = terms
    # a descending grid starts at its greatest label
    back = (phase + (count - 1) * num) // den if num < 0 else 0
    kind, start = np.dtype(dtype).kind, int(to_int(low)) - back
    if kind in "mM":
        start = np.int64(start).view(f"{kind}8[ns]")
    return _grid_coord(terms, units, start=start, shape=(count,))


def _held_coord(row: Mapping, name: str):
    """
    The samples of ``name`` a relation row holds, or None if it cannot say.

    A plan member holds the part of its source inside its bounds, selected
    as loading selects it, and so does a row already trimmed, which keeps its
    source's grid; any other row holds the coordinate its envelope and grid
    state. A trimmed row not saying where that grid starts states none.
    """
    # Circular import: patch assembly imports the index and its plan utilities.
    from dascore.utils.patch_assembly import (  # noqa: PLC0415
        _as_numpy,
        _cut_coord,
        _sized_coord,
    )

    unit = row.get(f"_{name}_units")
    units = unit if isinstance(unit, str) and unit else None
    if (coord := _cut_coord(row, name, units)) is None:
        # a frame hands times back as pandas scalars, and integers as floats
        grid, stored = (row.get(f"_{name}_{x}") for x in ("grid", "coord_dtype"))
        low, high = (_as_numpy(row.get(f"{name}_{x}")) for x in ("min", "max"))
        if isinstance(stored, str) and np.dtype(stored).kind in "iu":
            low, high = int(low), int(high)
        dtype = np.asarray(low).dtype
        if not isinstance(grid, tuple | Grid) or grid_fits(grid, low, high, dtype):
            coord = _sized_coord(row, name, units=units)
        elif (coord := _source_on_grid(row, name, stored or dtype, units)) is not None:
            coord = coord.select((low, high))[0]
    return None if coord is None or coord._partial else coord


def _on_step(row: Mapping, name: str) -> bool:
    """Whether a row's ends lie whole steps apart, in ticks."""
    cells = (row[f"{name}_{x}"] for x in ("min", "max", "step"))
    low, high, step = (int(to_int(x)) for x in cells)
    return not step or (high - low) % step == 0


def _known_coord(row: Mapping, name: str):
    """
    The very labels a row's patch holds of ``name``, or None.

    Ticks rebuild exactly, counted in the unit their file stores. Floats do
    in the dtype they are stored in, from the grid the index records or one
    needing no rounding even in float32, in which some float64 labels are
    computed. Any other coordinate is known by its ends alone.
    """
    # Circular import: patch assembly imports the index and its plan utilities.
    from dascore.utils.patch_assembly import (  # noqa: PLC0415
        _units_converted,
        coord_at_stored_unit,
    )

    stepless = pd.isnull(row.get(f"{name}_step"))
    held = not (stepless or _units_converted(row, name))
    coord = _held_coord(row, name) if held else None
    if coord is None or (grid := coord._grid) is None:
        return None
    stored = row.get(f"_{name}_coord_dtype")
    stored = np.dtype(stored) if isinstance(stored, str) else coord.dtype
    if coord.dtype.kind in "iumM":
        if not isinstance(row.get(f"_{name}_grid"), tuple) and not _on_step(row, name):
            return None  # its step is rounded, as of a segment the index states
        same = stored == coord.dtype
        return coord if same else coord_at_stored_unit(coord, row, name)
    kind = np.float16 if stored == np.float16 else np.float32
    plain = Grid(kind(grid.origin), kind(grid.step_num), 0, grid.count)
    exact = (plain.origin, plain.step_num) == (grid.origin, grid.step_num)
    exact = exact and plain._float_arithmetic_exact()
    if isinstance(cell := row.get(f"_{name}_grid"), Grid):
        past = grid.labels(0, np.float64) - cell.labels(0, np.float64)
        at = round(float(past / grid.step_num))
        exact |= cell.sliced(at, 1, grid.count) == grid
    if stored.kind != "f" or not exact:
        return None
    return get_coord(runs=(grid,), dtype=stored, units=coord.units)


def _held_codes(source: pd.DataFrame, name: str) -> tuple[np.ndarray, Any, list[str]]:
    """
    Group the rows alike in all their coordinate ``name`` is rebuilt from.

    Rows of a datetime or timedelta coordinate are alike counted from their
    own starts, so an archive of files differing only in when they start is
    one group. Returns each row's group, its start (None where rows group by
    the labels themselves), and the columns the coordinate is rebuilt from.
    """
    low, high, origin = f"{name}_min", f"{name}_max", f"_{name}_source_envelope"
    private = ("grid", "coord_dtype", "units", "units_source", "src_low")
    private += ("src_high", "src_step")
    columns = [low, high, f"{name}_step", *(f"_{name}_{x}" for x in private)]
    columns = [c for c in columns if c in source]
    keys = {c: source[c].to_numpy() for c in columns}
    if origin in source:  # where the grid of a row already trimmed starts
        held = [x if isinstance(x, dict) else {} for x in source[origin]]
        starts = pd.Series([x.get(low) for x in held], dtype=object)
        keys[origin] = starts.astype(source[low].dtype).to_numpy()
        keys["grid"] = [x.get(f"_{name}_grid") for x in held]
        keys["grid"] = pd.Series(keys["grid"], dtype=object).to_numpy()
        columns.append(origin)
    labels = (low, high, origin, f"_{name}_src_low", f"_{name}_src_high")
    labels = [c for c in labels if c in keys]
    first, start = keys[low], None
    if first.dtype.kind in "mM" and all(keys[c].dtype == first.dtype for c in labels):
        with suppress(OverflowError):  # a span longer than nanoseconds count
            keys.update({c: keys[c] - first for c in labels})
            start = first
    return _alike(list(keys.values()))[0], start, columns


class _Windows(NamedTuple):
    """A range which differs row by row."""

    lows: np.ndarray
    highs: np.ndarray


class _Cut(NamedTuple):
    """One selection, and which rows of a relation it may cut."""

    coords: Mapping
    samples: bool
    relative: bool
    rows: np.ndarray

    def at(self, row: int) -> _Cut:
        """The selection as one row has it."""
        coords = {
            x: (y.lows[row], y.highs[row]) if isinstance(y, _Windows) else y
            for x, y in self.coords.items()
        }
        return self._replace(coords=coords)

    def keys(self, name: str, rows, start) -> list[np.ndarray]:
        """
        What ``rows`` holding equal coordinates must share to be cut alike.

        Only an absolute range tells equal coordinates with other starts apart.
        """
        if name not in self.coords or self.samples or self.relative:
            return []
        if isinstance(value := self.coords[name], _Windows):
            return [x[rows] if start is None else x[rows] - start for x in value]
        if start is None:
            return []
        return [np.where(self.rows[rows], start, np.array("NaT", start.dtype))]


class _Kept(NamedTuple):
    """What selections keep of the coordinates a row holds along a dimension."""

    # the least and greatest label of each coordinate they can be told for
    ends: dict
    # the grid of each coordinate whose row states one
    grids: dict
    # whether these are the samples that load; if not, those are among them
    sure: bool
    # whether every sample is kept
    whole: bool
    # whether a range, not only sample positions, cut any
    trimmed: bool
    # whether none is kept, and whether a range left none or was asked of none
    empty: bool
    gone: bool


def _range_ends(ends: tuple, units, value, relative: bool) -> tuple | None:
    """
    A range's bounds inside a coordinate's ``ends``, all that is known of it.

    None where they can't be placed. A range holding nothing has its lower
    bound past its upper.
    """
    try:
        coord = get_coord(data=np.array(ends), units=units)
        value = express_range_for_coord(value, coord)
        low, high = coord._get_slice_tuple(value, relative=relative)
        # a coordinate ignores the NaT an infinite offset makes
        low, high = (None if pd.isnull(x) else x for x in (low, high))
        if low is None or high is None or low <= high:
            low = ends[0] if low is None else max(low, ends[0])
            high = ends[1] if high is None else min(high, ends[1])
    except (DASCoreError, NotImplementedError, TypeError, ValueError):
        return None
    return low, high


def _kept_samples(row: Mapping, names, axis: str, cuts) -> _Kept:
    """
    What ``cuts`` keep of the coordinates ``names`` a row holds along ``axis``.

    Each coordinate's own ``select`` decides, one after another as a
    coordinate manager applies them, and cuts them all by the same samples.
    A selection on a coordinate known by its ends alone cuts samples nothing
    here can name, so nothing after it counts from either end.
    """
    held = {x: _known_coord(row, x) for x in names}
    sizes = [len(x) for x in (held.get(axis), *held.values()) if x is not None]
    held = {x: y for x, y in held.items() if y is not None and len(y) == sizes[0]}
    size = sizes[0] if sizes else 0
    kept, bounds, stands = range(size), {}, {axis}
    sure, trimmed, gone = True, False, False
    for coords, samples, relative, _ in cuts:
        for name in sorted(set(names).intersection(coords)):
            whole = sure and len(kept) == size
            if gone or (size and not kept):
                gone |= not samples
            elif (name in held or (samples and held)) and (
                sure or not (samples or relative)
            ):
                # positions are the same on every coordinate of the dimension
                coord = held.get(name) or next(iter(held.values()))
                coord = coord if whole else coord[kept.start : kept.stop]
                value = express_range_for_coord(coords[name], coord)
                try:
                    index = coord.select(value, samples=samples, relative=relative)[1]
                except (DASCoreError, TypeError, ValueError):
                    index, sure = slice(None), False
                left = kept[index]
                if len(left) < len(kept) or not sure:
                    trimmed, stands = trimmed or not samples, {axis, name}
                kept, gone = left, not (left or samples)
            else:
                old, new = bounds.get(name, _row_ends(row, name)), None
                if name not in held and not samples and (whole or not relative):
                    units = row.get(f"_{name}_units")
                    new = _range_ends(old, units, coords[name], relative)
                    if new == old:
                        continue  # it keeps every label
                    if new is not None:
                        bounds[name], gone = new, new[0] > new[1]
                sure, trimmed = False, trimmed or not samples
                stands = {axis} if new is None else {axis, name}
    empty = gone or bool(size and not kept)
    if empty or not size:
        return _Kept(bounds, {}, sure, sure and not empty, trimmed, empty, gone)
    edges, stop = [kept[0], kept[-1]], kept.stop
    ends = {x: tuple(np.sort(y._get_index_values(edges))) for x, y in held.items()}
    ends = {x: y for x, y in (bounds | ends).items() if sure or x in stands}
    stated = [x for x in held if isinstance(row.get(f"_{x}_grid"), tuple | Grid)]
    grids = {x: _grid_terms(held[x][kept.start : stop]._grid) for x in stated}
    whole = sure and len(kept) == size
    return _Kept(ends, grids, sure, whole, trimmed, False, False)


def _row_ends(row: Mapping, name: str) -> tuple:
    """A row's least and greatest label of ``name``, rounded as its file's are."""
    # Circular import: patch assembly imports the index and its plan utilities.
    from dascore.utils.patch_assembly import _as_numpy  # noqa: PLC0415

    ends = np.array([_as_numpy(row[f"{name}_{x}"]) for x in ("min", "max")])
    stored = row.get(f"_{name}_coord_dtype")
    if isinstance(stored, str) and np.dtype(stored).kind == ends.dtype.kind in "fmM":
        ends = ends.astype(stored)
    return tuple(ends)


def _cut_to_samples(source, out, cuts, riders=True):
    """
    State in ``out`` the samples ``cuts`` keep of each row of ``source``.

    The rows are the same patches, ``out`` with the bounds of its ranges. A
    bound stands where the index can't rebuild the coordinate it cuts; the
    dimension's own then keeps its range, and riders are unknown
    (`unknown_riders`). Rows alike, counted from their own starts where the
    cuts allow, are cut once. ``riders`` False leaves those only the last cut
    trims as they are. Returns the frame and, for each row, whether a range
    cut it, whether it holds no sample and whether a range left it none.
    """
    named = {x for cut in cuts for x in cut.coords}
    dims = {str(c)[1:-5]: source[c] for c in source if str(c).endswith("_dims")}
    # a frame stating no dimensions has each coordinate on its own
    dims |= {x: pd.Series(x, source.index) for x in named - set(dims)}
    dims = {
        x: y.to_numpy(dtype=object) for x, y in dims.items() if f"{x}_min" in source
    }
    out, flags = out.copy(deep=False), np.zeros((3, len(source)), dtype=bool)
    cells = [y for x in sorted(named & set(dims)) for y in pd.unique(dims[x])]
    for axis in dict.fromkeys(x for x in cells if isinstance(x, str)):
        on = {x: y == axis for x, y in dims.items() if (y == axis).any()}
        here = [x for x in cuts if not on.keys().isdisjoint(x.coords)]
        if not riders and here[0] is cuts[-1]:
            on = {x: y for x, y in on.items() if x in here[0].coords}
        hit = [
            x.rows & np.any([on[y] for y in x.coords if y in on], axis=0) for x in here
        ]
        rows = np.flatnonzero(np.any(hit, axis=0))
        if not len(rows):
            continue
        part, keys, starts, columns = source.iloc[rows], [], {}, []
        for name in on:
            codes, starts[name], own = _held_codes(part, name)
            keys.append(np.where(on[name][rows], codes, -1))
            keys += [y for x in here for y in x.keys(name, rows, starts[name])]
            columns += own
        codes, firsts = _alike([*keys, *(x.rows[rows] for x in here)])
        records = zip(*(part[c].iloc[firsts].tolist() for c in columns), strict=True)
        loads = []
        for first, record in zip(rows[firsts], records, strict=True):
            names = [x for x in on if on[x][first]]
            active = [x.at(first) for x in here if x.rows[first]]
            row = dict(zip(columns, record, strict=True))
            loads.append(_kept_samples(row, names, axis, active))
        for flag, kind in zip(flags, ("trimmed", "empty", "gone")):
            flag[rows] |= np.array([getattr(x, kind) for x in loads])[codes]
        ranged = {x for y in here if not y.samples for x in y.coords}
        for name in on:
            mine, start = on[name][rows], starts[name]
            told = [name in x.ends for x in loads]
            # a cut the index can't follow leaves riders in doubt
            doubt = [
                name != axis and not (y or x.whole or x.empty)
                for x, y in zip(loads, told, strict=True)
            ]
            for unknown, lost in enumerate(([x.empty for x in loads], doubt)):
                if (lost := np.array(lost)[codes] & mine).any():
                    _forget(out, name, out.index[rows[lost]], identity=bool(unknown))
            which = np.flatnonzero(told)
            place = np.full(len(loads), -1)
            place[which] = np.arange(len(which))
            at = np.flatnonzero((place[codes] >= 0) & mine)
            if not len(at):
                continue
            picks = place[codes[at]]
            for num, end in enumerate(("min", "max")):
                got = np.array([loads[x].ends[name][num] for x in which])[picks]
                if start is not None:  # each row counts from its own start
                    got = got.astype(start.dtype) + (
                        start[at] - start[firsts[codes[at]]]
                    )
                column = out[f"{name}_{end}"].to_numpy(copy=True)
                column[rows[at]] = got
                out[f"{name}_{end}"] = column
            # one cut by a range keeps its source's, where the row says that starts
            starts_at = {f"_{name}_source_envelope", f"_{name}_src_low"}
            stays = name in ranged and not starts_at.isdisjoint(source)
            if (grid := f"_{name}_grid") in out and not stays:
                exact = [x for x in at if name in loads[codes[x]].grids]
                terms = [loads[codes[x]].grids[name] for x in exact]
                _set_cells(out, grid, out.index[rows[exact]], terms)
        if "," in axis:  # it trims several dimensions, by samples no row says
            cut = rows[~np.array([x.whole for x in loads])[codes]]
            for name in dims.keys() - on.keys():
                rides = np.isin(
                    dims[name][cut], [x for x in axis.split(",") if x != name]
                )
                _forget(out, name, out.index[cut[rides]])
    return out, *flags


def _outward(values, scales, steps, dtypes, sign) -> np.ndarray:
    """
    Float labels moved toward ``sign`` by `_GRID_ULPS` ulp of ``scales``.

    A label rebuilt from a row's start and step can differ in its last
    places from the one that loads, which a patch cut from a longer grid
    counts from its parent's start. ``scales`` is each row's largest
    label in size, the ulp measured in the dtype the file stores. The
    move is never past a read's pad of ``steps``, so it takes in no
    neighbour where an ulp is a step or more.
    """
    out = values.astype(np.float64)
    pads = _READ_PAD * np.abs(np.asarray(steps, dtype=np.float64))
    names = pd.Series(dtypes, dtype=object)
    names = names.where(names.map(lambda x: isinstance(x, str)), "float64").to_numpy()
    for name in pd.unique(names):
        dtype = np.dtype(name) if np.dtype(name).kind == "f" else np.dtype("float64")
        rows = names == name
        ulp = np.spacing(scales[rows].astype(dtype)).astype(np.float64)
        out[rows] += sign * np.fmin(_GRID_ULPS * ulp, pads[rows])
    return out


def _exact_grids(origins, steps, counts, dtypes) -> np.ndarray:
    """
    Whether each float grid's labels need no rounding.

    Labels rebuilt from such a grid's start and step are the ones that
    load, unless the patch was cut from a longer grid that needs rounding
    (`Grid.sliced`), which no row records; those sit an ulp or so off.
    Labels stored narrower than float64 (``dtypes``) are rounded copies of
    the grid's, so never count.
    """
    columns = {"start": origins, "step": steps, "count": counts}
    terms = pd.DataFrame(columns, dtype=np.float64)
    usable = np.isfinite(terms.to_numpy()).all(axis=1) & (terms["count"] >= 1)
    usable &= ~pd.Series(dtypes, dtype=object).isin(("float16", "float32")).to_numpy()
    out = np.zeros(len(terms), dtype=bool)
    if usable.any():
        # one check per distinct grid, numbered as first seen
        kept = terms[usable.to_numpy()]
        codes = kept.groupby(list(columns), sort=False).ngroup().to_numpy()
        exact = [
            Grid(start, step, 0, int(count))._float_arithmetic_exact()
            for start, step, count in kept.drop_duplicates().itertuples(index=False)
        ]
        out[usable.to_numpy()] = np.asarray(exact, dtype=bool)[codes]
    return out


def _forget(frame: pd.DataFrame, name: str, rows, identity=True) -> None:
    """State ``name`` unknown on ``rows``: no range, step or ``identity``."""
    columns = [f"{name}_{x}" for x in ("min", "max", "step")]
    columns += [f"_{name}_def_key"] if identity else []
    frame.loc[rows, [x for x in columns if x in frame]] = None


def unknown_riders(df: pd.DataFrame, name: str) -> np.ndarray:
    """
    Whether each row holds the rider ``name`` with an unknown range.

    A cut rider the index can't place states no range and no identity,
    where a rider whose labels are all NaN states its identity.
    """
    dims = df.get(f"_{name}_dims")
    if dims is None or f"{name}_min" not in df:
        return np.zeros(len(df), dtype=bool)
    key = df.get(f"_{name}_def_key", pd.Series(None, index=df.index, dtype=object))
    out = dims.notna() & (dims != name) & key.isna()
    return (out & df[f"{name}_min"].isna() & df[f"{name}_max"].isna()).to_numpy()


def _kind_parts(df: pd.DataFrame, name="", group=()) -> list[pd.DataFrame]:
    """
    Split rows stating a coordinate in different kinds, each in its own dtype.

    A frame holds such a coordinate's envelope, durations beside numbers
    say, as objects, which arithmetic over the whole column refuses or
    misreads. Empty where no coordinate is held as objects of several kinds.
    Planned along ``name``, a row not stating the coordinate goes with its
    group's one kind (see `_group_codes`).
    """
    names = get_dim_names_from_columns(df)
    groups = ([f"{x}_{end}" for end in ("min", "max", "step")] for x in names)
    groups = [
        x
        for x in groups
        if any(
            df[y].dtype == object
            and pd.api.types.infer_dtype(df[y]) in ("mixed", "mixed-integer")
            for y in x
        )
    ]
    if not groups:
        return []
    # a row's kind is that of the first value its envelope states
    families = [df[x].map(_value_family).to_numpy() for x in groups]
    kinds = [x[np.arange(len(x)), (x != "").argmax(axis=1)] for x in families]
    if name:
        base = _group_codes(df, name, group).to_numpy()
        for num, kind in enumerate(kinds):
            stated = pd.Series(kind).where(kind != "").groupby(base)
            fills = (kind == "") & (stated.transform("nunique") == 1)
            kinds[num] = np.where(fills, stated.transform("first"), kind)
    codes, firsts = _alike(kinds)
    parts = []
    for code, first in enumerate(firsts):
        part = df[codes == code]
        for columns, kind in zip(groups, kinds, strict=True):
            if (kind := kind[first]) in ("datetime", "timedelta", "number"):
                part = _as_kind(part, columns[0][: -len("_min")], kind)
        parts.append(part)
    return parts


def _as_kind(df: pd.DataFrame, name: str, kind: str) -> pd.DataFrame:
    """The frame with ``name``'s range, and its sources' ranges, held as ``kind``."""
    step = "timedelta" if kind == "datetime" else kind
    columns = [f"{name}_{x}" for x in ("min", "max", "step")]
    columns += [f"_{name}_src_{x}" for x in ("low", "high", "step")]
    ends = zip(columns, (kind, kind, step) * 2, strict=True)
    return df.assign(**{x: _coerce(df[x], y) for x, y in ends if x in df})


# The value family of a column of one kind held as objects, by `infer_dtype`.
_INFERRED_FAMILIES = {
    "datetime": "datetime",
    "datetime64": "datetime",
    "timedelta": "timedelta",
    "timedelta64": "timedelta",
    "floating": "number",
    "integer": "number",
    "mixed-integer-float": "number",
}


def _own_dtypes(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """
    The frame with ``name``'s range in its kind's dtype where objects hold it.

    A plan of several kinds holds its members' ranges as objects, and so
    does a slice of them holding one kind, which arithmetic refuses.
    """
    low = df.get(f"{name}_min")
    if low is None or low.dtype != object:
        return df
    kind = _INFERRED_FAMILIES.get(pd.api.types.infer_dtype(low))
    return df if kind is None else _as_kind(df, name, kind)


def patch_local_adjusted_envelopes(
    df: pd.DataFrame, residuals, drop_empty: bool = True, riders: bool = True
) -> pd.DataFrame:
    """
    Replay coordinate residuals onto relation envelopes in call order.

    Absolute and relative residuals trim membership and envelopes. A
    sample selection preserves row membership, but the planner must
    consume its trimmed envelopes or it publishes outputs
    that lie entirely outside the selected samples (phantom empties).
    Negative indices resolve per patch against the envelope-derived
    sample count (rows whose count is unknown keep their envelope as a
    candidacy superset — exactness is always re-applied at load).
    ``drop_empty`` removes rows emptied by sample selection for planning;
    presentation keeps those rows. Relative selections always remove rows
    whose resolved windows are empty.

    ``riders`` False leaves the coordinates the last selection did not
    name, but which share a dimension with one it did, untrimmed: wider
    than what loads, as an envelope may be, and enough to load from. An
    earlier selection still trims them, since a later one selects rows
    by them.
    """
    if residuals and len(parts := _kind_parts(df)) > 1:
        # each kind replays alone, as a spool of that kind would
        outs = [
            patch_local_adjusted_envelopes(x, residuals, drop_empty, riders)
            for x in parts
        ]
        # a kind left alone keeps its dtype
        out = pd.concat([x for x in outs if len(x)] or outs[:1])
        if (empty := out.get(_PATCH_LOCAL_EMPTY)) is not None:
            # a kind whose replay marked no row empty has none
            out[_PATCH_LOCAL_EMPTY] = empty.fillna(False).astype(bool)
        for column in out.columns.intersection(df.columns):
            # a column one dtype held before the split holds it again, so a
            # row stating no step keeps the null it had (NaT beside durations)
            if df[column].dtype != object and out[column].dtype == object:
                cells = out[column]
                out[column] = cells.where(cells.notna(), None).astype(df[column].dtype)
        return out.sort_index(kind="stable")
    source, hit, placed, given = df, [], False, df.get("_modified")
    out = df.copy(deep=False)
    for coords, samples, relative in residuals:
        rows = pd.Series(True, index=out.index)
        if relative and "_data_size" in out:
            out = out[out["_data_size"].ne(0).fillna(True)]
        elif not (samples or relative):
            # a range leaves whole the rows it holds all of, but for those
            # positions may have emptied, and drops those it holds none of:
            # none of the source's, as a bound of the range before can lie
            # just past a label it keeps
            cut = source.loc[out.index].assign(_modified=False)
            cut = _adjust_absolute_envelopes(cut, coords)
            out, rows = out.loc[cut.index], cut["_modified"] | placed
            for end in (f"{x}_{y}" for x in coords for y in ("min", "max")):
                if end in out:
                    old, new = out[end], cut[end]
                    inside = new > old if end.endswith("min") else new < old
                    out = out.assign(**{end: old.where(~inside, new)})
        placed |= samples
        hit.append(rows)
    hit = [x.reindex(out.index).to_numpy() for x in hit]
    cuts = [_Cut(*x, rows=y) for x, y in zip(residuals, hit, strict=True)]
    source = source.loc[out.index]
    out, trimmed, empty, gone = _cut_to_samples(source, out, cuts, riders)
    if not all(samples for _, samples, _ in residuals):
        for name in {x for y in cuts if y.relative for x in y.coords}:
            # size and identity stay unknown where labels are rounded that far
            dtypes = source.get(f"_{name}_coord_dtype", pd.Series(index=source.index))
            trimmed |= dtypes.isin(("float16", "float32")).to_numpy()
            trimmed |= f"{name}_min" not in source
        if given is not None:
            trimmed |= given[out.index].fillna(False).to_numpy(dtype=bool)
        out["_modified"] = trimmed
    if any(samples for _, samples, _ in residuals) and not drop_empty:
        out[_PATCH_LOCAL_EMPTY] = empty & ~gone
        return out[~gone]
    return out[~empty]


def _drop_patch_local_empty(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows whose selected patch is empty from data-bearing plans."""
    empty = df.get(_PATCH_LOCAL_EMPTY)
    return df if empty is None else df[~empty]


def _drop_emptied(df: pd.DataFrame, names, read) -> pd.DataFrame:
    """
    Drop rows a selection of ``names`` left holding no sample, for planning.

    A sample selection marks the rows it empties; a value or relative one
    between two samples leaves an envelope holding none of the row's labels.
    The index holds only the ends of a coordinate stating no step, so such
    a row is judged by its coordinate as ``read(row, name)`` gives it, and
    kept where that is None.
    """
    df = _drop_patch_local_empty(df)
    if "_modified" not in df or df.empty:
        return df
    emptied = []
    for part in _kind_parts(df) or [df]:
        trimmed = part["_modified"].fillna(False).to_numpy(dtype=bool)
        for name in names:
            if not {f"{name}_{x}" for x in ("min", "max", "step")} <= set(part):
                continue
            step = part[f"{name}_step"]
            held = trimmed & _structural(part, name)
            # one with no step is judged by its labels, a rider's too
            rides = part.get(f"_{name}_dims", pd.Series("", index=part.index))
            stepless = held | (trimmed & rides.fillna("").astype(bool).to_numpy())
            stepless &= step.isna().to_numpy()
            for index in part.index[stepless]:
                coord = read(part.loc[index], name)
                if coord is not None and not len(coord):
                    emptied.append(index)
            held &= ~stepless
            if held.any():
                low, high = (part.loc[held, f"{name}_{x}"] for x in ("min", "max"))
                # an envelope a step wide holds a sample; only a narrower one may not
                held[held] = ((high - low) < 2 * step[held].abs()).to_numpy(bool)
            if not held.any():
                continue
            # only the columns a row's lattice is read from: the frame is wide
            own = (f"{name}_", f"_{name}_", "_modified")
            rows = part.loc[held, part.columns.str.startswith(own)]
            emptied += rows.index[_holds_no_sample(rows, name)].tolist()
    return df.drop(index=emptied) if emptied else df


def _holds_no_sample(rows: pd.DataFrame, name: str) -> np.ndarray:
    """Whether no label of each row's lattice lies inside its envelope."""
    lattice = _sample_lattices(rows, name)
    base, stride, den, phase, *_ = lattice
    lows, highs = (rows[f"{name}_{x}"].to_numpy() for x in ("min", "max"))
    if lows.dtype.kind in "Mm":  # ticks, as the lattice counts them
        lows, highs = to_int(lows), to_int(highs)
    grid = (base, np.where(stride > 0, stride, 1), den, phase)
    if lows.dtype.kind == "f":  # positions: a bump on a large label rounds away
        slack = _precision(False, grid[1], _narrow(rows, name), lows, highs) / grid[1]
        first = np.ceil((lows - base) / grid[1] - slack)
        last = np.floor((highs - base) / grid[1] + slack)
    else:
        first = _lattice_label(lows, grid)
        last = _lattice_label(highs + 1, grid, before=True)
    return (stride > 0) & (first > last)


def _ensure_patch_row(df: pd.DataFrame) -> pd.DataFrame:
    """Attach the positional identity fallback for plain dataframes."""
    if "_patch_row" in df.columns:
        return df
    return df.assign(_patch_row=np.arange(len(df)))


def _other_dims(df: pd.DataFrame, name: str) -> list[str]:
    """Return the name of every non-chunked dimension."""
    dim_names: set[str] = set()
    if "dims" in df.columns:
        for dims_str in df["dims"].dropna().unique():
            dim_names.update(str(dims_str).split(","))
    dim_names.discard(name)
    return sorted(dim_names)


def _dim_key(df: pd.DataFrame, dim: str) -> pd.Series:
    """
    What tells the rows' coordinates of ``dim`` apart, "" where it is no dimension.

    A coordinate of that name is non-dimensional there, which `conflict` polices.
    """
    key = df.get(f"_{dim}_def_key", pd.Series(None, index=df.index))
    key = key.astype(object).where(_structural(df, dim), "")
    ends = [df[x] for x in (f"{dim}_{y}" for y in ("min", "max", "step")) if x in df]
    if len(ends) == 3 and (unnamed := key.isna()).any():
        # a re-planned output states no identity; its envelope says what it
        # is, which is enough to tell two of them apart
        envelopes = df.groupby(ends, dropna=False, sort=False).ngroup()
        key = key.where(~unnamed, envelopes)
    return key


def _sampling_group(step: pd.Series, tolerance: float, base=None) -> pd.Series:
    """
    Label rows whose steps are within relative tolerance (spec 2.3).

    Steps group by orientation (sign) first, then by magnitude against a
    stable group anchor: a group opens at its smallest magnitude and
    admits members up to ``anchor * (1 + tolerance)``, so a chain of
    individually-close steps can never drift a group's endpoints past
    the tolerance. Unknown (NaN) steps share one group. Rows of another
    ``base`` code, if codes are given, are labelled apart.
    """
    col = to_float(step.values)
    sign, mag = np.nan_to_num(np.sign(col), nan=2), np.abs(col)
    base = np.zeros(len(col), np.int64) if base is None else base.to_numpy()
    # base- then orientation-major, magnitude-minor; unknown steps come last
    order = np.lexsort((mag, sign, base))
    mag, limit = mag[order], 1 + tolerance
    opens = np.diff(base[order], prepend=-1) != 0
    opens |= np.diff(sign[order], prepend=0) != 0
    starts = np.flatnonzero(opens)
    ends = np.r_[starts, len(col)][1:]
    splits = mag[ends - 1] > mag[starts] * limit  # few: the rest are one group
    for i, end in zip(starts[splits], ends[splits]):
        while i < end:
            opens[i] = True
            i += max(np.searchsorted(mag[i:end], mag[i] * limit, side="right"), 1)
    labels = np.empty(len(col), dtype=np.int64)
    labels[order] = np.cumsum(opens) - 1
    return pd.Series(labels, index=step.index)


def _cell_tolerance(tolerance: GapTolerance | None, sub, name):
    """Resolve an absolute tolerance into one cell's own units."""
    if tolerance is None:
        return None
    units = sub[f"_{name}_units"].iloc[0] if f"_{name}_units" in sub else ...
    return tolerance.resolve(sub[f"{name}_min"].dtype, units, name)


def _adopt_lone_steps(df: pd.DataFrame, name: str, cells: pd.Series):
    """
    The relation with every lone sample planned at its cell's step.

    `_cell_labels` puts a step-less lone sample in its cell's one
    sampling; planning it at that step has continuity, gap reports and
    sizing all treat it as one sample of that sampling. The median keeps
    the choice independent of row order. `_{name}_adopted` marks those
    rows, whose published step stays unknown.
    """
    step = df[f"{name}_step"]
    if not step.isna().any():
        return df
    stated = step.groupby(cells).transform("median")
    adopted = step.isna() & stated.notna()
    return df.assign(
        **{f"{name}_step": step.fillna(stated), f"_{name}_adopted": adopted}
    )


def _published(steps: np.ndarray, adopted: np.ndarray) -> np.ndarray:
    """Steps as their rows state them: an adopted one is unknown again."""
    if not adopted.any():
        return steps
    unknown = np.array([np.nan]).astype(steps.dtype)
    return np.where(adopted, unknown, steps)


def _normalize_chunk_units(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """
    Re-express the chunk dim's envelopes in one unit per dimensionality.

    Envelope columns are stored in each coordinate's original units, so
    compatible spellings (metres beside feet) are not directly
    comparable. Rows sharing a dimensionality convert to the unit of
    their first row — ordered by (envelope min in base units, patch row),
    the same deterministic order partitions present in — so continuity
    and instruction math stay valid and the plan speaks one unit per
    partition. The rewritten ``_{name}_units`` column tells assembly
    (and quantity-valued sizes) which unit that is. Unitless rows are
    untouched and never grouped with unitful ones.

    Steps convert as deltas (an affine unit's offset must not shift a
    difference), which the min+step round trip provides.
    """
    unit_col = f"_{name}_units"
    if unit_col not in df.columns:
        return df
    # Only numeric envelopes are stored per spelling and so need this;
    # time-like ones are canonical nanoseconds whatever unit the
    # coordinate names, and converting them as floats would raise.
    if not pd.api.types.is_numeric_dtype(df[f"{name}_min"]):
        return df
    units = df[unit_col]
    present = units.notna() & (units != "")
    distinct = set(units[present])
    if len(distinct) < 2:
        return df
    buckets: dict[str, list[str]] = {}
    for unit in distinct:
        quantity = get_quantity(unit)
        # null and empty spellings were filtered out above, so every
        # remaining one names a real unit
        assert quantity is not None
        buckets.setdefault(str(quantity.to_base_units().units), []).append(unit)
    min_name, max_name, step_name = f"{name}_min", f"{name}_max", f"{name}_step"
    df = df.copy()
    for base, spellings in buckets.items():
        if len(spellings) < 2:
            continue
        rows = present & units.isin(spellings)
        sub = df.loc[rows]
        base_min = pd.Series(np.nan, index=sub.index)
        for unit in spellings:
            idx = sub.index[sub[unit_col] == unit]
            values = sub.loc[idx, min_name].to_numpy(dtype=float)
            base_min.loc[idx] = convert_units(values, to_units=base, from_units=unit)
        order = pd.DataFrame({"_min": base_min, "_pid": sub["_patch_row"]}).sort_values(
            ["_min", "_pid"], kind="stable"
        )
        target = str(df.at[order.index[0], unit_col])
        for unit in spellings:
            if unit == target:
                continue
            idx = sub.index[sub[unit_col] == unit]
            mins = df.loc[idx, min_name].to_numpy(dtype=float)
            maxs = df.loc[idx, max_name].to_numpy(dtype=float)
            new_min = convert_units(mins, to_units=target, from_units=unit)
            df.loc[idx, min_name] = new_min
            df.loc[idx, max_name] = convert_units(
                maxs, to_units=target, from_units=unit
            )
            if step_name in df.columns:
                steps = df.loc[idx, step_name].to_numpy(dtype=float)
                stepped = convert_units(mins + steps, to_units=target, from_units=unit)
                df.loc[idx, step_name] = stepped - new_min
            if (origin := f"_{name}_source_envelope") in df.columns:
                # where a trimmed row's grid starts is a label, as its min is
                held = df.loc[idx, origin].tolist()
                firsts = [
                    x.get(min_name) if isinstance(x, dict) else None for x in held
                ]
                firsts = np.array(firsts, dtype=float)
                firsts = convert_units(firsts, to_units=target, from_units=unit)
                moved = [
                    x if np.isnan(y) else {**x, min_name: y}
                    for x, y in zip(held, firsts, strict=True)
                ]
                df.loc[idx, origin] = pd.Series(moved, index=idx, dtype=object)
            if (col := f"_{name}_labels") in df.columns:  # read in their own unit
                held = [
                    convert_units(x, to_units=target, from_units=unit)
                    if isinstance(x, np.ndarray)
                    else x
                    for x in df.loc[idx, col]
                ]
                df.loc[idx, col] = pd.Series(held, index=idx, dtype=object)
            if f"_{name}_coord_dtype" in df.columns:  # converted labels are floats
                df.loc[idx, f"_{name}_coord_dtype"] = "float64"
            if (col := f"_{name}_grid") in df.columns:  # it counts the old unit
                _set_cells(df, col, idx, [None] * len(idx))
        df.loc[rows, unit_col] = target
    return df


def _partition_unit(df: pd.DataFrame, name: str, row: int) -> str:
    """The unit a partition's envelope is stated in, or "" if it states none."""
    col = df.get(f"_{name}_units")
    unit = None if col is None else col.iloc[row]
    return "" if pd.isnull(unit) else str(unit)


def _validate_on_missing_dim(on_missing_dim) -> None:
    """Reject an on_missing_dim value that is neither policy."""
    if on_missing_dim not in ("raise", "drop"):
        msg = f"on_missing_dim must be 'raise' or 'drop', got {on_missing_dim!r}"
        raise ParameterError(msg)


def _names_dim(dims: pd.Series, name: str) -> np.ndarray:
    """
    Whether each comma-joined dims cell names ``name``; never a non-text one.

    Decided once per distinct cell: a relation repeats a few signatures.
    """
    codes, distinct = pd.factorize(dims)
    names = [isinstance(x, str) and name in x.split(",") for x in distinct]
    # a null cell's code is -1, which picks the trailing False
    return np.array([*names, False], dtype=bool)[codes]


def _prepare_relation(
    df: pd.DataFrame,
    name: str,
    on_missing_dim: str,
    dim_label: str = "chunk dimension",
    operation: str = "chunking",
) -> pd.DataFrame:
    """
    Ready a flat relation for planning or reporting along ``name``.

    Attaches patch rows, re-spells compatible units, then applies the
    `on_missing_dim` policy. Missing envelopes, and patches carrying the
    name only as a non-dimensional coordinate (spec 7 / D2), both count
    as missing: envelope presence is not enough, because auxiliary
    coordinates index their envelopes too but their patches cannot be
    trimmed or merged *along* the name.

    `dim_label` and `operation` word the error for the caller; a typo in
    `on_missing_dim` raises here rather than silently taking the drop
    branch, which would truncate exactly the report the user asked for.
    """
    _validate_on_missing_dim(on_missing_dim)
    min_name, max_name = f"{name}_min", f"{name}_max"
    df = _ensure_patch_row(df)
    df = _normalize_chunk_units(df, name)
    null_rows = pd.isnull(df[min_name]) | pd.isnull(df[max_name])
    if "dims" in df.columns:
        not_a_dim = pd.Series(~_structural(df, name), index=df.index)
    else:
        not_a_dim = pd.Series(False, index=df.index)
    unusable = null_rows | not_a_dim
    if not unusable.any():
        return df
    if on_missing_dim == "raise":
        bad = df.loc[unusable, "_patch_row"].tolist()
        rides = int((not_a_dim & ~null_rows).sum())
        detail = (
            f" ({rides} of them carry {name!r} only as a non-dimensional "
            f"coordinate; {operation} is defined on dimensions)"
            if rides
            else ""
        )
        msg = (
            f"{int(unusable.sum())} patch(es) lack the {dim_label} "
            f"{name!r}{detail} (patch rows {bad[:5]}...). Pass "
            "on_missing_dim='drop' to exclude them."
        )
        raise ChunkError(msg)
    # the rows left may hold one kind of several, still as objects
    return _own_dtypes(df[~unusable], name)


def _cell_columns(df, name) -> list[str]:
    """
    Return the structural columns whose values decide a cell.

    The kind attrs and the other dimensions decide it too, but through
    `_kind_codes` and `_dim_key` rather than their own values, so they are
    not listed here.
    """
    cols = []
    if "dims" in df.columns:
        cols.append("dims")
    # The chunked dim's units partition too. Envelopes are native, but
    # _normalize_chunk_units has already re-spelled every compatible
    # unit family to one unit, so partitioning on the string is exactly
    # partitioning on dimensionality — a metre patch and a seconds
    # patch with contiguous magnitudes stay apart. Unitless (NULL)
    # stays its own group — assembly cannot merge unitless with unitful
    # coordinates either.
    if (unit_col := f"_{name}_units") in df.columns:
        cols.append(unit_col)
    # A name repeated in `group` would repeat the column, and a frame
    # with duplicate labels cannot be grouped or sorted.
    return list(dict.fromkeys(cols))


def _group_codes(df, name, group_attrs) -> pd.Series:
    """
    Number the groups of rows alike in kind and structure (spec 2.1, 2.2).

    A group plans as it would alone, whatever other rows the relation holds.
    """
    keys = [_kind_codes(df, [x for x in group_attrs if x in df.columns])]
    keys += [df[x] for x in _cell_columns(df, name)]
    keys += [_dim_key(df, x) for x in _other_dims(df, name)]
    return df.groupby(keys, dropna=False, sort=False).ngroup()


def _cell_labels(df, name, group_attrs, sampling_tolerance) -> pd.Series:
    """
    Label the cells a partition's continuity runs live inside (spec 2).

    A cell holds the rows which could combine if only their envelopes
    lined up: the same kind, dims signature, structural def keys of the
    non-chunked dimensions, chunk-dim units, and sampling group.
    Continuity is then evaluated *within* a cell, so unrelated patches
    can never bridge (or fabricate) a gap.
    """
    start, stop, step = get_interval_columns(df, name)
    base = _group_codes(df, name, group_attrs)
    samp = _sampling_group(step, sampling_tolerance, base)
    # A lone sample states no step but fits any; one in a gap of its
    # cell's only sampling joins it, so the gap it sits in is seen. One
    # inside a stated envelope stays apart, where no overlap trims it.
    lone = step.isna() & (start == stop)
    if lone.any():
        stated = samp.where(step.notna()).groupby(base)
        lone &= stated.transform("nunique") == 1
        lone &= ~_inside_stated(start, stop, step, base, lone)
        samp = samp.mask(lone, stated.transform("first")).astype(np.int64)
    samp = _split_directions(df, name, samp, base, step.isna() & ~lone)
    # spelled once per distinct pair: there are few, and rows many
    # both are labels counted from zero, so one integer names the pair
    width = int(samp.max()) + 1 if len(samp) else 1
    codes, distinct = pd.factorize(base.to_numpy(np.int64) * width + samp.to_numpy())
    spelled = np.array([f"{x // width}_{x % width}" for x in distinct.tolist()])
    return pd.Series(spelled[codes], index=df.index, dtype="str")


def _label_directions(df: pd.DataFrame, name: str) -> np.ndarray:
    """
    Which way each row's labels with no step run (±1.0, 0.0 for neither).

    NaN where the row has a step, holds one label, or states no direction.
    """
    if (stated := df.get(f"_{name}_direction")) is None:
        return np.full(len(df), np.nan)
    several = df[f"{name}_min"] != df[f"{name}_max"]
    ways = pd.to_numeric(stated).where(df[f"{name}_step"].isna() & several)
    return ways.to_numpy(dtype=float, copy=True)


def _split_directions(df, name, samp, base, rows) -> pd.Series:
    """
    The sampling labels with the step-less ``rows`` split by direction.

    Descending rows take a label of their own. A row running neither way
    (one sample, labels in no order) goes with the nearest row of its
    ``base`` group which does.
    """
    ways = _label_directions(df, name)
    if not (ways < 0).any():
        return samp
    out, at = samp.to_numpy(copy=True), np.flatnonzero(rows)
    ways = np.where(ways == 0, np.nan, ways)[at]
    if np.isnan(ways).any():
        ways = _nearest_directions(df, name, base, at, ways)
    out[at[ways < 0]] = out.max() + 1
    return pd.Series(out, index=samp.index)


def _nearest_directions(df, name, base, at, ways) -> np.ndarray:
    """Directions of the rows ``at``, a missing one its nearest neighbour's."""
    low, high = (_numbers(df[f"{name}_{x}"].to_numpy()[at]) for x in ("min", "max"))
    group = base.to_numpy()[at]
    order = np.lexsort((df["_patch_row"].to_numpy()[at], high, low, group))
    low, high, group, way = low[order], high[order], group[order], ways[order]
    count, places = len(order), np.arange(len(order))
    _, group = np.unique(group, return_inverse=True)
    stated = ~np.isnan(way)
    # the first row stating a direction from each on, in its group
    after = np.minimum.accumulate(np.where(stated, places, count)[::-1])[::-1]
    held = after < count
    after = np.where(held, after, 0)
    held &= group[after] == group
    # of the rows before, the one reaching furthest (the last of equals):
    # rows ranked by group, then reach, so a later group outranks this one
    pair = np.lexsort((high, group))
    rank = np.empty(count, dtype=np.int64)
    new = (np.diff(group[pair]) != 0) | (np.diff(high[pair]) != 0)
    rank[pair] = np.cumsum(np.r_[False, new])
    before = np.maximum.accumulate(np.where(stated, rank * count + places, -1))
    behind = before >= 0
    before = np.where(behind, before % count, 0)
    behind &= group[before] == group
    # the gaps to both, where they differ, exactly: nanoseconds far apart
    # overflow int64
    both = held & behind & (way[after] != way[before])
    ends = [x[both] for x in (low[after], high, low, high[before])]
    ends = [x.astype(object) for x in ends] if high.dtype.kind == "i" else ends
    nearer = np.zeros(count, dtype=bool)
    nearer[both] = ends[0] - ends[1] < ends[2] - ends[3]
    beside = np.where(held & (nearer | ~behind), way[after], way[before])
    out = np.empty(count)
    out[order] = np.where(stated, way, np.where(held | behind, beside, np.nan))
    return out


def _inside_stated(start, stop, step, base, rows) -> pd.Series:
    """Whether each of ``rows`` starts within a stated row of its cell."""
    out = pd.Series(False, index=start.index)
    has = step.notna()
    # only the cells holding one of the rows are scanned
    scanned = base.isin(base[rows].unique())
    for _, index in start[scanned].groupby(base[scanned]).groups.items():
        stated = has.loc[index]
        lows, highs = start.loc[index][stated], stop.loc[index][stated]
        order = np.argsort(lows.to_numpy(), kind="stable")
        lows = lows.to_numpy()[order]
        reach = np.maximum.accumulate(highs.to_numpy()[order])
        values = start.loc[index][~stated].to_numpy()
        pos = np.searchsorted(lows, values, side="right") - 1
        inside = (pos >= 0) & (reach[np.maximum(pos, 0)] >= values)
        out.loc[stated[~stated].index] = inside
    return out


# --- the seam test and one grid per stretch (coordinate rules 5 and 6)

# The diagnostic columns a plan's members carry and loading never sees.
PIECE_COLUMNS = ("reason", "shift", "dropped", "_held")


def resolve_max_shift(max_shift) -> float:
    """
    The seam slack, in steps, that ``max_shift`` names; None is the config's.

    It must be a plain number with 0 <= max_shift < 0.5: half a step would
    let a missing sample pass as a seam.
    """
    if max_shift is None:
        max_shift = dc.get_config().max_shift
    plain = isinstance(max_shift, int | float | np.integer | np.floating)
    if isinstance(max_shift, bool | np.bool_) or not plain or not 0 <= max_shift < 0.5:
        msg = (
            "max_shift must be a plain number of steps with "
            f"0 <= max_shift < 0.5, got {max_shift!r}."
        )
        raise ParameterError(msg)
    return float(max_shift)


def _numbers(values) -> np.ndarray:
    """Values as numbers: time-like ones as integer nanoseconds."""
    values = np.asarray(values)
    if values.dtype.kind in "Mm":
        return values.astype(f"{values.dtype.kind}8[ns]").view(np.int64)
    if values.dtype.kind in "iu":
        return values.astype(np.int64)
    return values.astype(np.float64)


def _counts_ticks(dtype) -> bool:
    """Whether labels of ``dtype`` are whole ticks (integers, or time in ns)."""
    return np.dtype(dtype).kind in "Mmiu"


def _as_values(numbers, like: np.dtype) -> np.ndarray:
    """Numbers back as values of the dtype ``like`` (see `_numbers`)."""
    if like.kind in "Mmiu":
        ticks = np.asarray(numbers).astype(np.int64)  # ticks are whole
        return (
            ticks.view(f"{like.kind}8[ns]") if like.kind in "Mm" else ticks.astype(like)
        )
    return np.asarray(numbers, dtype=like)


def _own_steps(lattice) -> np.ndarray:
    """Each row's exact spacing between its own labels, as a float."""
    _, stride, den, _, width, *_ = lattice
    stride, width = (np.asarray(x, dtype=np.float64) for x in (stride, width))
    exact = np.where(den > 1, stride / den, np.where(stride > 0, stride, width))
    return np.where(np.isfinite(width) & (width > 0), exact, np.nan)


def _precision(ticks: bool, step, narrow, *values) -> np.ndarray:
    """
    What a label is known to: a tick, or float exactness in its stored dtype.

    A tick label is the floor of its grid position, so it is a tick short
    of it at most, and only on a fractional step, which is never under
    `_MIN_FRACTION_TICKS`; labels on a smaller whole step are exact.
    ``narrow`` marks labels stored as float32.
    """
    if ticks:
        step = np.asarray(step, dtype=np.float64)
        return np.where(step >= _MIN_FRACTION_TICKS, 1.0, 0.0)
    biggest = np.max([np.abs(np.asarray(x, dtype=np.float64)) for x in values], 0)
    ulp = np.where(narrow, np.spacing(biggest.astype(np.float32)), np.spacing(biggest))
    return np.maximum(_GRID_RTOL * np.nan_to_num(step), _GRID_ULPS * ulp)


def _narrow(rows: pd.DataFrame, name: str) -> np.ndarray:
    """Which rows store their labels as float32."""
    stored = rows.get(f"_{name}_coord_dtype", pd.Series(None, index=rows.index))
    return stored.astype(str).eq("float32").to_numpy()


def _integer_ticks(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """
    The relation with integer labels as int64 ticks, as time is counted.

    A frame holds integer labels as floats, exactly only under 2**53; past
    that they stay floats, and `_fit_grids` fits them no grid.
    """
    cols = [f"{name}_min", f"{name}_max"]
    stored = df.get(f"_{name}_coord_dtype", pd.Series(None, index=df.index))
    values = df[cols].to_numpy()
    if values.dtype.kind != "f" or not stored.astype(str).str.match("u?int").all():
        return df
    if not ((np.abs(values) < 2**53) & (values == np.rint(values))).all():
        return df
    return df.astype(dict.fromkeys(cols, np.int64))


def _own_label_at(
    offset, lattice, rows, ticks, forward, first, own, after=True, snap=True
):
    """
    Each row's first own label at or past ``first + offset`` (or the last
    one at or before it, if not ``after``).

    ``first`` and the answer are forward numbers (see `_cell_seams`), and
    ``offset`` is relative to ``first`` so a tick count never passes
    through a float; a descending row asks its value-space lattice for the
    last label at or below the negated value. A row whose lattice is
    unknown counts its own steps from ``first``, or, unless ``snap``, is
    answered with the position asked about, which a read bounds by.
    """
    base, stride, den, phase = (np.asarray(v)[rows] for v in lattice[:4])
    lat = (base, np.where(stride > 0, stride, 1), den, phase)
    offset = np.nan_to_num(np.asarray(offset, dtype=np.float64))
    whole = np.ceil if after else np.floor  # the ticks on the side asked about
    if ticks:
        x = first + whole(offset).astype(np.int64)
        bump = 1
    else:
        x = first + offset
        bump = 2 * _GRID_SNAP_RTOL * np.nan_to_num(own)
    value = x * forward
    # a descending row's first label forward is its last one at or below
    low = after == (np.asarray(forward) > 0)
    found = np.where(
        low,
        _lattice_label(value, lat),
        _lattice_label(value + bump, lat, before=True),
    )
    with np.errstate(invalid="ignore"):
        k = offset / own
        steps = np.nan_to_num(
            (np.ceil(k - 1e-9) if after else np.floor(k + 1e-9)) * own
        )
    steps = steps if snap else offset
    guess = first + (whole(steps).astype(np.int64) if ticks else steps)
    return np.where(stride > 0, found * forward, guess)


def _cell_seams(sub, name, tolerance, max_shift, cells=None) -> pd.DataFrame:
    """
    Judge every seam in each cell, trimming overlaps (rules 5 and 6).

    Rows are taken in coordinate order. The furthest label reached so far
    is the earlier patch's end, and its step the seam's step. A row
    continues from its first own label at least one step less
    ``max_shift`` past that end, joining if that label is within
    ``max_shift`` of one step past it (give or take label precision) or
    within ``tolerance``; otherwise its labels past the end start a new
    stretch, and a row with none is dropped. Returned frame (indexed like
    ``sub``): the stretch number, the kept envelope, how the row joined,
    the samples it dropped and keeps, its first position on its stretch,
    and the forward numbers the grid fit needs.

    ``cells`` gives each row's cell as a dense code 0..n-1, every code
    present (one cell when omitted). Each cell is judged as if alone,
    with stretch numbers running on across cells, and a list
    ``tolerance`` holds one per code.
    """
    start, stop, step = get_interval_columns(sub, name)
    ticks = _counts_ticks(start.dtype)
    lattice = _sample_lattices(sub, name)
    own = _own_steps(lattice)
    cells = np.zeros(len(sub), np.intp) if cells is None else np.asarray(cells)
    # a cell holding a descending row is taken descending
    signs = pd.Series(np.sign(to_float(step.to_numpy())) < 0)
    forward = np.where(signs.groupby(cells).transform("any"), -1, 1).astype(np.int64)
    low, high = _numbers(start.to_numpy()), _numbers(stop.to_numpy())
    first = np.where(forward > 0, low, -high)
    last = np.where(forward > 0, high, -low)
    order = np.lexsort((sub["_patch_row"].to_numpy(), first, cells))
    first, last, own_o = first[order], last[order], own[order]
    forward, cells = forward[order], cells[order]
    heads = np.flatnonzero(np.diff(cells, prepend=-1))  # where each cell starts
    bounds = np.r_[heads, len(order)]
    reach = np.empty_like(last)
    for a, b in pairwise(bounds):
        reach[a:b] = np.r_[last[a : a + 1], np.maximum.accumulate(last[a:b])[:-1]]
    # the row ending furthest so far owns the seam; a row only reaching
    # that end again adds nothing to it
    extends = np.r_[True, last[1:] > reach[1:]]
    extends[heads] = True
    owner = np.maximum.accumulate(np.where(extends, np.arange(len(order)), 0))
    owner = np.r_[0, owner[:-1]]
    owner[heads] = heads
    seam_step = own_o[owner]
    narrow = _narrow(sub, name)[order]
    prec = _precision(ticks, seam_step, narrow | narrow[owner], reach, first)
    stepless = np.isnan(own_o)

    def label_past(offset):
        """Each row's first own label at or past ``first + offset``."""
        label = _own_label_at(offset, lattice, order, ticks, forward, first, own_o)
        # the last one, computed, may round to past the one recorded
        return np.where(np.abs(label - last) < own_o / 2, last, label)

    with np.errstate(invalid="ignore"):
        # how far past each row's first label its seam asks it to start
        behind = (reach - first).astype(np.float64)
        threshold = behind + np.nan_to_num((1 - max_shift) * seam_step - prec)
        ahead = threshold <= 0
        eff = np.where(ahead, first, label_past(threshold))
        delta = (eff - reach).astype(np.float64)
        has = (eff <= last) & ~stepless
        by_shift = has & (np.abs(delta - seam_step) <= max_shift * seam_step + prec)
        by_tolerance = has & _tolerance_joins(delta, seam_step, tolerance, prec, bounds)
        # A row with no step has no labels to trim or step to judge: it
        # joins where it overlaps, and across a seam only a distance does.
        spaced = (first - reach).astype(np.float64)
        unknown = np.nan * spaced
        width_joins = _tolerance_joins(spaced, unknown, tolerance, prec, bounds)
        by_tolerance = np.where(stepless, (first <= reach) | width_joins, by_tolerance)
        joins = by_shift | by_tolerance
        joins[heads] = False
        past = behind + (1 if ticks else prec)
        beyond = label_past(past)
        # labels with no step lose what an earlier row already reached
        next_up = reach + 1 if ticks else np.nextafter(reach, np.inf)
        unstepped = np.where(first > reach, first, next_up)
        fresh = np.where(stepless, unstepped, np.where(first > reach, first, beyond))
    lo = np.where(joins & ~stepless, eff, fresh)
    lo[heads] = first[heads]
    keep = extends & (lo <= last)
    opens = ~joins & keep
    opens[heads] = True
    stretch = np.cumsum(opens) - 1
    with np.errstate(invalid="ignore"):
        dropped = np.where(stepless, 0, np.rint((lo - first) / own_o))
        kept = np.where(stepless, -1, np.rint((last - lo) / own_o) + 1)
        missing = np.rint((lo - reach).astype(np.float64) / seam_step) - 1
    kept_count = np.where(keep, kept, 0)
    position = pd.Series(kept_count).groupby(stretch).cumsum().to_numpy() - kept_count
    how = np.where(by_shift, "seam", "tolerance").astype(object)
    how[opens] = "gap"
    how[heads] = "stretch"
    ahead = forward > 0
    lo_v, hi_v = np.where(ahead, lo, -last), np.where(ahead, last, -lo)
    gap_edges = np.where(ahead, reach, -lo), np.where(ahead, lo, -reach)
    out = pd.DataFrame(
        {
            "_stretch": stretch,
            "_lo": _as_values(lo_v, start.dtype),
            "_hi": _as_values(hi_v, start.dtype),
            "_keep": keep,
            "_joined": how,
            "_dropped": np.nan_to_num(dropped).astype(np.int64),
            "_count": np.nan_to_num(kept).astype(np.int64),
            "_pos": position.astype(np.int64),
            "_first": lo,
            "_last": last,
            "_own": own_o,
            "_forward": forward,
            "_seam": delta / seam_step,
            "_by_tolerance": by_tolerance & ~by_shift & ~stepless,
            "_gap_min": _as_values(gap_edges[0], start.dtype),
            "_gap_max": _as_values(gap_edges[1], start.dtype),
            "_missing": np.where(
                np.isnan(seam_step), np.nan, np.maximum(np.nan_to_num(missing), 0)
            ),
        },
        index=sub.index[order],
    )
    return out.loc[sub.index]


def _tolerance_joins(delta, step, tolerance, prec, bounds=None) -> np.ndarray:
    """
    Whether ``tolerance`` joins each seam: up to so many steps, a seam
    width, or one step (counting nothing where unknown) plus an excess.

    A list ``tolerance`` holds one per cell, whose rows ``bounds`` delimits.
    """
    if tolerance is None:
        return np.zeros(len(delta), dtype=bool)
    if isinstance(tolerance, list):
        assert bounds is not None, "a tolerance per cell needs the cells' rows"
        out = np.zeros(len(delta), dtype=bool)
        for tol, (a, b) in zip(tolerance, pairwise(bounds), strict=True):
            out[a:b] = _tolerance_joins(delta[a:b], step[a:b], tol, prec[a:b])
        return out
    with np.errstate(invalid="ignore"):
        if (count := tolerance.count) is not None:
            reach, whole = count * step + prec, count - 1
        else:
            width = _numbers(np.asarray(tolerance.excess))[()]
            reach = width + (0 if tolerance.seam else np.nan_to_num(step)) + prec
            whole = np.floor(width / step * (1 + _GRID_RTOL))
        if tolerance.nearest:  # a later sample counts at its nearest position
            reach = np.where(np.isnan(step), reach, (whole + 1.5) * step)
        return delta <= reach


def _seams(df, name, group, tolerance, max_shift) -> pd.DataFrame:
    """The rows, integers counted in ticks, joined to their seams' judgements."""
    df = _integer_ticks(df, name)
    cells = _cell_labels(df, name, group, dc.get_config().sampling_group_tolerance)
    df = _adopt_lone_steps(df, name, cells)
    return _stretch_frame(df, name, cells, tolerance, max_shift)


def _stretch_frame(df, name, cells, tolerance, max_shift) -> pd.DataFrame:
    """`_cell_seams` over every cell; ``_stretch`` labels rows that may combine."""
    # the seam test reads the dimension's own columns and the row's identity,
    # so a cell is cut from those alone rather than from every attr
    prefixes = (f"{name}_", f"_{name}_")
    own = [x for x in df.columns if isinstance(x, str) and x.startswith(prefixes)]
    own += [x for x in ("_patch_row", "_modified") if x in df.columns and x not in own]
    codes, _ = pd.factorize(cells.to_numpy())
    rows = np.flatnonzero(codes >= 0)  # a row in no cell is judged in none
    sub, codes = df[own].take(rows), codes[rows]
    if tolerance is not None:  # each cell's own, in its own units
        heads = pd.Series(np.arange(len(sub))).groupby(codes).first()
        tolerance = [_cell_tolerance(tolerance, sub.iloc[[x]], name) for x in heads]
    return df.join(_cell_seams(sub, name, tolerance, max_shift, codes))


def _roundness(step: float) -> int:
    """Fewest significant digits in a step or in its rate; 99 for neither."""
    if not step or not np.isfinite(step):
        return 99
    digits = (f"{x:.12e}".split("e")[0].rstrip("0.") for x in (step, 1 / step))
    return min(len(x.replace(".", "")) for x in digits)


def _stated_steps(lattice, ticks: bool):
    """
    Each row's stated step as a numerator and denominator of ticks.

    An exact fractional grid states its own; a whole-tick step is over
    one. A float step is its own numerator, over a denominator of zero.
    """
    _, stride, den, _, width, *_ = lattice
    steps = np.where(width > 0, width, np.nan).astype(np.float64)  # NaN unknown
    if not ticks:
        return steps, np.zeros(len(steps), dtype=np.int64)
    exact = (np.asarray(den) > 1) & (np.asarray(stride) > 0)
    whole = np.isfinite(steps) & (np.mod(np.nan_to_num(steps), 1) == 0)
    num = np.where(exact, stride, np.where(whole, np.nan_to_num(steps), 0))
    den = np.where(exact, den, np.where(whole, 1, 0))
    return num.astype(np.int64), den.astype(np.int64)


def _fit_grids(rows, codes, n_parts, name, max_shift, dtype, lattice):
    """
    Fit each stretch's grid (rule 6), from its kept rows.

    The grid starts at the stretch's first label. Its step is the roundest
    any row states (ties to the earliest) for which every row's first and
    last label lies within ``max_shift`` of its numbered position; failing
    that it spreads the stretch evenly between its end labels. A stretch
    holding a row with no step has no grid, nor has one whose step cannot
    be stated on its own ticks: a fraction under `_MIN_FRACTION_TICKS`, or
    integers a float frame holds inexactly. A spread too fine for int64
    to number takes the closest step it can, its move recorded. Returns
    each partition's `Grid` (None without one), whether it relabels its
    rows, and each row's largest move, in steps.
    """
    ticks, time = _counts_ticks(dtype), np.dtype(dtype).kind in "Mm"
    first, last = rows["_first"].to_numpy(), rows["_last"].to_numpy()
    own, pos = rows["_own"].to_numpy(), rows["_pos"].to_numpy()
    end = pos + rows["_count"].to_numpy() - 1
    index = np.arange(len(rows))
    # the head row of each partition holds its first position
    head_of = pd.Series(index).groupby(codes).first()
    frame = pd.DataFrame({"code": codes, "pos": pos, "row": index})
    head = frame.sort_values(["code", "pos"]).drop_duplicates("code")
    head_of[head["code"].to_numpy()] = head["row"].to_numpy()
    head_rows = head_of.reindex(range(n_parts), fill_value=0).to_numpy()
    begin = first[head_rows]
    start = begin[codes]
    near = (first - start).astype(np.float64)
    far = (last - start).astype(np.float64)
    prec = _precision(ticks, own, _narrow(rows, name), first, last)
    with np.errstate(divide="ignore", invalid="ignore"):
        lows = np.fmax(
            np.where(pos > 0, (near - prec) / (pos + max_shift), -np.inf),
            np.where(end > 0, (far - prec) / (end + max_shift), -np.inf),
        )
        highs = np.fmin(
            np.where(pos > 0, (near + prec) / (pos - max_shift), np.inf),
            np.where(end > 0, (far + prec) / (end - max_shift), np.inf),
        )
    grouped = pd.DataFrame({"low": lows, "high": highs, "own": own}).groupby(codes)
    low = grouped["low"].max().reindex(range(n_parts)).to_numpy()
    high = grouped["high"].min().reindex(range(n_parts)).to_numpy()
    stepless = grouped["own"].apply(lambda x: x.isna().any())
    has = ~stepless.reindex(range(n_parts), fill_value=True).to_numpy(dtype=bool)
    has &= not ticks or first.dtype.kind != "f"
    num, den = _stated_steps(lattice, ticks)
    stated = np.where(den > 0, num / np.maximum(den, 1), num) / (1e9 if time else 1)
    kinds, uniques = pd.factorize(stated, use_na_sentinel=False)
    rounds = np.asarray([_roundness(x) for x in uniques], dtype=np.int64)[kinds]
    fits = (own >= low[codes] * (1 - 1e-12)) & (own <= high[codes] * (1 + 1e-12))
    fits &= (den > 0) | (not ticks)
    ranked = pd.DataFrame({"code": codes, "round": rounds, "pos": pos, "row": index})
    ranked = ranked[fits].sort_values(["code", "round", "pos"]).drop_duplicates("code")
    chosen = np.full(n_parts, -1, dtype=np.int64)
    chosen[ranked["code"].to_numpy()] = ranked["row"].to_numpy()
    count = pd.Series(end + 1).groupby(codes).max().reindex(range(n_parts))
    count = count.fillna(1).to_numpy(dtype=np.int64)
    finals = pd.Series(last).groupby(codes).max().reindex(range(n_parts)).to_numpy()
    sign = rows["_forward"].to_numpy()[head_rows]
    base, stride, lat_den, lat_phase = (np.asarray(x) for x in lattice[:4])
    grids = [None] * n_parts
    for part in np.flatnonzero(has):
        pick, top, size = chosen[part], head_rows[part], int(count[part])
        spread = finals[part] - begin[part]
        if not ticks:
            step = num[pick] if pick >= 0 else spread / max(size - 1, 1)
            grids[part] = Grid(sign[part] * begin[part], sign[part] * step, 0, size)
            continue
        terms = (num[pick], den[pick]) if pick >= 0 else (spread, max(size - 1, 1))
        step = Fraction(*(int(x) for x in terms))
        if step.denominator * size >= 2**62:  # the closest step int64 can number
            step = step.limit_denominator(2**62 // size)
        if step.denominator > 1 and step < _MIN_FRACTION_TICKS:
            continue  # no grid states it on its ticks: the labels stay
        origin = int(sign[part] * begin[part])
        grid = Grid(origin, int(sign[part] * step.numerator), step.denominator, size)
        if pick == top and lat_den[top] > 1:
            # a stretch on its first row's own fractional grid keeps its phase
            args = (int(base[top]), int(stride[top]), int(lat_den[top]), size)
            grid = _grid_from(origin, int(sign[part]), *args, int(lat_phase[top]))
        grids[part] = grid
    # one whole row on its own grid already has the stretch's labels
    sizes = np.bincount(codes, minlength=n_parts)
    dropped = rows["_dropped"].to_numpy()[head_rows]
    relabel = (sizes > 1) | (chosen != head_rows) | (dropped != 0)
    spacing = [np.nan if x is None else x.step_num / (x.step_den or 1) for x in grids]
    steps = np.abs(np.asarray(spacing, dtype=np.float64))[codes]
    with np.errstate(invalid="ignore", divide="ignore"):
        shift = np.fmax(np.abs(near - pos * steps), np.abs(far - end * steps)) / steps
    return grids, relabel, np.nan_to_num(shift)  # no grid, no move


def _grid_from(label, sign, base, stride, den, size, phase):
    """A row's own fractional grid from one of its labels, up or down it."""
    grid = Grid(base, stride, den, size, phase=phase)
    return grid.sliced(int(grid.index_of(label, sign > 0)), sign, size)


def _fill_grids(rows, codes, n_parts, name, dtype, lattice):
    """
    Each stretch of a fill on its first row's grid (none if a row has no
    step), and each row's position, nearest its first label, as
    `Patch.fill_gaps` places segments.
    """
    ticks = _counts_ticks(dtype)
    own, sign = rows["_own"].to_numpy(), rows["_forward"].to_numpy()
    # a view's edges move onto its own samples, so rows state what loads
    at = (lattice, np.arange(len(rows)), ticks, sign)
    first, last = rows["_first"].to_numpy(), rows["_last"].to_numpy()
    prec = 0 if ticks else _precision(False, own, _narrow(rows, name), first, last)
    first = _own_label_at(-prec, *at, first, own)
    last = _own_label_at(prec, *at, last, own, after=False)
    with np.errstate(invalid="ignore"):
        count = np.rint((last - first).astype(np.float64) / own) + 1
    keep = np.isnan(own) | (count > 0)
    rows["_first"], rows["_last"] = first, last
    rows["_count"] = np.where(keep, np.nan_to_num(count, nan=-1), 0).astype(np.int64)
    heads = pd.Series(first).groupby(codes).idxmin().reindex(range(n_parts)).to_numpy()
    head_own, head_first = own[heads[codes]], first[heads[codes]]
    with np.errstate(invalid="ignore"):
        rel = (first - head_first) / head_own
        pos = np.rint(rel)
        # as `Patch.fill_gaps` places segments: each row's ends within half
        # a step of consecutive positions of the head's grid
        end = (last - head_first) / head_own - (pos + rows["_count"].to_numpy() - 1)
        other = (np.abs(rel - pos) >= 0.5) | (np.abs(end) >= 0.5)
    # labels with no step, joined to others, cannot be placed either
    other |= np.isnan(own) & (np.bincount(codes)[codes] > 1)
    if other.any():
        steps, bad = rows[f"{name}_step"].to_numpy(), np.argmax(other)
        msg = (
            f"Cannot fill a gap along {name!r} between samples on step "
            f"{steps[heads[codes]][bad]} and samples on step {steps[bad]}, which "
            "do not fit its grid within half a step. Fill with a smaller size, "
            "select first, or resample to one step."
        )
        raise CoordError(msg)
    pos = np.nan_to_num(pos).astype(np.int64)
    sizes = pd.Series(pos + rows["_count"].to_numpy()).groupby(codes).max()
    grids = [None] * n_parts
    for part, head in enumerate(heads):
        if np.isnan(own[head]) or sizes[part] <= 0:
            continue
        size, origin = int(sizes[part]), sign[head] * first[head]
        if not ticks:
            grids[part] = Grid(origin, sign[head] * own[head], 0, size)
            continue
        base, stride, den, phase = (int(x[head]) for x in lattice[:4])
        if den > 1 and stride > 0:  # its own fractional grid
            terms = (base, stride, den, size, phase)
            grids[part] = _grid_from(int(origin), int(sign[head]), *terms)
        else:  # a half tick, as a 1024 Hz step has, is exact in a float
            num, den = Fraction(own[head]).limit_denominator(1024).as_integer_ratio()
            grids[part] = Grid(int(origin), int(sign[head] * num), den, size)
    return grids, pos


def _grid_windows(grid, value, overlap, keep_partial):
    """
    The first and last position of each window on a stretch's grid.

    Windows are measured from its first label and hold the samples whose
    labels fall inside (rule 8); an exact grid places them on its ticks.
    """
    count = grid.count
    length = _numbers(np.asarray(value))[()]
    hop = 0 if overlap is None else _numbers(np.asarray(overlap))[()]
    if grid.exact:
        one, last, after = (int(x) for x in grid.labels([0, count - 1, count], "i8"))
        sign = 1 if grid.step_num > 0 else -1
        step = abs(grid.step_num) // grid.step_den
        windows = get_intervals(
            0,
            sign * (last - one),
            length,
            overlap=hop,
            step=step,
            keep_partials=keep_partial,
            tail=sign * (after - last),
        )
        # an integer label is in a window from the first tick at or past its edge
        whole = windows if windows.dtype.kind in "iu" else np.ceil(windows)
        edges = one + sign * whole.astype(np.int64)
        firsts, ends = grid.index_of(edges, True).astype(np.int64).T
    else:
        step = abs(grid.step_num)
        span = (count - 1) * step
        windows = get_intervals(
            0.0, span, length, overlap=hop, step=step, keep_partials=keep_partial
        )
        firsts, ends = np.ceil(windows / step - 1e-9).astype(np.int64).T
    lasts = np.minimum(ends - 1, count - 1)
    keep = lasts >= firsts
    return firsts[keep], lasts[keep]


def _grid_members(windows, kept, kcodes, offsets, lattice, ticks, name):
    """
    Map every window of positions onto the kept rows feeding it, at once.

    ``windows`` holds each window's partition and first and last position;
    ``offsets`` numbers every partition's positions apart, so one search
    over all rows finds each window's. Returns each pair's window and kept
    row, the row's own first and last label inside the window (value
    space): a float one is the file's own where the index records its grid
    (`_nearest_labels`), else between the row's ends it is moved out as a
    rider's is (`_outward`). Pairs go in window order, and within one in
    the plan's row order, which `conflict="keep_first"` and the carried
    attrs read.
    """
    parts, firsts, lasts = windows
    pos, count = kept["_pos"].to_numpy(), kept["_count"].to_numpy()
    flat = offsets[kcodes] + pos
    order = np.argsort(flat, kind="stable")
    tops = (flat + count - 1)[order]
    lows, highs = offsets[parts] + firsts, offsets[parts] + lasts
    first_src = np.searchsorted(tops, lows)
    last_src = np.searchsorted(flat[order], highs, side="right") - 1
    counts = np.maximum(last_src - first_src + 1, 0)
    rel_out = np.repeat(np.arange(len(firsts)), counts)
    shifts = np.repeat(np.cumsum(counts) - counts, counts)
    rel_src = order[np.arange(counts.sum()) - shifts + np.repeat(first_src, counts)]
    begin, own = kept["_first"].to_numpy()[rel_src], kept["_own"].to_numpy()[rel_src]
    finish = kept["_last"].to_numpy()[rel_src]
    sign = kept["_forward"].to_numpy()[rel_src]
    at, size = flat[rel_src], count[rel_src]
    local0 = np.maximum(lows[rel_out], at) - at
    local1 = np.minimum(highs[rel_out], at + size - 1) - at
    if not ticks:
        blank = pd.Series(None, index=kept.index, dtype=object)
        dtypes = kept.get(f"_{name}_coord_dtype", blank).to_numpy(dtype=object)
        exact = _exact_grids(begin, own, size, dtypes[rel_src])
        grids = kept.get(f"_{name}_grid", blank).to_numpy(dtype=object)[rel_src]
        # a grid counts in its file's units, which a member may not state in
        units, stated = (
            kept.get(f"_{name}_{x}", blank) for x in ("units", "units_source")
        )
        same = (stated.isna() | (stated == units)).to_numpy()[rel_src]
        recorded = np.array([isinstance(x, Grid) for x in grids], dtype=bool) & same
        recorded &= _sharp(own, dtypes[rel_src], begin, finish, _grid_scales(grids))
        loose = np.isfinite(own) & ~exact & ~recorded
        scales = np.maximum(np.abs(begin), np.abs(finish))
    edges = []
    for local, after in ((local0, True), (local1, False)):
        guess = (local + (-0.5 if after else 0.5)) * own
        label = _own_label_at(
            guess, lattice, rel_src, ticks, sign, begin, own, after, snap=False
        )
        if not ticks:  # forward numbers: the first label moves down
            wide = _outward(label, scales, own, dtypes[rel_src], -1 if after else 1)
            label = np.where(loose, wide, label)
        whole = begin if after else finish
        edge = local == 0 if after else local == size - 1
        edges.append(np.where(edge, whole, label) * sign)
    if not ticks and recorded.any():
        for values in edges:
            values[recorded] = _nearest_labels(grids[recorded], values[recorded])
    low, high = np.minimum(*edges), np.maximum(*edges)
    order = np.lexsort((rel_src, rel_out))
    return rel_out[order], rel_src[order], low[order], high[order]


def _user_stacklevel() -> int:
    """Return the warn stacklevel pointing at the first non-dascore frame.

    Plans are built at several call depths (spool.chunk, spool.chunk_plan,
    build_chunk_plan directly), so a fixed stacklevel would blame library
    frames for some entries.
    """
    # The dascore package directory, resolved from the package itself so
    # this does not depend on this module's location within it.
    package_dir = str(Path(dc.__file__).resolve().parent)
    # Frames after this helper's own align exactly with warn's numbering:
    # level 1 is the frame calling warn.
    for level, frame_info in enumerate(inspect.stack()[1:], start=1):
        filename = str(Path(frame_info.filename).resolve())
        if not filename.startswith(package_dir):
            return level
    return 1


def _coerce_length_overlap(value, overlap, start_dtype):
    """Coerce the chunk length/overlap to the dimension's span dtype."""
    time_like = is_datetime64(start_dtype) or is_timedelta64(start_dtype)
    if time_like:
        value = to_timedelta64(value) if value is not None else None
        overlap = to_timedelta64(overlap) if overlap is not None else None
    return value, overlap


def _validate_quantity(label: str, quant, name: str) -> None:
    """Reject a quantity chunk length or overlap that cannot describe one."""
    if not isinstance(quant, Quantity):
        return
    magnitude = np.asarray(quant.magnitude)
    if magnitude.ndim:
        msg = (
            f"The {label} for {name!r} must be a single quantity, got an "
            f"array of {magnitude.size}."
        )
        raise ParameterError(msg)
    if not np.isfinite(magnitude):
        msg = f"The {label} for {name!r} must be finite, got {quant}."
        raise ParameterError(msg)


def _needs_partition_resolution(value, overlap) -> bool:
    """
    True when a chunk length or overlap can only be resolved per partition.

    Quantities need the partition's units, sampling interval, and (for
    data sizes) its element dtype, none of which are known before the
    partitions exist.
    """
    return isinstance(value, Quantity) or isinstance(overlap, Quantity)


def _combined_dtype(dtypes: pd.Series) -> np.dtype | None:
    """
    Return the dtype an assembled merge of these members would produce.

    Assembly upcasts a mixed-dtype merge with `np.result_type`, so the
    size estimate must use the same rule. Returns None when the relation
    carries no usable dtype; planning never fails on bad metadata here,
    it fails later with an explanatory error.
    """
    values = {str(x) for x in dtypes.dropna().unique() if str(x)}
    if not values:
        return None
    try:
        return np.result_type(*(np.dtype(x) for x in sorted(values)))
    except TypeError:
        return None


def _slab_samples(sub: pd.DataFrame, name: str) -> int | None:
    """
    Samples in one index-slab along `name`.

    This is the product of the *other* dimensions' sample counts, i.e.
    how many elements one step along `name` costs. The widest member of
    the partition wins, so the byte estimate bounds every member rather
    than just the first. Returns None when any count is underivable.
    """
    if "dims" in sub.columns:
        dims = str(sub["dims"].iloc[0]).split(",")
    else:  # bare frames (no dims column) fall back to complete triples
        candidates = (x[: -len("_min")] for x in sub.columns if x.endswith("_min"))
        dims = [
            x for x in candidates if {f"{x}_max", f"{x}_step"}.issubset(sub.columns)
        ]
    total = pd.Series(1.0, index=sub.index)
    for dim in dims:
        if not dim or dim == name:
            continue
        cols = [f"{dim}_min", f"{dim}_max", f"{dim}_step"]
        if not set(cols).issubset(sub.columns):
            return None
        mins, maxs, steps = (sub[c] for c in cols)
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = to_float((maxs - mins).values) / np.abs(to_float(steps.values))
        counts = np.round(ratio) + 1
        if not np.all(np.isfinite(counts)):
            return None
        total = total * counts
    return int(total.max())


def _size_to_length(size_quant, sub, name, size_step):
    """
    Convert a data size into a chunk length along `name`.

    The sample count is floored so an output's data never exceeds the request,
    and clamped to one sample when a single slab is already larger than
    the target (reported back through the returned diagnostics).
    """
    dtype = _combined_dtype(sub["_dtype"]) if "_dtype" in sub.columns else None
    if dtype is None:
        msg = (
            f"Cannot chunk by data size along {name!r}: the patch relation "
            "carries no dtype information. Hand-built dataframes and spools "
            "indexed by an older DASCore lack it; delete and rebuild the "
            "index, or pass an explicit length instead of a size."
        )
        raise ChunkError(msg)
    slab = _slab_samples(sub, name)
    if slab is None:
        msg = (
            f"Cannot chunk by data size along {name!r}: the sample count of "
            "another dimension cannot be determined from its envelope "
            "(missing or non-uniform sampling)."
        )
        raise ChunkError(msg)
    step_float = np.abs(to_float(size_step))
    if not np.isfinite(step_float) or step_float == 0:
        msg = (
            f"Cannot chunk by data size along {name!r}: the sampling "
            "interval is unknown."
        )
        raise ChunkError(msg)
    bytes_per_sample = dtype.itemsize * slab
    requested = get_byte_count(size_quant)
    samples = int(requested // bytes_per_sample)
    clamped = samples < 1
    samples = max(samples, 1)
    # An output holds the sum of its members' sample counts, which only
    # equals span/step + 1 when the partition sits on a single grid.
    # Members separated by less than one sample pack more samples into
    # the same span (each contributes its own trailing sample), so the
    # length is divided by how much denser than the grid the partition
    # actually is. Exactly 1.0 for gridded partitions.
    packing = _packing_factor(sub, name, step_float)
    span_samples = max(int(samples // packing), 1)
    diagnostics = {
        "dtype": str(dtype),
        "itemsize": int(dtype.itemsize),
        "slab_samples": int(slab),
        "bytes_per_sample": int(bytes_per_sample),
        "n_samples": samples,
        "packing": float(packing),
        "clamped": clamped,
    }
    return span_samples * size_step, diagnostics


def _packing_factor(sub: pd.DataFrame, name: str, step_float: float) -> float:
    """
    How densely a partition's members pack samples, relative to its grid.

    1.0 when members tile the grid exactly. Greater when consecutive
    members are separated by less than one sample, which happens with
    near-contiguous files whose boundaries do not land on the grid.
    Overlapping members are excluded: the overlap correction
    deduplicates them at member-build time, so they do not add samples.
    """
    # the caller already read these columns for this partition
    start, stop, step = get_interval_columns(sub, name)
    starts = to_float(start.values)
    order = np.argsort(starts, kind="stable")
    # relative to the first start: absolute datetimes are ~1e9 seconds,
    # where a float64 difference loses the precision a sub-sample gap
    # lives in
    starts = starts[order] - starts[order][0]
    spans = to_float((stop - start).values)[order]
    steps = np.abs(to_float(step.values))[order]
    with np.errstate(invalid="ignore", divide="ignore"):
        counts = np.round(spans / steps) + 1
        # distance to the next member's start; the last member owns its
        # own span plus the one step its trailing sample occupies
        deltas = np.diff(starts, append=starts[-1] + spans[-1] + steps[-1])
        # an overlap is deduplicated, so it cannot exceed grid density
        deltas = np.maximum(deltas, spans)
        density = counts / deltas
    density = density[np.isfinite(density) & (density > 0)]
    # a partition whose steps are all unusable is rejected before this,
    # so at least one member always yields a density
    assert len(density)
    packing = float(density.max() * step_float)
    # residual float noise must not cost a sample on an exactly gridded
    # partition, whose packing is 1.0 by construction
    return 1.0 if packing < 1 + 1e-9 else packing


def _resolve_partition_length(value, overlap, sub, name, size_step, start_dtype):
    """
    Resolve one partition's chunk length and overlap.

    Returns (length, overlap, diagnostics); diagnostics is None unless a
    data size was resolved.
    """
    diagnostics = None

    def _resolve(val, is_overlap):
        nonlocal diagnostics
        if not isinstance(val, Quantity):
            return val
        if is_data_size(val):
            # a negative overlap opens a gap; floor the magnitude so the
            # gap widens monotonically rather than flipping direction
            sign = -1 if val.magnitude < 0 else 1
            length, diag = _size_to_length(abs(val), sub, name, size_step)
            if not is_overlap:
                diagnostics = diag
            return sign * length
        if val.dimensionless:
            msg = (
                f"Cannot chunk {name!r} by {val}: a dimensionless quantity "
                "has no meaning as a length. Use a data size (eg '25 MB') "
                "or the coordinate's units."
            )
            raise UnitError(msg)
        units_col = f"_{name}_units"
        units = sub[units_col].iloc[0] if units_col in sub.columns else ...
        prefix = f"Cannot chunk {name!r} by {val}"
        return _quantity_to_dim_value(val, start_dtype, units, prefix)

    value_out = _resolve(value, False)
    overlap_out = _resolve(overlap, True)
    # a size-derived length is already in the dimension's own units; a
    # plain number against a time-like dim still needs the usual coercion
    if not isinstance(value, Quantity) or not is_data_size(value):
        value_out, _ = _coerce_length_overlap(value_out, None, start_dtype)
    if not isinstance(overlap, Quantity) or not is_data_size(overlap):
        _, overlap_out = _coerce_length_overlap(None, overlap_out, start_dtype)
    return value_out, overlap_out, diagnostics


def _coord_owner(col: str, coord_names: set[str]) -> str | None:
    """
    Return the coordinate owning an envelope column, if any.

    Ownership is decided by matching the full name against known
    coordinates with an interval suffix; splitting on the first
    underscore would mis-assign columns of dims like `event_time`.
    """
    for suffix in ("_min", "_max", "_step", "_units"):
        if col.endswith(suffix):
            base = col[: -len(suffix)]
            if base in coord_names:
                return base
    return None


def _partition_frames(df: pd.DataFrame, labels: pd.Series, name: str):
    """
    Order the relation by (partition, envelope min, patch row).

    Partition order follows spec 8: by (partition min, smallest member
    patch row) — never by anything derived from input row order. Returns
    the sorted frame (fresh RangeIndex), each row's partition ordinal,
    the offsets where partitions begin, and the partition envelopes, of
    the rows' overlap-trimmed envelopes (`_cell_seams`).
    """
    min_name = f"{name}_min"
    grouped = df.groupby(labels, sort=False)
    stats = grouped.agg(
        _min=("_lo", "min"), _max=("_hi", "max"), _pid=("_patch_row", "min")
    ).sort_values(["_min", "_pid"], kind="stable")
    rank = pd.Series(np.arange(len(stats)), index=stats.index)
    codes = labels.map(rank).to_numpy(dtype=np.intp)
    # last lexsort key is primary: partition, then envelope min, then id
    order = np.lexsort((df["_patch_row"].to_numpy(), df[min_name].to_numpy(), codes))
    sorted_df = df.iloc[order].reset_index(drop=True)
    codes = codes[order]
    seg_starts = np.flatnonzero(np.r_[True, np.diff(codes) != 0])
    return (
        sorted_df,
        codes,
        seg_starts,
        stats["_min"].to_numpy(),
        stats["_max"].to_numpy(),
    )


# Prefixes the dims standing in for the envelope of a riding coordinate.
_RIDES = "<rides the merged dimension> "


def _mark_riders(df: pd.DataFrame, name: str) -> tuple[pd.DataFrame, set[str]]:
    """
    Replace the envelopes of coordinates riding dim `name` with a marker.

    Such a coordinate is concatenated along `name` sample for sample, so
    its envelope differs member by member by design; only whether a
    member holds it, and on which dims, is policed. Each row's own
    coordinate dims decide, so the same name on another dim is still
    compared by value.
    A null envelope (a member without the coordinate) stays null, but for
    an unknown one (`unknown_riders`) beside a member stating one.
    Returns the marked frame and the marked columns.
    """
    marked = {}
    for coord in _identified_coords(df) - {name}:
        if (dims := df.get(f"_{coord}_dims")) is None:
            continue
        rides = pd.Series(_names_dim(dims, name), index=dims.index)
        if not rides.any():
            continue
        unknown = unknown_riders(df, coord)
        for suffix in ("_min", "_max", "_step"):
            if (col := f"{coord}{suffix}") in df.columns:
                stated = df[col].notna()
                held = stated | (unknown & (stated & rides).any())
                marked[col] = df[col].where(~(rides & held), _RIDES + dims)
    return df.assign(**marked), set(marked)


def _state_unknown_riders(
    df: pd.DataFrame, codes: np.ndarray
) -> tuple[pd.DataFrame, set[str]]:
    """
    State each rider a row holds unknown as the first of its partition to state it.

    Loading compares the labels, so only whether a member holds it is
    policed: where no member states it, a marker tells it from a member
    without it. Returns the frame and the columns which may hold a marker.
    """
    filled, marked = {}, set()
    for coord in _identified_coords(df):
        unknown = unknown_riders(df, coord)
        if not unknown.any() or unknown.all():
            continue
        for suffix in ("_min", "_max", "_step"):
            if (col := f"{coord}{suffix}") in df.columns:
                stated = df[col].groupby(codes).transform("first")
                if suffix == "_min" and (lost := unknown & stated.isna()).any():
                    stated = stated.where(~lost, _RIDES + df[f"_{coord}_dims"])
                    marked.add(col)
                filled[col] = df[col].where(~unknown, stated)
    return df.assign(**filled), marked


def _with_single_steps(df: pd.DataFrame, codes: np.ndarray, name: str) -> pd.DataFrame:
    """
    Drop the step of single values beside the dimensions which differ in it alone.

    A step says nothing of one value, which has one only if cut from several.
    Coordinates riding ``name`` are compared by `_mark_riders`.
    """
    for coord in _identified_coords(df) - {name}:
        low, high, step = (f"{coord}_{x}" for x in ("min", "max", "step"))
        dims = df.get(f"_{coord}_dims")
        if dims is None or not {low, high, step} <= set(df) or df[step].isna().all():
            continue
        single = (df[low] == df[high]) & ~_structural(df, coord)
        single &= ~_names_dim(dims, name)
        if df.loc[single, step].nunique(dropna=False) > 1:
            several = df[step].groupby(codes).transform("nunique", dropna=False) > 1
            df = df.assign(**{step: df[step].mask(single & several)})
    return df


def _member_codes(values: pd.Series, rows: int, members: np.ndarray) -> np.ndarray:
    """
    Code each member by its value, alike where the values are; -1 where missing.

    `values` holds the rows' values labelled by their positions among
    `rows` rows, and `members` names the member rows.
    """
    codes = np.full(rows, -1, dtype=np.intp)
    codes[values.index.to_numpy()] = pd.factorize(values)[0]
    return codes[members]


def _carried_columns(
    sorted_df: pd.DataFrame,
    codes: np.ndarray,
    seg_starts: np.ndarray,
    name: str,
    conflict: str,
    active: np.ndarray,
    outputs: tuple[np.ndarray, ...] | None = None,
) -> dict[str, pd.Series]:
    """
    Resolve every output's carried columns at once (spec 2.5/6.4).

    Dims and def keys are single-valued by construction. Public attrs
    must hold equal values per partition, policed by `conflict`: a
    missing value (null or "") is a value like any other, equal to
    another missing one and nothing else, so a member which never
    recorded an attr conflicts with one which did. Returns a mapping of
    column -> one carried value per output (null where an output does
    not carry the column), in the order columns ride onto outputs.
    A conflict raises for the first active partition (in output order)
    and its first conflicting column, exactly as per-partition policing
    did; partitions which produced no outputs (`active` False) are never
    policed. Coordinates riding `name` are policed only for being held
    (`_mark_riders`) and carry no envelope, and an unknown rider matches what
    the others holding it state (`_state_unknown_riders`).

    `outputs` is four arrays, of rows given as positions in `sorted_df`:
    each output's partition, the row it loads first, every output's member
    rows end to end, and the output each of those belongs to. None means
    each partition is one output of all its rows. The looser policies
    settle an attr as loading the output does, by its own members:
    "keep_first" takes the first one's, "drop" leaves out what they do not
    share, and the data units are the first any states.
    """
    if outputs is None:
        every = np.arange(len(sorted_df))
        outputs = np.arange(len(seg_starts)), seg_starts, every, codes
    parts, heads, member_rows, owner = outputs
    sorted_df = _with_single_steps(sorted_df, codes, name)
    sorted_df, riders = _mark_riders(sorted_df, name)
    sorted_df, unknown = _state_unknown_riders(sorted_df, codes)
    n_parts = len(seg_starts)
    first = sorted_df.iloc[seg_starts].reset_index(drop=True)
    has_dims = "dims" in sorted_df.columns
    # per-partition dims spelling used for column ownership (partition
    # keys make dims single-valued within a partition)
    police_dims = [str(x) for x in first["dims"]] if has_dims else [""] * n_parts
    policed = [
        col
        for col in sorted_df.columns
        if not col.startswith("_")
        and col not in _SOURCE_COLUMNS
        # chunk-dim envelope columns are rebuilt, never carried
        and _coord_owner(col, {name}) != name
    ]
    carried: dict[str, pd.Series] = {}
    if policed:
        # ownership of each policed column under each partition's dims
        owned = np.zeros((n_parts, len(policed)), dtype=bool)
        for dims_str in set(police_dims):
            coord_names = set(dims_str.split(",")) | {name}
            rows = np.asarray([x == dims_str for x in police_dims], dtype=bool)
            for index, col in enumerate(policed):
                if _coord_owner(col, coord_names) is not None:
                    owned[rows, index] = True
        # Aggregate only rows of active partitions: skipped partitions
        # were never policed (their values may not even be hashable),
        # and their carried values are never published.
        rows = active[codes]
        # "" and null are one missing value, which is a value like any other;
        # a blank label is a label.
        coords = _identified_coords(sorted_df)
        attrs = [x for x in policed if _coord_owner(x, coords) is None]
        known = sorted_df.loc[rows, policed]
        known[attrs] = known_only(known[attrs])
        grouped = known.groupby(codes[rows], sort=True)
        part_index = grouped.size().index.to_numpy()
        nunique = np.zeros((n_parts, len(policed)), dtype=np.intp)
        # An unhashable attr value in an active partition raises
        # TypeError here. Per-partition policing raised it too, though
        # partition-major rather than at aggregation; such values are
        # outside the relation's contract, so the eager error is fine.
        # dropna=False: a member which recorded nothing is a distinct value.
        nunique[part_index] = grouped.nunique(dropna=False).to_numpy()
        conflicted = (nunique > 1) & active[:, None]
        # Dims are a partition key and group attrs never conflict within
        # one, so neither reaches the conflict policy here.
        raising = conflicted & (owned | (conflict == "raise"))
        if raising.any():
            part = int(np.argmax(raising.any(axis=1)))
            col = policed[int(np.argmax(raising[part]))]
            msg = (
                f"Cannot merge on dim {name} because {col} holds conflicting "
                "values. Consider using the `conflict` argument to loosen "
                "this restriction."
            )
            raise CoordMergeError(msg)
        # Only active partitions have outputs, and `known` holds their rows,
        # labelled by their positions. Disputed attrs settle over each
        # output's own members: the data units are the first any states, as
        # loading converts members to them, and "drop" keeps what they share.
        # A coordinate's equal envelopes need not be one coordinate, so it
        # keeps the partition's verdict.
        opens = np.flatnonzero(np.diff(owner, prepend=-1))
        for index, (col, disputed) in enumerate(zip(policed, conflicted.any(axis=0))):
            values = known[col].astype(object)
            keeps = None
            if disputed and col == "data_units":
                each = _member_codes(values, len(sorted_df), member_rows)
                stated = np.flatnonzero(each >= 0)
                firsts = stated[np.diff(owner[stated], prepend=-1) != 0]
                units = pd.Series(None, index=range(len(parts)), dtype=object)
                units.iloc[owner[firsts]] = values.loc[member_rows[firsts]].to_numpy()
                carried[col] = units
                continue
            if disputed and conflict == "drop":
                if _coord_owner(col, coords) is None:
                    each = _member_codes(values, len(sorted_df), member_rows)
                    ends = (x.reduceat(each, opens) for x in (np.minimum, np.maximum))
                    keeps = np.equal(*ends)
                else:
                    keeps = ~conflicted[parts, index]
                if not keeps.any():
                    continue  # dropped by every output: omit entirely
            if col in riders | unknown:
                # the derived catalog describes riders from the members
                values = values.mask(values.astype(str).str.startswith(_RIDES))
            out = values.loc[heads].reset_index(drop=True)
            carried[col] = out if keeps is None else out.where(keeps)
    # Structural (dimension) def keys carry — single-valued by
    # partitioning — and canonical units carry for every dimension, the
    # chunked one included (partition-constant: units are a
    # sampling-partition component).
    columns = set(sorted_df.columns)
    extras: dict[str, np.ndarray] = {}
    for part in range(n_parts):
        dims_val = first["dims"].iloc[part] if has_dims else None
        dim_names: set[str] = set()
        if has_dims and not pd.isnull(dims_val):
            dim_names = set(str(dims_val).split(","))
        dim_names.discard(name)
        # a kept identity brings the exact grid it describes, and the
        # dtype that grid's values are stated in: a row is all an output
        # with no members has to rebuild the coordinate from, and an
        # integer coordinate rebuilt from the frame's float envelope
        # would not match the same coordinate on its neighbours
        part_cols = [
            key
            for x in sorted(dim_names)
            for suffix in ("_def_key", "_grid", "_coord_dtype")
            if (key := f"_{x}{suffix}") in columns
        ]
        coord_names = set(police_dims[part].split(",")) | {name}
        part_cols += [key for x in coord_names if (key := f"_{x}_units") in columns]
        for col in part_cols:
            mask = extras.get(col)
            if mask is None:
                mask = extras[col] = np.zeros(n_parts, dtype=bool)
            mask[part] = True
    for col, mask in extras.items():
        if not (mask & active).any():
            continue
        values = first[col] if mask.all() else first[col].where(mask)
        carried[col] = values.take(parts).reset_index(drop=True)
    return carried


def _unit_converted_dtypes(dtypes, units, rows, members, owner, down):
    """
    Each output's dtype as loading builds it, converting members to its units.

    `dtypes`, `units` and `down` (whether it descends) hold each output's;
    `rows` is the frame of the members' rows, which `members` names, and
    `owner` each member's output, output by output. Loading converts a
    member stating other units, which floats integer data, then promotes
    the members one at a time in the order it loads them, the top one first
    when descending (`_cast_chain`). Only an output with a member to convert
    changes, and not one with a member stating no dtype or units it cannot
    convert: loading settles those.
    """
    # patch_assembly imports this module
    from dascore.utils.patch_assembly import (  # noqa: PLC0415
        _cast_chain,
        _converted_dtype,
    )

    out = dtypes.copy()
    # coded once per row and output rather than per member; -1 is no units
    stated = rows["data_units"].to_numpy(dtype=object)
    codes, names = pd.factorize(np.concatenate([stated, units.to_numpy(dtype=object)]))
    codes[np.r_[np.asarray(names == ""), False][codes]] = -1
    mine, theirs = codes[: len(stated)][members], codes[len(stated) :][owner]
    moves = np.flatnonzero((mine >= 0) & (theirs >= 0) & (mine != theirs))
    if not len(moves):
        return out
    # each member's dtype as loaded, converted once per kind of member
    loaded, kinds = pd.factorize(rows["_dtype"].to_numpy(), use_na_sentinel=False)
    loaded = loaded[members]
    alike, firsts = _alike([loaded[moves], mine[moves], theirs[moves]])
    kinds = list(kinds)
    for row in moves[firsts]:
        dtype, args = kinds[loaded[row]], (names[mine[row]], names[theirs[row]])
        try:  # np.dtype reads None as float64
            kinds.append(str(_converted_dtype(dtype, *args)) if dtype else None)
        except (TypeError, UnitError):  # no dtype, or units it cannot convert
            kinds.append(None)
    loaded[moves] = len(kinds) - len(firsts) + alike
    # every member of those outputs, in the order it loads: the top one
    # first when descending
    hit = np.zeros(len(out), dtype=bool)
    hit[owner[moves]] = True
    held = np.flatnonzero(hit[owner])
    which = owner[held]
    opens = np.flatnonzero(np.diff(owner, prepend=-1))
    ends = opens + np.r_[opens[1:], len(owner)] - 1
    order = loaded[np.where(down[which], ends[which] - held, held)]
    # A dtype loaded already changes nothing when it comes again, so the
    # first of each dtype an output loads decides its promotion.
    fresh = ~pd.Series(which * len(kinds) + order).duplicated().to_numpy()
    which, order = which[fresh], order[fresh]
    begin = np.flatnonzero(np.diff(which, prepend=-1))
    outputs, count = which[begin], np.diff(np.r_[begin, len(which)])
    table = np.full((len(outputs), count.max()), -1, dtype=np.intp)
    rank = np.arange(len(which)) - np.repeat(begin, count)
    table[np.repeat(np.arange(len(outputs)), count), rank] = order
    alike, firsts = _alike(list(table.T))
    found = []
    for line in table[firsts]:
        chain, dtype = [kinds[x] for x in line[line >= 0]], None
        if all(isinstance(x, str) for x in chain):  # np.dtype reads None as float64
            try:
                dtype = str(_cast_chain(chain)[0][-1])
            except TypeError:  # "" or another dtype numpy cannot read
                pass
        found.append(dtype)
    settled = np.array([x is not None for x in found])[alike]
    found = pd.Series(found, dtype=object).to_numpy()[alike]
    out[outputs[settled]] = found[settled]
    return out


def _uniform_dtype_str(value, cache: dict[str, str]) -> str:
    """
    The assembled dtype string for a single-dtype partition.

    Matches `_combined_dtype` exactly (np.result_type normalizes the
    spelling); "" is the same not-known sentinel ingest writes — never
    NaN, which would reach the derived catalog as the string "nan".
    """
    key = "" if value is None or pd.isnull(value) else str(value)
    if key not in cache:
        combined = _combined_dtype(pd.Series([key], dtype=object))
        cache[key] = "" if combined is None else str(combined)
    return cache[key]


_REPORT_COLUMNS = (
    "span",
    "gap_total",
    "gap_size",
    "covered",
    "coverage",
    "missing",
    "group_id",
)


def _report_dim_columns(df: pd.DataFrame, name: str, carried) -> tuple[str, str, str]:
    """
    Return the envelope columns of `name`, checked for a usable report.

    `get_interval_columns` words its error for chunking, and a carried
    attr sharing an emitted column's name would overwrite it rather than
    fail, so both are policed here instead. The envelope columns count
    as emitted: grouping by one would leave the frame two columns of
    that name, which no longer answers to `frame[name]` as a series.
    """
    columns = (f"{name}_min", f"{name}_max", f"{name}_step")
    if missing := set(columns) - set(df.columns):
        dims = get_dim_names_from_columns(df)
        msg = (
            f"Cannot report on {name!r}: no {sorted(missing)} in the "
            f"relation. Valid dimensions or columns are {dims}."
        )
        raise ParameterError(msg)
    emitted = set(_REPORT_COLUMNS) | set(columns)
    if collide := sorted(set(carried) & emitted):
        msg = (
            f"Cannot group a report by {collide}: the name(s) collide with "
            "the columns the report emits."
        )
        raise ParameterError(msg)
    return columns


def _report_preamble(df, name, group, on_missing_dim):
    """
    Resolve what both reports need before they can differ.

    Returns the prepared relation, its carried columns, and the
    envelope column names -- kept in one place so the two reports
    cannot drift apart in how they group, validate, or label.
    """
    group_attrs = _resolve_group_attrs(group, set(df.columns))
    names = _report_dim_columns(df, name, group_attrs)
    df = _prepare_relation(df, name, on_missing_dim, "dimension", "gap reporting")
    _refuse_text(df[names[0]], name, "Gaps and coverage are measured between")
    return df, group_attrs, _gap_carried_columns(df, name, group_attrs), names


def _gap_carried_columns(df: pd.DataFrame, name: str, group_attrs) -> list[str]:
    """
    Return the cell columns a report shows, in a stable order.

    Other dimensions partition a report without appearing in it;
    `group_id` tells cells apart instead. The dimension's units are kept:
    they name what the reported magnitudes are in, and
    `present_units_columns` makes them public at the spool boundary. The
    kind attrs are shown by value, which is why they are listed here rather
    than reached through `_kind_codes`.
    """
    cols = [x for x in group_attrs if x in df.columns]
    cols += _cell_columns(df, name)
    return list(dict.fromkeys(cols))


def _ordered_cells(df: pd.DataFrame, name: str, group_attrs, carried):
    """Yield the rows of each cell of `df`, rows of one kind, in report order."""
    cells = _cell_labels(
        df, name, group_attrs, dc.get_config().sampling_group_tolerance
    )
    df = _adopt_lone_steps(df, name, cells)
    grouped = df.groupby(cells, sort=False)
    groups = grouped.groups
    mins = grouped[f"{name}_min"].min()
    stated = {
        label: tuple(df.loc[index, x].iloc[0] for x in carried)
        for label, index in groups.items()
    }
    order = sorted(
        groups, key=lambda label: (mins[label], [str(x) for x in stated[label]])
    )
    for label in order:
        yield df.loc[groups[label]]


def _cell_gaps(df: pd.DataFrame, name: str, group_attrs, tolerance, max_shift):
    """
    Yield `(cell rows, gaps in that cell)` for every cell in `df`.

    A gap is each seam `_cell_seams` opens a stretch at, so it is exactly
    where chunk with the same arguments splits. Cells come in envelope-min
    order, as partitions do (spec 8), and ties break on what the cell
    states rather than on a patch row, which is positional — so a report
    never depends on the order the relation happened to arrive in. Each
    cell's ordinal rides on its gaps as `group_id`, which is the only
    thing that always tells two cells apart: sampling group and
    structural def keys partition without being shown. Rows stating the
    dimension in several kinds report each kind alone, as a spool of that
    kind would, in order of the kinds' first rows.
    """
    min_name, max_name, step_name = _dim_columns(df, name)
    carried = _gap_carried_columns(df, name, group_attrs)
    parts = _kind_parts(df, name, group_attrs)
    parts = [_normalize_chunk_units(x, name) for x in parts] or [df]
    cells = (y for x in parts for y in _ordered_cells(x, name, group_attrs, carried))
    for group_id, sub in enumerate(cells):
        tol = _cell_tolerance(tolerance, sub, name)
        seams = _cell_seams(_integer_ticks(sub, name), name, tol, max_shift)
        found = (seams["_joined"] == "gap").to_numpy() & seams["_keep"].to_numpy()
        opened = seams[found].sort_values("_gap_min")
        low, high = opened["_gap_min"].to_numpy(), opened["_gap_max"].to_numpy()
        # the row opening each gap states the step, signed as the coordinate is
        gaps = pd.DataFrame(
            {
                min_name: low.astype(sub[min_name].dtype),
                max_name: high.astype(sub[max_name].dtype),
                step_name: sub.loc[opened.index, step_name].to_numpy(),
                "gap_size": high - low,
                "missing": opened["_missing"].to_numpy(),
                "group_id": np.full(len(opened), group_id, dtype=np.int64),
            }
            | {x: sub[x].iloc[:1].repeat(len(opened)).to_numpy() for x in carried}
        )
        yield group_id, sub, gaps


def _empty_report(columns: dict) -> pd.DataFrame:
    """
    Build a report frame with no rows but the right columns and dtypes.

    Callers pass empty slices of relation columns, or expressions over
    them, so a caller which sums or groups an empty report gets the
    dtypes the same relation would give populated. Purely computed
    columns (`coverage`, `group_id`) pass a bare typed Series instead.
    """
    return pd.DataFrame({k: v.iloc[:0] for k, v in columns.items()})


def build_gap_frame(
    df: pd.DataFrame,
    name: str,
    *,
    tolerance: float | Quantity | np.timedelta64 | GapTolerance | None = None,
    max_shift: float | None = None,
    group: str | Sequence[str] | None = None,
    on_missing_dim: Literal["raise", "drop"] = "drop",
) -> pd.DataFrame:
    """
    Report every discontinuity along ``name`` in a flat patch relation.

    One row per gap, over the same cells and the same continuity rule
    `dascore.utils._chunk_plan.build_chunk_plan`
    uses, so a gap here is exactly a boundary chunk refuses to merge.
    `{name}_min` is the last sample before the gap and `{name}_max` the
    first sample after it, so `gap_size` is their difference.
    """
    df, group_attrs, carried, names = _report_preamble(df, name, group, on_missing_dim)
    min_name, max_name, step_name = names
    tolerance = (
        None
        if tolerance is None
        else GapTolerance.from_user(tolerance, name, seam=True)
    )
    max_shift = resolve_max_shift(max_shift)
    columns = [min_name, max_name, step_name, "gap_size", "missing", "group_id"]
    columns += carried
    # Contiguous cells are dropped rather than concatenated: their empty
    # frames carry object-dtype attr columns, which would widen the
    # dtypes of the gappy cells they are concatenated with.
    cells = _cell_gaps(df, name, group_attrs, tolerance, max_shift)
    frames = [x for _, _, x in cells if len(x)]
    if not frames:
        return _empty_report(
            {
                min_name: df[min_name],
                max_name: df[max_name],
                step_name: df[step_name],
                "gap_size": df[max_name] - df[min_name],
                "missing": pd.Series(dtype=float),
                "group_id": pd.Series(dtype=np.int64),
            }
            | {x: df[x] for x in carried},
        )[columns]
    # cells come in group order, each's gaps in order; a sort would compare
    # the values of two kinds
    return pd.concat(frames, ignore_index=True)[columns]


def build_coverage_frame(
    df: pd.DataFrame,
    name: str,
    *,
    tolerance: float | Quantity | np.timedelta64 | GapTolerance | None = None,
    max_shift: float | None = None,
    group: str | Sequence[str] | None = None,
    on_missing_dim: Literal["raise", "drop"] = "drop",
) -> pd.DataFrame:
    """
    Summarize how much of each cell's span along ``name`` holds data.

    One row per cell, over the same cells
    `dascore.utils._chunk_plan.build_gap_frame`
    reports in and sharing its `group_id`: `span` is the cell's full
    extent, `gap_total` the sum of its gaps, `covered` the rest, and
    `coverage` their ratio.
    """
    df, group_attrs, carried, names = _report_preamble(df, name, group, on_missing_dim)
    min_name, max_name, step_name = names
    tolerance = (
        None
        if tolerance is None
        else GapTolerance.from_user(tolerance, name, seam=True)
    )
    max_shift = resolve_max_shift(max_shift)
    columns = [
        min_name,
        max_name,
        step_name,
        "span",
        "gap_total",
        "covered",
        "coverage",
        "missing",
        "group_id",
        *carried,
    ]
    rows = []
    for group_id, sub, gaps in _cell_gaps(df, name, group_attrs, tolerance, max_shift):
        low, high = sub[min_name].min(), sub[max_name].max()
        span = high - low
        # Sum through the span itself when there are no gaps, so a
        # contiguous cell's total is a zero of the span's own dtype.
        gap_total = gaps["gap_size"].sum() if len(gaps) else span - span
        rows.append(
            {
                min_name: low,
                max_name: high,
                # D7: one step everywhere in a cell, as chunk advertises.
                step_name: get_middle_value(sub[step_name].to_numpy()),
                "span": span,
                "gap_total": gap_total,
                # unknown where a gap's step is
                "missing": gaps["missing"].sum(skipna=False),
                "group_id": group_id,
            }
            | {x: sub[x].iloc[0] for x in carried}
        )
    if not rows:
        span = df[max_name] - df[min_name]
        return _empty_report(
            {
                min_name: df[min_name],
                max_name: df[max_name],
                step_name: df[step_name],
                "span": span,
                "gap_total": span,
                "covered": span,
                "coverage": pd.Series(dtype=float),
                "missing": pd.Series(dtype=float),
                "group_id": pd.Series(dtype=np.int64),
            }
            | {x: df[x] for x in carried},
        )[columns]
    out = pd.DataFrame(rows)
    out["covered"] = out["span"] - out["gap_total"]
    # A zero span is a single sample, which is wholly covered; dividing
    # would make it NaN and read as "unknown" rather than "all there".
    # Row by row, since rows of two kinds share the column.
    covered, total = (
        np.array([to_float(y) for y in out[x]], dtype=float)
        for x in ("covered", "span")
    )
    out["coverage"] = np.divide(
        covered, total, out=np.ones_like(total), where=total != 0
    )
    return out[columns].reset_index(drop=True)


def build_chunk_plan(
    df: pd.DataFrame,
    *,
    overlap=None,
    keep_partial: bool = False,
    tolerance: float | Quantity | np.timedelta64 | GapTolerance | None = None,
    max_shift: float | None = None,
    conflict: CONFLICT = "raise",
    group=None,
    on_missing_dim: Literal["raise", "drop"] = "raise",
    fill_value=None,
    **kwargs,
) -> ChunkPlan:
    """
    Build a chunk plan from a flat patch relation.

    Parameters mirror `Spool.chunk` (see the chunking formalities spec);
    one keyword names the dimension to chunk and its length (`None`/`...`
    merges). Patches join under the seam test (`_cell_seams`) and each
    stretch gets one grid (`_fit_grids`), which windows are cut from;
    ``fill_value``, which only `Spool.fill_gaps` passes, instead fills the
    seams `tolerance` joins, keeping each source's labels.

    Windows follow each grid's exact terms where ``df`` carries them, as
    the spool's own relation does. A frame without them, hand-built or from
    `Spool.get_contents` (which rounds steps to whole nanoseconds), is
    planned on its rounded step and can drift on a fractional grid; use
    `Spool.chunk` for those.
    """
    if len(kwargs) != 1:
        msg = (
            f"Chunking only supported along one dimension. You passed kwargs: {kwargs}"
        )
        raise ParameterError(msg)
    (name, value), *_ = kwargs.items()
    if explicit_ranges(value) is not None:
        msg = (
            "chunk takes lengths only. For explicit (n, 2) windows use "
            "Spool.cut, which joins each window, or Spool.select, which "
            "returns each source's matching part unjoined."
        )
        raise ParameterError(msg)
    # Fail here rather than later at assembly, so the error points at the
    # offending chunk call. See #804.
    validate_conflict(conflict)
    if tolerance is not None:
        tolerance = GapTolerance.from_user(tolerance, name, seam=True)
    max_shift = resolve_max_shift(max_shift)
    value = None if value is Ellipsis else value
    # Police quantities before merge_mode is decided: a NaN magnitude is
    # null, so a nan-valued size would silently merge the whole spool
    # when the user asked for a size *cap*.
    for label, quant in (("chunk value", value), ("overlap", overlap)):
        _validate_quantity(label, quant, name)
    merge_mode = bool(pd.isnull(value))
    if merge_mode and (keep_partial or overlap):
        msg = (
            "When chunk value is None (ie chunking is used for merging) "
            "keep_partial and overlap are not supported."
        )
        raise ParameterError(msg)
    if not merge_mode:
        assert value is not None  # pd.isnull(None) is True, so merge_mode covers it
        zero = to_timedelta64(0) if is_timedelta64(value) else 0
        if value <= zero:
            msg = "Chunk value must be greater than 0."
            raise ParameterError(msg)
    _validate_on_missing_dim(on_missing_dim)
    min_name, max_name = f"{name}_min", f"{name}_max"
    if min_name not in df.columns and not df.empty:
        msg = f"No patch in the spool has a {name!r} dimension to chunk."
        raise ChunkError(msg)
    empty_members = pd.DataFrame(
        columns=["output_id", "_patch_row", min_name, max_name, "_modified"]
    )
    group_attrs = _resolve_group_attrs(group, set(df.columns))
    params = dict(
        overlap=overlap,
        keep_partial=keep_partial,
        tolerance=tolerance,
        max_shift=max_shift,
        fill_value=fill_value,
        conflict=conflict,
        on_missing_dim=on_missing_dim,
        group=group_attrs,
        sampling_group_tolerance=dc.get_config().sampling_group_tolerance,
    )
    if not df.empty:
        df = _prepare_relation(df, name, on_missing_dim)
        _refuse_text(df[min_name], name, "Patches are chunked along")
    if df.empty:
        outputs = pd.DataFrame(columns=[min_name, max_name, "output_id"])
        return ChunkPlan(outputs, empty_members, name, value, params)
    if len(parts := _kind_parts(df, name, group_attrs)) > 1:
        # each kind plans alone, as a spool of that kind would; one too short
        # for any output is skipped, as a stretch is, unless every kind is
        plans, short = [], []
        for part in parts:
            try:
                plans.append(
                    build_chunk_plan(
                        part,
                        overlap=overlap,
                        keep_partial=keep_partial,
                        tolerance=tolerance,
                        max_shift=max_shift,
                        conflict=conflict,
                        group=group,
                        on_missing_dim=on_missing_dim,
                        fill_value=fill_value,
                        **{name: value},
                    )
                )
            except _NoOutputError as exc:
                short.append(exc)
        if not plans:
            raise short[0]
        return stack_plans(plans)
    frame_dtype = df[min_name].dtype
    df = seams = _seams(df, name, params["group"], tolerance, max_shift)
    # a fill spreads no labels
    warned = fill_value is None and _warn_tolerance_joins(seams, name, tolerance)
    per_partition = _needs_partition_resolution(value, overlap)
    if not per_partition:
        value_c, overlap_c = _coerce_length_overlap(value, overlap, df[min_name].dtype)
    size_diagnostics: list[dict] = []
    sorted_df, codes, seg_starts, g_starts, g_stops = _partition_frames(
        seams, seams["_stretch"], name
    )
    n_parts = len(seg_starts)
    seg_ends = np.r_[seg_starts[1:], len(sorted_df)]
    step_all = get_interval_columns(sorted_df, name)[2].to_numpy()
    part_steps = np.array(  # D7: one step everywhere per partition
        [get_middle_value(step_all[a:b]) for a, b in zip(seg_starts, seg_ends)]
    )
    adopted_col = f"_{name}_adopted"
    adopted_all = (
        sorted_df[adopted_col].to_numpy(dtype=bool)
        if adopted_col in sorted_df
        else np.zeros(len(sorted_df), dtype=bool)
    )
    start_all = sorted_df[min_name].to_numpy()
    stop_all = sorted_df[max_name].to_numpy()
    ticks = _counts_ticks(start_all.dtype)
    # a grid labels in the dtype every source stores its labels in
    stated_dtypes = sorted_df.get(f"_{name}_coord_dtype", pd.Series([""]))
    stored = {str(x) for x in stated_dtypes.unique()}
    stated = len(stored) == 1 and min(stored).startswith(("int", "uint", "float"))
    label_dtype = np.dtype(min(stored)) if stated else start_all.dtype
    mod_after = (
        sorted_df["_modified"].fillna(False).to_numpy(dtype=bool)
        if "_modified" in sorted_df.columns
        else np.zeros(len(sorted_df), dtype=bool)
    )
    lo_all = sorted_df["_lo"].to_numpy().astype(start_all.dtype)
    hi_all = sorted_df["_hi"].to_numpy().astype(stop_all.dtype)
    mod_after = mod_after | (lo_all != start_all) | (hi_all != stop_all)
    # a row wholly inside earlier ones adds nothing, though its attrs
    # are still policed with its partition's
    keep_row = sorted_df["_keep"].to_numpy(dtype=bool)
    # kept-row (member candidate) arrays; partitions stay contiguous, so
    # partition p's kept rows sit in [koffsets[p], koffsets[p + 1])
    kept_df = sorted_df[keep_row].reset_index(drop=True)
    kcodes = codes[keep_row]
    src1, src2 = lo_all[keep_row], hi_all[keep_row]
    korig_min, korig_max = start_all[keep_row], stop_all[keep_row]
    kpids = kept_df["_patch_row"].to_numpy()
    ksteps, kmod = step_all[keep_row], mod_after[keep_row]
    kadopted = adopted_all[keep_row]
    koffsets = np.r_[0, np.cumsum(np.bincount(kcodes, minlength=n_parts))]
    shift_all = np.zeros(len(kept_df))
    lattice = _sample_lattices(kept_df, name)
    if fill_value is None:
        grids, relabel, shift_all = _fit_grids(
            kept_df, kcodes, n_parts, name, max_shift, label_dtype, lattice
        )
    else:  # a fill keeps each stretch on its first row's grid
        fill = _fill_grids(kept_df, kcodes, n_parts, name, label_dtype, lattice)
        grids, kept_df["_pos"] = fill
        relabel = np.ones(n_parts, dtype=bool)
    gridded = np.array([x is not None for x in grids], dtype=bool)
    regular = not merge_mode
    # labels read from the sources of rows stating no step (`with_labels`)
    if (labels := kept_df.get(f"_{name}_labels")) is not None:
        labels = [_sorted_labels(x, start_all.dtype) for x in labels]
        labels = pd.Series(labels, dtype=object).to_numpy()
    if regular:
        # a window covering a row with its own labels takes it as it is
        _, stride, *_, width, own_min, own_max = lattice
        plain = (stride == 0) | ((src1 == own_min) & (src2 == own_max))
        edge = src2 + 2 * _GRID_SNAP_RTOL * width if src2.dtype.kind == "f" else src2
    has_dtype = "_dtype" in sorted_df.columns
    if has_dtype:
        # The element dtype resolves per *output*, not per partition: a
        # partition may legitimately mix dtypes, but an output drawing
        # only from its float32 members really is float32, and claiming
        # the partition-wide upcast would both over-size a later chunk
        # and make the plan row disagree with the patch it assembles
        # (which spool equality compares). Uniform partitions (the
        # common case) resolve in one shot; mixed ones resolve per
        # output below. Carried privately (see SPOOL_EARLY_RENAMES)
        # because a size-based chunk needs it.
        dtype_all = sorted_df["_dtype"].to_numpy()
        kdtypes = dtype_all[keep_row]
        dtype_cache: dict[str, str] = {}

    def _dtypes_of(part, m_counts, rel_src, fed, alone=()):
        """Each fed output's dtype; ``rel_src`` is relative to the partition."""
        part_dtypes = dtype_all[seg_starts[part] : seg_ends[part]]
        if len(pd.unique(part_dtypes)) == 1:
            uniform = _uniform_dtype_str(part_dtypes[0], dtype_cache)
            return np.full(int(fed.sum()), uniform, dtype=object)
        # each output's members are contiguous in rel_src, so the
        # per-output dtype pools are simple slices
        kdt = kdtypes[koffsets[part] : koffsets[part + 1]]
        bounds = np.cumsum(m_counts) - m_counts
        # an all-fill output draws only on a donor (``alone``), so it is
        # the partition, not its own pool, which names its dtype
        whole = _combined_dtype(pd.Series(part_dtypes, dtype=object))
        combined = [
            whole
            if out in alone
            else _combined_dtype(
                pd.Series(
                    kdt[rel_src[bounds[out] : bounds[out] + m_counts[out]]],
                    dtype=object,
                )
            )
            for out in np.flatnonzero(fed)
        ]
        return np.array(["" if x is None else str(x) for x in combined], dtype=object)

    active = np.zeros(n_parts, dtype=bool)
    fed_counts = np.zeros(n_parts, dtype=np.intp)
    sub_sample = np.zeros(n_parts, dtype=bool)
    out_starts, out_stops, out_ids = [], [], []
    m_out_ids, m_src, m_lo, m_hi, m_parts, dtype_parts = [], [], [], [], [], []
    out_grids: list = []  # per output: its slice of a grid
    pending = []  # (list slot, partition, ids, first and last positions)
    next_id = 0
    # An error hit while processing partition p is deferred until the
    # partitions before p have been policed for conflicts: the old
    # per-partition loop policed each partition before touching the
    # next, so an earlier partition's CoordMergeError outranks a later
    # partition's resolution error.
    deferred: BaseException | None = None
    for part in range(n_parts):
        part_step = part_steps[part]
        if per_partition and not merge_mode:
            # The bound itself is enforced by the packing factor, which is
            # measured in units of this step and so cancels the choice
            # (length works out to n_samples / max density either way).
            # The smallest step is still the better unit: it makes the
            # flooring granularity the finest the partition allows.
            sub = sorted_df.iloc[seg_starts[part] : seg_ends[part]]
            size_step = np.abs(step_all[seg_starts[part] : seg_ends[part]]).min()
            if gridded[part]:  # sized on the grid's spacing, floored to a tick
                grid = grids[part]
                size_step = abs(grid.step_num)
                size_step = size_step // grid.step_den if grid.exact else size_step
                if start_all.dtype.kind in "Mm":
                    size_step = np.timedelta64(int(size_step), "ns")
            try:
                value_c, overlap_c, diag = _resolve_partition_length(
                    value, overlap, sub, name, size_step, df[min_name].dtype
                )
            except Exception as exc:
                deferred = exc
                break
            if diag is not None:
                size_diagnostics.append({"first_output_id": next_id, **diag})
        if gridded[part]:
            if merge_mode:
                firsts = np.array([0], dtype=np.int64)
                lasts = np.array([grids[part].count - 1], dtype=np.int64)
            else:
                sub_sample[part] = value_c < abs(part_step)
                try:
                    firsts, lasts = _grid_windows(
                        grids[part], value_c, overlap_c, keep_partial
                    )
                except ChunkError:  # partition too short; skip (D8)
                    continue
                except Exception as exc:
                    deferred = exc
                    break
            active[part] = True
            ids_p = np.arange(next_id, next_id + len(firsts))
            next_id += len(firsts)
            # its members are found for every stretch at once, after the loop
            pending.append((len(out_starts), part, ids_p, firsts, lasts))
            held = (out_starts, out_stops, out_ids, m_out_ids, m_src, m_lo, m_hi)
            for slot in (*held, m_parts, out_grids):
                slot.append(None)
            if has_dtype:
                dtype_parts.append(None)
            continue
        if merge_mode:
            starts_p = g_starts[part : part + 1]
            stops_p = g_stops[part : part + 1]
        else:
            sub_sample[part] = not pd.isnull(part_step) and value_c < abs(part_step)
            cell = abs(part_step)
            try:
                start_stop = get_intervals(
                    g_starts[part],
                    g_stops[part],
                    value_c,
                    overlap=overlap_c,
                    # interval arithmetic is over (direction-free) envelope
                    # values; a descending coordinate's negative step would
                    # invert the final partial interval
                    step=abs(part_step),
                    # a stretch with no step has no partial window (rule 9)
                    keep_partials=keep_partial or pd.isnull(part_step),
                    tail=cell,
                )
            except ChunkError:  # partition too short; skip (D8)
                continue
            except Exception as exc:
                deferred = exc
                break
            starts_p, stops_p = start_stop[:, 0], start_stop[:, 1]
            ends_p = stops_p
        active[part] = True
        n_out = len(starts_p)
        ids_p = np.arange(next_id, next_id + n_out)
        next_id += n_out
        # Map each output onto the kept source rows it draws from.
        lo_k, hi_k = koffsets[part], koffsets[part + 1]
        s1, s2 = src1[lo_k:hi_k], src2[lo_k:hi_k]
        reach = starts_p, stops_p
        first_src = np.maximum(np.searchsorted(s1, starts_p, side="right") - 1, 0)
        last_src = np.searchsorted(s2, stops_p, side="left")
        last_src = np.minimum(last_src, len(s1) - 1)
        if regular:  # no member starts at or past its window's end
            last_src = np.minimum(last_src, np.searchsorted(s1, ends_p) - 1)
        m_counts = np.maximum(last_src - first_src + 1, 0)
        total = int(m_counts.sum())
        rel_out = np.repeat(np.arange(n_out), m_counts)
        offsets = np.repeat(np.cumsum(m_counts) - m_counts, m_counts)
        rel_src = np.arange(total) - offsets + np.repeat(first_src, m_counts)
        none = np.zeros(total, dtype=bool)
        lo = np.maximum(s1[rel_src], reach[0][rel_out])
        hi = np.minimum(s2[rel_src], reach[1][rel_out])
        if regular:
            rows, windows = rel_src + lo_k, (starts_p[rel_out], ends_p[rel_out])
            lo, hi = s1[rel_src], s2[rel_src]
            whole = plain[rows] & (windows[0] <= lo) & (edge[rows] < windows[1])
            if not whole.all():
                lo, hi = _member_samples(lo, hi, *windows, [x[rows] for x in lattice])
            if labels is not None:
                lo, hi, none = _labelled(lo, hi, s1[rel_src], *windows, labels[rows])
        # A member whose window holds none of its samples drops (#1008).
        overlap_ok = (lo <= hi) & ~none
        if not overlap_ok.all():
            rel_src, rel_out = rel_src[overlap_ok], rel_out[overlap_ok]
            lo, hi = lo[overlap_ok], hi[overlap_ok]
            m_counts = np.bincount(rel_out, minlength=n_out)
            total = int(m_counts.sum())
        # Plan invariant: every published output has at least one member.
        # An advertised row that cannot assemble is never surfaced as a
        # runtime error; it is not surfaced at all.
        fed = m_counts > 0
        fed_counts[part] = int(fed.sum())
        if regular and total:
            # an output's envelope is its members' first and last samples
            if total == n_out and fed.all():  # one member each
                starts_p, stops_p = lo, hi
            else:
                firsts = np.flatnonzero(np.r_[True, rel_out[1:] != rel_out[:-1]])
                starts_p, stops_p = np.array(starts_p), np.array(stops_p)
                starts_p[rel_out[firsts]] = np.minimum.reduceat(lo, firsts)
                stops_p[rel_out[firsts]] = np.maximum.reduceat(hi, firsts)
        out_grids.append([None] * int(fed.sum()))
        out_starts.append(starts_p[fed])
        out_stops.append(stops_p[fed])
        out_ids.append(ids_p[fed])
        m_out_ids.append(ids_p[rel_out])
        m_src.append(rel_src + lo_k)
        m_lo.append(lo)
        m_hi.append(hi)
        m_parts.append(np.full(total, part, dtype=np.intp))
        if has_dtype:
            dtype_parts.append(_dtypes_of(part, m_counts, rel_src, fed))
    if pending:
        # every stretch's windows at once: one search maps them onto rows
        win_parts = np.concatenate([np.full(len(x[3]), x[1]) for x in pending])
        win_first = np.concatenate([x[3] for x in pending])
        win_last = np.concatenate([x[4] for x in pending])
        counts = np.array([0 if x is None else x.count for x in grids], np.int64)
        # a stretch with no grid numbers no positions any window reaches
        offsets = np.where(gridded, np.r_[0, np.cumsum(counts)[:-1]], -(2**62))
        windows = (win_parts, win_first, win_last)
        rel_out, rel_src, lo, hi = _grid_members(
            windows, kept_df, kcodes, offsets, lattice, ticks, name
        )
        # a window inside a filled gap reads one sample of its stretch's
        # nearest row, which gives it the stretch's other dimensions
        ids = np.arange(len(win_first))
        lone = () if fill_value is None else np.setdiff1d(ids, rel_out)
        if len(lone):
            pos, rows = kept_df["_pos"].to_numpy(), np.empty(len(lone), np.int64)
            for num, window in enumerate(lone):
                cands = np.flatnonzero(kcodes == win_parts[window])
                rows[num] = cands[np.argmin(np.abs(pos[cands] - win_first[window]))]
            edge = (kept_df["_first"].to_numpy() * kept_df["_forward"].to_numpy())[rows]
            rel_out, rel_src = np.r_[rel_out, lone], np.r_[rel_src, rows]
            lo, hi = np.r_[lo, edge], np.r_[hi, edge]
            order = np.lexsort((rel_src, rel_out))
            rel_out, rel_src, lo, hi = (x[order] for x in (rel_out, rel_src, lo, hi))
        lo, hi = _as_values(lo, start_all.dtype), _as_values(hi, start_all.dtype)
        # every position belongs to a row, so every window is fed
        opens = np.flatnonzero(np.r_[True, rel_out[1:] != rel_out[:-1]])
        assert np.array_equal(rel_out[opens], np.arange(len(win_first)))
        kind = np.int64 if _counts_ticks(label_dtype) else label_dtype
        ends = [  # a stretch's grid labels its windows' ends
            np.concatenate([grids[x[1]].labels(x[k], kind) for x in pending])
            for k in (3, 4)
        ]
        ends = [
            _as_values(x, start_all.dtype)
            for x in (np.minimum(*ends), np.maximum(*ends))
        ]
        moved = relabel[win_parts]
        starts = np.where(moved, ends[0], np.minimum.reduceat(lo, opens))
        stops = np.where(moved, ends[1], np.maximum.reduceat(hi, opens))
        win_edges = np.r_[0, np.cumsum([len(x[3]) for x in pending])]
        member_edges = np.searchsorted(rel_out, win_edges)
        for num, (slot, part, ids_p, firsts, lasts) in enumerate(pending):
            a, b = win_edges[num], win_edges[num + 1]
            ma, mb = member_edges[num], member_edges[num + 1]
            fed = np.ones(b - a, dtype=bool)
            fed_counts[part] = b - a
            out_starts[slot], out_stops[slot] = starts[a:b], stops[a:b]
            out_ids[slot] = ids_p
            m_out_ids[slot] = ids_p[rel_out[ma:mb] - a]
            m_src[slot], m_lo[slot], m_hi[slot] = rel_src[ma:mb], lo[ma:mb], hi[ma:mb]
            m_parts[slot] = np.full(mb - ma, part, dtype=np.intp)
            out_grids[slot] = list(
                zip([part] * len(firsts), firsts, lasts - firsts + 1)
            )
            if has_dtype:
                m_counts = np.bincount(rel_out[ma:mb] - a, minlength=b - a)
                local = rel_src[ma:mb] - koffsets[part]
                alone = np.flatnonzero(np.isin(np.arange(a, b), lone))
                dtype_parts[slot] = _dtypes_of(part, m_counts, local, fed, alone)
    # Police the partitions which produced outputs; too-short (skipped)
    # partitions are exempt, and a conflict in a partition processed
    # before a deferred error outranks that error, exactly as the
    # per-partition loop raised them.
    nothing = np.empty(0, dtype=np.intp)  # concatenates with no outputs too
    member_ids = np.concatenate([nothing, *m_out_ids])
    src_rows = np.concatenate([nothing, *m_src])
    repeats = np.repeat(np.arange(n_parts), fed_counts)
    begins = np.diff(member_ids, prepend=-1) != 0
    opens, owner = np.flatnonzero(begins), np.cumsum(begins) - 1
    steps = _published(ksteps, kadopted)
    # a descending output loads its members from the top down
    down = np.logical_and.reduceat(to_float(ksteps[src_rows]) < 0, opens)
    heads = np.where(down, np.r_[opens[1:], len(src_rows)] - 1, opens)
    held = np.flatnonzero(keep_row)[src_rows]
    feeds = (repeats, held[heads], held, owner)
    carried = _carried_columns(
        sorted_df, codes, seg_starts, name, conflict, active, feeds
    )
    if deferred is not None:
        raise deferred
    if size_diagnostics:
        # Diagnostics are only collected on the size-chunk path, where the
        # chunk value is an information Quantity (is_data_size gated).
        assert isinstance(value, Quantity)
        params["size"] = {
            "requested_bytes": get_byte_count(value),
            "partitions": tuple(size_diagnostics),
        }
        # warn once per call, not once per partition
        if clamped := sum(x["clamped"] for x in size_diagnostics):
            msg = (
                f"A single sample along {name!r} is larger than the requested "
                f"size of {value} in {clamped} partition(s), so those patches "
                "contain one sample each and exceed the request. Chunk another "
                "dimension first to make them smaller."
            )
            warnings.warn(msg, UserWarning, stacklevel=_user_stacklevel())
    if not fed_counts.sum():
        if sub_sample.all():
            msg = (
                f"Could not chunk. The requested chunk length {value} is "
                f"shorter than the sample step along {name!r} "
                f"({np.abs(part_steps).min()}). Use a larger chunk length."
            )
            raise _NoOutputError(msg)
        msg = "Could not chunk. No segments with sufficient length found."
        # Say how short the data actually is, and name the two knobs which
        # make an over-long request work. Size chunks are excluded; their
        # request is in bytes, not comparable to a coordinate duration.
        if not merge_mode and not (isinstance(value, Quantity) and is_data_size(value)):
            assert value is not None  # a null value is merge_mode
            spans = (g_stops - g_starts) + np.abs(part_steps)
            best = int(np.argmax(spans))
            longest, requested = spans[best], value
            if is_timedelta64(longest):
                # seconds, which is what a time value is given in
                longest = f"{to_float(longest)} s"
                requested = f"{to_float(requested)} s"
            else:
                # the envelope is in the longest partition's own unit, so
                # name it; the request may be stated in another (#1058)
                unit = _partition_unit(sorted_df, name, seg_starts[best])
                longest = f"{longest} {unit}".strip()
            msg = (
                f"Could not chunk. The longest contiguous segment along "
                f"{name!r} is {longest}, shorter than the requested chunk "
                f"value of {requested}. Use a smaller chunk value, a larger "
                f"tolerance to join segments separated by gaps, or "
                f"keep_partial=True to keep the short segments."
            )
        raise _NoOutputError(msg)
    # Assemble the outputs table: envelopes and step, then the carried
    # columns, then the ids.
    data: dict[str, Any] = {
        min_name: np.concatenate(out_starts),
        max_name: np.concatenate(out_stops),
        f"{name}_step": part_steps[repeats],
        **({f"_{name}_coord_dtype": min(stored)} if stated else {}),  # as loaded
    }
    data |= carried
    data["output_id"] = np.concatenate(out_ids)
    if has_dtype:
        data["_dtype"] = np.concatenate(dtype_parts)
        if conflict != "raise" and "data_units" in carried:
            # Only the looser policies convert, and those never plan a window
            # of fill alone (`_PendingFill.windows`), whose dtype is another's.
            args = (carried["data_units"], sorted_df, held, owner, down)
            data["_dtype"] = _unit_converted_dtypes(data["_dtype"], *args)
    outputs = pd.DataFrame(data)
    unchanged = (
        (np.concatenate(m_lo) == korig_min[src_rows])
        & (np.concatenate(m_hi) == korig_max[src_rows])
        & ~kmod[src_rows]
    )
    if kadopted.any():
        # an output only of adopted samples states no step, as they don't
        alone = pd.Series(kadopted[src_rows]).groupby(member_ids).all()
        lone = outputs["output_id"].isin(alone.index[alone.to_numpy()])
        step_col = outputs[f"{name}_step"].to_numpy()
        outputs[f"{name}_step"] = _published(step_col, lone.to_numpy())
    members = pd.DataFrame(
        {
            "output_id": member_ids,
            "_patch_row": kpids[src_rows],
            min_name: np.concatenate(m_lo),
            max_name: np.concatenate(m_hi),
            f"{name}_step": steps[src_rows],
            "_modified": ~unchanged,
        }
    )
    if (origin := f"_{name}_source_envelope") in kept_df:
        # where a member's samples count from: a segment's first label, which
        # its source's range does not state
        members[origin] = kept_df[origin].to_numpy()[src_rows]
    # The partition's unit (single-valued after normalization) rides on
    # every member row: trim magnitudes mean THIS unit, not whatever
    # spelling the member's source file used.
    if (unit_col := f"_{name}_units") in sorted_df.columns:
        first_units = sorted_df[unit_col].iloc[seg_starts].reset_index(drop=True)
        member_parts = np.concatenate(m_parts)
        members[unit_col] = first_units.take(member_parts).reset_index(drop=True)
    pieces = (grids, relabel, out_grids, repeats)
    outputs, members = _describe_pieces(
        outputs, members, pieces, kept_df, src_rows, name, label_dtype
    )
    if labels is not None:  # kept labels state the step selecting them infers
        ends = (members[x].to_numpy() for x in (min_name, max_name))
        held = (members["output_id"], labels[src_rows], *ends)
        outputs = _with_inferred_steps(outputs, name, *held)
    members["shift"] = shift_all[src_rows]
    if not warned and (moved := members["shift"].max()) > 1:
        msg = (
            f"Joining moved labels by up to {moved:.3g} steps; each stretch of "
            "patches is spread over one grid. Use "
            "dc.config_context(sampling_group_tolerance=...) to keep patches of "
            "other rates apart."
        )
        warnings.warn(msg, UserWarning, stacklevel=_user_stacklevel())
    outputs = _carry_grids(outputs, members, sorted_df, name)
    # integers counted in ticks go back to the frame's floats
    back = dict.fromkeys([min_name, max_name], frame_dtype)
    return ChunkPlan(outputs.astype(back), members.astype(back), name, value, params)


@compose_docstring(conflict_desc=attr_conflict_description)
def build_concat_plan(
    df: pd.DataFrame,
    *,
    conflict: CONFLICT = "raise",
    group=None,
    **kwargs,
) -> ChunkPlan:
    """
    Build a plan concatenating patches in order (`Spool.concatenate`).

    Partitions as a chunk plan does — kind (the config's attrs, compared
    for equality, so a missing value is a value), dimensions, the identity
    of every other dimension (as the row loads, see
    `dascore.utils._cut_coords`), and how the concatenated dimension is
    spelled (its units and value kind; a patch with no values along it
    states neither, so it follows the one spelling the others share and
    forms its own group when they state two) — and then groups each
    partition's rows by the requested count in the order of the dimension
    (ascending or descending as the data run; given order when the rows
    have no envelope), with no sampling tolerance, no gap test, and no
    overlap removal. Patches which cannot be concatenated together land in
    separate outputs, never in an error. Remaining attributes must hold
    equal values within an output, policed by `conflict` exactly as a
    chunk plan polices them; non-dimensional coordinates are checked when
    the output is assembled.

    Parameters
    ----------
    df
        The flat patch relation to plan over.
    conflict
        {conflict_desc}
    group
        Attributes to partition on instead of the config's `patch_kind_attrs`.
    **kwargs
        One keyword naming the dimension and the number of patches per
        output; None (or ...) puts every patch of a partition in one
        output. A dimension no patch has concatenates along a new one.
    """
    if len(kwargs) != 1:
        msg = (
            f"concatenate requires exactly one dimension keyword, got {sorted(kwargs)}"
        )
        raise ParameterError(msg)
    validate_conflict(conflict)
    ((name, value),) = kwargs.items()
    value = None if value is Ellipsis else value
    if value is not None and not isinstance(value, (int, np.integer)):
        msg = (
            "The number of patches per concatenated output is a whole number; "
            f"got {value!r}. Pass None to put a whole partition in one output."
        )
        raise ParameterError(msg)
    count = None if value is None else int(value)
    if count is not None and count < 1:
        msg = "The number of patches per concatenated output must be at least 1."
        raise ParameterError(msg)
    min_name, max_name, step_name = f"{name}_min", f"{name}_max", f"{name}_step"
    unit_col = f"_{name}_units"
    names = _resolve_group_attrs(group, set(df.columns))
    params: dict[str, Any] = dict(mode="concat", count=count, conflict=conflict)
    params["group"] = names
    if df.empty:
        outputs = pd.DataFrame({"output_id": pd.Series(dtype=np.int64)})
        members = pd.DataFrame(
            {
                "output_id": pd.Series(dtype=np.int64),
                "_patch_row": pd.Series(dtype=object),
                "_modified": pd.Series(dtype=bool),
            }
        )
        return ChunkPlan(outputs, members, name, value, params)
    df = _ensure_patch_row(df).reset_index(drop=True)
    # rows which carry the name as a dimension; the others (a non-dimensional
    # coordinate of that name, or none) gain a new dimension in its place
    along = _structural(df, name)
    key_col = f"_{name}_def_key"
    has_coord = along | (df[key_col].notna().to_numpy() if key_col in df else False)
    # the public spelling names the coordinate just as the private one does
    envelope_cols = [
        x for x in (min_name, max_name, step_name, unit_col, f"{name}_units") if x in df
    ]
    if envelope_cols and (df[envelope_cols].notna().any(axis=1) & ~has_coord).any():
        # the envelope names belong to the dimension about to be created
        msg = (
            f"Cannot concatenate along the new dimension {name!r}: the "
            f"attributes {envelope_cols} would describe it. Rename them first."
        )
        raise ParameterError(msg)
    has_envelope = min_name in df.columns and max_name in df.columns
    if has_envelope and along.all() and df[[min_name, max_name]].isna().all(axis=None):
        # every member carries the dimension and none states a value for
        # it, as after reducing it with the default dim_reduce: the join
        # is an all-missing coordinate, which is rarely what was meant
        msg = (
            f"Concatenating along {name!r}, for which no patch holds values: "
            "the result's coordinate is all missing. This follows reducing "
            "the dimension with the default dim_reduce='empty'; reduce with "
            "dim_reduce='min' (or another reducer) to keep a label per patch."
        )
        warnings.warn(msg, DASCoreWarning, stacklevel=_user_stacklevel())
    if has_envelope:
        # one spelling per dimensionality, as a chunk plan: metres and
        # centimetres plan together and members convert on loading; only
        # numbers are stored per spelling, so only they convert
        df = _normalize_numeric_units(df, name)
    # The concatenated dimension's spelling partitions too: values with no
    # units cannot join values with units (they would be mixed), and a
    # datetime cannot join a number sharing its name and unit. A row with
    # no values along the dimension states no spelling; it follows the one
    # spelling the stated rows share (assembly fills its placeholders from
    # them, see `_joinable`) and forms its own group when they state two.
    spelling = pd.Series("", index=df.index, dtype=object)
    if unit_col in df.columns:
        # `known_only` first: a coordinate stated with no units spells that
        # null or "", and the two are one statement here as everywhere else.
        units = known_only(df[unit_col]).fillna("unitless").astype(object)
        if has_envelope:
            units = units.where(df[min_name].notna(), "")
        spelling = spelling.str.cat(units.where(along, ""))
    if has_envelope:
        family = df[min_name].map(_value_family)
        spelling = spelling.str.cat(family.where(along, ""), sep="|")
    keys: list = [_kind_codes(df, list(names))]
    if "dims" in df.columns:
        keys.append(df["dims"])
    keys += [_dim_key(df, x) for x in _other_dims(df, name)]
    # Everything a row states about itself; the dimension's spelling then
    # splits these further, the value-less rows following the stated ones.
    base = df.groupby(keys, dropna=False, sort=False).ngroup()
    stated = spelling.where(spelling.str.strip("|") != "")
    by_base = stated.groupby(base, sort=False)
    lone = by_base.transform("nunique") == 1
    spelling = spelling.mask(stated.isna() & lone, by_base.transform("first"))
    labels = df.groupby([base, spelling], dropna=False, sort=False).ngroup().to_numpy()
    # Order: partitions in order of first appearance, rows within one the
    # way the data run along the dimension (ascending by start, descending
    # by stop), then cut into runs of `count`. A partition without a known
    # step (irregular values, labels) or along a new dimension cannot tell
    # its orientation from envelopes, so it keeps its order; rows without
    # an envelope sort last.
    within = np.zeros(len(df))
    if has_envelope:
        starts = _order_key(df[min_name])
        stops = _order_key(df[max_name])
        no_steps = np.full(len(df), np.nan)
        steps = _directions(df[step_name]) if step_name in df else no_steps
        # the first row's step, null or not: a partition whose first row
        # has no step has no orientation, whatever a later row knows
        rows = pd.Series(np.arange(len(df)))
        first_step = steps[rows.groupby(labels).transform("first").to_numpy()]
        descending = np.nan_to_num(first_step, nan=0.0) < 0
        within = np.where(descending, -stops, starts)
        within = np.where(np.isnan(first_step) | ~along, 0.0, within)
        within = np.where(np.isnan(within), np.inf, within)
    perm = np.lexsort((np.arange(len(df)), within, labels))
    sorted_df = df.iloc[perm].reset_index(drop=True)
    part = labels[perm]
    position = pd.Series(part).groupby(part).cumcount().to_numpy()
    run = np.zeros_like(position) if count is None else position // count
    codes = pd.DataFrame({"p": part, "r": run}).groupby(["p", "r"], sort=False).ngroup()
    codes = codes.to_numpy()
    n_out = int(codes.max()) + 1
    sizes = np.bincount(codes, minlength=n_out)
    seg_starts = np.r_[0, np.cumsum(sizes)[:-1]]
    active = np.ones(n_out, dtype=bool)
    # non-dimensional coordinates are described from the members when the
    # catalog is derived (riders of the dimension follow it member by
    # member, so their envelopes differ by design) and policed by their
    # identity keys below; their envelopes are not attrs to carry, nor is
    # their being held policed
    blanked = {}
    for coord in _identified_coords(sorted_df) - {name}:
        structural = _structural(sorted_df, coord)
        if structural.all():
            continue
        for suffix in ("min", "max", "step"):
            if (col := f"{coord}_{suffix}") in sorted_df.columns:
                # kept where the coordinate is a dimension of the row
                blanked[col] = sorted_df[col].where(structural)
        if (col := f"_{coord}_dims") in sorted_df.columns:
            blanked[col] = sorted_df[col].where(structural)
    policed_df = sorted_df.assign(**blanked)
    carried = _carried_columns(policed_df, codes, seg_starts, name, conflict, active)
    data: dict[str, Any] = dict(carried)
    if has_envelope and not along.all():
        # rows gaining the dimension have no values along it; what their
        # column holds belongs to a coordinate the new dimension replaces
        kept = along[perm]
        blank = {c: sorted_df[c].where(kept) for c in envelope_cols if c in sorted_df}
        sorted_df = sorted_df.assign(**blank)
    by_output = sorted_df.groupby(codes, sort=True)
    if has_envelope:
        # A member with no values along the dimension (an aggregated
        # coordinate) has a null envelope, which the output's skips.
        # Labels are the awkward pair: they have no missing value, so a
        # member which states none cannot join them, and such an output
        # claims nothing until assembly refuses it.
        families = sorted_df[min_name].map(_value_family)
        by_family = families.replace("", np.nan).groupby(codes, sort=True)
        text = (by_family.first() == "text").fillna(False).to_numpy()
        blank = (families == "").groupby(codes, sort=True).any().to_numpy()
        undecided = pd.Series(text & blank)
        data[min_name] = by_output[min_name].min().where(~undecided).to_numpy()
        data[max_name] = by_output[max_name].max().where(~undecided).to_numpy()
        if unit_col in sorted_df.columns:
            # a member with no values along the dimension states no unit;
            # the output speaks the unit its stated members share, which is
            # what assembly joins in
            known = known_only(sorted_df[[unit_col]])[unit_col]
            data[unit_col] = known.groupby(codes, sort=True).first().to_numpy()
        if step_name in sorted_df.columns:
            data[step_name] = _concatenated_steps(sorted_df, codes, name)
    if "dims" in sorted_df.columns:
        dims = sorted_df["dims"].to_numpy()[seg_starts].astype(str)
        new_dim = np.array([name not in d.split(",") for d in dims])
        # a dimension the members carry without values is resized the same
        # way, and is identified the same way: by how long it comes out
        stated = np.zeros(n_out, dtype=bool)
        if min_name in data:
            stated = ~pd.isnull(pd.Series(data[min_name])).to_numpy()
        value_less = new_dim | ~stated
        if new_dim.any():
            # an output whose members lack the dimension gains it, one
            # sample per member, as a dimension without values (the name
            # may have been a non-dimensional coordinate, which the new
            # dimension replaces, so no envelope is claimed for it)
            data["dims"] = [
                ",".join([*[x for x in d.split(",") if x], name]) if n else d
                for d, n in zip(dims, new_dim)
            ]
            for x in (min_name, max_name, step_name):
                if x in data:
                    data[x] = [None if n else v for v, n in zip(data[x], new_dim)]
            # its identity is that of a value-less coordinate of its length
            # (what ingesting the assembled patch would record), so outputs
            # of different counts stay apart when a later plan partitions
            # on it
            keys = list(data.get(key_col, pd.Series([None] * n_out, dtype=object)))
            keys = [
                f"fp:{dc.core.coords.get_coord(shape=(int(s),)).data_id}" if n else k
                for k, n, s in zip(keys, new_dim, sizes)
            ]
            data[key_col] = pd.Series(keys, dtype=object)
        if (existing := value_less & ~new_dim).any():
            # a dimension the members carry without values is resized too,
            # and the relation says nothing about how long it comes out;
            # what the members are is the best identity available, and it
            # is not a claim about values
            keys = list(data.get(key_col, pd.Series([None] * n_out, dtype=object)))
            member_keys = _member_key_digests(sorted_df, codes, name)
            keys = [
                digest if e and digest is not None else k
                for k, e, digest in zip(keys, existing, member_keys)
            ]
            data[key_col] = pd.Series(keys, dtype=object)
    if "_dtype" in sorted_df.columns:
        all_dtypes = sorted_df["_dtype"]
        dtypes = by_output["_dtype"]
        uniform = dtypes.nunique(dropna=False).to_numpy() == 1
        first = dtypes.first().to_numpy(dtype=object)
        combined = [
            first[i] if uniform[i] else _combined_dtype(all_dtypes.iloc[a : a + n])
            for i, (a, n) in enumerate(zip(seg_starts, sizes))
        ]
        if conflict != "raise" and "data_units" in sorted_df.columns:
            # settling on one spelling of the data units converts the members
            # stated otherwise, which floats an integer array; `drop` reaches
            # the same conversion, since units are reconciled either way
            stated = known_only(sorted_df[["data_units"]])["data_units"]
            converts = stated.groupby(codes, sort=True).nunique(dropna=True) > 1
            combined = [
                str(np.result_type(x, np.float64)) if c and not pd.isnull(x) else x
                for x, c in zip(combined, converts.to_numpy())
            ]
        data["_dtype"] = ["" if pd.isnull(x) else str(x) for x in combined]
    data["output_id"] = np.arange(n_out)
    outputs = pd.DataFrame(data)
    # members load whole unless the rows are themselves trims (a re-plan
    # over a chunked view), whose ranges they then keep
    members = pd.DataFrame(
        {"output_id": codes, "_patch_row": sorted_df["_patch_row"].to_numpy()}
    )
    if has_envelope:
        origin = f"_{name}_source_envelope"  # see `build_chunk_plan`
        for col in (min_name, max_name, step_name, unit_col, origin):
            if col in sorted_df.columns:
                members[col] = sorted_df[col].to_numpy()
    modified = sorted_df["_modified"] if "_modified" in sorted_df.columns else False
    members["_modified"] = np.asarray(modified, dtype=bool)
    grids = sorted_df.get(grid_col := f"_{name}_grid", pd.Series(dtype=object))
    rounded = grids.map(lambda x: isinstance(x, tuple) and x[1] > 1)
    if rounded.any() and sorted_df[min_name].dtype.kind in "mM":
        # patches in turn on one fractional grid are one segment of it, which
        # steps rounded to whole ticks can't tell
        outputs = _carry_grids(outputs, members, sorted_df, name)
        steps = by_output[step_name].first().where(outputs[grid_col].notna())
        whole = ~rounded.groupby(codes).any()
        outputs[step_name] = outputs[step_name].where(whole, steps)
    return ChunkPlan(outputs, members, name, value, params)


def _normalize_numeric_units(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """
    `_normalize_chunk_units` for the numeric rows of an envelope of mixed kinds.

    A dimension name shared by numeric and, say, datetime coordinates holds
    an object column, which the chunk normalizer leaves alone; the numeric
    rows still deserve one spelling per dimensionality.
    """
    min_name, max_name, step_name = f"{name}_min", f"{name}_max", f"{name}_step"
    if min_name not in df.columns:
        return df
    numeric = df[min_name].map(_value_family).to_numpy() == "number"
    if not numeric.any():
        return df
    cols = [x for x in (min_name, max_name, step_name, f"_{name}_units") if x in df]
    # the numeric rows are coerced from the column's kind-agnostic dtype;
    # otherwise the chunk normalizer, which reads the dtype, would pass
    # over rows which are numbers in an object column
    part = df.loc[numeric, :].copy()
    for col in (min_name, max_name, step_name):
        if col in part:
            part[col] = _coerce(part[col], "number")
    part = _normalize_chunk_units(part, name)
    if numeric.all():
        return df.assign(**{c: part[c] for c in cols})
    out = df.copy()
    for col in cols:
        out[col] = out[col].astype(object)
        out.loc[numeric, col] = part[col].astype(object)
    return out


def _directions(steps: pd.Series) -> np.ndarray:
    """The sign of each step (±1.0), NaN where missing or without a sign."""

    def direction(step):
        if pd.isnull(step) or isinstance(step, str):
            return np.nan
        zero = step * 0
        if step == zero:  # a constant coordinate runs neither way
            return np.nan
        return -1.0 if step < zero else 1.0

    return np.array([direction(x) for x in steps], dtype=float)


def _value_family(value) -> str:
    """The kind of an envelope value: datetime, timedelta, number, or text."""
    if pd.isnull(value):
        return ""
    if isinstance(value, np.datetime64 | pd.Timestamp):
        return "datetime"
    if isinstance(value, np.timedelta64 | pd.Timedelta):
        return "timedelta"
    if isinstance(value, str):
        return "text"
    return "number"


def _identified_coords(df: pd.DataFrame) -> set[str]:
    """The coordinates a relation identifies (those with a def-key column)."""
    return {
        col[1 : -len("_def_key")]
        for col in df.columns
        if col.startswith("_") and not col.startswith("__") and col.endswith("_def_key")
    }


def _structural(df: pd.DataFrame, coord: str) -> np.ndarray:
    """Per row, whether `coord` is one of the row's dimensions."""
    if "dims" not in df.columns:
        return np.zeros(len(df), dtype=bool)
    return _names_dim(df["dims"], coord)


def only_labels(rows: pd.DataFrame, name: str) -> np.ndarray:
    """Whether each row's coordinate is of text, or of several labels and no step."""
    low, high, step = (rows[f"{name}_{x}"] for x in ("min", "max", "step"))
    text = low.map(lambda x: isinstance(x, str)).astype(bool)
    return (text | (low.notna() & step.isna() & (low != high))).to_numpy()


def _member_key_digests(sorted_df: pd.DataFrame, codes: np.ndarray, name: str):
    """
    A "cat:" identity per output, digesting the identities it joins.

    Outputs joining the same members in the same order come out the same;
    the digest is deliberately not an "fp:" key, since it claims nothing
    about values the relation never saw.
    """
    col = f"_{name}_def_key"
    assert col in sorted_df.columns, "a value-less target states an identity"
    out: list[str | None] = []
    for _, group in sorted_df[col].groupby(codes, sort=True):
        if group.isna().any():
            out.append(None)
            continue
        if len(group) == 1:
            # nothing was joined, so the member's own identity stands
            out.append(str(group.iloc[0]))
            continue
        spelled = ",".join(map(str, group))
        out.append(f"cat:{hashlib.sha256(spelled.encode()).hexdigest()[:32]}")
    return out


def _order_key(values: pd.Series) -> np.ndarray:
    """
    Sortable floats for an envelope column: dense ranks of the native values.

    Ranks rather than float conversions, which would fold nanosecond
    timestamps a few hundred apart into one key. Missing values rank NaN.
    """
    out = np.full(len(values), np.nan)
    families = values.map(_value_family).to_numpy()
    for family in {x for x in families if x}:
        # each kind ranks among its own (kinds never share a partition)
        mask = families == family
        out[mask] = _coerce(values[mask], family).rank(method="dense").to_numpy()
    return out


def _coerce(values: pd.Series, family: str) -> pd.Series:
    """Give an object column of one value family its native dtype."""
    if family == "datetime":
        return pd.to_datetime(values)
    if family == "timedelta":
        return pd.to_timedelta(values)
    if family == "text":
        return values.astype(str)
    if values.dtype.kind in "mMO":  # nulls a time column or objects hold as NaT
        values = values.astype(object).where(values.notna())
    return pd.to_numeric(values)


def _concatenated_steps(sorted_df: pd.DataFrame, codes: np.ndarray, name: str):
    """
    The step of each output's concatenated coordinate, where it stays even.

    One shared step and each member starting one step after the previous
    member stops keep the coordinate a range; anything else (a gap, an
    overlap, mixed steps, no step) leaves it without a step, as the
    assembled coordinate will be.
    """
    steps = sorted_df[f"{name}_step"]
    by_output = steps.groupby(codes, sort=True)
    one_step = (by_output.nunique(dropna=True) == 1) & (
        by_output.count() == by_output.size()
    )
    starts, stops = sorted_df[f"{name}_min"], sorted_df[f"{name}_max"]
    same_output = pd.Series(codes).shift(1).to_numpy() == codes
    # descending data run from their max to their min, so the next member
    # starts (at its max) one step below the previous member's min. Each
    # value family does its own arithmetic (an output holds one family);
    # labels have none, so a text output has no step.
    families = starts.map(_value_family).to_numpy()
    follows = np.zeros(len(sorted_df), dtype=bool)
    for family in {x for x in families if x and x != "text"}:
        mask = families == family
        lo, hi = _coerce(starts[mask], family), _coerce(stops[mask], family)
        step = steps[mask]
        # a member of segments states no step, None in a column of objects
        step = pd.to_numeric(step) if family == "number" else pd.to_timedelta(step)
        ascending = _directions(step) >= 0
        forward = (lo == hi.shift(1) + step).to_numpy()
        backward = (hi == lo.shift(1) + step).to_numpy()
        follows[mask] = np.where(ascending, forward, backward)
    follows |= ~same_output
    contiguous = pd.Series(follows).groupby(codes).all()
    first = by_output.first()
    # equal labels stating a step of zero are not even once there are several
    even = pd.notna(_directions(first)) | (by_output.size() == 1)
    return first.where(one_step & contiguous & even).to_numpy()


def _sample_lattices(rows: pd.DataFrame, name: str):
    """
    Each row's source sample grid: (base, stride, den, phase, width, min, max).

    Tick labels are ``base + (phase + k * stride) // den``, float ones
    ``base + k * stride``, from the source's first label ``base``. A row with
    no known origin has a zero stride. ``width`` is the step's size; min/max
    are a whole row's own labels.
    """
    low, high = rows[f"{name}_min"], rows[f"{name}_max"]
    blank = pd.Series(None, index=rows.index, dtype=object)
    whole = ~rows.get("_modified", blank).fillna(False).astype(bool)
    stated = rows.get(f"_{name}_units_source", blank)
    converted = stated.notna() & (stated != rows.get(f"_{name}_units"))
    first, known = low, whole
    # a plan member keeps its source's range, in the source's units; a
    # source stating no step (one of segments, say) is not one grid
    sources, grids = [], rows.get(f"_{name}_grid", blank)
    if (source := rows.get(f"_{name}_src_low")) is not None:
        source = source.where(rows[f"_{name}_src_step"].notna())
        sources.append((_in_row_units(source, rows, name, converted), grids))
    # a selected view keeps its envelope, in the row's units, and the grid
    # counting from it: the row's own may count from the samples it keeps
    if (envelope := rows.get(f"_{name}_source_envelope")) is not None:
        picked, held = (
            envelope.map(lambda x, y=y: x.get(y) if isinstance(x, dict) else None)
            for y in (f"{name}_min", f"_{name}_grid")
        )
        # integer labels hold a row stating no start as floats, as `_src_low` does
        lacking = low.dtype.kind in "iu" and picked.isna().any()
        picked = picked.astype(np.float64 if lacking else low.dtype)
        sources.append((picked, held.where(held.notna(), grids)))
    for source, counted in sources:
        kept = known | source.isna()
        first, grids = first.where(kept, source), grids.where(kept, counted)
        known = known | source.notna()
    steps = rows[f"{name}_step"]
    base, steps = first.to_numpy(), steps.fillna(steps.iloc[:0].sum() * 0)
    if base.dtype.kind in "Mm":  # nanosecond ticks, whatever the frame's unit
        base, steps = to_int(base), to_int(pd.to_timedelta(steps).to_numpy())
    width = np.abs(np.asarray(steps))
    stride = np.where(known, width, 0 * width)
    if base.dtype.kind in "iu":  # integer labels sit on whole ticks
        stride = np.where(stride % 1 == 0, stride, 0).astype(np.int64)
    den, phase = np.ones(len(rows), np.int64), np.zeros(len(rows), np.int64)
    codes, grids = pd.factorize(grids)
    for code, grid in enumerate(grids):
        if base.dtype.kind in "iu" and grid[1] > 1:  # an exact fractional grid
            num, step_den, offset, count = grid
            on = (codes == code) & (known & ~converted).to_numpy()
            # a descending grid's first label is its last position's
            stride[on], den[on] = abs(num), step_den
            phase[on] = (min(num, 0) * (count - 1) + offset) % step_den
    own = (x.where(whole).to_numpy() for x in (low, high))
    return base, stride, den, phase, width, *own


def _in_row_units(values: pd.Series, rows, name: str, converted) -> pd.Series:
    """Values stated in each row's source units, in the row's own units."""
    if not converted.any():
        return values
    assert values.dtype.kind == "f", "only numbers are stated per spelling"
    out = values.copy()
    pairs = rows.loc[converted, [f"_{name}_units_source", f"_{name}_units"]]
    for (unit, target), index in pairs.groupby(list(pairs)).groups.items():
        moved = values[index].to_numpy()
        out[index] = convert_units(moved, to_units=target, from_units=unit)
    return out


def _lattice_label(x, lattice, before=False):
    """The first label at or after each value (ticks), or the last one before."""
    base, stride, den, phase, *_ = lattice
    if x.dtype.kind == "f":
        return base + (np.ceil((x - base) / stride - _GRID_SNAP_RTOL) - before) * stride
    # in Python ints: a long fractional grid's terms overflow int64 products
    x, base, stride, den, phase = (
        np.asarray(v, dtype=object) for v in (x, *lattice[:4])
    )
    found = (
        base + (phase - ((phase - (x - base) * den) // stride + before) * stride) // den
    )
    return found.astype(np.int64)


def _member_samples(firsts, lasts, starts, ends, lattice):
    """
    Each member's first and last label in its window ``[start, end)``.

    Edges not on the row's own labels move onto its lattice (every tick if
    unknown); a float row without one keeps the window's edges, moved in by
    a read's pad (see `_row_bounds`). A high below its low holds nothing.
    """
    base, stride, den, phase, width, own_min, own_max = lattice
    kind, unit = firsts.dtype.kind, f"{firsts.dtype.kind}8[ns]"
    ticks = (lambda x: x.astype(unit).view(np.int64)) if kind in "Mm" else np.asarray
    if (
        kind in "iu"
    ):  # an integer label is in a window from the tick at or past its edge
        ticks = lambda x: np.ceil(x).astype(np.int64)  # noqa
    inside = np.maximum(firsts, starts)
    low, end, last = ticks(inside), ticks(ends), ticks(lasts)
    grid = (base, np.where(stride > 0, stride, 1), den, phase)
    bump = 2 * _GRID_SNAP_RTOL * width if kind == "f" else 1
    on_grid = _lattice_label(low, grid)
    at_last, at_end = (_lattice_label(x, grid, True) for x in (last + bump, end))
    top = np.minimum(at_last, at_end)
    lo = np.where(inside == own_min, low, on_grid)
    hi = np.where((at_last < at_end) & (lasts == own_max), last, top)
    # a row's own label and a lattice label naming one sample differ by rounding
    lo, hi = np.where(on_grid <= top, np.sort([lo, hi], 0), [lo, hi])
    if kind == "f":  # without a lattice, move window edges in by a read's pad
        free, pad = stride == 0, _READ_PAD * width
        inner = np.minimum(low + pad - bump, np.maximum(last, low - bump))
        short = np.nextafter(end - pad - bump, -np.inf)
        short = np.where(low < end - bump, np.maximum(short, low), short)
        lo = np.where(free, np.where(firsts < starts, inner, low), lo)
        hi = np.where(free, np.where(lasts < ends, last, short), hi)
    if kind in "Mm":
        lo, hi = (x.astype(np.int64).view(unit).astype(firsts.dtype) for x in (lo, hi))
    return lo, hi


def _labelled(lo, hi, firsts, starts, ends, labels):
    """
    Place each member whose row holds its labels by those labels.

    Such a member spans its labels from its ``first`` (past any an earlier
    row overlapped) in its window ``[start, end)``; the mask returned marks
    those holding none. Other members keep ``lo`` and ``hi``.
    """
    lo, hi, none = lo.copy(), hi.copy(), np.zeros(len(lo), dtype=bool)
    for num in np.flatnonzero([x is not None for x in labels]):
        held = labels[num][0]
        first = np.searchsorted(held, max(firsts[num], starts[num]))
        stop = np.searchsorted(held, ends[num])
        if first < stop:
            lo[num], hi[num] = held[first], held[stop - 1]
        else:
            none[num] = True
    return lo, hi, none


def _sorted_labels(values, dtype):
    """Labels ascending in ``dtype``, their order as stored, and the stored ones."""
    if not isinstance(values, np.ndarray):
        return None
    order = np.argsort(values, kind="stable")
    return values[order].astype(dtype), order, values


def _with_inferred_steps(outputs, name, ids, labels, lows, highs):
    """
    The outputs with no grid stating the step and grid their labels infer.

    ``ids`` names the output of each member, which holds ``labels`` (see
    `_sorted_labels`, None where not read) from ``lows`` to ``highs``.
    """
    held: dict = {}
    for out, label, low, high in zip(ids, labels, lows, highs, strict=True):
        if label is not None:  # its labels as stored, in the order they load
            ordered, order, stored = label
            first = np.searchsorted(ordered, low)
            stop = np.searchsorted(ordered, high, "right")
            label = stored[np.sort(order[first:stop])]
        held.setdefault(out, []).append(label)
    steps = outputs[f"{name}_step"].astype(object).to_numpy(copy=True)
    exact = list(outputs[f"_{name}_grid"])
    specs = zip(outputs["output_id"], outputs[f"_{name}_stretch"], strict=True)
    for num, (out, spec) in enumerate(specs):
        if spec == "labels" and all(x is not None for x in held[out]):
            # as the index states the step of the patch that loads
            coord: Any = get_coord(data=np.concatenate(held[out]))
            steps[num] = coord.to_summary().step
            # a rounded step alone would place the samples off their labels
            if coord.evenly_sampled and lows.dtype.kind in "mM":
                exact[num] = _grid_terms(coord.runs[0])
    steps = pd.Series(steps, index=outputs.index)
    if lows.dtype.kind in "mM":
        steps = pd.to_timedelta(steps)
    else:
        steps = steps.astype(outputs[f"{name}_step"].dtype)
    grids = pd.Series(exact, index=outputs.index, dtype=object)
    return outputs.assign(**{f"{name}_step": steps, f"_{name}_grid": grids})


def _snapped_cuts(cuts, start, step) -> list:
    """
    Return each cut moved up to the first sample at or after it.

    A cut is an arbitrary value — an epoch boundary owes the sample grid
    nothing — while the pieces are described by inclusive envelopes,
    which can only name samples. Snapping *up* keeps the split faithful
    to a half-open ``[start, end)`` interval: the sample a cut lands
    exactly on opens the piece that cut opens, and a cut falling between
    two samples leaves the earlier one behind.
    """
    out = []
    for cut in cuts:
        # Dividing the native types rounds once, where converting each to
        # float seconds first would round three times — enough to lift an
        # on-grid cut above its own index, putting the boundary sample in
        # the piece before the boundary. One rounding is still a rounding,
        # so the ratio only starts the search and comparing values on the
        # grid settles it; each loop steps at most once.
        index = math.ceil((cut - start) / step)
        while start + (index - 1) * step >= cut:
            index -= 1
        while start + index * step < cut:
            index += 1
        # Cuts sit above the row's minimum (see `build_subdivision_plan`'s
        # contract), so each one really does open a piece.
        assert index >= 1
        # Two cuts inside one sample interval name one split: the epoch
        # between them covers no sample of this row.
        if (value := start + index * step) not in out:
            out.append(value)
    # Which cuts a row has is a set, not a sequence — but the pieces are
    # read off consecutive pairs, so an unordered one would describe
    # envelopes running backwards rather than an error.
    return sorted(out)


def _dim_columns(df: pd.DataFrame, name: str) -> tuple[str, str, str]:
    """Return the envelope columns of one dimension, checked present."""
    columns = (f"{name}_min", f"{name}_max", f"{name}_step")
    assert set(columns).issubset(df.columns)
    return columns


def subdivision_pieces(df: pd.DataFrame, cuts, name: str) -> list[list[tuple]]:
    """
    Return the inclusive pieces each row's cuts divide it into.

    The pieces of a row partition its samples: none is dropped and none
    is duplicated, whatever instant a cut falls on, because each piece
    ends one step short of where the next begins.

    Parameters
    ----------
    df
        The relation being subdivided; one row per patch.
    cuts
        One sequence of cut values per row, in the row's own units, each
        above that row's minimum and no greater than its maximum — a cut
        on the maximum yields a one-sample final piece. Order does not
        matter. A cut opens a new piece at the first sample at or after
        it, so a row with `n` distinct cuts becomes at most `n + 1`
        pieces.
    name
        The dimension being subdivided.

    Notes
    -----
    Every cut row needs a usable step to find its sample grid with, so
    callers must reject a null or zero step themselves — they are the
    ones which can name the file it came from.
    """
    min_name, max_name, step_name = _dim_columns(df, name)
    assert len(cuts) == len(df)
    df = df.reset_index(drop=True)
    out = []
    for position, row_cuts in enumerate(cuts):
        start, stop = df.at[position, min_name], df.at[position, max_name]
        # Envelopes are value-ordered whatever the coordinate's
        # orientation, so the grid is walked by the step's magnitude.
        step = abs(df.at[position, step_name])
        assert not len(row_cuts) or (not pd.isnull(step) and step)
        bounds = [start, *_snapped_cuts(row_cuts, start, step)]
        out.append(
            [
                (low, bounds[index + 1] - step if index + 1 < len(bounds) else stop)
                for index, low in enumerate(bounds)
            ]
        )
    return out


def build_subdivision_plan(df: pd.DataFrame, pieces, name: str) -> ChunkPlan:
    """
    Build a plan cutting each row of a relation into its own pieces.

    Unlike a chunk plan, no row ever meets another: each output is one
    contiguous piece of exactly one source row. A row handed the whole of
    its own envelope passes through as a single unmodified output, and
    one handed no pieces at all leaves the relation — which is how a
    selection along the dimension drops a patch none of whose samples it
    keeps. This is what operations which re-describe patches rather than
    restructure them (`Spool.conform_to_inventory`, inventory-backed
    channel selection) need.

    Parameters
    ----------
    df
        The relation to subdivide; one row per patch.
    pieces
        One sequence of inclusive `(low, high)` envelopes per row, in the
        row's own units and already on its sample grid. They must be
        disjoint within a row but need not be in envelope order —
        `Spool.expand_by` emits them grouped by value. `subdivision_pieces`
        builds them from cut values, and a mask over the row's samples
        gives them directly.
    name
        The dimension being subdivided.
    """
    min_name, max_name, _ = _dim_columns(df, name)
    # One entry per row, even where it is empty: a short sequence would
    # drop the rows past its end from the plan, and so from the spool.
    assert len(pieces) == len(df)
    df = _ensure_patch_row(df).reset_index(drop=True)
    positions = [n for n, x in enumerate(pieces) for _ in x]
    lows, highs = ([x[k] for row in pieces for x in row] for k in (0, 1))
    # A piece covering its whole row *is* the row, and saying so is what
    # lets it load without a trim.
    whole = zip(df[min_name].to_numpy()[positions], df[max_name].to_numpy()[positions])
    modified = [tuple(x) != y for x, y in zip(zip(lows, highs), whole)]
    return _pieces_plan(df, positions, {name: (lows, highs)}, modified)


def grid_fits(grid, low, high, dtype=None) -> bool:
    """Whether a grid's first and last labels, floats in ``dtype``, are the bounds."""
    if isinstance(grid, Grid):
        return sorted(grid.labels([0, grid.count - 1], dtype)) == [low, high]
    whole = isinstance(low, int) or _value_family(low) not in ("number", "text")
    if not isinstance(grid, tuple) or not whole or pd.isnull(low):
        return False
    num, den, phase, count = grid
    start, end = (int(to_int(x)) for x in ((high, low) if num < 0 else (low, high)))
    return start + (phase + (count - 1) * num) // den == end


def grid_between(grid: Grid, low, high) -> Grid | None:
    """The part of a float grid from one of its labels to another, else None."""
    if grid.count < 2 or pd.isnull(low) or pd.isnull(high):
        return None
    begin, end = grid.labels([0, grid.count - 1], np.float64)
    at = (np.array([low, high]) - begin) / (end - begin) * (grid.count - 1)
    first, last = np.sort(np.rint(at)).astype(int).tolist()
    if first < 0 or last >= grid.count:
        return None
    return grid.sliced(first, 1, last - first + 1)


def _lattice_span(lattice, low, high):
    """The first and last sample k a lattice labels inside [low, high] ticks."""
    num, den, _, ideal = lattice
    top, bottom = (int(high) + 1) * den - ideal, int(low) * den - ideal
    if num > 0:
        return -(-bottom // num), -(-top // num) - 1
    return top // num + 1, bottom // num


def _warn_tolerance_joins(seams: pd.DataFrame, name: str, tolerance) -> bool:
    """
    Warn, as v0.1.24 did, where only `tolerance` joins a seam over 1.5 steps.

    Returns whether it warned.
    """
    if tolerance is None:
        return False
    joined = seams["_by_tolerance"].to_numpy(dtype=bool) & seams["_keep"].to_numpy()
    widths = seams["_seam"].to_numpy(dtype=np.float64)[joined]
    if not (widths > DEFAULT_TOLERANCE + 1e-9).any():
        return False
    shown = f"{tolerance.count:g}" if tolerance.count is not None else tolerance.excess
    msg = (
        f"There is a gap in the patch along dimension {name} but a merge "
        f"tolerance of {shown} was used to force merging the patches. As a "
        "result, some chunked patches have their labels spread evenly across "
        "the gap, lengthening their sampling step."
    )
    warnings.warn(msg, UserWarning, stacklevel=_user_stacklevel())
    return True


def _describe_pieces(outputs, members, pieces, rows, src, name, dtype):
    """
    State each output's slice of its stretch's grid, and why each piece starts.

    An output whose stretch has a grid it relabels states that grid's step
    and slice (``_{name}_stretch``, which its members carry to assembly);
    one whose stretch has none says "labels", so assembly keeps its
    labels as recorded. Each member says why it starts where it does
    (`reason`): one starting where its source's kept labels do opens a
    stretch ("stretch" or "gap") or joins the piece before it across a
    seam the seam test passes ("seam") or only `tolerance` does
    ("tolerance"); any other starts a window ("window"). Each also counts the
    positions of the output's slice it holds samples at (`_held`).
    """
    grids, relabel, out_grids, parts = pieces
    slices = [x if x is not None else (-1, 0, 0) for part in out_grids for x in part]
    step_col, grid_col = f"{name}_step", f"_{name}_grid"
    steps = outputs[step_col].to_numpy().copy()
    if steps.dtype.kind == "m":  # a frame may count steps more coarsely
        steps = steps.astype("m8[ns]")
    exact = list(outputs[grid_col]) if grid_col in outputs else [None] * len(outputs)
    specs = [None] * len(outputs)
    spelled = str(dtype)
    grid_steps = {}  # a slice keeps its grid's spacing
    for out, (part, first, size) in enumerate(slices):
        first, size = int(first), int(size)  # Python ints: grid terms are big
        if not grids or (part >= 0 and not relabel[part]):
            continue
        grid = grids[parts[out]]
        if grid is None:
            specs[out], exact[out] = "labels", None
            continue
        if parts[out] not in grid_steps:
            grid_steps[parts[out]] = grid.sliced(first, 1, size).step(dtype)
        steps[out] = grid_steps[parts[out]]
        exact[out] = None
        # only a fractional grid has slices whose terms a step cannot restate
        if grid.step_den > 1 and (piece := grid.sliced(first, 1, size)).step_den > 1:
            exact[out] = (piece.step_num, piece.step_den, piece.phase, size)
        terms = (grid.origin, grid.step_num, grid.step_den, grid.count, grid.phase)
        specs[out] = (*terms, first, size, spelled)
    stretch_col = f"_{name}_stretch"
    steps = _published(steps, np.array([x == "labels" for x in specs], dtype=bool))
    outputs = outputs.assign(**{step_col: steps, grid_col: exact, stretch_col: specs})
    ids = outputs["output_id"].to_numpy()
    by_id = dict(zip(ids, range(len(ids))))
    position = members["output_id"].map(by_id).to_numpy()
    # a descending source starts, in coordinate order, at its top
    down = rows["_forward"].to_numpy()[src] < 0
    edge = np.where(down, members[f"{name}_max"], members[f"{name}_min"])
    kept = np.where(down, rows["_hi"].to_numpy()[src], rows["_lo"].to_numpy()[src])
    reason = np.where(edge == kept, rows["_joined"].to_numpy()[src], "window")
    bounds = np.array([x[1:] for x in slices], np.int64).reshape(-1, 2)
    begin, size = bounds[position].T
    pos, count = (rows[x].to_numpy()[src] for x in ("_pos", "_count"))
    inside = np.minimum(pos + count, begin + size) - np.maximum(pos, begin)
    members = members.assign(
        **{
            stretch_col: [specs[x] for x in position],
            "reason": reason,
            "dropped": rows["_dropped"].to_numpy()[src],
            "_held": np.maximum(inside, 0),
        }
    )
    return outputs, members


def stretch_coordinate(spec, units=None):
    """
    The coordinate an output's slice of its stretch's grid labels it with.

    ``spec`` is what a plan's ``_{dim}_stretch`` column holds: the stretch
    grid's terms, then the output's first position, its count, and the
    coordinate's dtype. A float slice keeps its parent grid, so its labels
    are the stretch's bit for bit.
    """
    from dascore.core.coords import get_coord  # noqa: PLC0415

    origin, num, den, count, phase, first, length, dtype = spec
    # Python ints: a platform's numpy int times a big grid term overflows
    run = Grid(origin, num, den, count, phase=phase).sliced(int(first), 1, int(length))
    return get_coord(runs=(run,), dtype=dtype, units=units)


def _float_slices(outputs, members, sources, name) -> list:
    """
    The float grid labelling each output, None where no one grid does.

    An output is labelled by its slice of its stretch's grid, or else keeps
    the labels of its one source.
    """
    low, high, _ = _dim_columns(outputs, name)
    specs = outputs.get(f"_{name}_stretch", pd.Series(None, index=outputs.index))
    alone = members.drop_duplicates("output_id", keep=False)
    alone = alone.set_index("output_id")["_patch_row"]
    # a source of several rows (segments) has no one grid
    cells = sources.drop_duplicates("_patch_row", keep=False)
    cells = cells.set_index("_patch_row")[f"_{name}_grid"]
    cells = alone.map(cells).reindex(outputs["output_id"])
    out = []
    for spec, grid, *ends in zip(specs, cells, outputs[low], outputs[high]):
        if isinstance(spec, tuple):
            origin, num, den, count, phase, first, size, _ = spec
            grid = Grid(origin, num, den, count, phase=phase).sliced(first, 1, size)
        elif spec is None and isinstance(grid, Grid):
            grid = grid_between(grid, *ends)
        else:
            grid = None
        out.append(grid)
    return out


def _carry_grids(outputs, members, sources, name):
    """
    Give outputs on one exact grid the grid of their samples.

    A whole-tick envelope cannot restate a fractional step, so a later plan
    over the output would cut on a drifting lattice. A grid's labels are
    ``(ideal + k * num) // den`` ticks; members on one lattice share num,
    den and ideal origin modulo num. A grid counts only where the row
    states where it starts and its members hold every sample once.
    """
    col, (low, high, _) = f"_{name}_grid", _dim_columns(outputs, name)
    if sources[low].dtype.kind == "f" and col in sources:
        return outputs.assign(**{col: _float_slices(outputs, members, sources, name)})
    fitted = outputs.get(f"_{name}_stretch", pd.Series(None, index=outputs.index))
    fitted = fitted.notna().to_numpy()
    if col not in sources or fitted.all():
        return outputs
    origin = f"_{name}_source_envelope"

    def places(rows, key=low):
        """Each row's source, and what it says of its segment, if members do."""
        cells = rows[origin] if origin in members else repeat(None)
        starts = (x.get(key) if isinstance(x, dict) else None for x in cells)
        return zip(rows["_patch_row"], starts)

    lattice = {}  # place -> (num, den, ideal % |num|, ideal)
    ticks = sources[low].dtype.kind in "mM"
    starts = zip(*(x.tolist() for x in _sample_lattices(sources, name)[:4]))
    # the segment's grid, else the source's, as `_sample_lattices` takes them
    grids = (own or x for x, (_, own) in zip(sources[col], places(sources, col)))
    for pid, grid, start in zip(places(sources), grids, starts):
        base, known, _, phase = start
        if ticks and known and isinstance(grid, tuple):
            num, den, *_ = grid
            ideal = base * den + phase
            lattice[pid] = (num, den, ideal % abs(num), ideal)
    first, kinds, held = {}, {}, {}
    rows = zip(members["output_id"], places(members), members[low], members[high])
    for (out, pid, lo, hi), full in zip(rows, members[low].notna()):
        grid = lattice.get(pid) if full else None  # an emptied row has no samples
        first.setdefault(out, grid)
        kinds.setdefault(out, set()).add(grid and grid[:3])
        if grid:
            k0, k1 = _lattice_span(grid, to_int(lo), to_int(hi))
            held.setdefault(out, []).append((lo, hi, k1 - k0 + 1))
    grids = []
    for out, lo, hi in zip(outputs["output_id"], outputs[low], outputs[high]):
        if len(kinds.get(out, ())) != 1 or not first[out]:
            grids.append(None)
            continue
        num, den, _, ideal = first[out]
        k0, k1 = _lattice_span(first[out], to_int(lo), to_int(hi))
        # slicing keeps a reduced grid reduced: num and den set what divides phase
        grid = (num, den, (ideal + k0 * num) % den, k1 - k0 + 1)
        # a fill the members do not hold is padded on whole ticks, off the grid,
        # and joined patches which overlap hold some samples twice
        parts = sorted(held[out])
        whole = grid[-1] == sum(x[2] for x in parts)
        whole &= all(x[1] < y[0] for x, y in pairwise(parts))
        grids.append(grid if whole else None)
    if fitted.any():  # a stretch's grid states its own (see `_describe_pieces`)
        grids = [x if not y else z for x, y, z in zip(grids, fitted, outputs[col])]
    return outputs.assign(**{col: grids})


def _absolute_bounds(bounds, start, unit, stop):
    """Bounds in a row's units, swapped if reversed (rule 8); open: the edges."""
    out = []
    time, duration = is_datetime64(start), is_timedelta64(start)
    for bound, edge in zip(bounds, (start, stop)):
        if bound is None:
            out.append(edge)
        elif time and isinstance(bound, Quantity | np.timedelta64 | timedelta):
            msg = f"Datetime bounds must be absolute instants, got {bound}; "
            raise ParameterError(msg + "add an offset to a start time instead.")
        elif isinstance(bound, Quantity):
            target = "s" if duration else (unit or None)
            if target is None:
                msg = (
                    f"Cannot use quantity bounds on a unitless coordinate: {bounds!r}."
                )
                raise UnitError(msg)
            try:
                point = convert_units(bound.magnitude, target, bound.units)
            except UnitError as exc:
                msg = f"Explicit range {bounds!r} has bounds in incompatible units."
                raise ParameterError(msg) from exc
            out.append(to_timedelta64(point) if duration else point)
        elif not (time or duration or isinstance(bound, numbers.Real)):
            msg = f"Explicit range {bounds!r} bounds numbers; strings and datetimes"
            raise ParameterError(msg + " bound only datetime coordinates.")
        elif time or duration:
            try:
                out.append((to_datetime64 if time else to_timedelta64)(bound))
            except (TypeError, ValueError) as exc:
                msg = f"Explicit range {bounds!r} has bounds which are not datetimes."
                raise ParameterError(msg) from exc
        else:
            out.append(bound)
    return order_range_tuple(tuple(out))


_TICKS = np.array([-_MAX_NS, _MAX_NS], np.int64)
_OPEN = {  # the ends of an open window, by value family
    "number": (-np.inf, np.inf),
    "datetime": tuple(_TICKS.astype("M8[ns]")),
    "timedelta": tuple(_TICKS.astype("m8[ns]")),
}


def _window_edges(df: pd.DataFrame, dim: str, ranges: ExplicitRanges):
    """
    Rows holding `dim`, their envelopes, spanning windows, and window bounds.

    Before the bounds come which of them are whole numbers, in a row's units.
    """
    low, high = f"{dim}_min", f"{dim}_max"
    blank = pd.Series(None, index=df.index, dtype=object)
    has = df.get(low, blank).notna().to_numpy()
    families = set(df.get(low, blank)[has].map(_value_family))
    if len(families) > 1 or not families <= set(_OPEN):
        msg = f"Windows on {dim!r} need it to hold numbers, datetimes or timedeltas."
        raise ParameterError(msg)
    family = min(families, default="number")
    edge = _OPEN[family]
    mins, maxs = (
        _coerce(df.get(x, blank).where(has, edge[0]), family).to_numpy()
        for x in (low, high)
    )
    units = [stated_units(x) or "" for x in df.get(f"_{dim}_units", blank)]
    # rows lacking the dim (NaN here) are never read in any unit
    codes, names = pd.factorize(pd.Series(units, dtype=object).where(has))
    rows = [
        [_absolute_bounds(x, edge[0], u, edge[1]) for x in ranges.rows] for u in names
    ]
    ends = np.array(rows or [[edge] * len(ranges.rows)])
    ends = ends.reshape(len(rows or [0]), len(ranges.rows), 2)
    spans = np.array([x == (None, None) for x in ranges.rows], dtype=bool)
    whole = [[[isinstance(z, int | np.integer) for z in y] for y in x] for x in rows]
    whole = np.array(whole or np.zeros(ends.shape), bool).reshape(ends.shape)
    return (
        has,
        mins,
        maxs,
        spans,
        *(lambda r, i, x=x: x[codes[i], r].T for x in (whole, ends)),
    )


def _bound_slack(df, dim: str, mins, maxs) -> np.ndarray | None:
    """How far off each row's float labels `_onto_grid` takes a bound for one."""
    stored = df.get(f"_{dim}_coord_dtype", pd.Series(dtype=object)).astype(str)
    if mins.dtype.kind != "f" or not (floats := stored.str.startswith("float")).any():
        return None
    step = np.abs(pd.to_numeric(df[f"{dim}_step"]).to_numpy(np.float64, na_value=0))
    slack = 2 * _precision(False, step, _narrow(df, dim), mins, maxs)
    return np.where(floats & (2 * slack < step), slack, 0)


def _onto_labels(coord, bounds, whole, segments):
    """
    Float bounds as the labels of a coordinate's grids they round to, if any.

    As in `Patch.select`, ``whole`` numbers are left, and each of several
    ``segments`` places the bounds inside it.
    """
    if bounds.dtype.kind != "f" or whole.all():
        return bounds
    parts, out = [(coord, ~whole)], bounds
    if segments:
        lows, highs = np.array([(x.min, x.max) for x in segments]).T
        inside = (bounds >= lows[:, None]) & (bounds <= highs[:, None]) & ~whole
        found = np.flatnonzero(inside.any(axis=1))
        parts = [(coord._with_runs((coord.runs[x],)), inside[x]) for x in found]
    for part, here in parts:
        out = np.where(here, _onto_grid(part, bounds), out)
    return out


def _sample_bounds(coord, lows, highs, unit, whole, segments):
    """
    The first and last of `coord`'s labels inside each [low, high], and if any.

    The rest is as `_onto_labels` takes it, ``whole`` for lows and highs.
    """
    if not len(coord):  # a residual selection left none
        return lows, highs, np.zeros(len(lows), dtype=bool)
    native = stated_units(getattr(coord, "units", None))
    if back := unit and native and native != unit:  # bounds in the labels' units
        lows, highs = (
            np.asarray(convert_units(x, native, unit)) for x in (lows, highs)
        )
    lows, highs = (
        _onto_labels(coord, x, y, segments) for x, y in zip((lows, highs), whole)
    )
    step, runs = getattr(coord, "step", None), getattr(coord, "runs", ())
    if lows.dtype.kind == "f" and step is not None and not pd.isnull(step) and step:
        margin = abs(step) * 5e-11  # as a coordinate rounds positions
        lows, highs = lows - margin, highs + margin
    if (
        len(runs) == 1
        and isinstance(runs[0], Grid)
        and coord.sorted
        and len(coord) > 1e4
    ):
        # a long grid's samples by index arithmetic, never expanding its labels
        label = lambda x: runs[0].labels(x, coord.dtype)  # noqa
        nexts = (
            coord.get_next_index(x, allow_out_of_bounds=True) for x in (lows, highs)
        )
        first, last = (np.clip(x, 0, len(coord) - 1) for x in nexts)
        last = np.where(label(last) > highs, last - 1, last)
        held = (last >= first) & (label(first) >= lows)
        ends = [label(np.where(held, x, 0)) for x in (first, last)]
    else:
        values = np.sort(np.asarray(coord.values).ravel())
        first = np.searchsorted(values, lows, side="left")
        last = np.searchsorted(values, highs, side="right") - 1
        held = last >= first
        ends = [values[np.where(held, x, 0)] for x in (first, last)]
    if back:  # each row's labels in its own unit
        ends = [np.asarray(convert_units(x, unit, native)) for x in ends]
    if ends[0].dtype.kind in "Mm":  # the frame's unit
        ends = [x.astype(lows.dtype) for x in ends]
    return ends[0], ends[1], held


def _owned(df, same, name, req, pos, join, spans):
    """Pairs' parts no earlier row in their window holds (rule 6; ``same``: 1 unit)."""
    lo, hi = (df[f"{name}_{x}"].to_numpy()[pos] for x in ("min", "max"))
    keep, sets, unit = np.ones(len(pos), dtype=bool), {}, f"_{name}_units"
    for window, rows in pd.Series(pos).groupby(req).agg(tuple).items():
        if len(rows) > 1:  # windows reaching the same rows share their judgement
            sets.setdefault((rows, spans[window]), []).append(window)
    # rows overlap only where alike on every other dim, as in chunk's cells
    alike = [f"{x}_{y}" for x in join["others"] for y in ("min", "max")]
    group = [*_resolve_group_attrs(None, df.columns), *alike]
    for (rows, spanned), windows in sets.items():  # max_shift if bounding `name`
        shift = None if spanned else join["max_shift"]
        sub = same.iloc[list(rows)].sort_values(f"{name}_min")
        if not (sub[f"{name}_min"] <= sub[f"{name}_max"].cummax().shift()).any():
            continue  # no row overlaps another
        seams = _seams(sub, name, group, None, resolve_max_shift(shift))
        part, codes, starts, *_ = _partition_frames(seams, seams["_stretch"], name)
        _carried_columns(part, codes, starts, name, join["conflict"], starts >= 0)
        seams, at = seams.loc[list(rows)], np.isin(req, windows)
        own = df[unit].iloc[list(rows)] if unit in df else []
        for num, (a, b) in enumerate(zip(own, seams.get(unit, []))):
            if stated_units(a) != stated_units(b):  # back in the row's own unit
                for x in ("_lo", "_hi"):
                    got = convert_units(seams[x].iloc[num], a, b)
                    seams.iloc[num, seams.columns.get_loc(x)] = got
        index = pd.Index(rows).get_indexer(pos[at])
        lo[at], hi[at] = (seams[x].to_numpy()[index] for x in ("_lo", "_hi"))
        keep[at] &= seams["_keep"].to_numpy(dtype=bool)[index]
    return lo, hi, keep


def _segment_grid(row, dim: str, coord, segments) -> dict:
    """The grid cells of a row's segment, as `with_runs` states them read."""
    low, grid = f"{dim}_min", f"_{dim}_grid"
    for stretch, run in zip(segments, coord.runs):
        if stretch.min <= row[low] and row[f"{dim}_max"] <= stretch.max:
            terms = _grid_terms(run)
            return {
                grid: terms,
                f"_{dim}_source_envelope": {low: stretch.min, grid: terms},
            }
    return {}


def window_plan(df, windows: Mapping, catalog, sources=None, join=None) -> ChunkPlan:
    """
    Plan each window's piece of each row it reaches, clipped to its samples.

    ``windows`` maps dims to `ExplicitRanges` of one row count, row ``i`` of
    each making window ``i`` (``_request_row`` on the outputs, in window then
    source order); bounds are inclusive, and a window open at both ends spans
    its dim, keeping rows lacking it. The rows' coordinates in `catalog`,
    found by ``sources`` (else the rows), name the samples kept. With
    ``join`` (cut's `max_shift`, `conflict` and other dims), what a window's
    earlier rows hold is theirs (`_owned`). Windows and rows pair in array
    operations, never a window at a time; the first dim is the plan's.
    """
    df = _drop_patch_local_empty(_ensure_patch_row(df)).reset_index(drop=True)
    for x in windows:  # a dim none of the rows holds has no columns
        ends = [f"{x}_{end}" for end in ("min", "max", "step")]
        if not {*ends} & {*df}:  # an attr may be named like one
            df = df.reindex(columns=[*df, *ends])
    for x in list(windows) if len(windows) > 1 else ():  # beside another window
        if (
            df.get(f"{x}_min", pd.Series(dtype=float)).notna() & ~_structural(df, x)
        ).any():
            msg = f"{x!r} is non-dimensional on some patches; window it alone."
            raise ParameterError(msg)
    sources = df if sources is None else sources
    # a row's source, to tell which dims cutting at holes narrowed
    own = sources.drop_duplicates("_patch_row").set_index("_patch_row")
    own = own.reindex(df["_patch_row"]).reset_index(drop=True)
    edges = {dim: _window_edges(df, dim, x) for dim, x in windows.items()}
    slacks = {dim: _bound_slack(df, dim, *x[1:3]) for dim, x in edges.items()}
    name, count = next(iter(windows)), len(next(iter(windows.values())).rows)
    block = max(1, 400_000 // max(len(df), 1))  # pairs held at once
    found = [(np.empty(0, np.int64),) * 2]
    for begin in range(0, count, block):
        req = np.repeat(np.arange(begin, min(begin + block, count)), len(df))
        pos = np.tile(np.arange(len(df)), len(req) // max(len(df), 1))
        keep = np.ones(len(req), dtype=bool)
        for dim, (has, mins, maxs, spans, whole, bounds) in edges.items():
            low, high = bounds(req, pos)  # windows meet rows on every dim
            if (slack := slacks[dim]) is not None:
                near = np.where(whole(req, pos), 0, slack[pos])
                low, high = low - near[0], high + near[1]
            keep &= np.where(
                has[pos], (low <= maxs[pos]) & (high >= mins[pos]), spans[req]
            )
        found.append((req[keep], pos[keep]))
    req, pos = (np.concatenate(x) for x in zip(*found))
    keep, clipped, narrowed = np.ones(len(req), dtype=bool), {}, {name}
    if join is not None:  # a window's pieces in their sources' order, so an
        # overlap's earlier source comes first, and keeps what it holds (rule 6)
        same = _normalize_numeric_units(df, name)  # one unit per dimensionality
        ends = _order_key(pd.concat([same[f"{name}_min"], same[f"{name}_max"]]))
        down = _directions(df[f"{name}_step"]) < 0
        first = np.where(down, -ends[len(df) :], ends[: len(df)])
        order = np.lexsort((df["_patch_row"].to_numpy()[pos], first[pos], req))
        req, pos = req[order], pos[order]
        owned_lo, owned_hi, owned = _owned(
            df, same, name, req, pos, join, edges[name][3]
        )
        keep &= owned
    modified = df.get("_modified", pd.Series(False, index=df.index))
    modified = modified.fillna(False).to_numpy(dtype=bool)[pos]
    for dim, (has, mins, maxs, spans, whole, bounds) in edges.items():
        lo, hi = mins[pos], maxs[pos]
        if dim == name and join is not None:
            lo, hi = owned_lo.astype(lo.dtype), owned_hi.astype(hi.dtype)
        # a segment whose step the index rounds takes its grid from its labels
        cells = df.get(f"_{dim}_source_envelope", pd.Series(None, index=df.index))
        rounded = np.array(
            [isinstance(x, dict) and x.get(f"{dim}_min") is None for x in cells], bool
        )
        trim = np.flatnonzero(has[pos] & (~spans[req] | rounded[pos]))
        ints = whole(req[trim], pos[trim])
        low, high = bounds(req[trim], pos[trim])
        low, high = np.maximum(low, lo[trim]), np.minimum(high, hi[trim])
        held = sources["_patch_row"].isin(df["_patch_row"].iloc[np.unique(pos[trim])])
        coords = known_coordinates(catalog, sources[held], dim)
        units = df.get(f"_{dim}_units", pd.Series(None, index=df.index))
        order, segments = np.argsort(pos[trim], kind="stable"), {}
        for at in np.split(order, np.flatnonzero(np.diff(pos[trim][order])) + 1):
            if not len(at):
                continue
            row, patch = df.iloc[num := pos[trim][at[0]]], df["_patch_row"].iloc[num]
            if (coord := coords.get(patch)) is None:
                if spans[req[trim[at]]].all():
                    continue
                msg = f"No {dim!r} labels in {row.get('source_path')!r}: "
                raise MissingPatchError(msg + "coordinate metadata is unavailable.")
            if patch not in segments:
                several = len(getattr(coord, "runs", ())) > 1 or rounded[num]
                segments[patch] = coord._run_records() if several else ()
            if rounded[num]:
                for col, cell in _segment_grid(
                    row, dim, coord, segments[patch]
                ).items():
                    df[col] = df[col].astype(object)
                    df.at[num, col] = cell
            unit = stated_units(units.iloc[num])
            args = (low[at], high[at], unit, ints[:, at], segments[patch])
            lo[trim[at]], hi[trim[at]], held = _sample_bounds(coord, *args)
            keep[trim[at]] &= held
        changed = (lo != mins[pos]) | (hi != maxs[pos])
        modified |= changed
        ends = [f"{dim}_min", f"{dim}_max"]  # the first piece differs in its last
        holes = (own.get(ends, df[ends]) != df[ends]).any(axis=1)
        if ((changed | holes.to_numpy()[pos]) & keep & has[pos]).any():
            narrowed.add(dim)  # a trim; a dim left whole keeps its identity
        clipped[dim] = tuple(pd.Series(x).where(has[pos]).to_numpy() for x in (lo, hi))
    picked = {x: (y[keep], z[keep]) for x, (y, z) in clipped.items() if x in narrowed}
    plan = _pieces_plan(df, pos[keep], picked, modified[keep])
    # a piece states its own slice of an exact grid, found over the range of
    # the source a trimmed row was cut from
    spans = {f"{name}_min": f"_{name}_src_low", f"{name}_max": f"_{name}_src_high"}
    whole = df.assign(**{x: df[y].fillna(df[x]) for x, y in spans.items() if y in df})
    outputs = _carry_grids(plan.outputs, plan.members, whole, name)
    return replace(plan, outputs=outputs.assign(_request_row=req[keep]))


def _pieces_plan(df, positions, bounds: Mapping, modified) -> ChunkPlan:
    """
    Plan one output per piece of a row at ``positions`` of `df`; ``bounds``
    maps each dim (the plan's first, then trims) to the pieces' (lows, highs).
    """
    name, *trims = bounds
    ids = np.arange(len(positions), dtype=np.int64)
    # Outputs are not file rows: source bookkeeping stays on the members,
    # and the dimension's structural identity described the whole row.
    outputs = df.iloc[positions].drop(
        columns=["_patch_row", f"_{name}_def_key", "_data_size", *_SOURCE_COLUMNS],
        errors="ignore",
    )
    # a slice of an earlier plan's grid describes that plan's output
    outputs = outputs.drop(columns=[f"_{name}_stretch"], errors="ignore")
    ends = {
        f"{x}_{end}": y
        for x, pair in bounds.items()
        for end, y in zip(*[("min", "max"), pair])
    }
    outputs = outputs.assign(**ends, output_id=ids).reset_index(drop=True)
    members = pd.DataFrame(
        {
            "output_id": ids,
            "_patch_row": df["_patch_row"].to_numpy()[positions],
            **ends,
            f"{name}_step": df[f"{name}_step"].to_numpy()[positions],
            "_modified": np.asarray(modified, dtype=bool),
        }
    )
    # the unit trims are in, and where samples count from, as in chunk's
    for col in (f"_{name}_units", f"_{name}_source_envelope"):
        if col in df:
            members[col] = df[col].to_numpy()[positions]
    return ChunkPlan(outputs, members, name, None, {}, tuple(trims))

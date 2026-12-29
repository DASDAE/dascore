"""
Query model and SQL generation for the spool index.

Implements the selector semantics spec (see
`.scratch/selector_semantics_spec.md`): the index only produces
candidates — predicates the summary cannot evaluate exactly are the
caller's responsibility at patch-load time. Predicates SQLite cannot evaluate
exactly are applied as pandas residual filters.
"""

from __future__ import annotations

import json
import operator
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from datetime import timedelta
from enum import Enum, auto
from typing import NamedTuple

import numpy as np
import pandas as pd

from dascore.constants import SOURCE_ATTRS
from dascore.exceptions import (
    InvalidSpoolQueryError,
    ParameterError,
    TimeOverflowError,
    UnitError,
)
from dascore.io._index.ingest import TypedValue, typed_value
from dascore.io._index.schema import PatchRow, glob_expr, quote
from dascore.units import convert_units, get_quantity
from dascore.utils._text_labels import as_labels, label_query
from dascore.utils.misc import (
    _canonical_range,
    glob_to_regex,
    is_range,
    sqlite_glob,
)
from dascore.utils.misc import stated_units as _normalize_unit
from dascore.utils.pd import resolve_selector_namespaces
from dascore.utils.time import to_timedelta64

_GLOB_CHARS = frozenset("*?[")
_INT64 = np.iinfo(np.int64)


class _Unset(Enum):
    """Sentinel for "no target units given", which None cannot express.

    None means "this coordinate is unitless", which _to_target_unit
    rejects for a query carrying units, so the two must stay distinct. An
    enum member rather than object() so that testing against it narrows
    the parameter to the str | None it otherwise holds.
    """

    UNSET = auto()


_UNSET = _Unset.UNSET


@dataclass(frozen=True)
class CoordExists:
    """
    Candidacy predicate for a patch-local coordinate selection.

    The bounds are resolved per patch at load, so the index can only ask
    that the coordinate exist. ``units_from`` carries the original range
    when one of its bounds is a quantity: a metre window still has to
    exclude a seconds coordinate, or metadata would claim a row that
    raises `UnitError` on load.
    """

    units_from: tuple | None = None


COORD_EXISTS = CoordExists()
_DURATIONS = np.timedelta64 | timedelta


@dataclass(frozen=True)
class Query:
    """
    A resolved spool query.

    Name resolution (bare kwargs -> attrs first, then coords) happens
    above this layer; a Query already knows which namespace each
    predicate belongs to.
    """

    attrs: dict = field(default_factory=dict)
    coords: dict = field(default_factory=dict)


def _is_collection(value) -> bool:
    """True for non-string collections (membership predicates)."""
    if isinstance(value, str | bytes):
        return False
    if isinstance(value, np.ndarray):
        return True
    return isinstance(value, list | tuple | set | frozenset)


# The flat relation's fixed columns the patch rows do not hold. The query
# states them NULL, in their place, so every row has them; `_pivot_coords`
# fills them from the coordinate rows.
_COORD_STATED = "".join(
    f", NULL AS {quote(x)}"
    for x in ("time_step", "distance_min", "distance_max", "distance_step")
)
_PATCH_COLUMNS = ", ".join(
    f"p.{quote(x)}{_COORD_STATED if x == 'time_max' else ''}" for x in PatchRow._fields
)

# Shared join skeleton for the patch relation. The attrs join is 1:1 (one
# attrs row per patch), so it is safe for both the projection and the count.
_FROM = (
    "FROM patches p "
    "JOIN sources s ON s.source_row = p.source_row "
    "LEFT JOIN attrs a ON a.patch_row = p.patch_row "
)


def _attr_expr(name: str, column: str) -> str:
    """
    The SQL of one attr's typed column, as the loaded patch states it.

    The attrs table holds a `data_id` as its file states it. Folders which
    state attrs give the patch another, which `hive_data_id` (registered on
    the connection) derives, so rows show and answer to the loaded one.
    """
    stored = f"a.{quote(column)}"
    if name != "data_id":
        return stored
    hive = f"hive_data_id({stored}, s.path_attrs)"
    return f"(CASE WHEN s.path_attrs IS NULL THEN {stored} ELSE {hive} END)"


def _as_query_list(query: Query | Sequence[Query]) -> list[Query]:
    """Normalize a single Query or a sequence of them to a list."""
    return [query] if isinstance(query, Query) else list(query)


def _coerce_scalar(value, target_kinds: set[str]):
    """
    Coerce a query scalar to (kind, storable value).

    Follows the coercion table in the selector spec; datetime-like
    strings become time queries only when the target has a time kind.
    """
    if isinstance(value, str) and value == "" and "str" in target_kinds:
        return TypedValue("str", value)
    typed = typed_value(value)
    if typed is None:
        msg = f"Cannot use {value!r} as a spool query value."
        raise InvalidSpoolQueryError(msg)
    if typed.kind == "str" and "time" in target_kinds:
        try:
            retyped = typed_value(pd.Timestamp(value).to_datetime64())
            return retyped
        except TimeOverflowError:
            raise
        except (ValueError, TypeError):
            pass
    return typed


def _to_target_unit(typed, target_units: str | None, name: str):
    """Validate/convert a numeric query value for one stored unit."""
    if typed.kind != "num" or typed.units is None:
        return typed.value
    if target_units is None:
        msg = f"Cannot query unitless {name!r} with units {typed.units!r}."
        raise UnitError(msg)
    return convert_units(typed.value, to_units=target_units, from_units=typed.units)


def _range_bounds(
    value,
    target_kinds: set[str],
    target_units: str | _Unset | None = _UNSET,
    name: str = "value",
):
    """
    Return (kind, lo, hi, typed_values) from a range tuple.

    Open bounds (None/Ellipsis) are skipped; typed_values carries the
    coerced usable bounds so callers don't coerce twice.
    """
    lo_raw, hi_raw = value
    kind = None
    typed_values = []
    typed_bounds = []
    for raw, side in ((lo_raw, "lo"), (hi_raw, "hi")):
        if raw is None or raw is Ellipsis:
            continue
        typed = _coerce_scalar(raw, target_kinds)
        typed_values.append(typed)
        knd = typed.kind
        if kind is not None and knd != kind:
            msg = f"Range bounds {value!r} have mixed kinds ({kind}, {knd})."
            raise InvalidSpoolQueryError(msg)
        kind = knd
        typed_bounds.append((side, typed))
    if kind is None:
        msg = f"Range {value!r} has no usable bounds."
        raise InvalidSpoolQueryError(msg)

    # Validate all bound kinds before attempting unit conversion. An
    # unsupported but internally consistent kind is a valid no-match query;
    # mixed kinds remain an invalid range.
    lo = hi = None
    for side, typed in typed_bounds:
        val = (
            typed.value
            if target_units is _UNSET or kind not in target_kinds
            else _to_target_unit(typed, target_units, name)
        )
        if side == "lo":
            lo = val
        else:
            hi = val
    # A coordinate range mixing a bare bound with a unit-bearing one holds
    # magnitudes in two frames of reference — the bare bound means the
    # stored coordinate's units, the other its own base unit — so the two
    # are not comparable until each is expressed in the unit of the
    # definition being tested, which happens per stored unit in
    # build_coord_clause. Attr ranges convert both bounds to the column's
    # one canonical unit above, so they stay comparable here.
    comparable = (
        target_units is not _UNSET or len({x.units is None for x in typed_values}) < 2
    )
    if (
        kind in target_kinds
        and comparable
        and lo is not None
        and hi is not None
        and lo > hi
    ):
        msg = f"Range {value!r} has lo > hi after coercion."
        raise InvalidSpoolQueryError(msg)
    return kind, lo, hi, typed_values


def _compatible_coord_units(
    rows: _Rows, typed_values: list, name: str
) -> set[str] | None:
    """
    Return stored units compatible with quantity-valued coord selectors.

    None means the query carries no units (no unit constraint at all); a
    set constrains matching to those units plus NULL-unit definitions
    (which can never be proven incompatible, so they stay candidates).
    Raises UnitError only when every stored definition has units and none
    are compatible.
    """
    query_units = {
        x.units for x in typed_values if x is not None and x.units is not None
    }
    if not query_units:
        return None
    first = next(iter(query_units))
    for other in query_units - {first}:
        convert_units(1.0, to_units=first, from_units=other)
    stored = {_normalize_unit(x) for x in rows.get("units", ())}
    compatible: set[str] = set()
    for unit in stored:
        # Skipped rather than differenced out so the unitless rows, which
        # are handled by the check below, stay out of the result set.
        if unit is None:
            continue
        try:
            convert_units(1.0, to_units=unit, from_units=first)
        except UnitError:
            continue
        compatible.add(unit)
    if not compatible and None not in stored:
        raise UnitError(f"Coordinate {name!r} has no units compatible with {first!r}.")
    return compatible


@dataclass
class _Where:
    """Accumulates WHERE clauses and parameters."""

    clauses: list[str] = field(default_factory=list)
    params: list = field(default_factory=list)

    def add(self, clause: str, *params):
        self.clauses.append(clause)
        self.params.extend(params)

    @property
    def sql(self) -> str:
        return " AND ".join(self.clauses) if self.clauses else "TRUE"


class _Rows:
    """One name's metadata rows, column by column, as the builders read them."""

    __slots__ = ("columns",)

    def __init__(self, columns: dict[str, list]):
        self.columns = columns

    def __getitem__(self, column: str) -> list:
        return self.columns[column]

    def get(self, column: str, default=()):
        return self.columns.get(column, default)

    def __len__(self) -> int:
        return len(next(iter(self.columns.values()), ()))

    @property
    def empty(self) -> bool:
        return not len(self)


class MetaRows:
    """
    A metadata frame (attr_meta, coord_meta) as plain rows grouped by name.

    The clause builders look rows up by name many times per query, and the
    frames hold a handful of rows: a pandas selection costs far more than
    the rows do. ``frame`` is the frame they came from.
    """

    def __init__(self, frame: pd.DataFrame, key: str):
        self.frame = frame
        self.all = {str(c): frame[c].tolist() for c in frame.columns}
        self._names = list(self.all)
        groups: dict = {}
        for i, name in enumerate(self.all.get(key, ())):
            groups.setdefault(name, []).append(i)
        self._groups = {
            name: _Rows({c: [self.all[c][i] for i in rows] for c in self._names})
            for name, rows in groups.items()
        }

    def items(self):
        """Each name with its rows, in the order the names first appear."""
        return self._groups.items()

    def named(self, name) -> _Rows:
        """The rows whose key column is ``name`` (none: empty columns)."""
        if (rows := self._groups.get(name)) is not None:
            return rows
        return _Rows({c: [] for c in self._names})


def build_attr_clause(
    where: _Where,
    attr_meta: MetaRows,
    name: str,
    value,
) -> re.Pattern | None:
    """
    Add SQL for one attr predicate; return a residual pattern if the
    predicate must be re-applied in pandas (regex).
    """
    rows = attr_meta.named(name)
    kinds, columns, units = {"str"}, {"str": "s.source_path"}, {}
    if name not in SOURCE_ATTRS:
        if rows.empty:
            msg = f"{name!r} is not an attribute of any patch in this spool."
            raise InvalidSpoolQueryError(msg)
        kinds = set(rows["value_kind"])
        columns = {
            k: _attr_expr(name, c)
            for k, c in zip(rows["value_kind"], rows["column_name"])
        }
        units = {
            kind: _normalize_unit(unit)
            for kind, unit in zip(rows["value_kind"], rows["units"], strict=True)
        }

    def col(kind):
        return columns[kind]

    if isinstance(value, re.Pattern):
        # Regex is a residual filter; SQL only requires the attr be
        # present (str kind) so candidates are a superset.
        if "str" not in kinds:
            where.add("FALSE")
            return None
        where.add(f"{col('str')} IS NOT NULL")
        return value
    if is_range(value):
        # Attr metadata has one canonical unit per typed column.
        probe = next(
            (
                _coerce_scalar(x, kinds)
                for x in value
                if x is not None and x is not Ellipsis
            ),
            None,
        )
        target_units = units.get(probe.kind) if probe is not None else None
        kind, lo, hi, _ = _range_bounds(value, kinds, target_units, name)
        if kind not in kinds:
            where.add("FALSE")
            return None
        for bound, op in ((lo, ">="), (hi, "<=")):
            if bound is not None:
                where.add(f"{col(kind)} {op} ?", bound)
        return None
    if _is_collection(value):
        coerced = [_coerce_scalar(v, kinds) for v in value]
        by_kind: dict[str, list] = {}
        for typed in coerced:
            if typed.kind not in kinds:
                continue
            val = _to_target_unit(typed, units.get(typed.kind), name)
            by_kind.setdefault(typed.kind, []).append(val)
        subclauses = []
        params = []
        for kind, vals in by_kind.items():
            marks = ", ".join("?" for _ in vals)
            subclauses.append(f"{col(kind)} IN ({marks})")
            params.extend(vals)
            globs = [x for x in vals if kind == "str" and _GLOB_CHARS & set(x)]
            if globs:  # one clause, since SQLite bounds how deep an OR may go
                each = "SELECT 1 FROM json_each(?) g"
                subclauses.append(f"EXISTS ({each} WHERE {col(kind)} GLOB g.value)")
                params.append(json.dumps([sqlite_glob(x) for x in globs]))
        if not subclauses:
            where.add("FALSE")
        else:
            where.add("(" + " OR ".join(subclauses) + ")", *params)
        return None
    if isinstance(value, str) and _GLOB_CHARS & set(value):
        if "str" not in kinds:
            where.add("FALSE")
            return None
        where.add(glob_expr(col("str")), sqlite_glob(value))
        return None
    typed = _coerce_scalar(value, kinds)
    kind = typed.kind
    if kind not in kinds:
        where.add("FALSE")
        return None
    val = _to_target_unit(typed, units.get(kind), name)
    where.add(f"{col(kind)} = ?", val)
    return None


def evaluate_attr_predicate(values, name: str, value, units=None) -> np.ndarray:
    """
    Evaluate one attr selector against values held in memory.

    The in-memory twin of `build_attr_clause`, for values which never
    reach the index — those an inventory states rather than a file. It
    takes the same selector shapes and means the same thing by each, so a
    selector cannot mean one thing for a patch which states the attr and
    another for a patch the inventory answers for.

    Parameters
    ----------
    values
        The value each row holds; every one of them states something.
    name
        The attr the selector names, for error messages.
    value
        The selector, in any shape `build_attr_clause` accepts.
    units
        The canonical units the index stores each kind of this attr in,
        for converting a unit-bearing selector exactly as the index side
        would. A kind the index knows nothing about is unitless, and a
        selector carrying units against one is the error it is there.

    Returns
    -------
    A boolean array of the same length as ``values``.
    """
    # Typed the way the index types a stored value, so a predicate
    # compares within one kind here too: SQL reaches for the typed column
    # a selector names and matches nothing when the values are of another
    # kind, and `1` must not match a stored `True` on either side.
    typed = [typed_value(x) for x in values]
    kinds = {x.kind for x in typed if x is not None}
    units = units or {}

    def selector(item):
        """
        Type one selector value the way the index would, in its units.

        The converted value is what the comparison needs, not just the
        check that it converts: a stored coordinate in degrees against a
        selector pint bases in radians would otherwise match nothing,
        where the range form — which keeps its converted bounds — does.
        """
        out = _coerce_scalar(item, kinds)
        if out.kind not in kinds:  # matches nothing, as in the index
            return out
        value = _to_target_unit(out, units.get(out.kind), name)
        return replace(out, value=value)

    def each(func) -> np.ndarray:
        return np.array([x is not None and bool(func(x)) for x in typed], dtype=bool)

    def compare(item, op):
        """Match rows of the selector's own kind under one operator."""
        wanted = selector(item)
        return each(lambda x, w=wanted, o=op: x.kind == w.kind and o(x.value, w.value))

    if isinstance(value, re.Pattern):
        # `search`, which is what the index's regex residual applies.
        return each(lambda x: x.kind == "str" and value.search(x.value))
    if is_range(value):
        # The same reading of a range the index performs, so a range with
        # no usable bounds, mixed-kind bounds, or lo above hi is the error
        # it is there rather than a selector which quietly keeps every row.
        probe = next(
            (
                _coerce_scalar(x, kinds)
                for x in value
                if x is not None and x is not Ellipsis
            ),
            None,
        )
        target = units.get(probe.kind) if probe is not None else None
        kind, low, high, _ = _range_bounds(value, kinds, target, name)
        out = each(lambda x, k=kind: x.kind == k)
        for bound, op in ((low, operator.ge), (high, operator.le)):
            if bound is not None:
                out &= each(
                    lambda x, o=op, b=bound, k=kind: x.kind == k and o(x.value, b)
                )
        return out
    if _is_collection(value):
        out = np.zeros(len(values), dtype=bool)
        for item in value:
            out |= compare(item, operator.eq)
            if isinstance(item, str) and _GLOB_CHARS & set(item):
                pattern = glob_to_regex(item)
                out |= each(lambda x, p=pattern: x.kind == "str" and p.match(x.value))
        return out
    if isinstance(value, str) and _GLOB_CHARS & set(value):
        pattern = glob_to_regex(value)
        return each(lambda x: x.kind == "str" and pattern.match(x.value))
    return compare(value, operator.eq)


class _UnitBound(NamedTuple):
    """The only thing unit compatibility needs from a bound."""

    units: str


def _dimensional_bounds(value) -> list[_UnitBound]:
    """
    Return the bounds of a range which constrain the coordinate's units.

    Relative bounds are never validated against each other here (a
    reversed pair is legal per patch), so this reads their units directly
    rather than coercing the range. Percentages are dimensionless: they
    describe a fraction of whatever the patch spans, so they constrain
    nothing.
    """
    out: list[_UnitBound] = []
    for raw in value or ():
        units = getattr(raw, "units", None)
        quantity = None if units is None else get_quantity(units)
        if quantity is None or quantity.dimensionless:
            continue
        out.append(_UnitBound(str(units)))
    return out


def _add_exists_clause(
    where: _Where, rows: _Rows, name: str, value: CoordExists
) -> None:
    """Add an existence clause, narrowed to dimensionally usable units."""
    conditions = ["pc.coord_name = ?"]
    params: list = [name]
    if "str" in set(rows["value_kind"]):
        # String coordinates have no offset arithmetic (`Patch.select`
        # refuses them), so they are never relative candidates. A
        # population with no other kind is rejected eagerly, in select.
        conditions.append("cd.value_kind != 'str'")
    ends = [x for x in value.units_from or () if isinstance(x, _DURATIONS)]
    if not all(pd.isnull(x) for x in ends):
        # nor is a duration an offset along numbers
        conditions.append("cd.value_kind != 'num'")
        kept = [i for i, x in enumerate(rows["value_kind"]) if x != "num"]
        rows = _Rows({k: [v[i] for i in kept] for k, v in rows.columns.items()})
    compatible = None
    bounds = _dimensional_bounds(value.units_from)
    if bounds and len(rows):
        compatible = _compatible_coord_units(rows, bounds, name)
    if compatible is not None:
        # NULL-unit definitions can never be proven incompatible, so they
        # stay candidates, exactly as the bounded clause treats them.
        if not compatible:
            conditions.append("cd.units IS NULL")
        else:
            marks = ", ".join("?" * len(compatible))
            conditions.append(f"(cd.units IS NULL OR cd.units IN ({marks}))")
            params.extend(sorted(compatible))
    where.add(
        "p.patch_row IN (SELECT pc.patch_row FROM patch_coords pc "
        "JOIN coord_defs cd ON cd.coord_row = pc.coord_row "
        "WHERE " + " AND ".join(conditions) + ")",
        *params,
    )


def _end_clause(column: str, op: str, bound) -> tuple[str, list]:
    """
    The SQL of a number against one end of an envelope, as `Patch.select` has it.

    A float grid takes a bound within rounding of a label for that label. Only
    a bound within half a step of the end can be, which SQL tells by itself.
    """
    near = f"abs(cd.{column} - ?) < abs(cd.step_float) / 2"
    terms = "cd.min_float, cd.max_float, cd.step_float, pc.dtype"
    reaches = f"reaches_end(cd.{column}, ?, {terms})"
    # whole numbers stay so, as they round less; SQLite takes them to int64
    if not isinstance(bound, int | np.integer) or abs(int(bound)) > _INT64.max:
        bound = float(bound)
    return f"(cd.{column} {op} ? OR ({near} AND {reaches}))", [bound] * 3


def _numbers_on_times(conditions: list, params: list, lo, hi) -> tuple[list, list]:
    """
    Widen a bare number range's conditions to definitions held as times.

    `Patch.select` reads a number on a datetime as seconds since 1970 and on
    a duration as seconds, the same count of nanoseconds, which the index
    holds both kinds as. A bound past what nanoseconds hold, or an infinite
    one, opens its side, or leaves no time inside the range, as its sign says.
    """
    branch: list = ["cd.value_kind = ?"]
    args: list = ["time"]
    for bound, column, op, side in (
        (lo, "max_int", ">=", -1),
        (hi, "min_int", "<=", 1),
    ):
        if bound is None:
            continue
        try:
            typed = typed_value(to_timedelta64(bound))
            past = np.isinf(bound)
        except OverflowError:  # TimeOverflowError, or a float overflowing first
            past = True
        if past:
            if np.sign(bound) == side:
                continue
            return conditions, params
        if typed is not None:  # NaN is NaT, an open side
            branch.append(f"cd.{column} {op} ?")
            args.append(typed.value)
    numbers, times = (" AND ".join(x) for x in (conditions[1:], branch))
    return [conditions[0], f"(({numbers}) OR ({times}))"], [*params, *args]


def build_coord_clause(
    where: _Where,
    coord_meta: MetaRows,
    name: str,
    value,
    time_span: int | None = None,
) -> None:
    """
    Add a patch_coords/coord_defs semi-join clause for one coord
    predicate.

    Candidacy only: envelope overlap, never false negatives. Exact
    membership/boolean masks are applied at patch load, above this layer.
    ``time_span`` is the index's `max_time_span`, which bounds where an
    absolute-time overlap can start.
    """
    if (labels := as_labels(value)) is not None:
        where.add(
            "p.patch_row IN (SELECT patch_row FROM patch_coords WHERE coord_name = ? "
            "AND coord_row IN (SELECT coord_row FROM coord_defs WHERE "
            "value_kind = 'str' AND may_hold_label(?, min_str, max_str)))",
            *(name, label_query(labels)),
        )
        return
    rows = coord_meta.named(name)
    if isinstance(value, CoordExists):
        _add_exists_clause(where, rows, name, value)
        return
    if isinstance(value, tuple) and len(value) != 2:
        msg = f"Coordinate range for {name!r} must be a length 2 sequence."
        raise ParameterError(msg)
    kinds = set(rows["value_kind"]) or {"time", "num", "str"}
    typed_values = []
    if is_range(value):
        # times take numbers too (see `_numbers_on_times`), reversed or not
        takes = kinds | {"num"} if "time" in kinds else kinds
        kind, lo, hi, typed_values = _range_bounds(value, takes)
    else:
        # Numbers, their membership, and boolean masks have no exact
        # patch-level meaning spool-wide; resolve_query rejects them
        # before SQL composition, so only a hand-built Query can reach
        # this.
        msg = f"Coordinate {name!r} accepts range selectors; got {value!r}."
        raise InvalidSpoolQueryError(msg)

    compatible_units = _compatible_coord_units(rows, typed_values, name)
    if name == "time" and kind == "time" and compatible_units is None:
        # These columns copy the absolute coordinate's exact ns envelope.
        # Relative, numeric, and absent time coords leave them NULL.
        for bound, column, op in ((lo, "time_max", ">="), (hi, "time_min", "<=")):
            if bound is not None:
                where.add(f"p.{column} {op} ?", bound)
        # A patch ending at or after lo starts no earlier than lo - time_span,
        # so saying so changes no result but lets SQLite seek
        # idx_patches_time. INT64_MAX states no bound, as does a start
        # before what int64 holds.
        if lo is not None and time_span is not None and time_span < _INT64.max:
            if (start := lo - time_span) > _INT64.min:
                where.add("p.time_min >= ?", start)
        return

    min_col, max_col = {
        "time": ("min_int", "max_int"),
        "dur": ("min_int", "max_int"),
        "num": ("min_float", "max_float"),
        "str": ("min_str", "max_str"),
    }[kind]
    conditions = ["pc.coord_name = ?"]
    params: list = [name]
    if kind in ("time", "dur"):
        # absolute queries match absolute coords, durations relative.
        conditions.append("cd.is_relative = ?")
        params.append(kind == "dur")
        kind_match = "time"
        if kind == "dur" and lo is not None and hi is not None:
            lo, hi = sorted((lo, hi))  # as loading orders them
    else:
        kind_match = kind
    conditions.append("cd.value_kind = ?")
    params.append(kind_match)
    # lo bounds the coord max (overlap), hi bounds the coord min.
    sides = [
        (bound, bound_col, op)
        for bound, bound_col, op in ((lo, max_col, ">="), (hi, min_col, "<="))
        if bound is not None
    ]
    if compatible_units is None:
        # A bare range means each definition's native units: one plain
        # predicate against the envelopes, which are stored in the
        # coordinate's original units.
        given = [x for x in value if x is not None and x is not Ellipsis]
        for (bound, bound_col, op), raw in zip(sides, given, strict=True):
            clause, args = f"cd.{bound_col} {op} ?", [bound]
            if kind == "num":
                clause, args = _end_clause(bound_col, op, raw)
            conditions.append(clause)
            params.extend(args)
        if kind == "num" and "time" in kinds:
            conditions, params = _numbers_on_times(conditions, params, lo, hi)
    else:
        # A unit-bearing range converts itself once per distinct
        # compatible stored unit into an OR branch; a bare bound in a
        # mixed range stays native per branch, exactly how the
        # residual's per-bound _CanonicalRange reads it at load. It reads
        # each bound's bare SI magnitude on a unitless coordinate, which
        # can't be proven dimensionally incompatible, and orders the two.
        branches = []
        canonical = _canonical_range(value)
        assert canonical is not None  # as a bound carries units
        for unit in (None, *sorted(compatible_units)):
            vals = canonical.magnitudes
            if unit is not None:
                vals = canonical.magnitudes_in(unit)
            vals = [x for x in vals if x is not None]
            sub_clauses = ["cd.units IS ?"]
            sub_params: list = [unit]
            for val, (_, bound_col, op) in zip(sorted(vals), sides, strict=True):
                clause, args = _end_clause(bound_col, op, val)
                sub_clauses.append(clause)
                sub_params.extend(args)
            branches.append("(" + " AND ".join(sub_clauses) + ")")
            params.extend(sub_params)
        conditions.append("(" + " OR ".join(branches) + ")")
    # A semi-join the engine can evaluate once beats a
    # correlated EXISTS probed per patch row (~2.5x on a 200k-source index).
    where.add(
        "p.patch_row IN (SELECT pc.patch_row FROM patch_coords pc "
        "JOIN coord_defs cd ON cd.coord_row = pc.coord_row "
        "WHERE " + " AND ".join(conditions) + ")",
        *params,
    )


def _build_where(
    queries: list[Query],
    attr_meta: MetaRows,
    coord_meta: MetaRows,
    time_span: int | None = None,
) -> tuple[_Where, list[tuple[str, re.Pattern]]]:
    """Compose the shared WHERE clause and any regex residuals."""
    where = _Where()
    residuals: list[tuple[str, re.Pattern]] = []
    for one in queries:
        for name, value in one.attrs.items():
            residual = build_attr_clause(where, attr_meta, name, value)
            if residual is not None:
                residuals.append((name, residual))
        for name, value in one.coords.items():
            build_coord_clause(where, coord_meta, name, value, time_span)
    return where, residuals


# typed coord_defs envelope-minimum column per value kind
_COORD_MIN_COLUMNS = {"num": "min_float", "time": "min_int", "str": "min_str"}


def _order_clause(
    order_by, attr_meta: MetaRows, coord_meta: MetaRows
) -> tuple[str, list]:
    """
    Resolve an order spec into an ORDER BY clause and its parameters.

    ``order_by`` is ``(kind, name, ascending)`` where kind is "attr"
    (an attrs-table column ordered by its typed column) or "coord"
    (ordered by the coordinate's envelope minimum — the patch rows' time
    column for absolute times, otherwise the linked coord_defs typed minimum).
    The ordinal contract supplies the deterministic tiebreak.
    """
    kind, name, ascending = order_by
    direction = "ASC" if ascending else "DESC"
    params: list = []
    missing_time = ""
    # (expression, parameters) of each sort key
    if kind == "coord" and name == "time":
        column = "p.time_min"
        rows = coord_meta.named(name)
        if any(x != "time" for x in rows["value_kind"]) or any(rows["is_relative"]):
            # Only absolute times populate the patch rows' column. Other time
            # coordinate kinds sort by their own minimum after absolute times.
            column = (
                f"COALESCE({column}, (SELECT "
                "COALESCE(cd.min_int, cd.min_float, cd.min_str) "
                "FROM patch_coords pc JOIN coord_defs cd "
                "ON cd.coord_row = pc.coord_row "
                "WHERE pc.patch_row = p.patch_row AND pc.coord_name = ?))"
            )
            params.append(name)
            missing_time = "p.time_min IS NULL, "
        keys = [(column, params)]
    elif kind == "coord":
        rows = coord_meta.named(name)
        # one key per kind the coord is stated under, so each kind's values
        # sort among themselves in any view, kinds in coord_meta's order
        keys = [
            (
                f"(SELECT cd.{_COORD_MIN_COLUMNS[value_kind]} FROM patch_coords pc "
                "JOIN coord_defs cd ON cd.coord_row = pc.coord_row "
                "WHERE pc.patch_row = p.patch_row AND pc.coord_name = ?)",
                [name],
            )
            for value_kind in dict.fromkeys(rows["value_kind"])
        ]
    else:
        rows = attr_meta.named(name)
        # an attr observed under several kinds orders by its first column
        keys = [(_attr_expr(name, rows["column_name"][0]), params)]
    # rows without a value sort last regardless of direction (matching
    # the ordinal renumberer's missing-time-last rule); NULLS LAST rather
    # than an IS NULL key, so time order can read idx_patches_time
    # a coordinate no patch states any more leaves no key, only the tiebreak
    sql = "".join(f"{column} {direction} NULLS LAST, " for column, _ in keys)
    params = [x for _, key_params in keys for x in key_params]
    return f"ORDER BY {missing_time}{sql}s.ordinal, p.patch_row", params


def build_sql(
    query: Query | Sequence[Query],
    attr_meta: MetaRows,
    coord_meta: MetaRows,
    count: bool = False,
    order_by=None,
    patch_rows=None,
    ids_only: bool = False,
    time_span: int | None = None,
) -> tuple[str, list, list[tuple[str, re.Pattern]]]:
    """
    Build SQL for one or more AND-composed queries.

    By default this projects the flat relation; with count=True the same
    WHERE is reused for a COUNT with no projection, coordinate pivot, or
    ordering; with ids_only=True only ordered patch ids are projected
    (the cheap realization slices/windows use). coord_meta must cover
    every coordinate the queries reference (it may be empty for
    attr-only queries). ``order_by`` overrides the default ordinal
    ordering (see `_order_clause`); ``patch_rows`` restricts rows to an
    id membership (one JSON parameter, so the SQLite bound-variable cap
    does not limit membership size); ``time_span`` is the index's
    `max_time_span` (see `build_coord_clause`).

    Returns (sql, params, residuals), where residuals pairs attr names
    with regex patterns that must be re-applied to the resulting
    dataframe. For a count a non-empty residual means the count is not
    SQL-resolvable (regex must inspect rows) and the caller must fall
    back to a projected count.
    """
    queries = _as_query_list(query)
    where, residuals = _build_where(queries, attr_meta, coord_meta, time_span)
    if patch_rows is not None:
        where.add(
            "p.patch_row IN (SELECT value FROM json_each(?))",
            json.dumps([int(x) for x in patch_rows]),
        )
    if count:
        # COUNT(p.patch_row) counts patches; a WHERE may reference a.<column>.
        sql = f"SELECT COUNT(p.patch_row) AS n {_FROM}WHERE {where.sql}"
        return sql, where.params, residuals
    if order_by is not None:
        order, order_params = _order_clause(order_by, attr_meta, coord_meta)
    else:
        # the ordering contract: source ordinal, then file-internal order
        order, order_params = "ORDER BY s.ordinal, p.patch_row", []
    params = [*where.params, *order_params]
    if ids_only:
        sql = f"SELECT p.patch_row {_FROM}WHERE {where.sql} {order}"
        return sql, params, residuals
    # attr columns selected explicitly: `a.*` would duplicate patch_row,
    # and the duplicate's spelling in the result is not worth relying on.
    names = dict(zip(attr_meta.all["column_name"], attr_meta.all["attr_name"]))
    attr_cols = "".join(
        f", {_attr_expr(name, col)} AS {quote(col)}" for col, name in names.items()
    )
    sql = (
        "SELECT s.source_path, s.source_format, s.format_version, "
        "s.path_attrs, s.mtime_ns, s.size_bytes, "
        f"{_PATCH_COLUMNS}{attr_cols} "
        f"{_FROM}"
        f"WHERE {where.sql} "
        f"{order}"
    )
    return sql, params, residuals


def apply_residuals(
    df: pd.DataFrame,
    residuals: list[tuple[str, re.Pattern]],
    attr_columns: dict[str, pd.Series] | None = None,
) -> pd.DataFrame:
    """
    Apply regex residual filters to the flat relation.

    Residuals are produced only for attr predicates, so when `attr_columns`
    is given the original attr series is preferred over the flat column of
    the same name — the flat column can instead hold a coordinate envelope
    when the attr name collided with one.
    """
    attr_columns = attr_columns or {}
    for name, pattern in residuals:
        col = attr_columns[name].loc[df.index] if name in attr_columns else df[name]
        keep = col.map(
            lambda x: bool(pattern.search(x)) if isinstance(x, str) else False
        )
        df = df[keep.astype(bool)]
    return df


def resolve_query(
    attr_names: set[str],
    coord_names: set[str],
    takes_labels: Callable[[str], bool] = lambda name: False,
    /,
    _attrs=None,
    _coords=None,
    **kwargs,
) -> Query:
    """
    Resolve bare kwargs into a Query: attrs first, then coords.

    Implements section 1 of the selector spec; raises on unknown names or
    names supplied in more than one namespace. ``takes_labels`` tells if
    labels and patterns may select a coordinate. The name sets are
    positional-only because every remaining keyword is a user's selector,
    and an attr happening to be called `coord_names` is theirs to select on.
    """

    def _drop_noops(mapping: dict) -> dict:
        """Bare None/... selectors are no-ops, matching Patch.select."""
        return {k: v for k, v in mapping.items() if v is not None and v is not Ellipsis}

    def _shape_coord_selector(name: str, value):
        """
        Normalize one coordinate selector to the spec's accepted shapes.

        Coordinates select by range — a (start, stop) tuple or slice
        with None/... open ends (a 2-element list is the legacy range
        form) — and text ones by label or pattern. Other scalars and
        membership have no exact patch-level meaning and raise here,
        eagerly, rather than failing when a patch is materialized.
        """
        if value is None or value is Ellipsis:
            return value
        if (labels := as_labels(value)) is not None and takes_labels(name):
            return labels
        is_bool_array = (isinstance(value, np.ndarray) and value.dtype == np.bool_) or (
            isinstance(value, list)
            and value
            and all(isinstance(x, bool | np.bool_) for x in value)
        )
        if is_bool_array:
            # A sample mask is positional/absolute, so it is only defined
            # when every patch shares the coordinate's size — a guarantee
            # spools never make — and it can never reduce file reads.
            msg = (
                f"Coordinate {name!r} no longer accepts boolean sample "
                "masks at the spool level; apply them per patch, e.g. "
                "spool.map(lambda p: p.select(...)). Boolean arrays over "
                "patches (spool[mask]) still select membership."
            )
            raise InvalidSpoolQueryError(msg)
        if isinstance(value, tuple | list):
            # range-like: a (start, stop) pair (2-element list is the
            # legacy range form). Wrong arity is a malformed range.
            if len(value) != 2:
                msg = f"Coordinate range for {name!r} must be a length 2 sequence."
                raise ParameterError(msg)
            # canonicalize the open-end sentinel so equivalent selections
            # (None vs ...) stay equivalent downstream (e.g. spool __eq__);
            # a fully open range selects everything, like Patch.select.
            out = tuple(None if v is Ellipsis else v for v in value)
            return None if all(v is None for v in out) else out
        msg = (
            f"Coordinate {name!r} accepts range selectors (a (start, stop) "
            "tuple or slice, None/... for open ends); scalar, membership, "
            f"and boolean-mask values are not supported. Got {value!r}. "
            "Labels and patterns select text coordinates only."
        )
        raise InvalidSpoolQueryError(msg)

    attrs, coords = resolve_selector_namespaces(
        attr_names,
        coord_names,
        _attrs=_attrs,
        _coords=_coords,
        kwargs=kwargs,
    )
    coords = {k: _shape_coord_selector(k, v) for k, v in coords.items()}
    return Query(attrs=_drop_noops(attrs), coords=_drop_noops(coords))

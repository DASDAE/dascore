"""
The SQLite index backend.

Persists the eight-table schema and answers flat-relation queries. One
engine, one class: the connection handling, the SQL, and the schema
management are all SQLite's, and `get_backend` is the seam a second
engine would reopen.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import warnings
import weakref
from contextlib import contextmanager, suppress
from pathlib import Path

import numpy as np
import pandas as pd

import dascore as dc
from dascore.core.coords import (
    _EXACT_GRID_FIELDS,
    _FLOAT_GRID_FIELDS,
    Grid,
    _reaches_end,
    float_grid,
)
from dascore.exceptions import (
    InvalidIndexError,
    InvalidIndexVersionError,
    UnitError,
)
from dascore.io._index.ingest import (
    _COORD_DEF_FIELDS,
    CoordRecord,
    SourceRecord,
    _runs_by_def,
    assemble_source_records,
    attr_column_name,
    coord_dtype_is_stateable,
    coord_record,
    dump_path_attrs,
    hive_typed_attrs,
    index_runs,
    time_ends,
)
from dascore.io._index.query import (
    MetaRows,
    Query,
    _as_query_list,
    _normalize_unit,
    _Rows,
    apply_residuals,
    build_sql,
)
from dascore.io._index.schema import (
    COUNT_VARIANTS_ADDED,
    GRID_NEEDED,
    INDEX_VERSION,
    INDEXES,
    KIND_STORAGE,
    SPOOL_EARLY_RENAMES,
    TABLE_CONSTRAINTS,
    TABLES,
    TRIGGERS,
    WHAT_IS_THIS,
    WIDEN_TIME_SPAN,
    AttrMetaRow,
    CoordDefRow,
    CoordRunRow,
    CoordVariantRow,
    MetaDataRow,
    PatchCoordRow,
    PatchRow,
    SourceRow,
    add_column_sql,
    create_table_sql,
    quote,
)
from dascore.units import convert_units
from dascore.utils._text_labels import may_hold_label
from dascore.utils.identity import hive_data_id

# Structural columns whose ns-integer storage maps to pandas time types.
_TIME_COLS = {"time_min": "datetime", "time_max": "datetime", "time_step": "timedelta"}


def _ns_to_time(series: pd.Series, flavor: str) -> pd.Series:
    """
    Convert nullable ns-integer columns to datetime64/timedelta64 exactly.

    Never goes through float64: ns epochs exceed float64's 2**53 integer
    range, and the resulting ~100 ns corruption breaks merge boundary
    arithmetic downstream. Float input means precision was already lost
    upstream (a fetch path rounding nullable integers through float64),
    so it is rejected rather than silently converted.
    """
    if series.dtype.kind == "f":
        msg = (
            f"ns column {series.name!r} arrived as {series.dtype}; values "
            "above 2**53 ns are already corrupted. Fetch nullable integer "
            "columns exactly (e.g. pandas nullable Int64)."
        )
        raise TypeError(msg)
    mask = series.isna()
    values = np.zeros(len(series), dtype="int64")
    if (~mask).any():
        values[~mask.to_numpy()] = series[~mask].astype("int64").to_numpy()
    dtype = "datetime64[ns]" if flavor == "datetime" else "timedelta64[ns]"
    out = pd.Series(values.view(dtype), index=series.index)
    if mask.any():
        out[mask] = pd.NaT
    return out


def adapt_params(params) -> list:
    """Convert numpy scalars (and NaN) to plain python for DB drivers."""
    out = []
    for p in params:
        if hasattr(p, "item"):  # numpy scalar
            p = p.item()
        if isinstance(p, float):
            # NaN binds as NULL, and -0.0 as 0.0 (adding 0.0 drops the
            # sign): SQLite before 3.55 stores -0.0 as 0 and later versions
            # keep the sign, so the index reads alike on every build.
            p = None if np.isnan(p) else p + 0.0
        out.append(p)
    return out


# A serialized SQLite build (threadsafety == 3) lets one connection be
# used and closed from any thread, so cross-thread garbage collection of
# a backend is safe. On rarer non-serialized builds the connection is
# thread-bound and must stay check_same_thread.
_SQLITE_SERIALIZED = sqlite3.threadsafety == 3


def _safe_close(con: sqlite3.Connection) -> None:
    """
    Close a connection, tolerating cross-thread finalization.

    On a serialized build closing works from any thread. On a
    thread-bound build a finalizer firing on another thread would raise
    ProgrammingError; suppress it (the underlying handle is freed at
    interpreter teardown) rather than emit an unraisable exception.
    """
    with suppress(sqlite3.ProgrammingError):
        con.close()


def _adapt(params):
    """Convert numpy/py types sqlite3 can't bind natively."""
    return [int(p) if isinstance(p, bool) else p for p in adapt_params(params)]


def _classic_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert nullable extension columns back to classic numpy dtypes.

    Fetching with dtype_backend="numpy_nullable" is what keeps nullable
    INTEGER columns exact (the default assembly rounds >2**53 ns values
    through float64), but downstream spool code expects classic dtypes.
    Only int columns that actually hold NULLs stay nullable (Int64) —
    the exactness they exist for; consumers handle them via isna().
    """
    for name in df.columns:
        col = df[name]
        dtype = col.dtype
        if not isinstance(dtype, pd.api.extensions.ExtensionDtype):
            continue
        if dtype.kind == "i":
            if not col.isna().any():
                df[name] = col.to_numpy(dtype="int64")
        elif dtype.kind == "f":
            # An index written on SQLite 3.55 before adapt_params dropped the
            # sign may hold -0.0; adding 0.0 reads it as a new index holds it.
            df[name] = col.to_numpy(dtype="float64", na_value=np.nan) + 0.0
        else:  # string/boolean/... -> classic object with None for missing
            df[name] = col.to_numpy(dtype=object, na_value=None)
    return df


# The attrs a moved source can no longer vouch for; see `_forget_lineage`.
_LINEAGE_ATTRS = ("origin_id", "data_id")


class SQLiteIndexBackend:
    """
    The index backend: persists the schema and answers flat-relation queries.

    Everything above this layer (catalog, indexer) talks to this class.
    Its state is one SQLite connection, and it is safe to share across
    threads: statement execution is serialized on a reentrant lock, since
    a pandas fetch spans many cursor calls and interleaving them corrupts
    result frames.
    """

    def __init__(
        self,
        path: str | Path,
        read_only: bool = False,
        rebuild_outdated: bool = False,
    ):
        self._path = str(path)
        self.read_only = read_only
        # On a serialized build, drop the thread affinity so the shared
        # backend can be used (and finalized) from worker threads, e.g.
        # a thread-pool Spool.map over one catalog.
        self._con = sqlite3.connect(
            self._path, check_same_thread=not _SQLITE_SERIALIZED
        )
        # autocommit off; we manage transactions explicitly.
        self._con.isolation_level = None
        self._con.execute("PRAGMA foreign_keys = ON")
        self._con.execute("PRAGMA busy_timeout = 30000")
        self._con.create_function("hive_data_id", 2, hive_data_id, deterministic=True)
        self._con.create_function("reaches_end", 6, _reaches_end, deterministic=True)
        self._con.create_function(
            "may_hold_label", 3, may_hold_label, deterministic=True
        )
        # A read-only index refuses every write, schema creation included.
        if read_only:
            self._con.execute("PRAGMA query_only = ON")
        # Catalog views share this backend object, so tying connection
        # cleanup to *its* collection is safe (close() stays idempotent
        # for explicit use). The finalizer tolerates cross-thread firing.
        self._finalizer = weakref.finalize(self, _safe_close, self._con)
        self._lock = threading.RLock()
        # collision name-sets already warned about (see _apply_attr_columns)
        self._warned_attr_clobber: set[frozenset] = set()
        # cached metadata reads and the state they were read at (see `_cached`)
        self._writes = 0
        self._meta_state: tuple | None = None
        self._meta_cache: dict = {}
        try:
            self._ensure_schema(rebuild_outdated and not read_only)
        except Exception:
            self._con.close()
            raise

    def __getstate__(self) -> dict:
        """
        Pickle by database path; the file is the durable state.

        This makes file-backed spools usable with process pools: the
        receiving process reopens its own connection. In-memory backends
        have no file to reopen; their owners (catalogs) serialize their
        contents separately and never pickle the backend itself.
        """
        if self._path == ":memory:":
            msg = (
                "In-memory index backends cannot be pickled; pickle their "
                "owning catalog/spool instead."
            )
            raise TypeError(msg)
        return {"_path": self._path, "read_only": self.read_only}

    def __setstate__(self, state: dict) -> None:
        """Reconnect to the database file."""
        self.__init__(state["_path"], state["read_only"])

    # --- statements ---------------------------------------------------

    def _execute(self, sql: str, params=()) -> None:
        with self._lock:
            self._writes += 1
            self._con.execute(sql, _adapt(params))

    def _executemany(self, sql: str, seq_of_params) -> None:
        # sqlite3.executemany consumes an iterator, so adapt lazily rather
        # than materializing a second copy of each already-built batch.
        with self._lock:
            self._writes += 1
            self._con.executemany(sql, (_adapt(p) for p in seq_of_params))

    def _fetch_df(self, sql: str, params=()) -> pd.DataFrame:
        """
        Execute a SELECT and return a dataframe.

        numpy_nullable assembly keeps nullable INTEGER columns exact; the
        default path rounds them through float64, corrupting ns epochs
        (>2**53). A dtype= hint does NOT prevent that: pandas builds
        float64 first and casts after.
        """
        with self._lock:
            df = pd.read_sql_query(
                sql, self._con, params=_adapt(params), dtype_backend="numpy_nullable"
            )
        return _classic_dtypes(df)

    def _begin(self) -> None:
        self._con.execute("BEGIN IMMEDIATE")

    def _commit(self) -> None:
        self._con.execute("COMMIT")

    def _rollback(self) -> None:
        self._writes += 1
        self._con.execute("ROLLBACK")

    def _cached(self, key, compute):
        """
        Return ``compute()``, kept until what this connection reads may differ.

        Any change to this connection's `_writes` (bumped by each write
        statement and rollback), its `total_changes`, or `PRAGMA
        data_version` (moved by another connection's commit) drops every
        entry. Rollbacks count because they undo rows without moving
        `total_changes`.
        """
        with self._lock:
            version = self._con.execute("PRAGMA data_version").fetchone()[0]
            state = (self._writes, self._con.total_changes, version)
            if state != self._meta_state:
                self._meta_cache.clear()
                self._meta_state = state
            if key not in self._meta_cache:
                self._meta_cache[key] = compute()
            return self._meta_cache[key]

    def _existing_tables(self) -> set[str]:
        rows = self._con.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
        return {row[0] for row in rows}

    def _table_columns(self, table: str) -> set[str]:
        return {
            row[1] for row in self._con.execute(f"PRAGMA table_info({quote(table)})")
        }

    def close(self) -> None:
        """Close the database connection."""
        # detach the GC finalizer; closing twice is harmless but tidy.
        self._finalizer.detach()
        _safe_close(self._con)

    @contextmanager
    def _transaction(self):
        """
        Run the wrapped body inside one transaction.

        Commits on normal (or early-return) exit; on any error, an
        interrupt included, rolls back without letting a failed rollback
        mask the original exception.
        The statement lock is held for the whole transaction, so readers
        sharing the connection can never observe a half-applied write;
        being reentrant, it keeps the statement helpers inside the body
        working unchanged.
        """
        with self._lock:
            try:
                # inside the try: an interrupt raised as a busy BEGIN
                # finally returns would otherwise leave it open
                self._begin()
                yield
                self._commit()
            except BaseException:
                with suppress(Exception):
                    self._rollback()
                raise

    # --- schema ------------------------------------------------------

    def _ensure_schema(self, rebuild_outdated: bool = False) -> None:
        tables = self._existing_tables()
        if tables:
            try:
                self._validate_schema(tables)
            except InvalidIndexVersionError:
                if not rebuild_outdated:
                    raise
                self._rebuild_outdated()
            return
        with self._transaction():
            # Another connection may have initialized the file while this
            # writer waited for BEGIN IMMEDIATE. Re-check under the lock.
            if self._existing_tables():
                self._validate_schema(self._existing_tables())
                return
            self._create_schema()

    def _rebuild_outdated(self) -> None:
        """Empty an index of an older version into a current one, in place."""
        # The file is kept, not replaced, so every process holding it open or
        # reopening it by path sees one index. Foreign keys are off while the
        # old tables go: with them on, dropping a parent table first deletes
        # its rows, which an old file's tables, dropped in any order, may
        # refuse.
        self._con.execute("PRAGMA foreign_keys = OFF")
        try:
            with self._transaction():
                # Read again under the write lock: another process may have
                # rebuilt it since, and a current one is kept as it is.
                # Anything else _validate_schema refuses is refused here too.
                try:
                    self._validate_schema(self._existing_tables())
                    return
                except InvalidIndexVersionError:
                    pass
                # As clear() does, keep the first patch row never handed out,
                # so a row pinned by a process still holding the old index
                # never names a patch of the new one.
                floor = self._outdated_row_floor()
                tables = self._con.execute(
                    "SELECT type, name FROM sqlite_master WHERE type IN "
                    "('table', 'view') AND name NOT LIKE 'sqlite_%'"
                ).fetchall()
                # their indexes and triggers go with them
                for kind, name in tables:
                    self._execute(f"DROP {kind.upper()} IF EXISTS {quote(name)}")
                self._create_schema()
                # marked rebuilt, as clear() marks it
                self._execute(
                    "UPDATE meta_data SET next_patch_row = ?, last_indexed_ns = -1",
                    (floor,),
                )
        finally:
            self._con.execute("PRAGMA foreign_keys = ON")

    def _outdated_row_floor(self) -> int:
        """
        Return the first patch row an outdated index never handed out.

        Its layout is not this version's, so each place a row may be kept
        is read if it is there and passed over if not.
        """
        floor = 1
        for sql in (
            "SELECT max(next_patch_row) FROM meta_data",
            # where versions before 45 kept it
            "SELECT max(next_row) FROM patch_row_floor",
            "SELECT max(patch_row) + 1 FROM patches",
        ):
            with suppress(sqlite3.Error):
                (value,) = self._con.execute(sql).fetchone()
                if isinstance(value, int):
                    floor = max(floor, value)
        return floor

    def _create_schema(self) -> None:
        for name, columns in TABLES.items():
            self._execute(
                create_table_sql(name, columns, TABLE_CONSTRAINTS.get(name, ()))
            )
        for index_name, table, column, where in INDEXES:
            sql = f"CREATE INDEX IF NOT EXISTS {index_name} ON {table} ({column})"
            self._execute(sql if where is None else f"{sql} WHERE {where}")
        self._create_triggers()
        shift = dc.get_config().max_shift
        row = MetaDataRow(WHAT_IS_THIS, INDEX_VERSION, 0, 0, "null", shift, 0, 1)
        self._bulk_insert("meta_data", MetaDataRow._fields, [row])

    def _create_triggers(self) -> None:
        for name, body in TRIGGERS.items():
            self._execute(f"CREATE TRIGGER IF NOT EXISTS {name} {body}")

    @contextmanager
    def _counted_inserts(self, first: int, end: int, count: int):
        """
        Insert count patches in rows first..end-1, triggers muted, then count them.

        The insert triggers would count each row; this counts the block's
        rows with one statement per table instead. Muting is a connection
        setting, not DDL: other connections keep their triggers, and TEMP
        triggers still fire. The counts land in the caller's transaction,
        so a rollback discards the rows and their counts together.
        """
        option = sqlite3.SQLITE_DBCONFIG_ENABLE_TRIGGER
        try:
            self._con.setconfig(option, False)
            yield
            self._execute(
                "UPDATE meta_data SET patch_count = patch_count + ?", (count,)
            )
            self._execute(COUNT_VARIANTS_ADDED, (first, end))
            self._execute(WIDEN_TIME_SPAN, (first, end))
        finally:
            self._con.setconfig(option, True)

    @contextmanager
    def _snapshot(self):
        """
        Run the wrapped reads in one read transaction, so they see one commit.

        Rows, attrs, and coords are read apart, and must describe the same
        patches. A time selection is built from max_time_span; another connection
        committing between the two reads could add a patch longer than
        the bound allows for, and the selection would see it but drop it.
        """
        with self._lock:
            self._con.execute("BEGIN")
            try:
                yield
            except BaseException:
                with suppress(Exception):
                    self._con.execute("ROLLBACK")
                raise
            self._con.execute("COMMIT")

    def _validate_schema(self, tables: set[str]) -> None:
        """
        Validate an existing index before issuing any DDL or mutation.

        An index of another version raises InvalidIndexVersionError, which
        the directory indexer answers by rebuilding the index. A newer one
        raises InvalidIndexError instead, so its file is left alone, unless
        the index is read-only, which nothing rebuilds.
        """

        def _incomplete(missing):
            msg = (
                "Existing spool index is incomplete; missing tables "
                f"{sorted(missing)}. Delete it and rebuild the index."
            )
            return InvalidIndexError(msg)

        if "meta_data" not in tables:
            raise _incomplete(set(TABLES) - tables)
        meta = self._fetch_df("SELECT * FROM meta_data")
        if len(meta) != 1 or meta["what_is_this"].iloc[0] != WHAT_IS_THIS:
            msg = "File is not a valid DASCore spool index; delete it and rebuild."
            raise InvalidIndexError(msg)
        version = int(meta["index_version"].iloc[0])
        if version > INDEX_VERSION:
            msg = (
                f"Spool index version {version} was written by a newer DASCore, "
                f"which this version (index version {INDEX_VERSION}) cannot read. "
                "Upgrade DASCore, or give this version its own index."
            )
            # Only the directory indexer rebuilds on a version error, and it
            # must not rebuild a newer index; a read-only one never rebuilds.
            raise (InvalidIndexVersionError if self.read_only else InvalidIndexError)(
                msg
            )
        if version != INDEX_VERSION:
            msg = (
                f"Spool index version {version} is older than supported version "
                f"{INDEX_VERSION}; open its data directory with "
                "`dc.spool(directory)` to rebuild it."
            )
            raise InvalidIndexVersionError(msg)
        if missing := set(TABLES) - tables:
            raise _incomplete(missing)
        triggers = {
            row[0]
            for row in self._con.execute(
                "SELECT name FROM sqlite_master WHERE type = 'trigger'"
            )
        }
        if missing := set(TRIGGERS) - triggers:
            msg = (
                f"Spool index is missing triggers {sorted(missing)}; "
                "delete it and rebuild."
            )
            raise InvalidIndexError(msg)
        for table, expected in TABLES.items():
            actual = self._table_columns(table)
            if not set(expected) <= actual:
                absent = sorted(set(expected) - actual)
                msg = (
                    f"Spool index table {table!r} is missing columns {absent}; "
                    "delete it and rebuild."
                )
                raise InvalidIndexError(msg)
        attr_columns = self._table_columns("attrs")
        meta_columns = set(self._attr_meta().get("column_name", ()))
        if not meta_columns <= attr_columns:
            absent = sorted(meta_columns - attr_columns)
            msg = (
                f"Spool index attrs table is missing dynamic columns {absent}; "
                "delete it and rebuild."
            )
            raise InvalidIndexError(msg)

    def _patch_count(self) -> int:
        """Return how many patches the index holds."""
        with self._lock:
            return self._con.execute("SELECT patch_count FROM meta_data").fetchone()[0]

    def _time_span(self) -> int:
        """Return the most nanoseconds any patch's absolute times span."""
        with self._lock:
            sql = "SELECT max_time_span FROM meta_data"
            return self._con.execute(sql).fetchone()[0]

    def _attr_meta(self) -> pd.DataFrame:
        # a frame of its own, copied under the lock: a shared frame is not
        # safe for pandas to work on from several threads at once
        with self._lock:
            return self._attr_rows().frame.copy()

    def _attr_rows(self) -> MetaRows:
        """Return the attr_meta table as rows grouped by attr name (cached)."""
        return self._cached(
            ("attr_meta",),
            lambda: MetaRows(self._fetch_df("SELECT * FROM attr_meta"), "attr_name"),
        )

    def coord_meta(self, names=None) -> pd.DataFrame:
        """
        Return distinct coordinate names, kinds, and canonical units,
        optionally restricted to the given coord names.

        Public because the catalog asks: deciding which selectors are
        numeric (and so unit-convertible) needs the stored kinds.
        """
        with self._lock:  # a frame of its own, as `_attr_meta` gives
            return self._coord_rows(names).frame.copy()

    def _coord_rows(self, names=None) -> MetaRows:
        """Return `coord_meta` as rows grouped by coord name (cached)."""
        names = None if names is None else tuple(sorted(names))
        return self._cached(
            ("coord_meta", names),
            lambda: MetaRows(self._coord_meta_frame(names), "coord_name"),
        )

    def _coord_meta_frame(self, names) -> pd.DataFrame:
        sql = (
            "SELECT DISTINCT coord_name, value_kind, units, is_relative "
            "FROM coord_variants"
        )
        params: list = []
        if names is not None:
            params = sorted(names)
            sql += f" WHERE coord_name IN ({self._placeholders(len(params))})"
        # ordered, so a mixed-kind coord's kinds sort in a fixed order
        # (see _order_clause)
        return self._fetch_df(f"{sql} ORDER BY 1, 2, 3, 4", params)

    def _next_id(self, table: str, column: str) -> int:
        df = self._fetch_df(f"SELECT max({column}) AS m FROM {table}")
        value = df["m"].iloc[0]
        return 1 if pd.isnull(value) else int(value) + 1

    def _patch_row_floor(self) -> int:
        """
        Return the first patch row never handed out.

        Catalog views pin patch rows, so a row, once allocated, must never
        name another patch after its own is deleted. The high-water mark is
        meta_data.next_patch_row. Writers call this before deleting any
        patch, so rows written straight through SQL raise the mark before
        anything is deleted.
        """
        self._execute(
            "UPDATE meta_data SET next_patch_row = max(next_patch_row, "
            "(SELECT coalesce(max(patch_row), 0) + 1 FROM patches))"
        )
        df = self._fetch_df("SELECT next_patch_row FROM meta_data")
        return int(df["next_patch_row"].iloc[0])

    @staticmethod
    def _units_compatible(to_units: str, from_units: str) -> bool:
        """True when one unit converts to the other (same dimensionality)."""
        try:
            convert_units(1.0, to_units=to_units, from_units=from_units)
        except UnitError:
            return False
        return True

    def _ensure_attr_columns(
        self, records: list[SourceRecord]
    ) -> tuple[dict[tuple[str, str], str], set[tuple[str, str, str]]]:
        """Lazily add typed attr columns for the records' patch attrs."""
        attr_dicts = [p.attrs for record in records for p in record.patches]
        return self._ensure_attr_columns_for(attr_dicts)

    def _ensure_attr_columns_for(
        self, attr_dicts
    ) -> tuple[dict[tuple[str, str], str], set[tuple[str, str, str]]]:
        """
        Lazily add typed attr columns; return the (name, kind) -> column
        map and a set of (name, kind, units) values to skip.

        attr_meta is the single source of truth for column names: distinct
        attr names can sanitize to the same identifier ("Shot Number" vs
        "shot_number"), so collisions get a deterministic numeric suffix.

        One attr name occasionally carries dimensionally incompatible
        units across files (e.g. a "resolution" in meters here, seconds
        there). A single canonical unit cannot describe both, so the
        incompatible values are skipped (with a warning) rather than
        failing the whole index update.
        """
        meta = self._attr_meta()
        keys = list(zip(meta["attr_name"], meta["value_kind"], strict=True))
        mapping = dict(zip(keys, meta["column_name"], strict=True))
        stored_units = {
            key: (None if pd.isnull(units) else units)
            for key, units in zip(keys, meta["units"], strict=True)
        }
        taken = set(mapping.values())
        observed: dict[tuple[str, str], set[str | None]] = {}
        for attrs in attr_dicts:
            for name, typed in attrs.items():
                key = (name, typed.kind)
                observed.setdefault(key, set()).add(typed.units)
        needed: dict[tuple[str, str], str | None] = {}
        skip_units: set[tuple[str, str, str]] = set()
        for key, units_seen in observed.items():
            canonical = stored_units.get(key) if key in mapping else None
            for unit in sorted(x for x in units_seen if x is not None):
                if canonical is None:
                    canonical = unit
                elif not self._units_compatible(canonical, unit):
                    skip_units.add((*key, unit))
                    msg = (
                        f"Attr {key[0]!r} has units {unit!r} incompatible "
                        f"with the indexed units {canonical!r}; skipping "
                        "these values in the index."
                    )
                    warnings.warn(msg, UserWarning, stacklevel=2)
            if key not in mapping:
                needed[key] = canonical
            elif stored_units.get(key) is None and canonical is not None:
                self._execute(
                    "UPDATE attr_meta SET units = ? "
                    "WHERE attr_name = ? AND value_kind = ?",
                    (canonical, *key),
                )
        for (name, kind), units in needed.items():
            column = base = attr_column_name(name, kind)
            suffix = 2
            while column in taken:
                column = f"{base}_{suffix}"
                suffix += 1
            taken.add(column)
            self._execute(add_column_sql("attrs", column, KIND_STORAGE[kind]))
            self._execute(
                "INSERT INTO attr_meta VALUES (?, ?, ?, ?)",
                (name, kind, column, units),
            )
            mapping[(name, kind)] = column
        return mapping, skip_units

    def _ensure_coord_defs(self, defs_needed: dict) -> dict[str, int]:
        """
        Ensure unique coord definitions exist; return def_key -> id.

        Coord summaries are deduplicated across patches: identical values
        (by data_id, or by summary content when no data_id is available)
        share one coord_defs row. Only data_id-backed rows are exposed as
        exact coordinate identity to merge planning.
        """
        keys = list(defs_needed)
        mapping: dict[str, int] = {}
        for chunk, marks in self._iter_in_batches(keys):
            found = self._fetch_df(
                f"SELECT def_key, coord_row FROM coord_defs WHERE def_key IN ({marks})",
                chunk,
            )
            mapping.update(zip(found["def_key"], (int(x) for x in found["coord_row"])))
        new_keys = [k for k in keys if k not in mapping]
        next_id = self._next_id("coord_defs", "coord_row")
        def_rows, run_rows = [], []
        # CoordRecord names every def column after id and key
        columns = CoordDefRow._fields[2:]
        for key in new_keys:
            c = defs_needed[key]
            values = (getattr(c, name) for name in columns)
            def_rows.append((next_id, key, *values))
            run_rows.extend((next_id, num, *run) for num, run in enumerate(c.runs))
            mapping[key] = next_id
            next_id += 1
        self._bulk_insert("coord_defs", CoordDefRow._fields, def_rows)
        self._bulk_insert("coord_runs", CoordRunRow._fields, run_rows)
        return mapping

    def _bulk_insert(self, table: str, columns: tuple, rows: list) -> None:
        """Insert many rows in one statement."""
        if not rows:
            return
        quoted = ", ".join(quote(c) for c in columns)
        marks = self._placeholders(len(columns))
        sql = f"INSERT INTO {quote(table)} ({quoted}) VALUES ({marks})"
        self._executemany(sql, rows)

    # --- writes ------------------------------------------------------

    def set_decode(self, snap: str, max_shift: float) -> None:
        """Record the snap (as JSON) and max_shift the sources are scanned under."""
        with self._transaction():
            self._execute(
                "UPDATE meta_data SET snap = ?, max_shift = ?", (snap, max_shift)
            )

    def mark_initial_update_done(self) -> None:
        """Persist successful completion of a directory index's first update."""
        with self._transaction():
            self._execute(
                "UPDATE meta_data SET last_indexed_ns = ?",
                (time.time_ns(),),
            )

    def write_sources(
        self,
        records: list[SourceRecord],
        next_ordinal: int | None = None,
        keep_rows: bool = False,
    ) -> int:
        """
        Insert or replace sources and all dependent rows, atomically.

        Rows are batched per table (attrs grouped by column signature)
        rather than inserted one at a time. New sources take ordinals from
        next_ordinal, or after the largest stored one when it is None;
        returns the ordinal a next write would start from. With
        keep_rows an empty index gives patches the rows their records name,
        and lists them by those alone: all sources take one ordinal.
        """
        with self._transaction():
            paths = [record.source_path for record in records]
            # Ordering contract: a replaced source keeps its ordinal
            # (first-occurrence position, dict-merge semantics) while new
            # sources append after every existing position. Read both
            # before the delete below discards them.
            kept_ordinals = self._existing_ordinals(paths)
            # No index serves max(ordinal), so a writer in batches passes
            # the next ordinal on instead of scanning the table each time.
            if next_ordinal is None:
                max_df = self._fetch_df("SELECT max(ordinal) AS m FROM sources")
                max_ordinal = max_df["m"].iloc[0]
                next_ordinal = 0 if pd.isnull(max_ordinal) else int(max_ordinal) + 1
            floor = self._patch_row_floor()
            self._delete_by_paths(paths)
            column_map, skip_units = self._ensure_attr_columns(records)
            source_row = self._next_id("sources", "source_row")
            source_rows, patch_rows, link_rows = [], [], []
            defs_needed: dict[str, object] = {}
            attr_groups: dict[tuple[str, ...], list] = {}
            for record in records:
                ordinal = 0 if keep_rows else kept_ordinals.get(record.source_path)
                if ordinal is None:
                    ordinal = next_ordinal
                    next_ordinal += 1
                source_rows.append(
                    (
                        source_row,
                        record.source_path,
                        record.source_format,
                        record.format_version,
                        record.mtime_ns,
                        record.size_bytes,
                        dump_path_attrs(record.path_attrs),
                        ordinal,
                    )
                )
                for patch in record.patches:
                    patch_row = floor + len(patch_rows)
                    if keep_rows:
                        patch_row = patch.patch_row
                    time_min, time_max = time_ends(patch.coords)
                    patch_rows.append(
                        (
                            patch_row,
                            source_row,
                            patch.source_patch_key,
                            patch.dims,
                            patch.dtype,
                            patch.data_size,
                            time_min,
                            time_max,
                            int(patch.attrs_complete),
                            patch.attr_dtypes,
                            patch.attr_defaults,
                            patch.data_offsets,
                            patch.data_chunk_rows,
                        )
                    )
                    attrs = patch.attrs
                    if skip_units:
                        attrs = {
                            name: tv
                            for name, tv in attrs.items()
                            if (name, tv.kind, tv.units) not in skip_units
                        }
                    columns = tuple(
                        column_map[(name, tv.kind)] for name, tv in attrs.items()
                    )
                    attr_groups.setdefault(columns, []).append(
                        [patch_row, *(tv.value for tv in attrs.values())]
                    )
                    for c in patch.coords:
                        key = c.def_key
                        defs_needed.setdefault(key, c)
                        link_rows.append(
                            (
                                patch_row,
                                c.coord_name,
                                c.coord_dims,
                                key,
                                c.dtype,
                            )
                        )
                source_row += 1
            rows = [x[0] for x in patch_rows]
            end = max(rows, default=floor - 1) + 1
            self._execute("UPDATE meta_data SET next_patch_row = ?", (end,))
            with self._counted_inserts(min(rows, default=end), end, len(rows)):
                self._bulk_insert("sources", SourceRow._fields, source_rows)
                self._bulk_insert("patches", PatchRow._fields, patch_rows)
                for columns, rows in attr_groups.items():
                    self._bulk_insert("attrs", ("patch_row", *columns), rows)
                def_ids = self._ensure_coord_defs(defs_needed)
                self._bulk_insert(
                    "patch_coords",
                    PatchCoordRow._fields,
                    [
                        (pid, name, dims, def_ids[key], dtype)
                        for pid, name, dims, key, dtype in link_rows
                    ],
                )
            # meta_data.last_indexed_ns is the initial-update-complete
            # marker; only mark_initial_update_done (after renumbering
            # succeeds) may set it, or an interruption here would defeat
            # the reopen recovery path.
        return next_ordinal

    # Batch size for IN (...) parameter lists; SQLite caps bound
    # variables (32766 by default) so large replacements must chunk.
    _in_clause_batch = 5000

    @staticmethod
    def _placeholders(count: int) -> str:
        """Return a comma-separated run of ``count`` ``?`` bind markers."""
        return ", ".join("?" for _ in range(count))

    def _iter_in_batches(self, items):
        """
        Yield ``(chunk, marks)`` for an ``IN (...)`` list.

        Splitting on ``_in_clause_batch`` keeps each statement under
        SQLite's bound-variable cap; ``marks`` is the placeholder run for
        the chunk.
        """
        batch = self._in_clause_batch
        for start in range(0, len(items), batch):
            chunk = items[start : start + batch]
            yield chunk, self._placeholders(len(chunk))

    def _existing_ordinals(self, paths: list[str]) -> dict[str, int]:
        """Map source_path -> ordinal for already-stored sources."""
        out: dict[str, int] = {}
        for chunk, marks in self._iter_in_batches(paths):
            df = self._fetch_df(
                f"SELECT source_path, ordinal FROM sources "
                f"WHERE source_path IN ({marks})",
                chunk,
            )
            for path, ordinal in zip(df["source_path"], df["ordinal"], strict=True):
                if not pd.isnull(ordinal):
                    out[path] = int(ordinal)
        return out

    def renumber_ordinals_by_time(self) -> None:
        """
        Renumber source ordinals into time order.

        The directory syncer owns its catalog's presentation order and
        calls this after each sync so file archives keep their
        conventional time-ordered iteration; sources are ordered by the
        earliest patch time (sources without patches last), path as the
        deterministic tiebreak.
        """
        with self._transaction():
            # the WHERE clause skips rows whose ordinal is already
            # correct, so a one-file sync of a large archive rewrites
            # one row instead of churning the whole table through WAL
            self._execute(
                "WITH ranked AS ("
                " SELECT s2.source_row AS sid, ROW_NUMBER() OVER ("
                "  ORDER BY t.min_time IS NULL, t.min_time, s2.source_path"
                " ) - 1 AS rn"
                " FROM sources s2 LEFT JOIN ("
                "  SELECT source_row, MIN(time_min) AS min_time"
                "  FROM patches GROUP BY source_row"
                " ) t ON t.source_row = s2.source_row"
                ")"
                "UPDATE sources SET ordinal = ranked.rn FROM ranked"
                " WHERE ranked.sid = sources.source_row"
                " AND sources.ordinal IS NOT ranked.rn"
            )

    def _delete_by_paths(self, source_paths: list[str]) -> None:
        """
        Delete sources by path.

        The schema declares sources -> patches -> attrs/patch_coords with
        ON DELETE CASCADE and the connection enables foreign keys, so
        deleting the sources removes every dependent row. coord_defs are
        intentionally left (they may orphan; a rebuild compacts them).
        """
        if not source_paths:
            return
        for chunk, marks in self._iter_in_batches(source_paths):
            self._execute(f"DELETE FROM sources WHERE source_path IN ({marks})", chunk)

    def delete_sources(self, source_paths: list[str]) -> None:
        """Remove sources (identified by path) and dependents."""
        with self._transaction():
            self._patch_row_floor()
            self._delete_by_paths(source_paths)

    def move_sources(
        self,
        moves: dict[str, str],
        new_path_attrs: dict[str, dict[str, str]] | None = None,
    ) -> None:
        """
        Rewrite source paths in place (filesystem renames), atomically.

        Updates each source's stored path and its hive path attrs without
        touching patch/coord rows, so a directory rename never re-reads
        file contents. ``moves`` maps old -> new source_path;
        ``new_path_attrs`` maps old source_path -> the new path's hive
        attrs. The caller (the directory syncer) guarantees the new hive
        keys are a superset of the old ones — a removed key would need
        the file's own attr value back, which only a rescan can supply.
        """
        path_attrs = new_path_attrs or {}
        attrs_by_old = {
            old: hive_typed_attrs(attrs) for old, attrs in path_attrs.items() if attrs
        }
        with self._transaction():
            column_map, _ = self._ensure_attr_columns_for(attrs_by_old.values())
            # each attr name's (kind, column) rows, read once; per-move
            # dataframe filtering dominated large renames.
            meta = self._attr_rows()
            ids: dict[str, int] = {}
            for chunk, marks in self._iter_in_batches(list(moves)):
                df = self._fetch_df(
                    f"SELECT source_row, source_path FROM sources "
                    f"WHERE source_path IN ({marks})",
                    chunk,
                )
                ids.update(zip(df["source_path"], (int(x) for x in df["source_row"])))
            source_rows = [
                (new, dump_path_attrs(path_attrs.get(old)), ids[old])
                for old, new in moves.items()
                if old in ids
            ]
            self._executemany(
                "UPDATE sources SET source_path = ?, path_attrs = ? "
                "WHERE source_row = ?",
                source_rows,
            )
            # hive wins: set the str column and clear any other-kind columns
            # of the same attr name, matching what a fresh ingest of the
            # merged attrs would have produced. A directory rename gives
            # every moved source the same assignments, so group by the
            # assignment signature and update each group's patches at once.
            groups: dict[tuple, list[int]] = {}
            for old in moves:
                attrs = attrs_by_old.get(old)
                if not attrs or old not in ids:
                    continue
                sig = []
                for name, typed in attrs.items():
                    sig.append((column_map[(name, typed.kind)], typed.value))
                    rows = meta.named(name)
                    kinds = zip(rows["value_kind"], rows["column_name"], strict=True)
                    sig.extend((col, None) for kind, col in kinds if kind != typed.kind)
                groups.setdefault(tuple(sorted(sig)), []).append(ids[old])
            for sig, source_rows in groups.items():
                assignments = ", ".join(f"{quote(col)} = ?" for col, _ in sig)
                values = [value for _, value in sig]
                for chunk, marks in self._iter_in_batches(source_rows):
                    self._execute(
                        f"UPDATE attrs SET {assignments} WHERE patch_row IN "
                        f"(SELECT patch_row FROM patches "
                        f"WHERE source_row IN ({marks}))",
                        (*values, *chunk),
                    )
            self._forget_lineage(list(ids.values()))

    def _forget_lineage(self, source_rows: list[int]) -> None:
        """
        Clear the indexed ids of sources which have moved.

        A derived id names the path it was derived from, so a moved
        source's stored id is the id of where it used to be: selecting by
        it would hand back a patch which no longer carries it. Cleared
        rather than recomputed, because telling a derived id from one a
        format stored means reading rows this path exists to avoid
        reading; a rescan fills them back in.

        A missing id is a missed lookup. A stale one is a wrong answer.
        """
        columns = [
            column for name in _LINEAGE_ATTRS for _, column in self._attr_kinds(name)
        ]
        if not columns or not source_rows:
            return
        assignments = ", ".join(f"{quote(col)} = NULL" for col in columns)
        for chunk, marks in self._iter_in_batches(source_rows):
            self._execute(
                f"UPDATE attrs SET {assignments} WHERE patch_row IN "
                f"(SELECT patch_row FROM patches WHERE source_row IN ({marks}))",
                chunk,
            )

    def _attr_kinds(self, name: str) -> list[tuple[str, str]]:
        """Return the (kind, column) pairs an attr name is stored under."""
        rows = self._attr_rows().named(name)
        return list(zip(rows["value_kind"], rows["column_name"], strict=True))

    # --- queries -----------------------------------------------------

    def _query_context(self, query, order_by=None):
        """
        Normalize a query (or several) and fetch the metadata SQL needs.

        Returns ``(queries, attr_meta, coord_meta)``; coord metadata is
        only consulted for coord predicates and coord ordering, so the
        (whole-relation DISTINCT) scan is skipped for attr-only/empty
        queries.
        """
        queries = _as_query_list(query if query is not None else Query())
        attr_meta = self._attr_rows()
        coord_names = {name for q in queries for name in q.coords}
        if order_by is not None and order_by[0] == "coord":
            coord_names.add(order_by[1])
        if coord_names:
            coord_meta = self._coord_rows(coord_names)
        else:
            coord_meta = MetaRows(pd.DataFrame(), "coord_name")
        return queries, attr_meta, coord_meta

    def query(self, query=None, order_by=None, patch_rows=None) -> pd.DataFrame:
        """Return the flat patch-row relation for a query (or several)."""
        # Rows, attrs, and coords are read apart, but must be of one commit.
        # Only reads go in here: they keep other connections from committing.
        with self._snapshot():
            queries, attr_meta, coord_meta = self._query_context(query, order_by)
            sql, params, residuals = build_sql(
                queries,
                attr_meta,
                coord_meta,
                order_by=order_by,
                patch_rows=patch_rows,
                time_span=self._time_span(),
            )
            df = self._fetch_df(sql, params)
            links, grids = self._fetch_coords(df)
        df, attr_columns = self._flatten(df, attr_meta)
        df = self._pivot_coords(df, links, grids)
        # The row number goes private before the attrs land; residual queries
        # and the catalog's ordering read it under that name.
        df = df.rename(columns=dict(SPOOL_EARLY_RENAMES))
        df = self._apply_attr_columns(df, attr_columns)
        if residuals:
            # Residuals only ever come from attr predicates, so they must
            # evaluate against the attr values even when a collision kept
            # the attr column out of the flat frame.
            df = apply_residuals(df, residuals, attr_columns)
        return df.reset_index(drop=True)

    def query_rows(
        self,
        query=None,
        order_by=None,
        patch_rows=None,
        *,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[int]:
        """Return ordered patch ids, optionally limited after exact filtering."""
        with self._snapshot():
            queries, attr_meta, coord_meta = self._query_context(query, order_by)
            sql, params, residuals = build_sql(
                queries,
                attr_meta,
                coord_meta,
                order_by=order_by,
                patch_rows=patch_rows,
                ids_only=True,
                time_span=self._time_span(),
            )
            if not residuals:
                if limit is not None or offset:
                    sql += " LIMIT ? OFFSET ?"
                    params.extend((-1 if limit is None else limit, offset))
                return [int(x) for x in self._fetch_df(sql, params)["patch_row"]]
        # regex residuals need string values; realize the relation
        df = self.query(queries, order_by=order_by, patch_rows=patch_rows)
        stop = None if limit is None else offset + limit
        return [int(x) for x in df["_patch_row"].iloc[offset:stop]]

    def count(self, query=None, patch_rows=None) -> int:
        """Count matching patches without projecting or pivoting rows."""
        queries = _as_query_list(query if query is not None else Query())
        if patch_rows is None and not any(q.attrs or q.coords for q in queries):
            return self._patch_count()
        with self._snapshot():
            queries, attr_meta, coord_meta = self._query_context(queries)
            sql, params, residuals = build_sql(
                queries,
                attr_meta,
                coord_meta,
                count=True,
                patch_rows=patch_rows,
                time_span=self._time_span(),
            )
            if not residuals:  # one integer: no frame needed
                return int(self._con.execute(sql, _adapt(params)).fetchone()[0])
        # A regex residual must inspect string values, so a database count
        # cannot resolve it; the full relation already applies the residual.
        return len(self.query(queries, patch_rows=patch_rows))

    def _fetch_in(self, base_sql: str, column: str, ids: list) -> pd.DataFrame:
        """Fetch ``{base_sql} WHERE {column} IN ids``, batching large sets."""
        if not ids:
            return self._fetch_df(f"{base_sql} WHERE 0")
        frames = []
        for chunk, marks in self._iter_in_batches(ids):
            frames.append(
                self._fetch_df(f"{base_sql} WHERE {column} IN ({marks})", chunk)
            )
        return pd.concat(frames, ignore_index=True)

    def export_records(self, patch_rows=None) -> list:
        """
        Reconstruct source records, filtering by patch row in SQL.

        With patch_rows given, only those patches (and the sources, attrs,
        coordinate links, and coordinate definitions they reference) are
        fetched — O(selected membership), not O(total archive). The frames
        are assembled into the backend-independent transfer format.
        """
        if patch_rows is None:
            sources = self._fetch_df("SELECT * FROM sources")
            patches = self._fetch_df("SELECT * FROM patches")
            attrs = self._fetch_df("SELECT * FROM attrs")
            links = self._fetch_df("SELECT * FROM patch_coords")
            defs = self._fetch_df("SELECT * FROM coord_defs")
            runs = self._fetch_df("SELECT * FROM coord_runs")
        else:
            ids = [int(x) for x in patch_rows]
            patches = self._fetch_in("SELECT * FROM patches", "patch_row", ids)
            if patches.empty:
                return []
            source_rows = [int(x) for x in patches["source_row"].unique()]
            sources = self._fetch_in("SELECT * FROM sources", "source_row", source_rows)
            attrs = self._fetch_in("SELECT * FROM attrs", "patch_row", ids)
            links = self._fetch_in("SELECT * FROM patch_coords", "patch_row", ids)
            def_ids = (
                [int(x) for x in links["coord_row"].unique()] if not links.empty else []
            )
            defs = self._fetch_in("SELECT * FROM coord_defs", "coord_row", def_ids)
            runs = self._fetch_in("SELECT * FROM coord_runs", "coord_row", def_ids)
        return assemble_source_records(
            sources, patches, attrs, links, defs, self._attr_meta(), runs
        )

    def _flatten(
        self, df: pd.DataFrame, attr_meta: MetaRows
    ) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
        """
        Post-process raw SQL output into the flat-relation contract.

        Returns the frame plus the dynamic attr columns keyed by original
        attr name. The attr columns are applied by `_apply_attr_columns`
        only after `_pivot_coords` has added the per-coord envelope columns,
        so genuine name collisions can be detected against the full frame.
        """
        out = df.copy()
        # structural time columns: ns ints -> numpy time types (exactly)
        for col, flavor in _TIME_COLS.items():
            if col in out:
                out[col] = _ns_to_time(out[col], flavor)
        # numeric envelopes: an all-NULL column arrives as object;
        # downstream sorting needs float64 with NaN, never object None.
        for col in ("distance_min", "distance_max", "distance_step"):
            if col in out:
                out[col] = pd.to_numeric(out[col])
        # typed attr columns -> original names (coalesce multi-kind attrs).
        # Group the metadata once and drop every typed column in a single
        # pass: per-name refiltering plus one-drop-per-column was ~O(A^2)
        # metadata scans and frame copies for A dynamic attrs.
        # Structural names (RESERVED_ATTR_COLUMNS) are refused at ingest,
        # but an attr may legitimately share a name with a coordinate
        # envelope column ({coord}_min/max/step) when another patch in the
        # catalog has that coord; the coord column wins the flat name and
        # the attr stays queryable through the _attrs namespace.
        cols_to_drop: list[str] = []
        new_columns: dict[str, pd.Series] = {}
        for name, rows in attr_meta.items():
            kinds = set(rows["value_kind"])
            multi_kind = len(rows) > 1
            series = None
            for column, kind in zip(
                rows["column_name"], rows["value_kind"], strict=True
            ):
                if column not in out:
                    continue
                col = out[column]
                if kind == "time":
                    col = _ns_to_time(col, "datetime")
                elif kind == "dur":
                    col = _ns_to_time(col, "timedelta")
                elif kind == "bool":
                    col = col.astype("boolean")
                if multi_kind:
                    # multi-kind attrs coalesce in object space; typed
                    # extension arrays refuse cross-dtype fills
                    col = col.astype(object).where(col.notna(), np.nan)
                series = col if series is None else series.where(series.notna(), col)
                cols_to_drop.append(column)
            if series is not None:
                if kinds == {"str"}:
                    # flat-contract convention: missing strings are "". Left
                    # to infer, pandas makes the column str or object from
                    # whether the fetch held a value.
                    series = series.fillna("").astype("str")
                new_columns[str(name)] = series
        if cols_to_drop:
            out = out.drop(columns=cols_to_drop)
        # flat-contract names for source columns; path_attrs goes private
        # so chunk merge-compat grouping (non-private columns) ignores it
        renames = {
            "format_version": "source_version",
            "path_attrs": "_path_attrs",
        }
        out = out.rename(columns=renames)
        return out.drop(columns=["source_row"], errors="ignore"), new_columns

    def _apply_attr_columns(
        self, out: pd.DataFrame, new_columns: dict[str, pd.Series]
    ) -> pd.DataFrame:
        """
        Add dynamic attr columns to the flat frame, coord envelopes winning.

        Runs after `_pivot_coords` so every coordinate envelope column
        exists; an attr whose name equals one is a genuine collision — it is
        omitted from the flat view (still queryable via the _attrs
        namespace) with a warning. A private `_{name}_units` column claims
        the public `{name}_units` spelling too, since presentation renames
        it there: the coordinate's unit must never read as attr data.
        """

        def _collides(name: str) -> bool:
            return name in out.columns or (
                name.endswith("_units") and f"_{name}" in out.columns
            )

        clobbered = frozenset(name for name in new_columns if _collides(name))
        # The flat frame is also materialized internally (patch naming,
        # chunking); warn once per backend per colliding name set so users
        # learn about the shadowing without a warning on every access.
        if clobbered and clobbered not in self._warned_attr_clobber:
            self._warned_attr_clobber.add(clobbered)
            names = ", ".join(sorted(clobbered))
            msg = (
                f"Attr(s) {names} collide with coordinate envelope columns "
                "and are omitted from the flat contents; query them via the "
                "_attrs namespace."
            )
            warnings.warn(msg, UserWarning, stacklevel=2)
        for name, series in new_columns.items():
            if _collides(name):
                out.loc[series.notna(), "attrs_complete"] = 0
                continue
            out[name] = series
        return out

    @staticmethod
    def _add_envelope_objects(coords: pd.DataFrame) -> pd.DataFrame:
        """
        Add per-row envelope object columns (_env_min/_env_max/_env_step)
        and the merge-identity _key column to the coord-link relation.

        Conversions run on whole columns: per-row scalar pd.to_datetime
        calls cost ~40us each and dominated large realizations.
        """
        kind = coords["value_kind"].to_numpy()
        num_mask = kind == "num"
        time_mask = kind == "time"
        str_mask = ~(num_mask | time_mask)
        # NULL means not relative; via to_numeric so object/float/int
        # columns all coerce without pandas downcasting warnings.
        relative = (
            pd.to_numeric(coords["is_relative"], errors="coerce")
            .to_numpy(dtype="float64", na_value=0.0)
            .astype(bool)
        )

        def _time_objects(ns_series: pd.Series, flavor: str) -> np.ndarray:
            """Exact int-ns -> Timestamp/Timedelta objects (None for null)."""
            series = _ns_to_time(ns_series, flavor)
            return series.astype(object).where(series.notna(), None).to_numpy()

        fields = (
            ("_env_min", "min_float", "min_int", "min_str"),
            ("_env_max", "max_float", "max_int", "max_str"),
            ("_env_step", "step_float", "step_int", None),
        )
        for out_col, num_col, ns_col, str_col in fields:
            values = np.empty(len(coords), dtype=object)
            if num_mask.any():
                values[num_mask] = coords[num_col].to_numpy(dtype=object)[num_mask]
            if str_col is not None and str_mask.any():
                values[str_mask] = coords[str_col].to_numpy(dtype=object)[str_mask]
            # absolute times are datetimes, relative ones timedeltas; steps
            # are timedeltas either way.
            time_flavors = (
                ((time_mask & ~relative), "datetime"),
                ((time_mask & relative), "timedelta"),
            )
            if str_col is None:
                time_flavors = ((time_mask, "timedelta"),)
            for mask, flavor in time_flavors:
                if mask.any():
                    values[mask] = _time_objects(coords[ns_col][mask], flavor)
            # Assigning the bare array lets pandas re-infer a dtype; a result
            # whose numeric coords all have null envelopes holds only
            # Timestamp/Timedelta and None, which would infer a temporal dtype
            # and silently turn those numeric nulls into NaT.
            coords[out_col] = pd.Series(values, index=coords.index, dtype=object)
        # Summary-only definitions are useful for indexing/dedup but cannot
        # prove coordinate value identity for merge grouping.
        is_value = coords["def_key"].str.startswith("fp:")
        coords["_key"] = coords["def_key"].where(is_value, None)
        return coords

    def _grids(self, def_keys=None) -> dict[str, tuple[int, ...] | Grid]:
        """
        The grid, by def key, where the envelope cannot restate it.

        An exact grid is its terms and length, and a float one its `Grid`,
        whose labels are the file's bit for bit. An ascending grid of whole
        ticks on their tick is what the envelope already states, so only
        the rest are fetched (see GRID_NEEDED), from the deduplicated table
        rather than as more columns on every link row. ``def_keys`` narrows
        the fetch to the definitions in hand; None reads them all, for a
        result covering most of the archive.
        """
        columns = ", ".join((*_EXACT_GRID_FIELDS, *_FLOAT_GRID_FIELDS))
        sql = (
            f"SELECT def_key, dtype, length, {columns} FROM coord_defs "
            f"WHERE ({GRID_NEEDED})"
        )
        if def_keys is None:
            rows = self._fetch_df(sql)
        else:
            frames = [
                self._fetch_df(f"{sql} AND def_key IN ({marks})", chunk)
                for chunk, marks in self._iter_in_batches(list(def_keys))
            ]
            rows = pd.concat(frames, ignore_index=True)
        out, size = {}, len(_EXACT_GRID_FIELDS)
        for key, dtype, length, *terms in rows.to_numpy().tolist():
            exact, floats = terms[:size], terms[size:]
            if not any(pd.isnull(x) for x in (length, *floats)):
                out[key] = float_grid(floats, length, dtype)
            elif not any(pd.isnull(x) for x in (length, *exact)):
                out[key] = (*(int(x) for x in exact), int(length))
        return out

    def _fetch_coords(self, rows: pd.DataFrame) -> tuple[pd.DataFrame | _Rows, dict]:
        """
        Read the coords of fetched patch rows, and their grids by definition.

        For no rows, these are the kinds of time the index holds.
        """
        ids = [] if "patch_row" not in rows.columns else rows["patch_row"].tolist()
        if not ids:
            return self._coord_rows(("time",)).named("time"), {}
        link_sql = (
            "SELECT pc.patch_row, pc.coord_name, pc.coord_dims, cd.def_key, "
            "cd.value_kind, pc.dtype, cd.is_relative, cd.units, cd.is_exact, "
            "cd.min_float, cd.max_float, cd.step_float, "
            "cd.min_int, cd.max_int, cd.step_int, cd.min_str, cd.max_str, "
            "cd.direction FROM patch_coords pc "
            "JOIN coord_defs cd ON cd.coord_row = pc.coord_row"
        )
        # Most patches selected: one scan plus a pandas filter (in
        # `_pivot_coords`) beats many batched IN queries and their
        # frame concatenation.
        if len(ids) * 4 >= self._patch_count():
            return self._fetch_df(link_sql), self._grids(None)
        coords = self._fetch_in(link_sql, "pc.patch_row", ids)
        keys = coords["def_key"].unique()
        return coords, self._grids(keys) if len(keys) else {}

    def _pivot_coords(self, out: pd.DataFrame, links, grids: dict) -> pd.DataFrame:
        """
        Add per-coord envelope columns, from `_fetch_coords`, to the flat relation.

        Emits {name}_min/{name}_max/{name}_step for every coord in the
        result beyond the absolute time ends the patch rows hold
        (memory-spool parity: chunking on any dim needs these),
        plus a private _{name}_def_key column for every coord — the
        globally-stable coordinate identity future chunk/merge grouping
        uses (private so it does not yet participate in merge
        compatibility comparisons).
        """
        if out.empty or "patch_row" not in out.columns:
            kinds = zip(links["value_kind"], links["is_relative"])
            # dates would refuse bounds that are durations
            if {x == "time" and bool(y) for x, y in kinds} == {True}:
                blank = pd.Series(dtype=object)
                out = out.assign(time_min=blank, time_max=blank)
            return out
        held = links["patch_row"].isin(set(out["patch_row"]))
        coords = links[held].reset_index(drop=True)
        if coords.empty:
            return out
        coords = self._add_envelope_objects(coords)
        # the relation states the step of a range only
        coords.loc[coords["is_exact"] == 0, "_env_step"] = None
        # the exact grid where the envelope cannot restate it (None
        # elsewhere), so a row rebuilds the coordinate the file holds
        grids = coords["def_key"].map(grids).astype(object)
        coords["_grid"] = grids.where(grids.notna(), None)
        for name, group in coords.groupby("coord_name"):
            if not any(coord_dtype_is_stateable(x) for x in group["dtype"].unique()):
                # Recorded by name alone, so there is no envelope to
                # publish; null columns here would make the frame claim
                # the coordinate has one. A coordinate whose dtype the
                # index does state keeps its columns even when its values
                # are all null, which the concat plan relies on.
                continue
            pids = group["patch_row"]
            # last row wins for duplicate patch ids, like the mapping loop
            # this replaces.
            keys = dict(zip(pids, group["_key"]))
            mins = dict(zip(pids, group["_env_min"]))
            maxs = dict(zip(pids, group["_env_max"]))
            steps = dict(zip(pids, group["_env_step"]))
            units = dict(zip(pids, group["units"]))
            dtypes = dict(zip(pids, group["dtype"]))
            out[f"_{name}_def_key"] = out["patch_row"].map(keys)
            # the exact grid and length, for rebuilding the row's range;
            # most coordinates state none, and skip the mapping
            grids = group["_grid"]
            out[f"_{name}_grid"] = (
                out["patch_row"].map(dict(zip(pids, grids)))
                if grids.notna().any()
                else None
            )
            # the stored dtype: an envelope alone cannot say whether 0.0
            # to 299.0 by 1.0 labels integers, and a member rebuilt from
            # the row must match the patch the file would give
            out[f"_{name}_coord_dtype"] = out["patch_row"].map(dtypes)
            # the dims the coordinate lies on in each patch: chunking
            # concatenates a coordinate riding the merged dimension
            dims = dict(zip(pids, group["coord_dims"]))
            out[f"_{name}_dims"] = out["patch_row"].map(dims)
            if (ways := group["direction"]).notna().any():
                ways = dict(zip(pids, ways.to_numpy(float, na_value=np.nan)))
                out[f"_{name}_direction"] = out["patch_row"].map(ways)
            # the ORIGINAL unit spelling, matching the native envelope
            # values; chunk partitioning normalizes compatible spellings
            # to one unit per dimensionality before using this. Object
            # with None where none is stated: left to infer, pandas makes
            # it str or float from what the fetch happened to hold.
            stated = out["patch_row"].map(units).astype(object)
            out[f"_{name}_units"] = stated.where(stated.notna(), None)
            kinds = set(group["value_kind"])
            # the patch rows state the ends of an absolute time...
            if name == "time":
                # ...but relative-time and numeric-time patches leave them
                # NULL; when the whole result does (#553), or a row's
                # coordinate states what the patch row cannot (#1639), serve
                # the coord-link envelopes, each row in its own kind.
                blank = out["time_min"].isnull()
                if not blank.all() and out["patch_row"][blank].map(mins).isna().all():
                    # the patch rows hold no step; the coordinate rows do
                    stated = group["_env_step"].where(
                        group["value_kind"] == "time", None
                    )
                    stated = out["patch_row"].map(dict(zip(pids, stated)))
                    out["time_step"] = stated.astype("timedelta64[ns]")
                    continue
            out[f"{name}_min"] = out["patch_row"].map(mins)
            out[f"{name}_max"] = out["patch_row"].map(maxs)
            out[f"{name}_step"] = out["patch_row"].map(steps)
            if kinds == {"num"}:  # object-None -> float NaN for sorting
                for suffix in ("_min", "_max", "_step"):
                    out[f"{name}{suffix}"] = pd.to_numeric(out[f"{name}{suffix}"])
        return out

    # --- introspection -----------------------------------------------

    def get_sources(self) -> pd.DataFrame:
        """Return the sources table."""
        return self._fetch_df("SELECT * FROM sources")

    def source_stats(self) -> pd.DataFrame:
        """Return only the columns incremental change detection needs."""
        return self._fetch_df("SELECT source_path, mtime_ns, size_bytes FROM sources")

    def unread_sources(self) -> set[str]:
        """Return the paths of sources whose scans gave no patches."""
        query = "SELECT source_path FROM sources WHERE COALESCE(source_format, '') = ''"
        return set(self._fetch_df(query)["source_path"])

    def get_metadata(self) -> dict:
        """Return index-level metadata."""
        return self._fetch_df("SELECT * FROM meta_data").iloc[0].to_dict()

    def attr_names(self) -> set[str]:
        """Return original attr names known to the index."""
        return set(self._attr_rows().all.get("attr_name", ()))

    def coord_names(self) -> set[str]:
        """Return the coord names a query may select on.

        A coordinate the index could only record by name states no
        envelope, so no predicate can be built against it; it is not
        selectable, and asking for it must say so rather than filter on
        nothing. `coord_dims_map` still reports it -- what a patch holds
        and what a query can reach are different questions.
        """
        return set(self._cached(("coord_names",), self._coord_names))

    def _coord_names(self) -> frozenset[str]:
        sql = "SELECT DISTINCT coord_name, dtype FROM coord_variants"
        with self._lock:
            rows = self._con.execute(sql).fetchall()
        return frozenset(
            name for name, dtype in rows if coord_dtype_is_stateable(dtype)
        )

    def attr_units(self, name: str) -> dict[str, str | None]:
        """Return the canonical units the index stores one attr's kinds in."""
        rows = self._attr_rows().named(name)
        return {
            str(kind): _normalize_unit(unit)
            for kind, unit in zip(rows["value_kind"], rows["units"], strict=True)
        }

    def attr_stated_ids(self, name: str, patch_rows=None) -> set[int]:
        """
        Return the ids of the patches which state a value for one attr.

        An attr may be stored in more than one typed column across an
        archive, and a patch states it when any of them holds a value.
        This answers without projecting the relation, so a caller can
        tell whether it needs to look anywhere else for the rest.
        """
        columns = list(dict.fromkeys(self._attr_rows().named(name)["column_name"]))
        if not columns:
            return set()
        stated = " OR ".join(f"{quote(x)} IS NOT NULL" for x in columns)
        sql = f"SELECT patch_row FROM attrs WHERE ({stated})"
        params: list = []
        if patch_rows is not None:
            sql += " AND patch_row IN (SELECT value FROM json_each(?))"
            params.append(json.dumps([int(x) for x in patch_rows]))
        return {int(x) for x in self._fetch_df(sql, params)["patch_row"]}

    def coord_held_everywhere(self, name: str) -> bool:
        """
        Return True when every patch in the index holds one coordinate.

        Read off the counts `coord_variants` keeps, so the usual answer,
        for a coordinate every patch holds, costs nothing per patch.
        """
        sql = "SELECT SUM(patch_count) FROM coord_variants WHERE coord_name = ?"
        with self._lock:
            held = self._con.execute(sql, (name,)).fetchone()[0] or 0
        return held >= self._patch_count()

    def coord_unstated_ids(self, name: str, patch_rows) -> set[int]:
        """Return the ids among some patches which do not hold one coordinate."""
        sql = (
            "SELECT value FROM json_each(?) AS j WHERE NOT EXISTS (SELECT 1 "
            "FROM patch_coords WHERE patch_row = j.value AND coord_name = ?)"
        )
        params = [json.dumps([int(x) for x in patch_rows]), name]
        return {int(x) for x in self._fetch_df(sql, params)["value"]}

    def text_coord_names(self) -> set[str]:
        """Return every coord name some patch holds as text."""
        rows = self._coord_rows()
        return {str(x) for x, y in rows.items() if "str" in y["value_kind"]}

    def is_text(self, name: str) -> bool:
        """Whether every patch which holds the coord holds it as text."""
        return {*self._coord_rows((name,)).named(name)["value_kind"]} == {"str"}

    def associated_coord_names(self) -> set[str]:
        """Return every coord name some patch holds on a dimension not its own.

        `coord_dims_map` keeps the first dims spelling seen per name, so a
        name which is a dimension on one patch and rides another dimension
        on the next reads as dimensional there; whether a name is
        associated anywhere is a question about every pair.
        """
        sql = (
            "SELECT DISTINCT coord_name FROM patch_coords "
            "WHERE coord_dims != coord_name"
        )
        names = self._cached(
            ("associated_coord_names",),
            lambda: frozenset(self._fetch_df(sql)["coord_name"].astype(str)),
        )
        return set(names)

    def patch_ids_by_key(self) -> dict[str, int]:
        """Each patch's row, by its source patch key (a plan's output id)."""
        df = self._fetch_df("SELECT patch_row, source_patch_key FROM patches")
        keys = df["source_patch_key"].astype(str)
        return dict(zip(keys, df["patch_row"].astype(int), strict=True))

    def clear(self) -> None:
        """
        Delete every source and coordinate, as before a first scan.

        The marker becomes -1 rather than 0, so the next update knows this
        index held an archive and walks it whole, even in another process.
        """
        with self._transaction():
            self._patch_row_floor()
            self._execute("DELETE FROM sources")
            self._execute("DELETE FROM coord_runs")
            self._execute("DELETE FROM coord_defs")
            self._execute(
                "UPDATE meta_data SET last_indexed_ns = -1, max_time_span = 0"
            )

    def holds_sources(self) -> bool:
        """Whether the index holds any source."""
        return not self._fetch_df("SELECT 1 FROM sources LIMIT 1").empty

    def holds_runs(self) -> bool:
        """Whether any coordinate the index holds is several runs."""
        return not self._fetch_df(_SEVERAL_RUNS + " LIMIT 1").empty

    def name_holds_runs(self, name: str) -> bool:
        """Whether coordinate ``name`` is several runs in any patch."""
        sql = _SEVERAL_RUNS + (
            " AND coord_row IN "
            "(SELECT coord_row FROM patch_coords WHERE coord_name = ?) LIMIT 1"
        )
        return self._cached(
            ("name_holds_runs", name),
            lambda: self._con.execute(sql, (name,)).fetchone() is not None,
        )

    def names(self) -> tuple[list, list]:
        """The rows which state the attr and coordinate names the index knows."""
        tables = ("attr_meta", "coord_variants")
        return self._cached(
            ("names",),
            lambda: tuple(
                self._con.execute(f"SELECT * FROM {x}").fetchall() for x in tables
            ),
        )

    def add_names(self, attrs: list, variants: list) -> None:
        """Let an empty index know `names` of one whose patches it lacks."""
        with self._transaction():
            for row in map(AttrMetaRow._make, attrs):
                kind = KIND_STORAGE[row.value_kind]
                self._execute(add_column_sql("attrs", row.column_name, kind))
            self._bulk_insert("attr_meta", AttrMetaRow._fields, attrs)
            rows = [CoordVariantRow._make(x)._replace(patch_count=0) for x in variants]
            self._bulk_insert("coord_variants", CoordVariantRow._fields, rows)

    def widest_steps(self, name: str) -> dict:
        """The largest step a coordinate states per unit: a number, and ns (or None)."""
        sql = (
            "SELECT units, MAX(ABS(step_float)) AS f, MAX(ABS(step_int)) AS i "
            "FROM coord_defs WHERE coord_row IN "
            "(SELECT coord_row FROM patch_coords WHERE coord_name = ?) GROUP BY units"
        )
        # plain rows: `len` asks on every selection, and a frame costs far
        # more than these few rows
        rows = self._cached(
            ("widest_steps", name),
            lambda: tuple(self._con.execute(sql, (name,)).fetchall()),
        )
        return {unit: (number, ticks) for unit, number, ticks in rows}

    def coord_runs(self, name: str, patch_rows) -> dict[int, tuple | None]:
        """
        The runs of coordinate ``name``, by patch row, where it holds several.

        Only coordinates of several runs are returned, so an archive of
        contiguous patches answers from the partial index on run_count
        without reading a run. A coordinate stored without its runs (past
        max_index_runs) comes back with None for them.
        """
        if not self.holds_runs():
            return {}
        ids = [int(x) for x in patch_rows]
        sql = (
            "SELECT pc.patch_row, cd.value_kind, cd.is_relative, "
            f"cr.{', cr.'.join(CoordRunRow._fields[2:])} "
            "FROM patch_coords pc "
            "JOIN coord_defs cd ON cd.coord_row = pc.coord_row "
            "LEFT JOIN coord_runs cr ON cr.coord_row = cd.coord_row "
            "WHERE pc.coord_name = ? AND cd.run_count > 1 "
            "AND pc.patch_row IN (SELECT value FROM json_each(?)) "
            "ORDER BY pc.patch_row, cr.run"
        )
        # plain rows: the engine's integers are exact, and a frame per
        # patch would cost more than the lookup
        with self._lock:
            rows = self._con.execute(sql, [name, json.dumps(ids)]).fetchall()
        grouped: dict[int, list] = {}
        for row in rows:
            grouped.setdefault(row[0], []).append(row)
        out = {}
        for patch_row, group in grouped.items():
            _, kind, relative = group[0][:3]
            stored = [x[3:] for x in group if x[3] is not None]
            out[patch_row] = index_runs(stored, kind, not relative) if stored else None
        return out

    def patch_runs(self, patch_rows) -> dict[int, dict[str, CoordRecord]]:
        """
        Each patch's coordinates of several runs, as records, by patch row.

        Patches without one are absent; an index without any answers from
        the partial index on run_count.
        """
        if not self.holds_runs():
            return {}
        ids = json.dumps([int(x) for x in patch_rows])
        fields = ", ".join(f"cd.{x}" for x in _COORD_DEF_FIELDS if x != "dtype")
        sql = (
            "SELECT pc.patch_row, pc.coord_name, pc.coord_dims, pc.dtype, "
            f"cd.coord_row, cd.def_key, {fields} FROM patch_coords pc "
            "JOIN coord_defs cd ON cd.coord_row = pc.coord_row "
            "WHERE cd.run_count > 1 "
            "AND pc.patch_row IN (SELECT value FROM json_each(?))"
        )
        links = self._fetch_df(sql, [ids])
        if links.empty:
            return {}
        rows = [int(x) for x in links["coord_row"].unique()]
        runs = _runs_by_def(
            self._fetch_in("SELECT * FROM coord_runs", "coord_row", rows)
        )
        out: dict[int, dict[str, CoordRecord]] = {}
        keys = zip(links["patch_row"], links["coord_row"], strict=True)
        for link, (patch_row, coord_row) in zip(links.itertuples(index=False), keys):
            record = coord_record(link, link, runs.get(int(coord_row), ()))
            out.setdefault(int(patch_row), {})[record.coord_name] = record
        return out

    def coord_dims_map(self) -> dict[str, str]:
        """Return each coord name's dims string (first observed wins)."""
        return dict(self._cached(("coord_dims_map",), self._coord_dims_map))

    def _coord_dims_map(self) -> dict[str, str]:
        # `+` as in associated_coord_names: one table scan
        sql = "SELECT DISTINCT +coord_name AS coord_name, coord_dims FROM patch_coords"
        df = self._fetch_df(sql)
        out: dict[str, str] = {}
        for name, dims in zip(df["coord_name"], df["coord_dims"]):
            out.setdefault(str(name), str(dims))
        return out


# The definitions holding several runs, which a partial index lists.
_SEVERAL_RUNS = "SELECT 1 FROM coord_defs WHERE run_count > 1"


def get_backend(
    path: str | Path, read_only: bool = False, *, rebuild_outdated: bool = False
) -> SQLiteIndexBackend:
    """
    Create the spool-index backend at path, or open an existing one read-only.

    The seam a second engine would reopen: everything above the backend
    asks for one through this rather than naming a class. rebuild_outdated
    empties an index of an older version in place, marked rebuilt, rather
    than raising; it does nothing to a read-only open.
    """
    return SQLiteIndexBackend(
        path, read_only=read_only, rebuild_outdated=rebuild_outdated
    )

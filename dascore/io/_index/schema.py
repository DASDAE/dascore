"""
Logical schema for the spool index.

Each stored table is declared once, as a NamedTuple naming its columns in
order. The column types are the four primitive storage types (int64,
float64, str, bool), written as the python type each surfaces as and
marked with None where the column is nullable; times and durations are
always epoch/plain nanoseconds stored as int64, never engine-native
timestamp types.

The row classes are the single source of truth: `TABLES` (the logical
column types the DDL is built from) is derived from them, and index code
reads rows through them with `iter_rows(df, Row)` (see dascore.utils.pd),
which names — for readers and type checkers, not at runtime — the row
shape pandas builds dynamically in `itertuples`. The classes are never
instantiated. A frame holding only some of a table's columns
still uses its table's row class; only the columns actually fetched can
be read, and nullable ones may arrive as NaN rather than None (reading
code guards with `pd.isnull`).

The bottom of the module holds the other half of that translation: the
SQLite spellings the logical types become, and the DDL built from them.
It lives here because both the query builder and the backend need it and
this module imports nothing which could import them back.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import NamedTuple, get_args, get_type_hints

# Version of the index schema, independent of dascore's version. Bump it
# when an index written by an older dascore would be read wrongly rather
# than merely incompletely -- including when what a *stored value* means
# changes, not only when a column does.
# Version 51 drops the `sample_rate` attribute of MiniSEED and ASDF patches.
# Version 50 joins MiniSEED 2 records whose starts are off by their rounding.
# Version 49 names the rows of a MiniSEED or ASDF patch in its key.
# Version 48 gives each recording of a MiniSEED source a file holds twice over
# one time a patch of its own, not two rows of one patch.
# Version 47 reads MiniSEED, SAC and ASDF channels as seed_id text, with the
# channel code in `channel`, not numbered 0, 1, 2.
# Version 46 drops Febus A1 spectra previously indexed as strain-rate time series.
# Version 45 slims the tables: patches keeps only the absolute time ends, the
# next patch row moves into meta_data, and unused columns and an index go.
# Version 44 stores the direction of coordinates without a step.
# Version 43 reads Aragon HDAS netCDF-4 exports as ARAGON_NETCDF, not
# NETCDF_CF.
# Version 42 keeps a float grid's own terms, so a patch cut from a longer
# grid rebuilds the labels it holds, and DASDAE data offsets.
# Version 41 indexes patches by start time and keeps the longest time span
# a patch covers (`max_time_span`), so a time selection seeks, not scans.
# Version 40 reads the data type of Febus A1 files as strain_rate, not
# strainrate.
# Version 39 shrinks the index: a coordinate's data_id is read from its
# def_key, a source of one patch is stored without a key unless the key
# is an HDF5 dataset path, and patch_coords is clustered on its key.
# Version 38 drops the jittered and gapped flags, offset bounds and run
# positions, as segments share no grid. Version 37 identifies a coordinate
# of several segments without a step, as segments state none. Version 36
# leaves the SEG-Y text
# header out of the index, so consecutive files merge. Version 35 reads a
# root `units`
# as the data units of H5Simple files and non-CF NetCDF payloads which
# state none. Version 34 keeps a vendor attrs
# model's declared defaults (`attr_defaults`), so its rows are complete.
# Version 33 states a coordinate's step beside its jittered and gapped
# flags and offset bounds, its runs in coord_runs, and the snap and
# max_shift an index was scanned under, and scans each format under its
# own default snap through one shared grid. Version 32 reads H5Simple times
# stated "<unit> relative to ..." as timedelta offsets, not epoch datetimes.
# Version 31 snaps ProdML time to a
# grid of the stored length, comparing the stated end with the last label to
# the label's precision (fractional rates gained a step), and reads
# single-sample, `SchemaVersion` and nanosecond-time ProdML files.
# Version 30 records where a plain
# HDF5 array's bytes are (`data_offsets`, `data_chunk_rows`).
# Version 29 reads XDAS-layout NetCDF files as XDAS, not NETCDF_CF.
# Version 28 grids a stored distance array in float64 from its end values,
# not a median step. Version 27 drops the per-run
# coordinate links (`run_index`). Version 26 scans labels flooring a
# fractional-step grid as that grid, not a rounded step. Version 25 includes the step
# runs on one fractional grid now state in their ids. Version 24 identifies a
# coordinate by its runs, so a dev-era index states other ids for the
# same labels; version 23 records a coordinate's dtype with the unit it
# counts in, so a row rebuilds the coordinate the file holds rather than
# one in nanoseconds; version 22 hashes a coordinate in the units it was
# written in, so the key names one spelling; version 21
# names row numbers `_row`; version 20 renamed the two id attrs and
# rehashed coordinate keys;
# version 19 keys a single-patch HDF5 source by its dataset path;
# version 18 counts patches and coordinate variants; version 17 links a
# segmented coordinate to each of its runs; version 16 stored each range
# coordinate's exact grid and named the envelope columns by storage type;
# version 15 stored source coordinate and numeric attribute dtypes.
# Earlier indexes lack the metadata required for reconstruction and are
# rebuilt when opened.
INDEX_VERSION = 51
# Identity string so any tool can sanity-check what it opened.
WHAT_IS_THIS = "dascore_spool_index"

# Value kinds for typed attr columns and coord rows.
KINDS = ("num", "str", "bool", "time", "dur")
# Storage type (logical) backing each kind.
KIND_STORAGE = MappingProxyType(
    {
        "num": "float64",
        "str": "str",
        "bool": "bool",
        "time": "int64",  # epoch ns
        "dur": "int64",  # ns
    }
)

# The logical storage type each declared python type maps to.
_STORAGE_TYPES = MappingProxyType(
    {int: "int64", float: "float64", str: "str", bool: "bool"}
)


class MetaDataRow(NamedTuple):
    """A row of the meta_data table (the index's identity and version)."""

    what_is_this: str
    index_version: int
    # When a directory index's first update finished: 0 before it does,
    # and -1 once the index is cleared (see SQLiteIndexBackend.clear).
    last_indexed_ns: int
    # every patch in the index, kept by the counting triggers
    patch_count: int
    # The decode the sources were scanned under, which reads repeat: the
    # `snap` option as JSON (null for each format's default) and the
    # max_shift readers judged grids by. A directory index opened under
    # another is rescanned.
    snap: str
    max_shift: float
    # The most nanoseconds any patch's absolute times span, kept as
    # patch_count is; removing patches leaves it (see _WIDEN_SPAN).
    max_time_span: int
    # The first patch row never handed out (see _patch_row_floor).
    next_patch_row: int


class SourceRow(NamedTuple):
    """A row of the sources table (one scan unit)."""

    source_row: int
    source_path: str
    source_format: str
    format_version: str
    mtime_ns: int | None
    size_bytes: int | None
    # JSON dict of hive-style key=value attrs parsed from the stored
    # path's directory segments; NULL when the path carries none.
    # Records which attr values are path-derived so moves can rewrite
    # them and patch loading can stamp them without re-parsing paths
    # (derived/union catalogs absolutize paths, losing the segments).
    path_attrs: str | None
    # The catalog's explicit ordering contract: patch rows present in
    # (ordinal, patch_row) order. Assigned at ingest (insertion
    # sequence); a replaced source keeps its position while new
    # sources append (dict-merge semantics). A catalog merged from
    # several, or rebuilt after pickling, numbers its patch rows in
    # their order instead, with one ordinal for all. The directory
    # syncer renumbers to time order after each sync, preserving the
    # conventional time-ordered presentation of file archives.
    ordinal: int


class PatchRow(NamedTuple):
    """
    A row of the patches table.

    Frozen structural table; nothing dynamic is ever added here. The
    time envelope copies the ends of an absolute time coordinate, which
    time selections and time order seek (`idx_patches_time`); every other
    envelope, and each step, is read from the coordinate rows.
    """

    patch_row: int
    source_row: int
    source_patch_key: str
    dims: str
    dtype: str  # the data array's dtype, eg "float64"
    # Samples in the data array (the product of its shape); NULL when the
    # summary stated no shape.
    data_size: int | None
    time_min: int | None  # epoch ns; NULL for relative-time patches
    time_max: int | None
    # 1 when every attr the patch defines is a column; 0 when ingest had
    # to leave one out (an array, a name a structural column owns), so a
    # row built into a patch would be missing what the file holds.
    attrs_complete: int
    # JSON mapping for numeric attrs whose scalar dtype SQL would erase.
    attr_dtypes: str | None
    # JSON mapping of the vendor attrs model's declared field defaults.
    attr_defaults: str | None
    # Space separated byte offsets of the data array's chunks of
    # `data_chunk_rows` rows, for a reader marked as returning stored bytes;
    # else NULL.
    data_offsets: str | None
    data_chunk_rows: int | None


class AttrsRow(NamedTuple):
    """
    The fixed part of an attrs row.

    The table starts with only the key; typed columns (`<name>__<kind>`)
    are added lazily at ingest, so a fetched row carries more than this.
    """

    patch_row: int


class AttrMetaRow(NamedTuple):
    """A row of the attr_meta table (one indexed attr name and kind)."""

    attr_name: str  # original (unsanitized) attr name
    value_kind: str
    column_name: str  # sanitized column in the attrs table
    units: str | None  # canonical unit for num kinds


class CoordDefRow(NamedTuple):
    """
    A row of the coord_defs table.

    Unique coordinate summaries, deduplicated across patches. Range
    coordinates use the coordinate's data_id, supplied by the scan or
    reconstructed exactly from the range summary. Non-range coordinates
    without a data_id use a summary hash for storage deduplication,
    but it is not exposed as value identity.

    The envelope columns are named by storage type: `_int` holds epoch
    or duration nanoseconds, `_float` numbers in the coordinate's units,
    `_str` text. `value_kind` and `is_relative` say what the integers mean.
    """

    coord_row: int
    # "fp:{data_id}" for value identity, "sum:{hash}" for a summary; the
    # coordinate's data_id is never stored apart (see def_key_data_id).
    def_key: str
    value_kind: str  # num | time | str
    dtype: str
    length: int | None
    # The ORIGINAL unit string as ingested, never converted — and the
    # numeric envelope below is stored in these same original units, so
    # the index shows what the patch shows. Unit-bearing queries convert
    # themselves per stored unit at query time.
    units: str | None
    # 1 when the row alone rebuilds every value of the coordinate (a
    # range); 0 when it is only an envelope and the values live in the
    # source (arrays, strings, segmented coordinates).
    is_exact: bool
    min_float: float | None
    max_float: float | None
    step_float: float | None
    min_int: int | None
    max_int: int | None
    step_int: int | None
    min_str: str | None
    max_str: str | None
    is_relative: bool | None
    # The exact grid of a nanosecond-time or integer range, in ticks (see
    # CoordRange); NULL for float ranges and for rows which are not exact.
    step_numerator: int | None
    step_denominator: int | None
    origin_offset: int | None
    # A float grid's own terms (see _FLOAT_GRID_FIELDS in dascore.core.coords),
    # which rebuild labels a patch cut from a longer grid takes from that
    # grid; NULL for other rows.
    grid_origin: float | None
    grid_step: float | None
    grid_count: int | None
    grid_first: int | None
    grid_stride: int | None
    # Segments the coordinate is; the coord_runs table holds
    # them when there are several and no more than max_index_runs. NULL
    # where the summary said nothing of them.
    run_count: int | None
    # Ascending (1), descending (-1), unordered (0); NULL when unknown,
    # for singletons, or where the step already states the direction.
    direction: int | None


class CoordRunRow(NamedTuple):
    """
    A row of the coord_runs table: one segment of a coordinate.

    The segments of a definition of several, in order, as
    `dascore.utils.gaps.RunRecord` states them: the envelope columns are
    named by storage type as the definition's are.
    """

    coord_row: int
    run: int
    count: int
    min_float: float | None
    max_float: float | None
    step_float: float | None
    min_int: int | None
    max_int: int | None
    step_int: int | None


class PatchCoordRow(NamedTuple):
    """
    A row of the patch_coords table.

    Links a patch to its coord defs; the name and dims are patch-level
    semantics (two patches can share values under different names).
    """

    patch_row: int
    coord_name: str
    coord_dims: str
    coord_row: int
    dtype: str  # source representation; shared definitions identify values


class CoordVariantRow(NamedTuple):
    """
    A row of the coord_variants table: one per distinct stated coordinate.

    Counts the links sharing a name,
    dtype, kind, units and relativity, so coordinate discovery reads these
    few rows rather than every link. Kept by the counting triggers;
    `variant_key` is the other five as a JSON array, giving a tuple with
    nullable members a unique identity.
    """

    variant_key: str
    coord_name: str
    dtype: str
    value_kind: str
    units: str | None
    is_relative: bool | None
    patch_count: int


# The row class declaring each stored table.
TABLE_ROWS = MappingProxyType(
    {
        "meta_data": MetaDataRow,
        "sources": SourceRow,
        "patches": PatchRow,
        "attrs": AttrsRow,
        "attr_meta": AttrMetaRow,
        "coord_defs": CoordDefRow,
        "coord_runs": CoordRunRow,
        "patch_coords": PatchCoordRow,
        "coord_variants": CoordVariantRow,
    }
)


def _columns(row_type: type[NamedTuple]) -> MappingProxyType[str, str]:
    """Return a row class's {column: logical storage type} mapping."""
    out = {}
    for name, hint in get_type_hints(row_type).items():
        # Nullability is not part of the storage type; a nullable column
        # is declared as `<type> | None` for readers of the row.
        types = set(get_args(hint)) - {type(None)} or {hint}
        assert len(types) == 1, f"{row_type.__name__}.{name} needs one storage type"
        out[name] = _STORAGE_TYPES[types.pop()]
    return MappingProxyType(out)


# The logical columns of each table, in declaration order; the DDL and
# every insert's column list are built from these.
TABLES = MappingProxyType({name: _columns(row) for name, row in TABLE_ROWS.items()})

# Keeping constraints beside the logical columns makes the stored contract
# explicit and keeps dynamic attr-column DDL separate from table identity.
TABLE_CONSTRAINTS = MappingProxyType(
    {
        "meta_data": (
            "PRIMARY KEY (what_is_this)",
            f"CHECK (what_is_this = '{WHAT_IS_THIS}')",
        ),
        "sources": (
            "PRIMARY KEY (source_row)",
            "UNIQUE (source_path)",
            "CHECK (source_path IS NOT NULL)",
        ),
        "patches": (
            "PRIMARY KEY (patch_row)",
            # Every ingest path joins a string here, so this cannot fire
            # today; it states the invariant where the schema states its
            # other invariants, for a writer which does not yet exist.
            "CHECK (dims IS NOT NULL)",
            "UNIQUE (source_row, source_patch_key)",
            "FOREIGN KEY (source_row) REFERENCES sources(source_row) ON DELETE CASCADE",
        ),
        "attrs": (
            "PRIMARY KEY (patch_row)",
            "FOREIGN KEY (patch_row) REFERENCES patches(patch_row) ON DELETE CASCADE",
        ),
        "attr_meta": (
            "PRIMARY KEY (attr_name, value_kind)",
            "UNIQUE (column_name)",
            "CHECK (value_kind IN ('num', 'str', 'bool', 'time', 'dur'))",
        ),
        "coord_defs": (
            "PRIMARY KEY (coord_row)",
            "UNIQUE (def_key)",
            "CHECK (value_kind IN ('num', 'time', 'str'))",
            "CHECK (is_exact IN (0, 1))",
            "CHECK (is_relative IS NULL OR is_relative IN (0, 1))",
        ),
        "coord_runs": (
            "PRIMARY KEY (coord_row, run)",
            "FOREIGN KEY (coord_row) REFERENCES coord_defs(coord_row) "
            "ON DELETE CASCADE",
        ),
        "patch_coords": (
            "PRIMARY KEY (patch_row, coord_name)",
            "FOREIGN KEY (patch_row) REFERENCES patches(patch_row) ON DELETE CASCADE",
            "FOREIGN KEY (coord_row) REFERENCES coord_defs(coord_row)",
        ),
        "coord_variants": ("PRIMARY KEY (variant_key)",),
    }
)

# Tables stored clustered on their primary key: a rowid table would hold
# the key twice, once in the table and once in its autoindex.
WITHOUT_ROWID = frozenset({"patch_coords"})

# Attr names which would collide with structural storage or flat-relation
# columns. Attrs with these (sanitized) names stay on the patch but are
# not indexed; ingest warns about them.
RESERVED_ATTR_COLUMNS = frozenset(
    {
        # The row numbers and provenance columns of the storage tables.
        "source_row",
        "patch_row",
        "source_patch_key",
        "source_path",
        "source_format",
        "format_version",
        "mtime_ns",
        "size_bytes",
        "path_attrs",
        "dims",
        "dtype",
        "data_size",
        "attrs_complete",
        "attr_dtypes",
        "attr_defaults",
        "data_offsets",
        "data_chunk_rows",
        # These named structural columns until version 9 dropped them.
        # They stay reserved: the spool gives them a meaning whether or
        # not a column holds one, and un-reserving a name silently turns
        # it into an ordinary attr, which chunk then refuses to merge
        # patches over.
        "n_dims",
        "shape",
        "sample_count_total",
        "coord_row",
        "def_key",
        # fixed time/distance envelope columns of the flat relation: these
        # exist for every row regardless of the patch's coords, so an attr
        # with one of these names could not be told apart from structural
        # metadata downstream (unlike other coords' envelope columns, which
        # only exist when the coord does and are handled by the flat-view
        # collision warning).
        "time_min",
        "time_max",
        "time_step",
        "distance_min",
        "distance_max",
        "distance_step",
        # flat-relation (spool-facing) names; source_path and source_format
        # keep their storage-table spelling out in the flat relation, so the
        # entries above already reserve them.
        "source_version",
        # the keyword names the row is loaded with: an attr called one of
        # these would be splatted into dc.read alongside the row's own
        # value and collide with it.
        "path",
        "file_format",
        "file_version",
        # spool instruction machinery
        "current_index",
        "source_index",
        "output_id",
        "patch",
    }
)

# Structural columns the spool relation carries *privately*. The leading
# underscore is load-bearing, not cosmetic: chunk's merge-compatibility
# grouping and conflict policing both compare all non-private columns, so
# a public `dtype` would raise CoordMergeError on every merge of patches
# with differing element types, and a public `data_size` would do the
# same to every merge of patches of different lengths. `present_columns`
# gives both back their public spelling on the way out to a caller.
# `patch_row`, the row number, is renamed in the backend before attr columns
# land: residual queries and the catalog's ordering read `_patch_row`. The
# rest are renamed where the spool relation is built.

# What the index last measured of each member's source, projected beside
# the member's own row so the two describe one revision of the index.
SOURCE_STAT_COLUMNS = ("_mtime_ns", "_size_bytes")

SPOOL_EARLY_RENAMES = MappingProxyType({"patch_row": "_patch_row"})
SPOOL_LATE_RENAMES = MappingProxyType(
    {
        "dtype": "_dtype",
        "data_size": "_data_size",
        "attrs_complete": "_attrs_complete",
        "attr_dtypes": "_attr_dtypes",
        "attr_defaults": "_attr_defaults",
        "data_offsets": "_data_offsets",
        "data_chunk_rows": "_data_chunk_rows",
        "mtime_ns": SOURCE_STAT_COLUMNS[0],
        "size_bytes": SOURCE_STAT_COLUMNS[1],
    }
)

# Explicit secondary indexes, as (name, table, columns, WHERE clause or
# None). Every other access path is covered by a PRIMARY KEY or UNIQUE
# autoindex above — patch_coords(patch_row, coord_name),
# sources(source_path), patches(source_row, source_patch_key),
# coord_defs(def_key), coord_runs(coord_row, run)
# — and duplicating them measured ~25% extra file size and slower writes
# for no query gain. `idx_cdefs_grid` lists the definitions whose grid
# the envelope cannot restate -- a fractional step or offset, a
# descending run, whose start the envelope does not name, or float
# labels, which it restates only to rounding -- so a query need not scan
# them all.
GRID_NEEDED = (
    "step_denominator != 1 OR origin_offset != 0 OR step_numerator < 0 "
    "OR grid_count IS NOT NULL"
)

# A patch_coords row's coord_variants identity, given its alias; the row's
# definition is always joined as `cd`.
VARIANT_COLUMNS = "{0}.coord_name, {0}.dtype, cd.value_kind, cd.units, cd.is_relative"
_NEW, _OLD = VARIANT_COLUMNS.format("NEW"), VARIANT_COLUMNS.format("OLD")
_OLD_KEY = (
    f"(SELECT json_array({_OLD}) FROM coord_defs cd WHERE cd.coord_row = OLD.coord_row)"
)
# Widens meta_data.max_time_span to a span, given as SQL. A missing start
# beside an end reads as the earliest time, so its span, like any past
# int64, overflows to REAL, which the CAST saturates: queries read
# INT64_MAX as no bound. A patch with no end spans nothing.
_SPAN = "{0}time_max - coalesce({0}time_min, -9223372036854775808)"
_WIDEN_SPAN = (
    "UPDATE meta_data SET max_time_span = "
    "CAST(max(max_time_span, coalesce({}, 0)) AS INTEGER)"
)
_WIDEN_NEW = f"{_WIDEN_SPAN.format(_SPAN.format('NEW.'))}; END"
# Triggers keeping the patch and coordinate variant counts and the time
# span. Living in the database, they count writes however they arrive,
# including cascaded deletes and rows written straight through SQL;
# write_sources alone mutes them and counts its inserts itself
# (COUNT_VARIANTS_ADDED, WIDEN_TIME_SPAN).
# Changing a trigger needs an INDEX_VERSION bump; files keep their stored ones.
TRIGGERS = MappingProxyType(
    {
        "count_patch_added": (
            "AFTER INSERT ON patches BEGIN "
            "UPDATE meta_data SET patch_count = patch_count + 1; END"
        ),
        "count_patch_removed": (
            "AFTER DELETE ON patches BEGIN "
            "UPDATE meta_data SET patch_count = patch_count - 1; END"
        ),
        # deletes and narrowing updates leave the span: too wide is still exact
        "widen_time_span": f"AFTER INSERT ON patches BEGIN {_WIDEN_NEW}",
        "widen_time_span_updated": (
            f"AFTER UPDATE OF time_min, time_max ON patches BEGIN {_WIDEN_NEW}"
        ),
        "count_variant_added": (
            "AFTER INSERT ON patch_coords BEGIN "
            f"INSERT INTO coord_variants SELECT json_array({_NEW}), {_NEW}, 1 "
            "FROM coord_defs cd WHERE cd.coord_row = NEW.coord_row "
            "ON CONFLICT (variant_key) "
            "DO UPDATE SET patch_count = patch_count + 1; END"
        ),
        "count_variant_removed": (
            "AFTER DELETE ON patch_coords BEGIN "
            "UPDATE coord_variants SET patch_count = patch_count - 1 "
            f"WHERE variant_key = {_OLD_KEY}; "
            "DELETE FROM coord_variants "
            f"WHERE variant_key = {_OLD_KEY} AND patch_count = 0; END"
        ),
    }
)
# What count_variant_added does for the patch rows ? to ? (end excluded),
# in one statement, for a writer which inserted them with triggers off.
# Copies count_variant_added's key; changing either needs an INDEX_VERSION bump.
_PC = VARIANT_COLUMNS.format("pc")
COUNT_VARIANTS_ADDED = (
    f"INSERT INTO coord_variants SELECT json_array({_PC}), {_PC}, count(*) "
    "FROM patch_coords pc JOIN coord_defs cd ON cd.coord_row = pc.coord_row "
    "WHERE pc.patch_row >= ? AND pc.patch_row < ? GROUP BY 1 "
    "ON CONFLICT (variant_key) "
    "DO UPDATE SET patch_count = patch_count + excluded.patch_count"
)
# What widen_time_span does for the patch rows ? to ? (end excluded).
WIDEN_TIME_SPAN = _WIDEN_SPAN.format(
    f"(SELECT max({_SPAN.format('')}) FROM patches "
    "WHERE patch_row >= ? AND patch_row < ?)"
)
INDEXES = (
    # time selections seek it, bounded by max_time_span, and time order
    # reads it; source_row lets an ordered window join sources from the
    # index alone, which is what gets SQLite to choose it
    ("idx_patches_time", "patches", "time_min, source_row", None),
    ("idx_cdefs_grid", "coord_defs", "def_key", GRID_NEEDED),
    # the few definitions of several runs, so an archive of contiguous
    # patches says it has none without scanning every definition
    ("idx_cdefs_runs", "coord_defs", "coord_row", "run_count > 1"),
)


# --- SQL generation -----------------------------------------------------
#
# The engine-specific half of the schema: type names, quoting, glob
# matching, and DDL. It lives here, beside the logical types it
# translates, because both the query builder and the backend need it and
# this module imports nothing which could import them back.

# Logical type -> engine type. SQLite STRICT tables accept
# INTEGER/REAL/TEXT (and INTEGER for bool).
TYPE_MAP = MappingProxyType(
    {
        "int64": "INTEGER",
        "float64": "REAL",
        "str": "TEXT",
        "bool": "INTEGER",
    }
)


def quote(identifier: str) -> str:
    """Quote an identifier."""
    return '"' + identifier.replace('"', '""') + '"'


def glob_expr(column_sql: str) -> str:
    """Return a parametrized unix-glob match expression."""
    return f"{column_sql} GLOB ?"


def create_table_sql(
    name: str, columns: Mapping[str, str], constraints: tuple[str, ...] = ()
) -> str:
    """Return DDL for one table from logical column types."""
    definitions = [f"{quote(col)} {TYPE_MAP[typ]}" for col, typ in columns.items()]
    definitions.extend(constraints)
    options = "WITHOUT ROWID, STRICT" if name in WITHOUT_ROWID else "STRICT"
    body = ", ".join(definitions)
    return f"CREATE TABLE IF NOT EXISTS {quote(name)} ({body}) {options}"


def add_column_sql(table: str, column: str, logical_type: str) -> str:
    """Return DDL to add one nullable column."""
    return (
        f"ALTER TABLE {quote(table)} "
        f"ADD COLUMN {quote(column)} {TYPE_MAP[logical_type]}"
    )

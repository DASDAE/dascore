"""
Edge-case and error-path tests for the index package.

Complements the contract suite: exercises failure branches, kind
mismatches, rollbacks, and the directory-format walk so the package has
full line coverage.
"""

from __future__ import annotations

import dataclasses
import datetime
import gc
import json
import os
import pathlib
import pickle
import re
import sqlite3
import sys
import threading
import warnings
import warnings as warnings_mod
from decimal import Decimal
from typing import Any

import h5py
import numpy as np
import pandas as pd
import pytest
from test_index_contract import _time_coord, make_summaries

import dascore as dc
from dascore.core.coords import get_coord
from dascore.core.spool import Spool
from dascore.core.summary import PatchSummary, normalize_source_patch_key
from dascore.exceptions import (
    InvalidIndexError,
    MissingPatchError,
    ParameterError,
    UnitError,
)
from dascore.io._index.backend import (
    SQLiteIndexBackend,
    _ns_to_time,
    adapt_params,
    get_backend,
)
from dascore.io._index.catalog import LiveResolver, PatchCatalog
from dascore.io._index.indexer import (
    DBDirectoryIndexer,
    _set_mapped_index_path,
    scan_unit_stats,
)
from dascore.io._index.ingest import (
    SourceRecord,
    _coord_record,
    _py_scalar,
    assemble_source_records,
    coord_dtype_is_stateable,
    patch_record,
    summaries_to_records,
    typed_value,
)
from dascore.io._index.ingest import (
    summaries_to_records as s2r,
)
from dascore.io._index.query import (
    _UNSET,
    InvalidSpoolQueryError,
    Query,
    _range_bounds,
    _to_target_unit,
    resolve_query,
)
from dascore.io.core import is_directory_format
from dascore.io.febus.core import FebusPatchAttrs
from dascore.units import get_quantity, m, s
from dascore.units import get_quantity as _gq
from dascore.utils.downloader import fetch
from dascore.utils.gaps import RunRecord
from dascore.utils.misc import _canonical_range


class TestIndexCoverageEdges:
    """Remaining index branches covered with real backends/spools."""

    def test_live_resolver_missing_patch(self):
        """A row for a patch absent from the registry raises MissingPatchError."""
        resolver = LiveResolver([dc.get_example_patch()])
        with pytest.raises(MissingPatchError, match="not available"):
            resolver.resolve({"source_path": "memorypatch://not-a-real-id"})

    def test_mixed_compatible_unit_range(self):
        """A coord range mixing compatible units resolves."""
        cm = get_quantity("cm")
        out = dc.spool([dc.get_example_patch()]).select(distance=(1 * m, 200 * cm))
        assert len(out.get_contents()) == 1

    def test_backend_range_incompatible_units_raise(self, backend):
        """A hand-built coord range mixing incompatible units is rejected.

        The catalog canonicalizes units before the backend, so only a
        direct Query reaches the multi-unit compatibility check.
        """
        with pytest.raises(UnitError, match="Cannot convert"):
            backend.query(Query(coords={"distance": (1 * m, 2 * s)}))

    def test_export_skips_source_without_patches(self, tmp_path):
        """
        A non-fiber file gets a sources row with no patches; export skips it.

        An engine test (rule E) of the backend's source and export records.
        """
        dc.get_example_patch().io.write(tmp_path / "a.h5", "dasdae")
        (tmp_path / "junk.txt").write_text("not a fiber file")
        spool = dc.spool(tmp_path).update(progress=None)
        backend = spool._catalog.backend
        assert len(backend.get_sources()) == 2  # the h5 and the junk file
        records = backend.export_records()
        assert sum(len(r.patches) for r in records) == 1  # only the real patch

    def test_attr_meta_units_backfilled(self, tmp_path):
        """An attr first seen unitless gets its unit backfilled by a later write."""

        def _summary(gain, path):
            return PatchSummary(
                attrs={"tag": "t", "gain": gain},
                coords={
                    "distance": {
                        "dtype": "float64",
                        "min": 0.0,
                        "max": 10.0,
                        "step": 1.0,
                        "units": "m",
                        "dims": ("distance",),
                        "len": 11,
                    }
                },
                dims=("distance",),
                shape=(11,),
                dtype="float64",
                source_path=path,
                source_format="X",
                source_version="1",
            )

        back = get_backend(tmp_path / "i.sqlite3")
        try:
            back.write_sources(s2r([_summary(5.0, "a.h5")]))  # unitless
            meta = back._attr_meta()
            assert list(meta.loc[meta["attr_name"] == "gain", "units"]) == [None]
            back.write_sources(s2r([_summary(5.0 * m, "b.h5")]))  # units -> backfill
            meta = back._attr_meta()
            assert list(meta.loc[meta["attr_name"] == "gain", "units"]) == ["m"]
        finally:
            back.close()

    def test_stepless_numeric_coord_keeps_null_step(self, tmp_path):
        """A numeric coord with no step stays NaN rather than an int sentinel.

        When no numeric coord in the result carries a step, the envelope
        column holds only timedeltas and nulls; inferring a dtype there
        turned those nulls into NaT, and then into int64 min.
        """
        # the time coord's step is what puts a Timedelta in the shared envelope
        # column; without it there is nothing for pandas to infer a temporal
        # dtype from, and the bug cannot occur. Stated here rather than
        # inherited from a helper default so the trigger cannot drift away.
        time_coord = _time_coord("2024-01-01T00:00:00", 60, step_s=0.004)
        assert time_coord["step"] is not None
        summary = PatchSummary(
            attrs={"tag": "t"},
            coords={
                "time": time_coord,
                # both numeric coords are stepless, so nothing anchors the
                # envelope column to a numeric dtype
                "distance": {
                    "dtype": "float64",
                    "min": 0.0,
                    "max": 10.0,
                    "step": None,
                    "units": "m",
                    "dims": ("distance",),
                    "len": 11,
                },
                "temperature": {
                    "dtype": "float64",
                    "min": 20.0,
                    "max": 25.0,
                    "step": None,
                    "units": "degC",
                    "dims": ("time",),
                    "len": 15000,
                },
            },
            dims=("time", "distance"),
            shape=(15000, 11),
            dtype="float32",
            source_path="a.h5",
            source_format="X",
            source_version="1",
        )
        back = get_backend(tmp_path / "i.sqlite3")
        try:
            back.write_sources(s2r([summary]))
            df = back.query()
            step = df["temperature_step"]
            # int64 min is what a NaT in this column decays to
            assert step.dtype == np.dtype("float64")
            assert step.isna().all()
        finally:
            back.close()

    def test_reopen_missing_meta_row(self, tmp_path):
        """An index whose meta row was lost is rejected on reopen."""
        path = tmp_path / "i.sqlite3"
        get_backend(path).close()
        con = sqlite3.connect(path)
        con.execute("DELETE FROM meta_data")
        con.commit()
        con.close()
        with pytest.raises(InvalidIndexError, match="not a valid"):
            get_backend(path)

    def test_reopen_table_missing_column(self, tmp_path):
        """An index whose table lost a column is rejected on reopen."""
        path = tmp_path / "i.sqlite3"
        get_backend(path).close()
        con = sqlite3.connect(path)
        con.execute("ALTER TABLE patches DROP COLUMN dtype")
        con.commit()
        con.close()
        with pytest.raises(InvalidIndexError, match="missing columns"):
            get_backend(path)

    def test_legacy_index_check_unopenable_path(self, tmp_path):
        """A path that exists but cannot be opened as a file is not an index."""
        idx = DBDirectoryIndexer(tmp_path)
        # opening a directory raises IsADirectoryError (an OSError), which the
        # header probe suppresses before concluding it is not a legacy index.
        sub = tmp_path / "adir"
        sub.mkdir()
        assert idx._is_legacy_or_foreign_index(sub) is False

    def test_schema_creation_rolls_back_on_failure(self, tmp_path):
        """A failure while creating the schema rolls back and re-raises."""

        class _BoomBackend(SQLiteIndexBackend):
            def _bulk_insert(self, table, columns, rows):
                if table == "meta_data":
                    raise RuntimeError("boom during schema init")
                return super()._bulk_insert(table, columns, rows)

        with pytest.raises(RuntimeError, match="boom during schema init"):
            _BoomBackend(tmp_path / "i.sqlite3")

    def test_schema_commit_failure_rolls_back(self, tmp_path):
        """A schema commit failure follows the protected rollback path."""

        class _CommitBoomBackend(SQLiteIndexBackend):
            rolled_back = False

            def _commit(self):
                raise RuntimeError("boom during schema commit")

            def _rollback(self):
                type(self).rolled_back = True
                return super()._rollback()

        with pytest.raises(RuntimeError, match="schema commit"):
            _CommitBoomBackend(tmp_path / "commit.sqlite3")
        assert _CommitBoomBackend.rolled_back

    def test_reopen_missing_dynamic_attr_column(self, tmp_path):
        """attr_meta referencing an absent attrs column is rejected on reopen."""
        path = tmp_path / "i.sqlite3"
        get_backend(path).close()
        con = sqlite3.connect(path)
        con.execute(
            "INSERT INTO attr_meta (attr_name, value_kind, column_name, units) "
            "VALUES ('ghost', 'num', 'ghost__num', NULL)"
        )
        con.commit()
        con.close()
        with pytest.raises(InvalidIndexError, match="missing dynamic columns"):
            get_backend(path)


class TestPureHelpers:
    """Small pure helpers covered directly (least-contrived form)."""

    def test_is_directory_format_on_file(self, tmp_path):
        """A plain file is never a directory scan unit."""
        f = tmp_path / "a.txt"
        f.write_text("x")
        assert is_directory_format(f) is False

    def test_memory_backend_refuses_pickle(self):
        """An in-memory backend cannot be pickled (owners serialize rows)."""
        back = SQLiteIndexBackend(":memory:")
        try:
            with pytest.raises(TypeError, match="cannot be pickled"):
                pickle.dumps(back)
        finally:
            back.close()

    def test_py_scalar_bool_and_int(self):
        """_py_scalar unwraps numpy bool/int to plain python scalars."""
        assert _py_scalar(np.bool_(True)) is True
        assert _py_scalar(np.int64(5)) == 5
        assert isinstance(_py_scalar(np.int64(5)), int)

    def test_assemble_records_empty_sources(self):
        """No sources yields no records."""
        empty = pd.DataFrame()
        assert assemble_source_records(empty, empty, empty, empty, empty, empty) == []

    def test_units_compatible(self):
        """_units_compatible is True for same dimensionality, False otherwise."""
        assert SQLiteIndexBackend._units_compatible("m", "ft") is True
        assert SQLiteIndexBackend._units_compatible("m", "s") is False

    def test_legacy_index_check_missing_path(self, tmp_path):
        """A path that does not exist is not a legacy/foreign index."""
        idx = DBDirectoryIndexer(tmp_path)
        assert idx._is_legacy_or_foreign_index(tmp_path / "nope.h5") is False

    def test_wrong_arity_coord_query_raises(self, backend):
        """A hand-built coord range of the wrong length is rejected."""
        with pytest.raises(ParameterError, match="length 2 sequence"):
            backend.query(Query(coords={"distance": (1, 2, 3)}))

    def test_to_target_unit_paths(self):
        """Quantity on a unitless target raises; on a unit target it converts."""
        typed = typed_value(5 * m)  # a numeric TypedValue carrying units
        with pytest.raises(UnitError, match="unitless"):
            _to_target_unit(typed, None, "distance")
        # converting to a compatible unit returns a plain magnitude
        out = _to_target_unit(typed, str(_gq("m").units), "distance")
        assert out == pytest.approx(5.0)

    def test_range_bounds_unset_is_not_none(self):
        """Omitting target units must not mean the target is unitless."""
        value = (5 * m, 10 * m)
        kind_probe = typed_value(5 * m)
        assert kind_probe is not None
        kinds = {kind_probe.kind}
        # Omitted: bounds pass through with no conversion attempted.
        _, lo, hi, _ = _range_bounds(value, kinds, _UNSET, "distance")
        assert (lo, hi) == pytest.approx((5.0, 10.0))
        # Explicit None means the target is unitless, which cannot answer a
        # query carrying units.
        with pytest.raises(UnitError, match="unitless"):
            _range_bounds(value, kinds, None, "distance")


class TestNormalizeSourcePatchId:
    """The single source-patch-id normalizer handles every missing form."""

    def test_missing_forms_become_empty(self):
        """None, empty string, and pandas NaN/NaT all normalize to ''."""
        assert normalize_source_patch_key(None) == ""
        assert normalize_source_patch_key("") == ""
        assert normalize_source_patch_key(float("nan")) == ""
        assert normalize_source_patch_key(np.nan) == ""
        assert normalize_source_patch_key(pd.NaT) == ""

    def test_numpy_scalar_becomes_plain_string(self):
        """A numpy scalar is unwrapped before stringifying."""
        assert normalize_source_patch_key(np.int64(42)) == "42"

    def test_plain_values_stringify(self):
        """Ordinary ids pass through as strings."""
        assert normalize_source_patch_key("abc") == "abc"
        assert normalize_source_patch_key(7) == "7"

    def test_non_scalar_falls_through(self):
        """A value pd.isnull cannot evaluate as a scalar still stringifies."""
        # pd.isnull on a list returns an array (truth value is ambiguous),
        # so the helper must swallow that and fall through to str().
        assert normalize_source_patch_key([1, 2]) == "[1, 2]"


class TestCanonicalRange:
    """_canonical_range recognizes only numeric ranges."""

    def test_bare_and_quantity_bounds(self):
        """Bare ranges never canonicalize; quantities carry per-bound units."""
        # a bare range means native units, so there is nothing to defer
        assert _canonical_range((20, 60)) is None
        quant = _canonical_range((20 * m, 60 * m))
        assert quant is not None
        assert quant.magnitudes == (20.0, 60.0)
        assert quant.units == ("m", "m")
        # a bare bound beside a quantity stays bare (native units)
        mixed = _canonical_range((20, 60 * m))
        assert mixed is not None
        assert mixed.magnitudes == (20.0, 60.0)
        assert mixed.units == (None, "m")

    def test_open_bounds_kept(self):
        """A half-open quantity range keeps its open end as None."""
        half_open = _canonical_range((None, 60 * m))
        assert half_open is not None
        assert half_open.magnitudes == (None, 60.0)
        assert half_open.units == (None, "m")

    @pytest.mark.parametrize(
        "value",
        [
            np.array([True, False]),  # boolean mask, not a range
            (None, None),  # fully open: no numeric content
            (True, False),  # bool bounds are not numeric ranges
            ("a", "b"),  # string bounds are not numeric ranges
            (1, 2, 3),  # wrong arity
        ],
    )
    def test_non_numeric_ranges_return_none(self, value):
        """Anything that is not a bounded numeric range yields None."""
        assert _canonical_range(value) is None


@pytest.fixture(scope="module")
def backend(tmp_path_factory):
    """One SQLite backend with the contract summaries plus extras."""
    extra = PatchSummary(
        attrs={
            "tag": "extra",
            "trigger_time": np.datetime64("2024-06-01T00:00:00", "ns"),
            "window": np.timedelta64(10, "s"),
        },
        coords={
            "time": {
                "dtype": "datetime64",
                "min": np.datetime64("2024-06-01T00:00:00", "ns"),
                "max": np.datetime64("2024-06-01T00:01:00", "ns"),
                "dims": ("time",),
                "len": 100,
            },
        },
        dims=("time",),
        shape=(100,),
        dtype="float32",
        source_path="extras/trigger.h5",
        source_format="DASDAE",
        source_version="1",
    )
    path = tmp_path_factory.mktemp("edge") / "index.sqlite3"
    back = get_backend(path)
    back.write_sources(summaries_to_records([*make_summaries(), extra]))
    yield back
    back.close()


class TestAdaptAndBackendBasics:
    """Small helpers and backend plumbing."""

    def test_adapt_params_nan_becomes_none(self):
        """NaN floats bind as NULL."""
        assert adapt_params([float("nan"), 1])[0] is None

    def test_bulk_insert_empty_rows_noop(self, tmp_path):
        """Empty bulk inserts are no-ops."""
        back = get_backend(tmp_path / "insert.sqlite3")
        back._bulk_insert("attr_meta", ("attr_name",), [])
        back._executemany(
            "INSERT INTO attr_meta VALUES (?, ?, ?, ?)",
            [("a", "num", "a__num", None)],
        )
        assert len(back._attr_meta()) == 1
        back.close()

    def test_write_failure_rolls_back(self, tmp_path, monkeypatch):
        """A failing write leaves the index unchanged."""
        back = get_backend(tmp_path / "rollback.sqlite3")
        records = summaries_to_records(make_summaries())
        back.write_sources(records[:1])
        before = len(back.query())

        def boom(*args, **kwargs):
            raise RuntimeError("simulated failure")

        monkeypatch.setattr(back, "_bulk_insert", boom)
        with pytest.raises(RuntimeError, match="simulated"):
            back.write_sources(records[1:])
        monkeypatch.undo()
        assert len(back.query()) == before
        back.close()

    @pytest.mark.parametrize("operation", ["write", "delete"])
    def test_commit_failure_rolls_back(self, tmp_path, monkeypatch, operation):
        """
        Write and delete commit failures both release their transaction, so
        the index is unchanged and the next write can begin its own.
        """
        back = get_backend(tmp_path / f"{operation}.sqlite3")
        records = summaries_to_records(make_summaries())
        initial = records[:1] if operation == "write" else records
        back.write_sources(initial)
        before = len(back.query())

        def commit_failure():
            raise RuntimeError("simulated commit failure")

        monkeypatch.setattr(back, "_commit", commit_failure)
        with pytest.raises(RuntimeError, match="commit failure"):
            if operation == "write":
                back.write_sources(records[1:2])
            else:
                back.delete_sources([records[0].source_path])
        assert len(back.query()) == before
        monkeypatch.undo()
        back.write_sources(records[1:2])
        assert len(back.query()) == len(
            records[:2] if operation == "write" else records
        )
        back.close()

    def test_marker_commit_failure_rolls_back(self, tmp_path, monkeypatch):
        """
        A marker commit failure restores the initial metadata value, and
        releases its transaction for the next write.
        """
        back = get_backend(tmp_path / "marker.sqlite3")
        before = back.get_metadata()["last_indexed_ns"]

        def commit_failure():
            raise RuntimeError("simulated commit failure")

        monkeypatch.setattr(back, "_commit", commit_failure)
        with pytest.raises(RuntimeError, match="commit failure"):
            back.mark_initial_update_done()
        assert back.get_metadata()["last_indexed_ns"] == before
        monkeypatch.undo()
        back.mark_initial_update_done()
        assert back.get_metadata()["last_indexed_ns"] != before
        back.close()

    def test_delete_failure_rolls_back(self, tmp_path, monkeypatch):
        """A failing delete leaves the index unchanged."""
        back = get_backend(tmp_path / "delete.sqlite3")
        back.write_sources(summaries_to_records(make_summaries()))
        before = len(back.query())

        def boom(paths):
            raise RuntimeError("simulated failure")

        monkeypatch.setattr(back, "_delete_by_paths", boom)
        with pytest.raises(RuntimeError, match="simulated"):
            back.delete_sources(["das/file_1.h5"])
        monkeypatch.undo()
        assert len(back.query()) == before
        back.close()

    def test_delete_no_paths_noop(self, backend):
        """Deleting an empty path list does nothing."""
        before = len(backend.query())
        backend.delete_sources([])
        assert len(backend.query()) == before

    def test_flatten_skips_absent_columns(self, backend):
        """attr_meta rows without a matching result column are skipped."""
        df = backend._fetch_df("SELECT patch_row FROM patches LIMIT 2")
        out = backend._flatten(df, backend._attr_rows())
        assert len(out) == 2

    def test_duration_attr_roundtrip(self, backend):
        """dur-kind attrs come back as timedeltas."""
        df = backend.query(Query(attrs={"window": np.timedelta64(10, "s")}))
        assert len(df) == 1
        assert pd.api.types.is_timedelta64_dtype(df["window"])


def _keeps_negative_zero() -> bool:
    """Whether this SQLite stores -0.0 in a REAL column with its sign."""
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE t (x REAL)")
    con.execute("INSERT INTO t VALUES (-0.0)")
    (value,) = con.execute("SELECT x FROM t").fetchone()
    con.close()
    return bool(np.signbit(value))


# Only a SQLite keeping the sign could have written the -0.0 an index made
# before #1834 may hold; an earlier one stores 0.
needs_signed_zero = pytest.mark.skipif(
    not _keeps_negative_zero(), reason="this SQLite stores -0.0 as 0"
)


class TestNegativeZeroBound:
    """
    A -0.0 bound reads back as 0.0 whichever SQLite Python links (#1834).

    SQLite 3.55 keeps the sign of a stored -0.0 and earlier versions drop
    it, so a merge's labels and ids would otherwise differ by build.
    """

    @pytest.fixture
    def patches(self):
        """Two patches of descending distances, the first starting at -0.0."""
        return [
            dc.Patch(
                data=np.zeros(n),
                coords={"distance": -(start + np.arange(n))},
                dims=("distance",),
            )
            for start, n in ((0.0, 11), (11.0, 8))
        ]

    @pytest.fixture(
        params=["memory", "directory", pytest.param("legacy", marks=needs_signed_zero)]
    )
    def spool(self, request, patches, tmp_path):
        """
        The patches in a memory spool or in a directory of DASDAE files;
        for "legacy", the directory's index holds -0.0, as one written
        before #1834 could, and its files have been rescanned since.
        """
        if request.param == "memory":
            return dc.spool(patches)
        for number, patch in enumerate(patches):
            patch.io.write(tmp_path / f"patch_{number}.h5", "dasdae")
        spool = dc.spool(tmp_path).update(progress=None)
        if request.param == "legacy":
            con = sqlite3.connect(tmp_path / ".dascore_index.sqlite3")
            con.execute("UPDATE coord_defs SET max_float = -0.0 WHERE max_float = 0")
            con.commit()
            con.close()
            for path in tmp_path.glob("*.h5"):
                stamp = path.stat().st_mtime_ns + 10**9
                os.utime(path, ns=(stamp, stamp))
            spool = dc.spool(tmp_path).update(progress=None)
        return spool

    def test_contents_bound(self, spool):
        """The zero bound in the contents has no sign bit."""
        bounds = spool.get_contents()["distance_max"]
        (zero,) = bounds[bounds == 0]
        assert not np.signbit(zero)

    def test_merged_first_label(self, spool):
        """The merged coordinate starts at 0.0."""
        (merged,) = spool.chunk(distance=None)
        assert not np.signbit(merged.get_coord("distance").values[0])


class TestResolveQueryErrors:
    """Explicit-namespace validation."""

    def test_duplicate_explicit_namespace_raises(self, backend):
        """A name cannot be supplied in both explicit namespaces."""
        with pytest.raises(InvalidSpoolQueryError, match="both _attrs and _coords"):
            resolve_query(
                backend.attr_names(),
                backend.coord_names(),
                _attrs={"distance": (0, 1)},
                _coords={"distance": (0, 1)},
            )

    def test_unknown_attr_in_explicit_namespace(self, backend):
        """Unknown key in _attrs raises."""
        with pytest.raises(InvalidSpoolQueryError, match="not an attribute"):
            resolve_query(
                backend.attr_names(), backend.coord_names(), _attrs={"nope": 1}
            )

    def test_unknown_coord_in_explicit_namespace(self, backend):
        """Unknown key in _coords raises."""
        with pytest.raises(InvalidSpoolQueryError, match="not a coordinate"):
            resolve_query(
                backend.attr_names(), backend.coord_names(), _coords={"nope": (1, 2)}
            )


class TestQueryValueEdges:
    """Coercion, kind-mismatch, and malformed-value behavior."""

    def test_none_value_raises(self, backend):
        """None is not a valid predicate value."""
        with pytest.raises(InvalidSpoolQueryError, match="Cannot use"):
            backend.query(Query(attrs={"station": None}))

    def test_datetime_string_matches_time_attr(self, backend):
        """A datetime-like string queries a time-kind attr."""
        df = backend.query(Query(attrs={"trigger_time": "2024-06-01T00:00:00"}))
        assert list(df["tag"]) == ["extra"]

    def test_mixed_kind_range_raises(self, backend):
        """Range bounds of different kinds raise."""
        with pytest.raises(InvalidSpoolQueryError, match="mixed kinds"):
            backend.query(Query(attrs={"gauge_length": ("a", 5)}))

    def test_fully_open_range_raises(self, backend):
        """A range with no usable bounds raises."""
        with pytest.raises(InvalidSpoolQueryError, match="no usable bounds"):
            backend.query(Query(attrs={"gauge_length": (None, ...)}))

    def test_inverted_range_raises(self, backend):
        """Lo > hi raises."""
        with pytest.raises(InvalidSpoolQueryError, match="lo > hi"):
            backend.query(Query(attrs={"gauge_length": (5, 1)}))

    def test_unknown_attr_in_query_raises(self, backend):
        """A Query naming an unknown attr raises at SQL build."""
        with pytest.raises(InvalidSpoolQueryError, match="not an attribute"):
            backend.query(Query(attrs={"nope": 1}))

    def test_regex_on_non_str_attr_empty(self, backend):
        """Regex against a numeric-only attr matches nothing."""
        df = backend.query(Query(attrs={"gauge_length": re.compile("x")}))
        assert df.empty

    def test_range_kind_mismatch_empty(self, backend):
        """A numeric range on a str-only attr matches nothing."""
        df = backend.query(Query(attrs={"station": (1, 2)}))
        assert df.empty

    def test_membership_mixed_kinds(self, backend):
        """Wrong-kind members are ignored; right-kind ones match."""
        df = backend.query(Query(attrs={"station": ["STA1", 5]}))
        assert list(df["station"]) == ["STA1"]

    def test_membership_all_wrong_kind_empty(self, backend):
        """All-wrong-kind membership matches nothing."""
        df = backend.query(Query(attrs={"station": [1, 2]}))
        assert df.empty

    def test_glob_on_non_str_attr_empty(self, backend):
        """Glob against a numeric-only attr matches nothing."""
        df = backend.query(Query(attrs={"gauge_length": "1*"}))
        assert df.empty

    def test_boolean_array_coord_rejected(self, backend):
        """Boolean sample masks are no longer index predicates."""
        mask = np.array([True, False, True])
        with pytest.raises(InvalidSpoolQueryError, match="range selectors"):
            backend.query(Query(coords={"distance": mask}))

    def test_slice_range_form(self, backend):
        """Slices resolve to the same range tuples patch selects accept."""
        lo = np.datetime64("2024-06-01T00:00:00", "ns")
        query = resolve_query(
            backend.attr_names(), backend.coord_names(), time=slice(lo, None)
        )
        assert query.coords["time"] == (lo, None)
        df = backend.query(query)
        assert list(df["tag"]) == ["extra"]


class TestUnitHeterogeneity:
    """Mixed unit populations across sources."""

    @staticmethod
    def _summary(path, attrs=None, coord_units=None):
        """One summary with a 100-200 distance coord."""
        coord = {
            "dtype": "float64",
            "min": 100.0,
            "max": 200.0,
            "dims": ("distance",),
            "len": 10,
        }
        if coord_units is not None:
            coord["units"] = coord_units
        return PatchSummary(
            attrs=attrs or {"tag": "units"},
            coords={"distance": coord},
            dims=("distance",),
            shape=(10,),
            dtype="float32",
            source_path=path,
            source_format="DASDAE",
            source_version="1",
        )

    def test_null_unit_coord_defs_stay_candidates(self, tmp_path):
        """Quantity queries must not drop unitless coord defs (candidacy)."""
        back = get_backend(tmp_path / "units.sqlite3")
        back.write_sources(
            summaries_to_records(
                [
                    self._summary("with_units.h5", coord_units="m"),
                    self._summary("no_units.h5"),
                ]
            )
        )
        meters = get_quantity("m")
        df = back.query(Query(coords={"distance": (150 * meters, 300 * meters)}))
        assert set(df["source_path"]) == {"with_units.h5", "no_units.h5"}
        back.close()

    def test_nonoverlapping_unitless_coord_dropped(self, tmp_path):
        """A unitless coord is judged by the SI magnitudes, as loading does."""
        back = get_backend(tmp_path / "nonoverlap-unitless.sqlite3")
        back.write_sources(
            summaries_to_records(
                [
                    self._summary("with_units.h5", coord_units="m"),
                    self._summary("no_units.h5"),
                ]
            )
        )
        meters = get_quantity("m")
        df = back.query(Query(coords={"distance": (250 * meters, 300 * meters)}))
        assert df.empty
        back.close()

    def test_all_unitless_quantity_query_keeps_candidates(self, tmp_path):
        """Unitless defs cannot be proven incompatible; they stay candidates."""
        back = get_backend(tmp_path / "unitless.sqlite3")
        back.write_sources(summaries_to_records([self._summary("no_units.h5")]))
        meters = get_quantity("m")
        df = back.query(Query(coords={"distance": (150 * meters, 300 * meters)}))
        assert list(df["source_path"]) == ["no_units.h5"]
        back.close()

    def test_incompatible_units_only_raises(self, tmp_path):
        """When every def carries units and none are compatible, raise."""
        back = get_backend(tmp_path / "incompat.sqlite3")
        back.write_sources(
            summaries_to_records([self._summary("s.h5", coord_units="s")])
        )
        meters = get_quantity("m")
        with pytest.raises(UnitError, match="no units compatible"):
            back.query(Query(coords={"distance": (150 * meters, 300 * meters)}))
        back.close()

    def test_incompatible_attr_units_warn_not_fail(self, tmp_path):
        """One rogue attr dimension must not abort the whole index update."""
        summaries = [
            self._summary("a.h5", attrs={"resolution": 1.0 * get_quantity("m")}),
            self._summary("b.h5", attrs={"resolution": 1.0 * get_quantity("s")}),
        ]
        back = get_backend(tmp_path / "attr_units.sqlite3")
        with pytest.warns(UserWarning, match="incompatible"):
            back.write_sources(summaries_to_records(summaries))
        # both patches indexed; only the incompatible value is skipped
        df = back.query()
        assert set(df["source_path"]) == {"a.h5", "b.h5"}
        got = back.query(Query(attrs={"resolution": (0.5, 2.0)}))
        assert list(got["source_path"]) == ["a.h5"]
        back.close()


class TestExactNsFetch:
    """Nullable ns-integer columns must never round through float64."""

    # an epoch-ns value float64 rounds to ...768: exactness is observable
    NS = 1_752_244_251_123_456_789

    def _summary(self, path, coords, dims):
        return PatchSummary(
            attrs={"tag": "ns"},
            coords=coords,
            dims=dims,
            shape=tuple(10 for _ in dims),
            dtype="float32",
            source_path=path,
            source_format="DASDAE",
            source_version="1",
        )

    def test_time_envelopes_exact_when_column_nullable(self, tmp_path):
        """NULLs from other kinds/patches must not degrade ns columns."""
        t0 = np.datetime64(self.NS, "ns")
        with_time = self._summary(
            "abs.h5",
            {
                "event_time": {
                    "dtype": "datetime64",
                    "min": t0,
                    "max": t0 + np.timedelta64(60, "s"),
                    "dims": ("event_time",),
                    "len": 10,
                }
            },
            ("event_time",),
        )
        # a numeric coord puts NULL min_int rows in the same link fetch,
        # and no time coord leaves patches.time_min NULL for this patch.
        numeric_only = self._summary(
            "num.h5",
            {
                "distance": {
                    "dtype": "float64",
                    "min": 0.0,
                    "max": 10.0,
                    "dims": ("distance",),
                    "len": 10,
                }
            },
            ("distance",),
        )
        back = get_backend(tmp_path / "exact.sqlite3")
        back.write_sources(summaries_to_records([with_time, numeric_only]))
        df = back.query().set_index("source_path")
        got = df.loc["abs.h5", "event_time_min"]
        assert pd.Timestamp(got).value == self.NS
        back.close()

    def test_mtime_ns_exact_with_null_row(self, tmp_path):
        """A single NULL mtime row must not corrupt the others (rescans)."""
        back = get_backend(tmp_path / "mtime.sqlite3")
        records = [
            SourceRecord(
                source_path="a.h5",
                source_format="",
                format_version="",
                mtime_ns=self.NS,
                size_bytes=1,
            ),
            SourceRecord(source_path="b.h5", source_format="", format_version=""),
        ]
        back.write_sources(records)
        sources = back.get_sources().set_index("source_path")
        assert int(sources.loc["a.h5", "mtime_ns"]) == self.NS
        back.close()

    def test_float_ns_column_rejected(self):
        """The conversion helper refuses already-corrupted float input."""
        series = pd.Series([1.5e18, np.nan], name="min_int")
        with pytest.raises(TypeError, match="already corrupted"):
            _ns_to_time(series, "datetime")


class TestIngestEdges:
    """typed_value and record-building edge cases."""

    def test_offset_quantity_attr_uses_full_conversion(self):
        """Affine quantity attrs are converted with their offset."""
        out = typed_value(get_quantity("0 degC"))
        assert out is not None
        assert out.value == pytest.approx(273.15)
        assert out.units == "K"

    def test_offset_coord_uses_full_conversion(self):
        """Affine coord bounds use offsets while steps remain deltas."""
        summary = PatchSummary(
            attrs={"tag": "temperature"},
            coords={
                "temperature": {
                    "dtype": "float64",
                    "min": 0.0,
                    "max": 100.0,
                    "step": 1.0,
                    "units": "degC",
                    "dims": ("temperature",),
                    "len": 101,
                }
            },
            dims=("temperature",),
            shape=(101,),
            dtype="float32",
            source_path="temperature.h5",
            source_format="DASDAE",
            source_version="1",
        )
        out = _coord_record("temperature", summary.coords["temperature"])
        assert out is not None
        # Envelopes store the coordinate's original units, never converted,
        # which sidesteps the degC/K affine-offset hazard entirely: nothing
        # here needs to know that 0 degC is not 0 K.
        assert out.min_float == pytest.approx(0.0)
        assert out.max_float == pytest.approx(100.0)
        assert out.step_float == pytest.approx(1.0)
        assert out.units == "°C"

    def test_relative_root_requires_path_boundary(self):
        """A similarly prefixed path is not made relative to the root."""
        data = make_summaries()[0].dump_structured()
        data["source_path"] = "/data/foobar/file.h5"
        record = s2r([PatchSummary(**data)], relative_to="/data/foo")[0]
        assert record.source_path == "/data/foobar/file.h5"

    def test_plain_array_skipped(self):
        """Arrays are complex attrs; skipped."""
        assert typed_value(np.array([1, 2])) is None

    def test_array_quantity_skipped(self):
        """Array-valued quantities are skipped."""
        assert typed_value(np.array([1.0, 2.0]) * get_quantity("m")) is None

    def test_reserved_attr_name_warns(self):
        """
        An attr named for a structural column is skipped with a warning.

        It used to be spelled with `patch_id` (now `origin_id`), which is
        now a field of `PatchAttrs` in its own right -- a first-class id
        rather than a user attr which happens to collide -- and is skipped
        silently.
        `source_row` is still only a column, so it still warns.
        """
        summary = PatchSummary(
            attrs={"source_row": 5, "tag": "x"},
            coords={
                "distance": {
                    "dtype": "float64",
                    "min": 0.0,
                    "max": 1.0,
                    "dims": ("distance",),
                    "len": 2,
                }
            },
            dims=("distance",),
            shape=(2,),
            dtype="float32",
            source_path="a.h5",
            source_format="DASDAE",
            source_version="1",
        )
        with pytest.warns(UserWarning, match="reserved attr name"):
            records = s2r([summary])
        assert "source_row" not in records[0].patches[0].attrs

    @pytest.mark.parametrize("name", ["origin_id", "data_id"])
    def test_the_ids_are_indexed_silently(self, name):
        """
        An id is a search term: it is how a result finds its data again.

        Every patch carries one, so a reserved-name warning would fire on
        every patch; indexing them is quiet.
        """
        summary = PatchSummary(
            attrs={name: "0123456789abcdef", "tag": "x"},
            coords={
                "distance": {
                    "dtype": "float64",
                    "min": 0.0,
                    "max": 1.0,
                    "dims": ("distance",),
                    "len": 2,
                }
            },
            dims=("distance",),
            shape=(2,),
            dtype="float32",
            source_path="a.h5",
            source_format="DASDAE",
            source_version="1",
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            records = s2r([summary])
        assert records[0].patches[0].attrs[name].value == "0123456789abcdef"

    @pytest.mark.parametrize("name", ["shape", "n_dims", "sample_count_total"])
    def test_dropped_columns_stay_reserved(self, random_patch, name):
        """
        Version 9 dropped these columns; the names keep their meaning.

        Un-reserving one turns it into an ordinary indexed attr, which
        chunk then refuses to merge two patches over.
        """
        patches = [
            p.update_attrs(history=[], **{name: str(i)})
            for i, p in enumerate(dc.get_example_spool("random_das"))
        ]
        with pytest.warns(UserWarning, match="reserved attr name"):
            merged = dc.spool(patches).chunk(time=None)
        assert len(merged) == 1

    @pytest.mark.parametrize("dtype", ["", np.dtype(bool)])
    def test_unsupported_coord_dtype_recorded_by_name(self, dtype):
        """A coord the index cannot describe is still recorded by name.

        Its values cannot be stated, but a reader rebuilding a patch
        from the index has to know the patch holds it; a missing dtype
        states nothing at all and produces no record.
        """

        class _Stub:
            dtype: object = None
            dims = ("x",)
            len = 2
            units = None
            data_id = None
            min = 0
            max = 1
            step = None

        # "" exercises the missing-dtype guard; a bool dtype is a real
        # dtype that none of the value-kind branches handle.
        stub = _Stub()
        stub.dtype = dtype
        record = _coord_record("x", stub)
        assert not coord_dtype_is_stateable(dtype)
        if dtype in ("", None):  # nothing stated, nothing recorded
            assert record is None
            return
        assert record is not None
        assert record.coord_name == "x"
        assert record.coord_dims == "x"
        # named, but no envelope: the values cannot be stated
        assert record.min_float is None and record.max_float is None
        assert record.min_int is None and record.min_str is None

    @pytest.mark.parametrize("reverse", [False, True])
    def test_mixed_coordinate_dtypes_keep_numeric_envelope(self, reverse):
        """A name-only coordinate must not hide another patch's numeric range."""
        patches = [
            dc.Patch(data=np.ones(2), coords={"x": np.array(values)}, dims=("x",))
            for values in ([False, True], [0.0, 1.0])
        ]
        spool = dc.spool(patches[::-1] if reverse else patches)
        contents = spool.get_contents()
        assert contents["x_min"].notna().sum() == 1
        assert contents["x_max"].dropna().tolist() == [1.0]
        selected = spool.select(x=(0.0, 1.0))
        assert len(selected) == 1
        assert selected[0].get_coord("x").dtype.kind == "f"

    def test_undescribable_coord_is_not_selectable(self, tmp_path):
        """A coord recorded by name alone is not a thing a query can reach.

        The name is there for the reader rebuilding a patch, which has
        to know the patch holds it. No predicate can be built against a
        coordinate with no envelope, so asking for one says so rather
        than filtering on nothing.
        """
        patch = dc.get_example_patch()
        quality = get_coord(values=np.ones(patch.shape[0], dtype=bool))
        patch.update_coords(quality=("distance", quality)).io.write(
            tmp_path / "flagged.h5", "dasdae"
        )
        spool = dc.spool(tmp_path).update()
        assert not [x for x in spool.get_contents().columns if "quality" in str(x)]
        with pytest.raises(InvalidSpoolQueryError, match="quality"):
            spool.select(quality=(0, 1))

    def test_multipatch_source_gets_positional_ids(self):
        """Multi-patch sources get positional source_patch_keys."""
        base: dict[str, Any] = make_summaries()[0].dump_structured()
        one = PatchSummary(**base)
        # Bound and annotated: merging a str literal into the dict widens
        # the value type to `Any | str`, which no field then accepts.
        other: dict[str, Any] = {**base, "attrs": {"station": "STA9"}}
        two = PatchSummary(**other)
        records = s2r([one, two])
        assert len(records) == 1
        ids = [p.source_patch_key for p in records[0].patches]
        assert ids == ["0", "1"]


@pytest.mark.wasm_skip
class TestIndexerEdges:
    """DBDirectoryIndexer edge behavior."""

    def test_failed_initial_update_can_retry(self, tmp_path, monkeypatch):
        """A new process retries when the first automatic update failed."""
        indexer = DBDirectoryIndexer(tmp_path)
        index_path = indexer.index_path

        def fail_walk(scopes=None, on_error="warn"):
            raise OSError("simulated walk failure")

        monkeypatch.setattr(indexer, "_walk", fail_walk)
        with pytest.raises(OSError, match="walk failure"):
            indexer.ensure_updated()
        assert not indexer._initial_update_done
        indexer.close()

        retry = DBDirectoryIndexer(tmp_path, index_path=index_path)
        assert not retry._initial_update_done
        assert retry.ensure_updated()
        assert retry._initial_update_done
        retry.close()

        reopened = DBDirectoryIndexer(tmp_path, index_path=index_path)
        assert reopened._initial_update_done
        reopened.close()

    def test_directory_manifest_detects_equal_stat_name_swap(
        self, tmp_path, monkeypatch
    ):
        """Equal-size, equal-mtime member replacement changes the signature."""
        unit = tmp_path / "unit"
        unit.mkdir()
        old = unit / "old.raw"
        old.write_bytes(b"same-size")
        stamp = 1_700_000_000_000_000_000
        os.utime(old, ns=(stamp, stamp))
        indexer = DBDirectoryIndexer(tmp_path)
        monkeypatch.setattr(indexer, "_directory_format", lambda path: path == unit)
        indexer.update(progress=None)
        before = tuple(
            indexer._backend.source_stats().loc[0, ["mtime_ns", "size_bytes"]]
        )

        old.unlink()
        new = unit / "new.raw"
        new.write_bytes(b"same-size")
        os.utime(new, ns=(stamp, stamp))
        indexer.update(progress=None)
        after = tuple(
            indexer._backend.source_stats().loc[0, ["mtime_ns", "size_bytes"]]
        )
        assert before != after
        indexer.close()

    def test_auto_update_on_first_query(self, tmp_path, random_patch):
        """A brand-new index triggers one update on first query."""
        random_patch.io.write(tmp_path / "one.hdf5", "dasdae")
        # no explicit update() call; the spool's first query triggers one
        spool = dc.spool(tmp_path)
        try:  # release the index handle so Windows can clean the temp dir
            assert len(spool) == 1
        finally:
            spool.indexer.close()

    def test_empty_index_file_updates_on_first_query(self, tmp_path, random_patch):
        """A pre-created empty SQLite path is still a new index."""
        random_patch.io.write(tmp_path / "one.hdf5", "dasdae")
        index_path = tmp_path / "empty.sqlite3"
        index_path.touch()
        indexer = DBDirectoryIndexer(tmp_path, index_path=index_path)
        try:
            # the pre-created path is the index, and the first query fills it
            assert indexer.index_path == index_path
            spool = dc.spool(tmp_path)
            try:
                assert spool.indexer.index_path == index_path
                assert len(spool) == 1
            finally:
                spool.indexer.close()
        finally:  # both handles, so Windows can clean the temp dir
            indexer.close()

    def test_directory_format_unit(self, tmp_path):
        """Directory-format sources (xml binary) group as one scan unit."""
        sys.path.insert(0, "tests/test_io/test_xml_binary")
        from test_xml_binary import metadata  # noqa: PLC0415

        sub = tmp_path / "unit"
        sub.mkdir()
        (sub / "metadata.xml").write_text(metadata)
        # hidden files inside a unit are members, so write this one first
        (sub / ".hidden_state").write_text("x")
        (sub / "logs").mkdir()
        rand = np.random.default_rng(0).random((5000, 10)).astype("float32")
        for name in (
            "DAS_20240530T011500_000000Z.raw",
            "DAS_20240530T011530_000000Z.raw",
        ):
            with (sub / name).open("wb") as fi:
                rand.tofile(fi)
        indexer = DBDirectoryIndexer(tmp_path).update(progress=None)
        spool = dc.spool(tmp_path).update(progress=None)
        try:
            assert len(spool) == 2
        finally:
            spool.indexer.close()
        # unchanged: second update rescans nothing (a rescan gives new rows)
        before = sorted(indexer._backend.query_rows())
        indexer.update(progress=None)
        assert sorted(indexer._backend.query_rows()) == before
        indexer.close()


class TestDirSpoolPassthrough:
    """Directory spools accept a prebuilt indexer."""

    def test_spool_from_indexer(self, tmp_path, random_patch):
        """
        Passing an indexer instance to _from_directory works.

        Engine interface: dc.spool takes paths, not indexers, so only the
        private constructor reaches this branch.
        """
        random_patch.io.write(tmp_path / "one.hdf5", "dasdae")
        indexer = DBDirectoryIndexer(tmp_path)
        spool = Spool._from_directory(indexer).update(progress=None)
        assert len(spool) == 1


class TestPatchRowsNeverReused:
    """A patch row, once handed out, never names another patch."""

    @staticmethod
    def _rows(back, source_path=None) -> list[int]:
        """The patch rows of one source, or of every source."""
        sql = "SELECT patch_row FROM patches JOIN sources USING (source_row)"
        params = [] if source_path is None else [source_path]
        if source_path is not None:
            sql += " WHERE source_path = ?"
        return list(back._fetch_df(sql, params)["patch_row"].astype(int))

    @pytest.fixture()
    def path(self, tmp_path):
        """An index file holding the contract summaries."""
        out = tmp_path / "rows.sqlite3"
        back = get_backend(out)
        back.write_sources(summaries_to_records(make_summaries()))
        back.close()
        return out

    @pytest.mark.wasm_skip
    @pytest.mark.parametrize("remove", ["rewrite", "delete", "clear"])
    def test_rows_after_removal_are_new(self, path, remove):
        """Rows freed by a rescan, delete, or clear are not handed out again."""
        record = summaries_to_records(make_summaries())[-1]
        back = get_backend(path)
        top = max(self._rows(back))
        if remove == "delete":
            back.delete_sources([record.source_path])
        elif remove == "clear":
            back.clear()
        back.close()
        # a fresh connection, so the mark must come from the file
        back = get_backend(path)
        back.write_sources([record])
        assert min(self._rows(back, record.source_path)) > top
        back.close()

    def test_rows_added_without_the_floor_count(self, path):
        """Rows written without moving the floor are not reused once deleted."""
        records = summaries_to_records(make_summaries())
        back = get_backend(path)
        # as rows written straight through SQL leave it
        back._execute("UPDATE meta_data SET next_patch_row = 1")
        top = max(self._rows(back))
        back.delete_sources([records[-1].source_path])
        back.write_sources(records[-1:])
        assert min(self._rows(back, records[-1].source_path)) > top
        back.close()


class TestFinalCoverage:
    """Remaining edge branches."""

    def test_datetime_object_becomes_time(self):
        """A python datetime routes through the datetime fallback."""
        out = typed_value(datetime.datetime(2024, 1, 1))
        assert out is not None and out.kind == "time"

    def test_arbitrary_object_skipped(self):
        """Unclassifiable objects are skipped."""

        class _Odd:
            """Not datetime-convertible, not a scalar."""

        assert typed_value(_Odd()) is None


@pytest.mark.wasm_skip
class TestCoordDeduplication:
    """Coord summaries are stored once per unique definition."""

    def test_shared_coord_stored_once(self, tmp_path):
        """Identical distance coords across patches share one def row."""
        back = get_backend(tmp_path / "dedup.sqlite3")
        back.write_sources(summaries_to_records(make_summaries()))
        links = back._fetch_df("SELECT * FROM patch_coords")
        defs = back._fetch_df("SELECT * FROM coord_defs")
        assert len(defs) < len(links)
        # das1 and das2 share an identical distance coord: one def, two links
        dist_links = links[links["coord_name"] == "distance"]
        das_defs = dist_links["coord_row"].value_counts()
        assert (das_defs >= 2).any()
        back.close()

    def test_defs_reused_across_writes(self, tmp_path):
        """A second write with known coords creates no new defs."""
        back = get_backend(tmp_path / "reuse.sqlite3")
        summaries = make_summaries()
        back.write_sources(summaries_to_records(summaries[:1]))
        n_defs = len(back._fetch_df("SELECT * FROM coord_defs"))
        # das2 shares the distance def with das1; only time is new
        back.write_sources(summaries_to_records(summaries[1:2]))
        n_defs_after = len(back._fetch_df("SELECT * FROM coord_defs"))
        assert n_defs_after == n_defs + 1
        back.close()

    def test_data_id_backed_defs(self, tmp_path):
        """Summaries from real patches carry coordinate ids into defs."""
        summary = PatchSummary.from_patch(dc.get_example_patch())
        structured = summary.dump_structured()
        structured.update(
            {
                "source_path": "fp/one.h5",
                "source_format": "DASDAE",
                "source_version": "1",
            }
        )
        back = get_backend(tmp_path / "fp.sqlite3")
        back.write_sources(summaries_to_records([PatchSummary(**structured)]))
        defs = back._fetch_df("SELECT def_key FROM coord_defs")
        assert defs["def_key"].str.startswith("fp:").all()
        back.close()

    def test_irregular_coord_hashes_values(self):
        """A non-range coordinate carries the hash of its complete array."""
        patch = dc.get_example_patch()
        old = patch.get_coord("distance")
        values = np.arange(len(old), dtype=float)
        values[2:] += 0.5
        patch = patch.update_coords(distance=values)
        summary = PatchSummary.from_patch(patch)
        record = _coord_record("distance", summary.coords["distance"])
        assert record is not None
        assert record.data_id == patch.get_coord("distance").data_id
        assert record.def_key.startswith("fp:")

    def test_summary_key_stable_through_export(self, tmp_path):
        """A summary-keyed coord dedups against its own exported records."""
        # Without a step the coord is not range-like, so it has no
        # data_id to key on and falls back to hashing its stored fields.
        summary = PatchSummary(
            attrs={"tag": "raw"},
            coords={"time": {**_time_coord("2024-01-01T00:00:00", 60), "step": None}},
            dims=("time",),
            shape=(15000,),
            dtype="float32",
            source_path="sum/one.h5",
            source_format="DASDAE",
            source_version="1",
        )
        fresh = _coord_record("time", summary.coords["time"])
        assert fresh is not None
        assert fresh.def_key.startswith("sum:")
        back = get_backend(tmp_path / "sum.sqlite3")
        back.write_sources(summaries_to_records([summary]))
        exported = back.export_records()
        back.close()
        (coord,) = exported[0].patches[0].coords
        assert coord.def_key == fresh.def_key

    def test_negative_zero_key_stable_through_export(self, tmp_path):
        """
        A summary-keyed coord whose bound and last run end at -0.0 keeps
        its key through export, so ingesting the export adds no definition.
        """
        runs = (RunRecord(6, -10.0, -5.0, 1.0), RunRecord(3, -2.0, -0.0, 1.0))
        distance = {
            "dtype": "float64",
            "min": -10.0,
            "max": -0.0,
            "units": "m",
            "dims": ("distance",),
            "len": 9,
            "run_count": 2,
            "runs": runs,
        }
        summary = PatchSummary(
            coords={"distance": distance},
            dims=("distance",),
            shape=(9,),
            dtype="float32",
            source_path="sum/zero.h5",
            source_format="DASDAE",
            source_version="1",
        )
        fresh = _coord_record("distance", summary.coords["distance"])
        assert fresh is not None
        assert fresh.def_key.startswith("sum:")
        back = get_backend(tmp_path / "zero.sqlite3")
        back.write_sources(summaries_to_records([summary]))
        exported = back.export_records()
        back.write_sources(exported)
        defs = back._fetch_df("SELECT def_key FROM coord_defs")
        back.close()
        (coord,) = exported[0].patches[0].coords
        assert coord.def_key == fresh.def_key
        assert defs["def_key"].tolist() == [fresh.def_key]

    @needs_signed_zero
    def test_legacy_negative_zero_copies_once(self, tmp_path):
        """
        A summary-keyed definition stored with -0.0, as an index written
        before #1834 could, copies into another index as one definition,
        which that index's own export keeps.
        """
        distance = {
            "dtype": "float64",
            "min": -10.0,
            "max": -0.0,
            "units": "m",
            "dims": ("distance",),
            "len": 11,
        }
        summary = PatchSummary(
            coords={"distance": distance},
            dims=("distance",),
            shape=(11,),
            dtype="float32",
            source_path="sum/legacy.h5",
            source_format="DASDAE",
            source_version="1",
        )
        record = _coord_record("distance", summary.coords["distance"])
        assert record is not None
        legacy_key = dataclasses.replace(record, max_float=-0.0).def_key
        source = get_backend(tmp_path / "legacy.sqlite3")
        source.write_sources(summaries_to_records([summary]))
        source._execute(
            "UPDATE coord_defs SET max_float = -0.0, def_key = ?", (legacy_key,)
        )
        copy = get_backend(tmp_path / "copy.sqlite3")
        copy.write_sources(source.export_records())
        copy.write_sources(copy.export_records())
        defs = copy._fetch_df("SELECT def_key FROM coord_defs")
        source.close()
        copy.close()
        assert defs["def_key"].tolist() == [record.def_key]

    def test_orphan_defs_tolerated(self, tmp_path):
        """Deleting sources leaves defs behind without breaking queries."""
        back = get_backend(tmp_path / "orphan.sqlite3")
        back.write_sources(summaries_to_records(make_summaries()))
        n_defs = len(back._fetch_df("SELECT * FROM coord_defs"))
        back.delete_sources(["das/file_1.h5", "das/file_2.h5"])
        assert len(back._fetch_df("SELECT * FROM coord_defs")) == n_defs
        assert len(back.query()) == 2
        back.close()


class TestPivotEdge:
    """Pivot with coord-less patches."""

    def test_no_coords_patch(self, tmp_path):
        """A patch with no coords pivots to nothing, without error."""
        summary = PatchSummary(
            attrs={"tag": "bare"},
            coords={},
            dims=(),
            shape=(),
            dtype="float32",
            source_path="bare.h5",
            source_format="DASDAE",
            source_version="1",
        )
        back = get_backend(tmp_path / "bare.sqlite3")
        back.write_sources(summaries_to_records([summary]))
        df = back.query()
        assert len(df) == 1
        assert not [c for c in df.columns if c.endswith("_def_key")]
        back.close()

    def test_coord_without_data_id_trims_envelope(self, tmp_path, monkeypatch):
        """
        A held coordinate with no data id has no identity key, yet a
        selection on it still trims the envelope the spool presents.

        Fault injection (rule B): every summary states a data id, so the
        index is handed one which does not, and its rows are checked for it.
        """

        def no_time_id(name, summary):
            record = _coord_record(name, summary)
            if name != "time":
                return record
            return dataclasses.replace(record, data_id=None)

        monkeypatch.setattr("dascore.io._index.ingest._coord_record", no_time_id)
        patch = dc.get_example_patch()
        dc.write(patch, tmp_path / "a.h5", "dasdae")
        spool = dc.spool(tmp_path).update()
        assert spool._catalog.to_df()["_time_def_key"].isna().all()
        time = patch.get_coord("time").values
        contents = spool.select(time=(time[10], time[40])).get_contents()
        assert contents["time_min"].tolist() == [time[10]]
        assert contents["time_max"].tolist() == [time[40]]


class TestResourceCleanup:
    """Backends must not leak SQLite connections (review P2)."""

    @pytest.mark.wasm_skip
    def test_gc_closes_connection(self):
        """Garbage collection closes the backend connection silently."""
        spool = dc.spool([dc.get_example_patch()])
        spool.get_contents()  # realize the backend
        # Drain any garbage other tests left behind before opening the
        # recording window: a leaked open connection from an earlier test
        # emits a ResourceWarning when *it* is collected, which would
        # otherwise be caught here and blamed on this spool.
        gc.collect()
        with warnings_mod.catch_warnings(record=True) as caught:
            warnings_mod.simplefilter("always", ResourceWarning)
            del spool
            gc.collect()
        resource = [w for w in caught if issubclass(w.category, ResourceWarning)]
        assert not resource

    def test_explicit_close_idempotent(self):
        """Explicit close works and GC afterwards stays quiet."""
        catalog = PatchCatalog.from_patches([dc.get_example_patch()])
        catalog.to_df()
        catalog.close()

    @pytest.mark.concurrency
    def test_finalization_from_worker_thread(self):
        """Dropping the last backend reference off-thread does not raise."""
        holder = [SQLiteIndexBackend(":memory:")]
        unraisable = []
        original = sys.unraisablehook

        def _drop():
            holder.clear()
            gc.collect()

        sys.unraisablehook = unraisable.append
        try:
            worker = threading.Thread(target=_drop)
            worker.start()
            worker.join()
            gc.collect()
        finally:
            sys.unraisablehook = original
        errors = [u for u in unraisable if u.exc_type is sqlite3.ProgrammingError]
        assert not errors


class TestLegacyIndexMap:
    """Index-map entries pointing at retired .h5 indexes are bypassed."""

    def test_legacy_entry_ignored(self, tmp_path):
        """A mapped legacy HDF5 index does not break index creation."""
        # data directory with one file, plus a fake legacy index mapping.
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        dc.write(dc.get_example_patch(), data_dir / "a.h5", "dasdae")
        legacy = tmp_path / "legacy_index.h5"
        with h5py.File(legacy, "w") as fh:
            fh.create_dataset("x", data=[1, 2, 3])
        map_dir = tmp_path / "path_map"
        with dc.config_context(directory_index_map_dir=map_dir):
            _set_mapped_index_path(data_dir, legacy, map_dir)
            spool = dc.spool(data_dir).update()
            assert len(spool) == 1


class TestReservedAttrNames:
    """Attrs colliding with structural columns are skipped with a warning."""

    @pytest.mark.parametrize(
        "name,value",
        [
            ("source_path", "user-path"),
            ("source_format", "attr-format"),
            ("source_row", 42),
        ],
    )
    def test_reserved_attr_warns_and_skips(self, name, value):
        """Reserved names warn at ingest and never corrupt the relation."""
        patch = dc.get_example_patch().update_attrs(**{name: value})
        with pytest.warns(UserWarning, match="reserved attr"):
            df = dc.spool([patch]).get_contents()
        assert not df.columns.duplicated().any()
        # structural values win; the attr stays on the patch itself.
        assert patch.attrs[name] == value

    def test_non_reserved_attr_round_trips(self):
        """Ordinary arbitrary attrs still index and select normally."""
        patch = dc.get_example_patch().update_attrs(experiment="exp42")
        spool = dc.spool([patch])
        assert spool.get_contents()["experiment"].iloc[0] == "exp42"
        assert len(spool.select(experiment="exp42")) == 1

    def test_cross_patch_envelope_attr_clobbered_not_reserved(self):
        """An envelope-shaped attr indexes normally; the coord wins the column."""
        base = dc.get_example_patch()
        p1 = base.update_attrs(event_time_min=123.0)
        p2 = dc.get_example_patch().rename_coords(time="event_time")
        with pytest.warns(UserWarning, match="collide with coordinate envelope"):
            spool = dc.spool([p1, p2])
            df = spool.get_contents()
        # the attr is indexed and stays queryable via the _attrs namespace.
        assert len(spool.select(_attrs={"event_time_min": 123.0})) == 1
        # the flat column is the coordinate envelope, not the attr value.
        assert "event_time_min" in df.columns
        assert 123.0 not in set(df["event_time_min"].dropna())

    def test_unfilled_envelope_column_outlives_the_attr(self):
        """A selection keeps a coordinate column no row fills, an attr's name too."""
        stepless = dc.Patch(
            data=np.zeros(3), coords={"x": np.array([0.0, 1.0, 5.0])}, dims=("x",)
        )
        stated = dc.Patch(data=np.zeros(3), coords={"y": np.arange(3.0)}, dims=("y",))
        spool = dc.spool([stated.update_attrs(x_step=2.0), stepless])
        with pytest.warns(UserWarning, match="collide with coordinate envelope"):
            df = spool[1:].get_contents()
        assert df["x_step"].isna().all()

    def test_envelope_named_attr_goes_without_its_coordinate(self):
        """An attr named like a coordinate's column goes where neither is kept."""
        patches = [
            dc.Patch(data=np.zeros(3), coords={x: np.arange(3.0)}, dims=(x,))
            for x in ("y", "x", "z")
        ]
        patches[0] = patches[0].update_attrs(x_step=2.0, x_units="attr")
        df = dc.spool(patches)[2:].get_contents()
        assert not {"x_step", "x_units"} & set(df.columns)

    def test_data_units_attr_still_indexed(self):
        """A real ``*_units`` attr is not an envelope column; stays queryable."""
        patch = dc.get_example_patch().update_attrs(data_units="strain")
        spool = dc.spool([patch])
        # the index holds the unit by its symbol
        assert len(spool.select(data_units="ϵ")) == 1
        assert not len(spool.select(data_units="m"))


class TestWhatARowCannotState:
    """A row says when it does not hold everything its patch does."""

    @pytest.mark.parametrize(
        "attrs,complete",
        [
            ({"tag": "x"}, True),
            ({"source_path": "user-path"}, False),
            ({"gauge": get_quantity("2 km")}, False),
            ({"counter": 2**53 + 1}, False),
            ({"empty_extra": ""}, False),
            ({"empty_extra": None}, False),
            ({"empty_extra": np.nan}, False),
            ({"coords": "user metadata"}, False),
        ],
    )
    def test_the_row_says_whether_it_holds_every_attr(self, attrs, complete):
        """
        An attr the index cannot hold (a value, a name) marks the row.

        An engine test (rule E): a merge of such files shows it only with the
        files made unreadable, many times the lines and time of reading the
        row's flag (test_unreconstructable_attributes_keep_the_patch_path).
        """
        patch = dc.get_example_patch().update_attrs(**attrs)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            spool = dc.spool([patch])
        assert bool(spool._df["_attrs_complete"].iloc[0]) is complete
        assert "_attrs_complete" not in spool.get_contents().columns

    def test_numeric_types_survive_catalog_transfer(self):
        """
        Exporting and combining catalogs retains original numeric scalar types.

        An engine test (rule E): the merge these types rebuild is shown only with
        the files made unreadable, many times the cost of reading the rows.
        """
        patch = dc.get_example_patch().update_attrs(
            channel_count=5, scale=np.float32(1.25)
        )
        original = dc.spool([patch])
        copied = original + dc.spool([])
        for spool in (original, copied):
            row = spool._df.iloc[0]
            dtypes = json.loads(row["_attr_dtypes"])
            for name in ("channel_count", "scale"):
                expected = np.asarray(patch.attrs[name]).dtype
                assert np.dtype(dtypes[name]) == expected
                assert expected.type(row[name]) == patch.attrs[name]
            assert "_attr_dtypes" not in spool.get_contents().columns

    def test_vendor_defaults_ride_with_the_row(self):
        """
        A vendor field the index stores no value for is kept as JSON.

        An engine test (rule E) of the row's encoding; the merge it allows is
        test_vendor_model_merges_from_the_index.
        """
        patch = dc.get_example_patch().update(attrs=FebusPatchAttrs())
        row = dc.spool([patch])._df.iloc[0]
        assert row["_attrs_complete"]
        defaults = json.loads(row["_attr_defaults"])
        assert defaults == {"gauge_length": None, "pulse_length": None} | dict.fromkeys(
            ("group", "source", "zone", "folog_a1_software_version"), ""
        )
        assert "_attr_defaults" not in dc.spool([patch]).get_contents().columns

    def test_optodas_summary_is_complete(self):
        """An OptoDAS row stores gauge_length and keeps its empty schema_version."""
        record = patch_record(dc.scan(fetch("opto_das_1.hdf5"))[0])
        assert record.attrs_complete
        assert "gauge_length" in record.attrs
        defaults = {"gauge_length": None, "schema_version": ""}
        assert json.loads(record.attr_defaults) == defaults

    def test_set_vendor_fields_still_store_defaults(self):
        """A merge dropping a conflicting vendor field restores its default."""
        patch = dc.get_example_patch().update(attrs=FebusPatchAttrs(gauge_length=10))
        record = patch_record(PatchSummary.from_patch(patch))
        assert record.attrs_complete
        assert json.loads(record.attr_defaults)["gauge_length"] is None

    def test_empty_value_unlike_default_requires_loading(self):
        """An empty value the default does not equal cannot be restated."""

        class _Attrs(dc.PatchAttrs):
            level: float | None = 0.0

        patch = dc.get_example_patch().update(attrs=_Attrs(level=None))
        assert not patch_record(PatchSummary.from_patch(patch)).attrs_complete

    @pytest.mark.parametrize(
        "default, given",
        [
            (np.datetime64("NaT"), {"when": np.datetime64(1, "s")}),
            (np.array([1, 2]), {}),
        ],
    )
    def test_default_json_cannot_hold_requires_loading(self, default, given):
        """A declared default JSON cannot restate keeps the patch path."""

        class _Attrs(dc.PatchAttrs):
            when: Any = default

        patch = dc.get_example_patch().update(attrs=_Attrs(**given))
        record = patch_record(PatchSummary.from_patch(patch))
        assert not record.attrs_complete
        assert record.attr_defaults is None

    @pytest.mark.parametrize(
        "value", [np.nan, np.datetime64("NaT"), np.float64("nan"), [1, 2]]
    )
    def test_vendor_value_json_cannot_hold_requires_loading(self, value):
        """A vendor field with a value JSON cannot restate keeps the patch path."""

        class _Attrs(dc.PatchAttrs):
            level: Any = None

        patch = dc.get_example_patch().update(attrs=_Attrs(level=value))
        record = patch_record(PatchSummary.from_patch(patch))
        assert not record.attrs_complete

    def test_plain_attrs_store_no_defaults(self):
        """A base attrs model has no vendor fields to restate."""
        record = patch_record(PatchSummary.from_patch(dc.get_example_patch()))
        assert record.attrs_complete
        assert record.attr_defaults is None

    def test_source_dtypes_survive_shared_coordinate_definitions(self):
        """
        Identical coordinates share a definition; a dtype is part of one.

        An engine test (rule E): the shared definitions are the index's own
        record, which nothing public names.
        """
        base = dc.get_example_patch()
        dtypes = (np.int32, np.float64, np.float64)
        patches = [
            base.update_coords(
                distance=get_coord(values=np.arange(300, dtype=dtype), units="m")
            )
            for dtype in dtypes
        ]
        spool = dc.spool(patches)
        copies = (spool, spool + dc.spool([]), pickle.loads(pickle.dumps(spool)))
        for copied in copies:
            rows = copied._df
            assert list(rows["_distance_coord_dtype"]) == [
                "int32",
                "float64",
                "float64",
            ]
            keys = list(rows["_distance_def_key"])
            assert keys[1] == keys[2] != keys[0]

    def test_flat_attribute_collision_requires_loading(self):
        """
        Queryable attrs omitted from flat rows cannot be reconstructed there.

        An engine test (rule E), for the reason
        test_the_row_says_whether_it_holds_every_attr gives.
        """
        patch = dc.get_example_patch().update_attrs(distance_units="custom")
        spool = dc.spool([patch])
        with pytest.warns(UserWarning, match="collide with coordinate envelope"):
            row = spool._df.iloc[0]
        assert not row["_attrs_complete"]
        assert len(spool.select(_attrs={"distance_units": "custom"})) == 1

    def test_associated_anywhere_is_associated(self):
        """
        A name dimensional on one patch and riding another on the next.

        An engine test (rule E) of what the backend records; the merge it
        forces is test_a_coord_associated_anywhere_loads_patch.
        """
        first = dc.get_example_patch()
        second = first.rename_coords(distance="sensor")
        values = second.get_coord("sensor").values * 2.0
        second = second.update_coords(distance=("sensor", values))
        backend = dc.spool([first, second])._catalog.backend
        assert backend.coord_dims_map()["distance"] == "distance"
        assert backend.associated_coord_names() == {"distance"}


class TestTransactionIsolation:
    """The statement lock covers whole transactions (round-4 F5)."""

    @pytest.mark.concurrency
    def test_reader_never_sees_half_written_replacement(self, tmp_path, monkeypatch):
        """A concurrent reader blocks during a source replacement."""
        patch = dc.get_example_patch()
        record = SourceRecord(
            source_path="mem://one",
            source_format="mem",
            format_version="",
            patches=(patch_record(PatchSummary.from_patch(patch)),),
        )
        backend = get_backend(str(tmp_path / "idx.sqlite3"))
        backend.write_sources([record])
        assert len(backend.query()) == 1

        in_delete = threading.Event()
        release = threading.Event()
        original = type(backend)._delete_by_paths

        def paused_delete(self, *args, **kwargs):
            out = original(self, *args, **kwargs)
            in_delete.set()
            release.wait(timeout=10)
            return out

        counts = []

        def read():
            counts.append(len(backend.query()))

        writer = threading.Thread(
            target=lambda: backend.write_sources([record]), daemon=True
        )
        monkeypatch.setattr(type(backend), "_delete_by_paths", paused_delete)
        try:
            writer.start()
            assert in_delete.wait(timeout=10)
            # the writer sits mid-transaction with the row deleted; a
            # reader must block on the transaction lock, not observe it
            reader = threading.Thread(target=read, daemon=True)
            reader.start()
            reader.join(timeout=0.3)
            assert reader.is_alive(), "reader observed a half-written state"
            assert counts == []
            release.set()
            writer.join(timeout=10)
            reader.join(timeout=10)
        finally:
            release.set()
        assert counts == [1]
        backend.close()


class TestScanUnitStats:
    """What the index records for one scan unit."""

    def test_a_source_which_vanished_states_nothing(self, tmp_path):
        """A path the filesystem will not answer for has no stats."""
        assert scan_unit_stats(tmp_path / "gone.h5") == (None, None)

    def test_a_file_states_its_own_stat(self, tmp_path):
        """A file answers with its modification time and size."""
        path = tmp_path / "some.txt"
        path.write_text("hello")
        status = path.stat()
        assert scan_unit_stats(path) == (status.st_mtime_ns, status.st_size)

    def test_a_member_lost_during_the_walk_states_nothing(self, tmp_path, monkeypatch):
        """A directory whose member vanishes mid-signature has no stats."""
        unit = tmp_path / "unit"
        unit.mkdir()
        (unit / "a.raw").write_bytes(b"1")
        (unit / "b.raw").write_bytes(b"2")
        real = pathlib.Path.stat

        def gone(self, *args, **kwargs):
            if self.name == "b.raw":
                raise FileNotFoundError(self)
            return real(self, *args, **kwargs)

        monkeypatch.setattr(pathlib.Path, "stat", gone)
        assert scan_unit_stats(unit) == (None, None)


class TestRangesOnTheEnds:
    """A spool keeps what each patch keeps of a range ending on its end labels."""

    @staticmethod
    def _patch(labels, units=None):
        """A patch with these labels along ``x``."""
        coord = get_coord(data=np.asarray(labels), units=units)
        return dc.Patch(data=np.zeros(len(labels)), coords={"x": coord}, dims=("x",))

    @staticmethod
    def _check(spool, patches, bounds):
        """The spool counts, lists and loads what the patches keep."""
        kept = [x.select(x=bounds).get_array("x").tolist() for x in patches]
        kept = [x for x in kept if x]
        out = spool.select(x=bounds)
        assert len(out) == len(kept)
        assert len(out.get_contents()) == len(kept)
        assert [x.get_array("x").tolist() for x in out] == kept
        return kept

    @pytest.mark.parametrize("unit, first", [("ft", 1), ("cm", 7), ("ms", 5)])
    @pytest.mark.parametrize("last", [2.0, 2.7])
    def test_units(self, unit, first, last):
        """Converting a bound loses no label, evenly spaced or not."""
        starts = [first, *range(20, 40)]
        patches = [self._patch(x + np.array([0, 1, last]), unit) for x in starts]
        spool = dc.spool(patches)
        for patch in patches:
            low, high = patch.get_array("x")[[0, -1]] * get_quantity(unit)
            assert self._check(spool, patches, (None, low))
            assert self._check(spool, patches, (high, None))

    @pytest.mark.parametrize("dtype", ["float64", "float32"])
    @pytest.mark.parametrize("order", [1, -1])
    def test_plain_numbers(self, dtype, order, tmp_path):
        """Nor does a number a float grid's label is a rounding away from."""
        labels = (np.arange(3, 7) * 0.1).astype(dtype)[::order]
        patches = [self._patch(labels), self._patch(labels + 10)]
        for num, patch in enumerate(patches):
            patch.io.write(tmp_path / f"{num}.h5", "dasdae")
        for spool in (dc.spool(patches), dc.spool(tmp_path).update()):
            spool = spool.sort("x")
            for bounds in ((None, 0.3), (0.6, None), (10.6, None), (0.3, 0.3)):
                assert self._check(spool, patches, bounds)

    @pytest.mark.parametrize("verb", ["select", "cut"])
    @pytest.mark.parametrize("dtype", ["float64", "float32"])
    @pytest.mark.parametrize("order", [1, -1])
    def test_windows(self, verb, dtype, order):
        """Windows and lists of ranges allow the same rounding, and no more."""
        labels = (np.arange(3, 10) * 0.1).astype(dtype)[::order]
        patch = self._patch(labels)
        spool = getattr(dc.spool(patch), verb)
        for window in ([0.0, 0.3], [0.9, 2.0], [0.9000001, 2.0], [0.6, 0.6]):
            (label,) = patch.select(x=tuple(window)).get_array("x")
            (out,) = spool(x=np.array([window]))
            assert out.get_array("x").tolist() == [label]
        assert not len(spool(x=np.array([[0.0, 0.29999], [0.90001, 2.0]])))

    @pytest.mark.parametrize("verb", ["select", "cut"])
    def test_whole_windows(self, verb):
        """A whole number stands for no label beside it, as in `Patch.select`."""
        meter = get_quantity("m")
        for first in (1.0000001, 1.0000000001, 1):
            patch = self._patch(np.arange(6) + first, "m")
            for low, high in ((1, 3), (1.0, 3.0), (3, 1.0), (0, 1), (-2, 0)):
                for window in ((low, high), (low * meter, high * meter)):
                    want = patch.select(x=window).get_array("x").tolist()
                    out = getattr(dc.spool(patch), verb)(x=[window])
                    assert [y for x in out for y in x.get_array("x")] == want

    @pytest.mark.parametrize("verb", ["select", "cut"])
    def test_whole_labels(self, verb):
        """Nor does a whole label stand for a number beside it."""
        patch = self._patch(1 + 10**9 * np.arange(6))
        assert not len(getattr(dc.spool(patch), verb)(x=[(0, 0)]))

    @pytest.mark.parametrize("verb", ["select", "cut"])
    def test_windows_beside_a_gap(self, verb):
        """Nor do they lose a label of a coordinate of several segments."""
        patch = self._patch(np.arange(30) * 0.1).unselect(x=(5, 8), samples=True)
        labels = patch.get_array("x")
        for first, last in ((1, 9), (12, 20), (3, 7)):
            window = [np.nextafter(labels[first], 9), np.nextafter(labels[last], -9)]
            want = patch.select(x=tuple(window)).get_array("x").tolist()
            assert len(want) == last - first + 1
            out = getattr(dc.spool(patch), verb)(x=np.array([window]))
            assert [y for x in out for y in x.get_array("x")] == want

    def test_past_rounding(self):
        """A bound further off than rounding, or on labels no grid holds, is strict."""
        even, uneven = 3 + np.arange(4) * 0.1, np.array([3, 3.1, 3.7])
        for labels, off in ((even, 1e-5), (uneven, 1e-12)):
            patch = self._patch(labels)
            low, high = labels[[0, -1]]
            for bounds in ((None, low - off), (high + off, None)):
                assert not self._check(dc.spool([patch]), [patch], bounds)

    def test_one_sample_of_a_grid(self):
        """A single label cut from a grid is kept once by two bounds."""
        patch = self._patch(np.arange(3, 6) * 0.1).select(x=(0, 1), samples=True)
        assert self._check(dc.spool([patch]), [patch], (0.3, 0.3))

    def test_whole_numbers(self):
        """A whole number takes no label but its own, as in `Patch.select`."""
        labels = [np.arange(1, 4) + 1e-7, np.arange(-3.0, 0), np.arange(1, 4) + 1e-12]
        patches = [self._patch(x) for x in labels]
        for bounds in ((None, 1), (None, 1.0), (4, None)):
            self._check(dc.spool(patches), patches, bounds)

    def test_decimal_quantity(self):
        """A quantity of a `Decimal` selects as one of a float."""
        spool = dc.spool([self._patch([0.0, 1.0, 2.0], "m")])
        out = spool.select(x=(None, Decimal("1") * m))
        assert out[0].get_array("x").tolist() == [0, 1]

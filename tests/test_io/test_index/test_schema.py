"""Schema and initialization tests for the SQLite spool index."""

from __future__ import annotations

import contextlib
import os
import pickle
import shutil
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import h5py
import numpy as np
import pytest

import dascore as dc
import dascore.io.silixah5.utils as silixa_utils
from dascore.constants import INDEX_NAME
from dascore.exceptions import InvalidIndexError, InvalidIndexVersionError
from dascore.io._index.backend import get_backend
from dascore.io._index.schema import INDEX_VERSION, TABLES, TYPE_MAP
from dascore.utils.downloader import fetch


class TestSchemaDeclaration:
    """The row classes are the schema; check they reach SQLite intact."""

    def test_stored_columns_match_declaration(self, tmp_path):
        """A created index has each table's declared columns and types."""
        backend = get_backend(tmp_path / "index.sqlite3")
        for table, columns in TABLES.items():
            info = backend._con.execute(f'PRAGMA table_info("{table}")').fetchall()
            stored = {row[1]: row[2] for row in info}
            expected = {name: TYPE_MAP[logical] for name, logical in columns.items()}
            assert stored == expected
        backend.close()


@pytest.fixture(scope="module")
def dasdae_spool(tmp_path_factory):
    """A directory of a one-patch and a two-patch DASDAE file."""
    path = tmp_path_factory.mktemp("stored_shapes")
    dc.write(dc.get_example_patch(), path / "one.h5", "DASDAE")
    dc.write(dc.get_example_spool("random_das", length=2), path / "two.h5", "DASDAE")
    return dc.spool(path).update(progress=None)


@pytest.fixture(scope="module")
def silixa_spool(tmp_path_factory):
    """Two consecutive gzip Silixa files, so a merge reads members."""
    path = tmp_path_factory.mktemp("stored_shapes_silixa")
    for num, stamp in enumerate(("26.158", "26.358")):
        out = path / f"{num}.hdf5"
        shutil.copy(fetch("silixa_h5_1.hdf5"), out)
        with h5py.File(out, "a") as h5:
            attrs, data = dict(h5["Acoustic"].attrs), h5["Acoustic"][()]
            del h5["Acoustic"]
            dataset = h5.create_dataset("Acoustic", data=data, compression="gzip")
            attrs["GPSTimeStamp"] = f"22/09/2023 18:29:{stamp} (UTC)"
            dataset.attrs.update(attrs)
    return dc.spool(path).update(progress=None)


def _stored_keys(spool) -> dict[str, list[str]]:
    """The source_patch_key the contents state for each source, by file name."""
    out = {}
    frame = spool.get_contents()[["source_path", "source_patch_key"]]
    for path, key in frame.itertuples(index=False):
        out.setdefault(str(path).replace("\\", "/").rsplit("/", 1)[-1], []).append(key)
    return out


class TestStoredShapes:
    """The index stores nothing it can derive; pin the shapes it saves."""

    def test_coord_data_id_from_def_key(self, dasdae_spool):
        """
        coord_defs has no data_id column; the id still round-trips.

        An engine test (rule E) of the index's tables and export records.
        """
        backend = dasdae_spool._catalog.backend
        info = backend._con.execute("PRAGMA table_info(coord_defs)")
        assert "data_id" not in {row[1] for row in info}
        expected = dc.get_example_patch().get_coord("time").data_id
        records = backend.export_records()
        ids = {c.data_id for r in records for p in r.patches for c in p.coords}
        assert expected in ids

    def test_patch_rows_hold_only_time_ends(self, dasdae_spool):
        """
        Patches keeps no step or distance range; the contents still state them.

        An engine test (rule E) of the index's tables.
        """
        backend = dasdae_spool._catalog.backend
        info = backend._con.execute("PRAGMA table_info(patches)")
        names = {row[1] for row in info}
        assert {"time_min", "time_max"} <= names
        gone = {"time_step", "distance_min", "distance_max", "distance_step"}
        assert not names & gone
        contents = dasdae_spool.get_contents()
        for patch, (_, row) in zip(dasdae_spool, contents.iterrows(), strict=True):
            time, distance = patch.get_coord("time"), patch.get_coord("distance")
            assert row["time_step"] == time.step
            assert row["distance_min"] == distance.min()
            assert row["distance_max"] == distance.max()
            assert row["distance_step"] == distance.step

    def test_row_floor_is_a_meta_data_column(self, dasdae_spool):
        """
        The first patch row never handed out is kept in meta_data, not a table.

        An engine test (rule E) of the index's tables.
        """
        backend = dasdae_spool._catalog.backend
        tables = backend._con.execute("SELECT name FROM sqlite_master")
        assert "patch_row_floor" not in {row[0] for row in tables}
        rows = backend.query_rows()
        assert backend.get_metadata()["next_patch_row"] == max(rows) + 1

    def test_only_several_patches_need_keys(self, dasdae_spool):
        """A one-patch source stores no key; a two-patch source keeps both."""
        keys = _stored_keys(dasdae_spool)
        assert keys["one.h5"] == [""]
        assert len(keys["two.h5"]) == 2 and all(keys["two.h5"])

    def test_dataset_path_key_kept(self, silixa_spool):
        """
        An HDF5 dataset path is kept, so a merge reads without rescans.

        A performance guard (rule C): a rescan reads the same patch, so the
        attribute reads are counted.
        """
        assert list(_stored_keys(silixa_spool).values()) == [["/Acoustic"]] * 2
        calls = []
        original = silixa_utils._get_attr_dict

        def counted(*args, **kwargs):
            calls.append(args)
            return original(*args, **kwargs)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(silixa_utils, "_get_attr_dict", counted)
            data = np.asarray(silixa_spool.chunk(time=None)[0].data)
        assert data.shape[0] == 200
        assert not calls

    def test_patch_coords_without_rowid(self, tmp_path):
        """patch_coords is clustered on its key, so the key is stored once."""
        backend = get_backend(tmp_path / "index.sqlite3")
        (sql,) = backend._con.execute(
            "SELECT sql FROM sqlite_schema WHERE name = 'patch_coords'"
        ).fetchone()
        assert "WITHOUT ROWID" in sql
        backend.close()


class TestSchemaValidation:
    """Existing files are validated without repair or implicit migration."""

    def test_unrelated_database_rejected(self, tmp_path):
        """A SQLite database belonging to another application is rejected."""
        path = tmp_path / "other.sqlite3"
        con = sqlite3.connect(path)
        con.execute("CREATE TABLE other_app (value TEXT)")
        con.close()
        with pytest.raises(InvalidIndexError, match="missing tables"):
            get_backend(path)

    def test_missing_table_rejected(self, tmp_path):
        """A current index missing one of its tables asks to be rebuilt."""
        path = tmp_path / "index.sqlite3"
        get_backend(path).close()
        con = sqlite3.connect(path)
        con.execute("DROP TABLE coord_variants")
        con.commit()
        con.close()
        with pytest.raises(InvalidIndexError, match=r"missing tables \['coord_var"):
            get_backend(path)

    def test_missing_trigger_rejected(self, tmp_path):
        """An index which lost a counting trigger would miscount; it is refused."""
        path = tmp_path / "index.sqlite3"
        get_backend(path).close()
        con = sqlite3.connect(path)
        con.execute("DROP TRIGGER count_patch_added")
        con.commit()
        con.close()
        with pytest.raises(InvalidIndexError, match="missing triggers"):
            get_backend(path)

    def test_old_version_rejected(self, tmp_path):
        """Prototype schemas require an explicit delete and rebuild."""
        path = tmp_path / "old.sqlite3"
        backend = get_backend(path)
        backend._execute("UPDATE meta_data SET index_version = ?", (INDEX_VERSION - 1,))
        backend.close()
        with pytest.raises(InvalidIndexVersionError, match="older than supported"):
            get_backend(path)

    def test_version_41_rejected(self, tmp_path):
        """A version 41 index states float grids by their ends; it is rebuilt."""
        path = tmp_path / "old.sqlite3"
        backend = get_backend(path)
        backend._execute("UPDATE meta_data SET index_version = 41")
        backend.close()
        with pytest.raises(InvalidIndexVersionError, match="older than supported"):
            get_backend(path)

    def test_schema_has_foreign_keys_and_constraints(self, tmp_path):
        """SQLite enforces source/patch ownership and cascades."""
        backend = get_backend(tmp_path / "index.sqlite3")
        assert backend._con.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert backend._con.execute("PRAGMA busy_timeout").fetchone()[0] == 30_000
        tables = backend._existing_tables()
        assert set(TABLES) <= tables
        # dims is supplied so the row fails on the foreign key rather than
        # on the NOT NULL check, which would pass with no FK declared.
        with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
            backend._execute(
                "INSERT INTO patches (patch_row, source_row, source_patch_key, dims) "
                "VALUES (1, 999, '0', 'time')"
            )
        backend.close()

    def test_patch_dims_are_never_null(self, tmp_path):
        """The column states an invariant every ingest path already keeps."""
        backend = get_backend(tmp_path / "index.sqlite3")
        backend._execute(
            "INSERT INTO sources (source_row, source_path, source_format, "
            "format_version, mtime_ns, size_bytes, path_attrs, ordinal) "
            "VALUES (1, 'p', 'DASDAE', '1', 0, 0, NULL, 0)"
        )
        with pytest.raises(sqlite3.IntegrityError, match="dims"):
            backend._execute(
                "INSERT INTO patches (patch_row, source_row, source_patch_key, dims) "
                "VALUES (1, 1, '0', NULL)"
            )
        backend.close()


class TestConcurrentInitialization:
    """Only one writer initializes a new index file."""

    @pytest.mark.concurrency
    def test_concurrent_open(self, tmp_path):
        """Connections racing to create one index all open successfully."""
        path = tmp_path / "shared.sqlite3"
        # Hold the write lock on the empty file. Every opener then gets past
        # its "no tables yet" read and piles up waiting to create them, so
        # exactly one wins and the rest take the re-check branch. Left to
        # chance, a loaded machine runs the four openers one after another
        # and that branch is never reached.
        gate = sqlite3.connect(path, isolation_level=None)
        gate.execute("BEGIN IMMEDIATE")
        ready = Barrier(5)

        def open_index(_):
            # The same read the backend makes first: proof this thread
            # reached the gate while the database was still schema-less.
            with contextlib.closing(sqlite3.connect(path)) as con:
                assert not con.execute("SELECT name FROM sqlite_master").fetchall()
            ready.wait(timeout=60)
            backend = get_backend(path)
            metadata = backend.get_metadata()
            backend.close()
            return metadata["index_version"]

        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(open_index, num) for num in range(4)]
            ready.wait(timeout=60)
            # The openers only have a connect and a BEGIN left to run; give
            # them that before the lock they are queueing for is released.
            time.sleep(0.05)
            gate.execute("ROLLBACK")
            gate.close()
            versions = [future.result() for future in futures]
        assert versions == [INDEX_VERSION] * 4
        backend = get_backend(path)
        assert len(backend._fetch_df("SELECT * FROM meta_data")) == 1
        backend.close()


class TestOutdatedRebuild:
    """An index of an older version is emptied in place, under the write lock."""

    @staticmethod
    def _make_older(index_path):
        """Stamp a closed index a version older."""
        with contextlib.closing(sqlite3.connect(index_path)) as con:
            con.execute("UPDATE meta_data SET index_version = ?", (INDEX_VERSION - 1,))
            con.commit()

    @pytest.fixture()
    def indexed(self, tmp_path):
        """A directory spool whose index holds one patch."""
        dc.write(dc.get_example_patch(), tmp_path / "a.h5", "dasdae")
        spool = dc.spool(tmp_path).update(progress=None)
        yield spool
        spool.indexer.close()

    @pytest.fixture()
    def outdated(self, indexed):
        """A directory whose index, of one patch, is stamped a version older."""
        index_path = indexed.indexer.index_path
        indexed.indexer.close()
        self._make_older(index_path)
        return index_path

    def test_rebuild_walks_everything(self, outdated):
        """A rebuilt index is marked so, and a scoped update walks it whole."""
        dc.write(dc.get_example_patch(), outdated.parent / "b.h5", "dasdae")
        with pytest.warns(UserWarning, match="ignoring paths"):
            spool = dc.spool(outdated.parent).update(paths="a.h5", progress=None)
        try:
            assert len(spool) == 2
        finally:
            spool.indexer.close()

    @pytest.mark.concurrency
    def test_late_opener_keeps_rebuild(self, outdated):
        """
        An opener which read the old version before another process rebuilt
        the index uses the rebuilt one; it neither empties nor replaces it.

        The gate stands for the other process: it holds the write lock while
        the opener reads the old version, then commits its rebuild, here the
        current version on the populated index.
        """
        gate = sqlite3.connect(outdated, isolation_level=None)
        gate.execute("BEGIN IMMEDIATE")
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(dc.spool, outdated.parent)
            # time to read the old version and queue for the lock
            time.sleep(0.2)
            assert not future.done()
            gate.execute("UPDATE meta_data SET index_version = ?", (INDEX_VERSION,))
            gate.execute("COMMIT")
            gate.close()
            spool = future.result()
        try:
            with contextlib.closing(sqlite3.connect(outdated)) as con:
                (patches,) = con.execute("SELECT count(*) FROM patches").fetchone()
            assert patches == 1
            assert spool.indexer.index_path == outdated
        finally:
            spool.indexer.close()

    @pytest.mark.concurrency
    def test_openers_rebuild_once(self, outdated):
        """
        Openers which all found the index outdated rebuild it once, in the
        same file, and each update lands in it.

        The gate holds the write lock while both open, so both read the old
        version before either can rebuild; replacing the file instead, the
        later opener deleted what the earlier one had built.
        """
        inode = os.stat(outdated).st_ino
        gate = sqlite3.connect(outdated, isolation_level=None)
        gate.execute("BEGIN IMMEDIATE")

        def open_and_update():
            spool = dc.spool(outdated.parent)
            try:
                return len(spool.update(progress=None))
            finally:
                spool.indexer.close()

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(open_and_update) for _ in range(2)]
            time.sleep(0.5)
            # Opening a current index takes no lock, so only openers which
            # found it outdated wait for the gate.
            assert not any(future.done() for future in futures)
            gate.execute("ROLLBACK")
            gate.close()
            assert [future.result() for future in futures] == [1, 1]
        assert os.stat(outdated).st_ino == inode
        with contextlib.closing(sqlite3.connect(outdated)) as con:
            (version,) = con.execute("SELECT index_version FROM meta_data").fetchone()
            (patches,) = con.execute("SELECT count(*) FROM patches").fetchone()
        assert (version, patches) == (INDEX_VERSION, 1)

    @pytest.mark.concurrency
    def test_newer_under_lock_untouched(self, outdated):
        """
        An index another DASCore made newer while the opener waited for the
        lock is left as that one wrote it, and the opener raises.
        """
        gate = sqlite3.connect(outdated, isolation_level=None)
        gate.execute("BEGIN IMMEDIATE")
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(dc.spool, outdated.parent)
            time.sleep(0.5)
            assert not future.done()
            gate.execute("UPDATE meta_data SET index_version = ?", (INDEX_VERSION + 1,))
            gate.execute("COMMIT")
            gate.close()
            before = outdated.read_bytes()
            with pytest.raises(InvalidIndexError, match="newer") as info:
                future.result()
        assert not isinstance(info.value, InvalidIndexVersionError)
        assert outdated.read_bytes() == before

    @pytest.mark.parametrize("layout", ["meta_data", "side_table", "patches"])
    def test_patch_rows_not_reused(self, outdated, layout):
        """
        The rebuilt index hands out no patch row the old one did, wherever
        the old one kept its high-water mark: in meta_data, in the side
        table of versions before 45, or only in its patches.
        """
        with contextlib.closing(sqlite3.connect(outdated)) as con:
            (old_max,) = con.execute("SELECT max(patch_row) FROM patches").fetchone()
            # rows past the last patch were handed out to patches now gone
            mark = old_max + 1 if layout == "patches" else old_max + 5
            if layout == "meta_data":
                con.execute("UPDATE meta_data SET next_patch_row = ?", (mark,))
            else:
                con.execute("ALTER TABLE meta_data DROP COLUMN next_patch_row")
            if layout == "side_table":
                con.execute("CREATE TABLE patch_row_floor (next_row INTEGER)")
                con.execute("INSERT INTO patch_row_floor VALUES (?)", (mark,))
            con.commit()
        spool = dc.spool(outdated.parent).update(progress=None)
        spool.indexer.close()
        with contextlib.closing(sqlite3.connect(outdated)) as con:
            (new_min,) = con.execute("SELECT min(patch_row) FROM patches").fetchone()
        assert new_min >= mark

    def test_unpickled_spool_rebuilds(self, indexed):
        """
        A directory spool unpickled over an index of an older version, as a
        worker running another DASCore may, rebuilds it in the same file and
        scans it on first use.
        """
        blob = pickle.dumps(indexed)
        index_path = indexed.indexer.index_path
        indexed.indexer.close()
        self._make_older(index_path)
        inode = os.stat(index_path).st_ino
        spool = pickle.loads(blob)
        try:
            assert len(spool) == 1
        finally:
            spool.indexer.close()
        assert os.stat(index_path).st_ino == inode
        with contextlib.closing(sqlite3.connect(index_path)) as con:
            (version,) = con.execute("SELECT index_version FROM meta_data").fetchone()
        assert version == INDEX_VERSION

    def test_foreign_keys_back_on(self, outdated):
        """
        A rebuild turns foreign keys off to drop the old tables, and back on
        after, whether it rebuilt or raised.

        An engine test: the setting belongs to the connection.
        """
        backend = get_backend(outdated, rebuild_outdated=True)
        try:
            assert backend._con.execute("PRAGMA foreign_keys").fetchone()[0] == 1
            with contextlib.closing(sqlite3.connect(outdated)) as con:
                stamp = "UPDATE meta_data SET index_version = ?"
                con.execute(stamp, (INDEX_VERSION + 1,))
                con.commit()
            with pytest.raises(InvalidIndexError, match="newer"):
                backend._rebuild_outdated()
            assert backend._con.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        finally:
            backend.close()


class TestUnusableIndexUntouched:
    """A directory spool never repairs an index file it cannot use."""

    @staticmethod
    def _other_app(con):
        con.execute("CREATE TABLE other_app (value TEXT)")

    @staticmethod
    def _foreign_meta(con):
        # another application's table of the same name, at an old version
        con.execute("CREATE TABLE meta_data (what_is_this TEXT, index_version INT)")
        con.execute("INSERT INTO meta_data VALUES ('something else', 1)")

    @staticmethod
    def _incomplete(con):
        con.execute("DROP TABLE coord_variants")

    @staticmethod
    def _newer(con):
        con.execute("UPDATE meta_data SET index_version = ?", (INDEX_VERSION + 1,))

    @pytest.mark.parametrize(
        "spoil",
        ["_other_app", "_foreign_meta", "_incomplete", "_newer"],
    )
    def test_raises_and_keeps_bytes(self, tmp_path, spoil):
        """It raises, and the file is byte for byte as it was."""
        dc.write(dc.get_example_patch(), tmp_path / "a.h5", "dasdae")
        index_path = tmp_path / INDEX_NAME
        if spoil not in {"_other_app", "_foreign_meta"}:
            spool = dc.spool(tmp_path).update(progress=None)
            spool.indexer.close()
        with contextlib.closing(sqlite3.connect(index_path)) as con:
            getattr(self, spoil)(con)
            con.commit()
        before = index_path.read_bytes()
        with pytest.raises(InvalidIndexError) as info:
            dc.spool(tmp_path)
        assert not isinstance(info.value, InvalidIndexVersionError)
        assert index_path.read_bytes() == before

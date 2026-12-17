"""Tests for indexing local file systems."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import warnings
from contextlib import suppress
from pathlib import Path

import pandas as pd
import pytest
from upath import UPath

import dascore as dc
from dascore.config import config_context
from dascore.exceptions import InvalidSpoolError
from dascore.io._index import indexer as indexer_mod
from dascore.io._index.indexer import (
    DBDirectoryIndexer,
    _get_mapped_index_path,
    _map_entry_path,
    _path_digest,
    _set_mapped_index_path,
)
from dascore.io._index.query import InvalidSpoolQueryError
from dascore.io.core import FiberIO
from dascore.utils.patch import get_patch_names
from dascore.warnings import DASCoreWarning


@pytest.fixture(scope="class")
def basic_indexer(two_patch_directory):
    """Return an indexer on the basic spool directory."""
    indexer = DBDirectoryIndexer(two_patch_directory).update(progress=None)
    yield indexer
    indexer.close()


@pytest.fixture(scope="class")
def basic_dir_spool(two_patch_directory):
    """A spool over the basic directory; querying the index goes through it."""
    spool = dc.spool(two_patch_directory).update(progress=None)
    yield spool
    spool.indexer.close()


@pytest.fixture(scope="class")
def diverse_dir_spool(diverse_spool_directory):
    """
    A spool over the diverse directory.

    Named for the directory: `diverse_spool` in conftest is the
    in-memory one, and two meanings for one name is how a test quietly
    gets the wrong object.
    """
    spool = dc.spool(diverse_spool_directory).update(progress=None)
    yield spool
    spool.indexer.close()


@pytest.fixture(scope="class")
def diverse_df(diverse_dir_spool):
    """Return the contents of the diverse directory spool."""
    return diverse_dir_spool.get_contents()


@pytest.fixture()
def empty_index(tmp_path_factory):
    """Create an index around an empty directory."""
    path = tmp_path_factory.mktemp("index_created_test")
    indexer = DBDirectoryIndexer(path).update(progress=None)
    yield indexer
    indexer.close()


class TestFindIndex:
    """Tests for finding the index."""

    @pytest.fixture()
    def unwritable_directory(self, tmp_path_factory):
        """Return an un-writable directory."""
        if "windows" in platform.system().lower():
            pytest.skip("Cant run this test on windows")
        path = tmp_path_factory.mktemp("read_only_data_file")
        os.chmod(path, 0o444)
        yield path
        os.chmod(path, 0o755)

    def test_directory_cant_write(self, unwritable_directory):
        """Ensure correct path is found when a read-only directory is used."""
        dir_index = DBDirectoryIndexer(unwritable_directory)
        index_path = dir_index.index_path
        assert dir_index.index_map_dir == index_path.parent

    def test_read_only_index_name_is_stable(self, unwritable_directory, tmp_path):
        """The read-only fallback index name must not depend on hash().

        hash() of a str/Path is randomized per process, so a hash-derived
        name would differ every session and orphan the prior index. The
        name is a stable digest of the directory path.
        """
        map_dir = tmp_path / "path_map"
        with config_context(directory_index_map_dir=map_dir):
            first = DBDirectoryIndexer(unwritable_directory).index_path
        digest = _path_digest(unwritable_directory)
        assert first.name == f"_dascore_index_{digest}.sqlite3"

    def test_specify_index_path(self, tmp_path_factory):
        """Ensure specifying a Path works and is remembered."""
        data_path = tmp_path_factory.mktemp("data_dir")
        index_path = tmp_path_factory.mktemp("index_dir") / "index.sqlite"
        dir_index = DBDirectoryIndexer(data_path, index_path=index_path)
        assert dir_index.index_path == index_path
        # loading the same data dir should now remember where this is.
        dir_index2 = DBDirectoryIndexer(data_path)
        assert dir_index2.index_path == index_path

    def test_writeable_dir_index_not_there(self, tmp_path_factory):
        """Tests for when there is a writeable directory."""
        path = tmp_path_factory.mktemp("normal_indexer_test")
        dir_indexer = DBDirectoryIndexer(path)
        assert dir_indexer.index_path.parent == path

    def test_writable_dir_index_exists(self, tmp_path_factory):
        """A test case where the index does exist."""
        path = tmp_path_factory.mktemp("normal_indexer_test")
        first = DBDirectoryIndexer(path)
        second = DBDirectoryIndexer(path)
        assert first.index_path == second.index_path
        assert first.index_path.exists()

    def test_corrupt_cache(self, tmp_path):
        """Ensure a corrupt map entry doesn't crash indexing. See #508."""
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        map_dir = tmp_path / "path_map"
        entry = _map_entry_path(data_dir, map_dir)
        entry.parent.mkdir(parents=True)
        entry.write_text("{'bad': 'json'")
        with config_context(directory_index_map_dir=map_dir):
            indexer = DBDirectoryIndexer(data_dir)
        # The corrupt entry reads as a miss, so the writable data dir keeps
        # its in-directory index rather than crashing.
        assert indexer.index_path.parent == data_dir

    def test_remote_directory_not_supported(self):
        """Remote directory indexing should fail fast."""
        path = UPath("memory://dascore/indexer")
        (path / "file.txt").write_text("x")
        with pytest.raises(InvalidSpoolError, match="local filesystem"):
            DBDirectoryIndexer(path)

    def test_local_upath_normalized_to_path(self, tmp_path):
        """Local UPath inputs should normalize to pathlib.Path internally."""
        out = DBDirectoryIndexer(UPath(tmp_path))
        # A local UPath is itself a Path subclass, so isinstance is not
        # enough to show it was normalized.
        assert type(out.path) is type(Path(tmp_path))
        assert out.path == Path(tmp_path).absolute()

    def test_index_map_dir_comes_from_config(self, tmp_path):
        """Index map dir should be sourced from runtime configuration."""
        index_map_dir = tmp_path / "path_map"
        with config_context(directory_index_map_dir=index_map_dir):
            out = DBDirectoryIndexer(tmp_path)
            assert out.index_map_dir == index_map_dir


class TestIndexMap:
    """Tests for the per-directory index-location entries."""

    def test_digest_falls_back_for_non_fspath(self):
        """A directory os.fsencode rejects still digests (future URL support)."""

        class _Remote:
            """Stand-in for a remote UPath whose fspath is unavailable."""

            def __fspath__(self):
                raise NotImplementedError

            def __str__(self):
                return "memory://data/dir"

        expected = hashlib.sha256(b"memory://data/dir").hexdigest()
        assert _path_digest(_Remote()) == expected

    def test_roundtrip(self, tmp_path):
        """A recorded index path is read back for the same directory."""
        map_dir = tmp_path / "path_map"
        index_path = tmp_path / "idx.sqlite3"
        _set_mapped_index_path(tmp_path / "data", index_path, map_dir)
        assert _get_mapped_index_path(tmp_path / "data", map_dir) == index_path

    def test_missing_entry_is_none(self, tmp_path):
        """An unmapped directory reads back as None (a cache miss)."""
        assert _get_mapped_index_path(tmp_path / "nope", tmp_path / "path_map") is None

    def test_distinct_dirs_dont_collide(self, tmp_path):
        """Separate directories use separate entry files (no lost writes)."""
        map_dir = tmp_path / "path_map"
        _set_mapped_index_path(tmp_path / "a", "index-a", map_dir)
        _set_mapped_index_path(tmp_path / "b", "index-b", map_dir)
        assert _get_mapped_index_path(tmp_path / "a", map_dir) == Path("index-a")
        assert _get_mapped_index_path(tmp_path / "b", map_dir) == Path("index-b")

    def test_corrupt_entry_is_miss(self, tmp_path):
        """A corrupt entry reads as a miss (and is not deleted). See #508."""
        map_dir = tmp_path / "path_map"
        entry = _map_entry_path(tmp_path / "a", map_dir)
        entry.parent.mkdir(parents=True)
        entry.write_text("{not json")
        assert _get_mapped_index_path(tmp_path / "a", map_dir) is None
        # Reads never delete the entry; a later write self-heals it.
        assert entry.exists()

    def test_bad_payload_shapes_are_miss(self, tmp_path):
        """Non-string or empty index paths read as a miss, not an error."""
        map_dir = tmp_path / "path_map"
        entry = _map_entry_path(tmp_path / "a", map_dir)
        entry.parent.mkdir(parents=True)
        entry.write_text(
            json.dumps({"directory": str(tmp_path / "a"), "index_path": []})
        )
        assert _get_mapped_index_path(tmp_path / "a", map_dir) is None

    def test_digest_collision_is_miss(self, tmp_path):
        """An entry whose stored directory differs reads as a miss."""
        map_dir = tmp_path / "path_map"
        entry = _map_entry_path(tmp_path / "a", map_dir)
        entry.parent.mkdir(parents=True)
        # Same file, but recorded for a different directory.
        entry.write_text(json.dumps({"directory": "other", "index_path": "x"}))
        assert _get_mapped_index_path(tmp_path / "a", map_dir) is None

    def test_update_is_atomic_and_leaves_no_temp(self, tmp_path):
        """Writes swap a temp file into place, leaving no debris."""
        map_dir = tmp_path / "path_map"
        _set_mapped_index_path(tmp_path / "a", "1", map_dir)
        _set_mapped_index_path(tmp_path / "a", "2", map_dir)
        assert _get_mapped_index_path(tmp_path / "a", map_dir) == Path("2")
        entry = _map_entry_path(tmp_path / "a", map_dir)
        assert [p.name for p in map_dir.iterdir()] == [entry.name]

    def test_failed_swap_cleans_up_temp(self, tmp_path, monkeypatch):
        """A failure during the atomic swap unlinks the temp file and re-raises."""
        map_dir = tmp_path / "path_map"

        def boom(*args, **kwargs):
            raise RuntimeError("swap failed")

        monkeypatch.setattr(indexer_mod.os, "replace", boom)
        with pytest.raises(RuntimeError, match="swap failed"):
            indexer_mod._set_mapped_index_path(tmp_path / "a", "1", map_dir)
        # No temp debris and no half-written entry left behind.
        assert list(map_dir.iterdir()) == []


class TestWalkResilience:
    """Tests for the filesystem walk tolerating concurrent changes."""

    def test_walk_skips_file_removed_mid_scan(self, tmp_path, monkeypatch):
        """A file vanishing between the walk and its stat is skipped, not fatal."""
        good = tmp_path / "good.h5"
        good.write_bytes(b"")
        # Never created: models a file deleted between the walk yielding it and
        # _walk's stat() call, so its real stat() raises FileNotFoundError.
        vanished = tmp_path / "vanished.h5"
        indexer = DBDirectoryIndexer(tmp_path)

        def fake_iter(*args, **kwargs):
            # Deterministically feed _walk both candidates, independent of the
            # real filesystem, so the stat guard is exercised on the vanished one.
            yield good
            yield vanished

        monkeypatch.setattr(indexer_mod, "_iter_filesystem", fake_iter)
        try:
            walked = indexer._walk()
        finally:
            indexer.close()
        names = {Path(entry[-1]).name for entry in walked.values()}
        assert "good.h5" in names
        assert "vanished.h5" not in names


class TestBasics:
    """Basic tests for indexer."""

    def test_str_repr(self, basic_indexer):
        """Ensure a useful (not the default) str/repr is implemented."""
        out = str(basic_indexer)
        assert "object at" not in out

    def test_metadata(self, basic_indexer):
        """The index records its schema version and identity."""
        meta = basic_indexer._backend.get_metadata()
        assert meta["what_is_this"] == "dascore_spool_index"
        assert meta["index_version"] >= 1


class TestGetContents:
    """The indexed directory is queried through a spool."""

    def test_get_contents(self, basic_dir_spool, two_patch_directory):
        """Ensure contents are returned."""
        out = basic_dir_spool.get_contents()
        files = list(Path(two_patch_directory).rglob("*.hdf5"))
        assert isinstance(out, pd.DataFrame)
        assert len(out) == len(files)
        names_df = {x.split("/")[-1] for x in out["source_path"]}
        names_files = {x.name for x in files}
        assert names_df == names_files

    def test_filter_time_after(self, diverse_df, diverse_dir_spool):
        """Half-open time range keeps every file overlapping it."""
        max_starttime = diverse_df["time_min"].max()
        expected = diverse_df[diverse_df["time_max"] >= max_starttime]
        out = diverse_dir_spool.select(time=(max_starttime, None)).get_contents()
        assert len(out) == len(expected)

    def test_filter_time_before(self, diverse_df, diverse_dir_spool):
        """Half-open time range keeps every file overlapping it."""
        min_endtime = diverse_df["time_max"].min()
        expected = diverse_df[diverse_df["time_min"] <= min_endtime]
        out = diverse_dir_spool.select(time=(None, min_endtime)).get_contents()
        assert len(out) == len(expected)

    def test_filter_tag_exact(self, diverse_df, diverse_dir_spool):
        """Ensure contents can be filtered on an attr."""
        # empty strings mean "attr missing" and are not queryable (spec),
        # so an empty result would satisfy the check below for free.
        exact_name = next(x for x in diverse_df["tag"].unique() if x)
        new_df = diverse_dir_spool.select(tag=exact_name).get_contents()
        assert len(new_df)
        assert (new_df["tag"] == exact_name).all()

    def test_filter_isin(self, diverse_df, diverse_dir_spool):
        """Ensure contents can be filtered with a collection."""
        # empty strings mean "attr missing" and are not queryable (spec).
        tags = [x for x in diverse_df["tag"].unique() if x]
        new_df = diverse_dir_spool.select(tag=tags[:2]).get_contents()
        assert set(new_df["tag"]) <= set(tags[:2])
        assert len(new_df)

    def test_empty_index(self, tmp_path_factory):
        """An empty directory yields an empty relation."""
        path = tmp_path_factory.mktemp("empty_contents")
        spool = dc.spool(path).update(progress=None)
        try:
            assert spool.get_contents().empty
        finally:  # release the index handle so Windows can clean the temp dir
            spool.indexer.close()


class TestUpdate:
    """Tests for updating the index."""

    @pytest.fixture(scope="class")
    def spool_directory_with_non_das_file(self, two_patch_directory, tmp_path_factory):
        """Create a directory with some das files and some non-das files."""
        new = tmp_path_factory.mktemp("unreadable_test") / "sub"
        shutil.copytree(two_patch_directory, new)
        with suppress(FileNotFoundError):
            for index in Path(new).glob(".dascore_index*"):
                index.unlink()
        with open(new / "not_das.open", "w") as fi:
            fi.write("cant be das, can it?")
        return new

    def test_add_one_patch(self, empty_index, random_patch):
        """Ensure a new patch added to the directory shows up."""
        path = empty_index.path / get_patch_names(random_patch).iloc[0]
        random_patch.io.write(path, file_format="dasdae")
        updated = empty_index.update(progress=None)
        assert len(updated._backend.query_rows()) == 1

    def test_legacy_index_warns(self, empty_index):
        """A leftover .dascore_index.h5 warns once per update."""
        (empty_index.path / ".dascore_index.h5").write_bytes(b"\x89HDF\r\n\x1a\n" * 2)
        with pytest.warns(DASCoreWarning, match=r"dascore_index\.sqlite3") as rec:
            empty_index.update(progress=None)
        assert len(rec) == 1

    def test_no_legacy_index_no_warning(self, empty_index):
        """Without the old file an update stays silent."""
        with warnings.catch_warnings():
            warnings.filterwarnings("error", category=DASCoreWarning)
            empty_index.update(progress=None)

    def test_index_given_the_old_name_is_silent(self, empty_index):
        """An index the user chose to call .dascore_index.h5 is not legacy."""
        path = empty_index.path
        indexer = DBDirectoryIndexer(path, index_path=path / ".dascore_index.h5")
        with warnings.catch_warnings():
            warnings.filterwarnings("error", category=DASCoreWarning)
            indexer.update(progress=None)

    def test_index_with_bad_file(self, spool_directory_with_non_das_file):
        """Ensure if one file is not readable index continues."""
        indexer = DBDirectoryIndexer(spool_directory_with_non_das_file)
        updated = indexer.update(progress=None)
        assert len(updated._backend.query_rows()) == 2

    def test_removed_file_dropped(self, two_patch_directory, tmp_path_factory):
        """A deleted file's rows disappear on the next update."""
        new = tmp_path_factory.mktemp("removed_file_test") / "sub"
        shutil.copytree(two_patch_directory, new)
        for index in Path(new).glob(".dascore_index*"):
            index.unlink()
        indexer = DBDirectoryIndexer(new).update(progress=None)
        assert len(indexer._backend.query_rows()) == 2
        next(iter(Path(new).glob("*.hdf5"))).unlink()
        assert len(indexer.update(progress=None)._backend.query_rows()) == 1

    def test_noop_update_rescans_nothing(self, basic_indexer):
        """Unchanged sources are not rescanned: a rescan gives patches new rows."""
        before = sorted(basic_indexer._backend.query_rows())
        basic_indexer.update(progress=None)
        assert sorted(basic_indexer._backend.query_rows()) == before

    def test_update_with_specific_paths(self, two_patch_directory, tmp_path_factory):
        """Updating with specific paths restricts the rescan."""
        # Its own copy: this test changes the files' modification times, and
        # the directory fixture is shared with the rest of the session.
        directory = tmp_path_factory.mktemp("specific_paths") / "data"
        shutil.copytree(two_patch_directory, directory)
        # Whatever indexed the shared directory before left its index in it,
        # and the rows below would then be that run's, not this one's.
        for index in Path(directory).glob(".dascore_index*"):
            index.unlink()
        indexer = DBDirectoryIndexer(directory).update(progress=None)
        files = sorted(indexer.path.rglob("*.hdf5"))
        assert len(files) >= 2

        def _patch_rows():
            """Each source's highest patch row; a rescan hands out new rows."""
            rows = indexer._backend.query()
            return rows.groupby("source_path")["_patch_row"].max().to_dict()

        before = _patch_rows()
        for path in files[:2]:
            stat = path.stat()
            os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))

        first, second = (indexer._rel(path) for path in files[:2])
        indexer.update(paths=[files[0].name], progress=None)
        after_relative = _patch_rows()
        assert after_relative[first] > before[first]
        assert after_relative[second] == before[second]

        indexer.update(paths=[str(files[1])], progress=None)
        after_absolute = _patch_rows()
        assert after_absolute[first] == after_relative[first]
        assert after_absolute[second] > after_relative[second]
        indexer.close()

    def test_retry_unreadable(self, tmp_path, monkeypatch):
        """
        A source whose scan failed is skipped by later updates until
        retry_unreadable rescans it, as after a reader fix, even if it moved;
        readable sources are not rescanned.
        """
        dc.get_example_patch().io.write(tmp_path / "good.h5", "dasdae")
        dc.spool(tmp_path).update(progress=None)
        dc.get_example_patch().io.write(tmp_path / "a.h5", "dasdae")
        fiber_io = type(FiberIO.manager.get_fiberio(format="DASDAE", version="2"))
        scan = fiber_io.scan

        def broken(*args, **kwargs):
            raise ValueError("reader bug")

        monkeypatch.setattr(fiber_io, "scan", broken)
        with pytest.warns(UserWarning, match="reader bug"):
            assert len(dc.spool(tmp_path).update(progress=None)) == 1
        monkeypatch.setattr(fiber_io, "scan", scan)
        assert len(dc.spool(tmp_path).update(progress=None)) == 1
        (tmp_path / "sub").mkdir()
        (tmp_path / "a.h5").rename(tmp_path / "sub" / "a.h5")
        # good.h5 is not rescanned, so its HDF5 signature, overwritten with
        # its size and mtime kept, goes unnoticed.
        good, stat = tmp_path / "good.h5", os.stat(tmp_path / "good.h5")
        with good.open("r+b") as handle:
            handle.write(bytes(8))
        os.utime(good, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        spool = dc.spool(tmp_path).update(progress=None, retry_unreadable=True)
        assert len(spool) == 2

    def test_retry_unreadable_moved_into_scope(self, tmp_path, monkeypatch):
        """A retried source moved into a scoped update drops its old row."""
        (tmp_path / "old").mkdir()
        dc.get_example_patch().io.write(tmp_path / "old" / "a.h5", "dasdae")
        fiber_io = type(FiberIO.manager.get_fiberio(format="DASDAE", version="2"))
        scan = fiber_io.scan
        monkeypatch.setattr(fiber_io, "scan", lambda *a, **k: int("bad"))
        with pytest.warns(UserWarning, match="Failed to scan"):
            indexer = DBDirectoryIndexer(tmp_path).update(progress=None)
        monkeypatch.setattr(fiber_io, "scan", scan)
        (tmp_path / "new").mkdir()
        (tmp_path / "old" / "a.h5").rename(tmp_path / "new" / "a.h5")
        indexer.update(paths="new", progress=None, retry_unreadable=True)
        sources = set(indexer._backend.get_sources()["source_path"])
        indexer.close()
        assert sources == {"new/a.h5"}


class TestScopedUpdate:
    """update(paths=...) walks, prunes and rescans only the named scopes."""

    @pytest.fixture()
    def archive(self, tmp_path):
        """A directory with one indexed file in each of live/ and old/."""
        patch = dc.get_example_patch()
        for name in ("live", "old"):
            (tmp_path / name).mkdir()
            patch.io.write(tmp_path / name / "a.h5", "dasdae")
        indexer = DBDirectoryIndexer(tmp_path).update(progress=None)
        yield indexer
        indexer.close()

    @pytest.fixture()
    def walked(self, monkeypatch):
        """Record the roots each update walks."""
        roots = []
        real = indexer_mod._iter_filesystem

        def wrapper(path, *args, **kwargs):
            roots.append(Path(path))
            return real(path, *args, **kwargs)

        monkeypatch.setattr(indexer_mod, "_iter_filesystem", wrapper)
        return roots

    @staticmethod
    def _sources(indexer):
        return set(indexer._backend.source_stats()["source_path"])

    def test_new_file_without_full_walk(self, archive, walked):
        """
        Naming a new file indexes it and walks nothing else.

        A performance guard that keeps its spy: walking the whole directory
        and keeping only the scope gives the same index, only slowly, so the
        roots walked are its only witness.
        """
        new = archive.path / "live" / "b.h5"
        dc.get_example_patch().io.write(new, "dasdae")
        archive.update(paths=[new], progress=None)
        assert walked == [new]
        assert "live/b.h5" in self._sources(archive)

    def test_directory_scope_prunes_only_inside(self, archive, walked):
        """
        Removals inside the scope drop; those outside wait for a full update.

        A performance guard that keeps its spy: walking the whole directory
        and pruning only the scope gives the same index, only slowly, so the
        roots walked are its only witness.
        """
        (archive.path / "live" / "a.h5").unlink()
        (archive.path / "old" / "a.h5").unlink()
        archive.update(paths=["live"], progress=None)
        assert walked == [archive.path / "live"]
        assert self._sources(archive) == {"old/a.h5"}
        archive.update(progress=None)
        assert not self._sources(archive)

    def test_deleted_file_path_drops_it(self, archive):
        """Naming a file that no longer exists removes its rows."""
        path = archive.path / "live" / "a.h5"
        path.unlink()
        archive.update(paths=[path], progress=None)
        assert self._sources(archive) == {"old/a.h5"}

    def test_move_within_scope(self, archive, monkeypatch):
        """A rename inside the scope is a move, not a rescan."""
        live = archive.path / "live"
        (live / "a.h5").rename(live / "c.h5")
        fiber_io = type(FiberIO.manager.get_fiberio(format="DASDAE", version="2"))
        monkeypatch.setattr(fiber_io, "scan", lambda *a, **k: pytest.fail("rescanned"))
        archive.update(paths=["live"], progress=None)
        assert self._sources(archive) == {"live/c.h5", "old/a.h5"}

    def test_move_into_scope(self, archive):
        """A file moved in from outside the scope leaves no old row behind."""
        (archive.path / "old" / "a.h5").rename(archive.path / "live" / "c.h5")
        archive.update(paths=["live"], progress=None)
        assert self._sources(archive) == {"live/a.h5", "live/c.h5"}

    def test_copy_into_scope_keeps_original(self, archive):
        """A stat-identical copy into the scope is not taken for a move."""
        shutil.copy2(archive.path / "old" / "a.h5", archive.path / "live" / "c.h5")
        archive.update(paths=["live"], progress=None)
        assert self._sources(archive) == {"live/a.h5", "live/c.h5", "old/a.h5"}

    def test_sibling_with_scope_prefix_untouched(self, archive):
        """Scope live does not prune live2, which merely shares its prefix."""
        (archive.path / "live2").mkdir()
        dc.get_example_patch().io.write(archive.path / "live2" / "a.h5", "dasdae")
        archive.update(progress=None)
        (archive.path / "live2" / "a.h5").unlink()
        archive.update(paths=["live"], progress=None)
        assert "live2/a.h5" in self._sources(archive)

    def test_root_scope_prunes(self, archive):
        """Naming the spool root itself prunes like a full update."""
        (archive.path / "old" / "a.h5").unlink()
        archive.update(paths=[archive.path], progress=None)
        assert self._sources(archive) == {"live/a.h5"}

    def test_first_update_scoped(self, tmp_path):
        """
        A scoped first update indexes only its scope, and reopening does not
        walk the rest; a full update adds it.
        """
        for name in ("live", "old"):
            (tmp_path / name).mkdir()
            dc.get_example_patch().io.write(tmp_path / name / "a.h5", "dasdae")
        spool = dc.spool(tmp_path).update(paths="live", progress=None)
        assert len(spool) == 1
        assert len(dc.spool(tmp_path)) == 1
        assert len(dc.spool(tmp_path).update(progress=None)) == 2

    def test_reset_index_walks_everything(self, archive):
        """
        A scoped update of an index cleared for a new decode, even by an
        earlier spool, walks the whole directory, so the index is not marked
        complete holding one scope.
        """
        with pytest.warns(UserWarning, match="rescanning"):
            dc.spool(archive.path, snap=False)
        with pytest.warns(UserWarning, match="ignoring paths"):
            spool = dc.spool(archive.path, snap=False).update(paths="live")
        assert len(spool) == 2

    def test_other_spool_sees_scoped_first_update(self, tmp_path):
        """A spool opened before a scoped first update does not walk the rest."""
        for name in ("live", "old"):
            (tmp_path / name).mkdir()
            dc.get_example_patch().io.write(tmp_path / name / "a.h5", "dasdae")
        first, second = dc.spool(tmp_path), dc.spool(tmp_path)
        first.update(paths="live", progress=None)
        assert len(second) == 1

    def test_spool_update_paths(self, archive):
        """Spool.update passes paths, a single one included, to its indexer."""
        (archive.path / "live" / "a.h5").unlink()
        (archive.path / "old" / "a.h5").unlink()
        spool = dc.spool(archive.path).update(paths="live", progress=None)
        assert len(spool) == 1  # old/ waits for a full update

    def test_root_with_dotdot(self, archive):
        """A root opened through '..' still accepts paths under it."""
        detour = archive.path / "live" / ".." / "old" / ".."
        indexer = DBDirectoryIndexer(detour, index_path=archive.index_path)
        indexer.update(paths=["live"], progress=None)
        indexer.close()

    @pytest.mark.parametrize("paths", [None, ["a.h5"]])
    def test_missing_root_raises(self, tmp_path, paths):
        """An update of a vanished root raises rather than emptying."""
        data = tmp_path / "data"
        data.mkdir()
        dc.get_example_patch().io.write(data / "a.h5", "dasdae")
        index_path = tmp_path / "index.sqlite3"  # outside, so data can move
        indexer = DBDirectoryIndexer(data, index_path=index_path).update(progress=None)
        data.rename(tmp_path / "moved")
        with pytest.raises(FileNotFoundError):
            indexer.update(paths=paths, progress=None)
        indexer.close()

    @pytest.mark.parametrize(
        ("bad", "match"),
        [
            ("../elsewhere", "not inside the spool"),
            (".hidden", "is hidden"),
            ("live/a.h5/member", "inside the indexed source live/a.h5"),
        ],
    )
    def test_bad_paths_raise(self, archive, bad, match):
        """Paths outside the root, hidden, or inside a source are refused."""
        with pytest.raises(ValueError, match=match):
            archive.update(paths=[bad], progress=None)


class TestNameResolution:
    """Unknown names raise per the selector spec."""

    def test_unknown_name_raises(self, basic_dir_spool):
        """Names in neither namespace error clearly (#435)."""
        with pytest.raises(InvalidSpoolQueryError, match="neither an attribute"):
            basic_dir_spool.select(bad_dimension=(1, 2))

    @pytest.mark.parametrize("name", ["attr_names", "coord_names"])
    def test_a_selector_may_be_named_like_a_parameter(self, random_patch, name):
        """Every keyword is the caller's selector, not the resolver's."""
        spool = dc.spool([random_patch.update_attrs(**{name: "abc"})])
        assert len(spool.select(**{name: "abc"})) == 1
        assert len(spool.select(**{name: "nope"})) == 0

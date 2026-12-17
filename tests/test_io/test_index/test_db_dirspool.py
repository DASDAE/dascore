"""
Integration tests: directory spools running on the database index.

Exercises the full path — directory walk, scan, ingest, query, patch
loading, and chunk against real files.
"""

from __future__ import annotations

import os
import shutil
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

import dascore as dc
from dascore.constants import INDEX_NAME
from dascore.examples import spool_to_directory
from dascore.exceptions import InvalidIndexError, MissingOptionalDependencyError
from dascore.io._index import indexer as indexer_mod
from dascore.io.core import FiberIO


@pytest.fixture(scope="class")
def spool_directory(tmp_path_factory):
    """A directory of DASDAE files from the random example spool."""
    spool = dc.get_example_spool("random_das")
    return spool_to_directory(spool, path=tmp_path_factory.mktemp("db_spool"))


@pytest.fixture()
def db_spool(spool_directory):
    """A directory spool using its SQLite index."""
    spool = dc.spool(spool_directory)
    out = spool.update(progress=None)
    yield out
    out.indexer.close()


class TestDBDirectorySpools:
    """Directory spools wired to the database index."""

    def test_length(self, db_spool):
        """One entry per patch in the source spool."""
        assert len(db_spool) == 3

    def test_contents_columns(self, db_spool):
        """The contents df carries what the spool machinery needs."""
        df = db_spool.get_contents()
        for col in ("source_path", "time_min", "time_max", "time_step", "dims"):
            assert col in df.columns

    def test_load_patches(self, db_spool):
        """Every indexed patch is loadable and matches the source data."""
        source = dc.get_example_spool("random_das")
        source_starts = {patch.get_coord("time").min() for patch in source}
        loaded_starts = set()
        for patch in db_spool:
            assert patch.data.size > 0
            loaded_starts.add(patch.get_coord("time").min())
        assert loaded_starts == source_starts

    def test_select_time(self, db_spool):
        """Time select narrows the spool."""
        df = db_spool.get_contents()
        t0 = df["time_min"].min().to_datetime64()
        sub = db_spool.select(time=(t0, t0 + np.timedelta64(2, "s")))
        assert len(sub) >= 1
        patch = sub[0]
        assert patch.get_coord("time").max() <= t0 + np.timedelta64(2, "s")

    def test_chunk_merge(self, db_spool):
        """Contiguous patches merge with chunk(time=None)."""
        merged = db_spool.chunk(time=None)
        assert len(merged) == 1
        patch = merged[0]
        assert patch.data.ndim == 2

    def test_update_is_incremental(self, db_spool):
        """
        A second update with no changes rescans nothing.

        A performance guard (rule C): a rescan builds the same index, so the
        patch rows, which a rescan hands out anew, are its witness.
        """
        indexer = db_spool.indexer
        before = sorted(indexer._backend.query_rows())
        db_spool.update(progress=None)
        assert sorted(indexer._backend.query_rows()) == before


class TestUpdateLifecycle:
    """New, modified, and deleted files are tracked per source."""

    @pytest.fixture()
    def fresh(self, tmp_path):
        """A modifiable spool directory and database spool."""
        spool = dc.get_example_spool("random_das")
        path = spool_to_directory(spool, path=tmp_path / "data")
        out = dc.spool(path).update(progress=None)
        yield path, out
        out.indexer.close()

    def test_new_file_found(self, fresh):
        """A file added after indexing appears on the next update."""
        path, spool = fresh
        patch = dc.get_example_patch()
        patch.io.write(path / "new_file.hdf5", "dasdae")
        updated = spool.update(progress=None)
        assert len(updated) == 4

    def test_deleted_file_removed(self, fresh):
        """A deleted file's rows are dropped on the next update."""
        path, spool = fresh
        target = next(iter(path.glob("*.hdf5")))
        target.unlink()
        updated = spool.update(progress=None)
        assert len(updated) == 2

    def test_view_never_resolves_a_later_file(self, tmp_path):
        """
        A view held across an update never shows a file written after it.

        Deleting the file holding the top patch row used to free that row
        for the next new file, so the view resolved to the new file's patch.
        """
        patch = dc.get_example_patch()
        time = patch.get_coord("time")
        step = np.timedelta64(1, "s") + (time.max() - time.min())
        b = patch.update_coords(time_min=time.min() + step)
        # a different size, so the update cannot take c.h5 for a renamed b.h5
        c = (b * 0 + 7).select(distance=(0, 10), samples=True)
        c = c.update_coords(time_min=time.min() + 2 * step)
        dc.write(patch, tmp_path / "a.h5", "DASDAE")
        root = dc.spool(tmp_path).update(progress=None)
        try:
            # indexed after a.h5, so b.h5 holds the top patch row
            dc.write(b, tmp_path / "b.h5", "DASDAE")
            root.update(progress=None)
            view = root[1:2]
            assert view[0].equals(b)
            (tmp_path / "b.h5").unlink()
            dc.write(c, tmp_path / "c.h5", "DASDAE")
            root.update(progress=None)
            assert len(root) == 2
            assert len(view) == 0
        finally:
            root.indexer.close()

    def test_no_change_update_uses_narrow_projection(self, fresh, monkeypatch):
        """
        A no-op update reads only the stat columns, not the wide table.

        A performance guard (rule C): the wide read gives the same update.
        """
        _path, spool = fresh
        backend = spool.indexer._backend

        def _boom(self):
            raise AssertionError("wide get_sources() during no-change update")

        # A no-change update must not fetch the full sources table.
        monkeypatch.setattr(type(backend), "get_sources", _boom)
        reupdated = spool.update(progress=None)
        assert len(reupdated) == 3


def _write_in_walk_order(directory, patches, staging):
    """
    Write patches to files the directory walk visits in their order.

    A directory lists its entries in an order of the filesystem's choosing,
    so the files are created empty, and filled in place once it is known.
    Returns the file names in walk order.
    """
    names = {f"{num}.h5" for num in range(len(patches))}
    for name in names:
        (directory / name).touch()
    walked = [x.name for x in os.scandir(directory) if x.name in names]
    staging.mkdir()
    for patch, name in zip(patches, walked, strict=True):
        patch.io.write(staging / name, "dasdae")
        shutil.copyfile(staging / name, directory / name)
    return walked


@pytest.fixture()
def dasdae_scan(monkeypatch):
    """
    Replace the DASDAE reader's scan, returning a setter and the real one.

    The batch tests need a scan to stop or fail on a chosen file, which no
    public call does.
    """
    fiber_io = type(FiberIO.manager.get_fiberio(format="DASDAE", version="2"))
    real = fiber_io.scan

    def set_scan(func):
        monkeypatch.setattr(fiber_io, "scan", func)

    return set_scan, real


class TestBatchedUpdate:
    """
    An update writes the sources it scans a batch at a time.

    Each test cuts the batch, which nothing public sets, so a few files span
    several batches.
    """

    @pytest.fixture()
    def small(self):
        """A small patch, and the time step between files made from it."""
        patch = dc.get_example_patch("random_das", shape=(4, 20))
        return patch, np.timedelta64(1, "m")

    def test_interrupted_update_resumes(self, tmp_path, small, dasdae_scan):
        """
        An interrupted first update keeps the batches it wrote, and is not
        marked done; the next update walks everything, scans only the rest,
        and orders the patches by time.
        """
        patch, step = small
        start = patch.get_coord("time").min()
        data = tmp_path / "data"
        data.mkdir()
        # the later a file is walked, the earlier its data, so the ordinals
        # the batches are written with disagree with time
        patches = [patch.update_coords(time_min=start - n * step) for n in range(6)]
        walked = _write_in_walk_order(data, patches, tmp_path / "staging")
        set_scan, real = dasdae_scan
        scanned, stop = [], [3]

        def scan(self, resource, **kwargs):
            if len(scanned) in stop:
                raise KeyboardInterrupt
            scanned.append(Path(resource.filename).name)
            return real(self, resource, **kwargs)

        set_scan(scan)
        with mock.patch.object(indexer_mod, "_UPDATE_BATCH", 2):
            first = dc.spool(data)
            try:
                with pytest.raises(KeyboardInterrupt):
                    first.update(progress=None)
            finally:
                first.indexer.close()
            # The first batch is written; the third file was scanned but its
            # batch was not. Nothing marks the index complete.
            with pytest.raises(InvalidIndexError, match="first update"):
                dc.spool(index=data / INDEX_NAME)
            scanned.clear(), stop.clear()
            with pytest.warns(UserWarning, match="ignoring paths"):
                spool = dc.spool(data).update(paths=walked[0], progress=None)
        try:
            assert scanned == walked[2:]
            assert len(spool) == 6
            assert len(dc.spool(index=data / INDEX_NAME)) == 6
            # Contents sort by time whatever the ordinals say, which decide
            # only between ties, so the ordinals are read from the index.
            times = spool.get_contents().set_index("source_path")["time_min"]
            sources = spool.indexer._backend.get_sources().sort_values("ordinal")
            assert times[sources["source_path"]].is_monotonic_increasing
        finally:
            spool.indexer.close()

    def test_batch_kept_before_patchless_files(self, tmp_path, small, dasdae_scan):
        """
        A batch is written once the scan moves past it, though the files
        after it give no patch, so an update interrupted among them keeps it.
        """
        patch, _ = small
        data = tmp_path / "data"
        data.mkdir()
        walked = _write_in_walk_order(data, [patch] * 5, tmp_path / "staging")
        # rewritten in place, so the walk order stays
        for name in walked[2:4]:
            (data / name).write_text("not fiber data")
        set_scan, real = dasdae_scan
        scanned, stop = [], [walked[4]]

        def scan(self, resource, **kwargs):
            name = Path(resource.filename).name
            if name in stop:
                raise KeyboardInterrupt
            scanned.append(name)
            return real(self, resource, **kwargs)

        set_scan(scan)
        with mock.patch.object(indexer_mod, "_UPDATE_BATCH", 2):
            first = dc.spool(data)
            try:
                with pytest.raises(KeyboardInterrupt):
                    first.update(progress=None)
            finally:
                first.indexer.close()
            scanned.clear(), stop.clear()
            spool = dc.spool(data).update(progress=None)
        try:
            assert scanned == walked[4:]
            assert len(spool) == 3
        finally:
            spool.indexer.close()

    def test_resume_under_another_snap(self, tmp_path, small, dasdae_scan):
        """
        An interrupted first update resumed under another snap starts again,
        so no file keeps the snap the interrupted update read it with.
        """
        patch, step = small
        start = patch.get_coord("time").min()
        for num in range(6):
            new = patch.update_coords(time_min=start + num * step)
            new.io.write(tmp_path / f"{num}.h5", "dasdae")
        set_scan, real = dasdae_scan
        snaps, interrupt = [], [True]

        def scan(self, resource, **kwargs):
            if interrupt and len(snaps) == 2:
                raise KeyboardInterrupt
            snaps.append(kwargs.get("snap"))
            return real(self, resource, **kwargs)

        set_scan(scan)
        with mock.patch.object(indexer_mod, "_UPDATE_BATCH", 2):
            first = dc.spool(tmp_path)
            try:
                # the first batch is written as the scan reaches the third file
                with pytest.raises(KeyboardInterrupt):
                    first.update(progress=None)
            finally:
                first.indexer.close()
            snaps.clear(), interrupt.clear()
            with pytest.warns(UserWarning, match="rescanning"):
                spool = dc.spool(tmp_path, snap=False).update(progress=None)
        try:
            assert snaps == [False] * 6
            assert len(spool) == 6
        finally:
            spool.indexer.close()

    # A pool splits the sources into about four batches a worker, so one
    # worker takes the five sources here at most two at a time.
    @pytest.mark.parametrize(
        ("batch", "workers"), [(1, None), (2, None), (3, None), (1, 1), (2, 1)]
    )
    def test_sources_across_boundaries(self, tmp_path, small, batch, workers):
        """
        A file of several patches and a directory-format store each land in
        one batch, wherever the batches break, serially or in workers.
        """
        expected = ["a.h5", "several.h5", "several.h5", "store.zarr", "sub/b.h5"]
        pytest.importorskip("zarr")
        patch, step = small
        start = patch.get_coord("time").min()
        times = [start + n * step for n in range(5)]
        dc.write(patch.update_coords(time_min=times[0]), tmp_path / "a.h5", "dasdae")
        several = dc.spool([patch.update_coords(time_min=x) for x in times[1:3]])
        dc.write(several, tmp_path / "several.h5", "dasdae")
        patch.update_coords(time_min=times[3]).io.write(tmp_path / "store.zarr", "zarr")
        (tmp_path / "sub").mkdir()
        patch.update_coords(time_min=times[4]).io.write(
            tmp_path / "sub" / "b.h5", "dasdae"
        )
        (tmp_path / "notes.txt").write_text("not fiber data")
        with mock.patch.object(indexer_mod, "_UPDATE_BATCH", batch):
            spool = dc.spool(tmp_path)
            try:
                if workers is None:
                    spool.update(progress=None)
                else:
                    with ThreadPoolExecutor(workers) as client:
                        spool.update(progress=None, client=client)
                assert sorted(spool.get_contents()["source_path"]) == expected
                # every source, the text file too, was stored, so none is
                # scanned again (a performance guard, rule C): a rescan
                # writes its rows anew, which changes the index file
                assert len(spool.indexer._backend.get_sources()) == 5
                before = spool.indexer.index_path.read_bytes()
                spool.update(progress=None)
                assert spool.indexer.index_path.read_bytes() == before
            finally:
                spool.indexer.close()

    def test_missing_dependency_stores_nothing(self, tmp_path, small, dasdae_scan):
        """
        Files skipped for a missing optional dependency, in an update which
        found no patch and so raised, are stored in no batch, so the next
        update scans them again.
        """
        patch, _ = small
        for num in range(3):
            patch.io.write(tmp_path / f"{num}.h5", "dasdae")
        set_scan, real = dasdae_scan

        def scan(*args, **kwargs):
            raise MissingOptionalDependencyError("x is not installed")

        set_scan(scan)
        with mock.patch.object(indexer_mod, "_UPDATE_BATCH", 1):
            first = dc.spool(tmp_path)
            try:
                with pytest.raises(MissingOptionalDependencyError):
                    first.update(progress=None)
            finally:
                first.indexer.close()
            set_scan(real)
            spool = dc.spool(tmp_path).update(progress=None)
        try:
            assert len(spool) == 3
        finally:
            spool.indexer.close()

    def test_missing_dependency_after_interrupt(self, tmp_path, small, dasdae_scan):
        """
        A first update interrupted after its readable files were written,
        resumed over files an optional dependency is missing for, warns and
        finishes, as one uninterrupted update does.
        """
        patch, step = small
        start = patch.get_coord("time").min()
        patches = [patch.update_coords(time_min=start + n * step) for n in range(4)]
        data = tmp_path / "data"
        data.mkdir()
        walked = _write_in_walk_order(data, patches, tmp_path / "staging")
        set_scan, real = dasdae_scan

        def scan_then(error):
            def scan(self, resource, **kwargs):
                if Path(resource.filename).name in walked[2:]:
                    raise error
                return real(self, resource, **kwargs)

            return scan

        with mock.patch.object(indexer_mod, "_UPDATE_BATCH", 1):
            set_scan(scan_then(KeyboardInterrupt))
            first = dc.spool(data)
            try:
                with pytest.raises(KeyboardInterrupt):
                    first.update(progress=None)
            finally:
                first.indexer.close()
            set_scan(scan_then(MissingOptionalDependencyError("x is not installed")))
            with pytest.warns(UserWarning, match="additional packages"):
                spool = dc.spool(data).update(progress=None)
            try:
                assert len(spool) == 2
                set_scan(real)
                assert len(spool.update(progress=None, retry_unreadable=True)) == 4
            finally:
                spool.indexer.close()

    def test_missing_dependency_in_written_batch(self, tmp_path, small, dasdae_scan):
        """
        A file skipped for a missing optional dependency, in a batch written
        before later ones found patches, is warned about once at the end and
        stored as unread, as a single write stored it: only
        retry_unreadable scans it again.
        """
        patch, step = small
        start = patch.get_coord("time").min()
        patches = [patch.update_coords(time_min=start + n * step) for n in range(4)]
        data = tmp_path / "data"
        data.mkdir()
        walked = _write_in_walk_order(data, patches, tmp_path / "staging")
        set_scan, real = dasdae_scan

        def scan(self, resource, **kwargs):
            if Path(resource.filename).name == walked[0]:
                raise MissingOptionalDependencyError("x is not installed")
            return real(self, resource, **kwargs)

        set_scan(scan)
        with mock.patch.object(indexer_mod, "_UPDATE_BATCH", 1):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                spool = dc.spool(data).update(progress=None)
            try:
                missing = [x for x in caught if "additional packages" in str(x.message)]
                assert len(missing) == 1
                assert "(1 files)" in str(missing[0].message)
                assert len(spool) == 3
                set_scan(real)
                assert len(spool.update(progress=None)) == 3
                assert len(spool.update(progress=None, retry_unreadable=True)) == 4
            finally:
                spool.indexer.close()

"""
Tests for hive-style path attributes on directory spools.

key=value directory segments become string attrs in the index,
override file-declared attrs, stamp onto loaded patches, and survive
directory renames without content rescans. The source's own name --
the last path segment -- is never parsed.
"""

from __future__ import annotations

import copy
import os
import pickle
import shutil
import sqlite3
import warnings

import numpy as np
import pytest

import dascore as dc
from dascore.examples import inventory_patch_pair, spool_to_directory
from dascore.io._index import indexer as indexer_mod
from dascore.io._index import ingest
from dascore.io._index.schema import INDEX_VERSION
from dascore.io.core import FiberIO
from dascore.io.utils import slice_dataset
from dascore.utils.downloader import fetch
from dascore.utils.io import BinaryReader
from dascore.utils.paths import parse_hive_path_attrs
from tests.test_io.test_xml_binary.test_xml_binary import metadata

# The literal version stamped on indexes built while file names still
# contributed attrs. Spelled out rather than derived from INDEX_VERSION,
# so that retiring the parse without moving the version is a failure.
_SOURCE_NAME_INDEX_VERSION = 10


def _parse_including_name(rel_posix):
    """The parser as it was when file names counted."""
    out = parse_hive_path_attrs(rel_posix)
    name = rel_posix.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    return out | parse_hive_path_attrs(f"{name}/x")


def _stamp_index_version(directory, version):
    """Write an index version onto a directory's index, then let go."""
    # close explicitly: sqlite3's context manager only wraps the
    # transaction, and a lingering handle blocks the rebuild's
    # unlink on Windows.
    con = sqlite3.connect(directory / ".dascore_index.sqlite3")
    try:
        con.execute("UPDATE meta_data SET index_version = ?", (version,))
        con.commit()
    finally:
        con.close()


@pytest.fixture()
def scan_calls(monkeypatch):
    """Record the scans an update makes (the content-rescan choke point)."""
    calls = []
    real = indexer_mod._iter_scan_steps

    def wrapper(*args, **kwargs):
        calls.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(indexer_mod, "_iter_scan_steps", wrapper)
    return calls


def _overwrite_head(path, head=bytes(8)):
    """
    Overwrite a file's first bytes, its HDF5 signature, keeping its size and
    mtime, so a move still matches it while a rescan finds no patches; return
    the bytes overwritten.
    """
    stat = os.stat(path)
    with open(path, "r+b") as handle:
        old = handle.read(len(head))
        handle.seek(0)
        handle.write(head)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    return old


@pytest.fixture()
def hive_dir(tmp_path):
    """One patch under network=XX/station=A/cable=north__tag=raw."""
    sub = tmp_path / "network=XX" / "station=A" / "cable=north__tag=raw"
    sub.mkdir(parents=True)
    patch = dc.get_example_patch()
    patch.io.write(sub / "das_file.h5", "dasdae")
    return tmp_path


@pytest.fixture()
def hive_spool(hive_dir):
    """An updated directory spool over the hive tree."""
    spool = dc.spool(hive_dir).update(progress=None)
    yield spool
    spool.indexer.close()


class TestParseHivePathAttrs:
    """The pure path parser."""

    def test_directory_segments(self):
        """Plain hive layout parses each directory."""
        out = parse_hive_path_attrs("network=XX/station=A/file.h5")
        assert out == {"network": "XX", "station": "A"}

    def test_several_pairs_in_one_segment(self):
        """One directory can hold several __-separated pairs."""
        out = parse_hive_path_attrs("cable=north__tag=raw/file.h5")
        assert out == {"cable": "north", "tag": "raw"}

    def test_source_name_is_not_parsed(self):
        """The last segment names the source, so it contributes nothing."""
        assert parse_hive_path_attrs("cable=north.h5") == {}
        assert parse_hive_path_attrs("dir/cable=north") == {}

    def test_value_ending_in_an_extension_survives(self):
        """
        A directory value keeps a trailing dotted token.

        Telling "XX.R2D1..RAW" from a file extension is the ambiguity
        which keeps the source's own name out of the parse.
        """
        out = parse_hive_path_attrs("acquisition_key=XX.R2D1..RAW/f.h5")
        assert out == {"acquisition_key": "XX.R2D1..RAW"}

    def test_percent_decoding(self):
        """Keys/values decode after splitting so %3D survives."""
        out = parse_hive_path_attrs("a%20b=c%3Dd/file.h5")
        assert out == {"a b": "c=d"}

    def test_deepest_wins(self):
        """A repeated key takes the deepest value."""
        out = parse_hive_path_attrs("station=A/station=B/file.h5")
        assert out == {"station": "B"}

    def test_empty_key_or_value_skipped(self):
        """'=x' and 'x=' segments contribute nothing."""
        assert parse_hive_path_attrs("=x/y=/file.h5") == {}

    def test_hive_null_sentinel_skipped(self):
        """Hive's NULL partition sentinel means missing."""
        out = parse_hive_path_attrs("station=__HIVE_DEFAULT_PARTITION__/f.h5")
        assert out == {}

    def test_no_pairs(self):
        """Paths without = parse to nothing."""
        assert parse_hive_path_attrs("plain/dir/file.h5") == {}
        assert parse_hive_path_attrs(".") == {}
        assert parse_hive_path_attrs("file.h5") == {}

    def test_value_keeps_second_equals(self):
        """Only the first = splits; the rest stays in the value."""
        assert parse_hive_path_attrs("a=b=c/f.h5") == {"a": "b=c"}

    def test_numeric_value_keeps_fraction(self):
        """Nothing is stripped from a directory value."""
        assert parse_hive_path_attrs("depth=1.5/f.h5") == {"depth": "1.5"}
        assert parse_hive_path_attrs("depth=1.5/deeper/f.h5") == {"depth": "1.5"}


class TestHiveIndexing:
    """Hive attrs land in the index and drive selection."""

    def test_contents_columns(self, hive_spool):
        """Every directory segment appears as a string column."""
        df = hive_spool.get_contents()
        row = df.iloc[0]
        assert row["network"] == "XX"
        assert row["station"] == "A"
        assert row["cable"] == "north"
        assert row["tag"] == "raw"

    def test_select_equality_and_glob(self, hive_spool):
        """Select supports equality and glob on hive attrs."""
        assert len(hive_spool.select(station="A")) == 1
        assert len(hive_spool.select(station="nope")) == 0
        assert len(hive_spool.select(cable="nor*")) == 1

    def test_non_hive_spool_unaffected(self, tmp_path):
        """A plain directory spool gains no hive columns."""
        patch = dc.get_example_patch()
        patch.io.write(tmp_path / "plain_file.h5", "dasdae")
        spool = dc.spool(tmp_path).update(progress=None)
        try:
            assert len(spool) == 1
            assert "cable" not in spool.get_contents().columns
        finally:
            spool.indexer.close()


class TestHiveWins:
    """Path attrs override file-declared attrs."""

    @pytest.fixture()
    def conflict_spool(self, tmp_path):
        """File says station=B but lives under station=A."""
        sub = tmp_path / "station=A"
        sub.mkdir()
        patch = dc.get_example_patch().update_attrs(station="B")
        patch.io.write(sub / "conflict.h5", "dasdae")
        with pytest.warns(UserWarning, match="override attrs"):
            spool = dc.spool(tmp_path).update(progress=None)
        yield spool
        spool.indexer.close()

    def test_index_shows_path_value(self, conflict_spool):
        """The contents show the path's value."""
        assert conflict_spool.get_contents()["station"].iloc[0] == "A"

    def test_loaded_patch_shows_path_value(self, conflict_spool):
        """The loaded patch also shows the path's value."""
        assert conflict_spool[0].attrs.station == "A"

    def test_override_names_the_key_and_a_path(self, tmp_path):
        """
        The warning says which name and where, once for the archive.

        A layout disagreeing with every file it holds is a legitimate
        correction and a common mistake, and the two look identical from
        inside; naming one path is enough to go and look.
        """
        sub = tmp_path / "station=A"
        sub.mkdir()
        patch = dc.get_example_patch().update_attrs(station="B")
        for name in ("one.h5", "two.h5"):
            patch.io.write(sub / name, "dasdae")
        with pytest.warns(UserWarning, match="override attrs") as record:
            spool = dc.spool(tmp_path).update(progress=None)
        overrides = [x for x in record if "override attrs" in str(x.message)]
        assert len(overrides) == 1
        assert "'station'" in str(overrides[0].message)
        assert "station=A" in str(overrides[0].message)
        spool.indexer.close()

    def test_agreeing_path_is_silent(self, tmp_path):
        """Restating what the file already says overrides nothing."""
        sub = tmp_path / "station=A"
        sub.mkdir()
        patch = dc.get_example_patch().update_attrs(station="A")
        patch.io.write(sub / "agree.h5", "dasdae")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            spool = dc.spool(tmp_path).update(progress=None)
        assert not [x for x in caught if "override attrs" in str(x.message)]
        assert spool.get_contents()["station"].iloc[0] == "A"
        spool.indexer.close()

    def test_unstated_attr_is_silent(self, tmp_path):
        """A name the file never states is not one the path overrides."""
        sub = tmp_path / "cable=north"
        sub.mkdir()
        dc.get_example_patch().io.write(sub / "quiet.h5", "dasdae")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            spool = dc.spool(tmp_path).update(progress=None)
        assert not [x for x in caught if "override attrs" in str(x.message)]
        assert spool.get_contents()["cable"].iloc[0] == "north"
        spool.indexer.close()


@pytest.mark.wasm_skip
class TestPatchStamping:
    """Hive attrs reach loaded patches in every load path."""

    def test_getitem(self, hive_spool):
        """spool[i] carries the hive attrs."""
        patch = hive_spool[0]
        assert patch.attrs.network == "XX"
        assert patch.attrs.station == "A"
        assert patch.attrs["cable"] == "north"

    def test_chunked(self, tmp_path):
        """Patches from a chunked spool keep hive attrs."""
        sub = tmp_path / "network=XX"
        sub.mkdir()
        spool_to_directory(dc.get_example_spool("random_das"), path=sub)
        spool = dc.spool(tmp_path).update(progress=None)
        try:
            merged = spool.chunk(time=None)
            assert merged[0].attrs.network == "XX"
        finally:
            spool.indexer.close()

    @pytest.mark.parametrize("dim, size", [("time", 2), ("distance", 100)])
    def test_trimmed_chunk(self, hive_spool, dim, size):
        """Read hints must not filter file attrs using the path's overrides."""
        original = hive_spool[0]
        chunked = hive_spool.select(tag="raw").chunk(**{dim: size})
        contents = chunked.get_contents()
        assert len(chunked) > 1
        for index, row in contents.iterrows():
            patch = chunked[index]
            expected = original.select(**{dim: (row[f"{dim}_min"], row[f"{dim}_max"])})
            assert patch.coords == expected.coords
            np.testing.assert_array_equal(patch.data, expected.data)
            assert patch.attrs.tag == "raw"
            assert patch.attrs.network == "XX"
            assert patch.attrs.station == "A"

    def test_inventory_selection(self, tmp_path):
        """Inventory channel selection loads a path-identified acquisition."""
        patch, inventory = inventory_patch_pair()
        sub = tmp_path / f"acquisition_key={patch.attrs.acquisition_key}"
        sub.mkdir()
        patch.update_attrs(acquisition_key="").io.write(sub / "patch.h5", "dasdae")
        spool = dc.spool(tmp_path).update(progress=None).attach_inventory(inventory)
        try:
            selected = spool.select(zone="north")
            expected = (
                dc.spool(patch).attach_inventory(inventory).select(zone="north")[0]
            )
            assert len(selected) == 1
            actual = selected[0]
            assert actual.shape != patch.shape
            assert actual.coords == expected.coords
            np.testing.assert_array_equal(actual.data, expected.data)
            assert actual.attrs.acquisition_key == patch.attrs.acquisition_key
        finally:
            spool.indexer.close()

    def test_union(self, hive_spool, tmp_path_factory):
        """Union spools keep hive attrs in contents and patches."""
        other_dir = tmp_path_factory.mktemp("other") / "station=Z"
        other_dir.mkdir()
        dc.get_example_patch().io.write(other_dir / "other.h5", "dasdae")
        other = dc.spool(other_dir.parent).update(progress=None)
        try:
            union = hive_spool + other
            stations = set(union.get_contents()["station"])
            assert stations == {"A", "Z"}
            assert {p.attrs.station for p in union} == {"A", "Z"}
        finally:
            other.indexer.close()

    def test_pickle_roundtrip(self, hive_spool):
        """Pickled spools keep hive attrs on loaded patches."""
        loaded = pickle.loads(pickle.dumps(hive_spool))
        assert loaded[0].attrs.station == "A"


# Two hive folders, and one plain folder whose rows state no path attrs.
_LAYOUTS = {"hive": ("station=A", "station=B"), "plain": ("plain",)}


def _overlapping_spools(root, folders, file_format="DASDAE", extension="hdf5"):
    """
    Two overlapping files in each folder: their directory spool, and a
    memory spool of the patches it loads.

    The folders start apart. Outputs which start together come in the order
    the files are listed in, which is the file system's to say.
    """
    patches = dc.get_example_spool("random_das", length=2, time_gap=-2)
    if file_format == "segy":  # the one other dimension it writes
        patches = dc.spool([x.rename_coords(distance="channel") for x in patches])
    for num, folder in enumerate(folders):
        (root / folder).mkdir()
        shift = dc.to_timedelta64(num)  # SEG-Y keeps whole seconds
        moved = [
            x.update_coords(time_min=x.get_coord("time").min() + shift) for x in patches
        ]
        spool_to_directory(dc.spool(moved), root / folder, file_format, extension)
    directory = dc.spool(root).update(progress=None)
    return directory, dc.spool(list(directory))


def _assert_same_patches(directory, memory):
    """Both spools load the same patches, ids and all, and compare equal."""
    for got, want in zip(directory, memory, strict=True):
        np.testing.assert_array_equal(got.data, want.data)
        assert got.attrs.data_id == want.attrs.data_id
        assert got.attrs.origin_id == want.attrs.origin_id
    assert directory == memory


@pytest.fixture()
def reads_another(monkeypatch, tmp_path_factory):
    """
    Return a function which puts a file in a folder whose reader reads another.

    It gives that other file's patch, and a list of the ids it is read with.
    With `defer` the reader answers with a spool of the other file.
    """
    monkeypatch.setattr(FiberIO, "manager", copy.deepcopy(FiberIO.manager))
    path = tmp_path_factory.mktemp("another") / "other.h5"
    dc.get_example_patch().io.write(path, "dasdae")
    seen = []

    class _ReadsAnother(FiberIO):
        """Its file is a name; its patch is that of another file."""

        name = "_TEST_READS_ANOTHER"
        version = "1"

        def get_version(self, resource: BinaryReader, **kwargs):
            return "1" if resource.read(7) == b"another" else None

        def get_metadata(self, resource, *, snap=True):
            patch = dc.read(path)[0]
            seen.append(patch.attrs.data_id)
            return [dc.get_example_patch().drop_data()]

        def read_array(self, resource, windows=(), key=""):
            return slice_dataset(dc.get_example_patch().data, windows)

    class _DefersToAnother(_ReadsAnother):
        """Likewise, and it leaves the reading to a spool."""

        name = "_TEST_DEFERS_TO_ANOTHER"

        def get_version(self, resource: BinaryReader, **kwargs):
            return "1" if resource.read(7) == b"defers." else None

        def read(self, resource, **kwargs):
            return dc.spool(path)

    def put(folder, defer):
        folder.mkdir()
        (folder / "a.txt").write_bytes(b"defers." if defer else b"another")
        return dc.read(path)[0], seen

    return put


@pytest.mark.wasm_skip
class TestHiveIds:
    """
    A file under hive folders has one id, however its patch is reached.

    The folders restate the patch, so its id is not the file's. The index's
    rows, the loaded patch, its cuts and its merges all name that patch, and
    a directory spool gives what a memory spool of its patches gives.
    """

    @pytest.fixture(scope="class", params=list(_LAYOUTS))
    @classmethod
    def spools(cls, request, tmp_path_factory):
        """The two spools of a layout's DASDAE files."""
        root = tmp_path_factory.mktemp(request.param)
        directory, memory = _overlapping_spools(root, _LAYOUTS[request.param])
        yield directory, memory
        directory.indexer.close()

    def test_contents_name_the_loaded_patches(self, spools):
        """Each row states its patch's id, and that id finds the patch."""
        directory, memory = spools
        _assert_same_patches(directory, memory)
        ids = [x.attrs.data_id for x in directory]
        assert directory.get_contents()["data_id"].tolist() == ids
        for num, data_id in enumerate(ids):
            (found,) = directory.select(data_id=data_id)
            assert found == directory[num]
        assert len(directory.select(data_id=ids[:2])) == 2

    def test_rows_sort_by_the_id_they_state(self, spools):
        """Sorting by id orders the rows by the ids they show."""
        ids = spools[0].sort("data_id").get_contents()["data_id"].tolist()
        assert ids == sorted(ids)

    def test_a_folder_names_its_files_apart(self, tmp_path):
        """One stored patch under two folders is two patches."""
        patch = dc.get_example_patch()
        for folder in _LAYOUTS["hive"]:
            (tmp_path / folder).mkdir()
            patch.io.write(tmp_path / folder / "file.h5", "dasdae")
        spool = dc.spool(tmp_path).update(progress=None)
        ids = [x.attrs.data_id for x in spool]
        # named as the same change made by hand
        stated = [patch.update_attrs(station=x).attrs.data_id for x in "AB"]
        assert ids == stated and len({*ids, patch.attrs.data_id}) == 3
        # where the data came from is the file's to say
        assert {x.attrs.origin_id for x in spool} == {patch.attrs.origin_id}
        spool.indexer.close()

    def test_a_restated_value_is_named_alike(self, tmp_path):
        """
        A folder which repeats what its file says still names the patch.

        The row holds the folder's value over the file's, so it cannot tell
        the two cases apart, and must still name the patch it loads.
        """
        (tmp_path / "station=A").mkdir()
        patch = dc.get_example_patch().update_attrs(station="A")
        patch.io.write(tmp_path / "station=A" / "file.h5", "dasdae")
        spool = dc.spool(tmp_path).update(progress=None)
        (stated,) = spool.get_contents()["data_id"]
        assert spool[0].attrs.data_id == stated != patch.attrs.data_id
        # nor does it matter whether ids are kept track of as it loads
        with dc.config_context(patch_provenance="disabled"):
            assert spool[0].attrs.data_id == stated
        spool.indexer.close()

    @pytest.mark.parametrize("folder", [x[0] for x in _LAYOUTS.values()])
    @pytest.mark.parametrize("kind", ["store", "own-read", "repeated-label"])
    def test_a_cut_no_source_describes(self, tmp_path, kind, folder):
        """
        A cut is one of the restated patch though its source names no window.

        A directory-format store's source describes none, nor does that of a
        reader which reads for itself, and samples chosen by labels which
        repeat are not known to be one run.
        """
        path, patch = tmp_path / folder, dc.get_example_patch()
        path.mkdir()
        if kind == "store":
            pytest.importorskip("zarr")
            patch.io.write(path / "a.zarr", "zarr")
        elif kind == "own-read":
            pytest.importorskip("google.protobuf")
            shutil.copy(fetch("sintela_protobuf_1.pb"), path)
        else:
            time = patch.get_array("time").copy()
            time[1000] = time[999]
            patch.update_coords(time=time).io.write(path / "a.h5", "dasdae")
        directory = dc.spool(tmp_path).update(progress=None)
        memory = dc.spool(list(directory))
        time = memory[0].get_array("time")
        window = (time[len(time) // 10], time[len(time) // 2])
        _assert_same_patches(directory.select(time=window), memory.select(time=window))
        directory.indexer.close()

    def test_only_the_row_s_own_file_is_restated(self, tmp_path, reads_another):
        """Another file which a reader reads on its way keeps its own id."""
        other, seen = reads_another(tmp_path / "station=A", defer=False)
        spool = dc.spool(tmp_path).update(progress=None)
        seen.clear()
        patch = spool[0]
        assert patch.attrs.station == "A"
        assert seen == [other.attrs.data_id]
        assert patch.attrs.data_id == spool.get_contents()["data_id"][0]
        spool.indexer.close()

    def test_a_patch_the_read_did_not_name(self, tmp_path, reads_another):
        """A reader which answers with a spool of its own is restated after."""
        other, _ = reads_another(tmp_path / "station=A", defer=True)
        spool = dc.spool(tmp_path).update(progress=None)
        stated = other.update_attrs(station="A")
        assert spool[0].attrs.data_id == stated.attrs.data_id != other.attrs.data_id
        spool.indexer.close()

    def test_a_union_keeps_the_ids(self, spools, random_patch):
        """Rows copied to another index name the same patches."""
        directory = spools[0]
        union = directory + dc.spool(random_patch)
        ids = [x.attrs.data_id for x in union]
        assert ids[:-1] == [x.attrs.data_id for x in directory]
        assert union.get_contents()["data_id"].tolist() == ids

    def test_a_selection_reads_its_window(self, spools, monkeypatch):
        """
        A selection reads only its window of each file, named as in memory.

        A performance guard: reading the whole file and cutting it after
        gives the same patch, only slower, so the bounds each read is given
        are its only witness.
        """
        directory, memory = spools
        start = directory.get_contents()["time_min"].min()
        window = (start + dc.to_timedelta64(1), start + dc.to_timedelta64(3))
        read, bounds = dc.read, []

        def recording_read(*args, **kwargs):
            bounds.append(kwargs.get("time"))
            return read(*args, **kwargs)

        selected = directory.select(time=window)
        with monkeypatch.context() as patched:
            patched.setattr("dascore.io._index.catalog.dc.read", recording_read)
            assert len(list(selected)) == len(bounds) > 0
        assert all(x is not None for x in bounds)
        _assert_same_patches(selected, memory.select(time=window))

    @pytest.mark.parametrize(
        "view",
        [
            lambda x: x.chunk(time=2),
            lambda x: x.chunk(time=None),
            lambda x: x.chunk(time=3).chunk(time=1),
            lambda x: x.select(distance=(10, 50)).chunk(time=None),
            lambda x: x.select(distance=(2, 9), samples=True),
        ],
        ids=["pieces", "merge", "twice", "select-then-merge", "samples"],
    )
    def test_views(self, spools, view):
        """Each view gives the same patches from either spool."""
        directory, memory = spools
        _assert_same_patches(view(directory), view(memory))

    @pytest.mark.parametrize("layout", list(_LAYOUTS))
    def test_a_merge_of_files_read_as_patches(self, tmp_path, layout):
        """
        A merge cuts the later of two overlapping files, named as in memory.

        SEG-Y's rows do not hold every attr its patches state, so a merge
        reads each member from its file, the cut one as its window.
        """
        pytest.importorskip("segyio")
        directory, memory = _overlapping_spools(
            tmp_path, _LAYOUTS[layout], "segy", "segy"
        )
        try:
            merged = directory.chunk(time=None)
            assert len(merged) == len(_LAYOUTS[layout])
            _assert_same_patches(merged, memory.chunk(time=None))
        finally:
            directory.indexer.close()


class TestMoveDetection:
    """Renames rewrite the index without content rescans."""

    def test_directory_rename_no_rescan(self, hive_spool, hive_dir):
        """
        Renaming a partition directory never re-reads file contents, so a
        file no scan can read keeps its row until it is read again. That the
        rows are the same rows is asked of the frame (rule E).
        """
        ids_before = list(hive_spool._df["_patch_row"])
        name = "cable=north__tag=raw/das_file.h5"
        head = _overwrite_head(hive_dir / "network=XX" / "station=A" / name)
        (hive_dir / "network=XX" / "station=A").rename(
            hive_dir / "network=XX" / "station=Q"
        )
        updated = hive_spool.update(progress=None)
        df = updated.get_contents()
        assert df["station"].iloc[0] == "Q"
        assert df["source_path"].iloc[0].startswith("network=XX/station=Q/")
        # the moved file's id is unknown until it is read again
        assert not df["data_id"].iloc[0]
        # patch/coord rows survived: same patch identity
        assert list(updated._df["_patch_row"]) == ids_before
        _overwrite_head(hive_dir / "network=XX" / "station=Q" / name, head)
        assert updated[0].attrs.station == "Q"

    def test_added_key_is_a_pure_move(self, hive_spool, hive_dir):
        """
        Adding a key to an existing segment never re-reads contents, so a
        file no scan can read keeps its row.
        """
        old = hive_dir / "network=XX" / "station=A" / "cable=north__tag=raw"
        _overwrite_head(old / "das_file.h5")
        old.rename(old.with_name("cable=north__tag=raw__phase=2"))
        updated = hive_spool.update(progress=None)
        assert updated.get_contents()["phase"].iloc[0] == "2"

    def test_removed_key_triggers_rescan(self, hive_spool, hive_dir):
        """Dropping a hive key needs the file's own value back: rescan."""
        old = hive_dir / "network=XX" / "station=A" / "cable=north__tag=raw"
        old.rename(old.with_name("cable=north"))
        updated = hive_spool.update(progress=None)
        df = updated.get_contents()
        # the file itself declares a tag; with the path key gone it returns
        assert df["tag"].iloc[0] == dc.get_example_patch().attrs.tag

    def test_ambiguous_stats_fall_back_to_rescan(self, tmp_path, scan_calls):
        """
        Twin files with identical stats are rescanned, not guessed.

        A guard that keeps its spy: the twins hold the same patch, so a guess
        gives the same index, and the one scan covering both is a cost; the
        scans made are its only witness.
        """
        patch = dc.get_example_patch()
        patch.io.write(tmp_path / "twin_a.h5", "dasdae")
        patch.io.write(tmp_path / "twin_b.h5", "dasdae")
        stat = (tmp_path / "twin_a.h5").stat()
        os.utime(tmp_path / "twin_b.h5", ns=(stat.st_atime_ns, stat.st_mtime_ns))
        if (tmp_path / "twin_a.h5").stat().st_size != (
            tmp_path / "twin_b.h5"
        ).stat().st_size:
            pytest.skip("twin files did not serialize to equal sizes")
        spool = dc.spool(tmp_path).update(progress=None)
        try:
            scan_calls.clear()
            sub = tmp_path / "tag=x"
            sub.mkdir()
            (tmp_path / "twin_a.h5").rename(sub / "twin_a.h5")
            (tmp_path / "twin_b.h5").rename(sub / "twin_b.h5")
            updated = spool.update(progress=None)
            assert len(scan_calls) == 1  # one scan covering both twins
            assert set(updated.get_contents()["tag"]) == {"x"}
        finally:
            spool.indexer.close()

    def test_moves_parse_each_directory_once(self, tmp_path, monkeypatch):
        """
        Splitting a folder in two parses each directory, not each file, and
        moves files no scan can read rather than rescanning them.

        A performance guard that keeps its parse spy: parsing each file's
        path gives the same attrs, only slowly, so the parses are its only
        witness.
        """
        patch = dc.get_example_patch()
        for name in ("A", "B", "C"):
            (tmp_path / f"station={name}").mkdir()
        for i in range(4):
            path = tmp_path / "station=A" / f"f{i}.h5"
            patch.io.write(path, "dasdae")
            os.utime(path, ns=(i * 10**9, i * 10**9))
        dc.spool(tmp_path).update(progress=None)
        for i in range(4):
            _overwrite_head(tmp_path / "station=A" / f"f{i}.h5")
        parsed = []
        real = indexer_mod.hive_path_attrs

        def counted(rel, *args, **kwargs):
            parsed.append(rel)
            return real(rel, *args, **kwargs)

        monkeypatch.setattr(indexer_mod, "hive_path_attrs", counted)
        for i in range(4):
            target = "B" if i < 2 else "C"
            (tmp_path / "station=A" / f"f{i}.h5").rename(
                tmp_path / f"station={target}" / f"f{i}.h5"
            )
        df = dc.spool(tmp_path).update(progress=None).get_contents()
        stations = dict(zip(df["source_path"], df["station"], strict=True))
        assert stations == {
            "station=B/f0.h5": "B",
            "station=B/f1.h5": "B",
            "station=C/f2.h5": "C",
            "station=C/f3.h5": "C",
        }
        # keys of the old folder and both new ones, then both new ones' attrs
        assert len(parsed) == 5

    def test_plain_rename_without_hive_keys(self, tmp_path):
        """
        A rename with no hive keys anywhere is still a cheap move, so a file
        no scan can read keeps its row.
        """
        dc.get_example_patch().io.write(tmp_path / "plain_a.h5", "dasdae")
        spool = dc.spool(tmp_path).update(progress=None)
        try:
            _overwrite_head(tmp_path / "plain_a.h5")
            (tmp_path / "plain_a.h5").rename(tmp_path / "plain_b.h5")
            updated = spool.update(progress=None)
            assert updated.get_contents()["source_path"].iloc[0] == "plain_b.h5"
        finally:
            spool.indexer.close()

    def test_detect_moves_skips_unstatted_and_root(self, hive_spool, hive_dir):
        """
        Sources without stored stats and the root unit never match.

        An engine test (rule E) of the indexer's move matching, on stats no
        walk of a directory produces.
        """
        files = {"new.h5": (1, 2, hive_dir / "new.h5")}
        stored = {"gone.h5": None, ".": (1, 2)}
        moves = hive_spool.indexer._detect_moves(["gone.h5", "."], stored, files)
        assert moves == {}

    def test_non_fiber_file_rename(self, hive_spool, hive_dir, scan_calls):
        """
        A moved non-fiber file stays quietly tracked.

        A performance guard that keeps its spy: rescanning a non-fiber file
        finds nothing again, only slowly, so the scans made are its only
        witness.
        """
        (hive_dir / "notes.txt").write_text("hello")
        spool = hive_spool.update(progress=None)
        scan_calls.clear()
        (hive_dir / "notes.txt").rename(hive_dir / "network=XX" / "notes.txt")
        spool = spool.update(progress=None)
        assert not scan_calls
        assert len(spool) == 1


class TestEdgeCases:
    """Reserved names, coord collisions, and version rebuilds."""

    def test_reserved_key_warns_and_skips(self, tmp_path):
        """A hive key colliding with a structural column warns."""
        sub = tmp_path / "time_min=5"
        sub.mkdir()
        dc.get_example_patch().io.write(sub / "file.h5", "dasdae")
        with pytest.warns(UserWarning, match="hive-style path key"):
            spool = dc.spool(tmp_path).update(progress=None)
        spool.indexer.close()

    def test_restricted_update_leaves_moves_outside(self, hive_spool, hive_dir):
        """
        update(paths=...) leaves moves outside its scope to a full update,
        which moves rather than rescans a file no scan can read.
        """
        name = "network=XX/station=A/cable=north__tag=raw/das_file.h5"
        _overwrite_head(hive_dir / name)
        (hive_dir / "network=XX" / "station=A").rename(
            hive_dir / "network=XX" / "station=R"
        )
        scoped = hive_spool.update(paths=[hive_dir / "does_not_exist"], progress=None)
        assert scoped.get_contents()["station"].iloc[0] == "A"
        full = hive_spool.update(progress=None)
        assert full.get_contents()["station"].iloc[0] == "R"

    def test_old_index_version_rebuilds(self, hive_dir):
        """An index stamped with an older version rebuilds transparently."""
        spool = dc.spool(hive_dir).update(progress=None)
        spool.indexer.close()
        _stamp_index_version(hive_dir, 3)
        reopened = dc.spool(hive_dir).update(progress=None)
        try:
            assert reopened.get_contents()["station"].iloc[0] == "A"
        finally:
            reopened.indexer.close()

    def test_rebuild_drops_source_name_attrs(self, tmp_path, monkeypatch):
        """
        An index built when file names counted loses those attrs.

        The rebuild is what retires them, so the index version has to
        move with the parse: an index left at its old number would keep
        serving attrs the current parser would never produce.
        """
        assert INDEX_VERSION > _SOURCE_NAME_INDEX_VERSION
        sub = tmp_path / "station=A"
        sub.mkdir()
        dc.get_example_patch().io.write(sub / "cable=north.h5", "dasdae")
        monkeypatch.setattr(ingest, "parse_hive_path_attrs", _parse_including_name)
        spool = dc.spool(tmp_path).update(progress=None)
        assert spool.get_contents()["cable"].iloc[0] == "north"
        spool.indexer.close()
        monkeypatch.undo()
        _stamp_index_version(tmp_path, _SOURCE_NAME_INDEX_VERSION)
        reopened = dc.spool(tmp_path).update(progress=None)
        try:
            df = reopened.get_contents()
            assert "cable" not in df.columns
            assert df["station"].iloc[0] == "A"
            patch = reopened[0]
            assert patch.attrs.get("cable") is None
            assert patch.attrs.station == "A"
        finally:
            reopened.indexer.close()

    def test_source_file_name_is_not_indexed(self, tmp_path):
        """A key=value file name under a partition contributes nothing."""
        sub = tmp_path / "station=A"
        sub.mkdir()
        dc.get_example_patch().io.write(sub / "cable=north.h5", "dasdae")
        spool = dc.spool(tmp_path).update(progress=None)
        try:
            df = spool.get_contents()
            assert df["station"].iloc[0] == "A"
            assert "cable" not in df.columns
            assert spool[0].attrs.get("cable") is None
        finally:
            spool.indexer.close()

    def test_directory_format_unit_name_is_not_indexed(self, tmp_path):
        """A directory-format source is named, not partitioned, by its dir."""
        unit = tmp_path / "cable=north" / "tag=ignored"
        unit.mkdir(parents=True)
        (unit / "metadata.xml").write_text(metadata)
        data = np.arange(10_000, dtype="uint16").reshape(1000, 10)
        (unit / "DAS_20240530T011500_000000Z.raw").write_bytes(data.tobytes())
        spool = dc.spool(tmp_path).update(progress=None)
        try:
            df = spool.get_contents()
            assert df["cable"].iloc[0] == "north"
            assert "tag" not in df.columns
            patch = spool[0]
            assert patch.attrs.cable == "north"
            assert patch.attrs.tag != "ignored"
        finally:
            spool.indexer.close()


class TestHiveAcquisitionKey:
    """A path may only stamp an id a patch can carry."""

    def _write(self, path, segment):
        """Write one patch under a hive segment."""
        sub = path / segment
        sub.mkdir(parents=True)
        dc.get_example_patch().io.write(sub / "patch.h5", "DASDAE")
        return dc.spool(path)

    def test_valid_id_is_stamped(self, tmp_path):
        """A complete id reaches the index and the patch."""
        spool = self._write(tmp_path, "acquisition_key=XX.R2D1..RAW").update()
        assert spool.get_contents()["acquisition_key"].iloc[0] == "XX.R2D1..RAW"
        assert spool[0].attrs.acquisition_key == "XX.R2D1..RAW"

    @pytest.mark.parametrize("value", ["XX", "XX.R2D1.RAW", "XX.R2D1..RA_W"])
    def test_invalid_id_warns_and_is_skipped(self, tmp_path, value):
        """
        An id the patch would reject is refused at indexing.

        Stamping it anyway would index cleanly and then fail at every
        load, where the fix (renaming a directory) is far from the error.
        """
        with pytest.warns(UserWarning, match="acquisition_key"):
            spool = self._write(tmp_path, f"acquisition_key={value}").update()
        assert "acquisition_key" not in spool.get_contents().columns
        assert spool[0].attrs.acquisition_key == ""


class TestOverrideComparesMeaning:
    """The warning is about a disagreement, not about a spelling."""

    def _index(self, tmp_path, segment, **attrs):
        """Index one patch stating attrs under a hive segment."""
        sub = tmp_path / segment
        sub.mkdir(parents=True)
        dc.get_example_patch().update_attrs(**attrs).io.write(sub / "f.h5", "dasdae")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            spool = dc.spool(tmp_path).update(progress=None)
        spool.indexer.close()
        return [x for x in caught if "override attrs" in str(x.message)]

    def test_a_number_restated_differently_is_silent(self, tmp_path):
        """`10` and `10.0` are the same gauge length."""
        assert not self._index(tmp_path, "gauge_length=10", gauge_length=10.0)

    def test_a_different_number_warns(self, tmp_path):
        """A path stating another value is the disagreement to report."""
        assert self._index(tmp_path, "gauge_length=20", gauge_length=10.0)

    def test_an_unreadable_number_warns(self, tmp_path):
        """A path which is not a number at all changes what the attr says."""
        assert self._index(tmp_path, "gauge_length=ten", gauge_length=10.0)

    def test_a_bool_restated_differently_is_silent(self, tmp_path):
        """Hive spells a flag in lower case; it is still the same flag."""
        segment = "closed_fiber_loop=true"
        assert not self._index(tmp_path, segment, closed_fiber_loop=True)

    def test_a_flipped_bool_warns(self, tmp_path):
        """And the opposite flag is a disagreement."""
        segment = "closed_fiber_loop=false"
        assert self._index(tmp_path, segment, closed_fiber_loop=True)

    def test_a_restated_instant_is_silent(self, tmp_path):
        """
        A time is stored as integer nanoseconds, not as its own spelling.

        Comparing that integer's text against the path segment would call
        every datetime attr a disagreement.
        """
        stamp = np.datetime64("2020-01-01", "ns")
        cases = [
            ("observed=2020-01-01", False),
            ("observed=2021-06-05", True),
            ("observed=nonsense", True),
        ]
        for number, (segment, warns) in enumerate(cases):
            root = tmp_path / str(number)
            assert bool(self._index(root, segment, observed=stamp)) is warns, segment

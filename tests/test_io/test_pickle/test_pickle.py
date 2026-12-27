"""Tests for reading/writing pickles."""

from __future__ import annotations

import gc
import pathlib
import pickle
import weakref
from io import BytesIO

import numpy as np
import pytest

import dascore as dc
from dascore.exceptions import InvalidFiberFileError, PickleFormatDisabledError
from dascore.io import ArraySource
from dascore.io.pickle.core import PickleIO


class _Marker:
    """Harmless gadget: unpickling writes a marker file and nothing else."""

    def __init__(self, path):
        self.path = pathlib.Path(path)

    def __reduce__(self):
        """Rebuild by writing the marker file."""
        return pathlib.Path.write_text, (self.path, "unpickled")


def _write_payload(path, marker):
    """Write a pickle which names a DASCore Patch first, then the gadget."""
    path.write_bytes(pickle.dumps((dc.Patch, _Marker(marker)), protocol=4))
    return path


@pytest.fixture(scope="session")
def pickle_patch_path(tmp_path_factory, random_patch):
    """Pickle a patch and return the path."""
    path = tmp_path_factory.mktemp("pickle_test") / "test.pkl"
    random_patch.io.write(path, "pickle")
    return path


class TestGetFormat:
    """Test detecting pickle format."""

    def test_detect_file(self, pickle_patch_path):
        """Simple test on output of is pickle."""
        parser = PickleIO()
        out = parser.get_format(pickle_patch_path)
        assert out
        assert out[0] == "PICKLE"

    def test_not_pickle(self, generic_hdf5):
        """Ensure non-pickle file returns false."""
        parser = PickleIO()
        assert not parser.get_format(generic_hdf5)

    def test_spool_from_pickle(self, pickle_patch_path, random_patch):
        """A file-backed pickle spool loads the serialized samples on demand."""
        spool = dc.spool(pickle_patch_path)
        assert len(spool) == 1
        assert len(spool.get_contents()) == 1
        assert spool[0] == random_patch
        assert next(iter(spool)) == random_patch

    def test_lazy_patches_come_back(self, random_patch, tmp_path):
        """Patches written unread are read back, one or a spool of them."""
        random_patch.io.write(tmp_path / "patch.h5", "dasdae")
        lazy = dc.spool(tmp_path / "patch.h5").set_backend("lazy")
        for num, unread in enumerate((lazy, lazy[0])):
            path = tmp_path / f"{num}.pkl"
            dc.write(unread, path, "pickle")
            assert np.array_equal(dc.read(path)[0].data, random_patch.data)

    def test_lazy_patch_is_stored_with_its_data(self, random_patch, tmp_path):
        """A patch written unread does not need the file it came from."""
        source, path = tmp_path / "patch.h5", tmp_path / "patch.pkl"
        random_patch.io.write(source, "dasdae")
        dc.write(dc.spool(source).set_backend("lazy")[0], path, "pickle")
        source.unlink()
        assert np.array_equal(dc.read(path)[0].data, random_patch.data)

    def test_file_not_there(self):
        """Get format should return false if the file doesn't exist."""
        parser = PickleIO()
        assert not parser.get_format("surely_not_a_file_that_exists")

    def test_get_format_binary_file_too_small(self):
        """Ensure a file which is too small returns false."""
        bio = BytesIO()
        bio.write(b"one")
        fio = PickleIO()
        bio.seek(0)
        assert not fio.get_format(bio)

    def test_has_dascore_not_pickle(self):
        """Test a buffer which has dascore but isnt a DC pickle."""
        bio = BytesIO()
        bio.write(b"dascore.core Spool")
        fio = PickleIO()
        bio.seek(0)
        assert not fio.get_format(bio)

    def test_bytes_io_valid_pickle(self, random_patch):
        """Test a valid pickle in bytes io."""
        fio = PickleIO()
        bio = BytesIO()
        pickle.dump(random_patch, bio)
        bio.seek(0)
        fmt = fio.get_format(bio)
        assert "PICKLE" in fmt
        spool = fio.read(bio)
        assert spool[0] == random_patch


class TestScan:
    """Tests for scanning pickle files/."""

    comp_attrs = (
        "data_type",
        "data_units",
        "time_step",
        "time_min",
        "time_max",
        "distance_min",
        "distance_max",
        "distance_step",
        "tag",
        "acquisition_key",
    )

    @staticmethod
    def _get_summary_value(summary, attr):
        """Return a comparable summary value from attrs or coord summaries."""
        if attr.startswith("time_"):
            return getattr(
                summary.get_coord_summary("time"), attr.removeprefix("time_")
            )
        if attr.startswith("distance_"):
            return getattr(
                summary.get_coord_summary("distance"), attr.removeprefix("distance_")
            )
        return getattr(summary.attrs, attr)

    def test_scan_attrs_eq_read_attrs(self, pickle_patch_path):
        """Ensure read/scan produce the same attrs."""
        scan_list = dc.scan(pickle_patch_path)
        patch_summaries = [x.summary for x in dc.read(pickle_patch_path)]

        for scan_attrs, patch_summary in zip(scan_list, patch_summaries):
            scan_attrs = scan_attrs.summary
            for attr in self.comp_attrs:
                scan_attr = self._get_summary_value(scan_attrs, attr)
                patch_attr = self._get_summary_value(patch_summary, attr)
                assert scan_attr == patch_attr


class TestSerializedSourceKeys:
    """Existing pickle source keys remain valid for indexed reloads."""

    @pytest.mark.parametrize("legacy", [True, False])
    def test_native_keys_roundtrip(self, tmp_path, random_patch, legacy):
        """Legacy native keys survive; current provenance does not name new entries."""
        patches = []
        keys = ["waveforms/first", "waveforms/second"]
        for index, key in enumerate(keys):
            patch = random_patch.new(data=random_patch.data + index)
            if legacy:
                patch = patch.new(attrs=patch.attrs.update(_source_patch_key=key))
            else:
                patch = patch.new(source=ArraySource(key=key))
            patches.append(patch)
        path = tmp_path / "keys.pkl"
        with path.open("wb") as stream:
            pickle.dump(dc.spool(patches), stream)
        summaries = dc.scan(path)
        expected_keys = keys if legacy else ["0", "1"]
        assert [item.source_patch_key for item in summaries] == expected_keys
        for index, key in enumerate(expected_keys):
            spool = dc.read(path, source_patch_key=summaries[index].source_patch_key)
            assert len(spool) == 1
            loaded = spool[0]
            np.testing.assert_array_equal(loaded.data, patches[index].data)
            selected = dc.read(path, source_patch_key=key, time=(1, 4), samples=True)[0]
            expected = patches[index].select(time=(1, 4), samples=True)
            np.testing.assert_array_equal(selected.data, expected.data)
            assert (
                loaded.attrs.origin_id
                == selected.attrs.origin_id
                == summaries[index].attrs.origin_id
            )
            assert "_source_patch_key" not in loaded.attrs.model_dump()
            np.testing.assert_array_equal(
                dc.spool(path)[index].data, patches[index].data
            )

    @pytest.mark.parametrize("legacy", [False, True])
    def test_duplicate_origins_use_positions(self, tmp_path, random_patch, legacy):
        """A patch and a derived copy remain separate pickle entries."""
        patch = random_patch.new(source=ArraySource(key="1"))
        if legacy:
            patch = patch.new(attrs=patch.attrs.update(_source_patch_key="1"))
        other = patch.new(data=patch.data * 2)
        path = tmp_path / "same-origin.pkl"
        dc.write(dc.spool([patch, other]), path, "pickle")
        loaded = dc.read(path)
        indexed = dc.spool(path)
        assert len(loaded) == len(indexed) == 2
        assert [p._source.key for p in loaded] == ["0", "1"]
        assert loaded[0].attrs.origin_id != loaded[1].attrs.origin_id
        for index, expected in enumerate([patch, other]):
            np.testing.assert_array_equal(loaded[index].data, expected.data)
            np.testing.assert_array_equal(indexed[index].data, expected.data)


class TestDecodeLifetime:
    """A pickle operation shares one decode and releases temporary samples."""

    def test_multi_patch_read_decodes_once(self, random_patch, monkeypatch):
        """The number of whole-file decodes does not grow with the patch count."""
        patches = [
            random_patch.new(data=random_patch.data + index) for index in range(4)
        ]
        stream = BytesIO(pickle.dumps(dc.spool(patches)))
        original = pickle.load
        calls = []

        def counted_load(resource):
            calls.append(True)
            return original(resource)

        monkeypatch.setattr(pickle, "load", counted_load)
        out = PickleIO().read(stream, time=(1, 4), samples=True)
        assert len(calls) == 1
        assert not stream.closed
        assert len(out) == len(patches)
        for loaded, patch in zip(out, patches, strict=True):
            np.testing.assert_array_equal(loaded.data, patch.data[:, 1:4])
        stream.seek(0)
        stream.truncate()
        pickle.dump(random_patch.new(data=random_patch.data * 3), stream)
        reloaded = PickleIO().read(stream)[0]
        assert len(calls) == 2
        np.testing.assert_array_equal(reloaded.data, random_patch.data * 3)

    def test_scan_releases_decoded_arrays(self, random_patch, monkeypatch):
        """Returned metadata and caller-owned streams keep no temporary arrays."""
        stream = BytesIO(pickle.dumps(random_patch))
        original = pickle.load
        refs = []

        def tracked_load(resource):
            patch = original(resource)
            refs.append(weakref.ref(patch.data))
            return patch

        monkeypatch.setattr(pickle, "load", tracked_load)
        metadata = PickleIO().get_metadata(stream)
        gc.collect()
        assert len(metadata) == 1
        assert not isinstance(metadata[0], dc.Patch)
        assert not stream.closed
        assert refs and all(ref() is None for ref in refs)


class TestOptIn:
    """
    Unpickling runs only with allow_pickle_format on, and detection never does.

    Reported by Aaron Girard in his pre-v1.0 review (s06-F10).
    """

    @pytest.fixture
    def payload(self, tmp_path):
        """A pickle whose payload writes a marker file, and that marker."""
        marker = tmp_path / "marker"
        return _write_payload(tmp_path / "payload.pkl", marker), marker

    @pytest.fixture
    def opted_out(self):
        """The default config, which the test session otherwise overrides."""
        with dc.config_context(allow_pickle_format=False):
            yield

    def test_get_format_refuses(self, payload, opted_out):
        """dc.get_format names the setting and runs no payload."""
        path, marker = payload
        with pytest.raises(PickleFormatDisabledError, match="allow_pickle_format"):
            dc.get_format(path)
        assert not marker.exists()

    def test_directory_scan_skips(self, tmp_path, opted_out):
        """Indexing a directory warns, skips the file, and runs no payload."""
        marker = tmp_path / "marker"
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        _write_payload(data_dir / "record.h5", marker)
        with pytest.warns(UserWarning, match="allow_pickle_format"):
            spool = dc.spool(data_dir).update()
        assert not len(spool)
        assert not marker.exists()

    def test_read_refuses(self, pickle_patch_path, opted_out):
        """Naming the format does not get past the setting."""
        with pytest.raises(PickleFormatDisabledError, match="arbitrary code"):
            dc.read(pickle_patch_path, file_format="PICKLE")
        with pytest.raises(PickleFormatDisabledError):
            dc.read(pickle_patch_path)

    def test_reader_refuses(self, random_patch, opted_out):
        """The reader itself refuses before it unpickles a stream."""
        stream = BytesIO(pickle.dumps(random_patch))
        with pytest.raises(PickleFormatDisabledError):
            PickleIO().read(stream)

    def test_detection_does_not_unpickle(self, payload):
        """With the setting on, detection still reads only the header."""
        path, marker = payload
        assert dc.get_format(path)[0] == "PICKLE"
        assert not marker.exists()

    @pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
    @pytest.mark.parametrize("obj", ["patch", "spool"])
    def test_every_protocol_detected(self, random_patch, protocol, obj):
        """The header names the pickled class for every protocol."""
        obj = random_patch if obj == "patch" else dc.spool([random_patch])
        assert PickleIO().get_format(BytesIO(pickle.dumps(obj, protocol)))

    @pytest.mark.parametrize(
        "data",
        [
            pickle.dumps({"a": 1}),
            pickle.dumps(pathlib.PurePosixPath("a")),
            b"\x93.",  # STACK_GLOBAL with no names before it
        ],
    )
    def test_other_pickles_not_detected(self, data):
        """A pickle that does not start with a DASCore class is not PICKLE."""
        assert not PickleIO().get_format(BytesIO(data))

    def test_corrupt_pickle(self, tmp_path, random_patch):
        """A cut-off DASCore pickle is an invalid file, not a crash."""
        path = tmp_path / "cut.pkl"
        path.write_bytes(pickle.dumps(random_patch)[:300])
        with pytest.raises(InvalidFiberFileError, match="unpickle"):
            dc.read(path)

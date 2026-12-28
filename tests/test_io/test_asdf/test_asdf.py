"""Tests for seismic ASDF waveforms, written with h5py."""

from __future__ import annotations

import h5py
import numpy as np
import pytest

import dascore as dc
from dascore.exceptions import InvalidFiberFileError, PatchAttributeError
from dascore.io.asdf import ASDFV1
from dascore.io.asdf import utils as asdf_utils
from dascore.io.core import _open_array_reader

# Not a whole number of float64 nanoseconds, so a float round trip shows.
_START = 1_569_062_699_624_900_097
# (NET.STA.LOC.CHA, start offset ns, rate, count, tag[, dtype]); the first
# three join, as do the two XX traces.
_TRACES = (
    ("MG.0000..ESN", 0, 100.0, 6, "raw_data"),
    ("MG.0001..ESN", 0, 100.0, 6, "raw_data"),
    ("MG.0002..ESN", 0, 100.0, 6, "raw_data"),
    ("MG.0003..ESN", 10_000_000, 100.0, 6, "raw_data"),
    ("MG.0004..ESN", 0, 50.0, 6, "raw_data"),
    ("MG.0005..ESN", 0, 100.0, 5, "raw_data"),
    ("MG.0006.01.ESN", 0, 100.0, 6, "raw_data"),
    ("MG.0000..ESN", 0, 100.0, 6, "processed"),
    ("MG.0001..ESN", 0, 100.0, 6, "raw__data"),
    ("XX.0100..ESN", 0, 100.0, 6, "raw_data", "int32"),
    ("XX.0101..ESN", 0, 100.0, 6, "raw_data", "float64"),
)
# One fiber point per location code, as in DAS archives.
_POINTS = tuple((f"MG.000{i}.0{i}.ESN", 0, 100.0, 6, "raw_data") for i in range(3))


def _data(index, count, dtype="float64"):
    """Return distinct samples for one trace."""
    return (np.arange(count) + 100 * index).astype(dtype)


def write_asdf(path, traces=_TRACES, version="1.0.3"):
    """Write an ASDF file holding one dataset per trace, plus a StationXML."""
    with h5py.File(path, "w") as h5:
        h5.attrs["file_format"] = np.bytes_(b"ASDF")
        h5.attrs["file_format_version"] = np.bytes_(version.encode())
        waveforms = h5.create_group("Waveforms")
        for index, (codes, offset, rate, count, tag, *dtype) in enumerate(traces):
            group = waveforms.require_group(".".join(codes.split(".")[:2]))
            group.require_dataset("StationXML", shape=(3,), dtype="u1")
            name = f"{codes}__start__end__{tag}"
            dataset = group.create_dataset(name, data=_data(index, count, *dtype))
            dataset.attrs["starttime"] = np.int64(_START + offset)
            dataset.attrs["sampling_rate"] = np.float64(rate)
    return path


@pytest.fixture(scope="module")
def asdf_path(tmp_path_factory):
    """An ASDF file whose first three traces share one patch."""
    return write_asdf(tmp_path_factory.mktemp("asdf") / "example.h5")


@pytest.fixture(scope="module")
def spool(asdf_path):
    """Every patch of the example file."""
    return dc.read(asdf_path)


class TestRead:
    """Traces map to patches as in the MiniSEED reader."""

    def test_compatible_traces_join(self, spool):
        """Shared network, location, channel, timing and tag make one patch."""
        (patch,) = [x for x in spool if x.shape[0] == 3]
        assert patch.dims == ("seed_id", "time")
        expected = np.stack([_data(i, 6) for i in range(3)])
        assert np.array_equal(patch.data, expected)
        for name in ("seed_id", "source_id"):
            assert list(patch.get_array(name)) == [
                "MG.0000..ESN",
                "MG.0001..ESN",
                "MG.0002..ESN",
            ]
        assert list(patch.coords.get_array("station")) == ["0000", "0001", "0002"]
        assert set(patch.coords.get_array("channel")) == {"ESN"}
        time = patch.get_coord("time")
        assert time.min() == np.datetime64(_START, "ns")
        assert time.step == np.timedelta64(10, "ms")
        assert patch.attrs.tag == "raw_data"
        assert "sample_rate" not in dict(patch.attrs)

    def test_incompatible_traces_split(self, spool):
        """Start, rate, count, location and tag each split a patch."""
        assert len(spool) == 8
        singles = {
            (x.attrs.tag, x.get_array("seed_id")[0]): x
            for x in spool
            if x.shape[0] == 1
        }
        assert set(singles) == {
            ("raw_data", "MG.0003..ESN"),
            ("raw_data", "MG.0004..ESN"),
            ("raw_data", "MG.0005..ESN"),
            ("raw_data", "MG.0006.01.ESN"),
            ("processed", "MG.0000..ESN"),
            ("raw__data", "MG.0001..ESN"),
        }
        short = singles["raw_data", "MG.0005..ESN"]
        assert np.array_equal(short.data[0], _data(5, 5))
        start = singles["raw_data", "MG.0003..ESN"].get_coord("time").min()
        assert start == np.datetime64(_START + 10_000_000, "ns")

    def test_mixed_dtypes(self, spool):
        """A group of int and float traces reads as their common dtype."""
        (patch,) = [x for x in spool if x.get_array("network")[0] == "XX"]
        assert patch.dtype == np.float64
        assert np.array_equal(patch.data, np.stack([_data(9, 6), _data(10, 6)]))
        assert patch.get_array("station").tolist() == ["0100", "0101"]

    def test_empty_waveform_skipped(self, tmp_path):
        """A waveform with no samples is skipped; its neighbours still read."""
        traces = (*_TRACES[:2], ("MG.0002..ESN", 0, 100.0, 0, "raw_data"))
        (patch,) = dc.read(write_asdf(tmp_path / "empty.h5", traces))
        assert patch.coords.get_array("source_id").tolist() == [
            "MG.0000..ESN",
            "MG.0001..ESN",
        ]

    def test_join_points(self, tmp_path):
        """The docstring's recipe joins per-point patches in order."""
        path = write_asdf(tmp_path / "points.h5", _POINTS)
        spool = dc.spool(path)
        assert len(spool) == 3
        # Each patch's read opens only its own waveform, never this one,
        # which lacks the timing a waveform needs.
        with h5py.File(path, "a") as h5:
            group = h5["Waveforms"].require_group("MG.0009")
            group["MG.0009.09.ESN__start__end__raw_data"] = np.zeros(6)
        (patch,) = spool.concatenate(seed_id=None)
        assert patch.get_array("seed_id").tolist() == [x[0] for x in _POINTS]
        assert np.array_equal(patch.data, np.stack([_data(i, 6) for i in range(3)]))

    def test_dotted_location(self, tmp_path):
        """Fields between station and the last field form the location."""
        points = (
            ("FF.0555.2154.209353.", 0, 400.0, 6, "raw"),
            ("FF.0556.2155.1.", 0, 400.0, 6, "raw"),
        )
        path = write_asdf(tmp_path / "dotted.h5", points)
        spool = dc.spool(path)
        assert len(spool) == 2
        (patch,) = spool.concatenate(seed_id=None)
        coords = patch.coords
        assert coords.get_array("seed_id").tolist() == [x[0] for x in points]
        assert coords.get_array("network").tolist() == ["FF", "FF"]
        assert coords.get_array("station").tolist() == ["0555", "0556"]
        assert coords.get_array("location").tolist() == ["2154.209353", "2155.1"]
        assert coords.get_array("channel").tolist() == ["", ""]
        assert np.array_equal(patch.data, np.stack([_data(i, 6) for i in range(2)]))
        # The scan predicts what each read returns.
        for meta, read in zip(dc.scan_payloads(path), dc.read(path)):
            assert tuple(meta.shape) == read.shape
            assert meta.coords.get_array("location") == read.coords.get_array(
                "location"
            )

    def test_lazy_loads_share_one_scan(self, asdf_path, monkeypatch):
        """
        Loading every patch through one open file scans it once.

        A performance guard that keeps its spy: a scan per load gives the
        same arrays, only slowly, so the count of scans is its only witness.
        """
        metas = dc.scan_payloads(asdf_path)
        calls = []
        scan = asdf_utils._scan
        monkeypatch.setattr(asdf_utils, "_scan", lambda *x: calls.append(1) or scan(*x))
        with _open_array_reader(metas[0]._source) as load:
            arrays = [load(x._source) for x in metas]
        assert [x.shape for x in arrays] == [tuple(x.shape) for x in metas]
        assert len(calls) == 1

    def test_selection(self, asdf_path):
        """A label, time and tag selection reads the right values."""
        start = np.datetime64(_START, "ns")
        times = (start + np.timedelta64(20, "ms"), start + np.timedelta64(40, "ms"))
        labels = np.array(["MG.0001..ESN", "MG.0002..ESN"])
        (patch,) = dc.read(asdf_path, seed_id=labels, time=times, tag="raw_data")
        assert np.array_equal(patch.data, np.stack([_data(i, 6)[2:5] for i in (1, 2)]))

    def test_keyed_read_reads_only_the_window(self, asdf_path, tmp_path):
        """
        read_array slices only the selected channels' datasets, so samples
        outside the window, each its own gzip chunk, need not decode.
        """
        (meta,) = [x for x in ASDFV1().get_metadata(asdf_path) if x.shape[0] == 3]
        path = tmp_path / "window.h5"
        with h5py.File(asdf_path) as source, h5py.File(path, "w") as h5:
            h5.attrs.update(source.attrs)
            for name, node in source["Waveforms"].items():
                for trace, dataset in node.items():
                    out = h5.create_dataset(
                        f"Waveforms/{name}/{trace}",
                        dataset.shape,
                        dataset.dtype,
                        chunks=(1,),
                        compression="gzip",
                    )
                    out.attrs.update(dataset.attrs)
                    selected = trace.startswith(("MG.0001..", "MG.0002.."))
                    for index, value in enumerate(dataset[()]):
                        if selected and "raw_data" in trace and 2 <= index < 5:
                            out.id.write_direct_chunk((index,), value.tobytes(), 1)
                        else:
                            out.id.write_direct_chunk((index,), b"not gzip")
        array = ASDFV1().read_array(path, ((1, 3), (2, 5)), key=meta._source.key)
        assert np.array_equal(array, np.stack([_data(i, 6)[2:5] for i in (1, 2)]))


class TestDetect:
    """Only seismic ASDF 1.0 files with waveforms are claimed."""

    @pytest.mark.parametrize(
        ("name", "version"), [("ASDF", "1.1"), ("ASDF", "2.0"), ("OTHER", "1.0.3")]
    )
    def test_other_version(self, tmp_path, name, version):
        """Other ASDF versions, and the layout under another name, are refused."""
        path = write_asdf(tmp_path / "other.h5", version=version)
        with h5py.File(path, "r+") as h5:
            h5.attrs["file_format"] = name
        assert not ASDFV1().get_format(path)

    def test_no_waveforms(self, tmp_path):
        """An ASDF file without a Waveforms group is not claimed."""
        path = tmp_path / "empty.h5"
        with h5py.File(path, "w") as h5:
            h5.attrs["file_format"] = "ASDF"
            h5.attrs["file_format_version"] = "1.0.3"
        assert not ASDFV1().get_format(path)


class TestMalformed:
    """Waveforms the reader cannot parse raise, naming the file."""

    @pytest.mark.parametrize(
        "name", ["MG.0000.ESN__start__end__raw_data", "MG.0000..ESN__raw_data"]
    )
    def test_bad_name(self, tmp_path, name):
        """A name not shaped NET.STA.LOC.CHA__start__end__tag raises."""
        path = write_asdf(tmp_path / "bad.h5", traces=_TRACES[:1])
        with h5py.File(path, "r+") as h5:
            h5["Waveforms/MG.0000"].move("MG.0000..ESN__start__end__raw_data", name)
        with pytest.raises(InvalidFiberFileError, match=r"bad\.h5"):
            ASDFV1().get_metadata(path)

    @pytest.mark.parametrize("attr", ["starttime", "sampling_rate"])
    def test_missing_attr(self, tmp_path, attr):
        """A waveform lacking its timing attrs raises."""
        path = write_asdf(tmp_path / "bad.h5", traces=_TRACES[:1])
        with h5py.File(path, "r+") as h5:
            del h5["Waveforms/MG.0000/MG.0000..ESN__start__end__raw_data"].attrs[attr]
        with pytest.raises(InvalidFiberFileError, match=r"bad\.h5"):
            ASDFV1().get_metadata(path)


class TestStationAdded:
    """A file which gets another station after it was indexed. See #1925."""

    def test_rows_keep_their_station(self, tmp_path):
        """The new station's samples never come under another one's label."""
        traces = [(f"MG.000{x}..ESN", x, 100.0, 6, "raw") for x in (1, 2)]
        path = write_asdf(tmp_path / "a.h5", traces)
        spool = dc.spool(tmp_path).update(progress=None)
        lazy = spool.set_backend("lazy")[0]
        other = write_asdf(tmp_path / "b", [("MG.0000..ESN", 1, 100.0, 6, "raw")])
        with h5py.File(other) as new:
            with h5py.File(path, "a") as old:
                new.copy("Waveforms/MG.0000", old["Waveforms"])
        with pytest.raises(PatchAttributeError, match=r"a\.h5"):
            lazy.load()
        with pytest.warns(UserWarning, match=r"a\.h5 changed .* update\(\)"):
            assert [x.data[0, 0] for x in spool] == [100]

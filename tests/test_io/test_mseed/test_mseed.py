"""Tests for MiniSEED IO."""

from __future__ import annotations

import io
import os
import tracemalloc
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import dascore as dc
from dascore.exceptions import (
    CoordError,
    InvalidFiberFileError,
    MissingOptionalDependencyError,
    PatchAttributeError,
)
from dascore.io.mseed import core as mseed_core
from dascore.io.mseed import utils as mseed_utils
from dascore.io.mseed.core import MSeedV2, MSeedV3
from dascore.utils.downloader import fetch
from dascore.warnings import DASCoreWarning
from tests.test_io._common_io_test_utils import skip_timeout


def _mseed_v2_header():
    """Return enough fixed header bytes to identify a MiniSEED 2 file."""
    header = bytearray(48)
    header[0:8] = b"000001D "
    header[8:13] = b"STAT "
    header[13:15] = b"  "
    header[15:18] = b"HSF"
    header[18:20] = b"XX"
    header[20:32] = bytes.fromhex("07e800010000000000000001")
    header[44:48] = bytes.fromhex("00300000")
    return header


def _write_mseed(
    path,
    format_version=3,
    starts=None,
    sample_rates=None,
    source_ids=None,
    data_samples=None,
    encoding=None,
):
    """Write a small MiniSEED file."""
    pymseed = pytest.importorskip("pymseed")

    source_ids = source_ids or [f"FDSN:XX_{ind:05d}__H_S_F" for ind in range(3)]
    starts = starts or [pymseed.timestr2nstime("2024-01-01T00:00:00Z")] * len(
        source_ids
    )
    sample_rates = sample_rates or [10.0] * len(source_ids)
    data_samples = data_samples or [
        np.arange(10, dtype=np.int32) + ind * 100 for ind in range(len(source_ids))
    ]
    traces = pymseed.MS3TraceList()
    for source_id, start, sample_rate, data in zip(
        source_ids, starts, sample_rates, data_samples, strict=True
    ):
        traces.add_data(
            sourceid=source_id,
            data_samples=data,
            sample_type="i",
            sample_rate=sample_rate,
            starttime=start,
        )
    traces.to_file(
        str(path),
        overwrite=True,
        format_version=format_version,
        encoding=pymseed.DataEncoding.INT32 if encoding is None else encoding,
    )
    return path


def _write_mseed_v2_header(path):
    """Write enough fixed header bytes to identify a MiniSEED 2 file."""
    path.write_bytes(_mseed_v2_header())
    return path


def _trace_summary(**kwargs):
    """Return a small MiniSEED header summary for helper tests."""
    data = kwargs.pop("data", np.arange(3, dtype=np.int32))
    # Annotated because the values are heterogeneous; without it the
    # inferred value type is object and every field of the splat below
    # is rejected.
    defaults: dict[str, Any] = dict(
        source_id="FDSN:XX_00000__H_S_F",
        dtype=str(data.dtype),
        network="XX",
        station="00000",
        location="",
        channel="HSF",
        format_version="3",
        start_ns=0,
        sample_rate=10.0,
        sample_count=len(data),
        sample_type="i",
        encoding="11",
        publication_version=0,
    )
    defaults.update(kwargs)
    return mseed_utils._TraceSummary(**defaults)


class _MiniSeedRecord:
    """Small record stub for exercising read-planning paths."""

    def __init__(
        self,
        sourceid="FDSN:XX_00000__H_S_F",
        data=None,
        samprate=10.0,
        starttime=0,
        fail_unpack=False,
    ):
        self.sourceid = sourceid
        self.formatversion = 3
        self.starttime = starttime
        self.samprate = samprate
        self.np_datasamples = np.arange(3, dtype=np.int32) if data is None else data
        self.samplecnt = len(self.np_datasamples)
        self.endtime = starttime + int((self.samplecnt - 1) * 1_000_000_000 / samprate)
        self.sampletype = "i"
        self.encoding = 3
        self.pubversion = 0
        self.reclen = 256
        self.fail_unpack = fail_unpack

    def unpack_data(self):
        """Raise when a test expects this record to be skipped."""
        if self.fail_unpack:
            raise AssertionError(f"{self.sourceid} should not unpack")


def _pymseed_for_records(records):
    """Return a small PyMseed-like object for record iteration tests."""

    class PyMseed:
        class MS3Record:
            @staticmethod
            def from_file(path, *, unpack_data):
                assert path == "unused"
                assert unpack_data is False
                yield from records

        @staticmethod
        def sourceid2nslc(source_id):
            _, rest = source_id.split(":", maxsplit=1)
            network, station, location, band, source, subsource = rest.split("_")
            return network, station, location, f"{band}{source}{subsource}"

    return PyMseed


@pytest.fixture
def mseed_v2_path(tmp_path):
    """Return a small MiniSEED v2 path."""
    return _write_mseed(tmp_path / "test_v2.mseed", format_version=2)


@pytest.fixture
def mseed_v3_path(tmp_path):
    """Return a small MiniSEED v3 path."""
    return _write_mseed(tmp_path / "test_v3.mseed", format_version=3)


class TestReadWork:
    """Read planning reuses headers and skips samples outside the request."""

    def test_two_passes_for_multiple_groups(self, monkeypatch):
        """
        One header pass and one sample pass suffice for multiple patches.

        A performance guard that keeps its count: a pass per patch gives the
        same patches, only slowly, so the passes over the stand-in reader
        are its only witness.
        """
        records = [
            _MiniSeedRecord("FDSN:XX_00000__H_S_F", samprate=10),
            _MiniSeedRecord("FDSN:XX_00001__H_S_F", samprate=20),
        ]
        pymseed = _pymseed_for_records(records)
        original = pymseed.MS3Record.from_file
        passes = []

        def from_file(*args, **kwargs):
            passes.append(1)
            return original(*args, **kwargs)

        monkeypatch.setattr(pymseed.MS3Record, "from_file", from_file)
        monkeypatch.setattr(mseed_core, "optional_import", lambda name: pymseed)
        patches = MSeedV3().read("unused")
        assert len(patches) == 2
        assert len(passes) == 2
        for patch in patches:
            np.testing.assert_array_equal(patch.data, np.arange(3)[None, :])

    @pytest.fixture
    def passes(self, monkeypatch):
        """The name of the file each pass over a file reads."""
        pymseed = pytest.importorskip("pymseed")
        original, names = pymseed.MS3Record.from_file, []

        def from_file(path, **kwargs):
            names.append(Path(path).name)
            return original(path, **kwargs)

        monkeypatch.setattr(pymseed.MS3Record, "from_file", from_file)
        return names

    def test_passes_for_a_chunked_window(self, tmp_path, passes):
        """
        A file takes a pass to be described, and two more if the window is in it.

        A performance guard: more passes give the same patch, only slower.
        """
        step = 100_000_000
        for number in range(3):
            _write_mseed(
                tmp_path / f"{number}.mseed",
                source_ids=["FDSN:XX_00000__H_S_F"],
                starts=[number * 10 * step],
                data_samples=[np.arange(10, dtype=np.int32) + number * 10],
            )
        chunked = dc.spool(tmp_path).update(progress=None).chunk(time=None)
        window = chunked.select(time=(13, 16), samples=True)
        whole = chunked[0]
        passes.clear()
        patch = window[0]
        assert sorted(passes) == ["0.mseed", *["1.mseed"] * 3, "2.mseed"]
        assert patch.equals(whole.select(time=(13, 16), samples=True))
        np.testing.assert_array_equal(patch.data, [[13, 14, 15]])

    @pytest.mark.parametrize("rate", [10.0, 20.0])
    def test_file_replaced_after_its_header_pass(self, tmp_path, monkeypatch, rate):
        """
        Another station's samples never come under the labels of the old file.

        Fault injection (rule B): nothing else
        replaces a file between the pass which describes it and the next.
        """
        pymseed = pytest.importorskip("pymseed")
        original, passes = pymseed.MS3Record.from_file, []
        path, other = tmp_path / "data.mseed", tmp_path / "other"
        _write_mseed(path, source_ids=["FDSN:XX_00000__H_S_F"])
        _write_mseed(
            other,
            source_ids=["FDSN:XX_00001__H_S_F"],
            sample_rates=[rate],
            data_samples=[np.arange(100, 110, dtype=np.int32)],
        )
        # A coarse clock can give both files one time, and their sizes are equal.
        os.utime(other, ns=(10**18, 10**18))

        def from_file(name, **kwargs):
            passes.append(name)
            if len(passes) == 2:  # the first pass has closed the old file
                other.replace(path)
            return original(name, **kwargs)

        window = dc.spool(path).chunk(time=None).select(time=(2, 5), samples=True)
        assert len(window) == 1
        monkeypatch.setattr(pymseed.MS3Record, "from_file", from_file)
        patch = window[0]
        assert not other.exists()
        (new,) = dc.read(path)
        expected = new.select(time=(0.2, 0.4), relative=True)
        assert new.get_array("station").tolist() == ["00001"]
        assert patch.equals(expected, only_required_attrs=True)

    @pytest.mark.parametrize("rate", [10, 1024])
    @pytest.mark.parametrize("array_only", [False, True])
    def test_time_window_skips_record_unpack(self, monkeypatch, rate, array_only):
        """An interior window decodes its records, including fractional grids."""
        records = [
            _MiniSeedRecord(
                data=np.arange(index * 3, (index + 1) * 3, dtype=np.int32),
                starttime=round(index * 3 * 1_000_000_000 / rate),
                samprate=rate,
                fail_unpack=index in (0, 3),
            )
            for index in range(4)
        ]
        pymseed = _pymseed_for_records(records)
        monkeypatch.setattr(mseed_core, "optional_import", lambda name: pymseed)
        reader = MSeedV3()
        if array_only:
            data = reader.read_array("unused", (None, (4, 7)))
        else:
            data = reader.read("unused", samples=True, time=(4, 7))[0].data
        np.testing.assert_array_equal(data, np.arange(4, 7)[None, :])

    @pytest.mark.parametrize("samples", [None, (2, 4)])
    def test_overlapping_groups_keep_record_membership(self, monkeypatch, samples):
        """Same-rate overlapping records retain their separate logical identities."""
        records = [
            _MiniSeedRecord(data=np.arange(10, dtype=np.int32)),
            _MiniSeedRecord(
                data=np.arange(100, 110, dtype=np.int32), starttime=500_000_000
            ),
        ]
        pymseed = _pymseed_for_records(records)
        monkeypatch.setattr(mseed_core, "optional_import", lambda name: pymseed)
        reader = MSeedV3()
        metadata = reader.get_metadata("unused")
        query = {} if samples is None else {"samples": True, "time": samples}
        for patches in [
            reader.read("unused", **query),
            [
                reader.read("unused", source_patch_key=patch._source.key, **query)[0]
                for patch in metadata
            ],
        ]:
            assert len(patches) == 2
            for index, patch in enumerate(patches):
                expected = records[index].np_datasamples[
                    slice(*(samples or (None, None)))
                ]
                np.testing.assert_array_equal(patch.data, expected[None, :])
                assert patch._source.key == metadata[index]._source.key

    def test_skipped_record_cannot_merge_scanned_groups(self, monkeypatch):
        """A rejected record still separates the groups established by scanning."""
        records = [
            _MiniSeedRecord(),
            _MiniSeedRecord(
                data=np.array([99], dtype=np.int32),
                samprate=20,
                starttime=100_000_000,
                fail_unpack=True,
            ),
            _MiniSeedRecord(
                data=np.arange(3, 6, dtype=np.int32), starttime=300_000_000
            ),
        ]
        pymseed = _pymseed_for_records(records)
        monkeypatch.setattr(mseed_core, "optional_import", lambda name: pymseed)
        patches = MSeedV3().read("unused", samples=True, time=(2, 3))
        assert len(patches) == 2
        assert [patch.data.item() for patch in patches] == [2, 5]

    def test_partial_records_keep_original_fractional_grid(self, monkeypatch):
        """Record rounding cannot reanchor coalescing after a selection."""
        records = [
            _MiniSeedRecord(
                data=np.arange(6, dtype=np.int32), samprate=7, fail_unpack=True
            ),
            _MiniSeedRecord(
                data=np.arange(6, 9, dtype=np.int32), samprate=7, starttime=857_142_858
            ),
            _MiniSeedRecord(
                data=np.arange(9, 12, dtype=np.int32),
                samprate=7,
                starttime=1_285_714_285,
            ),
        ]
        pymseed = _pymseed_for_records(records)
        monkeypatch.setattr(mseed_core, "optional_import", lambda name: pymseed)
        patch = MSeedV3().read("unused", samples=True, time=(6, 12))[0]
        np.testing.assert_array_equal(patch.data, np.arange(6, 12)[None, :])
        assert patch.get_coord("time").step_exact == Fraction(1, 7)

    def test_batch_keeps_only_one_output_copy(self, monkeypatch):
        """Multiple groups do not retain a second complete decoded data copy."""
        records = [
            _MiniSeedRecord(
                f"FDSN:XX_{index:05d}__H_S_F",
                data=np.arange(262_144 + index, dtype=np.int32),
            )
            for index in range(16)
        ]
        pymseed = _pymseed_for_records(records)
        monkeypatch.setattr(mseed_core, "optional_import", lambda name: pymseed)
        MSeedV3().get_metadata("unused")  # Warm metadata classes before measuring.
        tracemalloc.start()
        try:
            patches = MSeedV3().read("unused")
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert len(patches) == len(records)
        output_bytes = sum(patch.data.nbytes for patch in patches)
        assert peak < output_bytes + 4 * 1024**2
        for patch, record in zip(patches, records, strict=True):
            np.testing.assert_array_equal(patch.data, record.np_datasamples[None, :])

    def test_read_does_not_retain_previous_headers(self, monkeypatch):
        """One formatter can read changed content without stale metadata."""
        records = [_MiniSeedRecord()]
        pymseed = _pymseed_for_records(records)
        monkeypatch.setattr(mseed_core, "optional_import", lambda name: pymseed)
        reader = MSeedV3()
        first = reader.read("unused")[0]
        records[:] = [_MiniSeedRecord(data=np.arange(7, dtype=np.int32))]
        second = reader.read("unused")[0]
        assert first.shape == (1, 3)
        np.testing.assert_array_equal(second.data, np.arange(7)[None, :])


class TestMiniSeedGetFormat:
    """Tests for detecting MiniSEED files."""

    def test_get_format_v2(self, mseed_v2_path):
        """MiniSEED v2 files can be detected."""
        assert MSeedV2().get_format(mseed_v2_path) == ("MSEED", "2")

    def test_get_format_from_dascore(self, mseed_v3_path):
        """DASCore can detect MiniSEED files through plugin discovery."""
        assert dc.get_format(mseed_v3_path) == ("MSEED", "3")

    def test_get_format_without_pymseed(self, tmp_path, hide_module):
        """MiniSEED headers can be detected without PyMseed installed."""
        hide_module("pymseed")
        v2_path = _write_mseed_v2_header(tmp_path / "test_v2.mseed")
        v3_path = tmp_path / "test_v3.mseed"
        v3_path.write_bytes(b"MS\x03" + bytes(45))
        assert MSeedV2().get_format(v2_path) == ("MSEED", "2")
        assert MSeedV2().get_format(v3_path) == ("MSEED", "3")

    def test_little_endian_v2(self, tmp_path):
        """A MiniSEED 2 file with little-endian headers is detected and read."""
        obspy = pytest.importorskip("obspy")
        pytest.importorskip("pymseed")
        data = np.arange(100, dtype=np.int32)
        start = obspy.UTCDateTime(2024, 1, 1)
        header = dict(network="XX", station="STA", channel="HSF", starttime=start)
        trace = obspy.Trace(data, header=header | {"sampling_rate": 10.0})
        path = tmp_path / "little.mseed"
        obspy.Stream([trace]).write(str(path), format="MSEED", byteorder="<")
        assert dc.get_format(path) == ("MSEED", "2")
        np.testing.assert_array_equal(dc.read(path)[0].data.ravel(), data)

    def test_get_format_too_small(self, tmp_path):
        """Small invalid files return False."""
        path = tmp_path / "bad.mseed"
        path.write_bytes(b"abc")
        assert MSeedV2().get_format(path) is False


class TestMiniSeedRead:
    """Tests for reading MiniSEED files."""

    def test_read_multichannel(self, mseed_v3_path):
        """Compatible traces are merged into one patch, labelled by SEED id."""
        patch = dc.read(mseed_v3_path, file_format="MSEED", file_version="3")[0]
        assert patch.dims == ("seed_id", "time")
        assert patch.get_array("seed_id").tolist() == [
            "XX.00000..HSF",
            "XX.00001..HSF",
            "XX.00002..HSF",
        ]
        assert patch.attrs.tag == ""
        assert patch.shape == (3, 10)
        assert np.all(patch.data[1] == np.arange(10) + 100)
        assert patch.get_coord("time").step == np.timedelta64(100_000_000, "ns")
        assert tuple(patch.coords.get_array("source_id")) == (
            "FDSN:XX_00000__H_S_F",
            "FDSN:XX_00001__H_S_F",
            "FDSN:XX_00002__H_S_F",
        )
        assert tuple(patch.coords.get_array("network")) == ("XX", "XX", "XX")
        assert tuple(patch.coords.get_array("station")) == ("00000", "00001", "00002")
        assert tuple(patch.coords.get_array("location")) == ("", "", "")
        assert tuple(patch.coords.get_array("channel")) == ("HSF", "HSF", "HSF")

    def test_same_channel_different_stations_merge(self, tmp_path):
        """Generic MiniSEED sources with compatible timing merge by station."""
        path = _write_mseed(
            tmp_path / "multi_station.mseed",
            source_ids=[
                "FDSN:XX_00066__H_S_F",
                "FDSN:XX_00067__H_S_F",
                "FDSN:XX_00068__H_S_F",
            ],
        )
        patch = dc.read(path, file_format="MSEED", file_version="3")[0]
        assert patch.shape == (3, 10)
        assert tuple(patch.coords.get_array("station")) == ("00066", "00067", "00068")
        assert tuple(patch.coords.get_array("channel")) == ("HSF", "HSF", "HSF")

    def test_different_seed_channels_are_separate_patches(self, tmp_path):
        """Different physical components should not be merged into one patch."""
        path = _write_mseed(
            tmp_path / "components.mseed",
            source_ids=[
                "FDSN:XX_TEST__B_H_N",
                "FDSN:XX_TEST__B_H_E",
                "FDSN:XX_TEST__B_H_Z",
            ],
        )
        spool = dc.read(path, file_format="MSEED", file_version="3")
        assert len(spool) == 3
        assert {x.coords.get_array("channel")[0] for x in spool} == {
            "BHE",
            "BHN",
            "BHZ",
        }

    def test_read_select_time_and_seed_id(self, mseed_v3_path):
        """Time and label selections are applied to the output patch."""
        time_min = np.datetime64("2024-01-01T00:00:00.200000000")
        time_max = np.datetime64("2024-01-01T00:00:00.500000000")
        patch = dc.read(
            mseed_v3_path,
            file_format="MSEED",
            file_version="3",
            time=(time_min, time_max),
            seed_id="XX.0000[12]..HSF",
        )[0]
        assert patch.shape == (2, 4)
        assert patch.get_array("station").tolist() == ["00001", "00002"]
        assert np.array_equal(patch.data[:, 0], [102, 202])
        assert patch.get_coord("time").min() == time_min

    def test_fractional_rate_is_exact(self, tmp_path):
        """A 40 Hz trace gets an exact 1/40 s step, not a rounded one."""
        path = _write_mseed(tmp_path / "forty.mseed", sample_rates=[40.0] * 3)
        patch = dc.read(path, file_format="MSEED", file_version="3")[0]
        time = patch.get_coord("time")
        assert time.step_exact == Fraction(1, 40)
        assert time.step == np.timedelta64(25_000_000, "ns")
        path = _write_mseed(tmp_path / "third.mseed", sample_rates=[3000.0] * 3)
        time = dc.read(path, file_format="MSEED", file_version="3")[0].get_coord("time")
        assert time.step_exact == Fraction(1, 3000)
        assert time.coord_range() == np.timedelta64(10 * 10**9 // 3000, "ns")

    def test_rate_belongs_to_the_time_axis(self, tmp_path):
        """No attribute repeats the rate; patches are found by step (#1952)."""
        for rate in (10.0, 1024.0):
            _write_mseed(tmp_path / f"{rate}.mseed", sample_rates=[rate] * 3)
        spool = dc.spool(tmp_path).update()
        contents = spool.get_contents()
        assert "sample_rate" not in contents
        for rate in (10.0, 1024.0):
            patch = spool[contents["time_step"] == dc.to_timedelta64(1 / rate)][0]
            assert patch.get_coord("time").step_exact == 1 / Fraction(rate)
            assert "sample_rate" not in dict(patch.attrs)

    def test_saved_with_the_attribute(self, tmp_path):
        """Patches saved with the rate as attribute load, and join with new ones."""
        path = _write_mseed(tmp_path / "a.mseed", sample_rates=[10.0] * 3)
        new = dc.read(path)[0]
        new.update_attrs(sample_rate=10.0).io.write(tmp_path / "saved.h5", "dasdae")
        saved = dc.read(tmp_path / "saved.h5")[0]
        assert saved.attrs.sample_rate == 10.0
        assert saved == new
        time = new.get_coord("time")
        later = new.update_coords(time_min=time.max() + time.step)
        joined = dc.spool([saved, later]).chunk(time=None, conflict="drop")
        assert len(joined) == 1
        assert joined[0].shape == (3, 2 * len(time))
        assert "sample_rate" not in dict(joined[0].attrs)

    @pytest.mark.parametrize(
        ("version", "rate", "step"),
        [(3, -3.0, Fraction(3)), (2, 33.3333, Fraction(3, 100))],
        ids=["period_3s_v3", "third_of_100hz_v2"],
    )
    def test_rate_of_simple_fraction(self, tmp_path, version, rate, step):
        """A rate stored as 1/3 Hz or 100/3 Hz gives an exact step. See #1829."""
        path = _write_mseed(
            tmp_path / "a.mseed", format_version=version, sample_rates=[rate] * 3
        )
        time = dc.read(path)[0].get_coord("time")
        assert time.step_exact == step
        assert len(dc.spool(path).get_contents()) == 1

    @pytest.mark.parametrize(
        ("version", "rate"),
        [(3, 0.999987123456789), (3, 250.00010681152344), (2, 99.9998), (2, 1000.002)],
    )
    def test_corrected_rate(self, tmp_path, version, rate):
        """A rate with many decimals is read, indexed and joined. See #1974."""
        # More than a day at the first rate. A version 2 header has 32 bit rates.
        count, rate = 90_000, float(np.float32(rate)) if version == 2 else rate
        start, step = 1_704_067_200_000_000_000, 10**9 / Fraction(rate)
        for first, last in ((0, 50_000), (50_000, count)):
            starts = [start + round(first * step / 1000) * 1000]
            data = [np.arange(first, last, dtype=np.int32)]
            path = tmp_path / f"{first}.mseed"
            _write_mseed(path, version, starts, [rate], ["FDSN:XX_0__H_S_F"], data)
        read = dc.read(tmp_path / "0.mseed")
        assert sum(x.shape[1] for x in read) == 50_000
        spool = dc.spool(tmp_path).update(progress=None)
        length = float(30_000 * step / 10**9)
        windows = spool.chunk(time=length, keep_partial=True)
        for joined in (spool.chunk(time=None), windows.chunk(time=None)):
            (patch,) = joined
            assert np.array_equal(patch.data[0], np.arange(count))
            off = patch.get_array("time")[-1].astype("int64") - start
            assert abs(off - (count - 1) * step) <= 1_000

    def test_slow_corrected_rate(self, tmp_path):
        """A step of many digits and decimals fits the index. See #1974."""
        path = _write_mseed(tmp_path / "a.mseed", sample_rates=[0.0100001234567] * 3)
        (patch,) = dc.spool(path)
        assert patch.get_coord("time") == dc.read(path)[0].get_coord("time")

    def test_trim_keeps_grid_and_boundary_sample(self, tmp_path):
        """Trimming at a whole second keeps that sample and the grid's phase."""
        pymseed = pytest.importorskip("pymseed")
        start = pymseed.timestr2nstime("2024-01-01T00:00:00Z")
        data = [np.arange(3000, dtype=np.int32)] * 3
        path = _write_mseed(
            tmp_path / "trim.mseed", sample_rates=[1024.0] * 3, data_samples=data
        )
        full = dc.read(path, file_format="MSEED", file_version="3")[0]
        t0 = np.datetime64(start, "ns")
        lo, hi = t0 + np.timedelta64(1, "s"), t0 + np.timedelta64(2, "s")
        trimmed = dc.read(path, file_format="MSEED", file_version="3", time=(lo, hi))[0]
        time = trimmed.get_coord("time")
        assert time.min() == lo and time.max() == hi
        assert time.step_exact == Fraction(1, 1024)
        # The trim discards the first record, so the grid is anchored on the
        # writer's rounded start of the second; labels agree to the ns.
        expected = full.get_coord("time").values[1024:2049]
        assert np.all(np.abs(time.values - expected) <= np.timedelta64(1, "ns"))
        odd = dc.read(
            path,
            file_format="MSEED",
            file_version="3",
            time=(full.get_coord("time")[3], None),
        )[0].get_coord("time")
        assert np.array_equal(odd.values, full.get_coord("time").values[3:])

    def test_nanosecond_gap_on_whole_grid_is_not_merged(self):
        """A one-nanosecond offset on a whole-nanosecond grid is a real gap."""
        assert mseed_utils._continues(1_000_000, 1_000_000, 1000.0)
        assert not mseed_utils._continues(1_000_000, 1_000_001, 1000.0)
        assert mseed_utils._continues(985_351_562, 985_351_563, 1024.0)
        assert not mseed_utils._continues(985_351_562, 985_351_565, 1024.0)

    def test_incompatible_sample_rates_are_separate_patches(self, tmp_path):
        """Incompatible traces are returned as separate patches."""
        path = _write_mseed(
            tmp_path / "mixed.mseed",
            format_version=3,
            sample_rates=[10.0, 20.0, 10.0],
        )
        spool = dc.read(path, file_format="MSEED", file_version="3")
        assert len(spool) == 2
        assert sorted(x.shape[0] for x in spool) == [1, 2]

    def test_unequal_sample_counts_are_separate_patches(self, tmp_path):
        """Unequal trace lengths are preserved in separate patches."""
        data_samples = [
            np.arange(10, dtype=np.int32),
            np.arange(7, dtype=np.int32) + 100,
            np.arange(10, dtype=np.int32) + 200,
        ]
        path = _write_mseed(tmp_path / "unequal.mseed", data_samples=data_samples)
        spool = dc.read(path, file_format="MSEED", file_version="3")
        assert len(spool) == 2
        assert sorted(x.shape for x in spool) == [(1, 7), (2, 10)]
        assert sorted(len(x.get_coord("time")) for x in spool) == [7, 10]
        assert [x.get_array("station").tolist() for x in spool] == [
            ["00000", "00002"],
            ["00001"],
        ]

    def test_read_source_patch_key(self, tmp_path):
        """source_patch_key filters logical MiniSEED groups."""
        path = _write_mseed(
            tmp_path / "mixed.mseed",
            format_version=3,
            sample_rates=[10.0, 20.0, 10.0],
        )
        summaries = dc.scan(path, file_format="MSEED", file_version="3")
        target = summaries[0].source_patch_key
        spool = dc.read(
            path, file_format="MSEED", file_version="3", source_patch_key=target
        )
        assert len(spool) == 1
        assert spool[0]._source.key == target

    def test_read_source_patch_key_with_time(self, mseed_v3_path):
        """source_patch_key from scan works with partial time reads."""
        target = dc.scan(mseed_v3_path, file_format="MSEED", file_version="3")[
            0
        ].source_patch_key
        time_min = np.datetime64("2024-01-01T00:00:00.200000000")
        time_max = np.datetime64("2024-01-01T00:00:00.500000000")
        spool = dc.read(
            mseed_v3_path,
            file_format="MSEED",
            file_version="3",
            source_patch_key=target,
            time=(time_min, time_max),
        )
        assert len(spool) == 1
        assert spool[0]._source.key == target
        assert spool[0].shape == (3, 4)
        assert spool[0].get_coord("time").min() == time_min

    def test_read_source_patch_key_with_non_overlapping_time(self, mseed_v3_path):
        """source_patch_key reads return empty spools for non-overlapping times."""
        target = dc.scan(mseed_v3_path, file_format="MSEED", file_version="3")[
            0
        ].source_patch_key
        spool = dc.read(
            mseed_v3_path,
            file_format="MSEED",
            file_version="3",
            source_patch_key=target,
            time=(
                np.datetime64("2024-01-01T01:00:00"),
                np.datetime64("2024-01-01T01:00:01"),
            ),
        )
        assert len(spool) == 0

    def test_source_patch_key_skips_unselected_record_unpack(self, monkeypatch):
        """source_patch_key reads do not decode records outside selected groups."""
        records = [
            _MiniSeedRecord("FDSN:XX_00000__H_S_F", samprate=10.0),
            _MiniSeedRecord("FDSN:XX_00001__H_S_F", samprate=20.0, fail_unpack=True),
        ]
        pymseed = _pymseed_for_records(records)
        monkeypatch.setattr(mseed_core, "optional_import", lambda name: pymseed)
        target = MSeedV3().get_metadata("unused")[0]._source.key
        patches = list(
            MSeedV3().read(
                "unused",
                source_patch_key=target,
            )
        )
        assert len(patches) == 1
        assert patches[0]._source.key == target
        assert patches[0].get_array("seed_id").tolist() == ["XX.00000..HSF"]

    def test_seed_id_filter_skips_unselected_record_unpack(self, monkeypatch):
        """Reads by label do not decode the records of other sources."""
        records = [
            _MiniSeedRecord("FDSN:XX_00000__H_S_F"),
            _MiniSeedRecord("FDSN:XX_00001__H_S_F", fail_unpack=True),
        ]
        monkeypatch.setattr(
            "dascore.io.mseed.core.optional_import",
            lambda name: _pymseed_for_records(records),
        )
        patches = list(
            MSeedV3().read(
                "unused",
                seed_id="XX.00000..HSF",
            )
        )
        assert len(patches) == 1
        assert patches[0].get_array("seed_id").tolist() == ["XX.00000..HSF"]

    def test_unmatched_source_patch_key_returns_no_patches(self, monkeypatch):
        """Unknown source patch IDs produce no decoded patches."""
        records = [_MiniSeedRecord("FDSN:XX_00000__H_S_F", fail_unpack=True)]
        monkeypatch.setattr(
            "dascore.io.mseed.core.optional_import",
            lambda name: _pymseed_for_records(records),
        )
        patches = list(
            MSeedV3().read(
                "unused",
                source_patch_key="v3:XX..HSF:1:10:3",
            )
        )
        assert patches == []

    def test_unmatched_seed_id_returns_no_patches(self, monkeypatch):
        """Labels which no source has produce no decoded patches."""
        records = [_MiniSeedRecord("FDSN:XX_00000__H_S_F", fail_unpack=True)]
        monkeypatch.setattr(
            "dascore.io.mseed.core.optional_import",
            lambda name: _pymseed_for_records(records),
        )
        patches = list(
            MSeedV3().read(
                "unused",
                seed_id="XX.00010..HSF",
            )
        )
        assert patches == []

    def test_discontinuous_source_records_are_separate_patches(self, tmp_path):
        """Discontinuous records for one source ID are not coalesced."""
        pymseed = pytest.importorskip("pymseed")

        start = pymseed.timestr2nstime("2024-01-01T00:00:00Z")
        path = _write_mseed(
            tmp_path / "discontinuous.mseed",
            source_ids=["FDSN:XX_TEST__H_S_F", "FDSN:XX_TEST__H_S_F"],
            starts=[start, start + 2_000_000_000],
        )
        spool = dc.read(path, file_format="MSEED", file_version="3")
        assert len(spool) == 2


class TestUnsampledRecords:
    """Records at 0 Hz, such as a digitizer's log, have no times. See #1869."""

    @staticmethod
    def _records(source_id, data, rate, encoding, kind):
        """One source's samples from 1970 on, as MiniSEED 2 records."""
        pymseed = pytest.importorskip("pymseed")
        record = pymseed.MS3Record()
        record.sourceid = source_id
        record.starttime = 0
        record.samprate = rate
        record.encoding = encoding
        record.reclen = 512
        record.formatversion = 2
        return b"".join(record.generate(data, kind))

    def _log(self):
        """A log record at 0 Hz."""
        pymseed = pytest.importorskip("pymseed")
        text = np.frombuffer(b"clock locked to GPS", "uint8")
        source_id = "FDSN:XX_STA_00_L_O_G"
        return self._records(source_id, text, 0.0, pymseed.DataEncoding.TEXT, "t")

    def _waves(self):
        """One second of waveforms at 100 Hz."""
        pymseed = pytest.importorskip("pymseed")
        data = np.arange(100, dtype="int32")
        source_id = "FDSN:XX_STA_00_H_H_Z"
        return self._records(source_id, data, 100.0, pymseed.DataEncoding.INT32, "i")

    def test_read_leaves_log_out(self, tmp_path):
        """The waveforms are read, and the log's source is named."""
        path = tmp_path / "day.mseed"
        path.write_bytes(self._waves() + self._log())
        with pytest.warns(DASCoreWarning, match="FDSN:XX_STA_00_L_O_G"):
            (patch,) = dc.read(path)
        assert patch.get_array("channel").tolist() == ["HHZ"]
        np.testing.assert_array_equal(patch.data, np.arange(100)[None, :])

    def test_spool_indexes_waveforms(self, tmp_path):
        """A directory's index keeps the file, with its waveforms."""
        (tmp_path / "day.mseed").write_bytes(self._waves() + self._log())
        with pytest.warns(DASCoreWarning, match="0 Hz"):
            spool = dc.spool(tmp_path).update(progress=None)
            patch = spool[0]
        assert len(spool) == 1
        assert patch.shape == (1, 100)

    def test_log_alone_gives_no_patches(self, tmp_path):
        """A file holding only a log has no patches."""
        path = tmp_path / "log.mseed"
        path.write_bytes(self._log())
        with pytest.warns(DASCoreWarning, match="0 Hz"):
            assert len(dc.read(path)) == 0


class TestVersion2Starts:
    """Version 2 headers state starts in microseconds, or in tenths of a ms."""

    start = 1_704_067_200_000_000_000

    @staticmethod
    def _coarse(path):
        """Return a record without blockette 1001, which has the microseconds."""
        record = bytearray(path.read_bytes())
        if record[56:58] == b"\x03\xe9":  # the second blockette is unlinked
            record[39], record[50:52] = 1, b"\0\0"
        return bytes(record)

    def _write(self, path, rate, unit, firsts, count=99, shifts=None, version=2):
        """Write a record of count samples from each sample number in firsts."""
        content = b""
        for ind, first in enumerate(firsts):
            exact = self.start + 123_456_789 + first * Fraction(10**9, rate)
            start = round(exact / unit) * unit + (shifts[ind] if shifts else 0)
            data = np.arange(first, first + count, dtype=np.int32)
            _write_mseed(
                path, version, [start], [float(rate)], ["FDSN:XX_00000__H_S_F"], [data]
            )
            content += self._coarse(path) if unit == 100_000 else path.read_bytes()
        path.write_bytes(content)
        return path

    @pytest.mark.parametrize("unit", [1_000, 100_000])
    @pytest.mark.parametrize("rate", [128, 512, 1024])
    def test_recording_is_one_patch(self, tmp_path, rate, unit):
        """Rounded starts don't split a recording, however it is read (#1960)."""
        path = self._write(tmp_path / "a.mseed", rate, unit, range(0, 99 * 60, 99))
        (patch,) = dc.read(path)
        assert np.array_equal(patch.data[0], np.arange(99 * 60))
        time = patch.get_coord("time")
        assert time.step_exact == Fraction(1, rate)
        (summary,) = dc.scan(path)
        assert summary.shape == patch.shape
        window = (time[2_000], time[4_000])
        spool = dc.spool(tmp_path).update()
        lazy = spool.set_backend("lazy")
        parts = (dc.read(path, time=window), spool.select(time=window))
        for (part,) in (*parts, lazy.select(time=window)):
            assert np.array_equal(part.load().data[0], np.arange(2_000, 4_001))
            assert np.array_equal(part.get_array("time"), time.values[2_000:4_001])

    @pytest.mark.parametrize("unit", [1_000, 100_000])
    @pytest.mark.parametrize(
        "rate", [100, 128, 1_024, 5_000, 8_192, 10_000, 300_000, 1_000_000]
    )
    @pytest.mark.parametrize("off", [-1, 1])
    def test_one_sample_is_a_gap_or_overlap(self, tmp_path, rate, unit, off):
        """One missing or repeated sample splits where the header can show it."""
        if Fraction(10**9, rate) < unit:
            pytest.skip("Headers of this unit do not tell the samples apart.")
        path = tmp_path / "a.mseed"
        for count in range(20, 60, 3):
            self._write(path, rate, unit, [0, count + off], count=count)
            assert len(dc.read(path)) == 2

    @pytest.mark.parametrize(
        "rate, count, start, first",
        [
            (9_990, 2, 200_000, 1),  # repeated
            (8_192, 513, 62_600_000, 512),  # repeated
            (8_192, 511, 62_400_000, 512),  # missing
        ],
    )
    def test_boundary_of_coarse_starts(self, tmp_path, rate, count, start, first):
        """A sample too many or few, just within the rounding, still splits."""
        path, content = tmp_path / "a.mseed", b""
        for ns, num in ((0, 0), (start, first)):
            data = np.arange(num, num + count, dtype=np.int32)
            starts = [self.start + ns]
            _write_mseed(path, 2, starts, [rate], ["FDSN:XX_0__H_S_F"], [data])
            content += self._coarse(path)
        path.write_bytes(content)
        assert len(dc.read(path)) == 2

    @pytest.mark.parametrize("units", [(100_000, 1_000), (1_000, 100_000)])
    @pytest.mark.parametrize("rate, skip, parts", [(128, 0, 1), (23_150, 1, 2)])
    def test_mixed_precision(self, tmp_path, units, rate, skip, parts):
        """Of two headers the coarser says what is rounding, and what may be a gap."""
        content = b""
        for ind, unit in enumerate(units):
            path = self._write(tmp_path / "a.mseed", rate, unit, [ind * (99 + skip)])
            content += path.read_bytes()
        path.write_bytes(content)
        assert len(dc.read(path)) == parts

    def test_drift_is_not_followed(self, tmp_path):
        """Starts are held to the stretch's first, not each to the one before."""
        firsts, shifts = range(0, 990, 99), range(0, 10_000, 1_000)
        path = self._write(tmp_path / "a.mseed", 100, 1_000, firsts, shifts=shifts)
        # A record a microsecond late is within the precision, one of two is not.
        assert [x.shape[1] for x in dc.read(path)] == [198] * 5

    def test_version_3_is_exact(self, tmp_path):
        """Version 3 states nanoseconds, so a microsecond is a gap there."""
        path = tmp_path / "a.mseed"
        self._write(path, 128, 1, [0, 99], shifts=[0, 1_000], version=3)
        assert len(dc.read(path)) == 2


class TestSeedIds:
    """How a MiniSEED source identifier becomes a label and codes."""

    @pytest.mark.parametrize(
        ("source_id", "seed_id", "channel"),
        [
            ("FDSN:UU_AR_01_H_H_Z", "UU.AR.01.HHZ", "HHZ"),
            ("FDSN:UU_AR__H_H_Z", "UU.AR..HHZ", "HHZ"),
            ("FDSN:UU_AR_01_HH_HY_ZZ", "UU.AR.01.HH_HY_ZZ", "HH_HY_ZZ"),
            ("FDSN:UU_AR_01_H__Z", "UU.AR.01.H__Z", "H__Z"),
            ("FDSN:UU_AR_0.1_H_H_Z", "UU.AR.0.1.HHZ", "HHZ"),
            ("FDSN:UU_A.R_01_H_H_Z", "UU.A%2ER.01.HHZ", "HHZ"),
            # Padding goes, as a code of "HZ" is stored; other blanks stay.
            ("FDSN:UU_AR_01_H_Z_", "UU.AR.01.HZ", "HZ"),
            ("FDSN:UU_AR_01_H_Z_Z", "UU.AR.01.HZZ", "HZZ"),
            ("FDSN:UU_AR_01__H_Z", "UU.AR.01._H_Z", "_H_Z"),
            ("my-sensor", "my-sensor", ""),
            ("UU.AR.01.HHZ", "UU%2EAR%2E01%2EHHZ", ""),
        ],
    )
    def test_labels(self, tmp_path, source_id, seed_id, channel):
        """The label is the four codes; the source_id coordinate is verbatim."""
        path = _write_mseed(tmp_path / "x.mseed", source_ids=[source_id])
        (patch,) = dc.read(path)
        assert patch.get_array("seed_id").tolist() == [seed_id]
        assert patch.get_array("channel").tolist() == [channel]
        assert patch.get_array("source_id").tolist() == [source_id]

    @pytest.mark.parametrize(
        "ids",
        [
            [
                "FDSN:UU.AR_01_02_H_H_Z",
                "FDSN:UU_AR.01_02_H_H_Z",
                "FDSN:UU_AR_01.02_H_H_Z",
                "FDSN:UU%2EAR_01_02_H_H_Z",
            ],
            ["FDSN:_AR____", "AR", "FDSN:_AR__A__"],
            [f"FDSN:UU_AR_01_{x}" for x in ("H_Z_", "H__Z", "_H_Z", "__Z", "Z__")],
        ],
        ids=["dots", "not_fdsn", "blanks"],
    )
    def test_sources_do_not_collide(self, tmp_path, ids):
        """Two sources whose codes look alike keep two labels."""
        path = _write_mseed(tmp_path / "x.mseed", source_ids=ids)
        labels = [y for x in dc.read(path) for y in x.get_array("seed_id")]
        assert len(labels) == len(set(labels)) == len(ids)

    @pytest.mark.parametrize(
        ("second", "rate", "shapes"),
        [
            (3, 10.0, [(1, 10), (1, 10)]),
            (0, 20.0, [(1, 10), (1, 10)]),
        ],
        ids=["gap", "rates"],
    )
    def test_two_traces_of_one_source(self, tmp_path, second, rate, shapes):
        """Every trace is kept under its source's label, in one patch or two."""
        start = 1_704_067_200_000_000_000
        # Written apart, as the library would join or drop what overlaps.
        parts = [
            _write_mseed(
                tmp_path / f"{num}.part",
                source_ids=["FDSN:UU_AR_01_H_H_Z"],
                starts=[start + num * second * 1_000_000_000],
                sample_rates=[(10.0, rate)[num]],
                data_samples=[np.full(10, num, np.int32)],
            )
            for num in (0, 1)
        ]
        path = tmp_path / "two.mseed"
        path.write_bytes(b"".join(x.read_bytes() for x in parts))
        patches = list(dc.read(path))
        assert [x.shape for x in patches] == shapes
        labels = [y for x in patches for y in x.get_array("seed_id")]
        assert labels == ["UU.AR.01.HHZ"] * 2
        assert [y for x in patches for y in x.data[:, 0]] == [0, 1]
        # A merge along time neither closes the gap nor drops a trace.
        assert [x.shape for x in dc.spool(patches).chunk(time=None)] == shapes

    def test_source_held_twice(self, tmp_path):
        """Each recording of a source held twice is a patch. See #1864."""
        start = 1_704_067_200_000_000_000
        parts = [
            _write_mseed(
                tmp_path / f"{num}.part",
                source_ids=["FDSN:UU_AR_01_H_H_Z"],
                starts=[start + second * 1_000_000_000],
                data_samples=[np.full(10, num, np.int32)],
            ).read_bytes()
            for num, second in enumerate((0, 0, 1))
        ]
        folder = tmp_path / "files"
        folder.mkdir()
        (folder / "a.mseed").write_bytes(parts[0] + parts[1])
        (folder / "b.mseed").write_bytes(parts[2])
        patches = list(dc.read(folder / "a.mseed"))
        assert [x.shape for x in patches] == [(1, 10), (1, 10)]
        assert [x.data[0, 0] for x in patches] == [0, 1]
        assert len({x.summary.source_patch_key for x in patches}) == 2
        # The overlap merges, as others do, and the next file joins it.
        merged = dc.spool(folder).update(progress=None).chunk(time=None)
        assert [x.shape for x in merged] == [(1, 20)]

    @pytest.mark.parametrize("value", [(1, 3), (1, None), 1, np.array([0, 1])], ids=str)
    def test_numbers_do_not_select(self, mseed_v3_path, value):
        """Channel numbers, which read as rows before, raise rather than miss."""
        with pytest.raises(CoordError, match="do not support"):
            dc.read(mseed_v3_path, channel=value)

    def test_rows_select_by_position(self, mseed_v3_path):
        """Positions still pick rows, and an open range picks them all."""
        patch = dc.read(mseed_v3_path, seed_id=(1, 3), samples=True)[0]
        assert patch.get_array("station").tolist() == ["00001", "00002"]
        for value in (..., (None, None)):
            assert dc.read(mseed_v3_path, channel=value)[0].shape == (3, 10)


class TestGrowingFile:
    """A file which gets records after it was indexed. See #1925."""

    a, b = "FDSN:XX_A__H_S_F", "FDSN:XX_B__H_S_F"
    match = r"day\.mseed changed since it was indexed, call update\(\)"

    @staticmethod
    def _add(path, *parts):
        """Add (source, first second, first value, count) at 10 Hz to a file."""
        start, part = 1_704_067_200_000_000_000, path.with_suffix(".part")
        for source, second, value, count in parts:
            _write_mseed(
                part,
                source_ids=[source],
                starts=[start + second * 1_000_000_000],
                data_samples=[np.arange(value, value + count, dtype=np.int32)],
            )
            with path.open("ab") as file:
                file.write(part.read_bytes())
            part.unlink()

    @pytest.fixture
    def path(self, tmp_path):
        """The path of a file to grow, in a folder of its own."""
        return tmp_path / "day.mseed"

    def _spool(self, path, *parts):
        """Write a file, and index its folder."""
        self._add(path, *parts)
        return dc.spool(path.parent).update(progress=None)

    @pytest.mark.parametrize("gap", [False, True], ids=["one patch", "gap"])
    def test_windows_listed_before(self, path, gap):
        """The windows and patches listed before hold the samples they held."""
        parts = [(self.a, 0, 0, 60), (self.a, 20, 200, 60)][: 1 + gap]
        spool = self._spool(path, *parts)
        chunked = spool.chunk(time=2)
        windows = [x.data for x in chunked]
        assert len(windows) == 3 * len(parts)
        lazy = list(spool.set_backend("lazy"))
        second = 26 if gap else 6
        self._add(path, (self.a, second, 1_000, 60))
        for new, old in zip(chunked, windows, strict=True):
            np.testing.assert_array_equal(new.data, old)
        for patch, (_, _, value, count) in zip(lazy, parts, strict=True):
            expected = [np.arange(value, value + count)]
            np.testing.assert_array_equal(patch.load().data, expected)
        updated = spool.update(progress=None)
        assert [x.shape[1] for x in updated] == [60] * gap + [120]

    def test_station_ahead(self, path):
        """A patch one of whose stations got ahead is refused, naming the file."""
        parts = [(x, y, 0, 60) for x in (self.a, self.b) for y in (0, 20)]
        spool = self._spool(path, *parts)
        chunked, lazy = spool.chunk(time=2), spool.set_backend("lazy")[1]
        self._add(path, (self.a, 26, 60, 60))
        with pytest.warns(UserWarning, match=self.match) as record:
            windows = list(chunked)
        assert len(record) == 3
        assert [x.shape for x in windows] == [(2, 20)] * 3
        with pytest.raises(PatchAttributeError, match=self.match):
            lazy.load()
        assert len(spool.update(progress=None)) == 3

    def test_station_ahead_in_only_patch(self, path):
        """Of a file indexed with one patch, which has two now, the error says so."""
        spool = self._spool(path, (self.a, 0, 0, 60), (self.b, 0, 0, 60))
        self._add(path, (self.a, 6, 60, 60))
        with pytest.raises(PatchAttributeError, match=self.match):
            list(spool.chunk(time=2))
        assert len(spool.update(progress=None)) == 2

    def test_station_added(self, path):
        """A new station's samples never come under another one's label."""
        after = path.with_name("next.mseed")
        self._add(after, (self.b, 26, 60, 60))
        spool = self._spool(path, (self.b, 0, 0, 60), (self.b, 20, 0, 60))
        lazy = spool.set_backend("lazy")
        patches = [lazy[1], lazy.chunk(time=None)[1]]
        assert [x.shape for x in patches] == [(1, 60), (1, 120)]
        self._add(path, (self.a, 20, 900, 60))
        for patch in patches:
            with pytest.raises(PatchAttributeError, match=self.match):
                patch.load()

    def test_patch_cut_by_another_recording(self, path):
        """The windows of a patch which a record amid it cuts are refused."""
        spool = self._spool(path, *[(self.a, x, 0, 30) for x in (0, 20, 23)])
        chunked = spool.chunk(time=2)
        assert len(chunked) == 4
        self._add(path, (self.a, 21, 900, 30))
        with pytest.warns(UserWarning, match=self.match) as record:
            windows = list(chunked)
        assert len(record) == 3
        assert [x.shape for x in windows] == [(1, 20)]

    @pytest.mark.parametrize(
        "second, count",
        [(26, 5), (26, 60), (6, 140)],
        ids=["five samples", "a record", "the gap"],
    )
    def test_loads_what_was_listed(self, path, second, count):
        """No window grows or moves with its patch, however it was selected."""
        spool = self._spool(path, (self.a, 0, 0, 60), (self.a, 20, 200, 60))
        tail = spool.select(time=(-20, None), samples=True)
        spools = [spool, spool.chunk(time=6), tail, tail.chunk(time=1)]
        spools += [tail.chunk(time=None), spool.select(time=(-1, None), relative=True)]
        listed = [list(x) for x in spools]
        assert [len(x) for x in listed] == [2, 2, 2, 4, 2, 2]
        self._add(path, (self.a, second, 1_000, count))
        if second == 6:  # the second stretch is the end of the first now
            spools, listed = [x[:1] for x in spools], [x[:1] for x in listed]
        for old, new in zip(listed, spools, strict=True):
            for before, after in zip(old, new, strict=True):
                assert after.coords == before.coords
                np.testing.assert_array_equal(after.data, before.data)

    def test_recordings_of_one_start(self, path):
        """The shorter of two recordings of one start grows, and both are found."""
        parts = [(self.a, 0, 100, 60), (self.a, 0, 200, 30)]
        spool = self._spool(path, *parts)
        listed = {x.shape[1]: x.data for x in spool}
        assert set(listed) == {30, 60}
        self._add(path, (self.a, 3, 230, 30))
        for patch in spool:
            np.testing.assert_array_equal(patch.data, listed[patch.shape[1]])
        assert [x.shape[1] for x in spool.update(progress=None)] == [60, 60]


class TestMiniSeedScan:
    """Tests for scanning MiniSEED files."""

    def test_scan(self, mseed_v3_path):
        """Scan returns metadata for the logical MiniSEED patch."""
        summary = dc.scan(mseed_v3_path, file_format="MSEED", file_version="3")[0]
        assert summary.dims == ("seed_id", "time")
        assert summary.shape == (3, 10)
        assert summary.dtype == "int32"
        assert summary.source_format == "MSEED"
        assert summary.source_version == "3"
        assert summary.source_patch_key

    @pytest.mark.parametrize(
        ("fixture_name", "file_version"),
        (("mseed_v2_path", "2"), ("mseed_v3_path", "3")),
    )
    def test_scan_matches_read_summary(self, request, fixture_name, file_version):
        """Light scan metadata matches the corresponding read summary."""
        path = request.getfixturevalue(fixture_name)
        summary = dc.scan(path, file_format="MSEED", file_version=file_version)[0]
        patch_summary = dc.read(path, file_format="MSEED", file_version=file_version)[
            0
        ].summary
        assert summary.dims == patch_summary.dims
        assert summary.shape == patch_summary.shape
        assert summary.dtype == patch_summary.dtype
        assert summary.source_patch_key == patch_summary.source_patch_key
        for dim in summary.dims:
            scan_coord = summary.get_coord_summary(dim)
            read_coord = patch_summary.get_coord_summary(dim)
            assert scan_coord.min == read_coord.min
            assert scan_coord.max == read_coord.max
            assert scan_coord.step == read_coord.step

    def test_scan_v2_metadata(self, mseed_v2_path):
        """MiniSEED v2 scan reports expected metadata from headers."""
        summary = dc.scan(mseed_v2_path, file_format="MSEED", file_version="2")[0]
        assert summary.shape == (3, 10)
        assert summary.dtype == "int32"
        assert summary.source_format == "MSEED"
        assert summary.source_version == "2"
        assert summary.source_patch_key.startswith("v2:")

    def test_scan_does_not_unpack_records(self, monkeypatch):
        """Scan uses record headers without decoding sample payloads."""

        class Record:
            sourceid = "FDSN:XX_00000__H_S_F"
            formatversion = 3
            starttime = 0
            samprate = 10.0
            samplecnt = 10
            sampletype = None
            encoding = 3
            pubversion = 0
            reclen = 256

            def unpack_data(self):
                raise AssertionError("scan should not unpack samples")

        class PyMseed:
            class MS3Record:
                @staticmethod
                def from_file(path, *, unpack_data):
                    assert path == "unused"
                    assert unpack_data is False
                    yield Record()

            @staticmethod
            def sourceid2nslc(source_id):
                assert source_id == Record.sourceid
                return "XX", "00000", "", "HSF"

        payload = mseed_utils._scan_patches("unused", PyMseed)[0]
        assert payload.shape == (1, 10)
        assert payload.dtype == "int32"

    def test_missing_pymseed_raises(self, mseed_v3_path, hide_module):
        """Explicit MiniSEED reads require PyMseed."""
        hide_module("pymseed")
        with pytest.raises(MissingOptionalDependencyError):
            dc.read(mseed_v3_path, file_format="MSEED", file_version="3")

        with pytest.raises(MissingOptionalDependencyError):
            dc.scan(mseed_v3_path, file_format="MSEED", file_version="3")


class TestMiniSeedUtils:
    """Focused tests for MiniSEED helper edge cases."""

    def test_zero_sample_rate_raises(self):
        """A zero sample rate cannot be converted to a sample step."""
        with pytest.raises(ValueError, match="sample rate"):
            mseed_utils._duration_ns(0)

    def test_negative_sample_rate_is_sample_period(self):
        """Negative MiniSEED sample rates are interpreted as sample periods."""
        assert mseed_utils._duration_ns(-0.1) == 100_000_000

    def test_next_start_ns_avoids_sample_step_drift(self):
        """Record adjacency uses total duration instead of rounded sample steps."""
        segment = _trace_summary(sample_rate=3.0, sample_count=3)
        assert segment.sample_step_ns == 333_333_333
        assert segment.next_start_ns == 1_000_000_000

    @pytest.mark.parametrize("limits", [..., (None, ...)])
    def test_open_time_limits(self, monkeypatch, limits):
        """None and ellipsis are open time bounds at the read boundary."""
        records = [_MiniSeedRecord()]
        pymseed = _pymseed_for_records(records)
        monkeypatch.setattr(mseed_core, "optional_import", lambda name: pymseed)
        patch = MSeedV3().read("unused", time=limits)[0]
        np.testing.assert_array_equal(patch.data, np.arange(3)[None, :])

    def test_exact_time_limits_and_trim(self, monkeypatch):
        """A fractional selection preserves the original exact grid and samples."""
        records = [_MiniSeedRecord(data=np.arange(6, dtype=np.int32), samprate=3)]
        pymseed = _pymseed_for_records(records)
        monkeypatch.setattr(mseed_core, "optional_import", lambda name: pymseed)
        reader = MSeedV3()
        full = reader.read("unused")[0]
        selected = reader.read(
            "unused",
            time=(np.datetime64(333333334, "ns"), np.datetime64(1400000000, "ns")),
        )[0]
        np.testing.assert_array_equal(selected.data, [[2, 3, 4]])
        expected = full.select(time=(2, 5), samples=True)
        assert selected.coords == expected.coords
        assert selected.get_coord("time").step_exact == Fraction(1, 3)

    def test_bad_source_id_falls_back_to_station(self):
        """Unparseable source IDs are still preserved."""

        class BadPyMseed:
            @staticmethod
            def sourceid2nslc(source_id):
                raise ValueError("bad source id")

        assert mseed_utils._source_id_to_nslc(BadPyMseed, "not-fdsn") == (
            "",
            "not-fdsn",
            "",
            "",
        )

    def test_source_id_error_falls_back_to_station(self):
        """PyMseed source ID parser errors are treated as unparseable IDs."""

        class BadPyMseed:
            class SourceIDError(Exception):
                pass

            @staticmethod
            def sourceid2nslc(source_id):
                raise BadPyMseed.SourceIDError("bad source id")

        assert mseed_utils._source_id_to_nslc(BadPyMseed, "not-fdsn") == (
            "",
            "not-fdsn",
            "",
            "",
        )

    def test_unexpected_source_id_errors_propagate(self):
        """Only expected source ID parser errors are swallowed."""

        class BadPyMseed:
            @staticmethod
            def sourceid2nslc(source_id):
                raise RuntimeError("unexpected bug")

        with pytest.raises(RuntimeError, match="unexpected bug"):
            mseed_utils._source_id_to_nslc(BadPyMseed, "not-fdsn")

    def test_read_skips_non_overlapping_records(self, monkeypatch):
        """A nonoverlapping time query is rejected before sample unpacking."""
        records = [_MiniSeedRecord(fail_unpack=True)]
        pymseed = _pymseed_for_records(records)
        monkeypatch.setattr(mseed_core, "optional_import", lambda name: pymseed)
        assert len(MSeedV3().read("unused", time=(np.datetime64(1, "s"), None))) == 0

    def test_time_range_between_samples_is_empty(self, monkeypatch):
        """A time window between adjacent samples yields no data."""
        records = [_MiniSeedRecord(fail_unpack=True)]
        pymseed = _pymseed_for_records(records)
        monkeypatch.setattr(mseed_core, "optional_import", lambda name: pymseed)
        patches = MSeedV3().read(
            "unused",
            time=(np.datetime64(25_000_000, "ns"), np.datetime64(75_000_000, "ns")),
        )
        assert len(patches) == 0

    def test_record_dtype_from_sample_type(self):
        """Populated sample types are preferred when inferring scan dtype."""

        class Record:
            sampletype = "d"
            encoding = 3

        assert mseed_utils._record_dtype(Record()) == "float64"

    # One encoding per distinct dtype the table maps to, plus one it does
    # not know: repeating int32 for 3, 10 and 11 says the same thing thrice.
    @pytest.mark.parametrize(
        ("encoding", "dtype"),
        (
            (0, "S1"),
            (1, "int32"),
            (3, "int32"),
            (4, "float32"),
            (5, "float64"),
            (999, ""),
        ),
    )
    def test_record_dtype_from_encoding(self, encoding, dtype):
        """MiniSEED scan dtype can be inferred from known encodings."""

        class Record:
            sampletype = None

        Record.encoding = encoding
        assert mseed_utils._record_dtype(Record()) == dtype

    def test_contiguous_source_summaries_are_coalesced(self):
        """Contiguous scan summaries from one source are merged."""
        first = _trace_summary()
        second = _trace_summary(start_ns=first.next_start_ns)
        out = mseed_utils._coalesce_source_summaries([second, first])
        assert len(out) == 1
        assert out[0].sample_count == first.sample_count + second.sample_count

    def test_discontinuous_source_summaries_are_not_coalesced(self):
        """Discontinuous scan summaries from one source stay separate."""
        first = _trace_summary()
        second = _trace_summary(start_ns=first.next_start_ns + first.sample_step_ns)
        out = mseed_utils._coalesce_source_summaries([first, second])
        assert len(out) == 2

    def test_different_encodings_are_separate_in_scan_and_read(self, monkeypatch):
        """Changing encoding separates records in both metadata and loaded data."""
        records = [_MiniSeedRecord(), _MiniSeedRecord(starttime=300_000_000)]
        records[1].encoding = 11
        pymseed = _pymseed_for_records(records)
        monkeypatch.setattr(mseed_core, "optional_import", lambda name: pymseed)
        reader = MSeedV3()
        metadata = reader.get_metadata("unused")
        patches = reader.read("unused")
        assert len(metadata) == len(patches) == 2
        for description, patch in zip(metadata, patches, strict=True):
            assert description.coords == patch.coords
            assert description.attrs.sample_type == patch.attrs.sample_type
            np.testing.assert_array_equal(patch.data, np.arange(3)[None, :])

    def test_groups_arrive_in_station_order(self):
        """Groups list rows in station order, not source ID order."""
        long, short = (
            _trace_summary(station=x, source_id=f"FDSN:XX_{x}__H_S_F")
            for x in ("ABC", "AB")
        )
        ((_, group),) = mseed_utils._group_segments([long, short])
        assert [x.station for x in group] == ["AB", "ABC"]

    def test_source_patch_key_uses_group_key_fields(self):
        """Source patch IDs are built from the typed MiniSEED group key."""
        group_key = mseed_utils._TraceGroupKey(
            format_version="3",
            network="XX",
            location="",
            channel="HSF",
            start_ns=10,
            sample_rate=10.0,
            sample_count=12,
        )
        key = mseed_utils._source_patch_key(group_key, [_trace_summary()])
        assert key.startswith("v3:XX..HSF:10:10:") and key.endswith(":12")

    def test_detect_format_no_records(self):
        """Streams with no records are not MiniSEED."""
        assert mseed_utils._detect_format(io.BytesIO()) is False

    def test_detect_format_unsupported_version(self):
        """Unsupported MiniSEED versions are rejected."""
        stream = io.BytesIO(b"MS\x04" + bytes(45))
        assert mseed_utils._detect_format(stream) is False

    @pytest.mark.parametrize("channel", [b"Z  ", b"HZ "])
    def test_padded_channel(self, tmp_path, channel):
        """Legacy right-padded channels detect and decode through public IO."""
        path = _write_mseed(
            tmp_path / "padded.mseed",
            format_version=2,
            source_ids=["FDSN:BP_D0000__H_S_F"],
        )
        with path.open("r+b") as stream:
            stream.seek(15)
            stream.write(channel)
        assert dc.get_format(path) == ("MSEED", "2")
        patch = dc.read(path)[0]
        assert np.array_equal(patch.data, np.arange(10)[None, :])
        code = channel.decode().strip()
        assert patch.get_array("channel").tolist() == [code]
        assert patch.get_array("seed_id").tolist() == [f"BP.D0000..{code}"]

    def test_blank_channel(self, tmp_path):
        """A blank channel code detects, scans and reads."""
        path = _write_mseed(
            tmp_path / "blank.mseed",
            format_version=2,
            source_ids=["FDSN:BP_D0000__H_S_F"],
        )
        with path.open("r+b") as stream:
            stream.seek(15)
            stream.write(b"   ")
        assert dc.get_format(path) == ("MSEED", "2")
        assert len(dc.scan(path)) == 1
        patch = dc.read(path)[0]
        assert np.array_equal(patch.data, np.arange(10)[None, :])
        assert patch.get_array("channel").tolist() == [""]
        assert patch.get_array("seed_id").tolist() == ["BP.D0000.."]

    @pytest.mark.parametrize(
        "codes, seed_id",
        [
            (b"STA  00HHZ  ", ".STA.00.HHZ"),
            (b"       HHZXX", "XX...HHZ"),
            (b"            ", "..."),
            (b"sta  00hhzxx", "xx.sta.00.hhz"),
            (b"B-12 00HHZX-", "X-.B-12.00.HHZ"),
            (b"STA\0\0\0\0HHZXX", "XX.STA..HHZ"),
            (b"STA  00H ZXX", "XX.STA.00.H__Z"),
        ],
    )
    def test_blank_and_unusual_codes(self, tmp_path, codes, seed_id):
        """A file is found, alone and in its folder, whatever its codes are."""
        path = _write_mseed(
            tmp_path / "codes.mseed",
            format_version=2,
            source_ids=["FDSN:BP_D0000__H_S_F"],
        )
        with path.open("r+b") as stream:
            stream.seek(8)
            stream.write(codes)
        assert dc.get_format(path) == ("MSEED", "2")
        for patch in (dc.read(path)[0], dc.spool(tmp_path)[0]):
            assert np.array_equal(patch.data, np.arange(10)[None, :])
            assert patch.get_array("seed_id").tolist() == [seed_id]

    @pytest.mark.parametrize("fill", [b"0", b"\t"])
    def test_text_is_not_mseed(self, tmp_path, fill):
        """Text which starts as a MiniSEED 2 record does is still text."""
        path = tmp_path / "table.txt"
        path.write_bytes(b"000001D " + fill * 100)
        assert MSeedV2().get_format(path) is False

    @pytest.mark.parametrize(
        "field,value",
        (
            ("sequence", b"A00001"),
            ("record_type", b"X"),
            ("reserved", b"X"),
            ("year", bytes.fromhex("0700")),
            ("data_offset", bytes.fromhex("002f")),
            ("sample_count", bytes.fromhex("0000")),
        ),
    )
    def test_detect_mseed_v2_header_rejects_invalid_fields(self, field, value):
        """Each fixed-header guard can reject invalid MiniSEED 2 headers."""
        header = _mseed_v2_header()
        slices = {
            "sequence": slice(0, 6),
            "record_type": slice(6, 7),
            "reserved": slice(7, 8),
            "year": slice(20, 22),
            "data_offset": slice(44, 46),
            "sample_count": slice(30, 32),
        }
        header[slices[field]] = value
        assert not mseed_utils._detect_mseed_v2_header(header)

    def test_detect_mseed_v2_header_rejects_short_header(self):
        """Truncated fixed headers are not MiniSEED 2."""
        assert not mseed_utils._detect_mseed_v2_header(bytes(47))

    def test_detect_mseed_v2_header_handles_unpack_error(self, monkeypatch):
        """Header unpack failures are treated as non-MiniSEED."""

        def _raise_unpack(*args, **kwargs):
            raise mseed_utils.struct.error("bad unpack")

        monkeypatch.setattr(mseed_utils, "unpack", _raise_unpack)
        assert not mseed_utils._detect_mseed_v2_header(_mseed_v2_header())

    def test_close_sample_rates_have_distinct_source_patch_keys(self):
        """Full precision sample rates avoid source patch ID collisions."""
        group_a = mseed_utils._TraceGroupKey("3", "XX", "", "HSF", 0, 1.00000001, 10)
        group_b = mseed_utils._TraceGroupKey("3", "XX", "", "HSF", 0, 1.00000002, 10)
        rows = [_trace_summary()]
        key_a, key_b = (
            mseed_utils._source_patch_key(x, rows) for x in (group_a, group_b)
        )
        assert key_a != key_b


class TestRealMiniSeed:
    """Tests using real DAS MiniSEED data from the test-data registry."""

    def test_read_das_station_channels(self):
        """Etna DAS station-coded channels preserve their full sample counts."""
        pytest.importorskip("pymseed")

        with skip_timeout():
            path = fetch("etna_9n_3chan_10s.mseed")
        spool = dc.read(path)
        assert len(spool) == 3
        assert sorted(x.shape for x in spool) == [(1, 13556), (1, 13729), (1, 13735)]
        assert {x.coords.get_array("network")[0] for x in spool} == {"9N"}
        assert {x.coords.get_array("station")[0] for x in spool} == {
            "00066",
            "00067",
            "00068",
        }
        assert {x.coords.get_array("channel")[0] for x in spool} == {"HSF"}


class TestDecodedArrayContract:
    """Stored encodings must describe the array returned by the decoder."""

    @pytest.mark.parametrize(
        "rate, count, offset", [(1024.0, 8, 7812500), (3.0, 1, 333333334)]
    )
    def test_fractional_final_record(self, tmp_path, rate, count, offset):
        """A final one-sample packet survives fractional endpoint rounding."""
        start = 1704067200000000000
        first = _write_mseed(
            tmp_path / "first.mseed",
            starts=[start],
            sample_rates=[rate],
            source_ids=["FDSN:XX_00000__H_S_F"],
            data_samples=[np.arange(count, dtype=np.int32)],
        )
        last = _write_mseed(
            tmp_path / "last.mseed",
            starts=[start + offset],
            sample_rates=[rate],
            source_ids=["FDSN:XX_00000__H_S_F"],
            data_samples=[np.array([101], dtype=np.int32)],
        )
        path = tmp_path / "joined.mseed"
        path.write_bytes(first.read_bytes() + last.read_bytes())
        full = dc.read(path)[0]
        np.testing.assert_array_equal(full.data[0], np.r_[np.arange(count), 101])
        tail = dc.read(path, time=(-1, None), samples=True)[0]
        np.testing.assert_array_equal(tail.data, [[101]])
        assert full.attrs.origin_id == tail.attrs.origin_id

    def test_overlapping_groups_same_source(self, tmp_path):
        """Overlapping records with different rates load only their logical group."""
        parts = []
        for index, rate in enumerate([10.0, 20.0]):
            part = _write_mseed(
                tmp_path / f"rate{index}.mseed",
                sample_rates=[rate],
                source_ids=["FDSN:XX_00000__H_S_F"],
                data_samples=[np.arange(10, dtype=np.int32) + index * 100],
            )
            parts.append(part.read_bytes())
        path = tmp_path / "overlap.mseed"
        path.write_bytes(b"".join(parts))
        summaries = dc.scan(path)
        assert len(summaries) == 2
        for index, summary in enumerate(summaries):
            patch = dc.read(path, source_patch_key=summary.source_patch_key)[0]
            np.testing.assert_array_equal(patch.data, [np.arange(10) + index * 100])
            assert patch.attrs.origin_id == summary.attrs.origin_id

    def test_mixed_channel_dtypes(self, tmp_path):
        """A channel subset retains the dtype promoted across its source group."""
        pymseed = pytest.importorskip("pymseed")
        rows = [np.arange(10, dtype=np.int32), np.arange(10, dtype=np.float32) + 0.25]
        parts = []
        for index, (data, sample_type, encoding) in enumerate(
            zip(
                rows,
                ["i", "f"],
                [pymseed.DataEncoding.INT32, pymseed.DataEncoding.FLOAT32],
                strict=True,
            )
        ):
            traces = pymseed.MS3TraceList()
            traces.add_data(
                sourceid=f"FDSN:XX_{index:05d}__H_S_F",
                data_samples=data,
                sample_type=sample_type,
                sample_rate=10.0,
                starttime=pymseed.timestr2nstime("2024-01-01T00:00:00Z"),
            )
            part = tmp_path / f"{index}.mseed"
            traces.to_file(
                str(part), overwrite=True, format_version=3, encoding=encoding
            )
            parts.append(part.read_bytes())
        path = tmp_path / "mixed.mseed"
        path.write_bytes(b"".join(parts))
        summary = dc.scan(path)[0]
        full = dc.read(path)[0]
        selected = dc.read(path, seed_id="XX.00001..HSF")[0]
        assert summary.dtype == str(full.dtype) == str(selected.dtype) == "float64"
        np.testing.assert_array_equal(full.data, np.stack(rows))
        np.testing.assert_array_equal(selected.data, rows[1][None, :])
        assert (
            full.attrs.origin_id == selected.attrs.origin_id == summary.attrs.origin_id
        )
        assert full._source.key == selected._source.key == summary.source_patch_key

    @pytest.mark.parametrize("version", [2, 3])
    def test_int16_decodes_as_int32(self, tmp_path, version):
        """INT16 storage expands to int32 on full and bounded reads."""
        pymseed = pytest.importorskip("pymseed")
        path = _write_mseed(
            tmp_path / "int16.mseed",
            format_version=version,
            encoding=pymseed.DataEncoding.INT16,
        )
        summary = dc.scan(path)[0]
        full = dc.read(path)[0]
        selected = dc.read(path, time=(2, 7), samples=True)[0]
        expected = np.arange(10, dtype=np.int32) + np.arange(3)[:, None] * 100
        assert summary.dtype == str(full.dtype) == "int32"
        assert summary.attrs.sample_type == full.attrs.sample_type == "i"
        np.testing.assert_array_equal(full.data, expected)
        np.testing.assert_array_equal(selected.data, expected[:, 2:7])
        assert full.attrs.origin_id == selected.attrs.origin_id

    @pytest.mark.parametrize(
        "windows, shape",
        [
            (((0, 0),), (0, 10)),
            ((None, (3, 3)), (3, 0)),
        ],
    )
    def test_empty_windows(self, mseed_v3_path, windows, shape):
        """Empty source windows retain the declared axes and decoded dtype."""
        out = MSeedV3().read_array(mseed_v3_path, windows)
        assert out.shape == shape
        assert out.dtype == np.dtype("int32")


class TestDecodedSourceMatching:
    """Malformed decoded groups fail as file errors before patch assembly."""

    @pytest.mark.parametrize(
        "kind", ["missing", "duplicate", "wrong_count", "wrong_dtype", "wrong_header"]
    )
    def test_invalid_decoded_group(self, monkeypatch, kind):
        """Reject records whose decoded samples or headers disagree with the scan."""
        records = [_MiniSeedRecord(), _MiniSeedRecord("FDSN:XX_00001__H_S_F")]
        pymseed = _pymseed_for_records(records)
        calls = 0

        def from_file(path, *, unpack_data):
            nonlocal calls
            calls += 1
            if calls == 1:
                return iter(records)
            if kind == "missing":
                return iter(records[1:])
            if kind == "duplicate":
                return iter([*records, records[0]])
            if kind == "wrong_count":
                records[0].np_datasamples = records[0].np_datasamples[:1]
            elif kind == "wrong_dtype":
                records[0].np_datasamples = records[0].np_datasamples.astype("float64")
            else:
                records[0].sourceid = "FDSN:XX_CHANGED__H_S_F"
            return iter(records)

        monkeypatch.setattr(pymseed.MS3Record, "from_file", from_file)
        monkeypatch.setattr(mseed_core, "optional_import", lambda name: pymseed)
        with pytest.raises(InvalidFiberFileError, match="decoded segments"):
            MSeedV3().read("unused")

    def test_decoded_sources_follow_metadata_order(self, monkeypatch):
        """File record order cannot swap the metadata's row order."""
        records = [
            _MiniSeedRecord(
                "FDSN:XX_00001__H_S_F", data=np.arange(100, 103, dtype=np.int32)
            ),
            _MiniSeedRecord("FDSN:XX_00000__H_S_F", data=np.arange(3, dtype=np.int32)),
        ]
        pymseed = _pymseed_for_records(records)
        monkeypatch.setattr(mseed_core, "optional_import", lambda name: pymseed)
        reader = MSeedV3()
        metadata = reader.get_metadata("unused")[0]
        patch = reader.read("unused")[0]
        np.testing.assert_array_equal(
            patch.data, np.array([[0, 1, 2], [100, 101, 102]])
        )
        assert patch.coords == metadata.coords

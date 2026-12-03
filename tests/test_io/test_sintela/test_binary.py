"""
Tests for sintela binary format.
"""

import shutil
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import dascore as dc
from dascore.exceptions import InvalidFiberFileError, PatchAttributeError
from dascore.io.sintela import SintelaBinaryV3
from dascore.io.sintela.utils import _get_complete_header, _off_grid
from dascore.utils.downloader import fetch
from dascore.warnings import SnapWarning


def _assert_bounded_storage(data):
    """The returned array must not retain any larger NumPy backing array."""
    array = np.asarray(data)
    base = array
    while isinstance(base, np.ndarray):
        assert base.nbytes <= array.nbytes
        base = base.base


class TestScanSintelaBinary:
    """Tests for scanning a binary file."""

    @pytest.fixture(scope="class")
    def extra_bytes_file(self, tmp_path_factory):
        """Create a sintela binary file with extra bytes."""
        tmp = tmp_path_factory.mktemp("sintela_binary")
        binary_path = Path(fetch("sintela_binary_v3_test_1.raw"))
        new = tmp / "extra_bytes.raw"
        shutil.copy(binary_path, new)

        with open(new, "ab") as fi:
            fi.write(b"some_bytes_des_is")

        return new

    def test_extra_bytes_raises(self, extra_bytes_file):
        """Ensure a file with extra bytes raises an exception."""
        fiber_io = SintelaBinaryV3()
        with pytest.raises(InvalidFiberFileError):
            fiber_io.scan(extra_bytes_file)


class TestReadArray:
    """Tests for slicing the mapped packet payloads."""

    @pytest.fixture(scope="class")
    def binary_path(self):
        """The example Sintela binary recording."""
        return fetch("sintela_binary_v3_test_1.raw")

    @pytest.mark.parametrize(
        "time", [(None, None), (3, 11), (499, 502), (500, 1000), (-3, None)]
    )
    @pytest.mark.parametrize("distance", [(None, None), (2, 6)])
    def test_matches_default(self, binary_path, time, distance):
        """Full and partial windows match slicing across and within packets."""
        io = SintelaBinaryV3()
        out = io.read_array(binary_path, (time, distance))
        expected = (
            io.read(binary_path, source_patch_key="")[0]
            .select(samples=True, time=time, distance=distance)
            .data
        )
        assert out.dtype == expected.dtype
        assert np.array_equal(out, expected)

    @pytest.mark.parametrize("api", ["read", "spool"])
    @pytest.mark.parametrize("time", [(None, None), (3, 4), (499, 502)])
    def test_narrow_read_retains_only_window(self, binary_path, api, time):
        """A narrow public read retains only its selected sample array."""
        selectors = dict(samples=True, time=time, distance=(0, 5))
        if api == "read":
            patch = dc.read(binary_path, **selectors)[0]
        else:
            patch = dc.spool(binary_path).select(**selectors)[0]
        expected = dc.read(binary_path)[0].select(**selectors)
        data = np.asarray(patch.data)
        np.testing.assert_array_equal(data, expected.data)
        _assert_bounded_storage(data)

    def test_reads_only_touched_packets(self, binary_path):
        """A window inside one packet retains only the requested samples."""
        io = SintelaBinaryV3()
        whole = dc.read(binary_path)[0]
        # The fixture has 500 samples per packet; select within the last one.
        start = whole.shape[0] - 500
        out = io.read_array(binary_path, ((start, start + 3),))
        assert out.shape == (3, whole.shape[1])
        _assert_bounded_storage(out)
        np.testing.assert_array_equal(out, whole.data[start : start + 3])

    @pytest.mark.parametrize(
        "windows, shape",
        [
            (((10**9, 10**9 + 5),), (0, 662)),
            (((3, 3), (2, 6)), (0, 4)),
            (((3, 11), (2, 2)), (8, 0)),
        ],
    )
    def test_empty_window(self, binary_path, windows, shape):
        """Empty windows preserve the requested width, length, and dtype."""
        io = SintelaBinaryV3()
        whole = io.read_array(binary_path, ())
        out = io.read_array(binary_path, windows)
        assert out.shape == shape
        assert out.dtype == whole.dtype


class TestPacketContinuity:
    """Tests for files whose packets are not one contiguous run."""

    # A packet is 500 samples at 1000 Hz, so half a packet is 0.25 s.
    half_packet_ns = 250_000_000

    @pytest.fixture(scope="class")
    def packets(self):
        """The example file's raw bytes split into its packets."""
        path = Path(fetch("sintela_binary_v3_test_1.raw"))
        with open(path, "rb") as fi:
            header = _get_complete_header(fi)
        raw = path.read_bytes()
        size = len(raw) // int(header["num_packets"])
        return [raw[i : i + size] for i in range(0, len(raw), size)]

    @staticmethod
    def _shift(packet, field, delta):
        """Return the packet with sample_count or start_time_ns moved by delta."""
        start = {"count": 12, "time": 20}[field]
        value = int(np.frombuffer(packet[start : start + 8], dtype="<u8")[0])
        return packet[:start] + np.uint64(value + delta).tobytes() + packet[start + 8 :]

    def test_dropped_packet_splits(self, packets, tmp_path):
        """A missing middle packet splits the file into a patch per run."""
        whole = dc.spool(fetch("sintela_binary_v3_test_1.raw"))[0]
        (tmp_path / "dir").mkdir()
        path = tmp_path / "dir" / "dropped.raw"
        path.write_bytes(b"".join(packets[:2] + packets[3:]))
        summaries = SintelaBinaryV3().scan(path)
        assert [x.shape[0] for x in summaries] == [1000, 1000]
        for spool in (dc.read(path), dc.spool(path.parent).update()):
            first, second = spool.sort("time")
            assert first.equals(whole.select(time=(0, 1000), samples=True))
            assert second.equals(whole.select(time=(1500, None), samples=True))

    def _assert_even(self, path, offset):
        """One even patch from packet 0's time, warned with the largest offset."""
        whole = dc.spool(fetch("sintela_binary_v3_test_1.raw"))[0]
        with pytest.warns(SnapWarning, match=offset):
            patch = dc.read(path)[0]
        assert patch.equals(whole)
        with pytest.warns(SnapWarning, match=offset):
            (summary,) = SintelaBinaryV3().scan(path)
        assert summary.coords == patch.coords

    def test_time_step_warns(self, packets, tmp_path):
        """A clock step with contiguous counts reads on the sample grid."""
        path = tmp_path / "time_jump.raw"
        tail = [self._shift(x, "time", 5 * 10**9) for x in packets[3:]]
        path.write_bytes(b"".join(packets[:3] + tail))
        self._assert_even(path, r"up to 5 s off")

    def test_clock_drift_warns(self, packets, tmp_path):
        """Start times wandering inside the run warn when read."""
        path = tmp_path / "drift.raw"
        shifts = [0, -300_000_000, -311_000_000] + [0] * (len(packets) - 3)
        drift = [self._shift(x, "time", y) for x, y in zip(packets, shifts)]
        path.write_bytes(b"".join(drift))
        assert len(SintelaBinaryV3().scan(path)) == 1
        with pytest.warns(SnapWarning, match=r"up to 0\.311 s off"):
            patch = dc.read(path)[0]
        assert patch.coords == SintelaBinaryV3().scan(path)[0].coords

    def test_read_array_warns(self, packets, tmp_path):
        """Reading the array alone warns for a step at the final packets."""
        path = tmp_path / "end_step.raw"
        tail = [self._shift(x, "time", 5 * 10**9) for x in packets[-2:]]
        path.write_bytes(b"".join(packets[:-2] + tail))
        with pytest.warns(SnapWarning, match=r"up to 5 s off"):
            out = dc.read_array(path)
        assert out.shape[0] == len(packets) * 500

    def test_unknown_run_key_raises(self, packets, tmp_path):
        """A key naming no run of the file raises."""
        path = tmp_path / "dropped.raw"
        path.write_bytes(b"".join(packets[:2] + packets[3:]))
        for key in ("packets_0_9", "0"):
            with pytest.raises(PatchAttributeError, match="No patch named"):
                SintelaBinaryV3().read_array(path, key=key)

    def test_inner_count_checked_on_read(self, packets, tmp_path):
        """A bad count between good endpoints passes scan but fails read."""
        path = tmp_path / "inner_count.raw"
        bad = self._shift(packets[2], "count", 1)
        path.write_bytes(b"".join([*packets[:2], bad, *packets[3:]]))
        assert len(SintelaBinaryV3().scan(path)) == 1
        with pytest.raises(InvalidFiberFileError, match=r"packet 2 .* sample count"):
            SintelaBinaryV3().read_array(path)

    @pytest.mark.parametrize("shift", [-1, 1])
    def test_time_tolerance(self, packets, tmp_path, shift):
        """A start time within half a packet of the grid reads; beyond warns."""
        near = self._shift(packets[2], "time", shift * (self.half_packet_ns - 1))
        far = self._shift(packets[2], "time", shift * (self.half_packet_ns + 1))
        near_path, far_path = tmp_path / "near.raw", tmp_path / "far.raw"
        near_path.write_bytes(b"".join([*packets[:2], near, *packets[3:]]))
        far_path.write_bytes(b"".join([*packets[:2], far, *packets[3:]]))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert dc.read(near_path)[0].shape[0] == len(packets) * 500
        with pytest.warns(SnapWarning, match="off the grid"):
            assert dc.read(far_path)[0].shape[0] == len(packets) * 500

    def test_no_drift_over_long_files(self):
        """A packet duration that is not whole ns does not drift off the grid."""
        header = {"num_samples": 1, "sample_rate": 3000.0}
        # 500001 samples at 3 kHz end 166.667 s in, exactly; rounding the
        # packet duration first would put it a whole tolerance away.
        stamps = np.array([[0, 0], [500_001, 166_667_000_000]], dtype="<u8")
        bad_count, clock = _off_grid(stamps, stamps[0], np.array([0, 500_001]), header)
        assert not np.any(bad_count) and np.max(np.abs(clock)) < 1

    @pytest.mark.skipif(
        sys.platform in {"win32", "emscripten"}, reason="needs sparse files"
    )
    def test_file_over_4_gib(self, packets, tmp_path):
        """A file past 4 GiB scans; its size overflowed uint32 arithmetic."""
        size, count = len(packets[0]), 2**32 // len(packets[0]) + 2
        last = self._shift(packets[0], "count", (count - 1) * 500)
        last = self._shift(last, "time", (count - 1) * 2 * self.half_packet_ns)
        path = tmp_path / "big.raw"
        with open(path, "wb") as fi:
            fi.write(packets[0])
            fi.seek((count - 1) * size)
            fi.write(last)
        assert path.stat().st_size > 2**32
        (summary,) = dc.scan(path)
        assert summary.shape == (count * 500, 662)
        assert summary.get_coord_summary("distance").dtype == "float64"

"""Tests for SEGY format."""

import tracemalloc
import warnings

import numpy as np
import pytest

import dascore as dc
from dascore.exceptions import (
    InvalidFiberFileError,
    InvalidSpoolError,
    PatchError,
)
from dascore.io.segy.core import SegyV1_0
from dascore.units import get_quantity
from dascore.utils.downloader import fetch
from dascore.utils.misc import suppress_warnings


class TestSegyGetFormat:
    """Tests for getting format codes of SEGY files."""

    @pytest.fixture(scope="class")
    def small_file(self, tmp_path_factory):
        """Creates a small file with only a few bytes."""
        parent = tmp_path_factory.mktemp("small_file")
        path = parent / "test_file.segy"
        with path.open("wb") as f:
            f.write(b"abd")
        return path

    def test_get_format_small_file(self, small_file):
        """
        Ensure a file that is too small to contain segy header doesn't throw
        an error.
        """
        segy = SegyV1_0()
        out = segy.get_format(small_file)
        assert out is False  # we actually want to make sure its False.


class TestSegyReadArray:
    """Tests for reading SEGY trace data."""

    def test_reads_without_a_second_copy(self):
        """The traces are read in bulk, so the peak is about one array."""
        pytest.importorskip("segyio")
        path = fetch("conoco_segy_1.sgy")
        tracemalloc.start()
        try:
            data = SegyV1_0().read_array(path)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert peak < 1.5 * data.nbytes
        assert data.flags.c_contiguous

    def test_narrow_window_holds_only_its_samples(self):
        """A short time window does not keep the traces' full length."""
        pytest.importorskip("segyio")
        data = SegyV1_0().read_array(fetch("conoco_segy_1.sgy"), ((0, 1), None))
        assert data.base is None and data.shape[0] == 1


class TestSegyWrite:
    """Tests for writing segy files."""

    @pytest.fixture(scope="class")
    def test_segy_directory(self, tmp_path_factory):
        """Make a tmp directory for saving files."""
        path = tmp_path_factory.mktemp("test_segy_write_directory")
        return path

    @pytest.fixture(scope="class")
    def channel_patch(self, random_patch):
        """Get a patch with channels rather than distance."""
        distance = random_patch.get_coord("distance")
        new = random_patch.rename_coords(distance="channel").update_coords(
            **{"channel": np.arange(len(distance))}
        )
        return new

    @pytest.fixture(scope="class")
    def channel_patch_path(self, channel_patch, test_segy_directory):
        """Write the channel patch to disk."""
        pytest.importorskip("segyio")
        path = test_segy_directory / "patch_with_channel_coord.segy"
        channel_patch.io.write(path, "segy")
        return path

    def test_empty_channel_window(self, channel_patch_path, channel_patch):
        """An empty channel window preserves time length and the decoded dtype."""
        out = SegyV1_0().read_array(channel_patch_path, (None, (0, 0)))
        assert out.shape == (len(channel_patch.get_coord("time")), 0)
        assert out.dtype == dc.scan(channel_patch_path)[0].dtype

    def test_can_get_format(self, channel_patch_path):
        """Ensure we can get the correct format/version."""
        segy = SegyV1_0()
        out = segy.get_format(channel_patch_path)
        assert out, "Failed to detect written segy file."
        assert out[0] == segy.name

    def test_channel_patch_round_trip(self, channel_patch_path, channel_patch):
        """The channel patch should round trip."""
        patch1 = channel_patch
        patch2 = dc.spool(channel_patch_path)[0].transpose(*patch1.dims)
        # We really don't have a way to transport attributes yet, so we
        # just check that data and coords are equal.
        assert np.allclose(patch1.data, patch2.data)
        assert patch1.coords == patch2.coords

    def test_write_non_channel_path(self, random_patch, tmp_path_factory):
        """Ensure a 'normal' patch can be written."""
        pytest.importorskip("segyio")
        path = tmp_path_factory.mktemp("test_write_segy") / "temppath.segy"
        match = "non-time dimension"
        with pytest.warns(match=match):
            random_patch.io.write(path, "segy")
        assert path.exists()
        patch2 = dc.spool(path)[0]
        assert set(random_patch.shape) == set(patch2.shape)

    def test_fractional_start_second_warns(self, channel_patch, tmp_path_factory):
        """A start time between whole seconds warns that it is floored."""
        pytest.importorskip("segyio")
        path = tmp_path_factory.mktemp("test_fractional_start") / "temppath.segy"
        start = np.datetime64("2020-01-01T00:00:00.846")
        patch = channel_patch.update_coords(time_min=start)
        with pytest.warns(UserWarning, match="written as 2020-01-01 00:00:00"):
            patch.io.write(path, "segy")
        # A start on a whole second is written as it is, without a warning.
        whole = channel_patch.update_coords(time_min=start.astype("datetime64[s]"))
        with suppress_warnings(UserWarning, message=".*whole seconds", action="error"):
            whole.io.write(path.with_name("whole.segy"), "segy")

    def test_loss_of_precision_raises(self, random_patch, tmp_path_factory):
        """Raise PatchError when writing would lose precision."""
        pytest.importorskip("segyio")
        path = tmp_path_factory.mktemp("test_loss_of_precision") / "temppath.segy"
        patch = random_patch.update_coords(time_step=np.timedelta64(10, "ns"))
        match = "will result in a loss of precision"
        with pytest.raises(PatchError, match=match):
            with suppress_warnings():
                patch.io.write(path, "segy")

    @pytest.mark.parametrize("step", [-1_000, 0.001, 65_536, 1_000_000])
    def test_unstorable_step_raises(self, channel_patch, tmp_path, step):
        """A step which doesn't fit the header's unsigned two bytes is refused."""
        pytest.importorskip("segyio")
        time = np.datetime64("2020-01-01", "ns") + np.arange(5) * int(step * 1_000)
        patch = channel_patch.select(time=(0, 5), samples=True)
        patch = patch.update_coords(time=time)
        with pytest.raises(PatchError, match="time step of 1 to 65535 microseconds"):
            patch.io.write(tmp_path / "step.segy", "segy")
        assert not (tmp_path / "step.segy").exists()
        if step == -1_000:  # Sorted, as the message advises, it is written.
            rising = patch.sort_coords("time")
            rising.io.write(tmp_path / "step.segy", "segy")
            out = dc.read(tmp_path / "step.segy")[0].transpose(*rising.dims)
            assert out.get_coord("time").step == rising.get_coord("time").step
            assert np.allclose(out.data, rising.data)

    def test_too_many_samples_raise(self, tmp_path):
        """More samples than the header's unsigned two bytes count are refused."""
        pytest.importorskip("segyio")
        time = np.datetime64("2020-01-01", "ms") + np.arange(65_536)
        coords = {"time": time, "channel": np.arange(2)}
        patch = dc.Patch(np.zeros((65_536, 2), "f4"), coords, ("time", "channel"))
        with pytest.raises(PatchError, match="at most 65535 samples"):
            patch.io.write(tmp_path / "long.segy", "segy")
        longest = patch.select(time=(0, 65_535), samples=True)
        longest.io.write(tmp_path / "long.segy", "segy")
        out = dc.read(tmp_path / "long.segy")[0]
        assert np.array_equal(out.get_array("time"), longest.get_array("time"))

    @pytest.mark.parametrize("step", [1, 65_535])
    def test_extreme_steps_round_trip(self, channel_patch, tmp_path, step):
        """The shortest and the longest step stored are read back as they were."""
        pytest.importorskip("segyio")
        step = np.timedelta64(step, "us")
        patch = channel_patch.update_coords(time_step=step)
        patch.io.write(tmp_path / "step.segy", "segy")
        out = dc.read(tmp_path / "step.segy")[0]
        assert out.get_coord("time").step == step

    def test_bad_dims_raises(self, random_patch, tmp_path):
        """Ensure a bad dimension name raises."""
        pytest.importorskip("segyio")
        patch = random_patch.rename_coords(distance="bad_dim")
        with pytest.raises(PatchError, match="Can only save 2D patches"):
            patch.io.write(tmp_path, "segy")

    @pytest.mark.parametrize("count", [1, 3])
    @pytest.mark.parametrize("dim", ["seed_id", "channel", "station-id"])
    def test_text_labels_raise(self, channel_patch, tmp_path, dim, count):
        """Traces labelled by text are refused, and the fix named writes them."""
        pytest.importorskip("segyio")
        path = tmp_path / "labelled.segy"
        channel_patch = channel_patch.select(channel=(0, count), samples=True)
        labels = np.array([f"UU.{x}..HHZ" for x in range(count)])
        patch = channel_patch.rename_coords(channel=dim).update_coords(**{dim: labels})
        if dim != "channel":
            patch = patch.update_coords(channel=(dim, np.full(count, "HHZ")))
        with pytest.raises(PatchError, match="numbers its traces") as info:
            patch.io.write(path, "segy")
        fix = str(info.value).split("number them first: ")[1].removesuffix(".")
        eval(fix, {"patch": patch, "dc": dc}).io.write(path, "segy")
        out = dc.read(path)[0].transpose(*channel_patch.dims)
        assert np.allclose(out.data, channel_patch.data)
        assert np.array_equal(out.get_array("channel"), np.arange(count))

    def test_multi_patch_spool_raises(self, random_spool, tmp_path):
        """Spools with more than one patch cant be written."""
        pytest.importorskip("segyio")
        segy = SegyV1_0()
        with pytest.raises(InvalidSpoolError):
            segy.write(random_spool, tmp_path)


def _write_segy_file(
    path,
    endian="big",
    revision=(1, 0),
    date=(2016, 22, 1, 23, 59),
    text=None,
    ascii_text=False,
    fields=None,
):
    """
    Write a 3-trace SEG-Y file with the given byte order, revision bytes, date,
    textual header lines (a dict of line number to content), stored as EBCDIC
    or ASCII, and trace header fields (a dict of name to per-trace values).
    """
    segyio = pytest.importorskip("segyio")
    data = np.arange(3 * 20, dtype=np.float32).reshape(3, 20)
    spec = segyio.spec()
    spec.format, spec.samples, spec.endian = 5, range(20), endian
    spec.ilines, spec.xlines = range(3), [1]
    field = segyio.TraceField
    names = ("YearDataRecorded", "DayOfYear", "HourOfDay")
    names += ("MinuteOfHour", "SecondOfMinute")
    header = {getattr(field, name): value for name, value in zip(names, date)}
    header.update({field.TRACE_SAMPLE_INTERVAL: 1000, field.TRACE_SAMPLE_COUNT: 20})
    with segyio.create(str(path), spec) as fi:
        fi.bin.update({segyio.BinField.Interval: 1000})
        if text:
            fi.text[0] = segyio.tools.create_text_header(text)
        for num, trace in enumerate(data):
            extra = {getattr(field, k): v[num] for k, v in (fields or {}).items()}
            fi.header[num] = header | extra
            fi.trace[num] = trace
    with path.open("r+b") as fi:
        if ascii_text:
            ebcdic = fi.read(3200)
            fi.seek(0)
            fi.write(ebcdic.decode("cp037").encode("latin-1"))
        fi.seek(3500)
        fi.write(bytes(revision))
    return path, data.T


class TestSegyCompatibility:
    """Tests for SEG-Y files that bend the standard."""

    def test_hdf5_signature_is_not_segy(self, tmp_path):
        """An HDF5 file is not SEG-Y, whatever its bytes at 3200 hold."""
        path, _ = _write_segy_file(tmp_path / "h5.sgy")
        with open(path, "r+b") as fp:
            fp.write(b"\x89HDF\r\n\x1a\n")
        assert SegyV1_0().get_format(path) is False

    def test_nonstandard_minor_revision(self, tmp_path):
        """A minor revision such as 1.80 reads as revision 1.0."""
        path, data = _write_segy_file(tmp_path / "rev.sgy", revision=(1, 80))
        assert dc.get_format(path) == ("segy", "1.0")
        assert np.array_equal(dc.spool(path)[0].data, data)

    @pytest.mark.parametrize(
        "line, stamp",
        [
            # As quoted in #1311.
            (13, "UTC File Time stamp: 2019/04/24 22:24:24.846233 (UTC)"),
            # As in Booth et al. (2020), doi:10.6084/m9.figshare.12410390.
            (11, "UTC Time stamp: 2019/04/24 22:24:24.846233 (UTC)"),
            # As in conoco_segy_1.sgy.
            (13, "GPS Time stamp: 2019/04/24 22:24:24.846233 (UTC)"),
        ],
    )
    @pytest.mark.parametrize("ascii_text", [False, True])
    def test_text_header_sub_second_start(self, tmp_path, line, stamp, ascii_text):
        """
        Silixa's textual header time stamp, in EBCDIC or ASCII, gives the start
        below the second.
        """
        date, text = (2019, 114, 22, 24, 24), {line: stamp}
        path, _ = _write_segy_file(
            tmp_path / "s.sgy", date=date, text=text, ascii_text=ascii_text
        )
        time = dc.spool(path)[0].get_coord("time")
        assert time.min() == np.datetime64("2019-04-24T22:24:24.846233")
        assert time.step == np.timedelta64(1, "ms")

    def test_gps_time_stamp_file(self):
        """A Silixa file stating a GPS time stamp starts at that stamp."""
        pytest.importorskip("segyio")
        time = dc.spool(fetch("conoco_segy_1.sgy"))[0].get_coord("time")
        assert time.min() == np.datetime64("2017-07-28T18:05:57.734")

    @pytest.mark.parametrize(
        "stamp", ["2019/04/24 22:24:25.846233", "2019/13/24 22:24:24.846233"]
    )
    def test_text_header_other_second_ignored(self, tmp_path, stamp):
        """A stamp outside the trace header's second, or not a date, is ignored."""
        text = {13: f"UTC File Time stamp: {stamp} (UTC)"}
        date = (2019, 114, 22, 24, 24)
        path, _ = _write_segy_file(tmp_path / "silixa.sgy", date=date, text=text)
        time = dc.spool(path)[0].get_coord("time")
        assert time.min() == np.datetime64("2019-04-24T22:24:24")

    def test_text_header_without_trace_date(self, tmp_path):
        """Without a valid trace header date, time stays relative."""
        text = {13: "UTC File Time stamp: 2019/04/24 22:24:24.846233 (UTC)"}
        path, _ = _write_segy_file(tmp_path / "s.sgy", date=(0,) * 5, text=text)
        with pytest.warns(UserWarning, match="not valid"):
            time = dc.spool(path)[0].get_coord("time")
        assert time.min() == np.timedelta64(0, "ns")

    def test_nonstandard_minor_needs_whole_traces(self, tmp_path):
        """A non-standard revision is only claimed when whole traces fill the file."""
        path, _ = _write_segy_file(tmp_path / "rev.sgy", revision=(1, 80))
        with path.open("ab") as fi:
            fi.write(b"\x00" * 10)
        assert SegyV1_0().get_format(path) is False

    @pytest.mark.parametrize(
        "revision, version", [((1, 0), "1.0"), ((0, 1), "1.0"), ((0, 100), "0.100")]
    )
    def test_little_endian(self, tmp_path, revision, version):
        """
        Little-endian files are detected and read like big-endian ones, with
        the revision as two bytes or as one little-endian word (segyio).
        """
        big, data = _write_segy_file(tmp_path / "big.sgy")
        little, _ = _write_segy_file(
            tmp_path / "little.sgy", endian="little", revision=revision
        )
        assert dc.get_format(little) == ("segy", version)
        patch = dc.spool(little)[0]
        assert patch == dc.spool(big)[0]
        assert np.array_equal(patch.select(channel=(1, 2)).data, data[:, 1:])

    def test_second_60_rolls_over(self, tmp_path):
        """A header second of 60 is the start of the next minute."""
        path, _ = _write_segy_file(tmp_path / "s60.sgy", date=(2016, 22, 1, 23, 60))
        time = dc.spool(path)[0].get_coord("time")
        assert time.min() == np.datetime64("2016-01-22T01:24:00")

    @pytest.mark.parametrize(
        "date", [(0, 0, 0, 0, 0), (2016, 0, 1, 2, 3), (16, 22, 1, 2, 3)]
    )
    def test_invalid_date_is_relative(self, tmp_path, date):
        """
        Without a valid year and day (none, day 0, two-digit year), time
        starts at zero, keeps its step and takes the start the warning gives.
        """
        path, _ = _write_segy_file(tmp_path / "nodate.sgy", date=date)
        with pytest.warns(UserWarning, match="not valid"):
            patch = dc.spool(path)[0]
        time = patch.get_coord("time")
        assert time.min() == np.timedelta64(0, "ns")
        assert time.step == np.timedelta64(1, "ms")
        start = "2013-09-11T17:53:29"  # any form dc.to_datetime64 takes
        new = patch.update_coords(
            time=patch.get_coord("time") + dc.to_datetime64(start)
        )
        assert new.get_coord("time").min() == np.datetime64(start)


def _write_unsigned_segy_file(path, samples=100, interval=500, ensemble=2):
    """
    Write a 2-trace SEG-Y file whose binary header states these samples per
    trace, sample interval (us) and traces per ensemble, any above 32767.
    """
    segyio = pytest.importorskip("segyio")
    data = np.arange(2 * samples, dtype=np.float32).reshape(2, samples)
    spec = segyio.spec()
    spec.format, spec.samples, spec.tracecount = 5, range(samples), 2
    field = segyio.TraceField
    header = {field.TRACE_SAMPLE_COUNT: samples, field.TRACE_SAMPLE_INTERVAL: interval}
    header |= {field.YearDataRecorded: 2021, field.DayOfYear: 63}
    with segyio.create(str(path), spec) as fi:
        bin_field = segyio.BinField
        fi.bin.update({bin_field.Interval: interval, bin_field.Traces: ensemble})
        fi.bin.update({bin_field.SEGYRevision: 1, bin_field.SEGYRevisionMinor: 0})
        for num, trace in enumerate(data):
            fi.header[num], fi.trace[num] = header, trace
    return path, data


class TestSegyUnsignedHeader:
    """Binary header counts and intervals are unsigned."""

    @pytest.mark.parametrize(
        "kwargs",
        [{"samples": 40_000}, {"interval": 50_000}, {"ensemble": 40_000}],
        ids=["samples", "interval", "ensemble"],
    )
    def test_detected_and_read(self, tmp_path, kwargs):
        """A file with one past 32767 is detected and reads whole."""
        path, data = _write_unsigned_segy_file(tmp_path / "wide.sgy", **kwargs)
        assert dc.get_format(path) == ("segy", "1.0")
        patch = dc.read(path)[0]
        np.testing.assert_array_equal(patch.data, data.T)
        step = np.timedelta64(kwargs.get("interval", 500), "us")
        assert patch.get_coord("time").step == step


class TestSegySampleCount:
    """Trace headers stating another sample count than the binary header."""

    def test_every_trace_agrees(self, tmp_path):
        """A smaller count every trace header states is the count read."""
        fields = {"TRACE_SAMPLE_COUNT": [15] * 3}
        path, data = _write_segy_file(tmp_path / "short.sgy", fields=fields)
        match = "binary header states 20 .* every trace header states 15"
        with pytest.warns(UserWarning, match=match):
            patch = dc.read(path)[0]
        assert len(patch.get_coord("time")) == 15
        np.testing.assert_array_equal(patch.data, data[:15])
        np.testing.assert_array_equal(SegyV1_0().read_array(path), data[:15])

    def test_counts_past_signed_range(self, tmp_path):
        """A trace of more than 32767 samples reads them all."""
        path, data = _write_unsigned_segy_file(tmp_path / "long.sgy", 40_000)
        fiber_io = SegyV1_0()
        np.testing.assert_array_equal(fiber_io.read_array(path), data.T)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            patch = fiber_io.read(path)[0]
        assert len(patch.get_coord("time")) == 40_000

    @pytest.mark.parametrize(
        "counts, match",
        [
            ([19, 20, 20], r"different sample counts \(19, 20\)"),
            ([25] * 3, "states 25 samples, more than the 20"),
        ],
    )
    def test_counts_raise(self, tmp_path, counts, match):
        """Counts disagreeing, or more than a trace holds, name the counts."""
        fields = {"TRACE_SAMPLE_COUNT": counts}
        path, _ = _write_segy_file(tmp_path / "counts.sgy", fields=fields)
        with pytest.raises(InvalidFiberFileError, match=match):
            dc.read(path)


class TestSegyTracePositions:
    """Tests for reading trace header positions as coordinates."""

    def test_group_positions(self, tmp_path):
        """
        GroupX, GroupY and elevation become scaled x, y and z along channel,
        NaN on an unlocated trace, and follow channel selection.
        """
        fields = {
            "GroupX": (59907290, 59907170, 0),
            "GroupY": (596656370, 596656280, 0),
            "SourceGroupScalar": (-100, -100, -100),
            "ReceiverGroupElevation": (3432375, 3424807, 0),
            "ElevationScalar": (-1000, -1000, -1000),
        }
        path, _ = _write_segy_file(tmp_path / "geo.sgy", fields=fields)
        patch = dc.spool(path)[0]
        expected = {
            "x": [599072.9, 599071.7, np.nan],
            "y": [5966563.7, 5966562.8, np.nan],
            "z": [3432.375, 3424.807, np.nan],
        }
        for name, values in expected.items():
            assert patch.coords.dim_map[name] == ("channel",)
            assert np.allclose(
                patch.get_array(name), values, rtol=0, atol=1e-6, equal_nan=True
            )
        sub = dc.spool(path).select(channel=(1, 2))[0]
        sub_x = sub.get_array("x")
        assert np.allclose(sub_x, expected["x"][1:], rtol=0, atol=1e-6, equal_nan=True)

    def test_cdp_positions(self, tmp_path):
        """
        Without group positions, CDP_X and CDP_Y give x and y, a positive
        scalar multiplies, and zero elevations give no z.
        """
        fields = {
            "CDP_X": (1, 2, 3),
            "CDP_Y": (4, 5, 6),
            "SourceGroupScalar": (10, 10, 10),
        }
        path, _ = _write_segy_file(tmp_path / "cdp.sgy", fields=fields)
        patch = dc.spool(path)[0]
        assert np.array_equal(patch.get_array("x"), [10.0, 20.0, 30.0])
        assert np.array_equal(patch.get_array("y"), [40.0, 50.0, 60.0])
        assert "z" not in patch.coords.coord_map

    def test_no_positions(self, tmp_path):
        """A file with no trace positions has only time and channel."""
        path, _ = _write_segy_file(tmp_path / "plain.sgy")
        assert set(dc.spool(path)[0].coords.coord_map) == {"time", "channel"}


class TestSegyTextHeader:
    """Tests for reading the textual header into attrs."""

    @pytest.mark.parametrize("ascii_text", [False, True])
    def test_silixa_strain_rate_scale(self, tmp_path, ascii_text):
        """
        Silixa's strain rate line, in EBCDIC or ASCII, sets the data type and
        scaled units, and the header is kept line by line.
        """
        line = "AMPLITUDE VALUES PROPORTIONAL TO STRAINRATE; SC= X11600 TO NM/M/S"
        path, _ = _write_segy_file(
            tmp_path / "s.sgy", text={14: line}, ascii_text=ascii_text
        )
        attrs = dc.spool(path)[0].attrs
        assert attrs.data_type == "strain_rate"
        assert attrs.data_units == get_quantity("11600 nm/m/s")
        assert f"C14 {line}" in attrs.segy_text_header.split("\n")

    def test_strain_rate_without_scale(self):
        """A strain rate line without a scale sets the data type only."""
        pytest.importorskip("segyio")
        attrs = dc.spool(fetch("conoco_segy_1.sgy"))[0].attrs
        assert attrs.data_type == "strain_rate"
        assert attrs.data_units is None
        assert "C3 Manufacturer: Silixa" in attrs.segy_text_header.split("\n")

    def test_consecutive_files_merge(self, tmp_path):
        """Consecutive files whose text headers differ chunk into one patch."""
        date = (2019, 114, 22, 24, 24)
        for name, stamp in (("a", "24.000000"), ("b", "24.020000")):
            text = {13: f"UTC Time stamp: 2019/04/24 22:24:{stamp} (UTC)"}
            _write_segy_file(tmp_path / f"{name}.sgy", date=date, text=text)
        out = dc.spool(tmp_path).update().chunk(time=None)
        assert len(out) == 1
        assert out[0].shape == (40, 3)
        assert "24.000000" in out[0].attrs.segy_text_header

    def test_blank_header(self, tmp_path):
        """A blank textual header gives no attrs."""
        path, _ = _write_segy_file(tmp_path / "blank.sgy")
        with path.open("r+b") as fi:
            fi.write(b"\x40" * 3200)
        attrs = dc.spool(path)[0].attrs
        assert "segy_text_header" not in attrs.model_dump()
        assert attrs.data_type == ""

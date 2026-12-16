"""
Febus specific tests.
"""

import shutil
from fractions import Fraction

import h5py
import numpy as np
import pytest

import dascore as dc
from dascore.exceptions import (
    InvalidFiberFileError,
    ParameterError,
    PatchAttributeError,
    ScanError,
)
from dascore.io.febus import Febus2
from dascore.io.febus.a1utils import (
    _flatten_febus_info,
    _get_source_patch_key,
    _get_zone_time,
    _step_from_ms,
)
from dascore.utils.downloader import fetch
from dascore.utils.misc import unbyte
from dascore.utils.time import to_float


class TestFebus:
    """Special test cases for febus."""

    @pytest.fixture(scope="class")
    def febus_path(self):
        """Return the path to a test febus file."""
        return fetch("febus_1.h5")

    def test_time_coords_consistent_with_metadata(self, febus_path):
        """
        Ensure the time coords returned have the same length as
        metadata indicates.
        """
        patch = Febus2().read(febus_path)[0]
        coords = patch.coords
        time = coords.get_coord("time")
        time_span = to_float((time.max() - time.min()) + time.step)

        with h5py.File(febus_path, "r") as f:
            feb = _flatten_febus_info(f)[0]
            # First check total time extent
            n_blocks = feb.zone[feb.data_name].shape[0]
            block_time = 1 / (feb.zone.attrs["BlockRate"] / 1_000)
            expected_time_span = block_time * n_blocks
            assert np.isclose(expected_time_span, time_span)
            # Then check absolute time
            time_offset = feb.zone.attrs["Origin"][1] / 1_000
            time_start = feb.source["time"][0] + time_offset
            assert np.isclose(to_float(time.min()), time_start)

    def test_valencia_data_sampling_rate(self):
        """
        The valencia file has two indicated sampling rates. One from
        the spacing array (500 Hz) and one from the sampling_rate attributes (250).
        Looking at the entire archive on pubDAS, it is clear the correct value
        is 250, otherwise there 50% gaps every file. This test just ensure that
        The sampling rate doesnt change.
        """
        patch = dc.get_example_patch("valencia_febus_example.h5")
        time = patch.get_coord("time")
        sampling_rate = np.timedelta64(1, "s") / time.step
        assert np.isclose(sampling_rate, 250)

    @pytest.mark.parametrize("name", ["valencia_febus_example.h5", "febus_1.h5"])
    def test_data_type_is_strain_rate(self, name):
        """Scans and reads of both versions spell strain rate as dascore does."""
        path = fetch(name)
        assert {x.attrs.data_type for x in dc.scan(path)} == {"strain_rate"}
        assert {x.attrs.data_type for x in dc.read(path)} == {"strain_rate"}

    def test_scan_summaries_include_source_patch_key(self, febus_path):
        """Scanned Febus summaries should carry a reloadable patch id."""
        summaries = dc.scan(febus_path)
        assert summaries
        assert all(summary.source_patch_key for summary in summaries)

    def test_read_source_patch_key_selects_single_patch(self, febus_path):
        """Reading by source_patch_key should return the matching Febus patch."""
        summaries = dc.scan(febus_path)
        target = summaries[0]
        out = dc.read(febus_path, source_patch_key=target.source_patch_key)
        assert len(out) == 1
        assert out[0]._source.key == target.source_patch_key
        assert (
            out[0].summary.get_coord_summary("time").min
            == target.get_coord_summary("time").min
        )

    def test_read_source_patch_key_sequence_input(self, febus_path):
        """Reading Febus with a sequence source_patch_key input should work."""
        summaries = dc.scan(febus_path)
        targets = [summaries[0].source_patch_key]
        out = dc.read(febus_path, source_patch_key=targets)
        assert len(out) == 1
        assert out[0]._source.key == targets[0]
        assert (
            out[0].summary.get_coord_summary("time").min
            == summaries[0].get_coord_summary("time").min
        )

    def test_read_source_patch_key_non_matching_returns_empty(self, febus_path):
        """A non-matching source_patch_key should filter out Febus patches."""
        out = dc.read(febus_path, source_patch_key="not-a-real-febus-patch")
        assert len(out) == 0

    @staticmethod
    def _rows_per_block(path, key):
        """How many time rows of each block survive its padding."""
        with h5py.File(path, "r") as h5:
            zones = {_get_source_patch_key(z): z for z in _flatten_febus_info(h5)}
            info = _get_zone_time(zones[key])
        return info.idx_stop - info.idx_start + 1

    def test_read_array_spans_blocks(self, febus_path):
        """A window crossing a block boundary matches the default."""
        io = Febus2()
        payload = dc.scan(febus_path)[0]
        key = payload.source_patch_key
        rows = self._rows_per_block(febus_path, key)
        # one window straddling a block boundary, one wholly inside a
        # later block, one at the start: the offset arithmetic both ways
        cases = [(rows - 2, rows + 3), (2 * rows + 1, 2 * rows + 4), (0, 3)]
        cases = [x for x in cases if x[1] <= payload.shape[0]]
        # the first case straddles a block boundary; without it the test
        # would pass on arithmetic it never exercised
        assert len(cases) > 1, cases
        for start, stop in cases:
            out = io.read_array(febus_path, ((start, stop),), key=key)
            expected = (
                io.read(febus_path, source_patch_key=key)[0]
                .select(samples=True, time=(start, stop))
                .data
            )
            assert out.shape == expected.shape == (stop - start, payload.shape[1])
            assert np.array_equal(out, expected, equal_nan=True), (start, stop)

    def test_read_array_empty_window(self, febus_path):
        """A reversed or zero-width window is empty, with the right width."""
        io = Febus2()
        payload = dc.scan(febus_path)[0]
        key = payload.source_patch_key
        out = io.read_array(febus_path, ((5, 5),), key=key)
        assert out.shape == (0, payload.shape[1])
        out = io.read_array(febus_path, (None, (4, 2)), key=key)
        assert out.shape == (payload.shape[0], 0)

    @pytest.fixture(scope="class")
    def two_zone_path(self, febus_path, tmp_path_factory):
        """A copy of the example file carrying a second, distinct zone."""
        path = tmp_path_factory.mktemp("febus_two_zone") / "two_zone.h5"
        shutil.copy(febus_path, path)
        with h5py.File(path, "a") as h5:
            zone = _flatten_febus_info(h5)[0]
            source = zone.source
            source.copy(zone.zone_name, "Zone_copy")
            copied = source["Zone_copy"]
            copied[zone.data_name][...] = -copied[zone.data_name][...]
        return path

    def test_read_array_reads_the_named_zone(self, two_zone_path):
        """Each zone's key reads that zone, never its neighbor."""
        io = Febus2()
        payloads = dc.scan(two_zone_path)
        assert len(payloads) == 2
        arrays = [
            io.read_array(two_zone_path, (), key=x.source_patch_key) for x in payloads
        ]
        # the copy holds the negated data, so a wrong zone is visible
        assert np.allclose(arrays[0], -arrays[1], equal_nan=True)
        for payload, array in zip(payloads, arrays, strict=True):
            with h5py.File(two_zone_path, "r") as handle:
                zones = {
                    _get_source_patch_key(zone): zone
                    for zone in _flatten_febus_info(handle)
                }
                zone = zones[payload.source_patch_key]
                info = _get_zone_time(zone)
                stored = zone.zone[zone.data_name][:]
                unpadded = stored[:, info.idx_start : info.idx_stop + 1, :]
                expected = unpadded.reshape(-1, stored.shape[-1])
            assert np.array_equal(array, expected, equal_nan=True)

    def test_read_array_without_key_raises(self, two_zone_path):
        """A file holding several zones cannot resolve a keyless read."""
        with pytest.raises(PatchAttributeError, match="pass an explicit key"):
            Febus2().read_array(two_zone_path, ())

    def test_read_array_reads_only_touched_blocks(self, febus_path, monkeypatch):
        """A one-block window decodes one block, not the whole cube."""
        io = Febus2()
        payload = dc.scan(febus_path)[0]
        key = payload.source_patch_key
        rows = self._rows_per_block(febus_path, key)
        blocks = payload.shape[0] // rows
        if blocks < 2:
            pytest.skip("file holds one block")
        reads = []
        original = h5py.Dataset.__getitem__

        def spy(self, index):
            if self.ndim == 3:
                reads.append(index[0])
            return original(self, index)

        monkeypatch.setattr(h5py.Dataset, "__getitem__", spy)
        io.read_array(febus_path, ((rows, rows + 2),), key=key)
        assert reads == [slice(1, 2)], reads

    def test_read_array_refuses_a_stepped_window(self, febus_path):
        """A window is a contiguous range; a stride is not part of it."""
        key = dc.scan(febus_path)[0].source_patch_key
        with pytest.raises(ParameterError, match="contiguous"):
            Febus2().read_array(febus_path, (slice(0, 10, 2),), key=key)


class TestFebusA1PSD:
    """Spectral bins must never be trimmed and labelled as time samples."""

    def test_psd_file(self):
        """The PSD in the registry is detectable but has no time series."""
        path = fetch("febus_2.h5")
        assert dc.get_format(path) == ("febus", "2")
        with pytest.warns(UserWarning, match="Febus A1 PSD"):
            assert not dc.scan(path)
        with pytest.raises(ScanError, match="Febus A1 PSD"):
            dc.scan(path, on_error="raise")
        with pytest.raises(InvalidFiberFileError, match="Febus A1 PSD"):
            dc.read(path)
        with pytest.raises(InvalidFiberFileError, match="Febus A1 PSD"):
            dc.read_array(path, windows=((0, 5),))

    def test_raw_psd(self):
        """A dataset path still gives access to all the stored bins."""
        path = fetch("febus_2.h5")
        with h5py.File(path) as h5:
            zone = next(iter(h5.values()))["Source1/Zone1"]
            data = next(iter(zone.values()))
            actual = dc.read_array(path, key=data.name)
            np.testing.assert_array_equal(actual, data[()], strict=True)

    @pytest.mark.parametrize("marker", ["name", "domain"])
    def test_mixed_zones(self, tmp_path, marker):
        """Either PSD marker excludes just the spectral zone."""
        path = tmp_path / "mixed.h5"
        shutil.copyfile(fetch("febus_1.h5"), path)
        with h5py.File(path, "r+") as h5, h5py.File(fetch("febus_2.h5")) as psd:
            source = next(iter(h5.values()))["Source1"]
            original = next(iter(psd.values()))["Source1/Zone1"]
            psd.copy(original, source, name="Zone2")
            zone = source["Zone2"]
            if marker == "name":
                del zone.attrs["DataDomain"]
            else:
                zone.move(next(iter(zone)), "renamed")
        with pytest.warns(UserWarning, match="Febus A1 PSD.*Zone2"):
            summaries = dc.scan(path)
        with pytest.warns(UserWarning, match="Febus A1 PSD.*Zone2"):
            patches = dc.read(path)
        assert len(summaries) == len(patches) == 1
        assert summaries[0].attrs.zone == patches[0].attrs.zone == "Zone1"
        expected = dc.read(fetch("febus_1.h5"))[0]
        np.testing.assert_array_equal(patches[0].data, expected.data)


class TestFebusA1Interrogator:
    """A1 Source attrs name the interrogator which wrote the file."""

    @pytest.fixture(scope="class", params=["febus_1.h5", "valencia_febus_example.h5"])
    def a1_path(self, request):
        """Paths to A1 files of both schema versions."""
        return fetch(request.param)

    def test_interrogator_name_is_hostname(self, a1_path):
        """The name is the Hostname the Source states."""
        with h5py.File(a1_path, "r") as f:
            hostname = _flatten_febus_info(f)[0].source.attrs["Hostname"]
        attrs = dict(dc.scan(a1_path)[0].attrs)
        assert attrs["interrogator.name"] == unbyte(hostname)

    def test_hostname_wins_over_group_name(self, a1_path, tmp_path):
        """A renamed container group does not rename the interrogator."""
        path = tmp_path / "renamed_group.h5"
        shutil.copy2(a1_path, path)
        with h5py.File(path, "r+") as f:
            group_name = next(iter(f))
            hostname = unbyte(f[f"{group_name}/Source1"].attrs["Hostname"])
            f.move(group_name, "container-alias")
        attrs = dict(dc.scan(path)[0].attrs)
        assert attrs["group"] == "container-alias"
        assert attrs["interrogator.name"] == hostname

    def test_blank_hostname_dropped(self, a1_path, tmp_path):
        """An empty Hostname is not passed off as a name."""
        path = tmp_path / "blank_hostname.h5"
        shutil.copy2(a1_path, path)
        with h5py.File(path, "r+") as f:
            group_name = next(iter(f))
            for node in (f[group_name]["Source1"], f[group_name]["Source1"]["Zone1"]):
                node.attrs["Hostname"] = b"  "
        assert "interrogator.name" not in dict(dc.scan(path)[0].attrs)

    def test_scan_and_read_agree(self, a1_path):
        """A read states the same interrogator a scan does."""
        scanned = dict(dc.scan(a1_path)[0].attrs)
        read = dict(Febus2().read(a1_path)[0].attrs)
        assert scanned["interrogator.name"] == read["interrogator.name"]


class TestFebusA1TimeStep:
    """The time step is the one the file states, exactly where it is simple."""

    @staticmethod
    def _time_coords(path):
        """The time coordinate as read and as scanned."""
        return (
            Febus2().read(path)[0].get_coord("time"),
            Febus2().scan(path)[0].get_coord("time"),
        )

    def test_spacing_in_ms(self, tmp_path):
        """A versioned file's spacing of 0.9765625 ms is exactly 1/1024 s."""
        path = tmp_path / "spacing_1024.h5"
        shutil.copy2(fetch("febus_1.h5"), path)
        with h5py.File(path, "r+") as f:
            zone = _flatten_febus_info(f)[0].zone
            spacing = zone.attrs["Spacing"]
            spacing[1] = 1000 / 1024
            zone.attrs["Spacing"] = spacing
        for coord in self._time_coords(path):
            assert coord.step_exact == Fraction(1, 1024)

    def test_nonzero_extent_without_domain(self, tmp_path):
        """A nonzero extent alone does not make a zone spectral."""
        path = tmp_path / "time_series.h5"
        shutil.copyfile(fetch("febus_1.h5"), path)
        with h5py.File(path, "r+") as h5:
            zone = next(iter(h5.values()))["Source1/Zone1"]
            del zone.attrs["DataDomain"]
            extent = zone.attrs["Extent"]
            extent[2:4] += 1
            zone.attrs["Extent"] = extent
        expected = dc.read(fetch("febus_1.h5"))[0]
        actual = dc.read(path)[0]
        assert actual.get_coord("time") == expected.get_coord("time")
        np.testing.assert_array_equal(actual.data, expected.data)

    def test_sampling_rate(self, tmp_path):
        """An unversioned file's SamplingRate of 1024 Hz is exactly 1/1024 s."""
        path = tmp_path / "rate_1024.h5"
        shutil.copy2(fetch("valencia_febus_example.h5"), path)
        with h5py.File(path, "r+") as f:
            _flatten_febus_info(f)[0].zone.attrs["SamplingRate"] = 1024.0
        for coord in self._time_coords(path):
            assert coord.step_exact == Fraction(1, 1024)

    def test_placeholder_rate_uses_spacing(self, tmp_path):
        """An unversioned file's 250 MHz placeholder rate defers to Spacing."""
        path = tmp_path / "placeholder_rate.h5"
        shutil.copy2(fetch("valencia_febus_example.h5"), path)
        with h5py.File(path, "r+") as f:
            zone = _flatten_febus_info(f)[0].zone
            zone.attrs["SamplingRate"] = 250_000_000.0
            spacing = zone.attrs["Spacing"]
            spacing[1] = 1000 / 1024
            zone.attrs["Spacing"] = spacing
        for coord in self._time_coords(path):
            assert coord.step_exact == Fraction(1, 1024)

    def test_inexact_spacing_keeps_nanoseconds(self):
        """A spacing that is no simple number gives the nearest nanosecond."""
        out = _step_from_ms(0.1234567891234)
        assert isinstance(out, np.timedelta64)
        assert out == dc.to_timedelta64(0.1234567891234 / 1_000)

    def test_stated_rates_kept_exactly(self):
        """The bundled files keep the exact steps their attrs state."""
        expected = {
            "febus_1.h5": Fraction(1, 40),
            "valencia_febus_example.h5": Fraction(1, 250),
        }
        for name, step in expected.items():
            for coord in self._time_coords(fetch(name)):
                assert coord.step_exact == step

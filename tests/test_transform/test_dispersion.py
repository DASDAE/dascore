"""Tests for Dispersion transforms."""

import numpy as np
import pytest

import dascore as dc
from dascore import get_example_patch
from dascore.exceptions import CoordError, ParameterError, PatchCoordinateError
from dascore.transform import dispersion_phase_shift
from dascore.transform.dispersion import DispersionPhaseShift
from dascore.utils.misc import suppress_warnings


def _plane_wave_patch(freq=50.0, velocity=500.0, fs=500.0, nt=200, nchan=40):
    """Return a right-going monochromatic plane wave on a 2 m spaced line."""
    time = np.arange(nt) / fs
    dist = np.arange(nchan) * 2.0
    data = np.cos(2 * np.pi * freq * (time[None, :] - dist[:, None] / velocity))
    coords = {
        "distance": dist,
        "time": dc.to_datetime64("2020-01-01") + dc.to_timedelta64(time),
    }
    patch = dc.Patch(data=data, coords=coords, dims=("distance", "time"))
    return patch.set_units(distance="m")


class TestDispersion:
    """Tests for the dispersion module."""

    @pytest.fixture(scope="class")
    def dispersion_patch(self, random_patch):
        """Return the random patched transformed to frequency-velocity."""
        test_vels = np.linspace(1500, 5000, 351)
        with suppress_warnings(DeprecationWarning):
            out = dispersion_phase_shift(random_patch, test_vels, approx_resolution=2.0)
        return out

    def test_dispersion(self, dispersion_patch):
        """Check consistency of test_dispersion module."""
        # assert velocity dimension
        assert "velocity" in dispersion_patch.dims
        # assert frequency dimension
        assert "frequency" in dispersion_patch.dims
        vels = dispersion_patch.coords.get_array("velocity")
        freqs = dispersion_patch.coords.get_array("frequency")
        assert np.array_equal(vels, np.linspace(1500, 5000, 351))
        # Check that the velocity output is correct
        assert freqs[1] - freqs[0] > 1.9 and freqs[1] - freqs[0] < 2.1
        # check that the approximate frequency resolution is obtained

    def test_dispersion_no_resolution(self, random_patch):
        """Ensure dispersion calc works when no resolution nor limits are provided."""
        test_vels = np.linspace(1500, 5000, 50)
        # create a smaller patch so this runs quicker.
        patch = random_patch.select(
            time=(0, 50), distance=(0, 10), relative=True, samples=True
        )
        dispersive_patch = dispersion_phase_shift(patch, test_vels)
        assert isinstance(dispersive_patch, dc.Patch)
        assert "velocity" in dispersive_patch.dims
        assert "frequency" in dispersive_patch.dims

    def test_non_monotonic_velocities(self, random_patch):
        """Ensure non-monotonic velocities raise Parameter Error."""
        msg = "must be monotonically increasing"
        velocities = np.array([10, -2, 100, 42])
        with pytest.raises(ParameterError, match=msg):
            random_patch.dispersion_phase_shift(phase_velocities=velocities)

    def test_velocity_lt_0_raises(self, random_patch):
        """Ensure velocity values < 0 raise ParameterError."""
        msg = "Velocities must be positive"
        velocities = np.array([-1, 0, 1])
        with pytest.raises(ParameterError, match=msg):
            random_patch.dispersion_phase_shift(phase_velocities=velocities)

    def test_approx_resolution_gt_0(self, random_patch):
        """Ensure velocity values < 0 raise ParameterError."""
        msg = "Frequency resolution has to be positive"
        test_vels = np.linspace(1500, 5000, 10)
        with pytest.raises(ParameterError, match=msg):
            random_patch.dispersion_phase_shift(
                phase_velocities=test_vels,
                approx_resolution=-1,
            )

    def test_freq_range_gt_0(self):
        """Ensure negative Parameter Error."""
        msg = "Minimal and maximal frequencies have to be positive"
        velocities = np.linspace(1500, 5000, 50)
        patch = get_example_patch("dispersion_event")
        with pytest.raises(ParameterError, match=msg):
            patch.dispersion_phase_shift(
                phase_velocities=velocities,
                approx_resolution=1.0,
                approx_freq=[-10, 50],
            )
        with pytest.raises(ParameterError, match=msg):
            patch.dispersion_phase_shift(
                phase_velocities=velocities,
                approx_resolution=1.0,
                approx_freq=[10, -50],
            )

    def test_freq_range_raises(self, random_patch):
        """Ensure negative Parameter Error."""
        msg = "Maximal frequency needs to be larger than minimal frequency"
        velocities = np.linspace(1500, 5000, 50)
        with pytest.raises(ParameterError, match=msg):
            random_patch.dispersion_phase_shift(
                phase_velocities=velocities, approx_resolution=1.0, approx_freq=[23, 22]
            )

    def test_freq_range_nyquist(self, random_patch):
        """Ensure negative Parameter Error."""
        msg = "Frequency range cannot exceed Nyquist"
        velocities = np.linspace(1500, 5000, 50)
        with pytest.raises(ParameterError, match=msg):
            random_patch.dispersion_phase_shift(
                phase_velocities=velocities,
                approx_resolution=1.0,
                approx_freq=[5000, 8000],
            )

    def test_freq_range_yields_empty(self, random_patch):
        """Ensure negative Parameter Error."""
        msg = "Combination of frequency resolution and range is not an array"
        velocities = np.linspace(1500, 5000, 50)
        with pytest.raises(ParameterError, match=msg):
            random_patch.dispersion_phase_shift(
                phase_velocities=velocities,
                approx_resolution=2.0,
                approx_freq=[22.5, 23.5],
            )

    def test_plane_wave_peak(self):
        """A plane wave's image peaks at its own frequency and velocity."""
        patch = _plane_wave_patch(freq=50.0, velocity=500.0)
        out = patch.dispersion_phase_shift(np.arange(400.0, 600.0, 1.0))
        freqs = out.get_array("frequency")
        np.testing.assert_allclose(np.diff(freqs), 500.0 / 200)
        column = out.select(frequency=(49.9, 50.1)).squeeze()
        assert column.get_array("velocity")[np.argmax(column.data)] == 500.0

    @pytest.mark.parametrize("scale, units", [(1, None), (1000, "ms")])
    def test_numbers_for_times(self, scale, units):
        """Seconds, or numbers with a unit of time, image as times do."""
        patch = _plane_wave_patch()
        numbers = np.arange(patch.shape[1]) / 500 * scale
        vels = np.arange(400.0, 600.0, 5.0)
        out, expected = (
            x.dispersion_phase_shift(vels)
            for x in (patch.update_coords(time=numbers).set_units(time=units), patch)
        )
        for name in ("frequency", "velocity"):
            np.testing.assert_allclose(out.get_array(name), expected.get_array(name))
        np.testing.assert_allclose(out.data, expected.data, atol=1e-10)

    def test_exact_interval(self):
        """At 93 Hz, whose interval is no whole nanosecond, frequencies are exact."""
        start = np.datetime64("2020-01-01", "ns")
        time = dc.get_coord(start=start, step=(1, 93), shape=200)
        patch = _plane_wave_patch().update_coords(time=time)
        vels = np.arange(400.0, 600.0, 5.0)
        out = patch.dispersion_phase_shift(vels, approx_resolution=0.5)
        frequency = out.get_array("frequency")
        np.testing.assert_allclose(frequency, np.arange(93) / 2, rtol=1e-12)

    def test_missing_sample_raises(self):
        """A record with a gap is refused, rather than imaged at a wrong interval."""
        patch = _plane_wave_patch()
        gapped = patch.select(time=np.arange(patch.shape[1]) != 1)
        with pytest.raises(CoordError, match="not evenly sampled"):
            gapped.dispersion_phase_shift(np.arange(400.0, 600.0, 5.0))

    def test_falling_times(self):
        """Falling times give the same image, also of complex samples."""
        real = get_example_patch("random_das", shape=(5, 200), time_step=0.002)
        vels = np.arange(400.0, 600.0, 5.0)
        for patch in (real, real * (1 + 1j * real.data[::-1])):
            falling = patch.sort_coords("time", reverse=True)
            for kwargs in ({}, {"approx_resolution": 5.0, "approx_freq": (20, 80)}):
                out = falling.dispersion_phase_shift(vels, **kwargs)
                expected = patch.dispersion_phase_shift(vels, **kwargs)
                assert out.equals(expected, close=True)

    def test_left_going_wave(self):
        """The far end as source images a wave travelling toward lower distance."""
        patch = _plane_wave_patch(freq=50.0, velocity=500.0)
        # A gather recorded in feet.
        left = patch.update(data=patch.data[::-1]).convert_units(distance="ft")
        vels = np.arange(400.0, 600.0, 1.0)
        far_end = left.get_array("distance").max()
        out = left.dispersion_phase_shift(vels, source_distance=far_end)
        column = out.select(frequency=(49.9, 50.1)).squeeze()
        assert column.get_array("velocity")[np.argmax(column.data)] == 500.0
        # Negating the coordinate, in metres, gives the same image.
        left = left.convert_units(distance="m")
        negated = left.update_coords(distance=-left.get_array("distance"))
        same = negated.dispersion_phase_shift(vels)
        np.testing.assert_allclose(out.data, same.data, atol=1e-12)

    def test_coarse_resolution_uses_whole_record(self):
        """A resolution coarser than 1/duration still reads every sample."""
        patch = _plane_wave_patch(nt=2050)
        data = patch.data.copy()
        data[:, 2000:] = 0
        vels = np.arange(400.0, 600.0, 5.0)
        full = patch.dispersion_phase_shift(vels, approx_resolution=2.5)
        cut = patch.new(data=data).dispersion_phase_shift(vels, approx_resolution=2.5)
        assert not np.allclose(full.data, cut.data)

    @pytest.mark.parametrize("nt", (50, 10_000))
    def test_values(self, nt):
        """Each value is the stack over the channels, however many frequencies."""
        patch = get_example_patch("random_das", shape=(12, nt), time_step=0.002)
        vels = np.linspace(200, 1500, 8)
        out = patch.dispersion_phase_shift(vels)
        spectrum = np.fft.fft(patch.data)[:, : nt // 2]
        x, w = patch.get_array("distance"), 2 * np.pi * out.get_array("frequency")
        phase = 1j * np.outer(x, w)
        expected = [
            abs(np.mean(np.exp(phase / v) * spectrum / abs(spectrum), axis=0))
            for v in vels
        ]
        assert out.shape == (8, nt // 2)
        assert abs(out.data - expected).max() < 2e-14

    def test_one_frequency_and_a_list_of_velocities(self):
        """An image of one frequency has the values of the whole image."""
        patch = _plane_wave_patch(nt=100)
        whole = patch.dispersion_phase_shift(np.array([400.0, 500.0, 600.0]))
        one = patch.dispersion_phase_shift([400.0, 500.0, 600.0], approx_freq=(48, 52))
        assert np.array_equal(one.get_array("frequency"), [50])
        expected = whole.select(frequency=(48, 52)).data
        assert abs(one.data - expected).max() < 2e-14


class TestDispersionMetadata:
    """dispersion_phase_shift works out its result from metadata alone."""

    def test_velocities_by_frequencies(self, random_patch):
        """One row per velocity, one column per frequency kept."""
        shift = DispersionPhaseShift(
            phase_velocities=np.arange(100.0, 1500.0, 100.0), approx_freq=(5, 70)
        )
        out, _ = shift.get_metadata(random_patch.drop_data())
        assert out.dims == ("velocity", "frequency")
        assert out.shape == (14, 520)
        assert out.dtype == shift(random_patch).dtype == np.float64


class TestDispersionOptions:
    """Tests for dimension names, source offsets, normalization and N-D input."""

    vels = np.arange(400.0, 600.0, 5.0)

    @pytest.fixture()
    def plane_wave(self):
        """Return a small right-going plane wave."""
        return _plane_wave_patch(nt=100, nchan=10).set_units("m/s")

    def test_chains_correlate(self, plane_wave):
        """The lag_time output of correlate is imaged without renaming."""
        cc = plane_wave.correlate(distance=0, samples=True).squeeze()
        cc = cc.select(lag_time=(0, None))
        out = cc.dispersion_phase_shift(self.vels)
        expected = cc.rename_coords(lag_time="time").dispersion_phase_shift(self.vels)
        assert out == expected

    def test_named_dims(self, plane_wave):
        """time_dim and distance_dim name the dimensions to image."""
        renamed = plane_wave.rename_coords(time="t", distance="offset")
        out = renamed.dispersion_phase_shift(
            self.vels, time_dim="t", distance_dim="offset"
        )
        expected = plane_wave.dispersion_phase_shift(self.vels)
        assert np.array_equal(out.data, expected.data)

    def test_missing_time_raises(self, plane_wave):
        """A patch with neither time nor lag_time names both in the error."""
        patch = plane_wave.rename_coords(time="t")
        with pytest.raises(PatchCoordinateError, match="'time' or 'lag_time'"):
            patch.dispersion_phase_shift(self.vels)

    def test_source_distance(self):
        """A two-sided gather images as its absolute offsets from the source."""
        time = np.arange(200) / 500.0
        dist = np.arange(-20, 21) * 2.0
        offset = np.abs(dist - 4.0)
        data = np.cos(2 * np.pi * 50.0 * (time[None, :] - offset[:, None] / 500.0))
        coords = {"distance": dist, "time": dc.to_timedelta64(time)}
        patch = dc.Patch(data=data, coords=coords, dims=("distance", "time"))
        patch = patch.set_units(distance="m")
        out = patch.dispersion_phase_shift(self.vels, source_distance=4.0)
        hand = patch.update_coords(distance=offset).set_units(distance="m")
        assert np.array_equal(out.data, hand.dispersion_phase_shift(self.vels).data)
        column = out.select(frequency=(49.9, 50.1)).squeeze()
        assert column.get_array("velocity")[np.argmax(column.data)] == 500.0
        # A float is in the coordinate's units; a quantity is converted.
        feet = patch.convert_units(distance="ft")
        out_ft = feet.dispersion_phase_shift(self.vels, source_distance=4.0 / 0.3048)
        out_q = feet.dispersion_phase_shift(
            self.vels, source_distance=4.0 * dc.get_unit("m")
        )
        np.testing.assert_allclose(out_ft.data, out.data)
        np.testing.assert_allclose(out_q.data, out.data)

    def test_normalize_none(self, plane_wave):
        """Without normalization the output is a slant stack in data units."""
        patch = plane_wave.select(distance=(0, 3), time=(0, 20), samples=True)
        out = patch.dispersion_phase_shift(self.vels, normalize=None)
        assert out.attrs.data_units == dc.get_quantity("m/s")
        spec = np.fft.fft(patch.data, axis=1)
        freqs = out.get_array("frequency")
        x, w = patch.get_array("distance"), 2 * np.pi * freqs
        expected = [
            np.abs(np.sum(np.exp(1j * np.outer(x, w) / v) * spec[:, : w.size], axis=0))
            for v in self.vels
        ]
        np.testing.assert_allclose(out.data, np.array(expected) / x.size)
        phase = patch.dispersion_phase_shift(self.vels)
        assert not np.allclose(out.data, phase.data)

    def test_phase_dimensionless(self, plane_wave):
        """The phase-normalized image is dimensionless."""
        out = plane_wave.dispersion_phase_shift(self.vels)
        assert out.attrs.data_units == dc.get_quantity("dimensionless")

    def test_nd_patch(self, plane_wave):
        """Each slice along an extra dimension is imaged independently."""
        data = np.stack([plane_wave.data, 2 * plane_wave.data[:, ::-1]])
        coords = {"shot": [0, 1], **plane_wave.coords.coord_map}
        patch = plane_wave.new(
            data=data, coords=coords, dims=("shot", *plane_wave.dims)
        )
        out = patch.transpose("distance", "shot", "time").dispersion_phase_shift(
            self.vels
        )
        assert out.dims == ("shot", "velocity", "frequency")
        for i in range(2):
            expected = patch.select(shot=i, samples=True).squeeze()
            expected = expected.dispersion_phase_shift(self.vels)
            np.testing.assert_allclose(out.data[i], expected.data)

    def test_windows(self):
        """Windows stacked in one patch give the image of each window."""
        patch = get_example_patch("random_das", shape=(12, 200), time_step=0.002)
        windows = patch.window(time=0.1, overlap=0).apply(np.asarray, mode="stack")
        out = windows.dispersion_phase_shift(self.vels, time_dim="time_offset")
        assert out.dims == ("time", "velocity", "frequency")
        assert out.shape[0] == 4
        for i in range(4):
            window = patch.select(time=(50 * i, 50 * (i + 1)), samples=True)
            expected = window.dispersion_phase_shift(self.vels)
            assert abs(out.data[i] - expected.data).max() < 2e-14

    def test_nd_keeps_extra_coords(self, plane_wave):
        """Coordinates along only the extra dimensions survive."""
        data = np.stack([plane_wave.data, plane_wave.data])
        coords = {
            "shot": [0, 1],
            "source_x": ("shot", [10.0, 20.0]),
            **plane_wave.coords.coord_map,
        }
        dims = ("shot", *plane_wave.dims)
        patch = plane_wave.new(data=data, coords=coords, dims=dims)
        out = patch.dispersion_phase_shift(self.vels)
        assert np.array_equal(out.get_array("source_x"), [10.0, 20.0])
        assert out.coords.dim_map["source_x"] == ("shot",)

    def test_extra_dim_named_like_output_raises(self, plane_wave):
        """An extra dimension named velocity or frequency is refused."""
        data = np.stack([plane_wave.data, plane_wave.data])
        coords = {"frequency": [1.0, 2.0], **plane_wave.coords.coord_map}
        dims = ("frequency", *plane_wave.dims)
        patch = plane_wave.new(data=data, coords=coords, dims=dims)
        with pytest.raises(ParameterError, match=r"frequency.*rename_coords"):
            patch.dispersion_phase_shift(self.vels)

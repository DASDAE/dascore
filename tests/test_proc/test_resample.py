"""Tests for decimation."""

from __future__ import annotations

import importlib
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from scipy import signal as sp_signal

import dascore as dc
from dascore.compat import random_state
from dascore.exceptions import CoordError, FilterValueError, ParameterError
from dascore.units import Hz, get_quantity, m, s
from dascore.utils.patch import get_start_stop_step
from dascore.warnings import DASCoreWarning

resample_mod = importlib.import_module("dascore.proc.resample")


class TestInterpolate:
    """Tests for interpolating data along an axis in patch."""

    def test_values_sit_at_their_labels(self, random_patch):
        """Nearly regular samples snap, and the data are taken at the snap."""
        distance = random_patch.get_array("distance").astype(np.float64)
        data = np.broadcast_to(distance[:, None], random_patch.shape)
        patch = random_patch.new(data=data.copy())
        samples = np.arange(10.0, 50.0)
        samples[1::2] += 1e-4  # within the released 0.1% snapping
        out = patch.interpolate(distance=samples)
        labels = out.get_array("distance")
        axis = out.get_axis("distance")
        assert not np.array_equal(labels, samples)
        np.testing.assert_allclose(np.take(out.data, 0, axis=1 - axis), labels)

    def test_interp_upsample_distance(self, random_patch):
        """Ensure interpolation between distance works."""
        start, stop, step = get_start_stop_step(random_patch, "distance")
        axis = random_patch.get_axis("distance")
        new_sampling = step / 2.2
        new_coord = np.arange(start, stop, new_sampling)
        out = random_patch.interpolate(distance=new_coord)
        assert out.data.shape[axis] == len(new_coord)
        assert np.allclose(out.coords.get_array("distance"), new_coord)

    def test_interp_down_sample_distance(self, random_patch):
        """Ensure interp can be used to downsample data."""
        start, stop, step = get_start_stop_step(random_patch, "distance")
        axis = random_patch.get_axis("distance")
        new_sampling = step / 0.1
        new_coord = np.arange(start, stop, new_sampling)
        out = random_patch.interpolate(distance=new_coord)
        assert out.data.shape[axis] == len(new_coord)
        assert np.allclose(out.coords.get_array("distance"), new_coord)

    def test_uneven_sampling_rates(self, random_patch):
        """Uneven sampling should now work fine."""
        start, stop, step = get_start_stop_step(random_patch, "distance")
        new_samps = np.array([start, start + step, start + 4 * step, stop])
        out = random_patch.interpolate(distance=new_samps)
        assert not out.coords.coord_map["distance"].evenly_sampled

    def test_upsample_time(self, random_patch):
        """Ensure time can be upsampled."""
        start, stop, step = get_start_stop_step(random_patch, "time")
        axis = random_patch.get_axis("time")
        new = np.arange(start, stop, step / 2)
        out = random_patch.interpolate(time=new)
        assert out.coords["time"].min() == np.min(new)
        assert out.coords["time"].max() == np.max(new)
        assert out.coords["time"].step == np.mean(np.diff(new))
        assert out.data.shape[axis] == len(new)

    def test_endtime_updated(self, random_patch):
        """Ensure the endtime/starttime in coords and dims are consistent."""
        dist = [0, 42, 84, 126, 168, 210, 252, 294]
        out = random_patch.interpolate(distance=dist)
        coord = out.coords.get_array("distance")
        assert out.coords["distance"].max() == coord.max()
        assert out.coords["distance"].min() == coord.min()
        assert out.coords["distance"].step == np.median(np.diff(coord))

    def test_snap_like(self, wacky_dim_patch):
        """Ensure interpolate can be used to snapping coords."""
        patch = wacky_dim_patch.interpolate(time=None)
        time = patch.coords.coord_map["time"]
        assert time.evenly_sampled and time.sorted

    def test_units_kept(self, random_patch):
        """The interpolated dimension keeps its units. See #1857."""
        out = random_patch.interpolate(distance=np.arange(3, 50, 0.5))
        assert out.get_coord("distance").units == m

    def test_associated_coords_interpolated(self, random_patch_many_coords):
        """A numeric coord on the dim is interpolated with it. See #1041."""
        patch = random_patch_many_coords
        start, stop, step = get_start_stop_step(patch, "distance")
        new_coord = np.arange(start, stop, step / 2)
        out = patch.interpolate(distance=new_coord)
        assert out.coords.dim_map["lat"] == ("distance",)
        assert out.get_coord("lat").units == patch.get_coord("lat").units
        assert len(out.get_array("lat")) == len(new_coord)
        # The samples which did not move keep the values they had.
        kept = out.get_array("lat")[::2]
        assert np.allclose(kept, patch.get_array("lat")[: len(kept)])

    @pytest.mark.parametrize("factor", (0.5, 1.0))
    def test_uninterpolatable_coords_dropped(self, random_patch, factor):
        """What cannot be resampled is dropped, however many samples remain.

        At factor 1.0 the coordinate is the same length as before, which
        is exactly when a stale one would go unnoticed.
        """
        shape = random_patch.coord_shapes["distance"]
        stamps = np.arange(shape[0]).astype("datetime64[s]")
        patch = random_patch.update_coords(
            label=("distance", np.full(shape, "a")),
            flag=("distance", np.ones(shape, dtype=bool)),
            stamp=("distance", stamps),
            # numpy counts a duration as a number; it is still a time.
            lag=("distance", np.arange(shape[0]).astype("timedelta64[ns]")),
        )
        start, stop, step = get_start_stop_step(patch, "distance")
        new_coord = np.arange(start, stop, step * factor) + step / 4
        out = patch.interpolate(distance=new_coord)
        assert {"label", "flag", "stamp", "lag"}.isdisjoint(out.coords.coord_map)

    def test_multidimensional_coords_interpolated(self, random_patch_many_coords):
        """A coordinate spanning both dimensions rides the one being set."""
        patch = random_patch_many_coords
        start, stop, step = get_start_stop_step(patch, "distance")
        new_coord = np.arange(start, stop, step / 2)
        out = patch.interpolate(distance=new_coord)
        assert out.coords.dim_map["quality"] == ("distance", "time")
        assert out.get_array("quality").shape == out.shape

    def test_interpolate_into_hole(self, holed_patch):
        """Values inside a hole come from the labels either side. See #1219."""
        out = holed_patch.interpolate(time=np.array([70.0, 80.0]))
        assert np.allclose(out.data, [[11 / 41, 21 / 41]])

    @pytest.mark.parametrize("dtype", ("int64", "float64", "m8[ns]"))
    def test_one_label(self, dtype):
        """One value is one new label, not a number of labels."""
        labels = (np.arange(20) * 10).astype(dtype)
        patch = dc.Patch(np.arange(20.0), {"x": labels}, ("x",))
        out = patch.interpolate(x=np.array(15).astype(dtype)[()])
        assert out.data.tolist() == [1.5]
        assert out.get_array("x") == np.array([15]).astype(dtype)

    def test_times_kept_to_the_nanosecond(self):
        """Samples come back at their own labels at 1 MHz. See #1855."""
        noise = np.random.default_rng(0).normal(size=10_000)
        step = np.timedelta64(1_000, "ns")
        time = dc.to_datetime64("2026-01-01") + np.arange(noise.size) * step
        patch = dc.Patch(noise, {"time": time}, ("time",))
        out = patch.interpolate(time=time)
        assert np.allclose(out.data, noise)

    @pytest.mark.parametrize("to_time", [dc.to_timedelta64, dc.to_datetime64])
    @pytest.mark.parametrize("numbers", [np.arange(9) + 0.5, [1, 2, 3], 1.5])
    def test_numbers_for_times(self, to_time, numbers):
        """Numbers are seconds, and give what the times they stand for give."""
        noise = np.random.default_rng(0).normal(size=100)
        patch = dc.Patch(noise, {"time": to_time(np.arange(100) / 8)}, ("time",))
        expected = patch.interpolate(time=to_time(np.atleast_1d(numbers)))
        assert patch.interpolate(time=numbers).equals(expected)

    def test_nan_for_a_time_raises(self, random_patch):
        """NaN is refused, rather than taken for a time far away."""
        with pytest.raises(ParameterError, match="NaN"):
            random_patch.interpolate(time=[1.0, np.nan])

    def test_time_centuries_away(self):
        """A time too far to count from the first label still finds its sample."""
        time = dc.to_datetime64(["2026-01-01", "2026-01-02"])
        patch = dc.Patch(np.array([1.0, 2.0]), {"time": time}, ("time",))
        out = patch.interpolate(time=dc.to_datetime64(["1700-01-01"]), kind="nearest")
        assert out.data.tolist() == [1.0]


class TestDecimate:
    """Ensure Patch can be decimated."""

    def test_decimate_no_lowpass(self, random_patch):
        """Simple decimation."""
        p1 = random_patch
        old_time = p1.coords.get_array("time")
        old_dt = old_time[1:] - old_time[:-1]
        # apply decimation,
        pa2 = random_patch.decimate(time=2)
        new_time = pa2.coords.get_array("time")
        new_dt = new_time[1:] - new_time[:-1]
        # ensure distance between time samples and shapes have changed
        len_ratio = np.round(len(old_dt) / len(new_dt))
        assert np.isclose(len_ratio, 2.0)
        dt_ratio = np.round(new_dt[0] / old_dt[0])
        assert np.isclose(dt_ratio, 2.0)

    def test_update_time_max(self, random_patch):
        """Ensure the time_max is updated after decimation."""
        out = random_patch.decimate(time=10)
        assert out.coords["time"].max() == out.coords.get_array("time").max()

    def test_update_delta_dim(self, random_patch):
        """Since decimate changes the spacing of dimension this should be updated."""
        dt1 = random_patch.coords["time"].step
        out = random_patch.decimate(time=10)
        assert out.coords["time"].step == dt1 * 10

    def test_float_32_stability(self, random_patch):
        """
        Ensure float32 works for decimation.

        See scipy#15072.
        """
        ar = random_state.random((10_000, 2)).astype("float32")
        dt = dc.to_timedelta64(0.001)
        t1 = dc.to_datetime64("2020-01-01")
        coords = {
            "distance": np.array([1, 2]),
            "time": np.arange(0, ar.shape[0]) * dt + t1,
        }
        dims = ("time", "distance")
        attrs = {}
        patch = dc.Patch(data=ar, coords=coords, dims=dims, attrs=attrs)
        # ensure all modes of decimation don't produce NaN values.
        decimated_iir = patch.decimate(time=10, filter_type="iir")
        assert not np.any(pd.isnull(decimated_iir.data))

        decimated_fir = patch.decimate(time=10, filter_type="fir")
        assert not np.any(pd.isnull(decimated_fir.data))

        decimated_none = patch.decimate(time=10, filter_type=None)
        assert not np.any(pd.isnull(decimated_none.data))

    @pytest.mark.parametrize("filter_type", ("iir", "fir"))
    def test_float_32_filtered_in_double(self, filter_type):
        """Single data with an offset decimate as double does, to rounding."""
        noise = np.random.default_rng(0).normal(size=200_000)
        step = np.timedelta64(1, "ms")
        time = dc.to_datetime64("2026-01-01") + np.arange(noise.size) * step
        single = dc.Patch((1000 + noise).astype("float32"), {"time": time}, ("time",))
        double = single.new(data=single.data.astype("float64"))
        out = single.decimate(time=100, filter_type=filter_type)
        expected = double.decimate(time=100, filter_type=filter_type).data
        assert out.dtype == np.float32
        assert np.allclose(out.data, expected, rtol=0, atol=1e-3)

    def test_whole_numbers_filtered_in_double(self):
        """Whole numbers which fill their type don't wrap around at the ends."""
        data = (30_000 * np.cos(np.arange(400) / 8)).astype("int16")
        patch = dc.Patch(data, {"time": np.arange(400) / 100}, ("time",))
        double = patch.new(data=data.astype("float64"))
        out = patch.decimate(time=2)
        assert np.array_equal(out.data, double.decimate(time=2).data)

    def test_decimate_small_dimension(self, random_patch):
        """Ensure decimation raises helpful error on small dimensions."""
        small_patch = random_patch.select(distance=(0, 10), samples=True)
        match = "dimensions with few elements"
        with pytest.raises(FilterValueError, match=match):
            small_patch.decimate(distance=2)

    def test_scipy_decimation_gets_data(self, random_patch, monkeypatch):
        """
        The scipy decimation helper receives the data, never the patch.

        An engine interface test that keeps its spy: scipy reads a patch
        through its array interface, to the same values, so what the helper
        is handed is its only witness.
        """
        calls = []

        def decimate_spy(data, factor, ftype, axis):
            assert not isinstance(data, dc.Patch)
            calls.append((data, factor, ftype, axis))
            slicer = [slice(None)] * data.ndim
            slicer[axis] = slice(None, None, int(factor))
            return data[tuple(slicer)]

        monkeypatch.setattr(resample_mod, "_apply_scipy_decimation", decimate_spy)

        out = random_patch.decimate(time=2, filter_type="iir")

        data, factor, _, axis = calls[0]
        assert data is random_patch.data
        assert out.shape[axis] == random_patch.shape[axis] // factor

    @pytest.mark.parametrize("filter_type", ("iir", None))
    def test_associated_coords_decimated(self, random_patch_many_coords, filter_type):
        """Coords on the decimated dim are subsampled with it. See #1041."""
        patch = random_patch_many_coords
        out = patch.decimate(distance=2, filter_type=filter_type)
        assert np.allclose(out.get_array("lat"), patch.get_array("lat")[::2])
        assert np.allclose(out.get_array("quality"), patch.get_array("quality")[::2])
        assert np.allclose(out.get_array("time2"), patch.get_array("time2"))
        assert out.coords.dim_map == patch.coords.dim_map


def _at_rate(rate, count, sign=1):
    """Return a ramp along times which hold the exact step of a rate."""
    start, step = dc.to_datetime64("2026-01-01"), Fraction(sign, rate)
    time = dc.get_coord(start=start, step=step, shape=(count,))
    return dc.Patch(np.arange(float(count)), {"time": time}, ("time",))


class TestResample:
    """Tests for resampling along a given dimension."""

    @pytest.mark.parametrize("samples", (False, True))
    def test_associated_coords_dropped_with_warning(
        self, random_patch_many_coords, samples
    ):
        """Coords on the resampled dimension are deliberately dropped. See #1090."""
        patch = random_patch_many_coords
        distance = patch.get_coord("distance")
        value = len(distance) * 2 if samples else distance.step * 1.232132323222

        with pytest.warns(DASCoreWarning, match="lat, quality") as warning_records:
            out = patch.resample(distance=value, samples=samples)

        assert warning_records[0].filename == __file__
        assert {"lat", "quality"}.isdisjoint(out.coords.coord_map)
        assert np.allclose(out.get_array("time2"), patch.get_array("time2"))

    def test_same_length_resample_drops_associated_coords(self):
        """Associated coordinates are dropped even when their shape still fits."""
        distance = np.arange(8.0)
        patch = dc.Patch(
            data=distance,
            coords={"distance": distance, "aux": ("distance", distance)},
            dims=("distance",),
        )

        with pytest.warns(DASCoreWarning, match="aux"):
            out = patch.resample(distance=len(distance), samples=True)

        assert "aux" not in out.coords.coord_map

    def test_missing_period_raises(self, random_patch):
        """A null sampling period is rejected rather than producing NaN."""
        match = "requires a sampling period"
        with pytest.raises(ParameterError, match=match):
            random_patch.resample(time=None)

    @pytest.mark.parametrize("value", [(50, "Hz"), [50, "Hz"], (0.02,)])
    @pytest.mark.parametrize("dim", ["time", "distance"])
    def test_pair_raises(self, random_patch, dim, value):
        """A rate given as a pair is refused, saying how to give one."""
        with pytest.raises(ParameterError, match=r"eg 50 \* Hz along time"):
            random_patch.resample(**{dim: value})

    def test_downsample_time(self, random_patch):
        """Test decreasing the temporal sampling rate."""
        _, _, step = get_start_stop_step(random_patch, "time")
        patch = random_patch
        axis = patch.get_axis("time")
        new_dt = 2 * step
        new = patch.resample(time=new_dt)
        assert new_dt == new.get_coord("time").step
        assert np.all(np.diff(new.coords.get_array("time")) == new_dt)
        # ensure only the time dimension has changed.
        shape1, shape2 = random_patch.data.shape, new.data.shape
        for ax, (len1, len2) in enumerate(zip(shape1, shape2)):
            if ax == axis:  # Only resampled axis should have changed len
                assert len1 > len2
            else:
                assert len1 == len2

    def test_upsample_time(self, random_patch):
        """Test increasing the temporal sampling rate."""
        current_dt = random_patch.get_coord("time").step
        axis = random_patch.get_axis("time")
        new_dt = current_dt / 2
        new = random_patch.resample(time=new_dt)
        assert new_dt == new.get_coord("time").step
        assert np.all(np.diff(new.coords.get_array("time")) == new_dt)
        shape1, shape2 = random_patch.data.shape, new.data.shape
        for ax, (len1, len2) in enumerate(zip(shape1, shape2)):
            if ax == axis:  # Only resampled axis should have changed len
                assert len1 < len2
            else:
                assert len1 == len2

    def test_upsample_time_float(self, random_patch):
        """Test int as time sampling rate."""
        current_dt = random_patch.get_coord("time").step
        axis = random_patch.get_axis("time")
        new_dt = current_dt / 2
        new = random_patch.resample(time=new_dt / np.timedelta64(1, "s"))
        assert new_dt == new.get_coord("time").step
        assert np.all(np.diff(new.coords.get_array("time")) == new_dt)
        shape1, shape2 = random_patch.data.shape, new.data.shape
        for ax, (len1, len2) in enumerate(zip(shape1, shape2)):
            if ax == axis:  # Only resampled axis should have changed len
                assert len1 < len2
            else:
                assert len1 == len2

    def test_resample_distance(self, random_patch):
        """Ensure distance dimension is also resample-able."""
        current_dx = random_patch.get_coord("distance").step
        new_dx = current_dx / 2
        new = random_patch.resample(distance=new_dx)
        axis = random_patch.get_axis("distance")
        assert new_dx == new.get_coord("distance").step
        assert np.allclose(np.diff(new.coords.get_array("distance")), new_dx)
        shape1, shape2 = random_patch.data.shape, new.data.shape
        for ax, (len1, len2) in enumerate(zip(shape1, shape2)):
            if ax == axis:  # Only resampled axis should have changed len
                assert len1 < len2
            else:
                assert len1 == len2

    def test_odd_sampling_rate(self, random_patch):
        """Tests for resampling to a non-int sampling rate."""
        new_step = 1.232132323222
        out = random_patch.resample(distance=new_step)
        assert (
            out.get_coord("distance").max() <= random_patch.get_coord("distance").max()
        )
        assert np.allclose(out.get_coord("distance").step, new_step)

    def test_slightly_above_current_rate(self, random_patch):
        """Tests for resampling slightly above current rate."""
        _, _, step = get_start_stop_step(random_patch, "distance")
        new_step = step + 0.0000001
        out = random_patch.resample(distance=new_step)
        assert (
            out.get_coord("distance").max() <= random_patch.get_coord("distance").max()
        )
        assert np.allclose(out.get_coord("distance").step, new_step)

    def test_slightly_under_current_rate(self, random_patch):
        """Tests for resampling slightly under current rate."""
        _, _, step = get_start_stop_step(random_patch, "distance")
        new_step = step - 0.0000001
        out = random_patch.resample(distance=new_step)
        assert (
            out.get_coord("distance").max() <= random_patch.get_coord("distance").max()
        )
        assert np.allclose(out.get_coord("distance").step, new_step)

    def test_odd_time(self, random_patch):
        """Tests resampling to odd time interval."""
        dt = np.timedelta64(1234567, "ns")
        out = random_patch.resample(time=dt)
        new_dt = out.get_coord("time").step
        assert np.isclose(float(new_dt), float(dt))
        assert out.attrs

    def test_huge_resample(self, random_patch):
        """Tests for greatly increasing the sampling_period."""
        out = random_patch.resample(distance=42, samples=True)
        assert len(out.coords.get_array("distance")) == 42

    def test_period_kept_on_long_records(self):
        """A long record gets the period asked for. See #1853."""
        step = np.timedelta64(10, "ms")
        time = dc.to_datetime64("2026-01-01") + np.arange(360_001) * step
        patch = dc.Patch(np.zeros(time.size), {"time": time}, ("time",))
        coord = patch.resample(time=0.02).get_coord("time")
        assert coord.step == np.timedelta64(20, "ms")
        assert (coord[-1] - time[0]) % coord.step == np.timedelta64(0, "ns")

    def test_resample_with_units_hz(self, random_patch):
        """Ensure resample works with units."""
        new1 = random_patch.resample(time=50 * Hz)
        new2 = random_patch.resample(time=1 / 50)
        new3 = random_patch.resample(time=1 / 50 * s)
        assert new1 == new2 == new3

    def test_resample_distance_with_units(self, random_patch):
        """Ensure distance can be resampled with units as well."""
        new1 = random_patch.resample(distance=5 * m)
        new2 = random_patch.resample(distance=1 / 5 * (1 / m))
        new3 = random_patch.resample(distance=5)
        assert new1 == new2 == new3

    @pytest.mark.parametrize("kwargs", ({"distance": 2.0}, {"distance": 2.2}))
    def test_units_kept(self, random_patch, kwargs):
        """The resampled dimension keeps its units, interpolated or not. See #1857."""
        out = random_patch.resample(**kwargs)
        assert out.get_coord("distance").units == m
        assert isinstance(out.pass_filter(distance=(None, 10 * m)), dc.Patch)

    def test_resample_docs(self, random_patch):
        """Ensure docstring examples runs."""
        patch = random_patch
        time = patch.coords.get_array("time")
        ts = patch.get_coord("time").step
        new_time = np.arange(time.min(), time.max(), 0.5 * ts)
        uptime = patch.interpolate(time=new_time)
        assert isinstance(uptime, dc.Patch)
        # interpolate unevenly sampled dim to evenly sampled
        patch = dc.get_example_patch("wacky_dim_coords_patch")
        patch_time_even = patch.interpolate(time=None)
        assert isinstance(patch_time_even, dc.Patch)

    def test_iresample_time(self, random_patch):
        """Tests iresample in time dim."""
        time_samples = 40
        out = random_patch.resample(time=time_samples, samples=True)
        assert len(out.coords.get_array("time")) == time_samples

    def test_iresample_distance(self, random_patch):
        """Test for resampling distance to set len."""
        dist = 42
        out = random_patch.resample(distance=dist, samples=True)
        assert len(out.coords.get_array("distance")) == dist

    def test_resample_fft(self, random_patch):
        """Tests for resample rft axis. See #272."""
        out = random_patch.dft("time", real="time").resample(ft_time=1)
        assert isinstance(out, dc.Patch)

    @pytest.fixture
    def falling_sine(self):
        """Two periods of a sine over 100 samples, along falling times."""
        step = np.timedelta64(10, "ms")
        time = dc.to_datetime64("2026-01-01") + np.arange(100) * step
        data = np.sin(4 * np.pi * np.arange(100) * 0.01)
        patch = dc.Patch(data, {"time": time}, ("time",))
        return patch.sort_coords("time", reverse=True)

    def test_falling_labels(self, falling_sine):
        """Falling labels resample to falling labels. See #1854."""
        out = falling_sine.resample(time=0.02)
        coord = out.get_coord("time")
        assert coord.step == -np.timedelta64(20, "ms")
        assert coord[0] == falling_sine.get_coord("time")[0]
        start = falling_sine.get_coord("time").min()
        seconds = (out.get_array("time") - start) / np.timedelta64(1, "s")
        assert np.allclose(out.data, np.sin(4 * np.pi * seconds))

    @pytest.mark.parametrize("period", (0.015, -0.015))
    def test_falling_labels_interpolated(self, falling_sine, period):
        """The period is a size, interpolated along falling labels."""
        out = falling_sine.resample(time=period)
        assert out.get_coord("time").step == -np.timedelta64(15, "ms")
        assert out.shape == (66,)

    @pytest.mark.parametrize(("kind", "sample"), (("previous", 2), ("next", 1)))
    def test_sample_beside_falling_labels(self, kind, sample):
        """The previous sample is the one at the lower label, as in interpolate."""
        time = np.arange(12.0)[::-1]
        patch = dc.Patch(time, {"distance": time}, ("distance",))
        whole = patch.resample(distance=9, samples=True)
        out = patch.resample(distance=1.4, interp_kind=kind)
        # The second label, 9.6, lies between 9.67 and 8.33.
        assert out.data[1] == whole.data[sample]

    @pytest.mark.parametrize(
        ("count", "step", "period", "samples"),
        (
            (300, 0.1, 0.15, 200),
            (300, 0.7, 0.35, 600),
            (262_145, 2**-10, 1e-3, 256_000),
        ),
    )
    def test_single_precision_labels(self, count, step, period, samples):
        """Along float32 labels no sample is lost, nor the period changed."""
        distance = np.arange(count, dtype="float32") * np.float32(step)
        patch = dc.Patch(np.ones(count), {"distance": distance}, ("distance",))
        out = patch.resample(distance=period)
        assert out.shape == (samples,)
        assert np.isclose(out.get_coord("distance").step, period, rtol=1e-7, atol=0)

    @pytest.mark.parametrize("sign", (1, -1))
    @pytest.mark.parametrize(
        ("rate", "period", "new_rate"),
        (
            (1024, 1 / 512, 512),
            (2000, 1 / 3000, 3000),
            (51_200, 1 / 102_400, 102_400),
            # Converted to seconds, this is off 1/60 by the last digit.
            (120, 0.06 * get_quantity("kHz"), 60),
        ),
    )
    def test_period_between_nanoseconds(self, rate, period, new_rate, sign):
        """Neither the old step nor the new one is rounded. See #1845."""
        patch = _at_rate(rate, 2 * rate, sign)
        coord = patch.resample(time=period).get_coord("time")
        assert len(coord) == 2 * new_rate
        assert coord[0] == patch.get_coord("time")[0]
        assert coord.step_exact == Fraction(sign, new_rate)

    @pytest.mark.parametrize("count", (1, 999))
    @pytest.mark.parametrize("rate", (7, 1024, 102_400))
    @pytest.mark.parametrize("kind", (float, np.float32, None))
    def test_own_period(self, kind, rate, count):
        """The period the patch has changes nothing, whatever its type."""
        # Cut, the record starts between two nanoseconds.
        patch = _at_rate(rate, count + 1).select(time=(1, None), samples=True)
        coord = patch.get_coord("time")
        out = patch.resample(time=kind(1 / rate) if kind else coord.step)
        assert out.get_coord("time") == coord
        assert np.allclose(out.data, patch.data)

    def test_own_period_of_few_whole_nanoseconds(self):
        """Ten times cut to nanoseconds don't tell their rate, but keep it."""
        time = np.arange(10, dtype="int64") * 10**9 // 44_100
        patch = dc.Patch(np.arange(10.0), {"time": time.astype("M8[ns]")}, ("time",))
        assert patch.resample(time=1 / 44_100).shape == (10,)

    @pytest.mark.parametrize(
        ("value", "samples", "step"),
        ((1 / 30, False, Fraction(1, 30)), (1, True, Fraction(8, 100))),
    )
    def test_short_record_states_its_step(self, value, samples, step):
        """Two labels, or one, are too few to infer the exact step from."""
        out = _at_rate(100, 8).resample(time=value, samples=samples)
        assert out.get_coord("time").step_exact == step

    def test_positions_between_nanoseconds(self):
        """A label 0.3 ns before the second sample takes the first one."""
        patch = _at_rate(48_000, 144_001)
        out = patch.resample(time=1 / 24_000, interp_kind="previous")
        assert out.data[0] == out.data[1]

    @pytest.mark.parametrize(
        ("start", "step", "period"),
        (
            # The samples scipy gives are 2.4987 steps apart, which was cut to a
            # whole tick; the last step was a whole number before that.
            (np.datetime64("2026-01-01", "ns"), np.timedelta64(100, "ns"), 2.5e-7),
            (np.datetime64("2026-01-01", "ms"), np.timedelta64(10, "ms"), 0.025),
            (0, Fraction(10_207, 10), 2551.75),
        ),
        ids=("nanoseconds", "milliseconds", "whole numbers"),
    )
    @pytest.mark.parametrize("samples", (False, True))
    def test_samples_at_their_labels(self, start, step, period, samples):
        """The labels don't drift from the samples. See #1916."""
        x = dc.get_coord(start=start, step=step, shape=(997,))
        phase = 2 * np.pi * np.arange(997) / 100
        patch = dc.Patch(np.sin(phase), {"x": x}, ("x",))
        out = patch.resample(x=399 if samples else period, samples=samples)
        offset, spacing = out.get_array("x") - start, step
        if not isinstance(step, Fraction):
            offset, spacing = dc.to_float(offset), dc.to_float(step)
        expected = np.sin(2 * np.pi * offset / float(spacing) / 100)
        # Away from the ends, where the record is no whole number of periods.
        assert np.allclose(out.data[50:-50], expected[50:-50], atol=0.01)

    @pytest.mark.parametrize(
        ("kwargs", "unit"),
        (
            ({"samples": True, "time": 999}, "us"),
            ({"time": 1 / 1024}, "us"),
            ({"time": 1e-6 / 2}, "ns"),
        ),
    )
    def test_start_between_microseconds(self, kwargs, unit):
        """The first label stays, and its unit where that holds the step."""
        time = dc.get_coord(
            start=np.datetime64("2026-01-01", "ns"), step=Fraction(1, 128), shape=1000
        )
        coord = dc.get_coord(data=time.values.astype("M8[us]"))[1:]
        patch = dc.Patch(np.arange(999.0), {"time": coord}, ("time",))
        if unit == "ns":
            patch = patch.select(time=(0, 3), samples=True)
        out = patch.resample(**kwargs).get_coord("time")
        assert out.dtype == f"M8[{unit}]"
        assert out[0].astype("M8[us]") == coord[0]

    def test_labels_keep_their_unit(self):
        """Labels in milliseconds stay so where these hold the new step."""
        time = np.datetime64("2026-01-01", "ms") + np.arange(100) * 10
        out = dc.Patch(np.ones(100), {"time": time}, ("time",)).resample(time=0.02)
        assert out.get_array("time").tolist() == time[::2].tolist()
        assert out.get_coord("time").dtype == time.dtype

    def test_step_spread_over_a_long_record(self):
        """The step a long merge gives resamples to one int64 can hold."""
        step = (10**6 + Fraction(1, 2**52)) / 10**9
        start = dc.to_datetime64("2026-01-01")
        time = dc.get_coord(start=start, step=step, shape=(1000,))
        patch = dc.Patch(np.ones(1000), {"time": time}, ("time",))
        coord = patch.resample(time=999, samples=True).get_coord("time")
        assert np.isclose(float(coord.step_exact), 1 / 999, rtol=1e-15, atol=0)

    @pytest.mark.parametrize("period", (0.67, 0.999995, 1.0, 1.9))
    def test_one_sample(self, period):
        """Where one sample is left, it is at the first label. See #1917."""
        time = np.arange(1000) / 1000
        patch = dc.Patch(np.arange(1000.0), {"time": time}, ("time",))
        out = patch.resample(time=period)
        assert out.get_array("time").tolist() == [0]
        assert np.allclose(out.data, 499.5)

    @pytest.mark.parametrize(
        ("value", "samples"), ((2, False), (3, False), (0, False), (0, True))
    )
    @pytest.mark.parametrize("datetimes", (True, False))
    def test_no_sample_raises(self, value, samples, datetimes):
        """Neither twice the record nor zero leaves a sample to return."""
        patch = _at_rate(1000, 1000)
        if not datetimes:
            patch = patch.update_coords(time=np.arange(1000) / 1000)
        with pytest.raises(ParameterError, match=f"'time' to {value}: .* than zero"):
            patch.resample(time=value, samples=samples)


class TestDecimateHoles:
    """Filtered decimation must not filter across a coordinate hole."""

    def test_filtered_holes_raise(self, holed_patch):
        """More than one segment raises before filtering, naming the fixes."""
        with pytest.raises(CoordError, match=r"segments.*fill_gaps.*split_gaps"):
            holed_patch.decimate(time=2)

    def test_filtered_jitter_computes(self, jittered_patch, jittered_grid):
        """One list of labels is an irregular axis, computed on by its labels."""
        out = jittered_patch.decimate(time=2)
        # every second label is kept as recorded, not as the step's grid
        labels = jittered_patch.get_array("time")
        np.testing.assert_array_equal(out.get_array("time"), labels[::2])
        grid = jittered_grid.decimate(time=2)
        assert out.get_coord("time") != grid.get_coord("time")
        assert out.shape == grid.shape

    def test_stepless_runs(self, stepless_seam_patch):
        """Step-less labels are an irregular axis, which still decimates."""
        out = stepless_seam_patch.decimate(time=2)
        assert out.shape == (1, 60)

    def test_raw_striding_runs(self, holed_patch):
        """Striding without a filter still takes every nth sample."""
        out = holed_patch.decimate(time=2, filter_type=None)
        assert np.array_equal(out.data, holed_patch.data[:, ::2])


class TestShapeProcessors:
    """What Decimate, Interpolate and Resample guarantee beyond the framework."""

    def test_metadata_without_data(self, random_patch):
        """The new shapes and plans come from metadata alone."""
        meta = random_patch.drop_data()
        out, plan = dc.proc.Decimate(time=10).get_metadata(meta)
        assert out.shape == (300, 200) and plan["factor"] == 10
        out, plan = dc.proc.Resample(time=50, samples=True).get_metadata(meta)
        assert out.shape == (300, 50) and plan["num"] == 50
        assert plan["coord"] is None
        new = random_patch.get_array("distance")[:7] + 0.5
        out, plan = dc.proc.Interpolate(distance=new).get_metadata(meta)
        assert out.shape == (7, 2000) and plan["axis"] == 0

    def test_decimate_filter_type(self, random_patch):
        """The filter is scipy's of the type asked for."""
        out = random_patch.decimate(time=4, filter_type="fir")
        expected = sp_signal.decimate(random_patch.data, 4, ftype="fir", axis=1)
        assert np.array_equal(out.data, expected)

    def test_decimate_copy(self, random_patch):
        """Without copy, unfiltered decimation is a view of the data."""
        view = random_patch.decimate(time=4, filter_type=None, copy=False)
        assert np.shares_memory(view.data, random_patch.data)
        copied = random_patch.decimate(time=4, filter_type=None)
        assert not np.shares_memory(copied.data, random_patch.data)

    def test_decimate_factor_as_text(self, random_patch):
        """Unfiltered, the factor is any whole number int reads; filtered, scipy's."""
        out = random_patch.decimate(time="3", filter_type=None)
        assert out.equals(random_patch.decimate(time=3, filter_type=None))
        with pytest.raises(TypeError, match="cannot be interpreted as an integer"):
            random_patch.decimate(time="3")

    def test_decimate_whole_float_factor(self, random_patch):
        """Unfiltered, a whole float factor decimates as its integer does."""
        out = random_patch.decimate(time=2.0, filter_type=None)
        assert out.equals(random_patch.decimate(time=2, filter_type=None))

    @pytest.mark.parametrize("filter_type", [None, "iir"])
    @pytest.mark.parametrize("factor", [2.5, "2.5"])
    def test_decimate_fractional_factor_raises(self, random_patch, filter_type, factor):
        """A factor which is not a whole number is refused, not truncated."""
        with pytest.raises(ParameterError, match="whole number"):
            random_patch.decimate(time=factor, filter_type=filter_type)

    def test_interpolate_onto_text(self, random_patch):
        """Positions which are not numbers are scipy's to refuse."""
        with pytest.raises(ValueError, match="could not convert string"):
            random_patch.interpolate(time=["2017-09-18T00:00:01"])
        with pytest.raises(ValueError, match="object arrays"):
            random_patch.interpolate(time=np.array([None, 1], dtype=object))

    def test_decimate_keeps_int_dtype(self, random_patch):
        """Striding int data leaves them int."""
        ints = random_patch.new(data=np.ones(random_patch.shape, dtype=np.int16))
        assert ints.decimate(time=4, filter_type=None).dtype == np.int16

    def test_interpolate_kind(self, random_patch):
        """Nearest interpolation picks samples, coordinates riding along too."""
        dist = random_patch.get_array("distance")
        quality = (dist**2).astype(np.float64)
        patch = random_patch.update_coords(quality=("distance", quality))
        out = patch.interpolate(distance=dist[:-1] + 0.4, kind="nearest")
        assert np.array_equal(out.data, patch.data[:-1])
        assert np.array_equal(out.get_array("quality"), quality[:-1])

    def test_resample_window(self, random_patch):
        """The window is the one scipy applies to the spectrum."""
        out = random_patch.resample(time=0.008, window="hann")
        expected = sp_signal.resample(random_patch.data, 1000, axis=1, window="hann")
        assert np.array_equal(out.data, expected)

    def test_resample_interp_kind(self, random_patch):
        """A nearest interpolation picks among the Fourier-resampled samples."""
        out = random_patch.resample(time=np.timedelta64(7, "ms"), interp_kind="nearest")
        fourier = sp_signal.resample(random_patch.data, 1143, axis=1)
        assert np.isin(out.data[0], fourier[0]).all()

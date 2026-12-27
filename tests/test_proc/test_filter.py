"""Tests for filters."""

from __future__ import annotations

import re
import sys
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import ndimage, signal

import dascore as dc
from dascore.exceptions import (
    CoordDataError,
    CoordError,
    FilterValueError,
    ParameterError,
    UnitError,
)
from dascore.proc.filter import PassFilter, SlopeFilter
from dascore.units import Hz, convert_units, get_unit, m, percent, s
from dascore.utils.misc import broadcast_for_index
from dascore.utils.patch import get_dim_sampling_rate


class TestPassFilterChecks:
    """Test that bad filter checks raise appropriate errors."""

    @pytest.mark.parametrize("corners", (4.5, "4"))
    def test_corners_are_not_coerced(self, random_patch, corners):
        """A design remembered for 4 corners does not answer for what is not 4."""
        random_patch.pass_filter(corners=4, time=(1, 10))
        with pytest.raises(ValueError):
            random_patch.pass_filter(corners=corners, time=(1, 10))

    def test_corners_which_are_no_key(self, random_patch):
        """An order given as an array is still the order."""
        out = random_patch.pass_filter(corners=np.array(4), time=(1, 10))
        expected = random_patch.pass_filter(corners=4, time=(1, 10))
        assert np.allclose(out.data, expected.data)

    def test_design_is_not_shared(self, random_patch):
        """Each call gets its own filter, whatever a caller does to one."""
        first = PassFilter(time=(1, 10)).get_metadata(random_patch)[1]["sos"]
        first[:] = 0
        again = PassFilter(time=(1, 10)).get_metadata(random_patch)[1]["sos"]
        assert again.any()

    def test_no_kwargs_raises(self, random_patch):
        """Ensure ValueError is raised with no dim parameters."""
        with pytest.raises(FilterValueError):
            _ = random_patch.pass_filter()

    def test_wrong_kwarg_length_raises(self, random_patch):
        """Only len two sequence is allowed."""
        with pytest.raises(FilterValueError, match="length two sequence"):
            _ = random_patch.pass_filter(time=[1])
        with pytest.raises(FilterValueError, match="length two sequence"):
            _ = random_patch.pass_filter(time=[1, 3, 3])

    def test_scalar_kwarg_raises(self, random_patch):
        """A non-sequence filter value should get the same clear error."""
        with pytest.raises(FilterValueError, match="length two sequence"):
            _ = random_patch.pass_filter(time=10)

    def test_all_null_kwarg_raises(self, random_patch):
        """There must be one Non-null kwarg."""
        with pytest.raises(FilterValueError, match="at least one filter"):
            _ = random_patch.pass_filter(time=[None, np.nan])

    def test_unordered_params(self, random_patch):
        """Ensure a low parameter greater than a high parameter raises."""
        with pytest.raises(FilterValueError):
            _ = random_patch.pass_filter(time=[10, 1])

    def test_bad_low_param(self, random_patch):
        """Ensure a low parameter above nyquist raises."""
        with pytest.raises(FilterValueError, match="possible filter bounds"):
            _ = random_patch.pass_filter(time=[1000, None])

    def test_bad_high_param(self, random_patch):
        """Ensure a high parameter above nyquist raises."""
        with pytest.raises(FilterValueError, match="possible filter bounds"):
            _ = random_patch.pass_filter(distance=[None, 10])

    def test_filt_param_less_than_0(self, random_patch):
        """Ensure a high parameter above nyquist raises."""
        with pytest.raises(FilterValueError, match="possible filter bounds"):
            _ = random_patch.pass_filter(distance=[None, -10])

    @pytest.mark.parametrize("dim, unit", [("time", "Hz"), ("distance", "1/m")])
    @pytest.mark.parametrize("quantity", [False, True])
    def test_band_edges(self, random_patch, dim, unit, quantity):
        """Zero and the Nyquist frequency are no limits; those between are."""
        patch = random_patch.set_units(time="s", distance="m")
        unit = dc.get_quantity(unit) if quantity else 1
        nyquist = 0.5 / dc.to_float(patch.get_coord(dim).step)
        low, high = nyquist * 0.01, nyquist * 0.99
        match = f"above 0 and below {nyquist}"
        for bad in (0, nyquist):
            for limits in ((bad, None), (None, bad), (bad, bad), (low, bad)):
                limits = [x if x is None else x * unit for x in limits]
                with pytest.raises(FilterValueError, match=match):
                    patch.pass_filter(**{dim: limits})
        for limits in ((low, ...), (None, high), (low, high)):
            limits = [x * unit if isinstance(x, float) else x for x in limits]
            out = patch.pass_filter(**{dim: limits}, corners=1)
            assert np.isfinite(out.data).all()

    def test_period_at_nyquist(self, random_patch):
        """A period of two samples is the Nyquist frequency."""
        patch = random_patch.set_units(time="s")
        period = 2 * dc.to_float(patch.get_coord("time").step) * dc.get_quantity("s")
        with pytest.raises(FilterValueError, match="above 0 and below"):
            patch.pass_filter(time=(period, None))

    def test_bad_units_error(self, random_patch):
        """Ensure incompatible units raise an Error."""
        m = dc.units.get_quantity("m")
        with pytest.raises(UnitError):
            random_patch.pass_filter(time=(1 * m, 10 * m))

    def test_units_dont_match(self, random_patch):
        """Tests for Units matching."""
        sec = dc.get_quantity("s")
        m = dc.get_quantity("m")
        filt = (1 * m, 10 * sec)
        match = "Units must match"
        with pytest.raises(UnitError, match=match):
            random_patch.pass_filter(time=filt)

    def test_high_time_raises(self, random_patch):
        """Ensure too high freq band in time axis raises."""
        nyquist = 0.5 / (random_patch.coords["time"].step / dc.to_timedelta64(1))
        hz = dc.get_quantity("Hz")
        filt = (1 * hz, nyquist * 1.1 * hz)
        match = "possible filter bounds are"
        with pytest.raises(FilterValueError, match=match):
            random_patch.pass_filter(time=filt)


class TestPassFilter:
    """Simple tests to make sure filter logic runs."""

    @staticmethod
    def _get_float32_patch(random_patch):
        """Return a patch with float32 data for dtype regression tests."""
        return random_patch.new(data=random_patch.data.astype(np.float32))

    def test_time_bandpass_runs(self, random_patch):
        """Ensure filtering along time_axis works."""
        out = random_patch.pass_filter(time=(10, 100))
        assert isinstance(out, dc.Patch)
        assert not np.any(pd.isnull(out.data))

    def test_time_lowpass_runs(self, random_patch):
        """Ensure stopfilter on time works."""
        out = random_patch.pass_filter(time=(None, 100.22))
        assert isinstance(out, dc.Patch)
        assert not np.any(pd.isnull(out.data))

    def test_time_highpass_runs(self, random_patch):
        """Ensure a highpass on time runs."""
        out = random_patch.pass_filter(time=(10.2, None))
        assert isinstance(out, dc.Patch)
        assert not np.any(pd.isnull(out.data))

    def test_apply_distance_filter(self, random_patch):
        """Apply bandpass along distance dimension."""
        out = random_patch.pass_filter(distance=(0.1, 0.2))
        assert isinstance(out, dc.Patch)
        assert not np.any(pd.isnull(out.data))

    def test_uneven_sampling_raises(self, wacky_dim_patch):
        """A nice error message should be raised if the samples aren't even."""
        match = r"is not evenly sampled.*no step\. Use Patch\.snap_coords"
        with pytest.raises(CoordDataError, match=match) as error:
            wacky_dim_patch.pass_filter(time=(10, 100))
        assert "fill_gaps" not in str(error.value)  # one list has no gaps

    def test_specify_units_simple(self, random_patch):
        """Ensure units can be specified in patch arguments."""
        hz = dc.units.get_quantity("Hz")
        out1 = random_patch.pass_filter(time=(1 * hz, 10 * hz))
        out2 = random_patch.pass_filter(time=(1, 10))
        assert out1.equals(out2)

    def test_specify_units_inverse(self, random_patch):
        """Passing 1/Hz (eg seconds) should also work."""
        s = dc.units.get_quantity("s")
        out1 = random_patch.pass_filter(time=(1 * s, 10 * s))
        out2 = random_patch.pass_filter(time=(0.1, 1))
        assert out1.equals(out2)

    def test_misc_units(self, random_patch):
        """Catchall for other unit tests."""
        patch = random_patch
        m, ft = dc.units.get_unit("m"), dc.units.get_unit("ft")
        hz = dc.units.get_unit("Hz")
        # Filter from 1 Hz to 10 Hz in time dimension
        patch.pass_filter(time=(1 * hz, 10 * hz))
        # Filter wavelengths 50m to 100m
        patch.pass_filter(distance=(50 * m, 100 * m))
        # keep wavelengths of 200 ft and longer
        patch.pass_filter(distance=(200 * ft, None))

    def test_one_sided_period_matches_frequency(self, random_patch):
        """
        A one-sided period bound equals the frequency filter it describes:
        periods up to 1 s is a 1 Hz highpass, periods from 1 s a 1 Hz lowpass.
        """
        s, hz = dc.units.get_unit("s"), dc.units.get_unit("Hz")
        patch = random_patch
        assert patch.pass_filter(time=(None, 1 * s)).equals(
            patch.pass_filter(time=(1 * hz, None))
        )
        assert patch.pass_filter(time=(1 * s, ...)).equals(
            patch.pass_filter(time=(..., 1 * hz))
        )

    def test_one_unit_raises(self, random_patch):
        """When only one unit is specified it should raise."""
        match = "Both inputs must be "
        s = dc.units.get_quantity("1")
        with pytest.raises(UnitError, match=match):
            random_patch.pass_filter(time=(1 * s, 10 * s))

    def test_ellipses(self, random_patch):
        """Ellipses should work for filtering."""
        p = random_patch
        p.pass_filter(time=(..., 20))
        assert p.pass_filter(time=(None, 20)) == p.pass_filter(time=(..., 20))
        assert p.pass_filter(time=(10, None)) == p.pass_filter(time=(10, ...))

    def test_non_zero_phase(self, random_patch):
        """Ensure non-zero-phase filter logic runs."""
        out = random_patch.pass_filter(time=(..., 20), zerophase=False)
        assert isinstance(out, dc.Patch)

    def test_float32_dtype_preserved_zero_phase(self, random_patch):
        """Ensure zero-phase pass_filter preserves float32 payloads."""
        patch = self._get_float32_patch(random_patch)
        out = patch.pass_filter(time=(None, 20), zerophase=True)
        assert isinstance(out, dc.Patch)
        assert out.shape == patch.shape
        assert out.data.dtype == np.float32
        assert not np.any(pd.isnull(out.data))

    def test_float32_dtype_preserved_single_pass(self, random_patch):
        """Ensure single-pass pass_filter preserves float32 payloads."""
        patch = self._get_float32_patch(random_patch)
        out = patch.pass_filter(time=(None, 20), zerophase=False)
        assert isinstance(out, dc.Patch)
        assert out.shape == patch.shape
        assert out.data.dtype == np.float32
        assert not np.any(pd.isnull(out.data))

    def test_float32_low_corner(self, random_patch):
        """Single precision data are filtered with double sections, then cast."""
        patch = self._get_float32_patch(random_patch)
        out = patch.pass_filter(time=(0.05, None))
        double = patch.new(data=np.asarray(patch.data, np.float64))
        expected = double.pass_filter(time=(0.05, None)).data.astype(np.float32)
        assert out.dtype == np.float32
        assert np.allclose(out.data, expected, rtol=1e-6, atol=1e-7)

    def test_float32_on_another_backend(self, random_patch):
        """Float32 data stay float32 on another backend too, as stated."""
        xp = pytest.importorskip("array_api_strict")
        data = xp.asarray(np.asarray(random_patch.data, dtype=np.float32))
        out = random_patch.new(data=data).pass_filter(time=(None, 20))
        assert out.dtype == xp.float32


class TestPassFilterPeriodBand:
    """Period bounds keep the same band whether one- or two-sided (s07-F1)."""

    dt = 0.1  # sample spacing in seconds
    short_period = 2.0
    long_period = 20.0

    def _amplitude(self, trace, period):
        """Return the amplitude of the given period in the trace's interior."""
        time = np.arange(len(trace)) * self.dt
        sl = slice(len(trace) // 4, 3 * len(trace) // 4)
        phase = 2 * np.pi * time[sl] / period
        cos_amp = 2 * np.mean(trace[sl] * np.cos(phase))
        sin_amp = 2 * np.mean(trace[sl] * np.sin(phase))
        return np.hypot(cos_amp, sin_amp)

    @pytest.fixture(scope="class")
    def two_period_patch(self):
        """A patch holding equal sinusoids of 2 s and 20 s period."""
        time = np.arange(4000) * self.dt
        trace = np.sin(2 * np.pi * time / self.short_period) + np.sin(
            2 * np.pi * time / self.long_period
        )
        patch = dc.Patch(
            data=np.stack([trace, trace]),
            coords={"distance": np.arange(2.0), "time": time},
            dims=("distance", "time"),
        )
        return patch.set_units(time="s", distance="m")

    @pytest.mark.parametrize(
        "bounds, kept, removed",
        [
            ((1 * s, 10 * s), short_period, long_period),
            ((None, 10 * s), short_period, long_period),
            ((10 * s, None), long_period, short_period),
        ],
    )
    def test_period_band_kept(self, two_period_patch, bounds, kept, removed):
        """Only periods inside the requested band survive the filter."""
        trace = two_period_patch.pass_filter(time=bounds).data[0]
        assert self._amplitude(trace, kept) > 0.9
        assert self._amplitude(trace, removed) < 0.1


class TestSobelFilter:
    """Tests for the Sobel filter."""

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"dim": "time", "mode": "not_a_mode"},
            {"dim": "time", "mode": 0.0},
            {"dim": "time", "mode": ["reflect"]},
            {"dim": -1},
            {"dim": None, "mode": "constant"},
            {"dim": "distance", "mode": "constant", "cval": None},
        ],
    )
    def test_bad_arguments_raise(self, random_patch, kwargs):
        """A dim, mode, or cval of the wrong kind or value is refused."""
        with pytest.raises(FilterValueError, match="sobel_filter"):
            random_patch.sobel_filter(**kwargs)

    def test_default_output(self, random_patch):
        """The defaults return a patch of finite values."""
        out = random_patch.sobel_filter(dim="time")
        assert isinstance(out, dc.Patch)
        assert not np.any(pd.isnull(out.data))

    def test_holes_raise(self, holed_patch):
        """More than one segment raises, naming the fixes."""
        with pytest.raises(CoordError, match=r"segments.*fill_gaps.*split_gaps"):
            holed_patch.sobel_filter("time")
        # the kernel also smooths along time when filtering distance
        with pytest.raises(CoordError, match="segments"):
            holed_patch.sobel_filter("distance")

    def test_jitter_filters(self, jittered_patch):
        """One list of jittered labels is filtered, not refused, as labels are."""
        out = jittered_patch.sobel_filter("time")
        assert out.get_coord("time") == jittered_patch.get_coord("time")
        expected = ndimage.sobel(jittered_patch.data, axis=1, mode="reflect")
        np.testing.assert_allclose(out.data, expected)

    def test_stepless_runs(self, stepless_seam_patch):
        """Step-less labels are an irregular axis, which still filters."""
        out = stepless_seam_patch.sobel_filter("time")
        assert out.shape == stepless_seam_patch.shape


@pytest.mark.parametrize("name", ["median_filter", "notch_filter", "savgol_filter"])
def test_filters_validate_their_dims(random_patch, name):
    """Each filter routes its dimension arguments through the shared check.

    pass_filter has its own check and its own error (TestPassFilterChecks),
    so it cannot stand in for these three.
    """
    kwargs = {"savgol_filter": {"polyorder": 2}, "notch_filter": {"q": 30}}
    with pytest.raises(ParameterError, match="You must"):
        getattr(random_patch, name)(**kwargs.get(name, {}))


class TestMedianFilter:
    """Simple tests on median filter."""

    def test_median_filter_time(self):
        """Test median filter in time dimension."""
        # A median filter costs the window size times the sample count, so a
        # small patch says the same thing much sooner.
        patch = dc.get_example_patch("random_das", shape=(30, 200))
        out = patch.median_filter(time=0.5)
        assert isinstance(out, dc.Patch)
        assert not np.any(pd.isnull(out.data))

    def test_median_filter_time_distance(self):
        """Apply default values."""
        patch = dc.get_example_patch("random_das", shape=(30, 200))
        out = patch.median_filter(time=0.05, distance=2)
        assert isinstance(out, dc.Patch)
        assert not np.any(pd.isnull(out.data))

    def test_median_filter_ones(self, random_patch):
        """Apply default values."""
        out = random_patch.median_filter(time=1, distance=1, samples=True)
        assert out == random_patch

    def test_mode_matches_scipy(self, random_patch):
        """The edge mode is scipy's."""
        out = random_patch.median_filter(time=3, samples=True, mode="wrap")
        size = [1, 1]
        size[random_patch.get_axis("time")] = 3
        expected = ndimage.median_filter(random_patch.data, size=size, mode="wrap")
        assert np.allclose(out.data, expected)


class TestNotchFilter:
    """Tests for the notch filter."""

    def test_notch_filter_time(self, random_patch):
        """Test the notch filter along the time dimension."""
        filtered_patch = random_patch.notch_filter(time=60, q=30)
        assert isinstance(filtered_patch, dc.Patch)
        assert not np.any(np.isnan(filtered_patch.data))

    def test_notch_filter_distance(self, random_patch):
        """Test the notch filter along the distance dimension."""
        filtered_patch = random_patch.notch_filter(distance=0.2, q=20)
        assert isinstance(filtered_patch, dc.Patch)
        assert not np.any(np.isnan(filtered_patch.data))

    def test_notch_filter_time_distance(self, random_patch):
        """Test the notch filter along the time and distance dimension."""
        filtered_patch = random_patch.notch_filter(distance=0.25, time=12, q=40)
        assert isinstance(filtered_patch, dc.Patch)
        assert not np.any(np.isnan(filtered_patch.data))

    def test_notch_filter_high_frequency_error(self, random_patch):
        """Test notch filter raises error for frequency beyond Nyquist."""
        sr = get_dim_sampling_rate(random_patch, "time")
        nyquist = 0.5 * sr
        too_high_freq = nyquist + 1
        msg = f"possible filter values are in [0, {nyquist}] you passed {too_high_freq}"
        with pytest.raises(FilterValueError, match=re.escape(msg)):
            random_patch.notch_filter(time=too_high_freq, q=30)

    def test_notch_filter_time_units(self, random_patch):
        """Test notch filter with time dimension and frequency in Hz."""
        filtered_patch = random_patch.notch_filter(time=60 * Hz, q=40)
        assert isinstance(filtered_patch, dc.Patch)
        assert not np.any(np.isnan(filtered_patch.data))

    def test_notch_filter_distance_units(self, random_patch):
        """Test notch filter with distance dimension in meters."""
        filtered_patch = random_patch.notch_filter(distance=0.4 * 1 / m, q=25)
        assert isinstance(filtered_patch, dc.Patch)
        assert not np.any(np.isnan(filtered_patch.data))

    @pytest.mark.parametrize(
        "value",
        (5 * dc.units.m, dc.get_quantity("20%"), dc.get_quantity("0.2")),
        ids=("metres", "percent", "dimensionless"),
    )
    def test_unitless_coord_with_quantity_raises(self, random_patch, value):
        """
        A quantity needs a coordinate with units to be interpreted.

        Dimensionless quantities are rejected too: `20 %` previously
        slipped through and was read as 0.2 Hz.
        """
        patch = random_patch.set_units(distance=None)
        with pytest.raises(UnitError, match="has no units"):
            patch.notch_filter(distance=value, q=30)

    def test_q_matches_scipy(self, random_patch):
        """The quality factor is scipy's."""
        sr = get_dim_sampling_rate(random_patch, "time")
        b, a = signal.iirnotch(60, Q=5, fs=sr)
        axis = random_patch.get_axis("time")
        expected = signal.filtfilt(b, a, random_patch.data, axis=axis)
        out = random_patch.notch_filter(time=60, q=5)
        assert np.allclose(out.data, expected)


class TestSingleIIR:
    """Single data are filtered with double coefficients, then given back single."""

    @pytest.fixture(scope="class")
    def noise(self):
        """Return 20 s of noise sampled at 1 kHz."""
        n = 20_000
        time = np.datetime64("2024-01-01") + np.arange(n) * np.timedelta64(1, "ms")
        data = np.random.default_rng(3).normal(size=(2, n))
        coords = {"distance": [0.0, 1.0], "time": time}
        return dc.Patch(data=data, coords=coords, dims=("distance", "time"))

    @pytest.mark.parametrize(
        ("call", "dtype"),
        [
            (lambda p: p.notch_filter(time=0.5, q=30), "float32"),
            (lambda p: p.pass_filter(time=(None, 0.1)), ">f4"),
            (lambda p: p.pass_filter(time=(None, 0.1)), "complex64"),
        ],
    )
    def test_close_to_double(self, noise, call, dtype):
        """A low frequency, where single coefficients fail, matches double."""
        single = noise.new(data=noise.data.astype(dtype))
        out = call(single)
        double = np.promote_types(dtype, np.float64)
        expected = call(single.new(data=single.data.astype(double)))
        assert out.dtype == np.dtype(dtype).newbyteorder("=")
        scale = np.abs(expected.data).max()
        np.testing.assert_allclose(out.data, expected.data, atol=1e-5 * scale)


class TestWholeNumbers:
    """Whole numbers are filtered as the same numbers in double."""

    @pytest.mark.parametrize("dtype", ("int8", "int16", "int64", "uint16"))
    @pytest.mark.parametrize(
        "call",
        [lambda p: p.pass_filter(time=(1, 10)), lambda p: p.notch_filter(time=20, q=3)],
        ids=("pass", "notch"),
    )
    def test_wave_which_fills_its_type(self, call, dtype):
        """The ends are padded without wrapping around, see #1914."""
        info = np.iinfo(dtype)
        ends = 0.9 * info.min, 0.9 * info.max
        data = np.interp(np.cos(np.arange(400) / 8), (-1, 1), ends).astype(dtype)
        patch = dc.Patch(data, {"time": np.arange(400) / 100}, ("time",))
        expected = call(patch.new(data=data.astype(np.float64)))
        out = call(patch)
        assert out.dtype == np.float64
        assert np.array_equal(out.data, expected.data)

    # One dimension, two at once, and an edge value which is no whole number.
    _smoothers = pytest.mark.parametrize(
        "call",
        [
            lambda p: p.gaussian_filter(time=1.5, samples=True),
            lambda p: p.gaussian_filter(time=1, distance=2, samples=True),
            lambda p: p.gaussian_filter(
                time=1, samples=True, mode="constant", cval=1.5
            ),
            lambda p: p.sobel_filter("time"),
            lambda p: p.sobel_filter("distance", mode="constant", cval=1.5),
        ],
        ids=("gauss", "gauss_both", "gauss_cval", "sobel", "sobel_cval"),
    )

    @staticmethod
    def _jumps(dtype):
        """A patch of ones and twos beside a jump across the whole dtype."""
        data = np.random.default_rng(0).integers(0, 3, (12, 40)).astype(dtype)
        if np.dtype(dtype).kind in "iu":
            info = np.iinfo(dtype)
            data[:6, :20], data[:6, 20:] = info.min, info.max
        coords = {"distance": np.arange(12), "time": np.arange(40) / 100}
        return dc.Patch(data, coords, ("distance", "time"))

    @_smoothers
    @pytest.mark.parametrize(
        "dtype", ("int8", "int16", "uint16", "int64", ">i4", "bool")
    )
    def test_fractions_and_jumps_are_kept(self, call, dtype):
        """Neither a fraction nor a gradient is cut to the data's dtype."""
        patch = self._jumps(dtype)
        expected = call(patch.new(data=patch.data.astype(np.float64)))
        out = call(patch)
        assert out.dtype == out.data.dtype == np.float64
        assert np.array_equal(out.data, expected.data)

    @_smoothers
    @pytest.mark.parametrize("dtype", ("float32", "float64", "complex64"))
    def test_floats_keep_their_dtype(self, call, dtype):
        """Floats and complex data are filtered in the dtype they have."""
        out = call(self._jumps(dtype))
        assert out.dtype == out.data.dtype == np.dtype(dtype)

    @_smoothers
    def test_whole_numbers_in_files_and_windows(self, call, tmp_path):
        """Patches of a stored spool, and the windows of one, state floats."""
        patch = self._jumps("int16")
        patch.io.write(tmp_path / "whole.h5", "dasdae")
        for piece in dc.spool(tmp_path).update().chunk(time=0.2):
            expected = call(piece.new(data=piece.data.astype(np.float64)))
            out = call(piece)
            assert out.dtype == out.data.dtype == np.float64
            assert np.array_equal(out.data, expected.data)
        double = patch.new(data=patch.data.astype(np.float64))
        out, expected = (call(x.window(time=20, samples=True)) for x in (patch, double))
        assert out.dtype == out.data.dtype == np.float64
        assert np.array_equal(out.data, expected.data, equal_nan=True)

    @_smoothers
    @pytest.mark.parametrize("dtype", ("int16", "float32"))
    def test_data_which_only_convert_to_an_array(self, call, dtype):
        """Data which are an array by NumPy's protocol alone are filtered too."""
        patch = self._jumps(dtype)
        coord = dc.get_coord(data=patch.data)
        assert not hasattr(coord, "astype")
        out, expected = call(patch.new(data=coord)), call(patch)
        assert out.dtype == out.data.dtype == expected.dtype
        assert np.array_equal(out.data, expected.data)


class TestSavgolFilter:
    """Simple tests on Savgol filter."""

    def test_savgol_filter_time(self):
        """Test savgol filter in time dimension."""
        # time=0.5 rather than 5 with the smaller patch: the window is a
        # count of samples, and 5 seconds of it no longer fits.
        patch = dc.get_example_patch("random_das", shape=(30, 200))
        out = patch.savgol_filter(polyorder=2, time=0.5)
        assert isinstance(out, dc.Patch)
        assert not np.any(pd.isnull(out.data))

    def test_savgol_samples(self, random_patch):
        """Test using samples parameter."""
        out = random_patch.savgol_filter(polyorder=2, distance=5, samples=True)
        assert out != random_patch

    def test_savgol_smoothing(self, random_patch):
        """Test smoothing in one dimension."""
        new_array = np.array(random_patch.data)
        midpoint = new_array.shape[0] // 2
        new_array[:midpoint] = 1
        new_array[midpoint:] = 0
        new_patch = random_patch.new(data=new_array)
        dim = new_patch.dims[0]
        out = new_patch.savgol_filter(polyorder=2, samples=True, **{dim: 5})
        assert np.allclose(out.data[:5], 1)
        assert np.allclose(out.data[-5:], 0)
        middle = out.data[midpoint - 10 : midpoint + 10]
        assert np.any((middle < 1) & (middle > 0))

    def test_savgol_filter_multiple_dims(self, event_patch_2):
        """Ensure multiple dimensions can be filtered."""
        out = event_patch_2.savgol_filter(distance=10, time=0.001, polyorder=4)
        assert out.shape == event_patch_2.shape
        assert not np.allclose(out.data, event_patch_2.data)

    def test_each_dim_filtered_in_turn(self, random_patch):
        """
        Each pass filters the last one's output, not the original data.

        Every pass used to filter patch.data, so only the last keyword's
        axis survived: the two dimension call equaled the last keyword's
        alone, and swapping the keywords changed the answer.
        """
        kwargs = {"samples": True, "polyorder": 2}
        out = random_patch.savgol_filter(time=5, distance=7, **kwargs)
        chained = random_patch.savgol_filter(time=5, **kwargs).savgol_filter(
            distance=7, **kwargs
        )
        swapped = random_patch.savgol_filter(distance=7, time=5, **kwargs)
        last_keyword = random_patch.savgol_filter(distance=7, **kwargs)
        assert np.allclose(out.data, chained.data)
        assert np.allclose(out.data, swapped.data)
        assert not np.allclose(out.data, last_keyword.data)

    def test_window_matches_scipy(self, random_patch):
        """The window length in samples is scipy's."""
        out = random_patch.savgol_filter(polyorder=2, time=7, samples=True)
        axis = random_patch.get_axis("time")
        expected = signal.savgol_filter(random_patch.data, 7, 2, axis=axis)
        assert np.allclose(out.data, expected)

    def test_float32_ends_fit_in_double(self, random_patch):
        """Single precision ends are fit as double ones, then rounded."""
        patch = random_patch.new(data=random_patch.data.astype(np.float32))
        out = patch.savgol_filter(polyorder=8, time=51, samples=True)
        axis = patch.get_axis("time")
        double = np.asarray(patch.data, dtype=np.float64)
        expected = signal.savgol_filter(double, 51, 8, axis=axis)
        assert out.dtype == np.float32
        assert np.allclose(out.data, expected.astype(np.float32))

    def test_timedelta_data(self, random_patch):
        """Durations are filtered as scipy's floats."""
        data = (random_patch.data * 1e9).astype("timedelta64[ns]")
        out = random_patch.new(data=data).savgol_filter(2, time=7, samples=True)
        assert out.dtype == np.float64


class TestGaussianFilter:
    """Test the Gaussian Filter."""

    @pytest.mark.parametrize("samples", [True, False])
    def test_fractional_sigma_is_not_rounded(self, random_patch, samples):
        """A sigma between whole samples is applied as given."""
        step = dc.to_float(random_patch.get_coord("time").step)
        value = 1.5 if samples else 1.5 * step
        out = random_patch.gaussian_filter(time=value, samples=samples)
        sigma = [0.0] * random_patch.ndim
        sigma[random_patch.get_axis("time")] = 1.5
        assert np.allclose(out.data, ndimage.gaussian_filter(random_patch.data, sigma))

    def test_descending_coord_in_samples(self, random_patch):
        """A sample sigma on a reversed coordinate is applied as given."""
        patch = random_patch.flip("time")
        sigma = [0.0] * patch.ndim
        sigma[patch.get_axis("time")] = 1.5
        out = patch.gaussian_filter(time=1.5, samples=True)
        assert np.allclose(out.data, ndimage.gaussian_filter(patch.data, sigma))

    def test_duration_sigma_keeps_its_units(self, random_patch):
        """A timedelta is a duration even with samples=True."""
        step = random_patch.get_coord("time").step
        expected = random_patch.gaussian_filter(time=1.5, samples=True)
        out = random_patch.gaussian_filter(time=step * 3 / 2, samples=True)
        assert np.allclose(out.data, expected.data)

    def test_percent_sigma(self, random_patch):
        """A percent sigma is a fraction of the coordinate's range."""
        coord = random_patch.get_coord("time")
        samples = 0.01 * dc.to_float(coord.coord_range(extend=False))
        samples /= dc.to_float(coord.step)
        expected = random_patch.gaussian_filter(time=samples, samples=True)
        out = random_patch.gaussian_filter(time=1 * percent)
        assert np.allclose(out.data, expected.data)

    def test_quantity_sigma_keeps_its_units(self, random_patch):
        """A sigma with units is converted even when samples=True."""
        step = dc.to_float(random_patch.get_coord("time").step)
        expected = random_patch.gaussian_filter(time=1.5, samples=True)
        out = random_patch.gaussian_filter(time=1.5 * step * s, samples=True)
        assert np.allclose(out.data, expected.data)

    @pytest.mark.parametrize(
        "kwargs",
        [dict(time=-1, samples=True), dict(time=-0.5), dict(time=np.nan)],
    )
    def test_bad_sigma_raises(self, random_patch, kwargs):
        """A negative or non-finite sigma is refused rather than misread."""
        with pytest.raises(ParameterError, match="non-negative sigma"):
            random_patch.gaussian_filter(**kwargs)

    def test_sigma_far_from_the_origin(self):
        """A fractional sigma survives a coordinate far from zero."""
        coord = dc.get_coord(start=1e16, step=2.0, shape=(10,))
        data = np.random.default_rng(0).random((10, 50))
        coords = {"distance": coord, "time": np.arange(50) * 0.1}
        patch = dc.Patch(data=data, dims=("distance", "time"), coords=coords)
        out = patch.gaussian_filter(distance=3)
        assert np.allclose(out.data, ndimage.gaussian_filter(data, (1.5, 0)))

    def test_filter_time(self, event_patch_2):
        """Test for simple filter along the time axis."""
        out = event_patch_2.gaussian_filter(time=0.001)
        assert isinstance(out, dc.Patch)
        assert out.shape == event_patch_2.shape

    def test_filter_distance(self, event_patch_2):
        """Ensure filter can be applied along distance axis with samples."""
        out = event_patch_2.gaussian_filter(distance=5, samples=True)
        assert isinstance(out, dc.Patch)
        assert out.shape == event_patch_2.shape

    def test_filter_time_distance(self, event_patch_2):
        """Ensure both time and distance can be filtered."""
        out = event_patch_2.gaussian_filter(time=5, distance=5, samples=True)
        assert isinstance(out, dc.Patch)
        assert out.shape == event_patch_2.shape

    def test_truncate_matches_scipy(self, random_patch):
        """The kernel is truncated where scipy truncates it."""
        out = random_patch.gaussian_filter(time=2, samples=True, truncate=1.0)
        axis = random_patch.get_axis("time")
        data = random_patch.data
        expected = ndimage.gaussian_filter1d(data, 2, axis=axis, truncate=1.0)
        assert np.allclose(out.data, expected)


class TestSlopeFilter:
    """Test suite for slope filter."""

    def get_slope_array(self, patch, dims=("ft_time", "ft_distance")):
        """Get an array of slopes values for the patch ."""
        dim1, dim2 = dims
        dims = patch.dims
        ndims = patch.ndim
        coord1 = patch.get_array(dim1)
        coord2 = patch.get_array(dim2) + sys.float_info.epsilon
        # Need to add appropriate blank dims to keep overall shape of patch.
        ax1, ax2 = dims.index(dim1), dims.index(dim2)
        shape_1 = broadcast_for_index(ndims, ax1, value=slice(None), fill=None)
        shape_2 = broadcast_for_index(ndims, ax2, value=slice(None), fill=None)
        # Then just allow broadcasting to do its magic
        return coord1[shape_1] / coord2[shape_2]

    @pytest.fixture
    def example_patch(self, event_patch_1):
        """Return the example patch ready for slope filter."""
        out = (
            event_patch_1.taper(time=0.05)
            .pass_filter(time=(1, 500))
            .set_units(time="s", distance="m")
        )
        return out

    def test_basic(self, example_patch):
        """Ensure the basic filter works."""
        filt = [2e3, 2.2e3, 8e3, 2e4]
        filtered_patch = example_patch.slope_filter(filt=filt)
        assert isinstance(filtered_patch, dc.Patch)
        assert filtered_patch.shape == example_patch.shape
        assert not np.array_equal(filtered_patch.data, example_patch.data)

    def test_associated_coords_kept(self, example_patch):
        """The round trip through the fk domain keeps coords. See #1041."""
        depth = example_patch.get_array("distance") * 2.0
        patch = example_patch.update_coords(depth=("distance", depth))
        out = patch.slope_filter(filt=[2e3, 2.2e3, 8e3, 2e4])
        assert np.allclose(out.get_array("depth"), depth)

    def test_attenuated_slopes(self, event_patch_1):
        """Ensure attenuated slopes are much lower in absolute values."""
        # For some reason when padding isn't performed the attenuation can
        # be slightly off, need to look into those.
        example_patch = event_patch_1.pad(time="fft", distance="fft")
        filt = [2e3, 2.2e3, 8e3, 2e4]
        filtered_patch = example_patch.slope_filter(filt=filt)
        dft_unfiltered = example_patch.dft(("time", "distance"))
        dft_filtered = filtered_patch.dft(("time", "distance"))
        dft_ft_filtered = dft_filtered.slope_filter(filt=filt)
        # Get slope values
        slope = np.abs(self.get_slope_array(dft_filtered))
        # Get values that should be zeroed by filter.
        in_attenuated_range = (slope <= filt[0]) | (slope >= filt[3])
        # Ensure the patch filtered in ft domain is nearly 0
        assert np.allclose(dft_ft_filtered.data[in_attenuated_range], 0)
        assert np.allclose(dft_filtered.data[in_attenuated_range], 0)
        # compare filtered vs unfiltered absolute values
        unfilt = np.abs(dft_unfiltered.data[in_attenuated_range].flatten())
        filt = np.abs(dft_filtered.data[in_attenuated_range].flatten())
        assert np.all(filt < unfilt)

    def test_directional_filter(self, example_patch):
        """Ensure directional logic runs."""
        filtered_patch = example_patch.slope_filter(
            filt=[2e3, 2.2e3, 8e3, 2e4], directional=True
        )

        assert isinstance(filtered_patch, dc.Patch)

    def test_invert_filter(self, example_patch):
        """Ensure  the  slope filter can be inverted."""
        filtered_patch = example_patch.slope_filter(
            filt=[2e3, 2.2e3, 8e3, 2e4], invert=True
        )
        assert isinstance(filtered_patch, dc.Patch)

    def test_notch_removed(self, example_patch):
        """Ensure the removed notch parameter is rejected."""
        with pytest.raises(TypeError, match="notch"):
            example_patch.slope_filter(filt=[2e3, 2.2e3, 8e3, 2e4], notch=True)

    def test_different_params_not_equal(self, example_patch):
        """Ensure filter is sensitive to different parameters."""
        filtered_patch1 = example_patch.slope_filter(filt=[1e3, 1.5e3, 5e3, 1e4])
        filtered_patch2 = example_patch.slope_filter(filt=[2e3, 2.2e3, 8e3, 2e4])
        assert not np.array_equal(filtered_patch1.data, filtered_patch2.data)

    def test_fk_input_patch(self, example_patch):
        """Ensure an input fk patch is returned in the fk domain."""
        fk_patch = example_patch.dft(dim=("time", "distance"), real="time")
        out = fk_patch.slope_filter(filt=[1e3, 1.5e3, 5e3, 1e4])
        # Ensure the output is still in the fk domain
        dims = set(out.dims)
        assert "ft_time" in dims
        assert "ft_distance" in dims

    @pytest.mark.parametrize("dim", ["shot", "time"])
    def test_transformed_dimension_stays(self, dim):
        """What was transformed before the call stays, and complex. See #1943."""
        coords = {"shot": np.arange(3), "distance": np.arange(8), "time": range(20)}
        data = np.random.default_rng(0).random((3, 8, 20))
        patch = dc.Patch(data, coords, tuple(coords))
        filt = [0.1, 0.2, 3, 4]
        out = patch.dft(dim).slope_filter(filt=filt)
        expected = patch.slope_filter(filt=filt).dft(dim)
        assert out.dims == expected.dims
        assert np.allclose(out.data, expected.data)
        assert patch.dft("shot").abs().slope_filter(filt=filt).dtype == patch.dtype

    def test_other_dims(self, example_patch):
        """Ensure dims other than time and distance work."""
        patch = example_patch.rename_coords(time="money")
        out = patch.slope_filter(
            filt=[2e3, 2.2e3, 8e3, 2e4],
            dims=("money", "distance"),
        )
        assert out.dims == patch.dims

    def test_bad_filt_raises(self, example_patch):
        """Bad filter params should raise Parameter error."""
        msg = "filt must be a sorted length 4 sequence"
        filt = [1e3, 1.5e3, 5e3]
        with pytest.raises(ParameterError, match=msg):
            example_patch.slope_filter(filt=filt)

    def test_bad_dims(self, example_patch):
        """Ensure passing dimensions not in patch raises."""
        patch = example_patch.rename_coords(time="money")
        msg = "are missing from patch"
        filt = [1e3, 1.5e3, 5e3, 10e3]
        with pytest.raises(ParameterError, match=msg):
            patch.slope_filter(filt=filt, dims=("time", "distance"))

    def test_units_raise_no_unit_coords(self, example_patch):
        """Ensure A UnitError is raised if one of the coords doesn't have units."""
        patch = example_patch.set_units(distance="")
        filt = np.array([1e3, 1.5e3, 5e3, 10e3]) * get_unit("m/s")
        with pytest.raises(UnitError):
            patch.slope_filter(filt=filt)

    def test_units(self, example_patch):
        """Ensure units can be specified on filt."""
        filt1 = np.array([1e3, 1.5e3, 5e3, 10e3])
        filt2 = convert_units(filt1, "ft/s", "m/s")
        # All these should provide the same filter.
        out1 = example_patch.slope_filter(filt=filt1)
        out2 = example_patch.slope_filter(filt=filt1 * get_unit("m / s"))
        out3 = example_patch.slope_filter(filt=filt2 * get_unit("ft / s"))

        assert np.allclose(out1.data, out2.data)
        assert np.allclose(out2.data, out3.data)

    def test_units_without_warnings(self, example_patch):
        """A quantity filter's units are read, not stripped with warnings."""
        filt = np.array([1e3, 1.5e3, 5e3, 10e3]) * get_unit("m/s")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            example_patch.slope_filter(filt=filt)

    def test_inverted_units(self, example_patch):
        """Ensure units are automatically inverted (eg slowness should work)"""
        filt = np.array([1e3, 1.5e3, 5e3, 10e3])
        slowness = np.sort(1 / filt * get_unit("s/m"))
        out1 = example_patch.slope_filter(filt=slowness)
        out2 = example_patch.slope_filter(filt=filt * get_unit("m/s"))
        assert np.allclose(out1.data, out2.data)

    def test_units_list(self, example_patch):
        """Ensure units as a list still work (see #463)."""
        speed = 5_000 * dc.get_quantity("m/s")
        filt = [speed * 0.90, speed * 0.95, speed * 1.05, speed * 1.1]
        # The test passes if this line doesn't raise an error.
        out = example_patch.slope_filter(filt)
        assert isinstance(out, dc.Patch)


class TestSlopeFilterMetadata:
    """slope_filter works out its result from metadata alone."""

    def test_single_precision(self, random_patch):
        """Single data are filtered to real singles."""
        patch = random_patch.new(data=np.asarray(random_patch.data, np.float32))
        filt = SlopeFilter(filt=[2e3, 2.2e3, 8e3, 2e4])
        out, _ = filt.get_metadata(patch.drop_data())
        assert out.dims == ("distance", "time")
        assert out.dtype == filt(patch).dtype == np.float32

    def test_invert_keeps_the_rest(self, random_patch):
        """The filter and its notch split the data between them."""
        filt = [2e3, 2.2e3, 8e3, 2e4]
        kept = random_patch.slope_filter(filt=filt)
        notched = random_patch.slope_filter(filt=filt, invert=True)
        assert np.allclose(kept.data + notched.data, random_patch.data)

    def test_directional_reads_the_sign(self, random_patch):
        """Signed slopes pass one direction only, unsigned ones both."""
        filt = [2e3, 2.2e3, 8e3, 2e4]
        either = random_patch.slope_filter(filt=filt)
        one_way = random_patch.slope_filter(filt=filt, directional=True)
        # Reversing distance negates every slope, so the other way is this.
        mirrored = random_patch.new(data=random_patch.data[::-1])
        other_way = mirrored.slope_filter(filt=filt, directional=True).data[::-1]
        assert not np.allclose(one_way.data, other_way)
        assert np.allclose(either.data, one_way.data + other_way)

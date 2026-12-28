"""Tests for basic patch functions."""

from __future__ import annotations

import gc
import operator
import weakref

import numpy as np
import pandas as pd
import pytest
from scipy.fft import next_fast_len

import dascore as dc
from dascore import get_example_patch
from dascore.core.processor import _is_plain
from dascore.exceptions import (
    CoordError,
    IncompatiblePatchError,
    ParameterError,
    PatchBroadcastError,
)
from dascore.proc.basic import Pad, Where
from dascore.utils.misc import _merge_tuples
from dascore.utils.patch import align_patch_coords
from dascore.warnings import NumpyFallbackWarning

OP_NAMES = ("add", "sub", "pow", "truediv", "floordiv", "mul", "mod")
TEST_OPS = tuple(getattr(operator, x) for x in OP_NAMES)


def _windowed_norm_reference(data, axis, norm, window):
    """
    Divide by a window norm, written out the long way.

    Materializes every window rather than sliding a sum along the axis, so
    it shares no arithmetic with the implementation it checks.
    """
    half = window // 2
    pad = [(half, half) if i == axis else (0, 0) for i in range(data.ndim)]
    padded = np.pad(data, pad, mode="symmetric")
    views = np.lib.stride_tricks.sliding_window_view(padded, window, axis=axis)
    magnitudes = np.where(np.isfinite(views), np.abs(views), np.nan)
    if norm == "max":
        divisor = np.nanmax(magnitudes, axis=-1)
    else:
        order = int(norm[-1])
        divisor = np.nanmean(magnitudes**order, axis=-1) ** (1 / order)
    return data / np.where(divisor == 0, 1, divisor)


def _patch_with_nan(patch, index=(0, 0)):
    """Return a float patch with a single NaN so slice contamination shows."""
    data = np.asarray(patch.data, dtype=np.float64).copy()
    data[index] = np.nan
    return patch.new(data=data)


@pytest.fixture(scope="session")
def random_complex_patch(random_patch):
    """Swap out data for complex data."""
    shape = random_patch.shape
    rand = np.random.random
    new_data = rand(shape) + rand(shape) * 1j
    pa = random_patch.new(data=new_data)
    return pa


@pytest.fixture(scope="session")
def patch_with_null():
    """Return a patch which has nullish values."""
    return dc.get_example_patch("patch_with_null")


@pytest.fixture(scope="session")
def patch_with_inf(random_patch):
    """Return a patch which has nullish values."""
    pa = random_patch
    ar = np.array(pa.data)
    ar[:, 2] = np.inf
    return pa.new(data=ar)


@pytest.fixture(scope="class")
def patch_3d_with_null(range_patch_3d):
    """Return a patch which has nullish values."""
    data = np.array(range_patch_3d.data).astype(np.float64)
    nans = [(1, 1, 1), (0, 9, 9)]
    for nan_ind in nans:
        data[nan_ind] = np.nan
    patch = range_patch_3d.update(data=data)
    return patch


class TestAbs:
    """Test absolute values."""

    def test_no_negatives(self, random_patch):
        """The output contains no negative values."""
        # add
        data = np.array(random_patch.data)
        data[:, 0] = -2
        new = random_patch.new(data=data)
        out = new.abs()
        assert np.all(out.data >= 0)

    def test_all_real(self, random_complex_patch):
        """Ensure all values are real after abs on complex data."""
        out = random_complex_patch.abs()
        assert np.issubdtype(out.data.dtype, np.float64)
        assert np.allclose(np.imag(out.data), 0)


class TestReal:
    """Test for getting real data values."""

    def test_real_from_complex(self, random_complex_patch):
        """The output is real-valued."""
        out1 = random_complex_patch.real()
        assert np.all(out1.data == np.real(out1.data))

    def test_real_does_nothing_on_float(self, random_patch):
        """Read shouldn't do anything for float patches."""
        pa1 = random_patch.real()
        assert np.allclose(pa1.data, random_patch.data)


class TestImag:
    """Test for getting imaginary part of data values."""

    def test_imag_from_real(self, random_patch):
        """Real data should have close to 0 imaginary part."""
        out1 = random_patch.imag()
        assert np.allclose(out1.data, 0)

    def test_imag_from_complex(self, random_complex_patch):
        """Real data should have close to 0 imaginary part."""
        out1 = random_complex_patch.imag()
        assert np.allclose(out1.data, np.imag(random_complex_patch.data))


class TestsAngle:
    """Test for getting phase angle."""

    def test_angle_from_real(self, random_patch):
        """Ensure phase angles from real value are close to 0/360."""
        out = random_patch.angle()
        assert np.allclose(out.data, 0)

    def test_angle_from_complex(self, random_complex_patch):
        """Simple phase angle test."""
        out = random_complex_patch.angle()
        assert np.allclose(out.data, np.angle(random_complex_patch.data))

    @pytest.mark.parametrize("units", ["m/s", None])
    def test_units(self, random_patch, units):
        """Angles are in radians, whether or not the data have units."""
        out = random_patch.set_units(units).angle()
        assert out.attrs.data_units == dc.get_quantity("radians")


# Every dtype whose result dtype a pointwise operation could get wrong: the
# integers and bool which angle promotes, and the complex ones whose part or
# magnitude is real.
POINTWISE_DTYPES = (
    "int8",
    "int16",
    "int64",
    "uint8",
    "uint16",
    "uint64",
    "float16",
    "float32",
    "float64",
    "complex64",
    "complex128",
    "bool",
)


class TestPointwiseMetadataDtype:
    """The metadata of a pointwise operation states the dtype it computes."""

    @staticmethod
    def _of_dtype(patch, dtype):
        """The patch with distinct values of a dtype, negative ones included."""
        values = np.asarray(patch.data) - 0.5
        if np.dtype(dtype).kind == "u":
            values = np.abs(values)
        if np.dtype(dtype).kind == "c":
            values = values + 1j * values[::-1]
        return patch.new(data=(values * 100).astype(dtype))

    @pytest.mark.parametrize("dtype", POINTWISE_DTYPES)
    @pytest.mark.parametrize("name", ("abs", "real", "imag", "angle", "conj"))
    def test_matches_result(self, random_patch, name, dtype):
        """The dtype from metadata alone is the dtype the data come back as."""
        patch = self._of_dtype(random_patch, dtype)
        processor = getattr(dc.Patch, name).__processor__()
        stated, _ = processor.get_metadata(patch.drop_data())
        assert stated.dtype == getattr(patch, name)().dtype

    @pytest.mark.parametrize("dtype", ("int16", "uint16", "bool"))
    def test_angle_on_another_backend(self, random_patch, dtype):
        """An array library's angle is in NumPy's dtype, which metadata states."""
        xp = pytest.importorskip("array_api_strict")
        patch = self._of_dtype(random_patch, dtype)
        out = patch.new(data=xp.asarray(patch.data)).angle()
        assert out.dtype == getattr(xp, str(patch.angle().dtype))

    @pytest.mark.parametrize("dtype", ("int16", "float32", "bool"))
    def test_real_of_real_is_a_no_op(self, random_patch, dtype):
        """Stating the dtype keeps real data a no-op, and its id with it."""
        patch = self._of_dtype(random_patch, dtype)
        assert patch.real() is patch
        assert patch.conj() is patch


class TestNormalize:
    """Tests for normalization."""

    def test_bad_norm_raises(self, random_patch):
        """Ensure an unsupported norm raises."""
        with pytest.raises(ValueError):
            random_patch.normalize("time", norm="bob_norm")

    def test_l2(self, random_patch):
        """Ensure after operation norms are 1."""
        dims = random_patch.dims
        # test along the distance axis
        dist_norm = random_patch.normalize("distance", norm="l2")
        axis = dims.index("distance")
        norm = np.linalg.norm(dist_norm.data, axis=axis)
        assert np.allclose(norm, 1)
        # tests along time axis
        time_norm = random_patch.normalize("time", norm="l2")
        axis = dims.index("time")
        norm = np.linalg.norm(time_norm.data, axis=axis)
        assert np.allclose(norm, 1)

    def test_l1(self, random_patch):
        """Ensure after operation norms are 1."""
        dims = random_patch.dims
        # test along the distance axis
        dist_norm = random_patch.normalize("distance", norm="l1")
        axis = dims.index("distance")
        norm = np.abs(np.sum(dist_norm.data, axis=axis))
        assert np.allclose(norm, 1)
        # tests along time axis
        time_norm = random_patch.normalize("time", norm="l1")
        axis = dims.index("time")
        norm = np.abs(np.sum(time_norm.data, axis=axis))
        assert np.allclose(norm, 1)

    def test_l1_norm(self, random_patch):
        """Ensure after l1 normalization operation norms are 1."""
        dims = random_patch.dims
        # test along the distance axis
        dist_norm = random_patch.normalize("distance", norm="l1")
        axis = dims.index("distance")
        norm = np.abs(np.sum(dist_norm.data, axis=axis))
        assert np.allclose(norm, 1)
        # tests along time axis
        time_norm = random_patch.normalize("time", norm="l1")
        axis = dims.index("time")
        norm = np.abs(np.sum(time_norm.data, axis=axis))
        assert np.allclose(norm, 1)

    def test_bit(self):
        """Ensure after operation each sample is -1, 1, or 0."""
        patch = get_example_patch("dispersion_event")
        bit_norm = patch.normalize("time", norm="bit")
        assert np.all(np.unique(bit_norm.data) == np.array([-1.0, 0, 1.0]))

    def test_max_uses_absolute_values(self, random_patch):
        """Max normalization should divide by maximum absolute value."""
        data = -np.abs(random_patch.data) - 1
        patch = random_patch.new(data=data)

        out = patch.normalize("time", norm="max")

        axis = patch.get_axis("time")
        assert np.all(out.data <= 0)
        assert np.all(np.abs(out.data) <= 1)
        assert np.allclose(np.max(np.abs(out.data), axis=axis), 1)

    def test_zero_channels(self, random_patch):
        """Ensure after operation each zero row or vector remains so."""
        zeroed_data = np.copy(random_patch.data)
        zeroed_data[0, :] = 0.0
        zeroed_data[:, 0] = 0.0
        zeroed_patch = random_patch.new(data=zeroed_data)
        for norm_type in ["l1", "l2", "max", "bit"]:
            norm = zeroed_patch.normalize("time", norm=norm_type)
            assert np.all(norm.data[0, :] == 0.0)
            assert np.all(norm.data[:, 0] == 0.0)
        for norm_type in ["l1", "l2", "max", "bit"]:
            norm = zeroed_patch.normalize("distance", norm=norm_type)
            assert np.all(norm.data[0, :] == 0.0)
            assert np.all(norm.data[:, 0] == 0.0)

    # One dimension: normalize reduces along an axis, and which axis that
    # is has its own tests above; what these two are about is the nans.
    @pytest.mark.parametrize("norm", ["l1", "l2", "max"])
    def test_nan_does_not_contaminate_slice(self, random_patch, norm):
        """A single NaN should not blank every value sharing its slice."""
        patch = _patch_with_nan(random_patch)
        out = patch.normalize("time", norm=norm)
        assert np.isnan(out.data).sum() == 1

    @pytest.mark.filterwarnings("ignore:All-NaN slice encountered")
    @pytest.mark.parametrize("norm", ["l1", "l2", "max"])
    def test_all_nan_slice_stays_null(self, random_patch, norm):
        """A completely null slice should stay null rather than become zeros."""
        dim = "time"
        data = np.asarray(random_patch.data, dtype=np.float64).copy()
        # Null the first slice reduced by norm (patch is 2D, so the other axis).
        other_axis = 1 - random_patch.get_axis(dim)
        null_slice = tuple(0 if i == other_axis else slice(None) for i in range(2))
        data[null_slice] = np.nan
        patch = random_patch.new(data=data)

        out = patch.normalize(dim, norm=norm)

        assert np.all(np.isnan(out.data[null_slice]))
        assert not np.any(np.isnan(np.delete(out.data, 0, axis=other_axis)))

    @pytest.mark.parametrize("norm", ["l1", "l2", "max", "bit"])
    def test_null_in_zero_slice_stays_null(self, random_patch, norm):
        """A null in an otherwise zero slice should stay null, not become zero."""
        data = np.zeros(random_patch.shape, dtype=np.float64)
        data[0, 0] = np.nan
        patch = random_patch.new(data=data)

        out = patch.normalize("time", norm=norm)

        assert np.isnan(out.data[0, 0])
        assert np.all(out.data[0, 1:] == 0)

    @pytest.mark.parametrize("norm", ["l1", "l2", "max", "bit"])
    def test_int_data(self, random_patch, norm):
        """Integer data should normalize to floats without overflowing."""
        # 100 is large enough that squaring it overflows int8.
        data = np.full(random_patch.shape, 100, dtype=np.int8)
        samples = data.shape[random_patch.get_axis("time")]
        expected = {"l1": 1 / samples, "l2": 1 / np.sqrt(samples), "max": 1, "bit": 1}

        out = random_patch.new(data=data).normalize("time", norm=norm)

        assert np.issubdtype(out.data.dtype, np.floating)
        assert np.allclose(out.data, expected[norm])

    @pytest.mark.parametrize("window", [None, 0.1])
    def test_units_cancel(self, random_patch, window):
        """A ratio of like data is dimensionless, even if its units do not divide."""
        patch = random_patch.update_attrs(data_units="degC")
        out = patch.normalize("time", window=window)
        assert out.attrs.data_units == dc.get_quantity("dimensionless")

    def test_norm_restores_units(self, random_patch):
        """The normalized data times their norm are the data again."""
        patch = random_patch.update_attrs(data_units="m/s")
        out = patch.normalize("time", norm="max") * patch.abs().max("time")
        assert out.attrs.data_units == patch.attrs.data_units
        assert np.allclose(out.data, patch.data)

    def test_unstated_units_stay_unstated(self, random_patch):
        """Data whose units are not known are not said to have any."""
        assert random_patch.attrs.data_units is None
        assert random_patch.normalize("time").attrs.data_units is None


class TestWindowedNormalize:
    """Tests for normalize over a moving window, which is gain control."""

    @pytest.fixture(scope="class")
    def decaying_patch(self):
        """A patch whose amplitude dies away, so gain has something to undo."""
        patch = get_example_patch()
        time = patch.get_coord("time")
        seconds = (time.values - time.values[0]) / np.timedelta64(1, "s")
        return patch.new(data=patch.data * np.exp(-seconds / 2))

    @pytest.mark.parametrize("norm", ["l1", "l2", "max"])
    @pytest.mark.parametrize("window", [3, 21])
    @pytest.mark.parametrize("dim", ["time", "distance"])
    def test_matches_reference(self, random_patch, norm, window, dim):
        """The window norms should match windows written out one by one."""
        # Shifted negative, or every norm is the identity on its absolute
        # value and the rectification goes untested.
        patch = random_patch.new(data=np.asarray(random_patch.data) - 0.5)
        axis = patch.get_axis(dim)
        expected = _windowed_norm_reference(
            np.asarray(patch.data, dtype=np.float64), axis, norm, window
        )

        out = patch.normalize(dim, norm=norm, window=window, samples=True)

        assert np.allclose(out.data, expected)

    def test_even_window_in_units_is_raised_to_odd(self, random_patch):
        """An even window cannot be centered, so it grows by one."""
        # The example patch is sampled at 4 ms, so 16 ms is four samples.
        even = random_patch.normalize("time", window=0.016)
        odd = random_patch.normalize("time", window=5, samples=True)
        assert np.allclose(even.data, odd.data)

    def test_even_window_in_samples_is_refused(self, random_patch):
        """An exact sample count which cannot be centered is refused."""
        with pytest.raises(ParameterError, match="odd number"):
            random_patch.normalize("time", window=4, samples=True)

    def test_window_units_match_samples(self, random_patch):
        """A window in seconds should be the sample count it stands for."""
        # The example patch is sampled at 4 ms, so 20 ms is five samples.
        in_units = random_patch.normalize("time", window=0.02)
        in_samples = random_patch.normalize("time", window=5, samples=True)
        assert np.allclose(in_units.data, in_samples.data)

    def test_gain_lifts_late_arrivals(self, decaying_patch):
        """Amplitudes which decay along a dimension should come back level."""
        axis = decaying_patch.get_axis("time")
        length = decaying_patch.shape[axis]
        first = np.s_[:, : length // 4]
        last = np.s_[:, -length // 4 :]

        before = decaying_patch.data
        after = decaying_patch.normalize("time", norm="l2", window=0.5).data

        # The decay spans more than an order of magnitude going in.
        assert np.std(before[first]) / np.std(before[last]) > 10
        # And the two ends sit within a few percent of each other coming out.
        assert 0.95 < np.std(after[first]) / np.std(after[last]) < 1.05

    def test_window_does_not_rescale_with_length(self, decaying_patch):
        """A longer window should not change the scale of the output."""
        short = decaying_patch.normalize("time", norm="l2", window=0.1).data
        long = decaying_patch.normalize("time", norm="l2", window=0.4).data
        # Sums, rather than means, would put these a factor of two apart.
        assert 0.9 < np.std(short) / np.std(long) < 1.1

    def test_bit_with_window_raises(self, random_patch):
        """Bit normalization is already per sample, so a window means nothing."""
        with pytest.raises(ParameterError, match="window"):
            random_patch.normalize("time", norm="bit", window=5, samples=True)

    def test_window_longer_than_dim_raises(self, random_patch):
        """A window which does not fit in the dimension should raise."""
        length = random_patch.shape[random_patch.get_axis("time")]
        with pytest.raises(ParameterError):
            random_patch.normalize("time", window=length + 10, samples=True)

    @pytest.mark.parametrize("norm", ["l1", "l2", "max"])
    def test_nan_does_not_contaminate_window(self, random_patch, norm):
        """A single NaN should not blank every sample whose window holds it."""
        patch = _patch_with_nan(random_patch)
        axis = patch.get_axis("time")
        expected = _windowed_norm_reference(
            np.asarray(patch.data, dtype=np.float64), axis, norm, 11
        )

        out = patch.normalize("time", norm=norm, window=11, samples=True)

        assert np.isnan(out.data).sum() == 1
        # And the windows which held the null were divided by a norm taken
        # over the samples which were not null.
        finite = ~np.isnan(expected)
        assert np.allclose(out.data[finite], expected[finite])

    @pytest.mark.parametrize("norm", ["l1", "l2", "max"])
    def test_infinity_stays_in_its_own_window(self, random_patch, norm):
        """An infinity should not blank the samples the window moved on to."""
        data = np.asarray(random_patch.data, dtype=np.float64).copy()
        data[0, 5] = np.inf
        patch = random_patch.new(data=data)

        out = patch.normalize("time", norm=norm, window=5, samples=True)

        assert np.isinf(out.data[0, 5])
        # Two windows past the infinity, everything is finite again.
        assert np.all(np.isfinite(out.data[0, 8:]))
        assert np.all(np.isfinite(out.data[1:, :]))

    @pytest.mark.parametrize("norm", ["l1", "l2", "max"])
    def test_loud_sample_beside_a_quiet_stretch(self, norm):
        """A muted or quiet stretch must survive a loud sample near it."""
        # A running window sum, which is how a moving mean is usually
        # computed, does not come back to zero after a large value leaves
        # it. Squared, as l2 does, what is left reads as a small negative
        # number, and its root is null.
        data = np.zeros((1, 40))
        data[0, :3] = [2.0, -0.5, 0.3]
        patch = dc.Patch(
            data=data,
            coords={"distance": np.arange(1.0), "time": np.arange(40.0)},
            dims=("distance", "time"),
        )
        expected = _windowed_norm_reference(data, 1, norm, 5)

        out = patch.normalize("time", norm=norm, window=5, samples=True)

        assert np.all(np.isfinite(out.data))
        assert np.allclose(out.data, expected)

    @pytest.mark.parametrize("norm", ["l1", "l2"])
    def test_muted_tail_stays_finite(self, norm):
        """The same, for the mute at the end of a record."""
        data = np.random.default_rng(0).normal(size=(20, 400))
        data[:, 300:] = 0.0
        patch = dc.Patch(
            data=data,
            coords={"distance": np.arange(20.0), "time": np.arange(400.0)},
            dims=("distance", "time"),
        )

        out = patch.normalize("time", norm=norm, window=11, samples=True)

        assert np.all(np.isfinite(out.data))
        assert np.all(out.data[:, 320:] == 0)

    def test_float16(self, random_patch):
        """Narrow floats should be promoted rather than refused."""
        patch = random_patch.new(data=np.asarray(random_patch.data, dtype=np.float16))

        out = patch.normalize("time", window=11, samples=True)

        assert np.issubdtype(out.data.dtype, np.floating)
        assert np.all(np.isfinite(out.data))

    def test_uneven_coord_in_samples(self, random_patch):
        """A window in samples needs no spacing, so an uneven coord is fine."""
        values = np.array([0.0, 1.0, 3.0, 7.0, 15.0])
        patch = dc.Patch(
            data=np.arange(15.0).reshape(3, 5),
            coords={"distance": np.arange(3.0), "time": values},
            dims=("distance", "time"),
        )

        out = patch.normalize("time", window=3, samples=True)

        expected = _windowed_norm_reference(patch.data, 1, "l2", 3)
        assert np.allclose(out.data, expected)

    def test_descending_coord(self, random_patch):
        """A flipped fiber counts its window the same way an unflipped one does."""
        values = random_patch.get_array("distance")[::-1].copy()
        flipped = random_patch.update_coords(distance=values).new(
            data=np.asarray(random_patch.data)[::-1]
        )

        out = flipped.normalize("distance", window=51, samples=True)
        expected = random_patch.normalize("distance", window=51, samples=True)

        assert np.allclose(np.asarray(out.data)[::-1], expected.data)
        # And a window in units, whose conversion is what the negative step
        # used to make negative.
        assert np.allclose(
            flipped.normalize("distance", window=50).data,
            out.data,
        )

    def test_uneven_coord_in_units_raises(self, random_patch):
        """A window in units cannot be converted without an even step."""
        values = np.array([0.0, 1.0, 3.0, 7.0, 15.0])
        patch = dc.Patch(
            data=np.ones((3, 5)),
            coords={"distance": np.arange(3.0), "time": values},
            dims=("distance", "time"),
        )
        with pytest.raises(CoordError):
            patch.normalize("time", window=2.0)

    def test_zero_window_stays_zero(self, random_patch):
        """Windows holding nothing but zeros should come back unscaled."""
        data = np.asarray(random_patch.data, dtype=np.float64).copy()
        data[0, :] = 0.0
        patch = random_patch.new(data=data)

        out = patch.normalize("time", window=11, samples=True)

        assert np.all(out.data[0, :] == 0.0)

    def test_int_data(self, random_patch):
        """Integer data should gain to floats without overflowing."""
        # 100 is large enough that squaring it overflows int8.
        data = np.full(random_patch.shape, 100, dtype=np.int8)

        out = random_patch.new(data=data).normalize("time", window=11, samples=True)

        assert np.issubdtype(out.data.dtype, np.floating)
        assert np.allclose(out.data, 1)

    def test_quantity_window(self, random_patch):
        """A window given as a quantity should be the length it names."""
        # Milliseconds, so a dropped unit is 1000 times the window asked for
        # rather than the same number the bare float would have meant.
        with_units = random_patch.normalize("time", window=dc.get_quantity("20 ms"))
        bare = random_patch.normalize("time", window=0.02)
        assert np.allclose(with_units.data, bare.data)

    @pytest.mark.parametrize("norm", ["l1", "l2", "max"])
    def test_complex_data(self, random_patch, norm):
        """Complex data should be scaled by the magnitude of its window."""
        real = np.asarray(random_patch.data, dtype=np.float64)
        patch = random_patch.new(data=real - 0.5 + 1j * np.flip(real, axis=1))
        expected = _windowed_norm_reference(patch.data, 1, norm, 11)

        out = patch.normalize("time", norm=norm, window=11, samples=True)

        assert np.issubdtype(out.data.dtype, np.complexfloating)
        assert np.allclose(out.data, expected)

    def test_non_numpy_backend_warns(self, random_patch):
        """A lazy or device array is pulled to numpy, and says so."""
        dask_array = pytest.importorskip("dask.array")
        data = np.asarray(random_patch.data, dtype=np.float64)
        patch = random_patch.new(data=dask_array.from_array(data, chunks=(100, 500)))
        expected = _windowed_norm_reference(data, 1, "l2", 11)

        with pytest.warns(NumpyFallbackWarning, match="normalize"):
            out = patch.normalize("time", window=11, samples=True)

        assert np.allclose(np.asarray(out.data), expected)
        # The fallback converts back, so the caller keeps its backend.
        assert not isinstance(out.data, np.ndarray)

    def test_bad_norm_raises(self, random_patch):
        """An unsupported norm should raise, window or no window."""
        with pytest.raises(ValueError):
            random_patch.normalize("time", norm="bob_norm", window=5, samples=True)


class TestPowCoord:
    """Tests for scaling data by a coordinate raised to a power."""

    def test_unit_change_frees_its_output(self, random_patch):
        """Changing data units leaves nothing pinned for the cycle collector."""
        patch = random_patch.update_attrs(data_units="m/s")
        enabled = gc.isenabled()
        gc.disable()
        try:
            out = patch.pow_coord(distance=1, relative=False)
            ref = weakref.ref(out.data)
            del out
            assert ref() is None
        finally:
            if enabled:
                gc.enable()

    def test_curve_counts_from_one(self, random_patch):
        """The gain should be one, two, three ... raised to the power."""
        axis = random_patch.get_axis("time")
        length = random_patch.shape[axis]
        expected = (np.arange(length) + 1.0) ** 2

        out = random_patch.pow_coord(time=2)

        ratio = out.data / random_patch.data
        assert np.allclose(ratio, expected[np.newaxis, :])

    def test_first_sample_unchanged(self, random_patch):
        """Counting from one is what keeps the first sample off zero."""
        out = random_patch.pow_coord(time=3)
        assert np.allclose(out.data[:, 0], random_patch.data[:, 0])

    def test_distance_dim(self, random_patch):
        """Any dimension can carry the power, not only time."""
        length = random_patch.shape[random_patch.get_axis("distance")]
        expected = (np.arange(length) + 1.0) ** 1.5

        out = random_patch.pow_coord(distance=1.5)

        ratio = out.data / random_patch.data
        assert np.allclose(ratio, expected[:, np.newaxis])

    def test_multiple_dims_match_chained_calls(self, random_patch):
        """Two dimensions in one call should be the two calls in sequence."""
        together = random_patch.pow_coord(time=2, distance=1)
        chained = random_patch.pow_coord(time=2).pow_coord(distance=1)
        assert np.allclose(together.data, chained.data)

    def test_zero_power_is_identity(self, random_patch):
        """A power of zero is a gain of one everywhere."""
        out = random_patch.pow_coord(time=0)
        assert np.allclose(out.data, random_patch.data)

    def test_uneven_coord_uses_first_step(self, random_patch):
        """An unevenly sampled coordinate should still count from one."""
        # A first step of two and an origin of ten, so neither dividing by
        # the step nor subtracting the origin can be skipped unnoticed.
        values = np.array([10.0, 12.0, 16.0, 24.0])
        patch = dc.Patch(
            data=np.ones((values.size, 3)),
            coords={"distance": values, "time": np.arange(3.0)},
            dims=("distance", "time"),
        )

        out = patch.pow_coord(distance=2)

        ratio = (out.data / patch.data)[:, 0]
        assert np.allclose(ratio, ((values - 10.0) / 2.0 + 1.0) ** 2)

    def test_offset_coord_counts_from_its_own_start(self, random_patch):
        """A coordinate which does not start at zero still gains from one."""
        patch = random_patch.update_coords(
            distance=random_patch.get_array("distance") + 1000.0
        )

        out = patch.pow_coord(distance=2)

        length = patch.shape[patch.get_axis("distance")]
        ratio = (out.data / patch.data)[:, 0]
        assert np.allclose(ratio, (np.arange(length) + 1.0) ** 2)

    def test_negative_power(self, random_patch):
        """A negative power undoes a positive one."""
        out = random_patch.pow_coord(time=2).pow_coord(time=-2)
        assert np.allclose(out.data, random_patch.data)

    def test_single_sample_coord(self, random_patch):
        """A coordinate of one sample is its own start, so nothing scales."""
        patch = random_patch.select(time=0, samples=True)
        out = patch.pow_coord(time=2)
        assert np.allclose(out.data, patch.data)

    def test_single_sample_coord_without_a_step(self, random_patch):
        """The same, for a lone sample which has no step to divide by."""
        patch = dc.Patch(
            data=np.ones((3, 1)),
            coords={"distance": np.arange(3.0), "time": np.array([7.0])},
            dims=("distance", "time"),
        )
        assert patch.get_coord("time").step is None

        out = patch.pow_coord(time=2)

        assert np.allclose(out.data, patch.data)

    def test_unsorted_coord_raises(self, random_patch):
        """A gain curve cannot mean anything on an unsorted coordinate."""
        patch = dc.Patch(
            data=np.ones((1, 4)),
            coords={
                "distance": np.arange(1.0),
                "time": np.array([0.0, 1.0, -2.0, 2.0]),
            },
            dims=("distance", "time"),
        )
        with pytest.raises(CoordError, match="sorted"):
            patch.pow_coord(time=0.5)

    def test_repeated_coord_values_raise(self, random_patch):
        """A repeated value means a step of zero, which has no curve."""
        patch = dc.Patch(
            data=np.ones((1, 3)),
            coords={"distance": np.arange(1.0), "time": np.array([0.0, 0.0, 1.0])},
            dims=("distance", "time"),
        )
        with pytest.raises((CoordError, ParameterError)):
            patch.pow_coord(time=2)

    def test_non_finite_coord_raises(self, random_patch):
        """A coordinate holding an infinity has no gain curve to give."""
        patch = dc.Patch(
            data=np.ones((1, 3)),
            coords={"distance": np.arange(1.0), "time": np.array([0.0, 1.0, np.inf])},
            dims=("distance", "time"),
        )
        with pytest.raises(ParameterError, match="not finite"):
            patch.pow_coord(time=2)

    def test_absolute_curve_through_zero_raises(self, random_patch):
        """An absolute curve of a coordinate which starts at zero can diverge."""
        # The example patch's distance starts at 0, so a negative power of
        # its own values is infinite at the first sample.
        with pytest.raises(ParameterError, match="not finite"):
            random_patch.pow_coord(distance=-1, relative=False)

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_float_dtype_preserved(self, random_patch, dtype):
        """Gaining a patch should not double the memory it takes."""
        patch = random_patch.new(data=np.asarray(random_patch.data, dtype=dtype))
        assert patch.pow_coord(time=2).data.dtype == dtype

    def test_relative_false_uses_absolute_values(self, random_patch):
        """Absolute values leave the coordinate where it actually sits."""
        coord = random_patch.get_coord("distance")

        out = random_patch.pow_coord(distance=2, relative=False)

        ratio = (out.data / random_patch.data)[:, 0]
        assert np.allclose(ratio, np.asarray(coord.values, dtype=float) ** 2)

    def test_relative_false_raises_on_time(self, random_patch):
        """Absolute times count from an epoch, which means nothing here."""
        with pytest.raises(ParameterError, match="epoch"):
            random_patch.pow_coord(time=2, relative=False)

    def test_relative_curve_leaves_units_alone(self, random_patch):
        """A ratio of coordinate values carries no units of its own."""
        patch = random_patch.set_units("m/s")
        out = patch.pow_coord(distance=2)
        assert dc.get_quantity(out.attrs.data_units) == dc.get_quantity("m/s")

    def test_absolute_curve_carries_coord_units(self, random_patch):
        """An absolute curve does carry units, raised to the same power."""
        patch = random_patch.set_units("m/s")

        out = patch.pow_coord(distance=2, relative=False)

        expected = dc.get_quantity("m/s") * dc.get_quantity("m") ** 2
        assert dc.get_quantity(out.attrs.data_units) == expected

    def test_unitless_patch_takes_the_coord_units(self, random_patch):
        """Data with no units is dimensionless, not a reason to drop the coord's."""
        out = random_patch.pow_coord(distance=2, relative=False)
        assert dc.get_quantity(out.attrs.data_units) == dc.get_quantity("m") ** 2

    def test_absolute_curve_clears_data_type(self, random_patch):
        """Data whose units moved is no longer whatever it was called."""
        patch = random_patch.set_units("m/s").update_attrs(data_type="velocity")

        assert patch.pow_coord(distance=2).attrs.data_type == "velocity"
        assert patch.pow_coord(distance=2, relative=False).attrs.data_type == ""

    def test_history_recorded(self, random_patch):
        """The call should be written into the patch history."""
        out = random_patch.pow_coord(time=2)
        assert len(out.attrs.history) > len(random_patch.attrs.history)
        assert "pow_coord" in out.attrs.history[-1]

    def test_bad_dim_raises(self, random_patch):
        """A dimension the patch does not have should raise."""
        with pytest.raises(ParameterError):
            random_patch.pow_coord(not_a_dim=2)

    def test_no_dim_raises(self, random_patch):
        """A call which names no dimension has nothing to scale by."""
        with pytest.raises(ParameterError, match="at least one dimension"):
            random_patch.pow_coord()

    def test_non_numpy_backend(self, random_patch):
        """A lazy array is scaled where it is, with no pull to numpy."""
        dask_array = pytest.importorskip("dask.array")
        data = np.asarray(random_patch.data, dtype=np.float64)
        patch = random_patch.new(data=dask_array.from_array(data, chunks=(100, 500)))
        length = data.shape[1]

        out = patch.pow_coord(time=2)

        expected = data * (np.arange(length) + 1.0) ** 2
        assert np.allclose(np.asarray(out.data), expected)
        assert not isinstance(out.data, np.ndarray)


class TestStandardize:
    """Tests for standardization."""

    def test_base_case(self, random_patch):
        """Ensure runs with default parameters."""
        # test along the distance axis
        out = random_patch.standardize("distance")
        assert not np.any(pd.isnull(out.data))
        # test along the time axis
        out = random_patch.standardize("time")
        assert not np.any(pd.isnull(out.data))

    @pytest.mark.parametrize("dim", ["time", "distance"])
    def test_nan_does_not_contaminate_slice(self, random_patch, dim):
        """A single NaN should not blank every value sharing its slice."""
        patch = _patch_with_nan(random_patch)
        out = patch.standardize(dim)
        axis = out.get_axis(dim)
        assert np.isnan(out.data).sum() == 1
        assert np.allclose(np.nanmean(out.data, axis=axis), 0)
        assert np.allclose(np.nanstd(out.data, axis=axis), 1)

    def test_std(self, random_patch):
        """Ensure after operation standard deviations are 1."""
        dims = random_patch.dims
        # test along the distance axis
        axis = dims.index("distance")
        out = random_patch.standardize("distance")
        assert np.allclose(
            np.round(np.std(out.data, axis=axis, keepdims=True), decimals=1), 1.0
        )
        # test along the time axis
        out = random_patch.standardize("time")
        axis = dims.index("time")
        assert np.allclose(
            np.round(np.std(out.data, axis=axis, keepdims=True), decimals=1), 1.0
        )

    def test_mean(self, random_patch):
        """Ensure after operation means are 0."""
        dims = random_patch.dims
        # test along the distance axis
        out = random_patch.standardize("distance")
        axis = dims.index("distance")
        assert np.allclose(
            np.round(np.mean(out.data, axis=axis, keepdims=True), decimals=1), 0.0
        )
        # test along the time axis
        out = random_patch.standardize("time")
        axis = dims.index("time")
        assert np.allclose(
            np.round(np.mean(out.data, axis=axis, keepdims=True), decimals=1), 0.0
        )

    def test_units_cancel(self, random_patch):
        """A score is dimensionless, and unstated units stay unstated."""
        patch = random_patch.update_attrs(data_units="m/s")
        out = patch.standardize("time")
        assert out.attrs.data_units == dc.get_quantity("dimensionless")
        assert random_patch.standardize("time").attrs.data_units is None


class TestPatchBroadcasting:
    """Tests for patches broadcasting to allow operations on each other."""

    def test_broadcast_sub_patch(self, random_patch):
        """Ensure a patch with a subset of dimensions broadcasts."""
        sub_patch = random_patch.min("time")
        out = random_patch - sub_patch
        assert isinstance(out, dc.Patch)
        axis = random_patch.get_axis("time")
        to_sub = np.min(random_patch.data, axis=axis, keepdims=True)
        # Ensure the time aggregation worked.
        assert np.allclose(sub_patch.data, to_sub)
        # Then test that the resulting data is as expected.
        expected = random_patch.data - to_sub
        assert np.allclose(expected, out.data)
        # The reverse should also be true (after accounting for negative sign)
        out2 = sub_patch - random_patch
        assert out == -out2

    def test_broadcast_single_shared_dim(self, random_patch):
        """Ensure two 2d patches can get broad-casted when one dim is the same."""
        # get two smallish patches to test multidimensional broadcasting.
        patch1 = random_patch.select(time=(1, 10), distance=(1, 10), samples=True)
        patch2 = patch1.transpose("distance", "time").rename_coords(distance="length")
        expected_dims = _merge_tuples(patch1.dims, patch2.dims)
        out = patch1 * patch2
        assert out.dims == expected_dims
        assert out.shape == (9, 9, 9)

    def test_patches_different_coords_same_shape(self, random_patch):
        """Ensure the intersection of coordinates in output when coords differ."""
        distance = random_patch.get_array("distance")
        mid = distance[len(distance) // 2]
        shifted_patch = random_patch.update_coords(distance_min=mid)
        out = random_patch + shifted_patch
        # Ensure distance is equal to intersecting values
        dist_out = out.get_array("distance")
        overlap_dist = np.intersect1d(
            random_patch.get_array("distance"), out.get_array("distance")
        )
        assert np.all(dist_out == overlap_dist)

    def test_patch_broadcast_array(self, random_patch):
        """Ensure a patch is broadcastable with an array up to the same ndims."""
        should_work = (np.array(1), np.ones(1), np.ones((1, 1)))
        for ar in should_work:
            out = random_patch * ar
            assert isinstance(out, dc.Patch)

    def test_patch_broadcast_array_more_dims_raises(self, random_patch):
        """Ensure a patch cannot broadcast to an array which has more dims."""
        ar = np.ones((1, 1, 1))
        with pytest.raises(PatchBroadcastError, match="Cannot broadcast"):
            _ = random_patch * ar

    def test_broadcast_up_array(self, random_patch):
        """Ensure a patch with empty coords can broadcast up."""
        # This patch still has empty dims of len 1
        patch = random_patch.mean()
        ar = np.ones(random_patch.shape)
        for out in [patch * ar, ar * patch]:
            assert isinstance(out, dc.Patch)
            assert np.allclose(out.data, patch.data)

    def test_broadcast_with_array(self, random_patch):
        """Ensure a patch can broadcast up and results are correct."""
        agg = random_patch.min(None)
        out1 = random_patch - agg
        out2 = random_patch.data - agg
        assert np.allclose(out1.data, out2.data)

    @pytest.mark.parametrize("test_op", TEST_OPS)
    def test_broadcast_collapsed_patch(self, random_patch, test_op):
        """Ensure a collapsed patch can still broadcast."""
        collapsed_patch = random_patch.min(None)
        scalar = 10
        # Arrays should raise since we don't know the name of the
        # dims that would be expanded.
        mat1 = np.array([1, 2, 3])
        mat2 = np.arange(4).reshape(2, 2) + 1  # + 1 to avoid divide by 0
        # A collapsed patch should broadcast to all these things.
        for val in (scalar, mat1, mat2, random_patch):
            p1 = test_op(collapsed_patch, val)
            p2 = test_op(val, collapsed_patch)
            assert isinstance(p1, dc.Patch)
            assert isinstance(p2, dc.Patch)


class TestDropNa:
    """Tests for dropping nullish values in a patch."""

    def test_drop_time_any(self, patch_with_null):
        """Ensure we can drop NaN along time axis."""
        patch = patch_with_null.dropna("time")
        # we know that each label has at least 1 nan so size should be 0
        coord = patch.get_coord("time")
        assert len(coord) == 0

    def test_drop_time_all(self, patch_with_null):
        """Ensure we can drop NaN along time axis."""
        patch = patch_with_null.dropna("time", how="all")
        # we should have dropped the first time label
        before_coord = patch_with_null.get_coord("time")
        after_coord = patch.get_coord("time")
        assert len(before_coord) == len(after_coord) + 1
        # also should have no columns with all NaN
        axis = patch_with_null.get_axis("time")
        assert patch_with_null.dims[axis] == "time"
        expected = np.all(pd.isnull(patch.data), axis=0)
        assert not np.any(expected)

    def test_drop_distance_all(self, patch_with_null):
        """Ensure we can drop NaN along distance axis."""
        patch = patch_with_null.dropna("distance", how="all")
        # we should have dropped the first time label
        before_coord = patch_with_null.get_coord("distance")
        after_coord = patch.get_coord("distance")
        assert len(before_coord) == len(after_coord) + 1
        # also should have no columns with all NaN
        axis = patch_with_null.get_axis("distance")
        assert patch_with_null.dims[axis] == "distance"
        expected = np.all(pd.isnull(patch.data), axis=1)
        assert not np.any(expected)

    def test_3d(self, patch_3d_with_null):
        """Ensure 3D patches can have NaNs dropped."""
        patch = patch_3d_with_null
        # first test all; it shouldn't change anything
        out = patch.dropna("time", how="all")
        assert out.shape == patch.shape
        # then test any; it should drop 2 labels
        axis = patch.get_axis("time")
        out = patch.dropna("time", how="any")
        assert out.shape[axis] == patch.shape[axis] - 2

    def test_inf_dropped(self, patch_with_inf):
        """Ensure inf are also dropped when include_inf is True."""
        patch = patch_with_inf.dropna("time", include_inf=True)
        assert not np.any(np.isinf(patch.data))

    def test_inf_not_dropped(self, patch_with_inf):
        """Ensure inf are not dropped when include_inf is False."""
        patch = patch_with_inf.dropna("time", include_inf=False)
        assert np.any(np.isinf(patch.data))


class TestFillNa:
    """Tests for replacing nullish values in a patch."""

    def test_fillna(self, patch_with_null):
        """Ensure we can fillna and keep the other values the same."""
        patch = patch_with_null.fillna(0)

        assert all(patch.data[pd.isnull(patch_with_null.data)] == 0)
        assert all(
            patch.data[~pd.isnull(patch_with_null.data)]
            == patch_with_null.data[~pd.isnull(patch_with_null.data)]
        )

    def test_3d(self, patch_3d_with_null):
        """Ensure 3D patches can fillna and keep the other values the same."""
        patch = patch_3d_with_null.fillna(0)

        assert all(patch.data[pd.isnull(patch_3d_with_null.data)] == 0)
        assert all(
            patch.data[~pd.isnull(patch_3d_with_null.data)]
            == patch_3d_with_null.data[~pd.isnull(patch_3d_with_null.data)]
        )

    def test_fill_inf(self, patch_with_inf):
        """Ensure inf get filled."""
        zero_count = np.sum(patch_with_inf.data == 0)
        pa = patch_with_inf.fillna(0, include_inf=True)
        assert zero_count < (np.sum(pa.data == 0))

    def test_fill_no_inf(self, patch_with_inf):
        """Ensure when include_inf=False inf don't get filled."""
        zero_count = np.sum(patch_with_inf.data == 0)
        pa = patch_with_inf.fillna(0, include_inf=False)
        assert zero_count == (np.sum(pa.data == 0))


class TestPad:
    """Tests for the padding functionality in a patch."""

    def test_associated_coords_padded(self, random_patch_many_coords):
        """A coord on a padded dim grows with it, saying nothing new. See #1041."""
        patch = random_patch_many_coords
        out = patch.pad(distance=(2, 3), samples=True)
        lat = out.get_array("lat")
        assert len(lat) == len(patch.get_array("lat")) + 5
        assert np.all(np.isnan(lat[:2])) and np.all(np.isnan(lat[-3:]))
        assert np.allclose(lat[2:-3], patch.get_array("lat"))
        # One measured on another dimension is untouched.
        assert np.allclose(out.get_array("time2"), patch.get_array("time2"))
        # A coordinate spanning both grows along the padded one only.
        assert out.get_array("quality").shape == out.shape

    def test_padding_two_dimensions_at_once(self, random_patch_many_coords):
        """A coordinate spanning both padded dims grows along both."""
        patch = random_patch_many_coords
        out = patch.pad(distance=(1, 0), time=(0, 2), samples=True)
        quality = out.get_array("quality")
        assert quality.shape == out.shape
        assert np.all(np.isnan(quality[0, :])) and np.all(np.isnan(quality[:, -2:]))
        assert np.allclose(quality[1:, :-2], patch.get_array("quality"))

    def test_associated_coords_of_other_kinds(self, random_patch):
        """What is said of the added samples is the dtype's own blank."""
        shape = random_patch.coord_shapes["distance"]
        patch = random_patch.update_coords(
            label=("distance", np.full(shape, "a")),
            flag=("distance", np.ones(shape, dtype=bool)),
        )
        out = patch.pad(distance=(1, 0), samples=True)
        assert out.get_array("label")[0] == ""
        assert not out.get_array("flag")[0]

    @pytest.mark.parametrize("expand_coords", (True, False))
    def test_padding_no_samples_changes_nothing(self, random_patch, expand_coords):
        """A pad of no samples is not a pad.

        `pad(time="fft")` asks for one whenever the patch is already of a
        fast length, and widening an integer coordinate there would
        change it to hold a NaN nothing is going to write.
        """
        shape = random_patch.coord_shapes["distance"]
        # Above 2**53, where a float64 can no longer count by ones.
        counts = np.arange(shape[0], dtype="int64") + 2**53
        patch = random_patch.update_coords(idx=("distance", counts))
        out = patch.pad(distance=0, samples=True, expand_coords=expand_coords)
        for name in ("idx", "distance"):
            assert out.get_coord(name).dtype == patch.get_coord(name).dtype
            assert np.array_equal(out.get_array(name), patch.get_array(name))

    def test_padded_coords_keep_their_units(self, random_patch):
        """Growing a coordinate does not change what it was measured in."""
        shape = random_patch.coord_shapes["distance"]
        patch = random_patch.update_coords(
            depth=("distance", np.arange(shape[0]) * 1.0)
        ).set_units(depth="m", distance="m")
        out = patch.pad(distance=(1, 0), samples=True, expand_coords=False)
        assert out.get_coord("depth").units == patch.get_coord("depth").units
        assert out.get_coord("distance").units == patch.get_coord("distance").units

    def test_pad_time_dimension_samples_true(self, random_patch, samples=True):
        """Test padding the time dimension with zeros before and after."""
        padded_patch = random_patch.pad(time=(2, 3), samples=samples)
        # Check if the padding is applied correctly
        original_shape = random_patch.shape
        new_shape = padded_patch.shape
        time_axis = random_patch.get_axis("time")
        assert new_shape[time_axis] == original_shape[time_axis] + 5
        # Ensure that padded values are zeros
        assert np.all(padded_patch.select(time=(None, 2), samples=samples).data == 0)
        assert np.all(padded_patch.select(time=(-3, None), samples=samples).data == 0)

    def test_pad_distance_dimension(self, random_patch):
        """Test padding the distance with same number of zeros on both sides."""
        padded_patch = random_patch.pad(distance=7)
        original_shape = random_patch.shape
        new_shape = padded_patch.shape
        distance_axis = random_patch.get_axis("distance")
        ch_spacing = random_patch.coords["distance"].step
        assert (
            new_shape[distance_axis] == original_shape[distance_axis] + 14 * ch_spacing
        )
        # Ensure that padded values are zeros
        assert np.all(padded_patch.select(distance=(None, 7), samples=True).data == 0)
        assert np.all(padded_patch.select(distance=(-7, None), samples=True).data == 0)

    def test_pad_distance_dimension_expand_coords(
        self, random_patch, expand_coords=True
    ):
        """Test padding the distance with same number of zeros on both sides."""
        padded_patch = random_patch.pad(distance=4, expand_coords=expand_coords)
        original_shape = random_patch.shape
        new_shape = padded_patch.shape
        distance_axis = random_patch.get_axis("distance")
        dist_coord = random_patch.coords["distance"]
        ch_spacing = dist_coord.step
        dist_max = dist_coord.max()
        assert (
            new_shape[distance_axis] == original_shape[distance_axis] + 8 * ch_spacing
        )
        # Ensure that padded values are zeros
        assert np.all(padded_patch.select(distance=(None, -1)).data == 0)
        assert np.all(padded_patch.select(distance=(dist_max + 1, None)).data == 0)

    def test_pad_multiple_dimensions_samples_true(self, random_patch, samples=True):
        """Test padding multiple dimensions with different pad values."""
        padded_patch = random_patch.pad(
            time=(6, 7), distance=(1, 4), constant_values=np.pi, samples=samples
        )
        # Check dimensions individually
        time_axis = random_patch.get_axis("time")
        distance_axis = random_patch.get_axis("distance")
        assert padded_patch.shape[time_axis] == random_patch.shape[time_axis] + 13
        assert (
            padded_patch.shape[distance_axis] == random_patch.shape[distance_axis] + 5
        )
        # Check padding values
        assert np.allclose(
            padded_patch.select(time=(None, 6), samples=samples).data, np.pi, atol=1e-6
        )
        assert np.allclose(
            padded_patch.select(time=(-7, None), samples=samples).data, np.pi, atol=1e-6
        )
        assert np.allclose(
            padded_patch.select(distance=(None, 1), samples=samples).data,
            np.pi,
            atol=1e-6,
        )
        assert np.allclose(
            padded_patch.select(distance=(-4, None), samples=samples).data,
            np.pi,
            atol=1e-6,
        )

    @pytest.mark.parametrize("length", [10, 13, 200, 293])
    def test_fft_pad(self, random_patch, length):
        """Tests for padding to next fast length."""
        # First trim patch to match length
        patch_in = random_patch.select(time=(0, length), samples=True)
        axis = patch_in.get_axis("time")
        length_old = patch_in.shape[axis]
        next_fast = next_fast_len(length_old)
        out = patch_in.pad(time="fft")
        assert out.dims == patch_in.dims, "dims should not have changed."
        assert out.shape[axis] == next_fast

    def test_correlate_pad(self, random_patch):
        """Ensure the fft correlate pad returns sensible values."""
        axis = random_patch.get_axis("time")
        length_old = random_patch.shape[axis]
        next_fast = next_fast_len(length_old * 2 - 1)
        out = random_patch.pad(time="correlate")
        assert out.shape[axis] == next_fast

    def test_pad_no_expand(self, random_patch):
        """Ensure we can pad without expanding dimensions."""
        out = random_patch.pad(time=10, samples=True, expand_coords=False)
        coord_array = out.get_array("time")
        # Check the first and last nans
        assert np.all(pd.isnull(coord_array[:10]))
        assert np.all(pd.isnull(coord_array[-10:]))
        # Check the middle values are equal to old values.
        old_array = random_patch.get_array("time")
        # The datatype should not have changed
        assert coord_array.dtype == old_array.dtype
        assert np.all(old_array == coord_array[10:-10])

    def test_pad_no_expand_int_coord(self, random_patch):
        """Ensure we can pad an integer coordinate."""
        # Ensure distances in an in coordinate.
        coord = random_patch.get_coord("distance")
        new_vals = np.arange(len(coord), dtype=np.int64)
        patch = random_patch.update_coords(distance=new_vals)
        # Apply padding, ensure NaN values appear.
        padded = patch.pad(distance=4, expand_coords=False)
        coord_array = padded.get_array("distance")
        assert np.all(pd.isnull(coord_array[:4]))
        assert np.all(pd.isnull(coord_array[-4:]))

    def test_error_on_sequence_constant_values(self, random_patch):
        """Test that providing a sequence for constant_values raises a TypeError."""
        with pytest.raises(ParameterError):
            random_patch.pad(time=(0, 5), constant_values=(0, 0))


class TestPadProcessor:
    """What the Pad class guarantees beyond what the framework checks."""

    def test_metadata_without_data(self, random_patch):
        """The padded shape and widths come from metadata alone."""
        pad = Pad(time=(0.008, 0.012), distance="fft")
        out, plan = pad.get_metadata(random_patch.drop_data())
        assert out.shape == (300, 2005)
        assert plan == {"pad_width": ((0, 0), (2, 3))}

    def test_only_constant_mode(self, random_patch):
        """Any other mode is refused before data are read."""
        with pytest.raises(ParameterError, match="reflect"):
            Pad(time=1, samples=True, mode="reflect").get_metadata(random_patch)
        with pytest.raises(ParameterError, match="reflect"):
            random_patch.pad(time=1, samples=True, mode="reflect")

    @pytest.mark.parametrize(
        ("dtype", "value"),
        [("int32", 0.5), ("int32", np.nan), ("uint8", -1), ("float32", 1j)],
    )
    def test_value_the_data_cannot_hold(self, random_patch, dtype, value):
        """A value the padding would change is refused."""
        patch = random_patch.new(data=np.ones(random_patch.shape, dtype=dtype))
        with pytest.raises(ParameterError, match="Cannot fill data of dtype"):
            patch.pad(time=1, samples=True, constant_values=value)

    @pytest.mark.parametrize(
        ("dtype", "value"),
        [("int32", 7.0), ("float32", 0.1), ("float32", np.nan), ("datetime64[ns]", 0)],
    )
    def test_value_the_data_hold(self, random_patch, dtype, value):
        """A value of another type which the data hold goes in as it is."""
        data = np.ones(random_patch.shape, dtype=dtype)
        patch = random_patch.new(data=data)
        out = patch.pad(time=1, samples=True, constant_values=value)
        expected = np.asarray(value).astype(dtype)
        assert out.data.dtype == dtype
        assert np.array_equal(out.data[0, 0], expected, equal_nan=True)

    def test_dtype_without_a_numpy_name(self, random_patch):
        """A dtype NumPy cannot name, as torch's bfloat16, isn't checked."""
        unnamed = object()
        meta = random_patch.drop_data().new(dtype=unnamed)
        pipe = dc.Pipeline().pad(time=1, samples=True, constant_values=1)
        assert pipe(meta).dtype is unnamed

    def test_unused_value(self, random_patch):
        """Where no sample is added, the value isn't checked."""
        patch = random_patch.new(data=np.ones(random_patch.shape, dtype="int32"))
        out = patch.pad(time=0, samples=True, constant_values=0.5)
        assert np.array_equal(out.data, patch.data)
        empty = patch.select(distance=(0, 0), samples=True)
        assert empty.pad(time=1, samples=True, constant_values=0.5).size == 0

    def test_integer_data_stay_integer(self, random_patch):
        """Padding int data with an int keeps the dtype."""
        ints = random_patch.new(data=np.ones(random_patch.shape, dtype=np.int32))
        out = ints.pad(time=1, samples=True, constant_values=7)
        assert out.dtype == np.int32
        assert (np.asarray(out.data)[:, 0] == 7).all()


class TestConj:
    """Tests for complex conjugate."""

    def test_imaginary_part_reversed(self, random_dft_patch):
        """Ensure the imaginary part of the array is reversed."""
        imag1 = np.imag(random_dft_patch.data)
        conj = random_dft_patch.conj()
        imag2 = np.imag(conj.data)
        assert np.allclose(imag1, -imag2)


class TestRoll:
    """Test cases for patch roll method."""

    def test_time_roll(self, random_patch):
        """Test basic sample roll."""
        rand_patcht = random_patch.transpose("time", ...)
        rolled_patch = rand_patcht.roll(time=5, samples=True)
        assert rand_patcht.shape == rolled_patch.shape
        assert np.all(rand_patcht.data[0] == rolled_patch.data[5])

    def test_dist_roll(self, random_patch):
        """Test roll when samples=False."""
        rolled_patch = random_patch.roll(distance=30, samples=False)
        coord = random_patch.get_coord("distance")
        value = coord.get_sample_count(30)
        assert random_patch.shape == rolled_patch.shape
        assert np.all(random_patch.data[0] == rolled_patch.data[value])

    def test_coord_update_roll(self, random_patch):
        """Test roll when update_coord=True."""
        patcht = random_patch.transpose("time", ...)
        rolled_patch = patcht.roll(time=5, samples=True, update_coord=True)
        assert (
            patcht.coords.get_array("time")[0]
            == rolled_patch.coords.get_array("time")[5]
        )

    def test_dist_coord_roll(self, random_patch):
        """Test roll when samples=False and coords will be updated."""
        rolled_patch = random_patch.roll(distance=30, samples=False, update_coord=True)
        coord = random_patch.get_coord("distance")
        value = coord.get_sample_count(30)
        assert (
            random_patch.coords.get_array("distance")[0]
            == rolled_patch.coords.get_array("distance")[value]
        )

    def test_negative_value_roll(self):
        """A negative roll in coordinate units rolls back as samples do."""
        patch = dc.Patch(
            data=np.arange(10.0), coords={"time": np.arange(10.0)}, dims=("time",)
        )
        expected = patch.roll(time=-1, samples=True).data
        assert np.all(expected == np.roll(np.arange(10.0), -1))
        assert np.all(patch.roll(time=-1.0).data == expected)


class TestWhere:
    """Tests for the where method of Patch."""

    def test_where_with_boolean_array(self, random_patch):
        """Test where with a boolean array condition."""
        condition = random_patch.data > random_patch.data.mean()
        result = random_patch.where(condition)

        # Check that the result has the same shape
        assert result.shape == random_patch.shape

        # Check that values where condition is True are preserved
        assert np.allclose(result.data[condition], random_patch.data[condition])

        # Check that values where condition is False are NaN
        assert np.all(np.isnan(result.data[~condition]))

    def test_where_with_other_value(self, random_patch):
        """Test where with a replacement value."""
        condition = random_patch.data > 0
        other_value = -999
        result = random_patch.where(condition, other=other_value)

        # Check that values where condition is True are preserved
        assert np.allclose(result.data[condition], random_patch.data[condition])

        # Check that values where condition is False are replaced
        assert np.all(result.data[~condition] == other_value)

    def test_where_with_patch_condition(self, random_patch):
        """Test where with another patch as condition."""
        boolean_data = (random_patch.data > random_patch.data.mean()).astype(bool)
        boolean_patch = random_patch.new(data=boolean_data)
        result = random_patch.where(boolean_patch, other=0)

        # Check that the result has the same shape
        assert result.shape == random_patch.shape

        # Check that values where condition is True are preserved
        true_mask = boolean_data
        assert np.allclose(result.data[true_mask], random_patch.data[true_mask])

        # Check that values where condition is False are 0
        false_mask = ~boolean_data
        assert np.all(result.data[false_mask] == 0)

    def test_where_preserves_metadata(self, random_patch):
        """Test that where preserves patch metadata."""
        condition = random_patch.data > 0
        result = random_patch.where(condition)

        # Check that coordinates are preserved
        assert result.coords == random_patch.coords

        # Check that dimensions are preserved
        assert result.dims == random_patch.dims

        # Check that attributes are preserved (except the ones the
        # decorator maintains: history, and the ids which say what was
        # done to the data).
        managed = {"history", "data_id"}
        assert result.attrs.model_dump(exclude=managed) == (
            random_patch.attrs.model_dump(exclude=managed)
        )

    def test_where_non_boolean_condition_raises(self, random_patch):
        """Test that non-boolean condition raises ValueError."""
        non_boolean_condition = random_patch.data  # Not boolean

        with pytest.raises(ValueError, match="Condition must be a boolean array"):
            random_patch.where(non_boolean_condition)

    def test_where_broadcasts_condition(self, random_patch):
        """Test that condition can be broadcast to patch shape."""
        # Create a condition that can be broadcast to the full shape
        # Create a boolean array that matches the first dimension
        condition = np.ones(random_patch.shape[0], dtype=bool)
        condition[0] = False  # Make first element False

        # This should broadcast across the second dimension
        result = random_patch.where(condition[:, np.newaxis], other=-1)
        assert result.shape == random_patch.shape

        # Check that first row is all -1 and others are preserved
        assert np.all(result.data[0, :] == -1)
        assert np.allclose(result.data[1:, :], random_patch.data[1:, :])

    def test_where_with_broadcastable_patch_other(self, random_patch):
        """Test where with a broadcastable patch as other parameter."""
        # Get the actual dimensions of the patch to create the right broadcasting
        broadcastable_patch1 = random_patch.mean("distance").squeeze()
        broadcastable_patch2 = random_patch.mean("time").squeeze()

        # Create condition
        condition = random_patch.data > random_patch.data.mean()

        for castable in [broadcastable_patch1, broadcastable_patch2]:
            result = random_patch.where(condition, other=castable)
            assert result.shape == random_patch.shape
            # Check that values where condition is True are preserved
            assert np.allclose(result.data[condition], random_patch.data[condition])
            # Check that values where condition is False come from the broadcasted other
            false_mask = ~condition
            # The exact values depend on how the broadcasting worked
            assert np.all(
                ~np.isnan(result.data[false_mask])
            )  # Should have valid values

    def test_where_checks_kind(self, random_patch):
        """Masks and fills must be the same kind, like any other operand."""
        vel = random_patch.update_attrs(data_type="velocity")
        # data_type is not kind, so a mask from a processed patch is fine.
        out = vel.where(vel.standardize("time") > 0, other=vel.full(0))
        assert out.attrs.data_type == "velocity"
        other = random_patch.update_attrs(tag="other")
        with pytest.raises(IncompatiblePatchError, match="not the same kind"):
            random_patch.where(other > 0)

    def test_where_with_misaligned_coords(self, random_patch):
        """Test where with condition patch having misaligned coordinates."""
        # Create a subset of the original patch with partial overlap
        time_coord = random_patch.coords.get_array("time")
        # Take only part of the time coordinates to create a partial overlap
        partial_time = time_coord[10:20]  # Use a subset

        # Create a boolean condition patch with partial time coordinates
        shifted_patch = random_patch.new(
            coords={
                "time": partial_time,
                "distance": random_patch.coords.get_array("distance"),
            },
            data=(random_patch.data[:, 10:20] > random_patch.data[:, 10:20].mean()),
        )

        # This should work with coordinate alignment (union)
        result = random_patch.where(shifted_patch, other=0)

        # The result should have the union of coordinates and correct shape
        assert result is not None
        assert isinstance(result.data, np.ndarray)
        # After alignment, coords should have the overlapping range
        result_time = result.coords.get_array("time")
        partial_time_len = len(partial_time)
        assert len(result_time) == partial_time_len

    def test_where_both_cond_and_other_misaligned(self, random_patch):
        """Test where with both condition and other patches having misaligned coords."""
        # Create condition patch with partial time overlap (first part)
        time_coord = random_patch.coords.get_array("time")
        cond_time = time_coord[5:15]  # indices 5-14

        condition_patch = random_patch.new(
            coords={
                "time": cond_time,
                "distance": random_patch.coords.get_array("distance"),
            },
            data=(random_patch.data[:, 5:15] > random_patch.data[:, 5:15].mean()),
        )

        # Create other patch with different partial time overlap (shifted range)
        other_time = time_coord[8:18]  # indices 8-17, overlaps with condition
        other_patch = random_patch.new(
            coords={
                "time": other_time,
                "distance": random_patch.coords.get_array("distance"),
            },
            data=random_patch.data[:, 8:18] * 0.5,  # Use different values
        )

        # This should work with coordinate alignment handling both patches
        result = random_patch.where(condition_patch, other=other_patch)

        # The result should have coordinates that are the intersection of all three
        assert result is not None
        assert isinstance(result.data, np.ndarray)

        # After alignment, the time coordinate should be the intersection
        result_time = result.coords.get_array("time")
        # The intersection of [5:15], [8:18], and full range should be [8:15]
        expected_overlap_len = 7  # indices 8, 9, 10, 11, 12, 13, 14
        assert len(result_time) == expected_overlap_len

        # Verify the actual time values match the expected overlap
        expected_time_values = time_coord[8:15]
        assert np.array_equal(result_time, expected_time_values)


class TestFlip:
    """Test for flipping patch."""

    def test_flipped_time(self, random_patch):
        """Test basic properties of flipped patch."""
        flipped_patch = random_patch.flip("time")

        # Dimensions and shape should be the same.
        assert flipped_patch.data.shape == random_patch.shape
        assert flipped_patch.dims == random_patch.dims

        # Time coord should have reversed.
        flipped_time = flipped_patch.coords.get_array("time")
        time = random_patch.get_array("time")
        assert np.all(flipped_time == time[::-1])

    def test_flipped_time_and_distance(self, random_patch):
        """Test basic properties of flipped patch."""
        flipped_patch = random_patch.flip("time", "distance")

        # Dimensions and shape should be the same.
        assert flipped_patch.data.shape == random_patch.shape
        assert flipped_patch.dims == random_patch.dims

        # Time and distance should have reversed.
        flipped_time = flipped_patch.coords.get_array("time")
        time = random_patch.get_array("time")
        assert np.all(flipped_time == time[::-1])
        flipped_distance = flipped_patch.coords.get_array("distance")
        distance = random_patch.get_array("distance")
        assert np.all(flipped_distance == distance[::-1])

    def test_no_coords(self, random_patch):
        """Ensure coord doesn't change with flip_coords=False"""
        flipped_patch = random_patch.flip("time", flip_coords=False)
        assert flipped_patch.get_coord("time") == random_patch.get_coord("time")

    def test_flip_reverses_data_time(self, random_patch):
        """Test that data is actually reversed along time axis."""
        axis = random_patch.get_axis("time")
        out = random_patch.flip("time")
        expected = np.flip(random_patch.data, axis=axis)
        assert np.array_equal(out.data, expected)

    def test_double_flip_restores(self, random_patch):
        """Test that double flipping restores original patch."""
        out = random_patch.flip("time").flip("time")
        assert random_patch.equals(out)

    def test_flip_coords_false_reverses_data_only(self, random_patch):
        """Test that flip_coords=False only reverses data, not coordinates."""
        axis = random_patch.get_axis("time")
        out = random_patch.flip("time", flip_coords=False)
        assert np.array_equal(out.data, np.flip(random_patch.data, axis=axis))
        assert out.get_coord("time") == random_patch.get_coord("time")

    def test_no_op(self, random_patch):
        """Ensure passing no dims does nothing."""
        out = random_patch.flip()
        assert out is random_patch


class TestFull:
    """Tests for creating patches filled with a single value."""

    def test_full_1(self, random_patch):
        """Ensure a patch can be created with 1s."""
        patch = random_patch.full(1.0)
        assert patch.coords == random_patch.coords
        assert np.allclose(patch.data, 1.0)

    def test_broadcastable_fill(self, random_patch):
        """A fill value which broadcasts to the patch's shape is filled in."""
        row = np.arange(random_patch.shape[-1], dtype=np.float64)
        patch = random_patch.full(row)
        expected = np.full(random_patch.shape, row)
        assert np.allclose(patch.data, expected)
        assert patch.data.dtype == expected.dtype


class TestDemedian:
    """Tests for demedian of data."""

    @pytest.mark.parametrize("dim", ["time", "distance"])
    def test_demedian(self, random_patch, dim):
        """Ensure detrending removes median."""
        new = random_patch.new(data=random_patch.data + 10)
        # perform detrend, ensure all mean values are close to zero
        dem = new.demedian(dim=dim)
        medians = np.median(dem.data, axis=dem.get_axis(dim))
        assert np.allclose(medians, 0)

    @pytest.mark.parametrize("dim", ["time", "distance"])
    def test_nan_does_not_contaminate_slice(self, random_patch, dim):
        """A single NaN should not blank every value sharing its slice."""
        patch = _patch_with_nan(random_patch)
        out = patch.demedian(dim=dim)
        assert np.isnan(out.data).sum() == 1
        medians = np.nanmedian(out.data, axis=out.get_axis(dim))
        assert np.allclose(medians, 0)


class TestDemean:
    """Tests for demean of data."""

    @pytest.mark.parametrize("dim", ["time", "distance"])
    def test_demean(self, random_patch, dim):
        """Ensure detrending removes mean."""
        new = random_patch.new(data=random_patch.data + 10)
        # perform detrend, ensure all mean values are close to zero
        dem = new.demean(dim=dim)
        means = np.mean(dem.data, axis=dem.get_axis(dim))
        assert np.allclose(means, 0)

    @pytest.mark.parametrize("dim", ["time", "distance"])
    def test_nan_does_not_contaminate_slice(self, random_patch, dim):
        """A single NaN should not blank every value sharing its slice."""
        patch = _patch_with_nan(random_patch)
        out = patch.demean(dim=dim)
        assert np.isnan(out.data).sum() == 1
        means = np.nanmean(out.data, axis=out.get_axis(dim))
        assert np.allclose(means, 0)


class TestWhereMetadata:
    """Where works out the aligned result from metadata alone."""

    def test_partial_condition(self, random_patch):
        """A condition covering part of the patch narrows the result to it."""
        cond = random_patch.isel(distance=slice(10, 200)) > 0.5
        out, _ = Where(cond=cond).get_metadata(random_patch.drop_data())
        assert out.shape == (190, 2000)
        assert out.dtype == random_patch.where(cond).dtype == np.float64

    def test_integers_filled_with_nan(self, random_patch):
        """A NaN fill promotes integers; the metadata predicts it without data."""
        ints = random_patch.new(data=np.ones(random_patch.shape, dtype=np.int32))
        out, _ = Where(cond=ints.data > 0).get_metadata(ints.drop_data())
        assert out.dtype == ints.where(ints.data > 0).dtype == np.float64

    def test_transposed_condition(self, random_patch):
        """A condition in the other dimension order is transposed to fit."""
        out = random_patch.where(random_patch.transpose() > 0.5)
        expected = np.where(random_patch.data > 0.5, random_patch.data, np.nan)
        assert np.array_equal(out.data, expected, equal_nan=True)

    def test_aligns_as_arithmetic_does(self, random_patch):
        """Where and arithmetic align a shifted, transposed, narrowed patch alike."""
        other = random_patch.transpose().isel(time=slice(10, 1500), distance=slice(5))
        mine, theirs = align_patch_coords(random_patch, other)
        kept = random_patch.where(other > -np.inf)
        filled = random_patch.where(other < -np.inf, other=other)
        assert kept.coords == mine.coords == (random_patch + other).coords
        assert np.array_equal(kept.data, mine.data)
        assert np.array_equal(filled.data, theirs.data)

    def test_datetime_other(self, random_patch):
        """Datetime data are filled from a datetime patch."""
        offsets = (random_patch.data * 1e6).astype("timedelta64[us]")
        times = random_patch.new(data=np.datetime64("2020-01-01") + offsets)
        later = times.new(data=times.data + np.timedelta64(1, "s"))
        out = times.where(random_patch > 0.5, other=later)
        expected = np.where(random_patch.data > 0.5, times.data, later.data)
        assert np.array_equal(out.data, expected)

    def test_string_other(self, random_patch):
        """String data are filled from a string patch."""
        strings = random_patch.new(data=np.where(random_patch.data > 0.5, "a", "b"))
        other = strings.new(data=np.full(strings.shape, "c"))
        out = strings.where(random_patch > 0.5, other=other)
        assert np.array_equal(out.data, np.where(strings.data == "a", "a", "c"))

    def test_other_on_another_backend(self, random_patch):
        """An other patch on another backend fills numpy data."""
        xp = pytest.importorskip("array_api_strict")
        other = random_patch.new(data=xp.asarray(random_patch.data * 0))
        out = random_patch.where(random_patch.data > 0.5, other=other)
        expected = np.where(random_patch.data > 0.5, random_patch.data, 0)
        assert np.array_equal(out.data, expected)

    def test_plan_holds_only_alignment(self, random_patch):
        """The plan says how to align the operands, never carrying their data."""
        cond = random_patch.transpose().isel(time=slice(10, 1500)) > 0.5
        other = random_patch.isel(distance=slice(5, None))
        _, plan = Where(cond=cond, other=other).get_metadata(random_patch.drop_data())
        assert all(_is_plain(x) for x in plan.values())
        flat = str(plan)
        assert "array" not in flat and plan["cond_steps"] and plan["other_steps"]

    def test_dask_condition_stays_lazy(self, random_patch):
        """A lazy condition is read only when the lazy result is computed."""
        dask_array = pytest.importorskip("dask.array")
        reads = []

        def count(block):
            reads.append(block.shape)
            return block

        data = np.asarray(random_patch.data)
        lazy = dask_array.from_array(data, chunks=(100, 500))
        patch = random_patch.new(data=lazy)
        cond_data = (lazy > 0.5).map_blocks(count, meta=np.empty((0, 0), bool))
        cond = random_patch.new(data=cond_data).transpose()
        out = patch.where(cond, other=0)
        assert not reads
        assert isinstance(out.data, dask_array.Array)
        assert np.array_equal(np.asarray(out.data), np.where(data > 0.5, data, 0))
        assert reads


class TestDropnaNoop:
    """Dropping nothing is no operation."""

    def test_nothing_to_drop_is_the_patch(self, random_patch):
        """The patch comes back itself, with nothing recorded."""
        assert random_patch.dropna("time") is random_patch

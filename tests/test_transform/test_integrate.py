"""Module for performing integrations."""

from __future__ import annotations

import numpy as np
import pytest

import dascore as dc
import dascore.proc.coords
from dascore.exceptions import CoordError
from dascore.transform.integrate import Integrate, integrate
from dascore.units import get_quantity
from dascore.utils.misc import broadcast_for_index
from dascore.utils.time import to_float


@pytest.fixture(scope="session")
def ones_patch(random_patch):
    """Return a patch of ones with normal axis."""
    array = np.ones_like(random_patch.data)
    return random_patch.new(data=array)


class TestIndefiniteIntegrals:
    """Tests for indefinite integrals."""

    @pytest.fixture(scope="class")
    def simple_func_patch(self, random_patch):
        """Create a simple function patch for testing. f(x) = x + 1."""
        time = np.arange(100) * 0.1
        data = time[:, None] + 1
        out = dc.Patch(
            data=data,
            coords={"time": time, "other": np.array([1])},
            dims=("time", "other"),
        )
        return out

    def test_indef_integration(self, ones_patch):
        """Happy path for default time/distance integrals."""
        for dim in ones_patch.dims:
            patch = integrate(ones_patch, dim=dim, definite=False)
            ax = patch.get_axis(dim)
            # We expect slice not on axis to be the identical
            non_dim_indexer = broadcast_for_index(
                len(patch.dims), ax, slice(None, None), fill=slice(0, 1)
            )
            first_along_axis = patch.data[non_dim_indexer]
            assert np.allclose(patch.data, first_along_axis)
            # the values along the axis of integration should strictly increase.
            # (because they are all 1s)
            flat = np.squeeze(first_along_axis)
            assert np.allclose(flat, np.sort(flat))

    def test_integrate_non_evenly_sampled(self, wacky_dim_patch):
        """Ensure we can integrate along non-evenly sampled dims."""
        out = wacky_dim_patch.integrate(dim="time", definite=False)
        assert isinstance(out, dc.Patch)

    def test_units(self, random_patch):
        """Ensure output units are as expected."""
        patch = random_patch.set_units("m/s")
        dims = ("time", "distance")
        expected_units = ("s", "m")
        for dim, eu in zip(dims, expected_units):
            out = patch.integrate(dim=dim)
            data_units1 = get_quantity(patch.attrs.data_units)
            data_units2 = get_quantity(out.attrs.data_units)
            assert data_units2 == (data_units1 * get_quantity(eu))
            for dim in patch.dims:
                coord1 = patch.get_coord(dim)
                coord2 = patch.get_coord(dim)
                assert coord2.units == coord1.units

    def test_simple_func(self, simple_func_patch):
        """Ensure the values are approximate correct for a simple function."""
        out = simple_func_patch.integrate(dim="time", definite=False)
        time = simple_func_patch.get_coord("time").values
        expected = (time**2) / 2 + time
        data_out = out.data.flatten()
        assert np.allclose(expected, data_out)

    def test_integrate_multiple_dims_matches_sequential(self):
        """Indefinite multi-dim integration should compose axis integrals."""
        data = np.arange(12, dtype=float).reshape(3, 4)
        coords = {"distance": np.arange(3), "time": np.arange(4)}
        patch = dc.Patch(data=data, coords=coords, dims=("distance", "time"))

        out = patch.integrate(dim=("distance", "time"), definite=False)
        expected = patch.integrate(dim="distance", definite=False).integrate(
            dim="time", definite=False
        )

        np.testing.assert_allclose(out.data, expected.data)


class TestDefiniteIntegration:
    """Test case for definite path integration."""

    def test_simple_integration(self, ones_patch):
        """Ensure simple integration works."""
        patch = ones_patch
        for dim in patch.dims:
            ax = patch.get_axis(dim)
            out = patch.integrate(dim=dim, definite=True)
            assert out.shape[ax] == 1
            step = to_float(patch.get_coord(dim).step)
            trap_name = "trapezoid" if hasattr(np, "trapezoid") else "trapz"
            trap = getattr(np, trap_name)
            expected_data = trap(patch.data, dx=step, axis=ax)
            ndims = len(patch.dims)
            indexer = broadcast_for_index(ndims, ax, None)
            assert np.allclose(out.data, expected_data[indexer])
            # Since the patch is just ones all values should equal the
            # dimensional length when dx == 1
            if dim == "distance" and np.isclose(patch.get_coord(dim).step, 1):
                assert np.allclose(out.data, patch.shape[ax] - 1)

    def test_units(self, random_patch):
        """Ensure data units are updated and coord units are unchanged."""
        patch = random_patch.set_units("m/s")
        out = patch.integrate(dim="time", definite=True)
        data_units1 = get_quantity(patch.attrs.data_units)
        data_units2 = get_quantity(out.attrs.data_units)
        assert data_units2 == (data_units1 * get_quantity("s"))
        for dim in patch.dims:
            coord1 = patch.get_coord(dim)
            coord2 = patch.get_coord(dim)
            assert coord2.units == coord1.units

    def test_integrate_all_dims(self, random_patch):
        """Ensure all dims can be integrated."""
        out = random_patch.integrate(dim=None, definite=True)
        assert out.shape == tuple([1] * len(random_patch.shape))

    def test_integrate_non_evenly_sampled_dim(self, wacky_dim_patch):
        """Simple test to integrate along non-evenly sampled dimension."""
        out = wacky_dim_patch.integrate(dim="time", definite=True)
        assert isinstance(out, dc.Patch)

    @pytest.mark.parametrize("count", (4, 5))
    def test_label_of_whole_numbers(self, count):
        """The mean of whole-number labels is no whole number. See #1858."""
        labels = np.arange(count)
        patch = dc.Patch(np.ones(count), {"channel": labels}, ("channel",))
        coord = patch.integrate("channel", definite=True).get_coord("channel")
        assert coord.values.tolist() == [labels.mean()] and coord.dtype == np.float64


class TestDataType:
    """An integral is a derivative read backwards, data_type included."""

    @pytest.mark.parametrize(
        ("dim", "start", "expected"),
        (
            ("time", "strain_rate", "strain"),
            ("time", "acceleration", "velocity"),
            ("time", "velocity", "displacement"),
            ("distance", "strain", "displacement"),
            ("distance", "strain_rate", "velocity"),
        ),
    )
    def test_known_pairs(self, random_patch, dim, start, expected):
        """An integral of a known type is the type it is known to give."""
        patch = random_patch.update_attrs(data_type=start)
        assert patch.integrate(dim).attrs.data_type == expected

    def test_unknown_type_is_cleared(self, random_patch):
        """An integral with no name here carries no label at all."""
        patch = random_patch.update_attrs(data_type="temperature")
        assert patch.integrate("time").attrs.data_type == ""

    def test_definite_integral_maps_too(self, random_patch):
        """Collapsing a dimension is still an integral along it."""
        patch = random_patch.update_attrs(data_type="strain_rate")
        out = patch.integrate("time", definite=True)
        assert out.attrs.data_type == "strain"

    def test_phase_rate_becomes_phase(self, random_patch):
        """The pair differentiate states forwards, read backwards."""
        patch = random_patch.update_attrs(data_type="phase_rate")
        assert patch.integrate("time").attrs.data_type == "phase"

    def test_round_trip(self, random_patch):
        """Differentiating then integrating gives the type back."""
        patch = random_patch.update_attrs(data_type="strain")
        out = patch.differentiate("time").integrate("time")
        assert out.attrs.data_type == "strain"


class TestNumericalIntegrals:
    """Analytic expectations for dtype and axis handling."""

    @pytest.mark.parametrize("definite", [False, True])
    @pytest.mark.parametrize("dtype", [np.int64, np.bool_])
    def test_no_dimensions(self, definite, dtype):
        """An empty dimension selection preserves the original data exactly."""
        data = np.array([2**53 + 1, 1 - 2**53], dtype=dtype)
        patch = dc.Patch(
            data=data, coords={"distance": np.arange(2)}, dims=("distance",)
        )
        out = patch.integrate((), definite=definite)
        np.testing.assert_array_equal(out.data, data)
        assert out.data.dtype == dtype
        assert out.coords == patch.coords

    @pytest.mark.parametrize("definite", [False, True])
    @pytest.mark.parametrize("dtype", [np.int8, np.uint8, np.int64, np.bool_])
    def test_integer_data(self, definite, dtype):
        """Promote before adding samples, preserving fractional areas."""
        data = np.array([0, 1, 1, 0], dtype=dtype)
        patch = dc.Patch(
            data=data, coords={"distance": np.arange(4)}, dims=("distance",)
        )
        out = patch.integrate("distance", definite=definite)
        expected = np.array([0, 0.5, 1.5, 2])
        np.testing.assert_array_equal(out.data, expected[-1:] if definite else expected)
        assert out.data.dtype == np.float64
        np.testing.assert_array_equal(patch.data, data)

    @pytest.mark.parametrize("definite", [False, True])
    @pytest.mark.parametrize("dtype", [np.int8, np.uint8])
    def test_integer_overflow(self, definite, dtype):
        """Narrow integer sample sums must not overflow before promotion."""
        data = np.full(4, 100 if dtype == np.int8 else 200, dtype=dtype)
        patch = dc.Patch(
            data=data, coords={"distance": np.arange(4)}, dims=("distance",)
        )
        expected = np.arange(4, dtype=float) * float(data[0])
        out = patch.integrate("distance", definite=definite)
        np.testing.assert_array_equal(out.data, expected[-1:] if definite else expected)

    @pytest.mark.parametrize("definite", [False, True])
    @pytest.mark.parametrize(
        "dtype", [np.float32, np.float64, np.complex64, np.complex128]
    )
    def test_inexact_data(self, definite, dtype):
        """Floating precision and imaginary components survive integration."""
        value = 1 + 2j if np.issubdtype(dtype, np.complexfloating) else 1
        patch = dc.Patch(
            data=np.full(4, value, dtype=dtype),
            coords={"distance": np.arange(4)},
            dims=("distance",),
        )
        expected = np.arange(4) * value
        out = patch.integrate("distance", definite=definite)
        np.testing.assert_array_equal(out.data, expected[-1:] if definite else expected)
        if not definite:
            assert out.data.dtype == dtype

    @pytest.mark.parametrize("width", [2, 3])
    @pytest.mark.parametrize("axis", [0, 1, 2])
    def test_uneven_axis(self, width, axis):
        """Uneven intervals weight the named axis in any array position."""
        distance = np.array([0, 1, 3, 6])
        patch = dc.Patch(
            data=np.ones((4, 2, width)),
            coords={"distance": distance, "x": np.arange(2), "y": np.arange(width)},
            dims=("distance", "x", "y"),
        )
        dims = ["x", "y"]
        dims.insert(axis, "distance")
        out = patch.transpose(*dims).integrate("distance").transpose(*patch.dims)
        expected = np.broadcast_to(distance[:, None, None], patch.shape)
        np.testing.assert_array_equal(out.data, expected)
        np.testing.assert_array_equal(out.data, patch.integrate("distance").data)

    def test_multiple_uneven_axes(self):
        """Integrating a constant over two uneven axes gives their product."""
        x, y = np.array([0, 1, 3, 6]), np.array([0, 2, 5])
        patch = dc.Patch(data=np.ones((4, 3)), coords={"x": x, "y": y}, dims=("x", "y"))
        out = patch.integrate(None)
        np.testing.assert_array_equal(out.data, x[:, None] * y[None, :])

    def test_fine_datetime_spacing(self):
        """Nanosecond spacing of irregular modern times is kept, not rounded."""
        offsets = np.array([0, 100, 400, 900])
        time = np.datetime64("2026-01-01", "ns") + offsets.astype("m8[ns]")
        patch = dc.Patch(data=np.ones(4), coords={"time": time}, dims=("time",))
        out = patch.integrate("time")
        np.testing.assert_allclose(out.data, offsets / 1e9)


class TestSinglePrecision:
    """Single data are summed in double, then given back in single."""

    @pytest.fixture(scope="class")
    def long_ones(self):
        """Return ones over a million float32 samples at 1 kHz, time first."""
        n = 1_000_000
        time = np.datetime64("2024-01-01") + np.arange(n) * np.timedelta64(1, "ms")
        coords = {"time": time, "distance": [0.0, 1.0]}
        data = np.ones((n, 2), np.float32)
        return dc.Patch(data=data, coords=coords, dims=("time", "distance"))

    @pytest.mark.parametrize("definite", [False, True])
    def test_long_record(self, long_ones, definite):
        """A long record keeps double's accuracy."""
        out = long_ones.integrate("time", definite=definite)
        assert out.dtype == np.float32
        assert out.data[-1, 0] == pytest.approx(999.999, rel=1e-6)

    @pytest.mark.parametrize("definite", [False, True])
    def test_samples_summed_in_double(self, definite):
        """Two samples whose sum single cannot hold give a finite area."""
        coords = {"time": np.array([0, 1e-38])}
        data = np.array([2e38, 2e38], np.float32)
        patch = dc.Patch(data=data, coords=coords, dims=("time",))
        out = patch.integrate("time", definite=definite)
        assert out.dtype == np.float32 and out.data[-1] == pytest.approx(2)

    def test_uneven_axis(self):
        """A definite integral along uneven labels is single too."""
        coords = {"distance": np.array([0.0, 1, 3, 6])}
        patch = dc.Patch(data=np.ones(4, np.float32), coords=coords, dims=("distance",))
        out = patch.integrate("distance", definite=True)
        assert out.dtype == np.float32 and out.data[0] == 6


class TestHoles:
    """Integration must not integrate across a coordinate hole."""

    @pytest.mark.parametrize("definite", [True, False])
    def test_holes_raise(self, holed_patch, definite):
        """More than one segment raises, naming the fixes."""
        with pytest.raises(CoordError, match=r"segments.*fill_gaps.*split_gaps"):
            holed_patch.integrate("time", definite=definite)

    def test_jitter_computes(self, jittered_patch, jittered_grid):
        """One list of labels is an irregular axis, computed on by its labels."""
        out = jittered_patch.integrate("time")
        labels = jittered_patch.get_array("time")
        expected = np.trapezoid(jittered_patch.data[0], labels)
        assert np.isclose(out.data[0, -1], expected)
        # the spacing of the labels, not of the step, shows in the result
        assert not np.allclose(out.data, jittered_grid.integrate("time").data)

    def test_stepless_runs(self, stepless_seam_patch):
        """Step-less labels are an irregular axis, integrated by label spacing."""
        out = stepless_seam_patch.integrate("time", definite=True)
        assert np.allclose(out.data, 79.5)


class TestNaN:
    """NaN samples are treated as missing, like nansum."""

    @pytest.fixture()
    def gap_patch(self):
        """The example patch with a NaN gap in time and an all-NaN trace."""
        patch = dc.get_example_patch()
        data = patch.data.copy()
        data[:, 100:110] = np.nan
        data[0] = np.nan
        return patch.update(data=data)

    def test_definite(self, gap_patch):
        """The definite integral is the sum of the integrals of the finite parts."""
        data, dt = gap_patch.data, to_float(gap_patch.get_coord("time").step)
        expected = np.trapezoid(data[:, :100], dx=dt, axis=1) + np.trapezoid(
            data[:, 110:], dx=dt, axis=1
        )
        out = gap_patch.integrate("time", definite=True).data[:, 0]
        np.testing.assert_allclose(out[1:], expected[1:])
        assert out[0] == 0

    def test_indefinite(self, gap_patch):
        """Accumulation carries on past the gap and ends at the definite value."""
        out = gap_patch.integrate("time").data
        definite = gap_patch.integrate("time", definite=True).data
        assert np.isnan(out[:, 100:110]).all()
        assert np.isfinite(out[1:, 110:]).all()
        assert np.isnan(out[0]).all()
        np.testing.assert_allclose(out[1:, -1:], definite[1:])

    def test_single_sample(self):
        """A NaN sample on a one-sample axis stays NaN."""
        patch = dc.Patch(data=np.array([np.nan]), coords={"time": [0.0]}, dims=["time"])
        assert np.isnan(patch.integrate("time").data).all()


class TestIntegrateMetadata:
    """The integral's metadata is worked out without the data."""

    def test_definite_coords_from_metadata(self, random_patch):
        """A definite integral collapses its dimension in the metadata alone."""
        out, _ = Integrate(dim="time", definite=True).get_metadata(
            random_patch.drop_data()
        )
        time = random_patch.get_array("time")
        assert out.shape[out.get_axis("time")] == 1
        # Evenly sampled, so the mean time is the midpoint, to float rounding.
        midpoint = time[0] + (time[-1] - time[0]) / 2
        gap = out.get_coord("time").values[0] - midpoint
        assert abs(gap) < np.timedelta64(1, "us")
        assert out.coords.get_array("pre_integrate_time_min")[0] == time[0]
        assert out.coords.get_array("pre_integrate_time_max")[0] == time[-1]

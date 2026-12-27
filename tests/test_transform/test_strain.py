"""Tests for converting velocity to strain-rate."""

from __future__ import annotations

import itertools
from fractions import Fraction

import numpy as np
import pytest

import dascore as dc
from dascore.exceptions import (
    CoordError,
    ParameterError,
    PatchAttributeError,
    UnitError,
)
from dascore.transform.strain import VelocityToStrainRateEdgeless
from dascore.units import get_quantity
from dascore.utils.patch_registry import call_operation_id


@pytest.fixture(scope="class")
def linear_velocity_patch(random_patch):
    """A patch increasing linearly along distance dimension."""
    ind = random_patch.get_axis("distance")
    dist_len = random_patch.shape[ind]
    new = np.arange(dist_len, dtype=np.float64)
    new_data: np.ndarray = np.broadcast_to(new[:, None], random_patch.shape)
    new_attrs = {"data_type": "velocity", "data_units": "m/s"}
    # make distance and odd, non 1, value to test normalization
    dist = random_patch.get_array("distance")
    out = random_patch.new(data=new_data, attrs=new_attrs)
    return out.update_coords(distance=dist * 1.23)


class TestStrainRateConversion:
    """Tests for converting velocity to strain-rate."""

    @pytest.fixture(scope="class")
    def patch_strain_rate_default(self, terra15_das_patch):
        """Return the default terra15 converted to strain rate."""
        return terra15_das_patch.velocity_to_strain_rate()

    def test_attrs(self, patch_strain_rate_default):
        """Ensure the attributes were updated with strain_rate."""
        attrs = patch_strain_rate_default.attrs
        assert attrs["data_type"] == "strain_rate"

    def test_data_different(self, patch_strain_rate_default, terra15_das_patch):
        """The data should have changed."""
        data1 = patch_strain_rate_default.data
        data2 = terra15_das_patch.data
        assert not np.all(np.equal(data1, data2))

    def test_raises_on_strain_rate(self, patch_strain_rate_default):
        """It does not make sense to apply this twice."""
        with pytest.raises(PatchAttributeError, match="velocity"):
            _ = patch_strain_rate_default.velocity_to_strain_rate()

    def test_update_units(self, patch_strain_rate_default, terra15_das_patch):
        """Ensure units are updated. See issue #144."""
        new_units = get_quantity(patch_strain_rate_default.attrs.data_units)
        old_units = get_quantity(terra15_das_patch.attrs.data_units)
        assert new_units != old_units
        assert new_units == old_units / get_quantity("m")

    def test_odd_step_multiple_raise(self, terra15_das_patch):
        """Ensure odd step multiples raise a parameter error."""
        msg = "must be even"
        with pytest.raises(ParameterError, match=msg):
            terra15_das_patch.velocity_to_strain_rate(step_multiple=1)

    def test_step_multiple(self, terra15_das_patch):
        """Ensure strain rate multiples > 2 are supported."""
        # Note: this is a bit of a weak test. However, since we just call
        # Patch.differentiate under the hood, and that is better tested
        # for supporting different step sizes, its probably sufficient.
        out1 = terra15_das_patch.velocity_to_strain_rate(step_multiple=2)
        assert isinstance(out1, dc.Patch)
        out2 = terra15_das_patch.velocity_to_strain_rate(step_multiple=4)
        assert isinstance(out2, dc.Patch)

    def test_integer_velocity(self):
        """Strided strain conversion preserves fractional integer derivatives."""
        patch = dc.Patch(
            data=np.arange(12, dtype=np.int64),
            coords={"distance": np.arange(12) * 2},
            dims=("distance",),
            attrs={"data_type": "velocity", "data_units": "m/s"},
        ).set_units(distance="m")
        out = patch.velocity_to_strain_rate(step_multiple=4)
        np.testing.assert_allclose(out.data, 0.5)
        assert out.data.dtype == np.float64
        assert out.attrs.data_type == "strain_rate"
        assert out.attrs.gauge_length == 8

    def test_gauge_multiple_removed(self, terra15_das_patch):
        """Ensure the removed parameter is rejected."""
        with pytest.raises(TypeError, match="gauge_multiple"):
            terra15_das_patch.velocity_to_strain_rate(gauge_multiple=1)

    def test_no_data_units(self, terra15_das_patch):
        """Ensure a patch with no data units still works."""
        patch = terra15_das_patch.update_attrs(data_units="").velocity_to_strain_rate()
        assert not patch.attrs.data_units

    def test_linear_patch(self, linear_velocity_patch):
        """Test conversion of analytical function."""
        step_mults = [2, 4, 6]
        order = [2, 4, 6]
        for step_mult, order in itertools.product(step_mults, order):
            if order > 2:  # Need findiff for orders > 2
                pytest.importorskip("findiff")
            step = linear_velocity_patch.get_coord("distance").step
            expected = 1.0 / step
            out1 = linear_velocity_patch.velocity_to_strain_rate(
                step_multiple=step_mult, order=order
            )
            assert np.allclose(out1.data, expected)

    def test_negative_step_multiple_raises(self, linear_velocity_patch):
        """Test that negative step_multiple raises an error."""
        patch = linear_velocity_patch
        # Negative step_multiple should raise an error
        with pytest.raises(ParameterError, match="must be positive"):
            patch.velocity_to_strain_rate(step_multiple=-2)

    def test_zero_step_multiple_raises(self, linear_velocity_patch):
        """Test that zero step_multiple raises an error."""
        patch = linear_velocity_patch
        # Zero step_multiple should raise an error
        with pytest.raises(ParameterError, match="must be positive"):
            patch.velocity_to_strain_rate(step_multiple=0)

    def test_positive_odd_step_multiple_raises(self, linear_velocity_patch):
        """Test that odd step_multiple still raises appropriate error."""
        patch = linear_velocity_patch
        # Odd step_multiple should raise the existing error about being even
        with pytest.raises(ParameterError, match="must be even"):
            patch.velocity_to_strain_rate(step_multiple=3)

    def test_positive_even_step_multiple_works(self, linear_velocity_patch):
        """Test that positive even step_multiple works correctly."""
        patch = linear_velocity_patch
        # This should work fine
        result = patch.velocity_to_strain_rate(step_multiple=2)
        assert result is not None
        assert result.attrs.data_type == "strain_rate"

    def test_operation_id(self):
        """Its kernel, differentiate's, keeps single data single: a new id."""
        called = call_operation_id(dc.transform.velocity_to_strain_rate, (2, 4))
        assert called == "0b215bb15e956b825555ed707c9831aa"


class TestStaggeredStrainRateConversion:
    """Tests for converting velocity to strain-rate with staggered function."""

    @pytest.fixture(scope="class")
    def patch_strain_rate_default(self, terra15_das_patch):
        """Return the default terra15 converted to strain rate."""
        return terra15_das_patch.velocity_to_strain_rate_edgeless()

    def test_attrs(self, patch_strain_rate_default):
        """Ensure the attributes were updated with strain_rate."""
        attrs = patch_strain_rate_default.attrs
        assert attrs["data_type"] == "strain_rate"

    def test_metadata_without_data(self, terra15_das_patch):
        """The staggered coordinates are worked out from the metadata alone."""
        meta = terra15_das_patch.drop_data()
        out, _ = VelocityToStrainRateEdgeless(step_multiple=3).get_metadata(meta)
        dist = terra15_das_patch.get_array("distance")
        midpoints = [(dist[i] + dist[i + 3]) / 2 for i in range(len(dist) - 3)]
        assert np.allclose(out.get_coord("distance").values, midpoints)
        assert out.get_coord("time") == meta.get_coord("time")

    def test_coords_odd_step(self, terra15_das_patch):
        """Ensure coords are staggered when step multiple is odd."""
        pre_dist = terra15_das_patch.get_array("distance")
        out = terra15_das_patch.velocity_to_strain_rate_edgeless(step_multiple=1)
        post_dist = out.get_array("distance")
        assert len(pre_dist) == len(post_dist) + 1
        expected = (pre_dist[1:] + pre_dist[:-1]) / 2
        assert np.allclose(post_dist, expected)

    def test_coords_even_step(self, terra15_das_patch):
        """The coords should be a subset of original when step is even."""
        pre_dist = terra15_das_patch.get_array("distance")
        out = terra15_das_patch.velocity_to_strain_rate_edgeless(step_multiple=2)
        post_dist = out.get_array("distance")
        assert len(pre_dist) == len(post_dist) + 2
        expected = pre_dist[1:-1]
        assert np.allclose(post_dist, expected)

    def test_raises_on_strain_rate(self, patch_strain_rate_default):
        """It does not make sense to apply this twice."""
        with pytest.raises(PatchAttributeError, match="velocity"):
            _ = patch_strain_rate_default.velocity_to_strain_rate_edgeless()

    @pytest.mark.parametrize("dtype", ["int8", "uint16", "int16", "int32"])
    @pytest.mark.parametrize("step_multiple", [1, 2])
    def test_whole_numbers(self, dtype, step_multiple):
        """A difference of whole numbers past their type doesn't wrap around."""
        info = np.iinfo(dtype)
        data = np.array([[info.min, info.max, info.min, info.min, info.max]], dtype)
        coords = {"time": [0], "distance": np.arange(5) * 2.0}
        attrs = {"data_type": "velocity"}
        patch = dc.Patch(data, coords, ("time", "distance"), attrs)
        out = patch.velocity_to_strain_rate_edgeless(step_multiple)
        floats = patch.new(data=data.astype(np.float64))
        expected = floats.velocity_to_strain_rate_edgeless(step_multiple)
        assert out.dtype == out.data.dtype == np.float64
        assert np.array_equal(out.data, expected.data)

    def test_update_units(self, patch_strain_rate_default, terra15_das_patch):
        """Ensure units are updated. See issue #144."""
        new_units = get_quantity(patch_strain_rate_default.attrs.data_units)
        old_units = get_quantity(terra15_das_patch.attrs.data_units)
        assert new_units != old_units
        assert new_units == old_units / get_quantity("m")

    def test_no_data_units(self, terra15_das_patch):
        """Ensure a patch with no data units still works."""
        patch = terra15_das_patch.update_attrs(
            data_units=""
        ).velocity_to_strain_rate_edgeless()
        assert not patch.attrs.data_units

    def test_linear_patch(self, linear_velocity_patch):
        """Test conversion of analytical function."""
        step = linear_velocity_patch.get_coord("distance").step
        expected = 1.0 / step
        out1 = linear_velocity_patch.velocity_to_strain_rate_edgeless()
        assert np.allclose(out1.data, expected)

    def test_single_divided_in_double(self):
        """A gauge length single cannot hold still divides single data."""
        coords = {"distance": np.array([0, 1e40, 2e40])}
        data = np.array([0, 1e10, 2e10], np.float32)
        attrs = {"data_type": "velocity"}
        patch = dc.Patch(data=data, coords=coords, dims=("distance",), attrs=attrs)
        out = patch.velocity_to_strain_rate_edgeless()
        assert out.dtype == np.float32
        np.testing.assert_allclose(out.data, 1e-30, rtol=1e-6)

    def test_single_precision_step(self):
        """Both functions state the gauge length of a float32 step alike."""
        distance = np.arange(20, dtype="float32") * np.float32(0.1)
        attrs = {"data_type": "velocity"}
        patch = dc.Patch(np.arange(20.0), {"distance": distance}, ("distance",), attrs)
        for func in ("velocity_to_strain_rate", "velocity_to_strain_rate_edgeless"):
            assert getattr(patch, func)(step_multiple=10).attrs.gauge_length == 1

    def test_exact_step(self):
        """Neither function rounds the step along whole numbers. See #1845."""
        step = Fraction(10_207, 10)
        distance = dc.get_coord(start=0, step=step, shape=(12,), units="mm")
        attrs = {"data_type": "velocity"}
        patch = dc.Patch(np.arange(12.0), {"distance": distance}, ("distance",), attrs)
        for func in ("velocity_to_strain_rate", "velocity_to_strain_rate_edgeless"):
            out = getattr(patch, func)(step_multiple=2)
            assert out.attrs.gauge_length == 2041.4
            assert np.allclose(out.data, 1 / 1020.7, rtol=1e-12, atol=0)

    def test_functions_equal(self, terra15_das_patch):
        """Ensure the functions are equal for even steps."""
        patch = terra15_das_patch
        for mult in [2, 4, 6, 8]:
            # Get function 1 output and trim off edges.
            strain1 = patch.velocity_to_strain_rate(step_multiple=mult).select(
                distance=(mult // 2, -mult // 2), samples=True
            )
            # Function 2's output should match function 1.
            strain2 = patch.velocity_to_strain_rate_edgeless(step_multiple=mult)
            assert np.allclose(strain1.data, strain2.data)

    def test_negative_step_multiple_raises(self, linear_velocity_patch):
        """Test that velocity_to_strain_rate_edgeless also validates step_multiple."""
        patch = linear_velocity_patch
        # Negative step_multiple should raise an error
        with pytest.raises(ParameterError, match="must be positive"):
            patch.velocity_to_strain_rate_edgeless(step_multiple=-1)

    def test_zero_step_multiple_raises(self, linear_velocity_patch):
        """Test that velocity_to_strain_rate_edgeless validates zero step_multiple."""
        patch = linear_velocity_patch
        # Zero step_multiple should raise an error
        with pytest.raises(ParameterError, match="must be positive"):
            patch.velocity_to_strain_rate_edgeless(step_multiple=0)


class TestUnevenDistance:
    """Tests for strain rate on a distance coordinate with no step."""

    @pytest.fixture(scope="class")
    def uneven_patch(self):
        """A velocity patch on unevenly spaced distance labels."""
        rng = np.random.default_rng(0)
        arc = np.r_[0, np.cumsum(rng.uniform(1, 3, 19))]
        attrs = dict(data_type="velocity", data_units="m/s", gauge_length=10)
        distance = dc.get_coord(data=arc, units="m")
        coords = {"time": np.arange(30) * 0.01, "distance": distance}
        data = rng.normal(size=(30, 20))
        dims = ("time", "distance")
        return dc.Patch(data=data, coords=coords, dims=dims, attrs=attrs)

    def test_matches_differentiate(self, uneven_patch):
        """The default form differentiates the labels, with no gauge length."""
        out = uneven_patch.velocity_to_strain_rate()
        expected = uneven_patch.differentiate("distance")
        assert np.array_equal(out.data, expected.data)
        assert out.attrs.data_type == "strain_rate"
        assert get_quantity(out.attrs.data_units) == get_quantity("1/s")
        assert out.attrs.get("gauge_length") is None

    def test_larger_step_multiple_raises(self, uneven_patch):
        """A step_multiple other than 2 points to differentiate."""
        with pytest.raises(CoordError, match="differentiate"):
            uneven_patch.velocity_to_strain_rate(step_multiple=4)

    def test_two_runs_raise(self, two_run_patch):
        """Two step-less distance segments raise, naming the fixes."""
        distance = two_run_patch.get_coord("time")
        patch = dc.Patch(
            data=two_run_patch.data,
            coords={"time": np.array([0.0]), "distance": distance},
            dims=("time", "distance"),
            attrs={"data_type": "velocity"},
        )
        with pytest.raises(CoordError, match=r"segments.*split_gaps"):
            patch.velocity_to_strain_rate()

    def test_edgeless_segments_raise(self, two_run_patch):
        """The edgeless form names the fixes for segments, which it refuses."""
        patch = dc.Patch(
            data=two_run_patch.data,
            coords={
                "time": np.array([0.0]),
                "distance": two_run_patch.get_coord("time"),
            },
            dims=("time", "distance"),
            attrs={"data_type": "velocity"},
        )
        with pytest.raises(CoordError, match=r"segments.*split_gaps"):
            patch.velocity_to_strain_rate_edgeless()

    def test_edgeless_raises(self, uneven_patch):
        """The edgeless form points to differentiate."""
        with pytest.raises(CoordError, match="differentiate"):
            uneven_patch.velocity_to_strain_rate_edgeless()


class TestRadianToStrain:
    """Tests for converting from radian to strain (rate)."""

    @pytest.fixture(scope="class")
    def rad_patch(self, random_patch):
        """Make a patch with radian data units."""
        rand = np.random.RandomState(42)
        data = rand.random(random_patch.data.shape) - 0.5
        data_rad = 2 * np.pi * data
        data_units = "rad"
        attrs = random_patch.attrs.update(data_units=data_units, gauge_length=10)
        return random_patch.update(data=data_rad, attrs=attrs)

    def test_convert_data_units(self, rad_patch):
        """Ensure we can convert data units to strain."""
        out = rad_patch.radians_to_strain()
        # Strain should now be in the units.
        assert str(dc.get_unit("strain")) in str(out.attrs.data_units)
        # Ensure the constant published in @lindsey2020broadband eq 3 works
        # because the test data also have 10m gauge length.
        expected_const = 11.6e-9
        const = out.data / rad_patch.data
        assert np.allclose(const, expected_const)

    def test_data_type_updated(self, rad_patch):
        """Phase data should become strain, not stay phase."""
        patch = rad_patch.update_attrs(data_type="phase")
        out = patch.radians_to_strain()
        assert out.attrs.data_type == "strain"

    def test_data_type_rate(self, rad_patch):
        """Data with a per-time component should become strain_rate."""
        patch = rad_patch.update_attrs(data_units="rad/s", data_type="phase_rate")
        out = patch.radians_to_strain()
        assert out.attrs.data_type == "strain_rate"
        assert get_quantity(out.attrs.data_units) == get_quantity("strain/s")

    def test_no_gauge_length_in_attrs(self, rad_patch):
        """Ensure an empty gauge length raises error."""
        patch = rad_patch.update_attrs(gauge_length=None)

        with pytest.raises(ParameterError, match="Gauge length must"):
            patch.radians_to_strain()

        out = patch.radians_to_strain(gauge_length=1)
        assert isinstance(out, dc.Patch)

    @pytest.mark.parametrize(
        "bad", ["N.", b"10", float("nan"), float("inf"), 0, -5, True]
    )
    def test_non_positive_gauge_length_in_attrs(self, rad_patch, bad):
        """A gauge length which is not a positive number should be rejected."""
        patch = rad_patch.update_attrs(gauge_length=bad)
        with pytest.raises(ParameterError, match="Gauge length must"):
            patch.radians_to_strain()

    @pytest.mark.parametrize("boxed", [np.array(10.0), np.array([10.0])])
    def test_gauge_length_in_an_array_box(self, rad_patch, boxed):
        """A scalar left in an array should still be a gauge length."""
        patch = rad_patch.update_attrs(gauge_length=None)
        out = patch.radians_to_strain(gauge_length=boxed)
        assert out.equals(rad_patch.radians_to_strain(gauge_length=10))

    def test_gauge_length_quantity(self, rad_patch):
        """A gauge length with units should convert to meters."""
        patch = rad_patch.update_attrs(gauge_length=None)
        out = patch.radians_to_strain(gauge_length=10_000 * dc.get_quantity("mm"))
        assert out.equals(rad_patch.radians_to_strain(gauge_length=10))

    def test_example_patch_without_gauge_length(self):
        """The example patch the docstrings use states no gauge length (#1078)."""
        patch = dc.get_example_patch("deformation_rate_event_1")
        with pytest.raises(ParameterError, match="Gauge length must"):
            patch.update_attrs(data_units="rad").radians_to_strain()

    def test_no_radians(self, random_patch):
        """Ensure no radians in units returns same patch."""
        patch = random_patch.update_attrs(gauge_length=10)

        with pytest.warns(UserWarning, match="no radians"):
            out = patch.radians_to_strain()

        assert out is patch

    def test_bad_units(self, rad_patch):
        """Ensure when units are too complicated an error is raised."""
        patch = rad_patch.update_attrs(data_units=dc.get_unit("radians * radians"))
        with pytest.raises(UnitError, match="failed to convert"):
            patch.radians_to_strain()

    @pytest.mark.parametrize("rate", [False, True])
    @pytest.mark.parametrize("length_unit", ["m", "km"])
    def test_normalized_phase(self, rad_patch, rate, length_unit):
        """Per-length phase and equivalent phase across a gauge give equal strain."""
        time_unit = "/s" if rate else ""
        gauge = rad_patch.attrs.gauge_length
        across = rad_patch.update_attrs(data_units=f"rad{time_unit}")
        length_scale = dc.get_quantity(length_unit).to("m").magnitude
        normalized = rad_patch.update(
            data=rad_patch.data / gauge * length_scale,
            attrs=rad_patch.attrs.update(
                data_units=f"rad/{length_unit}{time_unit}", gauge_length=None
            ),
        )
        expected = across.radians_to_strain()
        result = normalized.radians_to_strain()
        np.testing.assert_allclose(result.data, expected.data, rtol=1e-12, atol=0)
        assert result.attrs.data_units == dc.get_quantity(f"strain{time_unit}")
        assert result.coords == normalized.coords
        # An explicit gauge length must not rescale spatially normalized phase.
        overridden = normalized.radians_to_strain(gauge_length=100)
        np.testing.assert_array_equal(overridden.data, result.data)

    def test_optical_attrs_used(self, rad_patch):
        """The patch's refractive index and laser wavelength replace defaults."""
        patch = rad_patch.update_attrs(refractive_index=1.4682, laser_wavelength=1e-6)
        out = patch.radians_to_strain()
        const = 1e-6 / (4 * np.pi * 1.4682 * 10 * 0.79)
        np.testing.assert_allclose(out.data, patch.data * const)

    def test_explicit_optical_values_win(self, rad_patch):
        """Passed values win over the patch attrs."""
        patch = rad_patch.update_attrs(refractive_index=1.4682, laser_wavelength=1e-6)
        out = patch.radians_to_strain(wave_length=1.3e-6, refractive_index=1.5)
        const = 1.3e-6 / (4 * np.pi * 1.5 * 10 * 0.79)
        np.testing.assert_allclose(out.data, patch.data * const)

    @pytest.mark.parametrize("units", ["rad/m**2", "rad*m", "rad/s**2"])
    def test_unsupported_phase_units(self, rad_patch, units):
        """Unsupported dimensions must not silently produce non-strain units."""
        with pytest.raises(UnitError, match="failed to convert"):
            rad_patch.update_attrs(data_units=units).radians_to_strain()


class TestRadiansToStrainScale:
    """The data scale with the radians' prefix."""

    def test_milliradians(self):
        """A milliradian is a thousandth of a radian, in strain too."""
        patch = dc.get_example_patch().update_attrs(gauge_length=10)
        rad = patch.update_attrs(data_units="rad").radians_to_strain()
        mrad = patch.update_attrs(data_units="mrad").radians_to_strain()
        assert np.allclose(mrad.data, np.asarray(rad.data) / 1000)

    @pytest.mark.parametrize("units", ["Radians", "RADIANS", "Radian", "Radians/s"])
    def test_radian_spellings(self, units):
        """Other spellings of the radian convert as rad does."""
        patch = dc.get_example_patch().update_attrs(gauge_length=10)
        expected = patch.update_attrs(
            data_units=units.lower().replace("radians", "rad").replace("radian", "rad")
        ).radians_to_strain()
        out = patch.update_attrs(data_units=units).radians_to_strain()
        assert out.attrs.data_units == expected.attrs.data_units
        np.testing.assert_array_equal(out.data, expected.data)

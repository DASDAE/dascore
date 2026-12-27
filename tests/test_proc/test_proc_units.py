"""Tests for unit dealings on patches."""

from __future__ import annotations

import numpy as np
import pytest

import dascore as dc
from dascore.exceptions import UnitError
from dascore.proc.units import SetUnits
from dascore.units import get_quantity, units_match
from dascore.utils.time import dtype_time_like


class TestSetUnits:
    """Tests for setting units without conversions."""

    def test_data_units(self, random_patch_with_lat_lon):
        """Set the data units."""
        patch = random_patch_with_lat_lon
        unit_str = "km/µs"
        out = patch.set_units(unit_str)
        assert get_quantity(out.attrs.data_units) == get_quantity(unit_str)

    def test_convert_dim_units(self, random_patch_with_lat_lon):
        """Ensure we can convert dimensional coordinate units."""
        patch = random_patch_with_lat_lon
        unit_str = "furlong"  # A silly unit that wont be used on patch
        for dim in patch.dims:
            expected_quant = get_quantity(unit_str)
            coord = patch.get_coord(dim)
            new = patch.set_units(**{dim: unit_str})
            value = new.summary.get_coord_summary(dim).units
            # time shouldn't ever be anything other than s
            if dtype_time_like(coord.dtype):
                expected_quant = get_quantity("s")
            assert value == expected_quant
            # then check coord
            coord = new.coords.coord_map[dim]
            assert coord.units == expected_quant

    def test_update_non_dim_coord_units(self, random_patch_with_lat_lon):
        """Ensure non-dim coords can also have their units updated."""
        patch = random_patch_with_lat_lon
        unit_str = "10 furlongs"
        cmap = patch.coords.coord_map
        non_dims = set(cmap) - set(patch.dims)
        for coord_name in non_dims:
            new = patch.set_units(**{coord_name: unit_str})
            assert new.summary.get_coord_summary(coord_name).units == get_quantity(
                unit_str
            )
            # and the coord should be set
            coord = new.get_coord(coord_name)
            assert coord.units == get_quantity(unit_str)

    def test_set_data_and_coord_units(self, random_patch):
        """Ensure we can set data and coordinate units in 1 go."""
        out = random_patch.set_units("m/s", distance="ft")
        assert isinstance(random_patch, dc.Patch)
        assert get_quantity(out.attrs.data_units) == get_quantity("m/s")
        assert get_quantity(
            out.summary.get_coord_summary("distance").units
        ) == get_quantity("ft")

    def test_remove_units(self, random_patch):
        """Ensure set coords can remove units."""
        patch = random_patch.set_units("m", distance="m")
        # ensure data units can be removed
        new_none = patch.set_units(None)
        assert new_none.attrs.data_units is None
        new_empty_str = patch.set_units("")
        assert new_empty_str.attrs.data_units is None
        # ensure coord units can be removed
        new_dist_none = random_patch.set_units(distance=None)
        assert new_dist_none.get_coord("distance").units is None
        new_dist_empty = random_patch.set_units(distance="")
        assert new_dist_empty.get_coord("distance").units is None

    def test_coord_units_keep_data_units(self, random_patch):
        """Setting only coordinate units leaves the data units alone."""
        patch = random_patch.set_units("m/s")
        out = patch.set_units(distance="ft")
        assert out.attrs.data_units == patch.attrs.data_units
        assert out.attrs.history[-1] == "set_units(distance='ft')"

    def test_data_units_none_by_name_removes(self, random_patch):
        """data_units=None given by name removes the data units."""
        out = random_patch.set_units("m/s").set_units(data_units=None, distance="ft")
        assert out.attrs.data_units is None

    @pytest.mark.parametrize("given", [{}, {"data_units": None}])
    @pytest.mark.parametrize("json", [False, True])
    def test_dump_round_trip(self, random_patch, given, json):
        """A processor rebuilt from its dump keeps or removes data units alike."""
        patch = random_patch.set_units("m/s")
        processor = SetUnits(**given, distance="ft")
        if json:
            rebuilt = SetUnits.model_validate_json(processor.model_dump_json())
        else:
            rebuilt = SetUnits(**processor.model_dump())
        expected = processor.run(patch).attrs.data_units
        assert rebuilt.run(patch).attrs.data_units == expected
        assert (expected is None) == bool(given)


class TestConvertUnits:
    """Tests for converting from one unit to another."""

    @pytest.fixture()
    def unit_patch(self, random_patch_with_lat_lon):
        """Get a patch with units indicated."""
        patch = random_patch_with_lat_lon
        unit_patch = patch.set_units("m/s", distance="m", time="s")
        return unit_patch

    def test_convert_data_units(self, unit_patch):
        """Ensure simple conversions work."""
        out_km = unit_patch.convert_units("km/s")
        assert np.allclose(out_km.data * 1_000, unit_patch.data)
        assert out_km.attrs.data_units == get_quantity("km/s")
        out_mm = unit_patch.convert_units("mm/s")
        assert np.allclose(out_mm.data / 1_000, unit_patch.data)
        assert out_mm.attrs.data_units == get_quantity("mm/s")

    def test_convert_data_quantity(self, unit_patch):
        """Ensure quantities can be used for units."""
        unit_str = "10 m/s"
        out = unit_patch.convert_units(unit_str)
        assert out.attrs.data_units == get_quantity(unit_str)
        assert np.allclose(out.data * 10, unit_patch.data)

    def test_attrs_preserved(self, unit_patch):
        """The attributes should not change."""
        patch = unit_patch.update_attrs(tag="bob")
        out = patch.convert_units("km/s")
        assert patch.attrs.tag == out.attrs.tag

    def test_bad_data_conversion_raises(self, unit_patch):
        """Ensure asking for incompatible units raises."""
        with pytest.raises(UnitError):
            unit_patch.convert_units("degC")
        with pytest.raises(UnitError):
            unit_patch.convert_units("M")
        with pytest.raises(UnitError):
            unit_patch.convert_units("s")

    def test_dimensionless_units_scale(self, random_patch):
        """Dimensionless data (eg integrated 1/s) keep units which convert."""
        strain = random_patch.set_units("1/s").integrate("time")
        simplified = random_patch.set_units("nm/m").simplify_units()
        for patch in (strain, strain * 2, simplified):
            assert get_quantity(patch.attrs.data_units) == get_quantity("m/m")
            out = patch.convert_units("nm/m")
            assert np.allclose(out.data, patch.data * 1e9)

    def test_update_data_and_coord_units(self, random_patch):
        """Ensure we can update data and coordinate units in 1 go."""
        patch = random_patch.set_units("m/s", distance="ft")
        out = patch.convert_units("ft/s", distance="m")
        assert isinstance(random_patch, dc.Patch)
        assert get_quantity(out.attrs.data_units) == get_quantity("ft/s")
        assert get_quantity(
            out.summary.get_coord_summary("distance").units
        ) == get_quantity("m")


class TestSimplifyUnits:
    """Ensure units can be simplified."""

    @pytest.fixture(scope="class")
    def patch_complicated_units(self, random_patch):
        """Get a patch with very complicated units for simplifying."""
        out = random_patch.set_units(
            "km/us * (rad/degrees)",
            time="s * (kfurlongs)/(furlongs)",
            distance="miles",
        )
        return out

    def test_simplify_everything(self, patch_complicated_units):
        """Test to simplify all parts of the patch."""
        out = patch_complicated_units.simplify_units()
        attrs = out.attrs
        summary = out.summary
        assert isinstance(out, dc.Patch)
        # test attrs
        assert get_quantity(attrs.data_units) == get_quantity("m/s")
        assert get_quantity(summary.get_coord_summary("time").units) == get_quantity(
            "s"
        )
        assert get_quantity(
            summary.get_coord_summary("distance").units
        ) == get_quantity("m")


class TestDataConversionValues:
    """The data themselves change by the conversion's factors."""

    @pytest.fixture(scope="class")
    @classmethod
    def patch(cls):
        """An example patch."""
        return dc.get_example_patch()

    def test_offset_units(self, patch):
        """Celsius to kelvin adds the offset."""
        out = patch.set_units("degC").convert_units("K")
        assert np.allclose(out.data, np.asarray(patch.data) + 273.15)

    @pytest.mark.parametrize(("units", "factor"), [("degF/s", 1.8), ("K/s", 1.0)])
    def test_offset_rate(self, patch, units, factor):
        """A Celsius rate is a difference, so it scales without an offset."""
        out = patch.set_units("degC/s").convert_units(units)
        assert np.allclose(out.data, np.asarray(patch.data) * factor)

    def test_scaled_units(self, patch):
        """Metres to millimetres multiplies by a thousand."""
        out = patch.set_units("m/s").convert_units("mm/s")
        assert np.allclose(out.data, np.asarray(patch.data) * 1000)

    def test_simplify_scales_the_data(self, patch):
        """Kilometres simplify to metres, and the data scale with them."""
        out = patch.set_units("km/s").simplify_units()
        assert np.allclose(out.data, np.asarray(patch.data) * 1000)

    @pytest.mark.parametrize("units", ["degC", "degF", "10 degC"])
    @pytest.mark.parametrize("dtype", ["int16", "float32", "float64"])
    def test_simplify_adds_the_offset(self, units, dtype):
        """Simplifying converts as `convert_units` does, a unit's zero included."""
        data = np.array([0, 20, -40], dtype=dtype)
        patch = dc.Patch(data, {"time": np.arange(3)}, ("time",)).set_units(units)
        out = patch.simplify_units()
        expected = patch.convert_units(out.attrs.data_units)
        assert np.allclose(out.data, expected.data)
        assert out.dtype == expected.dtype
        if units == "degC":
            assert np.allclose(out.data, [273.15, 293.15, 233.15])

    @pytest.mark.parametrize(
        ("units", "to_units", "factor"),
        [("100 count", "count", 100), ("minute", "s", 60), ("1000 m", "0.5 m", 2000)],
    )
    @pytest.mark.parametrize("dtype", ["int16", "uint8", "int64", "float32"])
    def test_whole_factor(self, units, to_units, factor, dtype):
        """Whole numbers don't wrap around where the factor is one too."""
        data = np.array([4, 40, 120], dtype=dtype)
        patch = dc.Patch(data, {"x": data}, ("x",)).set_units(units, x=units)
        converted = patch.convert_units(to_units, x=to_units)
        simplified = patch.simplify_units()
        base = 1000 if to_units == "0.5 m" else factor
        for out, scale in ((converted, factor), (simplified, base)):
            assert out.dtype == out.data.dtype == np.result_type(data * 1.0)
            assert np.array_equal(out.data, [4 * scale, 40 * scale, 120 * scale])
            assert np.array_equal(out.get_array("x"), out.data)

    def test_simplify_base_units(self):
        """Whole numbers in base units stay as they are."""
        data = np.array([4, 40, 120], dtype="int16")
        patch = dc.Patch(data, {"x": np.arange(3)}, ("x",)).set_units("count")
        out = patch.simplify_units()
        assert out.dtype == data.dtype and np.array_equal(out.data, data)

    def test_simplify_leaves_decibels(self, patch):
        """Data in dB stay as they are, and the coordinates are simplified."""
        out = patch.set_units("dB", distance="km").simplify_units()
        assert np.array_equal(out.data, patch.data)
        assert units_match(out.attrs.data_units, "dB")
        assert out.get_coord("distance").units == get_quantity("m")

    def test_simplify_scales_timedeltas(self, patch):
        """Timedelta data scale into timedeltas, as NumPy scales them."""
        data = (np.asarray(patch.data) * 1e6).astype("m8[ns]")
        out = patch.new(data=data).set_units("ms").simplify_units()
        assert out.dtype == data.dtype

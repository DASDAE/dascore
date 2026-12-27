"""
Tests for patch ufuncs.
"""

from __future__ import annotations

import warnings
from contextlib import contextmanager

import numpy as np
import pytest
from pint import DimensionalityError

import dascore as dc
import dascore.proc.coords
import dascore.utils.array as array_utils
from dascore import get_quantity
from dascore.exceptions import (
    CoordDataError,
    IncompatiblePatchError,
    ParameterError,
    PatchCoordinateError,
    UnitError,
)
from dascore.units import furlongs, m, s
from dascore.utils.array import (
    UFUNC_NAMES,
    PatchUFunc,
    _is_offset_unit,
    _needs_equal_units,
    apply_array_func,
    apply_ufunc,
    convert_bytes_to_strings,
    convert_strings_to_bytes,
    hash_array,
    is_string_byte_serializable_array,
)
from dascore.utils.array_api import array_namespace, backend_name
from dascore.utils.misc import suppress_warnings
from dascore.warnings import DASCoreWarning, NumpyFallbackWarning


def to_backend_array(patch, array):
    """Return the array on the same backend as the patch's data."""
    return array_namespace(patch.data).asarray(array)


class _OtherBackendArray:
    """An array which claims to belong to a different array API backend."""

    def __init__(self, array):
        self._array = array
        self.shape = array.shape
        self.dtype = array.dtype

    def __array_namespace__(self, api_version=None):
        """Return a namespace which is not the one under test."""
        return np


@contextmanager
def warnings_as_errors():
    """A context manager which raises rather than warns."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        yield


class TestApplyUfunc:
    """Tests for applying various ufunc-type operators."""

    @pytest.mark.parametrize("func", (np.abs, np.tan, np.isfinite, np.exp))
    def test_unary_ufuncs(self, func, random_patch):
        """Ensure ufuncs that take a single input also work."""
        out = func(random_patch)
        assert isinstance(out, dc.Patch)
        if func is np.isfinite:
            assert out.data.dtype == np.bool_

    def test_scalar(self, random_patch):
        """Test for a single scalar."""
        new = apply_ufunc(np.multiply, random_patch, 10)
        assert np.allclose(new.data, random_patch.data * 10)

    def test_array_like(self, random_patch):
        """Ensure array-like operations work."""
        ones = np.ones(random_patch.shape)
        new = apply_ufunc(np.add, random_patch, ones)
        assert np.allclose(new.data, ones + random_patch.data)

    def test_reversed_scalar(self, random_patch):
        """Ensure reversed scalar works on patch."""
        out = 10 + random_patch  # np.add with Patch on RHS
        assert isinstance(out, dc.Patch)
        assert np.allclose(out.data, random_patch.data + 10)

    def test_reversed_array_like(self, random_patch):
        """Test reversed array works on patch."""
        ones = np.ones(random_patch.shape)
        out = ones * random_patch
        assert np.allclose(out.data, ones * random_patch.data)

    @pytest.mark.xfail(raises=(UnitError, DimensionalityError))
    def test_reversed_unit_and_quantity(self, random_patch):
        """
        Ensure reversed quantity works on patch.

        Currently, there is no way to make this pass without relying on internal
        Pint implementation details. This is because pint first handles the
        operation but doesn't know how to treat a Patch.
        """
        pa = random_patch.set_units("m/s")
        out1 = (m / s) + pa  # unit on LHS
        out2 = (10 * m / s) + pa  # quantity on LHS
        assert np.allclose(out1.data, random_patch.data + 1)
        assert np.allclose(out2.data, random_patch.data + 10)

    def test_disjoint_coords_raise(self, random_patch):
        """Un-alignable coords are a conflict, not an empty answer."""
        time = random_patch.get_coord("time")
        new_time = time.max() + time.step
        new = random_patch.update_coords(time_min=new_time)
        with pytest.raises(PatchCoordinateError, match="share no values"):
            apply_ufunc(np.multiply, new, random_patch)

    def test_quantity_scalar(self, random_patch):
        """Ensure operators work with quantities."""
        patch = random_patch.set_units("m/s")
        other = 10 * m / s
        # first try multiply
        new = apply_ufunc(np.multiply, patch, other)
        new_units = get_quantity("m/s") * get_quantity("m/s")
        assert get_quantity(new.attrs.data_units) == new_units
        assert isinstance(new.data, np.ndarray)
        # try add
        new = apply_ufunc(np.add, patch, other)
        new_units = get_quantity("m/s")
        assert get_quantity(new.attrs.data_units) == new_units
        assert isinstance(new.data, np.ndarray)
        # and divide
        new = apply_ufunc(np.divide, patch, other)
        # Dimensionless result: units may be omitted; accept None or "1".
        q = get_quantity(new.attrs.data_units)
        assert q is None or q == get_quantity("1")
        assert isinstance(new.data, np.ndarray)

    def test_unit(self, random_patch):
        """Units should only affect the unit attr."""
        patch = random_patch.set_units("m/s")
        other = m / s
        # first try multiply
        new = apply_ufunc(np.multiply, patch, other)
        new_units = get_quantity("m/s") * get_quantity("m/s")
        assert get_quantity(new.attrs.data_units) == new_units
        assert np.allclose(new.data, random_patch.data)
        # try add
        new = apply_ufunc(np.add, patch, other)
        new_units = get_quantity("m/s")
        assert get_quantity(new.attrs.data_units) == new_units
        assert np.allclose(new.data, random_patch.data + 1)
        # and divide
        new = apply_ufunc(np.divide, patch, other)
        new_units = get_quantity("m/s") / get_quantity("m/s")
        assert new.attrs.data_units is None or new.attrs.data_units == new_units
        assert np.allclose(new.data, random_patch.data)

    def test_patch_with_units(self, random_patch):
        """Ensure when patch units are set they are applied as well."""
        # test add
        pa1 = random_patch.set_units("m/s")
        out1 = apply_ufunc(np.add, pa1, pa1)
        assert get_quantity(out1.attrs.data_units) == get_quantity("m/s")
        # test multiply
        out2 = apply_ufunc(
            np.multiply,
            pa1,
            pa1,
        )
        assert get_quantity(out2.attrs.data_units) == get_quantity("m**2/s**2")

    def test_array_with_units(self, random_patch):
        """Ensure an array with units works for multiplication."""
        patch1 = random_patch
        ones = np.ones(patch1.shape) * furlongs
        out1 = patch1 * ones
        assert get_quantity(out1.attrs.data_units) == get_quantity("furlongs")
        # test division with units
        patch2 = random_patch.set_units("m")
        out2 = patch2 / ones
        expected = get_quantity("m/furlongs")
        assert get_quantity(out2.attrs.data_units) == expected

    def test_incompatible_units(self, random_patch):
        """Ensure incompatible units raise."""
        pa1 = random_patch.set_units("m/s")
        other = 10 * get_quantity("m")
        with pytest.raises(UnitError):
            apply_ufunc(np.add, pa1, other)

    def test_different_kind_raises(self, random_patch):
        """Patches of different kinds are never operated together."""
        other = random_patch.update_attrs(tag="other")
        with pytest.raises(IncompatiblePatchError, match="not the same kind"):
            apply_ufunc(np.add, random_patch, other)

    def test_units_take_part_rather_than_gate(self, random_patch):
        """Differing data units go through the operator, not a kind check."""
        pa1 = random_patch.set_units("m")
        pa2 = random_patch.set_units("s")
        out = apply_ufunc(np.multiply, pa1, pa2)
        assert get_quantity(out.attrs.data_units) == get_quantity("m * s")
        with pytest.raises(UnitError):
            apply_ufunc(np.add, pa1, pa2)
        # Convertible units are converted to the first patch's.
        pa3 = random_patch.set_units("km")
        out = apply_ufunc(np.add, pa1, pa3)
        assert get_quantity(out.attrs.data_units) == get_quantity("m")
        assert np.allclose(out.data, pa1.data + 1000 * pa3.data)

    @pytest.mark.parametrize("kind", ["patch", "array", "scalar"])
    def test_missing_units_conflict_with_nothing(self, random_patch, kind):
        """A unitless operand: dimensionless for products, adopts for sums."""
        metres = random_patch.set_units("m")
        bare = {
            "patch": random_patch.set_units(None),
            "array": np.ones(random_patch.shape),
            "scalar": 2,
        }[kind]
        m, per_m = get_quantity("m"), get_quantity("1/m")
        assert get_quantity((metres + bare).attrs.data_units) == m
        assert get_quantity((bare + metres).attrs.data_units) == m
        assert get_quantity((metres * bare).attrs.data_units) == m
        assert get_quantity((metres / bare).attrs.data_units) == m
        assert get_quantity((bare / metres).attrs.data_units) == per_m
        # Comparisons need equal units too, so they adopt rather than raise.
        assert (metres > bare).data.dtype == np.bool_

    def test_ufuncs_outside_the_unit_registry(self, random_patch):
        """A ufunc the registry lacks still works; units are left as they were."""
        ints = random_patch.new(data=(random_patch.data * 100).astype(np.int64))
        metres = ints.set_units("m")
        out = apply_ufunc(np.bitwise_and, metres, 3)
        assert get_quantity(out.attrs.data_units) == get_quantity("m")
        assert np.array_equal(out.data, ints.data & 3)
        out = apply_ufunc(np.logical_and, random_patch.set_units("m"), True)
        assert out.data.dtype == np.bool_
        # Two unitful operands take the same fallback, other in patch units.
        out = apply_ufunc(np.bitwise_and, metres, metres)
        assert get_quantity(out.attrs.data_units) == get_quantity("m")
        assert np.array_equal(out.data, ints.data & ints.data)
        with pytest.raises(UnitError):
            apply_ufunc(np.bitwise_and, metres, ints.set_units("s"))
        # convertible units are converted into the patch's for the fallback,
        # and a boolean result has no units whichever path produced it
        out = apply_ufunc(np.logical_and, metres, ints.set_units("km"))
        assert out.data.dtype == np.bool_
        assert out.attrs.data_units is None
        assert apply_ufunc(np.logical_and, metres, metres).attrs.data_units is None
        assert apply_ufunc(np.logical_or, metres, True).attrs.data_units is None

    def test_scaled_units_keep_their_scale(self, random_patch):
        """Data in "100 cm" stay as they are; the scale rides on the units."""
        scaled = random_patch.set_units("100 cm")
        out = scaled * 2
        assert np.allclose(out.data, 2 * random_patch.data)
        assert get_quantity(out.attrs.data_units) == get_quantity("100 cm")
        out = scaled - 1
        assert np.allclose(out.data, random_patch.data - 1)
        assert get_quantity(out.attrs.data_units) == get_quantity("100 cm")
        out = scaled**2
        assert get_quantity(out.attrs.data_units) == get_quantity("10000 cm**2")

    def test_unit_and_unit_string_operands(self, random_patch):
        """A Unit or a unit string names units, unlike a bare number."""
        patch = random_patch.set_units("m")
        assert get_quantity((patch * m.units).attrs.data_units) == get_quantity("m**2")
        assert get_quantity((patch / "s").attrs.data_units) == get_quantity("m/s")

    def test_no_units_fit_raises(self, random_patch):
        """An operation no assignment of units can satisfy raises UnitError."""
        patch = random_patch.set_units("m")
        # dimensionless ** metres and metres ** metres both fail
        with pytest.raises(UnitError, match="failed with units"):
            apply_ufunc(np.power, 2.0, patch)

    def test_adopting_scaled_units_is_symmetric(self, random_patch):
        """A unitless patch adopts "100 cm" whole, whichever side it is on."""
        bare = random_patch.set_units(None)
        scaled = random_patch.set_units("100 cm")
        expected = 2 * random_patch.data
        for out in (bare + scaled, scaled + bare):
            assert np.allclose(out.data, expected)
            assert get_quantity(out.attrs.data_units) == get_quantity("100 cm")
        out = bare / scaled
        units = get_quantity(out.attrs.data_units)
        assert units.units == get_quantity("1 / cm").units
        assert np.isclose(units.magnitude, 0.01)

    def test_multiply_by_zero_keeps_units(self, random_patch):
        """A result of all zeros is still in the patch's units."""
        metres = random_patch.set_units("m")
        out = metres * 0
        assert np.all(out.data == 0)
        assert get_quantity(out.attrs.data_units) == get_quantity("m")
        out = metres.set_units("100 cm") - metres.data
        assert get_quantity(out.attrs.data_units) == get_quantity("100 cm")

    def test_offset_units_are_kept(self, random_patch):
        """Temperatures are not scaled by a probe: degC stays degC."""
        temp = random_patch.set_units("degC")
        out = temp + 1
        assert np.allclose(out.data, random_patch.data + 1)
        assert get_quantity(out.attrs.data_units) == get_quantity("degC")
        assert (temp > 20).attrs.data_units is None
        out = random_patch.set_units(None) + temp
        assert get_quantity(out.attrs.data_units) == get_quantity("degC")
        # a reciprocal or a power of a temperature has no offset unit
        for bad in (lambda: 1 / temp, lambda: temp**2, lambda: temp * 2):
            with pytest.raises(UnitError, match="offset units"):
                bad()
        # degrees may be taken from a temperature, not a temperature from a number
        assert get_quantity((temp - 1).attrs.data_units) == get_quantity("degC")
        with pytest.raises(UnitError, match="Cannot subtract a temperature"):
            1 - temp
        with pytest.raises(UnitError, match="Cannot subtract a temperature"):
            random_patch.set_units(None) - temp

    def test_offset_unit_detection(self):
        """Offset units are told apart by behaviour, not a registry attribute."""
        assert _is_offset_unit(get_quantity("degC"))
        assert _is_offset_unit(get_quantity("degF"))
        assert not _is_offset_unit(get_quantity("kelvin"))
        assert not _is_offset_unit(get_quantity("100 cm"))
        # a logarithmic unit is neither multiplicative nor an offset
        assert not _is_offset_unit(get_quantity("dB"))

    def test_empty_unit_string_raises(self, random_patch):
        """A string operand must name units."""
        with pytest.raises(UnitError, match="names no units"):
            apply_ufunc(np.multiply, random_patch, "")

    def test_two_offset_unit_patches(self, random_patch):
        """Two temperatures differ by a delta; their sum has no meaning."""
        warm = random_patch.new(data=np.full(random_patch.shape, 20.0)).set_units(
            "degC"
        )
        cool = random_patch.new(data=np.full(random_patch.shape, 5.0)).set_units("degC")
        out = warm - cool
        assert np.allclose(out.data, 15.0)
        assert get_quantity(out.attrs.data_units) == get_quantity("delta_degC")
        with pytest.raises(UnitError, match="offset units"):
            warm + cool
        assert np.all((warm > cool).data)
        hottest = np.maximum(warm, cool)
        assert get_quantity(hottest.attrs.data_units) == get_quantity("degC")
        with pytest.raises(UnitError, match="failed with units"):
            warm - random_patch.set_units("m")

    def test_temperature_and_difference(self, random_patch):
        """A temperature plus or minus a difference is a temperature."""
        shape = random_patch.shape
        warm = random_patch.new(data=np.full(shape, 20.0)).set_units("degC")
        step = random_patch.new(data=np.full(shape, 5.0)).set_units("delta_degC")
        for out in (warm + step, step + warm):
            assert np.allclose(out.data, 25.0)
            assert get_quantity(out.attrs.data_units) == get_quantity("degC")
        out = warm - step
        assert np.allclose(out.data, 15.0)
        assert get_quantity(out.attrs.data_units) == get_quantity("degC")
        # a kelvin difference converts; a difference minus a temperature does not exist
        kelvin_step = step.set_units("kelvin")
        assert np.allclose((warm + kelvin_step).data, 25.0)
        with pytest.raises(UnitError, match="offset units"):
            step - warm
        with pytest.raises(UnitError, match="offset units"):
            warm * step
        with pytest.raises(UnitError, match="failed with units"):
            warm + random_patch.set_units("m")

    def test_boolean_fallback_on_a_foreign_backend(self, random_patch):
        """A boolean result drops its units whichever array backend holds it."""
        xp = pytest.importorskip("array_api_strict")
        mask = xp.asarray(random_patch.data > 0)  # the strict backend wants bools
        patch = random_patch.new(data=mask).set_units("m")
        out = np.logical_and(patch, True)
        assert out.attrs.data_units is None
        # a comparison the backend implements itself, on an offset unit
        temp = random_patch.new(data=xp.asarray(random_patch.data)).set_units("degC")
        out = temp > 0.5
        assert out.attrs.data_units is None
        assert np.array_equal(np.asarray(out.data), random_patch.data > 0.5)

    def test_reversed_floor_division(self, random_patch):
        """A bare probe result of zero is sidestepped, not divided by."""
        metres = random_patch.set_units("m") + 1  # keep away from zero
        out = 3 // metres
        assert np.allclose(out.data, 3 // metres.data)
        assert get_quantity(out.attrs.data_units) == get_quantity("1/m")
        out = metres // 3
        assert get_quantity(out.attrs.data_units) == get_quantity("m")

    def test_logarithmic_units(self, random_patch):
        """A level in dB scales and compares, but no bare number is added to it."""
        level = random_patch.set_units("dB")
        out = level * 2
        assert np.allclose(out.data, 2 * random_patch.data)
        assert get_quantity(out.attrs.data_units) == get_quantity("dB")
        assert (level > 0.5).attrs.data_units is None
        with pytest.raises(UnitError, match="logarithmic"):
            level + 1

    @pytest.mark.parametrize("unit", ("dB", "dBm"))
    def test_logarithmic_units_have_no_power(self, random_patch, unit):
        """A power, root, or reciprocal of a level is refused."""
        level = random_patch.set_units(unit)
        cases = (lambda: level**2, lambda: np.sqrt(level), lambda: 3 / level)
        for case in cases:
            with pytest.raises(UnitError, match="logarithmic"):
                case()
        for out in (level**1, level * 3, level // 3, level % 3):
            assert get_quantity(out.attrs.data_units) == get_quantity(unit)

    @pytest.mark.parametrize(
        "func, unit, expected",
        (
            (np.sqrt, "mm", "mm**0.5"),
            (np.sqrt, "0.25", "0.5"),
            (np.square, "0.25", "0.0625"),
            (np.reciprocal, "0.25", "4"),
            (np.reciprocal, "100 cm", "0.01 / cm"),
            (np.cbrt, "µϵ", "µϵ**(1/3)"),
        ),
    )
    def test_unary_power_units(self, random_patch, func, unit, expected):
        """A unary ufunc which is a power gives the power's units."""
        out = func(random_patch.set_units(unit))
        assert np.allclose(out.data, func(random_patch.data))
        assert get_quantity(out.attrs.data_units) == get_quantity(expected)

    @pytest.mark.parametrize(
        "root, power",
        ((np.cbrt, 3), (lambda x: x ** (1 / 3), 3), (lambda x: x ** (1 / 7), 7)),
    )
    def test_fractional_power_round_trips(self, random_patch, root, power):
        """The stored exponent of a root is exact, so undoing it gives metres."""
        rooted = root(random_patch.set_units("m"))
        out = (rooted**power).convert_units("m")
        assert get_quantity(out.attrs.data_units) == get_quantity("m")

    @pytest.mark.parametrize("func", (np.abs, np.negative, np.floor))
    def test_other_unary_ufuncs_keep_units(self, random_patch, func):
        """A unary ufunc which is not a power leaves the units alone."""
        out = func(random_patch.set_units("0.25"))
        assert get_quantity(out.attrs.data_units) == get_quantity("0.25")

    @pytest.mark.parametrize("func", (np.sign, np.log1p, np.exp, np.sin, np.arctanh))
    def test_unitless_ufuncs(self, random_patch, func):
        """A sign, a logarithm and the like have no units. See #1954."""
        out = func(random_patch.set_units("m/s"))
        assert out.attrs.data_units is None
        assert np.array_equal(out.data, func(random_patch.data))

    @pytest.mark.parametrize("units", ("m/s", None))
    @pytest.mark.parametrize(
        "func, expected",
        (
            (np.angle, "rad"),
            (np.arctan, "rad"),
            (np.radians, "rad"),
            (lambda x: np.arctan2(x, 1), "rad"),
            (np.degrees, "degree"),
            (lambda x: np.angle(x, deg=True), "degree"),
        ),
    )
    def test_functions_giving_angles(self, random_patch, units, func, expected):
        """Angles have units whether or not the data do. See #1954."""
        patch = -random_patch.set_units(units)
        out = func(patch)
        assert get_quantity(out.attrs.data_units) == get_quantity(expected)
        assert np.allclose(out.data, func(patch.data))

    @pytest.mark.parametrize("unit", ("µϵ", "0.25"))
    def test_scaled_dimensionless_floor_and_mod(self, random_patch, unit):
        """A bare number is not coerced into a scaled unit by // or %."""
        patch = random_patch.set_units(unit)
        units = get_quantity(unit)
        for out in (patch // 3, patch % 3, np.fmod(patch, 3)):
            assert get_quantity(out.attrs.data_units) == units
        out = 3 // (patch + 1)
        assert get_quantity(out.attrs.data_units) == 1 / units
        out = random_patch // (3 * get_quantity("µϵ"))
        assert get_quantity(out.attrs.data_units) == get_quantity("1/µϵ")
        for out in (1.5 % patch, np.fmod(1.5, patch)):
            assert get_quantity(out.attrs.data_units) == get_quantity("1")

    def test_generalized_ufunc_with_units(self):
        """A gufunc such as matmul cannot be probed on scalars; numpy runs it."""
        square = dc.get_example_patch(shape=(10, 10)).set_units("m")
        out = np.matmul(square, np.eye(10))
        assert np.allclose(out.data, square.data)
        assert get_quantity(out.attrs.data_units) == get_quantity("m")
        # the units are kept from whichever side had them
        bare = square.set_units(None)
        out = np.matmul(bare, square)
        assert get_quantity(out.attrs.data_units) == get_quantity("m")

    def test_scalar_units_need_no_array_wrapping(self, random_patch):
        """Scalars settle units on a probe; comparisons and powers behave."""
        metres = random_patch.set_units("m")
        assert (metres > 5).data.dtype == np.bool_
        assert get_quantity((metres**2).attrs.data_units) == get_quantity("m**2")
        with pytest.raises(UnitError, match="scalar exponent"):
            metres ** np.ones(metres.shape)

    def test_other_attrs_keep_first(self, random_patch):
        """Attrs outside the kind keep the first patch's value."""
        pa1 = random_patch.update_attrs(foo="a")
        pa2 = random_patch.update_attrs(foo="b")
        assert apply_ufunc(np.add, pa1, pa2).attrs.foo == "a"
        assert apply_ufunc(np.add, pa2, pa1).attrs.foo == "b"

    def test_patches_non_coords_len_1(self, random_patch):
        """Ensure patches with non-coords also work."""
        mean_patch = random_patch.mean("distance")
        out = mean_patch / mean_patch
        assert np.allclose(out.data, 1)

    def test_patches_non_coords_different_len(self, random_patch):
        """Ensure patches with non-coords of different lengths work."""
        patch_1 = random_patch.mean("distance")
        dist_ind = random_patch.get_axis("distance")
        old_shape = list(patch_1.shape)
        old_shape[dist_ind] = old_shape[dist_ind] + 2
        patch_2 = patch_1.make_broadcastable_to(tuple(old_shape))
        out = patch_1 / patch_2
        assert np.allclose(out.data, 1)
        assert out.shape == patch_2.shape

    def test_non_dim_coords(self, random_dft_patch):
        """Ensure ufuncs can still be applied to coords with non dim coords."""
        out = random_dft_patch * random_dft_patch
        out_coord_keys = set(out.coords.coord_map.keys())
        input_coord_keys = set(random_dft_patch.coords.coord_map.keys())
        assert out_coord_keys == input_coord_keys
        assert set(out.coords.coord_map) == set(random_dft_patch.coords.coord_map)

    def test_coords_held_differently(self):
        """Other coordinates which differ are named, and so is the way out."""
        patch = dc.get_example_patch("random_das", shape=(4, 53))
        first = patch.select(time=(0, 21), samples=True)
        second = patch.select(time=(21, 42), samples=True)
        spectra = [x.dft("time", real=True) for x in (first, second)]
        with pytest.raises(PatchCoordinateError, match=r"'time'.*drop_coords"):
            np.add(*spectra)
        bare = spectra[1].drop_coords("time", "_time_unpadded")
        out = np.add(spectra[0], bare).idft()
        assert np.allclose(out.data, first.data + second.data)
        # Dropping them, a step in the history, loses no note of the transform.
        assert out.attrs.data_type == first.attrs.data_type
        assert out.get_coord("time") == first.get_coord("time")

    @pytest.mark.parametrize(
        "op, other, expected_units, expected_data",
        [
            (np.multiply, 10 * m / s, "m**2/s**2", lambda d: d * 10),
            (np.add, 10 * m / s, "m/s", lambda d: d + 10),
            (np.divide, 10 * m / s, "1", lambda d: d / 10.0),
        ],
    )
    def test_quantity_ops_param(
        self, random_patch, op, other, expected_units, expected_data
    ):
        """Run several tests for quantities in various operations."""
        pa = random_patch.set_units("m/s")
        out = apply_ufunc(op, pa, other)
        quant = get_quantity(out.attrs.data_units)
        none_or_1 = quant is None and expected_units == "1"
        assert none_or_1 or quant == get_quantity(expected_units)
        assert np.allclose(out.data, expected_data(random_patch.data))

    def test_unsupported_raises(self, random_patch):
        """
        When ufuncs don't have the right number of input/output an error
        should be raised.
        """
        msg = "ufuncs with input/output"
        with pytest.raises(ParameterError, match=msg):
            apply_ufunc(np.frexp, random_patch)

    def test_apply_reduction(self, random_patch):
        """Ensure reductions also work."""
        out = np.multiply.reduce(random_patch, axis=1)
        out2 = np.multiply.reduce(random_patch, 1)
        assert isinstance(out, dc.Patch)
        assert out.shape[1] == 1
        assert out2.equals(out)


class TestDimensionlessUnits:
    """Tests for units whose base units are dimensionless (µϵ, mrad, %)."""

    units = ("µϵ", "mrad", "percent", "ϵ", "mm")
    # The operators which need both sides in the same units.
    equal_unit_ops = (
        np.add,
        np.subtract,
        np.maximum,
        np.minimum,
        np.hypot,
        np.copysign,
        np.nextafter,
    )
    # The operators which want their operands dimensionless outright.
    dimensionless_ops = (np.logaddexp, np.logaddexp2, np.power)
    # A level survives these, but not being added to; see _is_logarithmic_unit.
    level_ops = (np.maximum, np.minimum, np.hypot, np.copysign, np.nextafter)

    @pytest.mark.parametrize("unit", units)
    @pytest.mark.parametrize("operator", equal_unit_ops)
    @pytest.mark.parametrize("flipped", (False, True))
    def test_bare_operand_adopts_units(self, random_patch, unit, operator, flipped):
        """
        A bare number takes the patch's units rather than being scaled into them.

        The registry coerces a bare number into a unit whose base is
        dimensionless instead of refusing it, which would make the units of
        one unit of output the unit's magnitude (1 µϵ became 428572 µϵ).
        """
        patch = random_patch.set_units(unit)
        data = random_patch.data
        out = operator(1.5, patch) if flipped else operator(patch, 1.5)
        expected = operator(1.5, data) if flipped else operator(data, 1.5)
        assert np.allclose(out.data, expected)
        assert get_quantity(out.attrs.data_units) == get_quantity(unit)

    @pytest.mark.parametrize("unit", units)
    def test_comparison_drops_units(self, random_patch, unit):
        """A comparison against a bare number is boolean and has no units."""
        patch = random_patch.set_units(unit)
        out = patch > 0.5
        assert out.attrs.data_units is None
        assert np.array_equal(out.data, random_patch.data > 0.5)

    @pytest.mark.parametrize("unit", units)
    def test_products_keep_the_bare_side_dimensionless(self, random_patch, unit):
        """A bare number in a product or a power is dimensionless, as it was."""
        patch = random_patch.set_units(unit)
        quantity = get_quantity(unit)
        assert get_quantity((patch * 2).attrs.data_units) == quantity
        assert get_quantity((patch / 2).attrs.data_units) == quantity
        assert get_quantity((2 / patch).attrs.data_units) == 1 / quantity
        assert get_quantity((patch**2).attrs.data_units) == quantity**2

    def test_units_do_not_accumulate(self, random_patch):
        """The label stays put, so a later conversion is still right."""
        patch = random_patch.set_units("µϵ")
        data = random_patch.data
        out = (patch + 1) + 1
        assert get_quantity(out.attrs.data_units) == get_quantity("µϵ")
        assert np.allclose(out.data, data + 2)
        assert np.allclose((patch + 1).convert_units("ϵ").data, (data + 1) * 1e-6)

    def test_operators_are_told_apart(self):
        """
        Only an operator which wants one unit on both sides gets the bare side.

        An operator which wants dimensionless operands (logaddexp, an
        exponent) already has them, so it is left as the registry finds it.
        """
        for operator in (*self.equal_unit_ops, np.arctan2):
            assert _needs_equal_units(operator)
        for operator in (*self.dimensionless_ops, np.multiply, np.divide):
            assert not _needs_equal_units(operator)

    def test_operator_the_registry_lacks(self, random_patch):
        """A ufunc the registry does not implement keeps the patch's units."""
        patch = random_patch.set_units("µϵ")
        out = np.fmax(patch, 1.5)
        assert get_quantity(out.attrs.data_units) == get_quantity("µϵ")
        assert np.allclose(out.data, np.fmax(random_patch.data, 1.5))
        # a gufunc cannot be probed on scalars either
        square = dc.get_example_patch(shape=(10, 10)).set_units("µϵ")
        out = np.matmul(square, np.eye(10))
        assert get_quantity(out.attrs.data_units) == get_quantity("µϵ")

    @pytest.mark.parametrize("unit", units)
    def test_arctan2_is_an_angle(self, random_patch, unit):
        """An operator with units of its own still gets an unscaled operand."""
        patch = random_patch.set_units(unit)
        out = np.arctan2(patch, 1.5)
        assert get_quantity(out.attrs.data_units) == get_quantity("rad")
        assert np.allclose(out.data, np.arctan2(random_patch.data, 1.5))

    @pytest.mark.parametrize("unit", ("µϵ", "mrad", "percent", "0.25", "dB"))
    def test_scaled_dimensionless_operand_raises(self, random_patch, unit):
        """
        An exponent or logaddexp operand in a scaled unit is refused.

        The data are bare, so the operator would drop the scale (1 µϵ is
        1e-6) and return a bare number as the units.
        """
        patch = random_patch.set_units(unit)
        quantity = 3 * get_quantity("µϵ")  # units on the bare patch's side
        cases = (
            lambda: 2**patch,
            lambda: np.power(3, patch),
            lambda: random_patch**quantity,
            lambda: np.logaddexp(patch, 1.5),
            lambda: np.logaddexp(1.5, patch),
            lambda: np.logaddexp2(patch, 1.5),
            lambda: np.logaddexp(random_patch, quantity),
        )
        for case in cases:
            with pytest.raises(UnitError, match="convert_units"):
                case()

    @pytest.mark.parametrize("unit", ("dimensionless", "1", "rad", "ϵ"))
    def test_unscaled_dimensionless_operand_works(self, random_patch, unit):
        """An exponent or logaddexp operand without a scale is as it was."""
        patch = random_patch.set_units(unit)
        data = random_patch.data
        dimensionless = get_quantity("dimensionless")
        out = 2**patch
        assert np.allclose(out.data, 2**data)
        assert get_quantity(out.attrs.data_units) == dimensionless
        out = np.logaddexp(patch, 1.5)
        assert np.allclose(out.data, np.logaddexp(data, 1.5))
        assert get_quantity(out.attrs.data_units) == dimensionless

    def test_dimensioned_operand_still_raises(self, random_patch):
        """An exponent or logaddexp operand in mm fails as before."""
        patch = random_patch.set_units("mm")
        for case in (lambda: 2**patch, lambda: np.logaddexp(patch, 1.5)):
            with pytest.raises(UnitError, match="failed with units"):
                case()

    @pytest.mark.parametrize("exponent", (np.nan, np.inf, -np.inf))
    def test_non_finite_exponent(self, random_patch, exponent):
        """
        A non-finite exponent gives NaN or inf data.

        Without units or in dimensionless the result is the same; a base with
        units has no defined units for it.
        """
        expected = random_patch.data**exponent
        for unit in (None, "dimensionless"):
            out = random_patch.set_units(unit) ** exponent
            assert np.allclose(out.data, expected, equal_nan=True)
            assert get_quantity(out.attrs.data_units) == get_quantity(unit)
        for unit in ("mm", "µϵ", "rad", "0.25", "percent"):
            with pytest.raises(UnitError, match="no defined units"):
                random_patch.set_units(unit) ** exponent

    def test_float_power_units(self, random_patch):
        """float_power settles its units as power does."""
        out = np.float_power(random_patch.set_units("mm"), 2)
        assert get_quantity(out.attrs.data_units) == get_quantity("mm**2")
        with pytest.raises(UnitError, match="failed with units"):
            np.float_power(1.5, random_patch.set_units("m/s"))

    def test_zero_base_with_dimensionless_exponent(self, random_patch):
        """A zero base with a dimensionless exponent stays dimensionless."""
        out = 0 ** random_patch.set_units("dimensionless")
        assert np.allclose(out.data, 0**random_patch.data)
        assert get_quantity(out.attrs.data_units) == get_quantity("dimensionless")

    def test_scaled_dimensionless_units_keep_their_scale(self, random_patch):
        """A magnitude in the units rides along, as it does for "100 cm"."""
        patch = random_patch.set_units("2 percent")
        out = patch + 1
        assert np.allclose(out.data, random_patch.data + 1)
        assert get_quantity(out.attrs.data_units) == get_quantity("2 percent")
        out = random_patch.set_units("100 cm") + 1
        assert get_quantity(out.attrs.data_units) == get_quantity("100 cm")

    def test_units_only_on_the_other_side(self, random_patch):
        """A patch without units adopts a dimensionless operand's units."""
        for other in (3 * get_quantity("µϵ"), "3 µϵ"):
            out = random_patch + other
            assert np.allclose(out.data, random_patch.data + 3)
            assert get_quantity(out.attrs.data_units) == get_quantity("µϵ")

    @pytest.mark.parametrize("operator", (*level_ops, np.arctan2))
    @pytest.mark.parametrize("flipped", (False, True))
    def test_logarithmic_units_adopt_too(self, random_patch, operator, flipped):
        """
        A level in dB is dimensionless, so it is one of these units.

        Only for the operators a level survives: adding a bare number to
        one is refused before the units are ever probed.
        """
        level = random_patch.set_units("dB")
        data = random_patch.data
        out = operator(1.5, level) if flipped else operator(level, 1.5)
        expected = operator(1.5, data) if flipped else operator(data, 1.5)
        assert np.allclose(out.data, expected)
        units = get_quantity("rad" if operator is np.arctan2 else "dB")
        assert get_quantity(out.attrs.data_units) == units


class TestPatchUFunc:
    """Tests for PatchUFunc class."""

    def test_basic_ufunc_usage(self, random_patch):
        """Test basic ufunc usage (patch + patch) from docstring example."""
        ufunc = PatchUFunc(np.add)
        result = ufunc(random_patch, random_patch)

        assert isinstance(result, dc.Patch)
        assert np.allclose(result.data, random_patch.data + random_patch.data)
        assert result.coords.equals(random_patch.coords)

    def test_accumulate_method(self, random_patch):
        """Test accumulate method with dimensions from docstring example."""
        ufunc = PatchUFunc(np.add)

        # Test accumulate along time dimension
        result = ufunc.accumulate(random_patch, dim="time")

        assert isinstance(result, dc.Patch)
        # Check that shape is preserved for accumulate
        assert result.shape == random_patch.shape
        # Verify it's actually doing cumulative sum
        axis = random_patch.get_axis("time")
        expected = np.cumsum(random_patch.data, axis=axis)
        assert np.allclose(result.data, expected)

    def test_reduce_method(self, random_patch):
        """Test reduce method with dimensions from docstring example."""
        ufunc = PatchUFunc(np.add)

        # Test reduce along distance dimension
        result = ufunc.reduce(random_patch, dim="distance")

        assert isinstance(result, dc.Patch)
        # Check that the distance dimension is reduced to size 1
        dist_axis = random_patch.get_axis("distance")
        expected_shape = list(random_patch.shape)
        expected_shape[dist_axis] = 1
        assert result.shape == tuple(expected_shape)


class TestStringArrayHelpers:
    """Tests for generic string-array serialization helpers."""

    def test_string_byte_serializable_array_policy(self):
        """Only true string-like arrays should take the byte-serialization path."""
        assert is_string_byte_serializable_array(np.array(["alpha"]))
        assert is_string_byte_serializable_array(np.array([b"alpha"], dtype="S5"))
        assert is_string_byte_serializable_array(np.array(["alpha"], dtype=object))
        assert not is_string_byte_serializable_array(np.array([1, 2], dtype=object))

    def test_convert_strings_to_bytes(self):
        """Unicode strings should convert to fixed-width bytes."""
        out = convert_strings_to_bytes(np.array(["alpha", "cafe", "北京"]))
        assert out.dtype.kind == "S"

    def test_convert_empty_strings_to_bytes(self):
        """Empty string arrays should still have a concrete byte dtype."""
        out = convert_strings_to_bytes(np.array([], dtype="U4"))
        assert out.dtype == np.dtype("S1")
        assert out.size == 0

    def test_convert_shaped_empty_strings_to_bytes_preserves_shape(self):
        """Shaped empty inputs should keep their original array shape."""
        data = np.empty((0, 3), dtype="U4")
        out = convert_strings_to_bytes(data)
        assert out.shape == data.shape
        assert out.dtype == np.dtype("S1")

    def test_convert_bytes_like_strings_to_bytes(self):
        """Existing byte-like entries should round-trip without repr mangling."""
        data = np.array(
            [b"alpha", np.bytes_(b"beta"), bytearray(b"gamma")], dtype=object
        )
        out = convert_strings_to_bytes(data)
        assert np.array_equal(out, np.array([b"alpha", b"beta", b"gamma"]))

    def test_convert_bytes_to_strings(self):
        """UTF-8 bytes should convert back to unicode strings."""
        data = np.array([b"alpha", "北京".encode()], dtype="S6")
        out = convert_bytes_to_strings(data, "<U8")
        assert out.dtype.kind == "U"
        assert np.array_equal(out, np.array(["alpha", "北京"]))

    def test_convert_empty_bytes_to_strings(self):
        """Empty byte arrays should decode to an empty unicode array."""
        out = convert_bytes_to_strings(np.array([], dtype="S1"), original_dtype=object)
        assert out.dtype == np.dtype("U1")
        assert out.size == 0

    def test_convert_shaped_empty_bytes_to_strings_preserves_shape(self):
        """Shaped empty byte arrays should keep their original array shape."""
        data = np.empty((0, 3), dtype="S1")
        out = convert_bytes_to_strings(data, original_dtype="<U4")
        assert out.shape == data.shape
        assert out.dtype == np.dtype("<U4")

    def test_convert_empty_bytes_to_unicode_strings(self):
        """Empty byte arrays should preserve explicit unicode dtypes."""
        out = convert_bytes_to_strings(np.array([], dtype="S1"), original_dtype="<U4")
        assert out.dtype == np.dtype("<U4")
        assert out.size == 0

    def test_convert_empty_bytes_to_fixed_width_bytes(self):
        """Empty byte arrays should preserve explicit byte dtypes."""
        out = convert_bytes_to_strings(np.array([], dtype="S1"), original_dtype="|S4")
        assert out.dtype == np.dtype("|S4")
        assert out.size == 0

    def test_convert_bytes_to_object_strings(self):
        """Object-backed string arrays should restore object dtype."""
        data = np.array([b"alpha", b"beta"], dtype="S5")
        out = convert_bytes_to_strings(data, "object")
        assert out.dtype == object
        assert np.array_equal(out, np.array(["alpha", "beta"], dtype=object))

    def test_convert_bytes_to_fixed_width_bytes(self):
        """Fixed-width byte dtypes should be preserved without decoding."""
        data = np.array([b"alpha", b"beta"], dtype="S5")
        out = convert_bytes_to_strings(data, "|S5")
        assert out.dtype == np.dtype("|S5")
        assert np.array_equal(out, data)

    def test_convert_bytes_to_default_unicode_strings(self):
        """Unknown source dtypes should fall back to unicode arrays."""
        data = np.array([b"alpha", b"beta"], dtype="S5")
        out = convert_bytes_to_strings(data)
        assert out.dtype.kind == "U"
        assert np.array_equal(out, np.array(["alpha", "beta"]))

    def test_introspection(self):
        """Test that generated ufunc has proper introspection."""
        ufunc = PatchUFunc(np.add)

        assert hasattr(ufunc, "__name__")
        assert ufunc.__name__ == "add"
        assert hasattr(ufunc, "__doc__")
        assert ufunc.__doc__ is not None

    def test_method_binding(self, random_patch):
        """Test that generated ufunc can be bound as a method."""
        ufunc = PatchUFunc(np.multiply)

        # Test descriptor protocol works
        bound_ufunc = ufunc.__get__(random_patch, type(random_patch))
        result = bound_ufunc(random_patch)

        assert isinstance(result, dc.Patch)
        assert np.allclose(result.data, random_patch.data * random_patch.data)

        # accumulation and reduction should also work.
        pa1 = bound_ufunc.reduce(dim="time")
        pa2 = ufunc.reduce(random_patch, dim="time")
        assert pa1.equals(pa2)

        pa1 = bound_ufunc.accumulate(dim="time")
        pa2 = ufunc.accumulate(random_patch, dim="time")
        assert pa1.equals(pa2)

    def test_different_ufuncs(self, random_patch):
        """Test PatchUFunc works with different numpy ufuncs."""
        # Test with multiply
        mul_ufunc = PatchUFunc(np.multiply)
        mul_result = mul_ufunc(random_patch, 2.0)
        assert np.allclose(mul_result.data, random_patch.data * 2.0)

        # Test with subtract
        sub_ufunc = PatchUFunc(np.subtract)
        sub_result = sub_ufunc(random_patch, random_patch)
        assert np.allclose(sub_result.data, 0.0)

    def test_bound_calls(self, random_patch):
        """Test bound method calls using descriptor protocol."""
        ufunc = PatchUFunc(np.multiply)

        # Test bound call via __get__
        bound_ufunc = ufunc.__get__(random_patch, type(random_patch))
        result = bound_ufunc(2.0)
        assert isinstance(result, dc.Patch)
        assert np.allclose(result.data, random_patch.data * 2.0)

        # Test bound reduce call
        bound_result = bound_ufunc.reduce("time")
        unbound_result = ufunc.reduce(random_patch, "time")
        assert bound_result.equals(unbound_result)

        # Test bound accumulate call
        bound_result = bound_ufunc.accumulate("distance")
        unbound_result = ufunc.accumulate(random_patch, "distance")
        assert bound_result.equals(unbound_result)

    def test_unary_ufunc(self, random_patch):
        """Test PatchUFunc with unary ufuncs."""
        ufunc = PatchUFunc(np.abs)
        result = ufunc(random_patch)

        assert isinstance(result, dc.Patch)
        assert np.allclose(result.data, np.abs(random_patch.data))
        assert ufunc.__name__ == "absolute"

    def test_reduce_positional_args(self, random_patch):
        """Test reduce method with positional arguments."""
        ufunc = PatchUFunc(np.add)

        # Test with positional dim argument
        result = ufunc.reduce(random_patch, "time")
        expected = ufunc.reduce(random_patch, dim="time")
        assert result.equals(expected)

    def test_accumulate_positional_args(self, random_patch):
        """Test accumulate method with positional arguments."""
        ufunc = PatchUFunc(np.add)

        # Test with positional dim argument
        result = ufunc.accumulate(random_patch, "distance")
        expected = ufunc.accumulate(random_patch, dim="distance")
        assert result.equals(expected)

    def test_reduce_with_none_dim(self, random_patch):
        """Test reduce method with dim=None."""
        ufunc = PatchUFunc(np.add)

        # Test with explicit None dim
        result = ufunc.reduce(random_patch, dim=None)
        assert isinstance(result, dc.Patch)

    def test_accumulate_with_none_dim(self, random_patch):
        """Test accumulate method with dim=None."""
        ufunc = PatchUFunc(np.add)

        # Test with explicit None dim
        result = ufunc.accumulate(random_patch, dim=None)
        assert isinstance(result, dc.Patch)

    def test_bound_reduce_with_none(self, random_patch):
        """Test bound reduce method with None argument."""
        ufunc = PatchUFunc(np.add)
        bound_ufunc = ufunc.__get__(random_patch, type(random_patch))

        # Test bound call with None
        result = bound_ufunc.reduce(None)
        assert isinstance(result, dc.Patch)

    def test_bound_accumulate_with_none(self, random_patch):
        """Test bound accumulate method with None argument."""
        ufunc = PatchUFunc(np.add)
        bound_ufunc = ufunc.__get__(random_patch, type(random_patch))

        # Test bound call with None
        result = bound_ufunc.accumulate(None)
        assert isinstance(result, dc.Patch)

    def test_ufunc_with_no_name_or_doc(self):
        """Test PatchUFunc with ufunc that has no __name__ or __doc__."""

        # Create a mock ufunc-like object without __name__ or __doc__
        class MockUfunc:
            nin = 2
            nout = 1

            def __call__(self, *args, **kwargs):
                return np.add(*args, **kwargs)

        mock_ufunc = MockUfunc()
        ufunc = PatchUFunc(mock_ufunc)

        # Should use defaults
        assert ufunc.__name__ == "patch_ufunc"
        assert ufunc.__doc__ is None

    def test_comprehensive_bound_unbound_equivalence(self, random_patch):
        """Test that bound and unbound calls produce equivalent results."""
        ufunc = PatchUFunc(np.multiply)

        # Create bound version
        bound_ufunc = ufunc.__get__(random_patch, type(random_patch))

        # Test basic call equivalence
        unbound_result = ufunc(random_patch, 3.0)
        bound_result = bound_ufunc(3.0)
        assert bound_result.equals(unbound_result)

        # Test reduce equivalence with positional args
        unbound_reduce = ufunc.reduce(random_patch, "time", dtype=np.float32)
        bound_reduce = bound_ufunc.reduce("time", dtype=np.float32)
        assert bound_reduce.equals(unbound_reduce)

        # Test accumulate equivalence with keyword args
        unbound_accum = ufunc.accumulate(random_patch, dim="distance")
        bound_accum = bound_ufunc.accumulate(dim="distance")
        assert bound_accum.equals(unbound_accum)

    def test_multiple_binding_levels(self, random_patch):
        """Test binding a generated ufunc multiple times."""
        ufunc = PatchUFunc(np.add)

        # Bind once
        bound_once = ufunc.__get__(random_patch, type(random_patch))

        # Test that the bound instance works correctly
        result1 = bound_once(random_patch)
        unbound_result = ufunc(random_patch, random_patch)
        assert result1.equals(unbound_result)

    def test_get_with_none_object(self):
        """Test __get__ method with None object returns self."""
        ufunc = PatchUFunc(np.add)
        result = ufunc.__get__(None, None)
        assert result is ufunc

    def test_patch_ufunc_class_properties(self, random_patch):
        """A ufunc bound to a patch keeps its name and acts on that patch."""
        assert random_patch.multiply.__name__ == "multiply"
        assert random_patch.multiply(2) == random_patch * 2

    def test_out_parameter_raises(self, random_patch):
        """Since patches are immutable, we cant support out. Raise if provided."""
        match = "cannot be used"
        with pytest.raises(ParameterError, match=match):
            apply_ufunc(np.add, random_patch, random_patch, out=random_patch)

    def test_where_parameter_raises(self, random_patch):
        """A mask would leave the unselected cells unset, so where is refused."""
        mask = np.zeros(random_patch.shape, dtype=bool)
        calls = (
            lambda: apply_ufunc(np.multiply, random_patch, 2, where=mask),
            lambda: random_patch.apply_ufunc(np.multiply, 2, where=mask),
            lambda: np.multiply(random_patch, 2, where=mask),
            lambda: np.abs(random_patch, where=mask),
        )
        for call in calls:
            with pytest.raises(ParameterError, match="where"):
                call()

    def test_where_true_allowed(self, random_patch):
        """The default where=True selects everything, so it is accepted."""
        out = apply_ufunc(np.multiply, random_patch, 2, where=True)
        assert np.array_equal(out.data, random_patch.data * 2)


class TestApplyArrayFunc:
    """Tests for apply array func."""

    def test_reduce_signature_fallback(self, monkeypatch, random_patch):
        """Fallback to dummy signatures when ufunc introspection fails."""
        real_signature = array_utils.inspect.signature

        def _signature(obj):
            if getattr(obj, "__name__", None) == "reduce":
                raise TypeError("simulated signature failure")
            return real_signature(obj)

        monkeypatch.setattr(array_utils.inspect, "signature", _signature)
        out = apply_array_func(np.add.reduce, random_patch, axis=1)
        assert isinstance(out, dc.Patch)
        assert out.shape[1] == 1

    def test_accumulate_signature_fallback(self, monkeypatch, random_patch):
        """Fallback to dummy signatures when accumulate introspection fails."""
        real_signature = array_utils.inspect.signature

        def _signature(obj):
            if getattr(obj, "__name__", None) == "accumulate":
                raise ValueError("simulated signature failure")
            return real_signature(obj)

        monkeypatch.setattr(array_utils.inspect, "signature", _signature)
        out = apply_array_func(np.add.accumulate, random_patch, axis=1)
        assert isinstance(out, dc.Patch)
        assert out.shape == random_patch.shape

    def test_unknown_signature_failure_reraises(self, monkeypatch, random_patch):
        """Unknown callables with introspection failure should re-raise."""

        def shape_changing_func(data):
            return data[0]

        shape_changing_func.__name__ = "not_a_ufunc_method"
        real_signature = array_utils.inspect.signature

        def _signature(obj):
            if getattr(obj, "__name__", None) == "not_a_ufunc_method":
                raise TypeError("simulated signature failure")
            return real_signature(obj)

        monkeypatch.setattr(array_utils.inspect, "signature", _signature)
        with pytest.raises(TypeError, match="simulated signature failure"):
            apply_array_func(shape_changing_func, random_patch)

    def test_function_without_axis_parameter_error(self, random_patch):
        """Test that functions without axis parameter that change shape raise error."""

        # Create a mock function that changes shape but has no axis parameter
        def shape_changing_func(data):
            # Return a different shape to trigger the error path
            return np.array([1, 2, 3])  # Always return same small array

        # Remove any axis-related attributes to ensure no axis parameter
        shape_changing_func.__name__ = "test_func"

        # This should trigger the ParameterError
        msg = "result of test_func without an axis parameter"
        with pytest.raises(ParameterError, match=msg):
            apply_array_func(shape_changing_func, random_patch)

    def test_function_without_axis_parameter_same_shape(self, random_patch):
        """Test functions without axis parameter but same shape work fine."""

        # Create a mock function that keeps the same shape
        def same_shape_func(data):
            # Return same shape but modified data
            return data * 2

        same_shape_func.__name__ = "same_shape_test"

        # This should work fine
        result = apply_array_func(same_shape_func, random_patch)

        assert isinstance(result, dc.Patch)
        assert result.shape == random_patch.shape
        assert np.allclose(result.data, random_patch.data * 2)

    def test_no_axis_signature_same_shape_success(self, random_patch):
        """Function without axis parameter, same shape returns success."""

        # Create a function that has no 'axis' in its signature and preserves shape
        def element_wise_func(data):
            """A simple element-wise function that preserves array shape."""
            return np.abs(data) + 1

        # Ensure the function has a name for error reporting
        element_wise_func.__name__ = "element_wise_func"

        result = apply_array_func(element_wise_func, random_patch)

        # Verify the result
        assert isinstance(result, dc.Patch)
        assert result.shape == random_patch.shape
        assert result.coords.equals(random_patch.coords)  # coords should be preserved
        # attrs should be preserved, apart from the id which says an array
        # function was applied -- which is the one thing that did happen.
        managed = ("data_id",)
        assert result.attrs.drop(*managed) == random_patch.attrs.drop(*managed)
        assert result.attrs.data_id != random_patch.attrs.data_id
        assert np.allclose(result.data, np.abs(random_patch.data) + 1)


class TestNumpyFunctionHandlers:
    """Tests for numpy functions whose coordinates need special handling."""

    @pytest.fixture(scope="class")
    def patch_3d(self):
        """A patch with three dimensions of different lengths."""
        data = np.arange(24.0).reshape(2, 3, 4)
        coords = {"a": np.arange(2), "b": np.arange(3), "c": np.arange(4)}
        return dc.Patch(data=data, coords=coords, dims=("a", "b", "c"))

    @pytest.mark.parametrize(
        "func",
        [
            np.mean,
            np.median,
            lambda x, **kw: np.percentile(x, 50, **kw),
            np.add.reduce,
        ],
    )
    def test_keepdims(self, random_patch, func):
        """keepdims=True gives the same patch as the default."""
        out = func(random_patch, axis=1, keepdims=True)
        expected = func(random_patch, axis=1)
        assert out.coords == expected.coords
        assert np.allclose(out.data, expected.data)

    def test_take_is_not_keepdims(self, random_patch):
        """Selecting one sample is not a reduction, so it still raises."""
        with pytest.raises(CoordDataError):
            np.take(random_patch, [5], axis=1)

    @pytest.mark.parametrize("axes", [None, (0, 2, 1), (-1, 0, 1)])
    def test_transpose(self, patch_3d, axes):
        """np.transpose moves the coordinates with the data."""
        out = np.transpose(patch_3d, axes)
        expected = np.transpose(patch_3d.data, axes)
        assert out.shape == expected.shape
        assert np.array_equal(out.data, expected)
        for dim, length in zip(out.dims, out.shape, strict=True):
            assert len(out.get_coord(dim)) == length

    def test_swapaxes(self, patch_3d):
        """np.swapaxes is a transpose of two dimensions."""
        out = np.swapaxes(patch_3d, 0, -2)
        assert out.dims == ("b", "a", "c")
        assert np.array_equal(out.data, np.swapaxes(patch_3d.data, 0, -2))

    @pytest.mark.parametrize("axis", [None, -1])
    def test_squeeze(self, random_patch, axis):
        """np.squeeze removes length one dimensions and their coordinates."""
        reduced = np.mean(random_patch, axis=1)
        out = np.squeeze(reduced, axis=axis)
        assert out.dims == ("distance",)
        assert out.get_coord("distance") == random_patch.get_coord("distance")
        assert np.array_equal(out.data, reduced.data[:, 0])

    @pytest.mark.parametrize(("axis", "dims"), [(0, ("b", "c")), ((0, 1), ("c",))])
    def test_squeeze_some(self, patch_3d, axis, dims):
        """np.squeeze removes only the length one dimensions it is given."""
        reduced = np.mean(patch_3d, axis=(0, 1))
        assert np.squeeze(reduced, axis=axis).dims == dims

    @pytest.mark.parametrize("func", [np.flip, lambda x: np.flip(x, axis=1), np.fliplr])
    def test_flip(self, random_patch, func):
        """np.flip flips the coordinates with the data."""
        out = func(random_patch)
        assert np.array_equal(out.data, func(random_patch.data))
        time = random_patch.get_array("time")
        assert np.array_equal(out.get_array("time"), time[::-1])

    def test_flipud(self, random_patch):
        """np.flipud flips the first dimension."""
        out = np.flipud(random_patch)
        distance = random_patch.get_array("distance")
        assert np.array_equal(out.get_array("distance"), distance[::-1])
        assert np.array_equal(out.data, np.flipud(random_patch.data))

    @pytest.mark.parametrize("n", [1, 2])
    def test_diff_time(self, random_patch, n):
        """np.diff labels each difference with its samples' midpoint."""
        out = np.diff(random_patch, n=n, axis=1)
        assert np.array_equal(out.data, np.diff(random_patch.data, n=n, axis=1))
        time = random_patch.get_coord("time")
        values = time.values
        expected = values[:-n] + (values[n:] - values[:-n]) / 2
        assert np.array_equal(out.get_array("time"), expected)
        assert out.get_coord("time").step == time.step

    def test_diff_default_axis(self, random_patch):
        """Without an axis np.diff uses the last dimension, as numpy does."""
        out = np.diff(random_patch)
        assert out.shape == (random_patch.shape[0], random_patch.shape[1] - 1)
        assert out.get_coord("distance") == random_patch.get_coord("distance")

    def test_diff_uneven(self):
        """Uneven coordinates get the midpoint of each pair."""
        patch = dc.Patch(data=np.arange(4.0), coords={"x": [0, 1, 3, 7]}, dims=("x",))
        assert np.array_equal(np.diff(patch).get_array("x"), [0.5, 2.0, 5.0])

    def test_diff_descending_unsigned(self):
        """Unsigned coordinates do not wrap when they decrease."""
        coords = {"x": np.array([3, 2, 0], dtype=np.uint8)}
        patch = dc.Patch(data=np.arange(3.0), coords=coords, dims=("x",))
        assert np.array_equal(np.diff(patch).get_array("x"), [2.5, 1.0])

    @pytest.mark.parametrize("n", [0, 5])
    def test_diff_n_edges(self, n):
        """n=0 is the identity and n past the end is empty, as in numpy."""
        coords = {"x": np.array(["a", "b", "c", "d"])} if n == 0 else {"x": range(4)}
        patch = dc.Patch(data=np.arange(4.0), coords=coords, dims=("x",))
        out = np.diff(patch, n=n)
        assert np.array_equal(out.data, np.diff(patch.data, n=n))
        assert len(out.get_coord("x")) == len(out.data)

    def test_diff_distance(self, random_patch):
        """Integer coordinates get float midpoints and keep their units."""
        out = np.diff(random_patch, axis=0)
        distance = random_patch.get_coord("distance")
        values = distance.values
        assert np.array_equal(out.get_array("distance"), (values[:-1] + values[1:]) / 2)
        assert out.get_coord("distance").units == distance.units
        assert out.get_coord("time") == random_patch.get_coord("time")

    def test_diff_associated_coords(self, random_patch_with_lat_lon):
        """Coordinates along the differenced dimension are dropped, with a warning."""
        patch = random_patch_with_lat_lon
        with pytest.warns(DASCoreWarning, match="latitude"):
            assert "latitude" not in np.diff(patch, axis=0).coords.coord_map
        kept = np.diff(patch, axis=1).get_array("latitude")
        assert np.array_equal(kept, patch.get_array("latitude"))

    @pytest.mark.parametrize("kwarg", ["prepend", "append"])
    def test_diff_prepend_append(self, random_patch, kwarg):
        """Prepend and append have no coordinates, so are refused."""
        with pytest.raises(ParameterError, match=kwarg):
            np.diff(random_patch, axis=1, **{kwarg: 0})

    def test_gradient_all_axes(self, random_patch):
        """np.gradient returns one patch per axis, each on the input coords."""
        out = np.gradient(random_patch, 2.0, 3.0, edge_order=2)
        expected = np.gradient(random_patch.data, 2.0, 3.0, edge_order=2)
        assert isinstance(out, tuple) and len(out) == 2
        for patch, array in zip(out, expected, strict=True):
            assert patch.coords == random_patch.coords
            assert np.allclose(patch.data, array)

    def test_gradient_one_axis(self, random_patch):
        """With one axis np.gradient returns one patch."""
        out = np.gradient(random_patch, 2.0, axis=1, edge_order=2)
        expected = np.gradient(random_patch.data, 2.0, axis=1, edge_order=2)
        assert out.coords == random_patch.coords
        assert np.allclose(out.data, expected)

    @pytest.mark.parametrize(
        "func",
        [
            lambda x: np.gradient(x, axis=(0, 0)),
            lambda x: np.flip(x, axis=5),
            lambda x: np.squeeze(x, axis=(1, -1)),
        ],
    )
    def test_bad_axes(self, random_patch, func):
        """Repeated or out of range axes raise, as they do in numpy."""
        with pytest.raises(ValueError):
            func(random_patch)

    def test_gradient_array_spacing(self):
        """One array of spacings cannot apply to several axes."""
        coords = {"x": np.arange(3), "y": np.arange(3)}
        patch = dc.Patch(data=np.eye(3), coords=coords, dims=("x", "y"))
        with pytest.raises(ValueError):
            np.gradient(patch, np.array([0.0, 1.0, 3.0]))

    def test_gradient_shared_spacing(self, random_patch):
        """A single spacing applies to every axis."""
        out = np.gradient(random_patch, 2.0, axis=(0, 1))
        expected = np.gradient(random_patch.data, 2.0, axis=(0, 1))
        for patch, array in zip(out, expected, strict=True):
            assert np.allclose(patch.data, array)

    @pytest.mark.parametrize("func", [np.sort, np.argsort, np.partition])
    def test_sort_refused(self, random_patch, func):
        """Sorting values leaves the coordinates meaningless."""
        args = (1,) if func is np.partition else ()
        with pytest.raises(ParameterError, match="sort_coords"):
            func(random_patch, *args)

    @pytest.mark.parametrize("func", [np.fft.fft, np.fft.fftshift])
    def test_fft_refused(self, random_patch, func):
        """numpy.fft functions point to patch.dft."""
        with pytest.raises(ParameterError, match="dft"):
            func(random_patch)


class TestHashArray:
    """Tests for hash_array."""

    @pytest.mark.parametrize("dtype", ["int64", "float64", "datetime64[ns]"])
    def test_empty_multidimensional(self, dtype):
        """Empty arrays have stable hashes that still distinguish shapes."""
        first = np.empty((2, 0), dtype=dtype)
        assert hash_array(first) == hash_array(first.copy())
        assert hash_array(first) != hash_array(np.empty((0, 2), dtype=dtype))

    def test_returns_hex_string_of_length_32(self):
        """Output is a 32-character hex string (16-byte digest)."""
        result = hash_array(np.array([1, 2, 3]))
        assert isinstance(result, str)
        assert len(result) == 32

    def test_copy_same_hash(self):
        """A copy of an array produces the same hash."""
        a = np.array([1.0, 2.0, 3.0])
        assert hash_array(a) == hash_array(a.copy())

    def test_different_values_different_hash(self):
        """Different data produces a different hash."""
        a = np.array([1, 2, 3])
        b = np.array([1, 2, 4])
        assert hash_array(a) != hash_array(b)

    def test_different_dtype_different_hash(self):
        """Same raw shape but different dtype produces a different hash."""
        a = np.array([1, 2, 3], dtype=np.int32)
        b = np.array([1, 2, 3], dtype=np.int64)
        assert hash_array(a) != hash_array(b)

    def test_different_shape_different_hash(self):
        """Same values but reshaped produce a different hash."""
        a = np.arange(6).reshape(2, 3)
        b = np.arange(6).reshape(3, 2)
        assert hash_array(a) != hash_array(b)

    def test_object_array_raises(self):
        """Object arrays are not supported."""
        with pytest.raises(ParameterError):
            hash_array(np.array([1, "a"], dtype=object))

    def test_non_contiguous_matches_contiguous(self):
        """A non-C-contiguous view hashes identically to its contiguous copy."""
        base = np.arange(12).reshape(3, 4)
        # Fortran-order (non-C-contiguous)
        non_contig = np.asfortranarray(base)
        assert not non_contig.flags.c_contiguous
        assert hash_array(base) == hash_array(non_contig)

    def test_datetime_array_hashes(self):
        """Datetime arrays should hash without special casing at call sites."""
        arr = np.array(["2020-01-01", "2020-01-02"], dtype="datetime64[ns]")
        assert hash_array(arr) == hash_array(arr.copy())


class TestArrayBackends:
    """Tests for operators applied to patches backed by other array libraries."""

    @pytest.fixture(scope="class")
    def xps(self):
        """The reference implementation of the array API standard."""
        return pytest.importorskip("array_api_strict")

    @pytest.fixture(scope="class")
    def backend_patch(self, random_patch, to_backend) -> dc.Patch:
        """A patch whose data are backed by the array backend under test."""
        return to_backend(random_patch)

    @pytest.fixture(scope="class")
    def int_numpy_patch(self, random_patch) -> dc.Patch:
        """A patch with integer data."""
        data = (np.asarray(random_patch.data) * 10).astype("int32")
        # The two routes under comparison start from one patch, so the
        # random id `new(data=...)` gives this one is stated here instead.
        out = random_patch.new(data=data)
        ids = ("origin_id", "data_id")
        return out.update_attrs(**{x: getattr(random_patch.attrs, x) for x in ids})

    @pytest.fixture(scope="class")
    def int_patch(self, int_numpy_patch, to_backend) -> dc.Patch:
        """A patch with integer data on the backend under test."""
        return to_backend(int_numpy_patch)

    def _assert_matches_numpy(self, out, expected, backend):
        """The output keeps its backend and matches the patch numpy returns."""
        assert backend_name(out.data) == backend
        array = np.asarray(out.data)
        assert array.dtype == expected.data.dtype
        assert out.dims == expected.dims
        assert out.coords == expected.coords
        # Not which data each is: the two sides are built by separate
        # `new(data=...)` calls, and each such array is its own.
        ids = {"origin_id", "data_id"}
        assert out.attrs.model_dump(exclude=ids) == expected.attrs.model_dump(
            exclude=ids
        )
        assert np.allclose(array, np.asarray(expected.data), equal_nan=True)

    def test_scalar_operand(self, backend_patch, random_patch, backend):
        """Operations with python scalars stay on the patch's backend."""
        with warnings_as_errors():
            out = backend_patch / 10 + 1
        self._assert_matches_numpy(out, random_patch / 10 + 1, backend)

    def test_patch_operand(self, backend_patch, random_patch, backend):
        """So do operations between two patches."""
        with warnings_as_errors():
            out = backend_patch * backend_patch
        self._assert_matches_numpy(out, random_patch * random_patch, backend)

    def test_reversed_operand(self, backend_patch, random_patch, backend):
        """Reversed operators (scalar on the left) also work."""
        with warnings_as_errors():
            out = 1 - backend_patch
        self._assert_matches_numpy(out, 1 - random_patch, backend)

    def test_unary_ufunc(self, backend_patch, random_patch, backend):
        """Unary ufuncs use the backend's own implementation."""
        with warnings_as_errors():
            out = np.exp(backend_patch)
        self._assert_matches_numpy(out, np.exp(random_patch), backend)

    def test_numpy_array_operand(self, backend_patch, random_patch, backend):
        """A numpy array operand is converted to the patch's backend."""
        other = np.ones(backend_patch.shape)
        with warnings_as_errors():
            out = backend_patch + other
        self._assert_matches_numpy(out, random_patch + other, backend)

    def test_comparison_clears_units(self, backend_patch, backend):
        """Comparisons return bool data, which have no units."""
        with warnings_as_errors():
            out = backend_patch > 0
        assert backend_name(out.data) == backend
        assert array_namespace(out.data).isdtype(out.data.dtype, "bool")
        assert out.attrs.data_units is None

    def test_dtype_argument(self, backend_patch, backend):
        """A dtype argument is not mistaken for an array from the backend."""
        with pytest.warns(NumpyFallbackWarning):
            out = backend_patch.add.reduce(dim="time", dtype=np.float32)
        assert backend_name(out.data) == backend

    def test_reduce_falls_back(self, backend_patch, random_patch, backend):
        """Reductions have no array API equivalent, so they use numpy."""
        with pytest.warns(NumpyFallbackWarning, match="reduce"):
            out = backend_patch.add.reduce(dim="time")
        self._assert_matches_numpy(out, random_patch.add.reduce(dim="time"), backend)

    def test_array_function_falls_back(self, backend_patch, random_patch, backend):
        """So do numpy functions applied to a patch."""
        with pytest.warns(NumpyFallbackWarning, match="mean"):
            out = np.mean(backend_patch, axis=0)
        self._assert_matches_numpy(out, np.mean(random_patch, axis=0), backend)

    def test_patch_method_functions(self, backend_patch, random_patch, backend):
        """Numpy functions with a patch method stay on the backend."""
        with warnings_as_errors():
            out = np.flip(np.transpose(backend_patch), axis=0)
        expected = np.flip(np.transpose(random_patch), axis=0)
        self._assert_matches_numpy(out, expected, backend)

    def test_diff_falls_back(self, backend_patch, random_patch, backend):
        """np.diff uses numpy and returns to the backend."""
        with pytest.warns(NumpyFallbackWarning, match="diff"):
            out = np.diff(backend_patch, axis=1)
        self._assert_matches_numpy(out, np.diff(random_patch, axis=1), backend)

    def test_units_fall_back(self, backend_patch, random_patch, backend):
        """Units are implemented with pint, which only wraps numpy arrays."""
        with pytest.warns(NumpyFallbackWarning):
            out = backend_patch * get_quantity("m")
        expected = random_patch * get_quantity("m")
        self._assert_matches_numpy(out, expected, backend)
        assert out.attrs.data_units == expected.attrs.data_units

    def test_ufunc_outside_the_standard(self, backend_patch, random_patch, backend):
        """Ufuncs the standard doesn't define still match numpy.

        Whether they need the numpy fallback depends on the backend, since
        array-api-compat's wrappers expose more than the standard requires.
        """
        with suppress_warnings(NumpyFallbackWarning):
            out = np.fmod(backend_patch, 2)
        self._assert_matches_numpy(out, np.fmod(random_patch, 2), backend)

    def test_foreign_array_operand_converted(
        self, backend_patch, random_patch, backend
    ):
        """An operand which is a bare array from the backend crosses too."""
        array = np.asarray(random_patch.data) + 1
        other = to_backend_array(backend_patch, array)
        with suppress_warnings(NumpyFallbackWarning):
            out = np.fmod(backend_patch, other)
        self._assert_matches_numpy(out, np.fmod(random_patch, array), backend)

    def test_reduction_dtype_without_equivalent(
        self, backend_patch, random_patch, backend
    ):
        """A dtype the standard cannot reduce is reduced by numpy."""
        array = np.asarray(random_patch.data) > 0.5
        numpy_patch = random_patch.new(data=array)
        patch = backend_patch.new(data=to_backend_array(backend_patch, array))
        # The standard has no minimum of a boolean array, but numpy does.
        with suppress_warnings(NumpyFallbackWarning):
            out = patch.min("time")
        self._assert_matches_numpy(out, numpy_patch.min("time"), backend)

    def test_aggregation_the_standard_lacks(self, backend_patch, random_patch):
        """An aggregation with no name in the standard goes straight to the func."""
        # aggregate promises nothing about the backend of its output, so
        # everything but the backend has to survive.
        out = backend_patch.aggregate(dim=None, method="median")
        expected = random_patch.aggregate(dim=None, method="median")
        array = np.asarray(out.data)
        assert array.dtype == expected.data.dtype
        assert out.dims == expected.dims
        assert out.coords == expected.coords
        assert out.attrs == expected.attrs
        assert np.allclose(array, np.asarray(expected.data))

    @pytest.mark.parametrize("dtype", ["int32", "bool"])
    @pytest.mark.parametrize(
        "name", ["min", "max", "sum", "mean", "std", "demean", "standardize"]
    )
    def test_dtypes_without_fractions(
        self, name, dtype, backend_patch, random_patch, backend
    ):
        """Data which can't hold a fraction still match numpy exactly."""
        array = (np.asarray(random_patch.data) * 10).astype(dtype)
        numpy_patch = random_patch.new(data=array)
        patch = backend_patch.new(data=to_backend_array(backend_patch, array))
        with suppress_warnings(NumpyFallbackWarning):
            out = getattr(patch, name)("time")
            expected = getattr(numpy_patch, name)("time")
        self._assert_matches_numpy(out, expected, backend)

    @pytest.mark.parametrize("norm", ["l1", "l2", "max", "bit"])
    def test_normalize_integer_data(self, norm, backend_patch, random_patch, backend):
        """Every normalization divides, so integer data must promote."""
        array = (np.asarray(random_patch.data) * 10).astype("int32")
        numpy_patch = random_patch.new(data=array)
        patch = backend_patch.new(data=to_backend_array(backend_patch, array))
        with suppress_warnings(NumpyFallbackWarning):
            out = patch.normalize("time", norm=norm)
            expected = numpy_patch.normalize("time", norm=norm)
        self._assert_matches_numpy(out, expected, backend)

    def test_no_equivalent_in_the_standard(self, xps):
        """A ufunc the standard lacks has no equivalent to look up."""
        array = xps.asarray([1.0, 2.0])
        assert array_utils._get_backend_ufunc(np.fmod, array) is None
        assert array_utils._get_backend_ufunc(np.power, array) is xps.pow

    @pytest.mark.parametrize("numpy_name,array_api_name", sorted(UFUNC_NAMES.items()))
    def test_renamed_ufuncs_exist(self, numpy_name, array_api_name, xps):
        """Each renamed ufunc exists under both names."""
        assert isinstance(getattr(np, numpy_name), np.ufunc)
        assert hasattr(xps, array_api_name)

    def test_numpy_scalar_operand(self, backend_patch, random_patch, backend):
        """Numpy scalars are converted; they are not python scalars."""
        with warnings_as_errors():
            out = backend_patch + np.float64(1)
        self._assert_matches_numpy(out, random_patch + np.float64(1), backend)

    def test_sequence_operand_falls_back(self, backend_patch, random_patch, backend):
        """Sequences have no dtype, and the standard won't promote them."""
        other = [1] * backend_patch.shape[-1]
        with pytest.warns(NumpyFallbackWarning):
            out = backend_patch + other
        self._assert_matches_numpy(out, random_patch + other, backend)

    def test_ufunc_keyword_falls_back(self, backend_patch, random_patch, backend):
        """Numpy-only ufunc keywords have no array API equivalent."""
        with pytest.warns(NumpyFallbackWarning):
            out = np.add(backend_patch, 1, casting="same_kind")
        expected = np.add(random_patch, 1, casting="same_kind")
        self._assert_matches_numpy(out, expected, backend)

    def test_stored_units_fall_back(self, backend_patch, random_patch, backend):
        """Units stored on a patch become quantities when patches align."""
        with suppress_warnings(NumpyFallbackWarning):
            out = backend_patch.set_units("m") * backend_patch.set_units("m")
        expected = random_patch.set_units("m") * random_patch.set_units("m")
        self._assert_matches_numpy(out, expected, backend)
        assert out.attrs.data_units == expected.attrs.data_units

    def test_integer_data_falls_back(self, int_patch, int_numpy_patch, backend):
        """Numpy and the standard disagree most on integer data."""
        with pytest.warns(NumpyFallbackWarning):
            out = np.rint(int_patch)
        # numpy casts integers up to floats here, the standard does not.
        expected = np.rint(int_numpy_patch)
        assert np.asarray(out.data).dtype == expected.data.dtype
        assert backend_name(out.data) == backend

    def test_broadcast_keeps_backend(self, backend_patch, random_patch, backend):
        """Broadcasting a patch up to a shape doesn't convert its data."""
        collapsed = backend_patch.mean("time")
        with suppress_warnings(NumpyFallbackWarning):
            out = collapsed.make_broadcastable_to(backend_patch.shape)
        assert backend_name(out.data) == backend
        assert out.shape == backend_patch.shape

    def test_other_backend_operand(self, backend_patch, backend):
        """An array from a third backend is not passed to this one."""
        other = _OtherBackendArray(np.ones(backend_patch.shape))
        assert not array_utils._operand_can_apply(other, backend_patch.data)

    @pytest.mark.parametrize("ufunc", [np.absolute, np.power, np.arctan2, np.rint])
    def test_renamed_ufunc_values(self, ufunc, backend_patch, random_patch, backend):
        """Renamed ufuncs give the same answer as numpy does."""
        with warnings_as_errors():
            out = ufunc(backend_patch, 2) if ufunc.nin == 2 else ufunc(backend_patch)
        expected = ufunc(random_patch, 2) if ufunc.nin == 2 else ufunc(random_patch)
        self._assert_matches_numpy(out, expected, backend)

"""Tests for coordinate object."""

from __future__ import annotations

import datetime
import itertools
import pickle
import re
import tracemalloc
import warnings
from collections.abc import Mapping
from fractions import Fraction
from functools import partial
from io import BytesIO
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest
import rich.text
from pydantic import ValidationError

import dascore as dc
from dascore.compat import random_state
from dascore.constants import ONE_SECOND
from dascore.core.coords import (
    BaseCoord,
    BaseNumericCoord,
    Blank,
    CoordString,
    CoordSummary,
    Grid,
    NumericCoord,
    _blank_coord,
    _CoordModel,
    concat_coords,
    get_compatible_values,
    get_coord,
)
from dascore.exceptions import CoordError, ParameterError, TimeOverflowError
from dascore.units import get_quantity, m, percent
from dascore.utils.array import _coerce_text_array, _is_text_coercible_array
from dascore.utils.misc import all_close, register_func, suppress_warnings
from dascore.utils.time import dtype_time_like, is_datetime64, is_timedelta64, to_float

COORDS = []


@pytest.fixture(scope="session")
@register_func(COORDS)
def evenly_sampled_coord():
    """Create coordinates which are evenly sampled."""
    ar = np.arange(0, 100, 1)
    return get_coord(data=ar)


@pytest.fixture(scope="session")
@register_func(COORDS)
def evenly_sampled_reversed_coord():
    """Create coordinates which are evenly sampled."""
    ar = np.arange(0, -100, -1)
    return get_coord(data=ar)


@pytest.fixture(scope="session")
@register_func(COORDS)
def evenly_sampled_float_coord_with_units():
    """Create coordinates which are evenly sampled and have units."""
    ar = np.arange(1, 100, 1 / 3)
    return get_coord(data=ar, units="m")


@pytest.fixture(scope="session")
@register_func(COORDS)
def evenly_sampled_float_reverse_units_coord():
    """Create coordinates which are evenly sampled and have units."""
    ar = np.arange(-1, -100, -1 / 3)
    return get_coord(data=ar, units="m")


@pytest.fixture(scope="session")
@register_func(COORDS)
def evenly_sampled_date_coord():
    """Create coordinates which are evenly sampled."""
    ar = dc.to_datetime64(np.arange(1, 100_000, 1_000))
    return get_coord(data=ar)


@pytest.fixture(scope="session")
@register_func(COORDS)
def evenly_sampled_time_delta_coord():
    """Create coordinates which are evenly sampled."""
    ar = dc.to_timedelta64(np.arange(1, 100_000, 1_000))
    return get_coord(data=ar)


@pytest.fixture(scope="session")
@register_func(COORDS)
def monotonic_float_coord():
    """Create coordinates which are not evenly sampled."""
    ar = np.cumsum(np.abs(random_state.rand(100)))
    return get_coord(data=ar)


@pytest.fixture(scope="session")
@register_func(COORDS)
def reverse_monotonic_float_coord():
    """Create coordinates which are evenly sampled."""
    ar = np.cumsum(np.abs(random_state.rand(100)))[::-1]
    return get_coord(data=ar)


@pytest.fixture(scope="session")
@register_func(COORDS)
def monotonic_datetime_coord():
    """Create coordinates which are evenly sampled."""
    ar = np.cumsum(np.abs(random_state.rand(100) * 1_000))
    return get_coord(data=dc.to_datetime64(ar))


@pytest.fixture(scope="session")
@register_func(COORDS)
def reverse_monotonic_datetime_coord():
    """Create coordinates which are evenly sampled."""
    ar = -np.cumsum(np.abs(random_state.rand(100) * 1_000))
    return get_coord(data=dc.to_datetime64(ar))


@pytest.fixture(scope="session")
@register_func(COORDS)
def random_coord():
    """Create coordinates which are evenly sampled."""
    ar = random_state.rand(100) * 1_000
    return get_coord(data=ar)


@pytest.fixture(scope="session")
@register_func(COORDS)
def random_date_coord():
    """Create coordinates which are evenly sampled."""
    ar = random_state.rand(100) * 1_000
    return get_coord(data=dc.to_datetime64(ar))


@pytest.fixture(scope="session")
def string_coord():
    """Create a simple string coordinate."""
    return get_coord(data=np.array(["alpha", "beta", "gamma", "delta"]))


# This is a "special case" so it isnt aggregated into meta fixture.
@pytest.fixture(scope="class")
def basic_non_coord():
    """Create a simple non coord."""
    out = get_coord(data=10)
    return out


@pytest.fixture(scope="session", params=COORDS)
def coord(request) -> BaseCoord:
    """Meta-fixture for returning all coords."""
    return request.getfixturevalue(request.param)


@pytest.fixture(scope="session")
def long_coord(coord) -> BaseCoord:
    """The coord meta-fixture, for tests which need one longer than 7.

    Every coord in COORDS is at least 100 long. Do not add `params=COORDS`
    here: `coord` is already parametrized over them, so a second pass runs
    each test once per pair of coords to see the same twelve.
    """
    assert len(coord) > 7
    return coord


@pytest.fixture()
def degenerate_time_coord():
    """Return a simple degenerate coord."""
    return get_coord(data=10, dtype="datetime64[ns]")


@pytest.fixture(scope="session")
def two_d_coord():
    """Return a 2D coordinate."""
    ar = np.ones((10, 10))
    return get_coord(data=ar, units="m/s")


def labels_unknown(coord) -> bool:
    """Whether a coordinate's labels are unknown, so it answers only by samples."""
    try:
        coord.order(np.array([0]))
    except Exception as err:
        return "only by samples" in str(err) and pd.isnull(coord.values).all()
    return False


def assert_value_in_one_step(coord, index, value, greater=True):
    """Ensure value at index is within one step of value."""
    # reverse greater for reverse monotonic
    coord_value = coord.values[index]
    if greater:
        assert value <= coord_value
    else:
        assert value >= coord_value
    # next we ensure value is in the correct index. This is a little
    # bit complicated by reverse order coords.
    val1 = coord.values[index + 1]
    val2 = coord.values[index - 1]
    assert (val1 <= value <= val2) or (val2 <= value <= val1)


class TestBasics:
    """A suite of basic tests for coordinates."""

    def test_bad_init(self):
        """Ensure no parameters raises error."""
        with pytest.raises(CoordError):
            get_coord()

    def test_value(self, coord):
        """All coords should return an array with the values attr."""
        ar = coord.values
        assert isinstance(ar, np.ndarray)

    def test_len_one_array(self):
        """Ensure one length array returns coord."""
        ar = np.array([10])
        coord = get_coord(data=ar)
        assert isinstance(coord, BaseCoord)
        assert len(coord) == 1

    def test_empty_array(self):
        """An empty array should also be a valid coordinate."""
        ar = np.array([])
        coord = get_coord(data=ar)
        assert isinstance(coord, BaseCoord)
        assert len(coord) == 0

    def test_coord_input(self, coord):
        """A coordinate should be valid input."""
        assert get_coord(data=coord) == coord

    def test_cant_add_extra_fields(self, evenly_sampled_coord):
        """Ensure coordinates are immutable."""
        with pytest.raises(ValueError, match="Instance is frozen"):
            evenly_sampled_coord.bob = 1

    def test_sort(self, coord):
        """Ensure every coord can be sorted."""
        if coord.degenerate or len(coord.shape) > 1:
            return  # no need to test degenerate coord or multidim
        data = coord.values
        new, indexer = coord.sort()
        assert new.dtype == coord.dtype
        assert new.sorted
        assert not new.degenerate
        assert not new.reverse_sorted
        assert len(new) == len(coord)
        assert data[indexer] is not None

    def test_reverse_sort(self, coord):
        """Ensure every coord can be reverse sorted."""
        if coord.degenerate or len(coord.shape) > 1:
            return  # no need to test degenerate coord or multidim
        data = coord.values
        new, indexer = coord.sort(reverse=True)
        assert new.dtype == coord.dtype
        assert not new.sorted
        assert new.reverse_sorted
        assert len(new) == len(coord)
        assert data[indexer] is not None

    def test_immutable(self, evenly_sampled_coord):
        """Fields can't change once created."""
        with pytest.raises((TypeError, ValueError), match="Instance is frozen"):
            evenly_sampled_coord.start = 10

    def test_values_immutable(self, coord):
        """Values should all be immutable arrays."""
        with pytest.raises(ValueError, match="assignment destination is read-only"):
            coord.values[0] = coord.values[1]

    def test_data_is_values(self, coord):
        """`data` is an alias of `values`."""
        np.testing.assert_array_equal(coord.data, coord.values)

    def test_str(self, coord):
        """All coords should be convertible to str."""
        out = str(coord)
        assert isinstance(out, str)

    def test_rich(self, coord):
        """Each coord should have nice rich printing."""
        out = coord.__rich__()
        assert isinstance(out, rich.text.Text)

    def test_snap(self, coord):
        """Tests for snapping coordinates."""
        out = coord.snap()
        assert isinstance(out, BaseCoord)
        assert out.shape == coord.shape
        assert out.size == coord.size
        # sort order should stay the same
        if coord.reverse_sorted:
            assert out.reverse_sorted
        if coord.sorted:
            assert out.sorted

    def test_default_units(self):
        """Default units should be None."""
        out = get_coord(data=np.arange(10))
        assert out.units is None

    def test_min_max_align_with_array(self, coord):
        """Min/max values should match the same operation on data."""
        if coord.degenerate:
            return
        values = coord.values
        assert coord.min() == np.min(values)
        assert coord.max() == np.max(values)
        assert coord.max() > coord.min()

    def test_can_pickle(self, coord):
        """Ensure each coord can be pickled/unpickled, both should be equal."""
        len(coord)
        bio = BytesIO()
        pickle.dump(coord, bio)
        bio.seek(0)
        new = pickle.load(bio)
        assert new == coord

    def test_like_coords_have_s_units(self, coord):
        """Time like coordinates should have units of s set automatically."""
        if dtype_time_like(coord.dtype):
            assert coord.units == get_quantity("s")

    def test_convert_simple_units(self, coord):
        """Ensure units can be converted/set."""
        # time always units of s
        if dtype_time_like(coord.dtype):
            pytest.skip("Time units cannot be converted.")
        out_m = coord.convert_units("m")
        assert dc.get_unit(out_m.units) == dc.get_unit("m")
        out_mm = out_m.convert_units("mm")
        assert dc.get_unit(out_mm.units) == dc.get_unit("mm")
        assert len(out_mm) == len(out_m)
        assert np.allclose(out_mm.values / 1000, out_m.values)

    def test_convert_offset_units(self):
        """Ensure units can be converted/set for offset units."""
        array = np.arange(10)
        f_array = array * (9 / 5) + 32.0
        coord = get_coord(data=array, units="degC")
        out = coord.convert_units("degF")
        assert out.shape == f_array.shape
        assert np.allclose(f_array, out.values)

    def test_convert_units_zero_dim(self):
        """A zero-dimensional coordinate converts its one label (#1709)."""
        out = get_coord(data=np.array(-5.0), units="cm").convert_units("m")
        assert out.shape == ()
        assert np.isclose(out.values, -0.05)
        assert dc.get_unit(out.units) == dc.get_unit("m")

    def test_unit_str(self, evenly_sampled_coord):
        """Ensure the unit string returns a string."""
        coord = evenly_sampled_coord.set_units("m/s")
        assert isinstance(coord.unit_str, str)

    def test_out_of_range_raises(self, evenly_sampled_coord):
        """Accessing a value out of the range of array should raise."""
        with pytest.raises(IndexError, match="exceeds coord length"):
            _ = evenly_sampled_coord[len(evenly_sampled_coord)]

    def test_to_array(self, coord):
        """Ensure np.array converts coord to an array."""
        ar = np.array(coord)
        assert isinstance(ar, np.ndarray)
        assert len(ar) == len(coord)

    def test_bad_range_step(self):
        """Ensure start, stop, step are consistent. See #321."""
        msg = "Sign of step must match"
        with pytest.raises(CoordError, match=msg):
            get_coord(start=1, stop=5, step=-1)
        with pytest.raises(CoordError, match=msg):
            get_coord(start=1, stop=-5, step=1)

    def test_both_values_and_data_raises(self):
        """Cannot specify both values and data."""
        data = np.empty(10)
        msg = "Cannot specify both data and values"
        with pytest.raises(CoordError, match=msg):
            get_coord(data=data, values=data)

    def test_coord_range(self, monotonic_float_coord):
        """Ensure that coord_range raises an error for not evenly sampled patches."""
        coord = monotonic_float_coord
        msg = "only be called on evenly sampled"
        with pytest.raises(CoordError, match=msg):
            coord.coord_range()
        # But when exact=False it should work.
        out = coord.coord_range(extend=False)
        assert out == (coord.max() - coord.min())

    def test_get_coord_datetime(self):
        """Ensure get_coord accepts a datetime object. See #467."""
        d1 = datetime.datetime.fromisoformat("2017-09-18T01")
        d2 = datetime.datetime.fromisoformat("2017-09-18T02")
        step = datetime.timedelta(minutes=1)
        coord = get_coord(start=d1, stop=d2, step=step)
        assert isinstance(coord, BaseCoord)
        assert str(d1) == str(coord.min())
        assert str(d2) == str(coord.max() + coord.step)


class TestCoordSummary:
    """tests for converting to and from summary coords."""

    cast_data_list: ClassVar = [
        {"min": 400.0, "step": 1.0, "units": "", "max": 1000.0},
        {"min": 0, "max": 10},
        {"min": dc.to_datetime64(10), "max": dc.to_datetime64(100)},
        {"min": dc.to_timedelta64(100), "max": dc.to_timedelta64(200)},
    ]

    @pytest.fixture(scope="session")
    def summary(self, coord) -> CoordSummary:
        """Convert each coord to a summary."""
        return coord.to_summary()

    def test_dtype_consistent(self, summary, coord):
        """Ensure the datatype is preserved."""
        dtype = np.dtype(summary.dtype)
        min_ar = np.array(summary.min)
        max_ar = np.array(summary.max)
        assert np.issubdtype(min_ar.dtype, dtype)
        assert np.issubdtype(max_ar.dtype, dtype)

    def test_to_summary(self, coord):
        """Ensure all coords can be converted to a summary."""
        out = coord.to_summary()
        assert isinstance(out, CoordSummary)
        assert out.data_id == coord.data_id

    @staticmethod
    def _assert_matches_validated(coord):
        """
        The unvalidated summary equals the validated one, field by field.

        An engine test (rule C): `to_summary` skips validation for speed,
        and only the coordinate's own field builders say what validation
        would have been given, so the expected summary is built from them
        rather than from the summary under test.
        """
        out = coord.to_summary(dims=["x"])
        fields = coord._summary_fields(["x"])
        validated = CoordSummary(**fields).model_copy(update=coord._summary_update())
        assert out.model_fields_set == validated.model_fields_set
        for name in CoordSummary.model_fields:
            mine, theirs = getattr(out, name), getattr(validated, name)
            assert type(mine) is type(theirs), name
            assert repr(mine) == repr(theirs), name

    def test_matches_validated_summary(self, coord):
        """The summary built without validation is the one validation builds."""
        self._assert_matches_validated(coord)

    @pytest.mark.parametrize(
        "make",
        [
            lambda: get_coord(data=np.array(["a", "b", "c"])),
            lambda: get_coord(data=np.arange(6.0).reshape(2, 3)),
            lambda: concat_coords(
                get_coord(start=0, stop=10, step=1),
                get_coord(start=20, stop=30, step=1),
            ),
            lambda: get_coord(
                data=(np.arange(100, dtype=np.int64) * 9999 // 10).astype("m8[us]")
            ),
            lambda: get_coord(start=0.0, stop=5.0, step=0.5, units="m"),
        ],
        ids=["string", "2d", "segmented", "coarse_fractional", "units"],
    )
    def test_matches_validated_summary_other_kinds(self, make):
        """Coord kinds outside the fixture set match their validated summary too."""
        self._assert_matches_validated(make())

    def test_coarse_fractional_grid_states_no_step(self):
        """A fractional grid in a coarse time unit summarizes with no step."""
        data = (np.arange(1000, dtype=np.int64) * 9999 // 10).astype("timedelta64[us]")
        assert get_coord(data=data).to_summary().step is None

    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    @pytest.mark.parametrize("window", [slice(10003, 10103), slice(4, 504, 5)])
    def test_cut_float_grid_rebuilds_its_labels(self, dtype, window):
        """
        A float grid cut from a longer one keeps that grid's terms, which
        its summary states, so it rebuilds the labels it holds.
        """
        labels = (-1000.3 + np.arange(11000) * 0.1).astype(dtype)
        coord = get_coord(data=labels)[window]
        summary = coord.to_summary()
        assert (summary.grid_count, summary.grid_first) == (11000, window.start)
        rebuilt = summary.to_coord()
        assert rebuilt.dtype == coord.dtype
        assert rebuilt.data_id == coord.data_id
        np.testing.assert_array_equal(rebuilt.values, coord.values)

    @pytest.mark.parametrize(
        "make",
        [
            # a step float32 can't hold
            lambda: get_coord(start=np.float32(0), step=0.1, shape=(10,)),
            # terms float32 holds, but python floats, which compute in double
            lambda: get_coord(runs=(Grid(0.0, 0.5, 0, 4),), dtype=np.float32),
            # a python step float32 holds, times a length it doesn't
            lambda: get_coord(
                start=np.float32(0), step=float(np.float32(0.1)), shape=(2**24 + 1,)
            ),
            # a length float32 holds, but not the one before it
            lambda: get_coord(
                start=np.float32(0), step=np.float32(0.1), shape=(2**24 + 2,)
            ),
            # a float32 step beside float64 labels
            lambda: get_coord(start=np.float64(0), step=np.float32(0.1), shape=(9,)),
        ],
    )
    def test_grid_computing_otherwise_states_none(self, make):
        """No terms state a float grid computing other than in its own dtype."""
        assert make().to_summary().grid_count is None

    def test_empty_float_grid_states_none(self):
        """An empty float grid states no terms, so a spool holding it builds."""
        coord = get_coord(start=0.0, step=0.5, shape=(4,)).change_length(0)
        assert coord.to_summary().grid_count is None
        coords = {"x": coord, "y": np.arange(3)}
        patch = dc.Patch(data=np.zeros((0, 3)), coords=coords, dims=("x", "y"))
        assert len(dc.spool([patch])) == 1

    def test_coord_range_round_trip(self, coord):
        """Coord ranges should round-trip to summaries and back."""
        if not coord.evenly_sampled:
            return
        summary = coord.to_summary()
        back = summary.to_coord()
        assert back == coord

        if not back.to_summary() == summary:
            coord.to_summary()

        assert back.to_summary() == summary

    def test_to_summary_raises(self, random_coord):
        """Ensure to_summary raises if not evenly sampled."""
        match = "Cannot convert summary which is not evenly sampled"
        with pytest.raises(CoordError, match=match):
            random_coord.to_summary().to_coord()

    @pytest.mark.parametrize("data", cast_data_list)
    def test_dtype_inferred(self, data):
        """Ensure the dtypes are correctly determined if not specified."""
        out = CoordSummary(**data)
        assert np.dtype(out.dtype) == np.dtype(type(data["min"]))

    def test_dtype_is_optional(self):
        """The dtype is derived from min, so the constructor must not demand it."""
        summary = CoordSummary(min=1.0, max=2.0, step=0.5, units="m")
        assert summary.dtype == "float64"

    def test_dtype_derived_from_any_mapping(self):
        """A non-dict mapping must derive dtype rather than take the default."""

        class _Mapping(Mapping):
            """A mapping which is deliberately not a dict subclass."""

            def __init__(self, data):
                self._data = data

            def __getitem__(self, key):
                return self._data[key]

            def __iter__(self):
                return iter(self._data)

            def __len__(self):
                return len(self._data)

        summary = CoordSummary.model_validate(_Mapping({"min": 1.0, "max": 2.0}))
        assert summary.dtype == "float64"

    def test_dtype_derived_from_attributes(self):
        """Attribute-based validation must not keep the empty default."""
        # The before-validator only sees mappings, so this path relies on
        # the after-validator; an empty dtype makes the indexer skip the
        # coordinate entirely.
        source = SimpleNamespace(min=1.0, max=2.0)
        summary = CoordSummary.model_validate(source, from_attributes=True)
        assert summary.dtype == "float64"

    def test_attribute_values_conform_to_derived_dtype(self):
        """A derived dtype must not leave the values contradicting it."""
        # Deriving float64 but keeping strings made to_coord raise in np.sign.
        source = SimpleNamespace(min=0.0, max="2.0", step="0.5")
        summary = CoordSummary.model_validate(source, from_attributes=True)
        assert summary == CoordSummary(min=0.0, max="2.0", step="0.5")
        assert summary.to_coord() == get_coord(start=0.0, stop=2.5, step=0.5)

    def test_json_dump(self):
        """JSON dumps should preserve coord summary fields."""
        summary = CoordSummary(min=1.0, max=2.0, step=0.5, units="m", data_id="abc123")
        dumped = summary.model_dump(mode="json")
        assert dumped["units"] == "m"
        assert dumped["min"] == 1.0
        assert dumped["data_id"] == "abc123"


class TestSelectRange:
    """Tests for selecting a range of values."""

    def test_select_range(self, coord):
        """A range spanning the coordinate, open or closed, keeps all of it."""
        start = coord.min()
        end = coord.max()
        for bounds in [(start, end), (start, None), (None, end)]:
            assert coord.select(bounds)[0] == coord
        # if units aren't none, ensure they work.
        if not (unit := coord.units):
            return
        # since we can't multiply dt by quant, convert to float
        if dtype_time_like(coord):
            start, end = to_float(start), to_float(end)
        start_unit = start * get_quantity(unit)
        end_unit = end * get_quantity(unit)
        lims = to_float(np.array((coord.min(), coord.max())))
        # bounds with units select close to the whole coordinate.
        for bounds in [(start_unit, None), (None, end_unit), (start_unit, end_unit)]:
            out, _ = coord.select(bounds)
            assert len(out), bounds
            assert all_close(lims, to_float(np.array((out.min(), out.max()))))
        # And an interior range selects what the same range without units does,
        # so a conversion which scales the bounds cannot hide at the ends.
        values = coord.values
        if dtype_time_like(coord) or values.ndim != 1 or len(values) < 4:
            return
        low, high = sorted(values[[len(values) // 4, 3 * len(values) // 4]])
        quant = get_quantity(unit)
        expected, _ = coord.select((low, high))
        assert coord.select((low * quant, high * quant))[0] == expected

    def test_select_range_bad_values(self, evenly_sampled_coord):
        """Ensure bad values raise helpful error."""
        with pytest.raises(ParameterError, match="must be a length 2"):
            evenly_sampled_coord.select((1, 2, 3))

    def test_slice_with_step_raises(self, evenly_sampled_coord):
        """A slice with a step shouldn't work."""
        match = "Step not supported"
        with pytest.raises(ParameterError, match=match):
            evenly_sampled_coord.select(slice(1, 10, 2))

    def test_slice_works_as_tuple(self, evenly_sampled_coord):
        """Ensure slice works like tuple."""
        coord = evenly_sampled_coord
        vmin, vmax = coord.min(), coord.max()
        out, indexer = coord.select(slice(vmin, vmax + 1))
        assert out == coord
        assert coord.select((vmin, vmax + 1)) == (out, indexer)


class TestCoordDataId:
    """Tests for coordinate data ids."""

    @pytest.mark.parametrize("dtype", ["float64", "int64", "datetime64[ns]"])
    def test_unknown_ends_have_an_id(self, dtype):
        """Unstated ends name no value: a stable id, apart from stated ends."""
        unknown = get_coord(shape=(10,), dtype=dtype)
        assert unknown.data_id == get_coord(shape=(10,), dtype=dtype).data_id
        start = np.zeros(1, dtype=dtype)[0]
        stated = get_coord(shape=(10,), start=start, dtype=dtype)
        assert unknown.data_id != stated.data_id

    def test_spelling_of_a_scalar_is_not_its_identity(self):
        """Equal coordinates share an id however they were written."""
        as_ints = get_coord(start=0, stop=10, step=1.0)
        as_floats = get_coord(start=0.0, stop=10.0, step=1.0)
        assert as_ints == as_floats
        assert as_ints.data_id == as_floats.data_id

    def test_time_precision_is_not_its_identity(self):
        """A step of four milliseconds is four million nanoseconds."""
        t0 = np.datetime64("2020-01-01", "ns")
        coarse = get_coord(
            start=t0,
            stop=t0 + np.timedelta64(400, "ms"),
            step=np.timedelta64(4, "ms"),
        )
        fine = get_coord(
            start=t0,
            stop=t0 + np.timedelta64(400_000_000, "ns"),
            step=np.timedelta64(4_000_000, "ns"),
        )
        assert coarse == fine
        assert coarse.data_id == fine.data_id

    def test_a_summary_round_trip_keeps_the_identity(self):
        """Describing a coordinate and rebuilding it is the same coordinate."""
        t0 = np.datetime64("2020-01-01", "ns")
        coord = get_coord(
            start=t0,
            stop=t0 + np.timedelta64(400, "ms"),
            step=np.timedelta64(4, "ms"),
        )
        assert coord.to_summary().to_coord().data_id == coord.data_id

    def test_metadata_which_does_not_fit_its_dtype_still_differs(self):
        """Conforming is a change of spelling, never a loss of value."""
        first = _blank_coord(shape=(10,), dtype="int64", start=1.1, stop=11.1, step=1.0)
        second = _blank_coord(
            shape=(10,), dtype="int64", start=1.2, stop=11.2, step=1.0
        )
        assert first != second
        assert first.data_id != second.data_id

    def test_finer_precision_than_nanoseconds_still_differs(self):
        """Conforming a scalar must not round away what a coordinate keeps."""
        start = np.datetime64("1969-09-23T15:46:49.660978561024")
        step = np.timedelta64(1000, "ps")
        first = get_coord(start=start, stop=start + step * 100, step=step)
        apart = start + np.timedelta64(1, "ps")
        second = get_coord(start=apart, stop=apart + step * 100, step=step)
        assert first != second
        assert first.data_id != second.data_id

    def test_different_values_still_differ(self):
        """Canonicalizing the spelling does not blur real differences."""
        first = get_coord(start=0.0, stop=10.0, step=1.0)
        assert first.data_id != get_coord(start=0.0, stop=20.0, step=1.0).data_id
        assert first.data_id != get_coord(start=1.0, stop=11.0, step=1.0).data_id
        assert first.data_id != get_coord(start=0.0, stop=10.0, step=0.5).data_id

    @pytest.mark.parametrize("window", [slice(None), slice(3, 900, 7)])
    def test_an_id_names_one_set_of_labels(self, window):
        """Equal terms of other dtypes share an id only where the labels agree."""
        kinds = (float, np.float64, np.float32)
        held, shared = {}, 0
        for start, step in itertools.product((0, 0.3, 1e6, 1e9), (0.1, 0.25, -1 / 3)):
            start, step = float(np.float32(start)), float(np.float32(step))
            for first, second in itertools.product(kinds, kinds):
                coord = get_coord(start=first(start), step=second(step), shape=1_000)
                coord = coord[window]
                known = held.setdefault(coord.data_id, coord.values)
                shared += known is not coord.values
                assert known.dtype == coord.dtype
                assert np.array_equal(known, coord.values)
        assert shared  # a spelling that moves no label is still no identity

    def test_a_step_that_moves_the_labels_is_another_id(self):
        """A float32 step places other labels than the equal float64 one."""
        step = np.float32(0.1)
        first, second = (
            get_coord(start=np.float64(0), step=x, shape=1_000)
            for x in (step, np.float64(step))
        )
        assert first.dtype == second.dtype == np.float64
        assert first.values[900] != second.values[900]
        assert first.data_id != second.data_id

    def test_an_id_of_many_labels_is_cheap(self):
        """An id doesn't hold all the labels it tells apart."""
        coord = get_coord(start=np.float64(0), step=np.float32(0.1), shape=10_000_000)
        tracemalloc.start()
        try:
            assert coord.data_id
            assert tracemalloc.get_traced_memory()[1] < 20_000_000
        finally:
            tracemalloc.stop()

    def test_an_id_of_rare_terms(self):
        """
        Undefined bytes, arrays around terms and print options aren't in the id.

        Of an internal, since `get_coord` gives such terms labels of their dtype.
        """

        def data_id(origin, step, dtype="float64", count=1_000):
            grid = Grid(origin, step, 0, count)
            return NumericCoord(runs=(grid,), dtype=np.dtype(dtype)).data_id

        assert len({data_id(np.longdouble(1), 0.3) for _ in range(100)}) == 1
        single = np.float32(0)
        ids = {data_id(single, x(0.1), "float32") for x in (np.array, np.float64)}
        assert len(ids) == 1
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert data_id(np.inf, 1.0, "float32") != data_id(1.0, 1.0, "float32")
            assert data_id(0, 2**62, "float32") != data_id(0, 2**61, "float32")

    @pytest.mark.parametrize("dtype", ("float64", "float32"))
    def test_an_id_of_terms_in_arrays(self, dtype):
        """A grid whose terms are arrays of one element has an id."""
        zero, step = np.array([0.0]), np.float32(0.1)
        for terms in ((zero, step), (np.float32(0), zero + 0.1), (zero, step + zero)):
            coord = get_coord(runs=(Grid(*terms, 0, 1_000),), dtype=dtype)
            other = get_coord(
                runs=(Grid(terms[0], terms[1] * 2, 0, 1_000),), dtype=dtype
            )
            assert coord.data_id != other.data_id

    @pytest.mark.parametrize("units", (None, "m"))
    def test_an_id_of_terms_with_units(self, units):
        """A start or step given as a quantity has an id."""
        ids = {
            get_coord(start=start, step=step * m, shape=100, units=units).data_id
            for start in (0.0, 0.0 * m)
            for step in (0.1, 0.2, np.float32(0.1))
        }
        assert len(ids) > 1

    def test_many_equal_labels_are_compared_in_blocks(self):
        """
        Wider terms that place the same labels give the same id, and cheaply.

        Of an internal, since `get_coord` gives such terms wider labels.
        """
        wide, own = (
            NumericCoord(
                runs=(Grid(x(0), x(0.25), 0, 4_000_000),), dtype=np.dtype("f4")
            )
            for x in (np.float64, np.float32)
        )
        tracemalloc.start()
        try:
            assert wide.data_id == own.data_id
            assert tracemalloc.get_traced_memory()[1] < 20_000_000
        finally:
            tracemalloc.stop()

    def test_print_options_are_not_in_the_id(self):
        """Another print option of NumPy gives no other id."""
        kwargs = {"start": np.float64(0), "step": np.float32(0.1), "shape": 1_000}
        expected = get_coord(**kwargs).data_id
        with np.printoptions(legacy="1.13"):
            assert get_coord(**kwargs).data_id == expected

    @pytest.mark.parametrize(
        ("start", "step", "expected"),
        [
            (0.0, 0.1, "e0adc7c58cae949eeac63824eddbab9f"),
            (np.float32(0), np.float32(0.1), "fc14b876ce29459e1f0eda2ef9a4fc46"),
            (np.float64(0), np.float32(0.25), "c27d6fc4a37ff0b76a4be6dc747daa96"),
        ],
    )
    def test_ids_already_written_still_name_their_labels(self, start, step, expected):
        """An index holds these ids, so they must not change."""
        assert get_coord(start=start, step=step, shape=1_000).data_id == expected

    def test_range_unit_spelling_is_part_of_the_id(self):
        """One length spelled two ways is two ids: they select differently."""
        # The same numbers throughout, so only the spelling can decide.
        coord_1 = get_coord(start=0, stop=10, step=1, units="m")
        coord_2 = get_coord(start=0, stop=10, step=1, units="km")
        bare = get_coord(start=0, stop=10, step=1)
        assert len({coord_1.data_id, coord_2.data_id, bare.data_id}) == 3
        same = get_coord(start=0, stop=10, step=1, units="m")
        assert coord_1.data_id == same.data_id

    def test_nearby_range_coords_do_not_share_data_id(self):
        """Range-like coords remain exact because equality for them is exact."""
        coord_1 = get_coord(start=0.0, stop=10.0, step=1.0, units="m")
        coord_2 = get_coord(start=1e-10, stop=10.0 + 1e-10, step=1.0, units="m")
        assert coord_1 != coord_2
        assert coord_1.data_id != coord_2.data_id

    def test_array_unit_spelling_is_part_of_the_id(self):
        """Array coords are hashed in the units they are written in."""
        values = np.arange(5.0)
        coord_1 = get_coord(data=values, units="m")
        coord_2 = get_coord(data=values, units="km")
        bare = get_coord(data=values)
        assert len({coord_1.data_id, coord_2.data_id, bare.data_id}) == 3

    def test_approx_equal_float_array_coords_can_have_different_data_id(self):
        """Fingerprints can be stricter than equality for inexact float arrays."""
        coord_1 = get_coord(data=np.array([1.0, 2.0, 4.0]))
        coord_2 = get_coord(data=np.array([1.0, 2.0 + 1e-10, 4.0]))
        assert coord_1 == coord_2
        assert coord_1.data_id != coord_2.data_id

    def test_string_coord_data_id_equal(self, string_coord):
        """Equal string coords should share an id."""
        other = get_coord(data=string_coord.values.copy())
        assert other == string_coord
        assert other.data_id == string_coord.data_id

    def test_partial_coord_data_id_respects_metadata(self):
        """Partial coord ids must include scalar metadata."""
        coord_1 = _blank_coord(
            shape=(3,), start=1, stop=4, step=1, dtype=np.dtype("int64")
        )
        coord_2 = _blank_coord(
            shape=(3,), start=2, stop=5, step=1, dtype=np.dtype("int64")
        )
        assert coord_1 != coord_2
        assert coord_1.data_id != coord_2.data_id

    def test_partial_coord_data_id_respects_step(self):
        """Blank coords stating different steps are different grids to build."""
        coord_1 = get_coord(shape=(5,), step=1)
        coord_2 = get_coord(shape=(5,), step=2)
        assert coord_1.data_id != coord_2.data_id
        assert coord_1.data_id == get_coord(shape=(5,), step=1).data_id
        assert coord_1.new(start=0) != coord_2.new(start=0)

    def test_partial_unit_spelling_is_part_of_the_id(self):
        """Partial coords are hashed in the units they state."""
        numbers = {"shape": (3,), "start": 1.0, "stop": 4.0, "step": 1.0}
        coord_1 = _blank_coord(**numbers, units="m", dtype="float64")
        coord_2 = _blank_coord(**numbers, units="km", dtype="float64")
        bare = _blank_coord(**numbers, dtype="float64")
        assert len({coord_1.data_id, coord_2.data_id, bare.data_id}) == 3

    def test_nearby_partial_coords_do_not_share_data_id(self):
        """Partial coords remain exact because equality for them is exact."""
        coord_1 = _blank_coord(
            shape=(3,), start=1.0, stop=4.0, step=1.0, units="m", dtype="float64"
        )
        coord_2 = _blank_coord(
            shape=(3,),
            start=1.0 + 1e-10,
            stop=4.0,
            step=1.0,
            units="m",
            dtype="float64",
        )
        assert coord_1 != coord_2
        assert coord_1.data_id != coord_2.data_id

    def test_partial_convert_units_preserves_null_scalars(self):
        """Null partial metadata should not be passed through conversion."""
        coord = _blank_coord(
            shape=(3,),
            start=np.nan,
            stop=400.0,
            step=100.0,
            units="cm",
            dtype="float64",
        )
        out = coord.convert_units("m")
        # The null start is left alone rather than converted; the two real
        # scalars are converted from cm.
        assert np.isnan(out.min())
        assert out.max() == 4.0
        assert out.step == 1.0
        assert out.units == get_quantity("m")

    def test_partial_convert_units_without_existing_units_sets_units_only(self):
        """Unitless partial coords should take units without scalar conversion."""
        coord = _blank_coord(
            shape=(3,), start=1.0, stop=4.0, step=1.0, units=None, dtype="float64"
        )
        out = coord.convert_units("m")
        assert out.units == get_quantity("m")
        assert out.min() == coord.min()
        assert out.max() == coord.max()
        assert out.step == coord.step

    def test_partial_convert_units_preserves_partial_type(self):
        """Converting partial coord units should not upcast to a numeric coord."""
        coord = _blank_coord(
            shape=(3,), start=1.0, stop=4.0, step=1.0, units="m", dtype="float64"
        )
        out = coord.convert_units("km")
        assert labels_unknown(out)
        assert out.units == get_quantity("km")
        assert out.min() == pytest.approx(0.001)
        assert out.max() == pytest.approx(0.004)
        assert out.step == pytest.approx(0.001)

    def test_a_copy_does_not_keep_the_id_it_came_from(self):
        """model_copy skips validation, so a cached id must not survive it."""
        coord = get_coord(start=0, stop=10, step=1, units="m")
        assert len(coord.data_id) == 32
        copied = coord.model_copy(update={"units": get_quantity("ft")})
        assert copied.data_id == get_coord(start=0, stop=10, step=1, units="ft").data_id

    def test_equal_coords_share_data_id(self, coord):
        """Reconstructed equal coords should share an id."""
        payload = coord.model_dump()
        if "values" in payload:
            payload["values"] = coord.values.copy()
        other = get_coord(**payload)
        assert other is not coord
        assert other == coord
        assert other.data_id == coord.data_id

    def test_coords_are_explicitly_unhashable(self, coord):
        """Coords should not expose Python hash semantics for identity/content."""
        with pytest.raises(TypeError):
            hash(coord)

    @pytest.mark.parametrize(
        "coord",
        [
            _blank_coord(shape=(3,), start=1, stop=4, step=1, dtype="int64"),
            get_coord(start=0, stop=3, step=1),
            get_coord(data=np.arange(3)),
            get_coord(data=np.array(["a", "b", "c"])),
        ],
    )
    def test_representative_coord_subclasses_remain_unhashable(self, coord):
        """Representative coord subclasses should inherit unhashability."""
        with pytest.raises(TypeError):
            hash(coord)


class TestSelectByDuration:
    """A duration is no label along dates or numbers (#2075)."""

    seconds = np.arange(10) * np.timedelta64(1_000_000_000, "ns")
    dates = np.datetime64("2024-01-01", "ns") + seconds

    @pytest.mark.parametrize("uneven", (False, True))
    @pytest.mark.parametrize("numbers", (False, True))
    @pytest.mark.parametrize("bound", (np.timedelta64(5, "s"), pd.Timedelta("5s")))
    def test_refused(self, uneven, numbers, bound):
        """The error names the kind of the labels, and relative for dates."""
        labels = np.arange(10) if numbers else self.dates
        coord = get_coord(data=labels[[0, 1, 5, 7]] if uneven else labels)
        match = "are numbers" if numbers else "relative=True"
        for bounds in ((0 * bound, bound), (bound, None), (None, bound)):
            with pytest.raises(ParameterError, match=match):
                coord.select(bounds)
        with pytest.raises(ParameterError, match=match):
            coord.select((np.array(np.timedelta64(5, "s")), None))

    def test_still_selects(self):
        """Offsets, open bounds and durations along durations are no error."""
        start, stop = self.seconds[[2, 5]]
        dates, durations = get_coord(data=self.dates), get_coord(data=self.seconds)
        assert len(dates.select((start, stop), relative=True)[0]) == 4
        assert len(durations.select((start, stop))[0]) == 4
        assert len(durations.select((stop * 4, stop * 5))[0]) == 0
        assert len(dates.select((np.timedelta64("NaT", "ns"), self.dates[3]))[0]) == 4

    @pytest.mark.parametrize("labels", (np.arange(10), np.arange(10.0), [False, True]))
    def test_offset_along_numbers(self, labels):
        """Nor is a duration an offset along numbers (#2077)."""
        coord = get_coord(data=labels)
        for bound in (np.timedelta64(5, "s"), datetime.timedelta(seconds=-5)):
            for bounds in ((None, bound), (bound, None), (1, bound)):
                with pytest.raises(ParameterError, match="are numbers"):
                    coord.select(bounds, relative=True)

    @pytest.mark.parametrize("relative", (False, True))
    def test_dates_along_durations(self, relative):
        """A date is no label along durations, and the error says so (#2077)."""
        coord = get_coord(data=self.seconds)
        date = self.dates[0]
        for bound in (date, pd.Timestamp(date), datetime.date(2024, 1, 1)):
            with pytest.raises(ParameterError, match="a date, but the labels are dur"):
                coord.select((None, bound), relative=relative)
        assert coord.select((np.datetime64("NaT"), None), relative=relative)[0] == coord

    def test_no_labels(self):
        """Without labels the error is about those, not about `relative`."""
        empty = get_coord(data=self.dates).empty()
        for relative in (False, True):
            with pytest.raises(CoordError, match="without labels"):
                empty.select(tuple(self.seconds[[0, 5]]), relative=relative)
        assert empty.select(("NaT", None))[0] == empty


class TestSelect:
    """Generic tests for selecting values from coords."""

    def test_intra_sample_select(self, coord):
        """
        Selecting ranges that fall within samples should become de-generate.
        This is consistent with pandas indices.
        """
        values = coord.values
        # get value between first/second sample
        arg = values[0] + (values[1] - values[0]) / 2
        assert arg not in np.unique(values)
        out, indexer = coord.select((arg, arg))
        assert out.degenerate
        assert np.size(coord.values[indexer]) == 0

    def test_select_start_start_time(self, coord):
        """Ensure when time range is == (start, start) that dim has len 1."""
        out = coord.select((coord.min(), coord.min()))[0]
        assert len(out) == 1

    def test_select_end_end_time(self, coord):
        """Ensure when time range is == (end, end) that dim has len 1."""
        out = coord.select((coord.max(), coord.max()))[0]
        assert len(out) == 1

    def test_select_inclusive(self, long_coord):
        """Ensure selecting is inclusive on both ends."""
        values = np.sort(long_coord.values)
        value_set = set(values)
        assert len(values) > 7
        args = (values[3], values[-3])
        new, _ = long_coord.select(args)
        # Check min and max values conform to args
        new_values = new.values
        new_min, new_max = np.min(new_values), np.max(new_values)
        assert (new_min >= args[0]) or np.isclose(new_min, args[0])
        assert (new_max <= args[1]) or np.isclose(new_max, args[1])
        # There can often be a bit of "slop" in float indices. We may
        # need to rethink this but this is good enough for now.
        if not np.issubdtype(new.dtype, np.float64):
            assert {values[3], values[-3]}.issubset(value_set)

    def test_select_bounds(self, long_coord):
        """Ensure selecting bounds are honored."""
        values = np.sort(long_coord.values)
        # get a little more than and little less than 2 and -2 index vals
        val1 = values[2] + (values[3] - values[2]) / 2
        val2 = values[-2] - (values[-2] - values[-3]) / 2
        new, _ = long_coord.select((val1, val2))
        new_values = new.values
        new_min, new_max = np.min(new_values), np.max(new_values)
        assert (new_min >= val1) or np.isclose(new_min, val1)
        assert (new_max <= val2) or np.isclose(new_max, val2)
        if not np.issubdtype(new.dtype, np.float64):
            assert set(values).issuperset(set(new.values))

    def test_select_out_of_bounds_too_early(self, coord):
        """Applying a select out of bounds (too early) should return partial."""
        diff = (coord.max() - coord.min()) / (len(coord) - 1)
        # get a range which is for sure before data.
        v1 = coord.min() - np.abs(100 * diff)
        v2 = v1 + np.abs(30 * diff)
        # it should return a degenerate because range not contained by coord.
        new, indexer = coord.select((v1, v2))
        assert new.degenerate
        assert np.size(coord.values[indexer]) == 0
        # Same thing if end time is too early
        new, indexer = coord.select((None, v2))
        assert new.degenerate
        assert np.size(coord.values[indexer]) == 0
        # but this should be fine
        new = coord.select((v1, None))[0]
        assert new == coord

    def test_select_out_of_bounds_too_late(self, coord):
        """Applying a select out of bounds (too late) should return partial."""
        diff = (coord.max() - coord.min()) / (len(coord) - 1)
        # get a range which is for sure after data.
        v1 = coord.max() + np.abs(100 * diff)
        v2 = v1 + np.abs(30 * diff)
        # it should return a degenerate since out of range
        new, indexer = coord.select((v1, v2))
        assert new.degenerate
        assert np.size(coord.values[indexer]) == 0
        # Same thing if start time is too late
        new, indexer = coord.select((v1, None))
        assert new.degenerate
        assert np.size(coord.values[indexer]) == 0
        assert coord.select((None, v2))[0] == coord

    def test_wide_select_bounds(self, coord):
        """Wide (lt and gt limits) select bounds should be fine."""

        def _is_equal(coord1, coord2, indexer):
            """Assert coord and indexer are equal."""
            assert coord1 == coord2
            if isinstance(indexer, slice):
                assert indexer == slice(None, None)
            elif isinstance(indexer, np.ndarray):
                assert np.all(indexer)

        diff = (coord.max() - coord.min()) / (len(coord) - 1)
        v1 = coord.min() - 10 * diff
        v2 = coord.max() + 10 * diff
        out, slice_thing = coord.select((v1, v2))
        _is_equal(coord, out, slice_thing)
        out, slice_thing = coord.select((None, v2))
        _is_equal(coord, out, slice_thing)
        out, slice_thing = coord.select((v1, None))
        _is_equal(coord, out, slice_thing)

    def test_select_ordered_coords(self, coord):
        """Basic select tests all coords should pass."""
        if not (coord.sorted or coord.reverse_sorted):
            return
        assert len(coord.values) == len(coord)
        value1 = coord.values[10]
        new, sliced = coord.select((value1, ...))
        # this accounts for reverse sorted coords
        slice_value = sliced.start if coord.sorted else sliced.stop - 1
        assert_value_in_one_step(coord, slice_value, value1, greater=True)
        assert new.values is not coord.values, "new data should be made"
        assert slice_value == 10
        # now test exact value
        value2 = coord.values[20]
        new, sliced = coord.select((value2, ...))
        slice_value = sliced.start if coord.sorted else sliced.stop - 1
        assert_value_in_one_step(coord, slice_value, value2, greater=True)
        assert slice_value == 20
        # test end index
        new, sliced = coord.select((..., value1))
        assert sliced.stop == 11 if new.sorted else sliced.start == 10
        new, sliced = coord.select((..., value2))
        assert sliced.stop == 21 if new.sorted else sliced.start == 20
        # test range
        new, sliced = coord.select((value1, value2))
        assert len(new.values) == 11 == len(new)
        assert sliced == slice(10, 21)

    def test_select_relative(self, coord):
        """Test relative select from start/end."""
        dist = (coord.max() - coord.min()) / 4
        abs1 = coord.min() + dist
        abs2 = coord.max() - dist
        out1, ind_1 = coord.select((abs1, abs2))
        out2, ind_2 = coord.select((dist, -dist), relative=True)
        assert np.all(out1 == out2)
        if isinstance(ind_1, np.ndarray):
            assert np.all(ind_1 == ind_2)
        else:
            assert ind_1 == ind_2

    @pytest.mark.parametrize("bounds", [(0.75, -0.75), (-0.25, 0.25), (1.5, -0.25)])
    def test_crossed_relative_bounds(self, coord, bounds):
        """Crossed relative limits select no values, even inside the coordinate."""
        span = coord.max() - coord.min()
        selected, indexer = coord.select(
            tuple(span * bound for bound in bounds), relative=True
        )
        assert len(selected) == 0
        assert coord.values[indexer].size == 0

    @pytest.mark.parametrize("reverse", [False, True])
    def test_crossed_segmented_relative_bounds(self, reverse):
        """A segment must not reorder relative bounds resolved by its parent."""
        coord = concat_coords(get_coord(data=np.arange(5)), get_coord(data=[8, 9]))
        assert isinstance(coord, BaseNumericCoord) and coord.runs_count > 1
        if reverse:
            coord = coord.sort(reverse=True)[0]
        selected, indexer = coord.select((3, -7), relative=True)
        assert len(selected) == 0
        assert coord.values[indexer].size == 0

    @pytest.mark.parametrize("reverse", [False, True])
    def test_equal_relative_bounds(self, reverse):
        """An inclusive relative window can contain exactly one sample."""
        coord = get_coord(data=np.arange(7))
        if reverse:
            coord = coord.sort(reverse=True)[0]
        selected, indexer = coord.select((5, -1), relative=True)
        np.testing.assert_array_equal(selected.values, [5])
        np.testing.assert_array_equal(coord.values[indexer], [5])

    def test_select_relative_numeric_offset_timedelta(self):
        """
        A numeric relative offset into a timedelta64 coordinate should be
        coerced to a duration, just like for datetime64 coords (see #604).
        """
        coord = dc.get_coord(data=dc.to_timedelta64(np.arange(0, 10)))
        # A numeric offset previously raised a ufunc type error for
        # timedelta64 coords; it should behave like the explicit duration.
        out_num, ind_num = coord.select((2, -2), relative=True)
        out_td, ind_td = coord.select(
            (dc.to_timedelta64(2), dc.to_timedelta64(-2)), relative=True
        )
        assert np.all(out_num == out_td)
        if isinstance(ind_num, np.ndarray):
            assert np.all(ind_num == ind_td)
        else:
            assert ind_num == ind_td

    def test_select_changes_len(self, long_coord):
        """Ensure select changes the length of the coordinate."""
        data = long_coord.values
        new, dslice = long_coord.select((data[2], data[-2]))
        if hasattr(dslice, "stop") and hasattr(dslice, "start"):
            new_len = dslice.stop - dslice.start
        else:
            new_len = (
                len(dslice) if np.issubdtype(dslice.dtype, np.integer) else dslice.sum()
            )
        assert len(new) == new_len

    def test_select_sub_array(self, long_coord):
        """A sub-array should allow indexing."""
        values = long_coord.values
        sub = values[1:-1]
        _out, reduction = long_coord.select(sub)
        assert reduction.sum() == len(sub)

    def test_overlapping_array(self, long_coord):
        """Ensure an overlapping array works as well."""
        # Create an array which likely has values not contained in the original.
        values1 = long_coord.values[: len(long_coord) // 2]
        values2 = get_compatible_values(-to_float(values1), long_coord.dtype)
        values = np.concatenate([values1, values2])
        # Ensure this still gets some output.
        in_coord = np.isin(long_coord.values, values)
        out, reduction = long_coord.select(values)
        assert in_coord.sum() == len(out) == reduction.sum()

    def test_negative_samples_held(self, long_coord):
        """Negative positions down to -len pick samples."""
        inds = np.array([-len(long_coord), -1, 0])
        coord, _ = long_coord.order(inds, samples=True)
        assert len(coord) == 3
        assert coord.values[0] == coord.values[2] == long_coord.values[0]

    def test_duplicate_array_samples(self, long_coord):
        """Ensure duplicate do nothing."""
        inds = np.array([0, 0, 0])
        coord, _reduction = long_coord.select(inds, samples=True)
        assert len(coord) == len(np.unique(inds))
        assert np.all(coord.values == coord.values[0])

    def test_non_integer_array_with_samples_raises(self, evenly_sampled_coord):
        """Samples argument should require integer arrays."""
        vals = np.array([1.01, 2.0, 3.0])
        msg = "requires integer dtype"
        with pytest.raises(CoordError, match=msg):
            evenly_sampled_coord.select(vals, samples=True)

    def test_duplicate_array_values(self, long_coord):
        """Ensure duplicate values don't cause duplicates in array."""
        second_value = long_coord.values[1]
        array = np.array([second_value, second_value])
        coord, _reduction = long_coord.select(array)
        assert len(coord) == len(np.unique(array))
        assert np.all(array == second_value)

    def test_monotonic_select_by_samples(self, monotonic_float_coord):
        """Ensure we can select by samples with monotonic coord."""
        i1, i2 = 15, 50
        values = monotonic_float_coord.values
        out = monotonic_float_coord.select((i1, i2), samples=True)[0]
        assert np.all(values[i1:i2] == out.values)

    def test_single_sample_retains_step(self, evenly_sampled_coord):
        """A length-1 selection of an evenly sampled coord keeps its step. See #567."""
        out, _ = evenly_sampled_coord.select(1, samples=True)
        assert len(out) == 1
        assert out.step is not None
        assert out.step == evenly_sampled_coord.step
        assert out.values[0] == evenly_sampled_coord.values[1]

    def test_single_sample_retains_step_datetime(self, evenly_sampled_date_coord):
        """Same as above but for a datetime coord (step is a timedelta64)."""
        out, _ = evenly_sampled_date_coord.select(3, samples=True)
        assert len(out) == 1
        assert out.step == evenly_sampled_date_coord.step
        assert out.values[0] == evenly_sampled_date_coord.values[3]

    def test_values_not_in_coord(self, long_coord):
        """Ensure using values not in coord results in an empty coordinate."""
        values1 = long_coord.values[: len(long_coord) // 2]
        rand = random_state.rand(len(values1))
        # try to make values that won't be in the coordinate.
        values2 = get_compatible_values(-to_float(values1) + rand, long_coord.dtype)
        # if by some chance there are any overlaps just bail out.
        if np.any(np.isin(values2, long_coord.values)):
            return
        out, red = long_coord.select(values2)
        assert out.shape == red.sum()
        assert len(out) == 0

    def test_index_not_in_coord(self, long_coord):
        """
        Ensure using samples array with values not in coord results in
        an empty coordinate.
        """
        bad_indices = np.arange(len(long_coord)) + len(long_coord)
        out, red = long_coord.select(bad_indices, samples=True)
        assert out.shape == red.sum()
        assert len(out) == 0

    def test_array_boolean_all_true(self, long_coord):
        """Ensure a boolean array works to filter values."""
        bools = np.ones(len(long_coord), dtype=np.bool_)
        out, red = long_coord.select(bools)
        assert len(out) == bools.sum()
        assert np.all(red == bools)

    def test_array_boolean_all_false(self, long_coord):
        """Ensure an array of all false values works to filter coord."""
        bools = np.zeros(len(long_coord), dtype=np.bool_)
        out, red = long_coord.select(bools)
        assert len(out) == bools.sum()
        assert np.all(red == bools)

    def test_mix_bools(self, long_coord):
        """Ensure mixed booleans also work."""
        bools = np.zeros(len(long_coord), dtype=np.bool_)
        bools[::2] = True
        out, red = long_coord.select(bools)
        assert len(out) == bools.sum()
        assert np.all(red == bools)

    def test_bad_range_raises(self, random_coord):
        """Ensure a non-tuple or slice raises an Error."""
        bad_vals = [1, 10.0, "hey"]
        for val in bad_vals:
            msg = "Range values must be"
            with pytest.raises(ParameterError, match=msg):
                random_coord.select(val)

    def test_select_samples_no_int_raises(self, random_coord):
        """An error is raised when samples=True and non int values are used."""
        expected = "When samples=True"
        with pytest.raises(ParameterError, match=expected):
            random_coord.select((1, 1.2), samples=True)

    def test_percentage(self, coord):
        """Ensure selecting by percentage works."""
        out, _indexer = coord.select((10 * percent, -20 * percent))
        if coord.evenly_sampled:
            assert abs((len(out) / len(coord)) - 0.70) < len(coord) / 100.0

    @pytest.mark.parametrize(
        "null, bound",
        [(np.nan, 1.0), (np.datetime64("NaT", "ns"), np.datetime64("2020-01-01"))],
    )
    def test_lone_null(self, null, bound):
        """No range holds a lone NaN or NaT, whichever end is open."""
        coord = get_coord(data=np.array([null]))
        for bounds in ((bound, None), (None, bound), (bound, bound)):
            assert len(coord.select(bounds)[0]) == 0
        for bounds in ((None, 3), (3, None)):
            assert len(coord.select(bounds, relative=True)[0]) == 0
        assert len(coord.select((None, None))[0]) == 1

    def test_uint64_past_int64(self):
        """Labels starting past int64 are kept as stored, with no step."""
        for first, even in ((2**63 - 3, True), (2**63, False), (2**64 - 3, False)):
            values = np.array([first, first + 1, first + 2], dtype="uint64")
            coord = get_coord(data=values)
            assert coord.evenly_sampled == even
            assert np.array_equal(coord.values, values)
            out = coord.select((np.uint64(first + 1), None))[0]
            assert np.array_equal(out.values, values[1:])


class TestSelectLongFloatGrid:
    """Label lookups on float grids where index arithmetic drifts."""

    grids: ClassVar = {
        "long": dict(start=0.0, stop=200_000.0, step=0.1),
        "odd_step": dict(start=0.0, stop=6000.0, step=0.003),
        "far_origin": dict(start=1.7e9, stop=1.7e9 + 20, step=1e-5),
        "descending": dict(start=200_000.0, stop=0.0, step=-0.1),
    }

    @pytest.fixture(params=list(grids))
    def grid_coord(self, request):
        """A float grid of two million samples."""
        return get_coord(**self.grids[request.param])

    @staticmethod
    def _selected(coord, first, last, low, high):
        """True if selecting (low, high) gives exactly samples first..last."""
        if coord.reverse_sorted:
            low, high = high, low
        _, index = coord.select((low, high))
        return index.indices(len(coord))[:2] == (first, last + 1)

    def test_label_bounds_inclusive(self, grid_coord):
        """Bounds equal to labels select exactly the samples between them."""
        coord, last = grid_coord, len(grid_coord) - 1
        bad = [
            k
            for k in range(0, len(coord), 9973)
            if not self._selected(coord, k, k, coord[k], coord[k])
            or not self._selected(coord, 0, k, coord[0], coord[k])
            or not self._selected(coord, k, last, coord[k], coord[last])
        ]
        assert not bad

    def test_between_labels_exclusive(self, grid_coord):
        """Bounds halfway between labels select only the sample inside."""
        coord, values = grid_coord, grid_coord.values
        mid = (values[:-1] + values[1:]) / 2  # mid[k] lies between k and k + 1
        bad = [
            k
            for k in range(1, len(coord) - 1, 9973)
            if not self._selected(coord, k, k, mid[k - 1], mid[k])
        ]
        assert not bad

    @pytest.mark.parametrize("name", ["odd_step", "far_origin"])
    def test_next_index_of_labels(self, name):
        """The next index of an array of labels is their own positions."""
        coord = get_coord(**self.grids[name])
        positions = np.arange(0, len(coord), 997)
        assert np.all(coord.get_next_index(coord.values[positions]) == positions)

    def test_first_label_stays_first(self):
        """An extrapolated label rounding onto the first does not shift it."""
        coord = get_coord(
            start=np.float32(-1048576), step=np.float32(0.0625), shape=(10,)
        )
        assert coord.get_next_index(coord.min()) == 0
        assert self._selected(coord, 0, 0, coord.min(), coord.min())


class TestLabelSearch:
    """Labels are found by a sorted search where the coordinate is sorted."""

    t0 = np.datetime64("2020-01-01", "ns")

    @pytest.mark.parametrize("step", [1, -1])
    @pytest.mark.parametrize("dtype", ["int64", "uint8", "float64", "M8[ns]"])
    def test_same_as_compared_one_by_one(self, step, dtype):
        """Repeats, order, NaN and labels not held make no difference."""
        values = np.arange(10, 30)[::step].astype(dtype)
        wanted = np.array([25, 12, 12, 99, 0, 29]).astype(dtype)
        if dtype == "float64":
            wanted[-2] = np.nan
        coord = get_coord(data=values)
        assert coord.sorted or coord.reverse_sorted
        out, index = coord.select(wanted)
        assert np.array_equal(index, [x in wanted.tolist() for x in values.tolist()])
        assert np.array_equal(out.values, values[index])
        with pytest.raises(CoordError, match="got 2 value"):
            coord.order(wanted)
        assert np.array_equal(coord.order(wanted[:3])[0].values, wanted[:3])

    @pytest.mark.parametrize("step", [0.01, -0.01])
    def test_labels_rounded_together(self, step):
        """A grid too fine for its dtype repeats labels, and all are found."""
        kwargs = {"start": np.float32(500_000), "step": np.float32(step)}
        coord = get_coord(**kwargs, shape=(10,))
        held = np.flatnonzero(coord.values == coord.values[0])
        assert len(held) > 1
        for method in (coord.select, coord.order):
            _, index = method(coord.values[:1])
            assert np.array_equal(np.arange(10)[index], held)

    def test_scalar_coordinate(self):
        """A coordinate without a dimension is selected by its label."""
        coord = get_coord(data=np.array(-5.0))
        assert coord.select(np.array([-5.0]))[0].values == -5.0
        assert not coord.select(np.array([5.0]))[1].any()

    def test_neighbouring_large_integers_differ(self):
        """Falling labels past what a float64 tells apart are not mixed up."""
        values = np.array([2**53 + 1, 2**53], dtype="uint64")
        assert np.array_equal(get_coord(data=values).order(values[1:])[1], [1])

    @pytest.mark.parametrize("method", ["select", "order"])
    def test_memory_follows_the_labels(self, method):
        """
        A performance promise: a sorted coordinate is searched, not hashed
        or sorted again, whichever labels are asked for.
        """
        coord = get_coord(data=self.t0 + np.arange(200_000) * np.timedelta64(1, "ms"))
        labels = coord.values[::2]
        getattr(coord, method)(labels[:5])  # first-use caches
        tracemalloc.start()
        try:
            out, _ = getattr(coord, method)(labels)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert np.array_equal(out.values, labels)
        assert peak < 6 * coord.values.nbytes


class TestOrder:
    """Tests for ordering coordinates."""

    @pytest.fixture(scope="class")
    def coord_with_duplicates(self):
        """Create a coordinate with duplicate values."""
        ar = np.array([0, 0, 1, 1, 1, 2, 2, 2, 2])
        return get_coord(data=ar)

    def test_select_sub_array(self, long_coord):
        """A sub-array should allow indexing."""
        values = long_coord.values
        sub = values[1:-1]
        out, reduction = long_coord.order(sub)
        assert len(out) == len(values[reduction])

    def test_overlapping_array(self, long_coord):
        """An array holding values the coordinate lacks raises."""
        # Create an array which likely has values not contained in the original.
        values1 = long_coord.values[: len(long_coord) // 2]
        values2 = get_compatible_values(-to_float(values1), long_coord.dtype)
        values = np.concatenate([values1, values2])
        if np.isin(values, long_coord.values).all():
            return
        with pytest.raises(CoordError, match="does not hold"):
            long_coord.order(values)

    def test_negative_samples_held(self, long_coord):
        """Negative positions down to -len pick samples."""
        inds = np.array([-len(long_coord), -1, 0])
        coord, _ = long_coord.order(inds, samples=True)
        assert len(coord) == 3
        assert coord.values[0] == coord.values[2] == long_coord.values[0]

    def test_duplicate_array_samples(self, long_coord):
        """Ensure duplicate indices cause duplicates in array."""
        inds = np.array([0, 0, 0])
        coord, _reduction = long_coord.order(inds, samples=True)
        assert len(coord) == len(inds)
        assert np.all(coord.values == coord.values[0])

    def test_duplicate_array_values(self, long_coord):
        """Ensure duplicate values cause duplicates in array."""
        second_value = long_coord.values[1]
        array = np.array([second_value, second_value])
        coord, _reduction = long_coord.order(array)
        assert len(coord) == len(array)
        assert np.all(array == second_value)

    def test_sorted_by_values(self, long_coord):
        """Ensure the output is sorted by values given to select."""
        vals = long_coord.values[np.array([4, 2, 1, 3])]
        coord, _reduction = long_coord.order(vals)
        assert vals.shape == coord.shape
        assert np.all(vals == coord.values)

    def test_values_no_in_coord(self, long_coord):
        """Values the coordinate does not hold raise."""
        values1 = long_coord.values[: len(long_coord) // 2]
        rand = random_state.rand(len(values1))
        # try to make values that won't be in the coordinate.
        values2 = get_compatible_values(-to_float(values1) + rand, long_coord.dtype)
        # if by some chance there are any overlaps just bail out.
        if np.any(np.isin(values2, long_coord.values)):
            return
        with pytest.raises(CoordError, match="does not hold"):
            long_coord.order(values2)

    def test_index_not_in_coord(self, long_coord):
        """Positions past the coordinate's end raise."""
        bad_indices = np.arange(len(long_coord)) + len(long_coord)
        with pytest.raises(CoordError, match="does not hold"):
            long_coord.order(bad_indices, samples=True)

    def test_duplicate_coord_single_value(self, coord_with_duplicates):
        """Ensure order works with duplicate coordinates and single value."""
        old_values = coord_with_duplicates.values
        out, inds = coord_with_duplicates.order(np.asarray(1))
        assert np.all(out.values == 1)
        assert np.all(old_values[inds] == 1)
        assert len(out) == (out.values == 1).sum()

    def test_duplicate_coord_multiple_values(self, coord_with_duplicates):
        """Ensure order works with duplicate coordinates and values."""
        # also testing out of order indices
        old_values = coord_with_duplicates.values
        to_find = [1, 0]
        out, inds = coord_with_duplicates.order(np.asarray(to_find))
        assert set(out.values) == {1, 0}
        assert len(out) == np.isin(old_values, to_find).sum()
        expected = np.concatenate([np.where(old_values == x)[0] for x in to_find])
        assert np.all(inds == expected)

    def test_duplicate_coord_duplicate_values(self, coord_with_duplicates):
        """Test duplicate coord values and duplicate search values."""
        old_values = coord_with_duplicates.values
        to_find = [0, 1, 1]
        expected_len = sum((old_values == x).sum() for x in to_find)
        out, _inds = coord_with_duplicates.order(to_find)
        assert len(out) == expected_len

    def test_order_samples_non_int_array(self, evenly_sampled_coord):
        """Ensure an error is raised if non-int array is used with samples."""
        msg = "requires integer dtype"
        bad_array = np.array([1.22, 2.33])
        with pytest.raises(CoordError, match=msg):
            evenly_sampled_coord.order(bad_array, samples=True)

    def test_reverse_sorted_datetime_ns(self):
        """A descending datetime coord at 1 ns spacing finds one label (#1239)."""
        time = np.datetime64("2020-01-01") + np.arange(10).astype("timedelta64[ns]")
        coord = get_coord(data=time[::-1])
        _, inds = coord.order([time[::-1][1]])
        assert np.array_equal(inds, [1])

    def test_reverse_sorted_bool(self):
        """A descending boolean coord still orders by value."""
        _, inds = get_coord(data=np.array([True, False])).order([False])
        assert np.array_equal(inds, [1])


class TestEqual:
    """Tests for comparing coord equality."""

    def test_different_units_not_equal(self, coord):
        """When different units are set the coords should not be equal."""
        if coord.units == "furlongs":
            return
        if dtype_time_like(coord.dtype):
            pytest.skip("Cant set time-like units")
        new = coord.set_units("furlongs")
        assert new != coord

    def test_compare_non_coord_coord_range(self, evenly_sampled_coord):
        """Ensure non-coords compare false."""
        assert evenly_sampled_coord is not None
        assert not evenly_sampled_coord == {1, 2}

    def test_compare_non_coord_coord_array(self, random_coord):
        """Ensure non-coords compare false."""
        assert random_coord is not None
        assert not random_coord == {1, 2}


class TestApproxEqual:
    """Tests for coordinates being approximately equal."""

    def test_non_coord(self, basic_non_coord):
        """Ensure non-coords of same length are equal."""
        assert basic_non_coord.approx_equal(basic_non_coord)

    def test_normal_coord(self, evenly_sampled_coord):
        """Ensure evenly sampled coords are equal."""
        assert evenly_sampled_coord.approx_equal(evenly_sampled_coord)

    def test_different_shape(self, evenly_sampled_coord):
        """Coords of different shapes !=."""
        sub, _ = evenly_sampled_coord.select(0, 2, samples=True)
        assert not sub.approx_equal(evenly_sampled_coord)
        assert not evenly_sampled_coord.approx_equal(sub)

    def test_different_values_ne(self, evenly_sampled_float_coord_with_units):
        """Ensure very different value coords are not approx equal."""
        coord = evenly_sampled_float_coord_with_units
        out = coord.update(data=coord.values * 1_000_000)
        assert not out.approx_equal(coord)

    def test_close_values_equal(self, evenly_sampled_float_coord_with_units):
        """Ensure very close value coords are equal."""
        coord = evenly_sampled_float_coord_with_units
        out = coord.update(data=coord.values * 0.99999999999)
        assert not np.all(out.values == coord.values)
        assert out.approx_equal(coord)

    @pytest.mark.parametrize(
        "labels, moved",
        [
            (1.7e9 + np.arange(20) * 0.5, 10),
            (1.7e9 + np.array([0.0, 1.0, 3.5]), 10),
            (25_000 + np.arange(20) * 0.25, 0.25),
            (100_000 + np.arange(20), 1),
            (np.array([100_000, 100_003, 100_004]), 1),
            (np.array([100_000, 100_010]), 1),
            (np.array([1.7e9]), 10),
        ],
    )
    def test_moved_labels_far_from_zero(self, labels, moved):
        """The size of the labels makes no other labels equal. See #1963."""
        coord, other = get_coord(data=labels), get_coord(data=labels + moved)
        assert not coord.approx_equal(other)
        assert coord.approx_equal(get_coord(data=labels.copy()))

    @pytest.mark.parametrize("start", [0, 5_000, 1.7e9])
    def test_rounded_labels(self, start):
        """Labels moved by rounding alone are equal."""
        coord = get_coord(data=start + np.arange(20) * 0.1, units="m")
        assert coord.convert_units("ft").convert_units("m").approx_equal(coord)

    @pytest.mark.parametrize("start, step", [(3, 0.1), (5_000, 0.004)])
    def test_single_precision(self, start, step):
        """Labels stored as float32 match the float64 ones they were."""
        labels = start + np.arange(20) * step
        coord, single = get_coord(data=labels), get_coord(data=labels.astype("f4"))
        assert coord.approx_equal(single) and single.approx_equal(coord)
        assert not coord.approx_equal(get_coord(data=(labels + step).astype("f4")))
        # Nor does a missing label make others of them.
        labels[3] = np.nan
        coord = get_coord(data=labels)
        assert coord.approx_equal(get_coord(data=labels.copy()))
        widened = get_coord(data=labels.astype("f4").astype("f8"))
        assert coord.approx_equal(widened) and widened.approx_equal(coord)


class TestReduceCoord:
    """Tests for reducing coordinates."""

    def test_mean_large_timedelta_doesnt_overflow(self):
        """Mean reduction of large timedeltas should not overflow."""
        value = np.timedelta64(np.iinfo(np.int64).max, "ns")
        coord = get_coord(data=np.array([value, value]))

        out = coord.reduce_coord("mean")

        assert out.values[0] == value


class TestRangeCoord:
    """Tests for evenly sampled coords."""

    @pytest.mark.parametrize("given", ["start", "stop"])
    def test_float32_shape_far_from_zero(self, given):
        """A float32 range built with a shape has that many samples (#1365)."""
        kwargs = {given: np.float32(1e5), "step": np.float32(0.01)}
        assert len(get_coord(**kwargs, shape=(20,))) == 20

    def test_shape_does_not_override_a_stated_stop(self):
        """With start, stop and step all given, the stop bounds the range."""
        coord = get_coord(start=0.0, stop=10.0, step=1.0)
        assert len(coord.new(start=2.0)) == 8

    def test_min_max_stand_in_for_start_stop(self):
        """Without start/stop, min and max bound the range."""
        coord = get_coord(min=0.0, max=10.0, step=1.0)
        assert coord == get_coord(start=0.0, stop=10.0, step=1.0)

    def test_empty_slice_units(self):
        """An empty compact slice keeps its coordinate units without expansion."""
        coord = get_coord(start=0, stop=10, step=1, units="m")
        selected = coord[5:5]
        assert selected.shape == (0,)
        assert selected.units == coord.units

    def test_init_array(self, evenly_sampled_coord):
        """Ensure the array can be initialized."""
        assert evenly_sampled_coord.step == 1.0
        assert evenly_sampled_coord.units is None

    def test_values(self, evenly_sampled_coord):
        """Ensure we can get an array with values attribute."""
        vals = evenly_sampled_coord.values
        assert len(vals) == len(evenly_sampled_coord)

    def test_values_are_read_only(self, evenly_sampled_coord):
        """Cached values are shared, so they must not be writable."""
        coords = [evenly_sampled_coord, get_coord(start=0, stop=1, step=1)]
        for coord in coords:
            assert not coord.values.flags.writeable

    def test_set_units(self, evenly_sampled_coord):
        """Ensure units can be set."""
        out = evenly_sampled_coord.set_units("m")
        assert out.units == get_quantity("m")
        assert out is not evenly_sampled_coord

    def test_set_quantity(self, evenly_sampled_coord):
        """Ensure units can be set."""
        out = evenly_sampled_coord.set_units("10 m")
        assert out.units == get_quantity("10 m")
        assert out is not evenly_sampled_coord

    def test_dtype(self, evenly_sampled_coord, evenly_sampled_date_coord):
        """Ensure datatypes are sensible."""
        dtype1 = evenly_sampled_coord.dtype
        assert np.issubdtype(dtype1, np.int_)
        dtype2 = evenly_sampled_date_coord.dtype
        assert np.issubdtype(dtype2, np.datetime64)

    def test_select_tuple_ints(self, evenly_sampled_coord):
        """Ensure a tuple works as a limit."""
        assert evenly_sampled_coord.select((50, None))[1] == slice(50, None)
        evenly_sampled_coord.select((0, None))
        assert evenly_sampled_coord.select((0, None))[1] == slice(None, None)
        assert evenly_sampled_coord.select((-10, None))[1] == slice(None, None)
        assert evenly_sampled_coord.select((None, None))[1] == slice(None, None)
        assert evenly_sampled_coord.select((None, 1_000_000))[1] == slice(None, None)

    def test_identity_slice_ints(self, evenly_sampled_coord):
        """Ensure slice with exact start/end gives same coord."""
        coord = evenly_sampled_coord
        new, _sliced = coord.select((coord.values[0], coord.values[-1] + coord.step))
        assert new == coord

    def test_identity_slice_floats(self, evenly_sampled_float_coord_with_units):
        """Ensure slice with exact start/end gives same coord."""
        coord = evenly_sampled_float_coord_with_units
        new, _sliced = coord.select((coord.values[0], coord.values[-1] + coord.step))
        assert new == coord

    def test_float_basics(self):
        """Ensure floating point range coords work."""
        ar = np.arange(1, 100, 1 / 3)
        out = get_coord(data=ar, units="m")
        assert len(out) == len(ar)
        assert np.allclose(out.values, ar)

    def test_select_units(self, evenly_sampled_float_coord_with_units):
        """Ensure units can work in select."""
        coord = evenly_sampled_float_coord_with_units
        value_ft = 100
        value_m = value_ft * 0.3048
        new, _sliced = coord.select((value_ft * dc.get_unit("ft"), ...))
        # ensure value is surrounded.
        assert new.values[0] + new.step >= value_m
        assert new.values[0] - new.step <= value_m
        # units should also not change
        assert new.units == coord.units

    def test_set_convert_units(self, coord):
        """Simple test for setting and converting units."""
        if dtype_time_like(coord.dtype):
            pytest.skip("Cant set time-like units")
        factor = get_quantity("m").to(get_quantity("ft")).magnitude
        c1 = coord.set_units("m")
        c2 = c1.convert_units("ft")
        assert c2.units == get_quantity("ft")
        if c2.degenerate:
            return
        values1 = c1.values
        values2 = c2.values
        # for datetime and timedelta no conversion should happen
        if is_datetime64(values1[0]) or is_timedelta64(values1[0]):
            assert np.all(np.equal(values1, values2))
        else:
            np.allclose(values1, values2 / factor)

    def test_update_convert_units_branch(self):
        """Updating units should route through convert_units."""
        coord = get_coord(data=np.arange(5.0), units="m")
        out = coord.update(units="ft")
        assert out.units == get_quantity("ft")

    def test_select_date_string(self, evenly_sampled_date_coord):
        """Ensure string selection works with datetime objects."""
        coord = evenly_sampled_date_coord
        date_str = "1970-01-01T12"
        new, _sliced = coord.select((date_str, ...))
        datetime = dc.to_datetime64(date_str)
        assert new.values[0] + new.step >= datetime
        assert new.values[0] - new.step <= datetime

    def test_sort(self, evenly_sampled_coord):
        """Ensure sort returns equal coord."""
        out, _ = evenly_sampled_coord.sort()
        assert out == evenly_sampled_coord

    def test_update_limits_too_many_params(self, evenly_sampled_coord):
        """Update limits should raise if too many parameters are specified."""
        with pytest.raises(ValueError, match="At most two parameters"):
            evenly_sampled_coord.update_limits(1, 10, 1)

    def test_update_limits_start(self, evenly_sampled_coord):
        """Ensure start can be updated."""
        new_start = evenly_sampled_coord.values[0] + 2 * evenly_sampled_coord.step
        new = evenly_sampled_coord.update_limits(min=new_start)
        assert len(new) == len(evenly_sampled_coord)
        assert new.step == evenly_sampled_coord.step
        assert new.values[0] == new_start

    def test_update_limits_end(self, evenly_sampled_coord):
        """Ensure end can be updated."""
        new_stop = evenly_sampled_coord.values[0] - 2 * evenly_sampled_coord.step
        step = evenly_sampled_coord.step
        new = evenly_sampled_coord.update_limits(max=new_stop - step)
        assert len(new) == len(evenly_sampled_coord)
        assert new.step == evenly_sampled_coord.step
        assert new.values[-1] + new.step == new_stop

    def test_update_limits_step(self, evenly_sampled_coord):
        """Ensure the step can be updated."""
        coord = evenly_sampled_coord
        new_step = coord.step * 2
        new = coord.update_limits(step=new_step)
        assert np.all(new.values == coord.values * 2)

    def test_update_limits_start_stop(self, evenly_sampled_coord):
        """Ensure both start/stop can be updated."""
        coord = evenly_sampled_coord
        start, stop = coord.values[2], coord.values[-2]
        new = coord.update_limits(min=start, max=stop)
        assert len(new) == len(coord)
        assert new.values[0] == start
        assert new.values[-1] + new.step == stop

    def test_update_limits_no_args(self, evenly_sampled_coord):
        """Ensure both start/stop can be updated."""
        coords = evenly_sampled_coord
        assert coords == coords.update_limits()

    def test_update_limits_timedelta64_different_precision(self):
        """Update limits with datetime64 that have different precisions."""
        start, stop = np.datetime64("2023-01-01"), np.datetime64("2023-01-01T01")
        step = np.timedelta64(60, "s")
        coord = get_coord(start=start, stop=stop, step=step)
        # change maximum value, keeping length the same and changing step
        coord_new = coord.update_limits(max=stop + 10 * step)
        assert coord_new.max() == stop + 10 * step

    def test_test_select_end_floats(self, evenly_sampled_float_coord_with_units):
        """Ensure we can select right up to the end of the array."""
        coord = evenly_sampled_float_coord_with_units
        new_coord, _out = coord.select((coord.min(), coord.max()))
        assert len(new_coord) == len(coord)
        assert np.allclose(new_coord.values, coord.values)

    def test_empty(self, coord):
        """Ensure coords can be emptied out."""
        new = coord.empty()
        assert new.degenerate
        assert new.dtype == coord.dtype

    def test_init_length_one(self):
        """Ensure len 1 coord can be inited provided step is supplied."""
        time = dc.to_datetime64(["2020-01-01"])
        dt = dc.to_timedelta64(0.09999)
        coord1 = get_coord(start=time[0], stop=time[0] + dt, step=dt)
        coord2 = get_coord(data=time, step=dt)
        assert coord1.evenly_sampled
        assert coord1 == coord2
        # both length and shape should be 1
        assert len(coord1) == 1
        assert coord1.shape == (1,)

    def test_monotonic_with_sampling(self):
        """Values on the declared grid make a range of that step."""
        step = 1 / 1_000
        t_array = np.arange(1000) * step
        out = get_coord(data=t_array, step=step)
        assert out.evenly_sampled
        assert out.shape == out.values.shape == (len(out),)
        assert out.step == step

    def test_len_one_array_like_start_no_deprecation(self):
        """Array-like scalar start should not emit numpy scalar conversion warning."""
        with suppress_warnings(
            action="always", category=DeprecationWarning, record=True
        ) as records:
            coord = get_coord(shape=601, start=np.array([0]), step=1)
        assert coord.evenly_sampled
        assert coord.values[0] == 0
        assert coord.values[-1] + coord.step == 601
        assert coord.shape == (601,)
        assert not any(issubclass(x.category, DeprecationWarning) for x in records)

    def test_properties_coord_range(self, evenly_sampled_coord):
        """Test key properties for evenly sampled."""
        coord = evenly_sampled_coord
        assert coord.evenly_sampled
        assert coord.sorted
        assert not coord.reverse_sorted
        assert not coord.degenerate

    def test_coord_range_len_1(self):
        """Ensure coord range can have step size of 0."""
        new = get_coord(start=0, stop=0, step=0)
        assert len(new) == 1
        assert np.all(new.values == np.zeros(0))

    @pytest.mark.parametrize(
        "start,unit",
        [
            (0, 1),
            (np.float64(0), np.float64(1)),
            (np.datetime64("2020-01-01", "ns"), np.timedelta64(1, "s")),
        ],
    )
    def test_select_step_of_0(self, start, unit):
        """All samples of a step of 0 coord equal start; select on that."""
        step = start - start  # a zero step of the right type.
        coord = get_coord(start=start, stop=start, step=step)
        # numpy scalars warn (rather than raise) on the zero division.
        with np.errstate(divide="ignore", invalid="ignore"):
            # a range which contains start keeps the sample.
            kept, index = coord.select((start - unit, start + unit))
            # ranges which don't are degenerate.
            after, _ = coord.select((start + unit, start + 2 * unit))
            before, _ = coord.select((start - 2 * unit, start - unit))
        assert kept == coord
        assert index == slice(None, 1, None)
        assert after.degenerate and before.degenerate

    @pytest.mark.parametrize("bound", [np.inf, np.nan])
    def test_select_non_finite_bound(self, bound):
        """A non-finite bound means an open side, not a zero-step index."""
        coord = get_coord(start=0, stop=100, step=1)
        for value in (coord.min(), 42, coord.max()):
            assert coord.select((value, bound)) == coord.select((value, ...))
            assert coord.select((-bound, value)) == coord.select((..., value))
        assert coord.select((-bound, bound)) == coord.select((..., ...))
        # The open side must not swallow the finite one; 42 really trims.
        assert len(coord.select((42, bound))[0]) < len(coord)

    def test_select_infinite_bound_pointing_at_the_data(self):
        """An infinite bound is open on the side it points, empty on the other."""
        coord = get_coord(start=0, stop=100, step=1)
        # No sample is >= inf, nor <= -inf, so these ask for nothing.
        assert not len(coord.select((np.inf, None))[0])
        assert not len(coord.select((None, -np.inf))[0])

    def test_select_non_finite_bound_in_0d_array(self):
        """A 0d array holds one bound, so it is open like the scalar is."""
        coord = get_coord(start=0, stop=100, step=1)
        assert coord.select((42, np.array(np.inf))) == coord.select((42, ...))

    def test_select_bound_which_overflows_the_division(self):
        """A bound too far from start to divide is outside, not open."""
        coord = get_coord(start=0.0, stop=1e-305, step=1e-308)
        assert not len(coord.select((1e308, None))[0])
        assert not len(coord.select((None, -1e308))[0])

    def test_zero_dim_array_inputs(self):
        """Ensure 0d arrays (which aren't unboxed) can init a range coord."""
        coord = get_coord(start=np.array(0.0), stop=np.array(10.0), step=np.array(1.0))
        assert len(coord) == 10
        assert coord.step == 1.0

    def test_reversed_coord(self, evenly_sampled_reversed_coord):
        """Ensure reverse sampling works for evenly sampled coord."""
        coord = evenly_sampled_reversed_coord
        assert coord.evenly_sampled
        assert coord.reverse_sorted
        assert not coord.sorted

    def test_arrange_equiv(self):
        """Ensure np.arange produces same len as get_coord, start, stop, step."""
        start = -120.02095199999974
        stop = 1055.2182894582486
        step = 1.0209523838714072
        ar = np.arange(start, stop, step)
        coord = get_coord(start=start, stop=stop, step=step)
        assert coord.shape == ar.shape
        assert coord.size == ar.size

    def test_unchanged_len(self):
        """Ensure an array converted to Coord range has same len. See #229."""
        t_array = np.linspace(0.0, 1, 44100)
        t_coord = get_coord(data=t_array)
        assert t_array.shape == t_coord.shape
        # now test datetime
        time = dc.to_timedelta64(t_array) + np.datetime64("2020-01-01")
        time_coord = get_coord(data=time)
        assert len(time) == len(time_coord)

    def test_length_with_stop(self):
        """The length argument should work for setting start."""
        out1 = get_coord(start=0, step=1, stop=10)
        out2 = get_coord(start=0, step=1, shape=(10,))
        assert out1 == out2

    def test_length_with_start(self):
        """The length argument should work for setting stop."""
        out1 = get_coord(start=0, step=1, stop=10)
        out2 = get_coord(stop=10, step=1, shape=(10,))
        assert out1 == out2

    def test_length_with_step(self):
        """The length argument should work for setting step."""
        out1 = get_coord(start=0, step=1, stop=10)
        out2 = get_coord(start=0, stop=10, shape=10)
        assert out1 == out2


class TestMonotonicCoord:
    """Tests for monotonic array coords."""

    @pytest.mark.parametrize("temporal", [False, True])
    @pytest.mark.parametrize("operation", ["select", "index"])
    def test_select_preserves_exact_values(self, temporal, operation):
        """Selecting stored array labels must not infer a different regular grid."""
        values = np.array([0, 1_000_001_000, 2_000_000_000, 3_000_000_000])
        values = values.astype("datetime64[ns]") if temporal else values / 1e9
        coord = NumericCoord.from_labels(values, units="s" if temporal else "m")
        if operation == "select":
            result, indexer = coord.select((values[1], None))
            np.testing.assert_array_equal(result.values, values[indexer])
        else:
            result = coord.index(slice(1, None))
        np.testing.assert_array_equal(result.values, values[1:])
        assert result.units == coord.units

    def test_select_basic(self, monotonic_float_coord):
        """Basic select tests for monotonic array."""
        coord = monotonic_float_coord
        # test start only
        new, sliced = coord.select((5, ...))
        assert_value_in_one_step(coord, sliced.start, 5)
        assert new.min() >= 5
        # test stop only
        new, sliced = coord.select((..., 40))
        assert_value_in_one_step(coord, sliced.stop - 1, 40, greater=False)
        assert new.max() <= 40

    def test_sort(self, monotonic_float_coord):
        """Ensure sort returns equal coord."""
        out, _ = monotonic_float_coord.sort()
        assert out == monotonic_float_coord

    def test_reverse_monotonic(self):
        """Ensure reverse monotonic values can be handled."""
        ar = np.cumsum(np.abs(random_state.rand(100)))[::-1]
        coord = get_coord(data=ar)
        assert np.allclose(coord.values, ar)
        new, sliced = coord.select((ar[10], ar[20]))
        assert len(new) == 11 == len(new.values)
        assert np.allclose(new.values, coord.values[10:21])
        # test edges
        eps = 0.000000001
        new, sliced = coord.select((ar[0] + eps, ar[20] - eps))
        assert sliced.start is None
        # ensure messing with the ends keeps the order
        val1, val2 = ar[10] - eps, ar[20] + eps
        new, sliced = coord.select((val1, val2))
        assert sliced == slice(11, 20)
        assert new[0] <= val1
        assert new[-1] >= val2

    def test_reverse_monotonic_value_bounds_are_order_independent(self):
        """Finite bounds should be treated as a value interval."""
        ar = np.cumsum(np.abs(random_state.rand(100)))[::-1]
        coord = get_coord(data=ar)
        eps = 0.000000001
        low, high = ar[60] + eps, ar[50] - eps
        expected = coord.values[(coord.values >= low) & (coord.values <= high)]
        low_first, low_first_slice = coord.select((low, high))
        high_first, high_first_slice = coord.select((high, low))
        assert np.allclose(low_first.values, expected)
        assert np.allclose(high_first.values, expected)
        assert low_first_slice == high_first_slice
        assert low_first.min() >= low
        assert low_first.max() <= high

    def test_reverse_range_value_bounds_are_order_independent(self):
        """Evenly sampled descending coords should honor value bounds."""
        coord = get_coord(data=np.arange(10, 0, -1), units="Hz")
        low_first, low_slice = coord.select((3.1, 6.9))
        high_first, high_slice = coord.select((6.9, 3.1))
        assert np.all(low_first.values == np.array([6, 5, 4]))
        assert np.all(high_first.values == low_first.values)
        assert high_slice == low_slice

    def test_index_with_string(self, monotonic_datetime_coord):
        """Ensure indexing works with date string."""
        coord = monotonic_datetime_coord
        value1 = coord.values[12] + np.timedelta64(1, "ns")
        new, sliced = coord.select((value1, ...))
        assert_value_in_one_step(coord, sliced.start, value1, greater=True)
        assert sliced.start == 13
        # now test exact value
        value2 = coord.values[12]
        new, sliced = coord.select((value2, ...))
        assert_value_in_one_step(coord, sliced.start, value2, greater=True)
        assert sliced.start == 12
        # test end index
        new, sliced = coord.select((..., value1))
        assert sliced.stop == 13
        new, sliced = coord.select((..., value2 - np.timedelta64(1, "ns")))
        assert sliced.stop == 12
        # test range
        new, sliced = coord.select((coord.values[10], coord.values[20]))
        new_vals = new.values
        assert coord.values[10] == new_vals[0]
        assert coord.values[20] == new_vals[-1]
        assert len(new) == 11
        assert slice(10, 21) == sliced

    def test_update_limits_too_many_params(self, monotonic_float_coord):
        """Update limits should raise if too many parameters are specified."""
        coords = monotonic_float_coord
        start, stop = coords.min() + 1, coords.max() - 1
        with pytest.raises(ValueError, match="At most one parameter"):
            coords.update_limits(start, stop)

    def test_update_limits_step(self, monotonic_float_coord):
        """Ensure step can be updated."""
        coord = monotonic_float_coord
        new = coord.update_limits(step=1.5)
        assert np.isclose(new.step, 1.5)
        assert new.min() == coord.min()

    def test_update_limits_end(self, monotonic_float_coord):
        """Ensure end can be updated."""
        coord = monotonic_float_coord
        new_stop = coord.max() - 10
        new = coord.update_limits(max=new_stop)
        assert len(new) == len(coord)
        assert new.max() == new_stop

    def test_update_limits_start(self, monotonic_float_coord):
        """Ensure the start can be updated."""
        coord = monotonic_float_coord
        new_start = coord.min() - 100
        new = coord.update_limits(min=new_start)
        assert len(new) == len(coord)
        assert np.isclose(new.min(), new_start)

    def test_update_limits_no_args(self, monotonic_float_coord):
        """Ensure both start/stop can be updated."""
        coords = monotonic_float_coord
        assert coords == coords.update_limits()

    def test_getitem_slice(self, monotonic_float_coord):
        """Ensure get_item_slice returns another coord."""
        new = monotonic_float_coord[slice(1, -1)]
        assert isinstance(new, monotonic_float_coord.__class__)
        assert (len(new) + 2) == len(monotonic_float_coord)

    def test_wide_filter_doesnt_change_size(self, monotonic_float_coord):
        """Ensure filtering outside data range doesn't change array size."""
        coord = monotonic_float_coord
        lims = (coord.min(), coord.max())
        dur = lims[1] - lims[0]
        select_range = (lims[0] - 2 * dur, lims[1] + dur)
        wide_coord, _inds = coord.select(select_range)
        # coord should be unchanged
        assert len(wide_coord) == len(coord)
        assert wide_coord == coord
        wide_coord, _inds = coord.select((select_range[0], None))
        assert wide_coord == coord
        wide_coord, _inds = coord.select((None, select_range[1]))
        assert wide_coord == coord

    def test_properties_mono(self, monotonic_float_coord):
        """Check a few properties for monotonic float coord."""
        coord = monotonic_float_coord
        assert coord.sorted
        assert not coord.evenly_sampled
        assert not coord.reverse_sorted
        assert not coord.degenerate

    def test_properties_reverse_mono(self, reverse_monotonic_float_coord):
        """Check a few properties for reverse monotonic float coord."""
        coord = reverse_monotonic_float_coord
        assert not coord.sorted
        assert not coord.evenly_sampled
        assert coord.reverse_sorted
        assert not coord.degenerate

    def test_max_degenerate(self, evenly_sampled_time_delta_coord):
        """Ensure time delta produces nullish value."""
        empty = evenly_sampled_time_delta_coord.empty()
        assert pd.isnull(empty.max())

    def test_single_value(self):
        """A single value coord should be considered sorted."""
        coord = get_coord(data=np.array([1]))
        assert coord.sorted
        assert not coord.reverse_sorted

    @pytest.mark.parametrize("unit", ["Y", "M"])
    def test_select_calendar_durations_by_fixed_unit(self, unit):
        """Durations in years or months selected by nanoseconds raise, as
        comparing them does, rather than selecting nothing.
        """
        coord = get_coord(data=np.arange(5).astype(f"m8[{unit}]"))
        bound = np.timedelta64(400, "D").astype("m8[ns]")
        with pytest.raises(TypeError, match="incompatible nonlinear base time"):
            coord.select((bound, None))

    @pytest.mark.parametrize("unit", ["Y", "M"])
    @pytest.mark.parametrize("reverse", [False, True])
    @pytest.mark.parametrize(
        "low",
        [np.datetime64(1, "D"), np.datetime64(86_400 * 10**9, "ns"), "1970-01-02"],
    )
    def test_select_calendar_instants(self, unit, reverse, low):
        """Instants in years or months select by datetimes of any unit,
        converted by the calendar, as comparing them does.
        """
        labels = np.arange(4).astype(f"M8[{unit}]")
        labels = labels[::-1] if reverse else labels
        high = np.datetime64(2, unit)
        out, _ = get_coord(data=labels).select((low, high))
        expected = labels[(labels >= np.datetime64(low)) & (labels <= high)]
        assert len(expected) == 2
        assert np.array_equal(out.values, expected)

    @pytest.mark.parametrize("unit", ["Y", "M"])
    @pytest.mark.parametrize("reverse", [False, True])
    def test_select_calendar_durations(self, unit, reverse):
        """Durations in years or months select by each other, as comparing
        them does.
        """
        labels = np.arange(5).astype("m8[Y]").astype(f"m8[{unit}]")
        labels = labels[::-1] if reverse else labels
        bounds = (np.timedelta64(13, "M"), np.timedelta64(3, "Y"))
        out, _ = get_coord(data=labels).select(bounds)
        expected = labels[(labels >= bounds[0]) & (labels <= bounds[1])]
        assert len(expected) == 2
        assert np.array_equal(out.values, expected)

    @pytest.mark.parametrize("unit", ["Y", "M"])
    @pytest.mark.parametrize("reverse", [False, True])
    def test_select_by_multiplied_calendar_unit(self, unit, reverse):
        """A bound in a multiple of years or months, as 2M, selects the same
        labels whichever way they are sorted.
        """
        labels = np.arange(4).astype(f"m8[{unit}]")
        coord = get_coord(data=labels[::-1] if reverse else labels)
        bound = np.timedelta64(1, f"2{unit}")
        windows = {(bound, bound): [2], (bound, None): [2, 3], (None, bound): [0, 1, 2]}
        for window, expected in windows.items():
            out, _ = coord.select(window)
            in_order = expected[::-1] if reverse else expected
            assert out.values.astype(int).tolist() == in_order

    @pytest.mark.parametrize(
        "labels",
        [
            np.array(["2019", "2020", "2021"], dtype="M8[Y]"),
            np.arange(3).astype("m8[M]"),
        ],
    )
    def test_select_calendar_relative(self, labels):
        """An offset in years or months moves along labels in them as adding
        it does, not by an average year.
        """
        offset = np.timedelta64(1, np.datetime_data(labels.dtype)[0])
        out, _ = get_coord(data=labels).select((offset, None), relative=True)
        assert np.array_equal(out.values, labels[1:])


class TestNonOrderedArrayCoords:
    """Tests for non-ordered array coords."""

    def test_select(self, random_coord):
        """Ensure selecting returns an ndarray."""
        min_v, max_v = np.min(random_coord.values), np.max(random_coord.values)
        dist = max_v - min_v
        val1, val2 = min_v + 0.2 * dist, max_v - 0.2 * dist
        new, _ind_array = random_coord.select((val1, val2))
        assert np.all(new.values >= val1)
        assert np.all(new.values <= val2)

    def test_sort(self, random_coord):
        """Ensure the coord can be ordered."""
        new, _ordering = random_coord.sort()
        assert isinstance(new, BaseNumericCoord)
        assert new.sorted and not new.evenly_sampled

    def test_snap(self, random_coord):
        """Ensure coords can be snapped to even sampling intervals."""
        out = random_coord.snap()
        assert out.evenly_sampled

    def test_snap_date(self, random_date_coord):
        """Ensure coords can be snapped to even sampling intervals."""
        out = random_date_coord.snap()
        assert np.issubdtype(out.dtype, np.datetime64)
        assert out.evenly_sampled

    def test_properties_random(self, random_coord):
        """Test key properties for evenly sampled."""
        coord = random_coord
        assert not coord.evenly_sampled
        assert not coord.sorted
        assert not coord.reverse_sorted
        assert not coord.degenerate


class TestArrayCoord:
    """Tests for a coordinate managing an array."""

    def test_empty_2d(self, two_d_coord):
        """Ensure the coord can be emptied along any/all axis."""
        out1 = two_d_coord.empty()
        out2 = two_d_coord.empty(axes=1)
        out3 = two_d_coord.empty(axes=0)
        assert out1.size == out2.size == out3.size == 0

    def test_empty_axis_beyond_length(self):
        """An axis is checked against the dimensions, not the first length."""
        wide = get_coord(data=np.zeros((1, 5)))
        assert wide.empty(axes=1).shape == (1, 0)
        assert wide.empty(axes=-1).shape == (1, 0)

    @pytest.mark.parametrize("axes", [3, -2, (0, 1)])
    def test_empty_missing_axis_raises(self, axes):
        """An axis the coordinate does not have is named in the error."""
        coord = get_coord(start=0, stop=10, step=1)
        with pytest.raises(CoordError, match="1-D"):
            coord.empty(axes=axes)


def _blank_after_end():
    """The time coordinate of a selection past a patch's end."""
    patch = dc.get_example_patch()
    after = patch.get_coord("time").max() + np.timedelta64(1, "s")
    return patch.select(time=(after, None)).get_coord("time")


_DAY = np.datetime64("2020-01-01")
_SECOND = np.timedelta64(1, "s")

# Blank coordinates and how they are made.
_BLANKS = {
    "dim_without_coord": lambda: dc.Patch(
        data=np.zeros((3, 4)), dims=("a", "b"), coords={}
    ).get_coord("a"),
    "select_past_end": _blank_after_end,
    "empty_slice": lambda: get_coord(start=0.0, stop=1.0, step=0.1)[0:0],
    "shape": lambda: get_coord(shape=(10,)),
    "shape_step": lambda: get_coord(shape=(10,), step=0.1),
    "shape_start": lambda: get_coord(shape=(10,), start=_DAY),
    "shape_time_step": lambda: get_coord(shape=(10,), step=_SECOND),
    "shape_dtype_units": lambda: get_coord(shape=(10,), dtype="float32", units="m"),
    "shape_time_dtype": lambda: get_coord(shape=(10,), dtype="<M8[ns]"),
    "shape_reversed_range": lambda: get_coord(
        shape=(10,), start=1.0, stop=0.0, step=0.1
    ),
    "time_ends_and_step": lambda: NumericCoord(
        runs=(Blank((10,), _DAY, _DAY + np.timedelta64(1, "D")),), step=_SECOND
    ),
    "time_ends": lambda: NumericCoord(
        runs=(Blank((10,), _DAY, _DAY + np.timedelta64(1, "D")),)
    ),
    "float_ends": lambda: NumericCoord(runs=(Blank((10,), 0.0, 1.0),), units="m"),
    "int_ends_and_step": lambda: NumericCoord(runs=(Blank((10,), 0, 100),), step=1),
    "ns_ends_and_step": lambda: NumericCoord(
        runs=(Blank((10,), _DAY, _DAY + np.timedelta64(1, "D")),),
        step=_SECOND,
        dtype="<M8[ns]",
    ),
}


class TestPartialCoord:
    """Tests for the Partial coordinate."""

    @pytest.mark.parametrize("make", _BLANKS.values(), ids=_BLANKS)
    def test_dump_round_trips(self, make):
        """A blank rebuilds from its dump as the same blank."""
        coord = make()
        assert labels_unknown(coord)
        out = get_coord(**coord.model_dump())
        assert out == coord
        assert labels_unknown(out)
        assert out.shape == coord.shape and out.dtype == coord.dtype
        assert out.units == coord.units
        assert out.step == coord.step
        assert out.runs == coord.runs

    def test_blank_beside_other_runs_raises(self):
        """Unknown labels cannot sit inside a coordinate of known ones."""
        grid = get_coord(start=0.0, stop=3.0, step=1.0).runs[0]
        with pytest.raises(ValidationError, match="only run"):
            NumericCoord(runs=(grid, Blank((2,))), dtype=np.float64)

    def test_update_keeps_and_clears_metadata(self):
        """An update states what it passes and keeps the rest."""
        coord = get_coord(shape=4, units="m", dtype="float32", step=2)
        assert coord.update(values=np.arange(4.0)).units == get_quantity("m")
        assert coord.update(dtype="float64").dtype == np.float64
        assert coord.update(units=None).units is None
        assert coord.update(step=None).step is None

    def test_pickle_after_values_stays_small(self):
        """Reading the values caches no array a pickle would carry."""
        coord = get_coord(shape=10_000)
        before = len(pickle.dumps(coord))
        assert not coord.values.flags.writeable
        restored = pickle.loads(pickle.dumps(coord))
        assert len(pickle.dumps(coord)) == before
        assert not restored.values.flags.writeable

    def test_dumped_full_range_canonicalizes(self):
        """A dump stating a whole range rebuilds as that range."""
        partial = _blank_coord(shape=(4,), start=0, stop=4, step=1)
        out = get_coord(**partial.model_dump())
        assert out.evenly_sampled
        assert out == get_coord(start=0, stop=4, step=1)

    def test_datetime_start_sets_dtype(self):
        """Unstated, the dtype follows a time-like end."""
        start = np.datetime64("2020-01-01T00:00:00", "ns")
        coord = get_coord(shape=4, start=start)
        assert labels_unknown(coord) and coord.dtype == start.dtype
        assert coord.to_summary().min == start

    def test_timedelta_step_sets_dtype(self):
        """A time-like step alone still makes a time coordinate."""
        one = get_coord(shape=(5,), step=np.timedelta64(1, "s"))
        assert one.dtype.kind == "m"
        assert one.data_id != get_coord(shape=(5,), step=1.0).data_id

    def test_update_limits_keeps_length(self):
        """Unknown labels have no limits to move; only a step is applied."""
        coord = get_coord(shape=(5,), step=1.0)
        assert coord.update_limits(min=0.0, max=2.0).shape == (5,)

    @pytest.mark.parametrize("shape", [-2, 1.5, (3, -1), True])
    def test_bad_shape_raises(self, shape):
        """A length is a non-negative integer, never rounded into one."""
        with pytest.raises(CoordError, match="non-negative integers"):
            get_coord(shape=shape)

    def test_full_slice_keeps_metadata(self):
        """Selecting every sample changes nothing."""
        coord = _blank_coord(shape=(4,), start=10, step=1)
        assert coord[:] is coord
        assert coord[::2].shape == (2,)

    @pytest.mark.parametrize(
        ("item", "ends"),
        [
            (slice(0, 5), (0.0, None)),
            (slice(5, None), (None, 9.0)),
            (slice(None, None, 3), (0.0, 9.0)),
            (slice(None, None, -1), (9.0, 0.0)),
            (slice(9, None), (9.0, 9.0)),
            (slice(2, 7), (None, None)),
        ],
    )
    def test_slice_keeps_known_ends(self, item, ends):
        """A slice keeps the label of each end sample it keeps, where it lands."""
        coord = get_coord(data=10, start=0.0, stop=9.0)
        out = coord[item]
        assert out.runs == (Blank(coord.values[item].shape, *ends),)

    def test_change_length_keeps_ends(self):
        """Its own length changes nothing; another length keeps the start."""
        coord = get_coord(data=10, start=0.0, stop=9.0)
        assert coord.change_length(10) is coord
        out = coord.change_length(5)
        assert out.min() == 0.0 and np.isnan(out.max())

    @pytest.mark.parametrize("ends", [dict(start=9.0), dict(stop=9.0)])
    def test_reversed_singleton_is_itself(self, ends):
        """Reversing one sample changes nothing, whichever end it states."""
        coord = get_coord(data=1, **ends)
        assert coord[::-1] is coord

    def test_convert_units_widens_dtype(self):
        """An end which is no longer whole widens an integer dtype."""
        coord = get_coord(shape=3, start=1, dtype="int64", units="cm")
        out = coord.convert_units("m")
        assert out.dtype.kind == "f"
        assert out.to_summary().min == pytest.approx(0.01)

    def test_known_ends_survive_dump(self):
        """A dump keeps the ends a partial coord states."""
        coord = get_coord(shape=(4,), start=1.0, units="m")
        rebuilt = NumericCoord(**coord.model_dump())
        assert rebuilt == coord and rebuilt.min() == 1.0
        assert rebuilt.data_id == coord.data_id

    def test_init_non_coord(self, basic_non_coord):
        """Ensure a non-coord can be created."""
        assert labels_unknown(basic_non_coord)

    def test_str_repr(self, basic_non_coord):
        """Ensure NonCoord has a string repr."""
        out = str(basic_non_coord)
        assert isinstance(out, str)

    def test_update(self, basic_non_coord):
        """Ensure update returns a new non coord."""
        out = basic_non_coord.update(shape=2)
        assert len(out) == 2
        assert labels_unknown(out)

    def test_non_coord_eq_self(self, basic_non_coord):
        """Ensure non coords are equal to themselves."""
        assert basic_non_coord == basic_non_coord

    def test_shape_accepts_an_int(self):
        """A partial coord coerces an int shape like every other coord."""
        assert _blank_coord(shape=5, dtype="float64").shape == (5,)

    @pytest.mark.parametrize("unit", ["us", "ms", "s"])
    @pytest.mark.parametrize("kind", ["datetime64", "timedelta64"])
    def test_values_keep_the_declared_resolution(self, kind, unit):
        """
        The nulls a partial coord stands for are of its own dtype.

        A fixed resolution here leaks out of the coordinate: the values
        report one dtype while the coord reports another, and anything
        which promotes against them, such as concatenation, takes the
        wrong one.
        """
        dtype = np.dtype(f"{kind}[{unit}]")
        coord = _blank_coord(shape=(3,), dtype=dtype)
        assert coord.values.dtype == dtype

    @pytest.mark.parametrize("dtype", ["datetime64[ns]", "timedelta64[us]"])
    def test_all_null_array_keeps_its_dtype(self, dtype):
        """
        All-null arrays retain their dtype in partial coords.

        Float is excluded because an unset dtype already defaults to float64.
        """
        dtype = np.dtype(dtype)
        coord = get_coord(data=np.full(3, "NaT", dtype=dtype))
        assert labels_unknown(coord)
        assert coord.dtype == dtype
        assert coord.values.dtype == dtype

    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    def test_all_null_floats_keep_their_width(self, dtype):
        """
        A recorded floating dtype is one the values actually have.

        NaN is a plain python float, so a narrower dtype has to be asked
        for by name; without that the coord reports float32 while its
        values report float64, and anything promoting against them, such
        as concatenation, takes the wrong one.
        """
        dtype = np.dtype(dtype)
        coord = get_coord(data=np.full(3, np.nan, dtype=dtype))
        assert labels_unknown(coord)
        assert coord.dtype == dtype
        assert coord.values.dtype == dtype

    def test_all_null_object_array_claims_no_dtype(self):
        """
        A dtype is only worth recording when the values can honor it.

        The null of an object array is NaN, so its values are floats;
        saying "object" would state a dtype which `values` contradicts.
        """
        coord = get_coord(data=np.array([None, None, None]))
        assert labels_unknown(coord)
        assert coord.values.dtype == np.dtype("float64")
        assert coord.dtype in (None, np.dtype("float64"))

    def test_given_dtype_beats_the_array(self):
        """A caller who names a dtype is not overruled by the values."""
        data = np.full(3, "NaT", dtype="datetime64[ns]")
        coord = get_coord(data=data, dtype="timedelta64[ns]")
        assert coord.dtype == np.dtype("timedelta64[ns]")

    def test_set_units_positionally(self, basic_non_coord):
        """Units are set the same way as on any other coord."""
        out = basic_non_coord.set_units("m")
        assert out.units == dc.get_quantity("m")
        assert labels_unknown(out)

    def test_update_limits_only_touches_metadata(self):
        """There are no values to limit, so the stored scalars survive."""
        coord = get_coord(shape=(4,), step=1.0, dtype="float64")
        out = coord.update_limits(units="m")
        assert out.units == dc.get_quantity("m")
        assert out.step == coord.step
        assert labels_unknown(out)

    def test_dimensionless_shape_survives_dump(self):
        """A partial coord keeps its shape when defaults are excluded."""
        coord = get_coord(shape=())
        dumped = coord.model_dump(exclude_defaults=True)
        rebuilt = get_coord(**dumped)
        assert rebuilt.shape == () and rebuilt == coord

    def test_empty_update_equal(self, basic_non_coord):
        """Empty update should produce an equal coord."""
        out = basic_non_coord.update()
        assert out == basic_non_coord

    def test_bad_select_raises(self, basic_non_coord):
        """If relative or not samples NonCoord raises."""
        match = "only by samples"
        with pytest.raises(CoordError, match=match):
            basic_non_coord.select((1, 2), relative=True)
        with pytest.raises(CoordError, match=match):
            basic_non_coord.select((1, 2), samples=False)

    def test_select_samples_tuple_and_slice(self, basic_non_coord):
        """Ensure selecting with samples using tuple or slice works."""
        out1, inds1 = basic_non_coord.select((1, 5), samples=True)
        out2, inds2 = basic_non_coord.select(slice(1, 5), samples=True)
        assert inds1 == inds2
        assert out1 == out2
        assert len(out1) == 4

    def test_select_array(self, basic_non_coord):
        """Ensure an array can be used for selections."""
        ar = np.array([1, 2, 4])
        out, _ = basic_non_coord.select(ar, samples=True)
        assert isinstance(out, basic_non_coord.__class__)
        assert len(out) == len(ar)

    def test_nan_float_dtype(self):
        """Ensure data are NaN and float dtype."""
        default = get_coord(shape=10)
        data = default.values
        assert np.all(pd.isnull(data))
        assert np.issubdtype(data.dtype, np.floating)

    def test_nat_datetime_dtype(self):
        """Ensure data are Nat and datetime dtype."""
        coord = get_coord(shape=10, dtype="datetime64[us]")
        data = coord.values
        assert np.all(pd.isnull(data))
        assert np.issubdtype(data.dtype, np.datetime64)

    def test_bad_order_params_raise(self, basic_non_coord):
        """Ensure non coordinates cannot be ordered by value."""
        match = "only by samples"
        with pytest.raises(CoordError, match=match):
            basic_non_coord.order((1, 2), relative=True)
        with pytest.raises(CoordError, match=match):
            basic_non_coord.order((1, 2), samples=False)

    def test_order_by_samples(self, basic_non_coord):
        """Ensure coord can be ordered by samples."""
        order = [0, 1]
        out, _ind = basic_non_coord.order(order, samples=True)
        assert len(order) == len(out)

    def test_to_summary(self, basic_non_coord):
        """Ensure we can convert non coord to summary."""
        summary = basic_non_coord.to_summary()
        assert isinstance(summary, CoordSummary)

    def test_equals_to_other_coord(self, basic_non_coord):
        """Non coord should not be equal to other coord of same length."""
        other = get_coord(data=np.arange(len(basic_non_coord)))
        assert other != basic_non_coord
        assert basic_non_coord != other

    def test_min_max(self, basic_non_coord):
        """Min and max should both be NaN."""
        v_min, v_max = basic_non_coord.min(), basic_non_coord.max()
        assert pd.isnull(v_max)
        assert pd.isnull(v_min)

    def test_sort(self, basic_non_coord):
        """Sort should do nothing."""
        out, ind = basic_non_coord.sort()
        assert out is basic_non_coord
        assert ind == slice(None)

    def test_get_coord_array_of_nan(self):
        """An array of NaN should return uncoord."""
        array = np.empty(10) * np.nan
        out = get_coord(data=array)
        assert labels_unknown(out)

    def test_start_stop(self):
        """Ensure start/stop/step are maintained in NonCoords."""
        coord = get_coord(shape=10, step=1)
        assert labels_unknown(coord)
        assert coord.step == 1
        # Test start/stop
        coord = get_coord(start=10, shape=10)
        assert labels_unknown(coord)
        assert coord.min() == 10
        assert len(coord) == 10

    def test_length_zero(self):
        """Ensure length 0 non coord is possible."""
        coord = get_coord(shape=0)
        assert coord.degenerate

    def test_uptype_with_data(self):
        """Ensure adding a data array converts to Coord Array."""
        coord = get_coord(shape=10)
        data = random_state.rand(10)
        out = coord.update(data=data)
        assert np.all(out.values == data)

    def test_uptype_with_step(self):
        """Ensure adding a step to existing length/start creates a range coord."""
        partial = get_coord(shape=10, start=0)
        expected = get_coord(start=0, stop=10, step=1)
        out = partial.update(step=1)
        assert out == expected

    def test_init_degen(self):
        """Ensure degen is inited by any sort of empty array."""
        arrays = [
            np.empty((0,), dtype=np.float64),
            np.empty((0,), dtype=np.int_),
            np.empty((0, 10), dtype="datetime64[ns]"),
        ]
        for ar in arrays:
            out = get_coord(data=ar)
            assert out.degenerate
            assert out.dtype == ar.dtype
            assert len(out) == 0

    def test_empty(self, degenerate_time_coord):
        """Ensure empty changes length"""
        empty = degenerate_time_coord.empty()
        assert len(empty) == 0

    def test_min_max_degen(self, degenerate_time_coord):
        """Ensure min/max are nullish."""
        assert pd.isnull(degenerate_time_coord.min())
        assert pd.isnull(degenerate_time_coord.max())

    def test_degenerate_with_step_from_array(self):
        """An evenly sampled coord should be possible empty."""
        ar = np.empty(0, dtype=int)
        coord = get_coord(data=ar, step=1)
        assert coord.step == 1
        assert coord.dtype == ar.dtype

    def test_properties_degenerate_from_coord_range(self, evenly_sampled_coord):
        """Test key properties for degenerate coord."""
        coord = evenly_sampled_coord.empty()
        assert not coord.evenly_sampled
        assert not coord.sorted
        assert not coord.reverse_sorted
        assert coord.degenerate

    def test_timedelta_nulls(self):
        """Ensure timedelta coordinate returns proper null values in array."""
        coord = get_coord(shape=(10,), dtype="timedelta64[s]")
        array = coord.values
        assert np.issubdtype(array.dtype, np.timedelta64)
        assert pd.isnull(array).all()

    def test_update_degenerate_datetime_to_coord_range(self, degenerate_time_coord):
        """Ensure updating partial with enough info creates coord range."""
        out = degenerate_time_coord.update(step=dc.to_timedelta64(10)).update(
            start=dc.to_datetime64("2020-10-01")
        )
        assert out.evenly_sampled

    def test_all_null_datetime_reduce_returns_nat(self):
        """All-null time reductions return NaT before calling reducer."""
        coord = get_coord(shape=(2,), dtype="datetime64[ns]")
        dtypes = []

        def func(data):
            data = np.asarray(data)
            dtypes.append(data.dtype)
            if np.issubdtype(data.dtype, np.datetime64):
                raise TypeError("datetime reduction unsupported")
            return 1.0

        out = coord.reduce_coord(func)

        assert len(out) == 1
        assert out.dtype == np.dtype("datetime64[ns]")
        assert pd.isnull(out.values[0])
        assert dtypes == []


class TestCoercion:
    """Some data types should support coercion in selecting (eg dates)."""

    def test_date_str(self, evenly_sampled_date_coord):
        """Ensure date strings get coerced."""
        drange = ("1970-01-01T00:00:01", 10)
        out, _indexer = evenly_sampled_date_coord.select(drange)
        assert isinstance(out, evenly_sampled_date_coord.__class__)
        assert out.dtype == evenly_sampled_date_coord.dtype

    def test_time_delta(self, evenly_sampled_time_delta_coord):
        """Ensure date strings get coerced."""
        coord = evenly_sampled_time_delta_coord
        drange = (10, 2_000)
        out, _indexer = coord.select(drange)
        assert isinstance(out, coord.__class__)
        assert out.dtype == coord.dtype


class TestPandasTimes:
    """Tests for coordinates built from pandas datetimes."""

    @pytest.fixture()
    def tz_index(self):
        """A timezone-aware index, 5 s apart."""
        start = "2018-03-28 02:00"
        return pd.date_range(start, periods=5, freq="5s", tz="Europe/Amsterdam")

    def test_tz_index_patch(self, tz_index):
        """A tz-aware index becomes an evenly sampled UTC datetime64 coord."""
        patch = dc.Patch(data=np.arange(5.0), coords={"time": tz_index}, dims=("time",))
        coord = patch.get_coord("time")
        expected = np.datetime64("2018-03-28T00:00:00") + np.arange(5) * ONE_SECOND * 5
        assert np.all(coord.values == expected)
        assert coord.step == ONE_SECOND * 5
        out = patch.select(time=(np.datetime64("2018-03-28T00:00:05"), None))
        assert out.shape == (4,)

    @pytest.mark.parametrize("container", [pd.Series, lambda index: index.array])
    def test_tz_series_and_array(self, tz_index, container):
        """A tz-aware Series or pandas array converts the same way."""
        with suppress_warnings(action="error"):
            coord = get_coord(data=container(tz_index))
        assert coord == get_coord(data=dc.to_datetime64(tz_index))
        assert coord.step == ONE_SECOND * 5

    def test_naive_index_unchanged(self, tz_index):
        """A tz-naive index gives the coordinate it always did."""
        naive = tz_index.tz_localize(None)
        assert get_coord(data=naive) == get_coord(data=naive.values)


class TestGetSampleCount:
    """Tests for getting the number of samples from a coordinate."""

    def test_uneven_raises(self, monotonic_float_coord):
        """Unevenly sampled counts should raise."""
        msg = "Coordinate is not evenly sampled"
        with pytest.raises(CoordError, match=msg):
            monotonic_float_coord.get_sample_count(10)

    def test_dt_lt_step(self, evenly_sampled_coord):
        """Ensure sample count is 1 when value < dt."""
        dt = evenly_sampled_coord.step * 0.1
        out = evenly_sampled_coord.get_sample_count(dt)
        assert out == 1

    def test_datetime(self, evenly_sampled_date_coord):
        """Ensure evenly sampled date coords work."""
        dt = evenly_sampled_date_coord.step
        out = evenly_sampled_date_coord.get_sample_count(12 * dt)
        assert out == 12

    def test_timedelta(self, evenly_sampled_time_delta_coord):
        """Ensure timedelta works."""
        dt = evenly_sampled_time_delta_coord.step
        out = evenly_sampled_time_delta_coord.get_sample_count(12 * dt)
        assert out == 12

    @pytest.mark.parametrize("sample", (0, 42))
    def test_samples(self, evenly_sampled_coord, sample):
        """Ensure value is returned when samples==True."""
        assert len(evenly_sampled_coord) >= sample
        out = evenly_sampled_coord.get_sample_count(sample, samples=True)
        assert out == sample

    def test_overask_raises(self, evenly_sampled_coord):
        """Asking for more samples than length of coordinate should raise."""
        max_len = len(evenly_sampled_coord)
        duration = evenly_sampled_coord.max() - evenly_sampled_coord.min()
        step = evenly_sampled_coord.step
        # test for using samples kwargWindow or step size is larger than
        msg = "results in a window larger than coordinate"
        with pytest.raises(ParameterError, match=msg):
            evenly_sampled_coord.get_sample_count(
                max_len + 2, samples=True, enforce_lt_coord=True
            )
        # test for using normal mode
        with pytest.raises(ParameterError, match=msg):
            evenly_sampled_coord.get_sample_count(
                duration + 2 * step, enforce_lt_coord=True
            )

    def test_non_int_raises_with_samples(self, evenly_sampled_coord):
        """Non integer values should raise when sample=True."""
        match = "must be integers"
        with pytest.raises(ParameterError, match=match):
            evenly_sampled_coord.get_sample_count(1.2, samples=True)
        with pytest.raises(ParameterError, match=match):
            evenly_sampled_coord.get_sample_count("bob", samples=True)

    def test_float_roundoff_doesnt_overcount(self):
        """Exact one-step float windows shouldn't round up to two samples."""
        coord = get_coord(
            start=np.float64(849.0999999998644),
            step=np.float64(0.09999999999990905),
            shape=500,
        )
        assert coord.get_sample_count(0.1) == 1
        assert coord.get_sample_count(0.2) == 2
        assert coord.get_sample_count(1.00000000005 * coord.step) == 2

    def test_negative_keeps_sign(self):
        """A negative value counts backward, not from the coordinate's end."""
        coord = get_coord(data=np.arange(10.0))
        out = [coord.get_sample_count(x) for x in (1.0, 2.5, -1.0, -2.5)]
        assert out == [1, 3, -1, -3]

    @pytest.mark.parametrize(
        "name",
        (
            "evenly_sampled_coord",
            "evenly_sampled_reversed_coord",
            "evenly_sampled_date_coord",
            "evenly_sampled_time_delta_coord",
        ),
    )
    def test_negative_mirrors_positive(self, request, name):
        """Negating a value negates its count."""
        coord = request.getfixturevalue(name)
        step = abs(coord.step)
        for value in (step, 3 * step, 10 * percent):
            assert coord.get_sample_count(-value) == -coord.get_sample_count(value)


class TestGetNextIndex:
    """Tests for finding the next index after a value."""

    relative_test_fixture_names: ClassVar = [
        "evenly_sampled_coord",
        "evenly_sampled_date_coord",
        "evenly_sampled_time_delta_coord",
        "monotonic_float_coord",
    ]

    @pytest.mark.parametrize(
        ("labels", "outside"),
        [
            (np.array([1.0, 2.5, 7.0]), np.array([0.0, 9.0])),
            (
                np.array(["2020", "2021", "2022"], dtype="M8[Y]"),
                np.array(["2019", "2030"], dtype="M8[Y]"),
            ),
        ],
    )
    def test_keeps_input(self, labels, outside):
        """Labels find their own indices, and clamping out-of-bounds values
        leaves the array passed in alone.
        """
        coord = get_coord(data=labels)
        assert np.array_equal(coord.get_next_index(coord.values), [0, 1, 2])
        before = outside.copy()
        out = coord.get_next_index(outside, allow_out_of_bounds=True)
        assert np.array_equal(out, [0, 2])
        assert np.array_equal(outside, before)

    def test_samples(self, evenly_sampled_coord):
        """Ensure samples argument allows samples to be passed in."""
        coord = evenly_sampled_coord
        assert coord.get_next_index(0, samples=True) == 0
        assert coord.get_next_index(-1.0, samples=True) == len(coord) - 1
        coord_len = len(coord)
        with pytest.raises(ValueError, match="is out of bounds"):
            coord.get_next_index(coord_len, samples=True)

    def test_samples_time(self, evenly_sampled_date_coord):
        """Ensure samples argument allows samples to be passed in."""
        coord = evenly_sampled_date_coord
        coord.get_next_index(0, samples=True)
        assert coord.get_next_index(0, samples=True) == 0
        assert coord.get_next_index(-1.0, samples=True) == len(coord) - 1

    def test_out_of_bounds_raises(self, evenly_sampled_coord):
        """Tests for out of bounds values raising exceptions."""
        msg = "is out of bounds"
        coord = evenly_sampled_coord
        step = coord.step
        max_value = coord.max()
        min_value = coord.min()
        # ensure out of bounds samples raises
        with pytest.raises(ValueError, match=msg):
            coord.get_next_index(len(coord) + 10, samples=True)
        with pytest.raises(ValueError, match=msg):
            coord.get_next_index(-len(coord) - 10, samples=True)
        # ensure out of bounds values raises
        with pytest.raises(ValueError, match=msg):
            coord.get_next_index(min_value - step)
        with pytest.raises(ValueError, match=msg):
            coord.get_next_index(max_value + step)

    def test_out_of_bounds_suppressed(self, evenly_sampled_coord):
        """Tests for out of bounds values computing actual indices."""
        coord = evenly_sampled_coord
        step = coord.step
        max_value = coord.max()
        min_value = coord.min()
        func = partial(coord.get_next_index, allow_out_of_bounds=True)
        # Samples mode: beyond end should compute actual index
        assert func(len(coord) + 10, samples=True) == len(coord) + 10
        # Samples mode: negative indices should compute actual index
        assert func(-len(coord) - 10, samples=True) == -len(coord) - 10
        # Absolute mode: below min should compute negative index
        below_min_idx = func(min_value - step)
        expected_below = int((min_value - step - min_value) / step)
        assert below_min_idx == expected_below  # Should be -1
        # Absolute mode: above max should compute index beyond end
        above_max_idx = func(max_value + step)
        expected_above = int((max_value + step - min_value) / step)
        assert above_max_idx == expected_above  # Should be len(coord)

    def test_string_coord_raises(self):
        """String coords stay out of positional semantics, sorted or not."""
        coord = get_coord(values=np.array(["a", "b", "c"]))
        assert coord.sorted
        with pytest.raises(CoordError, match="does not support indexing by value"):
            coord.get_next_index("b")

    def test_exact_values(self, evenly_sampled_coord):
        """Ensure using exact values contained in coord return index."""
        coord = evenly_sampled_coord
        for ind in [10, 1, 5]:
            assert coord.get_next_index(ind) == ind

    def test_between_values(self, evenly_sampled_coord):
        """Ensure values between coordinate values also work."""
        coord = evenly_sampled_coord
        val1, step = coord[1], coord.step
        ind1 = evenly_sampled_coord.get_next_index(val1 + step / 4)
        ind2 = evenly_sampled_coord.get_next_index(val1 + step * 3 / 4)
        assert ind1 == ind2 == 2

    def test_units(self, evenly_sampled_float_coord_with_units):
        """Ensure values with units work."""
        coord = evenly_sampled_float_coord_with_units
        val1 = get_quantity("m") * np.array([10, 20])
        val2 = val1.to(get_quantity("ft"))
        ind1 = coord.get_next_index(val1)
        ind2 = coord.get_next_index(val2)
        assert len(val1) == len(ind1)
        assert np.all(ind1 == ind2)

    def test_unit_array(self, evenly_sampled_float_coord_with_units):
        """Ensure an array of units returns inds of equal shape."""
        coord = evenly_sampled_float_coord_with_units.set_units("m")
        val1 = 10 * get_quantity("m")
        val2 = val1.to(get_quantity("ft"))
        ind1 = coord.get_next_index(val1)
        ind2 = coord.get_next_index(val2)
        assert ind1 == ind2

    def test_array_input(self, coord):
        """Get next coord should work with an array."""
        inds = np.array([1, 2, 3, 4])
        try:
            out1 = coord.get_next_index(inds, samples=True)
        except CoordError:
            pytest.skip(f"{coord} doesn't support get_next_index.")
        values = coord.values[inds]
        out2 = coord.get_next_index(values)
        assert np.all(out1 == inds) and np.all(out2 == out1)

    def test_out_of_bounds_array_range_coord(self, evenly_sampled_coord):
        """Ensure get index works with array that has out of bounds values."""
        coord = evenly_sampled_coord
        values = coord.values
        inputs = np.arange(3) + np.max(values)  # [99, 100, 101]
        out = coord.get_next_index(inputs, allow_out_of_bounds=True)
        # Should compute actual indices, not clamp to max
        assert np.allclose(out, [99, 100, 101])

    def test_non_sorted_coord_raises(self, random_coord):
        """Ensure a non-sorted coord raises."""
        msg = "Coords must be sorted"
        with pytest.raises(CoordError, match=msg):
            random_coord.get_next_index(10)

    @pytest.mark.parametrize("fixture_name", relative_test_fixture_names)
    def test_relative(self, request, fixture_name):
        """Ensure relative selects work."""
        coord = request.getfixturevalue(fixture_name)
        values = coord.values
        start_val, end_val = coord.min(), coord.max()
        test_index = 10
        val = values[test_index] - start_val
        # positive case
        pos_out = coord.get_next_index(val, relative=True)
        assert pos_out == test_index
        # negative case
        val = values[-test_index] - end_val
        neg_out = coord.get_next_index(val, relative=True)
        assert neg_out == len(coord) - test_index

    def test_array_coord_labels(self):
        """Each label of an array coord maps to its own index (#1240)."""
        values = np.array([0.0, 1.0, 3.0, 7.0])
        coord = get_coord(data=values)
        assert list(coord.get_next_index(values)) == [0, 1, 2, 3]

    @pytest.mark.parametrize(
        ("coord", "value"),
        [
            (get_coord(start=0.0, stop=1.0, step=0.25), np.nan),
            (get_coord(start=0, stop=10, step=1), np.array([np.nan, 5])),
            (get_coord(data=np.array([0.0, 0.3, 0.7, 2.0])), np.nan),
            (get_coord(start=_DAY, stop=_DAY + 10 * _SECOND, step=_SECOND), "NaT"),
        ],
    )
    def test_null_raises(self, coord, value):
        """A NaN or NaT has no index (#1707)."""
        with pytest.raises(ValueError, match="no index"):
            coord.get_next_index(value)

    def test_zero_step(self):
        """A coordinate with a zero step finds its one label (#1708)."""
        ints = get_coord(data=np.array([-2], dtype=np.int8), step=0)
        assert ints.get_next_index(-2) == 0
        assert list(ints.get_next_index([-2, -2])) == [0, 0]
        floats = get_coord(data=np.array([1.5]), step=0)
        assert floats.get_next_index(0, relative=True) == 0
        assert list(floats.get_next_index([1.5, 1.5])) == [0, 0]
        outside = floats.get_next_index([0.5, 2.5], allow_out_of_bounds=True)
        assert list(outside) == [0, 0]


class TestUpdate:
    """Tests for updating coordinates."""

    def test_update_changes_length(self, evenly_sampled_coord):
        """Ensure the length can be changed."""
        coord = evenly_sampled_coord
        step = coord.step
        start, stop = coord.values[0], coord.values[-1] + step
        new = coord.update(start=start, stop=stop + step * 10)
        assert len(new) == (len(coord) + 10)

    def test_update_data(self, coord):
        """Test updating data in the coordinate."""
        if coord.degenerate:
            return
        data = coord.values
        d_range = np.max(data) - np.min(data)
        new_data = data + d_range
        new_coord = coord.update(data=new_data)
        assert isinstance(new_coord, BaseCoord)
        assert all_close(new_coord.values, new_data)
        new_coord = coord.update(values=new_data)
        assert all_close(new_coord.values, new_data)

    def test_new_values_clears_shape(self, coord):
        """new(values=...) should rebuild from new values, not stale shape."""
        if coord.degenerate:
            return
        new_values = coord.values[:2]
        new_coord = coord.new(values=new_values)
        assert len(new_coord) == len(new_values)
        assert all_close(new_coord.values, new_values)


class TestAlignTo:
    """Tests for aligning two coords."""

    def test_perfect_overlap(self, evenly_sampled_coord):
        """Ensure nothing changes with perfect overlap."""
        c1, c2, s1, s2 = evenly_sampled_coord.align_to(evenly_sampled_coord)
        assert c1 == c2 == evenly_sampled_coord
        assert s1 == s2 == slice(None, None)

    def test_subset(self, evenly_sampled_coord):
        """Ensure a subset is properly aligned."""
        coord = evenly_sampled_coord
        sub, sub_slice = coord.select((0, 10), samples=True)
        c1, c2, s1, s2 = coord.align_to(sub)
        assert c1 == c2 == sub
        assert s1 == sub_slice
        assert s2 == slice(None)

    def test_intersection(self, evenly_sampled_coord):
        """Test for when two coords overlap but aren't contained in the other."""
        coord1 = evenly_sampled_coord
        mid_ind = len(coord1) // 2
        coord2 = coord1.update_limits(min=coord1.values[mid_ind])
        c1, c2, s1, s2 = coord1.align_to(coord2)
        assert c1 == c2
        values1 = coord1.values[s1]
        values2 = coord2.values[s2]
        assert np.all(values1 == values2)

    def test_overlap_in_two_precisions(self):
        """All shared labels are found, whichever coordinate has the coarser type."""
        labels = np.arange(20) * 0.1
        coord = get_coord(data=labels[:15])
        single = get_coord(data=labels[5:].astype("f4"))
        for first, second in ((coord, single), (single, coord)):
            assert len(first.align_to(second)[0]) == 10

    @pytest.mark.parametrize(
        "labels, other",
        [
            (np.array([25_000, 25_000.01, 25_000.02], "f4"), slice(1, 2)),
            (np.array([0, 1, 2, 2.999999, 3, 5]), [0, 1, 2, 4]),
        ],
    )
    def test_close_labels(self, labels, other):
        """Each label is matched to one, however close the next is."""
        first, second = get_coord(data=labels), get_coord(data=labels[other])
        for one, two in ((first, second), (second, first)):
            out1, out2, *_ = one.align_to(two)
            assert np.array_equal(out1.values, labels[other])
            assert np.array_equal(out2.values, labels[other])

    @pytest.mark.parametrize("off", [1, 0.01])
    def test_near_labels_are_others(self, off):
        """Labels just off are not shared, though others are."""
        labels = np.array([1_700_000_000, 1_700_000_010])
        first, second = (
            get_coord(data=labels),
            get_coord(data=labels + np.array([off, 0])),
        )
        out, *_ = first.align_to(second)
        assert out.values.tolist() == [1_700_000_010]

    def test_irregular_labels_computed_twice(self):
        """Labels in no regular step are matched all, though some differ a bit."""
        labels = 25_000 + np.cumsum(np.array([1.1, 2.3, 0.7, 1.9, 1.3] * 4))
        other = labels + np.arange(20) % 2 * 1e-10
        first, second = get_coord(data=labels), get_coord(data=other)
        assert first.step is None and first.approx_equal(second)
        assert len(first[:15].align_to(second[5:])[0]) == 10

    def test_no_overlap(self, evenly_sampled_coord):
        """Ensure no overlap returns empty coord."""
        coord1 = evenly_sampled_coord
        coord2 = evenly_sampled_coord.update_limits(min=coord1.max() + 10)
        c1, c2, s1, s2 = coord1.align_to(coord2)
        assert c1 == c2
        assert len(s1) == len(s2) == len(c1) == 0

    def test_non_coord_compatible(self, evenly_sampled_coord):
        """Ensure when non_coords are compatible original coords returned."""
        coord = evenly_sampled_coord
        non_coord = get_coord(data=1)
        c1, _c2, _s1, _s2 = coord.align_to(non_coord)
        assert c1 == coord
        c1, _c2, _s1, _s2 = non_coord.align_to(coord)
        assert c1 == non_coord

    def test_incompatible_non_coords(self, basic_non_coord):
        """Ensure 2 incompatible non coords raise when aligning."""
        first = basic_non_coord
        second = basic_non_coord.change_length(len(first) + 3)
        msg = "Non coordinates must be the same length"
        with pytest.raises(CoordError, match=msg):
            first.align_to(second)


class TestChangeLength:
    """Tests for changing length of coordinate."""

    def test_change_length_no_change(self, evenly_sampled_coord):
        """Ensure change_length works when no length change is needed."""
        new = evenly_sampled_coord.change_length(len(evenly_sampled_coord))
        assert new == evenly_sampled_coord

    def test_change_length_lengthen(self, evenly_sampled_float_coord_with_units):
        """Ensure the length can increase."""
        coord = evenly_sampled_float_coord_with_units
        current = len(coord)
        new = coord.change_length(current + 1)
        assert len(new) == current + 1

    def test_change_length_shorten(self, evenly_sampled_float_coord_with_units):
        """Ensure the length can increase."""
        coord = evenly_sampled_float_coord_with_units
        current = len(coord)
        new = coord.change_length(current - 1)
        assert len(new) == current - 1

    def test_change_length_tiny_step(self):
        """Length should be exact even when step is small enough to lose precision."""
        # Deriving the new stop from float arithmetic used to round back to
        # the original length (and trip an assert) for tiny steps.
        coord = get_coord(start=0.0, stop=1e-6, step=1e-9)
        for length in (len(coord) - 1, len(coord) + 5):
            assert len(coord.change_length(length)) == length

    def test_non_coord_change_length(self, basic_non_coord):
        """Ensure non coord can change length."""
        out = basic_non_coord.change_length(2 * len(basic_non_coord))
        assert len(out) == 2 * len(basic_non_coord)
        # The type shouldn't change.
        assert isinstance(out, basic_non_coord.__class__)

    def test_not_implemented_in_baseclass(self, evenly_sampled_coord):
        """Ensure Change coords is not implemented in base class."""
        coord = evenly_sampled_coord
        with pytest.raises(NotImplementedError):
            _CoordModel.change_length(coord, 10)

    @pytest.mark.parametrize("length", [-1, -10])
    def test_negative_length_raises(
        self, evenly_sampled_coord, basic_non_coord, length
    ):
        """Ensure a negative length is rejected rather than making a bad coord."""
        for coord in (evenly_sampled_coord, basic_non_coord):
            with pytest.raises(ParameterError, match="non-negative"):
                coord.change_length(length)

    # A float, a string and a bool: the three kinds of thing which are not
    # an integer length (bool is the one the check has a clause for).
    @pytest.mark.parametrize("length", [2.5, "3", True])
    def test_non_integer_length_raises(
        self, evenly_sampled_coord, basic_non_coord, length
    ):
        """Ensure non integer lengths are rejected."""
        for coord in (evenly_sampled_coord, basic_non_coord):
            with pytest.raises(ParameterError, match="integer length"):
                coord.change_length(length)

    def test_zero_length(self, evenly_sampled_coord, basic_non_coord):
        """Ensure a length of zero produces an empty coord."""
        for coord in (evenly_sampled_coord, basic_non_coord):
            assert len(coord.change_length(0)) == 0

    def test_zero_length_keeps_metadata(self, evenly_sampled_float_coord_with_units):
        """Ensure an emptied coord keeps its units, step and dtype."""
        coord = evenly_sampled_float_coord_with_units
        out = coord.change_length(0)
        assert len(out) == 0
        assert out.units == coord.units
        assert out.step == coord.step
        assert out.dtype == coord.dtype


class TestIssues:
    """Tests for special issues related to coords."""

    @pytest.fixture(scope="class")
    def awkward_off_by_one(self):
        """Awkward array like one found in the wild which causes snap issues."""
        # Awkward, but this is a simplification of a time array found in the wild.
        # Unfortunately, these arrays have to be this large to trigger the off
        # by one error we are testing.
        dt1 = np.timedelta64(131457, "ns")
        dt2 = np.timedelta64(131456, "ns")

        t1 = dc.to_datetime64("2023-01-01T00:12:13.232123222")
        ar1 = t1 + np.arange(26926) * dt1

        t2 = t1.max() + 2.232323 * dt1
        ar2 = t2 + np.arange(45642 - len(ar1)) * dt2

        array = np.concatenate([ar1, ar2], axis=0)
        coord = dc.core.get_coord(data=array)
        return coord

    def test_event_1_gives_coord_range(self, event_patch_1):
        """Ensure patch1 gives the coord range."""
        time_vals = event_patch_1.coords.get_array("time")
        coord = get_coord(data=time_vals)
        assert coord.evenly_sampled

    def test_len_1_list(self):
        """A len 1 list should work as input to get_coords."""
        coord = get_coord(data=[0])
        assert isinstance(coord, BaseCoord)
        assert len(coord) == 1

    def test_squeezed_single_sample(self):
        """An exact read takes a squeezed array as one sample, not as none."""
        for data in (np.datetime64("2020-01-01"), np.asarray(np.float64(1.0))):
            assert get_coord(data=data, snap=False).shape == (1,)
        # a snapped read still makes the dimensionless coordinate it always has
        assert get_coord(data=np.asarray(np.float64(1.0))).shape == ()

    def test_update_degenerate_from_attrs(self, degenerate_time_coord):
        """Ensure updating dt on degenerate time coord doesn't fail."""
        # before this would cause infinite recursion.
        out = degenerate_time_coord.empty().update(step=10)
        assert isinstance(out, BaseCoord)
        assert len(out) == 0

    def test_snap_awkward(self, awkward_off_by_one):
        """Ensure off by one error don't occur with snap."""
        out = awkward_off_by_one.snap()
        assert out.shape == awkward_off_by_one.shape

    def test_dtype_start_int_others_float(self):
        """
        Ensure the correct dtype is given when the start value is an int
        but the other values are not.
        """
        coord = get_coord(
            start=0,
            step=1.1,
            stop=11.2,
            units="m",
        )
        assert np.issubdtype(coord.dtype, np.floating)

    def test_array_units_preserved(self):
        """Ensure the units attached to an array are preserved."""
        ft = dc.get_quantity("ft")
        array = np.array([1, 2, 3])
        out = get_coord(data=array * ft)
        assert dc.get_quantity(out.units) == ft

    def test_2d_date_time(self, evenly_sampled_date_coord):
        """Ensure get_coord can handle a 2D datetime64 coord."""
        dates = evenly_sampled_date_coord.values
        data = np.stack([dates, dates], axis=-1)
        coord = get_coord(data=data)
        assert isinstance(coord, BaseNumericCoord)

    @pytest.mark.parametrize("dtype", ["m8[us]", "M8[us]"])
    def test_big_endian_labels_holding_nat_bytes(self, dtype):
        """
        Big-endian time labels whose bytes, read natively, are NaT (128 in
        their unit) read as the same labels in native order do (#1646).
        """
        native = (np.arange(5) * 64).astype(dtype)
        out = get_coord(data=native.astype(f">{dtype}"))
        assert np.array_equal(out.values, native)
        assert out.step == get_coord(data=native).step
        repeated = np.array([128, 128]).astype(f">{dtype}")
        assert np.array_equal(get_coord(data=repeated).values, repeated)


class TestStringCoords:
    """Tests for string-backed coordinates."""

    def test_get_coord_returns_string_coord(self, string_coord):
        """String arrays should create a coordinate of text, which globs select."""
        assert string_coord.dtype.kind == "U"
        assert string_coord.select("g*")[0].values.tolist() == ["gamma"]

    def test_exact_value_select(self, string_coord):
        """Exact scalar selection should return one value."""
        out, indexer = string_coord.select("beta")
        assert np.array_equal(out.values, np.array(["beta"]))
        assert np.array_equal(indexer, np.array([False, True, False, False]))

    @pytest.mark.parametrize("pattern", ("a*", re.compile("^a")))
    def test_pattern_select_2d(self, pattern):
        """Globs and regexes match each label of a 2D coordinate."""
        coord = get_coord(data=np.array([["ab", "b"], ["c", "ad"]]))
        out, indexer = coord.select(pattern)
        assert out.values.tolist() == ["ab", "ad"]
        assert np.array_equal(indexer, np.array([[True, False], [False, True]]))

    @pytest.mark.parametrize("pattern", ("a*", re.compile("^a")))
    def test_pattern_select_empty(self, pattern):
        """A pattern on a coordinate with no labels selects nothing."""
        coord = get_coord(data=np.empty((2, 0), dtype="U4"))
        out, indexer = coord.select(pattern)
        assert not out.size and indexer.shape == (2, 0)

    def test_exact_value_select_does_not_truncate_probe(self, string_coord):
        """Longer string probes should not be truncated to the coord dtype."""
        out, indexer = string_coord.select("alphabet")
        assert out.dtype.kind == "U"
        assert out.values.size == 0
        assert np.array_equal(indexer, np.array([False, False, False, False]))

    def test_array_select(self, string_coord):
        """Array selection should filter by exact label matches."""
        out, indexer = string_coord.select(np.array(["alpha", "delta"]))
        assert np.array_equal(out.values, np.array(["alpha", "delta"]))
        assert np.array_equal(indexer, np.array([True, False, False, True]))

    def test_array_select_does_not_truncate_probe_values(self, string_coord):
        """Array probes should preserve longer strings instead of truncating."""
        out, indexer = string_coord.select(np.array(["alphabet", "deltaforce"]))
        assert out.values.size == 0
        assert np.array_equal(indexer, np.array([False, False, False, False]))

    def test_boolean_mask_select(self, string_coord):
        """Boolean masks should preserve the mask indexer for string coords."""
        mask = np.array([True, False, True, False])
        out, indexer = string_coord.select(mask)
        assert np.array_equal(out.values, np.array(["alpha", "gamma"]))
        assert np.array_equal(indexer, mask)

    def test_wildcard_select_asterisk(self, string_coord):
        """Wildcard selectors should match labels using shell semantics."""
        out, indexer = string_coord.select("a*")
        assert np.array_equal(out.values, np.array(["alpha"]))
        assert np.array_equal(indexer, np.array([True, False, False, False]))

    def test_wildcard_select_question_mark(self):
        """Question-mark wildcards should only match one character."""
        coord = get_coord(data=np.array(["ch_1", "ch_2", "ch_10", "xx_1"]))
        out, indexer = coord.select("ch_?")
        assert np.array_equal(out.values, np.array(["ch_1", "ch_2"]))
        assert isinstance(indexer, np.ndarray)
        assert np.array_equal(indexer, np.array([True, True, False, False]))

    def test_wildcard_select_character_class(self):
        """
        A class picks the characters it holds, negated with a caret.

        Selection read fnmatch here and SQLite everywhere else, so a class
        was spelled one way on a coordinate and the other on a spool.
        """
        coord = get_coord(data=np.array(["ch_1", "ch_2", "ch_3"]))
        out, _ = coord.select("ch_[12]")
        assert np.array_equal(out.values, np.array(["ch_1", "ch_2"]))
        out, _ = coord.select("ch_[^12]")
        assert np.array_equal(out.values, np.array(["ch_3"]))

    def test_wildcard_select_no_match_returns_empty(self, string_coord):
        """Wildcard selectors with no matches should return an empty coord."""
        out, indexer = string_coord.select("z*")
        assert out.dtype.kind == "U"
        assert out.values.size == 0
        assert np.array_equal(indexer, np.array([False, False, False, False]))

    def test_regex_select(self):
        """Compiled regex selectors should match string coordinates explicitly."""
        coord = get_coord(data=np.array(["ch_1", "ch_2", "ch_10", "xx_1"]))
        out, indexer = coord.select(re.compile(r"^ch_\d+$"))
        assert np.array_equal(out.values, np.array(["ch_1", "ch_2", "ch_10"]))
        assert np.array_equal(indexer, np.array([True, True, True, False]))

    def test_none_select_is_noop(self, string_coord):
        """None selection should behave like an unspecified filter."""
        out, indexer = string_coord.select(None)
        assert out is string_coord
        assert indexer == slice(None)

    @pytest.mark.parametrize("value", [..., (None, None), (None, ...), slice(None)])
    def test_open_range_is_noop(self, string_coord, value):
        """A range open at both ends keeps every label."""
        out, indexer = string_coord.select(value)
        assert out is string_coord
        assert indexer == slice(None)

    @pytest.mark.parametrize("value", [("alpha", "beta"), (1, None), slice("a", None)])
    def test_range_raises(self, string_coord, value):
        """A bounded range says what to pass instead."""
        with pytest.raises(CoordError, match=r"range selection\. Pass a label"):
            string_coord.select(value)

    @pytest.mark.parametrize(
        "value",
        [
            *(1, 1.5, np.datetime64(1, "s"), np.array([0, 1])),
            *(np.array([1], object), np.array(["alpha", 2.0], object)),
            *({1}, {"alpha", 1}, frozenset([2.0, "beta"])),
        ],
        ids=lambda x: type(x).__name__,  # a set has no order to name it by
    )
    def test_number_raises(self, string_coord, value):
        """A number equals no label, so it raises rather than select nothing."""
        with pytest.raises(CoordError, match=r"selection by number\. Pass a label"):
            string_coord.select(value)

    @pytest.mark.parametrize("kind", [set, frozenset])
    def test_set_select(self, string_coord, kind):
        """A set of labels selects as a list of them does."""
        for labels in (["alpha", "delta", "none"], ["none"], []):
            out, indexer = string_coord.select(kind(labels))
            expected, wanted = string_coord.select(labels)
            assert out == expected and np.array_equal(indexer, wanted)

    @pytest.mark.parametrize("kind", [list, set, np.array])
    def test_select_any_pattern(self, kind):
        """Items select the labels they match, and the one they equal."""
        coord = get_coord(data=np.array(["AB1", "AB2", "CD1", "[x"]))
        for items, expected in (
            (["AB*"], ["AB1", "AB2"]),
            (["CD?", "AB2"], ["AB2", "CD1"]),
            (["[x", "Z*"], ["[x"]),
            (["AB[!1]"], ["AB2"]),
            (["AB", "Z*"], []),
        ):
            assert coord.select(kind(items))[0].values.tolist() == expected

    def test_variable_width_array(self, string_coord):
        """An array of variable-width text may hold patterns, matched or not."""
        for items, expected in ((["beta", "Z*"], ["beta"]), (["g*"], ["gamma"])):
            array = np.array(items, dtype="T")
            assert string_coord.select(array)[0].values.tolist() == expected

    def test_pattern_matches_once(self):
        """The labels a pattern finds are not patterns themselves."""
        coord = get_coord(data=np.array(["A*", "AB"]))
        for selector in ("A[*]", re.compile(r"\*"), ["A[*]"]):
            assert coord.select(selector)[0].values.tolist() == ["A*"]

    @pytest.mark.parametrize("dtype", [float, object])
    def test_empty_array_selects_nothing(self, string_coord, dtype):
        """An empty array of labels, whatever its dtype, selects no label."""
        assert not string_coord.select(np.array([], dtype))[0].size

    def test_object_array_of_labels(self, string_coord):
        """Labels held as objects select, and a missing one selects nothing."""
        labels = np.array(["beta", None, np.nan], object)
        assert string_coord.select(labels)[0].values.tolist() == ["beta"]
        positions = np.array([1])
        out, _ = string_coord.select(positions, samples=True)
        assert out.values.tolist() == ["beta"]

    def test_sample_select(self, string_coord):
        """Sample-based selection should still work."""
        out, indexer = string_coord.select(np.array([1, 3]), samples=True)
        assert np.array_equal(out.values, np.array(["beta", "delta"]))
        assert np.array_equal(indexer, np.array([False, True, False, True]))

    @pytest.mark.parametrize("ends", [(None, None, 2), (None, None, -1), (3, 0, -2)])
    def test_stepped_samples(self, string_coord, ends):
        """A slice of positions may have a step, also a backward one."""
        out, indexer = string_coord.select(slice(*ends), samples=True)
        assert np.array_equal(out.values, string_coord.values[slice(*ends)])
        assert np.array_equal(string_coord.values[indexer], out.values)

    def test_sort(self):
        """String coords should sort lexicographically."""
        coord = get_coord(data=np.array(["gamma", "alpha", "delta"]))
        out, inds = coord.sort()
        assert np.array_equal(out.values, np.array(["alpha", "delta", "gamma"]))
        assert np.array_equal(inds, np.array([1, 2, 0]))
        assert out.sorted
        assert not out.reverse_sorted

    def test_reverse_sort(self):
        """Reverse sorting should flip the index order."""
        coord = get_coord(data=np.array(["gamma", "alpha", "delta"]))
        out, inds = coord.sort(reverse=True)
        assert np.array_equal(out.values, np.array(["gamma", "delta", "alpha"]))
        assert np.array_equal(inds, np.array([0, 2, 1]))
        assert not out.sorted
        assert out.reverse_sorted

    def test_range_selection_raises(self, string_coord):
        """Range semantics are intentionally unsupported."""
        with pytest.raises(CoordError, match="range selection"):
            string_coord.select(("alpha", "gamma"))

    def test_relative_selection_raises(self, string_coord):
        """Relative selection is numeric-only."""
        with pytest.raises(CoordError, match="relative selection"):
            string_coord.select("alpha", relative=True)

    def test_units_raise(self, string_coord):
        """String coords do not support units."""
        with pytest.raises(CoordError, match="unit conversion"):
            string_coord.set_units("m")

    def test_get_coord_with_units_raises(self):
        """Constructing string coords with units should be rejected explicitly."""
        with pytest.raises(CoordError, match="unit conversion"):
            get_coord(data=np.array(["alpha", "beta"]), units="m")

    def test_get_coord_with_step_raises(self):
        """Constructing string coords with a step should be rejected explicitly."""
        with pytest.raises(CoordError, match="range operations"):
            get_coord(data=np.array(["alpha", "beta"]), step=1)

    def test_convert_units_none_is_noop(self, string_coord):
        """No-op unit conversions should return the same coord."""
        assert string_coord.convert_units(None) is string_coord

    def test_direct_validation_leaves_array_input_to_pydantic(self):
        """An input which is not a mapping is refused by pydantic, not the coord."""
        data = np.array(["alpha", "beta"])
        with pytest.raises(ValidationError, match="valid dictionary or instance"):
            CoordString.model_validate(data)

    def test_direct_validation_normalizes_bytes_to_unicode(self):
        """Validation should decode byte arrays into unicode arrays."""
        out = CoordString(values=np.array([b"alpha", b"beta"]))
        assert out.dtype.kind == "U" and out.shape == (2,)
        assert np.array_equal(out.values, np.array(["alpha", "beta"]))

    def test_direct_validation_rejects_non_string_data(self):
        """The validator should reject non-string arrays."""
        with pytest.raises(ValidationError, match="string-like data"):
            CoordString(values=np.array([1, 2, 3]))

    def test_select_slice_in_samples_mode(self, string_coord):
        """Sample selections should still allow slice indexers."""
        out, indexer = string_coord.select(slice(1, 3), samples=True)
        assert np.array_equal(out.values, np.array(["beta", "gamma"]))
        assert indexer == slice(1, 3)

    def test_getitem_scalar_returns_scalar(self, string_coord):
        """Scalar indexing should return the scalar label."""
        assert string_coord[1] == "beta"

    def test_update_limits_noop(self, string_coord):
        """Empty limit updates should leave the coord unchanged."""
        assert string_coord.update_limits() is string_coord

    def test_update_limits_raises(self, string_coord):
        """Numeric limit updates are unsupported."""
        with pytest.raises(CoordError, match="limit updates"):
            string_coord.update_limits(min="alpha")

    def test_update_limits_allows_data_kwarg(self, string_coord):
        """A sole data kwarg should remain a no-op for API compatibility."""
        assert string_coord.update_limits(data=string_coord.values) is string_coord

    @pytest.mark.parametrize("null", [np.nan, ...])
    def test_null_label_bound_is_open(self, string_coord, null):
        """A null slice bound leaves that end of a label selection open."""
        coords = {"channel": string_coord, "time": np.arange(3)}
        patch = dc.Patch(data=np.zeros((4, 3)), dims=("channel", "time"), coords=coords)
        head = patch.sel(channel=slice(null, "beta"))
        assert head.get_array("channel").tolist() == ["alpha", "beta"]
        tail = patch.sel(channel=slice("beta", null))
        assert tail == patch.sel(channel=slice("beta", None))

    def test_get_compatible_value_scalar_returns_scalar(self, string_coord):
        """
        Scalar selectors should cast to the coord dtype.

        An engine test: public selections hand this hook text unchanged
        or arrays, so no public call shows how it treats a scalar.
        """
        assert string_coord._get_compatible_value("alpha") == "alpha"

    def test_relative_order_raises(self, string_coord):
        """Relative ordering should fail for string coords."""
        with pytest.raises(CoordError, match="relative selection"):
            string_coord.order(np.array(["alpha"]), relative=True)

    def test_string_summary_is_lossy(self, string_coord):
        """String coordinates should produce lossy summaries."""
        out = string_coord.to_summary(dims=("channel",))
        assert isinstance(out, CoordSummary)
        assert out.min == "alpha"
        assert out.max == "gamma"
        assert out.step is None
        assert not out.is_range_like
        assert out.dims == ("channel",)

    def test_empty_string_coord(self):
        """Empty string arrays should preserve their string coord type."""
        out = get_coord(data=np.array([], dtype="U8"))
        assert out.dtype.kind == "U"
        assert len(out) == 0

    def test_empty_bytes_string_coord_normalizes_to_unicode(self):
        """Empty byte-backed string arrays should still become string coords."""
        out = get_coord(data=np.array([], dtype="S3"))
        assert len(out) == 0
        assert out.dtype.kind == "U"

    def test_bytes_string_coord_normalizes_to_unicode(self):
        """Byte-backed string coords should decode to unicode internally."""
        out = get_coord(data=np.array([b"alpha", b"beta"], dtype="S5"))
        assert out.dtype.kind == "U"
        assert np.array_equal(out.values, np.array(["alpha", "beta"]))

    def test_mixed_str_bytes_object_array_normalizes(self):
        """Mixed str/bytes object arrays should normalize to unicode strings."""
        coord = get_coord(data=np.array(["gamma", b"alpha", "delta"], dtype=object))
        assert coord.dtype.kind == "U"
        assert coord.min() == "alpha"
        assert coord.max() == "gamma"
        out, inds = coord.sort()
        assert np.array_equal(out.values, np.array(["alpha", "delta", "gamma"]))
        assert np.array_equal(inds, np.array([1, 2, 0]))
        assert out.sorted

    def test_single_value_string_coord_sorted_flags(self):
        """Single-value string coords should report stable sort flags."""
        out = get_coord(data=np.array(["alpha"]))
        assert out.sorted
        assert not out.reverse_sorted

    def test_multidimensional_string_summary(self):
        """Lexicographic min/max should flatten multi-dimensional string coords."""
        coord = get_coord(data=np.array([["gamma", "beta"], ["delta", "alpha"]]))
        assert coord.min() == "alpha"
        assert coord.max() == "gamma"

    def test_coord_range_raises(self, string_coord):
        """String coords should explicitly reject range calculations."""
        with pytest.raises(CoordError, match="range operations"):
            string_coord.coord_range()


class TestStringCoordUtilities:
    """Tests for helper functions used by string coords."""

    def test_get_coord_handles_monotonic_non_subtractable_objects(self):
        """Monotonic object arrays without subtraction should fall back cleanly."""

        class OrderedOnly:
            def __init__(self, value):
                self.value = value

            def __gt__(self, other):
                return self.value > other.value

            def __lt__(self, other):
                return self.value < other.value

        data = np.array(
            [OrderedOnly(1), OrderedOnly(2), OrderedOnly(3)],
            dtype=object,
        )
        out = get_coord(data=data)
        assert isinstance(out, BaseNumericCoord)

    def test_detect_string_like_array(self):
        """The helper should recognize string arrays only."""
        assert _is_text_coercible_array(np.array(["a", "b"]))
        assert _is_text_coercible_array(np.array([b"a", b"b"], dtype="S"))
        assert _is_text_coercible_array(np.array(["a", "b"], dtype=object))
        assert not _is_text_coercible_array(np.array([1, 2, 3]))

    def test_detect_string_like_array_edge_cases(self):
        """String detection should reject non-array and empty object cases."""
        assert not _is_text_coercible_array(["a", "b"])
        assert not _is_text_coercible_array(np.array([], dtype=object))

    def test_detect_string_like_array_rejects_mixed_object_values(self):
        """Mixed object arrays must not be treated as string coordinates."""
        data = np.array([*(str(i) for i in range(20)), 21], dtype=object)
        assert not _is_text_coercible_array(data)

    def test_coerce_text_array_decodes_bytes(self):
        """The coercion helper should decode bytes to unicode strings."""
        out = _coerce_text_array(np.array([b"a", b"bb"], dtype="S2"))
        assert out.dtype.kind == "U"
        assert np.array_equal(out, np.array(["a", "bb"]))

    @pytest.mark.parametrize("dtype", ["<U9", ">U2", ">U9", "S9", object])
    def test_equal_however_stored(self, dtype):
        """Equal labels are one coordinate, however wide or ordered their bytes."""
        labels = np.array([["AR", "BZ"], ["C", ""]])
        coord, other = get_coord(data=labels), get_coord(data=labels.astype(dtype))
        assert other == coord and other.data_id == coord.data_id
        assert other.dtype == coord.dtype == labels.dtype
        assert other.values.tolist() == labels.tolist()

    @pytest.mark.parametrize("label", ["AR\0", b"AR\0"])
    def test_null_padded_objects(self, label):
        """Labels padded with nulls, as in some files, are the labels alone."""
        coord = get_coord(data=np.array([label, "BZ"], dtype=object))
        expected = get_coord(data=np.array(["AR", "BZ"]))
        assert coord == expected
        assert coord.data_id == coord.new().data_id == expected.data_id

    def test_equal_once_selected(self):
        """Labels left of longer ones are those labels, as is none of any."""
        coord = get_coord(data=np.array(["AR", "BZ", "LONG"]))
        for out, expected in (
            (coord[:2], ["AR", "BZ"]),
            (coord.select(["AR", "BZ"])[0], ["AR", "BZ"]),
            (coord.select("none")[0], np.array([], dtype=str)),
        ):
            expected = get_coord(data=np.array(expected))
            assert out == expected and out.data_id == expected.data_id

    def test_natural_width_is_not_copied(self):
        """Labels stored as wide as the longest are held as they are."""
        labels = np.array(["AR", "BZ"])
        assert np.shares_memory(get_coord(data=labels).values, labels)

    def test_get_coord_rejects_mixed_object_string_arrays(self):
        """Mixed object arrays should stay generic arrays, not text."""
        data = np.array([*(str(i) for i in range(20)), 21], dtype=object)
        out = get_coord(data=data)
        assert out.dtype == object


class TestObjectLabels:
    """Object labels: text with a missing value, or values of mixed types."""

    @pytest.fixture(scope="class")
    def stations(self):
        """A patch whose station names, one missing, ride on time."""
        names = pd.Series(["b", None, "a", "c"]).to_numpy()
        coords = {"time": np.arange(4.0), "station": ("time", names)}
        return dc.Patch(data=np.zeros(4), coords=coords, dims=("time",))

    @pytest.mark.parametrize("key", [slice(0, 2), slice(1, 4), [0, 2], [3, 1]])
    def test_part_keeps_labels(self, key):
        """A part of object labels holds them as they are, never as a grid."""
        labels = np.array(["b", None, "a", "c"], dtype=object)
        out = get_coord(data=labels)[key]
        assert out.values.tolist() == labels[key].tolist()
        numbers = get_coord(data=np.array([1, "a", 2.5, 4], dtype=object))[[0, 2]]
        assert [type(x) for x in numbers.values] == [int, float]
        assert not numbers.evenly_sampled

    def test_patch_selects(self, stations):
        """A patch selects and indexes along the dimension the labels ride."""
        selected = stations.select(time=(0.0, 1.0)).coords.get_array("station")
        assert selected[0] == "b" and pd.isna(selected[1])
        taken = stations.isel(time=[0, 2]).coords.get_array("station")
        assert taken.tolist() == ["b", "a"]

    def test_bounds_skip_missing(self, stations):
        """Min and max skip missing labels, and the patch prints and lists."""
        station = stations.get_coord("station")
        assert (station.min(), station.max()) == ("a", "c")
        assert "station" in str(stations)
        assert len(dc.spool([stations]).get_contents()) == 1
        missing = get_coord(data=np.array([None, np.nan], dtype=object))
        assert pd.isna(missing.min()) and "min" not in str(missing)

    def test_unordered_labels_state_no_bounds(self):
        """
        Labels which do not order state no bounds when printed or listed,
        though min itself raises, as comparing them does.
        """
        coord = get_coord(data=np.array([1, "a"], dtype=object))
        with pytest.raises(TypeError):
            coord.min()
        assert "min" not in str(coord)
        assert pd.isna(coord.to_summary().min)
        coords = {"time": np.arange(2.0), "x": ("time", coord.values)}
        patch = dc.Patch(data=np.zeros(2), coords=coords, dims=("time",))
        assert "x" in str(patch)
        assert len(dc.spool([patch]).get_contents()) == 1

    def test_runs_state_their_bounds(self):
        """
        Each run of object labels states its bounds, missing labels skipped,
        or none where its labels do not order or are all missing.
        """
        labels = (["b", None], [1, "a"], [None, np.nan])
        runs = tuple(np.array(x, dtype=object) for x in labels)
        first, *others = get_coord(runs=runs).to_summary().runs
        assert (first.min, first.max) == ("b", "b")
        assert all(pd.isna(x.min) and pd.isna(x.max) for x in others)


class TestDimensionalityErrors:
    """
    Operations that only support 1D coordinates should raise CoordError on
    multi-dim input rather than a bare AssertionError (which is also stripped
    under `python -O`).
    """

    @pytest.fixture(scope="class")
    def coord_2d(self):
        """A simple 2D (non-dimensional) coordinate."""
        return get_coord(values=np.arange(12).reshape(3, 4))

    @pytest.fixture(scope="class")
    def partial_2d(self):
        """A 2D partial coordinate."""
        coord = get_coord(start=0, step=1, shape=(2, 3))
        assert labels_unknown(coord) and coord.ndim == 2
        return coord

    def test_select_sample_array_2d_raises(self, coord_2d):
        """Selecting with a sample array requires a 1D coord."""
        with pytest.raises(CoordError, match="1D coords"):
            coord_2d.select(np.array([0, 1]), samples=True)

    def test_select_sample_array_0d_raises(self):
        """A rank-0 coord must also be rejected, not just >1D."""
        coord_0d = _blank_coord(shape=())
        assert coord_0d.ndim == 0
        with pytest.raises(CoordError, match="1D coords"):
            coord_0d.select(np.array([0, 1]), samples=True)

    @pytest.mark.parametrize("step", (None, 0.5))
    def test_snap_2d_raises(self, coord_2d, step):
        """Snap requires a 1D coord, with or without a step."""
        with pytest.raises(CoordError, match="1D coords"):
            coord_2d.snap(step=step)

    def test_get_sample_count_2d_raises(self, coord_2d):
        """get_sample_count requires a 1D coord."""
        with pytest.raises(CoordError, match="1D coords"):
            coord_2d.get_sample_count(2)

    def test_align_to_2d_raises(self, coord_2d):
        """align_to requires 1D coords."""
        other = get_coord(values=np.arange(6).reshape(2, 3))
        with pytest.raises(CoordError, match="1D coords"):
            coord_2d.align_to(other)

    def test_change_length_2d_partial_raises(self, partial_2d):
        """change_length requires a 1D coord."""
        with pytest.raises(CoordError, match="1D coords"):
            partial_2d.change_length(5)

    def test_range_metadata_with_2d_shape_is_partial(self):
        """Range metadata with a 2D shape never builds an evenly sampled coord."""
        # A numeric coord's shape comes from its runs, so an evenly sampled
        # coord is 1D by construction; the multidimensional case can only be
        # a partial coordinate.
        coord = get_coord(start=0, step=1, shape=(2, 3))
        assert labels_unknown(coord)
        assert coord.shape == (2, 3)


class TestUnitNoOps:
    """A coord asked for the units it already has hands itself back."""

    def test_no_op_on_every_coord_class(self, coord):
        """Setting or converting to the units already carried changes nothing."""
        with_units = coord.set_units("m") if coord.units is None else coord
        assert with_units.convert_units(with_units.units) is with_units
        assert with_units.set_units(with_units.units) is with_units

    def test_every_coord_class_implements_the_hook(self):
        """
        `_convert_units` is concrete, so nothing else would notice.

        It is concrete to keep a subclass written against the older API,
        where `convert_units` was the abstract method, instantiable. That
        costs the abstract check which would have caught a coord class
        shipping without a conversion, so this asks the question instead.

        An engine test: the hook is the interface coordinate classes
        implement, and no public call enumerates the classes.
        """

        def _subclasses(cls):
            for sub in cls.__subclasses__():
                yield sub
                yield from _subclasses(sub)

        missing = [
            sub.__name__
            for sub in _subclasses(_CoordModel)
            if sub._convert_units is _CoordModel._convert_units
        ]
        assert not missing

    def test_the_hook_says_so_when_it_is_not_implemented(self, evenly_sampled_coord):
        """
        A class which did not implement it gets an error naming itself.

        An engine test: every DASCore class implements the hook, so only
        calling the base one shows its error.
        """
        with pytest.raises(NotImplementedError, match="unit conversion"):
            _CoordModel._convert_units(evenly_sampled_coord, "m")


class TestIndexCoordinate:
    """The coordinate-level positional API remains usable independently."""

    @pytest.mark.parametrize("operation", ["index", "getitem"])
    @pytest.mark.parametrize("indices", [[2, 0, 3, 1], [1, 1, 0, 2]])
    def test_reordered_array_selection(self, operation, indices):
        """Reordering or repeating labels must not imply monotonic search order."""
        coord = NumericCoord.from_labels(np.array([0.0, 1.0, 3.0, 6.0]), units="m")
        indices = np.array(indices)
        out = coord.index(indices) if operation == "index" else coord[indices]
        np.testing.assert_array_equal(out.values, coord.values[indices])
        selected, _ = out.select((0.0, 1.0))
        expected = [0.0, 1.0] if indices[0] == 2 else [1.0, 1.0, 0.0]
        np.testing.assert_array_equal(selected.values, expected)
        assert selected.units == coord.units

    @pytest.mark.parametrize("temporal", [False, True])
    @pytest.mark.parametrize("operation", ["stride", "array", "select", "decimate"])
    def test_segmented_selection_preserves_labels(self, temporal, operation):
        """Selecting across stored runs must preserve their small discontinuity."""
        values = np.array(
            [
                0,
                1_000_000_000,
                2_000_000_000,
                3_000_000_000,
                4_000_001_000,
                5_000_001_000,
                6_000_001_000,
            ]
        )
        values = values.astype("datetime64[ns]") if temporal else values / 1e9
        coord = concat_coords(
            get_coord(data=values[:4], snap=False),
            get_coord(data=values[4:], snap=False),
        )
        assert isinstance(coord, BaseNumericCoord) and coord.runs_count > 1
        indices = np.array([0, 2, 4, 6])
        if operation == "stride":
            out = coord.index(slice(None, None, 2))
        elif operation == "array":
            out = coord.index(indices)
        elif operation == "select":
            out, _ = coord.select(indices, samples=True)
        else:
            patch = dc.Patch(data=np.arange(7), coords={"x": coord}, dims=("x",))
            selected = patch.decimate(x=2, filter_type=None)
            np.testing.assert_array_equal(selected.data, [0, 2, 4, 6])
            out = selected.get_coord("x")
        np.testing.assert_array_equal(out.values, values[indices])

    def test_stride_skips_middle_run(self):
        """Striding across a join can skip an entire intervening run."""
        coord = concat_coords(
            get_coord(data=[0, 1]), get_coord(data=[3]), get_coord(data=[5, 6])
        )
        out = coord[::3]
        np.testing.assert_array_equal(out.values, [0, 5])
        assert out.runs_count == 2

    @pytest.mark.parametrize("indexer", [slice(1, 4), np.array([3, 2, 1])])
    def test_partial_index_avoids_full_allocation(self, monkeypatch, indexer):
        """Selecting a few unknown positions must not allocate all their values."""
        coord = _blank_coord(shape=(100_000_000,), units="m", dtype="float32")
        original_empty = np.empty

        def bounded_empty(shape, *args, **kwargs):
            assert np.prod(shape) < 1_000, "Allocated the full partial coordinate"
            return original_empty(shape, *args, **kwargs)

        monkeypatch.setattr(np, "empty", bounded_empty)
        selected = coord.index(indexer)
        assert selected.shape == (3,)
        assert selected.units == coord.units
        assert selected.dtype == coord.dtype

    @pytest.mark.parametrize("indexer", [0, np.int64(-1), (0,)])
    def test_partial_scalar_index(self, indexer):
        """Scalar positional indexing still returns a usable one-sample coord."""
        coord = _blank_coord(shape=(10,), units="m", dtype="float32")
        out = coord.index(indexer)
        assert out.shape == (1,)
        assert len(out) == 1
        assert out.units == coord.units
        assert out.dtype == coord.dtype
        np.testing.assert_array_equal(out.values, np.array([np.nan], dtype="float32"))

    def test_partial_decimation_metadata(self):
        """Sample decimation preserves a partial coordinate's units and dtype."""
        coord = _blank_coord(shape=(10,), units="m", dtype="float32")
        patch = dc.Patch(
            data=np.arange(10), coords={"distance": coord}, dims=("distance",)
        )
        out = patch.decimate(distance=2, filter_type=None)
        selected = out.get_coord("distance")
        assert selected.units == coord.units
        assert selected.dtype == coord.dtype
        assert selected.shape == (5,)
        np.testing.assert_array_equal(out.data, [0, 2, 4, 6, 8])

    @pytest.mark.parametrize("axis", [0, 1])
    def test_multidimensional(self, axis):
        """An explicit axis indexes only that dimension and preserves units."""
        values = np.arange(20).reshape(4, 5)
        coord = get_coord(data=values, units="m")
        actual = coord.index(slice(1, 3), axis=axis)
        expected = values[1:3, :] if axis == 0 else values[:, 1:3]
        np.testing.assert_array_equal(actual.values, expected)
        assert actual.units == coord.units


class TestSummaryRoundTripUnit:
    """A summary rebuilds a time coordinate at the unit it records."""

    @pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
    def test_datetime_keeps_its_unit(self, unit):
        """The values, the dtype and the id all survive to_summary().to_coord()."""
        values = np.datetime64("2020-01-01", unit) + np.arange(5) * np.timedelta64(
            1, unit
        )
        coord = dc.get_coord(values=values.astype(f"datetime64[{unit}]"))
        back = coord.to_summary().to_coord()
        assert back.dtype == coord.dtype
        assert np.array_equal(back.values, coord.values)
        assert back.data_id == coord.data_id

    def test_a_counted_unit_keeps_its_count(self):
        """A dtype such as datetime64[10ms] keeps the count, not only the unit."""
        values = np.datetime64("2020-01-01", "ms") + np.arange(5) * np.timedelta64(
            10, "ms"
        )
        coord = dc.get_coord(values=values.astype("datetime64[10ms]"))
        back = coord.to_summary().to_coord()
        assert back.dtype == coord.dtype
        assert np.array_equal(back.values, coord.values)
        assert back.data_id == coord.data_id

    def test_timedelta_keeps_its_unit(self):
        """A timedelta coordinate too."""
        coord = dc.get_coord(
            values=(np.arange(4) * np.timedelta64(10, "ms")).astype("m8[ms]")
        )
        assert coord.to_summary().to_coord().dtype == coord.dtype


class TestFractionalSnap:
    """Snapping labels of an exact grid whose step is not a whole tick."""

    t0 = np.datetime64("2020-01-01T00:00:00", "ns")

    @pytest.mark.parametrize("rate", [1024, 3000, 1234, 7919, 22050, 44100])
    @pytest.mark.parametrize("length", [5, 60, 5000, 200_000])
    @pytest.mark.parametrize("start", [0, 1, 13])
    def test_fractional_grid_round_trips(self, rate, length, start):
        """
        Labels of a fractional-rate grid come back exactly. Short runs may
        take a simpler step that also holds them; long ones take the rate's.
        """
        shape = (start + length,)
        coord = get_coord(start=self.t0, step=(1, rate), shape=shape)[start:]
        out = get_coord(data=coord.values)
        assert np.array_equal(out.values, coord.values) and out.evenly_sampled
        if length == 200_000:
            assert out == coord

    def test_descending_grid(self):
        """Reversed labels of a fractional grid rebuild a descending grid."""
        values = get_coord(start=self.t0, step=(1, 1024), shape=(1000,)).values
        out = get_coord(data=values[::-1])
        assert np.array_equal(out.values, values[::-1])
        assert out.step_exact == Fraction(-1, 1024)

    def test_sliced_and_rounded_grids(self):
        """Grids whose ideal origin is not a whole tick also rebuild."""
        coord = get_coord(start=self.t0, step=(1, 1024), shape=(1000,))[1:]
        half_up = np.floor(np.arange(1000) * 976562.5 + 0.5)
        rounded = self.t0 + half_up.astype("m8[ns]")
        for values in (coord.values, rounded):
            out = get_coord(data=values)
            assert np.array_equal(out.values, values)
            assert out.step_exact == Fraction(1, 1024)

    def test_bounds_from_every_label_pair(self):
        """The step bounds come from all label pairs, not just the first label."""
        values = np.array([0, 10001, 20001, 30001])
        out = get_coord(data=values)
        assert np.array_equal(out.values, values)
        assert out.step_exact == 10000 + Fraction(1, 3)

    def test_narrow_integers(self):
        """Narrow integers widen before their offsets are taken."""
        values = np.array([-30000, -20000, -9999, 1, 10002, 20002, 30003], np.int16)
        # the tolerant check's own int16 arithmetic overflows, as it did before
        with suppress_warnings(RuntimeWarning):
            out = get_coord(data=values)
        assert np.array_equal(out.values, values) and out.dtype == values.dtype

    def test_byte_order_and_unsigned(self):
        """Big-endian times and descending uints come back as stored."""
        coord = get_coord(start=self.t0, step=(1, 1024), shape=(5,))
        big = coord.values.astype(">M8[ns]")
        assert np.array_equal(get_coord(data=big).values, big)
        values = np.array([3, 2, 0], dtype=np.uint16)
        with suppress_warnings(RuntimeWarning):  # the tolerant check's own wrap
            assert np.array_equal(get_coord(data=values).values, values)

    def test_object_labels_keep_their_values(self):
        """An object array with non-integral labels is not read as integers."""
        values = np.array([0, 1.5, 3], dtype=object)
        assert np.array_equal(get_coord(data=values).values, [0, 1.5, 3])

    def test_drifting_clock_keeps_its_step(self):
        """A clock slightly off its nominal rate keeps its exact step."""
        ticks = np.arange(10_000, dtype=np.int64) * 9_999_999 // 10
        values = self.t0 + ticks.astype("m8[ns]")
        out = get_coord(data=values)
        assert np.array_equal(out.values, values)
        assert out.step_exact == Fraction(9_999_999, 10**10)

    def test_random_rational_grids(self):
        """Labels of random rational grids, sliced anywhere, come back exactly."""
        rng = np.random.default_rng(42)
        for _ in range(300):
            den = int(rng.integers(1, 5001))
            num = int(rng.integers(2000 * den, 3000 * den))
            phase, length = int(rng.integers(den)), int(rng.integers(3, 2000))
            ticks = (phase + np.arange(length, dtype=np.int64) * num) // den
            values = ticks[int(rng.integers(length - 2)) :] + 10**12
            out = get_coord(data=values)
            assert np.array_equal(out.values, values) and out.evenly_sampled

    def test_simpler_whole_tick_grid_wins(self):
        """Three 3000 Hz labels are also a whole-tick grid, the simpler one."""
        coord = get_coord(start=self.t0, step=(1, 3000), shape=(3,))
        out = get_coord(data=coord.values)
        assert out.step == np.timedelta64(333333, "ns")
        assert np.array_equal(out.values, coord.values)

    def test_jitter_still_snaps(self):
        """With snap=True, nearly uniform labels snap to their median step."""
        step = np.timedelta64(1, "ms")
        values = self.t0 + np.arange(100) * step
        values[1:-1:7] += np.timedelta64(1, "ns")
        out = get_coord(data=values, snap=True)
        assert out == get_coord(start=self.t0, step=step, shape=(100,))
        assert get_coord(data=values, snap=False).step is None

    def test_off_grid_label_falls_through(self):
        """Labels no fractional grid holds keep the rounded median step."""
        values = get_coord(start=self.t0, step=(1, 1024), shape=(60,)).values.copy()
        values[30] += np.timedelta64(1, "ns")
        out = get_coord(data=values, snap=True)
        step = np.timedelta64(976562, "ns")
        assert out == get_coord(start=self.t0, step=step, shape=(60,))

    def test_inconsistent_labels_fall_through(self):
        """Labels whose step bounds cross keep the rounded median step."""
        step, tick = np.timedelta64(1, "ms"), np.timedelta64(1, "ns")
        values = self.t0 + np.arange(100) * step
        values[[1, -1]] += tick
        values[2] -= tick
        out = get_coord(data=values, snap=True)
        assert out == get_coord(start=self.t0, step=step, shape=(100,))

    def test_offsets_past_int64_fall_through(self):
        """A grid whose offsets would overflow int64 keeps the median step."""
        num = 617 * 10**15 + 1
        values = np.array([k * num // 617 for k in range(1000)], dtype=np.int64)
        out = get_coord(data=values, snap=True)
        assert out == get_coord(start=0, step=10**15, shape=(1000,))

    def test_integer_fractional_grid(self):
        """Integer labels of a fractional-step grid rebuild the same grid."""
        coord = get_coord(start=0, step=(10_000, 3), shape=(100,))
        out = get_coord(data=coord.values)
        assert out == coord and np.array_equal(out.values, coord.values)

    @pytest.mark.parametrize("ticks", [1, 2, 3, 500])
    @pytest.mark.parametrize("index", [1, 50, 1500, 1998])
    def test_moved_label_is_kept(self, ticks, index):
        """Labels one of which left the grid come back as given."""
        values = get_coord(start=self.t0, step=(1, 1024), shape=(2000,)).values.copy()
        values[index] += np.timedelta64(ticks, "ns")
        assert np.array_equal(get_coord(data=values).values, values)

    @pytest.mark.parametrize("jitter", [0, 500])
    def test_uneven_clock_is_told_by_its_first_labels(self, jitter):
        """
        A performance promise: an uneven clock ends the search for a grid
        at once, so no other grid's labels are made beside it.
        """
        ticks = np.cumsum(np.arange(200_000) % 3 + 1) * 1_000
        ticks += np.random.default_rng(0).integers(0, jitter + 1, len(ticks))
        values = self.t0 + ticks.astype("m8[ns]")
        get_coord(data=values[:10])  # imports and first-use caches
        tracemalloc.start()
        try:
            out = get_coord(data=values)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert not out.evenly_sampled and np.array_equal(out.values, values)
        assert peak < 2 * values.nbytes

    def test_uneven_integers_not_a_grid(self):
        """
        Integers the tolerant check rejects stay unsnapped, though a 3/2-step
        grid would hold them.
        """
        out = get_coord(data=np.array([0, 1, 3]))
        assert not out.evenly_sampled


class TestDeclaredStepSnap:
    """Float labels with a declared step snap to it within rounding."""

    @pytest.mark.parametrize("step", [0.1, 0.2, 1 / 3])
    def test_rounded_labels_keep_the_step(self, step):
        """Labels within rounding of the declared grid are evenly sampled."""
        values = np.arange(300) * step
        values[1::2] += step * 5e-7
        out = get_coord(data=values, step=step)
        assert out.evenly_sampled and out.step == step
        assert np.allclose(out.values, values)

    @pytest.mark.parametrize("step", [-0.1, 0.1, np.array(0.1)])
    def test_descending_and_array_steps_snap(self, step):
        """Descending labels snap whatever the declared step's sign or type."""
        values = (np.arange(300) * 0.1)[::-1]
        out = get_coord(data=values, step=step)
        assert out.evenly_sampled and np.allclose(out.values, values)

    def test_non_finite_step_is_refused(self):
        """An infinite declared step raises the step error, not a count error."""
        with pytest.raises(CoordError, match="finite non-zero"):
            get_coord(data=np.array([0.0, 1.0, 2.0]), step=np.inf)

    def test_grid_finer_than_float_precision(self):
        """Labels rounded off a step finer than their precision are its grid."""
        values = 1e6 + np.arange(300) * 1.4e-10
        out = get_coord(data=values, step=1.4e-10)
        assert out.evenly_sampled
        ulps = 8 * np.spacing(values.max())
        np.testing.assert_allclose(out.values, values, rtol=0, atol=ulps)

    @pytest.mark.parametrize("snap", [None, True, False])
    def test_labels_within_ulps_are_the_grid(self, snap):
        """Labels a few ulps off a far grid are on it, within those ulps."""
        values = 1e12 + np.arange(300) * 1e-3
        out = get_coord(data=values, step=1e-3, snap=snap)
        assert out.evenly_sampled and out.step == 1e-3
        ulps = 8 * np.spacing(values.max())
        np.testing.assert_allclose(out.values, values, rtol=0, atol=ulps)

    def test_labels_off_the_grid_are_labels(self):
        """Labels further off the declared grid than its allowance state no step."""
        values = np.arange(300) * 0.1
        values[1::2] += 0.1 * 4e-6
        out = get_coord(data=values, step=0.1)
        assert out.step is None and np.array_equal(out.values, values)

    @pytest.mark.parametrize(("offset", "grid"), [(1.9e-6, True), (2.1e-6, False)])
    def test_allowance_boundary(self, offset, grid):
        """Labels move onto the grid by up to two millionths of a step, no more."""
        values = np.arange(300) * 0.1
        values[1::2] += 0.1 * offset
        assert get_coord(data=values, step=0.1).evenly_sampled is grid

    def test_labels_half_a_step_off_are_labels(self):
        """Labels half a step off the declared grid state no step."""
        values = np.arange(300) * 0.1
        values[1::2] += 0.05
        out = get_coord(data=values, step=0.1)
        assert out.step is None and np.array_equal(out.values, values)

    def test_exact_read_holds_rounding_as_the_grid(self):
        """Without snapping, labels within float exactness are still the grid."""
        values = np.arange(300) * 0.1
        values[1::2] += 0.1 * 5e-7
        out = get_coord(data=values, step=0.1, snap=False)
        assert out.evenly_sampled and out.step == 0.1
        ulps = 8 * np.spacing(values.max())
        np.testing.assert_allclose(out.values, np.arange(300) * 0.1, atol=ulps, rtol=0)


class TestLookupOnRoundedGrid:
    """The labels a float grid was built from find their samples on it."""

    @pytest.fixture(params=["linspace", "arange", "cumsum", "float32", "stated"])
    def built(self, request):
        """Labels and the grid built from them, which moves some of them."""
        if request.param == "stated":
            values = np.array([0.0, 1.0, 2.0, 3.0000015])
            return values, get_coord(data=values, step=1.0)
        values = {
            "linspace": np.linspace(0, 1, 1001),
            "arange": np.arange(300) * 0.1,
            "cumsum": np.cumsum(np.full(1000, 0.1)),
            "float32": (np.float32(-365.64) + np.arange(2268) * 4.0838).astype(
                np.float32
            ),
        }[request.param]
        return values, get_coord(data=values)

    def test_moved(self, built):
        """Each grid is evenly sampled and does not hold every label exactly."""
        values, coord = built
        assert coord.evenly_sampled
        assert not np.array_equal(coord.values, values)

    def test_lookups(self, built):
        """
        Each label finds its own sample: by array select, by order (in the
        order asked), by next index, and as the end of a range.
        """
        values, coord = built
        asked = np.array([1, len(values) // 2, len(values) - 1], dtype=np.int64)
        _, mask = coord.select(values[asked])
        assert np.array_equal(np.flatnonzero(mask), asked)
        for one in asked:  # one label alone takes the scalar path
            _, mask = coord.select(values[[one]])
            assert np.array_equal(np.flatnonzero(mask), [one])
        _, inds = coord.order(values[asked[::-1]])
        assert np.array_equal(np.arange(len(values))[inds], asked[::-1])
        out = coord.get_next_index(values)
        assert np.array_equal(out, np.arange(len(values)))
        assert len(coord.select((values[-2], values[-1]))[0]) == 2
        assert len(coord.select((values[-1], values[-1]))[0]) == 1


class TestLookupSlack:
    """
    A float grid looks values up within its own dtype's allowance, however
    its end labels happen to be held.
    """

    @pytest.fixture(
        params=[
            # end labels exactly held by float32, interior ones not
            (np.arange(11) * 0.1, 0.5000005),
            (np.arange(10001) * 0.1, 500.0001),
            (np.arange(1001) * 0.001, 0.5000005),
            (np.arange(1001) * 0.1, 1.00001),
        ],
        ids=["tenths", "wide_tenths", "thousandths", "wide"],
    )
    def absent(self, request):
        """A float64 grid and a value near, but not within slack of, a label."""
        values, value = request.param
        coord = get_coord(data=values)
        assert coord.evenly_sampled and coord.dtype == np.float64
        return coord, value

    def test_absent_value_not_found(self, absent):
        """The value is no label: select, order and next index all say so."""
        coord, value = absent
        assert not coord.select(np.array([value]))[1].any()
        assert not coord.select(np.array([value, value]))[1].any()
        assert not len(coord.select((value, value))[0])
        with pytest.raises(CoordError, match="does not hold"):
            coord.order(np.array([value]))
        index = int(np.searchsorted(coord.values, value))
        assert coord.get_next_index(value) == index
        assert np.array_equal(
            coord.get_next_index(np.array([value, value])), [index] * 2
        )

    def test_float32_query(self):
        """A float32 value of a float64 grid's label finds it."""
        coord = get_coord(start=0.0, stop=1.0, step=0.1)
        query = np.array([0.1, 0.5], dtype=np.float32)
        _, inds = coord.order(query)
        assert np.array_equal(inds, [1, 5])
        assert np.array_equal(np.flatnonzero(coord.select(query)[1]), [1, 5])
        assert np.array_equal(coord.order(query[:1])[1], [1])
        assert np.array_equal(np.flatnonzero(coord.select(query[:1])[1]), [1])


class TestSnapTimeUnits:
    """Snapping time labels stored in any unit keeps their span."""

    @pytest.mark.parametrize("unit", ["ns", "us", "ms", "s"])
    @pytest.mark.parametrize("kind", ["datetime64", "timedelta64"])
    def test_snap_keeps_ends(self, unit, kind):
        """The snapped grid keeps the first and last labels for every unit."""
        offsets = np.array([0, 1001, 1999, 3000, 4000], dtype=f"m8[{unit}]")
        zero = np.timedelta64(0, unit)
        start = np.datetime64("2024-01-01", unit) if kind == "datetime64" else zero
        labels = start + offsets
        out = get_coord(data=labels, snap=False).snap()
        assert out.evenly_sampled and len(out) == len(labels)
        assert out.min() == labels[0] and out.max() == labels[-1]
        assert out.step == np.timedelta64(1000, unit)

    def test_snap_calendar_units(self):
        """Month labels snap to a grid between their actual first and last."""
        labels = np.array(["2024-01", "2024-02", "2024-04"], dtype="datetime64[M]")
        out = get_coord(data=labels, snap=False).snap()
        assert out.min() == labels[0] and out.max() == labels[-1]

    @pytest.mark.parametrize("unit", ["s", "Y"])
    def test_snap_wide_span_raises(self, unit):
        """A span too long for a nanosecond step raises instead of wrapping."""
        labels = np.array(["1700", "1800", "2250"], dtype=f"datetime64[{unit}]")
        with pytest.raises(TimeOverflowError):
            get_coord(data=labels, snap=False).snap()

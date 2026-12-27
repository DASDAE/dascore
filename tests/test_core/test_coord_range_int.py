"""Tests for the exact integer grids of range coordinates."""

from __future__ import annotations

import pickle
from fractions import Fraction

import numpy as np
import pytest
from pydantic import ValidationError

import dascore as dc
from dascore.core.coords import (
    CoordSummary,
    Grid,
    NumericCoord,
    _grid_coord,
    concat_coords,
    get_coord,
)
from dascore.exceptions import CoordError

T0 = np.datetime64("2020-01-01T00:00:00.000000000")
ONE_S = np.timedelta64(1, "s")


def _floor_labels(start_tick, num, den, offset, count):
    """The labels the plan defines: start + floor((offset + i*num) / den)."""
    i = np.arange(count, dtype=np.int64)
    return start_tick + (offset + i * num) // den


def _grid(coord):
    """The single run an evenly sampled coordinate holds."""
    return coord.runs[0]


def _is_exact(coord):
    """Whether the coordinate is one exact integer grid."""
    grid = coord._grid
    return grid is not None and grid.exact


def _stop(coord):
    """The exclusive end of an evenly sampled coordinate."""
    return _grid(coord).labels(len(coord), coord.dtype)[()]


@pytest.fixture(scope="session")
def hz_1024():
    """An hour at 1024 Hz: the drifting case."""
    return get_coord(start=T0, step=(1, 1024), shape=(3_686_400,))


@pytest.fixture(scope="session")
def hz_3000():
    """Ten seconds at 3000 Hz: a step that is not a binary fraction."""
    return get_coord(start=T0, step=Fraction(1, 3000), shape=(30_000,))


@pytest.fixture(scope="session")
def int_frac():
    """An integer grid with a three-halves step."""
    return get_coord(start=-7, step=(3, 2), shape=(50,), units="m")


class TestDispatch:
    """get_coord picks the exact class for time and integer ranges."""

    def test_time_scalar_step(self):
        """A timedelta step on a datetime start makes a whole-tick exact grid."""
        coord = get_coord(start=T0, step=ONE_S, shape=(10,))
        assert _is_exact(coord)
        assert _grid(coord).step_den == 1
        assert coord.step == ONE_S

    def test_timedelta(self):
        """A timedelta coordinate is an exact grid in its own unit."""
        coord = get_coord(start=np.timedelta64(0, "ns"), step=ONE_S, shape=(3,))
        assert _is_exact(coord)
        assert coord.dtype == np.dtype("timedelta64[ns]")
        assert coord.step_exact == 1

    def test_int(self):
        """Integer ranges are exact grids."""
        coord = get_coord(start=0, stop=10, step=2)
        assert _is_exact(coord)
        assert np.array_equal(coord.values, [0, 2, 4, 6, 8])

    def test_float_stays_range(self):
        """Float ranges keep the plain class."""
        coord = get_coord(start=0.0, stop=10, step=2.5)
        assert not _is_exact(coord)

    def test_int_with_float_step_stays_range(self):
        """An integer start with a float step is a float range, as before."""
        coord = get_coord(start=0, stop=10, step=2.5)
        assert not _is_exact(coord)

    def test_int_uneven_span_stays_float(self):
        """Span/count that does not divide makes floats, as before."""
        coord = get_coord(start=0, stop=10, shape=3)
        assert not _is_exact(coord)
        assert np.allclose(coord.values, [0, 10 / 3, 20 / 3])
        even = get_coord(start=0, stop=12, shape=3)
        assert _is_exact(even)
        assert np.array_equal(even.values, [0, 4, 8])

    def test_fraction_on_float_raises(self):
        """A fraction step has no meaning on a float coordinate."""
        with pytest.raises(CoordError, match="fraction step"):
            get_coord(start=0.0, step=(1, 3), shape=(3,))

    def test_sub_nanosecond_stays_range(self):
        """Finer than nanosecond time keeps the legacy class."""
        start = np.datetime64("2020-01-01T00:00:00.000000000001")
        step = np.timedelta64(1000, "ps")
        coord = get_coord(start=start, stop=start + step * 10, step=step)
        assert not _is_exact(coord)

    def test_coarse_units_stay_legacy(self):
        """Only nanosecond time is exact; coarser units keep the legacy class."""
        start = np.datetime64("2500-01-01T00:00:00", "us")
        coord = get_coord(start=start, step=np.timedelta64(2, "us"), shape=(5,))
        assert not _is_exact(coord)
        assert coord.dtype == np.dtype("datetime64[us]")
        assert coord.values[-1] == start + np.timedelta64(8, "us")
        assert coord.step_exact == Fraction(2, 10**6)
        day = get_coord(start=np.datetime64("2020-01-01"), step=ONE_S, shape=(3,))
        assert not _is_exact(day) and day.dtype == np.dtype("datetime64[s]")

    def test_nanosecond_step_resolves_exact(self):
        """A nanosecond step makes a coarse start resolve to nanoseconds."""
        coord = get_coord(
            start=np.datetime64("2020-01-01"), step=np.timedelta64(1, "ns"), shape=(3,)
        )
        assert _is_exact(coord)
        assert coord.dtype == np.dtype("datetime64[ns]")

    def test_fraction_step_with_coarse_start_uses_nanoseconds(self):
        """A fraction step is in seconds, so nanoseconds hold it."""
        day = np.datetime64("2020-01-01")
        coord = get_coord(start=day, step=(1, 1024), shape=(4,))
        assert coord.dtype == np.dtype("datetime64[ns]")
        assert coord.step_exact == Fraction(1, 1024)

    def test_direct_construction_is_exact_too(self):
        """A coordinate built from its runs resolves the grid get_coord does."""
        ticks = int(T0.astype(np.int64))
        coord = NumericCoord(runs=(Grid(ticks, 10**9, 1, 10),), dtype="datetime64[ns]")
        assert _is_exact(coord)
        assert coord == get_coord(start=T0, step=ONE_S, shape=(10,))

    def test_data_path(self):
        """Evenly spaced integer and time arrays become exact grids."""
        coord = get_coord(data=np.arange(10) * 3)
        assert _is_exact(coord)
        time = get_coord(data=T0 + np.arange(5) * ONE_S)
        assert _is_exact(time)

    def test_single_with_step(self):
        """A one-sample array with a step is an exact grid."""
        coord = get_coord(data=[5], step=2)
        assert _is_exact(coord)
        assert len(coord) == 1 and _stop(coord) == 7

    def test_partial_fallbacks(self):
        """Under-specified inputs are partial coordinates, as before."""
        assert get_coord(start=10, shape=10)._partial
        assert get_coord(shape=10, step=1)._partial


class TestConstruction:
    """The validator resolves start, stop, step, and shape combinations."""

    @pytest.mark.parametrize(
        "kwargs",
        [
            dict(start=0, stop=10, step=2),
            dict(start=0, step=2, shape=(5,)),
            dict(stop=10, step=2, shape=(5,)),
            dict(start=0, stop=10, shape=(5,)),
        ],
    )
    def test_three_of_four(self, kwargs):
        """Any three of start, stop, step, and shape define the range."""
        coord = get_coord(**kwargs)
        assert np.array_equal(coord.values, [0, 2, 4, 6, 8])
        assert _stop(coord) == 10

    def test_stop_and_shape_fraction(self):
        """Start is the floor of the ideal origin count steps before stop."""
        coord = get_coord(stop=10, step=(3, 2), shape=(4,))
        # ideal origin = 10 - 4 * 1.5 = 4
        assert coord[0] == 4 and _grid(coord).phase == 0
        assert np.array_equal(coord.values, [4, 5, 7, 8])
        coord = get_coord(stop=11, step=(3, 2), shape=(4,))
        # ideal origin 5; labels 5, 6.5->6, 8, 9.5->9
        assert np.array_equal(coord.values, [5, 6, 8, 9])

    def test_fraction_and_tuple_agree(self):
        """A Fraction and a tuple state the same step."""
        a = get_coord(start=T0, step=(1, 1024), shape=(100,))
        b = get_coord(start=T0, step=Fraction(1, 1024), shape=(100,))
        assert a == b

    def test_step_rounds_ties_to_even(self, hz_1024):
        """976562.5 ns rounds to 976562 ns, matching the old np.round."""
        assert hz_1024.step == np.timedelta64(976562, "ns")
        odd = get_coord(start=0, step=(5, 2), shape=(3,))  # 2.5 -> 2
        assert odd.step == 2
        assert np.array_equal(odd.values, [0, 2, 5])

    def test_below_one_tick_raises(self):
        """A step below one tick would repeat labels."""
        with pytest.raises(CoordError, match="smaller than one tick"):
            get_coord(start=0, step=(1, 3), shape=(3,))
        with pytest.raises(CoordError, match="smaller than one tick"):
            get_coord(start=0, stop=10, step=(1, 3))

    def test_bad_sign_raises(self):
        """The step sign must match the span."""
        with pytest.raises(CoordError, match="Sign of step"):
            get_coord(start=0, stop=10, step=-1)

    def test_zero_count_is_partial(self):
        """A zero-length shape is a partial coordinate."""
        coord = get_coord(start=0, step=1, shape=(0,))
        assert coord._partial

    def test_negative_count_raises(self):
        """A negative length is no grid; zero stays a partial coordinate."""
        with pytest.raises(CoordError, match="cannot hold"):
            get_coord(start=0, step=1, shape=(-1,))
        assert get_coord(shape=(0,))._partial

    @pytest.mark.parametrize("ms", [10_020, 10_060, 9_990])
    def test_stop_rounding_parity(self, ms):
        """A stop stated a hair off a sample counts as a float range always has."""
        floats = get_coord(start=0.0, stop=ms / 1000, step=1.0)
        exact = get_coord(start=T0, stop=T0 + np.timedelta64(ms, "ms"), step=ONE_S)
        assert len(exact) == len(floats)

    def test_start_equals_stop(self):
        """Equal start and stop give one sample, as before."""
        coord = get_coord(start=5, stop=5, step=1)
        assert len(coord) == 1

    def test_zero_step(self):
        """A zero step is a single repeated label."""
        coord = get_coord(start=5, stop=5, step=0)
        assert np.array_equal(coord.values, [5])
        assert np.array_equal(coord.select((4, 6))[0].values, [5])
        assert coord.select((6, 7))[0]._partial

    def test_overflow_raises(self):
        """A grid past its dtype's range is refused at construction."""
        with pytest.raises(ValidationError, match="int64 range"):
            get_coord(start=2**62, step=2**40, shape=(2**30,))
        with pytest.raises(ValidationError, match="int8 range"):
            get_coord(start=np.int8(120), step=np.int8(2), shape=(10,))
        small = get_coord(start=np.int8(120), step=np.int8(2), shape=(3,))
        assert small.dtype == np.dtype("int8") and small.max() == 124

    def test_grid_normalized_jointly(self):
        """(6, 2, 1) must not reduce to (3, 1, 0): that moves the origin."""
        coord = get_coord(start=0, step=(3, 2), shape=(20,))[1::2]
        assert (_grid(coord).step_num, _grid(coord).step_den) == (6, 2)
        assert _grid(coord).phase == 1
        assert np.array_equal(coord.values, [1, 4, 7, 10, 13, 16, 19, 22, 25, 28])
        strided = get_coord(start=0, step=(3, 2), shape=(20,))[::2]
        assert (_grid(strided).step_num, _grid(strided).step_den) == (3, 1)
        odd_origin = get_coord(start=0, step=(3, 2), shape=(20,))[1:]
        assert (_grid(odd_origin).step_num, _grid(odd_origin).step_den) == (3, 2)
        assert _grid(odd_origin).phase == 1
        assert (_grid(odd_origin[::2]).step_num, _grid(odd_origin[::2]).step_den) == (
            6,
            2,
        )
        assert _grid(odd_origin[::2]).phase == 1

    def test_numpy_counts_become_python_ints(self):
        """A numpy integer would otherwise leak into every id and every dump."""
        grid = Grid(0, 1, np.int64(1), np.int64(4), np.int64(0), np.int64(0))
        assert all(
            type(getattr(grid, x)) is int for x in ("step_den", "count", "k0", "phase")
        )

    @pytest.mark.parametrize(
        "start, step", [(np.uint8(19), -1), (np.uint8(255), -5), (np.int8(-100), 200)]
    )
    def test_step_past_dtype(self, start, step):
        """The labels keep the start's dtype, which need not hold the step (#1935)."""
        coord = get_coord(start=start, step=step, shape=(2,))
        assert coord.dtype == start.dtype
        assert coord.values.tolist() == [int(start), int(start) + step]

    def test_python_labels_past_int64(self):
        """Python integers past int64 take the dtype which holds them."""
        coord = get_coord(start=2**63 - 1, step=1, shape=(2,))
        assert coord.dtype == np.uint64
        assert coord.values.tolist() == [2**63 - 1, 2**63]


class TestLabels:
    """Labels come from the ideal grid, quantized once."""

    def test_matches_floor_definition(self, hz_1024):
        """Labels are start + floor((offset + i * num) / den)."""
        labels = hz_1024.values.astype(np.int64)
        expected = _floor_labels(int(T0.astype(np.int64)), 1953125, 2, 0, len(hz_1024))
        assert np.array_equal(labels, expected)

    def test_no_drift_over_an_hour(self, hz_1024):
        """A rounded 976562 ns step drifts 1.8 ms an hour; the grid does not."""
        assert hz_1024.max() == T0 + np.timedelta64(3600 * 10**9 - 976563, "ns")
        assert _stop(hz_1024) == T0 + np.timedelta64(1, "h")

    def test_3000_hz(self, hz_3000):
        """A third of a microsecond is held exactly."""
        assert hz_3000.step_exact == Fraction(1, 3000)
        assert _stop(hz_3000) == T0 + np.timedelta64(10, "s")
        assert hz_3000[-1] == T0 + np.timedelta64(10 * 10**9 - 333_334, "ns")

    def test_negative_origin(self, int_frac):
        """Floor quantization holds below zero."""
        expected = _floor_labels(-7, 3, 2, 0, 50)
        assert np.array_equal(int_frac.values, expected)
        assert int_frac.min() == -7

    def test_getitem_int(self, hz_3000):
        """Integer indexing evaluates one label."""
        assert hz_3000[5] == hz_3000.values[5]
        assert hz_3000[-1] == hz_3000.values[-1]
        with pytest.raises(IndexError):
            _ = hz_3000[len(hz_3000)]

    def test_min_max_descending(self):
        """Min and max are the end labels whichever way the grid runs."""
        coord = get_coord(start=10, stop=0, step=-3)
        assert (coord.min(), coord.max()) == (1, 10)
        assert coord.reverse_sorted and not coord.sorted

    def test_index_values_negative(self, hz_1024):
        """Negative indices count from the end."""
        vals = hz_1024._get_index_values(np.array([-1, 0]))
        assert vals[0] == hz_1024.max() and vals[1] == hz_1024.min()


class TestSlicing:
    """Slices reproduce the materialized original exactly."""

    @pytest.mark.parametrize(
        "sl",
        [
            slice(None),
            slice(1, None),
            slice(3, 1000, 7),
            slice(None, None, -1),
            slice(-5, None),
            slice(999, 3, -5),
            slice(2, 2000, 3),
        ],
    )
    def test_slice_equals_values(self, hz_1024, hz_3000, int_frac, sl):
        """Slicing the coordinate equals slicing its values."""
        for coord in (hz_1024, hz_3000, int_frac):
            sub = coord[sl]
            expected = coord.values[sl]
            if len(expected) == 0:
                assert sub._partial
                continue
            assert _is_exact(sub)
            assert np.array_equal(sub.values, expected)
            assert sub.dtype == coord.dtype

    def test_nested(self, hz_1024):
        """Nested slices and reversals reproduce the values exactly."""
        a = hz_1024[100:3000][7:2000:3]
        assert np.array_equal(a.values, hz_1024.values[100:3000][7:2000:3])
        b = hz_1024[::-1][::2]
        assert np.array_equal(b.values, hz_1024.values[::-1][::2])
        assert b.step_exact == Fraction(-1, 512)

    def test_ideal_positions_survive(self, hz_1024):
        """The origin offset of a slice is compared, not only its labels."""
        sub = hz_1024[1:]
        assert _grid(sub).phase == 1 and _grid(sub).step_den == 2
        shifted = _grid(hz_1024).ideal_origin + Fraction(1953125, 2)
        assert _grid(sub).ideal_origin == shifted

    def test_random_nested_slices_against_oracle(self):
        """Random grids and nested slices agree with fraction arithmetic."""
        rng = np.random.default_rng(0)
        for _ in range(200):
            num = int(rng.integers(-40, 40)) or 7
            den = int(rng.integers(1, 12))
            if abs(num) < den:
                num = den * int(np.sign(num) or 1)
            offset = int(rng.integers(0, den))
            count = int(rng.integers(1, 60))
            start = int(rng.integers(-1000, 1000))
            coord = _grid_coord((num, den, offset), start=start, shape=(count,))
            values = _floor_labels(start, num, den, offset, count)
            assert np.array_equal(coord.values, values)
            for _ in range(3):
                a, b = sorted(rng.integers(-count - 2, count + 2, size=2))
                s = int(rng.integers(-4, 5)) or 1
                sl = slice(int(a), int(b), s)
                expected = values[sl]
                sub = coord[sl]
                if len(expected) == 0:
                    assert len(sub) == 0
                    break
                assert np.array_equal(sub.values, expected)
                coord, values = sub, expected

    def test_slice_is_metadata_only(self):
        """A billion-sample grid slices without evaluating its labels."""
        coord = get_coord(start=T0, step=(1, 1024), shape=(10**9,))
        sub = coord[10**8 : 9 * 10**8 : 1000]
        assert len(sub) == 800_000
        assert sub.min() == coord[10**8]
        rev = coord[::-1]
        assert rev.max() == coord.max()
        assert coord.max() == T0 + np.timedelta64((10**9 - 1) * 1953125 // 2, "ns")

    def test_empty_slice_is_partial(self, hz_1024):
        """An empty slice is a typed partial coordinate."""
        out = hz_1024[5:5]
        assert out._partial
        assert out.dtype == hz_1024.dtype

    def test_array_getitem(self, int_frac):
        """Indexing with an array selects those labels."""
        out = int_frac[np.array([1, 3, 9])]
        assert np.array_equal(out.values, int_frac.values[[1, 3, 9]])

    def test_sort(self, hz_1024):
        """Sorting reverses the grid and back."""
        rev, sl = hz_1024.sort(reverse=True)
        assert sl == slice(None, None, -1)
        assert np.array_equal(rev.values, hz_1024.values[::-1])
        back, _ = rev.sort()
        assert back == hz_1024

    def test_change_length(self, hz_1024):
        """Changing the length keeps the grid and offset."""
        longer = hz_1024.change_length(len(hz_1024) + 10)
        assert np.array_equal(longer.values[: len(hz_1024)], hz_1024.values)
        assert _grid(hz_1024[1:].change_length(5)).phase == 1


class TestSelect:
    """Value selection is exact on the grid."""

    def test_time_window(self, hz_1024):
        """A window between two on-grid times selects exactly those samples."""
        one, two = T0 + ONE_S, T0 + 2 * ONE_S
        sub, sl = hz_1024.select((one, two))
        assert sl == slice(1024, 2049)
        assert sub.min() == one and sub.max() == two

    def test_between_samples(self, hz_1024):
        """Bounds between samples exclude the samples they fall past."""
        lo = hz_1024[10] + np.timedelta64(1, "ns")
        hi = hz_1024[20] - np.timedelta64(1, "ns")
        sub, sl = hz_1024.select((lo, hi))
        assert sl == slice(11, 20)
        assert np.array_equal(sub.values, hz_1024.values[11:20])

    def test_float_bounds_on_int_grid(self, int_frac):
        """Float bounds on an integer grid round toward the selection."""
        sub, _ = int_frac.select((0.5, 10.5))
        values = int_frac.values
        assert np.array_equal(sub.values, values[(values >= 0.5) & (values <= 10.5)])

    def test_infinite_bounds(self, int_frac):
        """Infinite bounds open one side."""
        sub, _ = int_frac.select((3.0, np.inf))
        assert sub.min() >= 3 and sub.max() == int_frac.max()
        sub, _ = int_frac.select((-np.inf, 3))
        assert sub.min() == int_frac.min() and sub.max() <= 3

    def test_descending(self):
        """Selection on a descending grid."""
        coord = get_coord(start=10, stop=0, step=-3)  # 10 7 4 1
        sub, sl = coord.select((2, 8))
        assert np.array_equal(sub.values, [7, 4])
        assert sl == slice(1, 3)

    def test_descending_fraction(self):
        """Selection on a descending fractional grid."""
        coord = get_coord(start=T0, step=(1, 1024), shape=(2048,))[::-1]
        lo, hi = coord[1500], coord[100]
        sub, sl = coord.select((lo, hi))
        assert sl == slice(100, 1501)
        assert sub.max() == hi and sub.min() == lo

    def test_degenerate(self, int_frac):
        """A window past the coordinate is degenerate."""
        sub, sl = int_frac.select((1000, 2000))
        assert sl == slice(0, 0)
        assert sub._partial

    def test_open_ended(self, hz_1024):
        """None and Ellipsis open a side."""
        _, sl = hz_1024.select((None, hz_1024[10]))
        assert sl == slice(None, 11)
        _, sl = hz_1024.select((hz_1024[10], ...))
        assert sl == slice(10, None)

    def test_relative(self, hz_1024):
        """Relative bounds are durations from the ends."""
        _, sl = hz_1024.select((1, 2), relative=True)
        assert sl == slice(1024, 2049)

    def test_samples(self, hz_1024):
        """Sample bounds are positions."""
        sub, _ = hz_1024.select((10, 20), samples=True)
        assert np.array_equal(sub.values, hz_1024.values[10:20])

    def test_array_bounds(self, int_frac):
        """The array path of _get_index agrees with the scalar path."""
        probes = np.array([-100, -7, -6, 0, 1, 2, 60, 100])
        for forward in (True, False):
            arr = int_frac._get_index(probes, forward=forward)
            for probe, got in zip(probes, arr):
                scalar = int(_grid(int_frac).index_of(int(probe), forward))
                assert got == scalar

    def test_get_next_index(self, hz_1024):
        """The next index past a value between samples."""
        idx = hz_1024.get_next_index(hz_1024[100] + np.timedelta64(1, "ns"))
        assert idx == 101


class TestUpdateLimits:
    """update_limits translates or re-grids, and keeps the exact grid."""

    def test_min_translates(self, hz_1024):
        """A new min translates the grid."""
        out = hz_1024.update_limits(min=T0 + ONE_S)
        assert out.min() == T0 + ONE_S
        assert out.step_exact == hz_1024.step_exact
        assert len(out) == len(hz_1024)

    def test_max_translates(self, hz_1024):
        """A new max translates the grid."""
        out = hz_1024.update_limits(max=T0)
        assert out.max() == T0
        assert np.array_equal(
            out.values - out.values[0], hz_1024.values - hz_1024.values[0]
        )

    def test_descending_min_max(self):
        """Limits on a descending grid are inclusive and keep the direction."""
        coord = get_coord(start=10, stop=0, step=-1)
        assert coord.update_limits(max=20).values.tolist() == list(range(20, 10, -1))
        assert coord.update_limits(min=100).values.tolist() == list(range(109, 99, -1))

    def test_step_scalar(self, hz_1024):
        """A scalar step re-grids from the same start."""
        out = hz_1024.update_limits(step=np.timedelta64(2, "ms"))
        assert out.step_exact == Fraction(1, 500)
        assert out.min() == hz_1024.min() and len(out) == len(hz_1024)

    def test_step_fraction(self, hz_1024):
        """A fraction step re-grids from the same start."""
        out = hz_1024.update_limits(step=(1, 512))
        assert out.step_exact == Fraction(1, 512)

    def test_step_and_min(self, hz_1024):
        """A step and a min apply in turn."""
        out = hz_1024.update_limits(step=(1, 512), min=T0 + ONE_S)
        assert out.step_exact == Fraction(1, 512) and out.min() == T0 + ONE_S

    def test_both_limits_exact(self):
        """Both limits keep the count; the spacing becomes exact."""
        coord = get_coord(start=T0, step=ONE_S, shape=(10,))
        out = coord.update_limits(min=T0, max=T0 + np.timedelta64(65, "s"))
        assert len(out) == 10
        assert _stop(out) == T0 + np.timedelta64(65, "s")
        assert out.step_exact == Fraction(65, 10)

    def test_both_limits_below_tick_makes_floats(self):
        """Both limits closer than a tick per sample make floats, as before."""
        coord = get_coord(start=0, stop=10, step=1)
        out = coord.update_limits(min=2, max=8)
        assert not _is_exact(out) and len(out) == 10

    def test_too_many(self, hz_1024):
        """All three parameters is an error."""
        with pytest.raises(ValueError, match="At most two"):
            hz_1024.update_limits(min=T0, max=T0, step=ONE_S)

    def test_update_via_coordmanager(self, hz_1024):
        """The patch-level update keeps the exact grid."""
        patch = dc.get_example_patch().update_coords(time=hz_1024.change_length(2000))
        out = patch.update_coords(time_min=T0 + ONE_S)
        assert out.get_coord("time").step_exact == Fraction(1, 1024)
        assert out.get_coord("time").min() == T0 + ONE_S


class TestNewAndRoundTrips:
    """Dumps, summaries, pickles, and `new` keep the grid."""

    def test_model_dump_round_trip(self, hz_1024):
        """A dumped coordinate rebuilds itself through get_coord."""
        sub = hz_1024[1:]
        assert get_coord(**sub.model_dump()) == sub

    def test_new_translation_keeps_offset(self, hz_1024):
        """New with a shifted start and stop keeps the grid."""
        sub = hz_1024[1:]
        out = sub.new(start=sub[0] + ONE_S, stop=_stop(sub) + ONE_S)
        assert _grid(out).phase == 1 and out.step_exact == sub.step_exact
        assert len(out) == len(sub)

    def test_new_stop_changes_count(self, hz_1024):
        """New with a stop re-derives the count."""
        out = hz_1024.new(stop=hz_1024[100])
        assert len(out) == 100

    def test_new_step_replaces_grid(self, hz_1024):
        """New with a step drops the old grid."""
        out = hz_1024[1:].new(step=ONE_S)
        assert _grid(out).step_den == 1 and _grid(out).phase == 0
        assert out.step == ONE_S

    def test_new_units(self, int_frac):
        """New with units keeps the grid."""
        out = int_frac.new(units="ft")
        assert out.units == dc.get_quantity("ft") and out.step_exact == Fraction(3, 2)

    def test_summary(self, hz_1024):
        """The summary carries the grid and rebuilds the coordinate."""
        summary = hz_1024[1:].to_summary(dims=("time",))
        assert summary.step_numerator == 1953125
        assert summary.step_denominator == 2
        assert summary.origin_offset == 1
        assert summary.to_coord() == hz_1024[1:]

    def test_summary_descending(self, hz_1024):
        """A descending grid survives the summary."""
        rev = hz_1024[::-1]
        assert rev.to_summary().to_coord() == rev

    def test_summary_without_grid_rebuilds_exact_class(self):
        """A legacy summary rebuilds onto the exact class."""
        summary = CoordSummary(min=T0, max=T0 + 9 * ONE_S, step=ONE_S, len=10)
        coord = summary.to_coord()
        assert _is_exact(coord) and len(coord) == 10

    def test_pickle(self, hz_1024):
        """Pickling keeps the grid."""
        out = pickle.loads(pickle.dumps(hz_1024[3:]))
        assert out == hz_1024[3:]

    def test_patch_round_trip_through_coords(self, hz_1024):
        """A patch holding a fractional grid selects on it exactly."""
        patch = dc.get_example_patch().update_coords(time=hz_1024[:2000])
        assert patch.get_coord("time").step_exact == Fraction(1, 1024)
        sub = patch.select(time=(T0 + ONE_S, None))
        assert sub.get_coord("time").min() == T0 + ONE_S
        assert np.array_equal(
            sub.get_coord("time").values, patch.get_coord("time").values[1024:]
        )


class TestIdentity:
    """Equality and ids compare the grid, never the class."""

    def test_data_id_parity_across_construction(self):
        """A whole-tick grid has one data_id however it was built."""
        from_data = get_coord(data=T0 + np.arange(10) * ONE_S)
        from_range = get_coord(start=T0, step=ONE_S, shape=(10,))
        assert from_data.data_id == from_range.data_id
        from_data = get_coord(data=np.arange(0, 10, 2), units="m")
        from_range = get_coord(start=0, stop=10, step=2, units="m")
        assert from_data.data_id == from_range.data_id

    def test_fraction_grid_changes_data_id(self, hz_1024):
        """A fractional grid is a different identity from its rounding."""
        rounded = get_coord(start=T0, step=hz_1024.step, shape=(len(hz_1024),))
        assert rounded.data_id != hz_1024.data_id
        assert hz_1024[1:].data_id != hz_1024[:-1].data_id

    def test_data_id_stable(self, hz_1024):
        """The data_id survives a no-op slice and a summary round trip."""
        assert hz_1024.data_id == hz_1024[:].data_id
        assert hz_1024.data_id == hz_1024.to_summary().to_coord().data_id

    def test_equality_is_field_equality(self):
        """== stays pydantic field equality; the grid fields are fields."""
        exact = get_coord(start=0, stop=10, step=2)
        assert exact == get_coord(data=np.arange(0, 10, 2))
        assert exact == get_coord(start=0, stop=10, step=2)
        assert exact != get_coord(start=0, step=(3, 2), shape=(5,))


class TestUnits:
    """Unit conversion of integer grids."""

    def test_time_units_fixed(self, hz_1024):
        """Time coordinates do not convert units."""
        assert hz_1024.convert_units("s") is hz_1024
        assert hz_1024.units == dc.get_quantity("s")

    def test_whole_tick_converts_to_floats(self):
        """A whole-tick integer grid converts to floats, as before."""
        coord = get_coord(start=0, stop=10, step=2, units="m")
        out = coord.convert_units("km")
        assert not _is_exact(out)
        assert np.allclose(out.values, coord.values / 1000)

    def test_conversion_at_the_dtype_limit(self):
        """The last label, not the endpoint past it, scales the new grid."""
        top = get_coord(start=np.uint8(252), step=np.uint8(1), shape=(4,), units="m")
        assert np.allclose(top.convert_units("cm").values, [25200, 25300, 25400, 25500])
        # float64 cannot separate labels this large, so the grid is refused
        # rather than rebuilt backwards from a wrapped endpoint.
        big = np.iinfo(np.int64).max
        wide = get_coord(start=big - 3, step=1, shape=(4,), units="m")
        with pytest.raises(CoordError, match="Sign of step"):
            wide.convert_units("cm")

    def test_fraction_grid_refuses(self, int_frac):
        """A fractional integer grid refuses conversion but accepts set_units."""
        with pytest.raises(CoordError, match="fractional step"):
            int_frac.convert_units("km")
        assert int_frac.set_units("ft").units == dc.get_quantity("ft")

    def test_fraction_grid_data_ids(self, int_frac):
        """A fractional grid keeps its data_id when its units are restated."""
        assert int_frac.data_id == int_frac.set_units("m").data_id


class TestRepr:
    """The class split does not leak into text."""

    def test_header_states_the_exact_step(self, hz_1024):
        """The repr header names the coordinate and states the exact step."""
        text = str(hz_1024)
        assert text.startswith("NumericCoord(")
        assert "1/1024 s" in text and "1024 Hz" in text

    def test_whole_tick_repr_unchanged(self):
        """A whole-tick grid prints the same however it was built."""
        from_data = get_coord(data=T0 + np.arange(10) * ONE_S)
        from_range = get_coord(start=T0, step=ONE_S, shape=(10,))
        assert str(from_data) == str(from_range)

    def test_int_fraction_repr(self, int_frac):
        """An integer fraction step is stated with its units."""
        assert "3/2 m" in str(int_frac)

    def test_coord_manager_repr(self, hz_1024):
        """The coordinate manager states the exact step too."""
        patch = dc.get_example_patch().update_coords(time=hz_1024[:2000])
        assert "1/1024 s" in str(patch.coords)


class TestStepExact:
    """step_exact on every coordinate kind."""

    def test_range_steps(self):
        """Timedelta and integer steps are exact; float steps are not."""
        assert get_coord(start=T0, step=ONE_S, shape=(3,)).step_exact == 1
        assert get_coord(start=0, stop=10, step=2).step_exact == 2
        assert get_coord(start=0.0, stop=1.0, step=0.1).step_exact is None

    def test_partial_and_array(self):
        """Coordinates without a step have no exact step."""
        assert get_coord(shape=(3,)).step_exact is None
        assert get_coord(data=[1.0, 2.5, 3.0]).step_exact is None

    def test_time_units_are_seconds(self, hz_1024):
        """step_exact of a time coordinate is in seconds."""
        assert hz_1024.step_exact == Fraction(1, 1024)
        ms = get_coord(start=T0, step=np.timedelta64(4, "ms"), shape=(3,))
        assert ms.step_exact == Fraction(4, 1000)


class TestSegments:
    """Exact grids inside segmented coordinates."""

    def test_adjacent_fraction_runs_fuse(self, hz_1024):
        """Adjacent runs of one grid fuse back into it."""
        a, b = hz_1024[:1000], hz_1024[1000:2000]
        out = concat_coords(a, b)
        assert _is_exact(out)
        assert out == hz_1024[:2000]

    def test_off_grid_neighbours_do_not_fuse(self, hz_1024):
        """A run a tick off the grid stays a separate segment."""
        a = hz_1024[:1000]
        b = hz_1024[1000:2000].update_limits(min=_stop(a) + np.timedelta64(1, "ns"))
        out = concat_coords(a, b)
        assert out.runs_count > 1

    def test_same_labels_different_origin_do_not_fuse(self):
        """Labels can align while the ideal origins do not."""
        a = get_coord(start=0, step=(3, 2), shape=(4,))  # 0 1 3 4, stop 6
        b = get_coord(start=6, step=(3, 2), shape=(4,))[:]
        fused = concat_coords(a, b)
        assert _is_exact(fused)
        shifted = _grid_coord((3, 2, 1), start=6, shape=(4,))
        out = concat_coords(a, shifted)
        assert out.runs_count > 1

    def test_segment_dump_round_trip(self, hz_1024):
        """Segments rebuild onto the exact class."""
        seg = concat_coords(hz_1024[:10], hz_1024[20:30])
        assert seg.runs_count > 1
        rebuilt = get_coord(**seg.model_dump())
        assert rebuilt == seg
        assert all(_is_exact(s) for s in rebuilt.segments)


class TestPersistenceGuards:
    """Formats that cannot hold the grid say so instead of rounding it."""

    def test_dasdae_v1_refuses_fraction(self, hz_1024, tmp_path):
        """DASDAE format 1 refuses a fractional step rather than rounding it."""
        patch = dc.get_example_patch().update_coords(time=hz_1024[:2000])
        with pytest.raises(NotImplementedError, match="fractional step"):
            patch.io.write(tmp_path / "frac.h5", "dasdae", file_version="1")

    def test_dasdae_v1_writes_whole_ticks(self, tmp_path):
        """Whole-tick grids round-trip through DASDAE."""
        patch = dc.get_example_patch()
        assert _is_exact(patch.get_coord("time"))
        path = tmp_path / "whole.h5"
        patch.io.write(path, "dasdae", file_version="1")
        assert dc.spool(path)[0].get_coord("time") == patch.get_coord("time")

    def test_xarray_keeps_the_grid(self, hz_1024):
        """A fractional grid travels to xarray and back exactly, not rounded."""
        pytest.importorskip("xarray")
        from dascore.xarray.patch import (  # noqa: PLC0415
            patch_to_xarray,
            xarray_to_patch,
        )

        patch = dc.get_example_patch().update_coords(time=hz_1024[:2000])
        array = patch_to_xarray(patch, lazy_coords=True)
        assert array.xindexes["time"].coordinate == patch.get_coord("time")
        assert np.array_equal(array["time"].values, patch.get_coord("time").values)
        assert xarray_to_patch(array).get_coord("time") == patch.get_coord("time")


class TestValidationErrors:
    """Every refusal of the exact class states why."""

    def test_summary_needs_length(self, hz_1024):
        """An exact summary without a length cannot rebuild."""
        summary = hz_1024.to_summary().model_copy(update=dict(len=None))
        with pytest.raises(CoordError, match="length"):
            summary.to_coord()

    def test_non_time_value_on_time_grid(self):
        """A value that is not a time at all is refused."""
        with pytest.raises(CoordError, match="not an integer or time"):
            get_coord(start=T0, stop="tomorrow", step=(1, 2))

    def test_non_integer_float(self):
        """A non-integer float cannot be a tick of an integer grid."""
        with pytest.raises(CoordError, match="non-integer"):
            get_coord(start=0, stop=10, step=1).update_limits(min=2.5)

    def test_month_unit(self):
        """A month step is not exact; a fraction step resolves to nanoseconds."""
        start = np.datetime64("2020-01", "M")
        from dascore.core.coords import _exact_dtype  # noqa: PLC0415

        assert _exact_dtype(start, None, np.timedelta64(1, "M"), (3,)) is None
        exact = get_coord(start=start, step=(1, 2), shape=(3,))
        assert exact.dtype == np.dtype("datetime64[ns]")

    def test_range_construction_errors(self):
        """The grid fields are checked; what cannot be a range stays a partial."""
        with pytest.raises(CoordError, match="start, stop, and step"):
            get_coord(start=0, step=1)
        with pytest.raises(CoordError, match="positive"):
            _grid_coord((1, -2, 0), start=0, shape=(3,))
        with pytest.raises(CoordError, match="origin_offset"):
            _grid_coord((3, 2, 2), start=0, shape=(3,))
        under_specified = [
            dict(step=1, shape=(3,)),
            dict(start=0, step=1, shape=(2, 3)),
            dict(start=0, step=1, shape=(0,)),
            dict(start=0, shape=(3,)),
        ]
        for kwargs in under_specified:
            assert get_coord(**kwargs)._partial
        coarse = get_coord(start=np.datetime64("2020-01-01"), step=ONE_S, shape=(3,))
        assert not _is_exact(coarse)

    def test_update_limits_step_below_tick(self, int_frac):
        """A new step below one tick is refused."""
        with pytest.raises(CoordError, match="smaller than one tick"):
            int_frac.update_limits(step=(1, 3))

    def test_descending_array_index(self):
        """The vectorized index of a descending whole-tick grid."""
        coord = get_coord(start=10, stop=0, step=-3)  # 10 7 4 1
        probes = np.array([11, 10, 8, 7, 1, 0])
        for forward in (True, False):
            got = coord._get_index(probes, forward=forward)
            expected = [int(_grid(coord).index_of(int(p), forward)) for p in probes]
            assert got.tolist() == expected

    def test_integral_float_is_a_tick(self):
        """A float that is a whole number sits on an integer grid."""
        coord = get_coord(start=0, stop=10.0, step=2)
        assert np.array_equal(coord.values, [0, 2, 4, 6, 8])

    def test_time_units_do_not_convert(self, hz_1024):
        """Time coordinates hand themselves back from unit conversion."""
        assert hz_1024.convert_units("ms") is hz_1024

    def test_float_range_failure_is_still_partial(self):
        """A float range that cannot validate stays a partial, as before."""
        out = get_coord(start=0.0, stop=10.0, step=-1.0, shape=(10,))
        assert out._partial


class TestUnitHelpers:
    """Dispatch details behind the exact grid."""

    def test_mixed_kinds_are_not_exact(self):
        """A time start with a non-time stop is left to the float validator."""
        from dascore.core.coords import _exact_dtype  # noqa: PLC0415

        assert _exact_dtype(T0, "tomorrow", ONE_S, None) is None


class TestFloatRepresentation:
    """Ranges without an exact grid: floats and time in coarser units."""

    @pytest.fixture(scope="class")
    def coarse_time(self):
        """A one-second time range held as a float-style range."""
        start = np.datetime64("2020-01-01T00:00:00", "s")
        coord = get_coord(
            start=start,
            stop=start + np.timedelta64(10, "s"),
            step=np.timedelta64(1, "s"),
        )
        assert not _is_exact(coord)
        return coord

    @pytest.fixture(scope="class")
    def floats(self):
        """A float range."""
        return get_coord(start=0.0, stop=10.0, step=1.0)

    def test_one_element_arrays_unbox(self):
        """One-element arrays are accepted as scalars."""
        coord = get_coord(
            start=np.array([0.0]), stop=np.array([10.0]), step=np.array([2.0])
        )
        assert len(coord) == 5

    def test_one_element_arrays_state_the_scalar_range(self):
        """A one-element start, stop or step builds what its value builds."""
        expected = get_coord(start=0.0, stop=10.0, step=2.0)
        for name in ("start", "stop", "step"):
            kwargs = dict(start=0.0, stop=10.0, step=2.0)
            kwargs[name] = np.array([kwargs[name]])
            coord = get_coord(**kwargs)
            assert coord.data_id == expected.data_id
            assert np.ndim(coord.step) == 0

    def test_needs_three_values(self):
        """Fewer than three of start, stop, step, shape is an error or a partial."""
        with pytest.raises(CoordError, match="start, stop, and step"):
            get_coord(start=0.0, step=1.0)
        assert get_coord(start=0.0, step=1.0, shape=(2, 3))._partial
        from_stop = get_coord(stop=10.0, step=1.0, shape=(10,))
        assert from_stop[0] == 0.0

    def test_zero_step(self):
        """A zero float step is a single repeated label."""
        coord = get_coord(start=5.0, stop=5.0, step=0.0)
        assert np.array_equal(coord.select((4.0, 6.0))[0].values, [5.0])

    def test_float_limit_on_integer_grid(self):
        """An integer grid accepts a whole-number float limit."""
        coord = get_coord(start=0, stop=10, step=1)
        assert coord.update_limits(min=2.0).min() == 2

    def test_getitem(self, coarse_time, floats):
        """Integer and slice indexing."""
        assert coarse_time[3] == coarse_time[0] + np.timedelta64(3, "s")
        assert np.array_equal(coarse_time[2:5].values, coarse_time.values[2:5])
        assert np.array_equal(floats[::3].values, [0.0, 3.0, 6.0, 9.0])
        with pytest.raises(IndexError):
            _ = coarse_time[10]

    def test_index_values(self, coarse_time, floats):
        """Requested samples evaluate on the same grid as values."""
        assert np.array_equal(
            coarse_time._get_index_values([0, 9]), coarse_time.values[[0, 9]]
        )
        assert np.array_equal(floats._get_index_values([0, 9]), [0.0, 9.0])

    def test_time_units_fixed(self, coarse_time):
        """Time coordinates do not convert units."""
        assert coarse_time.convert_units("ms") is coarse_time

    def test_zero_d_array_bound(self, floats):
        """A 0-d array bound is unboxed."""
        assert floats._get_index(np.array(4.0)) == 4

    def test_update_limits(self, coarse_time, floats):
        """Translation, both limits, and the three-argument error."""
        assert floats.update_limits(max=20.0).values.tolist() == list(range(11, 21))
        both = floats.update_limits(min=2.0, max=8.0)
        assert len(both) == 10 and _stop(both) == 8.0
        assert coarse_time.update_limits(max=coarse_time[0]).max() == coarse_time[0]
        with pytest.raises(ValueError, match="At most two"):
            floats.update_limits(min=0.0, max=1.0, step=1.0)

    def test_out_of_bounds_index(self, floats):
        """Positions past the ends of a float range use the step."""
        assert floats.get_next_index(12.0, allow_out_of_bounds=True) == 12

    def test_tile_offsets(self, coarse_time):
        """Tile offsets on a coarse time range step from the first sample."""
        from dascore.proc.tile_apply import _offset_values  # noqa: PLC0415

        out = _offset_values(coarse_time, np.array([0, 2]))
        assert np.array_equal(out, coarse_time.values[[0, 2]])

    def test_select_and_sort(self, coarse_time):
        """Selection and sorting work as they always have."""
        one = np.timedelta64(1, "s")
        sub, sl = coarse_time.select((coarse_time[0] + one, coarse_time[0] + 3 * one))
        assert sl == slice(1, 4) and len(sub) == 3
        rev, _ = coarse_time.sort(reverse=True)
        assert rev.values[0] == coarse_time.max()

    def test_pad_extends(self, floats):
        """Padding a float range extends it by whole steps."""
        patch = dc.get_example_patch().update_coords(distance=floats.change_length(300))
        out = patch.pad(distance=(2, 1), expand_coords=True)
        assert out.get_coord("distance").min() == -2.0


class TestReviewFindings:
    """Consumers that rebuilt from the rounded step now stay on the grid."""

    def test_summary_round_trip_of_odd_grid(self):
        """A grid with a fractional origin survives the summary."""
        coord = get_coord(start=T0, step=(3, 2 * 10**9), shape=(6,))[1:]
        rebuilt = coord.to_summary().to_coord()
        assert np.array_equal(rebuilt.values, coord.values)
        assert rebuilt == coord

    def test_pad_extends_the_grid(self, hz_1024):
        """Padding a fractional grid keeps every existing label."""
        patch = dc.get_example_patch().update_coords(time=hz_1024[:2000])
        out = patch.pad(time=(3, 1), expand_coords=True)
        time = out.get_coord("time")
        assert time.step_exact == Fraction(1, 1024)
        assert time.min() == T0 - 3 * ONE_S
        assert np.array_equal(time.values[3072:5072], hz_1024[:2000].values)

    def test_halfway_count_parity(self):
        """A span of 1.05 steps rounds as a float did: to two samples."""
        assert len(get_coord(start=0, stop=21, step=20)) == 2
        assert len(get_coord(start=0.0, stop=21.0, step=20.0)) == 2

    def test_step_update_redispatches(self):
        """A step the grid cannot hold hands over to the class that can."""
        floats = get_coord(start=0, stop=10, step=1).update_limits(step=0.5)
        assert not _is_exact(floats) and floats.step == 0.5
        moved = get_coord(start=0, stop=10, step=1).update_limits(step=0.5, min=1)
        assert not _is_exact(moved) and moved.min() == 1 and moved.step == 0.5
        coarse = get_coord(
            start=np.datetime64("2020-01-01", "ms"),
            step=np.timedelta64(1, "ms"),
            shape=(4,),
        )
        assert not _is_exact(coarse)
        exact = get_coord(start=T0, step=np.timedelta64(1, "ms"), shape=(4,))
        finer = exact.update_limits(step=np.timedelta64(500, "us"))
        assert finer.step_exact == Fraction(1, 2000) and len(finer) == 4

    def test_sample_count_uses_exact_step(self, hz_1024):
        """A second at 1024 Hz is 1024 samples, not 1025."""
        assert hz_1024.get_sample_count(1) == 1024
        assert hz_1024.get_sample_count(dc.to_timedelta64(0.5)) == 512
        assert hz_1024.get_sample_count(np.timedelta64(1, "ns")) == 1
        assert get_coord(start=0, stop=10, step=1).get_sample_count(0.1) == 1

    def test_out_of_bounds_index_uses_grid(self):
        """Positions past the ends come from the grid, not the rounded step."""
        coord = get_coord(start=0, step=(3, 2), shape=(5,))  # 0 1 3 4 6
        assert coord.get_next_index(9, allow_out_of_bounds=True) == 6
        assert coord.get_next_index(-3, allow_out_of_bounds=True) == -2

    def test_tile_offsets_on_grid(self, hz_1024):
        """Tile coordinates evaluate offsets on the exact grid."""
        from dascore.proc.tile_apply import _offset_values  # noqa: PLC0415

        out = _offset_values(hz_1024, np.array([0, 1024, 1025]))
        assert out[1] == T0 + ONE_S
        assert np.array_equal(out, hz_1024.values[[0, 1024, 1025]])


class TestSecondReviewRound:
    """Findings from the PR review."""

    def test_decimate_keeps_grid(self, hz_1024):
        """Decimating a patch on a fractional grid keeps the exact grid."""
        patch = dc.get_example_patch().update_coords(time=hz_1024[:2000])
        out = patch.decimate(time=3, filter_type=None)
        time = out.get_coord("time")
        assert _is_exact(time)
        assert time.step_exact == Fraction(3, 1024)
        assert np.array_equal(time.values, hz_1024.values[:2000:3])

    def test_index_with_slice_and_array(self, hz_1024):
        """index() with a slice keeps the grid; arrays go through values."""
        assert hz_1024.index(slice(1, 10, 2)) == hz_1024[1:10:2]
        out = hz_1024.index(np.array([1, 5, 9]))
        assert np.array_equal(out.values, hz_1024.values[[1, 5, 9]])

    def test_coord_range_uses_exact_end(self):
        """The extended range reaches the exact exclusive end."""
        coord = get_coord(start=T0, step=(1, 1024), shape=(1024,))
        assert coord.coord_range() == np.timedelta64(1, "s")
        assert coord[::-1].coord_range() == np.timedelta64(1, "s")
        assert coord.coord_range(extend=False) == coord.max() - coord.min()

    def test_huge_bounds(self):
        """Bounds past the int64 range select the whole coordinate or nothing."""
        coord = get_coord(start=0, stop=10, step=1)
        sub, _ = coord.select((np.uint64(2**63 + 1), None))
        assert sub._partial
        sub, _ = coord.select((2**70, None))
        assert sub._partial
        sub, _ = coord.select((-(2**70), 2**70))
        assert sub == coord

    def test_dasdae_refuses_before_writing(self, hz_1024, tmp_path):
        """A refused write leaves the existing file untouched."""
        path = tmp_path / "keep.h5"
        good = dc.get_example_patch()
        good.io.write(path, "dasdae", file_version="1")
        bad = good.update_coords(time=hz_1024[:2000])
        with pytest.raises(NotImplementedError, match="fractional step"):
            bad.io.write(path, "dasdae", file_version="1")
        assert dc.spool(path)[0] == good

"""Tests for time variables."""

from __future__ import annotations

import warnings
from datetime import date, datetime, timedelta
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

import dascore as dc
from dascore.compat import random_state
from dascore.exceptions import TimeError, TimeOverflowError, UnitError

try:
    import pyarrow
except ImportError:
    pyarrow = None
from dascore.utils.time import (
    is_datetime64,
    is_timedelta64,
    to_datetime64,
    to_exact_fraction,
    to_float,
    to_int,
    to_timedelta64,
)


class Dummy:
    """A dummy class for testing dispatching."""

    pass


class TestToDateTime64:
    """Tests for converting things to datetime64."""

    date_strs = ("1970-01-01", "2020-01-03T05:22:11.123123345", "2017-09-18T01")

    def test_float_array(self):
        """Ensure basic tests work."""
        date_strs = ["2015-01-01", "2020-03-01T21:10:10", "1970-01-02"]
        input_datetime64 = np.array(date_strs, dtype="datetime64[ns]")
        # convert to float (ns) then divide by e9 to get float in seconds
        float_array = input_datetime64.astype(np.float64) / 1_000_000_000
        out = to_datetime64(float_array)
        assert np.all(input_datetime64 == out)

    def test_float_array_preserves_ns_offsets(self):
        """Float datetimes should preserve representable nanosecond offsets."""
        expected = np.array(["2026-06-03T15:18:13.422442752"], dtype="datetime64[ns]")
        float_array = expected.astype(np.float64) / 1_000_000_000
        out = to_datetime64(float_array)
        assert np.all(expected == out)

    def test_single_float(self):
        """Ensure a single float can be converted to datetime."""
        out = to_datetime64(1.0)
        assert isinstance(out, np.datetime64)
        assert out == np.datetime64("1970-01-01T00:00:01.00000", "ns")

    def test_string(self):
        """Test for converting a string to a datetime object."""
        for time_str in self.date_strs:
            out = to_datetime64(time_str)
            assert isinstance(out, np.datetime64)
            assert time_str in str(out)

    def test_str_array(self):
        """Tests for converting an array of strings."""
        out = to_datetime64(self.date_strs)
        assert len(out) == len(self.date_strs)
        for el, datestr in zip(out, self.date_strs):
            assert datestr in str(el)

    def test_datetime64_array(self):
        """Tests for inputting datetime64."""
        array = to_datetime64(self.date_strs)
        out = to_datetime64(array)
        for el, datestr in zip(out, self.date_strs):
            assert datestr in str(el)

    def test_datetime64(self):
        """A datetime64 should remain thus and equal."""
        d_time = to_datetime64("2020-01-01")
        out = to_datetime64(d_time)
        assert d_time == out

    def test_none(self):
        """None should return NaT."""
        out = to_datetime64(None)
        assert pd.isnull(out)

    def test_pandas_nat(self):
        """Pandas NaT should return numpy NaT."""
        out = to_datetime64(pd.NaT)
        assert pd.isnull(out)

    def test_pandas_timestamp(self):
        """Ensure a timestamp returns the datetime64."""
        ts = pd.Timestamp("2020-01-03")
        expected = ts.to_datetime64()
        out = to_datetime64(ts)
        assert out == expected

    def test_non_ns_datetime64(self):
        """Tests that a non-nano second datetime gets converted to one."""
        datetimes = [
            np.datetime64("2011-01-01", "s"),
            np.datetime64("2011-01-01", "ms"),
            np.datetime64("2011-01-01", "ns"),
        ]
        expected = np.datetime64("2011-01-01", "ns")
        for dt in datetimes:
            out = to_datetime64(dt)
            assert out == expected
            # check string rep to ensure precision matches
            assert str(out) == str(expected)

    def test_array_with_all_nan(self):
        """Tests for NaN in array."""
        array = np.array([None, None])
        out = to_datetime64(array)
        assert pd.isnull(out).all()

    def test_array_with_one_nan(self):
        """Tests for NaN in array."""
        array = np.array([None, 1.2])
        out = to_datetime64(array)
        assert pd.isnull(out[0]) and not pd.isnull(out[1])

    def test_one_nan_one_timestamp(self):
        """Ensure (None, TimeStamp) works."""
        array = (None, pd.Timestamp("2020-01-01"))
        out = to_datetime64(array)
        assert len(out) == 2
        assert pd.isnull(out[0])
        assert out[1] == array[1]

    def test_str_tuples(self):
        """Ensure tuples of datetime strings can also be converted."""
        out1 = to_datetime64((None, "2011-01-01"))
        out2 = to_datetime64(("2011-01-01", None))
        assert pd.isnull(out2[1]) and pd.isnull(out1[0])
        assert out1[1] == out2[0]

    def test_zero_dimensional_array(self):
        """Ensure a zero-dimensional array of a datetime is just unpacked."""
        ar = np.array("2011-08-12", dtype="datetime64[ns]")
        out = to_datetime64(ar)
        assert isinstance(out, np.datetime64)

    def test_negative_float(self):
        """Negative floats should be a symmetric operation."""
        floats_to_test = [0.1, 10.0, 10.001, 100.0, 0, np.inf]
        for val in floats_to_test:
            out = to_datetime64(-val)
            expected = to_datetime64(0) - to_timedelta64(val)
            assert out == expected or (pd.isnull(out) and pd.isnull(expected))

    def test_negative_int(self):
        """Negative ints should be a symmetric operation."""
        floats_to_test = [0, 10, 100]
        for val in floats_to_test:
            out = to_datetime64(-val)
            expected = to_datetime64(0) - to_timedelta64(val)
            assert out == expected or (pd.isnull(out) and pd.isnull(expected))

    def test_datetime_non_ns_array(self):
        """Non-ns datetime arrays should be converted to ns precision."""
        ar = np.atleast_1d(np.datetime64("2012-01-01"))
        out = to_datetime64(ar)
        assert out.dtype == np.dtype("<M8[ns]")

    def test_series(self):
        """Ensure a series of datetime64 works."""
        ser = pd.Series(to_datetime64(["2020-01-12", "2024-01-02"]))
        out = to_datetime64(ser)
        assert out.equals(ser)

    def test_datetime(self):
        """Ensure datetime works."""
        dt = datetime.fromisoformat("2021-01-02")
        out = to_datetime64(dt)
        assert isinstance(out, np.datetime64)
        assert out == to_datetime64("2021-01-02")

    def test_date(self):
        """Ensure a date works, being the instant its day starts."""
        out = to_datetime64(date.fromisoformat("2021-01-02"))
        assert isinstance(out, np.datetime64)
        assert out == to_datetime64("2021-01-02")

    def test_date_does_not_shadow_datetime(self):
        """A datetime is a date, so it must keep its own handler."""
        stamp = datetime.fromisoformat("2021-01-02T03:04:05")
        assert to_datetime64(stamp) == to_datetime64("2021-01-02T03:04:05")

    @pytest.mark.parametrize("iso", ["2500-01-01", "1000-01-01"])
    def test_date_outside_the_representable_range(self, iso):
        """A datetime64 wraps silently, so such a date is refused."""
        with pytest.raises(ValueError, match="outside the range"):
            to_datetime64(date.fromisoformat(iso))

    @pytest.mark.parametrize("iso", ["2262-04-11", "1677-09-22"])
    def test_the_outermost_representable_days(self, iso):
        """The check refuses what wraps without refusing what does not."""
        assert to_datetime64(date.fromisoformat(iso)) == to_datetime64(iso)

    def test_unsupported_type(self):
        """Ensure unsupported types raise."""
        with pytest.raises(NotImplementedError):
            to_datetime64(Dummy())

    def test_immutable_inputs(self):
        """Ensure immutable array inputs work."""
        # See #575.
        array_no_nan = random_state.random(100)
        array_nan = random_state.random(100)
        array_nan[10] = np.nan

        for array in [array_no_nan, array_nan]:
            array.setflags(write=False)
            time = to_datetime64(array_no_nan)
            assert np.issubdtype(time.dtype, "M8")

    @pytest.mark.parametrize(
        "time_str, expected",
        [
            ("2019-10-10T15:58:50.340+01:00", "2019-10-10T14:58:50.340"),
            ("2019-10-10T15:58:50.123456789+01:00", "2019-10-10T14:58:50.123456789"),
            ("2019-10-10T23:30:00-0530", "2019-10-11T05:00:00"),
            ("2019-10-10T15:58:50Z", "2019-10-10T15:58:50"),
            ("2019-10-10T15:58:50+00:00", "2019-10-10T15:58:50"),
            ("2019-10-10T15+01:00", "2019-10-10T14:00"),
        ],
    )
    def test_string_with_utc_offset(self, time_str, expected):
        """A UTC offset is applied without a warning."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = to_datetime64(time_str)
        assert out == np.datetime64(expected, "ns")

    def test_string_array_with_utc_offset(self):
        """An array of offset strings converts like each string, without a warning."""
        strs = np.array([["2019-10-10T15:58:50+01:00", "2019-10-10T23:30:00.5-0530"]])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = to_datetime64(strs)
        expected = np.array([[to_datetime64(x) for x in strs[0]]])
        assert np.array_equal(out, expected)

    @pytest.mark.parametrize(
        "time_str",
        [
            "+01:00",
            "nat+01:00",
            "2019-10-10-05",
            "2019-10-10+0100",
            "2019-10-10T15:58:50+01:60",
            "2019-10-10T15:58:50+24:00",
            "2019-10-10T15:58:50+25:00",
            "2019-10-10T15:58:50+01:99",
            "2019-10-10T15:58:50+01:",
            "2019-10-10T15:58:50 +0100",
            "2019-10-10T15:58:50Z+01:00",
        ],
    )
    @pytest.mark.filterwarnings("ignore:no explicit representation of timezones")
    def test_malformed_utc_offset_raises(self, time_str):
        """An offset without a time before it, or out of bounds, is rejected."""
        with pytest.raises(ValueError):
            to_datetime64(time_str)

    def test_expanded_year_is_not_an_offset(self):
        """A signed expanded year is not read as an offset."""
        out = to_datetime64("+002019-10-10")
        assert out == np.datetime64("2019-10-10", "ns")

    def test_timezone_aware_datetime_index(self):
        """A timezone-aware DatetimeIndex converts to UTC."""
        idx = pd.date_range(
            "2018-03-28 02:00", periods=2, freq="5s", tz="Europe/Amsterdam"
        )
        out = to_datetime64(idx)
        expected = np.array(["2018-03-28T00:00:00", "2018-03-28T00:00:05"])
        assert out.dtype == np.dtype("datetime64[ns]")
        assert np.all(out == expected.astype("datetime64[ns]"))

    def test_timedelta_array(self):
        """Ensure timedelta arrays can be converted to datetime64."""
        td = to_timedelta64(random_state.random(100))
        out = to_datetime64(td)
        assert np.issubdtype(out.dtype, "M8")

    def test_pandas_string_array(self):
        """Ensure pandas StringArray converts to datetime64[ns]."""
        arr = pd.array(self.date_strs, dtype="string")
        out = to_datetime64(arr)
        expected = np.array([dc.to_datetime64(x) for x in self.date_strs]).astype(
            "datetime64[ns]"
        )
        assert np.all(out == expected)

    @pytest.mark.skipif(pyarrow is None, reason="pyarrow is not installed")
    def test_arrow_backed_string_array(self):
        """Which backing pandas gives text is not the caller's choice."""
        arr = pd.array(self.date_strs, dtype="string[pyarrow]")
        out = to_datetime64(arr)
        expected = np.array([dc.to_datetime64(x) for x in self.date_strs]).astype(
            "datetime64[ns]"
        )
        assert np.all(out == expected)


class TestDatetimePairs:
    """Rows of times, as the windows of a selection are given."""

    @pytest.mark.parametrize(
        "values",
        [
            [[0, 10], [20, 30]],
            [[0.5, np.nan], [np.inf, 1]],
            [[0, 10]],
            [["1970-01-01", "1970-01-02"]],
            [[[1, 2], [3, 4]]],
        ],
    )
    @pytest.mark.parametrize("kind", [list, tuple, np.array])
    def test_pairs(self, values, kind):
        """Each value converts as it does alone."""
        out = to_datetime64(kind(values))
        flat = [to_datetime64(x) for x in np.ravel(values)]
        assert out.shape == np.shape(values)
        assert out.dtype == "datetime64[ns]"
        assert np.array_equal(out.ravel(), flat, equal_nan=True)

    @pytest.mark.parametrize("shape", [(0, 2), (2, 0), (0,)])
    def test_no_pairs(self, shape):
        """No values make no times."""
        out = to_datetime64(np.empty(shape))
        assert out.shape == shape and out.dtype == "datetime64[ns]"


class TestToTimeDelta64:
    """Tests for creating timedeltas."""

    @pytest.fixture(
        params=(
            np.timedelta64(1, "ns"),
            np.timedelta64(10, "s"),
            np.timedelta64(63, "ms"),
        )
    )
    def timedelta64(self, request):
        """Return the parametrized timedeltas."""
        return request.param

    def test_single_float(self):
        """Ensure a single float is converted to timedelta."""
        out = to_timedelta64(1.0)
        assert out == np.timedelta64(1_000_000_000, "ns")

    def test_float_array(self):
        """Ensure an array of floats can be converted to ns timedelta."""
        ar = [1.0, 0.000000001, 0.001]
        expected = np.array([1 * 10**9, 1, 1 * 10**6], "timedelta64[ns]")
        out = to_timedelta64(ar)
        assert np.all(out == expected)

    def test_timedelta64_array(self):
        """Ensure passing timedelta array works."""
        expected = np.array([1 * 10**9, 1, 1 * 10**6], "timedelta64[s]").astype(
            "timedelta64[ns]"
        )
        out = to_timedelta64(expected)
        assert np.equal(out, expected).all()

    def test_timedelta64(self):
        """Test for passing a time delta."""
        td = to_timedelta64(123)
        out = np.timedelta64(123, "s")
        out2 = to_timedelta64(out)
        assert out == td == out2

    def test_np_timedelta64_normalizes_to_ns(self, timedelta64):
        """Ensure numpy timedelta64 input is normalized to ns precision."""
        out = to_timedelta64(timedelta64)
        assert out.dtype == np.dtype("timedelta64[ns]")

    def test_pandas_time_delta(self):
        """Ensure pandas timedelta still works."""
        expected = np.timedelta64(1, "s")
        pandas_time_delta = pd.Timedelta(1, "s")
        out = to_timedelta64(pandas_time_delta)
        assert expected == out

    def test_str_roundtrip(self, timedelta64):
        """Ensure the output of str(timedelta64) is valid input."""
        obj_str = str(timedelta64)
        assert timedelta64 == to_timedelta64(obj_str)

    def test_array_with_all_nan(self):
        """Tests for NaN in array."""
        array = np.array([None, None])
        out = to_timedelta64(array)
        assert pd.isnull(out).all()

    def test_array_with_one_nan(self):
        """Tests for NaN in array."""
        array = np.array([None, 1.2])
        out = to_timedelta64(array)
        assert pd.isnull(out[0]) and not pd.isnull(out[1])

    def test_zero_dimensional_array(self):
        """A degenerate array should be unpacked."""
        array1 = np.array("1", dtype="timedelta64[s]")
        assert isinstance(to_timedelta64(array1), np.timedelta64)
        array2 = np.array(1, dtype="timedelta64[s]")
        assert isinstance(to_timedelta64(array2), np.timedelta64)

    def test_negative_float(self):
        """Negative floats should be a symmetric operation."""
        floats_to_test = [0.1, 10.0, 10.001, 100.0, 0, np.inf]
        for val in floats_to_test:
            out = to_timedelta64(-val)
            expected = -to_timedelta64(abs(val))
            assert out == expected or (pd.isnull(out) and pd.isnull(expected))

    def test_negative_example_uses_timedelta_function(self):
        """The negative-number example should demonstrate to_timedelta64."""
        assert "dc.to_timedelta64(-10.5)" in to_timedelta64.__doc__

    def test_negative_int(self):
        """Negative ints should be a symmetric operation."""
        floats_to_test = [1, 10, 100]
        for val in floats_to_test:
            out = to_timedelta64(-val)
            expected = -to_timedelta64(abs(val))
            assert out == expected or (pd.isnull(out) and pd.isnull(expected))

    def test_timedelta(self):
        """Ensure python timedelta can convert to numpy timedelta64."""
        td = timedelta(hours=1)
        out = to_timedelta64(td)
        assert isinstance(out, np.timedelta64)
        assert out == to_timedelta64(3600)

    def test_series(self):
        """A Series converts to timedeltas without losing its index."""
        ser = pd.Series([1.0, 2.0], index=["first", "second"])
        out = to_timedelta64(ser)
        expected = pd.Series(to_timedelta64(ser.values), index=ser.index)
        pd.testing.assert_series_equal(out, expected)

    def test_pandas_string_array(self):
        """Ensure pandas StringArray converts to timedelta64[ns]."""
        arr = pd.array(["1s", "2s", None], dtype="string")
        out = to_timedelta64(arr)
        expected = np.array(
            [
                np.timedelta64(1, "s"),
                np.timedelta64(2, "s"),
                np.timedelta64("NaT", "ns"),
            ]
        ).astype("timedelta64[ns]")
        assert np.all(out[:2] == expected[:2])
        assert pd.isnull(out[2])

    @pytest.mark.skipif(pyarrow is None, reason="pyarrow is not installed")
    def test_arrow_backed_string_array(self):
        """A string column is arrow-backed wherever pyarrow is installed."""
        arr = pd.array(["1s", "2s"], dtype="string[pyarrow]")
        out = to_timedelta64(arr)
        assert np.all(out == np.array([1, 2]).astype("timedelta64[s]"))

    def test_unsupported_type(self):
        """Ensure unsupported types raise."""
        with pytest.raises(NotImplementedError):
            to_timedelta64(Dummy())

    def test_bad_str(self):
        """Raises if an un-parsable string is passed."""
        msg = "Could not convert"
        with pytest.raises(TimeError, match=msg):
            to_timedelta64("a bad string")
        with pytest.raises(TimeError, match=msg):
            to_timedelta64("abadstring")

    @pytest.mark.parametrize(
        "text, nanoseconds",
        [
            ("2 s", 2 * 10**9),
            ("-2 s", -2 * 10**9),
            ("1.5 seconds", 1_500_000_000),
            ("-0.1 second", -100_000_000),
            ("1.5e3 s", 1500 * 10**9),
            ("10 ms", 10**7),
            ("0.29 s", 290_000_000),
            ("10 us", 10**4),
            ("7 ns", 7),
            ("10 µs", 10**4),
            ("5 min", 300 * 10**9),
            ("2 d", 172_800 * 10**9),
            ("10_000_000_000_000_001 nanoseconds", 10**16 + 1),
            ("10000000000000001 ns", 10**16 + 1),
            ("8640000.000000001 seconds", 8_640_000 * 10**9 + 1),
            ("2 h", 7200 * 10**9),
            ("0.5 days", 43_200 * 10**9),
            ("1000000000000000001 nanoseconds", 10**18 + 1),
        ],
    )
    def test_number_and_unit(self, text, nanoseconds):
        """A number and a unit of time are read, in words or as a symbol."""
        out = to_timedelta64(text)
        assert out == np.timedelta64(nanoseconds, "ns")
        assert out.dtype == "timedelta64[ns]"

    @pytest.mark.parametrize(
        "text",
        [
            *("2s", "5", "x seconds", "x s", "2 bob", "50 Hz", "5 m", "5 3"),
            *("nan seconds", "inf s"),
            *("1,5 s", "2 s s", "1970-01-01 00:00:03", "3 00:00:03", "2 degC"),
        ],
    )
    def test_not_a_duration(self, text):
        """Other text raises an error which repeats it."""
        with pytest.raises(TimeError, match=f"Could not convert {text}"):
            to_timedelta64(text)

    @pytest.mark.parametrize("unit", ["year", "month", "week", "day", "s", "ns"])
    def test_decimal_count(self, unit):
        """A decimal count of a unit is that of the whole one."""
        assert to_timedelta64(f"3.0 {unit}") == to_timedelta64(f"3 {unit}")

    def test_single_precision(self):
        """Seconds in single precision convert as they do alone."""
        values = np.array([[0, 60], [0.29, 4097]], dtype="float32")
        for func in (to_timedelta64, to_datetime64):
            wanted = [func(x) for x in values.ravel()]
            for array in (values, values.ravel()):
                assert func(array).ravel().tolist() == np.array(wanted).tolist()

    @pytest.mark.parametrize(
        "text", ["1000 years", "1e9 days", "1e999999999 s", "9" * 30 + " s"]
    )
    def test_long_duration(self, text):
        """A duration past what nanoseconds hold says so."""
        with pytest.raises(TimeOverflowError, match="outside the range"):
            to_timedelta64(text)

    @pytest.mark.parametrize("values", [[[0, 10], [20, 30]], [[0.5, np.nan]]])
    def test_pairs(self, values):
        """Pairs of numbers become pairs of durations."""
        out = to_timedelta64(values)
        flat = [to_timedelta64(x) for x in np.ravel(values)]
        assert out.shape == np.shape(values)
        assert np.array_equal(out.ravel(), flat, equal_nan=True)
        assert to_timedelta64(np.empty((0, 2))).shape == (0, 2)
        assert to_timedelta64(np.empty((2, 0))).shape == (2, 0)

    def test_nat(self):
        """Ensure we can initiate NaT."""
        out1 = to_timedelta64("NaT")
        out2 = to_timedelta64("nat")
        assert pd.isnull(out1)
        assert pd.isnull(out2)

    def test_none_nat_no_warnings(self):
        """None should return a typed NaT without warnings."""
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            out = to_timedelta64(None)
        assert pd.isnull(out)
        assert not record
        assert out.dtype == np.dtype("timedelta64[ns]")

    def test_nat_array(self):
        """Ensure an array of NaT works."""
        ar = np.array([to_timedelta64("NaT")] * 4)
        out = to_timedelta64(ar)
        assert np.all(pd.isnull(out))

    @pytest.mark.filterwarnings(
        "error:The 'generic' unit for NumPy timedelta is deprecated:DeprecationWarning"
    )
    def test_null_values_use_explicit_timedelta_unit(self):
        """Null-like values should not create generic-unit timedeltas."""
        assert pd.isnull(to_timedelta64(None))
        assert pd.isnull(to_timedelta64("NaT"))

        out = to_timedelta64([None, 1.0])

        assert out.dtype == np.dtype("timedelta64[ns]")
        assert pd.isnull(out[0])
        assert out[1] == np.timedelta64(1, "s")

    def test_non_finite_values_are_nat(self):
        """Infinite and NaN values should not overflow during conversion."""
        out = to_timedelta64([np.inf, -np.inf, np.nan, 1.0])

        assert out.dtype == np.dtype("timedelta64[ns]")
        assert np.all(pd.isnull(out[:3]))
        assert out[3] == np.timedelta64(1, "s")

    def test_array_of_datetimes(self, random_patch):
        """Ensure datetime64 array can be converted to timedelta array."""
        dt_array = random_patch.get_coord("time").values
        out = to_timedelta64(dt_array)
        assert np.all(out.astype(np.int64) == dt_array.astype(np.int64))

    def test_immutable_inputs(self):
        """Ensure immutable array inputs work."""
        # See #575.
        array_no_nan = random_state.random(100)
        array_nan = random_state.random(100)
        array_nan[10] = np.nan

        for array in [array_no_nan, array_nan]:
            array.setflags(write=False)
            time = to_timedelta64(array_no_nan)
            assert np.issubdtype(time.dtype, "m8")

    @pytest.mark.parametrize("unit", ("D", "s", "ms", "ns"))
    def test_datetime_array_is_epoch_offset(self, unit):
        """A datetime becomes its offset from the epoch, whatever its unit."""
        value = np.datetime64("2020-01-01", unit)
        expected = np.timedelta64(1577836800, "s")
        assert to_timedelta64(np.array([value])) == expected
        assert to_timedelta64(np.array(value)) == expected

    @pytest.mark.parametrize("unit", ("Y", "M"))
    def test_multiple_of_calendar_unit(self, unit):
        """A multiple of years or months (2M) converts as that many of them."""
        expected = to_timedelta64(np.array([2, 6], dtype=f"m8[{unit}]"))
        doubled = np.array([1, 3], dtype=f"m8[2{unit}]")
        assert np.array_equal(to_timedelta64(doubled), expected)
        assert to_timedelta64(doubled[0]) == expected[0]


class TestNanosecondRange:
    """Times a nanosecond count cannot hold raise rather than wrap (#890)."""

    @pytest.mark.parametrize(
        "value",
        [
            "2500-01-01",
            "2500",  # parsed in years, which numpy wraps through the calendar
            "2500-01-01T00:00:00.000000000",  # parsed straight into ns
            "2262-04-11T23:47:16.854775808",  # one ns past the last valid
            "1677-09-21T00:12:43.145224192",  # wraps onto the NaT sentinel
            "2262-04-11T23:47:16.854775807-05:00",  # past once in UTC
            np.array(["2020-01-01", "2500-01-01"]),
            np.array(["2020-01-01", "2500-01-01T00:00:00.000000000"]),
            np.array(["2500-01-01"], dtype=object),
            pd.array(["2020-01-01", "2500-01-01"], dtype="string"),
            np.datetime64("2500-01-01", "D"),
            np.array([530], dtype="datetime64[Y]"),
            datetime(2500, 1, 1),
            pd.Timestamp("2500-01-01"),
            2e10,
            -9_223_372_036.854775808,  # rounds onto the NaT sentinel
            1e308,  # its nanoseconds overflow a float
            np.array([np.iinfo(np.int64).max / 1e9]),
        ],
    )
    def test_datetime_raises(self, value):
        """Every spelling of an out of range time raises."""
        with pytest.raises(TimeOverflowError, match="outside the range"):
            to_datetime64(value)

    @pytest.mark.parametrize(
        "value",
        [
            1e12,
            -1e308,  # its nanoseconds overflow a float
            np.array([1e12]),
            np.array([9_223_372_037]),
            np.array([np.iinfo(np.int64).min]),
            np.timedelta64(1000, "Y"),
            timedelta(days=200_000),
            "1000 years",
            pd.Timedelta(np.timedelta64(200_000, "D")),
            np.array([300], dtype="timedelta64[Y]"),
            np.array([2**62], dtype="timedelta64[2ns]"),
            np.array([530], dtype="datetime64[Y]"),
        ],
    )
    def test_timedelta_raises(self, value):
        """Durations past about 292 years raise."""
        with pytest.raises(TimeOverflowError, match="outside the range"):
            to_timedelta64(value)

    @pytest.mark.parametrize(
        "iso",
        [
            "2262-04-11T23:47:16.854775807",
            "1677-09-21T00:12:43.145224193",
            "2262-04-11",
            "1677-09-22",
        ],
    )
    def test_outermost_values_convert(self, iso):
        """The edges of the range are still representable."""
        expected = np.datetime64(iso, "ns")
        assert to_datetime64(iso) == expected
        assert to_datetime64(np.array([iso]))[0] == expected

    def test_offset_into_range_converts(self):
        """An offset moving a written time into the range is not an overflow."""
        out = to_datetime64("2262-04-12T04:47:16.854775807+05:00")
        assert out == np.datetime64("2262-04-11T23:47:16.854775807", "ns")

    def test_nat_and_nanoseconds_together(self):
        """A NaT string next to nanosecond text stays NaT."""
        out = to_datetime64(np.array(["NaT", "2020-01-01T00:00:00.123456789"]))
        assert np.isnat(out[0])
        assert out[1] == np.datetime64("2020-01-01T00:00:00.123456789", "ns")

    def test_whole_seconds_at_the_edge(self):
        """The last whole second each way fits."""
        out = to_timedelta64(np.array([9_223_372_036, -9_223_372_036]))
        assert np.array_equal(
            out.astype(np.int64) // 10**9, [9_223_372_036, -9_223_372_036]
        )

    def test_results_are_nanoseconds(self):
        """Inputs in coarser units come back in ns."""
        assert to_datetime64(pd.Timestamp("2020-01-01")).dtype == "datetime64[ns]"
        assert to_timedelta64(timedelta(days=1)).dtype == "timedelta64[ns]"
        assert to_timedelta64(pd.Timedelta(days=1)).dtype == "timedelta64[ns]"
        assert to_timedelta64("2 days").dtype == "timedelta64[ns]"

    def test_finer_than_nanoseconds_truncates(self):
        """Text with more than nine fractional digits truncates to ns."""
        expected = np.datetime64("2020-01-01T00:00:00.123456789", "ns")
        assert to_datetime64("2020-01-01T00:00:00.1234567891") == expected
        assert (
            to_datetime64(np.array(["2020-01-01T00:00:00.1234567891"]))[0] == expected
        )

    @pytest.mark.parametrize("text", ["NaT", "nat", ""])
    def test_nat_strings(self, text):
        """Text naming no time is NaT, without numpy's unitless warning."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert np.isnat(to_datetime64(text))

    def test_empty_arrays(self):
        """Empty arrays have nothing to bound and still convert."""
        assert to_datetime64(np.array([])).dtype == "datetime64[ns]"
        assert to_timedelta64(np.array([])).dtype == "timedelta64[ns]"

    def test_pandas_strings_with_offset(self):
        """Pandas parses an offset to an aware time; it comes back as UTC."""
        text = pd.array(["2020-01-01T01:00:00+01:00"], dtype="string")
        assert to_datetime64(text)[0] == np.datetime64("2020-01-01T00:00", "ns")

    def test_still_an_overflow_error(self):
        """Handlers written for numpy's OverflowError keep catching it."""
        with pytest.raises(OverflowError):
            to_timedelta64(1e12)


class TestDegenerateArrays:
    """Tests for 0-D array inputs to the array converters."""

    values = (
        np.datetime64("2020-01-01", "s"),
        np.timedelta64(5, "s"),
        5.0,
        5,
    )

    @pytest.mark.parametrize("func", (to_datetime64, to_timedelta64))
    @pytest.mark.parametrize("value", values)
    def test_matches_length_one_array(self, func, value):
        """A 0-D array converts like the length-one array it stands for."""
        out = func(np.array(value))
        assert np.shape(out) == ()
        assert out == func(np.array([value]))[0]

    @pytest.mark.parametrize("func", (to_datetime64, to_timedelta64))
    def test_nan_becomes_nat(self, func):
        """A 0-D NaN converts to NaT rather than an epoch value."""
        out = func(np.array(np.nan))
        assert np.shape(out) == ()
        assert pd.isnull(out)


class TestToInt:
    """Tests for converting time-like types to ints, or passing through reals."""

    def test_timedelta64(self):
        """Ensure a timedelta64 returns the ns."""
        out = to_int(np.timedelta64(1, "s"))
        assert out == 1_000_000_000

    @pytest.mark.parametrize("value", [pd.Timedelta(1, "s"), timedelta(seconds=1)])
    def test_timedelta(self, value):
        """Python and pandas durations return the ns, as timedelta64 does (#1700)."""
        assert to_int(value) == 1_000_000_000

    def test_datetime64(self):
        """Ensure int ns is returned for datetime64."""
        out = to_int(to_datetime64("1970-01-01") + np.timedelta64(1, "ns"))
        assert out == 1

    def test_series(self):
        """A datetime Series converts to integer ns and preserves its index."""
        ser = pd.Series(to_datetime64(["1970-01-01", "2000-01-01"]))
        ser.index = ["first", "second"]
        out = to_int(ser)
        pd.testing.assert_series_equal(out, ser.astype(np.int64))

    def test_timedelta64_array(self):
        """Ensure int ns is returned for datetime64."""
        array = to_datetime64(["2017-01-01", "1970-01-01", "1999-01-01"])
        out = to_int(array)
        assert np.issubdtype(out.dtype, np.int64)

    def test_timedelta_array(self):
        """Ensure a timedelta array works."""
        array = to_timedelta64([1, 1_000_000, 20])
        out = to_int(array)
        assert np.issubdtype(out.dtype, np.int64)

    def test_nullish_returns_nan(self):
        """Ensure a timedelta array works."""
        assert to_int(None) is np.nan
        assert to_int(pd.NaT) is np.nan

    def test_converted_to_int(self):
        """Ensure a number is converted to int."""
        assert to_int(10) == 10
        assert to_int(10.1) == 10

    def test_numeric_array_unchanged(self):
        """Ensure numeric arrays are not changed."""
        array = np.array([10, 12, 20])
        assert np.all(to_int(array) == array)
        array = np.array([12.3, 13.2, 12.2])
        assert np.all(to_int(array) == array)

    def test_non_ns_datetime64(self):
        """Tests that a non-nano second datetime gets converted to one."""
        datetimes = [
            np.datetime64("2011-01-01", "s"),
            np.datetime64("2011-01-01", "ms"),
            np.datetime64("2011-01-01", "ns"),
        ]
        expected = np.datetime64("2011-01-01", "ns").astype(np.int64)
        for dt in datetimes:
            out = to_int(dt)
            assert out == expected

    def test_empty_array(self):
        """Ensure an empty array comes out the other end."""
        ar = np.array([])
        out = to_int(ar)
        assert len(out) == 0

    def test_unsupported_type(self):
        """Ensure unsupported types raise."""
        with pytest.raises(NotImplementedError):
            to_int(Dummy())

    def test_empty_dt_array(self):
        """Ensure an empty datetime array gets converted to int."""
        array = np.empty(0, dtype="datetime64[ns]")
        out = to_int(array)
        assert np.issubdtype(out.dtype, np.integer)


class TestIsDateTime:
    """Ensure is_datetime64 detects datetimes."""

    def test_not_datetime(self):
        """Simple tests for things that aren't datetimes."""
        assert not is_datetime64(None)
        assert not is_datetime64(float)
        assert not is_datetime64(10)
        assert not is_datetime64(42.12)
        assert not is_datetime64(np.timedelta64(10, "s"))

    def test_is_datetime(self):
        """Things that should return True."""
        assert is_datetime64(np.datetime64("1970-01-01"))
        array = to_datetime64(["1990-01-01", "2010-01-01T12:23:22"])
        assert is_datetime64(array)

    def test_datetime_series(
        self,
    ):
        """is_datetime should work with a pandas series."""
        array = to_datetime64(["1990-01-01", "2010-01-01T12:23:22"])
        ser = pd.Series(array)
        assert is_datetime64(ser)

    def test_dtype(self):
        """Giving the function a numpy datatype should also work."""
        d1 = np.array([1.0, 2.0]).dtype
        d2 = np.array([1, 2]).astype("datetime64[ms]").dtype
        assert not is_datetime64(d1)
        assert is_datetime64(d2)


class TestToFloat:
    """Tests for converting datetime(ish) things to floats."""

    def test_float(self):
        """Ensure a single float gets converted to float."""
        assert to_float(1.0) == 1.0
        assert to_float(5) == 5.0

    def test_unregistered_float_able(self):
        """Anything float() understands still reaches the fallback."""
        assert to_float(Decimal("3")) == 3.0
        assert to_float("1.5") == 1.5

    def test_timestamp_uses_registration(self):
        """Timestamp must dispatch, not fall through to float()."""
        # float(pd.Timestamp(...)) raises, so reaching the fallback would
        # turn this into a TypeError rather than seconds from the epoch.
        stamp = pd.Timestamp("1970-01-02")
        assert to_float(stamp) == pytest.approx(86400.0)
        with pytest.raises(TypeError):
            float(stamp)

    def test_container_return_types(self):
        """A Series stays a Series; other sequences become arrays."""
        assert isinstance(to_float(pd.Series([1.0, 2.0])), pd.Series)
        for seq in ([1.0, 2.0], (1.0, 2.0), np.arange(2.0)):
            assert isinstance(to_float(seq), np.ndarray)

    def test_numerical_array(self):
        """Tests for numerical arrays."""
        ar = random_state.random(10)
        assert np.allclose(to_float(ar), ar)
        assert np.issubdtype(ar.dtype, np.float64)
        ar = np.ones(10)
        assert np.allclose(ar, 1.0)
        assert np.issubdtype(ar.dtype, np.float64)

    def test_timedelta(self):
        """Ensure time delta is floated."""
        td = to_timedelta64(100.00)
        assert np.isclose(to_float(td), 100.00)

    def test_timedelta_array(self):
        """Tests for arrays of time deltas."""
        td = to_timedelta64(np.ones(10))
        out = to_float(td)
        assert np.issubdtype(out.dtype, np.float64)
        assert np.allclose(out, 1.0)

    def test_datetime(self):
        """Ensure datetimes work."""
        dt = to_datetime64("2012-01-01")
        out = to_float(dt)
        expected = (dt - to_datetime64("1970-01-01")) / to_timedelta64(1)
        assert np.isclose(out, expected)

    def test_datetime_array(self):
        """Tests for arrays of date times."""
        dt = to_datetime64(np.ones(10))
        out = to_float(dt)
        assert np.issubdtype(out.dtype, np.float64)
        assert np.allclose(out, 1.0)

    def test_none(self):
        """Ensure None returns NaN."""
        out = to_float(None)
        assert out is np.nan

    def test_empty_array(self):
        """Empty arrays should work too."""
        ar = np.array([])
        out = to_float(ar)
        assert len(out) == 0
        assert np.issubdtype(out.dtype, np.float64)

    def test_series(self):
        """Ensure a series works."""
        ser1 = pd.Series([1, 2, 3])
        ser2 = pd.Series([to_datetime64(10), to_datetime64(1_000_000.12)])
        out1 = to_float(ser1)
        out2 = to_float(ser2)
        assert isinstance(out1, pd.Series)
        assert isinstance(out2, pd.Series)

    def test_time_quantity(self):
        """A time quantity converts to its duration in seconds."""
        assert to_float(dc.get_quantity("2 s")) == 2.0
        assert to_float(dc.get_quantity("2 min")) == 120.0
        assert to_float(dc.get_quantity("500 ms")) == 0.5

    def test_time_quantity_array(self):
        """An array-valued time quantity keeps its shape."""
        quant = np.array([1.0, 2.0]) * dc.get_quantity("min")
        out = to_float(quant)
        assert np.allclose(out, [60.0, 120.0])

    def test_time_quantity_returns_float(self):
        """An integer magnitude is still widened to float."""
        assert isinstance(to_float(dc.get_quantity("2 s")), float)

    @pytest.mark.parametrize("value", ("10 m", "25 MB", "50%", "1 strain", "5", "1 Hz"))
    def test_non_time_quantity_raises(self, value):
        """Only time quantities have a float representation."""
        with pytest.raises(UnitError, match="only time quantities"):
            to_float(dc.get_quantity(value))

    def test_data_size_is_not_silently_converted(self):
        """
        Guard the bits trap.

        pint's `__float__` converts a dimensionless quantity to base
        units, and information's base unit is the bit, so bytes used to
        come back eight times too large instead of raising.
        """
        with pytest.raises(UnitError):
            to_float(dc.get_quantity("25 MB"))


class TestIsTimeDelta:
    """Test suite for determining time deltas."""

    def test_simple_td(self):
        """A single time delta should be true."""
        td = to_timedelta64(10)
        assert is_timedelta64(td)

    def test_timedelta_array(self):
        """Time-delta arrays should also be true."""
        td = to_timedelta64(np.array([1, 2, 3]))
        assert is_timedelta64(td)

    def datetimes_false(self):
        """Datetimes are not timedeltas :)."""
        dt = to_datetime64("2020-01-02")
        assert not is_timedelta64(dt)

    def test_dtype(self):
        """Giving the function a numpy datatype should also work."""
        d1 = np.array([1.0, 2.0]).dtype
        d2 = np.array([1, 2]).astype("timedelta64[ms]").dtype
        assert not is_timedelta64(d1)
        assert is_timedelta64(d2)


class TestToExactFraction:
    """Recovering the simple fraction a float states."""

    @pytest.mark.parametrize(
        "value, expected",
        [
            (1024.0, Fraction(1024)),
            (3000, Fraction(3000)),
            (62.5, Fraction(125, 2)),
            (1 / 3000, Fraction(1, 3000)),
            (1 / 1024, Fraction(1, 1024)),
            (0.004, Fraction(1, 250)),
            (np.float64(0.0005), Fraction(1, 2000)),
            (Fraction(7, 3), Fraction(7, 3)),
            (0.0, Fraction(0)),
        ],
    )
    def test_recovers(self, value, expected):
        """Simple fractions are recovered from their doubles."""
        assert to_exact_fraction(value) == expected

    @pytest.mark.parametrize(
        "value", [0.1234567891234, np.pi, 1e-12, float("nan"), float("inf"), "s", True]
    )
    def test_declines(self, value):
        """Anything else is declined."""
        assert to_exact_fraction(value) is None

    def test_lower_precision_needs_looser_tolerance(self):
        """A truncated or float32 value is recovered only when allowed."""
        assert to_exact_fraction(0.00033333333) is None
        loose = dict(rel_tol=1e-7, max_term=10_000)
        assert to_exact_fraction(0.00033333333, **loose) == Fraction(1, 3000)
        assert to_exact_fraction(np.float32(1 / 3000)) is None
        assert to_exact_fraction(np.float32(1 / 3000), **loose) == Fraction(1, 3000)

    def test_tolerance_still_declines(self):
        """A tolerance admits only what lands inside it."""
        assert to_exact_fraction(np.pi, rel_tol=1e-9, max_term=1000) is None
        assert to_exact_fraction(np.pi, rel_tol=1e-6, max_term=1000) == Fraction(
            355, 113
        )

    def test_max_term(self):
        """Fractions with terms past the limit are declined."""
        assert to_exact_fraction(1 / 3000, max_term=1000) is None
        assert to_exact_fraction(3000.0, max_term=1000) is None
        assert to_exact_fraction(200_000.0) is None

    def test_strict_defaults_reject_arbitrary_doubles(self):
        """Arbitrary doubles are not simple fractions."""
        rng = np.random.default_rng(1)
        values = 10 ** rng.uniform(-6, 5, size=5000)
        assert all(to_exact_fraction(v) is None for v in values)

"""Module for handling units."""

from __future__ import annotations

import os
import re
import shutil
import warnings
from collections.abc import Sequence
from contextlib import suppress
from functools import cache, lru_cache
from pathlib import Path
from threading import RLock
from types import EllipsisType
from typing import Any, cast

import numpy as np
import pandas as pd
import pint
import pydantic
from pint import DimensionalityError, Quantity, UndefinedUnitError, Unit
from pint.facets.plain import PlainUnit
from pint.util import ParserHelper, UnitsContainer
from platformdirs import user_cache_path

import dascore as dc
from dascore.compat import is_array
from dascore.exceptions import UnitError
from dascore.utils.misc import _reinit_after_fork, iterate, unbyte
from dascore.utils.time import dtype_time_like, is_datetime64, is_timedelta64, to_float
from dascore.warnings import DASCoreWarning

# A bracketed number with no unit in it, e.g. "(1e-9)", "[10^-9]": often an
# annotation, which pint reads as a scale factor.
_PAREN_NUMBER = re.compile(
    r"[(\[](?=[^)\]]*[\d⁰¹²³⁴⁵⁶⁷⁸⁹])[\d⁰¹²³⁴⁵⁶⁷⁸⁹⁻\s.,eE+\-*/^]*[)\]]"
)
_EXPONENT_END = re.compile(r"(\^|\*\*)\s*$")
# Temperature spellings found in files, e.g. "degrees C", "degreesC", "° C",
# "degrees_Celsius"; pint reads the spaced ones as degree * coulomb (or farad).
_DEGREE_TEMPERATURE = re.compile(
    r"(?:(?<![^\W\d])[Dd]eg(?:ree)?s?\.?|°)[\s_]*(?:(C)(?:elsius)?|F(?:ahrenheit)?)\b"
)


def _normalize_temperature(text: str) -> str:
    """Rewrite degree temperature spellings to degC or degF."""
    return _DEGREE_TEMPERATURE.sub(lambda x: "degC" if x[1] else "degF", text)


def _has_bracketed_factor(text: str) -> bool:
    """True if a bracketed number scales the unit; "m^(-1)" is an exponent."""
    return any(
        not _EXPONENT_END.search(text, 0, x.start())
        for x in _PAREN_NUMBER.finditer(text)
    )


def _get_unit_registry():
    """Create a Pint registry, recovering from a stale or damaged disk cache."""
    # Pint's cache can be stale, damaged, or half written by another process
    # importing at the same moment (hgrecco/flexcache#6); loading it then
    # raises almost anything. Clear it and build it again, and if that fails
    # too, build this registry without one.
    try:
        return pint.UnitRegistry(cache_folder=":auto:")
    except Exception:
        # Finding the cache folder can fail too, e.g. on Windows without one.
        with suppress(Exception):
            path = user_cache_path(appname="pint", appauthor=False)
            shutil.rmtree(path, ignore_errors=True)
    try:
        return pint.UnitRegistry(cache_folder=":auto:")
    except Exception:
        return pint.UnitRegistry(cache_folder=None)


# Protect pint's mutable caches; cached helpers acquire the lock only on misses.
_UNIT_LOCK = RLock()
_UNIT_REGISTRY: pint.UnitRegistry | None = None


@_reinit_after_fork
def _reinit_unit_lock():
    """Install a fresh unit lock; see _reinit_after_fork."""
    global _UNIT_LOCK
    _UNIT_LOCK = RLock()


def get_registry():
    """Get the pint unit registry, creating it exactly once."""
    global _UNIT_REGISTRY
    with _UNIT_LOCK:
        if _UNIT_REGISTRY is None:
            ureg = _get_unit_registry()
            # a few custom defs, we may need our own unit registry if this
            # gets too long.
            ureg.define("PI=pi")
            ureg.define("RADIANS=radians")
            ureg.define("Radians=radians")
            ureg.define("Radian=radians")
            # define strain
            ureg.define("strain=[]=ϵ")
            # Building without a disk cache keeps root units from before these.
            ureg._cache.root_units.clear()
            ureg.preprocessors.append(_normalize_temperature)
            # allow multiplication with offset units.
            ureg.autoconvert_offset_to_baseunit = True
            # set the shortest display for units.
            # .formatter was added in new versions of pint; this makes it
            # work with both
            formatter = getattr(ureg, "formatter", ureg)
            formatter.default_format = "~"
            pint.set_application_registry(ureg)
            # Publish only once fully defined.
            _UNIT_REGISTRY = ureg
        return _UNIT_REGISTRY


@cache
def get_unit(value) -> Unit:
    """
    Convert a value to a pint unit.

    Usually quantities, generated with
    [`get_quantity`](`dascore.units.get_quantity`), are easy to work
    with.

    Examples
    --------
    >>> import dascore as dc
    >>>
    >>> # Create unit from string
    >>> unit = dc.get_unit('m/s')
    >>> assert str(unit) == 'm / s'
    >>>
    >>> # Create unit from existing quantity
    >>> quantity = dc.get_quantity('10 Hz')
    >>> unit = dc.get_unit(quantity.units)
    >>> assert str(unit) == 'Hz'
    """
    if isinstance(value, Quantity):
        assert value.magnitude == 1.0
        value = value.units
    with _UNIT_LOCK:
        return get_registry().Unit(value)


@cache
def _str_to_quant(quant_str):
    """Get quantity from a string; cache output."""
    if isinstance(quant_str, str) and _has_bracketed_factor(quant_str):
        # Cached, so this warns once per string per session.
        msg = (
            f"Unit string {quant_str!r} has a bracketed number, which is "
            "parsed as a scale factor, not a label."
        )
        # Point at the caller, past dascore and the attrs validation.
        skip = tuple(f"{Path(x.__file__).parent}{os.sep}" for x in (dc, pydantic))
        warnings.warn(msg, DASCoreWarning, skip_file_prefixes=skip)
    with _UNIT_LOCK:
        if isinstance(quant_str, Unit):
            quant_str = str(quant_str)  # ensure unit is converted to quantity
        ureg = get_registry()
        quant = ureg.Quantity(quant_str)
        # As in get_unit, an offset temperature in a compound (degC/s) is a
        # difference; pint's expression parser makes it absolute instead.
        try:
            text = quant_str
            for preprocess in ureg.preprocessors:
                text = preprocess(text)
            parsed = ParserHelper.from_string(text)
            units = ureg.parse_units(str(UnitsContainer(parsed)))
        except Exception:  # e.g. "inf s" or "1 m + 2 cm", which only Quantity reads
            return quant
        if any(x.startswith("delta_degree_") for x in units._units):
            return ureg.Quantity(parsed.scale, units)
        return quant


# Anything get_quantity can resolve: a unit or quantity, a string naming
# one, a numpy time value, or a bare number (which is dimensionless).
# PlainUnit is the base pint builds its registry Unit from (so it covers
# Unit too), and is what a quantity's .units is statically. bytes and
# Ellipsis are the two cases get_quantity opens by handling.
quantity_like = (
    str
    | bytes
    | Quantity
    | PlainUnit
    | np.datetime64
    | np.timedelta64
    | int
    | float
    | EllipsisType
    | None
)


def get_quantity(
    value: quantity_like,
) -> Quantity | None:
    """
    Convert a value to a pint quantity.

    Returns None for None, Ellipsis, or an empty string (no units). Handle this before
    using the result in arithmetic.

    A number in brackets, as in a label such as "nanostrain (1e-9)", is a
    scale factor to the unit, so it warns; drop it, or give the unit it
    names (e.g. "strain"), unless the factor is meant.

    Parameters
    ----------
    value
        The value to convert to a quantity.

    Examples
    --------
    >>> import dascore as dc
    >>> meters = dc.get_quantity("m")
    >>> accel = dc.get_quantity("m/s^2")
    >>>
    >>> # This can also convert date times.
    >>> many_seconds = dc.get_quantity(dc.to_timedelta64(200))
    """
    value = unbyte(value)
    if value is None or value is ...:
        return None
    # Check Quantity before the == "" test; comparing a Quantity to a
    # string goes through pint's parsing machinery and is slow.
    if isinstance(value, Quantity):
        return value
    if value == "":
        return None
    if is_datetime64(value) | is_timedelta64(value):
        return to_float(value) * dc.get_unit("s")
    return _str_to_quant(value)


def get_factor_and_unit(
    value: str | Quantity | Unit | np.datetime64 | np.timedelta64 | None,
    simplify: bool = False,
) -> tuple[float, str | None]:
    """Convert a mixed unit/scaling factor to scale_factor and unit str."""
    quant = get_quantity(value)
    if quant is None:
        return 1.0, None
    if simplify:
        base = quant.to_base_units()
        # a level, as dB, has no factor and stays
        with suppress(UnitError, DimensionalityError):
            _get_conversion_factors(1, quant.units, 1, base.units)
            quant = base
    return quant.magnitude, get_quantity_str(quant.units)


def units_match(units1: quantity_like, units2: quantity_like) -> bool:
    """
    Return True if two unit specifications name the same units.

    Stricter than quantity equality: 1 m and 100 cm compare equal but require conversion
    and retain different unit spellings.

    Parameters
    ----------
    units1
        A unit, quantity, or string, or None for "carries no units".
    units2
        The specification to compare against.

    Examples
    --------
    >>> import dascore as dc
    >>> from dascore.units import units_match
    >>>
    >>> assert units_match("m", "meter")
    >>> assert not units_match("m", "100 cm")
    >>> assert units_match(None, "")
    """
    quant1, quant2 = get_quantity(units1), get_quantity(units2)
    if quant1 is None or quant2 is None:
        return quant1 is quant2
    return quant1.units == quant2.units and quant1.magnitude == quant2.magnitude


@lru_cache(maxsize=None, typed=True)
def _get_conversion_factors(from_mag, from_unit, to_mag, to_unit):
    """Get multiplicative and additive conversion factors."""
    with _UNIT_LOCK, np.errstate(divide="ignore"):
        from_quant, to_quant = from_mag * from_unit, to_mag * to_unit
        add_mag = (0 * from_quant).to(0 * to_quant).magnitude
        # need to convert from and to units to deltas for proper conversion.
        from_delta = (1 * from_quant.units) - (from_quant.units * 0)
        to_delta = (1 * to_quant.units) - (to_quant.units * 0)
        mult_mag1 = from_delta.to(to_delta).magnitude
        # A level (dB) follows a logarithm, which no factor and offset fit.
        level = (20 * from_quant.units).to(to_quant.units).magnitude
        if not np.isclose(level, 20 * mult_mag1 + add_mag, atol=0):
            msg = (
                f"Cannot convert {get_quantity_str(from_unit)} to "
                f"{get_quantity_str(to_unit)}: a logarithmic unit converts only "
                "to one with the same reference."
            )
            raise UnitError(msg)
        # a float, as numpy keeps the dtype of whole numbers times an int
        return 1.0 * mult_mag1 * from_quant.magnitude, add_mag, 1 / to_quant.magnitude


def convert_units(
    data: Any,
    to_units: quantity_like,
    from_units: quantity_like = None,
) -> Any:
    """
    Convert units in array from one type of units to another.

    Parameters
    ----------
    data
        Data supporting `*` and `+`, including a Quantity. Conversion may change its
        type (e.g., int to float). Returned unchanged when from_units is None or matches
        to_units; otherwise None raises TypeError.
    to_units
        The desired units after the conversion
    from_units
        The current units of the data. If None, simply set the units.

    Raises
    ------
    [UnitError](`dascore.exceptions.UnitError`) if conversion is not possible
    or if the datatype is not compatible (e.g., datetime must always be
    [time])
    """
    if isinstance(data, Quantity):  # an existing quantity
        return convert_units(data.magnitude, to_units, data.units)
    if (factors := conversion_factors(from_units, to_units)) is None:
        return data
    mult1, add, mult2 = factors
    return (data * mult1 + add) * mult2


def conversion_factors(
    from_units: quantity_like, to_units: quantity_like
) -> tuple[Any, Any, Any] | None:
    """
    Return the factors converting values: `(value * mult1 + add) * mult2`.

    None when there is nothing to convert: `from_units` is None or already
    matches `to_units`.

    Raises
    ------
    [UnitError](`dascore.exceptions.UnitError`) if conversion is not possible.
    """
    to_units, from_units = get_quantity(to_units), get_quantity(from_units)
    if from_units is None:
        return None
    elif to_units is None:
        msg = "Cannot convert units to_units are not specified"
        raise UnitError(msg)
    # Factors of one aren't free: they round a timedelta64 through float.
    if units_match(from_units, to_units):
        return None
    try:
        # by number and unit, as 1000 m equals 1 km but has other factors
        return _get_conversion_factors(
            from_units.magnitude, from_units.units, to_units.magnitude, to_units.units
        )
    except DimensionalityError as e:
        raise UnitError(str(e))


def assert_dtype_compatible_with_units(dtype, quantity) -> Quantity | None:
    """
    Return quantity if it is compatible with dtype.

    A quantity of None passes through for a non-time dtype and raises for
    a time-like one, where seconds are the only allowable units.

    If not raise [UnitError](`dascore.exceptions.UnitError`).
    """
    if not dtype_time_like(dtype):
        return get_quantity(quantity)
    if (quant := get_quantity(quantity)) != get_quantity("s"):
        msg = (
            "For arrays with dtypes of datetime64 and timedelta64 the "
            "only allowable units are s."
        )
        raise UnitError(msg)
    return quant


def invert_quantity(unit: quantity_like) -> Quantity | None:
    """Invert a unit."""
    # just get magnitude for isnull test to avoid warning of casting
    # quantity to array.
    unit_test = unit.magnitude if hasattr(unit, "magnitude") else unit
    if pd.isnull(unit_test):
        return None
    quant = get_quantity(unit)
    if quant is None:
        return None
    return 1 / quant


@cache
def _unit_to_str(unit: Unit) -> str:
    """
    Get the string representation of a unit; cache the result.

    Unit equality/hashing is exact (e.g. m != cm) so, unlike Quantity,
    Unit is safe to use as a cache key.
    """
    with _UNIT_LOCK:
        if _has_rounded_exponent(unit):
            return _exact_unit_str(unit)
        # A dimensionless unit prints as "", which reads back as no units.
        return str(unit) or "dimensionless"


def _has_rounded_exponent(unit: Unit) -> bool:
    """True if the formatter, which keeps six digits, would round an exponent."""
    powers = (np.asarray(x, dtype=float).item() for x in unit._units.values())
    return any(float(f"{x:n}") != x for x in powers)


def _exact_unit_str(unit: Unit) -> str:
    """Write a unit term by term, each exponent as a full Python number."""
    terms = []
    for name, power in unit._units.items():
        power = np.asarray(power, dtype=float).item()
        exponent = int(power) if power.is_integer() else power
        terms.append(f"{unit._REGISTRY.Unit(name)} ** {exponent}")
    return " * ".join(terms)


# The subset of quantity_like which names a unit; a numpy time value
# would come back stringified as a date rather than a unit.
unit_like = str | bytes | Quantity | PlainUnit | None


def get_quantity_str(quant_value: unit_like) -> str | None:
    """
    Ensure a unit/quantity is valid and return its string representation.

    Returns None for a null input, including the empty string.

    If it is not valid raise a [UnitError](`dascore.exceptions.UnitError`).

    Parameters
    ----------
    quant_value
        A input specifying a quantity.
    """
    # Note: this is called by the pydantic serializers of attrs and coord
    # models, so it runs many times when working with many patches; the
    # common paths need to stay cheap (hence _validate_quantity_str and
    # _unit_to_str caches).
    quant_value = unbyte(quant_value)
    if quant_value is None:
        return None
    if isinstance(quant_value, str):
        if quant_value == "":
            return None
        _validate_quantity_str(quant_value)
        return quant_value
    if isinstance(quant_value, Quantity):
        if quant_value.magnitude == 1.0:
            return _unit_to_str(quant_value.units)
        if _has_rounded_exponent(quant_value.units):
            units = _unit_to_str(quant_value.units)
            return f"{float(quant_value.magnitude)!r} {units}"
        return str(quant_value)
    # What remains is a pint Unit: validate it by conversion.
    get_quantity(quant_value)
    return _unit_to_str(quant_value)


@cache
def _validate_quantity_str(quant_str: str) -> None:
    """Raise a UnitError if the string doesn't specify a valid quantity."""
    try:
        with _UNIT_LOCK:
            get_quantity(quant_str)
    except UndefinedUnitError as e:
        msg = f"DASCore failed to parse the following unit/quantity: {quant_str}"
        raise UnitError(msg) from e


def _quantities_equal(quant1: Quantity | None, quant2: Quantity | None) -> bool:
    """
    Return True if two quantities (or None) are equal.

    Unlike `==`, quantities of different dimensions are not compared: pint
    raises and catches an error for them, and the traceback it keeps pins
    the caller's arrays until a garbage-collection pass.
    """
    if quant1 is None or quant2 is None:
        return quant1 is quant2
    return quant1.dimensionality == quant2.dimensionality and quant1 == quant2


def get_inverted_quant(quant: Quantity | None, data_units):
    """Convert to inverted units."""
    if quant is None:
        return quant, True
    if quant.units == get_unit("dimensionless"):
        msg = (
            "Both inputs must be quantities to get filter parameters. "
            f"You passed ({quant}, {data_units})"
        )
        raise UnitError(msg)
    data_units = get_unit(data_units)
    inverted_units = (1 / data_units).units
    units_inversed = True
    if data_units.dimensionality == quant.units.dimensionality:
        quant, units_inversed = 1 / quant, False
    # try to get invert units, otherwise raise.
    try:
        mag = quant.to(inverted_units).magnitude
    except DimensionalityError as e:
        raise UnitError(str(e))
    return mag, units_inversed


def get_filter_units(
    arg1: Quantity | float | EllipsisType | None,
    arg2: Quantity | float | EllipsisType | None,
    to_unit: unit_like,
    dim: str | None = None,
) -> tuple[float | None, float | None]:
    """
    Get a tuple for applying filter based on dimension coordinates.

    Parameters
    ----------
    arg1
        The lower bound of the filter params
    arg2
        The upper bound of the filter params.
    to_unit
        The units to which the filter should be applied. The returned
        units will be 1/to_units.
    dim
        The dimension name the operation is applied on. Only used for
        raising a more helpful error message.

    Examples
    --------
    >>> from dascore.units import get_filter_units, Hz, s
    >>>
    >>> # Passing a tuple in Hz leaves the output in Hz
    >>> assert get_filter_units(1 * Hz, 10 * Hz, s) == (1., 10.)
    >>> assert get_filter_units(None, 10 * Hz, s) == (None, 10.)
    >>> assert get_filter_units(1 * Hz, 10 * Hz, s) == (1., 10.)
    >>>
    >>> # Passing periods in seconds converts to Hz and swaps the order, so
    >>> # the bounds still describe the same band of periods.
    >>> assert get_filter_units(1 * s, 10 * s, s) == (0.1, 1.)
    >>> # Periods up to 10 s means frequencies from 0.1 Hz up (a highpass).
    >>> assert get_filter_units(None, 10 * s, s) == (0.1, None)
    >>> # Periods from 10 s up means frequencies up to 0.1 Hz (a lowpass).
    >>> assert get_filter_units(10 * s, None, s) == (None, 0.1)
    """

    def _ensure_same_units(quant1, quant2):
        """Ensure the arguments ar ok."""
        not_none = quant1 is not None and quant2 is not None
        if not_none and quant1.units != quant2.units:
            msg = f"Units must match, {quant1} and {quant2} were provided."
            raise UnitError(msg)

    def _check_to_units(to_unit, dim):
        """Ensure to units are valid."""
        if to_unit is None:
            dim_str = "" if dim is None else dim
            msg = f"Cannot use units on dimension {dim_str} because it has no units."
            raise UnitError(msg)

    # fast-path for non-unit, non-quantity inputs.
    unitable = (Quantity, Unit)
    arg1 = None if arg1 is ... else arg1
    arg2 = None if arg2 is ... else arg2
    if not (isinstance(arg1, unitable) or isinstance(arg2, unitable)):
        return arg1, arg2
    # if we are here it means at least on unit is specified. Check to_unit.
    _check_to_units(to_unit, dim)
    # get inverse of desired output units and ensure units are pure.
    to_quant = get_quantity(to_unit)
    if to_quant is None or to_quant.magnitude != 1.0:
        msg = f"to_unit must be a unit of magnitude 1, got {to_unit}"
        raise UnitError(msg)
    to_units = to_quant.units
    quant1, quant2 = get_quantity(arg1), get_quantity(arg2)
    _ensure_same_units(quant1, quant2)
    out1, inverted1 = get_inverted_quant(quant1, to_units)
    out2, inverted2 = get_inverted_quant(quant2, to_units)
    # Bounds in the coordinate's units (eg periods) flip order when inverted.
    # A None bound reports inverted, so only one bound need be non-inverted;
    # one-sided bounds swap too, keeping the band the user described.
    if not (inverted1 and inverted2):
        out1, out2 = out2, out1
    return out1, out2


def quant_sequence_to_quant_array(
    sequence: Sequence[Quantity] | np.ndarray,
) -> Quantity:
    """
    Convert a sequence of Quantities (eg list) to a Quantity array.

    Will simplify all quantities. Raises an error if not all elements have
    the same units.

    Parameters
    ----------
    sequence
        A sequence of Quantities.

    Notes
    -----
    This is probably not efficient for large lists.
    """
    if is_array(sequence):
        # This is a numpy array, just return multiplied by quantity.
        # Cast because numpy declares ndarray.__mul__ as returning an
        # ndarray; pint's reflected __rmul__ is what actually runs and it
        # yields a Quantity.
        return cast("Quantity", sequence * get_quantity("dimensionless"))
    # iterate the sequence and manually convert to base units.
    try:
        base_unit_sequence = [x.to_base_units() for x in sequence]
    except AttributeError:
        msg = "Not all values in sequence are quantities."
        raise UnitError(msg)
    if not len(base_unit_sequence):
        return cast("Quantity", np.array([]) * get_quantity("dimensionless"))
    units = {x.units for x in base_unit_sequence}
    if len(units) != 1:
        msg = "Not all values in sequence have compatible units."
        raise UnitError(msg)
    array = np.array([x.magnitude for x in base_unit_sequence])
    return array * next(iter(units))


def is_percent(value: Any) -> bool:
    """
    Return True if value is a percent quantity.

    Parameters
    ----------
    value
        Any value of any type to be to test if it is a percent quantity.
    """
    return isinstance(value, Quantity) and value.units == get_unit("percent")


def is_data_size(value: Any) -> bool:
    """
    Return True if value is a quantity of information (bytes, bits, MB, ...).

    Pint treats information as dimensionless, so a compatibility check
    against bytes also passes for percents and bare dimensionless
    quantities. The base unit is the only reliable discriminator.

    Parameters
    ----------
    value
        Any value of any type to test if it is a data size quantity.

    Examples
    --------
    >>> import dascore as dc
    >>> from dascore.units import is_data_size
    >>>
    >>> assert is_data_size(25 * dc.units.megabytes)
    >>> assert is_data_size(dc.get_quantity("1 MiB"))
    >>>
    >>> # Percents, strain and plain numbers are not sizes.
    >>> assert not is_data_size(dc.get_quantity("50%"))
    >>> assert not is_data_size(25)
    """
    return isinstance(value, Quantity) and value.to_base_units().units == get_unit(
        "bit"
    )


def get_byte_count(value: Quantity) -> float:
    """
    Return the number of bytes a data size quantity represents.

    Parameters
    ----------
    value
        A quantity of information (eg 25 * dc.units.megabytes).

    Notes
    -----
    For data sizes, `float()` returns bits: eight times the byte count.
    [`to_float`](`dascore.utils.time.to_float`) instead raises UnitError.

    Examples
    --------
    >>> import dascore as dc
    >>> from dascore.units import get_byte_count
    >>>
    >>> assert get_byte_count(25 * dc.units.megabytes) == 25_000_000
    >>> assert get_byte_count(dc.get_quantity("1 MiB")) == 1_048_576
    """
    if not is_data_size(value):
        msg = f"Expected a data size quantity (eg '25 MB'), got {value!r}."
        raise UnitError(msg)
    return value.to("byte").magnitude


def maybe_convert_percent_to_fraction(obj):
    """
    Iterate an object and convert any percentages to fractions.

    Parameters
    ----------
    obj
        The input object. Can be a single value or an iterable.

    Returns
    -------
    list
        A list where any percentage quantities are converted to their
        fractional equivalents (e.g., 50% becomes 0.5).

    Examples
    --------
    >>> from dascore.units import maybe_convert_percent_to_fraction, get_quantity
    >>>
    >>> # Convert a single percentage to fraction
    >>> result = maybe_convert_percent_to_fraction(get_quantity("50%"))
    >>> assert result == [0.5]
    >>>
    >>> # Convert a list with percentages
    >>> result = maybe_convert_percent_to_fraction(
    ...     [get_quantity("25%"), get_quantity("75%")]
    ... )
    >>> assert result == [0.25, 0.75]
    >>>
    >>> # Non-percentage values are unchanged
    >>> result = maybe_convert_percent_to_fraction([get_quantity("10 m"), 5])
    >>> assert result[0] == get_quantity("10 m")
    >>> assert result[1] == 5
    >>>
    >>> # Mixed values
    >>> result = maybe_convert_percent_to_fraction(
    ...     [get_quantity("100%"), 0.5, get_quantity("2 Hz")]
    ... )
    >>> assert result[0] == 1.0
    >>> assert result[1] == 0.5
    >>> assert result[2] == get_quantity("2 Hz")
    """
    out = []
    obj = [obj] if isinstance(obj, Quantity) and obj.ndim == 0 else obj
    for val in iterate(obj):
        if is_percent(val):
            val = val.magnitude / 100
        out.append(val)
    return out


def __getattr__(name: str) -> Quantity:
    """
    Allow unit imports: `from dascore.units import m` returns `get_quantity("m")`.

    Unknown names raise UndefinedUnitError; an empty name raises AttributeError.
    """
    if not name:
        raise AttributeError(name)
    return cast("Quantity", get_quantity(name))

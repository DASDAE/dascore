"""
Utilities for working with patches and arrays.
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import json
from collections.abc import Iterable, Mapping
from contextlib import suppress
from typing import Any

import numpy as np
from numpy.lib.array_utils import normalize_axis_tuple

import dascore as dc
from dascore.backends import _refuse_mixed
from dascore.compat import array, is_array
from dascore.constants import PatchType
from dascore.exceptions import ParameterError, PatchBroadcastError, UnitError
from dascore.models import ArrayLike
from dascore.units import (
    DimensionalityError,
    Quantity,
    Unit,
    get_quantity,
    get_quantity_str,
)
from dascore.utils.array_api import (
    array_namespace,
    asarray_like,
    backend_name,
    is_foreign,
    is_numpy,
    nan_reduce,
    refuse_lazy,
)
from dascore.utils.identity import (
    DIGEST_SIZE,
    PatchMarker,
    dtype_description,
    ids_enabled,
    operation_context,
    stamp,
    try_operation_id,
)
from dascore.utils.patch import (
    _merge_aligned_coords,
    _merge_models,
    _operand_arrays,
    align_patch_coords,
    numpy_fallback,
    swap_kwargs_dim_to_axis,
)

# Numpy reductions which skip nans, and the name they are known by in
# dascore.utils.array_api.nan_reduce.
NAN_REDUCTIONS = {
    np.nanmax: "max",
    np.nanmean: "mean",
    np.nanmin: "min",
    np.nanstd: "std",
    np.nansum: "sum",
}

# Numpy reductions which the array API standard defines under the same name.
REDUCTIONS = {np.all: "all", np.any: "any"}

# Numpy ufunc names which the array API standard spells differently.
UFUNC_NAMES = {
    "absolute": "abs",
    "arccos": "acos",
    "arccosh": "acosh",
    "arcsin": "asin",
    "arcsinh": "asinh",
    "arctan": "atan",
    "arctan2": "atan2",
    "arctanh": "atanh",
    "conjugate": "conj",
    "invert": "bitwise_invert",
    "left_shift": "bitwise_left_shift",
    "power": "pow",
    "right_shift": "bitwise_right_shift",
    "rint": "round",
}


def _dummy_accumulate(array, axis=0, dtype=None, out=None):
    """A dummy accumulate function since inspect.signature fails."""


def _dummy_reduce(array, axis=0, dtype=None, out=None, keepdims=False, **kwargs):
    """A dummy reduce function since inspect.signature fails."""


def _raise_on_out(kwargs):
    """DASCore doesn't support the out parameter. Check for it and raise."""
    if "out" in kwargs and kwargs["out"] is not None:
        msg = (
            "Since patches are immutable, the 'out' parameter cannot be "
            "used in patch functions."
        )
        raise ParameterError(msg)


def _clear_units_if_bool_dtype(patch):
    """Clear the units on the patch if it is a boolean."""
    # Every ufunc and array function path reassembles a patch first.
    assert hasattr(patch, "dtype"), "can only clear the units of a patch"
    if array_namespace(patch.data).isdtype(patch.dtype, "bool"):
        # Part of the operation which made the booleans, which has already
        # said what its result is.
        with operation_context():
            return patch.update_attrs(data_units=None)
    return patch


def _is_text_coercible_array(data: Any) -> bool:
    """Return True when an array can be normalized to text values.

    Arrays must expose ``dtype``; non-array inputs return ``False``. Unicode
    and fixed-width byte dtypes are accepted directly. Object arrays are only
    accepted if every flattened element is a string/bytes instance. Empty
    object arrays return ``False``.
    """
    if not hasattr(data, "dtype"):
        return False
    if data.dtype.kind in {"U", "S"}:
        return True
    if data.dtype.kind != "O":
        return False
    array = np.asarray(data)
    if not array.size:
        return False
    string_types = (str, bytes, np.str_, np.bytes_)
    flat = array.reshape(-1)
    return all(isinstance(value, string_types) for value in flat)


def _coerce_text_array(data: ArrayLike) -> np.ndarray:
    """Normalize text-coercible arrays to unicode, as wide as the longest label."""
    array = np.asarray(data)
    if not _is_text_coercible_array(array):
        msg = "CoordString requires string-like data."
        raise ValueError(msg)
    if array.dtype.kind != "U":
        decoded = []
        for value in array.reshape(-1):
            if isinstance(value, bytes | bytearray | np.bytes_):
                decoded.append(bytes(value).decode("utf-8"))
            else:
                decoded.append(str(value))
        array = np.asarray(decoded, dtype="U").reshape(array.shape)
    # equal labels are one dtype, whatever array they were cut from
    width = np.char.str_len(array).max(initial=1)
    return array.astype(f"U{width}", copy=False)


def is_string_byte_serializable_array(data: ArrayLike) -> bool:
    """Return True when an array should use fixed-width string-byte storage."""
    data = np.asarray(data)
    return data.dtype.kind in {"U", "S"} or (
        data.dtype.kind == "O" and _is_text_coercible_array(data)
    )


def convert_strings_to_bytes(data: ArrayLike) -> np.ndarray:
    """Encode string-like arrays as fixed-width UTF-8 bytes."""
    data = np.asarray(data)
    if not data.size:
        return np.empty(data.shape, dtype="S1")
    # Storage backends that require one fixed-width bytes dtype need the
    # encoded values flattened first so the longest byte string can size it.
    flat = data.reshape(-1)
    encoded = []
    for value in flat:
        if isinstance(value, bytes | bytearray | np.bytes_):
            encoded.append(bytes(value))
        else:
            encoded.append(str(value).encode("utf-8"))
    max_len = max(len(item) for item in encoded)
    out = np.asarray(encoded, dtype=f"S{max_len}")
    return out.reshape(data.shape)


def convert_bytes_to_strings(data: ArrayLike, original_dtype="") -> np.ndarray:
    """Decode fixed-width bytes arrays back to the requested string form."""
    data = np.asarray(data)
    if not data.size:
        dtype = original_dtype if isinstance(original_dtype, str) else ""
        if dtype.startswith("|S") or dtype.startswith("S"):
            return np.empty(data.shape, dtype=dtype)
        if dtype.startswith("<U") or dtype.startswith("U"):
            return np.empty(data.shape, dtype=dtype)
        return np.empty(data.shape, dtype="U1")
    # Preserve byte-backed arrays when requested. Otherwise decode back to the
    # stored string representation using the recorded original dtype.
    if isinstance(original_dtype, str) and (
        original_dtype.startswith("|S") or original_dtype.startswith("S")
    ):
        return data.astype(original_dtype, copy=False).reshape(data.shape)
    flat = [value.decode("utf-8") for value in data.reshape(-1)]
    out = np.asarray(flat, dtype="U").reshape(data.shape)
    if original_dtype in {"object", "|O"}:
        return out.astype(object)
    if isinstance(original_dtype, str) and (
        original_dtype.startswith("<U") or original_dtype.startswith("U")
    ):
        return out.astype(original_dtype)
    return out


def _get_backend_ufunc(ufunc, array):
    """Get the array API equivalent of a numpy ufunc, or None if it has none."""
    name = UFUNC_NAMES.get(ufunc.__name__, ufunc.__name__)
    return getattr(array_namespace(array), name, None)


def _is_python_scalar(value):
    """Return True for a scalar every array API function accepts."""
    # Not isinstance; np.float64 subclasses float but is not a python scalar.
    return type(value) in (int, float, bool)


def _is_inexact(array):
    """Return True if the array holds real or complex floating point values."""
    xp = array_namespace(array)
    return xp.isdtype(array.dtype, ("real floating", "complex floating"))


def _as_backend(value, template):
    """Put a ufunc operand in the same array namespace as template."""
    # Python scalars are valid operands for any backend, as are arrays which
    # already belong to it.
    if _is_python_scalar(value) or array_namespace(value) is array_namespace(template):
        return value
    return asarray_like(value, template)


def _apply_operator(operator, *arrays, **kwargs):
    """
    Apply a ufunc to arrays, one of which may not be numpy backed.

    Numpy data are passed to the numpy ufunc, everything else uses the
    matching function from its own array API namespace.
    """
    template = next((x for x in arrays if is_foreign(x)), None)
    if template is None:
        return operator(*arrays, **kwargs)
    func = _get_backend_ufunc(operator, template)
    assert func is not None, f"{operator.__name__} has no array API equivalent."
    arrays = tuple(_as_backend(x, template) for x in arrays)
    return func(*arrays, **kwargs)


# The unary ufuncs which are powers, and so change the units.
_UNARY_POWERS = {np.sqrt: 0.5, np.cbrt: 1 / 3, np.square: 2, np.reciprocal: -1}

# The units which some unary ufuncs give, whatever those of the data.
_UNARY_UNITS = {
    **dict.fromkeys((np.sign, np.exp, np.exp2, np.expm1)),
    **dict.fromkeys((np.log, np.log2, np.log10, np.log1p)),
    **dict.fromkeys((np.sin, np.cos, np.tan, np.sinh, np.cosh, np.tanh)),
    **dict.fromkeys((np.arcsinh, np.arccosh, np.arctanh)),
    **dict.fromkeys((np.arcsin, np.arccos, np.arctan), "radians"),
    **dict.fromkeys((np.radians, np.deg2rad), "radians"),
    **dict.fromkeys((np.degrees, np.rad2deg), "degrees"),
}


def _apply_unary_ufunc(operator: np.ufunc, patch, *args, **kwargs):
    """
    Create a patch from a unary ufunc.

    Parameters
    ----------
    operator
        The operator. Must be numpy ufunc-like.
    patch
        The patch instance.
    *args
        Arguments to pass to the operator, can include arrays, scalars,
        and patches.
    **kwargs
        Keyword arguments to pass to the operator.

    Notes
    -----
    We assume the shape of the array won't change.
    """
    out = _apply_operator(operator, patch.data, *args, **kwargs)
    patch_attrs = patch.attrs
    exponent = _UNARY_POWERS.get(operator)
    if exponent is not None and patch_attrs.data_units is not None:
        # a power's units, settled as the binary power settles them
        probe = dc.Patch(data=np.ones(1), coords={"x": [0]}, dims=("x",))
        probe = probe.update_attrs(data_units=patch_attrs.data_units) ** exponent
        patch_attrs = patch_attrs.update(data_units=probe.attrs.data_units)
    elif operator in _UNARY_UNITS:
        patch_attrs = patch_attrs.update(data_units=_UNARY_UNITS[operator])

    # As for the binary case: a ufunc has no patch function to name it, so
    # `np.abs(patch)` would otherwise record that nothing happened.
    operation = ids_enabled() and try_operation_id(
        "Ufunc",
        {
            "name": getattr(operator, "__name__", str(operator)),
            "operands": _without_patch_values(args, [patch]),
            "kwargs": _without_patch_values(kwargs, [patch]),
        },
    )
    attrs = stamp(patch_attrs, [patch.attrs], operation or None)
    return patch.new(data=out, attrs=attrs)


def _quantity(array, units):
    """
    Attach a unit quantity to an array without multiplying by it.

    Multiplying by an offset quantity (1 degC) would have the registry
    convert to base units first; constructing the quantity keeps each
    element a value in those units. A scale in the units ("100 cm") is
    folded into the magnitudes, as multiplication would.
    """
    magnitude = array if units.magnitude == 1 else array * units.magnitude
    return type(units)(magnitude, units.units)


def _is_boolean(data) -> bool:
    """True when an array's dtype is boolean, whichever backend holds it."""
    if is_numpy(data):
        return data.dtype == np.bool_
    xp = array_namespace(data)
    return bool(xp.isdtype(data.dtype, "bool"))


def _base_magnitudes(quantity):
    """The base-unit magnitudes of 0, 1, and 2 of a unit quantity."""
    return tuple((x * quantity).to_base_units().magnitude for x in (0.0, 1.0, 2.0))


def _is_offset_unit(quantity) -> bool:
    """
    Return True for an affine unit with an offset (degC), a temperature.

    Decided by behaviour rather than a registry attribute: conversion to
    base units is linear but does not send zero to zero (dascore's
    registry converts offsets to base units rather than refusing).
    """
    zero, one, two = _base_magnitudes(quantity)
    return np.isclose(two - one, one - zero) and not np.isclose(zero, 0)


# Bounded rather than unbounded: a ufunc can be made at runtime
# (np.frompyfunc) and the cache holds a reference to whatever it is given.
@functools.lru_cache(maxsize=64)
def _needs_equal_units(operator) -> bool:
    """
    Return True when an operator wants both of its operands in one unit.

    Metres are the yardstick: the registry refuses a bare number beside
    them, so what comes back is the operator's own requirement rather than
    the unit's. An operator which wants dimensionless operands refuses
    metres beside metres too, which is how the two are told apart. The
    registry decides by dimensionality, so the operand order does not
    change the answer.
    """
    meter, dimensionless = get_quantity("meter"), get_quantity("dimensionless")
    assert meter is not None and dimensionless is not None

    def _refuses(other):
        # DimensionalityError is a TypeError, so these clauses may not be
        # reordered. The second catches every other way the registry can
        # decline (an unimplemented ufunc, a dtype, a gufunc's shapes).
        try:
            operator(2.0 * meter, other)
        except DimensionalityError:
            return True
        except (TypeError, ValueError):
            return False
        return False

    return _refuses(1.5 * dimensionless) and not _refuses(1.5 * meter)


def _has_scale(quantity) -> bool:
    """True for a dimensionless unit which is not exactly 1 (µϵ, %, 0.25)."""
    return quantity.dimensionless and quantity.to("dimensionless").magnitude != 1


def _is_logarithmic_unit(quantity) -> bool:
    """
    Return True for a logarithmic unit (dB), whose base conversion is not linear.

    A level may be scaled (2 dB times 2 is 4 dB) and compared, but adding a
    bare number to it has no meaning the registry agrees on.
    """
    zero, one, two = _base_magnitudes(quantity)
    return not np.isclose(two - one, one - zero)


# The binary ufuncs which keep an offset unit (degC) meaningful beside a
# unitless operand — a difference for sums and differences, an absolute
# value for extrema and comparisons. Anything else needs an absolute unit.
_OFFSET_UNIT_OPERATORS = frozenset(
    {
        np.add,
        np.subtract,
        np.maximum,
        np.minimum,
        np.fmax,
        np.fmin,
        np.greater,
        np.greater_equal,
        np.less,
        np.less_equal,
        np.equal,
        np.not_equal,
    }
)


def _is_plain_numpy(patch) -> bool:
    """Whether a patch holds an array of NumPy's and was set to no backend."""
    # Any array of no other library, as an array-like of none is NumPy's.
    return patch.backend is None and backend_name(patch.data) == "numpy"


def _apply_binary_ufunc(
    operator: np.ufunc,
    patch: PatchType | ArrayLike,
    other: PatchType | ArrayLike,
    *args: tuple[PatchType | ArrayLike, ...],
    **kwargs,
) -> PatchType:
    """
    Apply a binary ufunc-type operator to one or more patches.

    The input should be 2 and the output 1.

    This is used to implement a patch's operator overloading.

    Parameters
    ----------
    operator
        The operator. Must be numpy ufunc-like.
    patch
        The patch instance.
    other
        The other object to apply the operator element-wise. Must be either a
        non-patch which is broadcastable to the shape of the patch's data, or
        a patch of the same kind (see
        [`check_kind`](`dascore.utils.patch.check_kind`)) sharing at least
        one dimension; shared dimensions are aligned on the intersection
        of their coordinate values. Data units take part in the operation,
        so they need not match unless the operator requires it (adding
        metres to seconds raises, multiplying them does not). An operand
        without units — an array, a scalar, or a patch with no
        `data_units` — conflicts with nothing: it is dimensionless where
        that works (`metres * x` is metres, `x / metres` is 1/metres) and
        takes the other operand's units where the operation needs equal
        units (`metres + x` is metres).
    *args
        Arguments to pass to the operator, can include arrays, scalars,
        and patches.
    **kwargs
        Keyword arguments to pass to the operator.

    Notes
    -----
    See [numpy's ufunc docs](https://numpy.org/doc/stable/reference/ufuncs.html)
    """

    def _get_coords_attrs_from_patches(patch, other):
        """Deal with aligning two patches."""
        # Align patches so their coords are identical and data aligned.
        patch, other_patch = align_patch_coords(patch, other)
        coords = _merge_aligned_coords(patch.coords, other_patch.coords)
        # Get new attributes.
        attrs = _merge_models(patch.attrs, other_patch.attrs)
        # the other patch's data stay bare; its units ride alongside, so a
        # scale in them ("100 cm") is never folded into the data
        other_units = get_quantity(other_patch.attrs.data_units)
        return patch, other_patch.data, coords, attrs, other_units

    def _ensure_array_compatible(patch, other):
        """Deal with broadcasting a patch and an array."""
        # This handles warning from quantity.
        other = other.magnitude if hasattr(other, "magnitude") else other
        # Only the shape is needed here, so don't convert arrays which
        # already have one; that would materialize non-numpy data.
        if (shape := getattr(other, "shape", None)) is None:
            shape = np.asanyarray(other).shape
        # Numpy already broadcasts an operand which leaves the patch's shape
        # alone, a scalar say, so the patch needs no reshaping step.
        with suppress(ValueError):
            if np.broadcast_shapes(patch.shape, shape) == patch.shape:
                return patch
        if (patch_ndims := patch.ndim) < (array_ndims := len(shape)):
            msg = f"Cannot broadcast patch/array {patch_ndims=} {array_ndims=}"
            raise PatchBroadcastError(msg)
        patch = patch.make_broadcastable_to(shape)
        return patch

    def _apply_op(array1, array2, operator, reversed=False):
        """Simply apply the operator, account for reversal."""
        if reversed:
            array1, array2 = array2, array1
        return _apply_operator(operator, array1, array2, *args, **kwargs)

    def _fallback_label(new_data, units):
        """The units a numpy-computed result keeps: none when boolean."""
        return None if _is_boolean(new_data) else _label(units)

    def _label(quantity):
        """The data_units string for one unit of output."""
        # the scale comes out of a division, so shed its float noise
        magnitude = float(f"{quantity.magnitude:.12g}")
        if magnitude == 1:
            return get_quantity_str(quantity.units)
        return get_quantity_str(magnitude * quantity.units)

    def _apply_op_one_unitful(
        patch, other, operator, attrs, data_units, other_units, reversed=False
    ):
        """
        Apply the operation when exactly one side has units.

        The side without units conflicts with nothing: it is taken as
        dimensionless first (right for products and quotients) and, if the
        operator rejects that, as sharing the other side's units (right for
        sums, differences, and comparisons). A unit whose base is itself
        dimensionless (µϵ) is one the registry coerces the bare side into
        rather than rejecting, so there the operator is asked outright and
        the bare side adopts the units wherever it wants one unit on both
        sides. The units of one unit of output are settled on scalars —
        the probe's result over the bare result — so the data stay bare, a
        scale in the units ("100 cm") rides along unchanged, and nothing
        large is ever wrapped by the unit registry. A ufunc the registry
        does not implement falls through to numpy with the units left as
        they were.
        """
        known = data_units if data_units is not None else other_units
        if _is_offset_unit(known):
            # An offset unit (degC) cannot be probed by scaling, and only
            # the operations which keep a temperature a temperature are
            # meaningful on one: the data keep their units for those, and a
            # comparison drops them.
            if operator not in _OFFSET_UNIT_OPERATORS:
                msg = (
                    f"{operator} is not defined for the offset units {known}; "
                    "convert to an absolute unit (kelvin) first."
                )
                raise UnitError(msg)
            # The unitless side is a difference in those units, so it may be
            # added to or taken from the temperature, never the other way.
            if operator is np.subtract and not ((data_units is not None) ^ reversed):
                msg = (
                    f"Cannot subtract a temperature in {known} from a value "
                    "without units; convert to an absolute unit (kelvin) first."
                )
                raise UnitError(msg)
            new_data = _apply_op(patch.data, other, operator, reversed)
            if _is_boolean(new_data):
                return new_data, attrs.update(data_units=None)
            return new_data, attrs.update(data_units=_label(known))
        if _is_logarithmic_unit(known) and operator in (np.add, np.subtract):
            msg = (
                f"{operator} is not defined between the logarithmic units {known} "
                "and a value without units."
            )
            raise UnitError(msg)
        is_power = operator in (np.power, np.float_power)
        if is_power and np.ndim(other) > 0 and data_units is not None and not reversed:
            msg = f"{operator} with units {data_units} needs a scalar exponent."
            raise UnitError(msg)
        # An exponent, or a logaddexp operand, must be dimensionless itself:
        # the data are bare, so a scale in its units (µϵ, %) would be lost.
        # with one side unitful, the exponent is the patch exactly when reversed
        exponent_has_units = is_power and (data_units is not None) == reversed
        wants_dimensionless = exponent_has_units or operator in (
            np.logaddexp,
            np.logaddexp2,
        )
        if wants_dimensionless and _has_scale(known):
            msg = (
                f"{operator} needs a dimensionless operand without a scale, "
                f"not {known}; convert it to dimensionless first "
                "(Patch.convert_units('dimensionless') or "
                "Quantity.to('dimensionless')), or drop the units."
            )
            raise UnitError(msg)
        # The exponent's value decides the units of a power; for every other
        # operation any value does, so a pair whose bare result is not zero
        # is tried first (2 // 1.5 is 1, and reversed 1.5 // 2 is 0).
        probe_other = other if is_power and np.ndim(other) == 0 else 1.5
        dimensionless = get_quantity("dimensionless")
        assert dimensionless is not None
        patch_q = data_units if data_units is not None else dimensionless
        other_q = other_units if other_units is not None else dimensionless
        # µϵ is dimensionless, so the registry would coerce the bare side
        # into it (1.5 becomes 1.5e6 µϵ) instead of asking it to adopt.
        # A logarithmic unit (dBm) stands in too, so its powers are refused.
        is_scaled = _has_scale(known) or _is_logarithmic_unit(known)
        stand_in = is_scaled and not _needs_equal_units(operator)
        if known.dimensionless and _needs_equal_units(operator):
            patch_q = other_q = known
        elif stand_in:
            # Elsewhere a scale is coerced too (2 µϵ // 1.5 is 0), so metres
            # stand in for the unit and are mapped back to it after.
            meter = get_quantity("meter")
            assert meter is not None
            if data_units is not None:
                patch_q = meter
            else:
                other_q = meter

        # the registry lacks float_power; its units are those of power
        probe_op = np.power if operator is np.float_power else operator

        def _probe(value, probe_other):
            pair = (value * patch_q, probe_other * other_q)
            try:
                return probe_op(*(pair[::-1] if reversed else pair))
            except DimensionalityError:
                # equal units needed: the side without adopts the other's
                adopt = data_units if data_units is not None else other_units
                pair = (value * adopt, probe_other * adopt)
                try:
                    return probe_op(*(pair[::-1] if reversed else pair))
                except DimensionalityError as er:
                    msg = f"{operator} failed with units {data_units} and {other_units}"
                    raise UnitError(msg) from er

        try:
            probe, plain = None, 0.0
            pairs = ((2.0, 1.5), (1.5, 2.0), (3.0, 2.0), (2.0, 3.0))
            if is_power:
                pairs = ((2.0, probe_other),)
            for value, probe_other in pairs:
                probe = _probe(value, probe_other)
                pair = (value, probe_other)
                plain = operator(*(pair[::-1] if reversed else pair))
                if not hasattr(probe, "units") or (np.isfinite(plain) and plain != 0):
                    break
        except UnitError:
            raise
        except (TypeError, ValueError):
            # The unit registry does not implement this ufunc, or cannot
            # hold this scalar (a bool), or the ufunc wants dimensioned
            # operands (matmul); numpy does the work, and the units are
            # whatever they were, on whichever side had them — unless the
            # result is boolean, which has none.
            new_data = _apply_op(patch.data, other, operator, reversed)
            return new_data, attrs.update(data_units=_fallback_label(new_data, known))
        new_data = _apply_op(patch.data, other, operator, reversed)
        if not hasattr(probe, "units"):
            # a comparison: no units
            return new_data, attrs.update(data_units=None)
        if not (np.isfinite(plain) and plain != 0):
            # Only a power gets here, its scalar operand zero or not finite:
            # an unscaled dimensionless result stays so, others are undefined.
            assert is_power, f"no usable probe for {operator}"
            if _has_scale(known) or probe.units != dimensionless.units:
                msg = (
                    f"{operator} with units {data_units} has no defined units "
                    f"for the exponent {other}; drop the units first."
                )
                raise UnitError(msg)
            return new_data, attrs.update(data_units=get_quantity_str(probe.units))
        try:
            result = probe / plain
        except TypeError:
            # a logarithmic level cannot be divided by a number, but it has
            # kept its unit through the operation
            return new_data, attrs.update(data_units=get_quantity_str(probe.units))
        if stand_in and (power := result.dimensionality["[length]"]):
            if power != 1 and _is_logarithmic_unit(known):
                msg = f"{operator} with logarithmic units {known} has no defined units."
                raise UnitError(msg)
            result = result.magnitude * known.magnitude**power * known.units**power
        return new_data, attrs.update(data_units=_label(result))

    def _apply_op_both_unitful(
        patch, other, operator, attrs, data_units, other_units, reversed=False
    ):
        """
        Apply the operation with units on both sides through the registry.

        Two known units are left to the unit registry to reconcile or
        reject; the result's data are its magnitudes in the registry's
        units (a scale in either side's units is folded into the data).
        Offset units are the exception: the registry's ufunc dispatch does
        not handle them, so they are done by hand — the other side is
        converted to the patch's units, a difference is a delta, extrema
        and comparisons keep or drop the units, anything else is refused.
        """
        if _is_offset_unit(data_units) or _is_offset_unit(other_units):
            return _apply_op_both_offset(
                patch, other, operator, attrs, data_units, other_units, reversed
            )
        try:
            result = _apply_op(
                _quantity(patch.data, data_units),
                _quantity(other, other_units),
                operator,
                reversed,
            )
        except DimensionalityError as er:
            msg = f"{operator} failed with units {data_units} and {other_units}"
            raise UnitError(msg) from er
        except TypeError:
            # The unit registry does not implement this ufunc; numpy does,
            # on the data, with `other` expressed in the patch's units and
            # the units left as they were.
            if other_units == data_units:
                other_data = other  # untouched, dtype included
            else:
                try:
                    in_patch_units = _quantity(other, other_units).to(data_units.units)
                except DimensionalityError as er:
                    msg = f"{operator} failed with units {data_units} and {other_units}"
                    raise UnitError(msg) from er
                other_data = in_patch_units.magnitude / data_units.magnitude
            new_data = _apply_op(patch.data, other_data, operator, reversed)
            return new_data, attrs.update(
                data_units=_fallback_label(new_data, data_units)
            )
        if hasattr(result, "units"):
            return result.magnitude, attrs.update(
                data_units=get_quantity_str(result.units)
            )
        # Result is unitless (e.g., from boolean comparison)
        return result, attrs.update(data_units=None)

    def _apply_op_both_offset(
        patch, other, operator, attrs, data_units, other_units, reversed=False
    ):
        """
        Apply an operation where an offset unit (degC) meets another unit.

        Two temperatures may be subtracted (a delta), ranked, or compared,
        never added. A temperature and a difference (delta_degC, or any
        unit convertible to it) may be added, and the difference taken
        from the temperature; the result is a temperature.
        """
        patch_offset = _is_offset_unit(data_units)
        other_offset = _is_offset_unit(other_units)
        refused = UnitError(
            f"{operator} is not defined for the offset units "
            f"{data_units if patch_offset else other_units}."
        )
        if patch_offset and other_offset:
            if operator not in _OFFSET_UNIT_OPERATORS or operator is np.add:
                raise refused
            # every offset unit is a temperature, so this always converts
            other_data = _quantity(other, other_units).to(data_units.units).magnitude
            new_data = _apply_op(patch.data, other_data, operator, reversed)
            if _is_boolean(new_data):
                return new_data, attrs.update(data_units=None)
            if operator is np.subtract:
                one, zero = _quantity(1.0, data_units), _quantity(0.0, data_units)
                return new_data, attrs.update(data_units=str((one - zero).units))
            return new_data, attrs.update(data_units=_label(data_units))
        # one temperature, one difference: the temperature must be the
        # minuend of a subtraction, and the sum or difference is a temperature
        absolute = data_units if patch_offset else other_units
        temperature_first = patch_offset != reversed
        if operator not in (np.add, np.subtract) or (
            operator is np.subtract and not temperature_first
        ):
            raise refused
        delta = (_quantity(1.0, absolute) - _quantity(0.0, absolute)).units
        try:
            if patch_offset:
                other = _quantity(other, other_units).to(delta).magnitude
                patch_data = patch.data
            else:
                patch_data = _quantity(patch.data, data_units).to(delta).magnitude
        except DimensionalityError as er:
            msg = f"{operator} failed with units {data_units} and {other_units}"
            raise UnitError(msg) from er
        new_data = _apply_op(patch_data, other, operator, reversed)
        return new_data, attrs.update(data_units=_label(absolute))

    def _apply_op_units(
        patch, other, operator, attrs, reversed=False, other_units=None
    ):
        """
        Apply the operation with units on at least one side.

        `other_units` is the quantity one unit of `other` stands for when
        `other` is another patch's data; a bare number, array, or unit-less
        patch has none, and a Quantity or Unit carries its own.
        """
        data_units = get_quantity(attrs.data_units)
        if isinstance(other, Unit):
            other = 1 * other
        elif isinstance(other, str):
            if (quantity := get_quantity(other)) is None:
                msg = f"{other!r} names no units; a string operand must."
                raise UnitError(msg)
            other = quantity
        if isinstance(other, Quantity):
            other, other_units = other.magnitude, 1.0 * other.units
        if data_units is not None and other_units is not None:
            return _apply_op_both_unitful(
                patch, other, operator, attrs, data_units, other_units, reversed
            )
        return _apply_op_one_unitful(
            patch, other, operator, attrs, data_units, other_units, reversed
        )

    # Count patch operands (we only support binary ops on patches).
    patch_is_patch = isinstance(patch, dc.Patch)
    other_is_patch = isinstance(other, dc.Patch)
    patch_count = int(patch_is_patch) + int(other_is_patch)
    # We only support binary ops on patch.
    assert patch_count >= 1, "apply_ufunc requires at least one Patch operand."
    # Make sure patch is a patch. Reverse if needed.
    reversed = False
    if other_is_patch and not patch_is_patch:
        patch, other = other, patch
        reversed = True
    # Whether the operand which is not `patch` is one, before alignment
    # replaces it with its data.
    other_is_patch = isinstance(other, dc.Patch)

    # Taken before the operands are aligned and possibly replaced below:
    # what went in is what decides which data comes out.
    members = [x.attrs for x in (patch, other) if isinstance(x, dc.Patch)]
    other_units = None
    if patch_count > 1:
        patch, other, coords, attrs, other_units = _get_coords_attrs_from_patches(
            patch, other
        )
    else:
        patch = _ensure_array_compatible(patch, other)
        coords, attrs = patch.coords, patch.attrs
    # Apply operation; only two unitless operands skip the unit registry.
    has_units = attrs.data_units is not None or other_units is not None
    if has_units or isinstance(other, Quantity | Unit | str):
        new_data, attrs = _apply_op_units(
            patch, other, operator, attrs, reversed, other_units=other_units
        )
    else:
        new_data = _apply_op(patch.data, other, operator, reversed)
        if operator is np.arctan2:  # an angle, as the registry gives it
            attrs = attrs.update(data_units="radians")

    # A ufunc is not a patch function, so nothing else names it. Without
    # this, `patch + 1` and `patch - (-1)` produce the same data and the
    # same id, though they are different operations. Guarded, so that a
    # process which has turned the ids off does not hash operands for a
    # value nothing will read.
    rest = () if other_is_patch else (other,)
    given = [x for x in (patch, other) if isinstance(x, dc.Patch)]
    operation = ids_enabled() and try_operation_id(
        "Ufunc",
        {
            "name": getattr(operator, "__name__", str(operator)),
            "reversed": reversed,
            # `args` reaches the operator too, so two calls which
            # differ only in those are two operations.
            "operands": _without_patch_values((*rest, *args), given),
            "kwargs": _without_patch_values(kwargs, given),
        },
    )
    attrs = stamp(attrs, members, operation or None)
    return patch.new(data=new_data, coords=coords, attrs=attrs)


class _BoundPatchUFunc:
    """A ufunc bound to a specific patch instance."""

    def __init__(self, np_ufunc, patch):
        self.np_ufunc = np_ufunc
        self.patch = patch
        self.__name__ = getattr(np_ufunc, "__name__", "patch_ufunc")
        self.__doc__ = getattr(np_ufunc, "__doc__", None)

    def __call__(self, *args, **kwargs):
        """Call the ufunc with the bound patch."""
        return apply_ufunc(self.np_ufunc, self.patch, *args, **kwargs)

    def reduce(self, dim=None, dtype=None, **kwargs):
        """Apply ufunc reduction along specified dimensions."""
        return apply_ufunc(
            self.np_ufunc.reduce, self.patch, dim=dim, dtype=dtype, **kwargs
        )

    def accumulate(self, dim=None, dtype=None, **kwargs):
        """Apply ufunc accumulation along specified dimensions."""
        return apply_ufunc(
            self.np_ufunc.accumulate, self.patch, dim=dim, dtype=dtype, **kwargs
        )


class PatchUFunc:
    """
    A ufunc wrapper that can be applied to patches with dimension support.

    This class wraps numpy ufuncs to work seamlessly with DASCore patches,
    providing support for dimension-aware operations, coordinate preservation,
    and method binding.

    Parameters
    ----------
    np_ufunc : np.ufunc
        The numpy ufunc to wrap.

    Examples
    --------
    >>> import numpy as np
    >>> import dascore as dc
    >>> from dascore.utils.array import PatchUFunc
    >>>
    >>> # Create a patch ufunc from np.add
    >>> add_ufunc = PatchUFunc(np.add)
    >>> patch = dc.get_example_patch()
    >>>
    >>> # Use it to operate on patches
    >>> result = add_ufunc(patch, patch)
    >>>
    >>> # Use accumulate and reduce methods
    >>> cumsum = add_ufunc.accumulate(patch, dim="time")
    >>> total = add_ufunc.reduce(patch, dim="distance")
    >>>
    >>> # Bind to patch instance for cleaner syntax
    >>> bound_ufunc = add_ufunc.__get__(patch, type(patch))
    >>> result2 = bound_ufunc.reduce(dim="time")  # No patch argument needed

    Notes
    -----
    - Automatically handles dimension-to-axis conversion when `dim` parameter is used
    - Preserves patch coordinates and attributes appropriately
    - Supports method binding via the descriptor protocol
    - Methods call `dascore.utils.array.apply_ufunc` under the hood
    """

    def __init__(self, np_ufunc):
        self.np_ufunc = np_ufunc
        self.__name__ = getattr(np_ufunc, "__name__", "patch_ufunc")
        self.__doc__ = getattr(np_ufunc, "__doc__", None)

    def __get__(self, obj, objtype=None):
        """Bind to a patch instance, returning a _BoundPatchUFunc."""
        if obj is None:
            return self
        return _BoundPatchUFunc(self.np_ufunc, obj)

    def __call__(self, patch, *args, **kwargs):
        """Call the ufunc with a patch as first argument."""
        return apply_ufunc(self.np_ufunc, patch, *args, **kwargs)

    def reduce(self, patch, dim=None, dtype=None, **kwargs):
        """Apply ufunc reduction along specified dimensions."""
        return apply_ufunc(self.np_ufunc.reduce, patch, dim=dim, dtype=dtype, **kwargs)

    def accumulate(self, patch, dim=None, dtype=None, **kwargs):
        """Apply ufunc accumulation along specified dimensions."""
        return apply_ufunc(
            self.np_ufunc.accumulate, patch, dim=dim, dtype=dtype, **kwargs
        )


def _apply_reduction(func, data, axis):
    """
    Apply a reduction to data, using its own array namespace if it can.

    nan_reduce handles the dtypes the standard cannot reduce.
    """
    if not is_numpy(data):
        if (name := NAN_REDUCTIONS.get(func)) is not None:
            return nan_reduce(name, data, axis=axis)
        if (name := REDUCTIONS.get(func)) is not None:
            return getattr(array_namespace(data), name)(data, axis=axis)
    # Numpy data, or an aggregation the standard has no name for: a median, or
    # a callable passed to aggregate. It gets the array as-is, exactly as
    # before dascore knew about other backends, and decides the output's
    # backend.
    return func(data, axis=axis)


def _find_patches(args, kwargs):
    """Return any patches in args and kwargs."""
    patches1 = [x for x in args if isinstance(x, dc.Patch)]
    patches2 = [x for x in kwargs.values() if isinstance(x, dc.Patch)]
    return patches1 + patches2


def _strip_data_from_patch(patch):
    """Get data from patches."""
    return patch.data if isinstance(patch, dc.Patch) else patch


def _get_dims_and_inds_from_signature(
    patch, sig, args, kwargs
) -> tuple[tuple[str, ...], tuple]:
    """
    Get dimension over which function was applied, and indices to re-expand result.
    """

    def _normalize_axes(axis, ndim: int) -> tuple[int, ...]:
        """
        Normalize axis spec (int | tuple[int] | list[int] | None)
        to a tuple of positive ints.
        """
        if axis is None:
            return tuple(range(ndim))  # reduce over all axes
        if isinstance(axis, Iterable) and not isinstance(axis, str | bytes):
            axes = tuple(int(a) for a in axis)
        else:
            axes = (int(axis),)
        # normalize negatives and dedupe but preserve order
        seen = set()
        out = []
        for a in axes:
            a = a % ndim
            if a not in seen:
                seen.add(a)
                out.append(a)
        return tuple(out)

    def get_effective_axes(sig, args, kwargs, ndim: int) -> tuple[int, ...]:
        """
        Return the axes the function will operate on, normalized to positive indices.
        If the function has no 'axis' parameter, returns an empty tuple (unknown/no-op).
        """
        params = sig.parameters
        # bind *partially* so missing, defaulted params are allowed
        bound = sig.bind_partial(*args, **(kwargs or {}))
        assert "axis" in params, "axis must be defined in signature"
        axis = bound.arguments.get("axis", params["axis"].default)
        if axis is inspect._empty or axis is None:
            axis = None  # treat as default

        return _normalize_axes(axis, ndim)

    axes = get_effective_axes(sig, args, kwargs, patch.ndim)
    # get indexes needed to re-expand array
    inds = tuple(
        None if num in axes else slice(None, None) for num in range(patch.ndim)
    )
    dims = tuple(patch.dims[x] for x in axes)
    return dims, inds


def _diff_coords(a, n=1, axis=-1, prepend=None, append=None):
    """Return coords for np.diff, labelling each difference by its midpoint."""
    if prepend is not None or append is not None:
        msg = "np.diff does not support prepend or append for patches."
        raise ParameterError(msg)
    coord = a.get_coord(dim := a.dims[axis])
    if n == 0:
        return a.coords
    values = coord.values
    # Integers become floats before subtracting so they cannot wrap.
    if values.dtype.kind in "iu":
        values = values.astype(np.float64)
    start, stop = values[: max(len(values) - n, 0)], values[n:]
    values = start + (stop - start) / 2
    return a.coords.update(**{dim: coord.update(values=values, units=coord.units)})


def _reassemble_patch(result, patch, func, args, kwargs):
    """
    Method to put the patch back together.
    """
    if func is np.diff:
        return patch.new(data=result, coords=_diff_coords(*args, **kwargs))
    # Simple case, data shape hasn't changed.
    if result.shape == patch.shape:
        return patch.new(data=result)
    # Otherwise, we have to do some detective work to figure out what happened
    # to the array so we can adjust the coords accordingly.
    try:
        sig = inspect.signature(func)
    # Some ufunc methods can fail introspection on certain numpy/python combos.
    except (ValueError, AttributeError, TypeError):
        ufunc_method_name = {"reduce": _dummy_reduce, "accumulate": _dummy_accumulate}
        name = getattr(func, "__name__", None)
        if name in ufunc_method_name:
            sig = inspect.signature(ufunc_method_name[name])
        else:
            raise

    if "axis" in sig.parameters:
        dims, inds = _get_dims_and_inds_from_signature(patch, sig, args, kwargs)
        # re-expand array, unless numpy kept the dims. Newer ufunc.reduce
        # signatures take keepdims through **kwargs, so check both.
        bound = sig.bind_partial(*args, **kwargs).arguments
        if not kwargs.get("keepdims", bound.get("keepdims")):
            result = result[inds]
        new_coords = {x: patch.get_coord(x).reduce_coord() for x in dims}
        cm = patch.coords.update(**new_coords)
        return patch.new(data=result, coords=cm)
    else:
        # This case should have already been caught at the start of this function.
        assert result.shape != patch.shape
        func_name = getattr(func, "__name__", None)
        msg = f"Cannot reassemble result of {func_name} without an axis parameter."
        raise ParameterError(msg)


def apply_array_func(func, *args, **kwargs):
    """
    Apply an array function.

    Numpy functions have no array API equivalent, so patches from other
    backends are converted to numpy and the result converted back.
    """
    _raise_on_out(kwargs)
    refuse_lazy(getattr(func, "__name__", "operation"), _operand_arrays(args, kwargs))
    if (data := _get_foreign_data(args, kwargs)) is not None:
        name = getattr(func, "__name__", "operation")
        runner = functools.partial(_apply_array_func, func)
        return numpy_fallback(name, data, runner, args, kwargs, stacklevel=2)
    return _apply_array_func(func, *args, **kwargs)


def _apply_array_func(func, *args, **kwargs):
    """Apply an array function to numpy backed patches."""
    # Only handle functions involving Patches
    patches = _find_patches(args, kwargs)
    assert len(patches), "No patches found in apply_array_func"
    first_patch = patches[0]

    # Convert dim to axis for numpy functions
    converted_kwargs = swap_kwargs_dim_to_axis(first_patch, kwargs)
    converted_args = args

    _args = tuple(_strip_data_from_patch(a) for a in converted_args)
    _kwargs = {k: _strip_data_from_patch(v) for k, v in converted_kwargs.items()}

    # Call the array function
    result = func(*_args, **_kwargs)
    # If we didn't get an array back, try to package it as an array
    if not is_array(result):
        result = array(result)
    # Then we need to put the array back into the patch, but account for
    # dimensions that may have changed.
    patch = _reassemble_patch(
        result, first_patch, func, converted_args, converted_kwargs
    )

    # An array function is not a patch function either, so nothing else
    # names it: without this `np.mean(patch, axis=0)` leaves the ids where
    # they were and claims nothing was done.
    operation = ids_enabled() and try_operation_id(
        "ArrayFunc",
        {
            "name": _array_func_name(func),
            # The positional arguments say which reduction it was:
            # `np.mean(patch, 0)` and `np.mean(patch, 1)` are two.
            "args": _without_patch_values(converted_args, patches),
            "kwargs": _without_patch_values(converted_kwargs, patches),
        },
    )
    attrs = stamp(patch.attrs, [x.attrs for x in patches], operation or None)
    if attrs is not patch.attrs:
        patch = patch.new(attrs=attrs)
    return _clear_units_if_bool_dtype(patch)


def _array_func_name(func) -> str:
    """
    Return the name an array function is recorded under.

    A ufunc method arrives here as the bound `np.add.reduce`, whose
    `__name__` is only "reduce" -- so `np.add.reduce` and
    `np.multiply.reduce` would be one operation without the ufunc it
    belongs to.
    """
    name = getattr(func, "__name__", str(func))
    owner = getattr(getattr(func, "__self__", None), "__name__", None)
    return f"{owner}.{name}" if owner else name


def _without_patch_values(values, patches):
    """
    Return arguments with anything an operation id should not hold replaced.

    A patch is an *input*, not a parameter, so it becomes a marker naming
    its place among `patches`, the operation's inputs. A numpy dtype has no
    encoding of its own, so it is spelled out.
    """
    places = {id(x): index for index, x in enumerate(patches)}

    def _plain(value):
        if isinstance(value, dc.Patch):
            return PatchMarker(places.get(id(value), len(places)))
        if isinstance(value, np.dtype):
            return str(value)
        return value

    if isinstance(values, Mapping):
        return {key: _plain(value) for key, value in values.items()}
    return tuple(_plain(x) for x in values)


# Mapping of ufunc dispatches. Keys are method name or num input/num output.
UFUNC_MAP = {
    (2, 1): _apply_binary_ufunc,
    (1, 1): _apply_unary_ufunc,
    "reduce": apply_array_func,
    "accumulate": apply_array_func,
}


def _get_foreign_data(args, kwargs):
    """Return the data of the first non-numpy backed operand, or None."""
    values = (*args, *kwargs.values())
    patch_data = (x.data for x in values if isinstance(x, dc.Patch))
    return next((x for x in (*patch_data, *values) if is_foreign(x)), None)


def _operand_can_apply(value, data):
    """Determine if a ufunc operand can be used with the data's namespace."""
    if _is_python_scalar(value):
        return True
    if getattr(value, "dtype", None) is None:
        return False
    # Arrays from a third backend can't be mixed with the data's own.
    if is_foreign(value) and array_namespace(value) is not array_namespace(data):
        return False
    return _is_inexact(value)


def _backend_can_apply(ufunc, key, args, kwargs, data):
    """
    Determine if a ufunc can be applied in the data's own namespace.

    The numpy fallback is always correct, so this only answers yes where
    the standard is known to agree with numpy. The standard has narrower
    dtype domains and no value-based promotion, so eg numpy's rint casts
    integers up to floats while the standard's round leaves them alone.
    """
    # Only element-wise ufuncs have array API equivalents; reductions and
    # numpy functions (__array_function__) have to use numpy.
    if key not in ((1, 1), (2, 1)):
        return False
    # Numpy-only ufunc options (where, casting, dtype) have no equivalent.
    if kwargs:
        return False
    # Units are implemented with pint, which only wraps numpy arrays. A
    # second patch's units become a quantity while its coords are aligned,
    # after this runs, so they have to be caught here too.
    if any(isinstance(x, Quantity | Unit) for x in args):
        return False
    patches = [x for x in args if isinstance(x, dc.Patch)]
    if len(patches) > 1 and any(x.attrs.data_units for x in patches):
        return False
    # Integer and boolean data are where the two disagree most, so they use
    # numpy; patch data are floating point nearly always.
    if not _is_inexact(data):
        return False
    operands = (x.data if isinstance(x, dc.Patch) else x for x in args)
    if not all(_operand_can_apply(x, data) for x in operands):
        return False
    return _get_backend_ufunc(ufunc, data) is not None


def apply_ufunc(ufunc, *args, **kwargs):
    """
    Apply a ufunc to one or more patches.

    Parameters
    ----------
    ufunc
        The ufunc to use.
    *args
        Additional positional arguments, can contain patches.
    **kwargs
        Keyword arguments, can contain patches. ``out`` is refused, as is
        a ``where`` mask on element-wise ufuncs; use ``patch.data`` for those.

    Examples
    --------
    >>> from dascore.utils.array import apply_ufunc
    >>> import numpy as np
    >>> import dascore as dc
    >>> patch = dc.get_example_patch()
    >>>
    >>> # Call abs on a patch.
    >>> new1 = apply_ufunc(np.abs, patch)
    >>>
    >>> # Add two patches
    >>> new2 = apply_ufunc(np.add, patch, patch)
    >>>
    >>> # multiply the patch by 10
    >>> new3 = apply_ufunc(np.multiply, patch, 10)

    Notes
    -----
    See [numpy's ufunc docs](https://numpy.org/doc/stable/reference/ufuncs.html)
    """
    _raise_on_out(kwargs)
    is_ufunc = isinstance(ufunc, np.ufunc)
    # Without out, NumPy leaves the cells outside the mask unset.
    if is_ufunc and kwargs.get("where", True) is not True:
        msg = (
            "The 'where' parameter cannot be used in element-wise patch "
            "functions. Use the patch.data array directly."
        )
        raise ParameterError(msg)
    if is_ufunc:
        key = (ufunc.nin, ufunc.nout)
    else:
        key = ufunc.__name__
    # Handle bad key.
    if (func := UFUNC_MAP.get(key, None)) is None:
        msg = (
            f"ufuncs with input/output numbers or method of {key} are not "
            f"supported for use with Patch. Use the patch.data array directly."
        )
        raise ParameterError(msg)
    # Whichever operand is lazy, before any is converted or applied.
    refuse_lazy(getattr(ufunc, "__name__", "operation"), _operand_arrays(args, kwargs))
    patches = [x for x in (*args, *kwargs.values()) if isinstance(x, dc.Patch)]
    if len(patches) > 1 and not any(_is_plain_numpy(x) for x in patches):
        # Of one array library: no patch's data are put on another's, by a
        # fallback through NumPy or otherwise. A NumPy patch of no backend
        # is taken in by the other's library, as it always was, and the
        # result is of the first patch's backend.
        name = getattr(ufunc, "__name__", "operation")
        _refuse_mixed([x.data for x in patches], f"{name} of two patches")
    data = _get_foreign_data(args, kwargs)
    if data is None or _backend_can_apply(ufunc, key, args, kwargs, data):
        out = func(ufunc, *args, **kwargs)
    else:
        name = getattr(ufunc, "__name__", "operation")
        runner = functools.partial(func, ufunc)
        out = numpy_fallback(name, data, runner, args, kwargs, stacklevel=2)
    return _clear_units_if_bool_dtype(out)


def patch_array_ufunc(self, ufunc, method, *inputs, **kwargs):
    """
    Called when a numpy ufunc is applied to a patch (__array_ufunc__).
    """
    method = ufunc if method == "__call__" else getattr(ufunc, method, ufunc)
    return apply_ufunc(method, *inputs, **kwargs)


def patch_array_function(self, func, types, args, kwargs):
    """
    Intercept NumPy functions for patch operations.

    Parameters
    ----------
    func : callable
        The NumPy function being called.
    types : tuple
        Types involved in the call.
    args : tuple
        Positional arguments to the function.
    kwargs : dict
        Keyword arguments to the function.
    """
    # Only handle functions involving Patches
    assert any(issubclass(t, dc.Patch) for t in types)
    if getattr(func, "__module__", "").startswith("numpy.fft"):
        msg = (
            f"np.fft.{func.__name__} does not support patches; use patch.dft, "
            "or apply it to patch.data."
        )
        raise ParameterError(msg)
    if (handler := ARRAY_FUNCTION_HANDLERS.get(func)) is not None:
        return handler(*args, **kwargs)
    return apply_array_func(func, *args, **kwargs)


def _axes(patch, axis) -> tuple[int, ...]:
    """Return the axes of a numpy axis spec, validated as numpy does; None is all."""
    if axis is None:
        return tuple(range(patch.ndim))
    return normalize_axis_tuple(axis, patch.ndim)


def _axis_dims(patch, axis) -> tuple[str, ...]:
    """Return the dimension names of a numpy axis spec; None means all."""
    return tuple(patch.dims[x] for x in _axes(patch, axis))


def _transpose(a, axes=None):
    """np.transpose for patches."""
    return a.transpose(*(a.dims[::-1] if axes is None else _axis_dims(a, axes)))


def _swapaxes(a, axis1, axis2):
    """np.swapaxes for patches."""
    axes = list(range(a.ndim))
    axes[axis1], axes[axis2] = axes[axis2], axes[axis1]
    return _transpose(a, axes)


def _squeeze(a, axis=None):
    """np.squeeze for patches."""
    return a.squeeze(None if axis is None else _axis_dims(a, axis))


def _flip(m, axis=None):
    """np.flip for patches; the coordinates flip with the data."""
    return m.flip(*_axis_dims(m, axis))


def _gradient(f, *varargs, axis=None, edge_order=1):
    """np.gradient for patches; one patch per axis, as numpy returns."""
    axes = _axes(f, axis)
    # One scalar spacing applies to every axis; otherwise one per axis.
    if len(varargs) == 1 and np.ndim(varargs[0]) == 0:
        varargs = varargs * len(axes)
    spacing = [(x,) for x in varargs] or [()] * len(axes)
    out = tuple(
        apply_array_func(np.gradient, f, *space, axis=ax, edge_order=edge_order)
        for ax, space in zip(axes, spacing, strict=True)
    )
    return out[0] if len(out) == 1 else out


def _refuse_sort(*args, **kwargs):
    """Refuse functions which reorder values, leaving coordinates meaningless."""
    msg = (
        "Sorting a patch's values leaves its coordinates meaningless; apply "
        "the function to patch.data, or use patch.sort_coords to sort by a "
        "coordinate."
    )
    raise ParameterError(msg)


# Numpy functions the generic path gets wrong, mapped to patch-aware versions.
ARRAY_FUNCTION_HANDLERS = {
    np.transpose: _transpose,
    np.swapaxes: _swapaxes,
    np.squeeze: _squeeze,
    np.flip: _flip,
    np.flipud: lambda m: _flip(m, 0),
    np.fliplr: lambda m: _flip(m, 1),
    np.gradient: _gradient,
    np.angle: lambda z, deg=False: np.degrees(z.angle()) if deg else z.angle(),
    np.sort: _refuse_sort,
    np.argsort: _refuse_sort,
    np.partition: _refuse_sort,
    np.argpartition: _refuse_sort,
}


def hash_array(arr: np.ndarray) -> str:
    """
    Return a stable hash for a NumPy array.

    Fast path:
        - zero-copy for C-contiguous arrays
    Fallback:
        - makes one contiguous copy for non-contiguous arrays

    The hash includes:
        - dtype (the full field description of a structured one)
        - shape
        - raw array bytes

    Returns
    -------
    str
        32-character hex string (16-byte BLAKE2b digest).

    Examples
    --------
    >>> import numpy as np
    >>> from dascore.utils.array import hash_array
    >>> a = np.array([1.0, 2.0, 3.0])
    >>> h = hash_array(a)
    >>> assert isinstance(h, str) and len(h) == 32
    >>> # Same data always produces the same hash
    >>> assert hash_array(a) == hash_array(a.copy())
    >>> # Different dtype produces a different hash
    >>> assert hash_array(a) != hash_array(a.astype(np.float32))
    """
    arr = np.asarray(arr)
    if arr.dtype.hasobject:
        msg = "hash_array does not support object arrays."
        raise ParameterError(msg)

    h = hashlib.blake2b(digest_size=DIGEST_SIZE)

    # A length-prefixed header of the dtype and shape, so that the shape's
    # bytes cannot read as data, nor two record layouts of one width alike.
    header = json.dumps([dtype_description(arr.dtype), list(arr.shape)])
    header = header.encode("ascii")
    h.update(len(header).to_bytes(8, "little"))
    h.update(header)
    if not arr.size:
        return h.hexdigest()

    # .data rather than memoryview(...) throughout: it is the same zero-copy
    # object, and numpy types it as a memoryview.
    if arr.flags.c_contiguous and arr.dtype.kind not in {"M", "m"}:
        # Zero-copy fast path
        h.update(arr.data.cast("B"))
    else:
        # Canonicalize layout; this also handles datetime/timedelta dtypes,
        # which do not expose a Python buffer directly. The uint8 view must
        # come before .data -- a datetime64 buffer cannot be exported.
        h.update(np.ascontiguousarray(arr).view(np.uint8).data)

    return h.hexdigest()

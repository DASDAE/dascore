"""Basic operations for patches."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from typing import Any

import numpy as np
import pandas as pd
from pydantic import ConfigDict
from scipy.fft import next_fast_len
from scipy.ndimage import correlate1d

import dascore as dc
from dascore._lazy.contract import Pointwise, Unchanged
from dascore.compat import array
from dascore.constants import PatchType, samples_arg_description
from dascore.core.attrs import PatchAttrs
from dascore.core.coordmanager import (
    BaseCoordManager,
    CoordManager,
    CoordManagerInput,
)
from dascore.core.coords import get_coord
from dascore.core.processor import (
    PatchProcessor,
    _position_free_if_relative,
    register_kernel,
)
from dascore.core.source import ArraySource
from dascore.exceptions import ParameterError
from dascore.models import ArrayLike
from dascore.models.base import values_equal
from dascore.proc.coords import _fill_scalar
from dascore.units import _quantities_equal, get_quantity
from dascore.utils.array import _apply_binary_ufunc
from dascore.utils.array_api import (
    _as_numpy_dtype,
    _float_dtype,
    _is_single,
    _makes_floats,
    _result_dtype,
    array_namespace,
    asarray_like,
    backend_name,
    device,
    is_numpy,
    nan_reduce,
    to_numpy,
    warn_numpy_fallback,
)
from dascore.utils.docs import compose_docstring
from dascore.utils.identity import (
    _ID_FIELDS,
    _without_ids,
    ids_enabled,
    inside_operation,
    new_id,
    stamp,
    strong_data_id,
    try_operation_id,
)
from dascore.utils.misc import _get_nullish, broadcast_for_index
from dascore.utils.moving import move_max
from dascore.utils.patch import (
    _align_metadata,
    _apply_alignment,
    get_dim_axis_value,
)
from dascore.utils.time import dtype_time_like
from dascore.utils.window import resolve_window
from dascore.warnings import DASCoreWarning

# An attr a patch does not state at all, which no value can equal.
_MISSING = object()

# The dtypes which promise, without the values being looked at, that there
# is no imaginary part: bool, signed and unsigned integers, and floats.
_REAL_KINDS = ("b", "i", "u", "f")


def _known_real(data) -> bool:
    """
    Whether the dtype alone says the data has no imaginary part.

    Object arrays are not among them: their dtype says nothing about the
    elements, and `np.conj` really does conjugate a complex object held in
    one. Anything whose dtype cannot be read is treated the same way --
    not known to be real, so the operation runs.
    """
    dtype = getattr(data, "dtype", None)
    if (kind := getattr(dtype, "kind", None)) is not None:
        return kind in _REAL_KINDS
    if dtype is None:
        return False
    # A backend whose dtypes carry no `kind` -- the standard does not ask
    # for one -- is asked through its own namespace instead. Without this
    # every such array reads as "not known to be real", and the operation
    # runs `real`/`conj` on data the standard forbids them for.
    with suppress(Exception):
        return not array_namespace(data).isdtype(dtype, "complex floating")
    return False


def _pointwise_unless_real(dtype):
    """
    The contract of an operation which hands real data back as they are.

    Read from the dtype, as `_known_real` reads it, so the lazy no-op is
    the eager one: the patch itself, with its own id.
    """
    return Unchanged() if np.dtype(dtype).kind in _REAL_KINDS else Pointwise()


def _as_float(data):
    """
    Promote data which cannot hold a fraction to floats.

    Numpy promotes when dividing or subtracting a float; the array API
    standard has no mixed kind promotion, so it has to be explicit.
    """
    xp = array_namespace(data)
    if xp.isdtype(data.dtype, ("real floating", "complex floating")):
        return data
    return xp.astype(data, xp.float64)


def _with_dtype(meta, dtype):
    """
    Return `meta` stating `dtype`, and an empty plan.

    The metadata itself when it already states that dtype, so an operation
    whose kernel hands the data back is still seen to change nothing.
    """
    return (meta if dtype == meta.dtype else meta.new(dtype=dtype)), {}


def _ratio_metadata(meta):
    """
    Return `meta` with the data units cancelled, where it states any.

    Named rather than divided: units with an offset, as degC, do not divide.
    """
    if meta.attrs.data_units is None:
        return meta
    return meta.update_attrs(data_units="dimensionless")


def _real_dtype_metadata(meta):
    """Return `meta` stating the real counterpart of its dtype; see `_with_dtype`."""
    return _with_dtype(meta, _result_dtype(meta.dtype, real=True))


def _data_id_given(patch, attrs) -> bool:
    """Whether the caller installed a data id of its own rather than the patch's."""
    return getattr(attrs, "data_id", "") != getattr(patch.attrs, "data_id", "")


# What an id does not speak for: which data it is, and how it was reached.
# Never a parameter of the change either: two routes to one array are one id.
_UNSTAMPED = {**dict.fromkeys(_ID_FIELDS, ""), "history": ()}


def _same_coords(coords, other) -> bool:
    """
    Whether two coord managers hold the same coordinates, laid out alike.

    `CoordManager.__eq__` compares values approximately and ignores the
    order of the dims; which array a patch is can afford neither.
    """
    if coords is other:
        return True
    if coords.dims != other.dims or coords.dim_map != other.dim_map:
        return False
    first, second = coords.coord_map, other.coord_map
    return all(first[name].data_id == second[name].data_id for name in first)


def _named_mutation(patch, attrs, name: str, params: Mapping, changed: bool):
    """
    Return the ids a metadata change made outside an operation leaves behind.

    Inside one the operation stamps its own result, a call which changed
    nothing keeps what it was given, and a data id the caller stated is its
    own. Metadata, which describes data it does not hold, is left to the
    routes which build it (the readers and the index).
    """
    if not changed or inside_operation() or not hasattr(patch, "_data"):
        return attrs
    if not ids_enabled():
        # A changed patch claims no id rather than the one it came from.
        return _without_ids(attrs)
    if _data_id_given(patch, attrs):
        return attrs
    # The attrs being installed, not the patch's, so an origin the call
    # states is the result's origin.
    return stamp(attrs, [attrs], try_operation_id(name, params))


def _replacement_attrs(patch, data, coords, attrs, dtype):
    """Return the ids `update` leaves behind when it is not inside an operation."""
    if inside_operation() or not hasattr(patch, "_data"):
        return attrs
    on = ids_enabled()
    # A caller which named the array has said what this is. Checked before
    # anything is compared: an operation stamps its result and installs it
    # through here, and it has just worked out that very answer.
    if on and _data_id_given(patch, attrs):
        return attrs
    replaced_data = data is not None and data is not patch._data
    if replaced_data or (dtype is not None and dtype != patch.dtype):
        if not on:
            return _without_ids(attrs)
        # An array nothing can be derived for; where it came from still stands.
        return attrs.update(data_id=new_id())
    params = {}
    if not _same_coords(coords, patch.coords):
        params["coords"] = coords
    if attrs is not patch.attrs:
        stated = attrs.model_copy(update=_UNSTAMPED)
        if stated != patch.attrs.model_copy(update=_UNSTAMPED):
            params["attrs"] = stated
    return _named_mutation(patch, attrs, "update", params, bool(params))


def set_dims(self: PatchType, **kwargs: str) -> PatchType:
    """
    Set dimension to non-dimensional coordinate.

    Parameters
    ----------
    **kwargs
        A mapping indicating old_dim: new_dim where new_dim refers to
        the name of a non-dimensional coordinate which will become a
        dimensional coordinate. The old dimensional coordinate will
        become a non-dimensional coordinate.

    Examples
    --------
    >>> import numpy as np
    >>> import dascore as dc
    >>> patch = dc.get_example_patch()
    >>> # add new coordinate, random numbers length of time dim
    >>> my_coord = np.random.random(patch.coord_shapes["time"])
    >>> out = (
    ...    patch.update_coords(my_coord=("time", my_coord))  # add my_coord
    ...    .set_dims(time="my_coord") # set mycoord as dim (rather than time)
    ... )
    >>> assert "my_coord" in out.dims
    """
    cm = self.coords.set_dims(**kwargs)
    changed = not _same_coords(cm, self.coords)
    attrs = _named_mutation(self, self.attrs, "set_dims", kwargs, changed)
    return self.new(coords=cm, attrs=attrs)


def pipe(self: PatchType, func: Callable[..., PatchType], *args, **kwargs) -> PatchType:
    """
    Pipe the patch to a function.

    This is primarily useful for maintaining a chain of patch calls for
    a function.

    Parameters
    ----------
    func
        The function to pipe the patch. It must take a patch instance as
        the first argument followed by any number of positional or keyword
        arguments, then return a patch.
    *args
        Positional arguments that get passed to func.
    **kwargs
        Keyword arguments passed to func.

    Examples
    --------
    >>> import dascore as dc
    >>> patch = dc.get_example_patch()
    >>>
    >>> # Define a custom function that squares the data
    >>> def square_data(patch):
    ...     return patch.new(data=patch.data ** 2)
    >>>
    >>> # Use pipe to apply the function
    >>> squared = patch.pipe(square_data)
    >>>
    >>> # Can also chain with other methods
    >>> result = patch.pipe(square_data).mean(dim="time")
    """
    return func(self, *args, **kwargs)


def update_attrs(self: PatchType, **attrs) -> PatchType:
    """
    Update patch attrs and return a new Patch.

    Parameters
    ----------
    **attrs
        Attrs to add/update. Nested `coords` payloads are not accepted here;
        use `patch.update_coords(...)` for coordinate changes.

    Notes
    -----
    Keys such as `time_min`, `time_max`, `time_step` or `d_time`, which name
    one of the patch's dimensions, are stored as attributes and do not move
    the coordinate; a DASCoreWarning points to `Patch.update_coords`.

    Examples
    --------
    >>> import dascore as dc
    >>> patch = dc.get_example_patch()
    >>>
    >>> # Update existing attributes
    >>> updated = patch.update_attrs(instrument_type="DAS")
    >>>
    >>> # Add new custom attributes
    >>> with_custom = patch.update_attrs(processing_date="2024-01-01")
    """
    stated = self.attrs.model_dump(exclude_unset=True)
    out_attrs = self.attrs.from_dict({**stated, **attrs})
    # Before attrs and coords were separated these keys moved coordinates.
    names = {
        "{}_min": "{}_min",
        "{}_max": "{}_max",
        "{}_step": "{}_step",
        "d_{}": "{}_step",
    }
    keys = {n.format(d): c.format(d) for d in self.dims for n, c in names.items()}
    if coord_keys := [k for k in keys if k in attrs]:
        use = ", ".join(f"{keys[k]}=..." for k in coord_keys)
        msg = (
            f"update_attrs stores {coord_keys} as attributes and leaves the "
            f"coordinates unchanged; use Patch.update_coords({use}) to change them."
        )
        warnings.warn(msg, DASCoreWarning, stacklevel=2)
    if not inside_operation():
        # Only the keys the caller wrote, each against what the patch says
        # now: restating a value is not a change, and comparing whole
        # models costs more than the call itself.
        # As validated, so that "m" and a unit object are one spelling.
        params = {
            key: out_attrs.get(key, _MISSING) for key in attrs if key not in _UNSTAMPED
        }
        changed = any(
            not values_equal(self.attrs.get(key, _MISSING), value)
            for key, value in params.items()
        )
        out_attrs = _named_mutation(self, out_attrs, "update_attrs", params, changed)
    return self.new(attrs=out_attrs)


def pin_id(self: PatchType) -> PatchType:
    """
    Return the patch with a `data_id` hashed from the data it holds.

    Pinning replaces a weak `data_id` (derived without reading anything)
    with a strong one, so every id derived afterwards builds on content
    verified here. Any patch can be pinned, and pinning again changes
    nothing. `origin_id`, history and the source are left alone. It reads
    the whole array, about a second per gigabyte.

    [`strong_data_id`](`dascore.utils.identity.strong_data_id`) gives the
    same id without pinning, so a caller can record that the weak id a
    patch carries names the same array. Inside a patch function the
    function's own stamp replaces the pin, so pin its result instead.

    Examples
    --------
    >>> import dascore as dc
    >>> patch = dc.get_example_patch()
    >>>
    >>> pinned = patch.pin_id()
    >>> # Equal patches built apart from one another share the id.
    >>> assert pinned.attrs.data_id == dc.get_example_patch().pin_id().attrs.data_id
    >>> assert pinned.pin_id().attrs.data_id == pinned.attrs.data_id
    """
    strong = strong_data_id(self)
    if getattr(self.attrs, "data_id", "") == strong:
        return self
    # Copied, not revalidated: the id describes the attrs as they are.
    return self.new(attrs=self.attrs.model_copy(update={"data_id": strong}))


# Which data a patch is and what was done to it are not part of what it
# *is*: two patches holding the same data are equal however they were made.
# The ids, and what attrs pickled before they were renamed call them.
_LINEAGE = {"origin_id", "data_id", "patch_id", "processing_id"}


def equals(self: PatchType, other: Any, only_required_attrs=True, close=False) -> bool:
    """
    Determine if the current patch equals another.

    The order of the dimensions counts: a patch doesn't equal its transpose.

    Patches whose labels have different units are not equal, nor are ones
    where only one side has units. Nothing is converted: the same places in
    metres and in feet are not equal either.

    Parameters
    ----------
    other
        A Patch (could be equal) or some other type (not equal)
    only_required_attrs
        If True, only compare required attributes. This helps avoid issues
        with comparing histories or custom attrs of patches, for example.
    close
        If True, the data can be "close" using np.allclose, otherwise
        all data must be equal.

    Examples
    --------
    >>> import dascore as dc
    >>> patch1 = dc.get_example_patch()
    >>> patch2 = dc.get_example_patch()
    >>>
    >>> # Test equality
    >>> are_equal = patch1.equals(patch2)
    >>>
    >>> # Test with modified patch
    >>> modified = patch1.update_attrs(custom_attr="test")
    >>> equal_ignoring_custom = patch1.equals(modified, only_required_attrs=True)
    >>>
    >>> # Test with close comparison for numerical data
    >>> noisy = patch1.new(data=patch1.data + 1e-10)
    >>> close_equal = patch1.equals(noisy, close=True)
    """
    # different types are not equal
    if not isinstance(other, type(self)):
        return False
    # The coords and attrs are compared where a `PatchMeta` compares them,
    # so a patch and the metadata describing it cannot answer differently.
    if not self._metadata_equals(other, only_required_attrs):
        return False
    # Test data equality or proximity; equal coords have equal shapes.
    if close and not np.allclose(self.data, other.data):
        return False
    if not close and not np.equal(self.data, other.data).all():
        return False
    return True


def bool_patch(self: PatchType):
    """
    Get the boolean value of a patch.

    This follows the NumPy convention of raising a ValueError if the patch
    has more than one element. Otherwise, it returns the truthiness of the
    one element.
    """
    return bool(self.data)


def update(
    self: PatchType,
    data: ArrayLike | np.ndarray | None = None,
    coords: CoordManagerInput | CoordManager | None = None,
    dims: Sequence[str] | None = None,
    attrs: Mapping | PatchAttrs | None = None,
    dtype: Any = None,
    source: ArraySource | None = None,
) -> PatchType:
    """
    Return a copy of the Patch with replaced data, coords, dims, or attrs.

    This rebuilds the patch wholesale: `replace`, `update` and `new` are
    the same method. A `coords` mapping becomes the whole coordinate set,
    so coordinates it does not name are dropped; use
    [`update_coords`](`dascore.Patch.update_coords`) to change some
    coordinates and keep the rest.

    The kind is preserved: a patch gives back a patch, and a `PatchMeta`
    gives back metadata. Use
    [`to_patch`](`dascore.PatchMeta.to_patch`) to give metadata data.

    Parameters
    ----------
    data
        An array-like containing data, an xarray DataArray object, or a
        Patch. Metadata holds none, so giving it data here is an error.
    coords
        The coordinates, or dimensional labels for the data. These can be
        passed in three forms:
        {coord_name: data}
        {coord_name: ((dimensions,), data)}
        {coord_name: (dimensions, data)}
    dims
        A sequence of dimension strings. The first entry corresponds to the
        first axis of data, the second to the second dimension, and so on.
    attrs
        Optional attributes (non-coordinate metadata) passed as a dict.
    dtype
        The dtype of the data. Metadata, which holds none, takes the one it
        is given; a patch checks its data against it.
    source
        Internal I/O source metadata. If omitted, retain the current source.

    Examples
    --------
    >>> import dascore as dc
    >>> patch = dc.get_example_patch()
    >>> # Replace the data, keeping the coordinates and attrs.
    >>> doubled = patch.replace(data=patch.data * 2)
    >>> # Replace every coordinate; ones not named are dropped.
    >>> bare = patch.replace(coords={x: patch.get_coord(x) for x in patch.dims})
    """
    coords = coords if coords is not None else self.coords
    if dims is None:
        dims = coords.dims if isinstance(coords, BaseCoordManager) else self.dims
    coords = self._coord_manager(coords, dims)
    if attrs is not None:
        attrs = PatchAttrs.from_dict(attrs)
    else:
        attrs = self.attrs
    attrs = _replacement_attrs(self, data, coords, attrs, dtype)
    # Each kind keeps what it is: `drop_data` and `to_patch`, not a
    # keyword here, are how data come and go.
    out = self._new_like(data, coords, attrs, dtype)
    if source is None and (source := self._source) is not None:
        # A source loads the array it was made for, not one replaced or relaid.
        described = (self.dims, self.shape, self.dtype)
        if data is not None or (out.dims, out.shape, out.dtype) != described:
            source = source.detach()
    out._source = source
    return out


class Abs(PatchProcessor):
    """
    Take the absolute value of the patch data.

    Examples
    --------
    >>> import dascore as dc
    >>> patch = dc.get_example_patch()
    >>> out = patch.abs()
    """

    # The plan never reads where the coordinates start.
    position_free = True

    def get_metadata(self, meta):
        """Complex data have a real magnitude; every other dtype keeps its own."""
        return _real_dtype_metadata(meta)

    def chunk_contract(self, dtype, plan):
        """Each sample's magnitude needs only that sample."""
        return Pointwise()

    def kernel(self, data):
        """Return the magnitude of every sample."""
        return array_namespace(data).abs(data)


class Conj(PatchProcessor):
    """
    Apply the complex conjugate of the patch data.

    Examples
    --------
    >>> import dascore
    >>> pa = dascore.get_example_patch()
    >>>
    >>> # Example 1
    >>> dft = pa.dft(None)  # multi-dim dft
    >>> conj = dft.conj()
    """

    def chunk_contract(self, dtype, plan):
        """Pointwise, and nothing to do for real data."""
        return _pointwise_unless_real(dtype)

    def kernel(self, data):
        """Return the conjugate; real data come back as the same array, a no-op."""
        if _known_real(data):
            return data
        return array_namespace(data).conj(data)


class Real(PatchProcessor):
    """
    Return a new patch with the real part of the data array.

    Examples
    --------
    >>> import dascore
    >>> pa = dascore.get_example_patch()
    >>> out = pa.real()
    """

    # The plan never reads where the coordinates start.
    position_free = True

    def get_metadata(self, meta):
        """Complex data have a real part of the real dtype; real data are kept."""
        return _real_dtype_metadata(meta)

    def chunk_contract(self, dtype, plan):
        """Pointwise, and nothing to do for real data."""
        return _pointwise_unless_real(dtype)

    def kernel(self, data):
        """Return the real part, or the data which is already only that."""
        if _known_real(data):
            return data
        return array_namespace(data).real(data)


class Imag(PatchProcessor):
    """
    Return a new patch with the imaginary part of the data array.

    Examples
    --------
    >>> import dascore
    >>> pa = dascore.get_example_patch()
    >>> out = pa.imag()
    """

    # The plan never reads where the coordinates start.
    position_free = True

    def get_metadata(self, meta):
        """The imaginary part is real; real data give zeros of their own dtype."""
        return _real_dtype_metadata(meta)

    def chunk_contract(self, dtype, plan):
        """Each sample's imaginary part needs only that sample."""
        return Pointwise()

    def kernel(self, data):
        """
        Return the imaginary part, which is zero for real data.

        Built here rather than through `imag`: numpy answers zero for a
        real array and the standard refuses the question.
        """
        xp = array_namespace(data)
        if _known_real(data):
            return xp.zeros_like(data)
        return xp.imag(data)


class Angle(PatchProcessor):
    """
    Return a new patch with the phase angles from the data array, in radians.

    Examples
    --------
    >>> import dascore
    >>> pa = dascore.get_example_patch()
    >>> out = pa.angle()
    """

    __version__ = "1.1"
    data_type = ""

    # The plan never reads where the coordinates start.
    position_free = True

    def get_metadata(self, meta):
        """The angle is real, and floating point for integer and bool data."""
        meta = meta.update_attrs(data_units="radians")
        return _with_dtype(meta, _angle_dtype(meta.dtype))

    def chunk_contract(self, dtype, plan):
        """Each sample's angle needs only that sample."""
        return Pointwise()

    def numpy_kernel(self, data):
        """Return the phase angle of every sample."""
        return np.angle(data)

    def kernel(self, data):
        """Return the phase angle, as atan2 of the imaginary and real parts."""
        xp = array_namespace(data)
        if xp.isdtype(data.dtype, "complex floating"):
            return xp.atan2(xp.imag(data), xp.real(data))
        # In the dtype numpy's angle gives, which another library may not.
        real = xp.astype(data, _angle_dtype(data.dtype), copy=False)
        return xp.atan2(xp.zeros_like(real), real)


def _angle_dtype(dtype):
    """
    Return the dtype numpy's angle gives data of a dtype, in their backend.

    Numpy's own promotion, worked out on an empty array of the dtype:
    it is not one rule, since bool goes to float64 and int8 to float16.
    """
    empty = np.empty(0, _as_numpy_dtype(dtype))
    return _result_dtype(np.angle(empty).dtype, like=dtype)


@compose_docstring(sample_explanation=samples_arg_description)
class Normalize(PatchProcessor):
    """
    Normalize a patch along a specified dimension.

    By default each slice along `dim` is divided by a single norm of that
    whole slice. Giving a `window` divides each sample by the norm of a
    window centered on it instead, which is automatic gain control: late,
    weak arrivals come up to the amplitude of early, strong ones. The result
    is a ratio, so stated data units become dimensionless.

    NaN values are ignored when computing the norm. They remain NaN in the
    output but do not affect any other sample. Slices, or windows, with a
    norm of zero -- meaning they contain nothing but zeros and NaN -- are
    returned unscaled.

    Parameters
    ----------
    dim
        The dimension along which the normalization takes place.
    norm
        Divisor: axis L1 norm (``"l1"``), L2 norm (``"l2"``), maximum
        absolute value (``"max"``), or sample magnitude (``"bit"``).
    window
        Moving-window length, in units of `dim` unless `samples`
        is True. The window is centered on the sample it scales and is
        reflected where it runs off either end of `dim`, so every sample is
        scaled. If None, the whole slice is one window. Not supported for
        `norm="bit"`, which is already a sample-by-sample operation.
    samples
        {sample_explanation}

    Notes
    -----
    Even window lengths in coordinate units are raised to the next odd number;
    with ``samples=True``, an even sample count raises `ParameterError`.
    Reflection gives every input sample an output without introducing new
    nulls, unlike [`rolling`](`dascore.Patch.rolling`), which leaves
    incomplete windows null.

    Windowed L2 and L1 norms use RMS and mean absolute value, respectively, so
    scale does not depend on window length. Whole-slice L2 and L1 retain their
    established sum-based definitions.

    Examples
    --------
    >>> import dascore as dc
    >>> patch = dc.get_example_patch()
    >>> l2_norm = patch.normalize(dim="time", norm="l2")
    >>> max_norm = patch.normalize(dim="distance", norm="max")
    >>> bit_norm = patch.normalize(dim="time", norm="bit")
    >>>
    >>> # Automatic gain control: divide by the RMS of a 1 second window.
    >>> agc = patch.normalize(dim="time", norm="l2", window=1)
    >>> agc = patch.normalize(dim="time", norm="l2", window=251, samples=True)
    """

    __version__ = "1.1"
    dim: str
    norm: str = "l2"
    window: Any | None = None
    samples: bool = False

    data_type = ""

    # The plan never reads where the coordinates start.
    position_free = True

    def get_metadata(self, meta):
        """Return a ratio's metadata, the axis, and any window in samples."""
        axis = meta.get_axis(self.dim)
        if self.window is None:
            return _ratio_metadata(meta), {"axis": axis}
        if self.norm == "bit":
            msg = (
                "normalize(norm='bit') scales each sample by its own magnitude, "
                "so a window means nothing. Drop the window, or pick another norm."
            )
            raise ParameterError(msg)
        # A window has to be centered on the sample it scales, so it must
        # hold an odd number of them.
        window = resolve_window(
            meta,
            {self.dim: self.window},
            samples=self.samples,
            allow_multiple=False,
            require_odd=True,
            require_evenly_sampled=False,
            enforce_lt_coord=True,
        )
        return _ratio_metadata(meta), {"axis": axis, "window": int(window.size[0])}

    def get_dtype(self, dtype):
        """Return the data made floats; scipy's windows widen half floats."""
        if self.window is None:
            return _float_dtype(dtype)
        return _float_dtype(dtype, np.float32)

    def kernel(self, data, *, axis, window=None):
        """Return the data with each slice, or window, divided by its norm."""
        if window is None:
            return _normalize_kernel(data, axis, self.norm)
        return _windowed_normalize_kernel(data, axis, self.norm, window)


def _window_mean(data, window: int, axis: int):
    """
    Return the mean of a centered window, summed a window at a time.

    Not `dascore.utils.moving.move_mean`, and not for want of trying: both
    engines behind it run one accumulator along the axis, adding the sample
    which enters a window and subtracting the one which leaves. Squaring
    first, as `l2` does, squares the data's dynamic range, and what the
    accumulator then loses to cancellation is unbounded next to a window
    which should have come out near zero -- a mute, a dead channel, the
    quiet before an arrival. It reads as a small negative number, whose
    square root is null, so a single loud sample can blank the rest of its
    trace. Correlating against an explicit kernel sums each window on its
    own and cannot drift, at the cost of reading the window rather than
    stepping it.
    """
    weights = np.full(window, 1.0 / window, dtype=data.dtype)
    return correlate1d(data, weights, axis=axis, mode="reflect")


def _windowed_normalize_kernel(data, axis: int, norm: str, window: int):
    """Divide each sample by a norm of the window centered on it."""
    if norm not in {"l1", "l2", "max"}:
        msg = (
            f"Norm value of {norm} is not supported. "
            f"Supported values are {('l1', 'l2', 'max')}"
        )
        raise ValueError(msg)
    original = data
    numpy_input = is_numpy(data)
    if not numpy_input:
        # The moving windows come from scipy, which numpy alone can feed.
        warn_numpy_fallback("normalize", backend_name(data))
        data = to_numpy(data)
    # The moving windows are scipy filters, which have no float16.
    data = data.astype(_float_dtype(data.dtype, np.float32), copy=False)
    # Anything not finite is read as zero so the window sums skip it, and
    # counted separately so it does not drag the mean toward zero either.
    # Infinities are excluded along with the nulls because these windows
    # are computed by running arithmetic: one infinity inside a running
    # sum leaves NaN behind it long after the window has moved past.
    # The engine is pinned rather than chosen so that installing
    # bottleneck cannot change what a patch normalizes to at the edges.
    valid = np.isfinite(data)
    filled = np.where(valid, data, 0.0)
    if norm == "max":
        # An absolute value is never negative, so a null read as zero
        # cannot win a window which holds anything else.
        divisor = move_max(np.abs(filled), window, axis=axis, engine="scipy")
    else:
        order = int(norm[-1])
        powers = np.abs(filled) ** float(order)
        counted = _window_mean(valid.astype(powers.dtype), window, axis)
        summed = _window_mean(powers, window, axis)
        # A window of nothing but nulls sums to zero as well, so it falls
        # through to the zero divisor guard below rather than dividing here.
        safe_count = np.where(counted == 0, 1.0, counted)
        divisor = (summed / safe_count) ** (1.0 / order)
    # Not `== 0`: a window whose samples are all zero can leave a mean a
    # hair below it, which a fractional power would turn into a null.
    out = data / np.where(divisor <= 0, 1.0, divisor)
    return out if numpy_input else asarray_like(out, original)


def _scale_by(data, envelope):
    """Return data, made float if it cannot hold a fraction, times an envelope."""
    data = _as_float(data)
    return data * asarray_like(envelope, data)


class PowCoord(PatchProcessor):
    """
    Scale the data by coordinate values raised to a power.

    This is the deterministic counterpart of automatic gain control (see
    [`normalize`](`dascore.Patch.normalize`)): the gain depends only on where
    a sample sits along a coordinate, not on the amplitudes around it, so
    amplitudes stay comparable from one trace to the next. Raising time to a
    power of one or two is the usual correction for the geometric spreading
    and attenuation which make later arrivals weaker.

    Parameters
    ----------
    patch
        The patch to scale.
    relative
        If True, count the coordinate from its own start, so the gain curve
        begins at one and the first sample keeps its amplitude. If False,
        use the coordinate's absolute values, which raises the data units to
        match.
    **kwargs
        Dimension names and the power to raise each to, e.g. `time=2`.

    Notes
    -----
    - The relative curve is `((coord - coord[0]) / step + 1) ** power`, which
      is one, two, three ... raised to the power. Counting from one rather
      than zero is what keeps a power from zeroing the first sample.

    - An unevenly sampled coordinate has no one step, so its first is used:
      the curve is the offset from the start measured in first steps, plus
      one. Every sample still gets a distinct gain, but the spacing of the
      curve no longer follows the spacing of the coordinate.

    - That makes the curve a function of the sample, not of the physical
      span, so the same patch resampled gains differently: the sample one
      second in is the 250th at 250 Hz and the 125th at 125 Hz. Within one
      patch every trace is gained identically, which is what makes their
      amplitudes comparable; across patches of different sample rates they
      are not, so gain before resampling or not at all.

    - That curve is a ratio of coordinate values and so carries no units,
      which is why `relative=True` leaves the data units alone. An absolute
      curve does carry them, so `relative=False` multiplies the data units by
      the coordinate's, raised to the same power.

    - `relative=False` is refused for time coordinates. Their absolute values
      count from an epoch, and a power of the seconds since 1970 says nothing
      about the data.

    Examples
    --------
    >>> import dascore as dc
    >>> patch = dc.get_example_patch()
    >>>
    >>> # Correct for spreading which grows as the square of traveltime.
    >>> gained = patch.pow_coord(time=2)
    >>>
    >>> # Along the fiber instead.
    >>> gained = patch.pow_coord(distance=1)
    >>>
    >>> # Both at once.
    >>> gained = patch.pow_coord(time=2, distance=1)
    """

    __version__ = "1.1"
    relative: Any = True

    model_config = ConfigDict(extra="allow")

    # Where its values are measured from decides; see the function.
    position_free = _position_free_if_relative

    def get_metadata(self, meta):
        """Return metadata with the gained units, and each dimension's curve."""
        extras = self.model_extra or {}
        dim_axis_values = get_dim_axis_value(meta, kwargs=extras, allow_multiple=True)
        # The curve is built in the data's own precision, so a float32 patch is
        # not doubled in size by being gained.
        gain_dtype = np.float32 if _is_single(meta.dtype) else np.float64
        data_units = get_quantity(meta.attrs.data_units)
        curves = []
        for dim, axis, power in dim_axis_values:
            # Sorted, because a gain curve says "further along the coordinate
            # means more gain", which an unsorted coordinate cannot mean.
            coord = meta.get_coord(dim, require_sorted=True)
            curve = _coord_gain_curve(
                coord, float(power), self.relative, dim, gain_dtype
            )
            shape = [1] * len(meta.dims)
            shape[axis] = curve.size
            curves.append(curve.reshape(shape))
            coord_units = get_quantity(coord.units)
            if not self.relative and coord_units is not None:
                # Data carrying no units is dimensionless, as it is everywhere
                # else units are combined, rather than a reason to drop the
                # coordinate's.
                gain_units = coord_units ** float(power)
                data_units = (
                    gain_units if data_units is None else data_units * gain_units
                )
        out = meta
        if not _quantities_equal(data_units, get_quantity(meta.attrs.data_units)):
            # The units moved, so whatever the data was called -- velocity,
            # strain rate -- it is not that any more.
            out = meta.update_attrs(data_units=data_units, data_type="")
        if curves:
            out = _with_dtype(out, _float_dtype(meta.dtype, gain_dtype))[0]
        return out, {"curves": curves}

    def kernel(self, data, *, curves):
        """Return the data times each gain curve in turn."""
        for curve in curves:
            data = _scale_by(data, curve)
        return data


def _coord_gain_curve(
    coord, power: float, relative: bool, dim: str, dtype
) -> np.ndarray:
    """Return the gain curve a coordinate raised to a power makes."""
    values = coord.values
    if not relative:
        if dtype_time_like(coord.dtype):
            msg = (
                f"pow_coord cannot raise the absolute values of '{dim}' to a "
                "power because they are times, counted from an epoch which "
                "has nothing to do with the data. Use relative=True."
            )
            raise ParameterError(msg)
        with np.errstate(all="ignore"):
            return _check_finite(np.asarray(values, dtype=dtype) ** power, dim, power)
    if values.size < 2:
        # A lone sample is the start of the coordinate, and its gain is one.
        return np.ones(values.size, dtype=dtype)
    step = coord.step if coord.evenly_sampled else values[1] - values[0]
    with np.errstate(all="ignore"):
        offsets = np.asarray((values - values[0]) / step, dtype=dtype)
        return _check_finite((offsets + 1.0) ** power, dim, power)


def _check_finite(curve: np.ndarray, dim: str, power: float) -> np.ndarray:
    """Return the gain curve, or say which coordinate could not make one."""
    if np.all(np.isfinite(curve)):
        return curve
    # One guard for every way the arithmetic can fail: a coordinate holding
    # something which is not finite, a negative power of a coordinate which
    # passes through zero, a fractional power of a negative one. Naming
    # them apart would not help the caller, who has one coordinate and one
    # power to look at either way.
    msg = (
        f"pow_coord cannot build a gain curve from '{dim}' raised to "
        f"{power}: the result is not finite everywhere. With relative=False "
        f"the coordinate's own values are raised to the power, so one which "
        f"crosses zero or runs negative has no curve for every power."
    )
    raise ParameterError(msg)


def _normalize_kernel(data, axis: int, norm: str):
    """Divide each slice along an axis by the norm named."""
    data = _as_float(data)
    xp = array_namespace(data)
    if norm in {"l1", "l2"}:
        order = int(norm[-1])
        # Equivalent to np.linalg.norm, but skips NaN rather than letting a
        # single null blank every sample sharing its slice. The float exponent
        # promotes ints so the powers cannot overflow a narrow dtype.
        powers = xp.abs(data) ** float(order)
        norm_values = nan_reduce("sum", powers, axis=axis) ** (1 / order)
        divisor = xp.expand_dims(norm_values, axis=axis)
    elif norm == "max":
        maxes = nan_reduce("max", xp.abs(data), axis=axis)
        divisor = xp.expand_dims(maxes, axis=axis)
    elif norm == "bit":
        divisor = xp.abs(data)
    else:
        msg = (
            f"Norm value of {norm} is not supported. "
            f"Supported values are {('l1', 'l2', 'max', 'bit')}"
        )
        raise ValueError(msg)
    # A zero divisor means there is nothing but zeros and nulls to scale, so
    # divide those by one; the zeros stay zero and the nulls stay null.
    one = xp.asarray(1, dtype=divisor.dtype)
    return data / xp.where(divisor == 0, one, divisor)


class Standardize(PatchProcessor):
    """
    Standardize data by removing the mean and scaling to unit variance.

    The standard score of a sample x is calculated as:

    z = (x - u) / s
    where u is the mean and s the standard deviation along `dim`. It is a
    ratio, so stated data units become dimensionless.

    NaN values are ignored when computing the mean and standard deviation. They
    remain NaN in the output but do not affect any other sample.

    Parameters
    ----------
    dim
        The dimension along which the normalization takes place.

    Examples
    --------
    ```{python}
    import dascore as dc

    patch = dc.get_example_patch()

    # standardize along the time axis
    standardized_time = patch.standardize('time')

    # standardize along the x axis
    standardized_distance = patch.standardize('distance')
    ```
    """

    __version__ = "1.1"
    dim: str

    data_type = ""

    # The plan never reads where the coordinates start.
    position_free = True

    def get_metadata(self, meta):
        """Return a ratio's metadata, and the axis to standardize along."""
        return _ratio_metadata(meta), {"axis": meta.get_axis(self.dim)}

    get_dtype = _makes_floats

    def kernel(self, data, *, axis):
        """Return the data centred and scaled along its dimension."""
        data = _as_float(data)
        mean = nan_reduce("mean", data, axis=axis, keepdims=True)
        std = nan_reduce("std", data, axis=axis, keepdims=True)
        return (data - mean) / std


# This is left here to not break compatibility. It also forces `apply_ufunc`
# to be imported in to this module where it used to live. In the rare chance
# a user tries to access it directly from here it will still work.
apply_operator = _apply_binary_ufunc


class Dropna(PatchProcessor):
    """
    Return a patch with nullish values dropped along dimension.

    Parameters
    ----------
    dim
        The dimension along which to drop nullish values.
    how
        "any" or "all". If "any" drop label if any null values.
        If "all" drop label if all values are nullish.
    include_inf
        If True, drop all non-finite values.

    Notes
    -----
    When include_inf is False, "nullish" is defined by `pandas.isnull`.
    When include_inf is True (default), "nullish" includes non-finite values
    (NaN, inf, -inf) as determined by `numpy.isfinite`

    Examples
    --------
    >>> import dascore as dc
    >>> # load an example patch which has some NaN values.
    >>> patch = dc.get_example_patch("patch_with_null")
    >>> # drop all time labels that have a single null value
    >>> out = patch.dropna("time", how="any")
    >>> # drop all distance labels that have all null values
    >>> out = patch.dropna("distance", how="all")
    """

    dim: Any
    how: Any = "any"
    include_inf: Any = True

    def get_metadata(self, meta):
        """Return the metadata as it is, and the axis to drop along."""
        # Which labels go depends on the values, so `reconcile` says.
        return meta, {"axis": meta.get_axis(self.dim)}

    def numpy_kernel(self, data, *, axis):
        """Return the kept data and which labels they are; the data if none drop."""
        func = np.any if self.how == "any" else np.all
        to_drop = ~np.isfinite(data) if self.include_inf else pd.isnull(data)
        # need to iterate each non-dim axis and collapse with func
        to_drop = func(to_drop, axis=tuple(set(range(data.ndim)) - {axis}))
        if not np.any(to_drop):  # nothing nullish along this dimension
            return data
        to_keep = ~to_drop
        return data[broadcast_for_index(data.ndim, axis, to_keep)], to_keep

    def reconcile(self, data, out, meta):
        """Return the patch of the kept labels, and of what rides them."""
        data, to_keep = data
        positions = np.flatnonzero(to_numpy(to_keep))
        coords, _ = meta.coords.isel(**{self.dim: positions})
        return out.new(coords=coords).to_patch(data)


class Fillna(PatchProcessor):
    """
    Return a patch with nullish values replaced by a value.

    Parameters
    ----------
    patch
        The patch which may contain nullish values.
    value
        The value to replace nullish values with.
    include_inf
        If True, also fill all non-finite values.

    Notes
    -----
    When include_inf is False, "nullish" is defined by `pandas.isnull`.
    When include_inf is True (default), "nullish" includes non-finite values
    (NaN, inf, -inf) as determined by `numpy.isfinite`

    Examples
    --------
    >>> import dascore as dc
    >>> # load an example patch which has some NaN values.
    >>> patch = dc.get_example_patch("patch_with_null")
    >>>
    >>> # Replace all occurrences of NaN with 0
    >>> out = patch.fillna(0)
    >>>
    >>> # Replace all occurrences of NaN with 5
    >>> out = patch.fillna(5)
    """

    value: Any
    include_inf: bool = True

    def numpy_kernel(self, data):
        """Return a copy with the nullish values filled; the data if none."""
        to_replace = ~np.isfinite(data) if self.include_inf else pd.isnull(data)
        if not np.any(to_replace):
            return data
        new_data = data.copy()
        new_data[to_replace] = self.value
        return new_data

    def kernel(self, data):
        """Return the data with the nullish values filled; the data if none."""
        xp = array_namespace(data)
        to_replace = ~xp.isfinite(data) if self.include_inf else xp.isnan(data)
        if not xp.any(to_replace):
            return data
        value = xp.asarray(self.value, dtype=data.dtype, device=device(data))
        return xp.where(to_replace, value, data)


def _pad_tuple(value, samples, coord):
    """
    Get a tuple, in samples, of (pad_to_start, pad_to_end).
    """
    if value in {"fft", "correlate"}:
        target_length = len(coord) if value == "fft" else 2 * len(coord) - 1
        # Determine value so that the output dim will be a fast length.
        value = (0, next_fast_len(target_length) - len(coord))
        samples = True  # ensure padding isn't interpreted as coord units.
    elif not isinstance(value, Sequence):
        value = (value, value)
    if not samples:  # Ensure values are in samples.
        value = tuple(coord.get_sample_count(x) for x in value)
    return value


def _padded_coord(coord, pad_tuple, expand_coords):
    """Get the new coordinate along the expanded axis."""
    # A pad of no samples leaves the coordinate exactly as it was,
    # rather than rebuilding it from its values -- which would widen
    # an integer coordinate to hold a NaN nothing is going to write.
    if not any(pad_tuple):
        return coord
    if expand_coords and coord.evenly_sampled:
        # Extend the grid itself: rebuilding from the rounded step would
        # move every label of a fractional grid. Stored labels on their
        # step within float rounding are restated as that grid.
        base = coord if coord._grid is not None else coord.snap()
        total = len(coord) + pad_tuple[0] + pad_tuple[1]
        return base._with_runs((base.runs[0].sliced(-pad_tuple[0], 1, total),))
    return _grown_coord(coord, pad_tuple, _get_nullish)


def _grown_coord(coord, widths, fill_for):
    """Return `coord` padded by `widths` with `fill_for(dtype)`, from its values."""
    values = coord.values
    # An integer coordinate has to widen to hold the NaN which says
    # nothing is known where samples were added.
    if np.issubdtype(values.dtype, np.integer):
        values = values.astype(np.float64)
    padded = np.pad(values, pad_width=widths, constant_values=fill_for(values.dtype))
    # Units passed rather than updated onto the coordinate: a
    # coordinate built from new data starts with none, so the
    # meters a distance was measured in would come off here.
    return get_coord(data=padded, units=coord.units)


def _pad_fill(dtype):
    """What a padded coordinate holds where nothing was measured."""
    # The spellings a projection onto uncovered channels already
    # uses: blank text, an unset number, and not a member.
    if dtype.kind in "US":
        return ""
    if dtype.kind == "b":
        return False
    return _get_nullish(dtype)


def _padded_associated_coords(coords, pad_tuples):
    """Grow the coordinates measured on a padded dimension with it."""
    out = {}
    for name, coord_dims in coords.dim_map.items():
        if name in pad_tuples or pad_tuples.keys().isdisjoint(coord_dims):
            continue
        widths = [pad_tuples.get(x, (0, 0)) for x in coord_dims]
        # A pad of no samples is not a pad: `pad(time="fft")` on a
        # patch already of a fast length asks for one, and widening
        # an integer coordinate there would change it for nothing.
        if not any(any(x) for x in widths):
            continue
        grown = _grown_coord(coords.coord_map[name], widths, _pad_fill)
        out[name] = (coord_dims, grown)
    return out


def _pad_array(data, pad_width, constant_values=0):
    """Return data with `constant_values` added along each axis, as np.pad does."""
    xp = array_namespace(data)
    # Some backends refuse a numpy scalar as a fill value.
    if isinstance(constant_values, np.generic):
        constant_values = constant_values.item()
    for axis, widths in enumerate(pad_width):
        if not any(widths):
            continue
        fills = [
            xp.full(
                (*data.shape[:axis], width, *data.shape[axis + 1 :]),
                constant_values,
                dtype=data.dtype,
                device=device(data),
            )
            for width in widths
        ]
        data = xp.concat([fills[0], data, fills[1]], axis=axis)
    return data


class Pad(PatchProcessor):
    """
    Pad the patch data along specified dimensions.

    Parameters
    ----------
    patch
        The patch to pad.
    mode : str, optional
        The mode of padding; only 'constant' is supported.
    constant_values : scalar , optional
        A single scalar value used as the padding value across all dimensions.
        Defaults to 0. A value the data's dtype can't hold raises a
        `ParameterError`.
    expand_coords : bool, optional
        Determines how coordinates are adjusted when padding is applied.
        If set to True, the coordinates will be expanded to maintain their
        order and even sampling (if evenly sampled), by extrapolating
        based on the coordinate's step size. If set to False, or coordinate
        is not evenly sampled, the new coordinates introduced by padding
        will be padded with NaN values.
    samples : bool, optional
        If True, the values in kwargs represent samples along a dimension
        and must be integers. Otherwise, they are assumed to have the same
        units as the specified dimension, or have units attached.
    **kwargs:
        Used to specify dimension and number of elements,
        either an integer or a tuple (before, after).
        In addition, the following strings are supported:

        "fft" - pad to the next fast fft length along the given dimension by
        adding values to the end of the axis.

        "correlate" - prepare the coordinate for correlation/convolution in
        the frequency domain by padding to the next fast fft length after
        2*n - 1 where n is the current dimension length by adding values
        to the end of the axis.

    Notes
    -----
    A coordinate measured on a padded dimension grows with it, saying
    nothing over the samples which were added: NaN or NaT for a number
    or a time, blank for text, and False for a membership flag.

    Examples
    --------
    >>> import dascore as dc
    >>> patch = dc.get_example_patch()
    >>>
    >>> # Zero pad `time` dimension with 2 patch's time unit (e.g., sec)
    >>> # zeros before and 3 zeros after
    >>> padded_patch_1 = patch.pad(time=(2, 3))
    >>>
    >>> # Pad `distance` dimension with 1s 4 samples before and 4 after.
    >>> padded_patch_3 = patch.pad(distance=4, constant_values=1, samples=True)
    >>>
    >>> # Get patch ready for fast fft along time dimension.
    >>> padded_fft = patch.pad(time="fft")
    """

    mode: Any = "constant"
    constant_values: Any = 0
    expand_coords: Any = True
    samples: Any = False

    model_config = ConfigDict(extra="allow")

    def get_metadata(self, meta):
        """Return the padded coordinates, and each axis's (before, after) widths."""
        if isinstance(self.constant_values, Sequence):
            raise ParameterError("constant_values must be a scalar, not a sequence.")
        if self.mode != "constant":
            msg = f"pad supports only mode='constant', not mode={self.mode!r}."
            raise ParameterError(msg)
        pad_width = [(0, 0)] * len(meta.shape)
        extras = self.model_extra or {}
        dimfo = get_dim_axis_value(meta, kwargs=extras, allow_multiple=True)
        new_coords = {}
        pad_tuples = {}
        for dim, axis, value in dimfo:
            coord = meta.get_coord(dim, require_evenly_sampled=not self.samples)
            pad_tuple = _pad_tuple(value, self.samples, coord)
            pad_width[axis] = pad_tuple
            pad_tuples[dim] = pad_tuple
            new_coords[dim] = _padded_coord(coord, pad_tuple, self.expand_coords)
        new_coords |= _padded_associated_coords(meta.coords, pad_tuples)
        coords = meta.coords._update_grid(
            *(dim for dim, widths in pad_tuples.items() if any(widths)), **new_coords
        )
        # Zero is a value of any dtype, a date's too; another has to fit.
        if coords.size > meta.coords.size and np.any(self.constant_values != 0):
            with suppress(TypeError):  # a dtype NumPy has no name for is not checked
                _fill_scalar(self.constant_values, _as_numpy_dtype(meta.dtype))
        return meta.new(coords=coords), {"pad_width": tuple(pad_width)}

    def numpy_kernel(self, data, *, pad_width):
        """Return the data padded with a constant by numpy."""
        return np.pad(data, pad_width, constant_values=self.constant_values)

    def kernel(self, data, *, pad_width):
        """Return the data padded with a constant."""
        return _pad_array(data, pad_width, self.constant_values)


class Roll(PatchProcessor):
    """
    Roll patch array elements along a given dimension.

    Parameters
    ----------
    patch
        input patch
    samples
        If True, the roll is a number of samples; else in coordinate units.
    update_coord
        If True, roll the dimension's labels, and the coordinates riding
        it, with the data.
    **kwargs
        specifies dimension and number of elements to roll

    Examples
    --------
    >>> import dascore as dc
    >>> patch = dc.get_example_patch()
    >>>
    >>> # roll time dimension 5 elements
    >>> rolled_patch = patch.roll(time=5, samples=True)
    >>>
    >>> # roll distance dimension 30 meters(or units of distance in patch)
    >>> rolled_patch2 = patch.roll(distance=30, samples=False)
    >>>
    >>> # roll time dimension 5 elements and update coordinates
    >>> rolled_patch3 = patch.roll(time=5, samples=True, update_coord=True)
    """

    samples: bool = False
    update_coord: bool = False

    model_config = ConfigDict(extra="allow")

    # The plan never reads where the coordinates start.
    position_free = True

    def get_metadata(self, meta):
        """Return the rolled metadata and the shift in samples."""
        dim, axis, value = get_dim_axis_value(meta, kwargs=self.model_extra or {})[0]
        coord = meta.get_coord(dim)
        count = coord.get_sample_count(value, samples=self.samples)
        out = meta
        if self.update_coord:
            # Rolled by position, so what rides the labels rolls with them.
            positions = np.roll(np.arange(len(coord)), count)
            out = meta.new(coords=meta.coords.isel(**{dim: positions})[0])
        return out, {"axis": axis, "shift": count}

    def kernel(self, data, *, axis, shift):
        """Return the data rolled along the axis."""
        return array_namespace(data).roll(data, shift, axis=axis)


class Where(PatchProcessor):
    """
    Return elements from patch where condition is True, else fill with other.

    Parameters
    ----------
    cond
        Condition array. Should be a boolean array with the same shape as patch data,
        or a patch with boolean data that is broadcastable to the patch's shape.
    other
        Value to use for locations where cond is False. Can be a scalar value,
        array, or patch that is broadcastable to the patch's shape. Default is NaN.

    Returns
    -------
    PatchType
        A new patch with values from patch where cond is True, and other elsewhere.

    Examples
    --------
    >>> import dascore as dc
    >>> import numpy as np
    >>> patch = dc.get_example_patch()
    >>>
    >>> # Where data > 0 fill with original patch values else nan.
    >>> condition = patch.data > 0
    >>> out = patch.where(condition)
    >>>
    >>> # Use another patch as condition
    >>> threshold = patch.data.mean()
    >>> boolean_patch = patch.new(data=(patch.data > threshold))
    >>> out = patch.where(boolean_patch, other=0)
    >>>
    >>> # Replace values below threshold with 0
    >>> out = patch.where(patch.data > patch.data.mean(), other=0)
    """

    cond: Any
    other: Any = np.nan

    # The plan never reads where the coordinates start.
    position_free = True

    def get_metadata(self, meta):
        """Return the metadata aligned with any patch given, and how each aligns."""
        cond, other = self.cond, self.other
        steps: dict[str, list] = {"data": [], "cond": [], "other": []}
        if cond_patch := isinstance(cond, dc.Patch):
            cond = cond.drop_data()
            meta, cond, data_step, cond_step = _align_metadata(meta, cond)
            steps["data"].append(data_step)
            steps["cond"].append(cond_step)
        if isinstance(other, dc.Patch):
            meta, other, data_step, other_step = _align_metadata(
                meta, other.drop_data()
            )
            steps["data"].append(data_step)
            steps["other"].append(other_step)
            if cond_patch:
                meta, cond, data_step, cond_step = _align_metadata(meta, cond)
                steps["data"].append(data_step)
                steps["cond"].append(cond_step)
        cond_dtype = cond.dtype if cond_patch else array(cond).dtype
        if not np.issubdtype(cond_dtype, np.bool_):
            msg = "Condition must be a boolean array or patch with boolean data"
            raise ValueError(msg)
        if isinstance(other, dc.PatchMeta):
            # Another backend's dtype, which numpy cannot promote.
            other_dtype = _as_numpy_dtype(other.dtype)
        else:
            other_dtype = array(other)
        out = meta.new(dtype=_result_dtype(meta.dtype, other_dtype))
        # Only how to align: a patch operand's data stay where they are,
        # lazy ones included, until the kernel reads them.
        return out, {f"{x}_steps": steps[x] for x in steps}

    def numpy_kernel(self, data, **plan):
        """Return the data where the condition holds, else the other values."""
        data, cond, other = self._aligned(data, to_numpy, **plan)
        return np.where(array(cond), data, array(other))

    def kernel(self, data, **plan):
        """As `numpy_kernel`, on the data's own backend."""
        data, cond, other = self._aligned(data, lambda x: x, **plan)
        xp = array_namespace(data)
        other = asarray_like(other, data)
        # Promoted as numpy promotes, which some backends refuse to do.
        dtype = _result_dtype(data.dtype, _as_numpy_dtype(other.dtype))
        cast = (xp.astype(x, dtype) for x in (data, other))
        return xp.where(asarray_like(cond, data), *cast)

    def _aligned(self, data, convert, *, data_steps, cond_steps, other_steps):
        """Return the data, condition and other values, aligned to each other."""
        cond, other = (
            _apply_alignment(convert(x.data), steps) if isinstance(x, dc.Patch) else x
            for x, steps in ((self.cond, cond_steps), (self.other, other_steps))
        )
        return _apply_alignment(data, data_steps), cond, other


class Flip(PatchProcessor):
    """
    Flip patch data and (optionally coords) along specified dimensions.

    Parameters
    ----------
    patch
        The patch to flip.
    *dims
        The dimensions over which to flip (mirror).
    flip_coords
        If True, also flip coords associated with dimensions, otherwise
        leave them unchanged.

    Examples
    --------
    >>> import dascore as dc
    >>> import numpy as np
    >>> patch = dc.get_example_patch()
    >>>
    >>> # Flip patch over time axis
    >>> out = patch.flip("time")
    >>> assert np.all(patch.get_array("time") == out.get_array("time")[::-1])
    >>>
    >>> # Flip patch over all dimensions.
    >>> out = patch.flip(*patch.dims)
    """

    dims: tuple[Any, ...] = ()
    flip_coords: bool = True

    # The plan never reads where the coordinates start.
    position_free = True

    def get_metadata(self, meta):
        """Return the flipped metadata and the axes to mirror."""
        axes = tuple(meta.get_axis(name) for name in self.dims)
        out = meta
        if self.dims and self.flip_coords:
            out = meta.new(coords=meta.coords.flip(*self.dims))
        return out, {"axes": axes}

    def kernel(self, data, *, axes):
        """Return the data mirrored along the axes; the data if there are none."""
        if not axes:
            return data
        return array_namespace(data).flip(data, axis=axes)


class Full(PatchProcessor):
    """
    Return an identical patch with the data replaced by fill_value.

    Parameters
    ----------
    patch
        The patch to fill.
    fill_value
        The value in the output patch.

    Examples
    --------
    >>> import dascore as dc
    >>> patch = dc.get_example_patch()
    >>>
    >>> # Get a patch identical to original but with data array containing
    >>> # Only 1s.
    >>> one_patch = patch.full(1.0)
    >>>
    >>> # Same thing, except for 0s.
    >>> zero_patch = patch.full(0.0)
    """

    fill_value: Any

    data_type = ""

    def get_dtype(self, dtype):
        """Return the fill value's dtype, which the data are written in."""
        return np.asarray(self.fill_value).dtype

    def kernel(self, data):
        """Return an array of the data's shape holding only the fill value."""
        # A numpy scalar keeps its dtype, as numpy's own full would.
        fill = np.asarray(self.fill_value)
        like = asarray_like(fill, data)
        xp = array_namespace(data)
        if fill.ndim:
            # A fill which is not a scalar broadcasts, as numpy's full does.
            return xp.asarray(xp.broadcast_to(like, data.shape), copy=True)
        return xp.full(data.shape, fill.item(), dtype=like.dtype, device=device(data))


class Demedian(PatchProcessor):
    """
    Remove the median along a given dimension of a DASCore patch.

    NaN values are ignored when computing the median, consistent with
    [Patch.median](`dascore.proc.aggregate.median`). They remain NaN in the
    output but do not affect any other sample.

    Parameters
    ----------
    patch :
        The patch to remove the median from.
    dim : str
        Dimension name (e.g., "time", "distance").

    Example
    --------
    >>> import matplotlib.pyplot as plt
    >>> import dascore as dc
    >>> import numpy as np
    >>>
    >>> patch = dc.get_example_patch('example_event_2')
    >>> nx,nt = patch.data.shape
    >>>
    >>> # Add some periodic common-mode noise
    >>> x = np.linspace(0, 6 * np.pi, nt)
    >>> y = np.sin(x) * patch.data.max() / 30
    >>> Y = y[np.newaxis, :] * np.ones((nx,nt), dtype=float)
    >>> patch0 = patch + Y
    >>>
    >>>
    >>> # Prepare figure
    >>> fig, axs = plt.subplots(1, 3, figsize=(20,8), layout='constrained')
    >>>
    >>> # Show patch with common-mode noise
    >>> ax0 = patch0.viz.waterfall(ax = axs[0], show=False)
    >>> _ = ax0.set_title('Original with common-mode noise');
    >>>
    >>> # Show demedian applied patch
    >>> patch1 = patch0.demedian(dim='distance')
    >>> ax1 =  patch1.viz.waterfall(ax = axs[1], show=False)
    >>> _ = ax1.set_title('Removed common-mode noise');
    >>>
    >>> # Show difference
    >>> ax2 = (patch0-patch1).viz.waterfall(ax = axs[2], show=False)
    >>> _ = ax2.set_title('Difference');
    >>>
    >>> plt.show()  # doctest: +SKIP
    >>> plt.close(fig)
    """

    dim: str = "time"

    # The plan never reads where the coordinates start.
    position_free = True

    def get_metadata(self, meta):
        """Return the axis to remove the median along."""
        return meta, {"axis": meta.get_axis(self.dim)}

    get_dtype = _makes_floats

    def numpy_kernel(self, data, *, axis):
        """Return the data with the NaN-ignoring median of each slice removed."""
        return data - np.nanmedian(data, axis=axis, keepdims=True)


class Demean(PatchProcessor):
    """
    Remove the mean along a given dimension of a DASCore patch.

    NaN values are ignored when computing the mean, consistent with
    [Patch.mean](`dascore.proc.aggregate.mean`). They remain NaN in the output
    but do not affect any other sample.

    Parameters
    ----------
    patch :
        The patch to remove the mean from.
    dim : str
        Dimension name (e.g., "time", "distance").

    Example (note that the example patch is not ideal, but still shows improvements)
    --------
    >>> import matplotlib.pyplot as plt
    >>> import dascore as dc
    >>> import numpy as np
    >>>
    >>> patch = dc.get_example_patch('example_event_2')
    >>> nx,nt = patch.data.shape
    >>>
    >>> # Add some periodic common-mode noise
    >>> x = np.linspace(0, 6 * np.pi, nt)
    >>> y = np.sin(x) * patch.data.max() / 30
    >>> Y = y[np.newaxis, :] * np.ones((nx,nt), dtype=float)
    >>> patch0 = patch + Y
    >>>
    >>>
    >>> # Prepare figure
    >>> fig, axs = plt.subplots(1, 3, figsize=(20,8), layout='constrained')
    >>>
    >>> # Show patch with common-mode noise
    >>> ax0 = patch0.viz.waterfall(ax = axs[0], show=False)
    >>> _ = ax0.set_title('Original with common-mode noise');
    >>>
    >>> # Show demean applied patch
    >>> patch1 = patch0.demean(dim='distance')
    >>> ax1 =  patch1.viz.waterfall(ax = axs[1], show=False)
    >>> _ = ax1.set_title('Removed common-mode noise');
    >>>
    >>> # Show difference
    >>> ax2 = (patch0-patch1).viz.waterfall(ax = axs[2], show=False)
    >>> _ = ax2.set_title('Difference');
    >>>
    >>> plt.show()  # doctest: +SKIP
    >>> plt.close(fig)
    """

    dim: str = "time"

    # The plan never reads where the coordinates start.
    position_free = True

    def get_metadata(self, meta):
        """Return the metadata as it is, and the axis to demean along."""
        return meta, {"axis": meta.get_axis(self.dim)}

    get_dtype = _makes_floats

    def kernel(self, data, *, axis):
        """Return the data with the mean of each slice taken out."""
        data = _as_float(data)
        return data - nan_reduce("mean", data, axis=axis, keepdims=True)


# Dask implements nanmedian without copying to numpy.
register_kernel(Demedian, "dask")(Demedian.numpy_kernel)

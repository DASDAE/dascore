"""Utilities for working with the Patch class."""

from __future__ import annotations

import functools
import hashlib
import inspect
import re
import warnings
from collections import namedtuple
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import datetime, timedelta
from itertools import accumulate
from pathlib import PurePath
from typing import Any, Literal, Protocol, cast, overload
from urllib.parse import quote

import numpy as np
import pandas as pd
import pydantic
from pint import DimensionalityError
from pydantic import TypeAdapter

import dascore as dc
from dascore.backends import _refuse_mixed
from dascore.config import get_config
from dascore.constants import (
    _DASCORE_DIR,
    CONFLICT,
    WARN_LEVELS,
    PatchMetaType,
    PatchType,
)
from dascore.exceptions import (
    CoordDataError,
    CoordError,
    CoordMergeError,
    IncompatiblePatchError,
    MissingPatchError,
    ParameterError,
    PatchAttributeError,
    PatchCoordinateError,
    PatchDataError,
    UnitError,
)
from dascore.units import get_quantity
from dascore.utils.array_api import (
    array_namespace,
    asarray_like,
    backend_name,
    is_foreign,
    is_numpy,
    refuse_lazy,
    to_numpy,
    warn_numpy_fallback,
)
from dascore.utils.attrs import (
    _is_missing,
    _values_equal,
    combine_patch_attrs,
    warn_if_histories_differ,
)
from dascore.utils.coordmanager import labels_equal, merge_coord_managers
from dascore.utils.identity import (
    _ID_FIELDS,
    ids_enabled,
    merge_operation,
    operation_context,
    operation_id,
    stamp,
    warn_random_id,
)
from dascore.utils.mapping import FrozenDict
from dascore.utils.misc import (
    _apply_union_indexers,
    _get_nullish,
    _merge_tuples,
    get_parent_code_name,
    iterate,
    validate_warn_level,
    warn_or_raise,
)
from dascore.utils.patch_registry import (
    call_inputs,
    call_operation,
    register_patch_function,
)
from dascore.utils.paths import PLAN_SCHEME, is_memory_uri
from dascore.utils.time import to_float
from dascore.warnings import DASCoreWarning

_DimAxisValue = namedtuple("_DimAxisValue", ["dim", "axis", "value"])

# What a required-attrs declaration may be: names, or names against values.
attr_type = dict[str, Any] | str | Sequence[str] | None


def check_patch_coords(
    patch: PatchMetaType,
    dims: Sequence[str] | None = None,
    coords: Sequence[str] | None = None,
) -> PatchMetaType:
    """
    Check that a patch has the required coordinates, else raise.

    Parameters
    ----------
    patch
        The input patch
    dims
        A dimension name, or a sequence of them.
    coords
        A coordinate name, or a sequence of them.

    Raises
    ------
    PatchCoordinateError
        If the patch is missing any of them.
    """
    # Each half is skipped when nothing is declared, which is the common
    # case: building the patch's dim and coord sets is the whole cost here,
    # and this runs in front of every patch function.
    # `iterate` rather than the value itself: a single name is spelled as a
    # string everywhere else in DASCore, and iterating one gives characters.
    missing = set()
    if dims:
        missing |= set(iterate(dims)) - set(patch.dims)
    if coords:
        missing |= set(iterate(coords)) - set(patch.coords.coord_map)
    if missing:
        msg = f"patch is missing required coordinates: {tuple(missing)}"
        raise PatchCoordinateError(msg)
    return patch


def check_patch_data(patch: PatchMetaType) -> PatchMetaType:
    """
    Check that data are in reach, else raise.

    A `PatchMeta` describes data it does not hold, so an operation which
    computes data cannot run on one. A method is out of reach there, being
    bound to `Patch`, but a bare call is not: this is what turns
    `dc.proc.pass_filter(meta)` into a clear error rather than an
    `AttributeError` from somewhere inside the operation.

    Raises
    ------
    PatchDataError
        If given a patch's metadata rather than the patch.
    """
    if isinstance(patch, dc.PatchMeta) and not isinstance(patch, dc.Patch):
        msg = (
            "This is a patch's metadata, which holds no data to use. "
            "Attach data with meta.to_patch(data) first."
        )
        raise PatchDataError(msg)
    return patch


def check_patch_attrs(patch: PatchMetaType, required_attrs: attr_type) -> PatchMetaType:
    """
    Check for expected attributes.

    Parameters
    ----------
    patch
        The patch to validate
    required_attrs
        The expected attrs. Can be a name, a sequence of them, or a mapping.
        If a mapping, also check that the values are equal.

    Raises
    ------
    PatchAttributeError
        If the patch is missing any of them, or holds a different value.
    """
    if required_attrs is None:
        return patch
    # test that patch attr mapping is equal
    held = dict(patch.attrs)
    wanted = (
        set(required_attrs)
        if isinstance(required_attrs, Mapping)
        else set(iterate(required_attrs))
    )
    # Asked before any value is read: an attr the patch does not carry is a
    # missing attr, not a lookup error from the middle of a comprehension.
    if missing := wanted - set(held):
        msg = f"Patch is missing the following attributes: {missing}"
        raise PatchAttributeError(msg)
    if isinstance(required_attrs, Mapping):
        sub = {i: held[i] for i in required_attrs}
        if sub != dict(required_attrs):
            msg = f"Patch's attrs {sub} are not required attrs: {required_attrs}"
            raise PatchAttributeError(msg)
    return patch


# Longest repr a single history argument may contribute.
_MAX_HISTORY_VALUE_LEN = 120


def _format_values(val):
    """String formatting for values for history string."""
    if isinstance(val, list | tuple):
        out = ",".join(_format_values(x) for x in val)
        out = f"({out})" if isinstance(val, tuple) else f"[{out}]"
    elif isinstance(val, np.ndarray):
        # make sure numpy strings aren't too long!
        config = get_config()
        out = np.array2string(
            val,
            precision=config.display_float_precision,
            threshold=config.display_patch_history_array_threshold,
        )
    elif isinstance(val, dc.Patch):
        # Truncate patch representations in history (issue #529)
        out = "Patch..."
    elif isinstance(val, dc.Inventory):
        # Named without drawing it: even an empty inventory's display is
        # longer than the limit below, and drawing one is slow.
        out = f"{type(val).__name__}..."
    elif callable(val):
        # By name: a repr would carry an address which changes every run. A
        # partial is named by the function it wraps, an object by its class.
        inner = getattr(val, "func", None)
        out = (
            getattr(val, "__qualname__", None)
            or getattr(inner, "__qualname__", None)
            or type(val).__qualname__
        )
    else:
        out = str(val)
        if len(out) > _MAX_HISTORY_VALUE_LEN:
            # An argument with a large repr would otherwise be pasted into
            # the history of every patch it touches.
            out = f"{type(val).__name__}..."
    return out


def _func_name(func: Callable) -> str:
    """Name a callable for the history string; partials have no __name__."""
    return getattr(func, "__name__", str(func))


def _func_and_kwargs_str(func: Callable, patch, *args, **kwargs) -> str:
    """Get a str rep of the function and input args."""
    # getcallargs is deprecated, but Signature.bind is not a drop-in
    # replacement (different handling of self and defaults); keep it for now.
    callargs = inspect.getcallargs(  # ty: ignore[deprecated]
        func, patch, *args, **kwargs
    )
    callargs.pop("patch", None)
    callargs.pop("self", None)
    kwargs_ = callargs.pop("kwargs", {})
    return _call_str(_func_name(func), {**callargs, **kwargs_})


def _call_str(name: str, arguments: Mapping) -> str:
    """Spell a call for the history: `name(key=value,...)`, None values left out."""
    spelled = sorted(
        f"{k}={_format_values(v)!r}" for k, v in arguments.items() if v is not None
    )
    return f"{name}({','.join(spelled)})"


def _get_history_str(
    patch: PatchType, func, *args, _history="full", **kwargs
) -> str | None:
    """
    Log history of a function being called on a Patch object.

    Parameters
    ----------
    patch
        The patch which will track history.
    func
        A callable which takes the patch as the first argument.
    *args
        The arguments passed to the function.
    _history
        String specifying how the history is to be recorded.
    **kwargs
        kwargs for func.
    """
    if _history is None or get_config().patch_history == "disabled":
        return None
    if _history == "full":
        history_str = _func_and_kwargs_str(func, patch, *args, **kwargs)
    else:
        history_str = _func_name(func)
    return history_str


def _maybe_add_history_str(attrs, hist_str):
    """Append a history string unless patch history recording is disabled."""
    if not hist_str or get_config().patch_history == "disabled":
        return attrs
    new_history = list(attrs.history)
    new_history.append(hist_str)
    return attrs.update(history=new_history)


class _HasDims(Protocol):
    """Anything with dimension names in axis order: a patch, or its metadata."""

    @property
    def dims(self) -> tuple[str, ...]:
        """The dimension names."""
        ...


class _PatchFunction(Protocol):
    """
    A function wrapped by `patch_function`.

    The decorator attaches references back to the function it wrapped, so
    callers can skip the patch-function machinery when calling it again. It
    also attaches `__version__`, which the operation is declared at.
    """

    func: Callable
    raw_function: Callable
    _history: str | None
    __version__: str
    __wrapped__: Callable

    def __call__(self, patch, *args, **kwargs): ...


def _stamp(patch, attrs, patch_func, args, kwargs, output=None):
    """
    Return attrs saying which data this is after a call to a patch function.

    Every patch given to the call is an input -- `where(cond_patch,
    other_patch)` uses all three -- in the order the operation's markers
    number them. A call the encoder refuses still made new data, so the
    result gets a random id rather than none.
    """
    if not ids_enabled():
        return stamp(attrs, (), None)
    try:
        operation, others = call_operation(patch_func, args, kwargs)
    except Exception as error:
        warn_random_id(getattr(patch_func, "__name__", "a patch function"), error)
        # The patches it was given still say where the data came from.
        operation, others = None, _given_patches(patch_func, args, kwargs)
    return stamp(attrs, [patch.attrs, *(x.attrs for x in others)], operation, output)


def _given_patches(patch_func, args, kwargs) -> list:
    """Return the patches among a call's arguments, however deep."""
    try:
        return call_inputs(patch_func, args, kwargs)[1]
    except Exception:  # a call which does not bind; the plain ones, then
        given = (*args, *kwargs.values())
        return [x for x in given if isinstance(x, dc.Patch)]


def record_call(
    out: dc.Patch,
    patch: dc.Patch,
    patch_func: Callable,
    args: tuple,
    kwargs: Mapping[str, object],
    output: int | None = None,
) -> dc.Patch:
    """
    Return ``out`` carrying what a call to ``patch_func`` records.

    The history string and the two ids, in one new attrs object: an
    operation should cost one new patch, not one per thing it stamps.

    Public because what an operation records must not depend on how it
    was carried out: a spool which pushes a selection into the read
    still has to record the `select` it then skips.
    """
    func = getattr(patch_func, "raw_function", patch_func)
    # what the function itself declared, so a call recorded here says
    # exactly what the same call made directly would (`select` records
    # its ids and no history, and must here too)
    history = getattr(patch_func, "_history", "full")
    hist_str = _get_history_str(patch, func, *args, _history=history, **kwargs)
    attrs = _maybe_add_history_str(out.attrs, hist_str)
    attrs = _stamp(patch, attrs, patch_func, args, kwargs, output)
    return out if attrs is out.attrs else out.update(attrs=attrs)


def _record_members(out, patch, patch_func, args, kwargs):
    """
    Return several results, each recording the call and its place among them.

    The place is the absolute position in what the function returned, so a
    member which is the input itself -- nothing was done to it -- keeps its
    ids without moving the others'.
    """
    members = [
        record_call(x, patch, patch_func, args, kwargs, output=index)
        if isinstance(x, dc.Patch) and x is not patch
        else x
        for index, x in enumerate(out)
    ]
    if isinstance(out, dc.Spool):
        return dc.spool(members)
    # A namedtuple takes its members one by one.
    return type(out)(*members) if hasattr(out, "_fields") else type(out)(members)


def _to_numpy_arg(obj):
    """Convert patches and non-numpy arrays to numpy, leaving the rest alone."""
    if isinstance(obj, dc.Patch):
        return obj if is_numpy(obj.data) else obj.new(data=to_numpy(obj.data))
    # Arrays which implement the standard (eg a boolean mask made from the
    # patch data) have to cross the boundary as well.
    if is_foreign(obj):
        return to_numpy(obj)
    return obj


def _operand_arrays(args, kwargs=None):
    """Yield every operand, a patch as its data."""
    for value in (*args, *(kwargs or {}).values()):
        yield value.data if isinstance(value, dc.Patch) else value


def numpy_fallback(name, data, func, args=(), kwargs=None, stacklevel=4):
    """
    Apply a function numpy can perform but the patch's backend cannot.

    Every patch and array argument is converted to numpy, the function is
    applied, and a patch it returns is converted back to the backend of
    data. Used wherever dascore meets an operation the array API standard
    cannot express.

    Parameters
    ----------
    name
        The name of the operation, used in the warning.
    data
        The array whose backend the output should end up on.
    func
        The function to apply.
    args
        Positional arguments for func; patches and arrays are converted.
    kwargs
        Keyword arguments for func; patches and arrays are converted.
    stacklevel
        The stack level, as understood by warnings.warn, of the caller.

    Raises
    ------
    LazyOperationError
        If any operand is lazy: converting it would read it, which the lazy
        backend never does behind the caller's back.
    """
    refuse_lazy(name, (data, *_operand_arrays(args, kwargs)))
    warn_numpy_fallback(name, backend_name(data), stacklevel=stacklevel + 1)
    # Crossing the backend boundary is part of the operation being applied,
    # not data replacement: the same values are the same data, and what
    # `func` records still stands.
    with operation_context():
        converted = tuple(_to_numpy_arg(x) for x in args)
        kwargs = {i: _to_numpy_arg(v) for i, v in (kwargs or {}).items()}
        out = func(*converted, **kwargs)
        # Only patches carry data back to the original backend.
        if isinstance(out, dc.Patch):
            out = out.new(data=asarray_like(out.data, data))
    return out


def patch_function(
    required_dims: str | Sequence[str] | Callable | None = None,
    required_coords: str | Sequence[str] | None = None,
    required_attrs: attr_type = None,
    history: Literal["full", "method_name", None] = "full",
    validate_call: bool = False,
    data_type: str | None = None,
    version: str = "1.0",
):
    """
    Decorator to mark a function as a patch method.

    Parameters
    ----------
    required_dims
        Required dimension name or names. Missing dimensions raise
        `PatchCoordinateError`.
    required_coords
        Required coordinate name or names. Missing coordinates raise
        `PatchCoordinateError`.
    required_attrs
        Required attribute name or names, or a mapping of names to values.
        Missing or mismatched attributes raise `PatchAttributeError`.
    history
        ``"full"`` records the function and arguments, ``"method_name"``
        records only its name, and None records nothing.
    validate_call
        Whether Pydantic validates calls. This reduces manual checks but adds
        overhead.
        See [validate_call](https://docs.pydantic.dev/latest/api/validate_call/).
    data_type
        Output ``data_type``. None preserves it; an empty string clears it.
    version
        Operation version. Bump it when the same arguments mean a different
        result, keeping new operation ids distinct from old ones.

    Examples
    --------
    >>> import dascore as dc
    >>>
    >>> @dc.patch_function(required_dims=("time", "distance"))
    ... def do_something(patch):
    ...     return patch
    >>>
    >>> @dc.patch_function(required_attrs={"data_type": "DAS"})
    ... def do_another_thing(patch):
    ...     return patch
    >>>
    >>> from pydantic import Field
    >>> @dc.patch_function(validate_call=True)
    ... def validated(patch, count: int = Field(ge=1, le=10, default=1)):
    ...     return patch
    >>>
    >>> # Array API code supports non-NumPy backends.
    >>> from dascore.utils.array_api import array_namespace
    >>> @dc.patch_function()
    ... def absolute(patch):
    ...     xp = array_namespace(patch.data)
    ...     return patch.new(data=xp.abs(patch.data))

    Notes
    -----
    ``raw_function`` exposes the undecorated function, which avoids applying
    this machinery twice inside another patch function.

    When annotations use `PatchType` or `SpoolType` from
    [constants](`dascore.constants`), import dascore as ``dc`` in that module
    so their forward references resolve.
    """
    # Handled before the wrapper is built so the rest of this function sees
    # required_dims as the dimension names it is everywhere else, not as the
    # decorated function.
    if callable(required_dims):  # the decorator is used without parens
        return patch_function()(required_dims)

    def _wrapper(func):
        if validate_call:
            config = pydantic.ConfigDict(arbitrary_types_allowed=True)
            func = pydantic.validate_call(config=config)(func)

        @functools.wraps(func)
        def _func(patch, *args, **kwargs):
            check_patch_data(patch)
            check_patch_coords(
                patch,
                dims=required_dims,
                coords=required_coords,
            )
            check_patch_attrs(patch, required_attrs)
            # The body and what it records are one operation, which names
            # itself; the replacements it makes on the way do not.
            with operation_context():
                out = func(patch, *args, **kwargs)
                attr_updates = {}
                if data_type is not None:
                    attr_updates["data_type"] = data_type
                # Only when something new came back: an operation which
                # handed the patch straight through did nothing, and nothing
                # is what it records.
                if out is not patch and hasattr(out, "attrs"):
                    out = record_call(out, patch, patch_func, args, kwargs)
                # dascore's spool is rebuilt; another package's is returned as it is
                elif isinstance(out, dc.Spool | list | tuple):
                    out = _record_members(out, patch, patch_func, args, kwargs)
                if attr_updates and hasattr(out, "attrs"):
                    out = out.update_attrs(**attr_updates)
            return out

        # Attach original function. Although we want to encourage raw_function
        # for consistency with pydantic, we leave this to not break old code.
        patch_func = cast(_PatchFunction, _func)
        patch_func.func = getattr(func, "raw_function", func)
        # matches pydantic naming.
        patch_func.raw_function = getattr(func, "raw_function", func)
        patch_func.__wrapped__ = func
        patch_func.__version__ = version
        # How a call is written into history; `record_call` reads it.
        patch_func._history = history
        # Registered as it is decorated, so a function is resolvable by tag
        # exactly when its module has been imported. A function defined
        # inside a call takes no tag.
        register_patch_function(patch_func)
        return patch_func

    return _wrapper


def _get_merge_dim(df) -> str | None:
    """
    Get the merge dimension from a dataframe of patch dim summaries.

    The merge dimension is the single dimension whose range varies between
    rows; None means complete overlap (nothing to merge).
    """
    dims = df["dims"].unique()
    assert len(dims) == 1
    dims = dims[0].split(",")
    dims_vary = pd.Series({x: False for x in dims})
    for dim in dims:
        cols = [f"{dim}_min", f"{dim}_max", f"{dim}_step"]
        vals = df[cols].values
        vals_eq = vals == vals[[0], :]
        vals_null = pd.isnull(vals)
        columns_equal = (vals_eq | vals_null).all(axis=1)
        dims_vary[dim] = not np.all(columns_equal)
    assert dims_vary.sum() <= 1, "Only one dimension can vary for forced merge"
    if not dims_vary.any():  # the case of complete overlap.
        return None
    return dims_vary[dims_vary].index[0]


def _split_coord_merge_kwargs(merge_kwargs) -> tuple[dict, dict]:
    """Split spool merge kwargs into (attr kwargs, coord kwargs)."""
    merge_kwargs = dict(merge_kwargs or {})
    merge_kwargs.pop("tolerance", None)  # the plan's, which joined the members
    # attrs and conflicting non-dimensional coords share one policy
    coord_kwargs = {"conflict": merge_kwargs.get("conflict") or "raise"}
    # filling happens once the whole output is assembled, which is the
    # only point at which every missing sample is known
    merge_kwargs.pop("fill_value", None)
    merge_kwargs.pop("max_shift", None)  # the plan's, which joined the members
    return merge_kwargs, coord_kwargs


def merge_layout(dim: str, offsets: Sequence[int], conflict: str = "raise") -> dict:
    """
    What a merge did, which its result's id records.

    The members go along ``dim``, each from its sample offset in the result.
    A `conflict` other than "raise" decides what members which disagree
    keep, so it is part of what was done; the options which only decided
    which members merge, or onto which grid, are not.
    """
    out: dict = {"dim": dim, "offsets": [int(x) for x in offsets]}
    if conflict != "raise":
        out["conflict"] = conflict
    return out


def _get_merged_coord(merge_dim, coords, **kwargs):
    """
    Get merged coordinates for patches combined along merge_dim.

    The merged dimension coordinate is the truth-preserving concatenation
    of the member coords (exactly contiguous members join to one grid;
    recorded seams otherwise). A chunk output whose stretch has a grid then
    takes its labels from that grid (see
    `dascore.utils.patch_assembly.on_stretch_grid`). `kwargs` go to
    `merge_coord_managers`.
    """
    from dascore.core.coords import concat_coords  # noqa: PLC0415

    try:
        merged = concat_coords(*[cm.coord_map[merge_dim] for cm in coords])
    except CoordError:
        # Non-monotonic (or otherwise unsegmentable) member coordinates:
        # fall back to raw value concatenation of the dim coord.
        return merge_coord_managers(coords, dim=merge_dim, **kwargs)
    # Passing the pre-built dim coord avoids materializing the members'
    # concatenated values only to discard them.
    return merge_coord_managers(coords, dim=merge_dim, dim_coord=merged, **kwargs)


def _force_patch_merge(patch_dict_list, merge_kwargs, reverse=False):
    """
    Force a merge of the patches along a dimension.

    This function is used in conjunction with `spool.chunk`, which
    does all the compatibility checks beforehand. ``reverse`` says that
    patches of one sample go from the greatest label down.
    """
    df = pd.DataFrame(patch_dict_list)
    merge_dim = _get_merge_dim(df)
    attr_kwargs, coord_kwargs = _split_coord_merge_kwargs(merge_kwargs)
    if merge_dim is None:  # nothing to merge, complete overlap
        return [patch_dict_list[0]]
    dims = df["dims"].iloc[0].split(",")
    # get patches, ensure they are oriented the same.
    dims_tuple = tuple(dims)
    patches = [x if x.dims == dims_tuple else x.transpose(*dims) for x in df["patch"]]
    axis = patches[0].get_axis(merge_dim)
    # data follow the merged coordinate's order; attrs keep plan order
    reverse |= any(x.get_coord(merge_dim).reverse_sorted for x in patches)
    ordered = sorted(
        patches, key=lambda x: x.get_coord(merge_dim).min(), reverse=reverse
    )
    # get data, coords, attrs for merging patch together.
    data = [x.data for x in ordered]
    coords = [x.coords for x in patches]
    attrs = [x.attrs for x in patches]
    # Imported here: the lazy array reads files through modules built
    # on the patch utilities.
    from dascore._lazy.array import join  # noqa: PLC0415

    new_data = join(data, axis=axis)
    new_coord = _get_merged_coord(merge_dim, coords, **coord_kwargs)
    warn_if_histories_differ(attrs, "Merging")
    # each member's place in the data, which may run against the plan's order
    sizes = [x.shape[axis] for x in ordered]
    starts = dict(zip(map(id, ordered), [0, *accumulate(sizes)], strict=False))
    layout = merge_layout(
        merge_dim, [starts[id(x)] for x in patches], coord_kwargs["conflict"]
    )
    new_attrs = combine_patch_attrs(attrs, **attr_kwargs, merge_params=layout)
    # The fold named the result; building it is not another array.
    with operation_context():
        patch = dc.Patch(data=new_data, coords=new_coord, attrs=new_attrs, dims=dims)
    # Made of several, it is of the first one's backend.
    patch = patch._with_backend(patches[0]._backend)
    new_dict = {"patch": patch}
    return [new_dict]


def get_start_stop_step(patch: PatchType, dim):
    """Convenience method for getting start, stop, step for a given coord."""
    assert dim in patch.dims, f"{dim} is not in Patch dimensions of {patch.dims}"
    coord = patch.get_coord(dim)
    start = coord.min()
    stop = coord.max()
    step = coord.step
    return start, stop, step


# File systems allow a name of 255 bytes; the rest is for an extension, and for
# what a writer adds to it while it works.
_MAX_NAME_BYTES = 200


def _text_field(text: str) -> str:
    """
    Spell a label for a file name, so that no other label gives the same.

    What some file system refuses is percent-encoded, and so are the marks a
    name is put together with: "~" and underscores which could join a "__".
    """
    quoted = quote(text, safe="")
    return re.sub(r"~|^_|_(?=_|$)", lambda x: f"%{ord(x[0]):02X}", quoted)


def _shorten(name: str) -> str:
    """Cut the middle of a name too long for a file, leaving a digest of it all."""
    data = name.encode()
    if len(data) <= _MAX_NAME_BYTES:
        return name
    middle = f"!{hashlib.sha256(data).hexdigest()[:16]}!".encode()
    tail = data[-42:]  # both ends of time, by default
    out = data[: _MAX_NAME_BYTES - len(middle) - len(tail)] + middle + tail
    return out.decode(errors="ignore")


def _end_field(value) -> str:
    """Spell one end of a coordinate for a name, to the second for a time."""
    if _is_missing(value):
        return ""
    if isinstance(value, datetime | timedelta | np.datetime64 | np.timedelta64):
        text = str(value).split(".")[0]
        return re.sub("[:-]", "_", text).replace(" ", "T")
    return str(value)


def _text_dim_names(df, prefix, attrs, coords, sep) -> dict[int, str]:
    """
    Return the names of the patches with a dimension of text, by position.

    Each is made from its own row alone, so a spool and the patch it loads
    agree, and gives the first and last label of every such dimension.
    """
    if "dims" not in df:
        return {}
    dims = {y for x in df["dims"].unique() for y in str(x).split(",")} - set(coords)
    wanted = [f"{x}_{end}" for x in dims for end in ("min", "max")]
    if not any(x in df and df[x].dtype.kind == "O" for x in wanted):
        return {}
    ends = [f"{x}_{end}" for x in coords for end in ("min", "max")]
    columns = [x for x in dict.fromkeys(("dims", *attrs, *wanted, *ends)) if x in df]
    out = {}
    for num, row in enumerate(df[columns].to_dict("records")):
        labels = []
        for dim in str(row["dims"]).split(","):
            pair = [row.get(f"{dim}_min"), row.get(f"{dim}_max")]
            if dim not in coords and any(isinstance(x, str) for x in pair):
                pair = ["" if _is_missing(x) else _text_field(x) for x in pair]
                labels.append("~".join(dict.fromkeys(pair)))
        if not labels:
            continue
        stated = [str(row[x]) for x in attrs if not _is_missing(row.get(x))]
        times = [_end_field(row.get(x)) for x in ends]
        name = sep.join([prefix, *stated, ",".join(labels), *times])
        out[num] = _shorten(name.replace("/", "%2F"))
    return out


def _with_names(names: pd.Series, new: Mapping[int, str]) -> pd.Series:
    """Return names with those at the positions of `new` replaced."""
    values = [new.get(num, name) for num, name in enumerate(names)]
    return pd.Series(values, index=names.index, dtype=names.dtype) if new else names


def get_patch_names(
    # Forwarded straight to scan_to_df, so anything it scans works here,
    # including a plain list of patches. Spelled out rather than reusing
    # io.core.ScanInput: importing that is circular, and hiding it behind
    # TYPE_CHECKING leaves the annotation unresolvable at runtime, which
    # breaks get_type_hints and the API doc renderer.
    patch_data: pd.DataFrame | dc.PatchMeta | dc.Spool | Iterable[dc.PatchMeta],
    prefix="DAS",
    attrs=("acquisition_key", "tag"),
    coords=("time",),
    sep="__",
    strip_extension=True,
) -> pd.Series:
    """
    Generates the default name of patch data.

    Parameters
    ----------
    patch_data
        A container with patch data.
    prefix
        A string to prefix the names.
    attrs
        The Patch attrs to include in the name.
    coords
        The coordinate ranges to use in the names.
    sep
        The separator for each value.
    strip_extension
        If True, remove extensions when getting name from a file path.
        See the notes section for more details.

    Notes
    -----
    A dimension of text adds its label to the name, or its first and last
    labels in the order of text, as in
    ``DAS__UU.AR.01.HHE~UU.AR.01.HHZ__<start>__<end>``. Attributes left blank
    are then skipped. Characters a file name can't hold are written as in a
    URL, ``%2F`` for a slash, and a name of more than 200 bytes is cut in the
    middle, around a digest of all of it. Times are given to the whole second,
    so patches which start and end within the same seconds share a name.

    There are two special cases where the default logic is overwritten.
    The first one, is when a column called "name" already exists. This
    will simply be returned.

    The second is when a column called "source_path" exists. In this case, the
    output will be the file name with the extension removed (if
    strip_extension). A number at the end is no extension, as the day of
    ``UU.AR.01.HHZ.D.2026.060`` in an SDS archive. The path must use '/' as a
    delimiter. The patches which `chunk`, `concatenate` or a cut plans are in
    no file yet, so they are named by their content.

    See Also
    --------
    - [`Patch.get_patch_name`](`dascore.Patch.get_patch_name`)
    - [`Spool.get_patch_names`](`dascore.Spool.get_patch_names`)

    Examples
    --------
    >>> import dascore as dc
    >>> from dascore.utils.patch import get_patch_names
    >>>
    >>> # Get a series of names from a patch or spool
    >>> patch = dc.get_example_patch()
    >>> spool = dc.get_example_spool()
    >>> patch_name = get_patch_names(patch)
    >>> spool_name = get_patch_names(patch)
    >>>
    >>> # Use the Patch/Spool methods
    >>> spool_series = spool.get_patch_names()
    >>> patch_name = patch.get_patch_name() # a str w/ name.
    """

    def _format_time_columns(df):
        """Format the datetime string in a sensible way."""
        sub = df.select_dtypes(include=["datetime64", "timedelta64"])
        out = {}
        for col in sub.columns:
            out[col] = df[col].map(_end_field)
        return df.assign(**out)

    def _get_filename(path_ser, strip_extension):
        """Get the file name from a path series."""
        # PurePath also splits on the backslashes of Windows paths, only there.
        file_names = [PurePath(x).name for x in path_ser.astype(str)]
        if strip_extension:
            # Only the extension: an acquisition_key puts dots in the name
            # itself, and splitting on the first one would collide every
            # patch of one source onto a single truncated name. A number is
            # no extension: the names of an SDS archive end with their day.
            splits = [x.rsplit(".", 1) for x in file_names]
            file_names = [".".join(x) if x[-1].isdigit() else x[0] for x in splits]
        return pd.Series(file_names)

    # Validate inputs. Note we cannot use the validation decorator or
    # it introduces a circular import.
    prefix = TypeAdapter(str).validate_python(prefix)
    attrs = TypeAdapter(tuple[str, ...]).validate_python(attrs)
    coords = TypeAdapter(tuple[str, ...]).validate_python(coords)
    sep = TypeAdapter(str).validate_python(sep)

    # Ensure we are working with a dataframe.
    df = dc.scan_to_df(
        patch_data,
        exclude=(),
    )
    if df.empty:
        return pd.Series(dtype=str)
    col_set = set(df.columns)
    # Handle special cases.
    if "name" in col_set:
        return df["name"].astype(str)
    path_ser = df.reindex(columns=["source_path"], fill_value="")["source_path"]
    path_ser = path_ser.astype(str)
    # synthetic in-memory and planned identities are not real file names,
    # nor is ".", the path of a store in itself
    planned = path_ser.str.startswith(PLAN_SCHEME)
    file_names = _get_filename(path_ser, strip_extension)
    usable = file_names.ne("").to_numpy() & ~path_ser.map(is_memory_uri) & ~planned
    if usable.all():
        return file_names
    text_names = _text_dim_names(df, prefix, attrs, coords, sep)
    # beside patches in memory, files are named by their content too
    by_file = (usable | planned).all()
    for num in np.flatnonzero(usable).tolist():
        if by_file or num in text_names:
            text_names[num] = file_names[num]
    # Determine the requested fields; absent columns render as empty so
    # names don't depend on which metadata engine produced the dataframe.
    coord_fields = zip([f"{x}_min" for x in coords], [f"{x}_max" for x in coords])
    fields = list(attrs) + [field for pair in coord_fields for field in pair]
    sub = df.reindex(columns=fields).pipe(_format_time_columns).astype(str).fillna("")
    out = f"{prefix}_{sep}" + sub[fields[0]].str.cat(sub[fields[1:]], sep=sep)
    out = out.str.replace("/", "%2F")
    return _with_names(out, text_names)


def _unique_patch_names(names) -> list[str]:
    """
    Return ``names`` with repeats suffixed ``__1``, ``__2``, ...

    A suffix already taken, by a given name or an earlier suffix, is
    skipped. Patches can share a name (e.g. gap-split siblings differing
    only along a dimension the name omits); a writer keying groups by name
    needs them apart.
    """
    names = list(names)
    reserved, used, out = set(names), set(), []
    for name in names:
        new, num = name, 0
        while new in used or (num and new in reserved):
            num += 1
            new = f"{name}__{num}"
        used.add(new)
        out.append(new)
    return out


def get_dim_axis_value(
    patch: _HasDims,
    *,
    args: tuple = tuple(),
    kwargs: Mapping = FrozenDict(),
    arg_keys: tuple[str, ...] = ("dim", "coord", "dims", "coords"),
    allow_multiple: bool = False,
    allow_extra: bool = False,
) -> tuple[_DimAxisValue, ...]:
    """
    Get dimension name, index, and values from args/kwargs for a patch.

    This is helpful for implementing flexible fetching of dimension name,
    corresponding patch axis, and function specific values from args and
    kwargs as inputs.

    Parameters
    ----------
    patch
        The patch which contains desired dimensions.
    args
        A tuple of possible dimension names.
    kwargs
        A dict of dimension_name: value
    arg_keys
        Keys in the dictionary that indicate
    allow_multiple
        If True, allow multiple dimensions to be selected.
    allow_extra
        If True, do not raise an error if extra args or kwargs are found.

    Returns
    -------
    Returns a tuple of:
        ((dim, axis, value), (dim, axis, value), ...)
    To support retrieving multiple values from the same inputs. If dim name
    is found in args, its corresponding values is `None`.

    Examples
    --------
    >>> import dascore as dc
    >>> from dascore.utils.patch import get_dim_axis_value
    >>> patch = dc.get_example_patch()
    >>>
    >>> # Get tuple of dimension name, axis, and value from dict (eg kwargs)
    >>> (dim, ax, val) = get_dim_axis_value(patch, kwargs={"time": 10})[0]
    >>> assert dim == "time" and ax == patch.get_axis("time") and val == 10
    >>>
    >>> # Get dim name and axis from tuple (eg args)
    >>> (dim, ax, val) = get_dim_axis_value(patch, args=("time",))[0]
    >>> assert dim == "time" and ax == patch.get_axis("time") and val is None
    >>>
    >>> # Get list of dim, ax val from multiple kwargs and args
    >>> info = get_dim_axis_value(
    ...     patch, args=("time", ), kwargs={"distance": 10}, allow_multiple=True,
    ... )
    >>> assert len(info) == 2
    """
    kwargs = dict(kwargs)  # copy kwargs to avoid modifying the input dict
    dims: tuple[str, ...] = patch.dims
    # Pop out any args implicit in kwargs.
    args = args + tuple(kwargs.pop(x) for x in arg_keys if x in kwargs)
    input_set = set(args) | set(kwargs)
    patch_dim_set = set(dims)
    overlap = patch_dim_set & input_set
    # Determine if there is the right number of overlaps.
    if not overlap or (len(overlap) > 1 and not allow_multiple):
        expect = "at least one" if allow_multiple else "exactly one"
        msg = (
            f"You must specify {expect} dimension name in args or kwargs. "
            f"You passed the following kwargs: {kwargs} args: {args} "
            f"to a patch with dimensions {patch.dims}"
        )
        raise ParameterError(msg)
    # Handle the case of extra inputs
    if (remaining := input_set - patch_dim_set) and not allow_extra:
        msg = f"The following input dimensions are not found in the patch. {remaining}"
        raise PatchCoordinateError(msg)
    # Ensure order is preserved (eg args, then kwargs)
    dim_out = tuple(x for x in args + tuple(kwargs) if x in overlap)
    # Package everything up and return
    out = tuple(_DimAxisValue(x, dims.index(x), kwargs.get(x)) for x in dim_out)
    return out


def get_dim_sampling_rate(patch: PatchType, dim: str) -> float:
    """
    Get sampling rate, as a float from sampling period along a dimension.

    Parameters
    ----------
    patch
        The input patch.
    dim
        Dimension to extract.

    Raises
    ------
    [CoordDataError](`dascore.exceptions.CoordDataError`) if patch is not
    evenly sampled along desired dimension.
    """
    coord = patch.coords.coord_map[dim]
    d_dim = coord.step
    if isinstance(d_dim, np.timedelta64):
        d_dim = d_dim / np.timedelta64(1, "s")
    if pd.isnull(d_dim) or not coord.evenly_sampled:
        msg = _uneven_message(dim, coord, get_parent_code_name())
        raise CoordDataError(msg)
    return 1.0 / d_dim


# What a derivative along a dimension makes of the data. Read forward to
# differentiate and backward to integrate; the same physics either way,
# so one table states both.
_DATA_TYPE_DERIVATIVES = {
    "time": {
        "displacement": "velocity",
        "velocity": "acceleration",
        "strain": "strain_rate",
        "phase": "phase_rate",
    },
    # A derivative along the fiber is what makes strain out of motion,
    # which is the operation `velocity_to_strain_rate` performs.
    "distance": {
        "displacement": "strain",
        "velocity": "strain_rate",
    },
}

_DATA_TYPE_INTEGRALS = {
    dim: {v: k for k, v in table.items()}
    for dim, table in _DATA_TYPE_DERIVATIVES.items()
}


def _get_data_type_from_dims(patch, dims, differentiate: bool) -> str:
    """Get the data_type of a patch differentiated or integrated over dims."""
    tables = _DATA_TYPE_DERIVATIVES if differentiate else _DATA_TYPE_INTEGRALS
    data_type = patch.attrs.data_type
    for dim in iterate(dims):
        table = tables.get(dim, {})
        if data_type not in table:
            # A derivative is a different quantity than what it was taken
            # of, so a step the vocabulary cannot name leaves the patch
            # with no label it can honestly carry: the note on patch
            # attrs says a stale data_type is worse than an empty one.
            # It also settles the whole chain at once, which mapping only
            # the steps that are named would not -- velocity over time
            # then distance would be acceleration, and over distance then
            # time strain rate, for one and the same mixed derivative.
            return ""
        data_type = table[data_type]
    return data_type


def _get_data_units_from_dims(patch, dims, operator):
    """Get new data units from some operation on dimensions."""
    if (data_units := get_quantity(patch.attrs.data_units)) is None:
        return
    dim_units = None
    for dim in iterate(dims):
        dim_unit = get_quantity(patch.get_coord(dim).units)
        if dim_unit is None:
            continue
        dim_units = dim_unit if dim_units is None else dim_unit * dim_units
    if dim_units is not None:
        data_units = operator(data_units, dim_units)
    return data_units


def _exact_step(coord) -> float:
    """
    Return an evenly sampled coordinate's step as a float, in seconds for time.

    From the exact step where there is one: `coord.step` is that step
    rounded to a whole tick, a nanosecond or one.
    """
    step, exact = to_float(coord.step), coord.step_exact
    # The type stays, as a numpy scalar sets the dtype of what it scales.
    return step if exact is None else type(step)(exact)


@overload
def _get_dx_or_spacing_and_axes(
    patch,
    dim,
    require_sorted: bool = ...,
    *,
    require_evenly_spaced: Literal[True],
) -> tuple[tuple[float, ...], tuple[int, ...]]: ...


@overload
def _get_dx_or_spacing_and_axes(
    patch,
    dim,
    require_sorted: bool = ...,
    require_evenly_spaced: bool = ...,
    exact: bool = ...,
) -> tuple[tuple[float | np.ndarray, ...], tuple[int, ...]]: ...


def _get_dx_or_spacing_and_axes(
    patch,
    dim,
    require_sorted=True,
    require_evenly_spaced=False,
    exact=False,
) -> tuple[tuple[float | np.ndarray, ...], tuple[int, ...]]:
    """
    Return dx (spacing) or values for a list of dims and corresponding axes.

    Parameters
    ----------
    patch
        The input patch
    dim
        The dimension name or sequence of such
    require_sorted
        If True, raise an error if all requested dimensions are not sorted.
    require_evenly_spaced
        If True, raise an error if all requested dimensions are not evenly sampled.
        Every returned value is then a scalar spacing rather than an array of
        values, which the overloads above make visible to callers.
    exact
        If True, a spacing is the exact step, not `coord.step`. The Fourier
        transforms take the latter, as saved spectra are scaled by it.
    """
    dims = iterate(dim if dim is not None else patch.dims)
    out = []
    axes = []
    for dim_ in dims:
        coord = patch.get_coord(
            dim_,
            require_sorted=require_sorted,
            require_evenly_sampled=require_evenly_spaced,
        )
        if coord.evenly_sampled:
            val = _exact_step(coord) if exact else to_float(coord.step)
        else:
            val = coord.values
            # Offsets from the first label keep a fine datetime spacing,
            # which float seconds since 1970 would round away.
            if val.dtype.kind == "M" and val.size:
                val = val - val[0]
            # need to convert val to float so datetimes work
            val = to_float(val)
        out.append(val)
        axes.append(patch.get_axis(dim_))

    return tuple(out), tuple(axes)


def _uneven_message(name: str, coord, caller: str) -> str:
    """Why a coordinate is not evenly sampled for caller, and what fixes it."""
    uneven = f"Coordinate {name} is not evenly sampled as required by {caller}: "
    if np.dtype(coord.dtype).kind in "US":
        return f"{uneven}it holds text, which has no spacing."
    count = getattr(coord, "runs_count", 1)
    why = f"it has {count} segments" if count > 1 else "it has no step"
    split = ", Patch.split_gaps to split at them"
    fix = snap = "Patch.snap_coords to put the labels on a grid"
    if count > 1 and all(x.step is not None for x in coord.segments):
        fix = f"Patch.fill_gaps to fill gaps{split}, or {snap}"
    elif count > 1:  # fill_gaps needs every segment on a grid; snap first
        fix = f"{snap}{split}"
    return f"{uneven}{why}. Use {fix}."


def _refuse_segments(patch, dims, operation: str) -> None:
    """
    Refuse dims of several segments, whose gaps an operation computing
    across samples would ignore; one list of labels is an irregular axis.
    """
    for dim in iterate(dims):
        if getattr(coord := patch.get_coord(dim), "runs_count", 1) > 1:
            raise CoordError(_uneven_message(dim, coord, operation))


def align_patch_coords(
    patch1: PatchType, patch2: PatchType
) -> tuple[PatchType, PatchType]:
    """
    Align two patches of the same kind so their data broadcast together.

    The patches must be the same kind (see
    [`check_kind`](`dascore.utils.patch.check_kind`)). Dimensions only one
    patch has are appended to the other as length one; dimensions both have
    are aligned on the intersection of their coordinate values, the second
    patch's converted to the units of the first where both state them. An
    empty intersection raises: sharing a dimension but none of its values
    is a conflict, not an empty answer.

    Parameters
    ----------
    patch1
        The first patch.
    patch2
        The second patch.
    """
    patch2 = _in_units_of(patch1, patch2)
    meta1, meta2, step1, step2 = _align_metadata(patch1.drop_data(), patch2.drop_data())
    if step1 is None:
        return patch1, patch2
    # Appending and transposing as patches, not reshaping arrays, keeps the
    # aligned patches' ids deterministic.
    dims = _merge_tuples(patch1.dims, patch2.dims)
    patch1, patch2 = (x.append_dims(*dims).transpose(*dims) for x in (patch1, patch2))
    if step1[2] is None:
        return patch1, patch2
    out1, out2 = (
        x.new(data=_apply_union_indexers(step[2], x.data), coords=meta.coords)
        for x, meta, step in ((patch1, meta1, step1), (patch2, meta2, step2))
    )
    return out1, out2


def _in_units_of(patch1, patch2):
    """Return the second patch, its labels in the units the first has them in."""
    coords1, coords2 = patch1.coords.coord_map, patch2.coords.coord_map
    shared = [x for x in coords1 if x in coords2 and coords2[x].units is not None]
    units = {x: coords1[x].units for x in shared if coords1[x].units is not None}
    coords = patch2.coords.convert_units(**units)
    return patch2 if coords is patch2.coords else patch2.new(coords=coords)


def _align_metadata(meta1: dc.PatchMeta, meta2: dc.PatchMeta):
    """
    Return two patches' metadata aligned so their data broadcast together.

    Also return, for each, the step which aligns its array: the shape it is
    reshaped to, the axes it is then permuted by, and the indexer applied
    last (None for none); the step itself is None when nothing changes.
    """
    check_kind(meta1, meta2)
    meta2 = _in_units_of(meta1, meta2)
    # Equal coords in another dim order still need transposing.
    if labels_equal(meta1.coords, meta2.coords) and meta1.dims == meta2.dims:
        return meta1, meta2, None, None
    shared_dims = set(meta1.dims) & set(meta2.dims)
    if not shared_dims:
        msg = (
            "Cannot align patches with no shared dimensions. Dimensions are "
            f"patch1: {meta1.dims}, patch2: {meta2.dims}"
        )
        raise PatchCoordinateError(msg)
    dims = _merge_tuples(meta1.dims, meta2.dims)
    managers, steps = [], []
    for meta in (meta1, meta2):
        added = {x: (x, 1) for x in dims if x not in meta.dims}
        cm = meta.coords.update(**added) if added else meta.coords
        steps.append((cm.shape, tuple(cm.dims.index(x) for x in dims)))
        managers.append(cm.transpose(*dims))
    indexers: list[list[Any]] = [[slice(None)] * len(dims) for _ in range(2)]
    new_coords: list[dict] = [{}, {}]
    for dim in shared_dims:
        coord1, coord2 = (x.coord_map[dim] for x in managers)
        if coord1 == coord2 and coord1.approx_equal(coord2):
            continue
        ncoord1, _, sli1, sli2 = coord1.align_to(coord2)
        if not len(ncoord1):
            msg = (
                f"Cannot align patches: they share no values along dimension "
                f"{dim!r} ({coord1.min()} to {coord1.max()} and "
                f"{coord2.min()} to {coord2.max()})."
            )
            raise PatchCoordinateError(msg)
        axis = dims.index(dim)
        new_coords[0][dim], new_coords[1][dim] = sli1, sli2
        indexers[0][axis], indexers[1][axis] = sli1, sli2
    out = []
    for meta, cm, step, new, index in zip(
        (meta1, meta2), managers, steps, new_coords, indexers
    ):
        indexer = tuple(index) if any(new_coords) else None
        # Indexed, not replaced, so coordinates riding a dimension follow it.
        coords = cm.isel(**new)[0] if new else cm
        out.append((meta.new(coords=coords), (*step, indexer)))
    (out1, step1), (out2, step2) = out
    return out1, out2, step1, step2


def _apply_alignment(data, steps):
    """Return an array put through the steps `_align_metadata` gave for it."""
    xp = array_namespace(data)
    for step in steps:
        if step is None:
            continue
        shape, axes, indexer = step
        data = xp.permute_dims(xp.reshape(data, shape), axes)
        if indexer is not None:
            data = _apply_union_indexers(indexer, data)
    return data


def get_patch_kind(patch: dc.PatchMeta | dc.PatchAttrs) -> FrozenDict:
    """
    Return the attribute values which decide what kind of patch this is.

    The attribute names come from the config option `patch_kind_attrs`.
    A name the patch lacks, or holds a null or empty string for, maps to
    None: an attribute left at its empty default is the same as no
    attribute, which is also how spool metadata records it.
    [`check_kind`](`dascore.utils.patch.check_kind`) decides what None
    then compares equal to.

    Parameters
    ----------
    patch
        A patch or its attrs.

    Examples
    --------
    >>> import dascore as dc
    >>> from dascore.utils.patch import get_patch_kind
    >>> patch = dc.get_example_patch()
    >>> kind = get_patch_kind(patch)
    >>> assert kind["tag"] == patch.attrs.tag
    >>> assert kind["acquisition_key"] is None  # not set
    """
    attrs = patch.attrs if isinstance(patch, dc.PatchMeta) else patch
    names = get_config().patch_kind_attrs
    return FrozenDict({x: _kind_value(attrs.get(x)) for x in names})


def _kind_value(value):
    """Normalize one kind value: a missing one reads as None."""
    return None if _is_missing(value) else value


def check_kind(
    patch1, patch2, check_behavior: WARN_LEVELS = "raise", *, strict: bool = False
) -> bool:
    """
    Return True if two patches are the same kind.

    Kind is decided by the attributes named in the config option
    `patch_kind_attrs` and nothing else: coordinates, units, history, and
    the remaining attributes never enter. Patches of different kinds are
    never combined, whatever their coordinates.

    Two-operand callers -- operators, ufuncs,
    [`Patch.where`](`dascore.Patch.where`) -- leave `strict` False: a
    missing value is a wildcard matching anything, and the result carries
    the union of what the two knew. Callers combining a *collection* --
    concatenate, stack, the spool operations -- pass `strict`, because a
    wildcard is not transitive (`"a"` matches `""` matches `"b"`, yet
    `"a"` and `"b"` conflict) and a partition needs it to be.

    Parameters
    ----------
    patch1
        The first patch.
    patch2
        The second patch.
    check_behavior
        What to do when the kinds differ: 'raise' (default) raises
        [`IncompatiblePatchError`](`dascore.exceptions.IncompatiblePatchError`),
        'warn' warns and returns False, 'ignore' returns False quietly.
    strict
        If True, a missing value equals only another missing value.

    Examples
    --------
    >>> import dascore as dc
    >>> from dascore.utils.patch import check_kind
    >>> patch = dc.get_example_patch()
    >>> assert check_kind(patch, patch.pass_filter(time=(None, 10)))
    >>> other = patch.update_attrs(tag="other")
    >>> assert not check_kind(patch, other, check_behavior="ignore")
    >>> # An unset attribute matches any value for a two-patch operation,
    >>> keyed = patch.update_attrs(acquisition_key="A.B.C.D")
    >>> assert check_kind(patch, keyed)
    >>> # but is a value of its own where patches are partitioned.
    >>> assert not check_kind(patch, keyed, check_behavior="ignore", strict=True)
    """
    validate_warn_level(check_behavior, "check_behavior")
    kind1, kind2 = get_patch_kind(patch1), get_patch_kind(patch2)

    def _equal(value1, value2) -> bool:
        """A missing value is a wildcard unless the caller is strict."""
        if not strict and (value1 is None or value2 is None):
            return True
        return _values_equal(value1, value2)

    diffs = {x: (kind1[x], kind2[x]) for x in kind1 if not _equal(kind1[x], kind2[x])}
    if not diffs:
        return True
    msg = (
        "Patches are not the same kind; these attributes conflict "
        f"(patch1, patch2): {diffs}. The config option patch_kind_attrs "
        "names the attributes which decide kind."
    )
    warn_or_raise(msg, exception=IncompatiblePatchError, behavior=check_behavior)
    return False


def check_data_units(patch1, patch2, check_behavior: WARN_LEVELS = "raise") -> bool:
    """
    Return True unless the patches hold different data units.

    Splicing or summing data demands one unit, and none is converted for
    the caller: metres beside kilometres, or beside a patch with no units
    at all, must be reconciled first with
    [`Patch.convert_units`](`dascore.Patch.convert_units`) or
    [`Patch.set_units`](`dascore.Patch.set_units`).

    Parameters
    ----------
    patch1
        The first patch.
    patch2
        The second patch.
    check_behavior
        What to do when the units differ: 'raise' (default) raises
        [`IncompatiblePatchError`](`dascore.exceptions.IncompatiblePatchError`),
        'warn' warns and returns False, 'ignore' returns False quietly.
    """
    validate_warn_level(check_behavior, "check_behavior")
    units1 = get_quantity(patch1.attrs.data_units)
    units2 = get_quantity(patch2.attrs.data_units)
    if units1 == units2:
        return True
    msg = (
        f"Patches are not compatible: data units differ ({units1} and {units2}); "
        "convert one with Patch.convert_units first."
    )
    warn_or_raise(msg, exception=IncompatiblePatchError, behavior=check_behavior)
    return False


def check_dims(
    patch1,
    patch2,
    check_behavior: WARN_LEVELS = "raise",
    intersection: bool = False,
) -> bool:
    """
    Return True if dimensions of two patches are equal.

    Parameters
    ----------
    patch1
        first patch
    patch2
        second patch
    check_behavior
        String with 'raise' will raise an error if incompatible,
        'warn' will provide a warning, 'ignore' will do nothing.
    intersection
        If True, allow any intersection of dimensions to pass. This is useful
        when only broadcastability needs to be checked. If false require dims
        to be equal.
    """
    validate_warn_level(check_behavior, "check_behavior")
    dims1, dims2 = patch1.dims, patch2.dims
    if not intersection and patch1.dims == patch2.dims:
        return True
    dset1, dset2 = set(dims1), set(dims2)
    if intersection and (dset1 | dset2):
        return True
    msg = (
        "Patch dimensions are not compatible for merging."
        f" Patch1 dims: {dims1}, Patch2 dims: {dims2}"
    )
    warn_or_raise(msg, exception=IncompatiblePatchError, behavior=check_behavior)
    # The quiet policies skip the patch rather than accept it, as
    # check_coords does; saying True here stacked it anyway.
    return False


def check_coords(
    patch1,
    patch2,
    check_behavior: WARN_LEVELS = "raise",
    dim_to_ignore=None,
    ignore_dim_eq_shape=True,
    riders_vary: bool = False,
) -> bool:
    """
    Return True if the coordinates of two patches are compatible, else False.

    Parameters
    ----------
    patch1
        patch 1
    patch2
        patch 2
    check_behavior
        String with 'raise' will raise an error if incompatible,
        'warn' will provide a warning.
    dim_to_ignore
        None by default (all coordinates must be identical).
        String specifying a dimension that differences in values,
        but not shape, are allowed. A coordinate attached to different
        dimensions in the two patches is never compatible.
    riders_vary
        If True, coordinates riding `dim_to_ignore` are allowed the same
        differences as the dimension, for an operation which joins them
        along it (concatenation); stacking keeps the first patch's.
    ignore_dim_eq_shape
        If True, the ignored dims must be equal shape to pass check.
        If dim_to_ignore is None this has no effect.
    """
    validate_warn_level(check_behavior, "check_behavior")
    cm1 = patch1.coords
    cm2 = patch2.coords
    cset1, cset2 = set(cm1.coord_map), set(cm2.coord_map)
    shared = cset1 & cset2
    not_equal_coords = []
    for coord in shared:
        coord1 = cm1.coord_map[coord]
        coord2 = cm2.coord_map[coord]
        cdims = cm1.dim_map[coord]
        if cdims != cm2.dim_map[coord]:
            not_equal_coords.append(coord)
        elif coord1 == coord2:
            # Straightforward case, coords are identical.
            continue
        elif coord == dim_to_ignore or (riders_vary and dim_to_ignore in cdims):
            # If dimension that's ok to ignore value differences,
            # check whether shape is the same.
            if coord1.shape == coord2.shape:
                continue
            elif ignore_dim_eq_shape:
                not_equal_coords.append(coord)
        else:
            not_equal_coords.append(coord)
    if not_equal_coords and len(shared):
        msg = (
            f"Patches are not compatible. The following shared coordinates "
            f"are not equal: {not_equal_coords}"
        )
        warn_or_raise(msg, exception=IncompatiblePatchError, behavior=check_behavior)
        return False
    return True


def _merge_aligned_coords(cm1, cm2):
    """Merge aligned coordinates removing non coords."""
    assert cm1.dims == cm2.dims, "dimensions are not aligned"
    out = {}
    shared = set(cm1.coord_map) & set(cm2.coord_map)
    for name in shared:
        coord1 = cm1.coord_map[name]
        coord2 = cm2.coord_map[name]
        dim1, dim2 = cm1.dim_map.get(name), cm2.dim_map.get(name)
        # Coords already equal, just use first.
        if coord1.approx_equal(coord2) and dim1 == dim2:
            out[name] = (dim1, coord1)
        # Deal with Non coords
        non_count = sum([coord1._partial, coord2._partial])
        if non_count == 1:
            out[name] = (dim1, coord1 if coord2._partial else coord2)
        elif non_count == 2:
            out[name] = (dim1, coord1 if coord1.size > coord2.size else coord2)
    if differ := sorted(shared - set(out)):
        msg = (
            f"The patches hold the coordinates {differ} differently. Drop them "
            "from the second, with drop_coords, to keep the first patch's."
        )
        raise PatchCoordinateError(msg)
    return cm1.update(**out)


def _same_but_for_ids(attrs1, attrs2) -> bool:
    """Whether two attrs agree on everything but their ids and history."""
    blank = {**dict.fromkeys(_ID_FIELDS, ""), "history": ()}
    return attrs1.model_copy(update=blank) == attrs2.model_copy(update=blank)


def _merge_models(attrs1, attrs2):
    """
    Fold the attrs of two same-kind patches: the first wins, the second adds.

    The caller has already checked kind; nothing here refuses a merge. An
    attribute the first leaves empty takes the second's value, so the
    result's kind is the union of the two. This is the two-operand fold,
    not `combine_patch_attrs`, which combines a collection and so treats
    a missing value as a value rather than as something to fill.
    """
    if attrs1 == attrs2:
        return attrs1
    if _same_but_for_ids(attrs1, attrs2):
        # Short-circuited for the private attrs the fold drops, but the ids
        # are the fold's: which arrays these were must not turn on whether
        # some unrelated attr happened to differ as well.
        return stamp(attrs1, [attrs1, attrs2], merge_operation())
    # keep_first gives the first patch's value for everything, folds the
    # ids, and keeps the history and the attrs subclass; the data units of
    # the output are decided by the operation from each operand's own, so
    # the first's stand here whether or not it has any.
    merged = combine_patch_attrs([attrs1, attrs2], conflict="keep_first")
    # It does not fill, though, which is the one thing two operands do:
    # what the first left empty the second supplies.
    dump1 = attrs1.model_dump(exclude_defaults=True)
    fill = {
        key: value
        for key, value in attrs2.model_dump(exclude_defaults=True).items()
        if key not in _ID_FIELDS
        and key not in ("history", "data_units")
        and not key.startswith("_")
        and not _is_missing(value)
        and _is_missing(dump1.get(key))
    }
    # How dft made two spectra, which the fold drops, stays where all of it
    # agrees: idft would misread a part of it.
    first, second = (
        {k: v for k, v in x.items() if k.startswith(("_dft_", "_pre_dft_"))}
        for x in (dump1, attrs2.model_dump(exclude_defaults=True))
    )
    if first == second:
        fill |= first
    return merged.update(**fill) if fill else merged


def _concatenate_group(
    patches: Sequence[dc.Patch],
    dim: str,
    attrs: dc.PatchAttrs,
    operation: str,
) -> dc.Patch:
    """
    Concatenate patches already known to fit, along `dim`.

    The patches share dimensions and every coordinate but `dim`, which is
    either a dimension they all have (its values are concatenated) or a
    new one (each patch becomes one sample of it). `attrs` are the
    output's, history and ids aside, which this adds: the operation's own
    history entry, and the ids of every member which went in — taking the
    first patch's id would claim the result was only the first source.
    """
    first = patches[0]
    new_dim = dim not in first.dims
    dims = (*first.dims, dim) if new_dim else first.dims
    axis = dims.index(dim)
    # Joined where the data are: lazy ones stay lazy where they can, and
    # another library's are joined by that library.
    # Imported here: the lazy array reads files through modules built
    # on the patch utilities.
    from dascore._lazy.array import join  # noqa: PLC0415

    data = join([x.data for x in patches], axis=axis, new_axis=new_dim)
    coords = _concatenated_coords([x.coords for x in patches], dim)
    warn_if_histories_differ([x.attrs for x in patches], "Concatenating")
    attrs = _maybe_add_history_str(attrs, "concatenate")
    attrs = stamp(attrs, [x.attrs for x in patches], operation)
    with operation_context():
        out = dc.Patch(data=data, attrs=attrs, coords=coords, dims=dims)
    # Made of several, it is of the first one's backend.
    return out._with_backend(first._backend)


def _concatenated_coords(
    coords: Sequence[dc.CoordManager], dim: str
) -> dc.CoordManager:
    """
    The coordinates of patches concatenated along `dim`, in the order given.

    As for `_concatenate_group`, the patches are known to fit.
    """
    first = coords[0]
    if dim not in first.dims:
        return first.update(**{dim: (dim, len(coords))})
    members = [x.coord_map[dim] for x in coords]
    units = _lowest_units(members) or next(
        (x.units for x in members if x.units is not None), None
    )
    if units is not None:
        members = [x if x.units is None else x.convert_units(units) for x in members]
    try:  # members chaining in order join exactly, each its own segment
        joined_dim = dc.core.coords.concat_coords(*members)
        # segments, not members: one may sit in another's gap
        lows = [s.min() for x in members if not x.degenerate for s in x.segments]  # ty: ignore[unresolved-attribute]
        if lows != sorted(lows, reverse=joined_dim.reverse_sorted):
            raise CoordError("concat_coords put the members in its own order")
    except (CoordError, TypeError):  # others join by value, as released
        values = np.concatenate(_joinable(members, dim), axis=0)
        joined_dim = dc.core.coords.get_coord(data=values, units=units, snap=True)
        ordered = joined_dim.sorted or joined_dim.reverse_sorted
        if not (ordered or joined_dim._partial or pd.isnull(values).any()):
            msg = (
                f"Concatenating along {dim!r} gave labels out of order, as "
                "the patches overlap or are not in order."
            )
            warnings.warn(msg, DASCoreWarning, skip_file_prefixes=(_DASCORE_DIR,))
    # coordinates riding the dimension which every member states the
    # same way join along it too; resizing the dimension drops the rest
    riders = {}
    for name, cdims in first.dim_map.items():
        if name == dim or dim not in cdims:
            continue
        # the plan refuses a rider some member lacks or attaches elsewhere
        assert all(x.dim_map.get(name) == cdims for x in coords)
        # one spelling, the one the catalog keeps too: that of the
        # member lowest along the rider; a unitless member adopts it,
        # as a unitless operand conflicts with nothing
        members = [x.coord_map[name] for x in coords]
        try:
            units = _lowest_units(members)
            if units is not None:
                members = [x.convert_units(units) for x in members]
        except (DimensionalityError, UnitError) as err:
            # seconds beside metres: the members cannot be joined at all
            msg = (
                f"Cannot concatenate along {dim!r}: the coordinate {name!r} "
                f"is stated in units which do not convert to one another "
                f"({err}). Pass conflict='drop' to leave it out."
            )
            raise CoordMergeError(msg) from err
        rider_axis = cdims.index(dim)
        # a rider joins the same way its dimension does: a member which
        # states nothing takes the kind of the members which do
        joined = np.concatenate(_joinable(members, dim), axis=rider_axis)
        riders[name] = (cdims, dc.core.coords.get_coord(data=joined, units=units))
    return first.update(**{dim: joined_dim}, **riders)


def _joinable(coords, dim: str) -> list[np.ndarray]:
    """
    The coordinates' values, the value-less ones taking the others' kind.

    A member with no values along the dimension holds nothing but
    placeholders. Its own dtype cannot be trusted to join with the others'
    — floating NaN will not concatenate with datetimes, and neither will
    NaT with floats — so a blank member is rewritten as the stated
    members' own null. Where the stated kind has no null to write — whole
    numbers, booleans, text — the join is refused rather than inventing
    zeros or empty labels.

    Blankness is a question about values, not about type: a coordinate
    which states no values is blank whether it remembers being made of
    times or has forgotten. A member with no entries at all is blank too,
    but nothing is written into it, so it never forces a refusal.
    """
    arrays = [x.values for x in coords]
    blank = [bool(np.all(pd.isnull(x))) for x in arrays]
    if not any(blank):
        return arrays
    # Only the members which state something choose the kind. When none
    # do, the blanks choose among themselves, the empty ones last.
    stated = [x.dtype for x, b in zip(arrays, blank) if not b]
    if stated:
        target = np.result_type(*stated)
    else:
        voters = [x.dtype for x in arrays if x.size] or [x.dtype for x in arrays]
        try:
            target = np.result_type(*voters)
        except TypeError:
            # NaT beside NaN and nothing stated either way: no kind is the
            # right one, and no values are lost by falling back to floats.
            target = np.dtype("float64")
    written = any(b and x.size for x, b in zip(arrays, blank))
    if written and target.kind not in "fmM":
        msg = (
            f"Cannot concatenate along {dim!r}: a patch states no values "
            f"there, and a {target} coordinate has no missing value to "
            "stand in for them."
        )
        raise CoordMergeError(msg)
    null = _get_nullish(target)
    return [
        np.full(x.shape, null, dtype=target) if b else x for x, b in zip(arrays, blank)
    ]


def _lowest_units(coords):
    """The units of the unitful coordinate whose minimum is lowest, else None."""
    stated = [x for x in coords if x.units is not None]
    if not stated:
        return None
    base = stated[0].units
    lows = np.array([to_float(x.convert_units(base).min()) for x in stated])
    lows = np.where(np.isnan(lows), np.inf, lows)
    return stated[int(np.argmin(lows))].units


def concatenate_planned(
    patches: Sequence[dc.Patch],
    dim: str,
    count: int | None = None,
    conflict: CONFLICT = "raise",
) -> dc.Patch:
    """
    Concatenate the members of one planned output, as the plan decided.

    A concat plan (`dascore.utils._chunk_plan.build_concat_plan`) has
    already decided kind, dimensions, and the dimensions' identities, so
    none of that is asked again. The attrs fold as a merge folds them
    (`combine_patch_attrs`, differing values policed by `conflict`).

    Coordinates are not policed by `conflict`; they are reconciled or
    refused. A coordinate riding `dim` is joined along it, provided every
    member states it the same way; every other coordinate must agree, or
    the output raises rather than dropping metadata the catalog describes.
    """
    patches = [x.drop_private_coords() for x in patches]
    first = patches[0]
    assert all(x.dims == first.dims for x in patches), (
        "a planned output holds one set of dimensions"
    )
    names = {c for x in patches for c in x.coords.coord_map} - {dim}
    unreconciled: set[str] = set()
    for name in sorted(names):
        holders = [x for x in patches if name in x.coords.coord_map]
        cdims = holders[0].coords.dim_map[name]
        if any(x.coords.dim_map[name] != cdims for x in holders):
            # equal values on different dimensions are different coordinates
            unreconciled.add(name)
        elif dim in cdims:
            # a rider follows the dimension member by member: its values are
            # joined, not compared, and none can be invented for a member
            # which does not state it
            if len(holders) != len(patches):
                unreconciled.add(name)
        elif any(
            x.coords.coord_map[name] != holders[0].coords.coord_map[name]
            for x in holders
        ):
            # the members which state it disagree, however many they are
            unreconciled.add(name)
        elif len(holders) != len(patches) and name not in first.coords.coord_map:
            # every holder says the same thing, so it rides along
            update = {name: (cdims, holders[0].coords.coord_map[name])}
            patches[0] = first = first.update(coords=first.coords.update(**update))
    if unreconciled:
        msg = (
            f"Cannot concatenate along {dim!r}: the coordinates "
            f"{sorted(unreconciled)} cannot be reconciled — the patches hold "
            "different values, attach them to different dimensions, or some "
            "patch does not state them. Drop them before concatenating."
        )
        raise CoordMergeError(msg)
    attrs = combine_patch_attrs([x.attrs for x in patches], conflict=conflict)
    # Data units scale the data rather than labelling it, so they are
    # reconciled rather than policed by `conflict` (the plan says the same,
    # see `_carried_columns`): the output speaks the first units any member
    # states and the rest convert to them. Letting a unitless first member
    # stand would splice metre- and kilometre-scaled samples into one array.
    units = (x.attrs.data_units for x in patches)
    stated = [x for x in units if not _is_missing(x)]
    if stated:
        kept = stated[0]
        # One already in them, spelled the same, has nothing to convert, and
        # a lazy one is not asked to run what would do nothing.
        same = str(get_quantity(kept))
        patches = [
            x
            if str(get_quantity(x.attrs.data_units)) == same
            else x.convert_units(kept)
            for x in patches
        ]
        attrs = attrs.update(data_units=kept)
    operation = operation_id(
        "Concatenate", {"arguments": ((dim, count),), "conflict": conflict}
    )
    return _concatenate_group(patches, dim, attrs, operation)


def stack_patches(
    patches, dim_vary=None, check_behavior: WARN_LEVELS = "warn"
) -> dc.Patch:
    """
    Stack (add) all patches compatible with first patch together.

    Compatible means the same kind (see
    [`check_kind`](`dascore.utils.patch.check_kind`); compared strictly,
    so a missing value equals only another missing value), the same data
    units, the same dimensions, and equal coordinates other than
    `dim_vary`. The output carries the first patch's attributes.

    Patches whose coordinates differ from the first patch's are left out,
    with a warning. Where they differ only in the range of a numeric
    coordinate on one grid (channels missing at an end), pad them and reduce
    along a new dimension instead:
    ``(joined,) = spool.concatenate(day=None, join="outer")``, then
    ``joined.sum("day")`` or ``joined.mean("day")``, which skip the padding.
    Patches that can't be padded this way (text labels, a channel missing in
    the middle) stay apart, so unpack as shown and don't take ``[0]``.

    Parameters
    ----------
    patches
        The patches to stack together.
    dim_vary
        The name of the dimension which can be different in values
        (but not shape) and patches still added together.
        If None, all dimension values must be equal. Its labels in the
        output are the first patch's (DASCore 0.1.24 relabelled them to
        start at zero).
    {check_desc}

    Examples
    --------
    >>> import dascore as dc
    >>> # add a spool with equal sized patches but progressing time dim
    >>> spool = dc.get_example_spool()
    >>> stacked_patch = spool.stack(dim_vary='time')
    """
    if not len(patches):
        msg = "The spool is empty, so it holds no patches to stack."
        raise MissingPatchError(msg)
    # check the dims/coords of first patch (considered to be standard for rest)
    init_patch = patches[0]
    # Adding arrays reads them, and zeros_like reads one for its shape. Each
    # patch is checked as the loop meets it: a spool reads its files anew
    # on every pass, so a pass made only to check would read them twice.
    refuse_lazy("stack", (init_patch.data,))
    stack_arr = np.zeros_like(init_patch.data)

    # ensure dim_vary is in dims
    if dim_vary is not None and dim_vary not in init_patch.dims:
        msg = f"Dimension {dim_vary} is not in first patch."
        raise PatchCoordinateError(msg)

    kept = []
    for p in patches:
        refuse_lazy("stack", (p.data,))
        # check kind, then dimensions and coords of patch against init_patch.
        # Kind is compared strictly: a collection is being combined, so a
        # missing value is a value.
        kind_ok = check_kind(init_patch, p, check_behavior, strict=True)
        dims_ok = kind_ok and check_dims(init_patch, p, check_behavior)
        coords_ok = dims_ok and check_coords(init_patch, p, check_behavior, dim_vary)
        # actually do the stacking of data
        if coords_ok and check_data_units(init_patch, p, check_behavior):
            # Of one array library: none is put on another's to be added.
            # Asked of a patch which is added, not of one passed over.
            _refuse_mixed((init_patch.data, p.data), "Stacking patches")
            stack_arr = stack_arr + p.data
            kept.append(p.attrs)

    # create attributes for the stack with adjusted history
    stack_attrs = _maybe_add_history_str(init_patch.attrs, "stack")
    # The kept members only: one dropped for being incompatible did not
    # contribute its data, so it is not part of what this data is.
    stack_attrs = stamp(
        stack_attrs,
        kept,
        operation_id("Stack", {"dim_vary": dim_vary, "check_behavior": check_behavior}),
    )

    with operation_context():
        out = dc.Patch(stack_arr, init_patch.coords, init_patch.dims, stack_attrs)
    # Made of several, it is of the first one's backend.
    return out._with_backend(init_patch._backend)


def swap_kwargs_dim_to_axis(patch, kwargs):
    """
    Convert dimension names to axis indices in kwargs.

    Parameters
    ----------
    patch : Patch
        The patch object containing dimension information.
    kwargs : dict
        Keyword arguments potentially containing 'dim' parameter.

    Returns
    -------
    dict
        The kwargs with 'dim' converted to 'axis' if present.

    Examples
    --------
    >>> import dascore as dc
    >>> from dascore.utils.patch import swap_kwargs_dim_to_axis
    >>> patch = dc.get_example_patch()
    >>> kwargs = {"dim": "time", "dtype": None}
    >>> new_kwargs = swap_kwargs_dim_to_axis(patch, kwargs)
    >>> # new_kwarg = {'axis': 1, 'dtype': None}
    """
    # Only convert dim to axis if dim is explicitly provided in kwargs
    if "dim" not in kwargs:
        return kwargs

    new_kwargs = dict(kwargs)
    dim = new_kwargs.pop("dim")
    if dim is not None:
        if isinstance(dim, str):
            if dim not in patch.dims:
                msg = f"Dimension '{dim}' not found in patch dimensions {patch.dims}"
                raise ParameterError(msg)
            axis = patch.get_axis(dim)
        else:
            # Handle sequence of dimensions
            axis = []
            for d in dim:
                if d not in patch.dims:
                    msg = f"Dimension '{d}' not found in patch dimensions {patch.dims}"
                    raise ParameterError(msg)
                axis.append(patch.get_axis(d))
        new_kwargs["axis"] = axis

    return new_kwargs

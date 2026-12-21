"""A 2D trace object."""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Final, Literal, Self
from uuid import uuid4

import numpy as np
from numpy.typing import NDArray

import dascore as dc
import dascore.proc.basic
import dascore.proc.coords
import dascore.utils.io
from dascore import transform
from dascore._lazy.array import BaseLazyArray, LazyArray, lazy_array
from dascore._lazy.recipe import Recipe
from dascore.backends import ArrayBackend, LazyBackend, _settled, get_backend
from dascore.compat import DataArray, array
from dascore.core.attrs import PatchAttrs
from dascore.core.coordmanager import BaseCoordManager, CoordManager
from dascore.core.patch_meta import PatchMeta, _as_dtype
from dascore.core.processor import check_patch_listings
from dascore.core.provider import providing
from dascore.core.source import ArraySource
from dascore.models import ArrayLike
from dascore.proc.adaptive_spectral_filter import AdaptiveSpectralFilter
from dascore.proc.impulse import PatchImpulseWindow
from dascore.proc.window import PatchWindow
from dascore.transform.spectral_descriptors import (
    NegativeFrequencies,
    SpectralFormat,
)
from dascore.units import Quantity
from dascore.utils._display import (
    Repr,
    array_to_text,
    attrs_to_text,
    get_header_text,
    split_block,
)
from dascore.utils.array import (
    PatchUFunc,
    apply_ufunc,
    patch_array_function,
    patch_array_ufunc,
)
from dascore.utils.array_api import backend_name, to_numpy
from dascore.utils.identity import (
    _ID_FIELDS,
    ids_enabled,
    inside_operation,
    new_id,
    operation_context,
)
from dascore.utils.namespace import NamespaceOwner


def _is_lazy(data) -> bool:
    """Whether an array's values are read only when asked for."""
    return isinstance(data, BaseLazyArray) or backend_name(data) == "dask"


def _handed_array_attrs(attrs):
    """Return the attrs of an array a constructor was handed; see `__init__`."""
    if attrs is None or inside_operation():
        return attrs
    # A mapping and a PatchAttrs both answer `get`; anything else is
    # converted later and carries no id of its own.
    get = getattr(attrs, "get", None)
    if get is None or not get("data_id", ""):
        return attrs
    ids = {"data_id": new_id()} if ids_enabled() else dict.fromkeys(_ID_FIELDS, "")
    if isinstance(attrs, PatchAttrs):
        return attrs.model_copy(update=ids)
    return {**attrs, **ids}


class Patch(NamespaceOwner, PatchMeta):
    """
    A Class for managing data and metadata.

    See the [patch tutorial](/tutorial/patch.qmd) for examples.

    Parameters
    ----------
    data
        The array data representing fiber optic measurements. A Patch or
        xarray DataArray supplies its own coords and attrs.
    coords
        The coordinates, or dimensional labels for the data.
        A few types of input are permitted. If a mapping (eg dict) the value
        should conform to one of the following three forms:
        {coord_name: coord}
        {coord_name: ((dimensions,), coord)}
        {coord_name: (dimensions, coord)}
        Where coord can be a numpy array or a
        [`BaseCoord`](`dascore.core.coords.BaseCoord`) object.
        A [`CoordManager`](`dascore.core.coordmanager.CoordManager`) is also acceptable.
    dims
        A sequence of dimension strings. The first entry corresponds to the
        first axis of data, the second to the second dimension, and so on.
    attrs
        Optional attributes (non-coordinate metadata) passed as a dict or
        [PatchAttrs](`dascore.core.attrs.PatchAttrs`)
    dtype
        Optional. When given, the data are refused unless that is what
        they hold; a patch's dtype is always its data's.

    source
        Internal source metadata supplied by the I/O framework.

    Notes
    -----
    Coordinates are owned by the patch/coord manager, not by attrs.
    Use `Patch.summary` when you need a combined view of attrs plus
    coordinate summary metadata.

    Coords and a dtype describe data without holding any, which is a
    [`PatchMeta`](`dascore.PatchMeta`); see
    [`drop_data`](`dascore.Patch.drop_data`).

    NumPy ufuncs and most NumPy functions take patches and return patches,
    with coordinates following the data:

    - Reductions such as `np.mean(patch, axis=1)` keep the reduced dimension
      at length one, with or without `keepdims`.
    - `np.transpose`, `np.swapaxes`, `np.squeeze` and the `np.flip` family
      call the matching patch methods.
    - `np.diff` labels each difference with the midpoint of its two samples,
      drops coordinates that depend on that dimension, and refuses
      `prepend` and `append`.
    - `np.gradient` returns one patch per axis.
    - `np.sort`, `np.argsort`, `np.partition` and `numpy.fft` functions raise
      a `ParameterError`; apply them to `patch.data`, or use
      [`dft`](`dascore.Patch.dft`).
    """

    data: ArrayLike
    _data: ArrayLike

    _namespace_entry_point_group: Final[str] = "dascore.patch_namespace"

    def __init__(
        self,
        data: ArrayLike | DataArray | None = None,
        coords: Mapping[str, Any] | CoordManager | None = None,
        dims: Sequence[str] | None = None,
        attrs: Mapping | PatchAttrs | None = None,
        dtype: Any = None,
        source: ArraySource | None = None,
    ):
        # Init empty patch
        if all(x is None for x in (data, coords, dims, attrs)):
            data = np.asarray([], dtype=dtype)
            coords = {}
            dims = ()
            attrs = dc.PatchAttrs()
        if isinstance(data, DataArray):
            data = dascore.utils.io.xarray_to_patch(data)
        # Init Patch from Patch-like
        if isinstance(data, Patch):
            # Of the backend the patch it is made from is of.
            self._backend = data._backend
            data, attrs, coords = data._data, data.attrs, data.coords
        elif isinstance(data, PatchMeta):
            # Metadata describes data; it is not data, and no patch can be
            # made of it without an array to go with it.
            msg = (
                "A PatchMeta holds no data, so a Patch cannot be built from "
                "one. Use meta.to_patch(data) for the patch it describes."
            )
            raise ValueError(msg)
        else:
            # The attrs came from somewhere other than the data. Outside an
            # operation nothing says the two belong together, so the array
            # is one of its own; where it came from still stands.
            attrs = _handed_array_attrs(attrs)
        if dims is None and isinstance(coords, BaseCoordManager):
            dims = coords.dims
        # By this point, everything should be defined.
        if data is None or coords is None or dims is None:
            msg = (
                "data, coords, and dims must be defined to init Patch; "
                "coords and a dtype alone describe data, which is a PatchMeta."
            )
            raise ValueError(msg)
        # A recipe is data nothing has been done to yet. Held bare it would
        # read as numpy, and every operation would load it unasked.
        if isinstance(data, Recipe):
            with providing(self._provider):
                data = lazy_array(data)
        data = array(data)
        coords = self._coord_manager(coords, dims=dims, shape=data.shape)
        data = array(coords.validate_data(data))
        if dtype is not None and _as_dtype(dtype) != _as_dtype(data.dtype):
            msg = f"The data are {data.dtype}, not the dtype given: {dtype}."
            raise ValueError(msg)
        self._data = data
        self._set_state(coords, attrs, source)

    def __add__(self, other):
        return apply_ufunc(np.add, self, other)

    def __sub__(self, other):
        return apply_ufunc(np.subtract, self, other)

    def __floordiv__(self, other):
        return apply_ufunc(np.floor_divide, self, other)

    def __truediv__(self, other):
        return apply_ufunc(np.divide, self, other)

    def __mul__(self, other):
        return apply_ufunc(np.multiply, self, other)

    def __pow__(self, other):
        return apply_ufunc(np.power, self, other)

    def __mod__(self, other):
        return apply_ufunc(np.mod, self, other)

    def __gt__(self, other):
        return apply_ufunc(np.greater, self, other)

    def __ge__(self, other):
        return apply_ufunc(np.greater_equal, self, other)

    def __lt__(self, other):
        return apply_ufunc(np.less, self, other)

    def __le__(self, other):
        return apply_ufunc(np.less_equal, self, other)

    def __and__(self, other):
        return apply_ufunc(np.bitwise_and, self, other)

    def __or__(self, other):
        return apply_ufunc(np.bitwise_or, self, other)

    def __xor__(self, other):
        return apply_ufunc(np.bitwise_xor, self, other)

    def __invert__(self):
        return apply_ufunc(np.invert, self)

    def __abs__(self):
        return apply_ufunc(np.absolute, self)

    def __bool__(self):
        return dascore.proc.basic.bool_patch(self)

    # Also add reverse operators

    __radd__ = __add__

    def __rsub__(self, other):
        """Reverse subtraction: other - self."""
        return apply_ufunc(np.subtract, other, self)

    __rmul__ = __mul__

    def __rpow__(self, other):
        """Reverse power: other ** self."""
        return apply_ufunc(np.power, other, self)

    def __rtruediv__(self, other):
        """Reverse true division: other / self."""
        return apply_ufunc(np.divide, other, self)

    def __rfloordiv__(self, other):
        """Reverse floor division: other // self."""
        return apply_ufunc(np.floor_divide, other, self)

    def __rmod__(self, other):
        """Reverse modulo: other % self."""
        return apply_ufunc(np.mod, other, self)

    def __rand__(self, other):
        """Reverse and: other & self."""
        return apply_ufunc(np.bitwise_and, other, self)

    def __ror__(self, other):
        """Reverse or: other | self."""
        return apply_ufunc(np.bitwise_or, other, self)

    def __rxor__(self, other):
        """Reverse xor: other ^ self."""
        return apply_ufunc(np.bitwise_xor, other, self)

    def __neg__(self):
        # Through the ufunc, not `update`: `-patch` and `np.negative(patch)`
        # are one operation, and `update` records nothing.
        return apply_ufunc(np.negative, self)

    # Numpy Compatibility things
    __array_ufunc__ = patch_array_ufunc
    __array_function__ = patch_array_function
    __array_priority__ = 1000.0  # Prefer Patch in mixed ops.

    def __array__(self, dtype=None, copy=None):
        """Used to convert Patches to arrays."""
        # dascore.utils.misc.to_object_array stores patch references in numpy
        # object arrays. When that function is called it tries to make a copy
        # of the array data with dtype == object, which takes a TON of memory.
        # For now, just don't let this method convert to object dtype arrays.
        if dtype is not None and np.issubdtype(dtype, np.dtype(object)):
            out = np.empty((), dtype=object)
            out[()] = self
            return out
        data = to_numpy(self.data)
        out = data.astype(dtype) if dtype is not None else data
        out = out if not copy else np.copy(out)
        return out

    def _repr_node(self) -> Repr:
        """The banner, the coordinates, the data and the attributes."""
        attrs = self.attrs
        return Repr(
            header=get_header_text("Patch ⚡"),
            body=(
                self.coords._repr_section(),
                split_block(array_to_text(self._data, units=attrs.get("data_units"))),
                split_block(attrs_to_text(attrs)),
            ),
        )

    @property
    def data(self) -> ArrayLike:
        """
        Return the data contained in patch.

        Examples
        --------
        >>> import dascore as dc
        >>> patch = dc.get_example_patch()
        >>> data = patch.data
        >>> assert data.shape == patch.shape
        """
        return self._data

    @property
    def dtype(self) -> np.dtype:
        """Return the dtype of the data array."""
        return self._data.dtype

    @property
    def _kernel_key(self) -> str:
        """Return what the data are, which their kernels are resolved under."""
        return backend_name(self._data)

    @property
    def backend(self) -> ArrayBackend | None:
        """
        Return the backend the patch is of, or None if it was given none.

        A patch of a backend holds that backend's arrays, and its
        operations run the kernels registered under the backend's name. One
        of no backend holds whatever array it was given.

        Examples
        --------
        >>> import dascore as dc
        >>> from dascore.backends import NumpyBackend
        >>>
        >>> patch = dc.get_example_patch()
        >>> assert patch.backend is None
        >>> assert patch.set_backend("numpy").backend == NumpyBackend()
        """
        return self._backend

    def set_backend(self, backend: str | ArrayBackend | None) -> Self:
        """
        Return the patch as one of a backend's.

        The patch is what a spool which held it, set to the backend, would
        hand out: its data are made the backend's own arrays, and every
        patch made from it is of the backend too.

        Parameters
        ----------
        backend
            An [`ArrayBackend`](`dascore.backends.ArrayBackend`), or the
            name of a registered one, as
            [`Spool.set_backend`](`dascore.core.spool.Spool.set_backend`)
            takes it. None leaves the data as they are, of no backend.

        Examples
        --------
        >>> import numpy as np
        >>> import dascore as dc
        >>>
        >>> patch = dc.get_example_patch().set_backend("numpy")
        >>> # Other data given to it are made its backend's.
        >>> out = patch.new(data=patch.data.tolist())
        >>> assert isinstance(out.data, np.ndarray) and out.backend == patch.backend

        Notes
        -----
        - A patch in memory set to a lazy backend stays in memory, on the
          backend the lazy one computes on: a lazy patch is a promise to
          read, and there is nothing to read. Set a spool of the file to
          the lazy backend for one.
        - A lazy patch set to a backend in memory is loaded, computed on
          that backend.
        """
        if backend is not None:
            backend = get_backend(backend)
            # Refused here, if it cannot be used.
            backend._check()
        return self._with_backend(backend)

    def _with_backend(self, backend: ArrayBackend | None) -> Self:
        """Return the patch as one of a backend's; see `set_backend`."""
        data = self._data
        eager = backend is not None and not isinstance(backend, LazyBackend)
        if isinstance(data, LazyArray) and eager:
            # Computed on the backend asked for, which its pending steps are
            # asked about, so nothing is converted.
            data = data._with_backend(backend).load()
        elif isinstance(data, BaseLazyArray) and eager:
            # Another package's lazy array is read into memory, then put on
            # the backend as any array in memory is.
            data = to_numpy(data)
        new, kept = _settled(backend, data)
        if new is self._data and kept == self._backend:
            return self
        # Of no backend while the data are put, so they are not made the
        # old one's again.
        out = copy.copy(self)
        # Another patch than the one it was made from, which a spool
        # holding both tells apart.
        out._instance_id = uuid4().hex
        out._backend = None
        if new is not self._data:
            # Inside an operation, so the attrs are taken to describe the array.
            with operation_context():
                out = out.update(data=new)
            # Where its file is stands, so it can still say what it was read from.
            out._source = self._source
        out._backend = kept
        return out

    def drop_data(self) -> PatchMeta:
        """
        Return this patch's metadata, without its data.

        The result keeps the coords, attrs and dtype, so it still describes
        the data. The inverse of
        [`to_patch`](`dascore.PatchMeta.to_patch`), which gives a
        description its data back.

        Examples
        --------
        >>> import dascore as dc
        >>> patch = dc.get_example_patch()
        >>> described = patch.drop_data()
        >>> assert described.shape == patch.shape
        >>> assert described.dtype == patch.dtype
        >>> assert described.to_patch(patch.data).equals(patch)
        """
        out = PatchMeta(
            coords=self.coords,
            attrs=self.attrs,
            dtype=self.dtype,
            source=self._source,
        )
        out._kernel_key = self._kernel_key
        out._backend = self._backend
        # What `to_patch` builds: this patch's class, so an operation which
        # drops the data and fills them again keeps a subclass.
        out._patch_type = type(self)
        return out

    def load(self) -> Self:
        """
        Return the patch with its data read into memory, keeping its id.

        A patch whose data are already in memory is handed back as it is.
        Otherwise its array is read, and every operation pending on it is
        run, and the result holds that array under the same attrs and
        `data_id`: the array read is the one the patch described.

        Examples
        --------
        >>> import numpy as np
        >>> import dascore as dc
        >>> from dascore.core.source import ArraySource
        >>> from dascore._lazy.recipe import Recipe
        >>>
        >>> recipe = Recipe.from_source(ArraySource.full((3, 2), 1.0))
        >>> lazy = dc.Patch(data=recipe, coords={"x": range(3), "y": range(2)},
        ...                 dims=("x", "y"))
        >>> loaded = lazy.load()
        >>> assert loaded.attrs.data_id == lazy.attrs.data_id
        >>> assert isinstance(loaded.data, np.ndarray)
        >>> assert loaded.load() is loaded
        """
        data = self._data
        if not _is_lazy(data):
            return self
        # Inside an operation, so the attrs are taken to describe the array.
        with operation_context():
            # A lazy array loads itself, so an error from one of its steps
            # is the one raised.
            if isinstance(data, LazyArray):
                return self.update(data=data.load())
            # Another kind of promise, which in memory is NumPy's: on the
            # backend a lazy one computes on, or else of no backend, since
            # its own would make a promise of it again.
            lazy = isinstance(self._backend, LazyBackend)
            patch = self if lazy else self._with_backend(None)
            return patch.update(data=to_numpy(data))

    def _new_like(self, data, coords: CoordManager, attrs: PatchAttrs, dtype=None):
        """Return a patch of this one's class; without new data it keeps its own."""
        # A dtype is handed on only when one was asked for: a subclass's
        # `__init__` need not take one, and the data already state theirs.
        extra = {} if dtype is None else {"dtype": dtype}
        backend = self._backend
        if data is None:
            data = self._data
        else:
            # A patch of a backend holds that backend's arrays.
            data, backend = _settled(backend, data)
        # The ids were settled before this; the constructor names an array
        # nothing else has spoken for, which this is not.
        with operation_context():
            out = type(self)(data=data, coords=coords, attrs=attrs, **extra)
        out._backend = backend
        return out

    def _reattach(self, out: PatchMeta, attrs: PatchAttrs) -> Patch:
        """Return `out` under `attrs`, carrying this patch's unchanged data."""
        new = out.update(attrs=attrs).to_patch(self._data)
        # The data are unchanged, so `out` already says whether its source loads them.
        new._source = out._source
        return new

    def to_patch(self, data) -> Patch:
        """
        Return this patch holding `data` instead of its own.

        What [`PatchMeta.to_patch`](`dascore.PatchMeta.to_patch`) means for
        something which already has data, and the same as `new(data=...)`.

        Examples
        --------
        >>> import dascore as dc
        >>> patch = dc.get_example_patch()
        >>> assert patch.to_patch(patch.data * 2).shape == patch.shape
        """
        # Not inherited: the base reads `_patch_type`, which describes the
        # patch a `PatchMeta` came from and which a patch never sets, so a
        # subclass would come back a plain `Patch`.
        return self.new(data=data)

    @property
    def T(self):  # noqa: N802
        """Transpose the Patch."""
        # This isnt a great name but keeps the numpy tradition.
        return self.transpose()

    # --- basic patch functionality.

    equals = dascore.proc.equals
    get_array = dascore.proc.get_array
    pin_id = dascore.proc.pin_id
    split_gaps = dascore.proc.coords.split_gaps

    def fill_gaps(
        self, *args, fill_value: Any = np.nan, samples: bool = False, **kwargs
    ) -> Self:
        """Fill the holes along a dimension with a constant value."""
        return dascore.proc.coords.FillGaps(
            args=args, fill_value=fill_value, samples=samples, **kwargs
        ).run(self)

    def radians_to_strain(
        self,
        gauge_length: Any = None,
        wave_length: float | None = None,
        stress_constant: float = 0.79,
        refractive_index: float | None = None,
    ) -> Self:
        """Convert phase data to strain or strain rate."""
        return transform.RadiansToStrain(
            gauge_length=gauge_length,
            wave_length=wave_length,
            stress_constant=stress_constant,
            refractive_index=refractive_index,
        ).run(self)

    def full(self, fill_value: Any) -> Self:
        """Return a patch filled with the given value."""
        return dascore.proc.basic.Full(fill_value=fill_value).run(self)

    # The operations written as `PatchProcessor` subclasses which compute
    # data. Written here rather than attached at import so that a reader, an
    # IDE and a type checker all see the patch's surface; each body builds
    # its processor and runs it, and the framework refuses a method which is
    # missing, on the wrong class, or whose parameters have drifted from the
    # processor's fields. The operation is documented once, with its class,
    # and that docstring replaces the summary line below at import.

    def squeeze(self, dim=None) -> Self:
        """Return a patch with length-one dimensions removed."""
        return dascore.proc.coords.Squeeze(dim=dim).run(self)

    def append_dims(self, /, *empty_dims, **dim_kwargs) -> Self:
        """Insert dimensions at the end of the patch."""
        return dascore.proc.coords.AppendDims.from_names(empty_dims, dim_kwargs).run(
            self
        )

    def unstack(self, *, fill_value: Any = np.nan, **kwargs) -> Self:
        """Split a dimension into several, by coordinates along it."""
        return dascore.proc.coords.Unstack(fill_value=fill_value, **kwargs).run(self)

    def transpose(self, *dims) -> Self:
        """Transpose the data array to any dimension order."""
        return dascore.proc.coords.Transpose(dims=dims).run(self)

    def snap_coords(
        self, *coords, reverse: bool = False, step=None, max_shift=None
    ) -> Self:
        """Snap coordinates to evenly sampled versions of themselves."""
        return dascore.proc.coords.SnapCoords(
            coords=coords, reverse=reverse, step=step, max_shift=max_shift
        ).run(self)

    def sort_coords(self, *coords, reverse: bool = False) -> Self:
        """Sort the patch along one or more coordinates."""
        return dascore.proc.coords.SortCoords(coords=coords, reverse=reverse).run(self)

    def make_broadcastable_to(self, shape: tuple[int, ...], drop_coords=False) -> Self:
        """Make the patch broadcastable to a given shape."""
        return dascore.proc.coords.MakeBroadcastableTo(
            shape=shape, drop_coords=drop_coords
        ).run(self)

    def apply_ufunc(self, ufunc, *args, **kwargs) -> Patch:
        """
        Apply a ufunc with the patch as its first operand.

        Parameters
        ----------
        ufunc
            The ufunc to apply.
        *args
            The remaining operands, which can contain patches.
        **kwargs
            Keyword arguments which configure the operation, such as `dim`
            for a reduction or accumulation. A `where` mask is refused on
            element-wise ufuncs; use `patch.data` for masked operations.

        Examples
        --------
        >>> import numpy as np
        >>> import dascore as dc
        >>> patch = dc.get_example_patch()
        >>>
        >>> # Take the absolute value of the patch.
        >>> abs_patch = patch.apply_ufunc(np.abs)
        >>>
        >>> # Multiply the patch by 10.
        >>> scaled_patch = patch.apply_ufunc(np.multiply, 10)

        See Also
        --------
        [`apply_ufunc`](`dascore.utils.array.apply_ufunc`)
        """
        # The module-level function, not this method.
        return apply_ufunc(ufunc, self, *args, **kwargs)

    def convert_units(self, data_units: Any = None, **kwargs) -> Self:
        """Convert the data or coordinate units."""
        return dascore.proc.ConvertUnits(data_units=data_units, **kwargs).run(self)

    def simplify_units(self) -> Self:
        """Convert data and coordinate units to base metric units."""
        return dascore.proc.SimplifyUnits().run(self)

    # --- processing funcs

    def sel(
        self,
        /,
        indexers: Mapping[str, Any] | None = None,
        method: Literal["nearest"] | None = None,
        tolerance: Any = None,
        drop: bool = False,
        **indexers_kwargs: Any,
    ) -> Self:
        """Select values by coordinate label, as xarray does."""
        return dascore.proc.coords.Sel(
            indexers=indexers,
            method=method,
            tolerance=tolerance,
            drop=drop,
            **indexers_kwargs,
        ).run(self)

    def isel(
        self,
        /,
        indexers: Mapping[str, Any] | None = None,
        drop: bool = False,
        missing_dims: str = "raise",
        **indexers_kwargs: Any,
    ) -> Self:
        """Select values by integer index, as xarray does."""
        return dascore.proc.coords.Isel(
            indexers=indexers,
            drop=drop,
            missing_dims=missing_dims,
            **indexers_kwargs,
        ).run(self)

    def select(self, /, *, copy=False, relative=False, samples=False, **kwargs) -> Self:
        """Return a subset of the patch."""
        return dascore.proc.coords.Select(
            copy=copy, relative=relative, samples=samples, **kwargs
        ).run(self)

    def unselect(
        self, /, *, copy=False, relative=False, samples=False, **kwargs
    ) -> Self:
        """Return the patch with the selected range removed."""
        return dascore.proc.coords.Unselect(
            copy=copy, relative=relative, samples=samples, **kwargs
        ).run(self)

    def order(self, /, *, copy=False, relative=False, samples=False, **kwargs) -> Self:
        """Order the patch along coordinates by a set of values."""
        return dascore.proc.coords.Order(
            copy=copy, relative=relative, samples=samples, **kwargs
        ).run(self)

    def correlate(
        self,
        samples: bool = False,
        *,
        lag_dim: str | None = None,
        normalize: bool = False,
        other: Patch | None = None,
        **kwargs,
    ) -> Self:
        """Correlate source row/columns in a patch with all other row/columns."""
        return dascore.proc.Correlate(
            samples=samples, lag_dim=lag_dim, normalize=normalize, other=other, **kwargs
        ).run(self)

    def correlate_shift(self, dim: str, undo_weighting: bool = True) -> Self:
        """Apply a shift to the patch data to undo correlation in frequency domain."""
        return dascore.proc.CorrelateShift(dim=dim, undo_weighting=undo_weighting).run(
            self
        )

    def decimate(
        self,
        filter_type: Literal["iir", "fir", None] = "iir",
        copy: bool = True,
        **kwargs,
    ) -> Self:
        """Decimate a patch along a dimension."""
        return dascore.proc.Decimate(filter_type=filter_type, copy=copy, **kwargs).run(
            self
        )

    def demedian(self, dim: str = "time") -> Self:
        """Remove the median along a dimension."""
        return dascore.proc.basic.Demedian(dim=dim).run(self)

    def detrend(self, dim: str, type: Literal["linear", "constant"] = "linear") -> Self:
        """Remove a linear or constant trend along a dimension."""
        return dascore.proc.Detrend(dim=dim, type=type).run(self)

    def dropna(self, dim, how: Literal["any", "all"] = "any", include_inf=True) -> Self:
        """Return a patch with nullish values dropped along dimension."""
        return dascore.proc.basic.Dropna(dim=dim, how=how, include_inf=include_inf).run(
            self
        )

    def fillna(self, value: Any, include_inf: bool = True) -> Self:
        """Replace nullish data with a value."""
        return dascore.proc.basic.Fillna(value=value, include_inf=include_inf).run(self)

    def pass_filter(self, corners: int = 4, zerophase: bool = True, **kwargs) -> Self:
        """Apply a Butterworth pass filter along a dimension."""
        return dascore.proc.PassFilter(
            corners=corners, zerophase=zerophase, **kwargs
        ).run(self)

    def hampel_filter(
        self,
        *,
        threshold: float = 10.0,
        samples: bool = False,
        approximate: bool = True,
        **kwargs,
    ) -> Self:
        """Replace outliers with the local median."""
        return dascore.proc.HampelFilter(
            threshold=threshold, samples=samples, approximate=approximate, **kwargs
        ).run(self)

    def sobel_filter(self, dim: Any, mode: Any = "reflect", cval: Any = 0.0) -> Self:
        """Apply a Sobel filter along a dimension."""
        return dascore.proc.SobelFilter(dim=dim, mode=mode, cval=cval).run(self)

    def median_filter(
        self,
        samples: bool = False,
        mode: str = "reflect",
        cval: float = 0.0,
        **kwargs,
    ) -> Self:
        """Apply a median filter over a window."""
        return dascore.proc.MedianFilter(
            samples=samples, mode=mode, cval=cval, **kwargs
        ).run(self)

    def notch_filter(self, q: float, **kwargs) -> Self:
        """Apply a notch filter along one or more dimensions."""
        return dascore.proc.NotchFilter(q=q, **kwargs).run(self)

    def savgol_filter(
        self,
        polyorder: int,
        samples: bool = False,
        mode: str = "interp",
        cval: float = 0.0,
        **kwargs,
    ) -> Self:
        """Apply a Savitzky-Golay filter along one or more dimensions."""
        return dascore.proc.SavgolFilter(
            polyorder=polyorder, samples=samples, mode=mode, cval=cval, **kwargs
        ).run(self)

    def gaussian_filter(
        self,
        samples: bool = False,
        mode: str = "reflect",
        cval: float = 0.0,
        truncate: float = 4.0,
        **kwargs,
    ) -> Self:
        """Apply a Gaussian filter along one or more dimensions."""
        return dascore.proc.GaussianFilter(
            samples=samples, mode=mode, cval=cval, truncate=truncate, **kwargs
        ).run(self)

    def slope_filter(
        self,
        filt: Sequence[float],
        dims: tuple[str, str] = ("distance", "time"),
        directional: bool = False,
        invert: bool = False,
    ) -> Self:
        """Filter the patch over certain slopes in the 2D Fourier domain."""
        return dascore.proc.SlopeFilter(
            filt=filt, dims=dims, directional=directional, invert=invert
        ).run(self)

    def wiener_filter(
        self, *, noise: float | None = None, samples: bool = False, **kwargs
    ) -> Self:
        """Apply a Wiener filter to reduce noise."""
        return dascore.proc.WienerFilter(noise=noise, samples=samples, **kwargs).run(
            self
        )

    def reassemble(self, *, taper: Any = None) -> Self:
        """Blend a stack of tiles back into the patch they were cut from."""
        return dascore.proc.Reassemble(taper=taper).run(self)

    def angle(self) -> Self:
        """Return the phase angle of the data."""
        return dascore.proc.basic.Angle().run(self)

    def resample(
        self,
        window=None,
        interp_kind: str = "linear",
        samples: bool = False,
        **kwargs,
    ) -> Self:
        """Resample along a single dimension using Fourier Method and interpolation."""
        return dascore.proc.Resample(
            window=window, interp_kind=interp_kind, samples=samples, **kwargs
        ).run(self)

    def pad(
        self,
        mode: Literal["constant"] = "constant",
        constant_values: Any = 0,
        expand_coords=True,
        samples=False,
        **kwargs,
    ) -> Self:
        """Pad the patch data along specified dimensions."""
        return dascore.proc.basic.Pad(
            mode=mode,
            constant_values=constant_values,
            expand_coords=expand_coords,
            samples=samples,
            **kwargs,
        ).run(self)

    def roll(self, samples: bool = False, update_coord: bool = False, **kwargs) -> Self:
        """Roll the data and optionally the coordinates along a dimension."""
        return dascore.proc.basic.Roll(
            samples=samples, update_coord=update_coord, **kwargs
        ).run(self)

    def where(self, cond: ArrayLike | Patch, other: Any | Patch = np.nan) -> Self:
        """Return elements from patch where condition is True, else fill with other."""
        return dascore.proc.basic.Where(cond=cond, other=other).run(self)

    def flip(self, *dims, flip_coords: bool = True) -> Self:
        """Flip data and optionally coordinates along dimensions."""
        return dascore.proc.basic.Flip(dims=dims, flip_coords=flip_coords).run(self)

    def align_to_coord(
        self,
        mode: Literal["full", "valid", "same"] = "same",
        samples: bool = False,
        reverse: bool = False,
        fill_value: float = np.nan,
        **kwargs,
    ) -> Self:
        """Align (shift) patch dim(s) based on values in a non-dimension coordinate."""
        return dascore.proc.AlignToCoord(
            mode=mode,
            samples=samples,
            reverse=reverse,
            fill_value=fill_value,
            **kwargs,
        ).run(self)

    def interpolate(self, kind: str | int = "linear", **kwargs) -> Self:
        """Set coordinates of patch along a dimension using interpolation."""
        return dascore.proc.Interpolate(kind=kind, **kwargs).run(self)

    def abs(self) -> Self:
        """Return a patch with the absolute value of its data."""
        return dascore.proc.basic.Abs().run(self)

    def conj(self) -> Self:
        """Return a patch with the complex conjugate of its data."""
        return dascore.proc.basic.Conj().run(self)

    def real(self) -> Self:
        """Return a patch with the real part of its data."""
        return dascore.proc.basic.Real().run(self)

    def imag(self) -> Self:
        """Return a patch with the imaginary part of its data."""
        return dascore.proc.basic.Imag().run(self)

    def demean(self, dim: str = "time") -> Self:
        """Remove the mean along a dimension."""
        return dascore.proc.basic.Demean(dim=dim).run(self)

    def normalize(
        self,
        dim: str,
        norm: str = "l2",
        window: Any | None = None,
        samples: bool = False,
    ) -> Self:
        """Normalize a patch along a specified dimension."""
        return dascore.proc.basic.Normalize(
            dim=dim, norm=norm, window=window, samples=samples
        ).run(self)

    def standardize(self, dim: str) -> Self:
        """Standardize a patch along a dimension."""
        return dascore.proc.basic.Standardize(dim=dim).run(self)

    def adaptive_spectral_filter(
        self,
        /,
        *,
        overlap: Any = None,
        exponent: float = 0.8,
        normalize_power: bool = False,
        samples: bool = False,
        engine: str = "auto",
        **kwargs,
    ) -> Self:
        """Apply an adaptive spectral filter to the patch."""
        return AdaptiveSpectralFilter(
            overlap=overlap,
            exponent=exponent,
            normalize_power=normalize_power,
            samples=samples,
            engine=engine,
            **kwargs,
        ).run(self)

    def window(
        self,
        /,
        *,
        overlap: Any = None,
        step: Any = None,
        samples: bool = False,
        taper: Any = None,
        analysis: Any = None,
        ends: str = "pad",
        align: str = "center",
        fill: Any = None,
        **kwargs,
    ) -> PatchWindow:
        """
        Declare windows over the patch, to work in or to reduce.

        Nothing is computed. A call on what this returns is one operation,
        and gives back a patch:

        - a patch operation, such as ``window(time=10).detrend("time")``,
          runs in each window and the windows are blended back;
        - [`apply`](`dascore.proc.window.PatchWindow.apply`) does the same
          with any function, or stacks the windows instead;
        - a reduction, such as ``mean``, gives one value for each window.

        See [`PatchWindow`](`dascore.proc.window.PatchWindow`).

        Parameters
        ----------
        overlap
            How far each window reaches into the next, in coordinate units
            or, with `samples`, in samples; a percent is a fraction of the
            window; a mapping gives each dimension its own.
        step
            How far each window advances, given instead of `overlap`.
        samples
            If True, windows, overlaps and steps are sample counts.
        taper
            For windows which are blended: the shape of the ramps
            neighbouring windows are blended under -- any name
            `dascore.utils.signal.get_window` knows. Hann when not given;
            ``"triang"`` blends linearly. The ramps are made complementary,
            so windows left unchanged blend back to the input exactly. Not
            applied in ``"stack"`` mode, where `Patch.reassemble` takes the
            taper instead.
        analysis
            For windows which are blended: a window each one is multiplied
            by before the operation or function sees it -- any name,
            ``(name, parameter)`` tuple, or one-dimensional array
            `get_window` knows, applied along every windowed dimension, or
            a list with one per windowed dimension in the patch's dimension
            order. The windows are then blended
            back under its dual, so the blend is still exact. Exclusive
            with `taper`.
        ends
            For a reduction: what becomes of a window which reaches past
            either end of the data. ``"pad"`` keeps it, with a value of
            NaN unless a `fill` is given; ``"drop"`` leaves it out;
            ``"partial"`` keeps it, reduced over the samples it has, under
            the label the whole window would have.
        align
            For a reduction: which sample of a window labels it:
            ``"center"``, the middle one (the later of two for an even
            window); ``"right"``, the last; ``"left"``, the first.
            ``"middle"`` places windows as ``"left"`` does and labels each
            halfway between its first and last sample, between two samples
            for an even window.
        fill
            The value a window holds where it reaches beyond the data. For
            windows which are blended, zero when not given. For a
            reduction, giving one has the incomplete windows computed over
            data filled out with it, rather than left as NaN.
        **kwargs
            The dimensions to window and the window along each, such as
            ``time=0.5`` (seconds) or ``time=64, distance=16, samples=True``.
            A dimension named as one of the options above cannot be given.

        Examples
        --------
        >>> import numpy as np
        >>> import dascore as dc
        >>> from dascore.units import percent
        >>> patch = dc.get_example_patch()
        >>>
        >>> # A moving average over half a second, shaped like the patch.
        >>> smooth = patch.window(time=0.5).mean()
        >>>
        >>> # One mean each quarter second, labelled where each window ends.
        >>> means = patch.window(time=0.5, step=0.25, align="right").mean()
        >>>
        >>> # Means of pairs of channels, each labelled between its two.
        >>> pairs = patch.window(distance=2, step=2, samples=True, align="middle")
        >>> stacked = pairs.mean()
        >>>
        >>> # Windows overlapping by a quarter, blended linearly.
        >>> window = patch.window(time=0.5, overlap=25 * percent, taper="triang")
        >>> out = window.apply(lambda tiles: tiles - tiles.mean(axis=-1, keepdims=True))
        >>>
        >>> # A trend taken out of each second, not out of the whole patch.
        >>> local = patch.window(time=1).detrend("time")

        Notes
        -----
        - A window chosen here changes the result: the mean of each window
          is not the mean of the patch, and an operation run in each window
          and blended is not that operation run on the patch.
        - One plan is worked out for the operation, from the first window,
          and run in every window. A patch operation can therefore run in a
          window only if it acts relative to its window, which its class
          states (see [`Windowed`](`dascore.proc.window.Windowed`)); it
          must also be written as a
          [`PatchProcessor`](`dascore.core.processor.PatchProcessor`), give
          back a window with the same coordinates, or every n-th sample
          of them along a windowed dimension, take no other patch, and not
          settle its result from the data it computed, and the window must
          fit inside its dimension. Anything else is refused before any
          data are touched; a function given to `apply` has no such limits.
        - An operation may keep every n-th sample of a windowed dimension,
          as ``decimate`` and ``fbe`` with a ``step`` do, when the windows
          advance by a multiple of n samples; the result is n times
          shorter. What an operation leaves empty at the start of each
          window, as ``fbe`` and ``stalta`` do until a whole rolling
          window is behind a sample, is discarded and the rest blended, so
          the windows must overlap by at least as much; the first samples
          of the patch stay empty, as they are without a window.
        - For a patch operation, data on an array backend other than NumPy
          stay where they are: a dask array is computed a piece at a time
          when it is asked for, and on any other the windows are run and
          blended there, unless the operation has no implementation for
          it, when it is converted through NumPy as it is outside a window.
          `apply` gives back NumPy data, and a reduction converts through
          NumPy.
        - On a lazy patch an operation in a window needs only the windows
          a chunk overlaps, so a windowed dimension is computed in pieces
          even where the operation alone would need it whole. `apply` and
          the reductions do not run on a lazy patch yet.
        """
        return PatchWindow(
            self,
            kwargs,
            overlap=overlap,
            step=step,
            samples=samples,
            blend_taper=taper,
            analysis=analysis,
            ends=ends,
            align=align,
            fill=fill,
        )

    def impulse_window(
        self, /, *, on_unsettled: Literal["raise", "whole"] = "raise", **kwargs
    ) -> PatchImpulseWindow:
        """
        Return the patch, to run a linear operation in pieces cut by its reach.

        A recursive filter reaches across a whole axis in principle and a
        short distance in practice: its response to one sample decays. An
        operation called on what this returns measures that distance from
        its response to an impulse and, on a lazy or dask patch, computes
        a chunk at a time, each read with that much around it, which is
        then discarded. The result differs from the operation's own by at
        most about the tolerance, where the operation alone would need its
        axis whole.

        Parameters
        ----------
        on_unsettled
            What to do when the response along a dimension does not fall
            under its tolerance within the longest probe: ``"raise"``, the
            default, or ``"whole"``, which needs that dimension whole.
        **kwargs
            A tolerance for each dimension the operation reaches along: the
            fraction of the summed absolute response to an impulse which
            may lie beyond the reach, such as ``time=1e-6``.

        Examples
        --------
        >>> import dascore as dc
        >>> patch = dc.get_example_patch()
        >>> out = patch.impulse_window(time=1e-6).pass_filter(time=(1, 20))
        >>> assert out.equals(patch.pass_filter(time=(1, 20)))

        Notes
        -----
        - Only an operation which is linear and acts the same at every
          position can be run so, which its class says by `linear` and
          `position_free`: `pass_filter` and `notch_filter`.
        - A NaN or infinity in data cut along an axis the operation reaches
          is refused when that chunk is computed: a recursive filter carries
          it to the end of the axis, which no finite reach can.
        - Data in memory are computed whole, exactly as the operation
          alone computes them: in memory nothing is gained by cutting.
        - The measurement depends on the operation's plan alone, and is
          kept for it.
        """
        return PatchImpulseWindow(self, kwargs, on_unsettled=on_unsettled)

    def pow_coord(self, relative: bool = True, **kwargs) -> Self:
        """Scale the data by coordinate values raised to a power."""
        return dascore.proc.PowCoord(relative=relative, **kwargs).run(self)

    def taper(self, window_type: str | tuple = "hann", **kwargs) -> Self:
        """Taper the ends of the signal."""
        return dascore.proc.Taper(window_type=window_type, **kwargs).run(self)

    def taper_range(
        self,
        window_type: str | tuple = "hann",
        invert=False,
        relative=False,
        samples=False,
        **kwargs,
    ) -> Self:
        """Taper a range inside the patch."""
        return dascore.proc.TaperRange(
            window_type=window_type,
            invert=invert,
            relative=relative,
            samples=samples,
            **kwargs,
        ).run(self)

    def line_mute(
        self, *, smooth=None, invert: bool = False, relative: bool = True, **kwargs
    ) -> Self:
        """Mute (zero out) data in a region specified by one or more lines."""
        return dascore.proc.LineMute(
            smooth=smooth, invert=invert, relative=relative, **kwargs
        ).run(self)

    def slope_mute(
        self,
        slopes: tuple[float, float] | np.ndarray,
        *,
        dims: tuple[str, str] = ("distance", "time"),
        smooth: float | None = None,
        invert: bool = False,
    ) -> Self:
        """Apply a mute between specified slopes (eg velocities)."""
        return dascore.proc.SlopeMute(
            slopes=slopes, dims=dims, smooth=smooth, invert=invert
        ).run(self)

    rolling = dascore.proc.rolling

    def whiten(
        self,
        smooth_size: float | None = None,
        water_level: float | None = None,
        **kwargs,
    ) -> Self:
        """Spectral whitening of a signal."""
        return dascore.proc.Whiten(
            smooth_size=smooth_size, water_level=water_level, **kwargs
        ).run(self)

    # --- Patch aggregations shortcuts.
    def aggregate(
        self,
        dim: str | Sequence[str] | None = None,
        method: str | Callable = "mean",
        dim_reduce: str | Callable = "empty",
    ) -> Self:
        """Aggregate values along one or more dimensions."""
        return dascore.proc.agg.Aggregate(
            dim=dim, method=method, dim_reduce=dim_reduce
        ).run(self)

    def min(
        self,
        dim: str | Sequence[str] | None = None,
        dim_reduce: str | Callable = "empty",
    ) -> Self:
        """Calculate the minimum along one or more dimensions."""
        return dascore.proc.agg.Min(dim=dim, dim_reduce=dim_reduce).run(self)

    def max(
        self,
        dim: str | Sequence[str] | None = None,
        dim_reduce: str | Callable = "empty",
    ) -> Self:
        """Calculate the maximum along one or more dimensions."""
        return dascore.proc.agg.Max(dim=dim, dim_reduce=dim_reduce).run(self)

    def mean(
        self,
        dim: str | Sequence[str] | None = None,
        dim_reduce: str | Callable = "empty",
    ) -> Self:
        """Calculate the mean along one or more dimensions."""
        return dascore.proc.agg.Mean(dim=dim, dim_reduce=dim_reduce).run(self)

    def median(
        self,
        dim: str | Sequence[str] | None = None,
        dim_reduce: str | Callable = "empty",
    ) -> Self:
        """Calculate the median along one or more dimensions."""
        return dascore.proc.agg.Median(dim=dim, dim_reduce=dim_reduce).run(self)

    def std(
        self,
        dim: str | Sequence[str] | None = None,
        dim_reduce: str | Callable = "empty",
    ) -> Self:
        """Calculate the standard deviation along one or more dimensions."""
        return dascore.proc.agg.Std(dim=dim, dim_reduce=dim_reduce).run(self)

    def sum(
        self,
        dim: str | Sequence[str] | None = None,
        dim_reduce: str | Callable = "empty",
    ) -> Self:
        """Sum the values along one or more dimensions."""
        return dascore.proc.agg.Sum(dim=dim, dim_reduce=dim_reduce).run(self)

    def any(
        self,
        dim: str | Sequence[str] | None = None,
        dim_reduce: str | Callable = "empty",
    ) -> Self:
        """Perform boolean any along one or more dimensions."""
        return dascore.proc.agg.AnyTrue(dim=dim, dim_reduce=dim_reduce).run(self)

    def all(
        self,
        dim: str | Sequence[str] | None = None,
        dim_reduce: str | Callable = "empty",
    ) -> Self:
        """Perform boolean all along one or more dimensions."""
        return dascore.proc.agg.AllTrue(dim=dim, dim_reduce=dim_reduce).run(self)

    def first(
        self,
        dim: str | Sequence[str] | None = None,
        dim_reduce: str | Callable = "empty",
    ) -> Self:
        """Get the first value along one or more dimensions."""
        return dascore.proc.agg.First(dim=dim, dim_reduce=dim_reduce).run(self)

    def last(
        self,
        dim: str | Sequence[str] | None = None,
        dim_reduce: str | Callable = "empty",
    ) -> Self:
        """Get the last value along one or more dimensions."""
        return dascore.proc.agg.Last(dim=dim, dim_reduce=dim_reduce).run(self)

    def idxmax(self, dim: str, dim_reduce: str | Callable = "empty") -> Self:
        """Return the coordinate value where the data are largest."""
        return dascore.proc.agg.Idxmax(dim=dim, dim_reduce=dim_reduce).run(self)

    def idxmin(self, dim: str, dim_reduce: str | Callable = "empty") -> Self:
        """Return the coordinate value where the data are smallest."""
        return dascore.proc.agg.Idxmin(dim=dim, dim_reduce=dim_reduce).run(self)

    # --- Universal functions
    add = PatchUFunc(np.add)
    subtract = PatchUFunc(np.subtract)
    multiply = PatchUFunc(np.multiply)
    divide = PatchUFunc(np.divide)
    exp = PatchUFunc(np.exp)
    log = PatchUFunc(np.log)
    log10 = PatchUFunc(np.log10)
    log2 = PatchUFunc(np.log2)
    is_finite = PatchUFunc(np.isfinite)
    isnan = PatchUFunc(np.isnan)
    isinf = PatchUFunc(np.isinf)
    maximum = PatchUFunc(np.maximum)
    minimum = PatchUFunc(np.minimum)

    # --- transformation functions
    def differentiate(
        self, dim: str | Sequence[str] | None, order: int = 2, step: int = 1
    ) -> Self:
        """Calculate the first derivative along dimension(s)."""
        return transform.Differentiate(dim=dim, order=order, step=step).run(self)

    def dft(
        self,
        dim: str | Sequence[str] | None,
        *,
        real: str | bool | None = None,
        pad: bool = True,
        output: Literal["FFT", "PSD", "PS", "AS"] = "FFT",
        db: bool = False,
    ) -> Self:
        """Perform the discrete Fourier transform (dft) on specified dimension(s)."""
        return transform.Dft(dim=dim, real=real, pad=pad, output=output, db=db).run(
            self
        )

    def fbe(
        self, window: float, step: float | None = None, db: bool = True, **kwargs
    ) -> Self:
        """Compute the rolling Frequency Band Energy in a window."""
        return transform.Fbe(window=window, step=step, db=db, **kwargs).run(self)

    def idft(self, dim: str | Sequence[str] | None = None) -> Self:
        """Perform the inverse discrete Fourier transform on specified dimension(s)."""
        return transform.Idft(dim=dim).run(self)

    def stft(
        self,
        taper_window: str | np.ndarray | tuple[str | Any, ...] = "hann",
        overlap: Quantity | int | None = transform.fourier._HALF_OVERLAP,
        samples: bool = False,
        detrend: bool = False,
        nfft: int | Quantity | np.timedelta64 | Mapping[str, Any] | None = None,
        **kwargs,
    ) -> Self:
        """Perform a short-time fourier transform."""
        return transform.Stft(
            taper_window=taper_window,
            overlap=overlap,
            samples=samples,
            detrend=detrend,
            nfft=nfft,
            **kwargs,
        ).run(self)

    def istft(self) -> Self:
        """Invert a short-time fourier transform."""
        return transform.Istft().run(self)

    def integrate(
        self, dim: Sequence[str] | str | None, definite: bool = False
    ) -> Self:
        """Integrate along dimension(s) using the trapezoidal rule."""
        return transform.Integrate(dim=dim, definite=definite).run(self)

    def stalta(self, *, samples: bool = False, **kwargs) -> Self:
        """Compute the STA/LTA ratio along a patch dimension."""
        return transform.Stalta(samples=samples, **kwargs).run(self)

    def kurtosis(self, samples: bool = False, recursive: bool = True, **kwargs) -> Self:
        """Compute windowed or recursive kurtosis along a dimension."""
        return transform.Kurtosis(samples=samples, recursive=recursive, **kwargs).run(
            self
        )

    def velocity_to_strain_rate(self, step_multiple: int = 2, order: int = 2) -> Self:
        """Convert velocity DAS data to strain rate using central differences."""
        return transform.VelocityToStrainRate(
            step_multiple=step_multiple, order=order
        ).run(self)

    def velocity_to_strain_rate_edgeless(self, step_multiple: int = 1) -> Self:
        """Estimate strain rate using staggered central differences."""
        return transform.VelocityToStrainRateEdgeless(step_multiple=step_multiple).run(
            self
        )

    def dispersion_phase_shift(
        self,
        phase_velocities: Sequence[float],
        approx_resolution: float | None = None,
        approx_freq: tuple[float, float] | None = None,
        time_dim: str | None = None,
        distance_dim: str = "distance",
        source_distance: float | Quantity | None = None,
        normalize: Literal["phase"] | None = "phase",
    ) -> Self:
        """Compute dispersion images using the phase-shift method."""
        return transform.DispersionPhaseShift(
            phase_velocities=phase_velocities,
            approx_resolution=approx_resolution,
            approx_freq=approx_freq,
            time_dim=time_dim,
            distance_dim=distance_dim,
            source_distance=source_distance,
            normalize=normalize,
        ).run(self)

    def tau_p(self, velocities: NDArray[np.floating]) -> Self:
        """Compute linear tau-p transform."""
        return transform.TauP(velocities=velocities).run(self)

    def hilbert(self, dim: str) -> Self:
        """Return the analytic signal along a dimension."""
        return transform.Hilbert(dim=dim).run(self)

    def envelope(self, dim: str) -> Self:
        """Return the magnitude of the analytic signal."""
        return transform.Envelope(dim=dim).run(self)

    def phase_weighted_stack(
        self,
        stack_dim: str,
        transform_dim: str | None = None,
        power: float = 2.0,
        dim_reduce: str | Callable = "empty",
    ) -> Self:
        """Stack weighted by phase coherence to enhance coherent signals."""
        return transform.PhaseWeightedStack(
            stack_dim=stack_dim,
            transform_dim=transform_dim,
            power=power,
            dim_reduce=dim_reduce,
        ).run(self)

    def median_frequency(
        self,
        dim: str | None = None,
        fmin: float | None = None,
        fmax: float | None = None,
        spectral_format: SpectralFormat = "auto",
        negative_frequencies: NegativeFrequencies = "auto",
    ) -> Self:
        """Compute the median frequency of a Fourier-domain patch."""
        return transform.MedianFrequency(
            dim=dim,
            fmin=fmin,
            fmax=fmax,
            spectral_format=spectral_format,
            negative_frequencies=negative_frequencies,
        ).run(self)

    def spectral_centroid(
        self,
        dim: str | None = None,
        fmin: float | None = None,
        fmax: float | None = None,
        spectral_format: SpectralFormat = "auto",
        negative_frequencies: NegativeFrequencies = "auto",
    ) -> Self:
        """Compute the spectral centroid of a Fourier-domain patch."""
        return transform.SpectralCentroid(
            dim=dim,
            fmin=fmin,
            fmax=fmax,
            spectral_format=spectral_format,
            negative_frequencies=negative_frequencies,
        ).run(self)

    def spectral_peak_frequency(
        self,
        dim: str | None = None,
        fmin: float | None = None,
        fmax: float | None = None,
        spectral_format: SpectralFormat = "auto",
        negative_frequencies: NegativeFrequencies = "auto",
    ) -> Self:
        """Compute the peak frequency of a Fourier-domain patch."""
        return transform.SpectralPeakFrequency(
            dim=dim,
            fmin=fmin,
            fmax=fmax,
            spectral_format=spectral_format,
            negative_frequencies=negative_frequencies,
        ).run(self)

    def spectral_peak_amplitude(
        self,
        dim: str | None = None,
        fmin: float | None = None,
        fmax: float | None = None,
        spectral_format: SpectralFormat = "auto",
        negative_frequencies: NegativeFrequencies = "auto",
    ) -> Self:
        """Compute the peak spectral amplitude of a Fourier-domain patch."""
        return transform.SpectralPeakAmplitude(
            dim=dim,
            fmin=fmin,
            fmax=fmax,
            spectral_format=spectral_format,
            negative_frequencies=negative_frequencies,
        ).run(self)

    def spectral_entropy(
        self,
        dim: str | None = None,
        fmin: float | None = None,
        fmax: float | None = None,
        normalize: bool = True,
        spectral_format: SpectralFormat = "auto",
        negative_frequencies: NegativeFrequencies = "auto",
    ) -> Self:
        """Compute spectral entropy from a Fourier-domain patch."""
        return transform.SpectralEntropy(
            dim=dim,
            fmin=fmin,
            fmax=fmax,
            normalize=normalize,
            spectral_format=spectral_format,
            negative_frequencies=negative_frequencies,
        ).run(self)

    def spectral_kurtosis(
        self,
        dim: str | None = None,
        fmin: float | None = None,
        fmax: float | None = None,
        spectral_format: SpectralFormat = "auto",
        negative_frequencies: NegativeFrequencies = "auto",
    ) -> Self:
        """Compute spectral kurtosis from a Fourier-domain patch."""
        return transform.SpectralKurtosis(
            dim=dim,
            fmin=fmin,
            fmax=fmax,
            spectral_format=spectral_format,
            negative_frequencies=negative_frequencies,
        ).run(self)

    def spectral_flatness(
        self,
        dim: str | None = None,
        fmin: float | None = None,
        fmax: float | None = None,
        spectral_format: SpectralFormat = "auto",
        negative_frequencies: NegativeFrequencies = "auto",
    ) -> Self:
        """Compute spectral flatness from a Fourier-domain patch."""
        return transform.SpectralFlatness(
            dim=dim,
            fmin=fmin,
            fmax=fmax,
            spectral_format=spectral_format,
            negative_frequencies=negative_frequencies,
        ).run(self)


# Both classes list their operations by hand, and this is what refuses a
# listing which is missing or on the wrong class. Deferred to here because
# the classes are created while this module is still importing.
check_patch_listings(Patch, PatchMeta)

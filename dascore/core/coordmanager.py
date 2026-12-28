"""
Module for managing coordinates.

The coordmanager is a simple class for tracking multidimensional coordinates
and labels of ndarrays. Various methods exist for trimming, sorting, and
filtering the managed arrays based on coordinates.

# Initializing CoordinateManagers

Coordinate managers are initialized using the
[get_coord_manager](`dascore.core.coordmanager.get_coord_manager`) function. They take
a combination of coordinate dictionaries, dimensions, and attributes. They can
also be extracted from example patches.

```{python}
import dascore as dc
from rich import print

patch = dc.get_example_patch()
data = patch.data
cm = patch.coords
print(cm)
```

```{python}
import numpy as np
# Get the coordinate object
time = cm["time"]

# Filter data array
# this gets a new coord manager and a view of the trimmed data.
_sorted_time = np.sort(time.values)
t1 = _sorted_time[5]
t2 = _sorted_time[-5]
new_cm, new_data = cm.select(time=(t1, t2), array=data)
print(f"Old data shape: {data.shape}")
print(f"New data shape: {new_data.shape}")
print(new_cm)
```
"""

from __future__ import annotations

import warnings
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from itertools import zip_longest
from math import prod
from pathlib import Path
from types import EllipsisType
from typing import Annotated, Any, Self, cast

import numpy as np
from pydantic import field_validator, model_validator
from rich.text import Text

from dascore.compat import is_array
from dascore.constants import dascore_styles, select_values_description
from dascore.core.coords import (
    BaseCoord,
    BaseNumericCoord,
    CoordSummary,
    Labels,
    NumericCoord,
    _CoordModel,
    get_coord,
)
from dascore.core.interfaces import BaseCoordManager
from dascore.core.provider import provided
from dascore.exceptions import (
    CoordDataError,
    CoordError,
    CoordSortError,
    ParameterError,
    PatchBroadcastError,
)
from dascore.models import (
    ArrayLike,
    DascoreBaseModel,
    frozen_dict_serializer,
    frozen_dict_validator,
)
from dascore.units import percent
from dascore.utils._display import (
    RichRepr,
    Row,
    Section,
    Table,
    render_text,
)
from dascore.utils.docs import compose_docstring
from dascore.utils.indexing import compose_indexers, get_indexers, positional_indexer
from dascore.utils.mapping import FrozenDict
from dascore.utils.misc import (
    _apply_union_indexers,
    _matches_prefix_suffix,
    broadcast_for_index,
    cached_method,
    iterate,
)
from dascore.warnings import DASCoreWarning

MaybeArray = ArrayLike | np.ndarray | None

# What a coord map may hold, kept identical to the Patch constructor's coords.
# The value stays Any on purpose: get_coord_manager also accepts an int or a
# Quantity (a partial coord), a mapping of start/stop/step, and a
# (dimension, data) tuple, and every union narrow enough to be worth writing
# rejected one of those first-party forms. Mapping rather than dict so a
# caller's narrower value type still matches.
CoordManagerInput = Mapping[str, Any]


def _ensure_1d_coord(coord, coord_name: str):
    """Ensure multi-dims are not used."""
    if not len(coord.shape) == 1:
        msg = (
            "Only 1 dimensional coordinates can be used for selection; "
            f"{coord_name} has {len(coord.shape)} dimensions. Use a mask "
            f"instead, such as patch.where(cond) with cond built from "
            f"patch.get_array({coord_name!r})."
        )
        raise CoordError(msg)


def _warn_dropped(dim: str, names, action: str) -> None:
    """Warn, from the caller's line, that riders of a dimension were dropped."""
    msg = f"{action} dimension {dim!r} dropped associated coordinates: "
    msg += f"{', '.join(sorted(names))}."
    # Point the warning at the first frame outside dascore; a fixed
    # stacklevel breaks as the processor call depth varies.
    prefix = str(Path(__file__).parent.parent)
    warnings.warn(msg, DASCoreWarning, skip_file_prefixes=(prefix,))


def _cell_edge_names(dim, coord_map):
    """Return the reserved names only when both cell edges are attached."""
    names = (f"{dim}_start", f"{dim}_stop")
    return names if all(name in coord_map for name in names) else ()


def _validate_cell_edges(dim, coord_map, dim_map):
    """Validate explicit cell bounds against their dimensional labels."""
    names = _cell_edge_names(dim, coord_map)
    if not names:
        return
    label = coord_map[dim]
    for name in names:
        edge = coord_map[name]
        if edge.ndim != 1 or dim_map[name] != (dim,):
            raise CoordError(
                f"Cell edges for {dim!r} must be 1-D and associated with {dim!r}."
            )
        if edge.shape != label.shape:
            raise CoordError(
                f"Cell edges for {dim!r} must have the same length as the dimension."
            )
        if edge.units != label.units:
            raise CoordError(f"Cell edges for {dim!r} must have the dimension's units.")
        if len(label) > 1 and not (
            (label.sorted and edge.sorted)
            or (label.reverse_sorted and edge.reverse_sorted)
        ):
            raise CoordError(
                f"Cell edges for {dim!r} must be monotone in the same direction "
                "as the labels."
            )
    start, stop = (coord_map[name].values for name in names)
    if not np.all(start <= label.values):
        raise CoordError(f"Cell edges for {dim!r} must satisfy start <= label.")
    if not np.all(label.values < stop):
        raise CoordError(f"Cell edges for {dim!r} must satisfy label < stop.")


def _translation_delta(old, new):
    """Return a label translation, allowing only floating arithmetic roundoff."""
    if old.shape != new.shape or not old.size or new.units not in (None, old.units):
        return None
    old_kind, new_kind = old.dtype.kind, new.dtype.kind
    numeric = old_kind in "iuf" and new_kind in "iuf"
    temporal = old_kind in "mM" and new_kind == old_kind
    if not (numeric or temporal):
        return None
    if numeric:
        delta = new.values[0].item() - old.values[0].item()
        values = old.values.astype(object) if old_kind in "iu" else old.values
    else:
        delta, values = new.values[0] - old.values[0], old.values
    shifted = values + delta
    same = np.array_equal(new.values, shifted)
    if numeric and "f" in (old_kind, new_kind):
        dtype = np.result_type(old.dtype, new.dtype)
        # Canonicalizing the translated array may round once more than
        # adding the offset to the original labels. This is a machine-
        # precision bound, not the coordinate fitter's grid tolerance.
        tolerance = 4 * np.finfo(dtype).eps * (np.abs(old.values) + abs(delta))
        same = np.all(np.abs(new.values - shifted) <= tolerance)
    return delta if same else None


def _shift_cell_edge(edge, delta):
    """Translate an edge, promoting integer values when its dtype cannot fit."""
    if edge.dtype.kind in "iu":
        limits = np.iinfo(edge.dtype)
        in_range = (
            limits.min <= int(edge.min()) + delta
            and int(edge.max()) + delta <= limits.max
        )
        if edge.evenly_sampled and delta == int(delta) and in_range:
            return edge._shifted(int(delta))
        values = np.asarray([value.item() + delta for value in edge.values])
        return get_coord(data=values, units=edge.units)
    return edge.update(min=edge.min() + delta)


def _cut_mask(value, name, size, kept):
    """
    Return the values of a boolean mask on the samples other selectors kept.

    A mask is as long as its coordinate was before any selection. Anything but a
    mask is returned as it is.
    """
    if not is_array(value) or value.dtype.kind != "b":
        return value
    if value.shape != (size,):
        raise IndexError(
            f"Boolean mask for coordinate {name!r} has shape {value.shape}, "
            f"expected {(size,)}."
        )
    return value[kept]


def _in_percent(value):
    """Return True if a range has a bound in percent, so relative to its coordinate."""
    if isinstance(value, slice):
        value = (value.start, value.stop)
    bounds = value if isinstance(value, tuple | list) else ()
    return any(getattr(bound, "units", None) == percent for bound in bounds)


def _resolve_selection(
    cm, kwargs, sizes, kept, samples=False, relative=False, operation="select"
):
    """
    Resolve DASCore queries using the existing coordinate selection methods.

    `sizes` are the lengths of the dimensions before any selection, and `kept`
    the positions along them which earlier queries left.
    """
    reductions, selected = {}, {}
    for name, value in kwargs.items():
        coord = cm.coord_map[name]
        dims = cm.dim_map[name]
        _ensure_1d_coord(coord, name)
        if operation == "select" and not samples:
            dim = dims[0] if dims else None
            size = sizes.get(dim, len(coord))
            value = _cut_mask(value, name, size, kept.get(dim, slice(None)))
        new_coord, indexer = getattr(coord, operation)(
            value, relative=relative, samples=samples
        )
        selected[name] = (dims, new_coord)
        if dims:
            reductions[dims[0]] = indexer
    # Preserve the canonicalization performed by select/order's former update.
    coord_map, _, _ = _get_coord_dim_map(selected, cm.dims)
    return coord_map, reductions


# Fields a table lines up on the right, where a reader compares them
# down the column. Not all of them read as numbers -- a shape is a
# tuple and a time is an instant -- but all of them are read by their
# last characters rather than their first.
_COORD_NUMERIC = frozenset({"min", "max", "step", "shape"})


class CoordManager(RichRepr, DascoreBaseModel, BaseCoordManager):
    """
    Class for managing coordinates.

    Attributes
    ----------
    dims
        A tuple of dimension names.
    coord_map
        A mapping of {coord_name: Coord}
    dim_map
        A mapping of {coord_name: (dimensions, ...)}
    """

    dims: tuple[str, ...]
    # Distinguish scalar data from the legacy dimensionless empty placeholder.
    scalar: bool = False
    coord_map: Annotated[
        FrozenDict[str, BaseCoord],
        frozen_dict_validator,
        frozen_dict_serializer,
    ]
    dim_map: Annotated[
        FrozenDict[str, tuple[str, ...]],
        frozen_dict_validator,
        frozen_dict_serializer,
    ]

    @model_validator(mode="before")
    @classmethod
    def _validate_coords(cls, values):
        """Validate the coordinates and dimensions."""
        coord_map, dim_map = values["coord_map"], values["dim_map"]
        dims = values["dims"]
        if dims:
            values["scalar"] = False
        try:
            dim_shapes = {dim: coord_map[dim].shape for dim in dims}
        except KeyError:
            missing = set(dims) - set(coord_map)
            msg = f"All dimensions must have coordinates, {missing} are missing."
            raise CoordError(msg)
        for dim in dims:
            _validate_cell_edges(dim, coord_map, dim_map)
        # ensure non-dimensional coordinates have the same length as
        # corresponding coordinates.
        for name, coord_dims in dim_map.items():
            expected_shape = tuple(dim_shapes[x][0] for x in coord_dims)
            shape = coord_map[name].shape
            if tuple(expected_shape) == shape or not expected_shape:
                continue
            msg = (
                f"coordinate: {name} has a shape of {shape} which does not "
                f"match the dimension(s) of {coord_dims} which have a shape "
                f"of {expected_shape}"
            )
            raise CoordError(msg)
        # Ensure dimensional coordinates are associated as such
        for dim in dims:
            assert dim_map[dim] == (dim,), f"Incorrect dim association on {dim}"

        return values

    @field_validator("coord_map", "dim_map")
    @classmethod
    def _convert_to_frozen_dicts(cls, v):
        """Ensure mapping fields are immutable."""
        return FrozenDict(v)

    def __getitem__(self, item) -> BaseCoord:
        """Return a coordinate by name."""
        return self.get_coord(item)

    def __getattr__(self, item) -> BaseCoord:
        try:
            # pydantic defines BaseModel.__getattr__ only at runtime so
            # checkers still flag misspelled fields.
            return super().__getattr__(item)  # ty: ignore[unresolved-attribute]
        except AttributeError:
            # unlike get item, get attr returns the base coordinate.
            try:
                return self.get_coord(item)
            except CoordError as e:
                raise AttributeError(e.args[0])

    def __iter__(self):
        yield from self.coord_map.items()

    def __contains__(self, key):
        return key in self.coord_map

    def update(self, /, **kwargs) -> Self:
        """
        Update the coordinates, return a new Coordinate Manager.

        Input values can be of the same form as initialization.
        To drop coordinates, simply pass {coord_name: None}

        Examples
        --------
        >>> import dascore as dc
        >>> import numpy as np
        >>> patch = dc.get_example_patch()
        >>> coords = patch.coords
        >>>
        >>> # Update time coordinate
        >>> new_time = np.arange(len(coords.get_array('time')))
        >>> new_coords = coords.update(time=new_time)
        >>> assert 'time' in new_coords
        """

        def _get_dim_change_drop(coord_map, dim_map):
            """
            Determine which coords must be dropped because their corresponding
            dimension size changed.
            """
            out = []
            for i, _v in coord_map.items():
                if i not in self.dims:
                    continue
                assert len(dim_map[i]) == 1, "only dealing with 1D dimensions"
                if len(coord_map[i]) == len(self.coord_map[i]):
                    continue
                for coord_name, dims in self.dim_map.items():
                    if i in dims:
                        out.append(coord_name)
            return out

        def _warn_resized(dropped, coord_map, kwargs):
            """Say which riders of a resized dimension are lost, not replaced."""
            for dim in (x for x in self.dims if x in coord_map):
                if len(coord_map[dim]) == len(self.coord_map[dim]):
                    continue
                skip = {dim, *kwargs, *_cell_edge_names(dim, self.coord_map)}
                names = [
                    x
                    for x in dropped
                    if dim in self.dim_map[x] and x not in skip and x[0] != "_"
                ]
                if names:
                    _warn_dropped(dim, names, "Changing the length of")

        def _divide_kwargs(kwargs):
            """Divide kwargs into coords to update, drop, add, etc."""
            prefix = self.dims
            suffix = ("step", "min", "max")
            coord_updates = {
                x: kwargs.pop(x)
                for x in set(kwargs)
                if _matches_prefix_suffix(x, prefixes=prefix, suffixes=suffix)
            }
            coords_to_drop = [i for i, v in kwargs.items() if v is None]
            # convert input to coord_map/dim_map
            coords_to_add = {i: v for i, v in kwargs.items() if v is not None}
            return coord_updates, coords_to_drop, coords_to_add

        coord_updates, coord_to_drop, coord_to_add = _divide_kwargs(kwargs)
        # get coords to drop from selecting None
        coord_map, dim_map, dims = _get_coord_dim_map(coord_to_add, self.dims)
        # A replacement that only translates labels translates their cells.
        # Other replacements invalidate bounds unless the caller supplies new ones.
        for dim in set(coord_map) & set(self.dims):
            names = _cell_edge_names(dim, self.coord_map)
            if not names or any(name in kwargs for name in names):
                continue
            old, new = self.coord_map[dim], coord_map[dim]
            if (delta := _translation_delta(old, new)) is not None:
                kwargs[dim] = (dim_map[dim], new.set_units(old.units))
                for name in names:
                    edge = self.coord_map[name]
                    kwargs[name] = (
                        self.dim_map[name],
                        _shift_cell_edge(edge, delta),
                    )
                continue
            coord_to_drop.extend(names)
        # find coords to drop because their dimension changed.
        indirect_coord_drops = _get_dim_change_drop(coord_map, dim_map)
        _warn_resized(indirect_coord_drops, coord_map, kwargs)
        # drop coords then call get_coords to handle adding new ones.
        coords, _ = self.drop_coords(*(coord_to_drop + indirect_coord_drops))
        out = coords._get_dim_coord_dict()
        out.update({i: v for i, v in kwargs.items() if i not in coord_to_drop})
        # update based on keywords
        for item, value in coord_updates.items():
            coord_name, attr = item.rsplit("_", 1)
            coord_dims, coord = out[coord_name]
            new_coord = coord.update(**{attr: value})
            out[coord_name] = (coord_dims, new_coord)
            for name in _cell_edge_names(coord_name, out):
                if attr == "step":
                    out.pop(name)
                else:
                    edge_dims, edge = out[name]
                    delta = new_coord.min() - coord.min()
                    out[name] = (edge_dims, _shift_cell_edge(edge, delta))

        dims = tuple(x for x in dims if x not in coord_to_drop)
        # Cast because the factory normalizes the coord mapping in ways the
        # class constructor does not, so this cannot go through
        # self.__class__ the way drop_coords does. Exact for CoordManager
        # itself; a subclass would already lose its type here, which is a
        # limitation of the factory rather than of this annotation.
        shape = () if self.scalar and not dims else None
        return cast("Self", get_coord_manager(out, dims=dims, shape=shape))

    def _update_grid(self, *dims, **kwargs) -> Self:
        """Replace a grid, discarding bounds belonging to its input cells."""
        names = {name for dim in dims for name in _cell_edge_names(dim, self.coord_map)}
        cm, _ = self.drop_coords(*names)
        return cm.update(
            **{name: value for name, value in kwargs.items() if name not in names}
        )

    def drop_associated(self, dim: str, action: str | None) -> Self:
        """
        Drop, with a warning, the non-dimensional coordinates along a dimension.

        Use when an operation changes the dimension's samples in a way its
        associated coordinates cannot follow, leaving their values unknown;
        `action` begins the warning, eg "Resampling". None drops them
        silently, for operations which collapse the dimension. Cell edges are left
        for the grid update, which drops them without a warning, and
        private coordinates belong to the operations which made them.
        """
        edges = _cell_edge_names(dim, self.coord_map)
        names = [
            name
            for name, coord_dims in self.dim_map.items()
            if name != dim and dim in coord_dims and name not in edges
        ]
        if not names:
            return self
        public = [x for x in names if not x.startswith("_")]
        if public and action is not None:
            _warn_dropped(dim, public, action)
        return self.drop_coords(*names)[0]

    # we need this here to maintain backwards compatibility
    update_coords = update

    def sort(
        self, *coords, array: MaybeArray = None, reverse: bool = False
    ) -> tuple[Self, MaybeArray]:
        """
        Sort coordinates.

        Parameters
        ----------
        *coords
            Specify which dimensions to sort. If None, sort along dimensional
            coordinates.
        array
            The array to sort.
        reverse
            If true, sort in descending order, else ascending.

        Raises
        ------
        CoordSortError if sorting is not possible.
        """

        def _validate_coords(coords):
            """Coordinates should be one dimensional."""
            dims = [self.dim_map[x] for x in coords]
            if any(len(x) > 1 for x in dims):
                bad_coord = [y for x, y in zip(dims, coords, strict=True) if len(x) > 1]
                msg = (
                    f"cannot simultaneously sort coordinate(s) {bad_coord}"
                    f" because they are associated with more than one dimension."
                )
                raise CoordSortError(msg)
            if len(coords) == 1:  # no need to check conflict if one dim
                return
            flat_dims = [x for y in dims for x in y]
            if len(flat_dims) != len(set(flat_dims)):
                msg = f"cannot merge {coords} because they share a dimension"
                raise CoordSortError(msg)

        def _get_dimensional_sorts(coords2sort):
            """Create the indexer for each coord."""
            new_coords = dict(self.coord_map)
            indexes = []
            for name, coord in coords2sort.items():
                dim = self.dim_map[name][0]
                new_coord, indexer = coord.sort(reverse=reverse)
                new_coords[name] = new_coord
                indexes.append(self._get_indexer(self.get_axis(dim), indexer))
                # also sort related coords.
                _sort_related(name, dim, indexer, new_coords)
            return new_coords, tuple(indexes)

        def _sort_related(name, dim, indexer, new_coords):
            """Find and apply sorting to related coords."""
            related_coords = set(self.dim_to_coord_map[dim]) - {name}
            for r_coord_name in related_coords:
                coord = new_coords[r_coord_name]
                ind = self.dim_map[r_coord_name].index(dim)
                slicer = [slice(None, None) for _ in coord.shape]
                slicer[ind] = indexer
                new_coords[r_coord_name] = coord[tuple(slicer)]

        # get coords that need sorting
        attr = "reverse_sorted" if reverse else "sorted"
        coords = coords if coords else self.dims
        _validate_coords(coords)
        cmap = self.coord_map
        assert set(coords).issubset(set(cmap))
        coords2sort = {x: cmap[x] for x in coords if not getattr(cmap[x], attr)}
        # Nothing to sort; return self to avoid rebuilding an identical manager.
        if not coords2sort:
            return self, array
        new_coords, indexers = _get_dimensional_sorts(coords2sort)
        if array is not None:
            for index in indexers:
                array = array[index]
        out = self.new(coord_map=new_coords)
        assert out.shape == self.shape
        return out, array

    def snap(
        self,
        *coords,
        array: MaybeArray = None,
        reverse: bool = False,
        step=None,
        max_shift=None,
    ) -> tuple[Self, MaybeArray]:
        """
        Force the specified coordinates to be monotonic and evenly sampled.

        Coordinates are first sorted, then snapped.

        Parameters
        ----------
        *coords
            Specify which dimensions to sort. If None, sort along dimensional
            coordinates.
        array
            The array to sort/snap.
        reverse
            If true, sort in descending order, else ascending.
        step
            Place the labels on this step's grid instead of spreading them.
        max_shift
            Raise where a label would move further than this many steps.
        """
        coords = self.dims if len(coords) == 0 else coords
        cm, array = self.sort(*coords, array=array, reverse=reverse)
        # now the arrays are sorted it should be correct to snap dimensions.
        # Only collect coords whose snap actually changes them so an already
        # even manager is returned unchanged (snap returns self when even).
        updates = {}
        for coord_name in coords:
            current = cm.coord_map[coord_name]
            snapped = current.snap(step=step, max_shift=max_shift, warn=True)
            if snapped is not current:
                updates[coord_name] = snapped
        if not updates:
            return cm, array
        out = cm._update_grid(
            *(name for name in updates if name in cm.dims),
            **{name: (cm.dim_map[name], coord) for name, coord in updates.items()},
        )
        assert out.shape == self.shape
        return out, array

    def new(self, dims=None, coord_map=None, dim_map=None, **kwargs) -> Self:
        """
        Return a new coordmanager with specified attributes replaced.

        Parameters
        ----------
        dims
            A tuple of dimension strings.
        coord_map
            A mapping of {name: coord}
        dim_map
            A mapping of {coord_name:
        """
        out = self.__class__(
            dims=dims if dims is not None else self.dims,
            coord_map=coord_map if coord_map is not None else self.coord_map,
            dim_map=dim_map if dim_map is not None else self.dim_map,
            scalar=kwargs.pop("scalar", self.scalar),
            **kwargs,
        )
        return out

    def drop_coords(
        self,
        *coords: str | Iterable[str],
        array: MaybeArray = None,
    ) -> tuple[Self, MaybeArray]:
        """
        Drop one or more coordinates.

        If the coordinate is a dimension, also drop other coords that depend
        on that dimension.

        Parameters
        ----------
        *coords
            The name of the coordinate or dimension, or a sequence of them.
        array
            An array to trim along with the coordinates. Axes belonging to
            dropped coordinates are emptied (length zero) rather than
            removed, so the array keeps its dimensionality. If None, the
            returned array is also None.
        """
        dim_drop_list = []
        # iterate is applied per argument; the varargs tuple is already
        # iterable, so flattening it as a whole would leave any sequence
        # passed in as a single unhashable element.
        coords_to_drop = {x for coord in coords for x in iterate(coord)}
        # If there are either no coords to drop or this cm doesn't have them.
        if not coords_to_drop or not (set(self.coord_map) & coords_to_drop):
            return self, array
        # figure out which coords to drop are dimensional coordinates.
        for name, dims in self.dim_map.items():
            if coords_to_drop & set(dims):
                dim_drop_list.append(name)
        dims_to_drop = set(dim_drop_list)
        # combine dims and plain coordinates that should be dropped.
        total_drops = dims_to_drop | coords_to_drop
        coord_map = {i: v for i, v in self.coord_map.items() if i not in total_drops}
        dim_map = {i: v for i, v in self.dim_map.items() if i not in total_drops}
        dims = tuple(x for x in self.dims if x not in dims_to_drop)
        index = tuple(
            slice(None, None) if x not in coords_to_drop else slice(0, 0)
            for x in self.dims
        )
        new = self.__class__(
            coord_map=coord_map, dim_map=dim_map, dims=dims, scalar=self.scalar
        )
        return new, _apply_union_indexers(index, array)

    def disassociate_coord(self, *coord: str) -> Self:
        """
        Disassociate some coordinates from dimensions.

        These coordinates will no longer be associated with a dimension in
        the coord manager but can still be retrieved.
        If one of the provided names is a dimension, coordinates associated
        with that dimension are dropped unless they are also explicitly listed
        in ``coord``.

        Parameters
        ----------
        coord
            The coordinate name(s) to disassociated from their dimensions.
        """
        new = {x: (None, self.coord_map[x]) for x in coord}
        return self.drop_coords(*coord)[0].update(**new)

    def drop_disassociated_coords(self) -> tuple[Self, MaybeArray]:
        """Drop all coordinates not associated with a dimension."""
        cmap = self.coord_map
        dim_map = self.dim_map
        no_dim_coords = [x for x in cmap if dim_map[x] == ()]
        return self.drop_coords(*no_dim_coords)

    def drop_private_coords(self, array=None) -> tuple[Self, MaybeArray]:
        """Drop the coordinates, dimensions apart, whose names begin with "_"."""
        dims = set(self.dims)
        private = [x for x in self.coord_map if x.startswith("_") and x not in dims]
        return self.drop_coords(*private, array=array)

    def set_dims(self, **kwargs: str) -> Self:
        """
        Set dimension to non-dimensional coordinate.

        Parameters
        ----------
        kwargs
            A mapping indicating old_dim: new_dim where new_dim refers to
            the name of a non-dimensional coordinate.
        """
        dims = list(self.dims)
        coord_map = dict(self.coord_map)
        dim_map = dict(self.dim_map)
        for old_dim, new_dim in kwargs.items():
            if new_dim not in coord_map or old_dim not in dims:
                msg = f"{old_dim} is not a dimension or {new_dim} is not a coordinate."
                raise CoordError(msg)
            # ensure coords have the same shape
            old_coord, new_coord = coord_map[old_dim], coord_map[new_dim]
            if not old_coord.shape == new_coord.shape or len(new_coord.shape) != 1:
                msg = (
                    f"New coordinate {new_coord} with a shape of {new_coord.shape} "
                    f"does not match the shape of {old_coord} ({old_coord.shape})"
                )
                raise CoordError(msg)

            # swap out old dims
            dims[dims.index(old_dim)] = new_dim
        # now loop over dim_maps and swap out old dims with new
        old_to_new = {i: v for i, v in zip(self.dims, dims, strict=True)}
        for coord_name, coord_dims in dim_map.items():
            dim_map[coord_name] = tuple(old_to_new[x] for x in coord_dims)
        return self.__class__(
            dims=dims, coord_map=coord_map, dim_map=dim_map, scalar=self.scalar
        )

    def _get_single_dim_kwarg_list(self, kwargs):
        """Get a list of dicts where each dict uses a dimension at most once."""
        used_coords = sorted(set(self.coord_map) & set(kwargs))
        dims = [self.dim_map[x] for x in used_coords]
        # No duplicate usage, just return.
        if len(set(dims)) == len(dims):
            return [{i: kwargs[i] for i in used_coords}]
        # We need to split kwargs up so each dimension is used no more
        # than once in each dict (element of the list).
        dim_dicts = defaultdict(list)
        for coord, dim in zip(used_coords, dims):
            dim_dicts[dim].append(coord)
        out = []
        for args in zip_longest(*dim_dicts.values()):
            out.append({x: kwargs[x] for x in args if x is not None})
        return out

    @compose_docstring(select_desc=select_values_description)
    def select(
        self, array: MaybeArray = None, relative=False, samples=False, **kwargs
    ) -> tuple[Self, MaybeArray]:
        """
        Perform selection on coordinates.

        {select_desc}

        Parameters
        ----------
        array
            An array to which the selection will be applied.
        relative
            If True, coordinate updates are relative. Does nothing if values
            passed are numpy arrays.
        samples
            If True, the query meaning is in samples.
        **kwargs
            Used to specify dimension and select arguments.

        Examples
        --------
        >>> import dascore as dc
        >>> patch = dc.get_example_patch()
        >>> coords = patch.coords
        >>>
        >>> # Select subset of coordinates
        >>> new_coords, _ = coords.select(time=(0, 10))
        >>> assert 'time' in new_coords

        See also [`CoordManager.order`](`dascore.core.CoordManager.order`).
        """
        return self._select(kwargs, array, relative=relative, samples=samples)

    def select_indexers(
        self, *, relative: bool = False, samples: bool = False, **kwargs
    ) -> tuple[Self, dict[str, int | slice | np.ndarray]]:
        """Select coordinates and return positional indexers on their original grid."""
        indexers = {}
        coords, _ = self._select(
            kwargs, relative=relative, samples=samples, _indexers=indexers
        )
        return coords, indexers

    def isel(
        self,
        indexers: Mapping[str, Any] | None = None,
        *,
        array: MaybeArray = None,
        drop: bool = False,
        missing_dims: str = "raise",
        **indexers_kwargs: Any,
    ) -> tuple[Self, MaybeArray]:
        """Index dimensions by position, reducing scalar-indexed axes."""
        requested = get_indexers(indexers, indexers_kwargs, self.dims, missing_dims)
        return self._select(requested, array, operation="isel", drop=drop)

    def _select(
        self,
        queries,
        array=None,
        *,
        operation="select",
        relative=False,
        samples=False,
        drop=False,
        _indexers=None,
    ):
        """Resolve queries, then apply every selection through one indexing engine."""
        original_sizes = dict(zip(self.dims, self.shape))
        _indexers = {} if _indexers is None else _indexers
        own = [x for x, v in queries.items() if relative or samples or _in_percent(v)]
        self._check_multiple_relative(queries, own)
        groups = (
            [queries]
            if operation == "isel"
            else self._get_single_dim_kwarg_list(queries)
        )
        for group in groups:
            if not group:
                continue
            if operation == "isel":
                indices, selected = group, {}
            else:
                selected, indices = _resolve_selection(
                    self,
                    group,
                    original_sizes,
                    _indexers,
                    samples=samples,
                    relative=relative,
                    operation=operation,
                )
            indices = {
                dim: positional_indexer(value, len(self.coord_map[dim]))
                for dim, value in indices.items()
            }
            for dim, indexer in indices.items():
                previous = _indexers.get(dim, slice(None))
                _indexers[dim] = compose_indexers(
                    original_sizes[dim], previous, indexer
                )
            self, array = self._apply_indexers(indices, array, selected, drop=drop)
        return self, array

    def _apply_indexers(self, indices, array, selected, *, drop=False):
        """Index data and dependent coordinates through the same positional path."""
        reduced = {dim for dim, value in indices.items() if isinstance(value, int)}
        coords = {}
        for name, coord in self.coord_map.items():
            old_dims = self.dim_map[name]
            new_dims = tuple(dim for dim in old_dims if dim not in reduced)
            if name in selected or not set(old_dims) & set(indices):
                coords[name] = (old_dims, selected.get(name, coord))
                continue
            if (drop or coord._partial) and old_dims and not new_dims:
                continue
            key = tuple(indices.get(dim, slice(None)) for dim in old_dims)
            # A slice or monotonic positions keep the runs and the step, as
            # select does; removed samples leave holes.
            ordered = isinstance(key[0], slice) or (
                isinstance(key[0], np.ndarray) and key[0].size
            )
            one_dim = isinstance(coord, BaseNumericCoord) and coord.ndim == 1
            if one_dim and not coord._partial and ordered:
                new_coord = coord[key[0]]
                if not new_coord.size:
                    new_coord = NumericCoord.from_labels(
                        np.empty(new_coord.shape, dtype=coord.dtype),
                        units=coord.units,
                    )
            elif coord._partial and new_dims:
                shape = tuple(
                    len(range(*ind.indices(size)))
                    if isinstance(ind, slice)
                    else len(ind)
                    for size, ind in zip(coord.shape, key)
                    if not isinstance(ind, int)
                )
                new_coord = get_coord(shape=shape, dtype=coord.dtype, units=coord.units)
            else:
                values = (
                    coord._get_index_values(key[0])
                    if coord.evenly_sampled
                    else np.asarray(_apply_union_indexers(key, coord.values))
                )
                new_coord = get_coord(data=values, units=coord.units)
                if values.dtype.kind not in "US":
                    original = NumericCoord.from_labels(values, units=coord.units)
                    if new_coord._partial or _canonicalization_moved_values(
                        original, new_coord
                    ):
                        new_coord = original
            coords[name] = (new_dims, new_coord)
        dims = tuple(dim for dim in self.dims if dim not in reduced)
        out = self.__class__(
            coord_map={name: item[1] for name, item in coords.items()},
            dim_map={name: item[0] for name, item in coords.items()},
            dims=dims,
            scalar=self.scalar or (bool(reduced) and not dims),
        )
        key = tuple(indices.get(dim, slice(None)) for dim in self.dims)
        return out, _apply_union_indexers(key, array)

    def order(
        self, array: MaybeArray = None, relative=False, samples=False, **kwargs
    ) -> tuple[Self, MaybeArray]:
        """
        Perform value-based ordering on coordinates.

        Parameters
        ----------
        array
            An array to which the selection will be applied.
        relative
            If True, coordinate updates are relative. Does nothing if values
            passed are numpy arrays.
        samples
            If True, the query meaning is in samples.
        **kwargs
            Used to specify dimension and select arguments.

        See also [`CoordManager.select`](`dascore.core.CoordManager.select`).
        """
        return self._select(
            kwargs, array, operation="order", relative=relative, samples=samples
        )

    def make_broadcastable_to(
        self,
        shape: tuple[int, ...],
        *,
        drop_coords: bool = False,
    ) -> Self:
        """
        Try to make coord manager broadcastable to a given shape.

        Only dimensions with Non coords can be broadcasted up.

        Parameters
        ----------
        shape
            A shape tuple (tuple of ints)
        drop_coords
            If True, allow dropping coordinates to broadcast coord manager
            dimensions. Otherwise, only NonCoords can change shape.
        """
        # This guarantees the shapes are compatible
        target_shape = np.broadcast_shapes(self.shape, shape)
        # Now just determine which dims need to be expanded and if they can.
        new_coords = {}
        dims = self.dims
        for ind, (current, new) in enumerate(zip(self.shape, target_shape)):
            if current >= new:
                continue
            name = dims[ind]
            coord = self.get_coord(name)
            # We can just scale up the coord
            if coord._partial or drop_coords:
                new_coords[name] = get_coord(shape=max(current, new))
            else:
                msg = f"Cannot broadcast non-empty coord {name} to shape {new}."
                raise PatchBroadcastError(msg)
        return self.update_coords(**new_coords)

    def _check_multiple_relative(self, kwargs, relative):
        """
        The relative or sample queries, named by `relative`, must be the only ones
        on their dimension (since multiple coords can reference the same dim).
        """
        dims = {x: self.dim_map[x] for x in kwargs if x in self.coord_map}
        used_dims = list(dims.values())
        if any(used_dims.count(dims[x]) > 1 for x in relative if x in dims):
            msg = f"Cannot use {kwargs} for query; some coords share a dimension."
            raise CoordError(msg)

    def _repr_section(self, depth: int = 0) -> Section:
        """
        The coordinates block: its title, and the table under it.

        The same rows the text renders on their own lines, so a panel
        draws them in columns without either medium re-deriving what a
        coordinate says. ``depth`` is how far into a containment tree
        the block sits, which is nothing today -- it is stated so that
        every ``_repr_section`` in the package is one protocol, and a
        container which came to hold coordinates could nest them.
        """
        header, table = self._repr_parts()
        return Section(header, (table,), depth)

    def __rich__(self) -> Text:
        """Rich formatting for the coordinate manager."""
        header, table = self._repr_parts()
        return header + render_text(table)

    def _repr_parts(self) -> tuple[Text, Table]:
        """The block's title, and the rows under it."""
        dc_blue = dascore_styles["dc_blue"]
        header_text = Text("➤ ") + Text("Coordinates", style=dc_blue) + Text(" (")
        lens = {x: self.coord_map[x].shape[0] for x in self.dims}
        dim_texts = Text(", ").join(
            [
                Text(x, style="bold")
                + Text(": ")
                + Text(f"{lens[x]}", style="underline")
                for x in self.dims
            ]
        )
        non_dim_coords = sorted(set(self.coord_map) - set(self.dims))
        names = [x for x in list(self.dims) + non_dim_coords if not x.startswith("_")]
        rows = []
        for name in names:
            coord = self.coord_map[name]
            if name in self.dims:
                stated = Text("*") + Text(name, style="bold")
            else:
                stated = Text(f"{name} {self.dim_map[name]}")
            rows.append(
                Row(
                    name=stated,
                    kind=Text(
                        type(coord).__name__,
                        style=coord._rich_style,
                    ),
                    fields=coord._repr_fields(),
                )
            )
        return Text.assemble(header_text, dim_texts, ")"), Table(
            tuple(rows), numeric=_COORD_NUMERIC
        )

    def get_axis(self: Self, dim: str) -> int:
        """
        Get the axis corresponding to a Patch dimension. Raise error if not found.

        Parameters
        ----------
        self
            The Patch object.
        dim
            The dimension name.
        """
        try:
            return self.dims.index(dim)
        except (ValueError, IndexError):
            msg = f"Patch has no dimension: {dim}. Its dimensions are: {self.dims}"
            raise CoordError(msg)

    def equals(self, other) -> bool:
        """
        Return True if other coordinates are approx equal.

        Their units must be equal, and stated by both or by neither. Labels
        in converted units are not equal, as nothing is converted here.
        """
        if not self._labels_equal(other):
            return False
        # Private coords don't have to be equal; see `_labels_equal`.
        return all(
            coord.units == other.coord_map[name].units
            for name, coord in self.coord_map.items()
            if name in self.dims or not name.startswith("_")
        )

    def _labels_equal(self, other) -> bool:
        """Return True if other coordinates hold approx equal labels, in any units."""
        if not isinstance(other, BaseCoordManager):
            return False
        if not set(self.dims) == set(other.dims):
            return False
        if self.scalar != other.scalar:
            return False
        # Account for private coords (which don't have to be equal).
        s1 = {x for x in self.coord_map if x in self.dims or not x.startswith("_")}
        s2 = {x for x in other.coord_map if x in other.dims or not x.startswith("_")}
        if not s1 == s2:
            return False
        cdict_1, cdict_2 = self.coord_map, other.coord_map
        for name in s1:
            if not cdict_1[name].approx_equal(cdict_2[name]):
                return False
        return True

    __eq__ = equals

    @property
    def shape(self):
        """Return the shape of the dimensions."""
        out = tuple(len(self.coord_map[x]) for x in self.dims)
        # empty arrays return (0,) as their shape, so we must do the same.
        if not out and not self.scalar:
            return (0,)
        return out

    @property
    def size(self):
        """Return the size of the patch data matrix."""
        return prod(self.shape)

    @property
    def ndim(self):
        """Return the number of dimensions in the coordinate manager."""
        return len(self.dims)

    def validate_data(self, data):
        """Ensure data conforms to coordinates."""
        data = np.asarray([]) if data is None else data
        shape = tuple(data.shape)
        if self.shape != shape:
            msg = (
                f"Data array has a shape of {shape} which doesnt match "
                f"the coordinate manager shape of {self.shape}."
            )
            raise CoordDataError(msg)
        return data

    def _get_dim_coord_dict(self) -> dict[str, tuple[tuple[str, ...], BaseCoord]]:
        """Get the coord map in the form {coord_name: ((dims,), coord)}."""
        return {
            name: (self.dim_map[name], coord) for name, coord in self.coord_map.items()
        }

    def _replace_coords(self, new_coords: dict) -> Self:
        """
        Return a manager with these coords replaced, or self if none are.

        Callers pass only the coords which actually changed, so an empty
        mapping means nothing changed.
        """
        if not new_coords:
            return self
        return self.new(coord_map={**self.coord_map, **new_coords})

    def _with_cell_edge_units(self, kwargs):
        """Apply a dimension's unit request to its bounds unless explicitly given."""
        out = dict(kwargs)
        for dim in set(kwargs) & set(self.dims):
            for name in _cell_edge_names(dim, self.coord_map):
                out.setdefault(name, kwargs[dim])
        return out

    def set_units(self, **kwargs):
        """Set the units of the coordinate manager."""
        cmap = self.coord_map
        new = {}
        for name, units in self._with_cell_edge_units(kwargs).items():
            if (coord := cmap[name].set_units(units)) is not cmap[name]:
                new[name] = coord
        return self._replace_coords(new)

    def convert_units(self, **kwargs):
        """
        Convert units in coords according to kwargs. Will raise if incompatible
        Coordinates are specified.
        """
        cmap = self.coord_map
        new = {}
        for name, units in self._with_cell_edge_units(kwargs).items():
            if (coord := cmap[name].convert_units(units)) is not cmap[name]:
                new[name] = coord
        return self._replace_coords(new)

    def simplify_units(self):
        """Simplify all units in the coordinates."""
        cmap = self.coord_map
        new = {}
        for name, old_coord in cmap.items():
            if (coord := old_coord.simplify_units()) is not old_coord:
                new[name] = coord
        return self._replace_coords(new)

    def transpose(self, *dims: str | EllipsisType) -> Self:
        """Transpose the coordinates."""

        def _get_transpose_dims(new, old):
            """Get a full tuple of dimensions for transpose, allowing for ..."""
            new_set = set(new)
            new_list, old_list = list(new), list(old)
            if len(new_set) != len(new):
                msg = "Transpose cannot use duplicate dimensions or ... more than once."
                raise ParameterError(msg)
            # iterate new list, pop out values from old list.
            for value in new_set - {...}:
                old_list.remove(value)
            # sub in remaining values for ...
            if ... in new_set:
                ind = new_list.index(...)
                new_list = new_list[:ind] + old_list + new_list[ind + 1 :]
            # ensure all values are accounted for
            if set(new_list) != set(old):
                msg = (
                    "You must specify all dimensions in a transpose operation "
                    f"or use ... You passed {new} but dimensions are {old}"
                )
                raise ParameterError(msg)
            return tuple(new_list)

        dims = _get_transpose_dims(new=dims or self.dims[::-1], old=self.dims)
        # No-op transpose; return self rather than rebuilding an equal manager.
        if dims == self.dims:
            return self
        return self.new(dims=dims)

    def rename_coord(self, /, **kwargs) -> Self:
        """
        Rename the coordinates or dimensions.

        Parameters
        ----------
        **kwargs
            Used to rename coord {old_coord_name: new_coord_name}
        """

        def _adjust_dim_map_to_new_dim(dim_map, old_name, new_name):
            """Get the updated dim map."""
            out = dim_map
            # replace all mentions of
            for key, value in out.items():
                if old_name not in value:
                    continue
                new_value = tuple(x if x != old_name else new_name for x in value)
                out[key] = new_value

            return out

        dims, coord_map = list(self.dims), dict(self.coord_map)
        dim_map = dict(self.dim_map)
        kwargs = dict(kwargs)
        for dim in set(kwargs) & set(self.dims):
            new_dim = kwargs[dim]
            for name in _cell_edge_names(dim, coord_map):
                kwargs.setdefault(name, f"{new_dim}_{name.rsplit('_', 1)[1]}")
        for old_name, new_name in kwargs.items():
            if old_name == new_name:
                continue
            if old_name in dims:  # only
                dims[dims.index(old_name)] = new_name
                dim_map = _adjust_dim_map_to_new_dim(dim_map, old_name, new_name)
            coord_map[new_name] = coord_map.pop(old_name)
            dim_map[new_name] = dim_map.pop(old_name)

        return self.__class__(
            dims=dims, coord_map=coord_map, dim_map=dim_map, scalar=self.scalar
        )

    def squeeze(self, dim: Sequence[str] | None = None) -> Self:
        """
        Squeeze length one dimensions.

        Parameters
        ----------
        dim
            The dimension name, or sequence of dimension names, to drop.
            If None, drop all length 1 dims

        Raises
        ------
        CoordError if the selected dimension has a length gt 1.
        """
        to_drop = []
        if dim is None:
            dim = [x for x in self.dims if len(self.coord_map[x]) <= 1]
        bad_dim = set(iterate(dim)) - set(self.dims)
        if bad_dim:
            msg = (
                f"The following dims cannot be dropped because they don't "
                f"exist in the coordinate manager {bad_dim}"
            )
            raise CoordError(msg)
        for name in iterate(dim):
            coord = self.coord_map[name]
            if len(coord) > 1:
                msg = f"cant squeeze dim {name} because it has non-zero length"
                raise CoordError(msg)
            to_drop.append(name)
        # Nothing to squeeze; return self rather than rebuilding an equal manager.
        if not to_drop:
            return self
        return self.drop_coords(*to_drop)[0]

    def decimate(self, **kwargs) -> tuple[Self, tuple[slice, ...]]:
        """
        Evenly subsample along some dimension.

        Parameters
        ----------
        **kwargs
            Used to specify the dimension to decimate.

        Notes
        -----
        Coordinates which depend on the decimated dimension are subsampled
        along with it, since taking every nth value of the dimension is
        taking every nth value of everything indexed by it.
        """
        assert len(kwargs) == 1
        (dim, value) = next(iter(kwargs.items()))
        assert dim in self.dims
        # compared exactly, so no factor is truncated; text is read as a number
        number = float(value) if isinstance(value, str) else value
        if int(number) != number:
            msg = f"A decimation factor must be a whole number, not {value}."
            raise ParameterError(msg)
        dim_slice = slice(None, None, int(value))
        updates = {}
        for name, coord_dims in self.dim_map.items():
            if dim not in coord_dims:
                continue
            coord = self.coord_map[name].index(dim_slice, axis=coord_dims.index(dim))
            updates[name] = (coord_dims, coord)
        new = self.update(**updates)
        slices = tuple(slice(None, None) if d != dim else dim_slice for d in new.dims)
        return new, slices

    @property
    @cached_method
    def coord_shapes(self) -> FrozenDict[str, tuple[int, ...]]:
        """Get an immutable mapping of {coord_name: shape}."""
        return FrozenDict({i: v.shape for i, v in self.coord_map.items()})

    @property
    @cached_method
    def dim_to_coord_map(self) -> FrozenDict[str, tuple[str, ...]]:
        """Get a dimension to coordinate map."""
        out = defaultdict(list)
        for coord, dims in self.dim_map.items():
            for dim in dims:
                out[dim].append(coord)
        return FrozenDict({i: tuple(v) for i, v in out.items()})

    def get_coord_tuple_map(self) -> dict[str, tuple[tuple[str, ...], BaseCoord]]:
        """
        Return a mapping of {coord_name: (dims, coord)}.

        This is helpful because it can be passed directly to
        get_coordinate_manager.
        """
        dims = self.dim_map
        coords = self.coord_map
        return {x: (dims[x], c) for x, c in coords.items()}

    def _get_coord_dims_tuple(self):
        """Return a tuple of ((coord, dims...,), ...)."""
        dim_map = self.dim_map
        return tuple((name, *dim_map[name]) for name in self.coord_map)

    def _get_indexer(self, ind: int, value=None):
        """
        Get an indexer for the appropriate data shape.

        This is useful for generating a tuple that can be used

        ind is a list of indices to substitute in values.
        """
        out: list[Any] = [slice(None, None) for _ in self.shape]
        out[ind] = value
        return tuple(out)

    def keys(self):
        """Return the keys (coordinates) in the coord manager."""
        return self.coord_map.keys()

    def to_summary_dict(self) -> dict[str, CoordSummary]:
        """Convert the contents of the coordinate manager to a summary dict."""
        dim_map = self.dim_map
        out = {}
        for name, coord in self.coord_map.items():
            out[name] = coord.to_summary(dims=dim_map[name])
        return out

    def _get_dim_summary(self) -> dict:
        """
        Get a flat dict with the dims string and each dimension's range.

        The output has {dim}_min, {dim}_max and {dim}_step keys for each
        dimension; much cheaper than dumping the full summary models.
        """
        info = {"dims": ",".join(self.dims)}
        for dim in self.dims:
            coord = self.coord_map[dim]
            start, step = coord.min(), coord.step
            if step is None:
                # Use a typed null, as PatchAttrs.flat_dump does, so column
                # comparisons on the resulting dataframe behave.
                if isinstance(start, np.datetime64 | np.timedelta64):
                    step = np.timedelta64("NaT", "ns")
                elif isinstance(start, float | np.floating):
                    step = np.nan
            info[f"{dim}_min"] = start
            info[f"{dim}_max"] = coord.max()
            info[f"{dim}_step"] = step
        return info

    def get_coord(self, coord_name: str) -> BaseCoord:
        """
        Retrieve a single coordinate from the coordinate manager.

        Parameters
        ----------
        coord_name
            The name of the coordinate.

        Raises
        ------
        CoordError if the coordinate is not found in the coordinate manager.
        """
        if coord_name not in self.coord_map:
            msg = (
                f"No coordinate named {coord_name} in coord manager. "
                f"Valid coordinates are {list(self.coord_map)}."
            )
            raise CoordError(msg)
        return self.coord_map[coord_name]

    def min(self, coord_name: str):
        """Return the minimum value of a coordinate."""
        return self.get_coord(coord_name).min()

    def max(self, coord_name: str):
        """Return the maximum value of a coordinate."""
        return self.get_coord(coord_name).max()

    def step(self, coord_name: str):
        """Return the coordinate step."""
        return self.get_coord(coord_name).step

    def get_array(self, coord_name: str) -> np.ndarray:
        """Return the coordinate values as a numpy array."""
        return np.asarray(self.get_coord(coord_name))

    def coord_size(self, coord_name: str) -> int:
        """Return the coordinate size."""
        return self.get_coord(coord_name).size

    def coord_range(self, coord_name: str):
        """Return a scaler value for the coordinate (e.g., number of seconds)."""
        return self.get_coord(coord_name).coord_range()

    def flip(self, *dims):
        """
        Flip one or more coordinates.

        Parameters
        ----------
        *dims
            Names of coordinates to flip.
        """

        def _flip_coord(coord, axis):
            inds = broadcast_for_index(coord.ndim, axis, slice(None, None, -1))
            # a 1D coordinate takes the slice itself, which keeps its segments
            return coord[inds[0]] if coord.ndim == 1 else coord[inds]

        out = {}
        dim_map = self.dim_map
        dim_to_coord_map = self.dim_to_coord_map

        # Iterate each of the coords to flip.
        # Repeating a dim would flip its associated coords twice but not it.
        for name in dict.fromkeys(dims):
            coord = self.get_coord(name)
            if coord.ndim != 1:
                msg = (
                    "CoordManager can only flip 1D coords directly. "
                    "Flipping associated dimensions will flip multidimensional "
                    "coords."
                )
                raise CoordError(msg)

            out[name] = (dim_map[name], _flip_coord(coord, 0))
            # If this is a dimensional coord, flip coords that depend on it.
            for associated in dim_to_coord_map.get(name, ()):
                # Don't flip dimensional coords twice!
                if associated == name:
                    continue
                # Build on earlier flips when it depends on several flipped dims.
                associated_coord = (
                    out[associated][1]
                    if associated in out
                    else self.get_coord(associated)
                )
                dims = dim_map[associated]
                axis = dims.index(name)
                out[associated] = (dims, _flip_coord(associated_coord, axis))

        return self.update(**out)


@provided
def get_coord_manager(
    coords: CoordManagerInput | BaseCoordManager | None = None,
    dims: Sequence[str] | None = None,
    shape=None,
) -> CoordManager:
    """
    Create a coordinate manager.

    Parameters
    ----------
    coords
        Information about coordinates. These can be a mapping of the
        form: {name, array}, {name: (dim_name, array)}, or
        {name: ((dim_names,) array). Can also be a
        [`CoordManager`](`dascore.core.CoordManager`).
    dims
        Tuple specify dimension names
    shape
        The data array shape which will be managed by coord manager. This
        allows non-coordinate dimensions to be initiated.

    Notes
    -----
    A patch class's [`Provider`](`dascore.core.provider.Provider`) can
    build the manager instead; see
    [Interfaces](`dascore/docs/notes/interfaces.qmd`).

    Examples
    --------
    >>> import numpy as np
    >>> import dascore as dc
    >>> from dascore.core.coordmanager import get_coord_manager
    >>> # initialize coordinates from dict of arrays
    >>> distance = np.arange(0, 100)
    >>> time = dc.to_datetime64(np.arange(0, 100_000, 1_000))
    >>> coords = {"distance": distance, "time": time}
    >>> dims = ("time", "distance")
    >>> cm = get_coord_manager(coords=coords, dims=dims)
    >>> # add non-dimension 1D coordinate. Note the coord dict must be a tuple
    >>> # with the first element specifying the dimensional coord the
    >>> # non-dimensional coord is attached to.
    >>> latitude = np.random.random(distance.shape)
    >>> coords['latitude'] = ('distance', latitude)
    >>> cm = get_coord_manager(coords=coords, dims=dims)
    >>> # Add two-D non-dimensional coord.
    >>> quality = np.random.random((len(distance), len(time)))
    >>> coords['quality'] = (("distance", "time"), quality)
    >>> cm = get_coord_manager(coords=coords, dims=dims)
    """
    # return coords if we already have a coord manager.
    # A list of dims would never compare equal to a CoordManager's tuple.
    dims = None if dims is None else tuple(dims)
    if isinstance(coords, BaseCoordManager):
        # maybe try to rename dims.
        if dims is not None and dims != coords.dims:
            kwargs = {i: v for i, v in zip(coords.dims, dims, strict=True)}
            coords = coords.rename_coord(**kwargs)
        stale = not coords.dims and shape is not None and coords.scalar != (shape == ())
        if stale and isinstance(coords, CoordManager):  # another package's is kept
            coords = coords.model_copy(update={"scalar": shape == ()})
        # Type checkers see another package's manager as a CoordManager.
        return cast("CoordManager", coords)
    # this allows a simple dict without dims to be passed and dims pulled
    # from dict keys.
    if dims is None:
        if isinstance(coords, Mapping) and all(isinstance(x, str) for x in coords):
            dims = tuple(i for i, v in coords.items() if not isinstance(v, tuple))
        else:
            dims = ()
    coords = {} if coords is None else coords
    coord_map, dim_map, dims = _get_coord_dim_map(coords, dims)
    # Add missing dims to coord map so they get set as non_coords.
    if shape and (missing_dims := (set(dims) - set(coord_map))):
        for name in missing_dims:
            coord_map[name] = get_coord(shape=shape[dims.index(name)])
            dim_map[name] = (name,)
    out = CoordManager(
        coord_map=coord_map,
        dim_map=dim_map,
        dims=dims,
        scalar=not dims and shape == (),
    )
    return out


def _canonicalization_moved_values(original, out) -> bool:
    """
    Return True if canonicalizing `original` to `out` changed any value.

    Collapsing stored labels to a grid is meant to be a change of
    representation, but the evenness test behind it is tolerant, so a
    coordinate carrying small real irregularity (measured positions, timing
    jitter) would be replaced by an idealized ramp. Only the exact case is a
    canonicalization; the rest is data loss.
    """
    # Only collapsing to a grid can move values, and only a coord we were
    # handed can be kept, so everything else skips the comparison. An evenly
    # sampled coord cannot reach here; the caller returns it first.
    if original is None or not out.evenly_sampled:
        return False
    # Canonicalization re-labels a coordinate, it never resamples one.
    assert original.shape == out.shape
    return not np.array_equal(original.values, out.values)


def _get_coord_dim_map(coords, dims):
    """Get coord_map, dim_map, and new dims from coord input."""

    def _get_coord(coord):
        """Get a coordinate from various inputs."""
        # One grid is already canonical (it is the evenly-sampled
        # representation), so re-parsing it via model_dump -> get_coord is pure
        # overhead; return it directly. Other coords are NOT short-circuited:
        # stored labels can be left non-canonical by slicing (e.g. an evenly
        # spaced subset that should collapse to a grid), and a partial coord
        # stating a whole range should canonicalize to one.
        if isinstance(coord, _CoordModel) and coord._grid is not None:
            return coord
        stored = isinstance(coord, BaseNumericCoord) and coord.runs_count == 1
        if stored and isinstance(coord.runs[0], Labels):
            # the run would rebuild as itself; the inference reads its labels
            out = get_coord(data=coord.values, units=coord.units)
        else:
            if hasattr(coord, "model_dump"):
                coord = coord.model_dump(exclude_defaults=True)
            if isinstance(coord, Mapping):  # input is a dict
                out = get_coord(**coord)
            else:
                out = get_coord(data=coord)
        return out

    def _coord_from_simple(name, coord):
        """Get coordinates from {coord_name: coord} where coord_name is dim name."""
        if name not in dims:
            msg = (
                "Coordinates that are not named the same as dimensions "
                "must be passed as a tuple of the form: "
                "(dimension, coord) "
            )
            raise CoordError(msg)
        out = _get_coord(coord)
        return out, (name,)

    def _maybe_coord_from_nested(name, coord, new_dims):
        """
        Get coordinates from {coord_name: (dim_name, coord)} or
        {coord_name: ((dim_names...,), coord)}.
        """
        if not len(coord) == 2:
            msg = (
                "Second input for coords must be length two of the form:"
                " (dimension, coord) or ((dimensions,...), coord)"
            )
            raise CoordError(msg)
        dim_names = tuple(i for i in iterate(coord[0]) if i)
        # # all dims must be in the input dims or a new coord.
        d1, d2 = set(dim_names), set(dims)
        if (not d1.issubset(d2)) and d1 != {name}:
            bad_dims = d1 - d2
            msg = (
                f"Coordinate specified invalid dimension(s) {bad_dims}."
                f" Valid dimensions are {dims}"
            )
            raise CoordError(msg)
        cval = coord[1]
        scalar = isinstance(cval, float | complex | str | np.generic)
        if scalar and not isinstance(cval, np.integer):
            cval = np.asarray(cval)  # one label, as a 0-d array is read
        # pull out any relevant info from attrs.
        coord_out = _get_coord(cval)
        # check if this is added a new dimension.
        if len(dim_names) == 1 and (newdname := dim_names[0]) == name:
            if newdname not in dims:
                new_dims.append(newdname)
        expected_shape = (cval,) if isinstance(cval, int) else np.shape(cval)
        if coord_out.shape != expected_shape:
            msg = (
                f"Coordinate {name!r} would have shape {coord_out.shape}, not "
                f"the shape {expected_shape} of the value given for it."
            )
            raise CoordError(msg)
        if dim_names and not coord_out.ndim:
            msg = (
                f"Coordinate {name!r} is one label, so it cannot run along {dim_names}."
            )
            raise CoordError(msg)
        return coord_out, dim_names

    assert not isinstance(coords, CoordManager)
    # this is a dead code path, but may be needed later, leaving for now.
    # if isinstance(coords, CoordManager):
    #     coords_dump = coords.model_dump()
    #     return dict(coords_dump["coord_map"]), dict(coords_dump["dim_map"])

    c_map, d_map, new_dims = {}, {}, []
    # iterate coords, get coordinate output.
    for name, coord in coords.items():
        if not isinstance(coord, tuple):
            c_map[name], d_map[name] = _coord_from_simple(name, coord)
        else:
            c_map[name], d_map[name] = _maybe_coord_from_nested(name, coord, new_dims)
    if new_dims:
        dims = tuple(list(dims) + new_dims)
    return c_map, d_map, dims

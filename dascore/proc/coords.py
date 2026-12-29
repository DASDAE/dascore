"""Processing operations that have much to do with coordinates."""

from __future__ import annotations

import itertools
import warnings
from functools import partial
from typing import Any, Self

import numpy as np
import pandas as pd
from pydantic import ConfigDict, field_validator
from scipy.interpolate import interp1d

import dascore as dc
from dascore._lazy.contract import Cells, Unchanged, Window
from dascore.constants import PatchType, select_values_description
from dascore.core.coordmanager import _warn_dropped, get_coord_manager
from dascore.core.coords import BaseCoord, BaseNumericCoord, _fill_layout
from dascore.core.interfaces import BaseLazyArray
from dascore.core.processor import PatchProcessor
from dascore.exceptions import (
    CoordError,
    ParameterError,
    PatchCoordinateError,
    PatchError,
    UnknownCoordinateError,
)
from dascore.utils.array_api import array_namespace
from dascore.utils.docs import compose_docstring
from dascore.utils.indexing import get_indexers, label_indexer
from dascore.utils.misc import (
    _apply_union_indexers,
    _get_nullish,
    broadcast_for_index,
    get_parent_code_name,
    iterate,
)
from dascore.utils.patch import (
    _uneven_message,
    get_dim_axis_value,
)


def _refuse_one_name(cls, field: str, value):
    """
    Refuse a single name where a sequence of them belongs.

    The varargs spelling -- `patch.sort_coords("distance")` -- is the patch
    method's; the operation itself holds the names in one field, so a bare
    string here is a mistake pydantic would only report as a bad tuple.
    """
    if isinstance(value, str):
        msg = (
            f"{cls.__name__} holds the names in `{field}`, so one name is "
            f"still a sequence: write {field}=({value!r},). The bare "
            f"spelling belongs to the patch method."
        )
        raise ValueError(msg)
    return value


class _IndexRecorder:
    """
    An array's stand-in, which records the indexing applied to it.

    [`CoordManager.sort`](`dascore.core.CoordManager.sort`) and `snap`
    reorder an array they are handed but never say how, and the metadata
    half of an operation runs before the data are touched. Standing in for
    the array collects exactly the indexing the kernel has to replay,
    rather than a second copy of the manager's sorting logic.
    """

    def __init__(self):
        self.keys: list[tuple] = []

    def __getitem__(self, key):
        """Record an indexing operation and stand in for its result."""
        self.keys.append(key)
        return self


class _Reorder(PatchProcessor):
    """The half snapping and sorting share: putting coordinates in order."""

    coords: tuple[str, ...] = ()
    reverse: bool = False

    name = None

    @field_validator("coords", mode="before")
    @classmethod
    def _one_name(cls, value):
        """Say how a single coordinate name is spelled here."""
        return _refuse_one_name(cls, "coords", value)

    def get_metadata(self, meta):
        """Return the sorted coordinates and the indexing they imply."""
        recorder = _IndexRecorder()
        # a snap states where to put the labels; a sort does not
        snap = {x: getattr(self, x) for x in ("step", "max_shift") if hasattr(self, x)}
        method = partial(meta.coords.snap, **snap) if snap else meta.coords.sort
        coords, _ = method(*self.coords, array=recorder, reverse=self.reverse)
        # The manager hands back itself when there was nothing to sort.
        if coords is meta.coords:
            return meta, {}
        return meta.new(coords=coords), {"keys": tuple(recorder.keys)}

    def kernel(self, data, *, keys=()):
        """Return the data reordered the way the coordinates were."""
        for key in keys:
            data = data[key]
        return data


class SnapCoords(_Reorder):
    """
    Snap coordinates to evenly spaced samples.

    Sorts each specified coordinate, then replaces its labels with evenly spaced
    values between its endpoints in the selected sort direction. Data remain
    unchanged after sorting, so snapping can shift labels: a label moved
    more than one step warns, since a gap is being spread (use
    [fill_gaps](`dascore.Patch.fill_gaps`) to keep it). Use
    [interpolate](`dascore.Patch.interpolate`) when linear interpolation is preferable.

    Parameters
    ----------
    *coords
        Dimensions to snap. By default, snap every dimensional coordinate.
    reverse
        If True, reverse the sorting of the coordinates.
    step
        If given, move each label to the nearest position of this step's
        grid through the first label instead, so labels skipping positions
        become segments (past `dascore.config.max_index_runs`, one list with
        no step, with a warning). Time steps may be given in seconds.
    max_shift
        If given, raise rather than move any label further than this many
        steps.

    Examples
    --------
    >>> import dascore as dc
    >>> # get an example patch which has unevenly sampled coords time, distance
    >>> patch = dc.get_example_patch("wacky_dim_coords_patch")
    >>>
    >>> # snap time dimension
    >>> time_snap = patch.snap_coords("time")
    >>>
    >>> # snap the distance dimension
    >>> dist_snap = patch.snap_coords("distance")
    >>>
    >>> # put time on the grid of its smallest spacing, refusing moves over half a step
    >>> import numpy as np
    >>> time = patch.get_coord("time")
    >>> step = np.diff(time.values).min()
    >>> grid_snap = patch.snap_coords("time", step=step, max_shift=0.5)
    """

    step: Any = None
    max_shift: float | None = None


class SortCoords(_Reorder):
    """
    Sort one or more coordinates.

    Sorts the specified coordinates in the patch. An error will be raised
    if the coordinates have overlapping dimensions since it may not be
    possible to sort each. An error is also raised in any of the coordinates
    are multidimensional.

    Parameters
    ----------
    *coords
        Used to specify the coordinates to sort.
    reverse
        If True, sort in descending order, else ascending.

    Examples
    --------
    >>> import dascore as dc
    >>> # get an example patch which has unevenly sampled coords time, distance
    >>> patch = dc.get_example_patch("wacky_dim_coords_patch")
    >>>
    >>> # sort time coordinate (dimension) in ascending order
    >>> time_snap = patch.sort_coords("time")
    >>> assert time_snap.coords.coord_map['time'].sorted
    >>>
    >>> # sort distance coordinate (dimension) in descending order
    >>> dist_snap = patch.sort_coords("distance", reverse=True)
    >>> assert dist_snap.coords.coord_map['distance'].reverse_sorted
    """


def get_coord(
    self: PatchType,
    name: str,
    require_sorted: bool = False,
    require_evenly_sampled: bool = False,
) -> BaseCoord:
    """
    Get a managed coordinate from the patch.

    Parameters
    ----------
    name
        The name of the coordinate to fetch from the patch.
    require_sorted
        If True, require the coordinate to be sorted or raise Error.
    require_evenly_sampled
        If True, require the coordinate to be evenly sampled, one grid (see
        [`NumericCoord`](`dascore.core.coords.NumericCoord`)), or raise Error.

    Raises
    ------
    [`CoordError`](`dascore.exceptions.CoordError`) if the coordinate does
    not exist or does not meet the imposed requirements. An unevenly sampled
    coordinate's error says why and names `fill_gaps` and `snap_coords`.

    Examples
    --------
    >>> import dascore as dc
    >>> patch = dc.get_example_patch()
    >>>
    >>> # Get the the distance coordinate from the patch.
    >>> distance = patch.get_coord("distance")
    >>>
    >>> # Get the time coordinate from the patch, raise CoordError if it
    >>> # is not evenly sampled.
    >>> time = patch.get_coord("time", require_evenly_sampled=True)

    See Also
    --------
    [get_array](`dascore.Patch.get_array`).

    """
    if (coord := self.coords.coord_map.get(name)) is None:
        coords = sorted(self.coords.coord_map)
        msg = f"Coordinate '{name}' not found in Patch coordinates: {coords}"
        raise CoordError(msg)
    if require_evenly_sampled and not coord.evenly_sampled:
        raise CoordError(_uneven_message(name, coord, get_parent_code_name()))
    if require_sorted and not (coord.sorted or coord.reverse_sorted):
        extra = f"as required by {get_parent_code_name()}"  # adds caller name
        msg = f"Coordinate {name} is not sorted {extra}"
        raise CoordError(msg)
    return coord


def get_array(
    self: PatchType,
    name: str | None = None,
    require_sorted: bool = False,
    require_evenly_sampled: bool = False,
) -> np.ndarray:
    """
    Get an array associated with patch data or a coordinate.

    Parameters
    ----------
    name
        The name of the coordinate to fetch. If None return patch data.
    require_sorted
        If True, require the coordinate to be sorted or raise Error.
    require_evenly_sampled
        If True, require the coordinate to be evenly sampled or raise Error.

    Raises
    ------
    [`CoordError`](`dascore.exceptions.CoordError`) if the coordinate does
    not exist or does not meet the imposed requirements.

    Examples
    --------
    >>> import dascore as dc
    >>> patch = dc.get_example_patch()
    >>>
    >>> # Get the patch data array.
    >>> data = patch.get_array()  # same as patch.data
    >>>
    >>> # Get an array of distance values
    >>> distance_array = patch.get_array("distance")
    >>>
    >>> # Get an array of time values. Raise an error if they aren't sorted.
    >>> time_array = patch.get_array("time", require_sorted=True)

    See Also
    --------
    [Patch.get_coord](`dascore.Patch.get_coord`)
    """
    if name is None:
        return self.data
    coord = get_coord(
        self,
        name,
        require_sorted=require_sorted,
        require_evenly_sampled=require_evenly_sampled,
    )
    return coord.values


class RenameCoords(PatchProcessor):
    """
    Rename coordinate of Patch.

    Parameters
    ----------
    **kwargs
        The mapping from old names to new names

    Examples
    --------
    >>> import dascore as dc
    >>> pa = dc.get_example_patch()
    >>>
    >>> # rename dim "distance" to "fragrance"
    >>> pa2 = pa.rename_coords(distance='fragrance')
    >>> assert 'fragrance' in pa2.dims
    """

    # The renames arrive under whatever names the caller used.
    model_config = ConfigDict(extra="allow", frozen=True)

    def get_metadata(self, meta):
        """Return the coordinates under their new names; there is no kernel."""
        return meta.new(coords=meta.coords.rename_coord(**self.kwargs)), {}


class UpdateCoords(PatchProcessor):
    """
    Update the coordinates of a patch.

    Will either add new coordinates, or update existing ones.

    Parameters
    ----------
    kwargs
        The name of the coordinate (key) and coordinate values. Values
        can either be a sequence (eg array) or a single int. If an int
        is used it will create a non-coord.

    Examples
    --------
    >>> import numpy as np
    >>> import dascore as dc
    >>> pa = dc.get_example_patch()
    >>>
    >>> # Add 1 to all distance coords
    >>> new_dist = pa.coords.get_array('distance') + 1
    >>> pa2 = pa.update_coords(distance=new_dist)
    >>> assert np.allclose(pa2.coords.get_array('distance'), new_dist)
    """

    # The coordinates arrive under whatever names the caller used.
    model_config = ConfigDict(extra="allow", frozen=True)

    def get_metadata(self, meta):
        """Return the new coordinates; the data they label do not move."""
        return meta.new(coords=meta.coords.update(**self.kwargs)), {}


class DropCoords(PatchProcessor):
    """
    Drop one or more non-dimensional coordinates.

    Parameters
    ----------
    *coords
        One or more coordinates to drop. Each can be a coordinate name or
        a sequence of them.
    to_attrs
        If True, store each dropped coordinate's value as an attribute of
        the same name; each must hold one non-null value throughout, and
        its units are not kept. With no names given, every non-dimensional
        coordinate holding one value moves, skipping private coordinates
        and names the attrs reserve.

    Raises
    ------
    ParameterError
        If a named coordinate is a dimension.
    CoordError
        With `to_attrs`, if a named coordinate is absent, private, reserved
        by the attrs, or not one non-null value throughout.

    Examples
    --------
    >>> import numpy as np
    >>> import dascore as dc
    >>> pa = dc.get_example_patch("random_patch_with_lat_lon")
    >>> # Drop non-dimensional coordinate latitude
    >>> pa_no_lat = pa.drop_coords("latitude")
    >>> # A sequence of names works as well.
    >>> pa_no_lat = pa.drop_coords(["latitude"])
    >>> # Move a coordinate holding one value into the attrs.
    >>> ones = np.ones(pa.coord_shapes["distance"])
    >>> out = pa.update_coords(quality=("distance", ones)).drop_coords(
    ...     "quality", to_attrs=True
    ... )
    >>> assert out.attrs["quality"] == 1
    """

    coords: tuple[Any, ...] = ()
    to_attrs: bool = False

    @field_validator("coords", mode="before")
    @classmethod
    def _one_name(cls, value):
        """Say how a single coordinate name is spelled here."""
        return _refuse_one_name(cls, "coords", value)

    def get_metadata(self, meta):
        """Return the coordinates which survive; a dimension cannot go."""
        names = {x for coord in self.coords for x in iterate(coord)}
        if dim_coords := names & set(meta.dims):
            msg = f"Cannot drop dimensional coordinates: {dim_coords}"
            raise ParameterError(msg)
        if self.to_attrs:
            # An empty sequence names nothing; no names at all is the sweep.
            return _coords_to_attrs(meta, names if self.coords else None), {}
        # Only non-dimensional coordinates get here, so no axis is emptied
        # and the data are untouched: there is nothing for a kernel to do.
        coords, _ = meta.coords.drop_coords(*names)
        if coords is meta.coords:  # none of the named coords were here
            return meta, {}
        return meta.new(coords=coords), {}


def _attr_value(meta, name: str):
    """Return the lone value of a coord, or raise CoordError if it has none."""
    if name not in meta.coords.coord_map or name in meta.dims:
        msg = (
            f"Cannot move {name!r} to the attrs: it is not a non-dimensional "
            "coordinate."
        )
        raise CoordError(msg)
    # Fields, methods, and names the attrs rewrite are the attrs' own; a
    # private coord belongs to the operation which made it (eg stft).
    attrs = type(meta.attrs)  # a reader's attrs may declare more fields
    reserved = {"coords", "dims", "patch_id", "processing_id"}
    reserved |= set(meta.attrs.model_extra or {})  # never overwrite an attr
    if name in attrs.model_fields or hasattr(attrs, name) or name in reserved:
        msg = f"Cannot move {name!r} to the attrs: the attrs reserve that name."
        raise CoordError(msg)
    if name.startswith("_"):
        raise CoordError(f"Cannot move {name!r} to the attrs: it is private.")
    values = np.asarray(meta.coords.coord_map[name].values).reshape(-1)
    if not values.size or pd.isnull(values).any() or not np.all(values == values[0]):
        msg = (
            f"Cannot move {name!r} to the attrs: its values are not one non-null value."
        )
        raise CoordError(msg)
    # Times stay numpy scalars, as the other attrs hold them.
    value = values[0]
    return (
        value if values.dtype.kind in "mM" else getattr(value, "item", lambda: value)()
    )


def _coords_to_attrs(meta, names):
    """Return the metadata with the named coordinates (None: all that can) as attrs."""
    values = {}
    if names is not None:  # named: each must qualify
        for name in names:
            values[name] = _attr_value(meta, name)
    else:  # sweep: take whatever qualifies
        for name in meta.coords.coord_map:
            try:
                values[name] = _attr_value(meta, name)
            except CoordError:
                continue
    if not values:
        return meta
    coords, _ = meta.coords.drop_coords(*values)
    return meta.new(coords=coords, attrs=meta.attrs.update(**values))


class DropPrivateCoords(PatchProcessor):
    """
    Drop the coordinates whose names begin with an underscore.

    A dimension is kept, whatever its name, so the data are untouched.

    Examples
    --------
    >>> import numpy as np
    >>> import dascore as dc
    >>> pa = (
    ...     dc.get_example_patch("random_das")
    ...     .update_coords(_private=(None, np.array([1,2,3])))
    ... )
    >>> pa_no_private = pa.drop_private_coords()
    >>> assert "_private" not in pa_no_private.coords.coord_map
    """

    def get_metadata(self, meta):
        """Return the coordinates whose names are public, dimensions kept."""
        coords, _ = meta.coords.drop_private_coords()
        if coords is meta.coords:  # there were no private coords
            return meta, {}
        return meta.new(coords=coords), {}


class MakeBroadcastableTo(PatchProcessor):
    """
    Stretch a patch until it broadcasts against a shape.

    Parameters
    ----------
    shape
        The new shape the patch should be able to broadcast with.
    drop_coords
        If True, drop coords that need to be broadcasted up, otherwise
        only NonCoordinate dimensions can change shape.

    Examples
    --------
    >>> import dascore as dc
    >>> pa = dc.get_example_patch("random_das")
    >>> # Get a patch with non-coordinate dimensions
    >>> patch = pa.mean()
    >>> out = patch.make_broadcastable_to(shape=(2, 3))
    >>> assert out.shape == (2, 3)
    """

    shape: tuple[int, ...]
    drop_coords: bool = False

    def get_metadata(self, meta):
        """Return the stretched coordinates, and the shape to stretch to."""
        coords = meta.coords.make_broadcastable_to(
            self.shape, drop_coords=self.drop_coords
        )
        target = np.broadcast_shapes(meta.coords.shape, self.shape)
        return meta.new(coords=coords), {"shape": tuple(target)}

    def kernel(self, data, *, shape):
        """Return the data broadcast to the target shape."""
        return array_namespace(data).broadcast_to(data, shape)


class CoordsFromDf(PatchProcessor):
    """
    Update non-dimensional coordinate of a patch using a dataframe.

    Parameters
    ----------
    dataframe
        Table with a column matching in title to one of patch.dims along with other
        coordinates to associate with dimension. Example one column matching distance
        axis and then latitude and longitude attached to the distances.
    units
        Dictionary mapping column name in dataframe to its units.
    extrapolate
        If True, extrapolate outside provided range in dataframe.
    max_gap
        If given, positions between two neighbouring rows further apart than
        this (in the dimension's units) are NaN rather than interpolated,
        for tables that leave stretches unsurveyed.

    Examples
    --------
    >>> import dascore as dc
    >>> import pandas as pd
    >>> # get example patch and create example dataframe
    >>> pa = dc.get_example_patch()
    >>> distance = pa.coords.get_array("distance")[::10]
    >>> df = pd.DataFrame(distance, columns=['distance'])
    >>> df['x'] = df['distance'] * 3 + 10
    >>> df['y'] = df['distance'] * 2.5 - 10
    >>> # attach dataframe to patch, interpolating when needed. This
    >>> # adds coordinates x and y which are associated with dimension distance.
    >>> patch_with_coords = pa.coords_from_df(df)
    >>> # Leave channels NaN where neighbouring rows are over 50 m apart.
    >>> patch_with_gaps = pa.coords_from_df(df.iloc[[0, 1, -2, -1]], max_gap=50)

    Notes
    -----
    * Exactly one of the column names in the dataframe must map to one of
      the patch.dims. The other columns become new coordinates, set through
      [`update_coords`](`dascore.Patch.update_coords`). Overwriting an
      existing coordinate raises; drop it first with
      [`drop_coords`](`dascore.Patch.drop_coords`).

    * This function uses linear interpolation between the nearest two points
      to get values in patch coords that aren't in the dataframe. Row order
      does not matter, but each value of the dimension column may appear
      only once.

    """

    dataframe: pd.DataFrame
    # Typed loosely because a unit is written as a string or as a unit object.
    units: dict[str, Any] | None = None
    extrapolate: bool = False
    max_gap: float | None = None

    history = "method_name"

    def get_metadata(self, meta):
        """Return the coordinates the table interpolates onto a dimension."""
        dataframe = self.dataframe
        # match dataframe headings to dims
        anchor_dim = set(meta.dims) & set(dataframe.columns)
        if len(anchor_dim) != 1:
            msg = "Exactly one column has to match with an existing dimension"
            raise ParameterError(msg)

        # Get coordinates of axis being updated
        anchor_dim = next(iter(anchor_dim))
        axis_coords = meta.coords.get_array(anchor_dim)
        # Float before sorting, so numeric strings order by value and narrow
        # integers cannot wrap when gaps are measured.
        anchors = pd.to_numeric(dataframe[anchor_dim]).to_numpy(dtype=np.float64)
        order = np.argsort(anchors, kind="stable")
        dataframe, anchors = dataframe.iloc[order], anchors[order]
        if np.any(np.diff(anchors) == 0):
            msg = f"coords_from_df table has duplicate {anchor_dim} values."
            raise ParameterError(msg)
        unsurveyed = np.zeros(len(axis_coords), dtype=bool)
        if self.max_gap is not None:
            # Strictly inside an interval wider than max_gap.
            right = np.searchsorted(anchors, axis_coords, side="right")
            inner = (right > 0) & (right < len(anchors))
            wide = np.diff(anchors) > self.max_gap
            unsurveyed[inner] = wide[right[inner] - 1]
            unsurveyed &= ~np.isin(axis_coords, anchors)

        # make a dictionary from coordinates("(axis, coordinate array)") as input to
        # update_coords
        # coordinate array is an interpolation to match existing coords being updated
        new_coords = {}

        for coord in set(dataframe.columns) - {anchor_dim}:
            if self.extrapolate:
                f = interp1d(
                    anchors,
                    pd.to_numeric(dataframe[coord]),
                    fill_value="extrapolate",
                )
                values = f(axis_coords)
            else:
                values = np.interp(
                    axis_coords,
                    anchors,
                    pd.to_numeric(dataframe[coord]),
                    left=float("nan"),
                    right=float("nan"),
                )
            values[unsurveyed] = np.nan
            new_coords[coord] = (anchor_dim, values)

        if overwritten := sorted(set(new_coords) & set(meta.coords.coord_map)):
            msg = (
                f"coords_from_df cannot overwrite existing coordinates "
                f"{overwritten}. Drop them first with Patch.drop_coords, or set "
                "them with Patch.update_coords."
            )
            raise ParameterError(msg)
        # update_coords is the one setter; its metadata half records no history.
        out, _ = UpdateCoords(**new_coords).get_metadata(meta)
        # Only coordinates are named, so the conversion never scales data.
        if self.units is not None:
            out = out.new(coords=out.coords.convert_units(**self.units))
        return out, {}


def _check_coord_names(patch: PatchType, kwargs) -> None:
    """Refuse a name the patch has no coordinate for, naming what it has."""
    if not (invalid := set(kwargs) - set(patch.coords.coord_map)):
        return
    valid_list = sorted(patch.coords.coord_map)
    msg = (
        f"Coordinate(s) {sorted(invalid)} not found in patch coordinates: {valid_list}"
    )
    raise UnknownCoordinateError(msg)


def _dimension_indexers(coords, queries, **kwargs):
    """
    Return what a selection leaves, and the indexer along each dimension.

    [`select_indexers`](`dascore.core.CoordManager.select_indexers`) is the
    published form of this for plain selection; ordering and positional
    indexing need the same seam, which the manager only reaches through
    `_select`.
    """
    found: dict[str, Any] = {}
    out, _ = coords._select(queries, _indexers=found, **kwargs)
    return out, tuple(found.get(dim, slice(None)) for dim in coords.dims)


def _selected(data, indexer, copy=False):
    """Return the samples an indexer picks out of the data."""
    if indexer is None:  # nothing was filtered out
        return data
    out = _apply_union_indexers(indexer, data)
    # A lazy window holds no values yet, so there is nothing to copy.
    return out.copy() if copy and not isinstance(out, BaseLazyArray) else out


with warnings.catch_warnings():
    # Pydantic warns that a field named `copy` shadows `BaseModel.copy`, the
    # deprecated v1 method. The name is part of these operations' public
    # signatures and nothing here calls that method. Declared on the shared
    # base so the warning is dealt with once rather than at each operation.
    warnings.filterwarnings("ignore", 'Field name "copy"', UserWarning)

    class _Query(PatchProcessor):
        """What select, unselect and order share: a query per coordinate."""

        # The queries arrive under whatever coordinates the caller named.
        model_config = ConfigDict(extra="allow", frozen=True)

        copy: bool = False
        relative: bool = False
        samples: bool = False

        name = None
        history = None
        _positional_fields = ()

        def kernel(self, data, *, indexer=None):
            """Return the samples the query picks out."""
            return _selected(data, indexer, self.copy)

        def chunk_contract(self, dtype, plan):
            """Return a window for one range per axis, and none for anything else."""
            if (index := plan.get("indexer")) is None:
                return Unchanged()
            if all(isinstance(x, slice) and x.step in (None, 1) for x in index):
                return Window(tuple(index))
            return None


@compose_docstring(select_params=select_values_description)
class Select(_Query):
    """
    Return a subset of the patch.

    {select_params}

    `select` is DASCore's own selection, kept for backwards compatibility. Code
    written for xarray can use [`Patch.sel`](`dascore.Patch.sel`) for labels or
    [`Patch.isel`](`dascore.Patch.isel`) for sample positions instead. These methods
    preserve indexer order and repetitions and remove dimensions selected with scalar
    indexers. `select` preserves dimensions and filters values in source order.

    Parameters
    ----------
    copy
        Copy the result so it does not retain the original data array.
        Data not read yet stay unread and uncopied, so the result may keep
        its source.
    relative
        If True, select ranges are relative to the start of coordinate, if
        positive, or the end of the coordinate, if negative. The first bound
        remains the lower limit and the second the upper limit; if they
        cross after resolving the offsets, the selected patch is empty.
        A range of durations (timedeltas) along dates needs this; along
        numbers it is refused either way.
    samples
        If True, the query meaning is in samples.
    **kwargs
        Used to specify the coordinate on which data are selected.

    Examples
    --------
    >>> import numpy as np
    >>> from dascore.examples import get_example_patch
    >>> patch = get_example_patch()
    >>>
    >>> # Coordinate values and open bounds.
    >>> new_distance = patch.select(distance=(50, 300))
    >>> lt_dist = patch.select(distance=(..., 300))
    >>>
    >>> # One second from the start through one second before the end.
    >>> new_time = patch.select(time=(1, -1), relative=True)
    >>>
    >>> # Sample ranges and scalar sample indices.
    >>> new_distance1 = patch.select(distance=(..., 10), samples=True)
    >>> new_distance2 = patch.select(time=-1, samples=True)
    >>>
    >>> # Boolean masks and explicit coordinate values.
    >>> time = patch.get_array("time")
    >>> new_time_5 = patch.select(time=time > time[2])
    >>> distance = patch.get_array("distance")
    >>> new_distance_3 = patch.select(distance=distance[1::2])
    >>>
    >>> # Two coordinates of one dimension; the samples that both keep remain.
    >>> quality = distance % 10
    >>> rated = patch.update_coords(quality=("distance", quality))
    >>> near_and_good = rated.select(distance=(0, 99), quality=quality >= 5)

    Notes
    -----
    Selection filters values without reordering or repeating them; use
    [`Patch.order`](`dascore.Patch.order`) for those operations.

    Value ranges include both endpoints. Sample ranges are half-open like
    Python slices, so ``-1`` as a range end excludes the final sample while
    the scalar ``-1`` selects it:

      >>> import dascore as dc
      >>> patch = dc.get_example_patch()
      >>> len(patch.select(distance=(0, 10)).get_array("distance"))
      11
      >>> len(patch.select(time=(0, 10), samples=True).get_array("time"))
      10
      >>> len(patch.select(time=(0, -1), samples=True).get_array("time"))
      1999
      >>> len(patch.select(time=-1, samples=True).get_array("time"))
      1

    See Also
    --------
    [Patch.sel](`dascore.Patch.sel`) : Xarray-compatible label indexing.
    [Patch.isel](`dascore.Patch.isel`) : Xarray-compatible positional indexing.
    """

    __version__ = "1.1"
    _names_windows = True

    def get_metadata(self, meta):
        """Return the selected coordinates and the indexers behind them."""
        queries = self.model_extra or {}
        _check_coord_names(meta, queries)
        coords, indexer = _dimension_indexers(
            meta.coords, queries, relative=self.relative, samples=self.samples
        )
        # No slicing was performed, so the patch is its own answer.
        if coords == meta.coords:
            return meta, {}
        # A contiguous selection is still something the source can load.
        source = meta._source and meta._source.narrow(indexer)
        return meta.new(coords=coords, source=source), {"indexer": indexer}


class Isel(PatchProcessor):
    """
    Select sample positions with xarray-compatible dimension indexing.

    `isel` exists for xarray compatibility: it supports the `DataArray.isel`
    operations described below, so code written for xarray works on patches.
    [`Patch.select`](`dascore.Patch.select`), kept for backwards compatibility,
    has DASCore's tuple range notation, relative selections, and filtering that
    preserves dimensions and source order.

    Parameters
    ----------
    indexers
        Mapping of dimension names to integer positions, slices, or 1D integer
        arrays or boolean masks. Tuples raise; use a slice or a list.
        Supply this or keyword indexers.
    drop
        Drop coordinates made scalar by indexing. By default they are retained
        as scalar coordinates. Scalar indexers remove their dimension either way;
        use a one-element list to retain a length-one dimension.
    missing_dims
        How to handle absent dimensions: ``"raise"``, ``"warn"``, or ``"ignore"``.
    **indexers_kwargs
        Dimension indexers supplied as keywords.

    Notes
    -----
    Slices use Python's exclusive stop and support strides and negative indices.
    Evenly sampled slice results stay compact; floating coordinate values can
    differ from xarray by rounding relative to the original range, as with `select`.
    Arrays preserve order and repetitions; arrays on multiple dimensions select
    every combination of positions. Out-of-bounds scalar and array indices raise;
    slices clip to the available samples. Boolean masks must be 1D.
    Labelled xarray indexers and multidimensional indexer arrays are not supported.

    Associated coordinates follow the indexing: one along the indexed dimension
    becomes scalar, and one spanning other dimensions keeps those axes. Scalar
    indexers on every dimension give a scalar patch. Coordinates that were
    already scalar are kept even with ``drop=True``.

    Examples
    --------
    >>> import dascore as dc
    >>> patch = dc.get_example_patch()
    >>> window = patch.isel(time=slice(0, 100, 2), distance=[3, 1, 3])
    >>> assert window.shape == (3, 50)
    >>> channel = patch.isel(distance=3)
    >>> assert channel.dims == ("time",)
    >>> assert channel.get_array("distance").shape == ()

    See Also
    --------
    [Patch.sel](`dascore.Patch.sel`) : Xarray-compatible label indexing.
    [Patch.select](`dascore.Patch.select`) : Range filtering and relative selections.
    """

    # The indexers may also arrive as keywords, one per dimension.
    model_config = ConfigDict(extra="allow", frozen=True)

    # Typed loosely so `get_indexers` refuses anything else in its own words,
    # rather than a field validator refusing it in pydantic's.
    indexers: Any = None
    drop: bool = False
    missing_dims: str = "raise"

    history = None
    _names_windows = True

    def get_metadata(self, meta):
        """Return the indexed coordinates and the indexers behind them."""
        requested = get_indexers(
            self.indexers, self.model_extra or {}, meta.dims, self.missing_dims
        )
        coords, indexer = _dimension_indexers(
            meta.coords, requested, operation="isel", drop=self.drop
        )
        # Nothing was named, so nothing moves.
        if coords is meta.coords:
            return meta, {}
        source = meta._source and meta._source.narrow(indexer)
        return meta.new(coords=coords, source=source), {"indexer": indexer}

    def kernel(self, data, *, indexer=None):
        """Return the samples at the requested positions."""
        return _selected(data, indexer)


class Sel(PatchProcessor):
    """
    Select coordinate labels with xarray-compatible dimension indexing.

    `sel` exists for xarray compatibility: it supports the `DataArray.sel`
    operations described below, so code written for xarray works on patches.
    [`Patch.select`](`dascore.Patch.select`), kept for backwards compatibility,
    has DASCore's tuple range notation, relative selections, and filtering that
    preserves dimensions and source order.

    Parameters
    ----------
    indexers
        Mapping of dimension names to scalar labels, slices, or 1D label arrays.
        Tuples raise; use a slice or a list. Supply this or keyword indexers.
        Quantities convert to coordinate units.
    method
        ``None`` requires exact matches; ``"nearest"`` selects the nearest label.
    tolerance
        Maximum distance allowed for nearest matches, in coordinate units or as
        a quantity. Datetime tolerances are durations. Not supported with slices.
    drop
        Drop coordinates made scalar by indexing instead of retaining them.
        Scalar indexers remove their dimension regardless of this option.
    **indexers_kwargs
        Dimension indexers supplied as keywords.

    Notes
    -----
    Label slices include both endpoints. Arrays preserve order and repetitions,
    selecting every combination when several dimensions have array indexers.
    Missing scalar or array labels raise KeyError. Slices follow coordinate
    order, including descending coordinates, and require sliceable labels.
    Datetime strings follow pandas' partial-date selection rules.
    Evenly sampled coordinates stay compact during lookup and slicing.
    Floating slice labels can differ from xarray by rounding relative to the
    original range.
    Array/nearest lookup on long grids below floating-point resolution raises
    instead of expanding the grid to check whether every label is unique.

    This supports dimension coordinates, not arbitrary auxiliary coordinates or
    MultiIndexes. Labelled xarray indexers and multidimensional indexer arrays
    are not supported. Dimensions without labels use positional indexing.

    Associated and scalar coordinates are handled as in
    [`Patch.isel`](`dascore.Patch.isel`).

    Examples
    --------
    >>> import dascore as dc
    >>> patch = dc.get_example_patch()
    >>> window = patch.sel(distance=slice(10, 20))
    >>> assert window.shape[0] == 11
    >>> channel = patch.sel(distance=10.2, method="nearest", tolerance=0.5)
    >>> assert channel.get_array("distance") == 10

    See Also
    --------
    [Patch.isel](`dascore.Patch.isel`) : Xarray-compatible positional indexing.
    [Patch.select](`dascore.Patch.select`) : Range filtering and relative selections.
    """

    # The indexers may also arrive as keywords, one per dimension.
    model_config = ConfigDict(extra="allow", frozen=True)

    # Typed loosely so each is refused where it is used, in that code's own
    # words: `get_indexers` for the indexers, `get_metadata` for the method.
    indexers: Any = None
    method: Any = None
    tolerance: Any = None
    drop: bool = False

    history = None
    _names_windows = True

    def get_metadata(self, meta):
        """Resolve each label to a position, then index by position."""
        if self.method not in (None, "nearest"):
            raise ValueError("method must be None or 'nearest'.")
        requested = get_indexers(self.indexers, self.model_extra or {}, meta.dims)
        positions = {
            dim: label_indexer(
                meta.coords.get_coord(dim), value, self.method, self.tolerance
            )
            for dim, value in requested.items()
        }
        return Isel(indexers=positions, drop=self.drop).get_metadata(meta)

    def kernel(self, data, *, indexer=None):
        """Return the samples the labels resolved to."""
        return _selected(data, indexer)


class Unselect(_Query):
    """
    Return the patch outside a selection.

    The complement of [`Patch.select`](`dascore.Patch.select`): it takes
    the same selectors and removes the samples that selection would have
    kept. With one coordinate named that is exactly the complement; with
    several, each is complemented on its own — see the note below.

    Parameters
    ----------
    copy
        Copy the result so it does not retain the original data array.
        Data not read yet stay unread and uncopied, so the result may keep
        its source.
    relative
        If True, unselect ranges are relative to the start of coordinate, if
        positive, or the end of the coordinate, if negative.
    samples
        If True, the query meaning is in samples.
    **kwargs
        Used to specify the coordinate on which data are unselected.

    Examples
    --------
    >>> import dascore as dc
    >>> from dascore.examples import get_example_patch
    >>> patch = get_example_patch()
    >>>
    >>> # Drop meters 50 to 300, keeping what lies outside them.
    >>> outside = patch.unselect(distance=(50, 300))
    >>>
    >>> # Drop the first ten distance samples.
    >>> trimmed = patch.unselect(distance=(..., 10), samples=True)

    Notes
    -----
    - Removing a range from the middle of a coordinate leaves a gap in
      it, so the coordinate becomes segments, one per stretch kept on its
      original step (past `max_index_runs`, one list of labels with no
      step), as `select` leaves them. That is exactly what
      [`Spool.unselect`](`dascore.core.spool.Spool.unselect`) refuses the
      patches' *own* coordinates for: at spool level the complement of a
      range is a hole in every patch rather than a choice between
      patches. The coordinates an attached inventory defines along the
      fiber it does accept, since removing one of those chooses which
      channels a patch holds.

    - Each named coordinate is complemented on its own. Selecting on two
      coordinates keeps the samples in both ranges, and everything
      outside that is a frame around them rather than a block, which no
      array can hold — so `unselect` removes each named range instead,
      which is the part of the complement that is expressible. Two
      coordinates along one dimension therefore both take their range
      out of it, leaving what neither removed.
    """

    __version__ = "1.1"

    def get_metadata(self, meta):
        """Return what selecting the complement of each range leaves."""
        queries = self.model_extra or {}
        _check_coord_names(meta, queries)
        keep: dict[str, np.ndarray] = {}
        for name, value in queries.items():
            coord = meta.coords.coord_map[name]
            dims = meta.coords.dim_map[name]
            if len(dims) != 1:
                msg = (
                    f"Coordinate {name!r} spans {list(dims)}, so removing a range "
                    "of it does not name samples of one dimension to drop."
                )
                raise PatchCoordinateError(msg)
            # Asking select itself which samples it would keep is what stops
            # the two from drifting: one selector cannot come to mean
            # different things in select and its complement.
            _, indexer = coord.select(
                value, relative=self.relative, samples=self.samples
            )
            selected = np.zeros(len(coord), dtype=bool)
            selected[indexer] = True
            keep[dims[0]] = keep.get(dims[0], True) & ~selected
        # Kept as sample numbers along each dimension rather than as a mask
        # per coordinate: a dimension carrying no values of its own takes
        # samples where it would refuse an array.
        # Typed as the selectors they are: each key is a coordinate name, so
        # the values never land on select's own bool fields.
        trims: dict[str, Any] = {
            dim: np.flatnonzero(mask) for dim, mask in keep.items()
        }
        # select leaves each stretch kept its own segment, as removing
        # samples does, up to `max_index_runs`
        return Select(**trims, samples=True).get_metadata(meta)


class Order(_Query):
    """
    Re-order the patch contents based on coordinate values or indices.

    Parameters
    ----------
    copy
        Copy the result so it does not retain the original data array.
        Data not read yet stay unread and uncopied, so the result may keep
        its source.
    relative
        If True, order values are relative to the start/end of the coordinates.
    samples
        If True, the values are indices along the coordinate rather than
        values in it.
    **kwargs
        Used to specify the coordinate and values on which the coordinates
        are ordered.

    Examples
    --------
    >>> import dascore as dc
    >>> from dascore.examples import get_example_patch
    >>> patch = get_example_patch()
    >>>
    >>> # Sub-select only a section of the distance and ensure order.
    >>> dist = patch.get_array("distance")
    >>> new_dist = dist[1:5][::-1]
    >>> patch_1 = patch.order(distance=new_dist)
    >>>
    >>> # Get duplicate the first time row or column
    >>> patch_2 = patch.order(time=[0, 0, 0], samples=True)

    Notes
    -----
    - This function is similar to [`Patch.select`](`dascore.Patch.select`)
      but it will also change the patch order to match the inputs exactly.
      If there are repeated values in the requested values or in the patch
      coordinate arrays, the data will end up being repeated as well.
    - Values (or, with `samples`, positions) the coordinate does not hold
      raise a [`CoordError`](`dascore.exceptions.CoordError`).
    """

    __version__ = "1.1"

    def get_metadata(self, meta):
        """Return the re-ordered coordinates and the indexers behind them."""
        queries = self.model_extra or {}
        _check_coord_names(meta, queries)
        coords, indexer = _dimension_indexers(
            meta.coords,
            queries,
            operation="order",
            relative=self.relative,
            samples=self.samples,
        )
        return meta.new(coords=coords), {"indexer": indexer}


class Transpose(PatchProcessor):
    """
    Transpose the data array to any dimension order desired.

    Parameters
    ----------
    *dims
        Dimension names which define the new data axis order.
        Can also include ... to indicate dimensions that should be left
        alone.

    Examples
    --------
    >>> import dascore # import dascore library
    >>> pa = dascore.get_example_patch() # generate example patch
    >>>
    >>> # Transpose the time and data array dimensions in the example patch
    >>> out = pa.transpose("time", "distance")
    >>>
    >>> # Set "distance" as the last dimension
    >>> out = pa.transpose(..., "distance")
    >>>
    >>> # Set distance as the first dimension.
    >>> out = pa.transpose("distance", ...)
    """

    # Typed loosely because `...` is a legal element: `transpose(...,
    # "distance")` means "distance last, the rest as they were".
    dims: tuple[Any, ...] = ()

    history = None

    @field_validator("dims", mode="before")
    @classmethod
    def _one_name(cls, value):
        """Say how a single dimension name is spelled here."""
        return _refuse_one_name(cls, "dims", value)

    def get_metadata(self, meta):
        """Return the coordinates in their new order, and the permutation."""
        old_dims = meta.dims
        named = [x for x in self.dims if x is not ...]
        if invalid := set(named) - set(old_dims):
            msg = (
                f"Dimension(s) {sorted(invalid)} not found in Patch "
                f"dimensions: {sorted(old_dims)}"
            )
            raise ParameterError(msg)
        coords = meta.coords.transpose(*self.dims)
        if coords is meta.coords:
            return meta, {}
        axes = tuple(old_dims.index(x) for x in coords.dims)
        return meta.new(coords=coords), {"axes": axes}

    def kernel(self, data, *, axes=()):
        """Return the data with its axes permuted, or as it was."""
        if axes == tuple(range(len(axes))):
            return data
        return array_namespace(data).permute_dims(data, axes)


class AppendDims(PatchProcessor):
    """
    Insert dimensions at the end of the patch.

    Parameters
    ----------
    *empty_dims
        Used to pass the name of empty dimensions.
    **dim_kwargs
        Used to pass keys (new dim names) and values. Values can either be
        an int specifying the length of the new dimension or a sequence
        specifying the coordinate values. If an int is used, the new dimension
        will be a non-coordinate dimension.

    Examples
    --------
    >>> import dascore as dc
    >>> patch = dc.get_example_patch()
    >>>
    >>> # Add two dummy dimensions to patch named "end" and "stop"
    >>> new = patch.append_dims("end", "stop")
    >>>
    >>> # Add a dummy dimension called "face" to end of patch
    >>> # which has a coordinate value of [1].
    >>> new = patch.append_dims(face=[1])
    >>>
    >>> # Same thing as above, but with a larger coords which broadcasts
    >>> # the data to shape appropriate to mach coordinates.
    >>> new = patch.append_dims(face=[1, 2])
    >>>
    >>> # Add a dummy dimension of length 3 to end of patch.
    >>> # the data to shape appropriate to mach coordinates.
    >>> new = patch.append_dims(face=3)

    Notes
    -----
    - This tries to be more simple than numpy and xarray's expand_dims.
    - Use [`Patch.transpose`](`dascore.Patch.transpose`) to re-arrange dimensions.
    - If dimension with the same name already exists nothing will happen.
    """

    # Every dimension arrives under its own name; see `from_names`.
    model_config = ConfigDict(extra="allow", frozen=True)

    history = None

    @classmethod
    def from_names(cls, empty_dims, dim_kwargs) -> Self:
        """
        Return the operation for bare dimension names and named values.

        A bare name is a dimension of length one, which is what the keyword
        form spells as `name=1`, so the two are one mapping here. They are
        merged by this method rather than declared as a field because a
        field named for the varargs would swallow
        `append_dims(empty_dims=[1, 2])`, which asks for a dimension *named*
        `empty_dims`. Keywords win over bare names.
        """
        # Checked before the merge: a name is about to become a keyword,
        # and CPython's complaint about that ("keywords must be strings",
        # or "unhashable type") names neither this operation nor the value.
        if bad := [x for x in empty_dims if not isinstance(x, str)]:
            msg = (
                f"append_dims names dimensions with strings; got {bad!r}. "
                "Give a dimension values with `append_dims(name=values)`."
            )
            raise ParameterError(msg)
        return cls(**{**dict.fromkeys(empty_dims, 1), **dim_kwargs})

    def get_metadata(self, meta):
        """Return the longer coordinates, and the shape they describe."""
        # Remove duplicate dims and convert non ints to arrays.
        kwargs = {
            i: (i, np.atleast_1d(v) if not isinstance(v, int) else v)
            for i, v in self.kwargs.items()
            if i not in meta.dims
        }
        # Nothing to do.
        if not kwargs:
            return meta, {}
        ndim = len(meta.dims)
        axes = tuple(range(ndim, ndim + len(kwargs)))
        lengths = tuple(
            cdata if isinstance(cdata, int) else len(cdata)
            for _, cdata in kwargs.values()
        )
        coords = meta.coords.update(**kwargs)
        shape = tuple(meta.coords.shape) + lengths
        return meta.new(coords=coords), {"axes": axes, "shape": shape}

    def kernel(self, data, *, axes=(), shape=()):
        """Return the data stretched over the dimensions which were added."""
        if not axes:
            return data
        xp = array_namespace(data)
        added = (1,) * len(axes)
        return xp.broadcast_to(xp.reshape(data, (*data.shape, *added)), shape)


class Squeeze(PatchProcessor):
    """
    Return a new object with len one dimensions flattened.

    Parameters
    ----------
    dim
        Selects a subset of the length one dimensions. If a dimension
        is selected with length greater than one, an error is raised.
        If None, all length one dimensions are squeezed.

    Raises
    ------
    CoordError
        If a selected dimension does not exist or has more than one sample.
    ParameterError
        If squeezing would remove every dimension from the patch.

    Examples
    --------
    >>> import dascore as dc
    >>> import numpy as np
    >>> patch = dc.get_example_patch()
    >>>
    >>> # Create a patch with a length-1 dimension by selecting time slice
    >>> time_array = patch.coords.get_array("time")
    >>> single_time = patch.select(time=(time_array[0], time_array[0]))
    >>>
    >>> # Squeeze the length-1 time dimension
    >>> squeezed = single_time.squeeze(dim="time")
    """

    dim: Any = None

    def get_metadata(self, meta):
        """Return the shorter coordinates, and the axes which go with them."""
        coords = meta.coords.squeeze(self.dim)
        # Nothing to squeeze; the coord manager returned itself.
        if coords is meta.coords:
            return meta, {}
        if not coords.dims:
            msg = "Cannot squeeze all dimensions; at least one dimension must remain."
            raise ParameterError(msg)
        if self.dim is None:
            axes = tuple(i for i, x in enumerate(meta.coords.shape) if x == 1)
        else:
            axes = tuple(meta.coords.get_axis(x) for x in iterate(self.dim))
        return meta.new(coords=coords), {"axes": axes}

    def kernel(self, data, *, axes=()):
        """Return the data without the axes which were squeezed out."""
        if not axes:
            return data
        return array_namespace(data).squeeze(data, axis=axes)


class AddDistanceTo(PatchProcessor):
    """
    Calculate the distance to "origin" and create new coordinate.

    A new coordinate called `origin_distance` (or another name controlled
    by the pre-fix argument) is added to the output patch to specify the
    exact distance. Coordinates representing the origin location
    (eg origin_x, origin_y, origin_z) are also added as non-associated
    coordinates.

    Parameters
    ----------
    origin
        A series which contains index names that overlap with patch coordinates.
        All the referenced coordinates must be associated with the same
        dimension.
    ord
        Controls the norm type. Default is Frobenius norm, see the norm
        function of numpy.linalg for supported options.
    prefix
        The prefix name for the added coordinates and attributes.

    Examples
    --------
    >>> import pandas as pd
    >>>
    >>> import dascore as dc
    >>>
    >>> # Add a coordinate specifying the distance to a theoretical shot.
    >>> shot = pd.Series({"x": 10, "y": 10, "z": 0})
    >>> patch = dc.get_example_patch("random_patch_with_xyz")
    >>> patch_with_origin_dist = patch.add_distance_to(shot)
    >>> # Now the new coordinates of distance and shot origin exist.
    >>> dist = patch_with_origin_dist.get_array("origin_distance")
    >>> origin_x = patch_with_origin_dist.get_array("origin_x")
    >>>
    >>> # Of course, the new coordinate can be used for sorting.
    >>> sorted_patch = patch_with_origin_dist.sort_coords("origin_distance")
    """

    origin: Any
    ord: Any = None
    prefix: Any = "origin"

    def get_metadata(self, meta):
        """Return the metadata with the distance and origin coordinates added."""
        origin, coords = self.origin, meta.coords
        # Ensure all index values are represented in coord map.
        if missing_coords := (set(origin.index) - set(coords.coord_map)):
            msg = f"Indices {missing_coords} are not patch coordinates."
            raise PatchError(msg)
        # Ensure all coordinates have the same associated dimension.
        associated_dims = {coords.dim_map[x] for x in origin.index}
        if len(associated_dims) > 1:
            dims = {i: v for i, v in coords.dim_map.items() if i in origin.index}
            msg = (
                "All coordinate must be associated with the same dimension to "
                f"calculate distance. Relevant dimension mappings are {dims}"
            )
            raise PatchError(msg)
        # Create 2d arrays from coords and origin.
        coord_array = np.stack([coords.get_array(x) for x in origin.index], axis=1)
        origin_array = np.atleast_2d(origin.values)
        # Translate coords to origin and take norm.
        distance = np.linalg.norm(origin_array - coord_array, axis=1, ord=self.ord)
        dims = next(iter(associated_dims))
        prefix = self.prefix
        new = {f"{prefix}_{i}": (None, np.atleast_1d(v)) for i, v in origin.items()}
        new[f"{prefix}_distance"] = (dims, distance)
        # update_coords' metadata half: the one setter, recording no second
        # history entry for part of this operation.
        return UpdateCoords(**new).get_metadata(meta)


def get_axis(self: PatchType, dim: str) -> int:
    """
    Get the axis corresponding to a Patch dimension. Raise error if not found.

    Parameters
    ----------
    self
        The Patch object.
    dim
        The dimension name.

    Examples
    --------
    >>> import dascore as dc
    >>> patch = dc.get_example_patch()
    >>>
    >>> axis = patch.get_axis("time")
    >>> assert axis == patch.get_axis("time")
    """
    return self.coords.get_axis(dim)


def split_gaps(self: PatchType) -> dc.Spool:
    """
    Split the patch into contiguous patches.

    The patch splits between its coordinates' segments; one list of
    irregular labels stays one piece. Two dimensions of several segments
    give one piece per pair of segments. Each output is a view of the
    patch's data; a patch without gaps comes back unchanged. A spool holds
    a patch with gaps whole, so this is the one way to split it.

    Parameters
    ----------
    self
        The Patch object.

    Examples
    --------
    >>> import numpy as np
    >>> import dascore as dc
    >>> from dascore.core.coords import concat_coords, get_coord
    >>>
    >>> # A patch whose distance coordinate has a gap.
    >>> dist = concat_coords(
    ...     get_coord(start=0.0, stop=10.0, step=1.0),
    ...     get_coord(start=15.0, stop=25.0, step=1.0),
    ... )
    >>> patch = dc.Patch(
    ...     data=np.zeros((len(dist), 5)),
    ...     coords={"distance": dist, "time": dc.to_datetime64(np.arange(5))},
    ...     dims=("distance", "time"),
    ... )
    >>> spool = patch.split_gaps()
    >>> assert len(spool) == 2
    """
    windows = []  # each dimension's (start, stop) per segment
    for coord in (self.get_coord(x) for x in self.dims):
        runs = isinstance(coord, BaseNumericCoord)
        starts = coord._run_offsets().tolist() if runs else [0]
        windows.append(list(zip(starts, [*starts[1:], coord.shape[0]], strict=True)))
    if all(len(x) == 1 for x in windows):
        return dc.spool([self])
    pieces = [
        self.select(samples=True, **dict(zip(self.dims, window, strict=True)))
        for window in itertools.product(*windows)
    ]
    return dc.spool(pieces)


def _fill_scalar(value, dtype) -> np.ndarray:
    """The fill value as the data's dtype, raising if the cast changes it."""
    ref = np.asarray(value)
    try:
        with np.errstate(invalid="ignore", over="ignore"):
            cast = ref.astype(dtype)
        same = bool(pd.isnull(ref) and pd.isnull(cast)) or bool(cast == ref)
        if not same and cast.dtype.kind in "fc":
            # a float may round the value, but never overflow it to inf
            tol = np.finfo(cast.dtype).resolution
            same = bool(np.isfinite(cast) and np.isclose(cast, ref, rtol=tol, atol=0))
    except (TypeError, ValueError, OverflowError):
        same = False
    if not same:
        msg = (
            f"Cannot fill data of dtype {np.dtype(dtype)} with {value!r}. Pass "
            "a value of that dtype, such as 0, or cast the data first "
            "(eg to float for NaN)."
        )
        raise ParameterError(msg)
    return cast


def _place_blocks(data, axis: int, length: int, blocks, fill) -> np.ndarray:
    """Copy each ``(source start, source stop, target start)`` block; fill the rest."""
    shape = list(data.shape)
    shape[axis] = length
    out = np.empty(shape, dtype=data.dtype)
    index = partial(broadcast_for_index, len(shape), axis)
    end = 0
    for start, stop, target in blocks:
        out[index(slice(end, target))] = fill
        end = target + stop - start
        out[index(slice(target, end))] = data[index(slice(start, stop))]
    out[index(slice(end, None))] = fill
    return out


def _fill_riders(coords, dim: str, length: int, blocks, action: str):
    """
    The coordinates, and riders along ``dim`` placed as the data is (NaN/NaT).

    Blocks filling nothing can still cut ``dim`` (a window of a fill), which
    cuts the riders as a selection does.
    """
    riders = {}
    if sum(stop - start for start, stop, _ in blocks) == length:  # none filled
        start, stop = (blocks[0][0], blocks[-1][1]) if blocks else (0, 0)
        if (start, stop) != (0, len(coords.coord_map[dim])):
            coords = coords.select(samples=True, **{dim: (start, stop)})[0]
        return coords, riders
    for name, dims in coords.dim_map.items():
        kind = coords.coord_map[name].dtype.kind
        edge = name in (f"{dim}_start", f"{dim}_stop")
        if name == dim or dim not in dims or edge or kind not in "fcMm":
            continue
        coord = coords.coord_map[name]
        fill = np.array("NaT", coord.dtype) if kind in "Mm" else np.nan
        placed = _place_blocks(coord.values, dims.index(dim), length, blocks, fill)
        riders[name] = (dims, coord.update(data=placed))  # keeping its units
    return coords.drop_coords(*riders)[0].drop_associated(dim, action), riders


class FillGaps(PatchProcessor):
    """
    Fill the gaps between a dimension's segments with a constant value.

    Joins segments onto one grid, on the earlier segment's step, and writes
    `fill_value` where no sample sits, so a segmented coordinate (from
    [`Spool.concatenate`](`dascore.Spool.concatenate`), or
    [`Patch.select`](`dascore.Patch.select`) with a mask removing samples)
    becomes one grid, unless a limit leaves wider gaps as segment
    boundaries.

    Parameters
    ----------
    patch
        The patch to fill.
    *args
        The dimension to fill, eg `patch.fill_gaps("time")`.
    fill_value
        The value written at filled positions. It must fit the data's
        dtype: NaN cannot fill integer data, so pass an integer or cast
        the data to float first.
    samples
        If True, the limit given with the dimension counts missing samples.
    **kwargs
        The dimension and the widest hole to fill, eg `time=10` fills holes
        missing up to ten seconds of samples and leaves wider ones as seams.
        A hole's width is its missing samples times the step, one step less
        than the jump between the labels either side. Give the limit in the
        coordinate's units (seconds for time), or as a quantity or
        timedelta; None fills every hole.

    Notes
    -----
    The segment after each gap filled moves onto the grid of the one before
    it, to the positions nearest its labels, by under half a step; a move
    beyond the rounding of a float label warns, saying how far. A segment
    whose samples do not fit consecutive positions of that grid within half
    a step (another step, or labels with none) raises: resample or snap it
    first. So does a fill value the data's dtype cannot hold.

    Non-dimensional coordinates along the dimension take NaN (NaT for
    times) at the filled positions; those of other dtypes are dropped with
    a warning.

    Examples
    --------
    >>> import numpy as np
    >>> import dascore as dc
    >>> from dascore.core.coords import concat_coords, get_coord
    >>>
    >>> # A patch whose distance coordinate misses three samples.
    >>> dist = concat_coords(
    ...     get_coord(start=0.0, stop=5.0, step=1.0),
    ...     get_coord(start=8.0, stop=10.0, step=1.0),
    ... )
    >>> patch = dc.Patch(
    ...     data=np.ones((len(dist), 3)),
    ...     coords={"distance": dist, "time": dc.to_datetime64(np.arange(3))},
    ...     dims=("distance", "time"),
    ... )
    >>> filled = patch.fill_gaps("distance")
    >>> assert filled.shape == (10, 3)
    >>> assert np.isnan(filled.data[5:8]).all()
    >>>
    >>> # Fill only holes of at most two missing samples: this one stays.
    >>> assert patch.fill_gaps(distance=2, samples=True).shape == patch.shape
    >>>
    >>> # Fill with zeros instead of NaN.
    >>> assert (patch.fill_gaps("distance", fill_value=0).data[5:8] == 0).all()
    """

    args: Any = ()
    fill_value: Any = np.nan
    samples: Any = False

    model_config = ConfigDict(extra="allow")
    _positional_fields = ()

    def get_metadata(self, meta):
        """Return the filled grid, and where each run of samples lands on it."""
        extras = self.model_extra or {}
        dim, axis, limit = get_dim_axis_value(meta, args=self.args, kwargs=extras)[0]
        layout = _fill_layout(meta.get_coord(dim), limit, samples=self.samples)
        if layout is None:
            return meta, {"axis": axis, "length": None, "blocks": None}
        coord, blocks, moved = layout
        if moved:
            msg = (
                f"Filling gaps along {dim!r} moved the samples after a gap by "
                f"up to {moved:.3g} of a step, onto the grid before it."
            )
            warnings.warn(msg, UserWarning, stacklevel=3)
        coords, riders = _fill_riders(
            meta.coords, dim, len(coord), blocks, "Filling gaps along"
        )
        out = meta.new(coords=coords._update_grid(dim, **{dim: coord}).update(**riders))
        return out, {"axis": axis, "length": len(coord), "blocks": blocks}

    def numpy_kernel(self, data, *, axis, length, blocks):
        """Return the runs placed on the grid with the fill value between them."""
        if blocks is None:
            return data
        fill = _fill_scalar(self.fill_value, data.dtype)
        return _place_blocks(data, axis, length, blocks, fill)


def _check_unstack_names(meta, dim: str, names: tuple) -> None:
    """Refuse names which can't become the dimensions a dimension is split into."""
    coords = meta.coords
    _check_coord_names(meta, names)
    if not names or len(set(names)) < len(names):
        msg = f"unstack needs one or more different coordinate names, not {names}."
        raise ParameterError(msg)
    if taken := [x for x in names if x in coords.dims]:
        msg = f"Cannot unstack {dim!r} by {taken}: already dimensions of the patch."
        raise ParameterError(msg)
    if other := {x: coords.dim_map[x] for x in names if coords.dim_map[x] != (dim,)}:
        msg = (
            f"Cannot unstack {dim!r} by coordinates which do not run along it "
            f"alone. The dimensions of each are: {other}."
        )
        raise ParameterError(msg)
    if unset := [x for x in names if pd.isnull(coords.get_array(x)).any()]:
        msg = f"Cannot unstack {dim!r} by {unset}: not every row has a value."
        raise ParameterError(msg)


def _rows_of_cells(coords, dim: str, names, labels, codes) -> np.ndarray:
    """Return the row which goes to each cell, -1 where none does."""
    order = np.arange(len(codes[0]))
    rows = np.full([len(x) for x in labels], -1)
    rows[codes] = order
    last = rows[codes]
    if (shared := last != order).any():
        mates = np.flatnonzero(last == last[shared][0])
        ids = coords.get_array(dim)
        told = ", ".join(f"{x} ({ids[x]})" for x in mates[:5])
        cell = ", ".join(f"{x}={coords.get_array(x)[mates[0]]}" for x in names)
        msg = (
            f"Cannot unstack {dim!r}: {len(mates)} rows share the cell {cell}, "
            f"such as rows {told}. Also name a coordinate which tells them apart, "
            "or keep only one of them."
        )
        raise ParameterError(msg)
    return rows


def _take_cells(data, axis: int, rows: np.ndarray, fill):
    """Split an axis over the cells of `rows`; a negative row is an empty cell."""
    index = partial(broadcast_for_index, data.ndim, axis)
    out = data[index(np.maximum(rows, 0))]
    if (empty := rows < 0).any():
        out[index(empty)] = fill
    return out


def _one_value_each(values, axis: int, first, codes):
    """
    Return the one value each label has along an axis, None if one has several.

    `codes` is the label of each row, and `first` the first row of each label.
    """
    out = values.take(first, axis)
    spread = out.take(codes, axis)
    same = (spread == values) | (pd.isnull(spread) & pd.isnull(values))
    return out if same.all() else None


def _coord_cells(values, axis: int, rows):
    """Return a coordinate's values in their cells, None if its dtype has no blank."""
    kind = values.dtype.kind
    if (rows < 0).any() and kind not in "UfcMm":
        return None
    fill = "" if kind == "U" else _get_nullish(values.dtype)
    return _take_cells(values, axis, rows, fill)


class Unstack(PatchProcessor):
    """
    Split a dimension into several, by coordinates which run along it.

    For example, a patch of `(seed_id, time)`, with a row for each channel of
    each station, becomes one of `(station, channel, time)`. The sorted unique
    values of each coordinate label its new dimension, and each row goes to the
    cell of its values.

    Parameters
    ----------
    patch
        The patch whose dimension is split.
    fill_value
        The value of cells no row goes to. It must fit the data's dtype: NaN
        cannot fill integer data, so pass an integer or cast the data to float
        first. Not used if every cell has a row.
    **kwargs
        The dimension to split, and the names of the coordinates along it which
        become dimensions in its place, eg `seed_id=("station", "channel")`. A
        single name replaces the dimension and sorts its rows.

    Raises
    ------
    ParameterError
        If a name is not a coordinate along the dimension alone, two rows share
        a cell, or a cell is empty and the data can't hold `fill_value`.

    Notes
    -----
    - The labels of the old dimension are kept as a coordinate over the new ones.
      Any other coordinate along the old dimension goes along the first new one
      if each of its labels has one value, and over all of them otherwise.
    - In an empty cell, such a coordinate is NaN, NaT or, for text, blank. One
      whose dtype has no such value (integers, booleans) is dropped with a
      warning.
    - Two rows share a cell when, for example, a station has two location codes:
      also name `"location"`, or select one first. A channel with a gap can also
      have two rows; [`Spool.fill_gaps`](`dascore.Spool.fill_gaps`) joins them
      before they are stacked.
    - A lazy patch stays lazy. A selection from the result reads only its own
      window along the other dimensions, and every row from the first to the last
      it needs. With rows sorted by station, then channel, one station reads only
      its own rows, and one channel of all stations also the rows between.

    Examples
    --------
    >>> import numpy as np
    >>> import dascore as dc
    >>>
    >>> # Three channels; station BZ has no HHN.
    >>> patch = dc.Patch(
    ...     data=np.arange(12.0).reshape(3, 4),
    ...     dims=("seed_id", "time"),
    ...     coords={
    ...         "seed_id": ["UU.AR.01.HHN", "UU.AR.01.HHZ", "UU.BZ.01.HHZ"],
    ...         "time": dc.to_datetime64(np.arange(4)),
    ...         "station": ("seed_id", ["AR", "AR", "BZ"]),
    ...         "channel": ("seed_id", ["HHN", "HHZ", "HHZ"]),
    ...     },
    ... )
    >>> cube = patch.unstack(seed_id=("station", "channel"))
    >>> assert cube.dims == ("station", "channel", "time")
    >>> assert cube.shape == (2, 2, 4)
    >>>
    >>> # The cell without a row is filled, and has a blank id.
    >>> assert np.isnan(cube.data[1, 0]).all()
    >>> assert cube.get_array("seed_id")[1].tolist() == ["", "UU.BZ.01.HHZ"]
    """

    fill_value: Any = np.nan

    model_config = ConfigDict(extra="allow")
    _positional_fields = ()

    def get_metadata(self, meta):
        """Return the coordinates over the new dimensions, and each cell's row."""
        coords = meta.coords
        dim, axis, value = get_dim_axis_value(meta, kwargs=self.model_extra or {})[0]
        names = tuple(iterate(value))
        _check_unstack_names(meta, dim, names)
        uniques = [np.unique(coords.get_array(x), True, True) for x in names]
        labels, firsts, codes = zip(*uniques, strict=True)
        rows = _rows_of_cells(coords, dim, names, labels, codes)
        new, lost = {}, []
        for name, dims in coords.dim_map.items():
            coord = coords.coord_map[name]
            if name in names:
                dims, coord = (name,), coord.new(values=labels[names.index(name)])
            elif name == dim and coord._partial:  # it has no labels to keep
                continue
            elif dim in dims:
                at, over, values = dims.index(dim), names[:1], None
                if name != dim:  # the old labels name cells, so go over them all
                    values = _one_value_each(coord.values, at, firsts[0], codes[0])
                if values is None:
                    over, values = names, _coord_cells(coord.values, at, rows)
                if values is None:
                    lost.append(name)
                    continue
                dims = (*dims[:at], *over, *dims[at + 1 :])
                coord = coord.new(values=values)
            new[name] = (dims, coord)
        if lost:
            _warn_dropped(dim, lost, "Unstacking")
        dims = (*coords.dims[:axis], *names, *coords.dims[axis + 1 :])
        out = meta.new(coords=get_coord_manager(new, dims=dims))
        return out, {"axis": axis, "rows": rows}

    def numpy_kernel(self, data, *, axis, rows):
        """Return each row in its cell, and the fill value in empty ones."""
        return _take_cells(data, axis, rows, self._fill(rows, data.dtype))

    def chunk_contract(self, dtype, plan):
        """Return which rows cells need; a fill the dtype can't hold raises now."""
        self._fill(plan["rows"], dtype)
        return Cells(**plan)

    def _fill(self, rows, dtype):
        """Return the fill value in the data's dtype, None if no cell is empty."""
        return _fill_scalar(self.fill_value, dtype) if (rows < 0).any() else None

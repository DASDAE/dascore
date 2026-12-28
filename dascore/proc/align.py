"""
Functions to align patches based on some criterion.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from pydantic import ConfigDict

from dascore.compat import ndarray
from dascore.core.coords import get_compatible_values
from dascore.core.processor import PatchProcessor
from dascore.exceptions import ParameterError
from dascore.proc.basic import _padded_coord
from dascore.utils.array_api import _result_dtype
from dascore.utils.misc import iterate
from dascore.utils.time import dtype_time_like


@dataclass(frozen=True)  # frozen=True → makes it immutable (like namedtuple)
class _ShiftInfo:
    """Metadata about the shift based on mode."""

    output_length: float
    mode: str
    start_shift: int
    end_shift: int
    new_shape: tuple[int, ...]
    source_slice: tuple[ndarray, ndarray]
    dest_slice: tuple[ndarray, ndarray]


def _get_source_indices(shifts, start_shift, end_shift, n_samples):
    """Get the indices in the source array."""
    min_start = -shifts + start_shift
    start = np.where(min_start < 0, 0, min_start)
    max_end = n_samples - shifts + end_shift
    end = np.where(max_end > n_samples, n_samples, max_end)
    return (start, end)


def _get_dest_indices(shifts, start_shift, end_shift, n_samples, output_size):
    """Get indices in the output array."""
    start = np.maximum(0, shifts - start_shift)
    # Clamp source indices to valid range [0, n_samples]
    min_start = -shifts + start_shift
    source_start = np.clip(min_start, 0, n_samples)
    max_end = n_samples - shifts + end_shift
    source_end = np.clip(max_end, 0, n_samples)
    # Compute source length, ensuring non-negative
    source_length = np.maximum(source_end - source_start, 0)
    # Destination end bounded to [0, output_size]
    end = np.clip(start + source_length, 0, output_size)
    return (start, end)


def _calculate_shift_info(
    mode,
    shifts,
    dim,
    dim_axis,
    patch_shape,
):
    """
    Calculate metadata about the shift.
    """
    # Validate mode parameter
    valid_modes = ("full", "same", "valid")
    if mode not in valid_modes:
        msg = f"mode must be one of {valid_modes} but got '{mode}'"
        raise ParameterError(msg)

    # Convert shifts to array
    shifts = np.asarray(shifts, dtype=np.int64)
    n_samples = len(dim)
    min_shift, max_shift = shifts.min(), shifts.max()

    if mode == "full":
        # Shift value to left/right most index in reference to stationary trace.
        start_shift = min_shift
        end_shift = max_shift
    elif mode == "same":
        # Keep original size (and dimension)
        start_shift = 0
        end_shift = 0
    else:
        # mode == "valid"
        # Find overlapping region
        start_shift = max_shift if max_shift > 0 else 0
        end_shift = min_shift if min_shift < 0 else 0

    output_size = n_samples + end_shift - start_shift
    # get slices for start/stop
    source_inds = _get_source_indices(shifts, start_shift, end_shift, n_samples)
    dest_inds = _get_dest_indices(
        shifts, start_shift, end_shift, n_samples, output_size
    )
    # determine shape
    shape = list(patch_shape)
    shape[dim_axis] = output_size
    # Package up and return.
    out = _ShiftInfo(
        mode=mode,
        output_length=output_size,
        start_shift=start_shift,
        end_shift=end_shift,
        new_shape=tuple(shape),
        source_slice=source_inds,
        dest_slice=dest_inds,
    )
    return out


def _create_slice_indexer(start, stop, ndim, idx, coord_axes, dim_axis):
    """Create a slice indexer to go from start/stop idx to coord axes."""
    out = [slice(None)] * ndim
    out[dim_axis] = slice(start, stop)
    for i, ax in zip(idx, coord_axes, strict=True):
        out[ax] = i
    return tuple(out)


def _apply_shifts_to_data(data, out, source, dest, dim_axis, coord_axes):
    """
    Apply different shifts to data along specified axis, writing into `out`.
    """
    coord_axes = tuple(iterate(coord_axes))
    in_start, in_stop = source
    out_start, out_stop = dest
    for idx in np.ndindex(in_start.shape):
        source_ind = _create_slice_indexer(
            in_start[idx], in_stop[idx], out.ndim, idx, coord_axes, dim_axis
        )
        dest_ind = _create_slice_indexer(
            out_start[idx], out_stop[idx], out.ndim, idx, coord_axes, dim_axis
        )
        out[dest_ind] = data[source_ind]
    return out


def _validate_alignment_inputs(patch, kwargs):
    """Ensure the inputs are usable."""
    # Must have exactly 1 key/value which must both be strings.
    if len(kwargs) != 1:
        msg = "align_to_coord requires exactly one keyword argument"
        raise ParameterError(msg)
    (dim_name, coord_name) = dict(kwargs).popitem()
    if not isinstance(coord_name, str):
        msg = "align_to_coord requires keyword name and value to be strings."
        raise ParameterError(msg)
    # key must be a dimension and value a non-dimensional coord name.
    if dim_name not in patch.dims:
        msg = (
            f"align_to_coord requires the keyword to be a dimension, but "
            f"{dim_name} is not one of the patch dimensions: {patch.dims}"
        )
        raise ParameterError(msg)
    if coord_name not in patch.coords.coord_map or coord_name in patch.dims:
        msg = (
            f"align_to_coord requires the value to be the name of a non-dimensional "
            f"coordinate but '{coord_name}' is either not a coordinate or also "
            f"a dimension. Patch dimensions are: {patch.dims} and "
            f"patch coords: {tuple(patch.coords.coord_map)}"
        )
        raise ParameterError(msg)
    # Value must not depend on selected dim.
    value_dims = patch.coords.dim_map[coord_name]
    if dim_name in value_dims:
        msg = (
            f"align_to_coord requires the align coord not depend on the selected "
            f"dimension but {dim_name} does."
        )
        raise ParameterError(msg)
    return dim_name, coord_name


def _get_aligned_coords(patch, dim_name, meta):
    """
    Get the aligned coordinate manager.
    """
    coord = patch.get_coord(dim_name)
    # A trace that stays keeps its labels, and the new ones continue them.
    new_coord = _padded_coord(coord, (-meta.start_shift, meta.end_shift), True)
    return patch.coords.update(**{dim_name: new_coord})


def _get_shift_indices(coord_vals, dim, reverse, samples, mode):
    """
    Get the indices for shifting.

    Positive values indicate a shift to the right, negative to left.
    """
    # Relative means something slightly different here. It only means
    # move backwards, rather than implying a reference from the end of the trace.
    # Therefore, we need to insure positive values go into get_next_index.
    if dim.reverse_sorted:  # which get_next_index refuses
        dim = dim[::-1]
        reverse = reverse if samples else not reverse  # higher labels lie left
    abs_vals = np.abs(coord_vals)
    sign_vals = np.sign(coord_vals)
    try:
        inds_abs = dim.get_next_index(
            abs_vals,
            samples=samples,
            relative=False if samples else True,
            allow_out_of_bounds=mode == "full",
        )
    except ValueError as err:
        msg = (
            f"Trace shift with align_to_coord results in some traces with no "
            f"overlaps. This is only possible with mode = 'full' not {mode}."
        )
        raise ParameterError(msg) from err
    # Reverse index if needed. This way the reference stays the same.
    inds = inds_abs * (sign_vals.astype(np.int64) * (-1 if reverse else 1))
    return inds


def _get_coord_values(dim, coord, dim_name, coord_name, samples):
    """Validate the dimension and coordinate, return coordinate values."""
    coord_values = coord.values
    # Samples must be int-like, otherwise samples=True doesn't make sense.
    cdtype = coord_values.dtype
    if samples:
        if dtype_time_like(cdtype) or not np.issubdtype(cdtype, np.integer):
            msg = (
                f"Cannot align with samples=True since '{coord_name}' has a dtype "
                f"of {coord.dtype}, not integer."
            )
            raise ParameterError(msg)
        return coord_values
    # Else, see if we can cast coord dtype to that of dimension, or raise if
    # it should not be done.
    dim_vals = dim.values
    expected_dtype = (dim_vals[1:2] - dim_vals[0:1]).dtype
    # Purposefully don't cast datetime64 to anything (since relative coords
    # are expected should be timedelta64, but we can handle float/int too).
    if dtype_time_like(dim) and not dtype_time_like(coord):
        coord_values = get_compatible_values(coord.values, expected_dtype)
    if not np.can_cast(coord_values.dtype, expected_dtype, casting="safe"):
        msg = (
            f"Incompatible dtype for coordinates '{coord_name}' which has a "
            f"dtype of {coord.dtype} with dimension '{dim_name}' which has "
            f"a dtype of {dim.dtype}."
        )
        raise ParameterError(msg)
    return coord_values


class AlignToCoord(PatchProcessor):
    """
    Align (shift) patch dim(s) based on values in a non-dimension coordinate.

    In the DAS context, this can be useful to time shift data from all channels
    varying amounts. The specified coordinate must indicate a shift relative to
    the current positions.

    Parameters
    ----------
    patch
        The patch to align.
    mode : str
        Output extent: ``"full"`` preserves all data with fill as needed,
        ``"same"`` preserves the input shape and trims shifted edges, and
        ``"valid"`` keeps only the region shared by every shifted trace.
    samples
        If True, the values in the alignment coordinate specify integer sample
        offsets from the original start position. If False, the values specify
        value offsets (such as timedelta64) relative to the start of the aligned
        dimension.
    reverse
        If True, multiply the alignment coordinate values by -1 to reverse
        a previous alignment operation.
    fill_value
        The value to insert in areas lacking data. The output has the
        dtype numpy promotes the data and this value to.

    **kwargs
        Used to specify the dimension which should shift and the coordinate
        to shift it to. The shift coordinate should not depend on the
        specified dimension.

    Returns
    -------
    A patch with aligned coordinates.

    Examples
    --------
    >>> import dascore as dc
    >>> import numpy as np
    >>> patch = dc.get_example_patch().select(distance=(0, 50))
    >>> distance = patch.get_array("distance")
    >>> start_times = np.arange(len(distance)) * np.timedelta64(1, "ms")
    >>> patch_shift = patch.update_coords(shift_times=("distance", start_times))
    >>> aligned_offsets = patch_shift.align_to_coord(time="shift_times", mode="full")
    >>>
    >>> # Align by samples and reverse the operation.
    >>> shifts = np.arange(len(distance))
    >>> patch_shift = patch.update_coords(my_shifts=("distance", shifts))
    >>> aligned = patch_shift.align_to_coord(
    ...     time="my_shifts", samples=True, mode="full"
    ... )
    >>> reversed_patch = aligned.align_to_coord(
    ...     time="my_shifts", samples=True, mode="full", reverse=True
    ... )
    >>> assert reversed_patch.dropna("time").equals(patch_shift)
    >>>
    >>> valid_aligned = patch_shift.align_to_coord(
    ...     time="my_shifts", samples=True, mode="valid"
    ... )
    >>> assert not np.isnan(valid_aligned.data).any()

    Notes
    -----
    For two length-10 traces separated by five samples, the modes produce:

    ```text
    full                 same          valid
    -----aaaaaaaaaa      aaaaaaaaaa    aaaaa
    bbbbbbbbbb-----      bbbbb-----    bbbbb
    ```

    Letters represent data and dashes represent fill values.
    """

    __version__ = "1.2"
    mode: Any = "same"
    samples: Any = False
    reverse: Any = False
    fill_value: Any = np.nan

    model_config = ConfigDict(extra="allow")

    def get_metadata(self, meta):
        """Return the aligned coordinates, and where each trace moves from and to."""
        # Validate inputs and get coordinates.
        extras = self.model_extra or {}
        dim_name, coord_name = _validate_alignment_inputs(meta, extras)
        # We only require evenly sampled dim when we might need to expand it.
        # Todo: this could technically be relaxed for modes other than "full" but
        # would require re-working the implementation.
        dim = meta.get_coord(dim_name, require_evenly_sampled=True)
        coord = meta.get_coord(coord_name)
        # Ensure valid dim and coordinate.
        coord_vals = _get_coord_values(dim, coord, dim_name, coord_name, self.samples)
        # Get axes of shift and other dims.
        dim_axis = meta.dims.index(dim_name)
        coord_dims = meta.coords.dim_map[coord_name]
        coord_axes = tuple(meta.dims.index(x) for x in coord_dims)
        # Get the metadata about shift and the indices for shifting.
        mode = self.mode
        inds = _get_shift_indices(coord_vals, dim, self.reverse, self.samples, mode)
        info = _calculate_shift_info(mode, inds, dim, dim_axis, meta.shape)
        plan = {
            "shape": info.new_shape,
            "source": info.source_slice,
            "dest": info.dest_slice,
            "dim_axis": dim_axis,
            "coord_axes": coord_axes,
        }
        return meta.new(coords=_get_aligned_coords(meta, dim_name, info)), plan

    def get_dtype(self, dtype):
        """Return the dtype the data and the fill value promote to."""
        return _result_dtype(dtype, np.asarray(self.fill_value).dtype)

    def numpy_kernel(self, data, *, shape, source, dest, dim_axis, coord_axes):
        """Return the traces shifted into a new array of the fill value."""
        out = np.full(shape, self.fill_value, dtype=self.get_dtype(data.dtype))
        return _apply_shifts_to_data(data, out, source, dest, dim_axis, coord_axes)

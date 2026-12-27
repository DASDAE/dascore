"""Module for re-sampling patches."""

from __future__ import annotations

import operator
from fractions import Fraction
from typing import Any

import numpy as np
from pydantic import ConfigDict

import dascore as dc
import dascore.compat as compat
from dascore.core.coords import _grid_coord, _tick_scale, get_compatible_values
from dascore.core.processor import PatchProcessor, _via_numpy
from dascore.exceptions import FilterValueError, ParameterError
from dascore.units import get_filter_units
from dascore.utils.array_api import (
    _float_dtype,
    _is_single,
    _single_or_double,
    array_namespace,
)
from dascore.utils.imports import lazy_import
from dascore.utils.misc import suppress_warnings
from dascore.utils.patch import _refuse_segments, get_dim_axis_value
from dascore.utils.time import (
    dtype_time_like,
    to_exact_fraction,
    to_int,
    to_timedelta64,
)

scipy_decimate = lazy_import("scipy.signal", "decimate")


def _apply_scipy_decimation(data, factor, ftype, axis):
    """Apply decimation along an axis, filtering in double."""
    # scipy filters in the data's precision, and single precision loses a
    # small signal on a large offset; filter in double, return single. It also
    # pads the ends in the data's dtype, in which whole numbers wrap around.
    single = _is_single(data.dtype)
    dtype = _single_or_double(data.dtype)
    data = data.astype(np.result_type(data.dtype, np.float64), copy=False)
    try:
        data = scipy_decimate(data, factor, ftype=ftype, axis=axis)
    except ValueError as e:
        msg = (
            "Scipy decimation failed. This can happen for dimensions with "
            "few elements. Consider setting filter_type to False. The raised "
            f"exception was {e}"
        )
        raise FilterValueError(msg)
    return data.astype(dtype) if single else data


# `copy` shadows pydantic's deprecated `BaseModel.copy`, which nothing calls.
with suppress_warnings(UserWarning, message='Field name "copy"'):

    class _DecimateFields(PatchProcessor):
        """The parameters of `Decimate`, kept apart for the warning above."""

        name = None
        filter_type: Any = "iir"
        copy: Any = True


class Decimate(_DecimateFields):
    """
    Decimate a patch along a dimension.

    Parameters
    ----------
    patch
        The patch to decimate.
    filter_type
        Anti-aliasing filter: `"iir"`, `"fir"`, or None. None disables
        pre-filtering and may cause aliasing.
    copy
        Copy the sliced data so it does not retain the original array. Applies
        only when `filter_type` is None.
    **kwargs
        Dimension and factor, a whole number; `time=10` decimates the time
        axis by 10.

    Notes
    -----
    - Uses `scipy.signal.decimate` when `filter_type` is specified; otherwise,
      takes every nth sample along the dimension.

    - Single precision data are filtered in double precision and returned in
      single, as filtering in single loses a small signal on a large offset.

    - If the decimation dimension is small, this can fail due to lack of
      padding values.

    - The decimated dimension keeps its first label, and its step is the
      factor times the old step.

    - Coordinates measured on the decimated dimension are decimated with
      it: taking every nth value of a dimension takes every nth value of
      everything indexed by it.

    - With a filter, a dimension of more than one segment raises; use
      [fill_gaps](`dascore.Patch.fill_gaps`) or
      [split_gaps](`dascore.Patch.split_gaps`) first. One list of labels
      is filtered sample by sample, as an irregular axis.

    See Also
    --------
    [resample](`dascore.Patch.resample`)
        Change sampling to a specified interval or number of samples, rather
        than by an integer decimation factor.

    Examples
    --------
    # Simple example using iir
    >>> import dascore as dc
    >>> patch = dc.get_example_patch()
    >>> decimated_irr = patch.decimate(time=10, filter_type='iir')
    >>> # Example using fir along distance dimension
    >>> decimated_fir = patch.decimate(distance=10, filter_type='fir')
    """

    __version__ = "1.1"

    model_config = ConfigDict(extra="allow")
    # The factor counts samples, wherever the coordinate starts.
    position_free = True

    def get_metadata(self, meta):
        """Return the decimated coordinates, the axis, factor and slices."""
        extras = self.model_extra or {}
        dim, axis, factor = get_dim_axis_value(meta, kwargs=extras)[0]
        coords, slices = meta.coords.decimate(**{dim: factor})
        if self.filter_type:
            _refuse_segments(meta, dim, "filtered decimate")
            coords = coords._update_grid(dim)
            # scipy's own refusal of a factor which is not an integer.
            operator.index(factor)
        plan = {"axis": axis, "factor": int(factor), "slices": slices}
        return meta.new(coords=coords), plan

    def get_dtype(self, dtype):
        """Return the dtype scipy's decimate gives, when it filters."""
        return _single_or_double(dtype) if self.filter_type else dtype

    def numpy_kernel(self, data, *, axis, factor, slices):
        """Return the data filtered and decimated by scipy, or sliced."""
        if self.filter_type:
            ftype = self.filter_type
            return _apply_scipy_decimation(data, factor, ftype=ftype, axis=axis)
        # Copying releases the reference to the parent array.
        return np.array(data[slices]) if self.copy else data[slices]

    def kernel(self, data, *, axis, factor, slices):
        """Return the data sliced on its own backend; filtered by numpy."""
        if self.filter_type:
            numpy_decimate = _via_numpy(type(self).numpy_kernel, "decimate")
            return numpy_decimate(self, data, axis=axis, factor=factor, slices=slices)
        xp = array_namespace(data)
        return xp.asarray(data[slices], copy=True) if self.copy else data[slices]


def _interpolate_associated(cm, dim, coord_num, samples_num, kind) -> dict:
    """
    Interpolate the coordinates which ride the interpolated dimension.

    A coordinate of numbers is a function of the dimension, so it is
    interpolated the way the data is. Anything else is dropped, by
    updating it to None: a label has nothing between its values, and a
    time does not survive the trip through floating point -- a nanosecond
    of the present is 1.6e18 of them, where the nearest float64 is
    hundreds of nanoseconds away. Dropped explicitly, because
    interpolating onto the same number of samples in different places
    would otherwise leave the old values sitting on the new ones.
    """
    out = {}
    for name, coord_dims in cm.dim_map.items():
        coord = cm.coord_map[name]
        if name == dim or dim not in coord_dims:
            continue
        # Asked before the number test, not after: numpy counts a
        # timedelta64 as a number, and interpolating one gives back a
        # float in whatever resolution it was stored in.
        if dtype_time_like(coord.dtype) or not np.issubdtype(coord.dtype, np.number):
            out[name] = None
            continue
        func = compat.interp1d(
            coord_num,
            coord.values,
            axis=coord_dims.index(dim),
            kind=kind,
            fill_value="extrapolate",
        )
        values = func(samples_num)
        out[name] = (coord_dims, dc.core.get_coord(data=values, units=coord.units))
    return out


def _count_from_first(coord_num, samples_num):
    """Return both positions counted from the first label, when int64 holds them."""
    origin = int(coord_num[0])
    every = np.concatenate([coord_num, samples_num])
    info = np.iinfo(np.int64)
    if info.min <= int(every.min()) - origin and int(every.max()) - origin <= info.max:
        return coord_num - origin, samples_num - origin
    return coord_num, samples_num


class Interpolate(PatchProcessor):
    """
    Set coordinates of patch along a dimension using interpolation.

    Parameters
    ----------
    patch
        The patch object to which interpolation is applied.
    kind
        The type of interpolation. See Notes for more details.
        If a string, the following are supported:
            linear - linear interpolation between a pair of points.
            nearest - use the nearest sample for interpolation.
        If an int, it specifies the order of spline to use. EG 1 is a linear
            spline, 2 is quadratic, 3 is cubic, etc.
        Linear interpolation weakens high frequencies. Use 5 to move a record by
        part of a sample.

    **kwargs
        Used to specify dimension and interpolation values. Use a value of
        None to "snap" coordinate to evenly sampled points along coordinate.
        Along times, numbers are seconds, counted from 1970 where the times
        are dates.

    Notes
    -----
    Uses `scipy.interpolate.interp1d`; see its documentation for interpolation
    details.

    The default weakens high frequencies. Halfway between two samples, a wave of
    0.2 times the sampling rate loses 19 % of its amplitude with `"linear"` and
    0.05 % with `kind=5`. So move a record by part of a sample with `kind=5`, which
    is good up to about 0.3 times the rate (1.3 % there, 16 % at 0.4). It takes two
    to four times the CPU time of `"linear"` and needs at least six samples. As
    with any order above 1, a single NaN in one channel makes every channel NaN.

    For higher frequencies, raise the sampling rate first, with `n` the number of
    samples in the record:
    `patch.resample(time=4 * n, samples=True).interpolate(time=new, kind=5)`.
    This is less exact near the ends of the record.

    Coordinates measured on the interpolated dimension are interpolated
    with it where they are numbers, and dropped otherwise: a label has
    nothing between its values, and a time does not survive the trip
    through floating point.

    Interpolation fills across coordinate holes: samples requested inside
    a gap are interpolated from the samples on either side of it.

    See Also
    --------
    [Patch.snap_coords](`dascore.Patch.snap_coords`)
        Snap coordinates to evenly sampled values without interpolating data.
    [resample](`dascore.Patch.resample`)
        Resample data to a target sampling interval or number of samples.

    Examples
    --------
    >>> import numpy as np
    >>> import dascore as dc
    >>> patch = dc.get_example_patch()
    >>> # up-sample time coordinate
    >>> time = patch.coords.get_array('time')
    >>> time_step = patch.get_coord("time").step
    >>> new_time = np.arange(time.min(), time.max(), 0.5 * time_step)
    >>> patch_uptime = patch.interpolate(time=new_time)
    >>> # move the record by half a sample, and keep its high frequencies
    >>> moved = patch.interpolate(time=time[:-1] + 0.5 * time_step, kind=5)
    >>> # interpolate unevenly sampled dim to evenly sampled
    >>> patch = dc.get_example_patch("wacky_dim_coords_patch")
    >>> patch_time_even = patch.interpolate(time=None)
    """

    __version__ = "1.2"
    kind: Any = "linear"

    model_config = ConfigDict(extra="allow")

    def get_metadata(self, meta):
        """Return the new coordinates, the axis, and both sets of positions."""
        extras = self.model_extra or {}
        dim, axis, samples = get_dim_axis_value(meta, kwargs=extras)[0]
        cm = meta.coords
        coord = cm.coord_map[dim]
        if samples is None:
            samples = coord.snap().values
        elif np.ndim(samples) == 0:  # one label, which get_coord takes for a length
            samples = np.atleast_1d(samples)
        # interp1d does not support datetime64.
        coord_num = to_int(cm.get_array(dim))
        samples_num = to_int(samples)
        if np.asarray(samples_num).dtype.kind not in "biufc":
            # Text or objects: let scipy refuse them, as it did unplanned.
            _interp(coord_num, coord_num, samples_num, 0, self.kind)
        if dtype_time_like(coord.dtype) and np.asarray(samples).dtype.kind in "iuf":
            samples = get_compatible_values(np.asarray(samples), coord.dtype)
            if np.isnat(samples).any():
                msg = f"Cannot interpolate {dim!r} at NaN or infinity."
                raise ParameterError(msg)
        coord_new = dc.core.get_coord(data=samples, snap=True, units=coord.units)
        # evaluated at the labels the samples become, which the released
        # snap may move
        samples_num = to_int(coord_new.values)
        if dtype_time_like(coord.dtype) and len(coord_num):
            # scipy makes these nanoseconds floats, 256 ns apart in this
            # century; counted from the first label they keep every one.
            coord_num, samples_num = _count_from_first(coord_num, samples_num)
        updates = {dim: (cm.dim_map[dim], coord_new)}
        updates |= _interpolate_associated(cm, dim, coord_num, samples_num, self.kind)
        plan = {"axis": axis, "coord": coord_num, "samples": samples_num}
        # scipy's linear kind computes in the data's and positions' precision,
        # with the coordinate's as it is and integer samples made floats.
        if self.kind == "linear":
            promote = [coord_num.dtype, _float_dtype(samples_num.dtype)]
        else:
            picks = self.kind in ("nearest", "nearest-up", "previous", "next")
            promote = [] if picks else [np.float64]
        if _is_single(meta.dtype):  # single data stay so, as the kernel casts them
            promote = []
        dtype = _float_dtype(meta.dtype, *promote)
        return meta.new(coords=cm._update_grid(dim, **updates), dtype=dtype), plan

    def numpy_kernel(self, data, *, axis, coord, samples):
        """Return the data interpolated by scipy at the new positions."""
        return _interp(data, coord, samples, axis, self.kind)


def _interp(data, coord, samples, axis, kind):
    """Return data sampled at `coord` interpolated onto `samples` along an axis."""
    func = compat.interp1d(coord, data, axis=axis, kind=kind, fill_value="extrapolate")
    out = func(samples)
    # Single data stay single, however precise the positions.
    return out.astype(_float_dtype(data.dtype)) if _is_single(data.dtype) else out


def _exact_period(period, coord):
    """Return a period as a float, or along time as a fraction of seconds."""
    if not dtype_time_like(coord.dtype):
        return float(period)
    step, rounded = coord.step_exact, to_timedelta64(period)
    floating = isinstance(period, float | np.floating)
    # The old one, as far as whole nanoseconds or the digits of a float32 tell.
    if rounded == coord.step or (floating and type(period)(step) == period):
        return step
    # That of 3000 Hz is 1/3000 s, not a whole nanosecond. The tolerance is the
    # last digit, which converting units can cost.
    exact = floating and to_exact_fraction(period, max_term=10**6, rel_tol=1e-15)
    return exact or Fraction(int(to_int(rounded)), 10**9)


def _spaced(coord, step, count):
    """Return `count` labels from the first of a coordinate on, `step` apart."""
    start, grid = coord[0], coord._grid
    spec: dict[str, Any] = {"shape": (count,), "units": coord.units}
    if not dtype_time_like(coord.dtype):
        return dc.core.get_coord(start=np.float64(start), step=np.float64(step), **spec)
    # A long merge states so fine a step that int64 can only number one close.
    step = (step * 10**9).limit_denominator(2**62 // count)
    if not grid.exact:
        # Labels in milliseconds stay so where these hold the step.
        whole = np.timedelta64(int(step), "ns").astype(coord.step.dtype)
        step = whole if to_int(whole) == step else step / 10**9
        return dc.core.get_coord(start=start, step=step, **spec)
    # The first label is cut to a whole nanosecond, its place on the grid is not.
    start = np.int64(grid.origin).view(f"{coord.dtype.kind}8[ns]")
    offset = grid.phase * step.denominator // grid.step_den
    # A coarser unit stays, too, unless its labels would be equal.
    spec["dtype"] = coord.dtype if abs(step) >= _tick_scale(coord.dtype) else None
    return _grid_coord((step.numerator, step.denominator, offset), start=start, **spec)


class Resample(PatchProcessor):
    """
    Resample along a single dimension using Fourier Method and interpolation.

    The dimension which should be resampled is passed as kwargs. The key
    is the dimension name and the value is the new sampling period.

    Since Fourier methods only support adding or removing an integer number
    of frequency bins, the exact desired sampling rate is often not achievable
    with resampling alone. If the fourier resampling doesn't produce the exact
    result, an interpolation (see [interpolate](`dascore.Patch.interpolate`))
    is used to achieve the desired sampling rate.

    Parameters
    ----------
    patch
        The patch to resample.
    window
        The Fourier-domain window that tapers the Fourier spectrum. See
        scipy.signal.resample for details. Only used if method == 'fft'.
    interp_kind
        The interpolation type if output of fourier resampling doesn't produce
        exactly the right sampling rate. The default weakens high frequencies
        (see [interpolate](`dascore.Patch.interpolate`)): a record of 60,001
        samples resampled from 100 to 50 Hz loses 11 % of a wave of 7.5 Hz towards
        its end, and 0.007 % with `interp_kind=5`. For whole factors, use
        [decimate](`dascore.Patch.decimate`), which interpolates nothing.
    samples
        If true, the values in kwargs represent the number of samples along
        The specified dimension.
    **kwargs
        keyword arguments to specify dimension and new sampling value. Units
        can also be used to specify sampling_period or frequency.

    Notes
    -----
    - Unless `samples` is `True`, this function requires a sampling_period.
    - The resampled dimension keeps its first label and is evenly sampled at
      the requested sampling period; with `samples=True`, its step is the old
      step times the old length over the new one.
    - The sampling period is a size: along falling labels, the new labels fall
      by it.
    - The resulting Patch can be slightly shorter than the input Patch. A period
      between two thirds of the record and twice the record leaves one sample,
      the mean at the first label, and a longer one raises an error.
    - Coordinates associated with the resampled dimension are dropped because
      resampling cannot safely infer their new values. A `DASCoreWarning` names
      any coordinates which were dropped.

    Examples
    --------
    >>> # resample a patch along time dimension to 10 ms
    >>> import numpy as np
    >>> import dascore as dc
    >>> patch = dc.get_example_patch()
    >>> new = patch.resample(time=np.timedelta64(10, 'ms'))
    >>> # Resample time dimension to 50 Hz
    >>> from dascore.units import Hz
    >>> new = patch.resample(time=(50 * Hz))
    >>> # Resample distance dimension to a sampling period of 15m
    >>> from dascore.units import m
    >>> new = patch.resample(distance=15 * m)
    >>> # Resample time axis such that there are 50 samples total
    >>> new = patch.resample(time=50, samples=True)

    See Also
    --------
    [decimate](`dascore.Patch.decimate`)
    [interpolate](`dascore.Patch.interpolate`)
    """

    __version__ = "1.2"
    window: Any = None
    interp_kind: Any = "linear"
    samples: Any = False

    model_config = ConfigDict(extra="allow")

    def get_metadata(self, meta):
        """Return the resampled coordinates, and the length and positions to hit."""
        dim, axis, value = get_dim_axis_value(meta, kwargs=self.model_extra or {})[0]
        coord = meta.get_coord(dim, require_sorted=True, require_evenly_sampled=True)
        # `coord.step` can be rounded to a whole tick, which adds up to samples.
        step = new_step = coord.step_exact or coord.step
        new_len = value
        if not self.samples:
            coord_units = dc.get_quantity(coord.units)
            # inverse coord unit to trick filter units into giving correct units.
            if coord_units is not None:
                coord_units = 1 / coord_units
            new_step, _ = get_filter_units(value, value, to_unit=coord_units)
            if new_step is None or isinstance(new_step, tuple | list):
                msg = (
                    f"resample requires a sampling period for dimension {dim!r}; "
                    f"got {value!r}. Give a rate as one quantity, eg 50 * Hz along "
                    "time. Pass samples=True to resample by length."
                )
                raise ParameterError(msg)
            # The period is a size; the new labels run the way the old ones do.
            new_step = -abs(new_step) if coord.reverse_sorted else abs(new_step)
            if coord.step_exact:
                new_step = _exact_period(new_step, coord)
            ratio = step / new_step if new_step else 0
            ratio = float(ratio) if isinstance(ratio, Fraction) else ratio
            new_len = meta.shape[axis] * ratio
        num = count = int(np.round(new_len))
        if num < 1:
            msg = (
                f"Can't resample dimension {dim!r} to {value!r}: a sampling period or "
                "number of samples must be more than zero, and a period less than "
                "twice the record."
            )
            raise ParameterError(msg)
        plan = {"axis": axis, "num": num, "coord": None, "samples": None}
        # Interpolate unless the length asked for is within a small part of a
        # sample of a whole number, however long the record.
        whole = self.samples or abs(new_len - num) <= 1e-6
        cm = meta.coords.drop_associated(dim, "Resampling")
        # The dtype scipy's FFT computes in, at least single precision.
        out = meta.new(dtype=_float_dtype(meta.dtype, np.float32))
        if not coord.step_exact:  # float labels hold no better step than their own
            new = coord[0] + (coord[1] - coord[0]) * (len(coord) / num) * np.arange(num)
            new = dc.core.get_coord(data=new, units=coord.units)
            out = out.new(coords=cm._update_grid(dim, **{dim: new}))
            if whole or num == 1:
                return out, plan
            labels = np.arange(new[0], new[-1], new_step)
            interp = Interpolate(kind=self.interp_kind, **{dim: labels})
            out, positions = interp._resolved(out)
            return out, plan | {x: positions[x] for x in ("coord", "samples")}
        if whole:
            new_step = step * len(coord) / num  # scipy's own spacing
        elif num > 1:  # one sample is at the first label already
            # As many labels as end before scipy's last, counted in its samples.
            count = num if new_len > num else num - 1
            each = float(new_step) * num / (float(step) * len(coord))
            # They fall with the labels, for the previous and the next sample.
            sign = -1 if coord.reverse_sorted else 1
            positions = sign * np.arange(num), sign * np.arange(count) * each
            plan |= dict(zip(("coord", "samples"), positions))
        cm = cm._update_grid(dim, **{dim: _spaced(coord, new_step, count)})
        return out.new(coords=cm), plan

    def numpy_kernel(self, data, *, axis, num, coord, samples):
        """Return the data resampled by scipy, then interpolated if needed."""
        data = compat.resample(data, num, axis=axis, window=self.window)
        if coord is not None:
            data = _interp(data, coord, samples, axis, self.interp_kind)
        return data

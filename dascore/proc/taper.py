"""Processing for applying a taper."""

from __future__ import annotations

from collections.abc import Sequence
from functools import reduce
from operator import add
from typing import Any

import numpy as np
from pydantic import ConfigDict

from dascore.core.processor import PatchProcessor, _position_free_if_relative
from dascore.exceptions import ParameterError
from dascore.proc.basic import _as_float, _scale_by
from dascore.units import Quantity
from dascore.utils.array_api import _makes_floats, array_namespace
from dascore.utils.docs import compose_docstring
from dascore.utils.misc import broadcast_for_index
from dascore.utils.patch import _refuse_segments, get_dim_axis_value
from dascore.utils.signal import WINDOW_NAMES, get_ramp
from dascore.utils.time import to_float


def _get_taper_slices(patch, kwargs):
    """Get slice for start/end of patch."""
    dim, axis, value = get_dim_axis_value(patch, kwargs=kwargs)[0]
    _refuse_segments(patch, dim, "taper")
    coord = patch.coords.coord_map[dim]
    if isinstance(value, Sequence | np.ndarray):
        if len(value) != 2:
            msg = "Length 2 sequence required."
            raise ParameterError(msg)
        start, stop = value[0], value[1]
    else:
        start, stop = value, value
    dur = coord.coord_range(extend=False)
    # either let units pass through or multiply by d_len
    clses = (Quantity, np.timedelta64)
    start = start if isinstance(start, clses) or start is None else start * dur
    stop = stop if isinstance(stop, clses) or stop is None else stop * dur
    stop = -stop if stop is not None else stop
    _, inds_1 = coord.select((None, start), relative=True)
    _, inds_2 = coord.select((stop, None), relative=True)
    if coord.reverse_sorted:  # the lowest labels come last
        start, stop, inds_1, inds_2 = stop, start, inds_2, inds_1
    return axis, (start, stop), inds_1, inds_2


def _validate_windows(samps, start_slice, end_slice, shape, axis):
    """Validate the windows don't overlap or exceed dim len."""
    max_len = shape[axis]
    start_ind = start_slice.stop
    end_ind = end_slice.start

    bad_start = samps[0] is not None and (start_ind is None or start_ind < 0)
    bad_end = samps[1] is not None and (end_ind is None or end_ind > max_len)

    if bad_start or bad_end:
        msg = "Total taper lengths exceed total dim length"
        raise ParameterError(msg)

    if start_ind is None or end_ind is None:
        return
    if start_ind > end_ind:
        msg = "Taper windows cannot overlap"
        raise ParameterError(msg)


class _Envelope(PatchProcessor):
    """An operation which multiplies the data by an envelope it plans."""

    name = None

    get_dtype = _makes_floats

    def kernel(self, data, *, env):
        """Return the data times the envelope, keeping float data's dtype."""
        data = _as_float(data)
        return array_namespace(data).astype(
            _scale_by(data, env), data.dtype, copy=False
        )


@compose_docstring(taper_type=sorted(WINDOW_NAMES))
class Taper(PatchProcessor):
    """
    Taper the ends of the signal.

    Parameters
    ----------
    patch
        The patch instance.
    window_type
        The window whose edge the taper takes. Supported options are:
            {taper_type}
        or any name or ``(name, parameter)`` tuple `scipy.signal.get_window`
        accepts, such as ``("tukey", 0.5)``.
    **kwargs
        Used to specify the dimension along which to taper and the percentage
        of total length of the dimension (if a decimal or percent, see examples),
        or absolute units. If a single value is passed, the taper will be applied
        to both ends. A length two tuple can specify different values for each
        end, or no taper on one end; the first is for the end of the lowest label.

    Returns
    -------
    The tapered patch. Integer and boolean data become float64.

    Notes
    -----
    A dimension of more than one segment (from `concatenate`, or samples
    removed from its middle) raises; use [fill_gaps](`dascore.Patch.fill_gaps`)
    or [split_gaps](`dascore.Patch.split_gaps`) first. One list of labels,
    with or without a step, is an irregular axis, tapered by its labels.

    See Also
    --------
    [Patch.taper_range](`dascore.Patch.taper_range`)

    Examples
    --------
    >>> import dascore as dc
    >>> patch = dc.get_example_patch() # generate example patch
    >>>
    >>> # Apply an Hanning taper to 5% of each end for time dimension.
    >>> patch_taper1 = patch.taper(time=0.05, window_type="hann")
    >>>
    >>> # Apply a triangular taper to 10% of the start of the distance dimension.
    >>> patch_taper2 = patch.taper(distance=(0.10, None), window_type='triang')
    >>>
    >>> # Apply taper to first 20 percent and last 12 percent of time dimension.
    >>> from dascore.units import percent
    >>> patch_taper3 = patch.taper(time=(20 * percent, 12 * percent))
    >>>
    >>> # Apply taper on first and last 15 m along distance axis.
    >>> from dascore.units import m
    >>> patch_taper4 = patch.taper(distance=15 * m)
    """

    window_type: Any = "hann"

    model_config = ConfigDict(extra="allow")

    # The ramps are a length of the window, never a place in it. Found
    # against a float coordinate, a length can round a sample either way
    # from one window to the next; in the windows of `Patch.window` every
    # window is given the first one's, which is what a taper of each means.
    position_free = True

    def get_metadata(self, meta):
        """Return the axis, the ramps, and where each meets the untouched middle."""
        shape = meta.shape
        axis, samps, start_slice, end_slice = _get_taper_slices(
            meta, self.model_extra or {}
        )
        _validate_windows(samps, start_slice, end_slice, shape, axis)
        # Shaped to broadcast against the data along the axis.
        indexer = broadcast_for_index(len(shape), axis, slice(None), fill=None)
        plan = {"axis": axis, "start": None, "stop": None, "head": None, "tail": None}
        if samps[0] is not None:
            plan["start"] = start_slice.stop
            plan["head"] = get_ramp(self.window_type, plan["start"])[indexer]
        if samps[1] is not None:
            plan["stop"] = end_slice.start
            ramp = get_ramp(self.window_type, shape[axis] - plan["stop"])[::-1]
            plan["tail"] = ramp[indexer]
        return meta, plan

    get_dtype = _makes_floats

    def kernel(self, data, *, axis, start, stop, head, tail):
        """Return the data with its ends scaled by the ramps, as floats."""
        xp = array_namespace(data)
        data = _as_float(data)
        spans = [(start, stop, None)]
        if head is not None:
            spans.insert(0, (None, start, head))
        if tail is not None:
            spans.append((stop, None, tail))
        pieces = []
        for first, last, ramp in spans:
            piece = data[broadcast_for_index(data.ndim, axis, slice(first, last))]
            if ramp is not None:
                # The float64 ramps would promote single precision data.
                piece = xp.astype(_scale_by(piece, ramp), data.dtype)
            pieces.append(piece)
        return xp.concat(pieces, axis=axis)

    def numpy_kernel(self, data, *, axis, start, stop, head, tail):
        """Return a float copy of the data with its ends scaled in place."""
        out = np.array(_as_float(data))
        for span, ramp in ((slice(None, start), head), (slice(stop, None), tail)):
            if ramp is not None:
                inds = broadcast_for_index(out.ndim, axis, span)
                out[inds] = out[inds] * ramp
        return out


def _get_taper_coord_inds(coord, values, relative, samples):
    """Get the index of the referenced coord inds."""
    error_msg = "A len 2 or 4 sequence is required for taper values"
    if not isinstance(values, (Sequence | np.ndarray)) or not len(values):
        raise ParameterError(error_msg)
    # More than 1 sequence was passed, recurse to flatten out.
    elif isinstance(values[0], (Sequence | np.ndarray)):
        out = [_get_taper_coord_inds(coord, x, relative, samples) for x in values]
        return reduce(add, out)
    elif len(values) not in {2, 4}:
        raise ParameterError(error_msg)
    # Ok inputs, convert to index along coordinate.
    out = [None] * len(values)
    for num, val in enumerate(values):
        if val is None or val == ...:
            if len(values) == 2:
                msg = "Cannot use ... or None when only two values provided"
                raise ParameterError(msg)
            # None or ... means min_val in first half of list else max_val
            out[num] = 0 if (num / len(out)) < 0.5 else len(coord) - 1
        else:
            out[num] = coord.get_next_index(val, samples=samples, relative=relative)
    # Always need a len 4 sequence
    if len(out) == 2:
        out = [0, *out, len(coord)]
    return [out]  # return a list of len4 sequences.


def _get_taper_curve(coord, ind_1, ind_2, window_type, reverse=False):
    """Get the taper curve between index1 and index2."""
    taper = get_ramp(window_type, ind_2 - ind_1)
    if reverse:
        taper = taper[::-1]
    # Need to extrapolate to get correct values for non evenly sampled coords.
    if not coord.evenly_sampled:
        # The current window represents the snapped (evenly sampled) coords
        old_coord = coord.select((ind_1, ind_2), samples=True)[0]
        new_coord = old_coord.snap().change_length(len(old_coord))
        old_x, new_x = to_float(old_coord.values), to_float(new_coord.values)
        if coord.reverse_sorted:  # np.interp takes rising ones only
            old_x, new_x = -old_x, -new_x
        assert len(old_x) == len(new_x) == len(taper)
        taper = np.interp(new_x, old_x, taper)
    return taper


def _get_range_envelope(coord, inds, window_type, invert):
    """Create a broadcast envelope for taper."""
    out = np.zeros(len(coord))
    for ind_set in inds:
        assert len(ind_set) == 4
        i1, i2, i3, i4 = ind_set
        left_taper = _get_taper_curve(coord, i1, i2, window_type)
        right_taper = _get_taper_curve(coord, i3, i4, window_type, reverse=True)
        out[i1:i2] += left_taper
        out[i3:i4] += right_taper
        out[i2:i3] += 1
    if invert:
        out = np.abs(out - np.max(out))

    return out


@compose_docstring(taper_type=sorted(WINDOW_NAMES))
class TaperRange(_Envelope):
    """
    Taper a range inside the patch.

    Parameters
    ----------
    patch
        A patch instance.
    window_type
        The window whose edge the taper takes. Supported options are:
            {taper_type}
        or any name or ``(name, parameter)`` tuple `scipy.signal.get_window`
        accepts, such as ``("tukey", 0.5)``.
    invert
        If True, the values inside the specified range are set to zero
        and gradually tapered to 1.
    samples
        If True, the values specified by the kwargs indicate samples
        rather than values along the indicated dimension.
    relative
        If True, the values specified in kwargs are relative to the
        start (if positive) or end (if negative) of the indicated
        dimension.
    **kwargs
        Used to specify the dimension along which to taper. Values can be
        either a length 2 sequence or a length 4 sequence. If len == 2
        then the left taper starts at [0] and ends at the start of
        the coordinate. The left taper starts at [1] and ends at
        the end of the coordinate. If len == 4, values between [1] and [2]
        are left alone, values between [0] and [1] as well as values between
        [2] and [3] are gradually tapered. Values outside of this range are
        set to 0.

    Returns
    -------
    The tapered patch.

    See Also
    --------
    [Patch.taper](`dascore.Patch.taper`)

    Examples
    --------
    >>> import numpy as np
    >>> import dascore as dc
    >>>
    >>> epatch = dc.get_example_patch()
    >>> patch = epatch.new(data=np.ones_like(epatch.data))
    >>>
    >>> # Taper values outside of specified times to zero
    >>> t1 = dc.to_datetime64("2017-09-18T00:00:04")
    >>> t2 = dc.to_datetime64("2017-09-18T00:00:07")
    >>> patch_tapered_1 = patch.taper_range(time=(t1, t2))
    >>>
    >>> # Taper values inside specified range to 0
    >>> patch_tapered_2 = patch.taper_range(time=(t1, t2), invert=True)
    >>>
    >>> # Specify taper range (4 values) such that values outside
    >>> # that range are 0, between [0] and [1] as well as
    >>> # [2] and [3] are tapered and values inside [1] and [2] are
    >>> # not effected.
    >>> patch_tapered_3 = patch.taper_range(
    ...     time=(1, 2, 5, 5),
    ...     relative=True,
    ... )
    >>>
    >>> # Use samples rather than absolute time values.
    >>> patch_tapered_4 = patch.taper_range(
    ...     distance=(10, 80),
    ...     samples=True
    ... )
    >>>
    >>> # Apply two non-overlapping tapers
    >>> taper_range = ((25,50,100,125), (150,175,200,225))
    >>> patch_tapered_5 = patch.taper_range(distance=taper_range)
    """

    window_type: Any = "hann"
    invert: Any = False
    relative: Any = False
    samples: Any = False

    model_config = ConfigDict(extra="allow")

    # Where its values are measured from decides; see the function.
    position_free = _position_free_if_relative

    def get_metadata(self, meta):
        """Return the envelope, shaped to broadcast along its axis."""
        dim, ax, values = get_dim_axis_value(meta, kwargs=self.model_extra or {})[0]
        coord = meta.get_coord(dim, require_sorted=True)
        # get_next_index refuses falling labels; positions are the same either way.
        rising = coord[::-1] if coord.reverse_sorted else coord
        inds = _get_taper_coord_inds(rising, values, self.relative, self.samples)
        along = coord if self.samples else rising
        env = _get_range_envelope(along, inds, self.window_type, self.invert)
        env = env if along is coord else env[::-1]
        # Ensure envelope broadcasts to index
        indexer = broadcast_for_index(meta.ndim, ax, value=slice(None), fill=None)
        return meta, {"env": env[indexer]}

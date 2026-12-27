"""
dascore Filtering module.

Much of this code was inspired by ObsPy's filtering module created by:
Tobias Megies, Moritz Beyreuther, Yannik Behr
"""

from __future__ import annotations

import datetime
import sys
from functools import lru_cache
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import scipy.fft as sft
from pydantic import ConfigDict
from scipy.ndimage import gaussian_filter as np_gauss
from scipy.ndimage import median_filter as nd_median_filter
from scipy.ndimage import sobel as nd_sobel

import dascore as dc
from dascore._lazy.contract import Halo, WholeAxis
from dascore.constants import samples_arg_description
from dascore.core.processor import PatchProcessor, _position_free_off_frequencies
from dascore.exceptions import FilterValueError, ParameterError, UnitError
from dascore.proc.basic import Real
from dascore.transform.fourier import (
    Dft,
    Idft,
    _dft_kernel,
    _idft_kernel,
    _is_complex,
)
from dascore.units import (
    convert_units,
    get_filter_units,
    get_inverted_quant,
    invert_quantity,
    percent,
    quant_sequence_to_quant_array,
)
from dascore.utils.array_api import (
    _double_unless_single,
    _is_single,
    _makes_real_floats,
    _result_dtype,
    array_namespace,
    asarray_like,
)
from dascore.utils.docs import compose_docstring
from dascore.utils.imports import lazy_import
from dascore.utils.misc import (
    broadcast_for_index,
    check_filter_kwargs,
    check_filter_range,
)
from dascore.utils.patch import (
    _refuse_segments,
    get_dim_axis_value,
    get_dim_sampling_rate,
)
from dascore.utils.time import to_float
from dascore.utils.window import resolve_window

filtfilt = lazy_import("scipy.signal", "filtfilt")
iirfilter = lazy_import("scipy.signal", "iirfilter")
iirnotch = lazy_import("scipy.signal", "iirnotch")
sosfilt = lazy_import("scipy.signal", "sosfilt")
sosfiltfilt = lazy_import("scipy.signal", "sosfiltfilt")
zpk2sos = lazy_import("scipy.signal", "zpk2sos")
np_savgol_filter = lazy_import("scipy.signal", "savgol_filter")


# The boundary modes scipy.ndimage filters accept.
_NDIMAGE_MODES = frozenset(
    "constant grid-constant grid-mirror grid-wrap mirror nearest reflect wrap".split()
)


# The dtypes these filters hand back as they were given.
_KEPT_DTYPES = frozenset({np.dtype("float32"), np.dtype("float64")})
# The boundary modes which read the far end of the array.
_WRAPPING = frozenset({"wrap", "grid-wrap"})


def _reach(mode, widths: dict[int, int], dtype):
    """Return the contract of a filter reading `widths` samples either side."""
    # A mode for each axis is refused rather than worked out axis by axis.
    if dtype not in _KEPT_DTYPES or not isinstance(mode, str):
        return None
    reach = {axis: (width, width) for axis, width in widths.items() if width}
    # A wrapping edge is filled from the other end, so no halo holds it.
    return WholeAxis(tuple(reach)) if mode in _WRAPPING else Halo(reach)


def _get_sos(sr, filt_min, filt_max, corners):
    """Get second order sections from sampling rate and filter bounds."""
    try:
        found = _designed(sr, filt_min, filt_max, corners)
    except TypeError:  # an argument which is no key, such as an array
        return _design(sr, filt_min, filt_max, corners)
    # A copy, so nothing a caller does to it reaches the next one.
    return found.copy()


@lru_cache(maxsize=64)
def _designed(sr, filt_min, filt_max, corners):
    """Return a filter designed once for its arguments."""
    # A filter in each of many windows is the same filter each time.
    return _design(sr, filt_min, filt_max, corners)


def _design(sr, filt_min, filt_max, corners):
    """Design the second order sections."""
    nyquist = 0.5 * sr
    low = None if pd.isnull(filt_min) else filt_min / nyquist
    high = None if pd.isnull(filt_max) else filt_max / nyquist
    check_filter_range(nyquist, low, high, filt_min, filt_max)

    if (low is not None) and (high is not None):  # apply bandpass
        z, p, k = iirfilter(
            corners, [low, high], btype="band", ftype="butter", output="zpk"
        )
    elif low is not None:
        z, p, k = iirfilter(
            corners, low, btype="highpass", ftype="butter", output="zpk"
        )
    else:
        assert high is not None
        z, p, k = iirfilter(
            corners, high, btype="lowpass", ftype="butter", output="zpk"
        )
    return zpk2sos(z, p, k)


class PassFilter(PatchProcessor):
    """
    Apply a Butterworth pass filter (bandpass, highpass, or lowpass).

    Parameters
    ----------
    patch
        The patch to filter
    corners
        The number of corners for the filter. Default is 4.
    zerophase
        If True, apply the filter twice.
    **kwargs
        Used to specify the dimension and frequency, wavelength, or equivalent
        limits.

    Examples
    --------
    >>> import dascore
    >>> pa = dascore.get_example_patch()

    >>>  # Apply bandpass filter along time axis from 1 to 100 Hz
    >>> bandpassed = pa.pass_filter(time=(1, 100))

    >>>  # Lowpass along distance below 0.01 1/m (keeps wavelengths over 100 m)
    >>> lowpassed = pa.pass_filter(distance=(None, 1/100))
    >>> # Note that None and ... both indicate open intervals
    >>> assert pa.pass_filter(time=(None, 90)) == pa.pass_filter(time=(..., 90))

    >>> # Optionally, units can be specified for a more expressive API.
    >>> # Bounds in the coordinate's units (periods, wavelengths) describe
    >>> # the band to keep in those units, one-sided or not.
    >>> from dascore.units import m, ft, s, Hz
    >>> # Filter from 1 Hz to 10 Hz in time dimension
    >>> bp_units = pa.pass_filter(time=(1 * Hz, 10 * Hz))
    >>> # Keep wavelengths from 50 m to 100 m
    >>> bp_m = pa.pass_filter(distance=(50 * m, 100 * m))
    >>> # Keep wavelengths of 200 ft and longer (a wavenumber lowpass)
    >>> lp_ft = pa.pass_filter(distance=(200 * ft, ...))
    >>> # Keep periods up to 0.1 s; the same as a 10 Hz highpass
    >>> hp_s = pa.pass_filter(time=(..., 0.1 * s))
    >>> assert hp_s == pa.pass_filter(time=(10 * Hz, ...))

    Keywords
    --------
    filtering, bandpass, low pass, high pass, frequency
    """

    __version__ = "1.3"
    # Loose here and below, so values reach scipy, history and ids as given.
    corners: Any = 4
    zerophase: Any = True

    model_config = ConfigDict(extra="allow")

    # The plan never reads where the coordinates start.
    position_free = True
    # A recursive filter: its response to an impulse is what it does.
    linear = True

    def get_metadata(self, meta):
        """Return the axis and the filter's second-order sections."""
        dim, (arg1, arg2) = check_filter_kwargs(self.model_extra or {})
        axis = meta.get_axis(dim)
        coord_units = meta.coords.coord_map[dim].units
        filt_min, filt_max = get_filter_units(arg1, arg2, to_unit=coord_units, dim=dim)
        sr = get_dim_sampling_rate(meta, dim)
        # get nyquist and low/high in terms of nyquist
        # Double sections even for single data: low corners need them.
        sos = _get_sos(sr, filt_min, filt_max, self.corners)
        return meta, {"axis": axis, "sos": sos}

    get_dtype = _double_unless_single

    def chunk_contract(self, dtype, plan):
        """Return the filtered axis as needed whole: the filter is recursive."""
        return WholeAxis((plan["axis"],)) if dtype in _KEPT_DTYPES else None

    def numpy_kernel(self, data, *, axis, sos):
        """Return the data filtered along the axis."""
        apply_sos = sosfiltfilt if self.zerophase else sosfilt
        dtype = self.get_dtype(data.dtype)
        if self.zerophase:  # it pads in the data's dtype, where whole numbers wrap
            data = data.astype(dtype, copy=False)
        # Filtered in double, then cast back.
        out = apply_sos(sos, data, axis=axis)
        return out.astype(dtype, copy=False)


class SobelFilter(PatchProcessor):
    """
    Estimate the gradient along one dimension with a Sobel operator.

    Parameters
    ----------
    patch
        The patch to filter
    dim
        The dimension along which to apply
    mode
        Determines how the input array is extended when the filter
        overlaps with a border.
    cval
        Fill value when mode="constant".

    Notes
    -----
    The kernel smooths along every dimension, so any of them holding more
    than one segment raises; use [fill_gaps](`dascore.Patch.fill_gaps`) or
    [split_gaps](`dascore.Patch.split_gaps`) first. One list of labels is
    filtered sample by sample, as an irregular axis.

    Examples
    --------
    >>> import dascore
    >>> pa = dascore.get_example_patch()
    >>> # Differentiate along time, mirroring the data at the edges.
    >>> time_edges = pa.sobel_filter("time")
    >>> # Pad the edges with a fixed value instead.
    >>> padded = pa.sobel_filter("time", mode="constant", cval=1)
    >>> # Chain calls to take the gradient along several dimensions.
    >>> sobel_time_space = pa.sobel_filter('time').sobel_filter('distance')
    """

    __version__ = "1.1"
    # Loose, so `get_metadata` refuses a bad value as a FilterValueError.
    dim: Any
    mode: Any = "reflect"
    cval: Any = 0.0

    # The plan never reads where the coordinates start.
    position_free = True

    def get_metadata(self, meta):
        """Return the axis to filter along, once the arguments are checked."""
        problems = {
            "dim": not isinstance(self.dim, str),
            "mode": not isinstance(self.mode, str) or self.mode not in _NDIMAGE_MODES,
            "cval": not isinstance(self.cval, float | int),
        }
        if bad := [name for name, is_bad in problems.items() if is_bad]:
            msg = (
                f"Invalid sobel_filter argument(s): {', '.join(bad)}. dim must "
                f"name a dimension, cval must be a number, and mode must be "
                f"one of {sorted(_NDIMAGE_MODES)}."
            )
            raise FilterValueError(msg)
        # the kernel smooths along every other axis too
        _refuse_segments(meta, meta.dims, "sobel_filter")
        return meta, {"axis": meta.get_axis(self.dim)}

    get_dtype = _double_unless_single

    def numpy_kernel(self, data, *, axis):
        """Return the Sobel gradient along the axis."""
        # scipy returns the dtype it is given, in which whole numbers wrap.
        data = np.asarray(data, dtype=self.get_dtype(data.dtype))
        return nd_sobel(data, axis=axis, mode=self.mode, cval=self.cval)


class _WindowFilter(PatchProcessor):
    """A filter whose window along each dimension is given as a keyword."""

    name = None
    model_config = ConfigDict(extra="allow")
    # How `resolve_window` reads the window.
    _window_rules: ClassVar[dict[str, Any]] = {"min_samples": 0}

    # The plan never reads where the coordinates start.
    position_free = True

    def get_metadata(self, meta):
        """Return the window along every axis, and the axes it spans."""
        window = resolve_window(
            meta,
            self.model_extra or {},
            samples=self.kwargs["samples"],
            **self._window_rules,
        )
        return meta, {"size": window.full_size(), "axes": window.axes}


@compose_docstring(sample_explanation=samples_arg_description)
class MedianFilter(_WindowFilter):
    """
    Apply 2-D median filter.

    Parameters
    ----------
    patch
        The patch to filter
    samples
        {sample_explanation}
    mode
        The mode for handling edges.
    cval
        The constant value for when mode == constant.
    **kwargs
        Used to specify the shape of the median filter in each dimension.
        See examples for more info.

    Examples
    --------
    >>> import dascore
    >>> from dascore.units import m, s
    >>> pa = dascore.get_example_patch()

    >>>  # 1. Apply median filter only over time dimension with 0.10 sec window
    >>> filtered_pa_1 = pa.median_filter(time=0.1)

    >>>  # 2. Apply median filter over both time and distance
    >>>  # using a 0.1 second time window and 2 m distance window
    >>> filtered_pa_2 = pa.median_filter(time=0.1 * s, distance=2 * m)

    >>>  # 3. Apply median filter with 3 time samples and 4 distance samples
    >>> filtered_pa = pa.median_filter(
    ...     time=3, distance=4, samples=True,
    ... )

    Notes
    -----
    See scipy.ndimage.median_filter for more info on implementation
    and arguments.

    Values specified with kwargs should be small, for example < 10 samples
    otherwise this can take a long time and use lots of memory.

    Keywords
    --------
    filtering, median, smoothing, denoising
    """

    samples: Any = False
    mode: Any = "reflect"
    cval: Any = 0.0

    def chunk_contract(self, dtype, plan):
        """Return a reach of half the window along each axis."""
        widths = {axis: size // 2 for axis, size in enumerate(plan["size"])}
        return _reach(self.mode, widths, dtype)

    def numpy_kernel(self, data, *, size, axes):
        """Return the median of the window around each sample."""
        return nd_median_filter(data, size=size, mode=self.mode, cval=self.cval)


class NotchFilter(PatchProcessor):
    """
    Apply a second-order IIR notch digital filter on patch's data.

    A notch filter is a band-stop filter with a narrow bandwidth (high quality factor).
    It rejects a narrow frequency band and leaves the rest of the spectrum
    little changed.

    Parameters
    ----------
    patch
        The patch to filter
    q
        Quality factor (float). A higher Q value means a narrower notch,
        which targets the specific frequency more precisely.
        A lower Q results in a wider notch, meaning a broader range of
        frequencies around the specific frequency will be attenuated.
    **kwargs
        Used to specify the dimension(s) and associated frequency and/or wavelength
        (or equivalent values) for the filter.

    See Also
    --------
    [scipy.signal.iirnotch](https://docs.scipy.org/doc/scipy/reference
    /generated/scipy.signal.iirnotch.html).

    Examples
    --------
    >>> import dascore
    >>> pa = dascore.get_example_patch()

    >>>  # Apply a notch filter along time axis to remove 60 Hz
    >>> filtered = pa.notch_filter(time=60, q=30)

    >>>  # Apply a notch filter along distance axis to remove 5 m wavelength
    >>> filtered = pa.notch_filter(distance=0.2, q=30)

    >>>  # Apply a notch filter along both time and distance axes
    >>> filtered = pa.notch_filter(time=60, distance=0.2, q=30)

    >>> # Optionally, units can be specified for a more expressive API.
    >>> from dascore.units import m, ft, s, Hz
    >>> # Apply a notch filter along time axis to remove 60 Hz
    >>> filtered = pa.notch_filter(time=60 * Hz, q=30)
    >>> # Apply a notch filter along distance axis to remove 5 m wavelength
    >>> filtered = pa.notch_filter(distance=5 * m, q=30)
    """

    __version__ = "1.2"
    q: Any

    model_config = ConfigDict(extra="allow")

    # The plan never reads where the coordinates start.
    position_free = True
    # A recursive filter: its response to an impulse is what it does.
    linear = True

    def get_metadata(self, meta):
        """Return the axis and filter coefficients of each dimension."""
        filters = []
        extras = self.model_extra or {}
        dinfo = get_dim_axis_value(meta, kwargs=extras, allow_multiple=True)
        for dim, axis, value in dinfo:
            coord = meta.get_coord(dim)
            # Invert units if needed
            if isinstance(value, dc.units.Quantity):
                if coord.units is None:
                    # every quantity is rejected, dimensionless ones included:
                    # there is nothing to convert against, and reading `20 %`
                    # as 0.2 Hz (which is what used to happen) is a trap.
                    msg = (
                        f"Cannot filter {dim!r} with {value}: the coordinate "
                        "has no units, so a quantity cannot be interpreted "
                        "against it. Pass a plain number instead."
                    )
                    raise UnitError(msg)
                value, _ = get_inverted_quant(value, coord.units)
            # Check valid parameters
            w0 = to_float(value)
            sr = get_dim_sampling_rate(meta, dim)
            nyquist = 0.5 * sr
            if w0 > nyquist:
                msg = f"possible filter values are in [0, {nyquist}] you passed {w0}"
                raise FilterValueError(msg)
            filters.append((axis, *iirnotch(w0, Q=self.q, fs=sr)))
        return meta, {"filters": filters}

    get_dtype = _double_unless_single

    def numpy_kernel(self, data, *, filters):
        """Return the data with each notch applied in turn."""
        dtype = self.get_dtype(data.dtype)
        # Made floats first, as in pass_filter: scipy pads the ends.
        data = data.astype(dtype, copy=False)
        for axis, b, a in filters:
            data = filtfilt(b, a, data, axis=axis)
        # Filtered in double, which a low notch needs, then cast back.
        return data.astype(dtype, copy=False)


@compose_docstring(sample_explanation=samples_arg_description)
class SavgolFilter(_WindowFilter):
    """
    Applies Savgol filter along specified dimensions.

    The filter will be applied over each selected dimension sequentially.

    Parameters
    ----------
    patch
        The patch to filter
    polyorder
        Order of polynomial
    samples
        {sample_explanation}
    mode
        The mode for handling edges.
    cval
        The constant value for when mode == constant.
    **kwargs
        Used to specify the shape of the savgol filter in each dimension.

    Notes
    -----
    See scipy.signal.savgol_filter for more info on implementation
    and arguments.

    Examples
    --------
    >>> import dascore
    >>> from dascore.units import m, s
    >>> pa = dascore.get_example_patch()
    >>>
    >>> # Apply second order polynomial Savgol filter
    >>> # over time dimension with 0.10 sec window.
    >>> filtered_pa_1 = pa.savgol_filter(polyorder=2, time=0.1)
    >>>
    >>> # Apply Savgol filter over distance dimension using a 5 sample
    >>> # distance window.
    >>> filtered_pa_2 = pa.savgol_filter(distance=5, samples=True, polyorder=2)
    >>>
    >>> # Combine distance and time filter
    >>> filtered_pa_3 = pa.savgol_filter(distance=10, time=0.1, polyorder=4)
    """

    __version__ = "1.2"
    polyorder: Any
    samples: Any = False
    mode: Any = "interp"
    cval: Any = 0.0

    def chunk_contract(self, dtype, plan):
        """Return a reach of half the window along each filtered axis."""
        widths = {axis: plan["size"][axis] // 2 for axis in plan["axes"]}
        # The default mode fits a polynomial to each end of whatever it is
        # given, and refuses a NaN there, so a cut end is not one it can be
        # handed: it needs the axis whole, as a wrapping mode does.
        mode = "wrap" if self.mode == "interp" else self.mode
        return _reach(mode, widths, dtype)

    get_dtype = _makes_real_floats

    def numpy_kernel(self, data, *, size, axes):
        """Return the data filtered along each axis in turn."""
        dtype = self.get_dtype(data.dtype)
        # scipy fits single precision ends in single, and others in double.
        if self.mode == "interp" and data.dtype.kind in "fc":
            data = data.astype(np.result_type(data.dtype, np.float64), copy=False)
        for ax in axes:
            data = np_savgol_filter(
                x=data,
                window_length=size[ax],
                polyorder=self.polyorder,
                mode=self.mode,
                cval=self.cval,
                axis=ax,
            )
        # scipy fits big-endian single, and complex, data in double.
        return data.astype(dtype, copy=False)


# Durations carry their units, so they are never sample counts.
_DURATIONS = (np.timedelta64, datetime.timedelta)


class GaussianFilter(_WindowFilter):
    """
    Applies a Gaussian filter along specified dimensions.

    Parameters
    ----------
    patch
        The patch to filter
    samples
        If True, plain numbers are sigma in samples, and may be fractional.
        Otherwise, values are in the units of the dimension, or carry units.
    mode
        The mode for handling edges.
    cval
        The constant value for when mode == constant.
    truncate
        Truncate the filter kernel length to this many standard deviations.
    **kwargs
        Used to specify the sigma value (standard deviation) for desired
        dimensions. Sigma is not rounded to whole samples.

    Examples
    --------
    >>> import dascore
    >>> from dascore.units import m, s
    >>> pa = dascore.get_example_patch()
    >>>
    >>> # Apply Gaussian smoothing along time axis.
    >>> pa_1 = pa.gaussian_filter(time=0.1)
    >>>
    >>> # Apply Gaussian filter over distance dimension
    >>> # using a 3 sample standard deviation.
    >>> pa_2 = pa.gaussian_filter(samples=True, distance=3)
    >>>
    >>> # Apply filter to time and distance axis.
    >>> pa_3 = pa.gaussian_filter(time=0.1, distance=3)

    Notes
    -----
    See scipy.ndimage.gaussian_filter for more info on implementation
    and arguments.
    """

    __version__ = "1.2"
    samples: Any = False
    mode: Any = "reflect"
    cval: Any = 0.0
    truncate: Any = 4.0

    # The plan never reads where the coordinates start.
    position_free = True

    def get_metadata(self, meta):
        """Return each sigma in samples, unrounded: it is no window length."""
        size, axes = [0.0] * len(meta.dims), []
        kwargs = self.model_extra or {}
        for dim, axis, value in get_dim_axis_value(
            meta, kwargs=kwargs, allow_multiple=True
        ):
            coord = meta.get_coord(dim, require_evenly_sampled=True)
            step = abs(to_float(coord.step))
            if isinstance(value, dc.units.Quantity) and value.units == percent:
                value = value.magnitude / 100 * coord.coord_range(extend=False)
            elif isinstance(value, dc.units.Quantity):
                value = convert_units(value.magnitude, coord.units, value.units)
            elif self.kwargs["samples"] and not isinstance(value, _DURATIONS):
                value = to_float(value) * step  # a plain number is samples
            count = to_float(value) / step
            if not (np.isfinite(count) and count >= 0):
                msg = (
                    f"gaussian_filter needs a finite, non-negative sigma, got {value}."
                )
                raise ParameterError(msg)
            axes.append(axis)
            size[axis] = count
        return meta, {"size": tuple(size), "axes": tuple(axes)}

    def chunk_contract(self, dtype, plan):
        """Return a reach of the truncated kernel's radius along each axis."""
        # The radius scipy cuts the kernel off at.
        widths = {
            axis: int(self.truncate * plan["size"][axis] + 0.5) for axis in plan["axes"]
        }
        return _reach(self.mode, widths, dtype)

    get_dtype = _double_unless_single

    def numpy_kernel(self, data, *, size, axes):
        """Return the data smoothed along the axes."""
        # Made floats first, as in sobel_filter: scipy returns the data's dtype.
        data = np.asarray(data, dtype=self.get_dtype(data.dtype))
        return np_gauss(
            input=data,
            sigma=tuple(size[x] for x in axes),
            axes=axes,
            mode=self.mode,
            cval=self.cval,
            truncate=self.truncate,
        )


class SlopeFilter(PatchProcessor):
    """
    Filter the patch over certain slopes in the 2D Fourier domain.

    Most commonly this is used as an F-K (frequency wavenumber)
    filter to attenuate energy with specified apparent velocities.

    Parameters
    ----------
    filt
        A length 4 array of the form [va, vb, vc, vd]. If invert is False,
        the filter selects the apparent velocities between 'vb' and 'vc'
        with tapering boundaries from 'va' to 'vb' and from 'vc' to 'vd'.
    dims
        The dimensions used to determine slope. The first dim is in the
        numerator and the second in the denominator. (eg distance, time)
        represents a velocity since distance/time has units of |L|/|T|
        (commonly m/s).
    directional
        If True, the filter should be considered direction. That is to say,
        the sign of the values in `filt` indicate the direction (towards or
        away) with increasing coordinate values.
        This can be used for up/down or left/right separation, assuming a
        near-linear fiber layout.
    invert
        If True, the filter represents a notch, meaning the slopes
        specified by the inner `filt` parameters are attenuated rather
        than those outside of them.

    Examples
    --------
    >>> # Example 1: Compare slope filtered patch to Non-filtered.
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>>
    >>> import dascore as dc
    >>> from dascore.units import Hz
    >>>
    >>>
    >>> # Apply taper function and bandpass filter along time axis from 1 to 500 Hz
    >>> patch = (
    ...     dc.get_example_patch('example_event_1')
    ...     .set_units(distance='m', time='s')
    ... 	.taper(time=0.05)
    ... 	.pass_filter(time=(1*Hz, 500*Hz))
    ... )
    >>> filt = np.array([2e3,2.2e3,8e3,2e4])
    >>> # Apply fk filter
    >>> patch_filtered = patch.slope_filter(
    ...     filt=filt,
    ... 	directional=False,
    ...     invert=False
    ... )
    >>> # Plot results
    >>> fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 8))
    >>> ax1 = patch.viz.waterfall(ax=ax1, scale=0.5)
    >>> _ = ax1.set_title('Raw')
    >>> ax2 = patch_filtered.viz.waterfall(ax=ax2, scale=0.5)
    >>> _ = ax2.set_title('Filtered')
    >>>
    >>> # Example 2: Inverted (notch) filter
    >>> patch_filtered = patch.slope_filter(filt=filt, invert=True)
    >>>
    >>> # Example 3: specify units
    >>> filt = np.array([2e3,2.2e3,8e3,2e4]) * dc.get_unit("m/s")
    >>> patch_filtered = patch.slope_filter(filt=filt)

    The [FK recipe](`dascore/docs/recipes/fk.qmd`) provides additional examples.
    """

    filt: Any
    dims: Any = ("distance", "time")
    directional: Any = False
    invert: Any = False

    __version__ = "1.3"

    @staticmethod
    def _check_inputs(patch, filt, dims):
        """Ensure inputs are valid."""
        sorted_filt = np.all(filt[:-1] <= filt[1:])
        if not (sorted_filt and len(filt) == 4):
            msg = f"filt must be a sorted length 4 sequence. You passed {filt}"
            raise ParameterError(msg)
        if missing := set(dims) - set(patch.coords.coord_map):
            msg = f"Cant apply slope filter. {missing} are missing from patch."
            raise ParameterError(msg)

    @staticmethod
    def _get_taper_mask(filt, slope, invert):
        """Get a mask for applying taper and attenuation."""
        fac = np.where(
            (slope >= filt[0]) & (slope <= filt[1]),
            1.0 - np.sin(0.5 * np.pi * (slope - filt[0]) / (filt[1] - filt[0])),
            1.0,
        )
        fac = np.where((slope >= filt[1]) & (slope <= filt[2]), 0.0, fac)
        fac = np.where(
            (slope >= filt[2]) & (slope <= filt[3]),
            np.sin(0.5 * np.pi * (slope - filt[2]) / (filt[3] - filt[2])),
            fac,
        )
        fac = fac if invert else 1.0 - fac
        return fac

    @staticmethod
    def _get_slope_array(dft_patch, directional, freq_dims):
        """Get an array which specifies slope."""
        dim1, dim2 = freq_dims[-1], freq_dims[-2]
        dims = dft_patch.dims
        ndims = dft_patch.ndim
        coord1 = dft_patch.coords.get_array(dim1)
        coord2 = dft_patch.coords.get_array(dim2) + sys.float_info.epsilon
        # Need to add appropriate blank dims to keep overall shape of patch.
        ax1, ax2 = dims.index(dim1), dims.index(dim2)
        shape_1 = broadcast_for_index(ndims, ax1, value=slice(None), fill=None)
        shape_2 = broadcast_for_index(ndims, ax2, value=slice(None), fill=None)
        # Then just allow broadcasting to do its magic
        slope = coord1[shape_1] / coord2[shape_2]
        if not directional:
            slope = np.abs(slope)
        return slope

    @staticmethod
    def _maybe_transform_units(filt, dft_patch, freq_dims, dims):
        """Handle units on filter."""
        # Hand the units/partial units in sequence.
        units = getattr(filt, "units", None)
        try:
            # Bound to a new name so the except branch still sees the original
            # ragged sequence rather than a half-assigned filt. A quantity's
            # magnitudes, as numpy would strip its units with warnings.
            array = np.array(getattr(filt, "magnitude", filt))
        except ValueError:
            array = quant_sequence_to_quant_array(filt)
        filt = array
        if units:
            filt = filt * dc.get_quantity(units)
        if not isinstance(filt, dc.units.Quantity):
            return filt
        array, units = np.asarray(filt.magnitude), filt.units
        coord_unit_1 = dft_patch.get_coord(freq_dims[-1]).units
        coord_unit_2 = dft_patch.get_coord(freq_dims[-2]).units
        if not (coord_unit_1 and coord_unit_2):
            msg = (
                f"Units of {units} specified in Patch.slope_filter, but units "
                f"are not defined for both specified dimensions: {dims}."
            )
            raise UnitError(msg)
        new_units = coord_unit_1 / coord_unit_2
        # Determine if we need to flip units.
        if new_units.dimensionality == (1 / units).dimensionality:
            array, units = np.sort(1 / array), invert_quantity(units)
        out = convert_units(array, new_units, units)
        return out

    # Away from a frequency dimension; see the function.
    position_free = _position_free_off_frequencies

    def get_metadata(self, meta):
        """Return the filtered metadata, the transforms and the slope mask."""
        filt, dims = self.filt, self.dims
        self._check_inputs(meta, filt, dims)
        freq_dims = tuple(f"ft_{x}" for x in dims)
        out, dft_plan = Dft(dim=dims).get_metadata(meta)
        transform = out is not meta
        slope = self._get_slope_array(out, self.directional, freq_dims)
        filt = self._maybe_transform_units(filt, out, freq_dims, dims)
        mask = self._get_taper_mask(filt, slope, self.invert)
        # Single for single data; a double mask would promote their spectra.
        if _is_single(meta.dtype):
            mask = mask.astype(np.float32)
        out = out.new(dtype=_result_dtype(out.dtype, mask.dtype))
        plan = {"transform": transform, "mask": mask, "dft": dft_plan, "idft": None}
        if transform:
            back = [x for x in out.dims if x not in meta.dims]
            out, plan["idft"] = Idft(dim=back).get_metadata(out)
            real = not _is_complex(meta.dtype)
            out = out.new(dtype=_result_dtype(out.dtype, real=real))
        return out, plan

    def kernel(self, data, **plan):
        """Return the data with the mask applied in the 2D Fourier domain."""
        xp = array_namespace(data)
        return self._filtered(data, xp, xp.fft, True, **plan)

    def numpy_kernel(self, data, **plan):
        """As `kernel`, transforming with scipy, as dft does for numpy data."""
        return self._filtered(data, array_namespace(data), sft, False, **plan)

    @staticmethod
    def _filtered(data, xp, fft, cast, *, transform, mask, dft, idft):
        """Return the data transformed, masked and transformed back."""
        real = not _is_complex(data.dtype)
        if transform:
            data = _dft_kernel(data, xp, fft, cast=cast, **dft)
        data = data * asarray_like(mask, data)
        if not transform:
            return data
        data = _idft_kernel(data, xp, fft, cast=cast, **idft)
        return Real().kernel(data) if real else data

"""
Functionality for Hampel despiking.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, ClassVar

import numpy as np
from scipy.ndimage import median_filter

from dascore.exceptions import ParameterError
from dascore.proc.filter import _WindowFilter
from dascore.utils.moving import has_engine, move_median


def _separable_median(data, size, mode, out):
    """
    Calculate centered medians along each dimension sequentially.
    """
    # Start by copying input data to output buffer
    np.copyto(out, data)
    current = out

    # Apply 1D median filters along each dimension with size > 1
    for axis, window_size in enumerate(size):
        if window_size > 1:
            # Use unified moving window interface with automatic engine selection
            filtered = move_median(
                current, window_size, axis=axis, engine="auto", mode=mode
            )
            np.copyto(current, filtered)

    return current


def _calculate_standard_median_and_mad(data, size, mode):
    """Calculate median and MAD using standard 2D median filters."""
    med = median_filter(data, size=size, mode=mode)
    abs_med_diff = np.abs(data - med)
    mad = median_filter(abs_med_diff, size=size, mode=mode)
    return med, abs_med_diff, mad


def _hampel_separable(dataf, size, mode, threshold):
    """Apply hampel filter using separable median filtering (faster approximation)."""
    # Pre-allocate buffers to reduce memory allocations
    med = np.empty_like(dataf)
    abs_med_diff = np.empty_like(dataf)
    mad = np.empty_like(dataf)

    # Calculate median using pre-allocated buffer
    _separable_median(dataf, size, mode, out=med)

    # Calculate absolute difference using out parameter for efficiency
    np.subtract(dataf, med, out=abs_med_diff)
    np.abs(abs_med_diff, out=abs_med_diff)

    # Calculate MAD using pre-allocated buffer
    _separable_median(abs_med_diff, size, mode, out=mad)

    # Handle zero MAD values in-place to avoid creating mad_safe array
    mad[mad == 0.0] = np.finfo(dataf.dtype).eps

    # Reuse abs_med_diff buffer for thresholded calculation
    np.true_divide(abs_med_diff, mad, out=abs_med_diff)

    # Final comparison using in-place assignment (abs_med_diff now contains
    # thresholded values).
    outlier_mask = abs_med_diff > threshold
    dataf[outlier_mask] = med[outlier_mask]

    return dataf


def _hampel_non_separable(dataf, size, mode, threshold):
    """
    Apply hampel filter using standard 2D median filtering
    (more accurate but slower).
    """
    # Use standard 2D median filter
    med, abs_med_diff, mad = _calculate_standard_median_and_mad(dataf, size, mode)

    # Handle mad values of 0 so denominator doesn't blow up
    mad_safe = np.where(mad == 0.0, np.finfo(dataf.dtype).eps, mad)

    # Hampel test and replacement
    thresholded = abs_med_diff / mad_safe

    # Use in-place assignment for consistency
    outlier_mask = thresholded > threshold
    dataf[outlier_mask] = med[outlier_mask]

    return dataf


class HampelFilter(_WindowFilter):
    """
    A Hampel filter implementation useful for removing spikes in data.

    Parameters
    ----------
    patch
        Input patch.
    threshold
        Outlier threshold in MAD units. Default is 10.0.
    samples
        If True, values specified by kwargs are in samples not coordinate units.
    approximate
        If True, use fast approximation algorithms for improved performance.
        This applies 1D median filters sequentially along each dimension
        instead of a true 2D median filter, providing a 3-4x speedup.
        The approximation is usually good enough for spike removal purposes.
    **kwargs
        Used to specify the lengths of the filter in each dimension. Each
        selected dim must be evenly sampled and should represent a window
        with an odd number of samples.

    Warning
    -------
    Runtime scales with the window's area when `approximate=False`, and
    with the sum of its sides when `approximate=True`, so large windows
    can be *very* slow. Installing `bottleneck` makes the approximate
    filter nearly insensitive to window size.

    Returns
    -------
    Patch with outliers replaced by local median.

    Notes
    -----
    When samples=False, even window lengths are bumped to the next odd
    value to ensure a clean median calculation. When samples=True, an
    even sample count raises a ParameterError.

    **Edge Handling:**
    - Edge effects may differ slightly between modes due to different padding
      strategies based on the patch's dimensionality and use of `approximate`
      parameter.

    **Performance:**
    - `approximate=True` provides 3-4x speedup over exact calculations
    - Installing the `bottleneck` package further improves
      approximate-mode performance, and makes it nearly insensitive to
      window size. Without it scipy is used instead.

    See Also
    --------
    - [Despiking recipe](`dascore/docs/recipes/despiking.qmd`)

    Examples
    --------
    >>> import numpy as np
    >>> import dascore as dc
    >>> # Get an example patch and add artificial spikes
    >>> patch = dc.get_example_patch()
    >>> data = patch.data.copy()
    >>> data[10, 5] = 10  # Add a large spike
    >>> patch = patch.update(data=data)
    >>>
    >>> # Apply hampel filter along time dimension with 0.2 unit window
    >>> filtered = patch.hampel_filter(time=0.2, threshold=3.5)
    >>> assert filtered.data.shape == patch.data.shape
    >>> # The spike should be reduced
    >>> assert abs(filtered.data[10, 5]) < abs(patch.data[10, 5])
    >>>
    >>> # Apply filter along multiple dimensions using samples and
    >>> # default threshold.
    >>> filtered_2d = patch.hampel_filter(time=5, distance=5, samples=True)
    >>> assert filtered_2d.data.shape == patch.data.shape
    >>>
    >>> # Use exact median calculations (slower, more accurate)
    >>> filtered_exact = patch.hampel_filter(
    ...     time=5, distance=5, samples=True, approximate=False
    ... )
    """

    __version__ = "1.1"
    threshold: Any = 10.0
    samples: Any = False
    approximate: Any = True

    _positional_fields = ()
    _window_rules: ClassVar[dict[str, Any]] = {"require_odd": True, "min_samples": 3}

    # The plan never reads where the coordinates start.
    position_free = True

    def get_metadata(self, meta):
        """Return the window, warning when it will be slow to filter with."""
        threshold = self.threshold
        if threshold <= 0 or not np.isfinite(threshold):
            msg = "hampel_filter threshold must be finite and greater than zero"
            raise ParameterError(msg)
        out, plan = super().get_metadata(meta)
        size = plan["size"]
        # Only bottleneck's moving median is flat in window size; the exact
        # filter and scipy's median_filter both grow with the window.
        fast = self.approximate and has_engine("bottleneck")
        # The cost tracks the window's area, so a 2D window is as expensive as
        # its samples multiplied.
        if not fast and math.prod(size) > 100:
            msg = (
                f"Large window size ({math.prod(size)} samples) may result in slow "
                "performance. Consider reducing the window size."
            )
            warnings.warn(msg, UserWarning, stacklevel=2)
        return out, plan

    def numpy_kernel(self, data, *, size, axes):
        """Return the data with outliers replaced by the local median."""
        # For now we just hardcode mode as it is probably the only one that
        # makes sense in a DAS data context.
        mode = "reflect"
        threshold = self.threshold
        # Need to convert ints to float for calculations to avoid roundoff error.
        # There were issues using np.issubdtype not working so this uses kind.
        is_int = data.dtype.kind in {"i", "u"}
        # Single precision holds 8 and 16 bits, the wider ones take double.
        dtype = np.result_type(data.dtype, np.float32) if is_int else data.dtype
        dataf = data.astype(dtype)
        # Apply hampel filtering using appropriate method
        if self.approximate:
            dataf = _hampel_separable(dataf, size, mode, threshold)
        else:
            # Use standard 2D median filter (more accurate but slower)
            dataf = _hampel_non_separable(dataf, size, mode, threshold)
        # Cast back to original dtype (round if original was integer)
        if np.issubdtype(data.dtype, np.integer):
            dataf = np.rint(dataf)
        return dataf.astype(data.dtype, copy=False)

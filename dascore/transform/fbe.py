"""
Patch function for 'Frequency-Band Energy' transform
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import ConfigDict

from dascore.core.processor import PatchProcessor
from dascore.exceptions import UnitError
from dascore.proc.filter import PassFilter
from dascore.proc.rolling import _PandasPatchRoller, _roller, _rolling_mean
from dascore.units import get_quantity
from dascore.utils.array import _is_offset_unit
from dascore.utils.array_api import _makes_real_floats
from dascore.utils.misc import check_filter_kwargs
from dascore.utils.patch import get_dim_sampling_rate


class Fbe(PatchProcessor):
    """
    Compute the rolling Frequency Band Energy in a window.
    This is the Root-Mean-Squared (RMS) of the Energy in a Frequency Band (the FBE),
    and commonly called 'the waterfall plot' in DAS-processing.
    This implementation is a wrapper to DASCore functionality:
        1) Apply a 'pass_filter' to the patch
        2) Apply rolling-function of a window along a coordinate
        3) Calculate RMS value


    Parameters
    ----------
    window
        window length in which to calculate energy (in units of the sampling rate)
    step
        time-step for rolling window. Defaults to original sampling rate, but this
        can be used for downsampling of the resulting patch.
        See also [rolling](`dascore.Patch.rolling`)
    db
        Return patch data in decibel [dB] instead of original units.
        Decibel is calculated as 20 * log10( sqrt(mean(x^2)) ).
    **kwargs
        Used to specify the dimension and associated frequency, wavelength, or
        equivalent limits. For example time=(1, 100) applies a time-dimension bandpass
        of 1-100 Hz. See [pass_filter](`dascore.Patch.pass_filter`) for more details.

    Returns
    -------
    PatchType
        A new patch containing FBE-RMS traces.

    Example
    --------
    >>> import dascore as dc
    >>>
    >>> p = dc.examples.example_event_2()
    >>>
    >>> fbe_patch = p.fbe(time=(100,200), window = 0.002)
    >>> ax = fbe_patch.viz.waterfall(cmap = 'Spectral_r')
    >>> _ = ax.set_title('FBE along time-axis')


    Or along the distance-axis:
    >>> import dascore as dc
    >>>
    >>> p = dc.examples.get_example_patch('example_event_2')
    >>>
    >>> fbe_patch = p.fbe(distance=(.01,.05), window = 5)
    >>> ax = fbe_patch.viz.waterfall(cmap = 'Spectral_r')
    >>> _ = ax.set_title('FBE along distance-axis')

    In windows of a long record, each filtered on its own:
    >>> # The windows overlap by at least the rolling window, and with a
    >>> # step they advance by a multiple of it: 15 ms here, every 0.5 ms.
    >>> windows = p.window(time=0.02, overlap=0.005)
    >>> fbe_patch = windows.fbe(time=(500, 2000), window=0.002, step=0.0005)

    Notes
    -----
    - The first samples have no whole window behind them and are NaN.
    - In a window of [`Patch.window`](`dascore.Patch.window`) those samples
      are discarded from each window and the rest blended, so the windows
      must overlap by at least the rolling window, and with a `step` must
      advance by a multiple of it. The first samples of the patch are NaN
      as they are here. Decibels are
      blended as they are, so where two windows meet the result lies
      between theirs in decibels.
    """

    __version__ = "1.1"
    window: Any
    step: Any = None
    db: Any = True

    model_config = ConfigDict(extra="allow")
    # The filter and the rolling windows are sized by the sampling alone.
    position_free = True

    def get_metadata(self, meta):
        """Return the energy's metadata, the filter and the rolling windows."""
        extras = self.model_extra or {}
        dim = check_filter_kwargs(extras)[0]
        plan = PassFilter(**extras).get_metadata(meta)[1]
        # Squaring the filtered data, as the energy does, refuses offset units.
        units = get_quantity(meta.attrs.data_units)
        if units is not None and _is_offset_unit(units):
            msg = (
                f"{np.power} is not defined for the offset units {units}; "
                "convert to an absolute unit (kelvin) first."
            )
            raise UnitError(msg)
        step = 1 / get_dim_sampling_rate(meta, dim) if self.step is None else self.step
        # Let `rolling` (metadata only) pick the window size and engine, so the
        # result matches `patch.rolling(...).mean()`.
        roller = _roller(meta, **{dim: self.window, "step": step})
        attrs = {"data_type": "frequency_band_energy"}
        if self.db:
            attrs["data_units"] = "dB"
        out = meta.new(coords=roller.get_coords())
        return out.new(attrs=attrs), plan | {
            "window": roller.window,
            "step": roller.step,
            "pandas": isinstance(roller, _PandasPatchRoller),
        }

    get_dtype = _makes_real_floats

    def halo(self, plan):
        """Return the samples a rolling window reads before the one it fills."""
        return {plan["axis"]: (plan["window"] - 1, 0)}

    def numpy_kernel(self, data, *, axis, sos, window, step, pandas):
        """Return the root-mean-square of the filtered data in each window."""
        filtered = PassFilter().numpy_kernel(data, axis=axis, sos=sos)
        # Squared in double, which holds the square of any single sample.
        double = np.promote_types(filtered.dtype, np.float64)
        filtered = filtered.astype(double, copy=False)
        mean = _rolling_mean(
            filtered**2, window=window, step=step, axis=axis, pandas=pandas
        )
        energy = mean**0.5
        out = np.log10(energy) * 20 if self.db else energy
        return out.astype(self.get_dtype(data.dtype), copy=False)

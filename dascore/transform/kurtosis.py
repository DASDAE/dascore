"""
Patch function for kurtosis transform
"""

from __future__ import annotations

import numpy as np
from pydantic import ConfigDict

from dascore.constants import samples_arg_description
from dascore.core.processor import PatchProcessor
from dascore.exceptions import ParameterError
from dascore.utils.array_api import _makes_real_floats
from dascore.utils.docs import compose_docstring
from dascore.utils.patch import get_dim_axis_value
from dascore.utils.time import to_float


def _get_window_samples(coord, dim, value, samples: bool) -> int:
    """Convert a window length along a coordinate to a validated sample count."""
    if coord.reverse_sorted:
        coord, _ = coord.sort()
    nwin = coord.get_sample_count(value, samples=samples)
    if nwin < 2:
        msg = (
            f"kurtosis window of {value} along dimension '{dim}' spans "
            f"{nwin} sample(s) but must span at least 2. The coordinate "
            f"step is {coord.step}."
        )
        raise ParameterError(msg)
    return nwin


@compose_docstring(sample_explanation=samples_arg_description)
class Kurtosis(PatchProcessor):
    """
    Compute kurtosis along a patch dimension.

    Seismic arrivals are more impulsive than approximately Gaussian background
    noise, so their windowed amplitude distribution has higher kurtosis. This
    makes kurtosis useful for detecting arrivals, especially P-wave onsets.

    Parameters
    ----------
    patch
        Input DASCore patch.
    samples
        {sample_explanation}
    recursive
        Use the recursive pseudo-kurtosis of @langet2014, an exponentially
        weighted estimator that avoids storing sliding windows. False computes
        ordinary windowed kurtosis.
    **kwargs
        Dimension and window length, such as ``time=0.5`` or
        ``distance=10 * dascore.units.m``.

    Returns
    -------
    PatchType
        A new patch with kurtosis traces.

    Examples
    --------
    >>> import dascore as dc
    >>> import numpy as np
    >>> patch = dc.get_example_patch("example_event_2")
    >>> kurtosis = patch.kurtosis(time=0.002)
    >>> _ = kurtosis.viz.waterfall(cmap="inferno")
    >>>
    >>> # Amplify a block of Gaussian noise to create an impulsive onset.
    >>> rng = np.random.default_rng()
    >>> data = rng.normal(size=patch.shape)
    >>> data[:, 300:450] *= 3
    >>> synthetic = patch.update(data=data)
    >>> onset = synthetic.kurtosis(time=0.002)
    """

    __version__ = "1.1"
    samples: bool = False
    recursive: bool = True

    model_config = ConfigDict(extra="allow")
    data_type = "kurtosis"

    # The plan never reads where the coordinates start.
    position_free = True

    def get_metadata(self, meta):
        """Return dimensionless metadata, the axis, step and window size."""
        dim, axis, winlen = get_dim_axis_value(meta, kwargs=self.model_extra or {})[0]
        coord = meta.get_coord(dim, require_evenly_sampled=True)
        step = abs(to_float(coord.step))
        nwin = _get_window_samples(coord, dim, winlen, self.samples)
        out = meta.new(attrs=meta.attrs.update(data_units=""))
        return out, {"axis": axis, "step": step, "nwin": nwin}

    get_dtype = _makes_real_floats

    def numpy_kernel(self, data, *, axis, step, nwin):
        """Return the kurtosis of every window along the axis."""
        # Imported here (not at module scope) to keep numba out of `import dascore`.
        from dascore.transform._kurtosis_kernels import (  # noqa: PLC0415
            _recursive_kurtosis,
            _windowed_kurtosis,
            _windowed_kurtosis_numpy,
        )

        # In double: the fourth moments cancel, which single cannot afford.
        moved = np.moveaxis(np.asarray(data, dtype=float), axis, 0)
        data_2d = moved.reshape(moved.shape[0], -1)
        if self.recursive:
            varx = np.var(data_2d, axis=0)
            out = _recursive_kurtosis(data_2d, step=step, winlen=nwin * step, varx=varx)
        else:
            jit = _windowed_kurtosis.jit_available
            windowed = _windowed_kurtosis if jit else _windowed_kurtosis_numpy
            out = windowed(data_2d, nwin=nwin)
        out = np.moveaxis(out.reshape(moved.shape), 0, axis)
        return out.astype(self.get_dtype(data.dtype), copy=False)

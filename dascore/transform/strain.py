"""Transformations related to strain."""

from __future__ import annotations

import math
import warnings
from numbers import Real
from typing import Any, ClassVar

import numpy as np

import dascore as dc
from dascore.constants import PatchType
from dascore.core.processor import PatchProcessor
from dascore.exceptions import CoordError, ParameterError, UnitError
from dascore.proc.basic import _as_float
from dascore.transform.differentiate import _Derivative, _derivative_metadata
from dascore.units import convert_units, get_factor_and_unit, get_unit
from dascore.utils.array_api import (
    _float_dtype,
    _is_single,
    _scaled_dtype,
    array_namespace,
)
from dascore.utils.misc import broadcast_for_index
from dascore.utils.patch import _exact_step, _refuse_segments

_UNEVEN_MSG = (
    "Only velocity_to_strain_rate with step_multiple=2 supports an unevenly "
    "sampled distance coordinate; use Patch.differentiate('distance', step=...) "
    "instead."
)


def _check_step_multiple(step_multiple) -> None:
    """Refuse a step multiple which is not positive."""
    if step_multiple <= 0:
        msg = "step_multiple must be positive."
        raise ParameterError(msg)


def _channel_step(coord):
    """Return the exact step of the channels; a float step keeps its type."""
    return _exact_step(coord) if coord.step_exact else coord.step


class VelocityToStrainRate(_Derivative):
    r"""
    Convert velocity DAS data to strain rate using central differences.

    When order=2 and step_multiple=2 the derivative for non-edge values
    is estimated by:

    $$
    \hat{f}(x) = \frac{f(x + (n/2)dx) - f(x - (n/2)dx)}{n dx}
    $$

    Where $dx$ is the distance step and $n$ is the step_multiple. Values for
    edges are estimate with the appropriate forward/backward stencils so that
    the shape of the output data match the input data. The equation
    becomes more complicated for higher order stencils.

    Parameters
    ----------
    patch
        A patch object containing DAS data. Note: attrs['data_type'] should be
        velocity.
    step_multiple
        The multiples of spatial sampling for the central averaging stencil.
        Must be even as odd values result in a staggered grid.
    order
        The order for the finite difference 1st derivative stencil (accuracy).
        It must be a multiple of 2

    Examples
    --------
    >>> from contextlib import suppress
    >>> import dascore as dc
    >>> from dascore.exceptions import MissingOptionalDependencyError
    >>> patch = dc.get_example_patch("deformation_rate_event_1")
    >>>
    >>> # Example 1
    >>> # Estimate the strain rate with a gauge length twice the distance step.
    >>> patch_strain = patch.velocity_to_strain_rate(step_multiple=2)
    >>>
    >>> # Example 2
    >>> # Estimate the strain rate with a 10th order filter. This will raise
    >>> # an exception if the package findiff is not installed.
    >>> with suppress(MissingOptionalDependencyError):
    ...     patch_strain = patch.velocity_to_strain_rate(order=10)
    >>>
    >>> # Example 3
    >>> # Estimate strain rate with a 4th order filter and gauge length 4 times
    >>> # the distance step.
    >>> with suppress(MissingOptionalDependencyError):
    ...     patch_strain = patch.velocity_to_strain_rate(step_multiple=4, order=4)

    Notes
    -----
    This is primarily used with Terra15 data and simply uses
    [patch.differentiate](`dascore.transform.differentiate.differentiate`)
    under the hood to calculate spatial derivatives.

    The output gauge length is equal to the step_multiple multiplied by the
    spacing along the distance coordinate, although the concept of
    gauge_length is more complex with higher order filters. See
    @yang2022filtering for more info.

    An unevenly sampled distance coordinate is differentiated by its labels
    and supports only the default `step_multiple=2`; the output then has no
    `gauge_length`, as there is no single step to multiply.

    See the [strain-rate note](`dascore/docs/notes/velocity_to_strain_rate.qmd`)
    for more details on step_multiple and order effects.

    The [edgeless](`dascore.Patch.velocity_to_strain_rate_edgeless`) version
    of this function removes potential edge effects and supports even and odd
    `step_multiple` values.
    """

    __version__ = "1.3"
    step_multiple: Any = 2
    order: Any = 2

    required_dims = ("distance",)
    required_attrs: ClassVar[dict[str, str]] = {"data_type": "velocity"}

    # The plan never reads where the coordinates start.
    position_free = True

    def get_metadata(self, meta):
        """Return strain rate metadata, and the spacing to differentiate by."""
        _check_step_multiple(self.step_multiple)
        if self.step_multiple % 2 != 0:
            msg = (
                "Step_multiple must be even. Use velocity_to_strain_rate_edgeless "
                "if odd step multiples are required."
            )
            raise ParameterError(msg)
        attrs, plan = _derivative_metadata(meta, ("distance",), self.step_multiple // 2)
        attrs = attrs.update(data_type="strain_rate")
        coord = meta.get_coord("distance")
        if coord.step is not None:
            gauge_length = _channel_step(coord) * self.step_multiple
            return meta.new(attrs=attrs.update(gauge_length=gauge_length)), plan
        if self.step_multiple != 2:
            raise CoordError(_UNEVEN_MSG)
        # An uneven coordinate has no single step to give a gauge length.
        return meta.new(attrs=attrs.drop("gauge_length")), plan


class VelocityToStrainRateEdgeless(PatchProcessor):
    r"""
    Estimate strain-rate using central differences.

    For odd step_multiple values this function estimates strain by taking a
    staggered central difference according to:

    $$
    \hat{f} = \frac{f(x + n * dx/2) - f(x - n * dx/2)}{dx}
    $$

    Where $dx$ is the spatial sampling and $n$ is the step_multiple. As a result
    the strain-rate between existing samples is estimated when $n$ is odd. Edges
    (points where full central differences are not possible) are discarded in
    the output.

    Parameters
    ----------
    patch
        A patch object containing DAS data. Note: attrs['data_type'] should be
        velocity.
    step_multiple
        The number of spatial sampling steps to use in the central averaging.

    Examples
    --------
    >>> import dascore as dc
    >>> patch = dc.get_example_patch("deformation_rate_event_1")
    >>>
    >>> # Example 1
    >>> # Estimate strain rate with a gauge length equal to distance step.
    >>> patch_strain = patch.velocity_to_strain_rate_edgeless(step_multiple=1)
    >>>
    >>> # Example 2
    >>> # Estimate strain rate with a gauge length 5 times the distance step.
    >>> patch_strain = patch.velocity_to_strain_rate_edgeless(step_multiple=5)

    Notes
    -----
    See [velocity_to_strain_rate](`dascore.Patch.velocity_to_strain_rate`)
    for a similar function which does not change the shape of the patch.

    The resulting gauge length is equal to the step_multiple multiplied by
    the sampling along the distance dimension. An unevenly sampled distance
    coordinate raises; use
    [differentiate](`dascore.transform.differentiate.differentiate`) instead.

    See the
    [strain-rate note](`dascore/docs/notes/velocity_to_strain_rate.qmd`)
    for more details on step_multiple and order effects.
    """

    __version__ = "1.3"
    step_multiple: Any = 1

    required_dims = ("distance",)
    required_attrs: ClassVar[dict[str, str]] = {"data_type": "velocity"}

    def get_metadata(self, meta):
        """Return the metadata between samples, and the differencing plan."""
        step_multiple = self.step_multiple
        _check_step_multiple(step_multiple)
        _refuse_segments(meta, "distance", "velocity_to_strain_rate_edgeless")
        if meta.get_coord("distance").step is None:
            raise CoordError(_UNEVEN_MSG)
        coord = meta.get_coord("distance", require_evenly_sampled=True)
        gauge_length = step_multiple * _channel_step(coord)
        # The two samples, step_multiple apart, which straddle each new one.
        keys = [
            meta.coords.select_indexers(distance=x, samples=True)[1]
            for x in ((step_multiple, None), (None, -step_multiple))
        ]

        # Need to get distance values between current ones.
        dists = coord.values
        new_dist = (dists[step_multiple:] + dists[:-step_multiple]) / 2
        # midpoints keep the distance units; what rode the channels cannot
        new_coords = meta.coords.update(distance=coord.update(values=new_dist))

        # Handle unit conversions.
        new_data_units = None
        data_units = dc.get_quantity(meta.attrs.data_units)
        dist_units = dc.get_quantity(coord.units)
        if data_units and dist_units:
            new_data_units = data_units / dist_units

        new_attrs = meta.attrs.update(
            data_type="strain_rate",
            gauge_length=gauge_length,
            data_units=new_data_units,
        )
        # A difference divided by the gauge length, promoted with it; single
        # data are divided in double, then given back single.
        promote = () if _is_single(meta.dtype) else (gauge_length,)
        dtype = _float_dtype(meta.dtype, *promote)
        out = meta.new(coords=new_coords, attrs=new_attrs, dtype=dtype)
        axis = meta.get_axis("distance")
        ahead, behind = (
            broadcast_for_index(meta.ndim, axis, x["distance"]) for x in keys
        )
        return out, {"ahead": ahead, "behind": behind, "gauge_length": gauge_length}

    def kernel(self, data, *, ahead, behind, gauge_length):
        """Return the difference of samples step_multiple apart, per gauge."""
        data = _as_float(data)  # a difference of whole numbers can wrap
        if not _is_single(data.dtype):
            return (data[ahead] - data[behind]) / gauge_length
        out = (data[ahead] - data[behind]) / np.float64(gauge_length)
        return array_namespace(out).astype(out, _float_dtype(data.dtype))


def _get_strain_data_type(units) -> str:
    """Get the strain data_type implied by the converted data units."""
    return "strain_rate" if units.dimensionality.get("[time]") == -1 else "strain"


def _get_gauge_length(patch: PatchType, gauge_length) -> float:
    """
    Return the gauge length in meters, from the argument or the patch attrs.

    Attrs read from a file carry whatever the file held, so every value
    which is not a positive number is rejected here. A comparison against
    zero is not enough on its own: text fails it outright, and nan and inf
    pass it and go on to make a patch of nan or of zeros.
    """
    stored = getattr(patch.attrs, "gauge_length", None)
    gauge = convert_units(gauge_length if gauge_length is not None else stored, "m")
    if isinstance(gauge, np.ndarray) and gauge.size == 1:
        gauge = gauge.item()  # a scalar a caller left in its array box
    # bool is a Real, and True would otherwise pass as a one meter gauge.
    if isinstance(gauge, Real) and not isinstance(gauge, bool):
        meters = float(gauge)
        if math.isfinite(meters) and meters > 0:
            return meters
    msg = (
        f"Gauge length must be a positive number, got {gauge!r}. Pass it with "
        "the gauge_length argument or set it in the patch attrs."
    )
    raise ParameterError(msg)


class RadiansToStrain(PatchProcessor):
    r"""
    Convert data in radians to strain (rate).

    This applies the simple formula found in @lindsey2020broadband to convert
    data whose units have a radians component to strain.

    Parameters
    ----------
    gauge_length ($L_g$)
        The gauge length in meters. Only used for phase that is not already
        normalized per unit length (rad or rad/s); ignored for rad/m and
        rad/(m*s).
    wave_length ($\lambda$)
        The laser wavelength in m. Defaults to the patch's `laser_wavelength`
        attr, else 1550e-9.
    stress_constant ($\zeta$)
        The stress constant.
    refractive_index ($n$)
        The refractive index of the cable. Defaults to the patch's
        `refractive_index` attr, else 1.445.

    Examples
    --------
    >>> import dascore as dc
    >>> patch = (
    ...     dc.get_example_patch()
    ...     .update_attrs(data_units="rad", gauge_length=10)
    ...     .radians_to_strain()
    ... )
    >>> assert patch.attrs.data_type == "strain"

    Notes
    -----
    Equation 3 of @lindsey2020broadband:
    $$
    \epsilon_{xx}(t, x_j) = \frac{\lambda}{4 \pi n L_{g} \zeta} \Delta \Phi
    $$

    For phase already normalized per length (rad/m or rad/(m*s)), the
    gauge-length division is omitted. Outputs are strain or strain/s,
    respectively; no time integration is performed.

    The output `data_type` is set from the converted data units; it is
    "strain_rate" when they are strain per unit time (eg rad/s becomes
    strain/s) and "strain" otherwise.
    """

    __version__ = "1.2"
    gauge_length: Any = None
    wave_length: float | None = None
    stress_constant: float = 0.79
    refractive_index: float | None = None

    # The plan never reads where the coordinates start.
    position_free = True

    def get_metadata(self, meta):
        """Return strain metadata and the factor for phase units."""
        # Normalize prefixed and aliased units (mrad, Radians) to rad.
        data_units = meta.attrs.get("data_units", None)
        d_factor, d_units = get_factor_and_unit(data_units, simplify=True)
        # If units doesn't contain radians just return so function is idempotent
        if str(dc.get_unit("radians")) not in str(d_units):
            msg = (
                f"Patch {meta} has no radians in its data_units, "
                f"skipping strain conversion."
            )
            warnings.warn(msg)
            return meta, {}
        units = get_unit(d_units)
        dimensions = units.dimensionality
        supported = ("rad", "rad/s", "rad/m", "rad/m/s")
        if dimensions not in [get_unit(unit).dimensionality for unit in supported]:
            msg = f"radians to strain failed to convert {data_units} to strain."
            raise UnitError(msg)
        normalized = dimensions.get("[length]", 0) == -1
        wave_length, index = self.wave_length, self.refractive_index
        if wave_length is None:
            wave_length = meta.attrs.get("laser_wavelength")
        if wave_length is None:
            wave_length = 1550e-9
        if index is None:
            index = meta.attrs.get("refractive_index")
        if index is None:
            index = 1.445
        const = wave_length / (4 * np.pi * index * self.stress_constant)
        new_units = units * get_unit("strain/radians")
        if normalized:
            # For example, OptoDAS files can contain rad/(m*s): phase is already
            # normalized per metre, so dividing by gauge length again is incorrect.
            new_units = new_units * get_unit("m")
        else:
            const = const / _get_gauge_length(meta, self.gauge_length)
        # Radians wasn't eliminated from the output units. Something went wrong.
        if str(dc.get_unit("radians")) in str(new_units):
            msg = f"radians to strain failed to convert {data_units} to strain."
            raise UnitError(msg)
        # Build output meta
        new_attrs = meta.attrs.update(
            data_units=new_units, data_type=_get_strain_data_type(new_units)
        )
        dtype = _scaled_dtype(meta.dtype, const, d_factor)
        plan = {"const": const, "factor": d_factor}
        return meta.new(attrs=new_attrs, dtype=dtype), plan

    def kernel(self, data, *, const=None, factor=None):
        """Return scaled strain data, or unchanged non-phase data."""
        return data if const is None else data * const * factor

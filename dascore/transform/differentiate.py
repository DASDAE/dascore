"""Module for performing differentiation on patches."""

from __future__ import annotations

from operator import truediv
from typing import Any

import numpy as np

from dascore.compat import is_array
from dascore.core.processor import PatchProcessor
from dascore.exceptions import ParameterError
from dascore.utils.array_api import _float_dtype, _is_single, _makes_floats
from dascore.utils.misc import broadcast_for_index, iterate, optional_import
from dascore.utils.patch import (
    _get_data_type_from_dims,
    _get_data_units_from_dims,
    _get_dx_or_spacing_and_axes,
    _refuse_segments,
)


def _grad_diff(ar, axes, dxs):
    """Perform differentiation on the data using np.grad."""
    for ax, dx in zip(axes, dxs):
        ar = np.gradient(ar, dx, axis=ax, edge_order=2)
    return ar


def _findiff_diff(data, axis, order, dx):
    """Use findiff to get differences along specified dimensions."""
    findiff = optional_import("findiff")
    if data.dtype.kind in "biuf" and not _is_single(data.dtype):
        # Widened with a scalar spacing, as stated; findiff 0.16.3 keeps half.
        scalars = [x for x in dx if not is_array(x)]
        data = data.astype(_float_dtype(data.dtype, *scalars), copy=False)
    if len(axis) > 1:
        orders = [1] * len(axis)  # always first order (first derivative).
        tuples = [tuple(x) for x in zip(axis, dx, orders)]
        func = findiff.FinDiff(*tuples, acc=order)
    else:
        func = findiff.FinDiff(axis[0], dx[0], 1, acc=order)
    out = func(data)
    return out


def _get_diff(order, data, axes, dx_or_spacing):
    """Get the diff of an array along specified axes."""
    if order == 2:
        new_data = _grad_diff(data, axes, dx_or_spacing)
    else:
        new_data = _findiff_diff(data, axes, order, dx_or_spacing)
    return new_data


def _strided_diff(order, data, axes, dx_or_spacing, step):
    """Calculate a strided differentiation along specified axes."""
    new_data = None
    dx_or_space = dx_or_spacing[0]
    for step_ in range(step):
        current_slice = slice(step_, None, step)
        slicer = broadcast_for_index(data.ndim, axes[0], current_slice)
        # Need to either double DX or slice the coordinate spacing to
        # account for the fact we are skipping some columns/rows.
        dx = dx_or_space[current_slice] if is_array(dx_or_space) else dx_or_space * step
        sub = _get_diff(order, data[slicer], axes, [dx])
        if new_data is None:
            new_data = np.empty_like(data, dtype=sub.dtype)
        new_data[slicer] = sub
    assert new_data is not None
    return new_data


def _derivative_metadata(meta, dims, step):
    """Return the attrs of a derivative over dims, and the kernel's plan."""
    _refuse_segments(meta, dims, "differentiate")
    dx_or_spacing, axes = _get_dx_or_spacing_and_axes(meta, dims, exact=True)
    if step > 1 and len(axes) > 1:
        msg = "Step in patch.differentiate can only be used along one axis."
        raise ParameterError(msg)
    data_units = _get_data_units_from_dims(meta, dims, truediv)
    data_type = _get_data_type_from_dims(meta, dims, differentiate=True)
    attrs = meta.attrs.update(data_units=data_units, data_type=data_type)
    return attrs, {"axes": axes, "spacing": dx_or_spacing, "step": step}


class _Derivative(PatchProcessor):
    """A first derivative by finite differences, of accuracy `order`."""

    name = None

    get_dtype = _makes_floats

    def numpy_kernel(self, data, *, axes, spacing, step):
        """Return the derivative of the data along the axes."""
        order = self.kwargs["order"]
        if step > 1:
            out = _strided_diff(order, data, axes, spacing, step)
        else:  # This avoids an extra copy of the array, so merits its own case.
            out = _get_diff(order, data, axes, spacing)
        # A datetime's float64 spacing promotes single data, which are cast back.
        single = _is_single(data.dtype)
        return out.astype(self.get_dtype(data.dtype), copy=False) if single else out


class Differentiate(_Derivative):
    r"""
    Calculate first derivative along dimension(s) using central differences.

    The shape of the output patch is the same as the input patch. Derivative
    along edges are calculated with the same order (accuracy) as central
    points using non-centered stencils.

    Parameters
    ----------
    patch
        The patch to differentiate.
    dim
        The dimension(s) along which to differentiate. If None differentiates
        over all dimensions.
    order
        The order of the differentiation operator. Must be a positive, even
        integer.
    step
        The number of columns/rows to skip for differentiation.
        eg: an array of [a b c d e] uses b and d to calculate diff of c when
        step = 1 and order = 2. When step = 2, a and e are used to calculate
        diff at c.

    Notes
    -----
    For order=2 (the default) numpy's gradient function is used. When
    order != 2, the optional package findiff must be installed in which case
    order is interpreted as accuracy ("order" means order of differentiation
    in that package).

    Strided output uses the derivative backend's result dtype, including
    floating-point results for integer input and complex-valued derivatives.

    The second order first derivative, for an evenly spaced coordinate,
    is defined as:

    $$
    \hat{f}(x) = \frac{f(x + dx) - f(x - dx)}{2dx} + O({dx}^2)
    $$

    Where $\hat{f}(x)$ is the estimated derivative of $f$ at $x$, $dx$ is
    the sample spacing, and $O$ is the error term.

    The output `data_type` is mapped through the pairs a derivative is
    known to relate: along `time` displacement, velocity and acceleration
    follow one another and strain becomes strain_rate (phase becomes
    phase_rate); along `distance` motion becomes strain, which is what
    [velocity_to_strain_rate](`dascore.Patch.velocity_to_strain_rate`)
    does. A derivative the pairs cannot name all the way through --
    of an unknown `data_type`, or over both dimensions at once -- is a
    quantity with no label here, and clears `data_type` rather than
    leaving a stale one on it.

    A dimension of more than one segment (from `concatenate`, or samples
    removed from its middle) raises; use [fill_gaps](`dascore.Patch.fill_gaps`)
    or [split_gaps](`dascore.Patch.split_gaps`) first. One list of labels,
    with or without a step, is an irregular axis, differentiated by its label spacing.

    Examples
    --------
    >>> import dascore as dc
    >>> patch = dc.get_example_patch()
    >>>
    >>> # Example 1
    >>> # 2nd order stencil for 1st derivative along time dimension
    >>> patch_diff_1 = patch.differentiate(dim='time', order=2)
    >>>
    >>> # Example 2
    >>> # 1st derivative along all dimensions
    >>> patch_diff_2 = patch.differentiate(dim=None)
    >>>
    >>> # Example 3
    >>> # 1st derivative using a step size of 3. This spaces out the columns
    >>> # or rows used for estimating the derivative.
    >>> patch_diff_3 = patch.differentiate(dim="distance", step=3, order=2)
    """

    __version__ = "1.4"
    dim: Any
    order: Any = 2
    step: Any = 1

    # The plan never reads where the coordinates start.
    position_free = True

    def get_metadata(self, meta):
        """Return the derivative's units and data_type, and the spacing."""
        dims = iterate(self.dim if self.dim is not None else meta.dims)
        attrs, plan = _derivative_metadata(meta, dims, self.step)
        out = meta.new(attrs=attrs)
        if self.order != 2 and not _is_single(meta.dtype):
            # findiff promotes with a scalar spacing: a datetime's is float64.
            scalars = [x for x in plan["spacing"] if not is_array(x)]
            out = out.new(dtype=_float_dtype(meta.dtype, *scalars))
        return out, plan

"""
One gap contract: a tolerance, its predicate, and mesh edges.

A gap is a spacing wider than a sampling step allows. Every place DASCore
asks the question (a coordinate's discontinuities, a spool's chunk plan
and gap report, a waterfall's painted seams) states its tolerance in its
own spelling, converts it here, and gets one verdict for one
``(spacing, step, tolerance)``.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, fields, replace
from datetime import timedelta
from itertools import zip_longest
from typing import Any

import numpy as np
import pandas as pd

from dascore.exceptions import ParameterError, UnitError
from dascore.units import (
    DimensionalityError,
    Quantity,
    convert_units,
    get_quantity,
    get_quantity_str,
    is_data_size,
    is_percent,
)
from dascore.utils.time import (
    dtype_time_like,
    is_datetime64,
    is_timedelta64,
    to_float,
    to_timedelta64,
)

# The default continuity tolerance, in samples.
DEFAULT_TOLERANCE = 1.5


def _quantity_to_dim_value(quant, dtype, units, prefix):
    """
    Convert a (non-size) length quantity into a dimension's own scalar.

    ``units`` are the dimension's units; ``...`` means none were recorded.
    ``prefix`` opens the error messages.
    """
    if dtype_time_like(dtype):
        try:
            seconds = quant.to("s").magnitude
        except DimensionalityError:
            msg = (
                f"{prefix}: the coordinate is time-like, so the "
                "value must have units of time."
            )
            raise UnitError(msg) from None
        try:
            return to_timedelta64(seconds)
        except OverflowError:
            msg = f"{prefix}: it is too large to express as a time."
            raise ParameterError(msg) from None
    if units is ...:
        # envelopes are native magnitudes, so there is nothing to convert to
        msg = (
            f"{prefix}: the frame records no units for the coordinate, "
            "so a unit-bearing length is ambiguous."
        )
        raise UnitError(msg)
    if units is None or pd.isnull(units) or units == "":
        msg = (
            f"{prefix}: the coordinate has no units, so a "
            "unit-bearing length is ambiguous."
        )
        raise UnitError(msg)
    try:
        # A length is a DELTA: converting through two anchor points cancels
        # an affine unit's offset (20 degC of extent is 36 degF, never 68).
        magnitude, from_units = float(quant.magnitude), str(quant.units)
        anchor = convert_units(0.0, to_units=units, from_units=from_units)
        return convert_units(magnitude, to_units=units, from_units=from_units) - anchor
    except (DimensionalityError, UnitError):
        msg = f"{prefix}: incompatible with the coordinate's units of {units}."
        raise UnitError(msg) from None


def _check_tolerance_value(value, name, shown=None, *, allow_infinite=False):
    """
    Reject a tolerance no gap could be measured against.

    An infinite sample count is a coherent request (no boundary is ever a
    gap) but an infinite distance is not a distance, so only the count is
    allowed to be one.
    """
    shown = value if shown is None else shown
    # One tolerance, not one per patch: a one-element array passes every
    # test below and then broadcasts through the gap comparison.
    if np.asarray(value).ndim:
        msg = (
            f"The tolerance for {name!r} must be a single value, got an "
            f"array of {np.asarray(value).size}."
        )
        raise ParameterError(msg)
    try:
        null = bool(pd.isnull(value))
        # A bare 0 would make numpy cast the timedelta to a generic unit.
        zero = to_timedelta64(0) if is_timedelta64(value) else 0
        negative = not null and value < zero
    except TypeError:
        msg = (
            f"The tolerance for {name!r} must be a sample count, a quantity, "
            f"or a timedelta, got {shown!r}. A unit-bearing string becomes a "
            "quantity with dascore.get_quantity."
        )
        raise ParameterError(msg) from None
    if null or (not allow_infinite and not np.isfinite(value)):
        msg = f"The tolerance for {name!r} must be finite, got {shown}."
        raise ParameterError(msg)
    if negative:
        msg = f"The tolerance for {name!r} must not be negative, got {shown}."
        raise ParameterError(msg)


@dataclass(frozen=True)
class GapTolerance:
    """
    How far past one step a spacing may reach before it is a gap.

    Two constructors, one predicate. ``samples(k)`` allows ``k`` steps
    between neighbouring samples (``k = 1`` is contiguity); ``absolute(q)``
    allows one step plus ``q`` in the coordinate's own units, so the excess
    over the step is what is bounded. `resolve` converts an absolute
    quantity or timedelta into a coordinate's own scalar; until then
    `is_gap` cannot be asked of it.

    Examples
    --------
    >>> from dascore.utils.gaps import GapTolerance
    >>> tol = GapTolerance.samples(1.5)
    >>> bool(tol.is_gap(2.0, step=1.0)), bool(tol.is_gap(1.4, step=1.0))
    (True, False)
    >>> GapTolerance.absolute(0.5).is_gap(1.6, step=1.0)
    np.True_
    """

    # exactly one is set: the allowed spacing in steps, or in units
    count: float | None = None
    excess: Any = None
    # whether the excess is a seam's whole width, not its part past one step
    seam: bool = False
    # whether a spacing counts the missing positions a fill would write
    # (the nearest whole steps), as `Patch.fill_gaps` measures a hole
    nearest: bool = False

    def __post_init__(self):
        if (self.count is None) == (self.excess is None):
            msg = "A GapTolerance is a sample count or an absolute excess, not both."
            raise ParameterError(msg)
        if self.count is not None:
            _check_tolerance_value(self.count, "count", allow_infinite=True)
        else:
            excess = self.excess
            value = excess.magnitude if isinstance(excess, Quantity) else excess
            _check_tolerance_value(value, "excess", shown=excess)

    def __str__(self):
        if self.count is not None:
            return f"{self.count:g} samples"
        return f"{self.excess} {'seam' if self.seam else 'excess'}"

    @classmethod
    def samples(cls, count) -> GapTolerance:
        """A spacing is a gap past ``count`` steps."""
        return cls(count=float(count))

    @classmethod
    def absolute(cls, excess) -> GapTolerance:
        """A spacing is a gap past one step plus ``excess``, in coordinate units."""
        return cls(excess=excess)

    @classmethod
    def from_user(cls, tolerance, name: str = "tolerance", seam=False) -> GapTolerance:
        """
        Read a tolerance as the public entry points spell it.

        A number is a multiple of the sampling interval; a quantity or
        timedelta states an absolute excess in the coordinate's units, or
        the seam's whole width if ``seam``. A dimensionless quantity is the
        multiple it spells out.
        """
        if isinstance(tolerance, GapTolerance):
            return tolerance
        if isinstance(tolerance, timedelta) or is_timedelta64(tolerance):
            return cls(excess=to_timedelta64(tolerance), seam=seam)
        if isinstance(tolerance, Quantity):
            if is_data_size(tolerance):
                msg = (
                    f"Cannot use a tolerance of {tolerance} for {name!r}: a data "
                    "size does not measure a gap along a coordinate."
                )
                raise UnitError(msg)
            if is_percent(tolerance):
                msg = (
                    f"Cannot use a tolerance of {tolerance} for {name!r}: a "
                    "percentage is neither a sample count nor a length. Pass the "
                    "count itself, or a length in the coordinate's units."
                )
                raise UnitError(msg)
            if not tolerance.dimensionless:
                return cls(excess=tolerance, seam=seam)
            tolerance = float(tolerance.m_as("dimensionless"))
        _check_tolerance_value(tolerance, name, allow_infinite=True)
        return cls(count=float(tolerance))

    def resolve(self, dtype, units, name: str = "tolerance") -> GapTolerance:
        """
        Convert an absolute excess into a coordinate's own scalar.

        A plain number is already in coordinate units (seconds for time);
        a timedelta against a numeric coordinate is a length in seconds.
        """
        excess, time_like = self.excess, dtype_time_like(dtype)
        if self.count is not None:
            return self
        if is_timedelta64(excess) and not time_like:
            excess = get_quantity(f"{to_float(excess)} s")
        if isinstance(excess, Quantity) and excess.dimensionless:
            excess = float(excess.m_as("dimensionless"))  # a plain number
        if isinstance(excess, Quantity):
            prefix = f"Cannot use a tolerance of {excess} for {name!r}"
            excess = _quantity_to_dim_value(excess, dtype, units, prefix)
        elif time_like:
            excess = to_timedelta64(excess)
        return replace(self, excess=excess)

    def is_gap(self, delta, step):
        """
        Whether each spacing ``delta`` is a gap against sampling ``step``.

        Both are magnitudes or signed values in the coordinate's scalar
        (an absolute tolerance must already be resolved). An unknown step
        (NaN) is never a gap against a sample count, and against an
        absolute excess the step counts as nothing.
        """
        delta = np.abs(np.asarray(delta))
        step = np.abs(np.asarray(step))
        if self.count is not None:
            with np.errstate(invalid="ignore"):
                margin = step * self.count
        else:
            margin = np.where(pd.isnull(step) | self.seam, 0, step) + self.excess
        if is_timedelta64(margin) and np.isfinite(self.count or 0):
            # Time labels floor exact positions to whole nanoseconds and a
            # stated step rounds to one, so allow a nanosecond per step, but
            # stay short of the next whole sample.
            cap = np.timedelta64(2 + math.ceil(self.count or 1), "ns")
            with np.errstate(divide="ignore", invalid="ignore"):
                room = (margin // step + 1) * step - margin - np.timedelta64(1, "ns")
            slack = np.minimum(cap, np.maximum(room, np.timedelta64(0, "ns")))
            margin = margin + np.where(pd.isnull(step), cap, slack)
        return delta > margin


@dataclass(frozen=True, slots=True)
class RunRecord:
    """
    One segment of a coordinate's labels.

    A coordinate states its segments as these, and a spool index stores
    them as rows, so the gap questions below get one answer whichever is
    asked. ``count`` samples span the labels ``min`` to ``max``; ``step``
    is a grid segment's own, None for labels, whose ``direction`` says
    which way they run as a coordinate's does.
    """

    count: int
    min: Any
    max: Any
    step: Any = None
    direction: int | None = None

    def __setstate__(self, state):
        """Unpickle, a record pickled before ``direction`` stating none."""
        for field, value in zip_longest(fields(self), state):
            object.__setattr__(self, field.name, value)


# --- mesh edges for plotting


def _to_numeric(values):
    """Convert timedeltas to seconds while retaining other numeric values."""
    values = np.asarray(values)
    return to_float(values) if is_timedelta64(values) else values


def _normalize_coord_values(values):
    """Normalize coordinate values for gap and edge calculations."""
    values = np.asarray(values)
    if is_datetime64(values):
        return values.astype("datetime64[ns]")
    return _to_numeric(values)


def is_monotonic_and_finite(values) -> bool:
    """Return True when values are finite and strictly monotonic."""
    values = _normalize_coord_values(values)
    if not np.all(np.isfinite(values)):
        return False
    diffs = _to_numeric(np.diff(values))
    return bool(not len(diffs) or np.all(diffs > 0) or np.all(diffs < 0))


def _cell_step(declared, values):
    """A declared step as the magnitude the normalized values are spaced in."""
    if declared is None or pd.isnull(declared):
        return None
    if is_datetime64(values):
        # datetime values keep their dtype, so their step stays a timedelta
        return np.abs(np.asarray(declared).astype("timedelta64[ns]"))[()]
    return np.abs(_to_numeric([declared])[0])


def get_gap_edges(coord, tolerance: GapTolerance | None = None):
    """
    Return cell edges and gap locations for drawing a coordinate as cells.

    Cells follow the centre convention: an edge sits halfway between
    neighbouring values, and across a gap each side gets a cell one step
    wide instead. The step is the coordinate's declared one when it has
    one, else its first segment's, and the median spacing otherwise.
    Timedelta coordinates are converted to seconds; datetimes are kept for
    plotting libraries which convert them.

    Parameters
    ----------
    coord
        A one-dimensional monotonic coordinate (or its values).
    tolerance
        Which spacings are gaps. None means none are.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Cell edges and a Boolean array marking a gap after each value.

    See Also
    --------
    [`Spool.get_gaps`](`dascore.core.spool.Spool.get_gaps`) answers the
    other gap question: where whole patches fail to meet, read from the
    index rather than from a coordinate's values.
    """
    values = _normalize_coord_values(getattr(coord, "values", coord))
    declared = getattr(coord, "step", None)
    if declared is None and len(getattr(coord, "runs", ())) > 1:
        # segments share no step, so the first grid's own sizes cells
        grids = (x for x in coord.runs if hasattr(x, "step_num"))
        declared = next((x.step(coord.dtype) for x in grids), None)
    step = _cell_step(declared, values)
    if len(values) == 1:
        if step is None:
            msg = "Singleton coordinate has no inferred cell width; using a default."
            warnings.warn(msg, UserWarning, stacklevel=2)
            if is_datetime64(values):
                step = np.asarray(np.timedelta64(1, "D")).astype("timedelta64[ns]")[()]
            else:
                step = 1
        return np.asarray([values[0] - step / 2, values[0] + step / 2]), np.zeros(
            0, dtype=bool
        )
    diffs = np.diff(values)
    numeric_diffs = _to_numeric(diffs)
    if step is None:
        step = np.median(np.abs(diffs))
    gap_mask = np.zeros(len(diffs), dtype=bool)
    if tolerance is not None:
        # time in whole nanoseconds, whose rounding the tolerance allows for
        raw = np.asarray(getattr(coord, "values", coord))
        raw_step = to_timedelta64(step) if raw.dtype.kind in "mM" else step
        units = get_quantity_str(getattr(coord, "units", None))
        tolerance = tolerance.resolve(raw.dtype, units)
        gap_mask = tolerance.is_gap(np.diff(raw), raw_step)
    if not np.any(gap_mask):
        edges = np.concatenate(
            (
                [values[0] - diffs[0] / 2],
                values[:-1] + diffs / 2,
                [values[-1] + diffs[-1] / 2],
            )
        )
        return edges, gap_mask
    direction = 1 if numeric_diffs[0] > 0 else -1
    signed_step = direction * step
    first_step = signed_step if gap_mask[0] else diffs[0]
    last_step = signed_step if gap_mask[-1] else diffs[-1]
    edges = [values[0] - first_step / 2]
    for index, diff in enumerate(diffs):
        if gap_mask[index]:
            edges.extend(
                [
                    values[index] + signed_step / 2,
                    values[index + 1] - signed_step / 2,
                ]
            )
        else:
            edges.append(values[index] + diff / 2)
    edges.append(values[-1] + last_step / 2)
    return np.asarray(edges), gap_mask

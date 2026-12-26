"""Utilities for chunking dataframes.

The interval math here is consumed by the chunk planner
(`dascore.utils._chunk_plan`), which replaced the old ChunkManager.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from dascore.exceptions import ChunkError, ParameterError
from dascore.utils.time import (
    is_datetime64,
    is_timedelta64,
    to_datetime64,
    to_timedelta64,
)

# Slack (in steps) so an edge a float rounding short of a label still holds it.
_GRID_SNAP_RTOL = 1e-9
# Steps a read widens a float bound by, as a label is known only to rounding.
_READ_PAD = 0.1


@dataclass(frozen=True)
class ChunkPlan:
    """
    A materialization-free description of a chunk operation.

    Attributes
    ----------
    outputs
        One row per output patch: `{dim}_min/max/step` for the chunked
        dimension, an `output_id`, and all carried columns (group attrs,
        dims, structural def keys, conflict-policed attrs).
    members
        Instruction rows binding outputs to sources: `output_id`,
        `_patch_row`, the exact `{dim}_min/max` trim for that member, and
        `_modified` (False when the member loads whole). A chunk plan's
        members also say why each starts where it does
        (`reason`), how far its stretch's grid moved its labels (`shift`,
        in steps) and how many samples an earlier patch's overlap dropped
        from it (`dropped`); a member of a stretch whose grid relabels it
        carries its output's slice of that grid (`_{dim}_stretch`).
    dim
        The chunked dimension.
    value
        The requested chunk length (None for merge mode).
    params
        Resolved parameters (group attrs, tolerances, max_shift, overlap,
        origin, keep_partial, conflict, on_missing_dim) — recorded, not referencing
        config.
    trim_dims
        Dimensions besides `dim` a window plan trims (in `{dim}_min/max`).
    """

    outputs: pd.DataFrame
    members: pd.DataFrame
    dim: str
    value: Any
    params: dict = field(default_factory=dict)
    trim_dims: tuple[str, ...] = ()

    @property
    def merge_mode(self) -> bool:
        """Return True when this plan merges (no segmenting length)."""
        return self.value is None


def get_intervals(
    start,
    stop,
    length,
    overlap=None,
    step=None,
    keep_partials=False,
    tail=None,
    origin=None,
):
    """
    Create a range of values with optional overlaps.

    Parameters
    ----------
    start
        The start of the interval.
    stop
        The end of the interval.
    length
        The length of the segments.
    overlap
        The overlap of the start of each interval with the end
        of the previous interval.
    step
        The sampling interval; a window is full when it ends no later than
        one step past ``stop``.
    keep_partials
        If True, keep the segments which are smaller than chunksize.
    tail
        The gap past ``stop`` to the next sample if not ``step`` (an exact
        fractional grid); it only decides which windows are full.
    origin
        The value windows are counted from if not ``start``; the first is the
        last to start at or before ``start``, full or not.

    Returns
    -------
    A 2D array of half-open ``[start, end)`` windows, start then end.
    """
    if is_datetime64(start):
        # need to ensure we have numpy datetimes, not pandas
        start, stop = to_datetime64(start), to_datetime64(stop)
        length = to_timedelta64(length)
    elif is_timedelta64(start):
        # a span of a timedelta64 coordinate is itself a duration, so a
        # numeric chunk length must be coerced to timedelta64 (otherwise the
        # duration < length comparison mixes Timedelta and float).
        start, stop = to_timedelta64(start), to_timedelta64(stop)
        length = to_timedelta64(length)
    # get variable and perform checks
    overlap = length * 0 if not overlap else overlap
    step = length * 0 if pd.isnull(step) else step
    tail = step if pd.isnull(tail) else tail
    # Check for errors. Overlap equal to length would produce zero-stride
    # segments, so it is also rejected.
    if overlap >= length:
        msg = "Cant chunk when overlap is greater than or equal to chunk size"
        raise ParameterError(msg)
    if length < step:
        msg = "Cant chunk when chunk length is shorter than one sample step."
        raise ChunkError(msg)
    if origin is not None:
        start = start - (start - origin) % (length - overlap)
    # A window is full when it ends no later than one step past the last
    # sample, to within the step's float rounding (see #474).
    top = stop + step * _GRID_SNAP_RTOL if isinstance(step, float) else stop
    if top - start + tail < length and not keep_partials:
        msg = "Cant chunk when data interval is less than chunk size. "
        raise ChunkError(msg)
    reference = np.arange(start, stop + length - overlap, step=length - overlap)
    # windows stop at the first to hold the last sample
    reach = top - overlap if overlap > 0 * overlap else top
    starts = reference[: max(np.searchsorted(reference, reach, "right"), 1)]
    ends = starts + length
    if not keep_partials:
        full = np.searchsorted(ends, top + tail, "right")
        starts, ends = starts[:full], ends[:full]
    return np.stack([starts, ends]).T

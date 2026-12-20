"""Utilities for plotting with matplotlib."""

from __future__ import annotations

import string
from collections import Counter
from weakref import WeakSet

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import ticker
from matplotlib.category import StrCategoryLocator, UnitData

from dascore.exceptions import ParameterError
from dascore.units import (
    Hz,
    _quantities_equal,
    get_quantity_str,
    maybe_convert_percent_to_fraction,
)
from dascore.units import s as seconds
from dascore.utils.attrs import _is_missing
from dascore.utils.misc import suppress_warnings, tukey_fence
from dascore.utils.time import dtype_time_like

# Artists made from patches; they tell an axis of numbers from an unused one.
_DRAWN = WeakSet()


def _get_dim_label(patch, dim):
    """Create a label for the given dimension, including units if defined."""
    maybe_units = patch.get_coord(dim).units if dim in patch.coords else None
    if _quantities_equal(maybe_units, 1 / seconds):
        maybe_units = Hz
    return _get_label(string.capwords(str(dim)), maybe_units)


def _get_label(name, units, default=""):
    """
    Label a quantity as "name [units]", leaving out whichever part is unset.

    Returns default if neither is set.
    """
    name = str(name) if name else ""
    units = get_quantity_str(units) or ""
    if name and units:
        return f"{name} [{units}]"
    return name or units or default


def _get_data_label(patch, default=""):
    """
    Create a label for the patch data (its type and units).

    Returns default if the patch has neither a data_type nor data_units.
    """
    data_type = patch.attrs.get("data_type", "")
    return _get_label(data_type, patch.attrs.data_units, default)


def _validate_scale_type(scale_type):
    """Validate that scale_type is either 'relative' or 'absolute'."""
    valid_types = {"relative", "absolute"}
    if scale_type not in valid_types:
        msg = f"scale_type must be one of {valid_types}, but got '{scale_type}'"
        raise ParameterError(msg)


def _get_scale(scale, scale_type, data):
    """
    Calculate the colorbar limits based on scale and scale_type.
    """
    _validate_scale_type(scale_type)
    # Whatever form scale was given in, this makes it a list.
    scale = maybe_convert_percent_to_fraction(scale)
    match (scale, scale_type):
        # Case 1: Single value with relative scaling
        # Scale is symmetric around the mean, using fraction of dynamic range
        case (scale, "relative") if len(scale) == 1:
            scale = scale[0]
            # Zero gives one limit twice, and less than zero puts them in the
            # wrong order.
            if scale <= 0:
                msg = f"Relative scale value of {scale} must be greater than 0"
                raise ParameterError(msg)
            mod = 0.5 * (np.nanmax(data) - np.nanmin(data))
            if mod == 0:
                # Constant data, use small epsilon to avoid degenerate limits
                mod = 1e-10
            mean = np.nanmean(data)
            scale = np.asarray([mean - scale * mod, mean + scale * mod])
        # Case 2: No scale specified with relative scaling
        # Use Tukey's fence (C*IQR, C is normally 1.5) to exclude outliers.
        # This prevents a few extreme values from obscuring the majority of the
        # data at the cost of a slight performance penalty.
        case ([], "relative"):
            return tukey_fence(data)
        # Case 3: Sequence with relative scaling
        # Scale values represent fractions of the data range [0, 1]
        # and are mapped to [data_min, data_max]
        case (scale, "relative"):
            scale = np.array(scale)
            # Validate scale parameters
            if len(scale) != 2:
                msg = (
                    "Relative scale must be a number or a length-2 sequence, "
                    f"got {scale}"
                )
                raise ParameterError(msg)
            if np.any(scale < 0) or scale[0] > scale[1]:
                msg = (
                    "Relative scale values cannot be negative and the first "
                    f"value must be less than the second. You passed {scale}"
                )
                raise ParameterError(msg)
            dmin, dmax = np.nanmin(data), np.nanmax(data)
            data_range = dmax - dmin
            # Map [0, 1] to [data_min, data_max]
            scale = dmin + scale * data_range
        # Case 4: Absolute scaling
        case (scale, "absolute") if len(scale) == 1:
            scale = np.array([-abs(scale[0]), abs(scale[0])])
        # Case 5: Absolute scaling with a pair is used as the limits as is;
        # anything longer cannot be.
        case (scale, "absolute") if len(scale) > 2:
            msg = f"scale must be a number or a length-2 sequence, got {scale}"
            raise ParameterError(msg)

    # Scale values are used directly as colorbar limits
    return scale


def _add_colorbar(ax, im, data, label, scale=None):
    """
    Add a colorbar with the given label to the plot.

    When the limits leave data above or below them, extend triangles say so.
    Only a finite pair of limits is ever applied, so only that can clip.
    """
    above, below = False, False
    if scale is not None and len(scale) == 2 and np.all(np.isfinite(scale)):
        mi, mx = np.nanmin(data), np.nanmax(data)
        above = (mx > scale[1]) and not np.isclose(scale[1], mx)
        below = (mi < scale[0]) and not np.isclose(scale[0], mi)
    extend_map = {
        (True, True): "both",
        (True, False): "max",
        (False, True): "min",
    }
    extend = extend_map.get((above, below), "neither")
    cb = ax.get_figure().colorbar(
        im, ax=ax, fraction=0.05, pad=0.025, extend=extend, extendfrac=0.025
    )
    cb.set_label(label)


def _get_cmap(cmap):
    """Return a color map from a colormap or string."""
    if isinstance(cmap, str):  # get color map if a string was passed
        cmap = plt.get_cmap(cmap).copy()
        cmap.set_over(cmap(1.0))
        cmap.set_under(cmap(0.0))
    return cmap


def _get_ax(ax, **kwargs):
    """Get an axis if ax is None, passing kwargs on to the new figure."""
    if ax is None:
        _, ax = plt.subplots(1, **kwargs)
    return ax


def _is_text(values) -> bool:
    """Whether a coordinate, or an array, holds text, some of it maybe missing."""
    if (kind := np.dtype(values.dtype).kind) != "O":
        return kind in "US"
    return all(isinstance(x, str) or _is_missing(x) for x in np.asarray(values).flat)


def _text_layout(patch) -> dict:
    """What a new figure needs so the labels of text dimensions fit on it."""
    text = any(_is_text(patch.get_coord(dim)) for dim in patch.dims)
    return {"layout": "constrained"} if text else {}


class _Repeat(str):
    """A name used before in its dimension: the same text, but a row of its own."""

    key: tuple[str, int]

    def __new__(cls, name, count=0):
        out = super().__new__(cls, name)
        out.key = (str(name), count)
        return out

    def __eq__(self, other):
        return self.key == getattr(other, "key", None)

    def __hash__(self):
        return hash(self.key)


class _RowLocator(ticker.MaxNLocator):
    """Ticks on named rows only, as many as fit at any zoom."""

    def __init__(self, rows):
        super().__init__("auto", integer=True, min_n_ticks=1)
        self._rows = rows

    def tick_values(self, vmin, vmax):
        """Return the ticks between two limits."""
        ticks = np.asarray(super().tick_values(vmin, vmax))
        return ticks[np.isin(ticks, self._rows())]


def _place_rows(axis, labels):
    """
    Return where each row of a text dimension belongs on an axis, and name it there.

    Matplotlib's categories hold the names, so whatever is drawn by name on the
    same axis, before or after, shares its rows.
    """
    names, seen = [], Counter()
    for label in labels:
        name = "" if _is_missing(label) else str(label)
        names.append(_Repeat(name, seen[name]) if seen[name] else name)
        seen[name] += 1
    axis.update_units(names)
    # Matplotlib's own locator ticks every row.
    if isinstance(locator := axis.get_major_locator(), StrCategoryLocator):
        axis.set_major_locator(_RowLocator(locator))
    # Matplotlib spaces x ticks for labels of about five characters.
    if axis.axis_name == "x" and max(map(len, names), default=0) > 5:
        axis.set_tick_params(rotation=90)
    return axis.convert_units(names)


def _refuse_mixed_axes(ax, x, y):
    """Raise if x or y would put numbers on an axis of names, or names on numbers."""
    for axis, values in ((ax.xaxis, x), (ax.yaxis, y)):
        text, named = _is_text(values), isinstance(axis.units, UnitData)
        group = getattr(ax, f"get_shared_{axis.axis_name}_axes")().get_siblings(ax)
        drawn = (artist for other in group for artist in other.get_children())
        used = named or any(artist in _DRAWN for artist in drawn)
        if used and text != named:
            new, old = ("names", "numbers") if text else ("numbers", "names")
            msg = (
                f"Cannot place {new} on the {axis.axis_name} axis, which already "
                f"shows {old}: its ticks would be wrong for one of them. Plot "
                "this patch on another axis."
            )
            raise ParameterError(msg)


def _maybe_invert_yaxis(ax, patch, dim, ascending=True):
    """
    Orient the y axis so the dimension it displays runs the standard way.

    Plots which put a patch dimension on the y axis share this rule, so a
    dimension is oriented the same way whichever plot draws it. Seismic
    displays put time on a downward axis (shot gathers, record sections),
    so a time-like dimension runs downward and any other runs upward.
    Distance in particular must not run downward: a wiggle plot draws its
    traces as offsets along the y axis, so flipping it would point positive
    amplitudes down as well, and distance carries no convention which asks
    for that.

    Parameters
    ----------
    ax
        The axis whose y axis may be inverted.
    patch
        The patch being plotted.
    dim
        The name of the dimension displayed on the y axis.
    ascending
        Whether the axis already places the dimension's values in ascending
        order. False flips the decision, for a plot whose y positions follow
        the array rather than the coordinate (wiggle offsets) and whose
        coordinate is reverse sorted.
    """
    invert = dtype_time_like(patch.get_coord(dim).dtype) != (not ascending)
    # invert_yaxis toggles, so check first; a caller can pass an axis which
    # is already time-down, and drawing on it must not flip it back.
    if invert and not ax.yaxis_inverted():
        ax.invert_yaxis()


def _get_plot_values(values):
    """Convert coordinate values to numeric plotting units."""
    values = np.asarray(values)
    if np.issubdtype(values.dtype, np.datetime64):
        return mdates.date2num(values)
    if np.issubdtype(values.dtype, np.timedelta64):
        return values / np.timedelta64(1, "s")
    return values.astype(float)


def _get_extents(dims_r, coords):
    """Return outer cell limits in plotting units, in the requested axis order."""
    out = []
    for dim in dims_r:
        coord = coords[dim]
        array = np.asarray(coord)
        start_name, stop_name = f"{dim}_start", f"{dim}_stop"
        paired = start_name in coords and stop_name in coords
        with suppress_warnings(RuntimeWarning):
            low = np.nanmin(np.asarray(coords[start_name]) if paired else array)
            high = np.nanmax(np.asarray(coords[stop_name]) if paired else array)
        # Incomplete coordinates use the same index fallback as before.
        if np.isnan(low) or np.isnan(high):
            out.extend([0, len(array) - 1])
            continue
        step = None if paired else getattr(coord, "step", None)
        if np.issubdtype(array.dtype, np.datetime64):
            low, high = mdates.date2num([low, high])
            half_step = 0 if step is None else abs(step / np.timedelta64(1, "D")) / 2
        elif np.issubdtype(array.dtype, np.timedelta64):
            low, high = low / np.timedelta64(1, "s"), high / np.timedelta64(1, "s")
            half_step = 0 if step is None else abs(step / np.timedelta64(1, "s")) / 2
        else:
            low, high = float(low), float(high)
            half_step = 0 if step is None else abs(float(step)) / 2
        # Retain the legacy array-only helper behavior for callers without
        # coordinate metadata. Waterfall passes the manager and its steps.
        if not paired and not hasattr(coord, "step") and len(array) > 1:
            half_step = (high - low) / (2 * (len(array) - 1))
            if not np.isfinite(half_step):
                half_step = 0
        out.extend([low - half_step, high + half_step])
    return out


def _format_time_axis(ax, dim, axis_name):
    """
    Function to handle formatting time axis for image-type plots.

    Tries to snap all axis labels to "nice" values and adds reference
    start time.
    """
    # Set label to not include units
    dim_str = string.capwords(str(dim))
    getattr(ax, f"set_{axis_name}label")(dim_str)
    # set date time formatting so MPL knows this axis is a date
    getattr(ax, f"{axis_name}axis_date")()
    # Set intelligent, zoom-in-able date formatter
    locator = getattr(ax, f"{axis_name}axis").get_major_locator()
    off_formats = ["", "%Y", "%Y-%m", "%Y-%m-%d", "%Y-%m-%d", "%Y-%m-%dT%H:%M"]
    date_format = mdates.ConciseDateFormatter(locator, offset_formats=off_formats)
    getattr(ax, f"{axis_name}axis").set_major_formatter(date_format)
    # Set a custom function for when mouse hovers to display full precision
    # see https://stackoverflow.com/a/32824933/3645626
    format_name = f"format_{axis_name}data"
    setattr(ax, format_name, lambda d: str(mdates.num2date(d)).split("+")[0][:-3])

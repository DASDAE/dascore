"""Tests for wiggle plots."""

from __future__ import annotations

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.collections import LineCollection, PolyCollection

import dascore as dc
from dascore.exceptions import ParameterError


def _get_traces(ax):
    """Get the segments of the wiggle line collection."""
    (lines,) = (x for x in ax.collections if isinstance(x, LineCollection))
    return lines.get_segments()


def _get_shade_vertices(ax):
    """Get the vertices of all shading polygons."""
    (poly,) = (x for x in ax.collections if isinstance(x, PolyCollection))
    return poly, np.concatenate([x.vertices for x in poly.get_paths()])


def _peak_is_above_offset(ax):
    """Return True if the first trace's peak is drawn above its offset line."""
    trace = _get_traces(ax)[0]
    x, low, high = trace[0, 0], trace[:, 1].min(), trace[:, 1].max()
    # Display coordinates grow upward on the screen, whatever the axis does.
    (_, low_y), (_, high_y) = ax.transData.transform([(x, low), (x, high)])
    return high_y > low_y


def _trace_display_y(ax, index):
    """Where a trace is drawn, in display coordinates, which grow upward."""
    trace = _get_traces(ax)[index]
    return ax.transData.transform([(trace[0, 0], trace[:, 1].mean())])[0][1]


class TestWiggle:
    """Tests for wiggle plot."""

    @pytest.fixture()
    def small_patch(self, random_patch):
        """A small patch to cut back on plot time."""
        pa = random_patch.select(distance=(10, 15), samples=True)
        return pa

    def test_example(self):
        """Test the example from the docs."""
        patch = dc.examples.sin_wave_patch(
            sample_rate=1000,
            frequency=[200, 10],
            channel_count=2,
        )
        _ = patch.viz.wiggle()

    def test_returns_axes(self, random_patch):
        """Call waterfall plot, return."""
        data = np.array(random_patch.data)
        data[:100, :100] = 2.0  # create an origin block for testing axis line up
        data[:100, -100:] = -2.0  #
        out = random_patch.new(data=data)
        ax = out.viz.wiggle()
        # check labels
        assert random_patch.dims[0].lower() in ax.get_ylabel().lower()
        assert random_patch.dims[1].lower() in ax.get_xlabel().lower()
        assert isinstance(ax, plt.Axes)

    def test_non_time_axis(self, random_patch):
        """Ensure another dimension works."""
        sub_patch = random_patch.select(time=(10, 20), samples=True)
        ax = sub_patch.viz.wiggle(dim="distance")
        assert "Distance [m]" in str(ax.get_xlabel())
        assert "Time" in str(ax.get_ylabel())
        # The y ticks label traces by their time, not a date axis of offsets.
        ax.figure.canvas.draw()
        labels = [x.get_text() for x in ax.get_yticklabels()]
        times = sub_patch.coords.get_array("time")
        assert labels[0] == str(times[0])

    def test_show(self, random_patch, shown):
        """Ensure show path is callable."""
        random_patch.viz.wiggle(show=True)
        assert shown

    def test_1d_patch(self, random_patch):
        """Plot 1D patches (issue #462)."""
        # Create a 1D patch by reducing one dimension
        patch_1d = random_patch.mean("distance", dim_reduce="squeeze")
        # The call should succeed.
        ax = patch_1d.viz.wiggle()
        assert isinstance(ax, plt.Axes)
        # The remaining dimension should be on the x-axis
        assert patch_1d.dims[0].lower() in ax.get_xlabel().lower()

    def test_1d_patch_show(self, random_patch, shown):
        """Show 1D patch plots (issue #462)."""
        patch_1d = random_patch.mean("distance", dim_reduce="squeeze")
        patch_1d.viz.wiggle(show=True)
        assert shown

    def test_1d_data_label(self, random_patch):
        """The y axis of a single trace should show the data type and units."""
        patch = random_patch.update_attrs(data_type="velocity", data_units="m/s")
        patch_1d = patch.mean("distance", dim_reduce="squeeze")
        ylabel = patch_1d.viz.wiggle().get_ylabel()
        assert ylabel == "velocity [m / s]"
        # either one alone is used as is.
        type_only = patch_1d.update_attrs(data_units="")
        assert type_only.viz.wiggle().get_ylabel() == "velocity"
        units_only = patch_1d.update_attrs(data_type="")
        assert units_only.viz.wiggle().get_ylabel() == "m / s"
        # with neither data type nor units, fall back to a generic label.
        bare = patch_1d.update_attrs(data_type="", data_units="")
        assert bare.viz.wiggle().get_ylabel() == "amplitude"

    def test_1d_shade(self, random_patch):
        """Shading should fill the positive part of a single trace."""
        patch_1d = random_patch.mean("distance", dim_reduce="squeeze")
        # Center the trace so it has both signs.
        centered = patch_1d - np.mean(patch_1d.data)
        assert np.min(centered.data) < 0 < np.max(centered.data)
        ax = centered.viz.wiggle(shade=True)
        _, verts = _get_shade_vertices(ax)
        # The fill is clipped to the zero line and never goes below it.
        assert np.all(verts[:, 1] >= 0)

    def test_1d_alpha(self, random_patch):
        """A single trace is opaque by default, but alpha can still be set."""
        patch_1d = random_patch.mean("distance", dim_reduce="squeeze")
        assert patch_1d.viz.wiggle().lines[0].get_alpha() == 1.0
        assert patch_1d.viz.wiggle(alpha=0.3).lines[0].get_alpha() == 0.3
        # 2D patches keep the old default so wiggles can overlap.
        ax = random_patch.viz.wiggle()
        assert ax.collections[0].get_alpha() == 0.2

    @pytest.mark.parametrize("dim", ["time", "distance"])
    def test_singleton_dim_squeezed(self, random_patch, dim):
        """
        A 2D patch with a length one dimension (e.g., a single OTDR trace
        stored as (time: 1, distance: N)) should plot as one line along the
        other dimension rather than one wiggle per sample.
        """
        patch = random_patch.select(**{dim: 0, "samples": True})
        assert len(patch.dims) == 2
        other_dim = next(iter(set(patch.dims) - {dim}))
        ax = patch.viz.wiggle()
        assert len(ax.lines) == 1
        assert other_dim in ax.get_xlabel().lower()
        assert len(ax.lines[0].get_xdata()) == len(patch.get_coord(other_dim))
        # The single trace path is used: opaque line, y axis not inverted.
        assert ax.lines[0].get_alpha() == 1.0
        assert not ax.yaxis_inverted()

    def test_3d_with_singleton_dim(self, range_patch_3d):
        """A 3D patch with one length one dim should plot as a 2D wiggle."""
        patch = range_patch_3d.select(time=0, samples=True)
        assert patch.ndim == 3
        ax = patch.viz.wiggle(dim="distance")
        assert len(_get_traces(ax)) == len(patch.get_coord("smell"))
        # But the default dim was squeezed away, so say so rather than
        # complain that "time" isn't a dimension of the (original) patch.
        with pytest.raises(ParameterError, match="after squeezing"):
            patch.viz.wiggle()

    @pytest.mark.parametrize("dim", ["time", "distance"])
    def test_empty_dim(self, random_patch, dim):
        """
        A patch with an empty dimension, whether or not it is the connected
        one, plots nothing but shouldn't raise.
        """
        coord = random_patch.get_coord(dim)
        patch = random_patch.select(**{dim: (coord.max() + coord.step, None)})
        assert len(patch.get_coord(dim)) == 0
        ax = patch.viz.wiggle()
        assert isinstance(ax, plt.Axes)
        assert not ax.lines and not ax.collections

    def test_no_figure_on_error(self, random_patch):
        """A rejected call shouldn't leave an empty figure behind."""
        patch = random_patch.select(time=0, distance=0, samples=True)
        plt.close("all")
        with pytest.raises(ParameterError):
            patch.viz.wiggle()
        assert not plt.get_fignums()

    def test_single_sample_raises(self, random_patch):
        """A patch with a single sample has nothing to plot."""
        patch = random_patch.select(time=0, distance=0, samples=True)
        with pytest.raises(ParameterError, match="single sample"):
            patch.viz.wiggle()

    def test_3d_patch_raises(self, range_patch_3d):
        """More than two non-trivial dimensions can't be wiggle plotted."""
        with pytest.raises(ParameterError, match="1D or 2D"):
            range_patch_3d.viz.wiggle()

    def test_one_collection_per_patch(self, random_patch):
        """All traces share one line collection and the view fits them."""
        ax = random_patch.viz.wiggle()
        assert not ax.lines
        traces = _get_traces(ax)
        assert len(traces) == len(random_patch.get_coord("distance"))
        # Each trace is plotted against the (numeric) time coordinate.
        time = mdates.date2num(random_patch.coords.get_array("time"))
        assert np.allclose(traces[0][:, 0], time)
        lo, hi = sorted(ax.get_xlim())
        assert lo <= time.min() and time.max() <= hi

    def test_1d_datetime_axis(self, random_patch):
        """A single trace against time keeps a date axis."""
        patch_1d = random_patch.mean("distance", dim_reduce="squeeze")
        ax = patch_1d.viz.wiggle()
        time = mdates.date2num(patch_1d.coords.get_array("time"))
        assert np.allclose(ax.lines[0].get_xdata(), time)
        assert isinstance(ax.xaxis.get_major_formatter(), mdates.ConciseDateFormatter)

    @pytest.mark.parametrize("n_traces", [2, 10, 11, 300])
    def test_tick_count(self, random_patch, n_traces):
        """
        No more than ten ticks, each on a trace's offset and labeled with
        that trace's coordinate, matching the old locator_params selection.
        """
        patch = random_patch.select(distance=(0, n_traces), samples=True)
        n_traces = len(patch.get_coord("distance"))
        ax = patch.viz.wiggle()
        ticks = ax.get_yticks()
        assert 0 < len(ticks) <= 10
        step = max(int(0.99 + n_traces / 10), 1)
        distance = patch.coords.get_array("distance")
        labels = [x.get_text() for x in ax.get_yticklabels()]
        assert labels == [str(x) for x in distance[::step]]
        # Each trace is data + offset, so recover the offsets of labeled traces.
        traces = _get_traces(ax)
        shown = range(0, n_traces, step)
        offsets = [traces[i][0, 1] - patch.data[i, 0] for i in shown]
        assert np.allclose(ticks, offsets)

    def test_2d_shade(self, small_patch):
        """
        Shading makes one polygon per trace which covers only the part of the
        trace above its offset.
        """
        # Center the traces so each has both signs.
        patch = small_patch - np.mean(small_patch.data)
        ax = patch.viz.wiggle(shade=True)
        poly, _ = _get_shade_vertices(ax)
        traces = _get_traces(ax)
        offsets = [x[0, 1] - patch.data[i, 0] for i, x in enumerate(traces)]
        paths = poly.get_paths()
        assert len(paths) == len(offsets)
        for path, offset in zip(paths, offsets, strict=True):
            assert np.all(path.vertices[:, 1] >= offset - 1e-9)
            # Some of the polygon is on the offset (clipped) and some above.
            on_offset = np.isclose(path.vertices[:, 1], offset)
            assert on_offset.any() and (~on_offset).any()

    def test_shade_crossings(self):
        """The shading should stop where the trace crosses its offset."""
        data = np.array([[1.0, -1.0, 1.0, 1.0]]).T  # one trace, 4 samples
        patch = dc.Patch(
            data=data,
            coords={"time": np.arange(4.0), "distance": [0.0]},
            dims=("time", "distance"),
        )
        ax = patch.viz.wiggle(shade=True)
        _, verts = _get_shade_vertices(ax)
        x, y = verts[:, 0], verts[:, 1]
        area = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
        # Two triangles of area 0.25 (crossings at x=0.5, 1.5) and a 1x1 box.
        assert np.isclose(area, 1.5)

    def test_nan_data(self, small_patch):
        """NaNs in the data shouldn't break plotting or shading."""
        data = np.array(small_patch.data)
        data[2, 10:20] = np.nan
        data[3, :] = np.nan  # an entirely missing trace
        patch = small_patch.new(data=data)
        ax = patch.viz.wiggle(shade=True)
        traces = _get_traces(ax)
        assert len(traces) == len(patch.get_coord("distance"))
        assert np.all(np.isfinite(ax.get_ylim()))
        _, verts = _get_shade_vertices(ax)
        assert np.all(np.isfinite(verts))

    def test_all_nan_data(self, small_patch):
        """A patch with no finite data should still produce a plot."""
        patch = small_patch.new(data=np.full(small_patch.shape, np.nan))
        ax = patch.viz.wiggle(shade=True)
        assert np.all(np.isfinite(ax.get_yticks()))
        assert np.all(np.isfinite(ax.get_ylim()))

    def test_1d_shade_includes_baseline(self, random_patch):
        """Shading an all-positive trace must keep the zero line in view."""
        patch_1d = random_patch.mean("distance", dim_reduce="squeeze")
        patch = patch_1d + 10  # everything well above zero
        ax = patch.viz.wiggle(shade=True)
        assert min(ax.get_ylim()) <= 0


class TestWiggleOrientation:
    """Tests for which direction the wiggle plot's y axis runs."""

    @pytest.fixture()
    def small_patch(self, random_patch):
        """A small patch to cut back on plot time."""
        return random_patch.select(distance=(10, 15), samples=True).select(
            time=(0, 20), samples=True
        )

    def test_positive_data_deflects_up(self, small_patch):
        """An all positive patch, like an envelope, must deflect up."""
        patch = small_patch.envelope("time")
        assert np.all(patch.data >= 0)
        assert _peak_is_above_offset(patch.viz.wiggle())

    def test_time_traces_deflect_with_their_axis(self, small_patch):
        """
        Stacking traces along time inverts the axis they are offset along,
        so their amplitudes point down with it. Documented, not desirable;
        a time axis running upward would be the greater surprise.
        """
        patch = small_patch.envelope("time")
        assert not _peak_is_above_offset(patch.viz.wiggle(dim="distance"))

    @pytest.mark.parametrize("reverse", [False, True])
    def test_distance_runs_upward(self, small_patch, reverse):
        """Distance increases upward however its coordinate is sorted."""
        patch = small_patch.sort_coords("distance", reverse=reverse)
        distance = patch.get_array("distance")
        ax = patch.viz.wiggle()
        far = _trace_display_y(ax, int(np.argmax(distance)))
        near = _trace_display_y(ax, int(np.argmin(distance)))
        assert far > near

    @pytest.mark.parametrize("reverse", [False, True])
    def test_time_runs_downward(self, small_patch, reverse):
        """Time increases downward however its coordinate is sorted."""
        patch = small_patch.sort_coords("time", reverse=reverse)
        time = patch.get_array("time")
        ax = patch.viz.wiggle(dim="distance")
        late = _trace_display_y(ax, int(np.argmax(time)))
        early = _trace_display_y(ax, int(np.argmin(time)))
        assert late < early

    def test_inversion_is_idempotent(self, small_patch):
        """Drawing on an already time-down axis must not flip it back."""
        _, ax = plt.subplots(1)
        for _ in range(2):
            small_patch.viz.wiggle(dim="distance", ax=ax)
            assert ax.yaxis_inverted()

    @pytest.mark.parametrize("trace_dim", ["distance", "time"])
    def test_agrees_with_waterfall(self, small_patch, trace_dim):
        """Both plots invert the y axis under the same conditions."""
        connected_dim = next(iter(set(small_patch.dims) - {trace_dim}))
        wiggle_ax = small_patch.viz.wiggle(dim=connected_dim)
        # Waterfall puts the patch's first dimension on the y axis.
        water_ax = small_patch.transpose(trace_dim, connected_dim).viz.waterfall()
        assert wiggle_ax.yaxis_inverted() == water_ax.yaxis_inverted()


class TestTextDimension:
    """Traces and samples named by text are evenly spaced, in order."""

    @pytest.mark.parametrize("rows", [3, 40, 500])
    @pytest.mark.parametrize("transpose", [False, True])
    def test_traces_are_named(self, make_text_patch, get_names, rows, transpose):
        """Each shown name sits at its own trace, first trace lowest."""
        patch = make_text_patch(rows)
        labels = patch.get_array("sensor")
        ax = (patch.transpose() if transpose else patch).viz.wiggle()
        # Each trace starts at zero, so at its own row.
        assert [x[0, 1] for x in _get_traces(ax)] == list(range(rows))
        shown = get_names(ax.yaxis)
        assert min(rows, 3) <= len(shown) <= 10
        assert all(labels[int(row)] == name for row, name in shown.items())
        assert _trace_display_y(ax, 0) < _trace_display_y(ax, rows - 1)

    def test_descending_names_do_not_flip(self, make_text_patch):
        """The patch's order decides, not the alphabet."""
        patch = make_text_patch(3).update_coords(sensor=["c", "b", "a"])
        assert not patch.viz.wiggle().yaxis_inverted()

    def test_mostly_flat_traces(self, make_text_patch):
        """Traces which are mostly flat still get a row each."""
        patch = make_text_patch(5)
        data = np.where(np.arange(5)[:, None] == 2, patch.data * 1e6, 0)
        ax = patch.new(data=data).viz.wiggle()
        spans = [np.ptp(x[:, 1]) for x in _get_traces(ax)]
        assert np.allclose(spans, [0, 0, 1, 0, 0])

    @pytest.mark.parametrize("rows", [3, 40, 500])
    def test_connected_along_text(self, make_text_patch, get_names, rows):
        """Samples along a text dimension are one apart, with few labels."""
        labels = np.array(["b", "a"] * rows)[:rows]
        patch = make_text_patch(rows).update_coords(sensor=labels)
        ax = patch.viz.wiggle(dim="sensor")
        assert _get_traces(ax)[0][:, 0].tolist() == list(range(rows))
        shown = get_names(ax.xaxis)
        assert min(rows, 3) <= len(shown) <= 10
        assert all(labels[int(row)] == name for row, name in shown.items())
        ax.set_xlim(0.1, 0.4)
        assert not get_names(ax.xaxis)

    @pytest.mark.parametrize("dim", ["sensor", "time"])
    @pytest.mark.parametrize(
        "names, rows, shown",
        [
            ("abc", [0, 1, 2], "abc"),
            ("cab", [2, 0, 1], "abc"),
            ("dbe", [3, 1, 4], "abcde"),
        ],
    )
    def test_second_plot_joins_the_names(
        self, make_text_patch, get_names, dim, names, rows, shown
    ):
        """Another patch on the same axis goes to the rows of its own names."""
        patch = make_text_patch(3)
        ax = patch.update_coords(sensor=list("abc")).viz.wiggle(dim=dim)
        other = patch.update_coords(sensor=list(names)) * 10
        other.viz.wiggle(dim=dim, ax=ax)
        if dim == "sensor":
            axis, places = ax.xaxis, ax.collections[1].get_segments()[0][:, 0]
        else:
            axis = ax.yaxis
            places = [x[0, 1] for x in ax.collections[1].get_segments()]
        assert list(places) == rows
        assert get_names(axis) == dict(enumerate(shown))

    def test_shares_matplotlib_categories(self, make_text_patch, get_names):
        """Anything else drawn by name finds the row of that name."""
        _, ax = plt.subplots()
        ax.scatter(["c", "a"], [0, 0])
        patch = make_text_patch(3).update_coords(sensor=list("abc"))
        patch.viz.wiggle(dim="sensor", ax=ax)
        after = ax.scatter(["b"], [0])
        assert get_names(ax.xaxis) == {0: "c", 1: "a", 2: "b"}
        traces = next(x for x in ax.collections if isinstance(x, LineCollection))
        assert traces.get_segments()[0][:, 0].tolist() == [1, 2, 0]
        assert after.get_offsets()[0, 0] == 2

    @pytest.mark.parametrize("dim, axis", [("sensor", "x"), ("time", "y")])
    def test_names_and_numbers_do_not_mix(self, make_text_patch, dim, axis):
        """Numbers on an axis of names are refused, and the reverse."""
        text = make_text_patch(3)
        numbers = text.update_coords(sensor=[10.0, 20.0, 30.0])
        with pytest.raises(ParameterError, match=f"numbers on the {axis} axis"):
            numbers.viz.wiggle(dim=dim, ax=text.viz.wiggle(dim=dim))
        with pytest.raises(ParameterError, match=f"names on the {axis} axis"):
            text.viz.wiggle(dim=dim, ax=numbers.viz.wiggle(dim=dim))

    def test_single_trace(self, make_text_patch, get_names):
        """One trace follows the same rules along its only dimension."""
        trace = make_text_patch(3).select(time=3, samples=True)
        numbers = trace.update_coords(sensor=[10.0, 20.0, 30.0])
        ax = trace.viz.wiggle()
        assert get_names(ax.xaxis) == dict(enumerate(trace.get_array("sensor")))
        with pytest.raises(ParameterError, match="numbers on the x axis"):
            numbers.viz.wiggle(ax=ax)
        with pytest.raises(ParameterError, match="names on the x axis"):
            trace.viz.wiggle(ax=numbers.viz.wiggle())

    def test_missing_names(self, make_text_patch, get_names):
        """A row without a name is drawn without one."""
        names = np.array([None, "a", np.nan], dtype=object)
        patch = make_text_patch(3).update_coords(sensor=names)
        ax = patch.viz.wiggle()
        assert get_names(ax.yaxis) == {1: "a"}
        assert [x[0, 1] for x in _get_traces(ax)] == [0, 1, 2]
        ax = patch.viz.wiggle(dim="sensor")
        assert get_names(ax.xaxis) == {1: "a"}
        assert _get_traces(ax)[0][:, 0].tolist() == [0, 1, 2]

"""
Tests for how Spool.chunk joins patches: the seam test, overlaps, the one
grid it fits to each stretch, and windows over labels with no step (rules
5, 6 and 9 of the coordinate note).
"""

from __future__ import annotations

import sqlite3
import warnings
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

import dascore as dc
from dascore.config import config_context
from dascore.core.coords import get_coord
from dascore.exceptions import ChunkError, CoordError, ParameterError, UnitError
from dascore.units import get_quantity
from dascore.units import s as seconds
from dascore.utils.chunk_plan import build_chunk_plan, stretch_coordinate
from dascore.utils.gaps import GapTolerance
from dascore.warnings import DASCoreWarning

T0 = np.datetime64("2020-01-01T00:00:00", "ns")
STEP = np.timedelta64(1_000_000, "ns")  # 1 ms
DIMS = ("distance", "time")
TOLERANCE_WARNING = "was used to force merging the patches"


def _patch(time):
    """A two-channel patch over the given time coordinate."""
    data = np.arange(2 * len(time), dtype=np.float64).reshape(2, len(time))
    coords = {"distance": np.arange(2), "time": time}
    return dc.Patch(data=data, coords=coords, dims=DIMS)


def _at(steps, count=10, step=STEP):
    """A patch whose first label is ``steps`` steps after T0."""
    ticks = int(step.astype("m8[ns]").astype(np.int64))
    start = T0 + np.timedelta64(round(steps * ticks), "ns")
    return _patch(get_coord(start=start, step=step, shape=(count,)))


def _seam_spool(width, count=10):
    """Two patches meeting at a seam ``width`` steps wide."""
    return dc.spool([_at(0, count), _at(count - 1 + width, count)])


def _lengths(spool):
    """The time length of each patch in a spool, in order."""
    return [len(x.get_coord("time")) for x in spool]


def _chunk(spool, **kwargs):
    """Chunk along time, returning the outputs and any tolerance warnings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = list(spool.chunk(time=None, **kwargs))
    gaps = [x for x in caught if TOLERANCE_WARNING in str(x.message)]
    return out, gaps


def _same(patch, coord, data):
    """Assert a patch holds exactly these time labels and this data."""
    assert patch.get_coord("time") == coord
    assert np.array_equal(patch.data, data)


def _by_label(times, data):
    """Labels in ascending order, and the data columns beside them."""
    order = np.argsort(times)
    return times[order], data[:, order]


def _joined(*patches, skip=0):
    """The data of patches joined along time, the later ones' first ``skip`` dropped."""
    later = [x.data[:, skip:] for x in patches[1:]]
    return np.concatenate([patches[0].data, *later], axis=1)


class TestSeamTest:
    """Two patches join when the later starts one step after the earlier ends."""

    @pytest.mark.parametrize(
        ("width", "tolerance", "count", "warns"),
        [
            (1.0, None, 1, False),
            (1.1, None, 1, False),
            (1.3, None, 2, False),
            (2.3, None, 2, False),
            (2.3, 2.3, 1, True),
            (4.0, None, 2, False),
            (1.3, 1.5, 1, False),
            (4.0, 1.5, 2, False),
            (1.3, 10, 1, False),
            (4.0, 10, 1, True),
            (1.5, 2, 1, False),
            (1.6, 2, 1, True),
        ],
    )
    def test_seams(self, width, tolerance, count, warns):
        """Seams join by max_shift, or up to `tolerance` steps when given."""
        out, gaps = _chunk(_seam_spool(width), tolerance=tolerance)
        assert len(out) == count
        assert bool(gaps) == warns
        for patch in out:
            coord = patch.get_coord("time")
            assert coord.evenly_sampled and coord.runs_count == 1

    @pytest.mark.parametrize(
        ("width", "joins"), [(1.19, True), (1.21, False), (0.81, True), (0.79, False)]
    )
    def test_max_shift_threshold(self, width, joins):
        """A seam joins within 0.2 step of one step, on the earlier grid."""
        early, late = _at(0), _at(9 + width)
        out, _ = _chunk(dc.spool([late, early]))
        if joins:
            (patch,) = out
            grid = get_coord(start=T0, step=STEP, shape=(20,))
            _same(patch, grid, _joined(early, late))
        else:
            assert len(out) == 2
            for patch, source in zip(out, (early, late)):
                _same(patch, source.get_coord("time"), source.data)

    @pytest.mark.parametrize(("width", "joins"), [(2.0, True), (2.01, False)])
    def test_tolerance_threshold(self, width, joins):
        """A seam exactly `tolerance` steps wide joins; a wider one does not."""
        spool = _seam_spool(width)
        out, gaps = _chunk(spool, tolerance=2)
        assert len(out) == (1 if joins else 2)
        assert bool(gaps) == joins
        if joins:
            coord = out[0].get_coord("time")
            assert (coord.min(), coord.max()) == (T0, T0 + (18 + width) * STEP)
            assert np.array_equal(out[0].data, _joined(*spool))

    def test_quantity_tolerance_is_the_seam_width(self):
        """A quantity tolerance is the widest seam joined, not an excess."""
        spool = _seam_spool(1.3)
        joined = spool.chunk(time=None, tolerance=1.4 * STEP)
        assert len(joined) == 1
        # 1.3 steps of excess would have joined it as an excess
        assert len(spool.chunk(time=None, tolerance=1.25 * STEP)) == 2
        # a width under one step still leaves contiguous patches joined
        assert len(_seam_spool(1.0).chunk(time=None, tolerance=0.5 * STEP)) == 1

    def test_gap_tolerance_keeps_its_excess(self):
        """A GapTolerance's excess is past one step, in the plan and the fill."""
        spool = _seam_spool(1.3)
        excess = GapTolerance.absolute(0.35 * STEP)
        plan = spool.chunk_plan(time=None, tolerance=excess)
        assert len(plan.outputs) == 1 and plan.params["tolerance"] == excess
        assert len(spool.chunk(time=None, tolerance=0.35 * STEP)) == 2
        width = spool.chunk_plan(time=None, tolerance=1.35 * STEP).params["tolerance"]
        assert "seam" in str(width) and "excess" in str(excess)
        # a seam 2.4 steps wide misses one sample, which either form fills
        wide = dc.spool([_at(0), _at(11.4)])
        for size in (1.5 * STEP, 1.5 * STEP * dc.get_quantity("s")):
            (filled,) = wide.fill_gaps(time=size)
            assert len(filled.get_coord("time")) == 21
            assert np.isnan(filled.data).all(axis=0).sum() == 1

    def test_stepless_pieces_join_only_by_distance(self):
        """Labels with no step join only under a distance tolerance."""
        one = _patch(T0 + np.array([0, 3, 4]) * STEP)
        two = _patch(T0 + np.array([6, 9, 10]) * STEP)
        spool = dc.spool([one, two])
        assert len(spool.chunk(time=None)) == 2
        assert len(spool.chunk(time=None, tolerance=10)) == 2
        assert len(spool.chunk(time=None, tolerance=2 * STEP)) == 1

    def test_stepless_windows_are_checked(self):
        """Windows over labels with no step are kept, but refuse a long overlap."""
        patch = _patch(T0 + np.array([0, 3, 4, 9]) * STEP)
        spool = dc.spool([patch])
        (whole,) = spool.chunk(time=1000 * STEP)  # no step, so no partial window
        assert whole.equals(patch)
        with pytest.raises(ParameterError, match="overlap"):
            spool.chunk(time=2 * STEP, overlap=3 * STEP)

    def test_steps_without_a_grid_judge_windows(self):
        """A stretch stating steps which fit no grid still drops a partial window."""
        # integer steps of 20 and 21 spread to 389 / 19, under 100 ticks
        starts_steps = ((0, 20), (200, 21))
        grids = [get_coord(start=x, step=y, shape=(10,)) for x, y in starts_steps]
        spool = dc.spool([_patch(x) for x in grids])
        with pytest.raises(ChunkError, match="Could not chunk"):
            spool.chunk(time=10_000)
        (whole,) = spool.chunk(time=10_000, keep_partial=True)
        assert len(whole.get_coord("time")) == 20

    def test_step_is_the_earlier_patch(self):
        """The seam is judged against the earlier patch's step."""
        early = _at(0, step=STEP)
        # 1.21 earlier steps is a gap, though only 1.16 of the later's own
        start = early.get_coord("time").max() + 1.21 * STEP
        late = _patch(get_coord(start=start, step=1.04 * STEP, shape=(10,)))
        assert len(dc.spool([early, late]).chunk(time=None)) == 2

    def test_stepless_stretch_keeps_its_labels(self):
        """Labels with no step never join a stepped stretch before them."""
        stepped = _at(0, 100)
        one = _patch(T0 + np.array([200.5, 201.2, 202.6, 203.5]) * STEP)
        two = _patch(T0 + np.array([203.0, 204.2, 205.1]) * STEP)
        first, second = dc.spool([stepped, one, two]).chunk(time=None)
        _same(first, stepped.get_coord("time"), stepped.data)
        labels = T0 + np.array([200.5, 201.2, 202.6, 203.5, 204.2, 205.1]) * STEP
        assert np.array_equal(second.get_array("time"), labels)
        assert np.array_equal(second.data, _joined(one, two, skip=1))


class TestCellsAtOnce:
    """Each cell's seams are judged on its own rows alone."""

    @staticmethod
    def _patches():
        """Two 1 kHz then two 500 Hz patches, end to end in one second each."""
        base = dc.get_example_patch()
        start, out = np.datetime64("2020-01-01T00:00:00"), []
        for step_ms in (1, 1, 2, 2):
            size = 1000 // step_ms
            step = np.timedelta64(step_ms, "ms")
            time = get_coord(start=start, step=step, shape=(size,))
            coords = {"distance": base.get_coord("distance"), "time": time}
            data = np.zeros((base.shape[0], size), dtype=np.float32)
            out.append(dc.Patch(data=data, coords=coords, dims=base.dims))
            start = start + np.timedelta64(1, "s")
        return out

    @pytest.mark.parametrize("reverse", [False, True])
    def test_one_output_per_sampling(self, reverse):
        """Each sampling joins into one output with its own step, in any order."""
        patches = self._patches()[::-1] if reverse else self._patches()
        contents = dc.spool(patches).chunk(time=None).get_contents()
        steps = sorted(contents["time_step"])
        assert steps == [np.timedelta64(1, "ms"), np.timedelta64(2, "ms")]

    @pytest.mark.parametrize("reverse", [False, True])
    def test_each_cell_keeps_its_direction(self, reverse):
        """An ascending station beside a descending one keeps its own step sign."""
        base = dc.get_example_patch()
        size = base.shape[base.get_axis("distance")]
        patches = []
        for station, step in (("A", 1.0), ("B", -1.0)):
            for num in range(2):
                start = num * size * step + (0.0 if step > 0 else 1000.0)
                coord = get_coord(start=start, step=step, shape=(size,), units="m")
                patch = base.update_coords(distance=coord)
                patches.append(patch.update_attrs(station=station))
        spool = dc.spool(patches[::-1] if reverse else patches)
        contents = spool.chunk(distance=None).get_contents()
        steps = dict(zip(contents["station"], contents["distance_step"], strict=True))
        assert steps == {"A": 1.0, "B": -1.0}

    def test_dimension_named_patch(self):
        """A dimension named patch, whose columns share _patch_row's prefix, joins."""
        first = dc.get_example_patch().rename_coords(distance="patch")
        end = first.get_coord("patch").max() + 1
        second = first.update_coords(patch_min=end)
        assert len(dc.spool([first, second]).chunk(patch=None)) == 1

    @pytest.mark.parametrize("reverse", [False, True])
    def test_tolerance_in_each_cells_units(self, reverse):
        """A tolerance in metres is refused by a unitless cell beside a metre one."""
        base = dc.get_example_patch()
        size = base.shape[base.get_axis("distance")]
        patches = []
        for units in ("m", None):
            for start in (0.0, size + 3.0):
                coord = get_coord(start=start, step=1.0, shape=(size,), units=units)
                patches.append(base.update_coords(distance=coord))
        spool = dc.spool(patches[::-1] if reverse else patches)
        with pytest.raises(UnitError, match="has no units"):
            spool.chunk(distance=None, tolerance=5 * get_quantity("m"))


class TestMaxShift:
    """The max_shift argument bounds each seam."""

    def test_larger_shift_joins(self):
        """0.4 joins a 1.3 step seam, which the default 0.2 does not."""
        spool = _seam_spool(1.3)
        assert len(spool.chunk(time=None)) == 2
        (patch,) = spool.chunk(time=None, max_shift=0.4)
        assert patch.get_coord("time").step == STEP

    def test_none_is_config(self):
        """None means dascore.config.max_shift."""
        with config_context(max_shift=0.4):
            assert len(_seam_spool(1.3).chunk(time=None)) == 1

    @pytest.mark.parametrize("bad", [0.5, -0.1, 0.3 * seconds, True, "0.2", np.nan])
    def test_bad_values_raise(self, bad):
        """Only a plain number in [0, 0.5) is accepted."""
        spool = _seam_spool(1.0)
        for method in (spool.chunk, spool.chunk_plan):
            with pytest.raises(ParameterError, match="max_shift"):
                method(time=None, max_shift=bad)
        for method in (spool.get_gaps, spool.get_coverage):
            with pytest.raises(ParameterError, match="max_shift"):
                method(max_shift=bad)

    def test_zero_joins_exact_seams(self):
        """With no slack, exactly contiguous patches still join."""
        assert len(_seam_spool(1.0).chunk(time=None, max_shift=0)) == 1
        assert len(_seam_spool(1.1).chunk(time=None, max_shift=0)) == 2


class TestStretchGrid:
    """Each stretch gets one grid, fitted before windows are cut."""

    def test_drifting_files_spread_evenly(self):
        """Ten files each 0.15 step late spread evenly, ends unchanged."""
        spool = dc.spool([_at(i * 1000 + 0.15 * i, 1000) for i in range(10)])
        (patch,) = spool.chunk(time=None)
        coord = patch.get_coord("time")
        first, last = spool[0].get_coord("time"), spool[-1].get_coord("time")
        assert len(coord) == 10_000
        assert coord.evenly_sampled
        assert coord.min() == first.min()
        assert coord.max() == last.max()
        assert coord.step_exact == Fraction(
            int((last.max() - first.min()).astype(np.int64)), 9999 * 10**9
        )
        shift = spool.chunk_plan(time=None).members["shift"]
        # the labels moved, by less than a step anywhere
        assert 0 < shift.max() < 1

    def test_slightly_late_files_keep_step(self):
        """Three files each 0.05 step late keep the stated step exactly."""
        spool = dc.spool([_at(i * 10 + 0.05 * i) for i in range(3)])
        (patch,) = spool.chunk(time=None)
        coord = patch.get_coord("time")
        assert coord.step == STEP
        assert coord.min() == spool[0].get_coord("time").min()
        shift = spool.chunk_plan(time=None).members["shift"]
        assert shift.max() == pytest.approx(0.1)

    def test_roundest_stated_step(self):
        """Files stating 29.99999 Hz then 30 Hz give one output at 30 Hz."""
        first = get_coord(start=T0, step=1 / Fraction(2999999, 100000), shape=(300,))
        start = first.max() + np.timedelta64(33_333_333, "ns")
        second = get_coord(start=start, step=Fraction(1, 30), shape=(300,))
        spool = dc.spool([_patch(second), _patch(first)])
        (patch,) = spool.chunk(time=None)
        assert patch.get_coord("time").step_exact == Fraction(1, 30)
        assert patch.get_coord("time").min() == T0

    def test_equally_round_steps_go_to_the_earliest(self):
        """Of two equally round steps that both fit, the earlier patch's wins."""
        early = _at(0, 5, step=np.timedelta64(1020, "us"))
        start = T0 + 5 * np.timedelta64(1020, "us")
        late = _patch(
            get_coord(start=start, step=np.timedelta64(1010, "us"), shape=(5,))
        )
        (patch,) = dc.spool([late, early]).chunk(time=None)
        assert patch.get_coord("time").step == np.timedelta64(1020, "us")

    @pytest.mark.parametrize("max_shift", [None, 0])
    def test_fractional_rate_stays_exact(self, max_shift):
        """Three 1024 Hz files keep the exact 1024 Hz step when merged."""
        full = get_coord(start=T0, step=Fraction(1, 1024), shape=(3 * 61441,))
        pieces = [full[i * 61441 : (i + 1) * 61441] for i in range(3)]
        spool = dc.spool([_patch(x) for x in pieces])
        (patch,) = spool.chunk(time=None, max_shift=max_shift)
        coord = patch.get_coord("time")
        assert coord.step_exact == Fraction(1, 1024)
        assert coord == full

    def test_long_spread_stretch(self):
        """An hour of drifting 1 kHz files is one grid, ending within a tick."""

        def patch(num):
            start = T0 + num * (60_000 * STEP + 15 * STEP // 100)
            coords = {"time": get_coord(start=start, step=STEP, shape=(60_000,))}
            data = np.zeros((1, 60_000), dtype=np.float32)
            return dc.Patch(data=data, coords=coords, dims=("distance", "time"))

        spool = dc.spool([patch(x) for x in range(60)])
        (whole,) = spool.chunk(time=None)
        coord = whole.get_coord("time")
        assert len(coord.runs) == 1 and coord.evenly_sampled
        assert coord.min() == spool[0].get_coord("time").min()
        end = spool[-1].get_coord("time").max()
        assert abs(coord.max() - end) <= np.timedelta64(1, "ns")
        windows = spool.chunk(time=np.timedelta64(600, "s"), keep_partial=True)
        (rejoined,) = windows.chunk(time=None)
        assert rejoined.get_coord("time") == coord

    def test_month_long_spread_is_one_grid(self):
        """
        A month of drifting files gets a grid ending within a tick.

        An engine test (rule E): the planner is handed a month of rows, which
        as files would be 43,200 of them.
        """
        _, frame = dc.spool([_at(0, 60_000)])._plan_frames("time")
        count, step = 43_200, 60_000 * STEP + 15 * STEP // 100
        frame = pd.concat([frame] * count, ignore_index=True)
        frame["time_min"] = T0 + np.arange(count) * step
        frame["time_max"] = frame["time_min"] + 59_999 * STEP
        frame["_patch_row"] = np.arange(count)
        plan = build_chunk_plan(frame, time=None)
        assert isinstance(plan.outputs["_time_stretch"].iloc[0], tuple)
        end = plan.outputs["time_max"].iloc[0] - frame["time_max"].iloc[-1]
        assert abs(end) <= np.timedelta64(1, "ns")

    @pytest.mark.parametrize("step", [10, 1000])
    def test_integer_spread_rejoins(self, step):
        """
        Integers spread over 100 ticks or more hold the exact fractional
        grid; a finer spread keeps its labels. Either way windows rejoin.
        """

        def patch(start):
            coord = get_coord(data=start + np.arange(10, dtype=np.int64) * step)
            return dc.Patch(data=np.ones((1, 10)), coords={"x": coord}, dims=("y", "x"))

        spool = dc.spool([patch(i * 102 * step // 10) for i in range(10)])
        (whole,) = spool.chunk(x=None)
        coord = whole.get_coord("x")
        recorded = np.concatenate([x.get_array("x") for x in spool])
        assert coord.dtype == np.int64 and len(coord.runs) == 1
        if step == 10:  # recorded labels state no step, in the plan too
            assert np.array_equal(coord.values, recorded)
            assert coord.step is None
            assert spool.chunk(x=None).get_contents()["x_step"].isna().all()
        else:
            assert coord.step_exact == Fraction(100_800, 99)
            assert np.array_equal(coord.values, np.arange(100) * 100_800 // 99)
        windows = spool.chunk(x=25 * step, keep_partial=True)
        labels = np.concatenate([x.get_array("x") for x in windows])
        assert np.array_equal(labels, coord.values)
        (rejoined,) = windows.chunk(x=None)
        assert rejoined.get_coord("x") == coord
        contents = windows.get_contents()
        assert contents["x_min"].tolist() == [x.get_coord("x").min() for x in windows]
        assert contents["x_max"].tolist() == [x.get_coord("x").max() for x in windows]

    @pytest.mark.parametrize(("late", "unit"), [(0.05, "us"), (0.15, "ns")])
    def test_microsecond_times_on_the_grid(self, late, unit):
        """Microsecond times take the grid, in their unit where it is whole."""
        step = np.timedelta64(10_000, "us")
        start = T0.astype("M8[us]")
        starts = [
            start + round(i * (100 + late) * 10_000) * step // 10_000 for i in range(5)
        ]
        spool = dc.spool([_patch(x + np.arange(100) * step) for x in starts])
        (whole,) = spool.chunk(time=None)
        coord = whole.get_coord("time")
        assert len(coord.runs) == 1 and coord.evenly_sampled
        assert np.datetime_data(coord.dtype)[0] == unit
        contents = spool.chunk(time=None).get_contents()
        assert contents["time_max"].iloc[0] == coord.max()
        windows = spool.chunk(time=250 * step, keep_partial=True)
        labels = np.concatenate([x.get_array("time") for x in windows])
        assert np.array_equal(labels, coord.values)

    def test_windows_start_from_first_label(self):
        """Windows start at start + k * (length - overlap) on the stretch."""
        # the first label is off any epoch multiple of the 2 ms stride
        spool = dc.spool([_at(i * 10 + 0.05 * i + 1.3) for i in range(3)])
        length, overlap = 2.5 * STEP, 0.5 * STEP
        out = spool.chunk(time=length, overlap=overlap)
        starts = [x.get_coord("time").min() for x in out]
        whole = spool.chunk(time=None)[0].get_coord("time")
        windows = whole.min() + np.arange(15) * (length - overlap)
        # a window is full when it ends no later than a step past the end
        full = windows[windows + length <= whole.max() + STEP]
        assert len(starts) == len(full) == 14
        for start, window in zip(starts, full):
            assert start == whole.values[whole.values >= window][0]

    def test_drift_only_in_a_last_label(self):
        """A patch whose own step pulls its end off a grid rules that grid out."""
        slow = 1001 * STEP // 1000
        late = get_coord(start=T0 + 1000 * STEP, step=slow, shape=(1000,))
        spool = dc.spool([_at(0, 1000), _patch(late)])
        coord = spool.chunk(time=None)[0].get_coord("time")
        assert coord.step_exact not in (Fraction(1, 1000), Fraction(1001, 10**6))
        assert coord.max() == late.max()

    def test_drift_only_in_a_first_label(self):
        """A patch starting off a grid it ends on rules that grid out too."""
        start, fast = T0 + 2_000_300 * STEP // 1000, 9997 * STEP // 10_000
        short = get_coord(start=start, step=fast, shape=(1000,))
        spool = dc.spool([_at(0, 1000), _at(1000.15, 1000), _patch(short)])
        (patch,) = spool.chunk(time=None)
        step = patch.get_coord("time").step_exact
        assert step not in (Fraction(1, 1000), Fraction(9997, 10**7))

    @pytest.mark.wasm_skip
    def test_fractional_window_holds_the_labels_inside(self):
        """A 1024 Hz grid missing its first sample keeps windows half open."""
        full = get_coord(start=T0, step=Fraction(1, 1024), shape=(4096,))
        patch = _patch(full).select(time=(1, None), samples=True)
        labels = patch.get_coord("time").values
        length = labels[1] - labels[0]  # one tick over the mean step
        windows = dc.spool([patch]).chunk(time=length)
        assert len(windows[0].get_coord("time")) == 1
        for num, window in enumerate(windows):
            start = labels[0] + num * length
            inside = labels[(labels >= start) & (labels < start + length)]
            assert np.array_equal(window.get_array("time"), inside)

    def test_float32_envelope_is_the_last_label(self):
        """A float32 stretch states the labels its patch holds."""

        def patch(i):
            values = np.arange(10) * 0.01 + i * 0.1005
            coord = get_coord(data=values.astype(np.float32))
            return dc.Patch(data=np.ones((1, 10)), coords={"x": coord}, dims=("y", "x"))

        chunked = dc.spool([patch(i) for i in range(3)]).chunk(x=None)
        last = chunked[0].get_coord("x").max()
        assert chunked.get_contents()["x_max"].iloc[0] == last
        assert len(chunked.select(x=(last, last))) == 1

    def test_large_integer_labels_stay_exact(self):
        """int64 labels past 2**53, which a float frame rounds, are kept."""
        big = 1_600_000_000_000_000_001
        coords = [get_coord(start=big + x, step=1000, shape=(10,)) for x in (0, 10**4)]
        (patch,) = dc.spool([_patch(x) for x in coords]).chunk(time=None)
        recorded = np.concatenate([x.values for x in coords])
        assert np.array_equal(patch.get_array("time"), recorded)

    def test_size_bound_on_the_fitted_step(self):
        """A data size is resolved on the fitted grid's step, not the sources'."""
        one = get_coord(start=0, step=1, shape=(1,))

        def patch(start):
            coords = {"y": one, "x": get_coord(start=start, step=1.0, shape=(10,))}
            return dc.Patch(data=np.ones((1, 10)), coords=coords, dims=("y", "x"))

        spool = dc.spool([patch(x) for x in (0.0, 9.85, 19.7)])
        assert spool.chunk(x=None)[0].get_coord("x").step < 1
        for size in (8, 40):
            out = spool.chunk(x=get_quantity(f"{size} bytes"))
            assert max(x.data.nbytes for x in out) <= size


class TestOverlap:
    """Each sample is kept once and the earlier patch wins."""

    @pytest.mark.parametrize("tolerance", [None, 1.5])
    def test_overlap_on_grid(self, tolerance):
        """Labels 0..9 then 9..18 give 19 samples, one dropped."""
        spool = dc.spool([_at(0), _at(9)])
        (patch,) = spool.chunk(time=None, tolerance=tolerance)
        _same(
            patch, get_coord(start=T0, step=STEP, shape=(19,)), _joined(*spool, skip=1)
        )
        plan = spool.chunk_plan(time=None, tolerance=tolerance)
        assert plan.members["dropped"].tolist() == [0, 1]

    def test_overlap_off_grid(self):
        """A later patch half a step off the grid starts a new stretch."""
        early, late = _at(0), _at(8.5)
        one, two = dc.spool([early, late]).chunk(time=None)
        _same(one, early.get_coord("time"), early.data)
        _same(two, late.get_coord("time")[1:], late.data[:, 1:])

    def test_overlap_off_grid_tolerance(self):
        """Under tolerance=1.5 it continues from its sample 1.5 steps on."""
        spool = dc.spool([_at(0), _at(8.5)])
        (patch,) = spool.chunk(time=None, tolerance=1.5)
        coord = patch.get_coord("time")
        assert len(coord) == 18
        assert coord.evenly_sampled
        assert coord.max() == T0 + 17.5 * STEP
        assert np.array_equal(patch.data, _joined(*spool, skip=2))

    def test_nested_patch_dropped(self):
        """A patch wholly inside an earlier one adds nothing."""
        outer = _at(0, 20)
        (patch,) = dc.spool([outer, _at(5, 5)]).chunk(time=None)
        _same(patch, outer.get_coord("time"), outer.data)

    def test_nested_patch_never_owns_the_seam(self):
        """A dropped patch ending where the earlier one does states no step."""
        us = STEP // 1000
        outer = _patch(get_coord(start=T0, step=us, shape=(101,)))
        start = T0 + 94_800 * us // 1000
        nested = _patch(get_coord(start=start, step=1040 * us // 1000, shape=(6,)))
        later = _patch(get_coord(start=T0 + 101_230 * us // 1000, step=us, shape=(10,)))
        assert nested.get_coord("time").max() == outer.get_coord("time").max()
        assert len(dc.spool([outer, later]).chunk(time=None)) == 2
        assert len(dc.spool([outer, nested, later]).chunk(time=None)) == 2

    def test_overlap_gap_misses_nothing(self):
        """A gap left by an overlap half a step off the grid misses no sample."""
        gaps = dc.spool([_at(0), _at(5.5)]).get_gaps()
        assert gaps["missing"].tolist() == [0]
        assert (gaps["time_max"] - gaps["time_min"]).tolist() == [STEP / 2]

    def test_fill_joins_labels_stating_a_step(self):
        """Labels whose index states a step fill as the plan joined them."""

        def patch(values):
            coords = {"distance": [0], "time": get_coord(data=values)}
            return dc.Patch(data=values[None, :], coords=coords, dims=DIMS)

        spool = dc.spool([patch(np.arange(0.0, 10)), patch(np.arange(10.1, 20.1))])
        (filled,) = spool.fill_gaps("time", fill_value=-1.0)
        assert len(filled.get_coord("time")) == 21

    def test_float32_seam_within_stored_precision(self):
        """A float32 seam is judged to float32 precision, as rule 5 says."""
        values = [(x + np.arange(10)).astype(np.float32) for x in (1e6, 1e6 + 10.25)]
        spool = dc.spool([_patch(get_coord(data=x)) for x in values])
        assert len(spool.chunk(time=None)) == 1


@pytest.fixture(scope="module")
def late_spool():
    """Five slightly late files, so the stretch grid moves labels."""
    return dc.spool([_at(i * 10 + 0.15 * i) for i in range(5)])


@pytest.mark.wasm_skip
class TestRejoin:
    """Chunk outputs are slices of one grid, so they rejoin exactly."""

    @pytest.mark.parametrize("loaded", [False, True])
    def test_rejoin(self, late_spool, loaded):
        """Rechunking the chunks, lazily or loaded, gives the spool's chunk."""
        whole = late_spool.chunk(time=None)[0]
        chunks = late_spool.chunk(time=2.5 * STEP)
        (rejoined,) = (dc.spool(list(chunks)) if loaded else chunks).chunk(time=None)
        _same(rejoined, whole.get_coord("time"), whole.data)

    def test_windows_are_slices(self, late_spool):
        """Every window's labels and data are a slice of the stretch's."""
        whole = late_spool.chunk(time=None)[0]
        labels = whole.get_coord("time").values
        for patch in late_spool.chunk(time=2.5 * STEP):
            values = patch.get_coord("time").values
            start = np.searchsorted(labels, values[0])
            assert np.array_equal(values, labels[start : start + len(values)])
            expected = whole.data[:, start : start + len(values)]
            assert np.array_equal(patch.data, expected)

    def test_changed_source_keeps_its_labels(self, tmp_path):
        """A member rewritten after planning loads its new labels, not the grid."""
        starts = [i * 10.15 for i in range(3)]
        for num, start in enumerate(starts):
            _at(start).io.write(tmp_path / f"{num}.h5", "dasdae")
        spool = dc.spool(tmp_path).update()
        chunked, windows = spool.chunk(time=None), spool.chunk(time=4 * STEP)
        assert len(chunked[0].get_coord("time")) == 30
        planned = [x.get_array("time") for x in windows]
        moved = _at(starts[1] + 2)
        moved.io.write(tmp_path / "1.h5", "dasdae")
        labels = chunked[0].get_array("time")
        assert np.isin(moved.get_array("time"), labels).all()
        # a window trimming the changed member keeps its loaded labels too
        loaded = [x.get_array("time") for x in windows]
        changed = [y for x, y in zip(planned, loaded) if not np.array_equal(x, y)]
        assert changed and changed[0][0] in moved.get_array("time")

    def test_float_coordinates(self):
        """Float labels rejoin bit for bit too."""

        def patch(start):
            return _patch(get_coord(start=start, step=0.1, shape=(10,)))

        spool = dc.spool([patch(0.0), patch(1.015), patch(2.03)])
        whole = spool.chunk(time=None)[0]
        rejoined = dc.spool(list(spool.chunk(time=0.25))).chunk(time=None)
        _same(rejoined[0], whole.get_coord("time"), whole.data)


class TestWriters:
    """A chunked drifting integer coordinate is written exactly, or refused."""

    @pytest.fixture(scope="class")
    def drifting(self):
        """Distances on a 10 step whose seams drift past max_shift in total."""
        time = get_coord(start=T0, step=STEP, shape=(3,))
        patches = []
        for start in (0, 1001, 2003):
            distance = get_coord(data=np.arange(start, start + 1000, 10))
            coords = {"distance": distance, "time": time}
            data = np.ones((len(distance), 3))
            patches.append(dc.Patch(data=data, coords=coords, dims=DIMS))
        (patch,) = dc.spool(patches).chunk(distance=None)
        return patch

    def test_prodml_refuses(self, drifting, tmp_path):
        """PRODML states distance as a grid, so it refuses the labels."""
        with pytest.raises(CoordError, match="evenly sampled"):
            drifting.io.write(tmp_path / "out.h5", "prodml")

    def test_zarr_round_trip(self, drifting, tmp_path):
        """Zarr keeps the recorded labels exactly."""
        pytest.importorskip("zarr")
        drifting.io.write(tmp_path / "out.zarr", "zarr")
        (back,) = dc.spool(tmp_path / "out.zarr")
        assert np.array_equal(
            back.get_array("distance"), drifting.get_array("distance")
        )


@pytest.mark.wasm_skip
class TestSteplessWindows:
    """Windows cut labels with no step by the labels themselves (rule 9)."""

    labels = np.array([0, 0.5, 2, 7, 7.5, 8, 9])

    @staticmethod
    def _spool(kind, path, *patches):
        """The patches in memory, or as DASDAE files in a directory."""
        if kind == "memory":
            return dc.spool(list(patches))
        for num, patch in enumerate(patches):
            dc.write(patch, path / f"p{num}.h5", "DASDAE")
        return dc.spool(path).update()

    @staticmethod
    def _ends(spool):
        """The time range each output states, and the one each loads."""
        stated = spool.get_contents()[["time_min", "time_max"]].values.tolist()
        loaded = [[x.get_array("time").min(), x.get_array("time").max()] for x in spool]
        return stated, loaded

    @pytest.mark.parametrize("keep_partial", [False, True])
    @pytest.mark.parametrize("kind", ["memory", "directory"])
    def test_windows_state_their_labels(self, kind, keep_partial, tmp_path):
        """An output states what it loads, an empty window is none, the last kept."""
        spool = self._spool(kind, tmp_path, _patch(self.labels))
        chunked = spool.chunk(time=3, keep_partial=keep_partial)
        stated, loaded = self._ends(chunked)
        assert stated == loaded == [[0, 2], [7, 8], [9, 9]]
        # each states the step its labels infer, so it equals what it loads
        assert chunked == dc.spool(list(chunked))

    @pytest.mark.parametrize(
        "case",
        [
            "durations",
            "descending",
            "unordered",
            "float32",
            "micro",
            "part_micro",
            "grid",
        ],
    )
    def test_steps_are_what_loads(self, case):
        """Each window states the step of the patch it loads, whatever its labels."""
        micro = np.timedelta64(1, "us")
        nanos = (self.labels * 1e9).astype(np.int64) * np.timedelta64(1, "ns")
        start = T0.astype("M8[us]")
        # 101 us apart, and a fraction of a microsecond the index states no step for
        micros = start + np.array([0, 101, 202, 303, 1000, 1501]) * micro
        part = start + np.array([0, 101, 203, 304, 1000, 1501]) * micro
        floats = np.array([0, 0.1, 0.2, 0.3, 2, 7], "float32")
        grid = [np.arange(3.0), np.array([3.0])]  # a lone label takes the grid's step
        times, kwargs = {
            "durations": ([nanos], dict(time=3 * seconds)),
            "descending": ([-self.labels], dict(time=3)),
            "unordered": ([np.array([0.0, 2, 1, 3])], dict(time=5)),
            "float32": ([floats], dict(time=1)),
            "micro": ([micros], dict(time=500 * micro)),
            "part_micro": ([part], dict(time=500 * micro)),
            "grid": (grid, dict(time=3, keep_partial=True)),
        }[case]
        chunked = dc.spool([_patch(x) for x in times]).chunk(**kwargs)
        assert chunked == dc.spool(list(chunked))

    @pytest.mark.parametrize("kind", ["memory", "directory"])
    def test_selected_windows(self, kind, tmp_path):
        """Windows of a selection count from the labels it keeps."""
        spool = self._spool(kind, tmp_path, _patch(self.labels))
        stated, loaded = self._ends(spool.select(time=(1, 8.5)).chunk(time=3))
        assert stated == loaded == [[2, 2], [7, 7.5], [8, 8]]

    def test_labels_in_another_unit(self):
        """Labels in milliseconds are windowed in the seconds the plan states."""
        seconds = _patch(np.array([0, 0.5, 2])).set_units(time="s")
        millis = _patch(1000 * self.labels[3:]).set_units(time="ms")
        stated, loaded = self._ends(dc.spool([seconds, millis]).chunk(time=3))
        assert stated == loaded == [[0, 2], [7, 9]]

    @pytest.mark.parametrize("sign", [1, -1])
    def test_overlap_keeps_the_earlier_labels(self, sign):
        """Where patches overlap, each window holds what the joined stretch does."""
        first = _patch(sign * np.array([0, 1, 2.5, 4]))
        later = _patch(sign * np.array([3, 3.5, 5, 6]))
        spool = dc.spool([first, later.new(data=later.data + 100)])
        (joined,) = spool.chunk(time=None)
        times = joined.get_array("time")
        # windows two long start each label apart until one holds the last
        starts = np.arange(times.min(), times.max())
        inside = [(times >= x) & (times < x + 2) for x in starts]
        expected = [_by_label(times[x], joined.data[:, x]) for x in inside if x.any()]
        windows = list(spool.chunk(time=2, overlap=1))
        assert len(windows) == len(expected)
        for window, (labels, data) in zip(windows, expected, strict=True):
            # sorted, as one label from each of two descending patches joins ascending
            got = _by_label(window.get_array("time"), window.data)
            assert np.array_equal(got[0], labels) and np.array_equal(got[1], data)

    def test_kinds_plan_apart(self):
        """Numbers and times with no step are each windowed by their own labels."""
        times = T0 + (self.labels * 1e9).astype(np.int64) * np.timedelta64(1, "ns")
        windows = dc.spool([_patch(self.labels), _patch(times)]).chunk(time=3)
        stated, loaded = self._ends(windows)
        assert stated == loaded and len(stated) == 6

    @pytest.mark.parametrize(
        "channel",
        [
            np.array([0, 10, 25, 30]),
            np.arange(0, 100, 25, dtype="float32"),
            # labels the index places no samples of, so the plan finds it empty
            np.arange(0, 100, 25, dtype="float16"),
        ],
    )
    def test_emptied_along_time(self, channel):
        """A patch a selection on a coordinate along time empties is no window."""
        patch = _patch(np.array([0.0, 1, 3, 6]))
        patch = patch.update_coords(channel=("time", channel))
        assert not len(dc.spool([patch]).select(channel=(11, 20)).chunk(time=2))

    def test_warns_once_per_plan(self, tmp_path):
        """Reading files warns once, counting them; snapped labels need no read."""
        patches = [_patch(self.labels[:3] + 10 * x) for x in range(3)]
        spool = self._spool("directory", tmp_path, *patches)
        with pytest.warns(DASCoreWarning, match="'time' labels of 3 file") as got:
            spool.chunk(time=1)
        assert len(got) == 1
        with warnings.catch_warnings():
            warnings.simplefilter("error", DASCoreWarning)
            spool.snap_coords("time").chunk(time=1)
            dc.spool(patches).chunk(time=1)  # in memory, nothing is read


@pytest.mark.wasm_skip
class TestSteplessDirection:
    """Labels with no step join along the direction they run (rule 6, #1286)."""

    down, up = (np.array(x, dtype=float) for x in ([8, 6, 5], [7, 9, 10]))

    @pytest.fixture(params=["memory", "directory"])
    def make(self, request, tmp_path):
        """Build a spool of patches holding the given times (or patches)."""

        def _make(*times):
            patches = [x if isinstance(x, dc.Patch) else _patch(x) for x in times]
            path = tmp_path / str(len(list(tmp_path.iterdir())))  # a new one
            path.mkdir()
            return TestSteplessWindows._spool(request.param, path, *patches)

        return _make

    @staticmethod
    def _arrays(spool):
        """The time labels each patch loads, in the spool's order."""
        return [x.get_array("time") for x in spool]

    @staticmethod
    def _times(spool):
        """The labels each patch loads, in the spool's order."""
        return [x.tolist() for x in TestSteplessDirection._arrays(spool)]

    @staticmethod
    def _check_reports(spool):
        """The reports count the patches a merge of the spool loads."""
        merged = spool.chunk(time=None)
        assert len(merged) == len(spool.get_coverage("time")) + len(
            spool.get_gaps("time")
        )
        ends = [[min(x), max(x)] for x in TestSteplessDirection._times(merged)]
        stated = merged.get_contents()[["time_min", "time_max"]]
        assert [[min(x), max(x)] for x in stated.to_numpy().tolist()] == ends
        loaded = dc.spool(list(merged))
        assert merged == loaded
        assert len(merged.get_coverage("time")) == len(loaded.get_coverage("time"))

    @pytest.mark.parametrize(
        "dtype", ["float64", "int64", "M8[ns]", "M8[us]", "m8[ns]"]
    )
    def test_opposite_directions_split(self, make, dtype):
        """Overlapping patches running opposite ways are two outputs."""
        down, up = (
            (100 * x).astype("int64").astype(dtype) for x in (self.down, self.up)
        )
        spool = make(down, up)
        merged = spool.chunk(time=None)
        for patch, label in zip(merged, (down, up), strict=True):
            assert np.array_equal(patch.get_array("time"), label)
            assert np.array_equal(patch.data, _patch(label).data)
        assert len(spool.get_coverage("time")) == 2
        assert not len(spool.get_gaps("time"))

    @pytest.mark.parametrize("method", ["get_gaps", "get_coverage"])
    def test_tied_report_cells_ignore_input_order(self, make, method):
        """Opposite directions starting together keep their report group IDs."""
        times = [
            np.array(x, float)
            for x in ([0, 3, 10], [20, 23, 30], [10, 7, 0], [50, 47, 40])
        ]
        forward = getattr(make(*times), method)("time")
        backward = getattr(make(*times[::-1]), method)("time")
        assert sorted(forward["group_id"]) == [0, 1]
        pd.testing.assert_frame_equal(forward, backward)

    @pytest.mark.parametrize("dtype", ["float64", "int64", "M8[ns]"])
    @pytest.mark.parametrize("sign", [1, -1])
    def test_earlier_patch_wins(self, make, sign, dtype):
        """A shared label is kept once, from the patch first along the direction."""
        base = [100 * np.array(x) for x in ([1, 2, 4], [2, 4, 5])]
        first, later = ((sign * x + 1000).astype(dtype) for x in base)
        later = _patch(later)
        spool = make(_patch(first), later.new(data=later.data + 100))
        (joined,) = spool.chunk(time=None)
        expected = np.concatenate([first, later.get_array("time")[-1:]])
        assert np.array_equal(joined.get_array("time"), expected)
        assert np.array_equal(
            joined.data, np.c_[_patch(first).data, later.data[:, -1:] + 100]
        )
        # a cut gives the shared samples to the same patch
        if dtype == "float64":
            cut = sorted(spool.cut(time=[[0, 2000]]), key=lambda x: x.shape[-1])
            assert len(cut) == 2
            tail, head = cut
            assert np.array_equal(head.get_array("time"), first)
            assert np.array_equal(head.data, _patch(first).data)
            assert np.array_equal(tail.get_array("time"), expected[-1:])
            assert np.array_equal(tail.data, later.data[:, -1:] + 100)
        self._check_reports(spool)

    def test_windows_split_by_direction(self, make):
        """Windows hold labels of one direction, in the order they load."""
        spool = make(self.down, self.up, np.array([5.0, 3, 2]))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DASCoreWarning)  # labels are read
            windows = spool.chunk(time=4)
            got = self._times(windows)
        assert got == [[5, 3, 2], [8, 6], [7, 9, 10]]
        assert windows == dc.spool(list(windows))

    def test_joined_window_states_its_step(self, make):
        """A window joining descending patches states the step it loads (#1688)."""
        spool = make(np.array([10.0, 7, 6, 5]), np.array([5.0, 4, 3, 0]))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DASCoreWarning)  # labels are read
            windows = spool.chunk(time=3)
            assert [5, 4, 3] in self._times(windows)
        assert windows == dc.spool(list(windows))
        # one label of each of two patches joins ascending, and says so
        spool = dc.spool([_patch(np.array(x, float)) for x in ([10, 7, 6], [6, 5, 1])])
        windows = spool.chunk(time=2)
        assert [5, 6] in self._times(windows)
        assert windows == dc.spool(list(windows))

    def test_stepped_stay_apart(self, make):
        """Patches with a step join neither direction of those without one."""
        spool = make(self.down, self.up, np.arange(4, 8.0), np.arange(9, 3, -1.0))
        merged = self._times(spool.chunk(time=None))
        expected = [self.down, self.up, np.arange(4, 8.0), np.arange(9, 3, -1.0)]
        assert sorted(merged) == sorted(x.tolist() for x in expected)

    def test_lone_sample_joins_its_neighbours(self, make):
        """One sample runs neither way, and joins whichever patch it is beside."""
        times = ([1, 2, 4], [5], [20, 17, 16], [15], [30])
        patches = [_patch(np.array(x, float)).set_units(time="s") for x in times]
        spool = make(*patches)
        merged = spool.chunk(time=None, tolerance=1 * seconds)
        assert self._times(merged) == [[1, 2, 4, 5], [20, 17, 16, 15], [30]]
        # beside one direction only, as before there were two
        merged = make(*patches[2:4]).chunk(time=None, tolerance=1 * seconds)
        assert [20, 17, 16, 15] in self._times(merged)
        # with none running one way after it
        times = ([1, 2, 4], [20, 18, 17], [21])
        spool = make(*(_patch(np.array(x, float)).set_units(time="s") for x in times))
        merged = spool.chunk(time=None, tolerance=1 * seconds)
        assert self._times(merged) == [[1, 2, 4], [21, 20, 18, 17]]
        assert spool.get_gaps("time", tolerance=1 * seconds).empty

    def test_lone_sample_nanoseconds_apart(self):
        """A lone time goes with the nearer neighbour, however close both are."""
        start = np.datetime64("2023-11-14T22:13:20", "ns")
        times = ([0, 1, 3], [7], [12, 9, 8])
        spool = dc.spool([_patch(start + np.array(x, "m8[ns]")) for x in times])
        merged = spool.chunk(time=None, tolerance=np.timedelta64(2, "ns"))
        got = [(x - start).astype(np.int64).tolist() for x in self._arrays(merged)]
        assert got == [[0, 1, 3], [12, 9, 8, 7]]

    def test_unordered_joins_as_before(self):
        """Labels in no order run neither way, so go with what they are beside."""
        spool = dc.spool([_patch(x) for x in (self.down, np.array([6.0, 2, 4]))])
        assert len(spool.chunk(time=None)) == 1

    def test_segments_run_with_their_coordinate(self, make):
        """A descending coordinate's segments stay apart from ascending patches."""
        joined = dc.spool([_patch(x) for x in (self.down, np.array([4.0, 3, 1]))])
        (patch,) = joined.concatenate(time=None)
        assert patch.get_coord("time").runs_count == 2
        spool = make(patch, self.up, np.array([2.0, 4, 5]))
        merged = self._times(spool.chunk(time=None))
        assert merged == [[4, 3, 1], [2, 4, 5], [8, 6, 5], [7, 9, 10]]
        self._check_reports(spool)

    @pytest.mark.parametrize(
        "plan, merged",
        [
            ("chunk", [[8, 6, 5], [7, 9, 10]]),
            ("concatenate", [[8, 6, 5], [7, 9, 10]]),
            ("select", [[8, 6], [7, 9]]),
            ("cut", [[8, 6], [7, 9]]),
        ],
    )
    def test_views_keep_the_direction(self, make, plan, merged):
        """A view's reports and merges tell directions apart, as its patches do."""
        spool = make(self.down, self.up)
        view = {
            "chunk": lambda: spool.chunk(time=None),
            "concatenate": lambda: spool.concatenate(time=1),
            "select": lambda: spool.select(time=(5.5, 9.5)),
            "cut": lambda: spool.cut(time=np.array([[5.5, 9.5]])),
        }[plan]()
        expected = dc.spool(list(view))
        for one in (view, view + dc.spool([])):
            assert len(one.get_coverage("time")) == len(merged)
            got = one.chunk(time=None)
            assert self._times(got) == self._times(expected.chunk(time=None)) == merged

    def test_other_dimension_keeps_its_direction(self, make):
        """Windows of one dimension still tell another's directions apart."""
        patches = [
            dc.Patch(
                data=np.arange(12.0).reshape(3, 4),
                coords={"distance": x, "time": np.arange(4.0)},
                dims=DIMS,
            )
            for x in (self.down, self.up)
        ]
        chained = make(*patches).chunk(time=2).chunk(distance=None)
        got = [x.get_array("distance").tolist() for x in chained]
        assert sorted(got) == sorted([self.down.tolist(), self.up.tolist()] * 2)

    def test_merge_reads_no_file(self, tmp_path):
        """Planning a merge, or a report, still needs only the index."""
        spool = TestSteplessWindows._spool(
            "directory", tmp_path, *(_patch(x) for x in (self.down, self.up))
        )
        for path in tmp_path.glob("*.h5"):
            path.unlink()  # so any read fails
        assert len(spool.chunk_plan(time=None).outputs) == 2
        assert len(spool.get_coverage("time")) == 2

    def test_older_index_rebuilt(self, tmp_path):
        """An index from before directions were stored is rebuilt with them."""
        spool = TestSteplessWindows._spool(
            "directory", tmp_path, *(_patch(x) for x in (self.down, self.up))
        )
        path = spool.indexer.index_path
        spool.indexer.close()
        con = sqlite3.connect(path)
        con.execute("ALTER TABLE coord_defs DROP COLUMN direction")
        con.execute("ALTER TABLE coord_runs DROP COLUMN direction")
        con.execute("UPDATE meta_data SET index_version = 43")
        con.commit()
        con.close()
        rebuilt = dc.spool(tmp_path).update()
        assert self._times(rebuilt.chunk(time=None)) == [[8, 6, 5], [7, 9, 10]]

    def _check_same(self, spool, *patches):
        """The spool, given the patches, merges and reports as its loaded patches."""
        spool = spool + dc.spool(list(patches))
        loaded = dc.spool([*spool])
        assert self._times(spool.chunk(time=None)) == self._times(
            loaded.chunk(time=None)
        )
        assert len(spool.get_coverage("time")) == len(loaded.get_coverage("time"))

    def test_segments_run_their_own_ways(self, make):
        """Segments of one coordinate running different ways join their own."""
        down, up = (get_coord(data=np.array(x)) for x in ([10.0, 8, 7], [1.0, 3, 6]))
        sources = {**down.sources, **up.sources}
        coord = get_coord(runs=(*down.runs, *up.runs), sources=sources)
        spool = make(_patch(coord), np.array([6.0, 8, 9, 11]))
        merged = self._times(spool.chunk(time=None))
        assert sorted(merged) == [[1, 3, 6, 8, 9, 11], [10, 8, 7]]
        self._check_reports(spool)

    @pytest.mark.parametrize(
        "down, unordered, merged, up",
        [
            # labels in no order inside a descending patch add nothing to it
            ([10, 8, 5, 0], [6, 8, 7], [10, 8, 5, 0], [5, 7, 8]),
            # and a merge keeping part of them reads which way that part runs
            ([10, 9, 5, 4.5], [6, 4, 7, 3], [10, 9, 5, 4.5, 4, 3], [3.5, 6, 9]),
        ],
    )
    def test_merge_states_what_it_loads(self, make, down, unordered, merged, up):
        """A merge states the way it loads, whatever patches it left out."""
        spool = make(*(np.array(x, float) for x in (down, unordered)))
        spool = spool.chunk(time=None)
        assert self._times(spool) == [merged]
        self._check_same(spool, _patch(np.array(up)))
        joined = (spool + dc.spool([_patch(np.array(up, float))])).chunk(time=None)
        assert sorted(self._times(joined)) == sorted([merged, up])

    @pytest.mark.parametrize("window", [(6, 12), [[6, 12]]])
    def test_selection_puts_labels_in_order(self, make, window):
        """A selection leaving labels in no order running one way says so."""
        spool = make(np.array([5.0, 12, 10, 7, 6]), self.up).select(time=window)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DASCoreWarning)  # labels are read
            assert self._times(spool.chunk(time=None)) == [[12, 10, 7, 6], [7, 9, 10]]
            self._check_same(spool)

    @pytest.mark.parametrize("samples, window", [(True, (1, 5)), (False, (1, 4))])
    def test_rider_selection_puts_labels_in_order(self, make, samples, window):
        """A selection of a coordinate riding time reads which way the rest run."""
        times = (np.array(x) for x in ([5.0, 12, 10, 7, 6], [6.0, 7, 9, 10, 13]))
        patches = [_patch(x).update_coords(channel=("time", range(5))) for x in times]
        spool = make(*patches).select(channel=window, samples=samples)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DASCoreWarning)  # labels are read
            merged = self._times(spool.chunk(time=None))
            assert merged == [[12, 10, 7, 6], [7, 9, 10, 13]]
            self._check_same(spool)
            self._check_same(spool.select(time=[[6, 13]]))

    @pytest.mark.parametrize("method", ["select", "cut"])
    def test_window_keeps_one_unordered_label(self, make, method):
        """A window leaving one unordered label keeps its sample when merged."""
        patch = _patch(np.array([5.0, 12, 10, 7, 6]))
        spool = make(patch)
        window = getattr(spool, method)(time=[[9, 11]])
        (selected,) = window
        assert np.array_equal(selected.get_array("time"), [10.0])
        assert np.array_equal(selected.data, patch.data[:, 2:3])
        (merged,) = window.chunk(time=None)
        assert merged.equals(selected)

    @pytest.mark.parametrize("method", ["select", "cut"])
    def test_window_between_unordered_labels_is_empty(self, make, method):
        """A window inside the envelope but between labels returns no patches."""
        spool = make(np.array([5.0, 12, 10, 7, 6]))
        window = getattr(spool, method)(time=[[8, 9]])
        assert list(window) == []
        assert list(window.chunk(time=None)) == []

    @pytest.mark.parametrize("segmented", [False, True])
    def test_empty_unordered_selection_has_no_coverage(self, make, segmented):
        """Selecting between unordered labels leaves no covered range."""
        coord = get_coord(data=np.array([5.0, 12, 10, 7, 6]))
        if segmented:
            other = get_coord(data=np.array([20.0, 23, 26]))
            coord = get_coord(
                runs=(*coord.runs, *other.runs),
                sources={**coord.sources, **other.sources},
            )
        spool = make(_patch(coord)).select(time=(8, 9))
        if segmented:
            # Only segmented coordinates have indexed runs that clip contents.
            assert spool.get_contents().empty
        assert spool.get_coverage("time").empty
        assert spool.chunk_plan(time=None).outputs.empty

    def test_report_warns_for_read_coordinate(self, tmp_path):
        """The read warning names the coordinate whose labels the report read."""
        patch = dc.Patch(
            np.zeros((4, 5)),
            {"distance": np.arange(4.0), "time": np.array([5.0, 12, 10, 7, 6])},
            DIMS,
        )
        spool = TestSteplessWindows._spool("directory", tmp_path, patch)
        # a trim of time labels in no order is read, whichever dim is reported
        selected = spool.select(time=(6, 12))
        with pytest.warns(DASCoreWarning, match="Read the 'time' labels"):
            selected.get_coverage("distance")

    def test_window_scans_a_file_once(self, tmp_path, monkeypatch):
        """A window reads which way its rows run with one scan of their file."""
        times = (100.0 * x + np.array([5.0, 12, 10, 7, 6]) for x in range(20))
        dc.write(dc.spool([_patch(x) for x in times]), tmp_path / "a.h5", "DASDAE")
        spool = dc.spool(tmp_path).update().select(time=(0, 2000))
        scans, scan = [], dc.scan_payloads

        def counted(*args, **kwargs):
            scans.append(args)
            return scan(*args, **kwargs)

        monkeypatch.setattr(dc, "scan_payloads", counted)  # a performance guard
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DASCoreWarning)  # labels are read
            assert len(spool.select(time=[[0, 2000]])) == 20
        assert len(scans) <= 2  # for the directions, and for the window

    def test_repeated_label_runs_neither_way(self, make):
        """Concatenated labels repeating one run neither way, as they load."""
        spool = make(np.array([10.0, 10]), np.array([9.0, 7, 6]))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DASCoreWarning)  # labels out of order
            joined = spool.concatenate(time=None)
            self._check_same(joined, _patch(np.array([6.0, 8, 9])))
            # the ascending patch lies inside it, so is overlap (rule 6)
            merged = (joined + dc.spool([_patch(np.array([6.0, 8, 9]))])).chunk(
                time=None
            )
            assert [sorted(x) for x in self._times(merged)] == [[6, 7, 9, 10, 10]]
            # a merge with repeated labels runs neither way too
            times = ([10, 8, 7], [6, 6], [6.5, 8, 9])
            patches = [_patch(np.array(x, float)).set_units(time="s") for x in times]
            merged = make(*patches[:2]).chunk(time=None, tolerance=1 * seconds)
            self._check_same(merged, patches[2])

    def test_far_apart_times(self):
        """A lone time centuries from one neighbour goes with the nearer."""
        days = (
            ["1700-01-01", "1700-01-03", "1700-01-04"],
            ["2199-12-30"],
            ["2200-01-04", "2200-01-02", "2200-01-01"],
        )
        spool = dc.spool([_patch(np.array(x, dtype="M8[ns]")) for x in days])
        merged = spool.chunk(time=None, tolerance=np.timedelta64(3, "D"))
        assert [len(x) for x in self._arrays(merged)] == [3, 4]
        assert len(spool.get_coverage("time")) == 2

    @pytest.mark.parametrize(
        "segments, other, window, merged",
        [
            (
                ([40, 35, 38, 32, 31, 29], [1, 3, 6]),
                [27, 29, 30, 31, 33],
                (0, 34),
                [[1, 3, 6], [27, 29, 30, 31, 33], [32, 31, 29]],
            ),
            (
                ([5, 12, 10, 7, 6], [20, 23, 26]),
                [7, 9, 10],
                (6, 12),
                [[7, 9, 10], [12, 10, 7, 6]],
            ),
        ],
    )
    def test_selected_segment_in_order(self, make, segments, other, window, merged):
        """A selection putting a segment in order runs it that way."""
        runs = [get_coord(data=np.array(x, float)) for x in segments]
        sources = {k: v for x in runs for k, v in x.sources.items()}
        coord = get_coord(runs=tuple(y for x in runs for y in x.runs), sources=sources)
        spool = make(_patch(coord), np.array(other, float)).select(time=window)
        loaded = dc.spool([*spool])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DASCoreWarning)  # labels are read
            assert sorted(self._times(spool.chunk(time=None))) == merged
            assert sorted(self._times(loaded.chunk(time=None))) == merged
            coverage = spool.get_coverage("time")
        assert len(coverage) == len(loaded.get_coverage("time")) == 2

    def test_cut_runs_the_way_its_window_does(self, make):
        """A cut keeps the samples of pieces its window puts in different orders."""
        spool = make(np.array([0.0, 12, 10, 7, 6]), np.array([5.0, 7, 9, 13]))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DASCoreWarning)  # labels are read
            cut = self._times(spool.cut(time=[[5, 13]]))
            assert sorted(cut) == [[5, 7, 9, 13], [12, 10, 7, 6]]
            assert sorted(self._times(spool.select(time=(5, 13)).chunk(time=None))) == (
                sorted(cut)
            )

    def test_cut_other_dimension_in_order(self, make):
        """A cut's window on another dimension runs the pieces its way."""
        # pairs side by side in distance, more starting times than distances,
        # so the cut's pieces are time's and then join along distance
        distances = ([5.0, 12, 10, 7, 6], [7.0, 9, 10]) * 3
        patches = [
            dc.Patch(
                data=np.zeros((len(x), 4)),
                coords={
                    "distance": np.array(x),
                    "time": np.arange(4.0) + num // 2 * 10,
                },
                dims=DIMS,
            )
            for num, x in enumerate(distances)
        ]
        spool = make(*patches)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DASCoreWarning)  # labels are read
            cut = spool.cut(time=[[0, 50]], distance=[[6, 12]])
            got = sorted(x.get_array("distance").tolist() for x in cut)
        assert got == [[7, 9, 10]] * 3 + [[12, 10, 7, 6]] * 3

    @pytest.mark.parametrize(
        "first, second, merged",
        [
            ([-7, -3, -1], [-3, -1, 5], [-7, -3, -1, 5]),
            ([32, 0, -3], [-1, -3, -7], [32, 0, -3, -7]),
        ],
    )
    def test_durations_trimmed_exactly(self, make, first, second, merged):
        """A member trimmed to nanoseconds far from zero keeps its samples."""
        base = np.timedelta64(10**17, "ns")
        spool = make(*(base + np.array(x, "m8[ns]") for x in (first, second)))
        joined = spool.chunk(time=None)
        (got,) = [(x - base).astype(np.int64).tolist() for x in self._arrays(joined)]
        assert got == merged
        assert joined.get_contents()["time_min"].iloc[0] == base + min(merged)

    def test_missing_labels_run_neither_way(self, make):
        """A merge holding NaN labels runs neither way, as it loads."""
        merged = make(np.array([10.0, 7, np.nan, 6])).chunk(time=None)
        spool = merged + dc.spool([_patch(np.array([6.5, 8, 9]))])
        assert len(spool.get_coverage("time")) == 1
        assert len(dc.spool([*spool]).get_coverage("time")) == 1

    def test_directions_read_for_every_output(self, make):
        """Outputs each holding part of labels in no order state their ways."""
        times = ([10, 9, 5, 4.5], [6, 4, 7, 3], [30, 31, 35, 35.5], [34, 36, 33, 37])
        merged = make(*(np.array(x, float) for x in times)).chunk(time=None)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DASCoreWarning)  # labels are read
            assert len(merged.get_coverage("time")) == 2
            assert merged.get_gaps("time").empty

    def test_same_ends_opposite_ways(self, make):
        """Outputs spanning the same labels opposite ways keep their own."""
        spool = make(np.array([8, 6.5, 6]), np.array([6, 7.5, 8]))
        joined = spool.select(time=(6, 8)).concatenate(time=1)
        merged = (joined + dc.spool([_patch(np.array([8, 9.5, 10]))])).chunk(time=None)
        assert self._times(merged) == [[8, 6.5, 6], [6, 7.5, 8, 9.5, 10]]

    def test_report_on_a_view_reads_no_file(self, tmp_path):
        """A report on a merge or on windows reads no file it planned from."""
        coords = {"distance": np.array([3.0, 1, 2]), "time": np.arange(10.0)}
        patch = dc.Patch(data=np.zeros((3, 10)), coords=coords, dims=DIMS)
        spool = TestSteplessWindows._spool(
            "directory", tmp_path, patch, _patch(np.array([5.0, 12, 10, 7, 6]))
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DASCoreWarning)  # labels are read
            views = [spool.chunk(time=None), spool.chunk(time=4)]
            counts = [len(dc.spool([*x]).get_coverage("time")) for x in views]
        for path in tmp_path.glob("*.h5"):
            path.unlink()  # so any read fails
        assert [len(x.get_coverage("time")) for x in views] == counts == [2, 3]
        assert [len(x.get_gaps("time")) for x in views] == [0, 0]

    def test_dropping_nan_puts_labels_in_order(self, make):
        """A selection dropping a NaN label runs the way the rest do."""
        down, up = np.array([10.0, 8, 7.5, 7, np.nan]), np.array([7.0, 8, 9.75, 13])
        spool = make(down, up).select(time=(7, 13))
        merged = sorted(self._times(spool.chunk(time=None)))
        assert merged == [[7, 8, 9.75, 13], [10, 8, 7.5, 7]]
        self._check_same(spool)
        # so does a window after it
        self._check_same(spool.select(time=[[7, 10]]))

    def test_window_keeping_nan_runs_neither_way(self, make):
        """A window holding a NaN label runs neither way, as it loads."""
        spool = make(np.array([10.0, 8, 7, 1, np.nan])).select(time=[[1, 10]])
        spool = spool + dc.spool([_patch(np.array([6.5, 8, 9.75, 13]))])
        loaded = dc.spool([*spool])
        merged = [self._times(x.chunk(time=None)) for x in (spool, loaded)]
        np.testing.assert_equal(merged[0], merged[1])  # NaN labels alike
        assert len(spool.get_coverage("time")) == len(loaded.get_coverage("time"))

    def test_selection_keeping_one_label_runs_no_way(self, make):
        """A selection keeping one label of a descending patch states no way."""
        spool = make(np.array([10.0, 8, 7, 1])).select(time=(6.5, 7.5))
        self._check_same(spool, _patch(np.array([6, 7, 9.2, 13])))

    def test_concatenated_segments_keep_their_gap(self, make):
        """A concatenation's segments with no step report the gap between them."""
        joined = make(np.array([0.0, 2, 3, 7]), np.array([10.0, 11, 15, 16]))
        joined = joined.concatenate(time=None)
        spool = joined + dc.spool([_patch(np.array([10.0, 6, 3, 2]))])
        gaps = spool.get_gaps("time")[["time_min", "time_max"]].to_numpy().tolist()
        loaded = dc.spool([*spool]).get_gaps("time")[["time_min", "time_max"]]
        assert gaps == loaded.to_numpy().tolist() == [[7, 10]]
        # and a selection of them reads which way what it keeps runs
        trimmed = joined.select(time=(6.5, 11))
        self._check_same(trimmed, _patch(np.array([11.0, 6, 3, 2])))

    @pytest.mark.parametrize(
        "first, selection",
        [
            ([0.0, 2, np.nan, 3, 7], {"time": (0, 16)}),  # drops the NaN label
            ([7.0, 0, 2, 3, 6], {"time": (1, 5), "samples": True}),
        ],
    )
    def test_concatenated_selection_in_order(self, make, first, selection):
        """A concatenation of a selection putting labels in order states so."""
        spool = make(np.array(first), np.array([10.0, 11, 15, 16]))
        joined = spool.select(**selection).concatenate(time=None)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DASCoreWarning)  # labels are read
            self._check_same(joined, _patch(np.array([10.0, 6, 3, 2])))
            gaps = [x.get_gaps("time") for x in (joined, dc.spool([*joined]))]
        pd.testing.assert_frame_equal(*gaps)
        assert len(gaps[0]) == 1

    def test_overlapping_grids_concatenated_read_no_file(self, tmp_path):
        """Concatenating overlapping grids plans and reports from the index."""
        patches = [_patch(np.arange(10.0)), _patch(np.arange(5.0, 15))]
        spool = TestSteplessWindows._spool("directory", tmp_path, *patches)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DASCoreWarning)  # labels out of order
            joined = spool.concatenate(time=None)
        for path in tmp_path.glob("*.h5"):
            path.unlink()  # so any read fails
        assert len(joined.chunk_plan(time=None).outputs) == 1
        assert len(joined.get_coverage("time")) == 1
        assert joined.get_gaps("time").empty


class TestPlanRecords:
    """chunk_plan says why each output starts, and what the fit did."""

    def test_reasons(self):
        """Pieces record how they start or join."""
        spool = dc.spool([_at(0), _at(10), _at(30), _at(40.3)])
        members = spool.chunk_plan(time=None, tolerance=1.5).members
        assert members["reason"].tolist() == ["stretch", "seam", "gap", "tolerance"]
        windowed = spool.chunk_plan(time=5 * STEP).members
        assert "window" in set(windowed["reason"])

    def test_slice_positions_of_any_integer_width(self):
        """A slice named by 32-bit positions labels as one of Python ints does."""
        origin, num, den = 1_577_836_800_000_000_000, 3_600_008_850_000, 3_599_999
        spec = (origin, num, den, 3_600_000, 0)
        narrow = stretch_coordinate((*spec, np.int32(5), np.int32(3), "datetime64[ns]"))
        assert narrow == stretch_coordinate((*spec, 5, 3, "datetime64[ns]"))

    def test_diagnostics_never_reach_patches(self):
        """The diagnostic columns are not attributes of what chunk yields."""
        spool = dc.spool([_at(0), _at(10)])
        patch = spool.chunk(time=None)[0]
        assert not {"reason", "shift", "dropped"} & set(patch.attrs.model_dump())
        rechunked = spool.chunk(time=None).chunk(time=None)
        assert len(rechunked) == 1


class TestSnapCoordsDeprecated:
    """chunk always fits one grid per stretch; snap_coords is ignored."""

    @pytest.mark.parametrize("value", [True, False])
    def test_changes_nothing(self, value):
        """Either value warns and gives the default, on files old snaps moved."""
        spool = dc.spool([_at(i * 10 + 0.15 * i) for i in range(3)])
        with pytest.warns(DeprecationWarning, match="snap_coords"):
            spool.chunk_plan(time=None, snap_coords=value)
        with pytest.warns(DeprecationWarning, match="snap_coords"):
            given = spool.chunk(time=None, snap_coords=value)
        assert list(given) == list(spool.chunk(time=None))

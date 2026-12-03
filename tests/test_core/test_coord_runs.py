"""Tests for runs against a declared step, segments, and one gap verdict."""

from __future__ import annotations

import copy
import pickle
import warnings
from fractions import Fraction

import h5py
import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

import dascore as dc
from dascore.core.coords import (
    BaseNumericCoord,
    CoordSummary,
    Grid,
    Labels,
    NumericCoord,
    concat_coords,
    get_coord,
)
from dascore.exceptions import CoordError, ParameterError
from dascore.io.dasdae import DASDAEV2
from dascore.io.dasdae.utils import _read_stored_coord
from dascore.units import get_quantity
from dascore.utils.gaps import GapTolerance, RunRecord, get_gap_edges
from dascore.warnings import DASCoreWarning
from tests.conftest import segment_layout

PRESENT = [1, 3, 4, 10, 11, 12]
T0 = np.datetime64("2020-01-01T00:00:00")
MS = np.timedelta64(1, "ms")


def _is_stored(coord):
    """Whether the coordinate holds its labels as one stored run."""
    return coord.runs_count == 1 and not coord.evenly_sampled


@pytest.fixture(scope="module")
def design_case():
    """Six labels on a step-1 grid with six missing: three segments."""
    return get_coord(data=PRESENT, step=1)


class TestDeclaredStep:
    """A step on array data declares the grid the values sit on."""

    def test_runs_of_the_step(self, design_case):
        """Consecutive positions become ranges, singletons included."""
        assert design_case.runs_count == 3
        assert all(x.evenly_sampled for x in design_case.segments)
        assert [len(x) for x in design_case.segments] == [1, 2, 3]
        # segments share no grid, so only each states the step
        assert design_case.step is None
        assert [x.step for x in design_case.segments] == [1, 1, 1]
        np.testing.assert_array_equal(design_case.values, PRESENT)

    def test_no_step_makes_no_claim(self):
        """Without a step the same values are one monotonic array."""
        coord = get_coord(data=PRESENT)
        assert _is_stored(coord) and coord.sorted
        assert coord.step is None

    def test_non_monotonic_with_step_raises(self):
        """A grid claim needs an order to hold it against."""
        with pytest.raises(CoordError, match="monotonic"):
            get_coord(data=[3, 1, 2], step=1)

    def test_fractional_step_on_values_raises(self):
        """Labels on a fractional grid do not state it; only a range can."""
        values = get_coord(start=T0, step=(1, 1024), shape=(8,)).values
        with pytest.raises(CoordError, match="fractional step"):
            get_coord(data=values, step=(1, 1024))

    def test_full_grid_is_a_range(self):
        """Values filling their grid come back as the range they are."""
        coord = get_coord(data=np.arange(10) * 0.1, step=0.1)
        assert coord.evenly_sampled
        assert coord.step == 0.1

    def test_float_grid(self):
        """Floats sit on a grid within a small tolerance of the step."""
        coord = get_coord(data=[0.0, 0.1, 0.2, 0.5, 0.6], step=0.1)
        assert coord.runs_count == 2 and coord.step is None
        assert [len(x) for x in coord.segments] == [3, 2]

    @pytest.mark.parametrize("step", [1, -1])
    def test_descending_values(self, step):
        """Descending values keep their order; the step's sign follows them."""
        coord = get_coord(data=PRESENT[::-1], step=step)
        assert coord.reverse_sorted
        assert {x.step for x in coord.segments} == {-1}
        np.testing.assert_array_equal(coord.values, PRESENT[::-1])

    def test_time_grid(self):
        """A time coordinate declares a timedelta step."""
        labels = T0 + np.array([0, 4, 8, 20, 24]) * MS
        coord = get_coord(data=labels, step=4 * MS)
        assert coord.runs_count == 2
        assert [x.step for x in coord.segments] == [4 * MS, 4 * MS]

    def test_two_values(self):
        """Two values apart by more than a step are two runs."""
        coord = get_coord(data=[0, 5], step=1)
        assert coord.runs_count == 2 and coord.step is None

    def test_dense_holes_are_segments(self):
        """Up to max_index_runs, each stretch is a segment on the step."""
        dense = np.arange(3000)[np.arange(3000) % 3 != 2]
        with dc.config_context(max_index_runs=1_000):
            coord = get_coord(data=dense, step=1)
        assert coord.runs_count == 1000 and coord.step is None
        assert {x.step for x in coord.segments} == {1}
        assert {len(x) for x in coord.segments} == {2}
        np.testing.assert_array_equal(coord.values, dense)
        in_feet = coord.set_units("m").convert_units("ft")
        assert in_feet.segments[0].step == pytest.approx(1 / 0.3048)

    @pytest.mark.parametrize(
        "labels",
        [
            np.arange(1200, dtype=np.int64),
            np.arange(1200) * 0.1,
            T0.astype("M8[s]") + np.arange(1200, dtype=np.int64).astype("m8[s]"),
            np.arange(1200, dtype=np.int64).astype("m8[ms]"),
        ],
    )
    def test_past_the_limit_is_one_list(self, labels):
        """Past max_index_runs stretches, a stated step leaves one list, warning."""
        kept = labels[np.arange(1200) % 4 != 3]  # 300 stretches of 3
        step = labels[1] - labels[0]
        with pytest.warns(DASCoreWarning, match="300 segments.*max_index_runs"):
            coord = get_coord(data=kept, step=step)
        assert coord.runs_count == 1 and coord.step is None
        np.testing.assert_array_equal(coord.values, kept)

    def test_integers_on_a_fractional_step_are_one_list(self):
        """Integer labels on a non-integer stated step stay one int64 list."""
        coord = get_coord(data=np.array([0, 1, 3], dtype=np.int64), step=0.5)
        assert coord.runs_count == 1 and coord.step is None
        assert coord.dtype == np.int64

    @pytest.mark.parametrize("count", [1, 255, 256])
    def test_at_or_under_the_limit_is_silent(self, count):
        """Up to max_index_runs stretches a stated step makes segments, silently."""
        kept = np.arange(4 * count, dtype=np.int64)
        kept = kept[np.arange(4 * count) % 4 != 3]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert get_coord(data=kept, step=1).runs_count == count

    def test_stored_labels_state_no_step(self):
        """A step stated beside stored labels is no claim; labels state none."""
        coord = get_coord(runs=(np.array([0, 2, 5]),), step=1)
        assert _is_stored(coord) and coord.step is None
        assert not coord.evenly_sampled

    def test_range_values_update_drops_the_step(self):
        """New values on a range state their own grid, not the range's."""
        rolled = np.roll(get_coord(start=0, stop=6, step=1).values, 2)
        coord = get_coord(start=0, stop=6, step=1).update(values=rolled)
        assert coord.step is None

    def test_summary_states_step_and_holes(self, design_case):
        """A summary states the step and its holes, and rebuilds no range."""
        summary = design_case.to_summary()
        assert summary.step is None and summary.run_count == 3
        assert not summary.is_range_like
        with dc.config_context(max_index_runs=1_000):
            array = get_coord(data=np.arange(3000)[np.arange(3000) % 3 != 2], step=1)
        summary = array.to_summary()
        assert summary.step is None and summary.run_count == 1000
        assert summary.runs is None  # past max_index_runs
        with pytest.raises(CoordError, match="not evenly sampled"):
            summary.to_coord()


class TestLongExactGrid:
    """An exact grid whose count times numerator passes int64 still labels."""

    @pytest.mark.parametrize("sign", [1, -1])
    def test_labels_index_and_slice(self, sign):
        """Labels match Python ints; index_of and slices agree with them."""
        count, num, den, phase = 10**7, sign * (10**12 + 7), 10**6, 999_999
        origin = 0 if sign > 0 else 2 * 10**13
        assert abs(count * num) >= 2**63 > count * den
        grid = Grid(origin, num, den, count, phase=phase)
        index = [0, count // 2 + 1, count - 1]
        expected = [origin + (phase + i * num) // den for i in index]
        assert grid.labels(np.array(index, dtype=np.int64), "i8").tolist() == expected
        assert [int(grid.index_of(x, True)) for x in expected] == index
        piece = grid.sliced(index[1], 1, count - index[1])
        assert piece.labels([0, count - index[1] - 1], "i8").tolist() == expected[1:]
        coord = get_coord(runs=(grid,), dtype="int64")
        assert int(coord.values[-1]) == expected[-1]


class TestFusion:
    """Array segments fuse only when nothing says they should not."""

    def test_undeclared_arrays_fuse(self):
        """Arrays without a step carry no expectation and claim no grid."""
        left = NumericCoord.from_labels(np.array([0.0, 1.0, 2.5]))
        right = NumericCoord.from_labels(np.array([9.0, 9.7, 11.0]))
        coord = concat_coords(left, right)
        assert coord.sorted and not coord.evenly_sampled
        assert coord.step is None

    def test_declared_arrays_fuse_across_one_step(self):
        """Arrays on one grid are placed on it, as segments where they skip."""
        left = get_coord(data=[0, 2, 3], step=1)
        right = get_coord(data=[4, 7, 9], step=1)
        coord = concat_coords(left, right)
        assert [len(x) for x in coord.segments] == [1, 3, 1, 1]
        assert {x.step for x in coord.segments} == {1}

    def test_declared_arrays_keep_a_gap(self):
        """A seam wider than a step stays a seam."""
        left = get_coord(data=[0, 2, 3], step=1)
        right = get_coord(data=[6, 9, 11], step=1)
        coord = concat_coords(left, right)
        assert coord.runs_count > 1
        assert coord.step is None

    def test_one_declared_one_not_keeps_the_seam(self):
        """An expectation on one side is not shared by the other."""
        left = get_coord(data=[0.0, 2.0, 3.0], step=1.0)
        right = NumericCoord.from_labels(np.array([4.0, 7.5, 9.0]))
        assert concat_coords(left, right).runs_count > 1


class TestFractionalGaps:
    """Gap consumers retain the cadence and phase of fractional grids."""

    @pytest.fixture(params=[1024, 3000])
    def full(self, request):
        """A fractional grid whose rounded labels alternate spacings."""
        return get_coord(start=T0, step=Fraction(1, request.param), shape=(30,))

    @pytest.mark.parametrize("reverse", [False, True])
    def test_missing_labels(self, full, reverse):
        """Holes are slices of the original grid, including after reversal."""
        if reverse:
            full = full[::-1]
        coord = concat_coords(full[2:7], full[11:18], full[22:])
        # each segment keeps the grid's cadence and phase; none is shared
        assert coord.step_exact is None
        assert {x.step_exact for x in coord.segments} == {full.step_exact}
        expected = np.concatenate(
            [full.values[2:7], full.values[11:18], full.values[22:]]
        )
        np.testing.assert_array_equal(coord.values, expected)

    def test_one_verdict(self, full):
        """A one-sample hole meets a two-step spacing limit everywhere."""
        coord = concat_coords(full[:5], full[6:])
        assert coord.get_discontinuities("gaps", tolerance=float(full.step_exact)).empty
        assert coord.get_discontinuities("gaps", pd.Timedelta(milliseconds=1)).empty
        assert coord.get_discontinuities("gaps", GapTolerance.samples(2)).empty
        assert len(coord.get_discontinuities("gaps", GapTolerance.samples(1.5))) == 1
        assert not get_gap_edges(coord, GapTolerance.samples(2))[1].any()
        assert get_gap_edges(coord, GapTolerance.samples(1.5))[1].sum() == 1

    @pytest.mark.wasm_skip
    @pytest.mark.parametrize("one_patch", [False, True])
    @pytest.mark.parametrize("selected", [False, True])
    def test_spool(self, full, one_patch, selected):
        """Indexed run seams and boundaries between patches agree."""
        coords = (full[:5], full[6:])
        if one_patch:
            coords = (concat_coords(*coords),)
        patches = [
            dc.Patch(data=np.ones(len(c)), coords={"time": c}, dims=("time",))
            for c in coords
        ]
        spool = dc.spool(patches)
        if selected:
            spool = spool.select(time=(full.values[2], full.values[-3]))
            full = full[2:-2]
        assert spool.get_gaps(tolerance=2).empty
        assert spool.get_gaps(tolerance=np.inf).empty
        # a GapTolerance's excess is past one step; a bare one is the width
        absolute = GapTolerance.absolute(float(full.step_exact))
        assert spool.get_gaps(tolerance=absolute).empty
        narrow = GapTolerance.absolute(float(0.5 * full.step_exact))
        assert len(spool.get_gaps(tolerance=narrow)) == 1
        width = float(2 * full.step_exact) * dc.get_quantity("s")
        assert spool.get_gaps(tolerance=width).empty
        assert len(spool.get_gaps(tolerance=1.5)) == 1
        assert len(spool.chunk(time=None, tolerance=1.5)) == 2
        out = spool.fill_gaps(time=1, samples=True)
        assert len(out) == 1
        np.testing.assert_array_equal(out[0].get_coord("time").values, full.values)
        assert np.flatnonzero(np.isnan(out[0].data)).tolist() == [3 if selected else 5]
        between = full.values[0] + np.array([10, 20], dtype="timedelta64[ns]")
        assert spool.select(time=tuple(between)).get_gaps().empty

    def test_allowance_is_bounded(self, full):
        """The rounding allowance is a few nanoseconds, not a looser tolerance."""
        tolerance, step = GapTolerance.samples(2), full.step
        assert not tolerance.is_gap(2 * step + np.timedelta64(4, "ns"), step)
        assert tolerance.is_gap(2 * step + np.timedelta64(5, "ns"), step)
        # a whole extra sample is never within the allowance
        step = np.timedelta64(10_000, "ns")
        assert GapTolerance.samples(10_000).is_gap(10_001 * step, step)
        # nor at steps of a few nanoseconds
        step = np.timedelta64(4, "ns")
        assert GapTolerance.samples(1.5).is_gap(2 * step, step)
        assert GapTolerance.samples(1.9).is_gap(2 * step, step)

    def test_new_keeps_labels(self, full):
        """Rebuilding a joined fractional coordinate keeps its labels."""
        coord = concat_coords(full[:5], full[6:])
        assert coord.new(dtype=coord.dtype) == coord
        rebuilt = coord.new(dtype=coord.dtype, units="s")
        np.testing.assert_array_equal(rebuilt.values, coord.values)

    def test_elapsed_time_edges(self):
        """Elapsed-time seams get the same verdict as the coordinate report."""
        full = get_coord(
            start=np.timedelta64(0, "ns"), step=Fraction(1, 3000), shape=(30,)
        )
        coord = concat_coords(full[:5], full[6:])
        assert coord.get_discontinuities("gaps", GapTolerance.samples(2)).empty
        assert not get_gap_edges(coord, GapTolerance.samples(2))[1].any()

    def test_off_lattice_runs(self):
        """Runs whose origins fall between each other's positions share no grid."""
        full = get_coord(start=100, step=Fraction(10, 3), shape=(5,), dtype="int64")
        other = get_coord(start=121, step=Fraction(10, 3), shape=(5,), dtype="int64")
        assert concat_coords(full, other).step_exact is None

    def test_index_round_trip(self, tmp_path):
        """A reopened file index retains fractional run phases after selection."""
        full = get_coord(start=T0, step=Fraction(1, 3000), shape=(30,))
        coord = concat_coords(full[:8], full[9:])
        patch = dc.Patch(
            data=np.ones(len(coord)), coords={"time": coord}, dims=("time",)
        )
        dc.write(patch, tmp_path / "gapped.h5", "dasdae")
        dc.spool(tmp_path).update()
        spool = dc.spool(tmp_path).select(time=(full.values[2], full.values[-3]))
        assert spool.get_gaps(tolerance=2).empty
        assert len(spool.get_gaps(tolerance=1.5)) == 1
        assert len(spool.chunk(time=None, tolerance=1.5)) == 2

    @pytest.mark.parametrize("rate", [1024, 3000])
    def test_independent_files(self, rate):
        """Files whose start times were rounded apart still meet a tolerance."""
        patches, position = [], 0
        for dropped in (0, 1, 0, 2, 0):
            start = T0 + np.timedelta64(round(position * 10**9 / rate), "ns")
            coord = get_coord(start=start, step=Fraction(1, rate), shape=(50,))
            patches.append(
                dc.Patch(data=np.ones(50), coords={"time": coord}, dims=("time",))
            )
            position += 50 + dropped
        spool = dc.spool(patches)
        found = [len(spool.get_gaps(tolerance=x)) for x in (1.5, 2, 3)]
        assert found == [2, 1, 0]
        filled = [spool.fill_gaps(time=x, samples=True) for x in (1, 2)]
        assert [len(x) for x in filled] == [2, 1]

    @pytest.mark.parametrize("step", [Fraction(10, 3), -3])
    def test_integer_grid(self, step):
        """Fractional grids of integer labels also retain their exact holes."""
        full = get_coord(start=100, step=step, shape=(30,), dtype="int64")
        coord = concat_coords(full[:5], full[9:])
        assert [x.step_exact for x in coord.segments] == [full.step_exact] * 2
        np.testing.assert_array_equal(coord.values[5:], full.values[9:])


class TestDiscontinuities:
    """One frame builder and one predicate for every representation."""

    def test_array_seams_against_declared_step(self):
        """Every seam between segments of the declared step is a discontinuity."""
        coord = get_coord(data=[0, 1, 5, 6, 9], step=1)
        seams = coord.get_discontinuities()
        assert seams["index"].tolist() == [2, 4]
        assert seams["excess"].tolist() == [3, 2]
        assert coord.get_discontinuities("gaps", tolerance=2)["index"].tolist() == [2]

    def test_array_seams_against_median(self):
        """Without a step the median spacing is the expectation."""
        coord = NumericCoord.from_labels(np.array([0.0, 1.0, 2.0, 5.0, 6.0]))
        gaps = coord.get_discontinuities("gaps", tolerance=0.5)
        assert gaps["index"].tolist() == [3]
        assert coord.get_discontinuities("gaps", tolerance=3)["index"].tolist() == []

    def test_count_tolerance(self, design_case):
        """A sample count measures the spacing in steps."""
        gaps = design_case.get_discontinuities("gaps", GapTolerance.samples(1.5))
        assert gaps["index"].tolist() == [1, 3]
        wide = design_case.get_discontinuities("gaps", GapTolerance.samples(3))
        assert wide["index"].tolist() == [3]

    def test_quantity_tolerance(self):
        """A quantity converts to the coordinate's units as an excess."""
        coord = get_coord(data=[0.0, 1.0, 2.0, 4.5, 5.5], step=None, units="m")
        assert _is_stored(coord)
        gaps = coord.get_discontinuities("gaps", get_quantity("100 cm"))
        assert gaps["index"].tolist() == [3]
        assert not len(coord.get_discontinuities("gaps", get_quantity("2 m")))

    def test_single_value_array(self):
        """One value has no spacing to judge."""
        assert NumericCoord.from_labels(np.array([3.0])).get_discontinuities().empty

    def test_negative_tolerance_raises(self, design_case):
        """A negative excess cannot be met."""
        with pytest.raises(ParameterError, match="negative"):
            design_case.get_discontinuities("gaps", tolerance=-1)


class TestOneVerdict:
    """Coordinate, chunk, and waterfall agree on one (spacing, step, tolerance)."""

    @pytest.fixture(scope="class")
    def patches(self):
        """Three patches: the first two 1.4 steps apart, the third 1.6 steps on."""
        base = dc.get_example_patch()
        time = base.get_coord("time")
        step = time.step
        second = base.update_coords(time_min=time.max() + 1.4 * step)
        third = second.update_coords(
            time_min=second.get_coord("time").max() + 1.6 * step
        )
        return base, second, third

    def test_chunk_and_coordinate_agree(self, patches):
        """A tolerance of 1.5 splits at 1.6 steps and merges 1.4."""
        # by default both seams are wider than max_shift allows
        assert len(dc.spool(patches).chunk(time=None)) == 3
        merged = dc.spool(patches).chunk(time=None, tolerance=1.5)
        assert len(merged) == 2
        values = np.concatenate([p.get_coord("time").values for p in patches])
        coord = get_coord(data=values, snap=False)
        gaps = coord.get_discontinuities("gaps", GapTolerance.samples(1.5))
        assert len(gaps) == 1
        assert gaps["before"].iloc[0] == patches[1].get_coord("time").max()
        _, mask = get_gap_edges(coord, GapTolerance.samples(1.5))
        assert mask.sum() == 1
        assert np.flatnonzero(mask)[0] + 1 == gaps["index"].iloc[0]

    def test_absolute_tolerance_agrees(self, patches):
        """A chunk's seam width is a coordinate's excess plus one step."""
        step = patches[0].get_coord("time").step
        excess = 0.5 * step
        merged = dc.spool(patches).chunk(time=None, tolerance=step + excess)
        assert len(merged) == 2
        values = np.concatenate([p.get_coord("time").values for p in patches])
        coord = get_coord(data=values, snap=False)
        gaps = coord.get_discontinuities("gaps", excess)
        assert len(gaps) == 1


class TestReviewFindings:
    """Cases a review found the first cut got wrong."""

    def test_singleton_runs_keep_their_order(self):
        """Descending values whose runs are all singletons stay descending."""
        coord = get_coord(data=[9, 6, 3], step=1)
        np.testing.assert_array_equal(coord.values, [9, 6, 3])
        assert coord.reverse_sorted and coord.runs_count == 3

    def test_promotion_respects_the_declared_grid(self):
        """Even spacing on a finer declared grid is not a range of that spacing."""
        with dc.config_context(max_index_runs=1_000):
            coord = get_coord(data=np.arange(0, 2000, 2), step=1)
        assert coord.runs_count == 1000 and {x.step for x in coord.segments} == {1}
        assert segment_layout(concat_coords(coord)) == segment_layout(coord)

    def test_gapped_runs_are_not_evenly_sampled(self, design_case):
        """A step on runs does not admit them where even sampling is required."""
        patch = dc.get_example_patch().select(distance=(0, 6), samples=True)
        patch = patch.update_coords(distance=design_case)
        with pytest.raises(CoordError, match="not evenly sampled"):
            patch.get_coord("distance", require_evenly_sampled=True)
        with pytest.raises(CoordError, match=r"segment.*fill_gaps"):
            patch.update_attrs(data_type="velocity").velocity_to_strain_rate_edgeless()

    def test_stepless_segments_name_snap_coords(self):
        """Segments stating no step are refused naming snap_coords, not fill_gaps."""
        first = NumericCoord.from_labels(np.array([0.0, 1.1, 1.9]))
        time = concat_coords(first, NumericCoord.from_labels(first.values + 3))
        patch = dc.Patch(data=np.zeros(6), coords={"time": time}, dims=("time",))
        match = r"2 segments\. Use Patch\.snap_coords.*Patch\.split_gaps"
        with pytest.raises(CoordError, match=match) as error:
            patch.taper(time=0.1)
        assert "fill_gaps" not in str(error.value)

    def test_one_list_names_only_snap_coords(self):
        """One list of labels has no gaps to fill, so only snap_coords is named."""
        time = NumericCoord.from_labels(np.array([0.0, 1.1, 1.9, 3.0]))
        patch = dc.Patch(data=np.zeros(4), coords={"time": time}, dims=("time",))
        match = r"no step\. Use Patch\.snap_coords"
        with pytest.raises(CoordError, match=match) as error:
            patch.pass_filter(time=(None, 0.1))
        assert "fill_gaps" not in str(error.value)

    def test_median_spacing_ignores_orientation(self):
        """Either orientation of the same labels reports the same gap."""
        tolerance = GapTolerance.samples(1.2)
        up = NumericCoord.from_labels(np.array([0.0, 1.0, 4.0]))
        down = NumericCoord.from_labels(np.array([4.0, 1.0, 0.0]))
        assert len(up.get_discontinuities("gaps", tolerance)) == 1
        assert len(down.get_discontinuities("gaps", tolerance)) == 1

    def test_declared_step_converts_as_a_difference(self):
        """An affine unit's offset does not reach the step."""
        coord = get_coord(data=[0.0, 2.0, 3.0], step=1, units="degC")
        converted = coord.convert_units("degF")
        steps = [x.step for x in converted.segments]
        assert steps == pytest.approx([1.8, 1.8])

    def test_bare_absolute_excess_in_chunk(self):
        """An excess stated as a bare number is in the coordinate's units."""
        first = dc.get_example_patch()
        first = first.update_coords(distance=first.get_coord("distance").values * 1.0)
        dist = first.get_coord("distance")
        second = first.update_coords(distance_min=dist.max() + 2.4 * dist.step)
        spool = dc.spool([first, second])
        # the later patch lands one position past the gap, as on a patch
        assert len(spool.fill_gaps(distance=1)) == 1
        assert len(spool.fill_gaps(distance=0.5)) == 2

    @pytest.fixture()
    def dense_patch(self):
        """A patch whose distance is a thousand segments of two samples."""
        with dc.config_context(max_index_runs=1_000):
            dense = get_coord(data=np.arange(3000)[np.arange(3000) % 3 != 2], step=1)
        assert dense.runs_count == 1000
        time = dc.get_example_patch().get_coord("time")[:3]
        coords = {"distance": dense, "time": time}
        data = np.zeros((len(dense), 3))
        return dc.Patch(data=data, coords=coords, dims=("distance", "time"))

    def test_dasdae_round_trip(self, tmp_path, dense_patch):
        """Version 2 writes a coordinate of many segments whole, its runs intact."""
        path = dc.write(dense_patch, tmp_path / "out.h5", "dasdae")
        (meta,) = DASDAEV2().get_metadata(path, snap=False)
        assert meta.get_coord("distance") == dense_patch.get_coord("distance")

    def test_dasdae_v1_refuses_holes(self, tmp_path, dense_patch):
        """Version 1 stores no step beside labels, so it refuses holes."""
        with pytest.raises(CoordError, match="split_gaps"):
            dc.write(dense_patch, tmp_path / "out.h5", "dasdae", file_version="1")

    def test_offset_grids_share_no_step(self):
        """Runs of one step on grids half a step apart declare no common grid."""
        coord = concat_coords(
            get_coord(start=0.0, stop=3.0, step=1.0),
            get_coord(start=5.5, stop=8.5, step=1.0),
        )
        assert coord.step is None
        left = get_coord(data=[0.0, 2.0, 3.0], step=1.0)
        right = get_coord(data=[4.5, 7.5, 9.5], step=1.0)
        assert concat_coords(left, right).runs_count > 1

    def test_bare_absolute_excess_on_time(self):
        """A bare excess on a time dimension is seconds, as coordinates read it."""
        first = dc.get_example_patch()
        time = first.get_coord("time")
        second = first.update_coords(time_min=time.max() + 2.4 * time.step)
        spool = dc.spool([first, second])
        wide = float(2 * time.step / np.timedelta64(1, "s"))
        assert len(spool.fill_gaps(time=wide)) == 1
        narrow = float(time.step / np.timedelta64(1, "s")) / 2
        assert len(spool.fill_gaps(time=narrow)) == 2

    def test_seam_after_an_undeclared_singleton(self):
        """A seam whose run states no spacing reports no excess and no gap."""
        one = NumericCoord.from_labels(np.array([T0]))
        runs = get_coord(start=T0 + 5 * MS, step=MS, shape=(3,))
        later = get_coord(start=T0 + 20 * MS, step=MS, shape=(3,))
        coord = concat_coords(one, runs, later)
        seams = coord.get_discontinuities()
        assert len(seams) == 2 and pd.isnull(seams["excess"].iloc[0])
        assert coord.get_discontinuities("gaps")["index"].tolist() == [4]

    def test_seam_after_stored_labels_uses_their_last_spacing(self):
        """Stored labels expect their last spacing across a seam."""
        first = NumericCoord.from_labels(np.array([0, 2, 3]))
        second = NumericCoord.from_labels(np.array([6, 8]))
        seams = concat_coords(first, second).get_discontinuities()
        assert seams["excess"].tolist() == [2]

    def test_waterfall_paints_gaps_by_declared_step(self):
        """The mesh opens a band wherever the declared step says a sample is missing."""
        pytest.importorskip("matplotlib")
        base = dc.get_example_patch().select(distance=(0, 4), samples=True)
        distance = get_coord(data=[0, 3, 6, 7], step=1)
        patch = base.update_coords(distance=distance)
        ax = patch.viz.waterfall(gap_color="white", cbar=False)
        array = ax.collections[0].get_array()
        # two three-wide spacings against a step of one: two bands
        assert array.shape[0] == patch.shape[0] + 2
        undeclared = base.update_coords(distance=np.array([0, 3, 6, 7]))
        ax = undeclared.viz.waterfall(gap_color="white", cbar=False)
        # the median spacing (3) sees no gap at all
        assert ax.collections[0].get_array().shape[0] == patch.shape[0]


class TestLegacySnapStep:
    """The DASDAE version 1 snap path and a stored nominal step."""

    def test_single_sample_takes_the_step(self, tmp_path):
        """One value cannot state its spacing, so the stored step is used."""
        with h5py.File(tmp_path / "legacy.h5", "w") as h5:
            h5.create_dataset("_coord_x", data=np.array([5.0]))
            h5.create_dataset("_coord_y", data=np.array([0.0, 1.0, 2.05]))
            single = _read_stored_coord(h5["_coord_x"], "x", {"x_step": 2.0})
            jittered = _read_stored_coord(h5["_coord_y"], "y", {"y_step": 1.0})
        assert single.evenly_sampled and single.step == 2.0
        # longer values are read as they are; the nominal step is not a
        # claim they must meet, and labels state none
        assert jittered.step is None and not jittered.evenly_sampled
        np.testing.assert_array_equal(jittered.values, [0.0, 1.0, 2.05])


class TestReviewRoundTwo:
    """Cases the PR review found."""

    @pytest.mark.parametrize("bad", [0, 0.0, np.inf])
    def test_zero_or_non_finite_step_rejected(self, bad):
        """A step which spans nothing is no grid; NaN declares none at all."""
        with pytest.raises(CoordError, match="finite non-zero"):
            get_coord(data=[0, 1, 2], step=bad)
        assert get_coord(data=[0, 1, 5], step=np.nan).step is None

    def test_whole_fraction_is_seconds_for_time(self):
        """A whole fraction on time values means seconds, as a range reads it."""
        second = np.timedelta64(1, "s")
        labels = T0 + np.array([0, 1, 2, 5]) * second
        coord = get_coord(data=labels, step=(1, 1))
        assert [x.step for x in coord.segments] == [second, second]
        off = T0 + np.array([0, 1]) * np.timedelta64(1, "ns")
        assert get_coord(data=off, step=(1, 1)).step is None

    def test_unsigned_values_descending(self):
        """Unsigned spacings do not wrap when the values descend."""
        values = np.array([9, 6, 5, 1], dtype=np.uint8)
        coord = get_coord(data=values, step=1)
        assert [len(x) for x in coord.segments] == [1, 2, 1]
        plain = NumericCoord.from_labels(values)
        seams = plain.get_discontinuities()
        assert seams["delta"].tolist() == [-1, -4]

    def test_segmented_strided_index_widens_the_step(self, design_case):
        """A strided selection states the widened grid, or none it leaves."""
        assert design_case[::2].step is None
        assert [x.step for x in design_case[::-1].segments] == [-1, -1, -1]
        assert design_case[[3, 0, 1]].step is None

    def test_segments_with_a_contradicting_step_raise(self, design_case):
        """A step passed beside segments must agree with them."""
        with pytest.raises(CoordError, match="contradicts"):
            get_coord(segments=design_case.segments, step=2)
        assert get_coord(segments=design_case.segments, step=1) == design_case

    def test_new_values_with_an_explicit_step(self):
        """New values with a step declare that grid, not an inferred one."""
        coord = get_coord(start=0, stop=5, step=1).new(
            values=np.array([0, 2, 4]), step=1
        )
        assert coord.runs_count == 3 and {x.step for x in coord.segments} == {1}

    def test_exporters_refuse_runs(self, design_case):
        """Formats holding one contiguous trace refuse a coordinate with holes."""
        pytest.importorskip("obspy")
        patch = dc.get_example_patch().select(time=(0, 6), samples=True)
        time = get_coord(data=T0 + np.array(PRESENT) * MS, step=MS)
        patch = patch.update_coords(time=time)
        with pytest.raises(CoordError, match="not evenly sampled"):
            patch.io.to_obspy()

    def test_prebuilt_tolerances_are_validated(self):
        """The constructors hold the same rules as from_user."""
        for bad in (GapTolerance.samples, GapTolerance.absolute):
            with pytest.raises(ParameterError):
                bad(-1)
            with pytest.raises(ParameterError):
                bad(np.nan)
        with pytest.raises(ParameterError):
            GapTolerance.absolute(np.inf)
        assert GapTolerance.samples(np.inf).count == np.inf

    def test_dasdae_keeps_declared_steps_on_array_segments(self, tmp_path):
        """Segments placed by a declared step are written whole, keeping it."""
        left = get_coord(data=[0.0, 2.0, 3.0], step=1.0)
        right = get_coord(data=[6.0, 9.0, 11.0], step=1.0)
        coord = concat_coords(left, right)
        base = dc.get_example_patch().select(distance=(0, 6), samples=True)
        patch = base.update_coords(distance=coord)
        (back,) = dc.read(dc.write(patch, tmp_path / "seg.h5", "dasdae"))
        out = back.get_coord("distance")
        assert out == coord and segment_layout(out) == segment_layout(coord)
        assert {x.step for x in out.segments} == {1.0}

    def test_singleton_edges_use_the_declared_step(self, recwarn):
        """A single value with a step gets a cell of that width, without a warning."""
        edges, _ = get_gap_edges(get_coord(data=[10], step=5))
        np.testing.assert_allclose(edges, [7.5, 12.5])
        second = np.timedelta64(1, "s")
        edges, _ = get_gap_edges(get_coord(data=[T0], step=second))
        half = np.timedelta64(500, "ms")
        expected = np.array([T0 - half, T0 + half], dtype="datetime64[ns]")
        np.testing.assert_array_equal(edges, expected)
        assert not [w for w in recwarn if "Singleton" in str(w.message)]


class TestReviewRoundThree:
    """Cases the third review round found."""

    def test_uneven_block_keeps_its_labels(self):
        """Spacings that differ beyond float rounding do not become one grid."""
        values = np.array([0, 1, 2, 4, 6])
        assert np.array_equal(get_coord(data=values, snap=False).values, values)
        floats = np.array([0.0, 0.1, 0.2])  # spacings differing by rounding
        coord = get_coord(data=floats, snap=False)
        assert coord.evenly_sampled and coord.step == 0.1
        ulps = 8 * np.spacing(floats.max())
        np.testing.assert_allclose(coord.values, floats, rtol=0, atol=ulps)

    def test_full_slice_keeps_the_declared_step(self):
        """Slicing everything changes nothing, runs and step included."""
        coord = concat_coords(
            get_coord(data=[0, 2, 4], step=1),
            get_coord(data=[6, 8, 10], step=1),
        )
        out = coord[:]
        assert out == coord and out.runs == coord.runs

    def test_integer_index_of_nd_labels(self):
        """An integer index of an N-D coordinate returns a coordinate."""
        coord = get_coord(data=np.arange(12).reshape(3, 4), units="m")
        row = coord[0]
        assert isinstance(row, BaseNumericCoord)
        assert row == coord[0, :]
        assert np.array_equal(row.values, np.arange(4))

    def test_new_shape_extends_the_grid(self):
        """A new length keeps the step rather than re-deriving one."""
        coord = get_coord(start=0, step=1, shape=(5,))
        out = coord.new(shape=(10,))
        assert out.step == 1
        assert np.array_equal(out.values, np.arange(10))

    def test_strided_multi_run_fractional_grids(self):
        """A stride across fractional grids gives what numpy indexing gives."""
        coord = concat_coords(
            get_coord(start=0, step=Fraction(3, 2), shape=(5,)),
            get_coord(start=10, step=Fraction(3, 2), shape=(5,)),
        )
        values = coord.values
        for stride in (2, 3, -3):
            assert np.array_equal(coord[::stride].values, values[::stride])

    def test_labels_copy_a_read_only_view(self):
        """A read-only view cannot change the labels under their stored id."""
        base = np.array([1.0, 2.0, 3.0])
        view = base[:]
        view.flags.writeable = False
        coord = NumericCoord.from_labels(view)
        before = coord.data_id
        base[0] = 99.0
        assert coord.values[0] == 1.0 and coord.data_id == before

    def test_unsorted_run_is_not_sorted(self):
        """A coordinate never assumes its runs ascend."""
        coord = NumericCoord(
            runs=(np.array([3.0, 1.0, 2.0]), Grid(10.0, 1.0, 0, 4)),
            dtype="float64",
        )
        assert not coord.sorted and not coord.reverse_sorted
        assert len(coord.select((1.0, 2.0))[0]) == 2

    def test_empty_runs_are_dropped(self):
        """An empty run states nothing, so it is not kept."""
        coord = NumericCoord(
            runs=(np.array([], dtype="float64"), Grid(10.0, 1.0, 0, 4)),
            dtype="float64",
        )
        assert coord.runs_count == 1 and coord.sorted

    def test_descending_single_sample_segments(self, tmp_path):
        """Descending segments of one sample are written whole, with their data."""
        coord = get_coord(data=np.array([9, 7, 4]), step=1)
        base = dc.get_example_patch().select(distance=(0, 3), samples=True)
        patch = base.update_coords(distance=coord)
        (back,) = dc.read(dc.write(patch, tmp_path / "down.h5", "dasdae"))
        out = back.get_coord("distance")
        assert segment_layout(out) == segment_layout(coord)
        assert np.array_equal(out.values, coord.values)
        assert np.array_equal(back.data, patch.data)

    def test_unit_conversion_keeps_the_seam(self):
        """Converting units scales each run rather than re-reading the labels."""
        coord = concat_coords(
            get_coord(start=0.0, step=1.0, shape=(10,), units="m"),
            get_coord(start=10.0001, step=1.0, shape=(10,), units="m"),
        )
        out = coord.convert_units("cm")
        assert out.runs_count == coord.runs_count
        assert np.allclose(out.values, coord.values * 100, rtol=0, atol=1e-6)
        assert out.values[10] != out.values[9] + 100

    def test_a_trim_may_be_a_grid(self):
        """A trimmed run of stored labels is the grid it restates."""
        coord = NumericCoord.from_labels(np.array([0.0, 2.0, 4.0, 6.0, 9.0]))
        out = coord[0:3]
        assert out.evenly_sampled and out.step == 2.0

    def test_constant_labels_keep_their_count(self):
        """Labels which never change are not one sample repeated."""
        coord = get_coord(data=np.zeros(5, dtype="float32"), snap=False)
        assert len(coord[1:3]) == 2

    def test_unit_conversion_keeps_declared_holes(self):
        """A declared step's segments survive a change of units."""
        coord = concat_coords(
            get_coord(data=[0.0, 2.0, 4.0], step=1.0, units="m"),
            get_coord(data=[10.0, 12.0, 14.0], step=1.0, units="m"),
        )
        out = coord.convert_units("cm")
        assert out.runs_count == coord.runs_count
        np.testing.assert_allclose(out.values, coord.values * 100)

    def test_metadata_updates_do_not_materialize(self, monkeypatch):
        """A step or unit change on a huge grid stays arithmetic."""

        def _boom(self):
            raise AssertionError("the labels were materialized")

        monkeypatch.setattr(NumericCoord, "values", property(_boom))
        coord = get_coord(start=0, step=1, shape=(10**9,), units="m")
        assert coord.update_limits(step=2).step == 2
        assert get_quantity(coord.convert_units("cm").units) == get_quantity("cm")


class TestReviewRoundFour:
    """Findings from the fourth adversarial pass over the run model."""

    def test_a_shift_which_needs_floats_gets_them(self):
        """Labels moved half a step land off the integers they came from."""
        out = get_coord(data=[0, 2, 5]).update(min=0.5)
        assert out.dtype == np.dtype("float64")
        assert out.to_summary().min == 0.5 and out.to_summary().max == 5.5

    def test_repeated_labels_are_never_a_grid(self):
        """One label repeated is not one sample answering for every position."""
        coord = get_coord(data=[1, 1, 2], snap=False)[:2]
        assert np.array_equal(coord.select((1, 1))[0].values, [1, 1])

    def test_unordered_runs_look_every_label_up(self):
        """Runs which do not chain have no order for a sparse search."""
        coord = NumericCoord(
            runs=(np.array([0, 1, 2, 50, 4, 5]), Grid(60, 1, 1, 4)), dtype="int64"
        )
        patch = dc.Patch(data=np.arange(10.0), coords={"x": coord}, dims=("x",))
        assert patch.sel(x=50).data == 3

    def test_a_declared_step_does_not_move_labels(self):
        """A step says which grid the labels sit on, not that one restates them."""
        values = np.array([0.0, 1.0001, 2.0, 4.0])
        coord = get_coord(data=values, step=1.0, snap=False)
        assert coord.step is None
        np.testing.assert_array_equal(coord.values, values)

    def test_an_input_may_fill_another_gap(self):
        """Runs, not whole coordinates, are what may not overlap."""
        first = concat_coords(get_coord(data=[0, 1, 2]), get_coord(data=[6, 7, 8]))
        out = concat_coords(first, get_coord(data=[3, 4, 5]))
        np.testing.assert_array_equal(out.values, np.arange(9))


class TestReviewRoundFive:
    """Findings from the fifth adversarial pass over the run model."""

    @pytest.fixture
    def stored(self):
        """A coordinate holding three labels as one stored run."""
        return NumericCoord.from_labels(np.array([0.0, 2.0, 5.0]))

    def test_a_tampered_dump_cannot_join_its_original(self, stored):
        """One id may not name two different arrays of labels."""
        dump = stored.model_dump()
        key = stored.runs[0].id
        dump["sources"] = {key: np.array([10.0, 12.0, 15.0])}
        with pytest.raises(CoordError, match="Two different arrays"):
            concat_coords(stored, get_coord(**dump))

    def test_equal_arrays_under_one_id_still_join(self, stored):
        """The same labels reached twice are the same labels."""
        other = NumericCoord.from_labels(np.array([0.0, 2.0, 5.0]) + 10)
        out = concat_coords(stored, other)
        np.testing.assert_array_equal(out.values, [0, 2, 5, 10, 12, 15])

    @pytest.mark.parametrize("protocol", [2, 5])
    def test_pickled_sources_stay_sealed(self, stored, protocol):
        """Unpickling must not hand back a writable array under a kept id."""
        out = pickle.loads(pickle.dumps(stored, protocol=protocol))
        assert all(not x.flags.writeable for x in out.sources.values())

    @pytest.mark.parametrize(
        "copier", [copy.deepcopy, lambda x: x.model_copy(deep=True)]
    )
    def test_copied_sources_stay_sealed(self, stored, copier):
        """Deep copies must not hand back a writable array under a kept id."""
        assert all(not x.flags.writeable for x in copier(stored).sources.values())

    def test_a_window_may_not_overrun_its_source(self, stored):
        """A count larger than the stored array would lie about the shape."""
        key = stored.runs[0].id
        with pytest.raises(ValidationError, match="reads outside"):
            NumericCoord(
                runs=(Labels(key, 20),), sources=stored.sources, dtype="float64"
            )

    def test_a_window_may_not_start_before_its_source(self, stored):
        """A negative offset read backwards would quietly return everything."""
        key = stored.runs[0].id
        with pytest.raises(ValidationError, match="reads outside"):
            NumericCoord(
                runs=(Labels(key, 2, -1, -1),), sources=stored.sources, dtype="float64"
            )

    def test_a_reversed_window_is_still_valid(self, stored):
        """The whole array read backwards stays inside it."""
        np.testing.assert_array_equal(stored[::-1].values, [5, 2, 0])

    @pytest.mark.parametrize("dtype", ["uint8", "int16", "int64"])
    def test_labels_at_the_dtype_ceiling_stay_stored(self, dtype):
        """A grid ending one past the top does not reject labels which fit."""
        top = np.iinfo(dtype).max
        values = np.array([0, top - 2, top - 1, top], dtype=dtype)
        out = NumericCoord.from_labels(values)[1:]
        np.testing.assert_array_equal(out.values, values[1:])

    def test_only_one_run_may_be_n_dimensional(self):
        """Several N-D runs would report a shape their labels contradict."""
        runs = (np.arange(6).reshape(2, 3), np.arange(6).reshape(2, 3) + 6)
        with pytest.raises(ValidationError, match="exactly one run"):
            NumericCoord(runs=runs)


class TestReviewRoundSix:
    """Findings from the sixth adversarial pass over the run model."""

    def test_identical_sources_holding_nan_still_join(self):
        """An unused NaN in a shared source must not look like a collision."""
        values = np.array([0.0, 1.5, 4.0, 7.0, 9.5, 20.0, np.nan])
        coord = NumericCoord.from_labels(values)
        out = concat_coords(coord[:3], copy.deepcopy(coord)[3:6])
        np.testing.assert_array_equal(out.values, values[:6])

    def test_a_copied_cache_stays_sealed(self):
        """A copy of a materialized coordinate hands back sealed labels."""
        coord = concat_coords(
            NumericCoord.from_labels(np.array([0.0, 1.5, 4.0])),
            NumericCoord.from_labels(np.array([7.0, 9.5, 20.0])),
        )
        assert not coord.values.flags.writeable
        assert not copy.deepcopy(coord).values.flags.writeable

    def test_a_reversed_unsigned_grid(self):
        """Reversing a grid whose end is zero does not run past the dtype."""
        out = get_coord(data=np.arange(5, dtype="uint8"), snap=False)[::-1]
        np.testing.assert_array_equal(out.values, [4, 3, 2, 1, 0])
        assert out.coord_range() == 5

    def test_a_strided_slice_at_the_dtype_top(self):
        """A stride whose next sample would wrap keeps the samples it has."""
        values = np.array([250, 251, 252, 253, 254], dtype="uint8")
        out = get_coord(data=values, snap=False)[::3]
        np.testing.assert_array_equal(out.values, [250, 253])

    def test_labels_at_the_dtype_top_are_kept(self):
        """Labels ending on the top of their dtype are a coordinate."""
        values = np.array([252, 253, 254, 255], dtype="uint8")
        out = get_coord(data=values, snap=False)
        np.testing.assert_array_equal(out.values, values)

    def test_labels_past_int64_stay_stored(self):
        """Unsigned labels above the signed range are never grid arithmetic."""
        values = np.array([2**63 + 4, 2**63 + 5, 2**63 + 6], dtype="uint64")
        out = NumericCoord.from_labels(values)[1:]
        np.testing.assert_array_equal(out.values, values[1:])

    @pytest.mark.parametrize("flip", [False, True])
    def test_mixed_time_units_are_refused(self, flip):
        """Promoting ns ticks to another time unit would restate them."""
        step = np.timedelta64(10, "ns")
        nano = get_coord(start=np.datetime64(1000, "ns"), step=step, shape=(3,))
        pico = get_coord(
            start=np.datetime64(2000000, "ps"),
            step=np.timedelta64(10000, "ps"),
            shape=(3,),
        )
        pair = (pico, nano) if flip else (nano, pico)
        with pytest.raises(CoordError, match="compatible dtypes"):
            concat_coords(*pair)


class TestStepContract:
    """A coordinate's step is the one its grid runs share, at any rate."""

    @pytest.fixture(params=[1000, 1024, 3000])
    def full(self, request):
        """A time grid at a whole or a fractional rate."""
        return get_coord(start=T0, step=Fraction(1, request.param), shape=(60,))

    @pytest.mark.parametrize("stride", [2, 3])
    def test_stride_restates_the_step(self, full, stride):
        """A strided slice widens each segment's own step."""
        coord = concat_coords(full[:12], full[12 + 2 * stride :])
        out = coord[::stride]
        assert out.runs_count == 2 and out.step is None
        assert [x.step_exact for x in out.segments] == [full.step_exact * stride] * 2
        np.testing.assert_array_equal(out.values, coord.values[::stride])

    def test_decimate_restates_the_step(self, full):
        """Decimating without a filter states the decimated grid's step."""
        time = concat_coords(full[:20], full[24:])
        patch = dc.Patch(data=np.ones(len(time)), coords={"time": time}, dims=("time",))
        out = patch.decimate(time=2, filter_type=None).get_coord("time")
        assert out.step is None
        assert [x.step_exact for x in out.segments] == [full.step_exact * 2] * 2

    def test_off_lattice_stride_states_no_step(self, full):
        """A stride which leaves the runs on different lattices states nothing."""
        out = concat_coords(full[:10], full[15:])[::2]
        assert out.runs_count == 2 and out.step is None

    def test_stride_widens_a_declared_step(self):
        """Segments a declared step placed take that step times the stride."""
        labels = get_coord(data=[20.0, 21, 22, 23, 26, 27], step=1.0)
        coord = concat_coords(get_coord(start=0.0, stop=12.0, step=1.0), labels)
        out = coord[::2]
        assert out.step is None and {x.step for x in out.segments} == {2.0}
        np.testing.assert_array_equal(out.values, coord.values[::2])

    @pytest.mark.parametrize("size", [300, 3000])  # 60 segments, then 600
    def test_stride_agrees_across_the_segment_limit(self, size):
        """A stride over segments, or over the list past the limit, agrees."""
        grid = get_coord(start=0, step=1, shape=(size,))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DASCoreWarning)  # one list past it
            masked = grid[np.arange(size) % 5 != 4]
        assert masked.runs_count == (60 if size == 300 else 1)
        out = masked[::2]
        assert out.step is None
        assert out == get_coord(data=masked.values[::2])

    def test_stride_promotes_a_regular_window(self):
        """Stored labels a stride leaves evenly spaced become the widened grid."""
        out = NumericCoord.from_labels(np.arange(6))[::2]
        assert out.evenly_sampled and out.step == 2

    def test_step_beside_segments_is_dropped(self):
        """Segments share no step, so one stated beside them is not kept."""
        runs = (Grid(0, 2, 1, 5), Grid(20, 2, 1, 5))
        assert NumericCoord(runs=runs, dtype="int64", step=1).step is None
        assert NumericCoord(runs=runs, dtype="int64", step=2).step is None


class TestRefactorParity:
    """Behaviour the step and tolerance consolidation must keep."""

    def test_merged_float_patches_fill(self):
        """Float pieces keep their step, so a chunk can fill their holes."""

        def patch(values):
            dist = get_coord(data=values, step=0.1, units="m")
            time = get_coord(start=T0, step=MS, shape=(4,))
            coords = {"distance": dist, "time": time}
            data = np.ones((len(dist), 4))
            return dc.Patch(data=data, coords=coords, dims=("distance", "time"))

        first = np.delete(np.arange(10) * 0.1 + 0.3, 4)
        second = np.arange(10, 20) * 0.1 + 0.3
        spool = dc.spool([patch(first), patch(second)])
        assert len(spool) == 2 and len(spool.get_coverage("distance")) == 1
        assert len(spool.get_gaps("distance")) == 1
        assert len(spool.chunk(distance=None)) == 2
        (out,) = spool.fill_gaps(distance=1, samples=True)
        assert out.get_coord("distance").step == pytest.approx(0.1)
        assert out.shape == (20, 4)

    @pytest.mark.parametrize("shape", [(0,), (2, 3)])
    def test_new_shape_not_a_range(self, shape):
        """A shape no range can hold still gives a partial coordinate."""
        coord = get_coord(start=0, step=4, shape=(5,))
        assert coord.new(shape=shape)._partial

    @pytest.mark.parametrize("start", [0, T0])
    def test_update_to_empty_range(self, start):
        """An exact range updated to no samples is a partial coordinate."""
        coord = get_coord(start=start, step=Fraction(3, 2), shape=(10,))
        assert coord.update(shape=(0,))._partial

    def test_new_scalar_shape(self):
        """An exact grid takes a scalar shape, as get_coord does."""
        coord = get_coord(start=0, step=1, shape=5).new(shape=3)
        assert coord.shape == (3,)

    def test_reversed_unsigned_empty(self):
        """An empty reversed unsigned grid does not overflow."""
        coord = get_coord(start=np.uint32(0), step=np.uint32(2), shape=(5,))[::-1]
        assert coord.new(shape=(0,))._partial

    def test_dimensionless_quantity_is_a_number(self):
        """A dimensionless quantity tolerance reads as a plain excess."""
        full = get_coord(start=0.0, step=1.0, shape=(10,))
        coord = concat_coords(full[:4], full[6:])
        tolerance = dc.get_quantity("2")
        assert coord.get_discontinuities("gaps", tolerance=tolerance).empty


class _Older:
    """Pickles as ``cls`` with ``state``, as a DASCore before a field was added."""

    def __init__(self, cls, state):
        self.cls, self.state = cls, state

    def __reduce__(self):
        return object.__new__, (self.cls,), self.state


class TestRunRecords:
    """A coordinate's segments, as an index stores them."""

    @pytest.mark.parametrize(
        "coord",
        [
            get_coord(start=0, step=1, shape=(10,)),
            get_coord(data=PRESENT, step=1),
            get_coord(data=[9, 8, 7, 4, 3, 1, 0], step=-1),
            get_coord(data=np.delete(np.arange(1500), np.arange(2, 1500, 3)), step=1),
            get_coord(data=[0.0, 1.1, 1.95, 3.02, 6.01], step=1.0),
        ],
    )
    def test_one_record_per_segment(self, coord):
        """Each segment is one record, with its length and own step."""
        records = coord._run_records()
        assert len(records) == coord.runs_count
        assert [x.count for x in records] == [len(x) for x in coord.segments]
        assert [x.step for x in records] == [x.step for x in coord.segments]

    def test_envelopes(self):
        """Each record spans its own labels, whichever way they run."""
        coord = get_coord(data=[9, 8, 7, 4, 3, 1, 0], step=-1)
        records = coord._run_records()
        assert [(x.min, x.max) for x in records] == [(7, 9), (3, 4), (0, 1)]
        assert {x.step for x in records} == {-1}

    def test_stepless_runs_keep_their_own(self):
        """Runs sharing no step keep each one's step."""
        coord = concat_coords(
            get_coord(start=0.0, step=1.0, shape=(3,)),
            get_coord(start=3.0, step=1.5, shape=(3,)),
        )
        assert [x.step for x in coord._run_records()] == [1.0, 1.5]

    @pytest.fixture(scope="class")
    def both_ways(self):
        """A coordinate of a descending segment, then an ascending one."""
        down, up = (get_coord(data=np.array(x)) for x in ([10.0, 8, 7], [1.0, 3, 6]))
        sources = {**down.sources, **up.sources}
        return get_coord(runs=(*down.runs, *up.runs), sources=sources)

    def test_summary_keeps_directions(self, both_ways):
        """A summary's segments say which way they run, as a dict and as JSON."""
        summary = both_ways.to_summary()
        dumped = summary.model_dump_json()
        for out in (summary, CoordSummary.model_validate(summary.model_dump())):
            assert [x.direction for x in out.runs] == [-1, 1]
        out = CoordSummary.model_validate_json(dumped)
        assert [x.direction for x in out.runs] == [-1, 1]

    def test_older_pickle_loads(self, both_ways):
        """A summary pickled before directions were stored states none."""
        summary = both_ways.to_summary()
        state = summary.__getstate__()
        held = {x: y for x, y in state["__dict__"].items() if x != "direction"}
        old = [_Older(RunRecord, (x.count, x.min, x.max, x.step)) for x in summary.runs]
        state = state | {"__dict__": held | {"runs": tuple(old)}}
        out = pickle.loads(pickle.dumps(_Older(CoordSummary, state)))
        assert out.direction is None
        assert [x.direction for x in out.runs] == [None, None]
        assert CoordSummary.model_validate_json(out.model_dump_json()) == out

    def test_one_record(self):
        """Irregular, blank and N-dimensional coordinates are one record."""
        coords = [
            get_coord(data=[1.0, 2.5, 7.0]),
            get_coord(shape=(4,)),
            get_coord(data=np.ones((2, 3))),
        ]
        for coord in coords:
            (record,) = coord._run_records()
            assert record.count == len(coord) and record.step is None

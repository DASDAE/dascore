"""
Tests for reporting where a spool's data is missing.

Gaps are found with the rules chunk merges by, so the two must agree:
every gap is a boundary chunk refuses to close, and nothing else is.
"""

from __future__ import annotations

import pickle
import warnings
from itertools import pairwise
from typing import ClassVar
from unittest import mock

import numpy as np
import pandas as pd
import pytest

import dascore as dc
import dascore.core.spool as spool_module
from dascore.core.coords import concat_coords, get_coord
from dascore.examples import random_spool, spool_to_directory
from dascore.exceptions import (
    ChunkError,
    CoordError,
    CoordMergeError,
    InvalidSpoolQueryError,
    ParameterError,
    UnitError,
)
from dascore.utils.misc import suppress_warnings
from dascore.utils.patch import _concatenate_group
from dascore.warnings import DASCoreWarning
from tests.conftest import segment_layout

ONE_SECOND = np.timedelta64(1, "s")
ONE_NS = np.timedelta64(1, "ns")
ONE_MS = 1_000_000 * ONE_NS
T0 = np.datetime64("2020-01-01T00:00:00.000000000")
DIMS = ("distance", "time")


@pytest.fixture(scope="module")
def gappy_spool():
    """Four patches separated by one second holes."""
    return random_spool(time_gap=ONE_SECOND, length=4)


@pytest.fixture(scope="module")
def overlapping_spool():
    """Four patches which overlap by two samples, on one another's grid."""
    return random_spool(time_gap=-np.timedelta64(12, "ms"), length=4)


@pytest.fixture(scope="module")
def distance_tiled_spool():
    """Two patches adjacent in distance, with a hole between them."""
    patch = dc.get_example_patch()
    step = patch.get_coord("distance").step
    shifted = patch.update_coords(
        distance_min=patch.get_coord("distance").max() + step * 20
    )
    return dc.spool([patch, shifted])


def _stored(patches, path=None):
    """A spool of the patches, in memory or each in a file below ``path``."""
    if path is None:
        return dc.spool(patches)
    for num, patch in enumerate(patches):
        patch.io.write(path / f"{num}.h5", "DASDAE")
    return dc.spool(path).update(progress=None)


class TestGetGaps:
    """Spool.get_gaps."""

    def test_contiguous_spool_has_none(self):
        """A spool with no holes reports no gaps."""
        out = random_spool().get_gaps()
        assert out.empty
        assert {"time_min", "time_max", "time_step", "gap_size"} <= set(out.columns)

    def test_gap_per_hole(self, gappy_spool):
        """Each hole is one row, sized from the samples bracketing it."""
        out = gappy_spool.get_gaps()
        assert len(out) == len(gappy_spool) - 1
        # the bracketing convention makes gap_size one step wider than
        # the extent actually missing
        missing = out["gap_size"] - out["time_step"]
        assert (missing == ONE_SECOND).all()

    def test_bracketing_samples_are_real(self, gappy_spool):
        """The reported bounds are samples the spool actually holds."""
        contents = gappy_spool.get_contents()
        out = gappy_spool.get_gaps()
        assert set(out["time_min"]).issubset(set(contents["time_max"]))
        assert set(out["time_max"]).issubset(set(contents["time_min"]))

    def test_overlaps_are_not_gaps(self, overlapping_spool):
        """Overlapping patches leave nothing missing."""
        assert overlapping_spool.get_gaps().empty

    def test_agrees_with_chunk(self, gappy_spool, overlapping_spool):
        """Merging leaves one patch per group, plus one per gap it can't close."""
        for spool in (gappy_spool, overlapping_spool):
            merged = spool.chunk(time=...)
            assert len(merged) == len(spool.get_gaps()) + len(spool.get_coverage())

    @pytest.mark.parametrize(
        ("tolerance", "max_shift", "split"),
        [(None, None, True), (1.5, None, False), (None, 0.4, False)],
    )
    def test_agrees_with_chunk_on_a_narrow_seam(self, tolerance, max_shift, split):
        """A seam 1.3 steps wide is a gap by default, and where chunk splits."""
        first = dc.get_example_patch()
        time = first.get_coord("time")
        later = first.update_coords(time_min=time.max() + 1.3 * time.step)
        spool = dc.spool([first, later])
        kwargs = dict(tolerance=tolerance, max_shift=max_shift)
        merged = spool.chunk(time=None, **kwargs)
        gaps = spool.get_gaps(**kwargs)
        coverage = spool.get_coverage(**kwargs)
        assert len(merged) == len(gaps) + len(coverage)
        assert len(gaps) == int(split)
        assert coverage["missing"].sum() == 0
        if split:
            # the gap's ends are where the outputs end and start
            assert gaps["time_min"].iloc[0] == merged[0].get_coord("time").max()
            assert gaps["time_max"].iloc[0] == merged[1].get_coord("time").min()
            assert gaps["missing"].iloc[0] == 0

    def test_missing_counts_samples(self, gappy_spool):
        """A gap reports how many samples it is missing."""
        step = gappy_spool.get_contents()["time_step"].iloc[0]
        gaps = gappy_spool.get_gaps()
        assert (gaps["missing"] == ONE_SECOND // step).all()
        coverage = gappy_spool.get_coverage()
        assert coverage["missing"].sum() == gaps["missing"].sum()

    def test_overlap_off_grid_is_a_gap(self):
        """A patch half a step off its overlapped neighbour is where chunk splits."""
        first = dc.get_example_patch()
        time = first.get_coord("time")
        later = first.update_coords(time_min=time.max() - 1.5 * time.step)
        spool = dc.spool([first, later])
        merged = spool.chunk(time=None)
        gaps = spool.get_gaps()
        assert len(merged) == 2 == len(gaps) + 1
        assert gaps["time_max"].iloc[0] == merged[1].get_coord("time").min()

    def test_tolerance_closes_gap(self, gappy_spool):
        """A tolerance wide enough to span the hole reports no gap."""
        step = gappy_spool.get_contents()["time_step"].iloc[0]
        samples = ONE_SECOND / step
        assert gappy_spool.get_gaps(tolerance=samples + 2).empty

    def test_groups_never_bridge(self):
        """Two unrelated groups are not a gap in each other."""
        early = random_spool(tag="early")
        late = random_spool(time_min=np.datetime64("2030-01-01"), tag="late")
        spool = dc.spool([*early, *late])
        # collapsing the groups puts a decade-wide hole between them ...
        assert len(spool.get_gaps(group=[])) == 1
        # ... which the tags keep apart
        assert spool.get_gaps().empty
        assert len(spool.get_coverage()) == 2

    def test_other_dimension(self, distance_tiled_spool):
        """The dimension really is a parameter, not just time."""
        assert distance_tiled_spool.get_gaps().empty
        out = distance_tiled_spool.get_gaps("distance")
        assert len(out) == 1
        assert out["distance_max"].iloc[0] > out["distance_min"].iloc[0]

    def test_respects_select(self, gappy_spool):
        """Gaps are reported for the spool as currently selected."""
        contents = gappy_spool.get_contents()
        trimmed = gappy_spool.select(
            time=(None, contents["time_max"].iloc[1]),
        )
        assert len(trimmed.get_gaps()) == 1

    def test_on_missing_dim_dropped(self, spool_with_non_coords):
        """Patches without the dimension are excluded, the rest reported."""
        contents = spool_with_non_coords.get_contents()
        assert contents["time_min"].isna().any(), "fixture has no dimensionless patch"
        out = spool_with_non_coords.get_coverage()
        # the patches which do have time are still measured ...
        assert len(out) == 1
        assert out["time_max"].iloc[0] == contents["time_max"].max()
        assert spool_with_non_coords.get_gaps().empty
        # ... and the dropped ones can be made an error instead
        with pytest.raises(ChunkError, match="on_missing_dim='drop'"):
            spool_with_non_coords.get_gaps(on_missing_dim="raise")
        with pytest.raises(ChunkError, match="on_missing_dim='drop'"):
            spool_with_non_coords.get_coverage(on_missing_dim="raise")

    def test_plan_backed_spool(self, gappy_spool):
        """A report describes the patches the spool holds, not their sources."""
        merged = gappy_spool.concatenate(time=None)
        assert len(merged) == 1
        # concatenate keeps each patch a segment, so the holes between them
        # are where chunk would split the one patch it made
        assert len(merged.get_gaps()) == len(gappy_spool) - 1
        assert merged.get_coverage()["coverage"].iloc[0] < 1
        # and the report agrees with rebuilding the spool from its patches
        assert merged.get_gaps().equals(dc.spool(list(merged)).get_gaps())

    def test_chunk_keeps_the_gaps_it_cannot_close(self, gappy_spool):
        """Merging does not close a real hole, so the report still sees it."""
        chunked = gappy_spool.chunk(time=...)
        assert len(chunked) == len(gappy_spool)
        assert len(chunked.get_gaps()) == len(gappy_spool.get_gaps())

    def test_samples_selection_is_measured(self, gappy_spool):
        """A samples window trims the envelopes the report reads."""
        trimmed = gappy_spool.select(time=(0, 200), samples=True)
        out = trimmed.get_gaps()
        assert len(out) == len(gappy_spool.get_gaps())
        # the trim shortened each patch, so the holes are wider than the
        # untrimmed spool's
        assert (out["gap_size"] > gappy_spool.get_gaps()["gap_size"]).all()

    def test_group_colliding_with_emitted_column(self, gappy_spool):
        """Grouping by a column the report emits is refused."""
        with pytest.raises(ParameterError, match="collide"):
            gappy_spool.get_gaps(group="time_step")

    def test_units_are_presented(self, gappy_spool):
        """The report says what unit its magnitudes are in."""
        out = gappy_spool.get_gaps()
        assert "time_units" in out.columns
        assert "_time_units" not in out.columns

    @pytest.mark.parametrize("method", ["get_gaps", "get_coverage"])
    def test_reports_are_public(self, gappy_spool, method):
        """Neither report hands back the index's own bookkeeping."""
        for spool in (gappy_spool, dc.spool([])):
            out = getattr(spool, method)()
            assert not [x for x in out.columns if str(x).startswith("_")]

    def test_irregular_numbers_report_none(self):
        """Numeric labels with no step state none, and report no gap."""
        time = np.array([0.0, 1.0, 2.5, 7.0, 8.0])
        patch = dc.Patch(data=np.zeros(5), coords={"time": time}, dims=("time",))
        assert dc.spool([patch]).get_gaps().empty

    def test_unknown_dim_raises(self, gappy_spool):
        """An unknown dimension names the ones which exist."""
        with pytest.raises(ParameterError, match="Cannot report on"):
            gappy_spool.get_gaps("not_a_dim")


class TestQuantityTolerance:
    """Reports whose tolerance is stated in the coordinate's own units."""

    def test_gaps_respect_absolute_tolerance(self, gappy_spool):
        """A tolerance wider than the holes leaves nothing to report."""
        assert len(gappy_spool.get_gaps()) == len(gappy_spool) - 1
        assert gappy_spool.get_gaps(tolerance=dc.get_quantity("2 s")).empty
        wide = gappy_spool.get_gaps(tolerance=dc.get_quantity("0.5 s"))
        assert len(wide) == len(gappy_spool) - 1

    def test_timedelta_says_the_same(self, gappy_spool):
        """A timedelta reports what the equivalent quantity reports."""
        delta = gappy_spool.get_gaps(tolerance=2 * ONE_SECOND)
        assert delta.empty
        tight = gappy_spool.get_gaps(tolerance=ONE_SECOND / 2)
        assert len(tight) == len(gappy_spool) - 1

    def test_coverage_respects_absolute_tolerance(self, gappy_spool):
        """Holes the tolerance closes are not missing coverage."""
        loose = gappy_spool.get_coverage(tolerance=dc.get_quantity("2 s"))
        assert (loose["coverage"] == 1).all()
        assert (gappy_spool.get_coverage()["coverage"] < 1).all()

    def test_distance_units_convert(self, distance_tiled_spool):
        """A distance report reads the tolerance in its own units, not as metres."""
        gaps = distance_tiled_spool.get_gaps("distance", tolerance=10 * dc.units.m)
        assert len(gaps) == 1
        hole = float(gaps["gap_size"].iloc[0])
        # a foot is 0.3048 m, so a magnitude between the hole in feet and
        # the hole in metres reports one way under each reading
        between = (hole + float(gaps["distance_step"].iloc[0])) * 2
        assert 0.3048 * between < hole < between
        feet = distance_tiled_spool.get_gaps(
            "distance", tolerance=between * dc.units.ft
        )
        assert len(feet) == 1
        metres = distance_tiled_spool.get_gaps(
            "distance", tolerance=between * dc.units.m
        )
        assert metres.empty

    def test_wrong_dimensionality_raises(self, gappy_spool):
        """A tolerance must measure the dimension it is applied to."""
        with pytest.raises(UnitError, match="must have units of time"):
            gappy_spool.get_gaps(tolerance=10 * dc.units.m)


class TestGetCoverage:
    """Spool.get_coverage."""

    def test_contiguous_is_complete(self):
        """A spool with no holes is fully covered."""
        out = random_spool().get_coverage()
        assert len(out) == 1
        assert out["coverage"].iloc[0] == 1

    def test_incomplete_with_gaps(self, gappy_spool):
        """Holes lower the coverage below one."""
        assert (gappy_spool.get_coverage()["coverage"] < 1).all()

    def test_totals_match_gap_frame(self, gappy_spool):
        """gap_total is the sum of the rows get_gaps reports."""
        out = gappy_spool.get_coverage()
        assert out["gap_total"].iloc[0] == gappy_spool.get_gaps()["gap_size"].sum()
        assert out["covered"].iloc[0] == out["span"].iloc[0] - out["gap_total"].iloc[0]

    def test_span_matches_contents(self, gappy_spool):
        """The span reaches from the first sample to the last."""
        contents = gappy_spool.get_contents()
        out = gappy_spool.get_coverage()
        assert out["time_min"].iloc[0] == contents["time_min"].min()
        assert out["time_max"].iloc[0] == contents["time_max"].max()

    def test_row_per_group(self, diverse_spool):
        """Each group gets its own row, keyed by group_id."""
        out = diverse_spool.get_coverage()
        assert len(out) > 1
        assert out["group_id"].is_unique
        # every gap belongs to a group the coverage frame names
        assert set(diverse_spool.get_gaps()["group_id"]) <= set(out["group_id"])

    def test_group_id_joins_the_frames(self, diverse_spool):
        """gap_total is the sum of that group's own gap rows."""
        coverage = diverse_spool.get_coverage().set_index("group_id")
        summed = diverse_spool.get_gaps().groupby("group_id")["gap_size"].sum()
        for group_id, total in summed.items():
            assert coverage.loc[group_id, "gap_total"] == total

    def test_cells_are_distinguishable(self):
        """Two cells alike in every shown attribute still get separate ids."""
        patch = dc.get_example_patch()
        moved = patch.update_coords(
            distance_min=patch.get_coord("distance").max() + 1000
        )
        out = dc.spool([patch, moved]).get_coverage()
        assert len(out) == 2
        assert out["group_id"].is_unique

    def test_empty_spool(self):
        """An empty spool reports the schema a populated one would."""
        empty = dc.spool([])
        assert empty.get_gaps().empty
        out = empty.get_coverage()
        assert out.empty
        expected = {"time_min", "time_max", "span", "gap_total", "covered", "coverage"}
        assert expected <= set(out.columns)
        # the measured columns keep their dtypes, so summing an empty
        # report works. String attrs come from the catalog's own empty
        # relation, which is where their dtype is decided.
        populated = random_spool().get_coverage()
        measured = ["time_min", "time_max", "span", "gap_total", "covered", "coverage"]
        assert out[measured].dtypes.to_dict() == populated[measured].dtypes.to_dict()


# five samples of time in each kind a coordinate may state it in
TIME_KINDS = {
    "absolute": T0 + np.arange(5) * ONE_SECOND,
    "durations": np.arange(5) * ONE_SECOND,
    "numbers": np.arange(5.0),
    "stepless": np.array([0, 1, 3, 4, 6.0]),
}


@pytest.mark.wasm_skip
class TestMixedKinds:
    """Patches timed in two kinds each plan as a spool of their kind alone (#1639)."""

    @pytest.fixture(
        params=[
            ("absolute", "numbers"),
            ("durations", "numbers"),
            ("absolute", "durations"),
            ("absolute", "stepless"),
        ]
    )
    def patches(self, request):
        """Two patches of each kind with a gap between them, the kinds interleaved."""
        out = []
        for kind in request.param:
            time = TIME_KINDS[kind]
            gap = 10 * (1.0 if time.dtype.kind == "f" else ONE_SECOND)
            out.append([self._patch(time), self._patch(time + gap)])
        return [out[0][0], out[1][0], out[0][1], out[1][1]]

    @staticmethod
    def _patch(time):
        return dc.Patch(data=np.zeros(len(time)), coords={"time": time}, dims=("time",))

    @staticmethod
    def _values(frame, columns):
        """The frame's columns as lists, nulls as None."""
        return [[None if pd.isna(y) else y for y in frame[x]] for x in columns]

    def _alone(self, patches):
        """A spool of each kind alone, in order of first appearance."""
        return [dc.spool(patches[0::2]), dc.spool(patches[1::2])]

    def test_contents(self, patches):
        """Each row states its envelope in its own kind."""
        got = dc.spool(patches).get_contents()
        expected = pd.concat([dc.spool([x]).get_contents() for x in patches])
        columns = ["time_min", "time_max", "time_step"]
        assert self._values(got, columns) == self._values(expected, columns)

    @pytest.mark.parametrize("method", ["get_gaps", "get_coverage"])
    def test_reports(self, patches, method):
        """Gaps and coverage are those of each kind alone, each its own group."""
        got = getattr(dc.spool(patches), method)()
        alone = [getattr(x, method)() for x in self._alone(patches)]
        expected = pd.concat(alone, ignore_index=True)
        columns = [x for x in expected if x != "group_id"]
        assert self._values(got, columns) == self._values(expected, columns)
        assert got["group_id"].tolist() == [0, 1]

    @pytest.mark.parametrize("lengths", [[None], [2], [2, None]])
    def test_chunk(self, patches, lengths):
        """Chunking, and chunking again, gives each kind's chunks alone."""
        got, expected = dc.spool(patches), self._alone(patches)
        for length in lengths:
            got = got.chunk(time=length)
            expected = [x.chunk(time=length) for x in expected]
        expected = [y for x in expected for y in x]
        assert len(got) == len(expected)
        assert all(x.equals(y) for x, y in zip(got, expected, strict=True))

    def test_kind_too_short_is_skipped(self):
        """A kind with no full chunk yields none, as alone; the others chunk."""
        short = [self._patch(TIME_KINDS[x]) for x in ("absolute", "numbers")]
        numbers = self._patch(np.arange(20.0))
        got = list(dc.spool([short[0], numbers]).chunk(time=10))
        expected = list(dc.spool([numbers]).chunk(time=10))
        assert len(got) == len(expected) == 2
        assert all(x.equals(y) for x, y in zip(got, expected, strict=True))
        with pytest.raises(ChunkError, match="shorter than the requested"):
            dc.spool(short).chunk(time=10)

    def test_concatenate(self, patches):
        """Concatenating gives each kind's concatenation alone."""
        got = list(dc.spool(patches).concatenate(time=None))
        expected = [x.concatenate(time=None)[0] for x in self._alone(patches)]
        assert len(got) == len(expected)
        assert all(x.equals(y) for x, y in zip(got, expected, strict=True))

    @pytest.mark.parametrize("on_disk", [False, True])
    def test_segments_beside_absolute(self, tmp_path, on_disk):
        """Numbers in segments beside absolute times keep their step (#1699)."""
        numbers = concat_coords(*(get_coord(data=x) for x in ([0.0, 1], [3.0, 4])))
        patches = [self._patch(TIME_KINDS["absolute"]), self._patch(numbers)]
        spool = dc.spool(patches)
        if on_disk:
            spool = dc.spool(spool_to_directory(spool, path=tmp_path)).update()
        chunked = [x.get_array("time") for x in spool.chunk(time=None)]
        numbered = [x.tolist() for x in chunked if x.dtype.kind == "f"]
        assert numbered == [[0.0, 1.0], [3.0, 4.0]]
        assert len(chunked) == 3
        gap = spool.get_gaps("time").to_dict("records")[-1]
        assert (gap["time_min"], gap["time_max"], gap["time_step"]) == (1, 3, 1)
        assert spool.get_coverage("time")["coverage"].tolist()[-1] == 0.5

    @pytest.mark.parametrize("on_disk", [False, True])
    @pytest.mark.parametrize("kind", ["absolute", "durations"])
    def test_stepless_numbers_beside_runs(self, tmp_path, kind, on_disk):
        """Numbers with no step beside times in runs and on a grid (#1740)."""
        time = TIME_KINDS[kind]
        later = time[2:] + 5 * ONE_SECOND
        runs = concat_coords(get_coord(data=time[:2]), get_coord(data=later))
        numbers = self._patch(TIME_KINDS["stepless"])
        timed = [self._patch(runs), self._patch(time + 60 * ONE_SECOND)]
        spool, alone = dc.spool([*timed, numbers]), dc.spool([numbers])
        if on_disk:
            spool = dc.spool(spool_to_directory(spool, path=tmp_path)).update()
        chunked = [x.get_array("time") for x in spool.chunk(time=None)]
        numbered = [x.tolist() for x in chunked if x.dtype.kind == "f"]
        assert numbered == [TIME_KINDS["stepless"].tolist()]
        for method in ("get_gaps", "get_coverage"):
            got, expected = getattr(spool, method)(), getattr(alone, method)()
            got = got[[pd.api.types.is_float(x) for x in got["time_min"]]]
            columns = [x for x in expected if x != "group_id"]
            assert self._values(got, columns) == self._values(expected, columns)

    def test_kinds_in_order_beside_runs(self):
        """Kinds keep their order of first appearance where a patch of the
        first is cut into its runs (#1745).
        """
        time = TIME_KINDS["absolute"]
        later = time[2:] + 5 * ONE_SECOND
        runs = concat_coords(get_coord(data=time[:2]), get_coord(data=later))
        spool = dc.spool([self._patch(runs), self._patch(TIME_KINDS["numbers"])])
        kinds = [x.get_array("time").dtype.kind for x in spool.chunk(time=None)]
        assert kinds == ["M", "M", "f"]
        first, second = spool.get_coverage("time")["time_min"]
        assert isinstance(first, pd.Timestamp)
        assert isinstance(second, float)

    @pytest.mark.parametrize("kind", ["absolute", "durations"])
    def test_value_range_beside_runs(self, kind):
        """A value range on times in runs beside numbers keeps them times (#1738)."""
        time = TIME_KINDS[kind]
        later = time[2:] + 5 * ONE_SECOND
        runs = concat_coords(get_coord(data=time[:2]), get_coord(data=later))
        spool = dc.spool([self._patch(runs), self._patch(np.arange(50.0, 55.0))])
        selected = spool.select(time=(0, None))
        columns = ["time_min", "time_max"]
        got, expected = selected.get_contents(), spool.get_contents()
        assert self._values(got, columns) == self._values(expected, columns)
        assert len(selected.chunk(time=None)) == len(spool.chunk(time=None))

    @pytest.mark.parametrize("on_disk", [False, True])
    def test_drop_leaves_one_kind(self, tmp_path, on_disk):
        """Rows a drop leaves of one kind plan as that kind alone (#1701)."""
        time = TIME_KINDS["durations"]
        durations = [self._patch(time), self._patch(time + 10 * ONE_SECOND)]
        coords = {"sample": np.arange(5), "time": ("sample", TIME_KINDS["absolute"])}
        dated = dc.Patch(data=np.zeros(5), coords=coords, dims=("sample",))
        spool, alone = dc.spool([*durations, dated]), dc.spool(durations)
        if on_disk:
            spool = dc.spool(spool_to_directory(spool, path=tmp_path)).update()
        got = spool.chunk(time=None, on_missing_dim="drop")
        assert [x.get_array("time").tolist() for x in got] == [
            x.get_array("time").tolist() for x in alone.chunk(time=None)
        ]
        assert len(got) == 2
        for method in ("get_gaps", "get_coverage"):
            got, expected = getattr(spool, method)(), getattr(alone, method)()
            assert self._values(got, expected) == self._values(expected, expected)


def _time_runs_patch(count, samples=10):
    """A patch whose time coordinate holds ``count`` runs a minute apart."""
    runs = [
        get_coord(start=T0 + 60 * i * ONE_SECOND, step=ONE_MS, shape=(samples,))
        for i in range(count)
    ]
    data = np.arange(3.0 * count * samples).reshape(3, -1)
    coords = {"distance": np.arange(3), "time": concat_coords(*runs)}
    return dc.Patch(data=data, coords=coords, dims=DIMS)


@pytest.mark.wasm_skip
class TestGappedPatchRows:
    """A spool holds a patch with holes whole; its index states the holes."""

    @pytest.mark.parametrize("count", [2, 256, 257, 1440])
    def test_holes_are_seen_through_runs(self, count):
        """Gaps, coverage and chunk see every hole of the one row."""
        spool = dc.spool([_time_runs_patch(count)])
        assert len(spool) == 1
        assert len(spool.get_gaps()) == count - 1
        assert spool.get_coverage()["coverage"].iloc[0] < 1
        assert len(spool.chunk(time=None)) == count

    def test_split_gaps_gives_views(self):
        """split_gaps cuts the pieces as views; a plain patch is itself."""
        patch = _time_runs_patch(3)
        pieces = list(patch.split_gaps().sort("time"))
        assert len(pieces) == 3
        assert all(np.shares_memory(x.data, patch.data) for x in pieces)
        data = np.concatenate([x.data for x in pieces], axis=1)
        assert np.array_equal(data, patch.data)
        plain = _time_runs_patch(1)
        assert dc.spool([plain])[0] is plain
        assert dc.spool([patch])[0] is patch

    def test_two_gapped_dims_give_the_product(self):
        """Holes in two dimensions split into one piece per pair of runs."""
        distance = concat_coords(
            get_coord(start=0, step=1, shape=(2,)),
            get_coord(start=10, step=1, shape=(1,)),
        )
        patch = _time_runs_patch(3).update_coords(distance=distance)
        spool = dc.spool([patch])
        assert len(spool) == 1
        assert len(spool.get_gaps("distance")) == 1
        assert len(patch.split_gaps()) == 6

    def test_read_selection_with_holes_is_one_patch(self, tmp_path):
        """A read picking labels which leave holes gives one segmented patch."""
        patch = dc.get_example_patch()
        path = dc.write(patch, tmp_path / "one.h5", "dasdae")
        values = patch.get_coord("distance").values
        (out,) = dc.read(path, distance=values[[1, 2, 5]])
        assert out.get_coord("distance").runs_count == 2
        assert len(dc.spool([patch.select(distance=values[[1, 2, 5]])])) == 1

    @pytest.mark.parametrize("kwargs", [dict(samples=True), dict(relative=True)])
    def test_selection_on_another_coordinate(self, kwargs):
        """Selecting one run through another coordinate leaves no hole."""
        patch = _time_runs_patch(2).update_coords(t2=("time", np.arange(20)))
        spool = dc.spool([patch]).select(t2=(2, 6), **kwargs)
        assert spool[0].get_coord("time").runs_count == 1
        assert spool.get_gaps().empty
        assert spool.get_coverage()["coverage"].iloc[0] == 1

    def test_beside_a_patch_with_no_step(self):
        """Durations with no step beside ones in runs plan as each alone (#1680)."""
        grids = [get_coord(start=x * ONE_MS, step=ONE_MS, shape=(2,)) for x in (10, 14)]
        times = [np.array([2, 5, 6]) * ONE_MS, concat_coords(*grids)]
        patches = [
            dc.Patch(data=np.zeros(len(x)), coords={"time": x}, dims=("time",))
            for x in times
        ]
        alone = [dc.spool([x]) for x in patches]
        got = list(dc.spool(patches).chunk(time=2 * ONE_MS))
        expected = [y for x in alone for y in x.chunk(time=2 * ONE_MS)]
        assert len(got) == len(expected) == 5
        assert all(x.equals(y) for x, y in zip(got, expected, strict=True))
        (gap,) = dc.spool(patches).get_gaps().to_dict("records")
        assert (gap["time_min"], gap["time_max"]) == (11 * ONE_MS, 14 * ONE_MS)

    def test_identity_is_stable(self):
        """
        A gapped patch given again is the same entry.

        The catalog's own `add` is an engine call (rule E): a spool never
        changes under its holder.
        """
        patch = _time_runs_patch(3)
        assert len(dc.spool([patch, patch])) == 1
        spool = dc.spool([patch])
        spool._catalog.add(patch)
        assert len(spool) == len(spool + dc.spool(list(spool))) == 1


@pytest.mark.wasm_skip
class TestChunkKeepsHoles:
    """Without tolerance, chunk never joins across a hole; with it, it refits."""

    def test_tolerance_refits_and_fill_value_fills(self):
        """A wide tolerance spreads labels over a hole; fill_value fills it."""
        spool = dc.spool([_time_runs_patch(2, samples=100)])
        assert len(spool.chunk(time=None)) == 2
        with pytest.warns(UserWarning, match="gap"):
            joined = spool.chunk(time=None, tolerance=100_000)
        assert len(joined) == 1
        assert joined[0].get_coord("time").evenly_sampled
        assert len(joined[0].get_coord("time")) == 200
        assert joined.get_gaps().empty
        with warnings.catch_warnings():  # a fill spreads no labels, so no warning
            warnings.simplefilter("error")
            filled = spool.fill_gaps("time")
        assert len(filled) == 1 and filled.get_gaps().empty
        assert filled[0].get_coord("time").evenly_sampled
        assert len(filled[0].get_coord("time")) > 200

    def test_rechunks_keep_a_later_segment(self):
        """Members of a later segment count from its first label (#1659)."""
        runs = [get_coord(start=x, step=1.0, shape=(6,)) for x in (0.0, 10.5)]
        data = np.arange(12.0)[None]
        coords = {"distance": [0], "time": concat_coords(*runs)}
        patch = dc.Patch(data=data, coords=coords, dims=DIMS)
        spool = dc.spool([patch]).chunk(time=4, keep_partial=True)
        spool = spool.chunk(time=2.5, keep_partial=True).chunk(time=None)
        assert list(spool) == list(patch.split_gaps())

    def test_rechunks_keep_a_later_segment_in_other_units(self):
        """A converted member's segment counts from its first label (#1659)."""
        coords = {"distance": np.arange(6.0), "time": np.arange(2.0)}
        metres = dc.Patch(data=np.zeros((6, 2)), coords=coords, dims=DIMS)
        metres = metres.set_units(distance="m")
        runs = [get_coord(start=x, step=1.0, shape=(3,)) for x in (6.0, 10.3)]
        segments = metres.update_coords(distance=concat_coords(*runs))
        feet = segments.set_units(distance="m").convert_units(distance="ft")
        spool = dc.spool([metres, feet]).chunk(distance=3, keep_partial=True)
        spool = spool.chunk(distance=4, keep_partial=True).chunk(distance=None)
        labels = [x.get_array("distance") for x in spool]
        assert np.allclose(np.concatenate(labels), [*range(9), 10.3, 11.3, 12.3])

    @pytest.mark.parametrize(
        ("runs", "order"),
        [
            ([(5.0, -1.0, 3), (0.0, -1.0, 2)], -1),
            ([(T0, ONE_MS, 3), (T0 + 6_370_000 * ONE_NS, ONE_MS, 3)], 1),
        ],
    )
    def test_pieces_untouched(self, runs, order):
        """Descending runs, or runs off each other's lattice, come back as given."""
        runs = [get_coord(start=x, step=y, shape=(n,)) for x, y, n in runs]
        time = concat_coords(*runs)
        data = np.arange(float(len(time)))[None]
        patch = dc.Patch(data=data, coords={"distance": [0], "time": time}, dims=DIMS)
        out = list(dc.spool([patch]).chunk(time=None))
        assert len(out) == 2
        assert out == list(patch.split_gaps())[::order]
        # a tolerance spanning the hole joins the runs onto one grid
        with pytest.warns(UserWarning, match="gap"):
            (joined,) = dc.spool([patch]).chunk(time=None, tolerance=10)
        coord = joined.get_coord("time")
        assert coord.evenly_sampled and len(coord) == len(time)
        assert {coord.min(), coord.max()} == {time.min(), time.max()}

    def test_overlapping_members(self):
        """Overlapping members join."""
        coords = {"distance": [0], "time": [0.0, 1, 2]}
        first = dc.Patch(data=np.zeros((1, 3)), coords=coords, dims=DIMS)
        overlapping = first.update_coords(time=np.array([1.0, 2, 3]))
        assert len(dc.spool([first, overlapping]).chunk(time=None)) == 1

    @pytest.mark.parametrize(
        ("step", "cuts", "count"),
        [
            ((1, 1024), (30, 30), 1),
            ((1, 1024), (30, 31), 2),
        ],
    )
    def test_exact_grids_join_on_their_lattice(self, step, cuts, count):
        """Exact grids join only where no position is missing."""
        t0 = np.datetime64("2020-01-01T00:00:00")
        full = get_coord(start=t0, step=step, shape=(60,))
        pieces = full[: cuts[0]], full[cuts[1] :]
        patches = [
            dc.Patch(data=np.zeros(len(x)), coords={"time": x}, dims=("time",))
            for x in pieces
        ]
        chunked = dc.spool(patches).chunk(time=None, max_shift=0)
        assert len(chunked) == count
        if count == 1:
            assert chunked[0].get_coord("time") == full

    @pytest.mark.parametrize("shift", [0.0, 0.3, 0.6])
    @pytest.mark.parametrize("seed", range(8))
    def test_rows_are_what_chunk_yields(self, seed, shift):
        """Outputs are one run per dim; the plan counts what it yields."""
        rng = np.random.default_rng(seed)
        count = int(rng.integers(1, 5))
        gaps = rng.integers(1, 8, size=count)
        starts = np.cumsum(np.r_[0, 20 + gaps[:-1]])
        pieces = [get_coord(start=float(x), step=1.0, shape=(20,)) for x in starts]
        coords = {"distance": [0], "time": concat_coords(*pieces)}
        data = rng.random((1, 20 * count))
        patch = dc.Patch(data=data, coords=coords, dims=DIMS)
        # a member shifted a fraction of a step lies on another lattice
        later = patch.update_coords(time_min=float(starts[-1]) + 20 + shift)
        length = [None, 5.0, 13.0][int(rng.integers(3))]
        tolerance = float(rng.choice([1.5, 10.0, 100.0]))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # gaps tolerance joins
            chunked = dc.spool([patch, later]).chunk(time=length, tolerance=tolerance)
            yielded = list(chunked)
        assert all(x.get_coord(d).runs_count == 1 for x in yielded for d in x.dims)
        assert len(chunked) == len(yielded) == len(dc.spool(yielded))


def _numbered_patch(rate, count, **coords):
    """A patch at this many samples a second, each sample its number."""
    time = get_coord(start=T0, step=(1, rate), shape=(count,))
    coords = {"time": time} | {x: ("time", y) for x, y in coords.items()}
    return dc.Patch(np.arange(count), coords=coords, dims=("time",))


def _numbers(spool):
    """Each patch's samples, after a check that each kept its label."""
    out = tuple(x.data.tolist() for x in spool)
    whole = np.arange(max(x[-1] for x in out) + 1)
    labels = get_coord(start=T0, step=(1, 1024), shape=whole.shape).values
    for patch, numbers in zip(spool, out, strict=True):
        assert patch.get_array("time").tolist() == labels[numbers].tolist()
    return out


@pytest.mark.wasm_skip
class TestSegmentsBetweenNanoseconds:
    """Plans count a segment on its own step, which the index holds rounded."""

    # 1024 Hz without the third of six windows of 64 samples
    windows = tuple([*range(x, x + 64)] for x in range(0, 384, 64) if x != 128)
    segments = ([*range(128)], [*range(192, 384)])

    @pytest.fixture(params=["patch", "file", "concatenation", "selection"])
    def spool(self, request, tmp_path):
        """One patch of two segments: held, read, planned, or cut by a flag."""
        good = np.repeat([1, 0, 1], [128, 64, 192])
        patch = _numbered_patch(1024, 384, good=good)
        if request.param == "selection":
            return dc.spool(patch).select(good=(1, 1))
        parts = dc.spool(
            [patch.select(time=x, samples=True) for x in [(0, 128), (192, None)]]
        )
        out = parts.concatenate(time=None)
        if request.param == "concatenation":
            return out
        if request.param == "file":
            return dc.spool(spool_to_directory(out, path=tmp_path)).update()
        return dc.spool(list(out))

    def test_windows(self, spool):
        """Each window holds the samples of its length, after the gap too (#1921)."""
        assert _numbers(spool.chunk(time=1 / 16)) == self.windows

    def test_planned_again(self, spool):
        """Merging or windowing planned stretches loses no sample."""
        windows, merged = spool.chunk(time=1 / 16), spool.chunk(time=None)
        assert _numbers(windows.chunk(time=None)) == self.segments
        assert _numbers(merged) == self.segments
        assert _numbers(merged.chunk(time=1 / 16)) == self.windows

    def test_selected_window(self, spool):
        """Windows of an explicitly selected one lose no sample."""
        ends = _numbered_patch(1024, 384).get_array("time")[[192, 383]]
        windows = spool.select(time=ends[None]).chunk(time=1 / 16)
        assert _numbers(windows) == self.windows[2:]

    @pytest.mark.parametrize("verb", ["chunk", "concatenate"])
    def test_every_third_sample(self, verb):
        """The ends of windows are labels where a flag leaves a coarser step."""
        patch = _numbered_patch(300, 40, third=np.arange(40) % 3)
        spool = dc.spool(patch).select(third=(0, 0))
        spool = getattr(spool, verb)(time=None).chunk(time=9 / 300, keep_partial=True)
        assert [x for y in spool for x in y.data] == [*range(0, 40, 3)]
        ends = [pd.Timestamp(x.get_array("time")[-1]) for x in spool]
        assert spool.get_contents()["time_max"].tolist() == ends

    def test_float_labels(self):
        """A selection of joined float labels plans on their step, not its bounds."""
        patch = dc.Patch(np.arange(30), {"time": np.arange(30) * 0.2}, ("time",))
        parts = [patch.select(time=x, samples=True) for x in [(0, 17), (17, None)]]
        spool = dc.spool(parts).concatenate(time=None, conflict="keep_first")
        merged = spool.select(time=(0.8, 4.15)).chunk(time=None)
        (out,) = merged.select(time=(10, 14), samples=True)
        assert out.data.tolist() == [14, 15, 16, 17]

    @pytest.mark.parametrize("rate", [300, 1024])
    def test_cut_of_windows(self, rate):
        """A cut joins windows on the coarser step a flag leaves."""
        patch = _numbered_patch(rate, 40, half=np.arange(40) % 2)
        spool = dc.spool(patch).select(half=(0, 0))
        ends = patch.get_array("time")[[4, 30]]
        for plan in (spool, spool.chunk(time=5 / rate, keep_partial=True)):
            (out,) = plan.cut(time=ends[None])
            assert out.data.tolist() == [*range(4, 31, 2)]

    @pytest.mark.parametrize("rate", [300, 44_100, 48_000])
    def test_range_from_a_dropped_sample(self, rate):
        """A range of merged samples begins on one the flag kept."""
        patch = _numbered_patch(rate, 21, half=np.arange(21) % 2)
        labels = patch.get_array("time")
        merged = dc.spool(patch).select(half=(0, 0)).chunk(time=None)
        view = merged.select(time=(labels[3], labels[10]))
        for length, count in ((18, 1), (4, 2)):
            out = list(view.chunk(time=length / rate, keep_partial=True))
            assert len(out) == count
            assert [y for x in out for y in x.data] == [4, 6, 8, 10]
            for part in out:
                assert np.array_equal(part.get_array("time"), labels[part.data])

    @pytest.mark.parametrize("rate", [300, 44_100, 48_000])
    def test_fill_of_merged_samples(self, rate):
        """A fill keeps every sample a flag kept, where none is missing."""
        patch = _numbered_patch(rate, 13, half=np.arange(13) % 2)
        patch = patch.select(time=(1, 13), samples=True)
        merged = dc.spool(patch).select(half=(0, 0)).chunk(time=None)
        (out,) = merged.fill_gaps(time=None, fill_value=-1)
        assert out.data.tolist() == [*range(2, 13, 2)]
        assert np.array_equal(out.get_array("time"), patch.get_array("time")[1::2])

    @pytest.mark.parametrize("rate", [300, 44_100, 48_000])
    def test_windows_of_windows(self, rate):
        """Windows of windows keep every sample of a range over two patches."""
        patch = _numbered_patch(rate, 24)
        labels = patch.get_array("time")
        parts = [patch.select(time=x, samples=True) for x in ((0, 10), (10, 24))]
        spool = dc.spool(parts).select(time=(labels[1], labels[23]))
        for count in (10, 4):
            spool = spool.chunk(time=count / rate, keep_partial=True)
        want = [[*range(x, min(x + 4, 24))] for x in range(1, 24, 4)]
        assert [x.data.tolist() for x in spool] == want
        for part in spool:
            assert np.array_equal(part.get_array("time"), labels[part.data])

    @pytest.mark.parametrize("number", [127, 300])
    def test_one_label(self, spool, number):
        """A range of one label finds its sample in a planned stretch."""
        (label,) = _numbered_patch(1024, 384).get_array("time")[[number]]
        for plan in (spool.chunk(time=None), spool.chunk(time=1 / 16)):
            view = plan.select(time=(label, label))
            assert _numbers(view.chunk(time=None)) == ([number],)

    def test_files_read(self, tmp_path):
        """Chunk opens a file with gaps once, and cut none its windows don't meet."""
        first = _numbered_patch(1024, 60)
        labels, kept = first.get_array("time"), np.ones(60, dtype=bool)
        kept[8:11] = kept[27:32] = False
        first = first.select(time=kept)
        later = [first.update_coords(time_min=T0 + x * ONE_SECOND) for x in (1, 2)]
        dc.write(dc.spool([first, later[0]]), tmp_path / "0.h5", "DASDAE")
        dc.write(later[1], tmp_path / "1.h5", "DASDAE")
        spool = dc.spool(tmp_path).update()
        for view, count in (
            (spool[:2], 6),
            (spool.select(time=tuple(labels[[0, 26]])), 2),
        ):
            with mock.patch.object(dc, "scan_payloads", wraps=dc.scan_payloads) as scan:
                assert len(view.chunk(time=None)) == count
            assert scan.call_count == 1
        (tmp_path / "1.h5").unlink()
        (out,) = spool.cut(time=labels[None, [32, 45]])
        assert out.data.tolist() == [*range(32, 46)]

    def test_segments_between_each_others_labels(self):
        """A segment keeps its own labels where it is on no other's grid."""
        first = _numbered_patch(1024, 8)
        start = first.get_coord("time").max() + 7_123_457 * ONE_NS
        later = first.update_coords(time_min=start).new(data=np.arange(8, 16))
        (patch,) = dc.spool([first, later]).concatenate(time=None)
        spool = dc.spool([patch]).chunk(time=4 / 1024)
        for number, label in enumerate(patch.get_array("time")):
            view = spool.select(time=(label, label))
            assert [x.data.tolist() for x in view.chunk(time=None)] == [[number]]


@pytest.mark.wasm_skip
class TestSpoolFillGaps:
    """Spool.fill_gaps fills lazily, and chunk and cut join across what it filled."""

    def test_fills_gaps_up_to_the_size(self, gappy_spool):
        """Gaps up to the size join into one patch; wider ones stay apart."""
        assert len(gappy_spool.fill_gaps(time=0.5)) == len(gappy_spool)
        (filled,) = gappy_spool.fill_gaps(time=2)
        step = gappy_spool[0].get_coord("time").step
        assert filled.get_coord("time").step == step
        holes = np.isnan(filled.data).all(axis=filled.get_axis("distance") or 0)
        assert holes.sum() == 3 * (ONE_SECOND // step)

    def test_chunk_joins_across_the_fill(self, gappy_spool):
        """A later chunk cuts the filled stretch into whole windows."""
        chunked = gappy_spool.fill_gaps("time").chunk(time=4)
        expected = dc.spool([gappy_spool.fill_gaps("time")[0]]).chunk(time=4)
        assert len(chunked) == len(expected)
        for got, want in zip(chunked, expected, strict=True):
            np.testing.assert_array_equal(got.data, want.data)  # NaN where
            coord = got.get_coord("time")
            assert coord == want.get_coord("time")
            assert segment_layout(coord) == segment_layout(want.get_coord("time"))

    def test_one_sample_windows_inside_a_gap(self):
        """A one-sample window inside a filled gap holds the fill, not a neighbour."""
        times = [get_coord(start=x, step=1.0, shape=(2,)) for x in (0.0, 4.0)]
        patches = [
            dc.Patch(
                data=x.values[None], coords={"distance": [0], "time": x}, dims=DIMS
            )
            for x in times
        ]
        chunked = dc.spool(patches).fill_gaps("time").chunk(time=1)
        values = [x.data[0, 0] for x in chunked]
        np.testing.assert_array_equal(values, [0.0, 1.0, np.nan, np.nan, 4.0, 5.0])

    def test_empty_spool(self, gappy_spool):
        """Filling a spool a selection emptied gives an empty spool."""
        empty = gappy_spool.select(time=(None, T0 - ONE_SECOND))
        assert not len(empty.fill_gaps("time"))
        assert not len(empty.fill_gaps("time").chunk(time=1))

    @staticmethod
    def _mixed(dtype):
        """A float64 patch, then one of ``dtype`` after a seven-sample gap."""
        patches = [
            dc.Patch(
                data=np.arange(3, dtype=y)[None],
                coords={
                    "distance": [0],
                    "time": get_coord(start=x, step=1.0, shape=(3,)),
                },
                dims=DIMS,
            )
            for x, y in ((0.0, np.float64), (10.0, dtype))
        ]
        return dc.spool(patches).fill_gaps("time")

    def test_all_fill_window_is_not_its_donors_dtype(self):
        """A window only of fill takes the stretch's dtype, not a neighbour's."""
        chunked = self._mixed(np.int32).chunk(time=3)
        for fill in (chunked[1], chunked[2]):  # an int32 patch is nearest the second
            assert fill.data.dtype == np.float64 and np.isnan(fill.data).all()

    def test_trimmed_window_takes_its_rows_dtype(self):
        """A cut holding only a narrower patch loads as the fill states it."""
        filled = self._mixed(np.float32)
        (got,) = filled.cut(time=[[10.0, 12.0]])
        (want,) = dc.spool(list(filled)).cut(time=[[10.0, 12.0]])
        assert got.data.dtype == want.data.dtype == np.float64

    @pytest.mark.parametrize("conflict", ["keep_first", "drop"])
    def test_windows_keep_the_fill_conflict_policy(self, gappy_spool, conflict):
        """Windows of a fill carry the attrs the fill settled for its stretch."""
        spool = dc.spool([x.update_attrs(gain=i) for i, x in enumerate(gappy_spool)])
        filled = spool.fill_gaps("time", conflict=conflict)
        (expected,) = {x.attrs.get("gain") for x in filled}
        windows = [[spool[1].get_coord("time").min(), None]]
        for out in (filled.chunk(time=4), filled.cut(time=windows)):
            assert {x.attrs.get("gain") for x in out} == {expected}

    @pytest.mark.parametrize(
        "kwargs", [{"tolerance": 3}, {"tolerance": 3, "max_shift": 0.01}]
    )
    def test_chunk_keeps_its_own_seam_test(self, kwargs):
        """A chunk's tolerance and max_shift join the fill's outputs, as filled."""
        spool = random_spool(time_gap=np.timedelta64(6, "ms"), length=3)
        filled = spool.fill_gaps(time=0.001)
        with suppress_warnings(UserWarning):
            got = filled.chunk(time=None, **kwargs)
            want = dc.spool(list(filled)).chunk(time=None, **kwargs)
        assert len(got) == len(want) == 1
        for out, expected in zip(got, want, strict=True):
            assert out.get_coord("time") == expected.get_coord("time")
            np.testing.assert_array_equal(out.data, expected.data)

    def test_window_reads_only_the_members_it_reaches(self, gappy_spool, tmp_path):
        """
        Loading a window reads the files it reaches, not the whole stretch,
        so the files it does not reach can be gone.
        """
        for number, patch in enumerate(gappy_spool):
            patch.io.write(tmp_path / f"{number}.h5", "DASDAE")
        filled = dc.spool(tmp_path).update(progress=None).fill_gaps("time")
        for number in range(1, len(gappy_spool)):  # the window is in the first
            (tmp_path / f"{number}.h5").unlink()
        start = gappy_spool[0].get_coord("time").min()
        window = start + np.array([[1, 2]]) * ONE_SECOND
        (out,) = filled.cut(time=window)
        assert not np.isnan(out.data).any()

    def test_chunk_plans_once_onto_the_files(self, gappy_spool, monkeypatch):
        """
        A chunk of a fill is one plan, its windows loading from the files.

        A performance guard that keeps its spy: a second plan gives the
        same patches, only slower, so the count of plans is its only
        witness.
        """
        plans = []
        build = spool_module.build_chunk_plan

        def counted(*args, **kwargs):
            plans.append(kwargs)
            return build(*args, **kwargs)

        monkeypatch.setattr(spool_module, "build_chunk_plan", counted)
        filled = gappy_spool.fill_gaps("time")
        chunked = filled.chunk(time=4)
        assert len(plans) == 1
        assert filled._catalog._built is None  # the fill's own was never built
        paths = chunked._catalog.resolver.member_rows["source_path"].astype(str)
        assert not paths.str.startswith("plan://").any()
        assert len(chunked) == len(filled.chunk_plan(time=4).outputs)

    @pytest.mark.parametrize("start", [0.0, 1e9])
    def test_float_grid_windows(self, start):
        """Windows of a float grid whose step no float holds keep its samples."""
        full = get_coord(start=start, step=0.1, shape=(60,))

        def make(part):
            coords = {"distance": [0], "x": full[part]}
            return dc.Patch(
                data=np.arange(60.0)[part][None], coords=coords, dims=("distance", "x")
            )

        filled = dc.spool([make(slice(0, 20)), make(slice(25, 60))]).fill_gaps("x")
        chunks = filled.chunk(x=1.0, keep_partial=True)
        data = np.concatenate([x.data[0] for x in chunks])
        labels = np.concatenate([x.get_coord("x").values for x in chunks])
        np.testing.assert_allclose(labels, full.values, rtol=0, atol=1e-6)
        assert np.isnan(data[20:25]).all() and np.array_equal(
            data[25:], np.arange(25.0, 60)
        )
        (cut,) = filled.cut(x=np.array([[full[18], full[27]]]))
        assert cut.shape == (1, 10) and np.isnan(cut.data[0, 2:7]).all()

    @pytest.mark.parametrize(
        ("start", "step", "window"),
        [
            (1e9, 0.1, 3.7),
            (1e9, 0.001, 0.01),
            (1.7e9, 1.0209523, 10.209523),
            (1e4, 0.001, 0.037),
            (1e6, 0.001, 0.01),
            (0.0, 0.25, 2.5),
        ],
    )
    def test_float_windows_match_filled_patch(self, start, step, window):
        """Windows of a fill hold, sample for sample, those of the filled patch."""
        full = get_coord(start=start, step=step, shape=(600,))

        def make(part):
            coords = {"x": full[part], "distance": np.arange(2.0)}
            data = np.arange(600.0)[part][:, None] * np.ones((1, 2))
            return dc.Patch(data=data, coords=coords, dims=("x", "distance"))

        parts = (slice(0, 200), slice(207, 400), slice(450, 600))
        filled = dc.spool([make(x) for x in parts]).fill_gaps("x")
        expected = dc.spool([filled[0]]).chunk(x=window, keep_partial=True)
        out = filled.chunk(x=window, keep_partial=True)
        assert len(out) == len(expected)
        for got, want in zip(out, expected, strict=True):
            np.testing.assert_array_equal(got.data, want.data)
            assert got.get_coord("x") == want.get_coord("x")

    @pytest.mark.parametrize("timed", [False, True])
    @pytest.mark.parametrize(
        "select",
        [
            dict(time=(1.05, -1.05), relative=True),
            dict(time=(1.05, 203.95)),  # bounds between samples
            dict(time=(1, -1), samples=True),
        ],
    )
    def test_windows_over_a_selection_match_the_fill(self, select, timed):
        """Windows of a selection's fill are those of the materialized fill."""
        conv = dc.to_datetime64 if timed else float
        step = dc.to_timedelta64(1.0) if timed else 1.0
        patches = [
            dc.Patch(
                data=np.arange(100.0)[None] + start,
                coords={
                    "distance": [0],
                    "time": get_coord(start=conv(start), step=step, shape=(100,)),
                },
                dims=("distance", "time"),
            )
            for start in (0.0, 105.0)
        ]
        if not select.get("relative") and not select.get("samples"):
            select = dict(time=tuple(conv(x) for x in select["time"]))
        view = dc.spool(patches).select(**select)
        filled = view.fill_gaps(time=10)
        expected = dc.spool(list(filled)).chunk(time=20, keep_partial=True)
        out = filled.chunk(time=20, keep_partial=True)
        assert len(out) == len(expected)
        for got, want in zip(out, expected, strict=True):
            np.testing.assert_array_equal(got.data, want.data)
            assert got.get_coord("time") == want.get_coord("time")

    def test_gap_window_takes_its_own_stretch(self):
        """A window of only fill describes, and loads from, its own stretch."""

        def make(start, count, station, channels=2):
            coords = {
                "time": get_coord(start=float(start), step=0.01, shape=(count,)),
                "distance": np.arange(channels) * 1.0,
            }
            data = np.zeros((count, channels))
            attrs = {"station": station}
            return dc.Patch(data=data, coords=coords, dims=tuple(coords), attrs=attrs)

        spool = dc.spool([make(0, 100, "A"), make(10.0, 50, "A"), make(0, 300, "B", 3)])
        out = spool.fill_gaps("time").chunk(time=1)
        rows = out.get_contents()
        for station, patch in zip(rows["station"], out, strict=True):
            assert patch.attrs.station == station
            assert patch.shape[1] == (2 if station == "A" else 3)

    @pytest.mark.parametrize("fill_value", [np.nan, None])
    @pytest.mark.parametrize("offset", [0.0, 0.3, -0.3, 0.45])
    @pytest.mark.parametrize("missing", [0, 1, 2, 3])
    @pytest.mark.parametrize(
        "size", [None, {"x": 1}, {"x": 2}, {"x": 2.4}, {"x": 2, "samples": True}]
    )
    def test_matches_patch_fill(self, offset, missing, size, fill_value):
        """A spool fills each seam exactly where the joined patch fills it."""
        first = get_coord(start=0.0, step=1.0, shape=(10,))
        second = get_coord(start=10.0 + missing + offset, step=1.0, shape=(6,))

        def make(coord, start=0.0):
            data = np.arange(len(coord)) + start
            return dc.Patch(data=data, coords={"x": coord}, dims=("x",))

        kwargs = {"x": None} if size is None else size
        spool = dc.spool([make(first), make(second, 10.0)])
        joined = make(concat_coords(first, second))
        with suppress_warnings(UserWarning):
            want = joined.fill_gaps(**kwargs, fill_value=fill_value).split_gaps()
            got = spool.fill_gaps(**kwargs, fill_value=fill_value)
        assert len(got) == len(want) == len(got.get_contents())
        for out, expected in zip(got, want, strict=True):
            np.testing.assert_array_equal(out.data, expected.data)  # NaN where
            coord, other = out.get_coord("x"), expected.get_coord("x")
            assert coord == other and segment_layout(coord) == segment_layout(other)

    @pytest.mark.parametrize("labels", [[20.0, 21.2, 29.9, 31.0], [20, 21.2, 22.9, 24]])
    def test_labels_beside_an_unfilled_gap_load(self, labels):
        """A patch of labels no fill reaches loads, alone or in windows."""

        def make(coord):
            coords = {"time": coord, "distance": np.arange(2.0)}
            return dc.Patch(
                data=np.ones((len(coord), 2)), coords=coords, dims=tuple(coords)
            )

        labels = get_coord(data=np.array(labels))
        grid = get_coord(start=0.0, step=1.0, shape=(10,))
        spool = dc.spool([make(grid), make(labels)])
        assert [x.shape for x in spool.fill_gaps(time=2)] == [(10, 2), (4, 2)]
        assert [x.shape for x in dc.spool([make(labels)]).fill_gaps("time")] == [(4, 2)]
        windows = spool.fill_gaps(time=2).chunk(time=5, keep_partial=True)
        assert sum(x.shape[0] for x in windows) == 14

    def test_conflict(self):
        """Attrs the patches state differently follow the fill's conflict."""
        times = [get_coord(start=x, step=1.0, shape=(5,)) for x in (0.0, 7.0)]
        patches = [
            dc.Patch(
                data=np.ones(5), coords={"time": t}, dims=("time",), attrs={"gain": tag}
            )
            for t, tag in zip(times, (1.0, 2.0), strict=True)
        ]
        with pytest.raises(CoordMergeError, match="gain"):
            list(dc.spool(patches).fill_gaps("time"))
        (out,) = dc.spool(patches).fill_gaps("time", conflict="keep_first")
        assert out.attrs.gain == 1.0 and out.shape == (12,)

    @pytest.mark.parametrize("size", [-1, 2.5])
    def test_samples_must_be_a_count(self, gappy_spool, size):
        """A sample size is a whole number, never negative."""
        with pytest.raises(ParameterError, match="non-negative integer"):
            gappy_spool.fill_gaps(time=size, samples=True)

    @pytest.mark.parametrize("snap", [False, True])
    def test_steps_parts_per_million_apart_fill(self, snap):
        """Files whose steps differ by ppm fill on the first's, as a patch does."""
        base, start, patches = dc.get_example_patch(), T0, []
        for num, step in enumerate([4_000_000, 4_000_010, 3_999_990]):
            coord = get_coord(start=start, step=step * ONE_NS, shape=(2000,))
            if snap:  # jittered labels, each file snapped to its own step
                jitter = np.random.default_rng(num).integers(-400_000, 400_000, 2000)
                coord = get_coord(data=coord.values + jitter * ONE_NS)
            patches.append(base.update_coords(time=coord))
            start = coord.max() + step * ONE_NS
        spool = dc.spool(patches).snap_coords("time") if snap else dc.spool(patches)
        with suppress_warnings(UserWarning):
            (out,) = spool.fill_gaps(time=1)
            (whole,) = spool.fill_gaps("time")  # files chunk(time=None) joins
            want = spool.concatenate(time=None)[0].fill_gaps("time")
        assert out.shape == whole.shape == want.shape == (300, 6000)
        assert out.get_coord("time") == want.get_coord("time")
        assert out.get_coord("time").step == spool[0].get_coord("time").step

    def test_step_change_across_a_fill_raises(self):
        """Samples on another step across a filled gap raise, as on a patch."""
        coords = [
            get_coord(start=0.0, step=1.0, shape=(10,)),
            get_coord(start=12.0, step=1.5, shape=(6,)),
        ]
        patches = [
            dc.Patch(data=np.ones(len(x)), coords={"x": x}, dims=("x",)) for x in coords
        ]
        joined = dc.Patch(
            data=np.ones(16), coords={"x": concat_coords(*coords)}, dims=("x",)
        )
        with pytest.raises(CoordError, match="Resample or snap"):
            joined.fill_gaps("x")
        with pytest.raises(CoordError, match="smaller size, select first, or resamp"):
            len(dc.spool(patches).fill_gaps("x"))  # it plans as it is asked

    @pytest.mark.parametrize("kwargs", [{}, {"time": 1, "distance": 1}])
    def test_one_dimension(self, gappy_spool, kwargs):
        """Filling names exactly one dimension."""
        with pytest.raises(ParameterError, match="one dimension"):
            gappy_spool.fill_gaps(**kwargs)

    @pytest.mark.parametrize("method", ["chunk", "chunk_plan"])
    def test_chunk_refuses_fill_value(self, gappy_spool, method):
        """Chunk never fills, and names the method which does."""
        with pytest.raises(ParameterError, match=r"Spool\.fill_gaps"):
            getattr(gappy_spool, method)(time=None, tolerance=10, fill_value=np.nan)

    @pytest.mark.parametrize("size", [3, 4])
    @pytest.mark.parametrize("rate", [1024, 2048, 4096])
    def test_windows_of_rounded_labels(self, rate, size):
        """Windows of labels rounded to nanoseconds keep every sample (#2037)."""
        numbers = np.arange(26)
        time = T0 + np.round(numbers * 1e9 / rate).astype("m8[ns]")
        spool = dc.spool(dc.Patch(numbers * 1.0, {"time": time}, ("time",)))
        windows = spool.chunk(time=size / rate, keep_partial=True)
        (filled,) = windows.fill_gaps(time=None)
        assert filled.data.tolist() == numbers.tolist()
        again = windows.chunk(time=3 / rate, keep_partial=True)
        assert np.concatenate([x.data for x in again]).tolist() == numbers.tolist()

    @pytest.mark.parametrize("rate", [100, 300, 44_100])
    @pytest.mark.parametrize("reverse", [False, True])
    def test_one_sample_of_a_fill(self, reverse, rate):
        """One sample selected from a fill is that sample, not the fill (#2038)."""
        patch = _numbered_patch(rate, 6) * 1.0
        patch = patch.flip("time") if reverse else patch
        filled = dc.spool(patch).fill_gaps(time=None)
        for label, number in zip(patch.get_array("time"), patch.data, strict=True):
            (out,) = filled.select(time=(label, label))
            assert out.data.tolist() == [number]

    @pytest.mark.parametrize("reverse", [False, True])
    def test_windows_either_way_along_time(self, reverse):
        """Windows hold the samples whose labels fall inside, falling or rising."""
        patch = _numbered_patch(300, 6)
        patch = patch.flip("time") if reverse else patch
        out = dc.spool(patch).chunk(time=2 / 300, keep_partial=True)
        numbers = [5, 4, 3, 2, 1, 0] if reverse else [0, 1, 2, 3, 4, 5]
        wanted = [numbers[:3], numbers[3:5], numbers[5:]]
        assert [x.data.tolist() for x in out] == wanted

    @pytest.mark.parametrize("stored", [False, True])
    @pytest.mark.parametrize(
        "then",
        [
            lambda x: x,
            lambda x: x.chunk(x=6),
            lambda x: x.cut(x=[[3, 8], [11, 21]]),
            lambda x: x.fill_gaps(x=2),
        ],
    )
    def test_fill_a_filled_spool(self, stored, then, tmp_path):
        """Longer gaps are filled after short ones, as in one go (#2057)."""
        patches = [
            dc.Patch(np.arange(*ends) * 1.0, {"x": np.arange(*ends)}, ("x",))
            for ends in ((0, 5), (7, 12), (20, 25))
        ]
        spool = _stored(patches, tmp_path) if stored else dc.spool(patches)
        once, twice = spool.fill_gaps(x=10), spool.fill_gaps(x=4).fill_gaps(x=10)
        assert len(spool.fill_gaps(x=4)) == 2 and len(twice) == 1
        for one, two in zip(then(once), then(twice), strict=True):
            assert one.coords == two.coords
            assert np.array_equal(one.data, two.data, equal_nan=True)


class TestCellsOfOutputs:
    """The contents state the bounds of cells where the loaded patch has them."""

    @staticmethod
    def _cells(*time, dtype=float):
        """A patch of cells which state where they start and stop."""
        time = np.array(time, dtype=dtype)
        coords = {
            "time": time,
            "time_start": ("time", time - 0.5),
            "time_stop": ("time", time + 0.5),
        }
        return dc.Patch(time.astype(float), coords, ("time",))

    @staticmethod
    def _held(spool):
        """Whether each patch has the bounds, as its contents state."""
        held = ["time_start" in x.coords.coord_map for x in spool]
        contents = spool.get_contents()
        for name in ("time_start_min", "time_stop_min"):
            stated = contents.get(name, pd.Series(np.nan, contents.index))
            assert stated.notna().tolist() == held
        return held

    @pytest.mark.parametrize(
        ("second", "method"),
        [
            ((3, 4, 5), "chunk"),
            ((3, 4, 5), "fill_gaps"),
            ((5, 6, 7), "fill_gaps"),
        ],
    )
    def test_joined(self, second, method):
        """Joining discards the bounds, so a selection by them is refused."""
        spool = dc.spool([self._cells(0, 1, 2), self._cells(*second)])
        joined = getattr(spool, method)(time=None)
        assert self._held(joined) == [False]
        with pytest.raises(InvalidSpoolQueryError, match="time_start"):
            joined.select(time_start=(1, 3))

    def test_not_joined(self):
        """An output of one patch keeps them beside one which was joined."""
        patches = [self._cells(*np.arange(x, x + 3)) for x in (0, 3, 9)]
        joined = dc.spool(patches).chunk(time=None)
        assert self._held(joined) == [False, True]
        (found,) = joined.select(time_stop=(10, 11))
        assert found.data.tolist() == [10]

    def test_windows_of_a_fill(self):
        """Windows of one recorded sample keep them; one of fill has none."""
        spool = dc.spool([self._cells(0, 1), self._cells(3, 4)]).fill_gaps(time=None)
        windows = spool.chunk(time=1)
        assert self._held(windows) == [True, True, False, True, True]
        assert [x.data.tolist() for x in windows.select(time_start=(0, 3))] == [
            [1],
            [3],
        ]

    def test_irregular(self):
        """Irregular patches which join without a gap keep their cells."""
        times = (range(0, 3), range(3, 6), range(7, 10))
        spool = dc.spool([self._cells(*x, dtype=int) for x in times])
        windows = spool.chunk(time=6, tolerance=2, keep_partial=True)
        with suppress_warnings(UserWarning):
            assert "time_start" in windows[0].coords.coord_map
            assert windows.select(time_start=(0, 1))[0].data.tolist() == [1]

    def test_nothing_to_fill(self):
        """Uneven labels stay as they are; a lone sample is put on its grid."""
        filled = dc.spool(self._cells(0, 1.2, 2.1, 3.4)).fill_gaps(time=None)
        assert "time_start" in filled[0].coords.coord_map
        assert "time_start_min" in filled.get_contents()
        lone = self._cells(0, 1, 2).select(time=(1, 1))
        assert self._held(dc.spool(lone).fill_gaps(time=None)) == [False]

    def test_planned_anew(self):
        """A patch cut from a join and planned again has its own."""
        joined = dc.spool([self._cells(0, 1, 2), self._cells(3, 4, 5)]).chunk(time=None)
        again = joined.select(time=(0, 2)).chunk(time=None)
        assert self._held(again) == [True]
        (found,) = again.select(time_start=(0, 2))
        assert found.data.tolist() == [1, 2]


class TestSelectBesideFilled:
    """A filled spool finds patches by the coordinates beside what it filled."""

    @staticmethod
    def _patch(time, good):
        """A patch of its times, with a flag and an even coordinate beside them."""
        time = np.asarray(time, dtype=float)
        coords = {
            "time": time,
            "good": ("time", np.asarray(good)),
            "depth": ("time", 10 * time[0] + 2.0 * np.arange(len(time))),
        }
        return dc.Patch(time, coords, ("time",))

    @staticmethod
    def _assert_as_loaded(spool, **select):
        """The spool states and selects as one of its loaded patches does."""
        loaded = dc.spool(list(spool))
        ends = [f"{x}_{y}" for x in ("good", "depth") for y in ("min", "max", "step")]
        got, want = (x.get_contents()[ends].astype(float) for x in (spool, loaded))
        np.testing.assert_array_equal(got, want)
        got, want = (
            [x.data.tolist() for x in y.select(**select)] for y in (spool, loaded)
        )
        assert got == want
        return got

    @staticmethod
    def _assert_found(spool, **select):
        """The spool keeps the samples its loaded patches would."""
        loaded = dc.spool(list(spool))
        got, want = (
            [y.data.tolist() for y in x.select(**select)] for x in (spool, loaded)
        )
        assert got == want
        return got

    @pytest.fixture(params=["memory", "directory"])
    def windows(self, request, tmp_path):
        """Windows of two samples over a filled gap; two are partly filled."""
        flags = ([0, 1, 2], [1.0, 0, 1]), ([5, 6, 7], [1.0, 0, 1])
        patches = [self._patch(*x).drop_coords("depth") for x in flags]
        spool = _stored(patches, tmp_path if request.param == "directory" else None)
        return spool.fill_gaps(time=None).chunk(time=2)

    def test_partly_filled_windows(self, windows):
        """A window holding filled samples is kept for the recorded ones."""
        assert self._assert_found(windows, good=(1, 1)) == [[0], [2], [5], [7]]
        assert self._assert_found(windows, good=(0, 0)) == [[1], [6]]

    def test_plans_after_partly_filled_windows(self, windows):
        """Plans go on from the samples such a selection leaves."""
        view = windows.select(good=(1, 1))
        assert [x.data.tolist() for x in view.chunk(time=None)] == [[0], [2], [5], [7]]
        assert [x.data.tolist() for x in view.cut(time=[[0, 6]])] == [[0], [2], [5]]
        # one flag states no step and two do, so by default they don't merge
        (out,) = view.fill_gaps(time=None, conflict="keep_first")
        wanted = [0, np.nan, 2, np.nan, np.nan, 5, np.nan, 7]
        assert np.array_equal(out.data, wanted, equal_nan=True)

    def test_plans_after_windows_planned_twice(self):
        """A plan over a fill's outputs knows of the filled samples too."""
        patches = [self._patch(x, [1.0, 0, 1]) for x in ([0, 1, 2], [5, 6, 7])]
        spool = dc.spool([x.drop_coords("depth") for x in patches])
        spool = spool.fill_gaps(time=None).chunk(time=4, max_shift=0.1)
        out = spool.select(good=(0, 1)).chunk(time=None)
        assert [x.data.tolist() for x in out] == [[0, 1, 2], [5, 6, 7]]

    def test_falling_windows(self):
        """Windows of falling times keep the samples on both sides of a gap."""
        time = np.arange(12.0)[::-1]
        patches = [
            dc.Patch(time[x], {"time": time[x], "good": ("time", time[x])}, ("time",))
            for x in (slice(5), slice(-5, None))
        ]
        view = dc.spool(patches).fill_gaps(time=None).chunk(time=4)
        out = view.select(good=(0, 11)).select(time=[[0, 11]])
        assert [x.data.tolist() for x in out] == [[11, 10, 9, 8], [7, 4], [3, 2, 1, 0]]

    def test_step_between_nanoseconds(self):
        """The last of a second's samples is found, though the step is rounded."""
        size = 44_100
        time = get_coord(start=T0, step=(1, size), shape=(size,)).values
        num = np.arange(size) * 1.0
        patches = [
            dc.Patch(num[x], {"time": time[x], "good": ("time", num[x])}, ("time",))
            for x in (slice(3), slice(-3, None))
        ]
        with suppress_warnings(UserWarning):  # labels move onto the rounded step
            view = dc.spool(patches).fill_gaps(time=None).select(good=(size - 1,) * 2)
            chunked = view.chunk(time=None)
            (out,) = chunked
        assert out.data.tolist() == [size - 1]
        assert chunked.get_contents()["time_min"].iloc[0] == out.get_array("time")[0]

    def test_other_coordinate_places_no_fill(self):
        """A coordinate off the filled dimension is found however wide the gap."""
        patches = [
            dc.Patch(
                np.zeros((3, 3)),
                {
                    "time": np.arange(3.0) + start,
                    "distance": np.arange(3.0),
                    "lat": ("distance", [5.0, 8.0, 6.0]),
                    "flag": ("time", [1.0, 0.0, 1.0]),
                },
                ("time", "distance"),
            )
            for start in (0, 1e12)
        ]
        view = dc.spool(patches).fill_gaps(time=None).select(distance=(1, 2))
        row = view.load_coords("lat").get_contents().iloc[0]
        assert (row["lat_min"], row["lat_max"]) == (6, 8)

    @pytest.mark.parametrize("size", [1.5, None])
    @pytest.mark.parametrize(
        ("time", "kept"),
        [([0, 1, 2.1, 3], [0, 1, 3]), ([0, 1, 2, 3], [0, 1, 3]), ([5], [5])],
    )
    def test_nothing_to_fill(self, time, kept, size):
        """Uneven labels, even ones and a single one keep what is beside them."""
        patch = self._patch(time, [1, 1, 0, 1][: len(time)])
        filled = dc.spool(patch).fill_gaps(time=size)
        assert self._assert_as_loaded(filled, good=(1, 1)) == [kept]

    def test_uneven_among_even(self):
        """An uneven patch isn't lost among even ones."""
        times = [0, 1, 2], [3, 4, 5.1, 6], [20, 21, 22]
        patches = [self._patch(x, [1, 0, 1, 1][: len(x)]) for x in times]
        filled = dc.spool(patches).fill_gaps(time=3)
        got = self._assert_as_loaded(filled, good=(1, 1))
        assert got == [[0, 2], [3, 5.1, 6], [20, 22]]

    @pytest.mark.parametrize(
        ("depth", "kept"), [((2, 52), [1, 2, 5, 6]), ((0, 2), [0, 1])]
    )
    def test_over_a_gap(self, depth, kept):
        """A range over a filled gap, or beside it, keeps recorded samples."""
        patches = [self._patch(x, [1.0, 1, 1]) for x in ([0, 1, 2], [5, 6, 7])]
        filled = dc.spool(patches).fill_gaps(time=3)
        assert self._assert_as_loaded(filled, depth=depth) == [kept]

    @pytest.mark.parametrize("time", [[0, 1, 2, 3], [0, 1, 2.1, 3]])
    def test_gap_outside_the_selection(self, time):
        """A selection which leaves the gap out also keeps its patch."""
        patches = [self._patch(x, [1, 1, 0, 1]) for x in (time, [9, 10, 11, 12])]
        filled = dc.spool(patches).select(time=(1, 5)).fill_gaps(time=None)
        assert filled.unresolved_coords  # what is left of them isn't known
        assert [x.data.tolist() for x in filled.select(good=(1, 1))] == [[1, 3]]

    @pytest.mark.parametrize("after", [[], [5.0]])
    def test_gap_inside_a_patch(self, after):
        """A flag of whole numbers is gone where a patch's own gap is filled."""
        time = get_coord(data=np.array([0.0, 1, 3, 4]), step=1.0)
        coords = {"time": time, "good": ("time", np.array([1, 0, 0, 1]))}
        patches = [dc.Patch(np.arange(4.0), coords, ("time",))]
        patches += [self._patch([x], [1]).drop_coords("depth") for x in after]
        with suppress_warnings(DASCoreWarning):
            filled = dc.spool(patches).fill_gaps(time=None)
            assert "good" not in filled[0].coords.coord_map
        with pytest.raises(InvalidSpoolQueryError, match="good"):
            filled.select(good=(0, 0))

    @pytest.mark.parametrize("dtypes", [("i8", "f8"), ("f4", "i8"), ("i8", "u8")])
    def test_flags_of_two_types(self, dtypes):
        """Whole numbers which join to floats are kept by the fill."""
        times, flag = ([0, 1, 2], [5, 6, 7]), np.array([1, 0, 1])
        flags = [flag.astype(x) for x in dtypes]
        patches = [self._patch(x, y) for x, y in zip(times, flags, strict=True)]
        filled = dc.spool(patches).fill_gaps(time=None)
        assert self._assert_as_loaded(filled, good=(1, 1)) == [[0, 2, 5, 7]]

    def test_window_beside_a_sample(self):
        """A window that holds only fill doesn't state the sample beside it."""
        patches = [self._patch([0], [1.0]), self._patch([2, 3, 4], [1.0, 0.0, 0.0])]
        patches = [x.drop_coords("depth") for x in patches]
        windows = dc.spool(patches).fill_gaps(time=None).chunk(time=1)
        assert np.isnan(windows[1].data).all()
        assert np.isnan(windows.get_contents()["good_min"].iloc[1])
        # no flag is known where nothing was recorded, so the window is left out
        assert self._assert_found(windows, good=(1, 1)) == [[0], [2]]

    def test_moved_sample(self):
        """A sample joined a little off the grid still counts."""
        patches = [self._patch([0, 1, 2], [1, 0, 1]), self._patch([3.1], [1])]
        patches = [x.drop_coords("depth") for x in patches]
        filled = dc.spool(patches).fill_gaps(time=None)
        for spool, kept in (
            (filled, [[0, 2, 3.1]]),
            (filled.chunk(time=2), [[0], [2, 3.1]]),
        ):
            found = spool.select(good=(1, 1))
            assert [x.data.tolist() for x in found] == kept

    def test_fractional_rate(self):
        """A second at 44,100 Hz has all its samples, though its step is rounded."""
        size = 44_100
        time = get_coord(start=T0, step=(1, size), shape=(size,))
        coords = {"time": time, "good": ("time", np.ones(size, dtype=int))}
        filled = dc.spool(dc.Patch(np.zeros(size), coords, ("time",))).fill_gaps("time")
        (found,) = filled.select(good=(1, 1))
        assert found.shape == (size,)

    def test_window_in_a_gap(self):
        """A window that holds only fill has no labels beside it to find."""
        patches = [self._patch(x, [1.0, 1, 1]) for x in ([0, 1, 2], [6, 7, 8])]
        windows = dc.spool(patches).fill_gaps(time=None).chunk(time=3)
        assert len(windows) == 3
        found = windows.select(good=(1, 1))
        assert [x.data.tolist() for x in found] == [[0, 1, 2], [6, 7, 8]]


class TestCountInFilled:
    """What follows a selection that counts samples of a filled spool."""

    size = 20
    labels: ClassVar = {
        "float": np.arange(size) * 1.0,
        "falling": np.arange(size)[::-1] * 0.1,
        "small": (100 - np.arange(size) * 0.03).astype("float32"),
        "integer": np.arange(size) * 3,
        "time": T0 + np.arange(size) * np.timedelta64(10, "ms"),
        "falling_time": T0 - np.arange(size) * np.timedelta64(10, "ms"),
    }

    @pytest.fixture(params=list(labels))
    def time(self, request):
        """The labels of every position, recorded or filled."""
        return self.labels[request.param]

    @pytest.fixture(params=["memory", "directory"])
    def filled(self, request, time, tmp_path):
        """A spool holding each sample's position, with 8 to 12 filled by -1."""
        parts = (slice(0, 8), slice(13, self.size))
        data = np.arange(self.size) * 1.0
        patches = [dc.Patch(data[x], {"x": time[x]}, ("x",)) for x in parts]
        spool = _stored(patches, tmp_path if request.param == "directory" else None)
        return spool.fill_gaps(x=None, fill_value=-1)

    def _wanted(self, first, last):
        """The samples from one position to another."""
        out = np.arange(first, last + 1)
        return np.where((out >= 8) & (out < 13), -1, out).tolist()

    def _views(self, filled, time):
        """The spool without two samples at either end, chosen in each way."""
        offset = abs(time[2] - time[0])
        offset = offset if isinstance(offset, np.timedelta64) else float(offset)
        yield filled.select(x=(2, -2), samples=True)
        yield filled.select(x=(2, None), samples=True).select(x=(0, -2), samples=True)
        yield filled.select(x=(offset, -offset), relative=True)

    def test_windows(self, filled, time):
        """Windows cut the samples left, whether planned or loaded."""
        ends = [np.sort(time[x])[None] for x in ([0, -1], [5, 15])]
        for view in self._views(filled, time):
            wanted = self._wanted(2, 17)
            assert [x.data.tolist() for x in view] == [wanted]
            for spool in (view, pickle.loads(pickle.dumps(view))):
                for made in (spool.cut(x=ends[0]), spool.select(x=ends[0])):
                    assert [x.data.tolist() for x in made] == [wanted]
                for made in (spool.cut(x=ends[1]), spool.select(x=ends[1])):
                    assert [x.data.tolist() for x in made] == [self._wanted(5, 15)]

    def test_window_of_one_chunk(self, filled, time):
        """A window reaches no sample beside the chunks picked, filled or not."""
        plain = dc.spool(dc.Patch(np.arange(self.size) * 1.0, {"x": time}, ("x",)))
        length = abs(time[5] - time[0])
        ends = np.sort(time[[0, -1]])[None]
        for spool in (plain, filled):
            (view, patch) = (x := spool.chunk(x=length)[1:2]), x[0]
            for made in (view.cut(x=ends), view.select(x=ends)):
                assert [x.data.tolist() for x in made] == [patch.data.tolist()]

    def test_snap_reverse(self, filled, time):
        """A snapped view states the ends its patches load with."""
        for view in self._views(filled, time):
            out = view.snap_coords(reverse=True)
            row, (patch,) = out.get_contents().iloc[0], out
            coord = patch.get_coord("x")
            assert (row["x_min"], row["x_max"]) == (coord.min(), coord.max())


class TestCutsOfFilled:
    """What a selection left of a filled spool, `cut` and windows leave as well."""

    @staticmethod
    def _filled(numbers, sign, path=None, flag=None):
        """Patches of these numbers, filled with 99, a flag or the numbers beside."""
        patches = []
        for num in numbers:
            num = np.asarray(num, dtype=float)
            coords = {"x": sign * num, "good": ("x", num if flag is None else flag)}
            patches.append(dc.Patch(num, coords, ("x",)))
        return _stored(patches, path).fill_gaps(x=None, fill_value=99)

    @staticmethod
    def _numbers(spool):
        return sorted(x.data.tolist() for x in spool)

    @pytest.fixture(params=[None, "directory"])
    def path(self, request, tmp_path):
        """Where the patches are stored, None for memory."""
        return request.param and tmp_path

    @pytest.mark.parametrize("sign", [1, -1])
    @pytest.mark.parametrize("verb", ["cut", "select"])
    def test_chunk_of_its_own(self, path, sign, verb):
        """A chunk by its own `max_shift` stays one of the chunks picked."""
        view = self._filled([range(8)], sign, path).chunk(x=2, max_shift=0.1)[1:2]
        wanted = self._numbers(view)
        ends = sorted((0, 7 * sign))
        assert self._numbers(getattr(view, verb)(x=[ends])) == wanted

    @pytest.mark.parametrize("sign", [1, -1])
    @pytest.mark.parametrize(
        "then", [lambda x: x.snap_coords(reverse=True), lambda x: x.chunk(x=None)]
    )
    def test_counted_once_below_a_plan(self, path, sign, then):
        """A plan of a counted selection isn't counted again by the next."""
        filled = self._filled([range(3), range(5, 8)], sign, path)
        view = filled.select(x=sorted((sign, 6 * sign)))
        view = then(view.select(x=(1, -1), samples=True))
        (patch,) = view.select(x=[sorted((0, 7 * sign))])
        assert sorted(patch.data) == [2, 5, 99, 99]

    @pytest.mark.parametrize("sign", [1, -1])
    def test_flag_keeps_pieces_apart(self, path, sign):
        """`cut` doesn't join what a flag separated."""
        flag = [1.0, 1, 1, 0, 0, 1, 1, 1]
        view = self._filled([range(8)], sign, path, flag).select(good=(1, 1))
        out = self._numbers(view.cut(x=[sorted((0, 7 * sign))]))
        assert out == [[0, 1, 2], [5, 6, 7]]

    def test_counted_after_a_flag(self, path):
        """Positions after a flag leave a window its sample, wherever it lies."""
        windows = self._filled([range(3), range(5, 8)], 1, path).chunk(x=4)
        view = windows.select(good=(0, 7)).select(x=(0, 1), samples=True)
        for out in (view, view.select(x=[[0, 7]]), view.cut(x=[[0, 7]])):
            assert self._numbers(out) == [[0], [5]]

    def test_windows_beside_leave_out_the_fill(self, path):
        """A window over every value of a coordinate matches no filled sample."""
        filled = self._filled([range(3), range(5, 8)], 1, path)
        assert self._numbers(filled.select(good=[[0, 7]])) == [[0, 1, 2, 5, 6, 7]]


class TestConcatenateOrder:
    """Concatenate joins in order, and says when the labels it joins are not."""

    @staticmethod
    def _patch(start):
        coords = {
            "distance": [0],
            "time": get_coord(start=start, step=1.0, shape=(10,)),
        }
        return dc.Patch(
            data=np.arange(10.0)[None] + start, coords=coords, dims=tuple(coords)
        )

    def test_overlap_warns(self):
        """Overlapping patches give unordered labels and a warning."""
        patches = [self._patch(x) for x in (0.0, 5.0)]
        with pytest.warns(DASCoreWarning, match="out of order"):
            (out,) = dc.spool(patches).concatenate(time=None)
        coord = out.get_coord("time")
        assert not (coord.sorted or coord.reverse_sorted)
        # each label keeps its sample
        assert np.array_equal(out.data[0], coord.values)

    def test_member_order_is_kept(self):
        """A group concatenated directly keeps its members' order and data."""
        patches = [self._patch(20.0), self._patch(0.0)]
        with pytest.warns(DASCoreWarning, match="out of order"):
            out = _concatenate_group(patches, "time", patches[0].attrs, "test")
        assert np.array_equal(out.data[0], out.get_coord("time").values)

    def test_patch_inside_a_gap(self):
        """A patch lying in another's gap leaves the labels with their samples."""
        grids = [get_coord(start=x, step=1.0, shape=(2,)) for x in (0.0, 10.0, 5.0)]
        times = [concat_coords(*grids[:2]), grids[2]]  # [0, 1, 10, 11], [5, 6]
        patches = [
            dc.Patch(
                data=x.values[None], coords={"distance": [0], "time": x}, dims=DIMS
            )
            for x in times
        ]
        with pytest.warns(DASCoreWarning, match="out of order"):
            (out,) = dc.spool(patches).concatenate(time=None)
        assert np.array_equal(out.data[0], out.get_coord("time").values)


class TestSpoolSnapCoords:
    """Spool.snap_coords snaps each patch alone, as it loads."""

    @pytest.fixture(scope="class")
    def wacky(self):
        """A spool of one patch whose coordinates are uneven."""
        return dc.spool([dc.get_example_patch("wacky_dim_coords_patch")])

    def test_snaps_each_patch(self, wacky):
        """Each patch comes back as Patch.snap_coords gives it, its step stated."""
        expected = wacky[0].snap_coords("time")
        out = wacky.snap_coords("time")
        assert out[0].get_coord("time") == expected.get_coord("time")
        assert (
            out.get_contents()["time_step"].iloc[0] == expected.get_coord("time").step
        )

    @pytest.mark.wasm_skip
    @pytest.mark.parametrize(
        "kwargs", [{}, {"reverse": True}, {"step": 1.0}, {"step": 0.5}]
    )
    def test_lazy_matches_eager(self, kwargs):
        """Rows, chunks and gaps of a lazy snap are those of the snapped patches."""

        def make(values, start=0.0):
            coord = get_coord(data=np.asarray(values) + start)
            coords = {"time": coord, "distance": np.arange(2.0)}
            data = np.arange(2 * len(coord)).reshape(-1, 2)
            return dc.Patch(data=data, coords=coords, dims=tuple(coords))

        patches = [
            make([0.0, 1.1, 1.9, 5.05, 6.4]),
            make(np.arange(10.0), start=20.0),
            make([6.4, 5.05, 1.9, 1.1, 0.0], start=40.0),
            make(np.arange(9.0, -1.0, -1.0), start=60.0),  # a descending grid
        ]
        spool = dc.spool(patches)
        with suppress_warnings(UserWarning):
            lazy = spool.snap_coords("time", **kwargs)
            eager = dc.spool([x.snap_coords("time", **kwargs) for x in patches])
        cols = ["time_min", "time_max", "time_step"]
        assert lazy.get_contents()[cols].equals(eager.get_contents()[cols])
        labels = lambda x: [y.get_coord("time").values.tolist() for y in x]  # noqa
        assert labels(lazy) == labels(eager)
        assert labels(lazy.chunk(time=None)) == labels(eager.chunk(time=None))
        chunk = dict(time=3, keep_partial=True)
        assert labels(lazy.chunk(**chunk)) == labels(eager.chunk(**chunk))
        # windows between the labels as recorded and as snapped
        windows = np.array([[1.2, 1.5], [3.0, 4.5], [61.5, 64.2]])
        assert labels(lazy.cut(time=windows)) == labels(eager.cut(time=windows))
        assert len(lazy.get_gaps()) == len(eager.get_gaps())

    def test_after_selecting_another_coordinate(self):
        """A selection on a coordinate riding the dimension is applied first."""
        time = get_coord(data=np.array([0.0, 1.1, 1.9, 3.02, 4.0, 5.1]))
        coords = {"time": time, "distance": np.arange(2.0), "q": ("time", time.values)}
        patch = dc.Patch(data=np.ones((6, 2)), coords=coords, dims=("time", "distance"))
        with suppress_warnings(UserWarning):
            spool = dc.spool([patch]).select(q=(1.5, 6.0)).snap_coords("time")
            coord = spool[0].get_coord("time")
        contents = spool.get_contents().iloc[0]
        assert (contents["time_min"], contents["time_step"]) == (
            coord.min(),
            coord.step,
        )

    @pytest.mark.parametrize("coords", [(), ("time",), ("shot", "time")])
    @pytest.mark.parametrize("files", [False, True])
    def test_new_dimension(self, coords, files, tmp_path):
        """A dimension a concatenation made has no labels, so it stays."""
        time = np.array([0.0, 1.1, 1.9, 3.02])
        patch = dc.Patch(np.arange(4.0), coords={"time": time}, dims=("time",))
        spool = dc.spool([patch, patch + 1, patch.update_attrs(tag="alone")])
        if files:
            for num, one in enumerate(spool):
                one.io.write(tmp_path / f"{num}.h5", "dasdae")
            spool = dc.spool(tmp_path).update(progress=None)
        spool = spool.concatenate(shot=None)
        with suppress_warnings(UserWarning):
            out = spool.snap_coords(*coords)
            expected = [x.snap_coords(*coords) for x in spool]
            assert len(out) == len(expected) == 2
            assert all(x.equals(y) for x, y in zip(out, expected, strict=True))
            assert {x.shape for x in out.snap_coords()} == {(4, 2), (4, 1)}
        steps = [x.get_coord("time").step for x in expected]
        assert out.get_contents()["time_step"].tolist() == steps

    def test_shared_new_dimension(self):
        """Nor has it labels to put on one grid, which the error says."""
        patch = dc.get_example_patch()
        spool = dc.spool([patch, patch + 1]).concatenate(shot=None)
        rides = dc.Patch(
            np.arange(4),
            coords={"row": np.arange(4), "time": ("row", np.arange(4.0))},
            dims=("row",),
        )
        cut = dc.spool([rides]).concatenate(shot=None).select(time=(1, 2))
        for one in (spool, cut):
            with pytest.raises(CoordError, match="no known 'shot' labels"):
                one.snap_coords("shot", shared=True)

    @pytest.mark.parametrize("files", [False, True])
    def test_plans_leave_others(self, files, tmp_path):
        """A plan reads the coordinate of a patch it leaves as it loads."""
        uneven = np.array([0.0, 1.1, 1.9, 7.0])
        other = dc.Patch(np.arange(4), coords={"x": uneven}, dims=("x",))
        spool = dc.spool([dc.get_example_patch(), other])
        if files:
            for num, one in enumerate(spool):
                one.io.write(tmp_path / f"{num}.h5", "dasdae")
            spool = dc.spool(tmp_path).update(progress=None)
        chunk = dict(x=1, on_missing_dim="drop", keep_partial=True)
        out = spool.snap_coords("time").chunk(**chunk)
        assert [x.data.tolist() for x in out if x.size] == [[0], [1, 2], [3]]

    def test_rider_of_the_name(self):
        """A coordinate riding another dimension is not one to snap."""
        coords = {"row": np.arange(4.0), "distance": ("row", [3.0, 1.0, 2.0, 0.0])}
        rides = dc.Patch(np.arange(4), coords=coords, dims=("row",))
        spool = dc.spool([dc.get_example_patch(), rides])
        out = spool.snap_coords("distance", "time")
        assert out[1].equals(rides)
        assert out.get_contents()["row_step"][1] == out[1].get_coord("row").step

    def test_rider_of_another_kind(self):
        """Nor do the numbers of one matter where the dimension holds dates."""
        rider = ("row", [3.0, 2.0, 1.0, 0.0])
        coords = {"row": np.arange(4), "time": rider}
        rides = dc.Patch(np.arange(4), coords=coords, dims=("row",))
        dates = np.datetime64("2024-01-01") + np.arange(4)[::-1]
        dated = dc.Patch(np.arange(4), coords={"time": dates}, dims=("time",))
        with suppress_warnings(UserWarning):
            one, two = dc.spool([dated, rides]).snap_coords("time")
            assert one.equals(dated.snap_coords("time"))
        assert two.equals(rides)

    def test_patch_without_dimension(self):
        """A patch lacking the dimension loads as it is, beside snapped ones."""
        uneven = np.array([0.0, 1.1, 1.9, 3.02])
        timed, other = (
            dc.Patch(np.arange(4.0), coords={x: uneven}, dims=(x,))
            for x in ("time", "x")
        )
        with suppress_warnings(UserWarning):
            one, two = dc.spool([timed, other]).snap_coords("time")
            assert one.equals(timed.snap_coords("time"))
            assert two.equals(other)
            assert two.attrs.data_id == other.attrs.data_id
            assert two.attrs.history == other.attrs.history
            one, two = dc.spool([timed, other]).snap_coords("time", "x")
            assert one.equals(timed.snap_coords("time"))
            assert two.equals(other.snap_coords("x"))

    def test_unknown_dimension_raises(self, wacky):
        """A dimension no patch has is refused by name."""
        with pytest.raises(dc.exceptions.CoordError, match="bob"):
            wacky.snap_coords("bob")

    @pytest.mark.parametrize("shared", [False, True])
    def test_absent_time_raises(self, shared):
        """So is time, which has columns without a patch having it."""
        patch = dc.Patch(np.arange(4), coords={"row": np.arange(4)}, dims=("row",))
        spool = dc.spool([patch])
        with pytest.raises(CoordError, match="'time' is not a dimension"):
            spool.snap_coords("time", shared=shared)
        # an emptied spool has nothing to snap, nor to refuse
        empty = dc.spool([dc.get_example_patch()]).select(distance=(10**6, None))
        assert len(empty.snap_coords("time", shared=shared)) == 0

    def test_chunk_keeps_the_snap(self, wacky):
        """A later chunk plans over the snapped patches, not their sources."""
        (out,) = wacky.snap_coords("time").chunk(time=None)
        assert out.get_coord("time").evenly_sampled

    def test_max_shift_raises_when_planned(self, wacky):
        """A move past max_shift is refused before anything loads."""
        with pytest.raises(dc.exceptions.CoordError, match="max_shift"):
            wacky.snap_coords("time", max_shift=0.01)

    def test_step(self, wacky):
        """step= places each patch's labels on that grid, as a patch's are."""
        time = np.sort(wacky[0].get_coord("time").values)
        step = np.diff(time).min()
        expected = wacky[0].snap_coords("time", step=step).get_coord("time")
        assert wacky.snap_coords("time", step=step)[0].get_coord("time") == expected


@pytest.mark.wasm_skip
class TestConcatenatedRuns:
    """A concatenation's index row states each member's runs as segments."""

    def test_members_with_runs(self, gappy_spool):
        """Members holding gaps of their own keep them in the joined row."""
        holed = [x.unselect(time=(10, 20), samples=True) for x in gappy_spool]
        merged = dc.spool(holed).concatenate(time=None)
        assert len(merged.get_gaps()) == 2 * len(holed) - 1
        assert merged.get_gaps().equals(dc.spool(list(merged)).get_gaps())

    def test_members_in_other_units(self):
        """A member's gaps, stated in feet beside metres, are reported in metres."""

        def make(start, units):
            grids = [get_coord(start=start + x, step=1.0, shape=(5,)) for x in (0, 10)]
            coord = concat_coords(*grids).set_units(units)
            coords = {"distance": coord, "time": np.arange(3.0)}
            return dc.Patch(data=np.ones((10, 3)), coords=coords, dims=tuple(coords))

        merged = dc.spool([make(0.0, "m"), make(100.0, "ft")]).concatenate(
            distance=None
        )
        expected = dc.spool(list(merged)).get_gaps("distance")
        assert len(expected) == 2
        pd.testing.assert_frame_equal(merged.get_gaps("distance"), expected)

    @pytest.mark.parametrize("step", [1.0, -1.0])
    def test_contiguous_members_are_one_run(self, step):
        """Members continuing one grid, either way, give a row stating its step."""
        coords = [get_coord(start=x * step, step=step, shape=(5,)) for x in (0, 5)]
        patches = [
            dc.Patch(data=x.values, coords={"x": x}, dims=("x",)) for x in coords
        ]
        merged = dc.spool(patches).concatenate(x=None)
        assert merged.get_contents()["x_step"].tolist() == [step]
        assert merged[0].get_coord("x").step == step

    @pytest.mark.parametrize("dtype", ["float64", "int64", "M8[ns]"])
    def test_one_sample_members_with_a_step_of_zero(self, dtype):
        """Single labels stating a step of zero join as those stating none."""
        spools = []
        for step in (None, 0):
            labels = [np.array([x]).astype(dtype) for x in (15, 25)]
            zero = np.zeros(1, dtype).view("m8[ns]")[0] if dtype[0] == "M" else 0
            stated = {} if step is None else {"step": zero}
            coords = [{"x": get_coord(data=x, **stated)} for x in labels]
            patches = [dc.Patch(np.ones(1), x, ("x",)) for x in coords]
            spools.append(dc.spool(patches).concatenate(x=None))
        without, zeros = spools
        assert len(zeros) == 1
        assert zeros[0].get_coord("x") == without[0].get_coord("x")
        assert zeros[0].get_array("x").tolist() == np.concatenate(labels).tolist()
        assert zeros.get_contents()["x_step"].isna().all()

    @pytest.mark.parametrize("count", [1, 2])
    def test_equal_labels_with_a_step_of_zero(self, count):
        """The contents state the step which the joined patch has."""
        coord = get_coord(start=0, step=0, shape=(3,))
        patches = [
            dc.Patch(x + np.arange(3), {"x": coord}, ("x",)) for x in range(count)
        ]
        merged = dc.spool(patches).concatenate(x=None)
        assert merged[0].shape == (3 * count,)
        (stated,), step = merged.get_contents()["x_step"], merged[0].get_coord("x").step
        assert pd.isnull(stated) if step is None else stated == step

    @pytest.mark.parametrize("length", [None, 4])
    def test_chunk_splits_at_members_gaps(self, length):
        """A chunk of a concatenation splits where the joined patch's does."""
        holed = concat_coords(
            *(get_coord(start=x, step=1, shape=(5,)) for x in (0, 10))
        )
        coords = [holed, get_coord(start=20, step=1, shape=(5,))]
        patches = [
            dc.Patch(data=np.arange(float(len(x))), coords={"x": x}, dims=("x",))
            for x in coords
        ]
        merged = dc.spool(patches).concatenate(x=None)
        got = [x.get_coord("x").values.tolist() for x in merged.chunk(x=length)]
        rebuilt = dc.spool([merged[0]]).chunk(x=length)
        assert got == [x.get_coord("x").values.tolist() for x in rebuilt]
        assert len(got) == 3

    def test_chunk_counts_each_segment_from_its_first_label(self):
        """A segment off the grid of the one before is windowed on its own."""
        step = 4 * ONE_MS
        segments = [
            get_coord(start=T0, step=step, shape=(5,)),
            get_coord(start=T0 + 10 * step + ONE_MS, step=step, shape=(5,)),
        ]
        # a dimension not named time, whose index states no step as None
        coords = {"x": concat_coords(*segments)}
        patch = dc.Patch(data=np.arange(10.0), coords=coords, dims=("x",))
        merged = dc.spool([patch]).concatenate(x=None)
        got = merged.chunk(x=2 * step, keep_partial=True)
        want = dc.spool([patch]).chunk(x=2 * step, keep_partial=True)
        assert [x.get_coord("x") for x in got] == [x.get_coord("x") for x in want]

    @pytest.mark.parametrize("cuts", [(), (50,), (51,), (30, 71)])
    @pytest.mark.parametrize("rate", [60, 1000, 1024])
    def test_patches_in_turn_on_one_grid(self, rate, cuts):
        """Patches in turn on one grid are one segment of it (#1920)."""
        patch = _numbered_patch(rate, 100)
        parts = [patch.select(time=x, samples=True) for x in pairwise([0, *cuts, 100])]
        spool = dc.spool(parts).concatenate(time=None)
        time = patch.get_coord("time")
        assert spool.get_contents()["time_step"].tolist() == [time.step]
        assert spool[0].get_coord("time") == time
        labels = time.values
        views = {
            (10, 90): spool.select(time=(10, 90), samples=True),
            (80, 100): spool.select(time=(-20, None), samples=True),
            (45, 60): spool.select(time=(labels[45], labels[59])),
            (90, 91): spool.select(time=(labels[90], labels[90])),
        }
        for kept, view in views.items():
            want = patch.select(time=kept, samples=True)
            assert list(view) == list(view.chunk(time=None)) == [want]
        length = 25 / rate
        assert list(spool.chunk(time=length)) == list(
            dc.spool(patch).chunk(time=length)
        )

    def test_positions_count_from_the_first_label(self):
        """Positions late in a concatenation keep the samples they name (#1920)."""
        patch = _numbered_patch(44_100, 441_000)
        halves = [(0, 220_500), (220_500, None)]
        parts = [patch.select(time=x, samples=True) for x in halves]
        spool = dc.spool(parts).concatenate(time=None)
        (out,) = spool.select(time=(440_900, 440_980), samples=True)
        assert out.data.tolist() == [*range(440_900, 440_980)]

    @pytest.mark.parametrize("rate", [1000, 1024])
    def test_merge_after_an_overlap(self, rate):
        """A merge tells segments apart where patches overlap, as it did."""
        patch = _numbered_patch(rate, 60)
        holed = patch.unselect(time=(20, 23), samples=True)
        parts = [holed.select(time=(0, 47), samples=True)]
        parts.append(patch.select(time=(40, None), samples=True))
        merged = dc.spool(parts).concatenate(time=None).chunk(time=None)
        assert [x.data.tolist() for x in merged] == [[*range(20)], [*range(23, 60)]]

    def test_overlap_as_long_as_a_gap(self):
        """An overlap making up for a gap leaves the segments apart."""
        patch = _numbered_patch(1024, 100)
        parts = [(0, 50), (40, 60), (70, 100)]
        parts = [patch.select(time=x, samples=True) for x in parts]
        spool = dc.spool(parts).concatenate(time=None)
        assert spool.get_contents()["time_step"].isna().all()
        (out,) = spool.select(time=(45, 95), samples=True)
        assert out.data.tolist() == [*range(45, 50), *range(40, 60), *range(70, 95)]

    @pytest.mark.parametrize("rate", [60, 300, 1024])
    def test_overlap_merged_after_windows(self, rate):
        """Joined patches which overlap merge again on their exact labels."""
        patch = _numbered_patch(rate, 121)
        starts = range(0, 120, 8)  # each shares a sample with the next
        parts = [patch.select(time=(x, x + 9), samples=True) for x in starts]
        joined = dc.spool(parts).concatenate(time=None)
        for spool in (joined, joined.chunk(time=25 / rate, keep_partial=True)):
            (out,) = spool.chunk(time=None)
            assert out.data.tolist() == patch.data.tolist()
            assert out.get_coord("time") == patch.get_coord("time")

    @pytest.mark.parametrize("rate", [60, 300, 1024])
    def test_joined_patches_with_gaps(self, rate):
        """Joined patches with gaps of their own keep every sample."""
        patch = _numbered_patch(rate, 20)
        first = patch.select(time=(0, 12), samples=True)
        last = patch.select(time=(12, 20), samples=True)
        parts = [
            first.unselect(time=(6, 7), samples=True),
            last.unselect(time=(1, 2), samples=True),
        ]
        spool = dc.spool(parts).concatenate(time=None)
        merged = [x.data.tolist() for x in spool.chunk(time=None)]
        assert merged == [[*range(6)], [*range(7, 13)], [*range(14, 20)]]
        (filled,) = spool.fill_gaps(time=None, fill_value=-1)
        assert np.flatnonzero(filled.data == -1).tolist() == [6, 13]
        assert filled.get_coord("time") == patch.get_coord("time")

    @pytest.mark.parametrize("rate", [60, 300, 1024])
    def test_cut_of_segments_on_two_grids(self, rate):
        """A cut tells the segments of one patch apart, each on its own grid."""
        first = _numbered_patch(2 * rate, 10)
        start = first.get_coord("time").max() + 7_123_457 * ONE_NS
        last = _numbered_patch(rate, 5).update_coords(time_min=start)
        last = last.new(data=np.arange(10, 15))
        (patch,) = dc.spool([first, last]).concatenate(time=None)
        patch = patch.update_coords(bad=("time", (np.arange(15) == 5).astype(int)))
        ends = patch.get_array("time")[[0, -1]]
        spool = dc.spool([patch]).select(bad=(0, 0)).cut(time=ends[None])
        want = [[*range(5)], [*range(6, 10)], [*range(10, 15)]]
        assert [x.data.tolist() for x in spool] == want
        steps = [x.get_coord("time").step for x in spool]
        assert spool.get_contents()["time_step"].tolist() == steps

    def test_concatenating_chunks_keeps_each_sample_once(self):
        """Members a plan trimmed load trimmed, so no sample repeats."""
        spool = dc.get_example_spool("random_das")
        (out,) = spool.chunk(time=3).concatenate(time=None)
        assert out.shape[out.get_axis("time")] == sum(
            x.shape[x.get_axis("time")] for x in spool
        )

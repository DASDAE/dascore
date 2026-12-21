"""
Tests for putting the patches of a spool on one shared grid.

Rule 10 of the coordinate notes says where each patch's labels go; the
tests state the expected labels in nanoseconds, worked out by hand.
"""

from __future__ import annotations

from fractions import Fraction
from itertools import permutations

import numpy as np
import pytest

import dascore as dc
from dascore.config import config_context
from dascore.core.coords import get_coord
from dascore.exceptions import CoordError, ParameterError

T0 = np.datetime64("2024-01-01T00:00:00", "ns")
DAY = 86_400 * 10**9
STEP = 1_000_000  # the step of most patches here, in ns


def _node(first, count=10, step=STEP, name="a", time=None, **attrs):
    """Return a patch of one channel, its first label some ns after T0."""
    if time is None:
        # a step not whole in ns is given in seconds
        step = np.timedelta64(step, "ns") if isinstance(step, int) else step
        time = get_coord(start=T0 + np.timedelta64(first, "ns"), step=step, shape=count)
    data = np.random.default_rng(abs(first)).random((1, len(time)))
    coords = {"seed_id": np.array([name]), "time": time}
    return dc.Patch(data=data, coords=coords, dims=("seed_id", "time"), attrs=attrs)


def _lone(first, **kwargs):
    """Return a patch of one sample, which states no step."""
    time = get_coord(data=T0 + np.array([first]) * np.timedelta64(1, "ns"))
    return _node(first, time=time, **kwargs)


def _fiber(distance, scale=1.0, dtype="float64"):
    """Return a patch with these labels of distance."""
    distance = (np.asarray(distance) * scale).astype(dtype)
    coords = {"distance": distance, "time": np.arange(2)}
    data = np.ones((len(distance), 2))
    return dc.Patch(data=data, coords=coords, dims=("distance", "time"))


def _labels(spool):
    """Return each patch's time labels, in ns after T0."""
    times = [x.get_coord("time").values for x in spool]
    return [(x - T0).astype(np.int64).tolist() for x in times]


def _starts(spool):
    """Return each patch's first label, in ns after T0."""
    return [x[0] for x in _labels(spool)]


def _snapped(patches, **kwargs):
    """Return the patches' spool with time on shared grids."""
    return dc.spool(patches).snap_coords("time", **{"shared": True} | kwargs)


class TestSharedGrid:
    """The grid a group of patches shares, and where its labels go."""

    def test_nodes_join(self):
        """Nodes started at different fractions of a step make one patch."""
        firsts = {"a": 0, "b": 300_000, "c": 400_000, "d": 499_999}
        patches = [_node(first, name=name) for name, first in firsts.items()]
        snapped = _snapped(patches)
        (out,) = snapped.concatenate(seed_id=None)
        assert _labels([out]) == [list(range(0, 10 * STEP, STEP))]
        # only labels moved
        assert np.array_equal(out.data, np.concatenate([x.data for x in patches]))

    def test_nodes_a_sample_apart(self):
        """Nodes whose ranges differ after the move join once one range cuts them."""
        patches = [_node(x, name=str(x)) for x in (0, 300_000, 700_000)]
        snapped = _snapped(patches)
        assert _starts(snapped) == [0, 0, STEP]
        assert len(snapped.concatenate(seed_id=None)) == 2
        window = tuple(T0 + x * np.timedelta64(STEP, "ns") for x in (1, 9))
        (out,) = snapped.select(time=window).concatenate(seed_id=None)
        assert out.shape == (3, 9)

    def test_most_common_phase(self):
        """The grid runs through the first labels of as many as possible."""
        firsts = [0, 300_000, 7 * STEP + 300_000, 900_000]
        expected = [300_000, 300_000, 7 * STEP + 300_000, 300_000 + STEP]
        assert _starts(_snapped([_node(x) for x in firsts])) == expected

    def test_tied_phases(self):
        """Of two phases as common, that of the earliest label is taken."""
        firsts = [5 * STEP + 300_000, STEP, 2 * STEP, 300_000]
        expected = [5 * STEP + 300_000, STEP + 300_000, 2 * STEP + 300_000, 300_000]
        assert _starts(_snapped([_node(x) for x in firsts])) == expected

    def test_spool_order_plays_no_part(self):
        """The same patches in any order go to the same labels."""
        # phases and steps both tie, and one patch states no step
        steps = {0: STEP, 10: STEP + 1, 400_000: STEP + 1, 600_010: STEP}
        patches = [_node(x, step=step, name=str(x)) for x, step in steps.items()]
        patches.append(_lone(5, name="lone"))
        found = set()
        for order in permutations(patches):
            names = [str(x.get_array("seed_id")[0]) for x in order]
            found.add(str(sorted(zip(names, _labels(_snapped(order)), strict=True))))
        assert len(found) == 1

    @pytest.mark.parametrize("position", [-3, -2, 0, 1, 2])
    def test_half_a_step(self, position):
        """A label halfway between two positions goes to the earlier."""
        first = position * STEP + STEP // 2
        # the two others' phase is the commoner, so the grid runs through them
        patches = [_node(100 * STEP), _node(200 * STEP), _node(first)]
        assert _starts(_snapped(patches))[-1] == position * STEP

    def test_twice_changes_nothing(self):
        """Patches on one grid keep their labels and their ids."""
        third = Fraction(1, 300)
        patches = [_node(x, step=third) for x in (0, 1_000_000, 7_777_777, 5 * DAY + 1)]
        once = _snapped([*patches, _lone(5)])
        twice = once.snap_coords("time", shared=True)
        for first, second in zip(once, twice, strict=True):
            assert first == second
            assert first.attrs.data_id == second.attrs.data_id
            assert first.get_coord("time").runs == second.get_coord("time").runs

    def test_a_grid_for_each_group(self):
        """Patches of other rates, kinds, units or dimensions share no grid."""
        late = 400_000
        patches = [
            _node(0),
            _node(late),
            _node(late, step=2 * STEP),
            _node(late, tag="other"),
            _node(late).transpose("time", "seed_id"),
        ]
        assert _starts(_snapped(patches)) == [0, 0, late, late, late]

    def test_labels_on_other_dimensions(self):
        """What a patch holds beside the dimension plays no part, nor gaps."""
        wide = dc.Patch(
            data=np.ones((3, 5)),
            coords={"seed_id": list("xyz"), "time": _node(5, 5).get_coord("time")},
            dims=("seed_id", "time"),
        )
        patches = [_node(0), wide, _node(DAY + 7)]
        assert _starts(_snapped(patches)) == [0, 0, DAY]

    def test_roundest_step(self):
        """The grid's step is the roundest a patch states, in step or rate."""
        patches = [_node(0, step=STEP + x) for x in (1, 0, 3)]
        assert _labels(_snapped(patches)) == [list(range(0, 10 * STEP, STEP))] * 3
        # 300 Hz is rounder than the whole nanoseconds nearest it
        patches = [_node(0, step=3_333_333), _node(0, step=Fraction(1, 300))]
        out = _snapped(patches)
        assert {x.get_coord("time").step_exact for x in out} == {Fraction(1, 300)}
        assert out[0].get_coord("time") == out[1].get_coord("time")

    def test_patches_without_the_dimension(self):
        """A patch with no samples along the dimension, or without it, is kept."""
        empty = _node(0).select(time=(5, 5), samples=True)
        other = _node(0).rename_coords(time="lag")
        spool = _snapped([_node(0), empty, other, _node(300_000)])
        assert [x.dims[1] for x in spool] == ["time", "time", "lag", "time"]
        assert [x.shape[1] for x in spool] == [10, 0, 10, 10]
        assert spool[2] == other

    def test_one_sample(self):
        """A patch of one sample takes the place and the step of its group."""
        out = _snapped([_node(0), _lone(4 * STEP + 600_000)])
        assert _labels(out)[1] == [5 * STEP]
        assert out[1].get_coord("time").step == np.timedelta64(STEP, "ns")
        assert out.get_contents()["time_step"].nunique() == 1

    @pytest.mark.parametrize("dtype", ["float64", "float32", "int64"])
    def test_numbers(self, dtype):
        """Distances share a grid as times do, and equal ones are spelled alike."""
        scale = 1 if dtype == "int64" else 0.01
        # 0.01 * 70 is not the float nearest 0.7
        patches = [
            _fiber(np.arange(5) * 20 + x, scale, dtype) for x in (30, 70, 24, 30)
        ]
        once = dc.spool(patches).snap_coords("distance", shared=True)
        firsts = np.array([x.get_coord("distance").min() for x in once])
        assert firsts.dtype == np.dtype(dtype)
        assert np.round(firsts / scale).astype(int).tolist() == [30, 70, 30, 30]
        assert len(set(firsts)) == 2
        twice = once.snap_coords("distance", shared=True)
        for one, two in zip(once, twice, strict=True):
            assert np.array_equal(one.get_array("distance"), two.get_array("distance"))

    def test_units_share_no_grid(self):
        """Patches in other units keep to their own kind."""
        metres = _fiber(np.arange(5) + 0.4).set_units(distance="m")
        patches = [_fiber(np.arange(5)).set_units(distance="m"), metres]
        patches.append(metres.set_units(distance="ft"))
        out = dc.spool(patches).snap_coords("distance", shared=True)
        assert [x.get_coord("distance").min() for x in out] == [0, 0, 0.4]


class TestStatedGrid:
    """A grid whose label or step is given rather than found."""

    @pytest.mark.parametrize("label", ["2024-01-01T00:00:00.00025", "1970-01-01"])
    def test_label(self, label):
        """The grid runs through the label, inside the data or not."""
        phase = int((np.datetime64(label, "ns") - T0).astype(np.int64)) % STEP
        firsts = _starts(_snapped([_node(0), _node(0), _node(700_000)], shared=label))
        assert {x % STEP for x in firsts} == {phase}

    def test_label_of_a_number(self):
        """A label equal to True or False is still a label."""
        spool = dc.spool([_fiber(np.arange(5) + 0.4)])
        for label in (0, 1):
            (out,) = spool.snap_coords("distance", shared=label)
            assert out.get_coord("distance").min() == 0

    @pytest.mark.parametrize(
        "step",
        [Fraction(1, 300), Fraction(-1, 300), np.timedelta64(4, "ms"), 0.004, -0.004],
        ids=str,
    )
    def test_days_snapped_apart(self, step):
        """Days given one label and step line up, whatever else they hold."""
        fraction = isinstance(step, Fraction)
        ns = abs(step) * 10**9 if fraction else 4_000_000
        stated = abs(step) if fraction else ns
        starts = []
        for day, late in enumerate(np.random.default_rng(0).integers(0, 10**9, (3, 3))):
            patches = [_node(day * DAY + int(x), step=stated) for x in late]
            starts += _starts(_snapped(patches, shared=T0, step=step))
        # each is the label, a whole ns, of a position counted from T0
        assert starts == [round(Fraction(x) / ns) * ns // 1 for x in starts]

    def test_long_fractional_grid(self):
        """Three days at 300 Hz stay on the grid to the last nanosecond."""
        step, count = Fraction(1, 300), 3 * 86_400 * 300
        times = [
            get_coord(start=T0 + np.timedelta64(x, "ns"), step=step, shape=count)
            for x in (0, 1_700_000)
        ]
        data = np.broadcast_to(np.float32(0), (1, count))
        patches = [
            dc.Patch(data=data, coords={"node": [x], "time": t}, dims=("node", "time"))
            for x, t in enumerate(times)
        ]
        spool = _snapped(patches)
        contents = spool.get_contents()
        # 1.7 ms is nearer the second position, 3 333 333 1/3 ns, than the first
        assert (contents["time_min"] - T0).astype("int64").tolist() == [0, 3_333_333]
        ends = (contents["time_max"] - T0).astype("int64")
        assert ends.tolist() == [3 * DAY - 3_333_334, 3 * DAY]
        coord = spool[1].get_coord("time")
        assert coord[-1] == T0 + np.timedelta64(3 * DAY, "ns")
        assert coord.step_exact == step


class TestRefused:
    """Patches which fit no shared grid are named, each with its reason."""

    def test_named_together(self):
        """One error names every patch refused and only those."""
        times = {
            "descends": _node(0).get_coord("time")[::-1],
            "segments": get_coord(
                data=T0 + np.array([0, 1, 2, 7, 8]) * np.timedelta64(STEP, "ns"),
                step=np.timedelta64(STEP, "ns"),
            ),
            "no step": get_coord(
                data=T0 + np.array([0, 10, 25, 70]) * np.timedelta64(STEP, "ns")
            ),
        }
        patches = [_node(0), *(_node(0, time=x) for x in times.values()), _node(5)]
        with pytest.raises(CoordError) as error:
            _snapped(patches)
        _, *lines = str(error.value).splitlines()
        assert len(lines) == len(times)
        for index, (line, reason) in enumerate(zip(lines, times, strict=True), 1):
            assert f"spool[{index}]" in line
            assert reason in line

    def test_drift(self):
        """A drifting patch's error says how long a stretch of it would fit."""
        # a ten-thousandth of a step each, so 0.2 steps after 2000 samples
        drifting = _node(0, count=5_000, step=STEP + 100, name="b")
        round_step = _node(0, count=5_000)
        with pytest.raises(CoordError, match="up to 2001 samples") as error:
            _snapped([round_step, drifting])
        assert "spool[1]" in str(error.value) and "spool[0]" not in str(error.value)
        # windows of that many samples do fit, and of one more do not
        cut, over = (
            dc.spool([round_step, drifting]).chunk(
                time=size * np.timedelta64(STEP + 100, "ns")
            )
            for size in (2001, 2002)
        )
        assert len(cut.snap_coords("time", shared=True)) == len(cut)
        with pytest.raises(CoordError, match="max_shift"):
            over.snap_coords("time", shared=True)
        with config_context(max_shift=0.4), pytest.raises(CoordError, match="4001"):
            _snapped([round_step, drifting])

    def test_lone_samples(self):
        """One sample with no one step to take is refused, unless told a step."""
        patches = [_lone(0), _lone(400_000)]
        with pytest.raises(CoordError, match="one sample"):
            _snapped(patches)
        step = np.timedelta64(STEP, "ns")
        assert _starts(_snapped(patches, step=step)) == [0, 0]
        two_rates = [_node(0), _node(0, step=2 * STEP), _lone(0)]
        with pytest.raises(CoordError, match=r"spool\[2\].*one sample"):
            _snapped(two_rates)

    def test_text(self):
        """Text has no step, though it be one label."""
        with pytest.raises(CoordError, match="no step"):
            dc.spool([_node(0)]).snap_coords("seed_id", shared=True)

    def test_files_are_named(self, tmp_path):
        """The error names the file a patch is in."""
        down = _node(0, time=_node(0).get_coord("time")[::-1])
        down.io.write(tmp_path / "down.h5", "DASDAE")
        spool = dc.spool(tmp_path).update(progress=None)
        with pytest.raises(CoordError, match=r"down\.h5: it descends"):
            spool.snap_coords("time", shared=True)

    def test_max_shift(self):
        """max_shift bounds each label's whole move, its patch's drift included."""
        patches = [_node(0), _node(5 * STEP), _node(300_000)]
        patches.append(_node(0, step=STEP + 1_000))
        assert len(_snapped(patches, max_shift=0.3)) == 4
        with pytest.raises(CoordError, match=r"0\.3 steps.*\(0\.2\)") as error:
            _snapped(patches, max_shift=0.2)
        assert "spool[2]" in str(error.value) and "spool[3]" not in str(error.value)
        # the last of ten labels, each 0.001 steps further from its position
        with pytest.raises(CoordError, match=r"spool\[3\].*0\.009 steps"):
            _snapped(patches, max_shift=0.008)

    @pytest.mark.parametrize(
        "coords, kwargs",
        [
            ((), {"shared": True}),
            (("time", "seed_id"), {"shared": True}),
            (("time",), {"shared": True, "reverse": True}),
            (("time",), {"shared": None}),
        ],
    )
    def test_arguments(self, coords, kwargs):
        """A shared snap takes one dimension by name, and a label which is one."""
        with pytest.raises(ParameterError, match="shared"):
            dc.spool([_node(0)]).snap_coords(*coords, **kwargs)

    def test_unknown_dimension(self):
        """A dimension no patch has is refused by name."""
        with pytest.raises(CoordError, match="bob"):
            dc.spool([_node(0)]).snap_coords("bob", shared=True)


class TestDerivedSpools:
    """What a spool states of its snapped patches, and what is made of them."""

    @pytest.fixture(scope="class", params=["memory", "files"])
    def nodes(self, request, tmp_path_factory):
        """Three nodes of two patches each, at 300 Hz, in memory or in files."""
        third = Fraction(1, 300)
        patches = [
            _node(late, count=600, step=third, name=name, time=time)
            for name, late in {"a": 0, "b": 900_000, "c": -1_200_000}.items()
            for whole in [_node(late, count=1200, step=third).get_coord("time")]
            for time in (whole[:600], whole[600:])
        ]
        if request.param == "memory":
            return dc.spool(patches)
        path = tmp_path_factory.mktemp("shared_snap")
        for number, patch in enumerate(patches):
            patch.io.write(path / f"{number}.h5", "DASDAE")
        return dc.spool(path).update(progress=None)

    @pytest.mark.parametrize(
        "derive",
        [
            lambda x: x,
            lambda x: x.chunk(time=None),
            lambda x: x.chunk(time=0.75),
            lambda x: x.select(time=(T0 + np.timedelta64(500, "ms"), None)),
            lambda x: x.select(time=(5, 100), samples=True),
            lambda x: x.select(seed_id=(0, 1), samples=True),
        ],
        ids=["as-is", "joined", "chunked", "range", "samples", "other-dim"],
    )
    def test_contents_are_those_of_the_patches(self, nodes, derive):
        """Contents and index state the labels the patches load with."""
        spool = derive(nodes).snap_coords("time", shared=True)
        loaded = dc.spool(list(spool))
        columns = ["time_min", "time_max", "time_step"]
        assert len(spool)
        assert spool.get_contents()[columns].equals(loaded.get_contents()[columns])
        held = dc.spool(list(derive(nodes))).snap_coords("time", shared=True)
        assert list(held) == list(spool)

    @pytest.mark.parametrize("samples", [(None, None), (5, 100)])
    def test_plans_of_snapped_patches(self, nodes, samples):
        """The index states each whole grid, so plans are those of the patches."""
        view = nodes.select(time=samples, samples=True)
        spool = view.snap_coords("time", shared=True)
        loaded = dc.spool(list(spool))
        for plan in (lambda x: x.chunk(time=0.2), lambda x: x.concatenate(time=None)):
            assert _labels(plan(spool)) == _labels(plan(loaded))

    @pytest.mark.parametrize("late, unit", [(0, "us"), (1, "ns")])
    def test_other_time_units(self, tmp_path, late, unit):
        """Microseconds stay so where they can state the grid, else become ns."""
        patches = []
        for number, first in enumerate((0, 1_000 * STEP, 300_000)):
            time = _node(first).get_array("time").astype("datetime64[us]")
            time = get_coord(start=time[0], step=time[1] - time[0], shape=10)
            patches.append(_node(first, time=time))
            patches[-1].io.write(tmp_path / f"{number}.h5", "DASDAE")
        label = T0 + np.timedelta64(late, "ns")
        for spool in (dc.spool(patches), dc.spool(tmp_path).update(progress=None)):
            out = spool.snap_coords("time", shared=label)
            dtypes = {x.get_coord("time").dtype for x in out}
            assert dtypes == {np.dtype(f"datetime64[{unit}]")}
            assert set(_starts(out)) == {late, 1_000 * STEP + late}
            stated = out.get_contents()["time_min"].to_numpy()
            assert (stated == [x.get_coord("time").min() for x in out]).all()

    def test_how_far_each_moved(self, nodes):
        """time_min before and after tells how far each patch moved."""
        snapped = nodes.snap_coords("time", shared=True)
        before, after = (x.get_contents()["time_min"] for x in (nodes, snapped))
        moved = (after - before).astype("int64").abs()
        assert 0 < moved.max() <= Fraction(10**9, 600)

    def test_riding_coordinate(self):
        """A selection by a coordinate riding the dimension is applied first."""
        patch = _node(0).update_coords(q=("time", np.arange(10) * 1.0))
        spool = dc.spool([patch, _node(400_000), _node(400_000)]).select(q=(3, 5))
        snapped = spool.snap_coords("time", shared=T0 + np.timedelta64(400_000, "ns"))
        assert _labels(snapped)[0] == [x * STEP + 400_000 for x in (3, 4, 5)]

    def test_rechunk_keeps_the_snap(self, nodes):
        """A later plan is made of the snapped patches, not of their sources."""
        whole = nodes.chunk(time=None).snap_coords("time", shared=True)
        rejoined = whole.chunk(time=0.5).chunk(time=None)
        assert _labels(rejoined) == _labels(whole)


@pytest.mark.parametrize("units", [{"data_units": "m/s"}, {"distance": "ft"}])
def test_units_share_no_grid(tmp_path, units):
    """Patches whose data or other dimension has other units keep their grids."""
    patches = []
    for late in (0, 3):
        start = np.datetime64("2024-01-01", "ns") + np.timedelta64(late, "ms")
        step = np.timedelta64(10, "ms")
        coords = {
            "distance": np.arange(2.0),
            "time": dc.get_coord(start=start, step=step, shape=4),
        }
        patch = dc.Patch(np.zeros((2, 4)), coords=coords, dims=("distance", "time"))
        patches.append(patch.set_units("m/s**2", distance="m"))
    other = {"distance": "m", **units}
    patches[1] = patches[1].set_units(other.pop("data_units", "m/s**2"), **other)
    for num, patch in enumerate(patches):
        patch.io.write(tmp_path / f"{num}.h5", "dasdae")
    for spool in (dc.spool(patches), dc.spool(tmp_path).update(progress=None)):
        snapped = spool.snap_coords("time", shared=True)
        assert [x.get_coord("time").min() for x in snapped.sort("time")] == [
            x.get_coord("time").min() for x in patches
        ]

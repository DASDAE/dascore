"""
Tests that a view plans as the patches it loads would.

A selection waits until a patch loads, so ``view.verb(...)`` must group its
patches as ``dc.spool(list(view)).verb(...)`` does: by the labels each patch
keeps, not by those of the source it was cut from.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import dascore as dc
from dascore.exceptions import CoordMergeError
from dascore.units import get_quantity
from dascore.utils._cut_coords import _Cuts
from dascore.warnings import DASCoreWarning

# planning over uneven labels in files reads them, and says so
pytestmark = pytest.mark.filterwarnings("ignore:Planning read")

M, FT = get_quantity("m"), get_quantity("ft")
START = np.datetime64("2024-01-01", "ns")
MS = np.timedelta64(1, "ms")
UNEVEN = np.cumsum(np.random.default_rng(0).integers(1, 20, 300))
# for the tests with the most cases, of which WebAssembly runs one verb
VERBS = ["chunk", pytest.param("concatenate", marks=pytest.mark.wasm_skip)]


def _at(ms):
    """The instant ``ms`` milliseconds in, or each of several."""
    return START + np.asarray(ms) * MS


def _window(first, last):
    """The range between two times in milliseconds."""
    return _at(first), _at(last)


def _ticks(first, count=100, step=10):
    """Evenly spaced milliseconds."""
    return first + np.arange(count) * step


def _patch(time, distance, **coords):
    """
    A patch at these milliseconds and metres.

    Each sample is worked out from its labels, so a sample joined under
    another's labels shows (`_assert_labelled`).
    """
    time, distance = np.asarray(time), np.asarray(distance)
    coords = {"distance": distance, "time": _at(time)} | coords
    shape = len(distance), len(time)
    patch = dc.Patch(np.zeros(shape), coords=coords, dims=("distance", "time"))
    return patch.new(data=_samples(patch))


def _samples(patch):
    """The sample at each of a patch's labels, in a dtype which holds them all."""
    time = (patch.get_array("time") - START) / MS
    return np.add.outer(patch.get_array("distance").astype(np.float64) * 1e5, time)


def _assert_labelled(patch):
    """Each sample is the one its labels name."""
    expected, data = _samples(patch), patch.transpose("distance", "time", ...).data
    assert np.isfinite(data).all()
    # any dimension beyond these two repeats the samples
    expected = np.expand_dims(expected, tuple(range(2, data.ndim)))
    assert np.allclose(data, expected, rtol=0, atol=1e-3)


def _assert_as_loaded(view, verb, number, **kwargs):
    """A view's plan makes ``number`` outputs, those its loaded patches make."""
    loaded = dc.spool(list(view))
    out, expected = (list(getattr(x, verb)(**kwargs)) for x in (view, loaded))
    assert len(getattr(view, verb)(**kwargs)) == len(out) == number
    assert len(expected) == number
    for patch, other in zip(out, expected, strict=True):
        assert patch.equals(other)
        _assert_labelled(patch)
    assert sum(x.data.size for x in out) == sum(x.data.size for x in loaded)


@pytest.fixture(
    params=["memory", "directory", pytest.param("union", marks=pytest.mark.wasm_skip)]
)
def store(request, tmp_path):
    """Serve patches from memory, from a file each, or the first beside files."""

    def _store(*patches):
        held = {"memory": len(patches), "union": 1}.get(request.param, 0)
        memory = dc.spool(list(patches[:held]))
        if held == len(patches):
            return memory
        for num, patch in enumerate(patches[held:]):
            patch.io.write(tmp_path / f"{num}.h5", "DASDAE")
        files = dc.spool(tmp_path).update(progress=None)
        return memory + files if held else files

    return _store


# two stretches of fiber which adjoin, channel after channel
NEAR, FAR = np.arange(4.0), np.arange(4.0, 8.0)
# what cuts the time each stretch holds, the times, and the outputs left along
# distance
ALONG_DISTANCE = {
    "aligned starts": ({"time": _window(200, 700)}, (_ticks(0), _ticks(0)), 1),
    "different starts": ({"time": _window(200, 700)}, (_ticks(0), _ticks(50)), 1),
    "bounds off the samples": ({"time": _window(203, 698)}, (_ticks(0), _ticks(50)), 1),
    "open end": ({"time": (_at(200), None)}, (_ticks(0), _ticks(50, 95)), 1),
    "half a step apart": ({"time": _window(200, 700)}, (_ticks(0), _ticks(5)), 2),
    "another step": ({"time": _window(200, 700)}, (_ticks(0), _ticks(0, 200, 5)), 2),
    "one whole, one cut": (
        {"time": _window(200, 700)},
        (_ticks(200, 51), _ticks(50)),
        1,
    ),
    "descending": (
        {"time": _window(200, 700)},
        (_ticks(990, step=-10), _ticks(1040, step=-10)),
        1,
    ),
    "opposite directions": (
        {"time": _window(200, 700)},
        (_ticks(0), _ticks(990, step=-10)),
        2,
    ),
    "uneven": (
        {"time": _window(UNEVEN[60], UNEVEN[150])},
        (UNEVEN[:200], UNEVEN[30:230]),
        1,
    ),
    "uneven, one whole": (
        {"time": _window(UNEVEN[60], UNEVEN[150])},
        (UNEVEN[:200], UNEVEN[60:151]),
        1,
    ),
    "uneven, one label moved": (
        {"time": _window(UNEVEN[60], UNEVEN[150])},
        (UNEVEN[:200], UNEVEN[:200] + (np.arange(200) == 100)),
        2,
    ),
    "relative, one start": (
        {"time": (0.2, 0.7), "relative": True},
        (_ticks(0), _ticks(0, 120)),
        1,
    ),
    "relative, two starts": (
        {"time": (0.2, 0.7), "relative": True},
        (_ticks(0), _ticks(50)),
        2,
    ),
    "relative, uneven": (
        {"time": (0.2, 0.7), "relative": True},
        (UNEVEN[:200], UNEVEN[:150]),
        1,
    ),
    "relative to the end": (
        {"time": (-0.5, None), "relative": True},
        (_ticks(0), _ticks(400, 60)),
        1,
    ),
    "samples, one start": (
        {"time": (10, 60), "samples": True},
        (_ticks(0), _ticks(0, 120)),
        1,
    ),
    "samples, two starts": (
        {"time": (10, 60), "samples": True},
        (_ticks(0), _ticks(50)),
        2,
    ),
    "samples from the end": (
        {"time": (-50, None), "samples": True},
        (_ticks(0), _ticks(400, 60)),
        1,
    ),
}


class TestPlansAsLoaded:
    """A view groups its patches as it would group them loaded (#1840)."""

    @pytest.mark.parametrize("verb", VERBS)
    @pytest.mark.parametrize("case", ALONG_DISTANCE)
    def test_join_along_distance(self, store, case, verb):
        """Stretches of fiber join where their cut times are equal, and only there."""
        select, (near, far), number = ALONG_DISTANCE[case]
        view = store(_patch(near, NEAR), _patch(far, FAR)).select(**select)
        _assert_as_loaded(view, verb, number, distance=None)

    @pytest.mark.parametrize("verb", ["concatenate", "chunk"])
    @pytest.mark.parametrize(
        "select, number",
        [
            ({"distance": (3, 6)}, 1),
            ({"distance": (2.7, 6.2)}, 1),
            ({"distance": (3 * M, 6 * M)}, 1),
            ({"distance": (9.5 * FT, 20 * FT)}, 1),
            ({"distance": (1, 4), "samples": True}, 2),
            ({"distance": (3, 6), "time": (_at(300), _at(1500))}, 1),
        ],
        ids=["value", "off the samples", "quantity", "feet", "samples", "both"],
    )
    def test_join_along_time(self, store, select, number, verb):
        """Files covering different channels join where one range cuts them alike."""
        first, second = np.arange(10.0), np.arange(2.0, 12)
        patches = _patch(_ticks(0), first), _patch(_ticks(1000), second)
        patches = [x.set_units(distance="m") for x in patches]
        _assert_as_loaded(store(*patches).select(**select), verb, number, time=None)

    @pytest.mark.parametrize("verb", ["concatenate", "chunk"])
    def test_select_by_a_rider(self, store, verb):
        """A range of a coordinate riding the cut dimension cuts it too."""
        first, second = np.arange(10.0), np.arange(2.0, 12)
        view = store(
            _patch(_ticks(0), first, depth=("distance", first * 2 + 1)),
            _patch(_ticks(1000), second, depth=("distance", second * 2 + 1)),
        ).select(depth=(7, 13))
        _assert_as_loaded(view, verb, 1, time=None)

    def test_concatenate_on_a_new_dimension(self, store):
        """Cut patches stack where every dimension they keep is equal."""
        patches = _patch(_ticks(0), NEAR), _patch(_ticks(50), NEAR)
        view = store(*patches).select(time=_window(200, 700))
        (out,) = view.concatenate(shot=None)
        assert out.shape == (4, 51, 2)
        for num, patch in enumerate(view):
            _assert_labelled(patch)
            assert np.array_equal(out.data[..., num], patch.data)

    def test_rounding_is_not_forgiven(self, store):
        """Cuts a rounding error apart stay apart, as they do once loaded."""
        fiber = dc.get_coord(start=0.0, step=0.1, shape=(50,))
        other = dc.get_coord(start=0.7, step=0.1, shape=(50,))
        view = store(_patch(_ticks(0), fiber), _patch(_ticks(1000), other))
        view = view.select(distance=(1, 2))
        one, two = (x.get_array("distance") for x in view)
        assert np.allclose(one, two) and not np.array_equal(one, two)
        for verb in ("concatenate", "chunk"):
            _assert_as_loaded(view, verb, 2, time=None)

    def test_two_windows_of_one_source(self, store):
        """Equal sources cut by different windows stay apart."""
        spool = store(_patch(_ticks(0), NEAR), _patch(_ticks(0), FAR))
        view = spool[:1].select(time=_window(200, 700))
        view += spool[1:].select(time=_window(300, 800))
        for verb in ("concatenate", "chunk"):
            _assert_as_loaded(view, verb, 2, distance=None)

    def test_mixed_units(self, store):
        """Metres and centimetres are apart cut as they are whole."""
        metres = _patch(_ticks(0), np.arange(10.0)).set_units(distance="m")
        others = _patch(_ticks(1000), np.arange(2.0, 12)).set_units(distance="m")
        spool = store(metres, others.convert_units(distance="cm"))
        view = spool.select(distance=(3 * M, 6 * M))
        loaded = dc.spool(list(view))
        for verb in ("concatenate", "chunk"):
            out, expected = (getattr(x, verb)(time=None) for x in (view, loaded))
            assert len(out) == len(expected) == len(spool.concatenate(time=None))
            assert all(x.equals(y) for x, y in zip(out, expected, strict=True))

    def test_planning_again(self, store):
        """A plan of a plan keeps joined what the first one joined."""
        patches = [_patch(_ticks(1000 * x), np.arange(x, x + 10.0)) for x in range(3)]
        joined = store(*patches).select(distance=(3, 8)).chunk(time=None)
        _assert_as_loaded(joined, "chunk", 1, time=None)
        _assert_as_loaded(joined, "chunk", 6, time=0.5)
        _assert_as_loaded(joined.select(distance=(4, 6)), "chunk", 6, time=0.5)

    @pytest.mark.parametrize("verb", ["concatenate", "chunk"])
    @pytest.mark.parametrize("step", [1, -1])
    def test_selecting_from_a_plan(self, store, step, verb):
        """Patches a plan made are cut as any others are, whichever way they run."""
        fiber = np.arange(12)
        patches = [
            _patch(_ticks(0), fiber[:10][::step]),
            _patch(_ticks(1000), fiber[2:][::step]),
        ]
        view = store(*patches).chunk(distance=None).select(distance=(3, 8))
        _assert_as_loaded(view, verb, 1, time=None)

    @pytest.mark.parametrize("dim", ["time", "distance"])
    @pytest.mark.parametrize("plan", ["concatenate", "chunk", "pieces"])
    def test_windows_after_a_rider(self, store, plan, dim):
        """A window ends on samples that a selection before the plan left (#1940)."""
        patches = []
        for place in (np.arange(60), np.arange(60, 120)):  # seconds or metres
            labels = {"time": place * 1000, "distance": NEAR}
            if dim == "distance":
                labels = {"time": _ticks(0), "distance": place * 1.0}
            patches.append(_patch(**labels, source=(dim, place % 2)))
        view = store(*patches).select(source=(0, 0))
        if plan == "pieces":
            joined = view.chunk(**{dim: 30})
        else:
            joined = getattr(view, plan)(**{dim: None})
        # the selection left out the sample at either end of the window
        window, kept = (21, 101), np.arange(22, 101, 2)
        if dim == "time":
            window, kept = _window(21_000, 101_000), _at(kept * 1000)
        cut = joined.cut(**{dim: [window]})
        (patch,), (row,) = cut, cut.get_contents().to_dict("records")
        assert np.array_equal(patch.get_array(dim), kept)
        assert (row[f"{dim}_min"], row[f"{dim}_max"]) == (kept[0], kept[-1])
        _assert_labelled(patch)


class TestRiders:
    """Coordinates riding a cut dimension are policed by the labels that load."""

    def view(self, store, near, far, starts=(0, 50)):
        """Two stretches with a rider along time, cut to one window."""
        first, second = (_ticks(x) for x in starts)
        return store(
            _patch(first, NEAR, temp=("time", near)),
            _patch(second, FAR, temp=("time", far)),
        ).select(time=_window(200, 700))

    @pytest.mark.parametrize("verb", ["concatenate", "chunk"])
    @pytest.mark.parametrize(
        "labels",
        [np.arange(300.0) * 0.5, UNEVEN * 1.0, UNEVEN.astype(str)],
        ids=["even", "uneven", "text"],
    )
    def test_equal_once_cut(self, store, labels, verb):
        """Riders whose sources differ join where the labels kept are equal."""
        view = self.view(store, labels[:100], labels[5:105])
        _assert_as_loaded(view, verb, 1, distance=None)

    @pytest.mark.parametrize("verb", ["concatenate", "chunk"])
    def test_one_whole(self, store, verb):
        """A rider left whole joins one the index cannot cut."""
        labels = UNEVEN * 1.0
        view = store(
            _patch(_ticks(200, 51), NEAR, temp=("time", labels[20:71])),
            _patch(_ticks(0), FAR, temp=("time", labels[:100])),
        ).select(time=_window(200, 700))
        _assert_as_loaded(view, verb, 1, distance=None)

    @pytest.mark.parametrize("verb", ["concatenate", "chunk"])
    @pytest.mark.parametrize("labels", [np.arange(300.0) * 0.5, UNEVEN * 1.0])
    def test_different_labels_conflict(self, store, labels, verb):
        """Riders that differ in the window conflict, as their patches do."""
        view = self.view(store, labels[:100], labels[6:106])
        for spool in (view, dc.spool(list(view))):
            with pytest.raises(CoordMergeError, match="temp"):
                list(getattr(spool, verb)(distance=None))

    def test_one_without_it(self, store):
        """A patch without a rider whose labels nothing read conflicts in chunk."""
        near = _patch(_ticks(0), NEAR, temp=("time", UNEVEN[:100] * 1.0))
        view = store(near, _patch(_ticks(50), FAR)).select(time=_window(200, 700))
        for spool in (view, dc.spool(list(view))):
            with pytest.raises(CoordMergeError, match="temp"):
                spool.chunk(distance=None)
        _assert_as_loaded(view, "concatenate", 1, distance=None)

    def test_different_labels_dropped(self, store):
        """A chunk told to drop what conflicts drops a rider cut differently."""
        labels = UNEVEN * 1.0
        view = self.view(store, labels[:100], labels[6:106])
        (patch,) = view.chunk(distance=None, conflict="drop")
        assert patch.shape == (8, 51)
        assert "temp" not in patch.coords.coord_map
        _assert_labelled(patch)

    @pytest.mark.parametrize("verb", ["concatenate", "chunk"])
    @pytest.mark.parametrize("first", [0, 2], ids=["equal", "equal once cut"])
    def test_along_no_dimension(self, store, first, verb):
        """A coordinate on no dimension, as a spectrum's times, is cut as well."""
        view = store(
            _patch(_ticks(0), NEAR, corner=(None, np.arange(6.0))),
            _patch(_ticks(0), FAR, corner=(None, np.arange(first, first + 6.0))),
        ).select(corner=(3, 5))
        assert view.get_gaps("distance").empty
        _assert_as_loaded(view, verb, 1, distance=None)


class TestSeveralDimensions:
    """Coordinates on several dimensions are policed by the labels that load."""

    def view(self, store, *temps, starts=(0, 50), **select):
        """Two stretches whose ``temp`` is along time and shot, cut to a window."""
        patches = []
        for start, distance, temp in zip(starts, (NEAR, FAR), temps, strict=True):
            patch = _patch(_ticks(start), distance)
            patch = patch.new(
                data=np.repeat(patch.data[..., None], 3, axis=-1),
                coords={**patch.coords.coord_map, "shot": np.arange(3)},
                dims=("distance", "time", "shot"),
            )
            if temp is not None:
                temp = np.add.outer(np.asarray(temp) * 1.0, np.arange(3) * 1e3)
                patch = patch.update_coords(temp=(("time", "shot"), temp))
            patches.append(patch)
        return store(*patches).select(**{"time": _window(200, 700), **select})

    @pytest.mark.parametrize("verb", ["concatenate", "chunk"])
    @pytest.mark.parametrize("select", [{}, {"shot": (1, 2)}], ids=["one", "both"])
    def test_equal_once_cut(self, store, select, verb):
        """Sources which differ join where the labels kept are equal."""
        view = self.view(store, UNEVEN[:100], UNEVEN[5:105], **select)
        _assert_as_loaded(view, verb, 1, distance=None)

    @pytest.mark.parametrize("verb", ["concatenate", "chunk"])
    def test_one_whole(self, store, verb):
        """A patch the selection leaves whole joins one it cuts alike."""
        view = self.view(
            store, UNEVEN[20:120], UNEVEN[:100], starts=(200, 0), time=_window(200, 990)
        )
        assert [x.shape for x in view] == [(4, 80, 3)] * 2
        _assert_as_loaded(view, verb, 1, distance=None)

    @pytest.mark.parametrize("verb", ["concatenate", "chunk"])
    def test_different_labels_conflict(self, store, verb):
        """Labels which differ in the window conflict, as their patches do."""
        view = self.view(store, UNEVEN[:100], UNEVEN[6:106])
        for spool in (view, dc.spool(list(view))):
            with pytest.raises(CoordMergeError, match="temp"):
                list(getattr(spool, verb)(distance=None))

    def test_one_without_it(self, store):
        """A patch without the coordinate conflicts in chunk, and not once joined."""
        view = self.view(store, UNEVEN[:100], None)
        for spool in (view, dc.spool(list(view))):
            with pytest.raises(CoordMergeError, match="temp"):
                spool.chunk(distance=None)
        _assert_as_loaded(view, "concatenate", 1, distance=None)

    @pytest.mark.parametrize("offset", [5, 6], ids=["equal", "moved"])
    def test_drop(self, store, offset):
        """A chunk told to drop what conflicts drops only labels which differ."""
        view = self.view(store, UNEVEN[:100], UNEVEN[offset : offset + 100])
        kwargs = {"distance": None, "conflict": "drop"}
        out, expected = view.chunk(**kwargs), dc.spool(list(view)).chunk(**kwargs)
        assert ("temp" in out[0].coords.coord_map) is (offset == 5)
        assert out[0].equals(expected[0])
        _assert_labelled(out[0])

    @pytest.mark.parametrize("verb", ["concatenate", "chunk"])
    def test_along_the_planned_dimension(self, store, verb):
        """A coordinate partly along the planned dimension is joined along it."""
        temp = np.add.outer(NEAR, np.arange(100.0))
        view = store(
            _patch(_ticks(0), NEAR, temp=(("distance", "time"), temp)),
            _patch(_ticks(50), FAR, temp=(("distance", "time"), temp + 9)),
        ).select(time=_window(200, 700))
        _assert_as_loaded(view, verb, 1, distance=None)


class TestUnreadLabels:
    """Cuts only a file's labels could settle are grouped by their sources."""

    @pytest.fixture
    def directory(self, tmp_path):
        """Files with uneven times: two of one kind, and one of another."""
        moved = UNEVEN[:200] + (np.arange(200) == 100)
        times = (UNEVEN[:200], UNEVEN[:200], moved)
        for num, time in enumerate(times):
            distance = np.arange(4.0) + 4 * num
            _patch(time, distance).io.write(tmp_path / f"{num}.h5", "DASDAE")
        return dc.spool(tmp_path).update(progress=None)

    @pytest.mark.parametrize("verb", ["concatenate", "chunk"])
    def test_one_source_joins(self, directory, verb):
        """One selection cuts equal sources equally, and nothing is read."""
        view = directory.select(time=(10, 60), samples=True)
        with warnings.catch_warnings():
            warnings.simplefilter("error", DASCoreWarning)
            out = list(getattr(view, verb)(distance=None))
        assert [x.shape for x in out] == [(8, 50), (4, 50)]
        for patch in out:
            _assert_labelled(patch)

    @pytest.mark.parametrize("dtype", ["float16", "float32"])
    @pytest.mark.parametrize("verb", ["concatenate", "chunk"])
    def test_small_floats(self, store, dtype, verb):
        """Labels the index states only roughly join as they load."""
        fiber = (np.arange(20) * 0.1).astype(dtype)
        view = store(_patch(_ticks(0), fiber), _patch(_ticks(1000), fiber))
        view = view.select(distance=(0.45, 1.2), relative=True)
        loaded = dc.spool(list(view))
        out, expected = (list(getattr(x, verb)(time=None)) for x in (view, loaded))
        assert len(out) == len(expected) == 1
        assert out[0].equals(expected[0])
        _assert_labelled(out[0])

    @pytest.mark.parametrize("dtype", ["float16", "float32"])
    @pytest.mark.parametrize("verb", ["concatenate", "chunk"])
    def test_small_floats_of_two_sources(self, store, dtype, verb):
        """A range cuts different small floats to equal ones."""
        fiber = (np.arange(22) * 0.5).astype(dtype)
        view = store(_patch(_ticks(0), fiber[:20]), _patch(_ticks(1000), fiber[2:]))
        _assert_as_loaded(view.select(distance=(1.2, 6.2)), verb, 1, time=None)


class TestOtherPlans:
    """Reports and the other verbs group a view's patches as chunk does."""

    @pytest.fixture
    def view(self, store):
        """Two joined files and a later one, whose channels one range cuts alike."""
        patches = [
            _patch(_ticks(start), np.arange(num, num + 10.0))
            for num, start in enumerate((0, 1000, 2500))
        ]
        return store(*patches).select(distance=(3, 8))

    def test_reports(self, view):
        """Gaps and coverage find the one group chunk joins."""
        (gap,) = view.get_gaps("time").to_dict("records")
        assert (gap["time_min"], gap["time_max"]) == (_at(1990), _at(2500))
        assert len(view.get_coverage("time")) == 1
        loaded = dc.spool(list(view))
        for name in ("get_gaps", "get_coverage"):
            got, expected = (getattr(x, name)("time") for x in (view, loaded))
            assert got["time_min"].tolist() == expected["time_min"].tolist()

    def test_cut(self, view):
        """A window over two files loads as one patch."""
        (out,) = view.cut(time=[_window(900, 1100)])
        assert out.shape == (6, 21)
        _assert_labelled(out)

    def test_fill_gaps(self, view):
        """A gap between files is filled once their channels match."""
        (out,) = view.fill_gaps(time=1)
        assert out.shape == (6, 350)
        assert np.isnan(out.data).sum() == 6 * 50

    def test_xarray(self, store):
        """Patches whose samples are cut alike export as one leaf."""
        pytest.importorskip("xarray")
        pytest.importorskip("dask")
        short = _patch(_ticks(1000), np.arange(8.0))
        spool = store(_patch(_ticks(0), np.arange(10.0)), short)
        view = spool.select(distance=(2, 6), samples=True)
        tree = view.io.to_xarray()
        (leaf,) = (x.dataset for x in tree.subtree if x.dataset.data_vars)
        (patch,) = view.chunk(time=None)
        _assert_labelled(patch)
        assert dict(zip(patch.dims, patch.shape)) == dict(leaf.sizes)
        np.testing.assert_array_equal(leaf["data"].values, patch.data)


class TestEqualSources:
    """Equal sources cut alike join, wherever each of them is held."""

    @pytest.mark.parametrize("verb", VERBS)
    @pytest.mark.parametrize("rider", [[4, 5, 7, 9], [4.0, 5.0, 6.0, 7.0]])
    @pytest.mark.parametrize(
        "selection",
        [
            dict(distance=(1, 3), samples=True),
            dict(distance=(1, 3)),
            dict(distance=(1, 3), relative=True),
            dict(depth=(1, 3), samples=True),
            dict(depth=(5, 7)),
            dict(depth=(1, -1), relative=True),
        ],
    )
    def test_uneven_channels(self, store, verb, rider, selection):
        """Uneven channels, or a rider on them, cut two patches alike."""
        patches = [
            _patch(_ticks(x), [0, 1, 3, 4]).update_coords(depth=("distance", rider))
            for x in (0, 1000)
        ]
        _assert_as_loaded(store(*patches).select(**selection), verb, 1, time=None)

    @pytest.mark.parametrize("verb", VERBS)
    @pytest.mark.parametrize(
        "selection",
        [
            dict(depth=(30, 90)),
            dict(depth=(2, -2), relative=True),
            dict(depth=(2, 12), samples=True),
        ],
    )
    @pytest.mark.parametrize("rider", [UNEVEN[:16], 10.0 * np.arange(16)])
    def test_patch_beside_a_plan(self, store, verb, rider, selection):
        """A patch joins one planned from its parts, whose rider is unknown."""
        whole, later = (
            _patch(_ticks(x), np.arange(16.0), depth=("distance", rider))
            for x in (0, 1000)
        )
        halves = [later.select(distance=x) for x in ((0, 7), (8, 15))]
        spool = dc.spool([whole]) + store(*halves).chunk(distance=None)
        _assert_as_loaded(spool.select(**selection), verb, 1, time=None)

    @pytest.mark.parametrize("verb", ["chunk", "concatenate"])
    def test_samples_of_other_riders(self, store, verb):
        """Samples cut channels alike whatever rides them, so riders conflict."""
        patches = [
            _patch(_ticks(x), [0, 1, 3, 4]).update_coords(depth=("distance", depth))
            for x, depth in ((0, [4, 5, 7, 9]), (1000, [1, 2, 7, 8]))
        ]
        view = store(*patches).select(depth=(1, 3), samples=True)
        with pytest.raises(CoordMergeError, match="depth"):
            list(getattr(view, verb)(time=None))

    def test_unknown_sources(self):
        """Of cuts whose sources state no identity, one unknown leaves all so."""
        cuts = [{"distance": 1}, {}, {"distance": 2}]
        _Cuts._share(cuts, [None, None, "cut:a"], "distance")
        assert cuts == [{}, {}, {"distance": 2}]


class TestKindsOfTime:
    """Times whose step, kind or identity the index states in another way."""

    @pytest.mark.parametrize("verb", ["chunk", "concatenate"])
    def test_one_side_of_a_gap(self, store, verb):
        """Times with a gap state no step until a selection leaves one side."""
        near, far = (
            dc.spool([_patch(_ticks(x, 50), distance) for x in (0, 1000)])
            .concatenate(time=None)[0]
            .new()
            for distance in (NEAR, FAR)
        )
        view = store(near, far).select(time=_window(100, 400))
        _assert_as_loaded(view, verb, 1, distance=None)

    @pytest.mark.parametrize("verb", ["chunk", "concatenate"])
    def test_dates_beside_numbers(self, store, verb):
        """Patches timed by dates and by numbers join each with their kind."""
        dated = [_patch(_ticks(0), x) for x in (NEAR, FAR)]
        numbered = [x.update_coords(time=np.arange(100.0)) for x in dated]
        view = store(*dated, *numbered).select(time=(20, 50), samples=True)
        out, expected = (
            list(getattr(x, verb)(distance=None)) for x in (view, dc.spool(list(view)))
        )
        assert [x.shape for x in out] == [(8, 30), (8, 30)]
        kinds = {x.get_coord("time").dtype.kind for x in out}
        assert kinds == {"M", "f"}
        for patch in out:
            assert any(patch.equals(x) for x in expected)

    @pytest.mark.parametrize("verb", ["chunk", "concatenate"])
    def test_samples_of_a_plan(self, store, verb):
        """A plan of uneven times cut by samples states no identity, and joins."""
        uneven = [_patch(UNEVEN[:40], x) for x in (NEAR, FAR)]
        plan = store(*uneven).concatenate(time=None)
        view = plan.select(time=(5, 20), samples=True)
        _assert_as_loaded(view, verb, 1, distance=None)


class TestPickedSamples:
    """Flags and positions keep samples which the index can't name."""

    @staticmethod
    def _line(size, **coords):
        """Samples a second apart, holding their own numbers."""
        num = np.arange(size, dtype=float)
        coords = {x: ("time", y) for x, y in ({"number": num} | coords).items()}
        return dc.Patch(num, {"time": num} | coords, ("time",))

    @staticmethod
    def _stations(start, names, **coords):
        """Four seconds of some stations."""
        coords = {x: ("station", y) for x, y in coords.items()}
        coords |= {"station": names, "time": np.arange(start, start + 4.0)}
        return dc.Patch(np.zeros((len(names), 4)), coords, ("station", "time"))

    @staticmethod
    def _stated(spool, name="time"):
        """What the contents state of a coordinate."""
        row = spool.get_contents().iloc[0]
        return [float(row[f"{name}_{x}"]) for x in ("min", "max", "step")]

    def test_flag_leaves_no_step(self, store):
        """Every third sample is not on the step of them all."""
        view = store(self._line(26, flag=np.arange(26) % 3)).select(flag=(1, 1))
        assert np.isnan(self._stated(view)[2])
        assert self._stated(view.load_coords()) == [1, 25, 3]
        bare = store(self._line(26, flag=np.arange(26) % 3).drop_coords("number"))
        assert self._stated(bare.select(flag=(1, 1)).load_coords()) == [1, 25, 3]

    def test_ordered_rider_keeps_step(self, store):
        """A range of labels in order keeps neighbours, on the step they had."""
        view = store(self._line(9, depth=np.arange(9.0) ** 2)).select(depth=(3, 30))
        assert self._stated(view)[2] == 1

    def test_positions_after_missing_label(self, store):
        """A range drops NaN, so positions after it count without that sample."""
        labels = [0, 1, np.nan, 2, 3, 4, 5, 6]
        view = store(self._line(8, y=labels)).select(y=(0, None))
        view = view.select(time=(2, 5), samples=True)
        low, high, _ = self._stated(view)
        assert low <= 3 and high >= 5
        assert view[0].get_array("time").tolist() == [3, 4, 5]
        (out,) = view.chunk(time=None)
        assert out.data.tolist() == [3, 4, 5]

    def test_fill_after_missing_label(self, store):
        """The sample a range dropped is filled, positions taken or not."""
        view = store(self._line(6, y=[0, 1, np.nan, 2, 3, 4])).select(y=(0, None))
        for spool in (view, view.select(time=(0, None), samples=True)):
            (out,) = spool.fill_gaps(time=None)
            assert np.array_equal(out.data, [0, 1, np.nan, 3, 4, 5], equal_nan=True)

    def test_whole_number_flag_keeps_all(self, store):
        """No whole number is missing, so a range of all of them cuts nothing."""
        spool = store(self._line(8, flag=np.arange(8) % 2)).select(flag=(0, 1))
        assert self._stated(spool.select(time=(2, 5), samples=True)) == [2, 4, 1]
        assert len(spool.select(time=(2, 5), samples=True).select(time=(0, 1))) == 0

    def test_covering_flag_reads_nothing(self, tmp_path):
        """Uneven labels state no step anyway, so a flag that cuts none reads none."""
        coords = {"x": [0.0, 2.0, 8.0], "flag": ("x", [1, 0, 1])}
        dc.Patch(np.arange(3.0), coords, ("x",)).io.write(tmp_path / "0.h5", "DASDAE")
        view = dc.spool(tmp_path).update(progress=None).select(flag=(0, 1))
        with warnings.catch_warnings():
            warnings.simplefilter("error", DASCoreWarning)
            assert view.load_coords() is view

    def test_coordinate_on_no_dimension(self, store):
        """An emptied coordinate that lies on no dimension leaves the samples."""
        patch = self._line(6).update_coords(corner=(None, np.array([42.0])))
        view = store(patch).select(corner=(1, 2), samples=True)
        plans = (view.chunk(time=None), view.cut(time=[[0, 5]]), view.fill_gaps("time"))
        for spool in plans:
            assert [x.data.tolist() for x in spool] == [list(range(6))]

    def test_spectrum(self):
        """Positions on the time a spectrum came from leave it whole."""
        patch = self._line(6).dft("time")
        view = dc.spool(patch).select(time=(1, 3), samples=True)
        (out,) = view.chunk(ft_time=None)
        assert np.array_equal(out.data, view[0].data)

    def test_other_stations_read_nothing(self, tmp_path):
        """Files whose stations can't be the same are not opened."""
        for num, names in enumerate((["AAA", "BBB"], ["CCC", "DDD"])):
            self._stations(4 * num, names).io.write(tmp_path / f"{num}.h5", "DASDAE")
        view = dc.spool(tmp_path).update(progress=None)
        with warnings.catch_warnings():
            warnings.simplefilter("error", DASCoreWarning)
            out = view.select(station=(0, None), samples=True).chunk(time=None)
            assert len(out) == 2

    def test_positions_past_one_label(self, store):
        """A patch of one sample is known to hold none past it."""
        view = store(self._line(1)).select(time=(1, 3), samples=True)
        assert np.isnan(self._stated(view)).all()
        assert view[0].shape == (0,)

    def test_flag_then_another_coordinate(self, store):
        """Plans after two selections go by the samples left, in either order."""
        spool = store(self._line(30, good=np.arange(30) % 2))
        first = spool.select(good=(1, 1)).select(number=(12, 25))
        other = spool.select(number=(12, 25)).select(good=(1, 1))
        for view in (first, other):
            pieces = [x.data.tolist() for x in view.chunk(time=8, keep_partial=True)]
            assert pieces == [[13, 15, 17, 19], [21, 23, 25]]
            (one,) = view.fill_gaps(time=None).select(time=(23, 23))
            assert one.data.tolist() == [23]

    @pytest.mark.parametrize("load", [False, True])
    def test_position_joins_one_station(self, store, load):
        """One station joins however many its file holds beside it."""
        view = store(self._stations(0, ["AAA", "BBB"]), self._stations(4, ["AAA"]))
        view = view.select(station=(0, 1), samples=True)
        (out,) = (view.load_coords() if load else view).chunk(time=None)
        assert out.get_array("station").tolist() == ["AAA"]
        assert out.get_array("time").tolist() == list(range(8))

    @pytest.mark.parametrize("load", [False, True])
    def test_position_keeps_two_stations(self, store, load):
        """Stations differing in the middle stay apart after a plan."""
        channel = ["Z", "Z", "Z", "N"]
        patches = [
            self._stations(0, ["AAA", x, "YYY", "ZZZ"], channel=channel)
            for x in ("BBB", "CCC")
        ]
        view = store(*patches).select(channel="Z").chunk(time=None)
        view = view.select(station=(1, 2), samples=True)
        out = (view.load_coords() if load else view).chunk(time=None)
        # they start together, so files list them in either order
        found = sorted(x.get_array("station").tolist() for x in out)
        assert found == [["BBB"], ["CCC"]]

    def test_range_then_flag_keeps_channels_apart(self, store):
        """Channels differing in the middle stay apart after both (#2055)."""
        patches = [
            dc.Patch(
                np.zeros((3, 4)),
                {
                    "distance": np.array(distance),
                    "time": np.arange(start, start + 4.0),
                    "good": ("distance", np.ones(3)),
                },
                ("distance", "time"),
            )
            for start, distance in ((0, [0, 10, 30]), (4, [0, 20, 30]))
        ]
        out = store(*patches).select(distance=(5, 40)).select(good=(1, 1))
        found = [x.get_array("distance").tolist() for x in out.chunk(time=None)]
        assert found == [[10, 30], [20, 30]]

    def test_load_coordinate_on_no_dimension(self, store):
        """A coordinate on no dimension is stated beside another selection."""
        patch = self._line(6).update_coords(corner=(None, np.array([1.0, 2, 4])))
        view = store(patch).select(corner=(0, 2), samples=True)
        view = view.select(time=(1, 3), samples=True).load_coords("corner")
        assert not view.unresolved_coords
        assert view.get_contents()["corner_max"].tolist() == [2.0]

    def test_same_stations_read_nothing(self, tmp_path):
        """Files of the same stations are cut alike, so none is opened."""
        for num in range(3):
            patch = self._stations(4 * num, ["AAA", "BBB", "CCC"])
            patch.io.write(tmp_path / f"{num}.h5", "DASDAE")
        view = dc.spool(tmp_path).update(progress=None)
        with warnings.catch_warnings():
            warnings.simplefilter("error", DASCoreWarning)
            view = view.select(station=(1, 2), samples=True).chunk(time=None)
        assert view[0].shape == (1, 12)

    def test_load_coords_leaves_out_emptied(self, store):
        """Reading a coordinate leaves out patches which hold no sample."""
        view = store(self._stations(0, ["A", "B", "C"], depth=[0.0, 1, 5]))
        view = view.select(station=(0, 2), samples=True)
        view = view.select(time=(9, None), samples=True).load_coords()
        assert list(view.concatenate(time=None)) == []

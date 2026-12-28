"""
Selecting a spool's patches by the labels of a text coordinate.

The index holds the smallest and largest label of each, which settles the
patches with one label. The others are cut as they load, so these check that
a spool gives what its patches do and states nothing false before that.
"""

from __future__ import annotations

import re

import numpy as np
import pytest

import dascore as dc
from dascore.core import concat_coords
from dascore.exceptions import CoordError, CoordMergeError, InvalidSpoolQueryError
from dascore.utils._text_labels import may_hold_label
from dascore.utils.misc import suppress_warnings
from dascore.warnings import DASCoreWarning


def _traces(*names, t0=0, x=None):
    """A patch of traces, one per "station.channel" name, with four times."""
    stations, channels = zip(*(n.split(".") for n in names), strict=True)
    x = np.arange(len(names)) if x is None else x
    coords = {
        "x": np.asarray(x, dtype=float),
        "time": np.arange(4.0) + t0,
        "name": ("x", list(names)),
        "station": ("x", list(stations)),
        "channel": ("x", list(channels)),
        "depth": ("x", np.arange(len(names)) * 2.0),
    }
    data = np.arange(len(names) * 4.0).reshape(-1, 4) + 100 * t0
    return dc.Patch(data=data, coords=coords, dims=("x", "time"))


def _write(patches, path):
    """A directory spool of the patches, one file each."""
    path.mkdir()
    for num, patch in enumerate(patches):
        patch.io.write(path / f"{num}.h5", "dasdae")
    return dc.spool(path).update(progress=None)


def _held(patches):
    """What each patch with samples holds, in an order of its own."""
    names = ("time", "x", "name", "depth")
    return sorted(
        [*(p.get_array(n).tolist() for n in names), np.asarray(p.data).tolist()]
        for p in patches
        if p.size
    )


@pytest.fixture(scope="module")
def patches():
    """Patches of several channels and of one, and two no label selects."""
    numbers = _traces("A.HHE", "B.HHE", t0=12)
    return [
        _traces("A.HHE", "A.HHZ", "B.HHE", "B.HHZ"),
        _traces("A.HHE", "B.HHZ", "C.HHN", "C.HHZ", t0=4),
        _traces("A.HHE", "B.HHN", "C.HHZ", t0=8),
        _traces("A.HHZ", "B.HHZ", t0=8),
        _traces("A.BHZ", t0=8),
        numbers.update_coords(channel=("x", np.arange(2))),
        numbers.update_coords(channel=None),
    ]


@pytest.fixture(scope="module", params=["memory", "directory", "union"])
def spool(request, patches, tmp_path_factory):
    """The patches in memory, in files, and some in each."""
    if request.param == "memory":
        return dc.spool(patches)
    folder = tmp_path_factory.mktemp("text_select") / "files"
    files = _write(patches[::2] if request.param == "union" else patches, folder)
    return files if request.param == "directory" else dc.spool(patches[1::2]) + files


@pytest.fixture(scope="module")
def cut(spool):
    """A selection which cuts the first two patches, and empties the third."""
    return spool.select(name=["A.HHZ", "B.HHZ"], time=(0, 11))


@pytest.fixture(scope="module")
def loaded(cut):
    """The patches the cut view loads, less the empty one."""
    return dc.spool([x for x in cut if x.size])


class TestLoads:
    """A spool gives what selecting each of its patches does."""

    selections = (
        {"channel": "HHZ"},
        {"channel": "HH*"},
        {"channel": "HH[EN]"},
        {"channel": "X*"},
        {"channel": []},
        {"channel": {"HHZ"}},
        {"channel": frozenset()},
        {"channel": ["HHN", "B*"]},
        {"channel": np.array(["X*", "?HZ", "HHE"])},
        {"channel": re.compile("z$|e", re.IGNORECASE)},
        {"channel": np.array(["HHE", "HHZ", "none"])},
        {"channel": "HHZ", "time": (2, 9)},
        {"channel": "HHZ", "x": (1, 3)},
        {"channel": "HHE", "station": ["A", "C"]},
    )

    @pytest.mark.parametrize("selection", selections, ids=str)
    def test_select(self, spool, patches, selection):
        """The same samples and labels, and no patch without the text."""
        text = [x for x in patches[:5] if x.select(**selection).size]
        out = spool.select(**selection)
        assert _held(out) == _held([x.select(**selection) for x in text])
        assert len(text) <= len(out) == len(out.get_contents()) <= 5

    def test_order_and_ids(self, spool):
        """The patches keep their order, and have the ids of their own cuts."""
        spool = spool.select(time=(0, 11))
        steps = ({"time": (1, 9)}, {"name": ["A.HHZ", "B.HHZ"]}, {"station": "B"})
        out, expected = spool, list(spool)
        for step in steps:
            with suppress_warnings(DASCoreWarning):
                out = out.select(**step)
            expected = [x.select(**step) for x in expected]
        out, expected = ([x for x in y if x.size] for y in (out, expected))
        assert len(out) == 3 and out == expected
        assert [x.attrs.data_id for x in out] == [x.attrs.data_id for x in expected]

    def test_emptied_patch(self):
        """A patch labels emptied is still cut along its other dimensions."""
        patch = _traces("A.HHE", "A.HHZ")
        spool, expected = dc.spool(patch), patch
        for step in ({"channel": "HHN"}, {"time": (1, 2)}):
            spool, expected = spool.select(**step), expected.select(**step)
        (out,) = spool
        assert out.shape == (0, 2) and out == expected
        assert out.attrs.data_id == expected.attrs.data_id
        row = spool.get_contents().iloc[0]
        assert [row["time_min"], row["time_max"]] == out.get_array("time").tolist()

    @pytest.mark.parametrize(
        "query",
        [
            *("HHZ", "hhz", "HH[XZ]", "HH[^XZ]", "HH[X-Z]", "H?Z", "*", "HH", "[H"),
            *(re.compile("hh"), re.compile("hh", re.IGNORECASE), re.compile("Z$")),
            *(re.compile("h h z", re.I | re.X), re.compile("^HZ"), ["HHE", "HHZ"]),
            *(["HHE", "*Z"], ["HHE", "B*"], ["[H"]),
        ],
        ids=str,
    )
    def test_one_label(self, query):
        """The index matches a lone label as its patch does."""
        patch = _traces("A.HHZ", "B.HHZ")
        out = dc.spool(patch).select(channel=query)
        assert len(out) == bool(patch.select(channel=query).size)

    def test_no_last_label(self):
        """A coordinate which states no last label is left to its patch."""
        assert may_hold_label('"HHZ"', "HHE", None)

    def test_order(self, spool, patches):
        """Selections apply in the order made, also to a patch one emptied."""
        steps = ({"channel": "HHN"}, {"depth": (2, 9)}, {"station": "B", "x": (0, 2)})
        out, expected = spool, patches[:5]
        for step in steps:
            with suppress_warnings(DASCoreWarning):
                out = out.select(**step)
            expected = [x.select(**step) for x in expected if x.size]
        assert _held(out) == _held(expected) != []

    def test_after_a_range(self):
        """Nor does a range which emptied a patch as it loaded."""
        uneven = _traces("A.HHE", "A.HHZ", "B.HHZ", x=[0, 1, 4])
        patches = [uneven, _traces("A.HHE", "B.HHZ", t0=4, x=[2, 3])]
        out = dc.spool(patches).select(channel="HHZ", x=(2, 3))
        out = out.select(station="B", x=(0, 5))
        expected = _held([patches[1].select(channel="HHZ")])
        assert _held(out) == _held(out.concatenate(time=None)) == expected

    def test_plan_again(self):
        """Joining the windows of a plan anew keeps the cut."""
        patches = [_traces("A.HHE", "A.HHZ", "B.HHZ", t0=x) for x in (0, 4)]
        parts = dc.spool(patches).chunk(time=2).select(name="A.HHZ")
        (out,) = parts.chunk(time=None)
        assert out.shape == (1, 8) and out.get_array("name").tolist() == ["A.HHZ"]

    @pytest.mark.parametrize("again", [{"channel": "HH*"}, {"station": "B"}], ids=str)
    def test_plan_between(self, again):
        """Patches of other traces stay apart after another selection of a plan."""
        patches = [_traces("A.HHE", "B.HHE"), _traces("A.HHZ", "B.HHZ")]
        spool = dc.spool([x.set_dims(x="name") for x in patches])
        plan = spool.select(station="B").chunk(time=None)
        out = plan.select(**again)
        loaded = dc.spool(list(out))
        assert _held(out.chunk(time=2)) == _held(loaded.chunk(time=2)) != []
        window = np.array([[1, 2]])
        assert _held(out.cut(time=window)) == _held(loaded.cut(time=window)) != []
        assert len(out.get_coverage("time")) == 2

    def test_views(self, spool):
        """Plans and windows of a spool are cut by their labels too."""
        with suppress_warnings(DASCoreWarning):
            spool = spool.select(time=(0, 7))
            for source in (
                spool.concatenate(x=None),
                spool.select(name="A*").chunk(time=2),
                spool.select(time=np.array([[0, 2], [1, 5]])),
            ):
                expected = [x.select(name="A.HHZ") for x in source]
                assert _held(source.select(name="A.HHZ")) == _held(expected) != []

    def test_emptied_spool(self, spool):
        """Labels select nothing from a spool other selections emptied."""
        with suppress_warnings(DASCoreWarning):
            empty = spool.select(name="A.HHZ").select(depth=(100, 200))
        assert len(empty) == len(empty.select(channel="HHZ")) == 0


class TestOneChannelFiles:
    """Files of one channel each are settled by the index."""

    @pytest.fixture()
    def patches(self):
        """Two channels of two stations, in two times."""
        ids = ("A.HHE", "A.HHZ", "B.HHE", "B.HHZ")
        return [_traces(x, t0=t0) for t0 in (0, 4) for x in ids]

    def test_exact_unread(self, patches, tmp_path):
        """Length, contents, ids and plans are exact with no file to open."""
        spool = _write(patches, tmp_path / "files")
        for path in (tmp_path / "files").glob("*.h5"):
            path.unlink()
        expected = dc.spool([x for x in patches if x.get_array("channel")[0] == "HHZ"])
        for query in ("HHZ", "*Z", ["HHZ", "none"], re.compile("Z")):
            out = spool.select(channel=query)
            assert len(out) == 4
            names = ["name_min", "x_min", "x_max", "time_min", "data_id"]
            rows = [x.get_contents()[names].sort_values(names) for x in (out, expected)]
            assert rows[0].values.tolist() == rows[1].values.tolist()
            assert out.unresolved_coords == ()
            assert len(out.select(station="A").chunk(time=None)) == 1

    def test_positions(self, patches):
        """Samples count from the whole patch, which no label cuts."""
        out = dc.spool(patches).select(channel="HHZ").select(x=(0, 1), samples=True)
        assert [x.shape for x in out] == [(1, 4)] * 4


class TestFilesOfOneStation:
    """Patches of one station join, shared with another station or not."""

    @pytest.fixture(params=["memory", "directory"])
    def make(self, request, tmp_path):
        """A maker of the view of station A, with patches starting at some times."""

        def make(**starts):
            """Patches of A alone, or of A and B, from the times of each kind."""
            names = {"alone": ["A.HHE", "A.HHZ"], "shared": ["A.HHE", "A.HHZ", "B.HHZ"]}
            patches = [_traces(*names[k], t0=t) for k, v in starts.items() for t in v]
            patches = [x.set_dims(x="name") for x in patches]
            path = tmp_path / "files"
            memory = request.param == "memory"
            return dc.spool(patches) if memory else _write(patches, path)

        return make

    @pytest.mark.parametrize("query", [dict(station="A"), dict(name="A.*")])
    def test_reports(self, make, query):
        """Gaps and coverage are those of what chunk joins (#1922)."""
        spool = make(alone=(0, 8, 24), shared=(4, 16)).select(**query)
        with suppress_warnings(DASCoreWarning):
            gaps, (cover,) = spool.get_gaps(), spool.get_coverage().to_dict("records")
            merged = spool.chunk(time=None)
        ends = [[11, 16], [19, 24]]
        assert gaps[["time_min", "time_max"]].values.tolist() == ends
        assert (cover["time_min"], cover["time_max"]) == (0, 27)
        assert [x.shape for x in merged] == [(2, 12), (2, 4), (2, 4)]

    def test_unread(self, tmp_path):
        """Reports open no file where the index tells what is left."""
        spool = _write([_traces("A.HHE", "B.HHZ")], tmp_path / "files")
        (tmp_path / "files" / "0.h5").unlink()
        for view in (spool, spool.select(time=(1, 2))):
            assert view.get_gaps().empty
            assert len(view.get_coverage()) == 1

    @pytest.mark.parametrize("names", [["A.Z"], ["A.Z", "B.Z"], ["A.Z", "C.Z"]])
    def test_one_value_beside(self, tmp_path, names):
        """The step of a single depth, cut from two or none, is no conflict (#2006)."""
        patches = [_traces("A.Z", "B.Z"), _traces(*names, t0=4), _traces("A.Z", t0=8)]
        depths = [("x", np.arange(len(x.get_array("x"))) * 1.5) for x in patches]
        depths[0] = ("x", [0, 2.5])
        patches = [
            x.update_coords(depth=y).set_dims(x="name")
            for x, y in zip(patches, depths, strict=True)
        ]
        for spool in (dc.spool(patches), _write(patches, tmp_path / "files")):
            view = spool.select(station="A")
            with suppress_warnings(DASCoreWarning):
                (joined,) = view.chunk(time=None)
                assert len(view.chunk(time=3)) == 4
            assert joined.shape == (1, 12)
            assert joined.get_array("depth").tolist() == [0]

    def test_values_beside(self):
        """Other values beside the dimension are still refused."""
        patches = [_traces("A.Z", "B.Z", t0=x) for x in (0, 4)]
        patches[1] = patches[1].update_coords(depth=("x", [0, 2.5]))
        spool = dc.spool([x.set_dims(x="name") for x in patches])
        for view in (spool, spool.select(station="B")):
            with pytest.raises(CoordMergeError, match="depth_"):
                view.chunk(time=None)


class TestLabelsInTheMiddle:
    """Patches alike in their first and last label are told apart (#1980)."""

    queries = (dict(channel="HHZ"), dict(depth=(0, 4)), dict(depth=(0, 1)))

    @pytest.mark.parametrize("files", [False, True])
    @pytest.mark.parametrize("start", [0, 4])
    @pytest.mark.parametrize("first", queries)
    @pytest.mark.parametrize("second", queries)
    def test_two_selections(self, tmp_path, files, start, first, second):
        """A plan between two selections gives what its patches do."""
        names = [["A.HHZ", f"{x}.HHZ", "Y.HHZ", "Z.HHN"] for x in "BC"]
        patches = [_traces(*x, t0=t) for x, t in zip(names, (0, start), strict=True)]
        patches = [x.set_dims(x="name") for x in patches]
        spool = _write(patches, tmp_path / "files") if files else dc.spool(patches)
        with suppress_warnings(DASCoreWarning):
            cut = spool.select(**first).chunk(time=2).select(**second)
            loaded = dc.spool(list(cut))
            for func in (dc.Spool.chunk, dc.Spool.concatenate):
                out = func(cut, time=None)
                assert _held(out) == _held(func(loaded, time=None)) != []

    def test_other_ends(self, tmp_path):
        """What two files hold of the same labels joins, whatever else they held."""
        patches = [_traces("A.Z", "B.Z", "C.Z"), _traces("B.Z", "C.Z", "D.Z", t0=4)]
        depth = ("name", [2.0, 4.0, 6.0])
        patches = [x.set_dims(x="name").drop_coords("x") for x in patches]
        patches[1] = patches[1].update_coords(depth=depth)
        view = _write(patches, tmp_path / "files").select(depth=(2, 5))
        with suppress_warnings(DASCoreWarning):
            (joined,) = view.chunk(time=2).select(depth=(2, 4)).chunk(time=None)
        assert joined.get_array("name").tolist() == ["B.Z", "C.Z"]
        assert joined.shape == (2, 8)


class TestLoadCoords:
    """Reading labels changes nothing that a view gives (#1947, #2004)."""

    views = (
        [dict(station="A")],
        [dict(station="A"), dict(depth=(0, 1))],
        [dict(good=(1, 1)), dict(station="A")],
        [dict(station="A"), dict(good=(1, 1), depth=(0, 1))],
        [dict(time=(1, 3), samples=True), dict(station="A")],
        [dict(good=(1, 1))],
        [dict(time=(1, 14)), dict(good=(1, 1))],
    )

    @pytest.fixture(params=["memory", "directory"])
    def spool(self, request, tmp_path):
        """Files of stations A and B or of A alone, with flags and a rider in time."""
        patches = []
        for num, names in enumerate((["A.Z", "B.Z"], ["A.Z"], ["A.E", "A.Z", "B.Z"])):
            patch = _traces(*names, t0=4 * num).set_dims(x="name")
            flags = {0: [1, 1, 0, 1], 1: [1, 0, 0, 1], 2: [0, 1, 0, 1]}[num]
            temp = np.array([1, 2, 4, 8]) + num
            patches.append(
                patch.update_coords(good=("time", flags), temp=("time", temp))
            )
        memory = request.param == "memory"
        return dc.spool(patches) if memory else _write(patches, tmp_path / "files")

    @pytest.mark.parametrize("view", views)
    def test_plans_and_reports(self, spool, view):
        """Gaps stay, and the files of one station join."""
        with suppress_warnings(DASCoreWarning):
            for query in view:
                spool = spool.select(**query)
            known = spool.load_coords()
            assert known.unresolved_coords == ()
            assert _held(known) == _held(spool) != []
            for func in (
                lambda x: x.chunk(time=None),
                lambda x: x.chunk(time=2),
                lambda x: x.concatenate(time=None, conflict="keep_first"),
            ):
                assert _held(func(known)) == _held(func(spool)) != []
            names = ["time_min", "time_max", "missing"]
            gaps = [x.get_gaps()[names].values.tolist() for x in (known, spool)]
            assert gaps[0] == gaps[1]

    def test_named(self, spool):
        """Naming one coordinate leaves gaps too; with none unknown it is a no-op."""
        flagged = spool.select(good=(1, 1))
        with suppress_warnings(DASCoreWarning):
            known = flagged.load_coords("temp")
            assert len(known.get_gaps()) == len(flagged.get_gaps()) > 0
        assert spool.load_coords() is spool

    def test_selected_beside(self):
        """What a selection leaves is stated by its labels, not by its bounds."""
        names = (["A.Z", "B.Z"], ["A.Z", "B.Z", "C.Z"])
        patches = [
            _traces(*x, t0=4 * num)
            .set_dims(x="name")
            .update_coords(num=("name", [1.0, 5.0, 6.0][: len(x)]))
            for num, x in enumerate(names)
        ]
        known = dc.spool(patches).select(num=(0, 2)).load_coords()
        assert [x.shape for x in known.chunk(time=None)] == [(1, 8)]

    def test_runs_beside(self, tmp_path):
        """Several runs of times beside a dimension a range cut are read."""
        runs = [np.arange(3).astype("m8[s]") + x for x in (0, 10)]
        when = concat_coords(*[dc.get_coord(data=x) for x in runs])
        coords = {"x": np.arange(6.0), "when": ("x", when)}
        dc.Patch(np.zeros(6), coords, ("x",)).io.write(tmp_path / "a.h5", "dasdae")
        (out,) = dc.spool(tmp_path / "a.h5").select(x=(1, 4)).load_coords()
        assert np.array_equal(out.get_array("when"), when.values[1:5])

    def test_positions(self, tmp_path):
        """Samples selected by position are counted once."""
        time = dc.to_datetime64(np.arange(8))
        coords = {"time": time, "temp": ("time", np.arange(8.0) ** 2)}
        patch = dc.Patch(np.arange(8), coords, ("time",))
        view = _write([patch], tmp_path / "files").select(time=(1, 8), samples=True)
        with suppress_warnings(DASCoreWarning):
            known = view.load_coords().chunk(time=4)
            assert [x.data.tolist() for x in known] == [[1, 2, 3, 4]]

    def test_named_on_nothing(self):
        """Naming a coordinate of a view without patches changes nothing."""
        view = dc.spool([_traces("A.Z")]).select(time=(100, 200))
        assert len(view.load_coords("depth")) == 0

    def test_some_unknown(self):
        """Patches of one station join where only some have coordinates unknown."""
        coords = {"x": np.array([0.0, 1.0, 3.0]), "time": np.arange(4.0)}
        coords["station"] = ("x", ["A", "B", "C"])
        coords["channel"] = ("x", ["Z", "Z", "Z"])
        one = dc.Patch(np.ones((3, 4)), coords, ("x", "time"))
        two = one.update_coords(time=np.arange(4.0, 8)).select(station="B")
        view = dc.spool([one, two]).select(station="B").chunk(time=2)
        with suppress_warnings(DASCoreWarning):
            joined = view.select(channel="Z").chunk(time=None)
        assert [x.shape for x in joined] == [(1, 8)]

    def test_empty_window(self):
        """A window past the samples flags leave holds nothing, and raises nothing."""
        time = np.datetime64("2024-01-01", "ns") + np.arange(8) * 10**9 // 1024
        coords = {"time": time, "temp": ("time", np.arange(8.0) ** 2)}
        coords["good"] = ("time", [0, 1, 0, 0, 1, 0, 0, 0])
        spool = dc.spool([dc.Patch(np.ones(8), coords, ("time",))])
        known = spool.select(good=(1, 1)).load_coords()
        known = known.select(time=(8, 9), samples=True).load_coords()
        assert len(known.chunk(time=None)) == 0

    def test_segments(self):
        """The gap of a joined patch stays too."""
        patches = [_traces("A.Z", "B.Z", t0=x).set_dims(x="name") for x in (0, 4, 12)]
        view = dc.spool(patches).concatenate(time=None).select(station="A")
        known = view.load_coords()
        assert len(known) == len(known.get_gaps()) == 1
        assert [x.shape for x in known.chunk(time=None)] == [(1, 8), (1, 4)]


class TestCutPatches:
    """What a view states, and plans, of patches holding several labels."""

    def test_empty_patch(self, cut):
        """One without the labels counts, and loads empty without harm."""
        shapes = sorted(x.shape for x in cut)
        assert shapes == [(0, 4), (1, 4), (2, 4), (2, 4)]
        assert sorted(cut.map(lambda x: x.shape)) == shapes
        assert len(cut) == len(cut.get_contents()) == 4

    def test_contents(self, cut):
        """The coordinates cut are unknown, and the dimension keeps its range."""
        assert {"name", "station", "channel", "depth"} <= {*cut.unresolved_coords}
        df = cut.get_contents()
        assert df[["name_min", "depth_max", "x_step"]].isna().all(axis=None)
        assert df["x_min"].tolist() == [0] * 4 and sorted(df["x_max"]) == [1, 2, 3, 3]

    def test_load_coords(self, cut, loaded):
        """Reading them states what is left, and leaves out the empty patch."""
        with suppress_warnings(DASCoreWarning):
            known = cut.load_coords()
        assert known.unresolved_coords == () and _held(known) == _held(loaded)
        names = ["name_min", "name_max", "x_min", "x_max", "depth_min", "time_min"]
        rows = [x.get_contents()[names].sort_values(names) for x in (known, loaded)]
        assert rows[0].values.tolist() == rows[1].values.tolist()

    @pytest.mark.parametrize(
        "plan",
        [
            lambda x: x.chunk(time=None),
            lambda x: x.chunk(time=3, keep_partial=True),
            lambda x: x.chunk(x=2, keep_partial=True),
            lambda x: x.concatenate(time=None),
            lambda x: x.concatenate(x=None),
            lambda x: x.fill_gaps(time=2),
            lambda x: x.snap_coords("time", shared=True),
            lambda x: (x[:2] + x[2:]).concatenate(x=None),
            lambda x: (x[:2] + x[2:]).select(x=(0, 1), samples=True),
            lambda x: x.snap_coords("x").select(depth=(1, None), samples=True),
        ],
    )
    def test_plans(self, cut, loaded, plan):
        """Plans go by the labels left, as those of the loaded patches do."""
        with suppress_warnings(DASCoreWarning):
            assert _held(plan(cut)) == _held(plan(loaded)) != []

    def test_reports(self, cut, loaded):
        """Reports along the dimension cut measure what is left."""
        with suppress_warnings(DASCoreWarning):
            for report in ("get_coverage", "get_gaps"):
                ends = [
                    getattr(x, report)("x")[["x_min", "x_max"]].values.tolist()
                    for x in (cut, loaded)
                ]
                assert sorted(ends[0]) == sorted(ends[1])


class TestEquality:
    """Spools are equal if labels left the same samples."""

    plans = (
        lambda x: x,
        lambda x: x.load_coords(),
        lambda x: x.chunk(time=None),
        lambda x: x.concatenate(time=None),
    )

    @pytest.mark.parametrize("dim", ["x", "name"])
    @pytest.mark.parametrize("plan", plans)
    def test_same_ends(self, tmp_path, dim, plan):
        """Labels with the same ends, and others between, are told apart."""
        names = ("A.HHE", "B.HHE", "C.HHE", "D.HHE")
        patches = [_traces(*names, t0=x).set_dims(x=dim) for x in (0, 4)]
        queries = ([*names[:2], names[3]], "[ABD]*", [names[0], *names[2:]])
        with suppress_warnings(DASCoreWarning):
            for spool in (dc.spool(patches), _write(patches, tmp_path / "files")):
                one, same, other = (plan(spool.select(name=x)) for x in queries)
                assert one == same == dc.spool(list(one))
                assert one != other and one != dc.spool(list(other))

    def test_empty_patches(self, cut, loaded):
        """A view equals what it loads, less its empty patches."""
        with suppress_warnings(DASCoreWarning):
            assert len(cut) > len(loaded) and cut == loaded


class TestRefused:
    """What can't be answered raises, with advice."""

    @pytest.mark.parametrize("how", ["samples", "relative"])
    def test_flags(self, spool, how):
        """Labels are neither positions nor distances."""
        with pytest.raises(InvalidSpoolQueryError, match="by label"):
            spool.select(channel="HHZ", **{how: True})

    @pytest.mark.parametrize("how", ["samples", "relative"])
    def test_counting_after(self, spool, patches, how):
        """What labels leave of a dimension is unknown, so nothing counts in it."""
        picked, first = spool.select(channel="HHZ"), {"x": (0, 1), how: True}
        with pytest.raises(InvalidSpoolQueryError, match="Select by label last"):
            list(picked.select(**first))
        expected = [x.select(channel="HHZ") for x in patches[:4]]
        expected = _held([x.select(**first) for x in expected])
        with suppress_warnings(DASCoreWarning):
            assert _held(picked.load_coords().select(**first)) == expected
            # a coordinate along it is read first
            assert _held(picked.select(depth=(0, 1), samples=True)) != []

    def test_counting_elsewhere(self, spool):
        """Another dimension is counted, and so is any before the labels."""
        time = spool.select(channel="HHZ").select(time=(0, 2), samples=True)
        assert {x.shape[1] for x in time} == {2}
        first = spool.select(x=(1, 3), samples=True).select(channel="HHZ")
        assert sorted(x.shape[0] for x in first if x.size) == [1, 1, 1, 1]

    def test_numbers(self, spool):
        """A label selects no numeric coordinate."""
        with pytest.raises(InvalidSpoolQueryError, match="text coordinates only"):
            spool.select(depth="HHZ")
        with pytest.raises(InvalidSpoolQueryError, match="text coordinates only"):
            spool.select(depth={"HHZ"})

    @pytest.mark.parametrize(
        "value", [(1, 2), (None, 1), [1, 2], slice(0, 1), (1.5, np.datetime64(1, "s"))]
    )
    def test_range_of_numbers(self, spool, value):
        """A range of numbers holds no label, so it raises as on a patch."""
        with pytest.raises(InvalidSpoolQueryError, match="Pass a label, a pattern"):
            spool.select(station=value)
        with pytest.raises(CoordError, match="Pass a label, a pattern"):
            next(iter(spool)).select(station=value)

    def test_range_kept(self, spool):
        """Open ranges, positions, and names some patches hold numbers by still do."""
        assert len(spool.select(station=(None, ...))) == len(spool)
        cut = spool.select(station=(0, 1), samples=True)
        assert {x.shape[0] for x in cut} == {1}
        assert [x.shape for x in spool.select(channel=(0, 0))] == [(1, 4)]

    def test_unselect(self, spool):
        """Removing labels would cut the patches."""
        with pytest.raises(InvalidSpoolQueryError, match="or labels"):
            spool.unselect(channel="HHZ")


class TestRangeOfText:
    """A range can't select text labels, which `select` says at once."""

    @pytest.mark.parametrize("files", [False, True])
    @pytest.mark.parametrize("value", [("a", "b"), ("x", "z"), (None, "b")])
    def test_refused(self, tmp_path, files, value):
        """The error is the one `Patch.select` gives, whatever the range holds."""
        coords = {"station": ["a", "b"], "net": ("station", ["a", "b"])}
        patch = dc.Patch(np.zeros(2), coords, ("station",))
        spool = _write([patch], tmp_path / "files") if files else dc.spool(patch)
        for name in ("station", "net"):
            with pytest.raises(CoordError) as expected:
                patch.select(**{name: value})
            with pytest.raises(CoordError, match=re.escape(str(expected.value))):
                spool.select(**{name: value})

    def test_mixed_kinds(self):
        """Where some patches hold numbers, only loading refuses it."""
        patches = [
            dc.Patch(np.zeros(2), {"x": x}, ("x",)) for x in ([1, 2], ["a", "b"])
        ]
        view = dc.spool(patches).select(x=("a", "b"))
        assert len(view) == 1
        with pytest.raises(CoordError, match="range selection"):
            view[0]
        assert len(dc.spool(patches).select(x=(1, 2))[0].data) == 2

    @pytest.mark.parametrize("labels", [None, ["a", "b"]])
    def test_files_change(self, tmp_path, labels):
        """A range chosen of numbers stays empty once the files hold none."""
        spool = _write([dc.Patch(np.zeros(2), {"x": [1, 2]}, ("x",))], tmp_path / "a")
        view = spool.select(x=(1, 2))
        for path in (tmp_path / "a").glob("*.h5"):
            path.unlink()
        if labels is not None:
            patch = dc.Patch(np.zeros(2), {"x": labels}, ("x",))
            patch.io.write(tmp_path / "a" / "text.h5", "dasdae")
        spool.update()
        assert len(view) == 0
        assert view.get_contents().empty

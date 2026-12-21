"""
Selecting a spool's patches by the labels of a text coordinate.

The index holds only the smallest and largest label of each, so these check
that a spool gives what its patches do, and which files it reads to tell.
"""

from __future__ import annotations

import pickle
import re
import warnings

import numpy as np
import pandas as pd
import pytest

import dascore as dc
from dascore.exceptions import (
    CoordError,
    CoordMergeError,
    InvalidSpoolQueryError,
    ParameterError,
    PatchConversionError,
    PatchError,
)
from dascore.utils.misc import suppress_warnings
from dascore.warnings import DASCoreWarning
from tests.test_io.test_mseed.test_mseed import _write_mseed

READS = "read the labels of"


def _traces(*names, t0=0, **coords):
    """A patch of traces, one per "station.channel" name, with four times."""
    stations, channels = zip(*(x.split(".") for x in names), strict=True)
    size = len(names)
    labels = {"station": stations, "channel": channels, "depth": np.arange(size) * 2.0}
    coords = {k: ("trace", np.asarray(v)) for k, v in (labels | coords).items()}
    coords |= {"trace": np.array(names), "time": np.arange(4.0) + t0}
    data = np.arange(size * 4.0).reshape(size, 4) + 100 * t0
    return dc.Patch(data=data, coords=coords, dims=("trace", "time"))


def _write(patches, path):
    """A directory spool of the patches, one file each, and its files."""
    path.mkdir()
    for num, patch in enumerate(patches):
        patch.io.write(path / f"{num}.h5", "dasdae")
    return dc.spool(path).update(progress=None)


def _assert_same(patches, others):
    """Each patch equals its counterpart, in data and every coordinate."""
    for one, two in zip(patches, others, strict=True):
        assert one.coords == two.coords
        assert np.array_equal(one.data, two.data, equal_nan=True)


def _channels(spool):
    """The channels of each patch, in no particular order."""
    return sorted(x.get_array("channel").tolist() for x in spool)


@pytest.fixture(scope="module")
def patches():
    """Patches of one, two, three and no channels, at two times."""
    out = [_traces("E.HHZ", "F.HHZ", t0=12).update_coords(channel=None)]
    for t0 in (0, 4):
        out += [
            _traces("A.HHZ", "B.HHZ", "C.HHZ", t0=t0),
            _traces("A.BHZ", "B.HHZ", t0=t0),
            _traces("D.HHE", "B.HHF", "A.HHE", "C.HHZ", t0=t0),
        ]
    numbers = _traces("A.HHE", "B.HHE", t0=8)
    return [*out, numbers.update_coords(channel=("trace", np.arange(2)))]


@pytest.fixture(scope="module", params=["memory", "directory", "union"])
def spool(request, patches, tmp_path_factory):
    """The patches in memory, in files, and some in each."""
    if request.param == "memory":
        return dc.spool(patches)
    folder = tmp_path_factory.mktemp("text_select") / "files"
    files = _write(patches[::2] if request.param == "union" else patches, folder)
    return files if request.param == "directory" else dc.spool(patches[1::2]) + files


VIEWS = {
    "whole": lambda x: x,
    "windows": lambda x: x.chunk(time=2),
    "joined": lambda x: x.chunk(time=None).concatenate(trace=None),
    "time": lambda x: x.select(time=(1, 5)).sort("time")[1:-1],
    "depth": lambda x: x.select(depth=(0, 2)),
    "labels": lambda x: x.select(station="[AB]").concatenate(trace=None),
    "labels_chunk": lambda x: x.select(station=["A", "B"]).chunk(time=None),
}

SELECTIONS = [
    {"channel": "HHZ"},
    {"channel": "HHF"},
    {"channel": "HH*"},
    {"channel": re.compile("Z$|F")},
    {"channel": np.array(["HHE", "HHZ", "none"])},
    {"channel": "X?"},
    {"channel": []},
    {"trace": "A.*"},
    {"channel": "HH[EF]", "time": (2, 5)},
    {"channel": "HHE", "depth": (0, 2)},
    {"channel": "HHE", "station": ["A", "C"]},
]


class TestMatchesPatches:
    """A spool gives what selecting each of its patches does."""

    @staticmethod
    def _expected(patches, selection):
        """The selection of each patch holding its labels, without empty ones."""
        name = next(iter(selection))
        kinds = [x.coords.coord_map.get(name) for x in patches]
        text = [x is not None and x.dtype.kind == "U" for x in kinds]
        out = [x.select(**selection) for x, y in zip(patches, text, strict=True) if y]
        return [x for x in out if x.size]

    @staticmethod
    def _check_ends(spool, name, patches, always):
        """The contents state a coordinate's smallest and largest label, or none."""
        columns = [f"{name}_min", f"{name}_max"]
        stated = spool.get_contents().reindex(columns=columns)
        told = stated.notna().all(axis=1).to_numpy()
        assert told.all() if always else (told | stated.isna().all(axis=1)).all()
        coords = [x.get_coord(name) for x, y in zip(patches, told, strict=True) if y]
        assert stated[told].values.tolist() == [[x.min(), x.max()] for x in coords]

    @pytest.mark.parametrize("view", VIEWS)
    def test_select(self, spool, view):
        """The same patches in the same order, however the view was made."""
        with suppress_warnings(DASCoreWarning):
            source = VIEWS[view](spool)
            patches = [x.load() for x in source]
            for selection in SELECTIONS:
                out = source.select(**selection)
                expected = self._expected(patches, selection)
                assert len(out) == len(out.get_contents()) == len(expected)
                assert len(out.get_patch_names()) == len(expected)
                _assert_same(out, expected)
                always = view == "whole" and "depth" not in selection
                self._check_ends(out, next(iter(selection)), expected, always)

    @pytest.mark.parametrize(
        "pattern", ["a*", "a?x", "a", re.compile("^a"), ["a", "b"]]
    )
    def test_highest_character(self, pattern):
        """No character sorts after every label."""
        for labels in (["a\U0010ffffx"], ["a", "a\U0010ffffx"], ["a", "b", "c"]):
            patch = dc.Patch(np.arange(len(labels)), {"channel": labels}, ("channel",))
            out = dc.spool(patch).select(channel=pattern)
            expected = self._expected([patch], {"channel": pattern})
            assert len(out) == len(expected)
            _assert_same(out, expected)

    def test_labels_along_no_dimension(self):
        """Labels no sample goes with leave the data, whichever match."""
        coords = {"x": [0, 1], "label": ((), ["a", "c"])}
        patch = dc.Patch(np.arange(2), coords=coords, dims=("x",))
        for value in ("x", "a", "b", ["a", "c"], "*"):
            out = dc.spool(patch).select(label=value)
            assert len(out) == len(out.get_contents()) == 1
            _assert_same(out, [patch.select(label=value)])

    def test_patches_without_samples(self):
        """A patch with labels but no samples is left out, as empty ones are."""
        coords = {"channel": ["a"], "time": np.array([], dtype=float)}
        patch = dc.Patch(np.zeros((1, 0)), coords=coords, dims=("channel", "time"))
        for value in ("a", "*", ["a", "b"]):
            assert list(dc.spool(patch).select(channel=value)) == []
            assert len(dc.spool(patch).select(channel=value)) == 0

    def test_miniseed(self, tmp_path):
        """Each file's patches hold one channel code of every station."""
        names = [f"XX_{x}__H_H_{y}" for x in ("AA", "BB", "CC") for y in "EZ"]
        for num in range(2):
            starts = [(1_704_067_200 + num) * 1_000_000_000] * 6
            path, ids = tmp_path / f"{num}.mseed", [f"FDSN:{x}" for x in names]
            _write_mseed(path, source_ids=ids, starts=starts)
        spool = dc.spool(tmp_path).update(progress=None)
        with suppress_warnings(DASCoreWarning):
            patches = list(spool)
            for selection, shapes in (
                ({"channel": "HHZ"}, [(3, 20)]),
                ({"seed_id": "*.BB.*"}, [(1, 20), (1, 20)]),
                ({"station": ["AA", "CC"], "channel": "HHE"}, [(2, 20)]),
                ({"seed_id": ["XX.AA..HHE", "XX.BB..HHZ"]}, [(1, 20), (1, 20)]),
            ):
                out = spool.select(**selection)
                _assert_same(out, self._expected(patches, selection))
                assert [x.shape for x in out.chunk(time=None)] == shapes

    def test_ranges_after_labels(self, spool):
        """The order of selections does not matter."""
        with suppress_warnings(DASCoreWarning):
            one = spool.select(time=(1, 5), depth=(0, 4)).select(channel="HHZ")
            two = spool.select(channel="HHZ").select(time=(1, 5), depth=(0, 4))
            assert len(one) == len(two) > 0
            _assert_same(one, two)

    def test_chunk_again(self, spool):
        """Chunking a cut plan anew keeps the cut."""
        with suppress_warnings(DASCoreWarning):
            parts = spool.chunk(time=2).select(channel=["HHA", "HHF"])
            assert len(parts) == 4
            out = parts.chunk(time=None)
            assert [x.shape for x in out] == [(1, 8)]
            assert out.get_contents()["channel_min"].tolist() == ["HHF"]

    def test_ranges_leaving_nothing(self, spool):
        """Ranges which empty a patch leave it out, whatever its labels."""
        with suppress_warnings(DASCoreWarning):
            for name, low in (("time", 6), ("depth", 5)):
                view = spool.select(**{name: (low, 9)}).select(**{name: (0, 9)})
                expected = [x for x in view if "HHZ" in x.get_array("channel")]
                assert len(view.select(channel="HHZ", depth=(0, 9))) == len(expected)

    def test_several_windows(self, spool):
        """Windows give a piece of each patch holding the label."""
        windows = np.array([[0, 1], [2, 3]])
        with suppress_warnings(DASCoreWarning):
            labels = np.array(["BHZ", "none"])
            out = spool.select(channel=labels, time=windows)
            after = spool.select(time=windows).select(channel=labels)
            assert [x.shape for x in out] == [x.shape for x in after] == [(1, 2)] * 2

    def test_pickle(self, spool):
        """A pickled view keeps its selection."""
        with suppress_warnings(DASCoreWarning):
            out = pickle.loads(pickle.dumps(spool.select(channel="HHF")))
            assert _channels(out) == [["HHF"], ["HHF"]]

    def test_map(self, spool):
        """Mapping goes over the selected patches."""
        with suppress_warnings(DASCoreWarning):
            out = list(spool.select(channel="HHF").map(lambda x: x.shape))
            assert out == [(1, 4), (1, 4)]

    def test_equality(self, spool):
        """Views by the same labels are equal, and by others are not."""
        with suppress_warnings(DASCoreWarning):
            view = spool.select(channel="HHZ")
            assert view == spool.select(channel=["HHZ"])
            assert view != spool.select(channel="HHE")


class TestContents:
    """What a view states of its patches before they load."""

    def test_cut_rows(self):
        """A cut patch states its labels left, and not its other coordinates."""
        patch = _traces("A.HHE", "A.HHZ", "B.HHE", net=["X", "X", "X"])
        view = dc.spool(patch).select(channel="HHE")
        row = view.get_contents().iloc[0]
        assert (row["channel_min"], row["channel_max"]) == ("HHE", "HHE")
        assert (row["net_min"], row["net_max"]) == ("X", "X")
        assert view.unresolved_coords == ("depth", "station")
        known = view.load_coords().get_contents().iloc[0]
        assert (known["station_max"], known["depth_max"]) == ("B", 4.0)

    def test_attrs_named_like_coordinates(self):
        """An attribute ending as the index's own columns do is left alone."""
        patch = _traces("A.HHE", "A.HHZ").update_attrs(n_dims=2, n_count=3)
        out = dc.spool(patch).select(channel="HHE")
        assert out.get_contents()["n_count"].tolist() == [3]
        assert out[0].attrs.n_dims == 2

    def test_whole_patches(self):
        """A view which cuts no patch equals the patches it keeps."""
        patches = [_traces("A.HHE", "B.HHE"), _traces("A.HHZ", "B.HHZ")]
        view = dc.spool(patches).select(channel="HHZ")
        assert view == dc.spool(patches[1])
        assert view.get_contents()["data_id"].tolist() == [patches[1].attrs.data_id]
        assert view.unresolved_coords == ()
        # nor does one whose labels were read to tell
        spool = dc.spool(_traces("A.HHE", "A.HHN", "B.HHZ"))
        assert spool.select(channel="HH[ENZ]") == spool
        assert spool.select(channel="HH[ENZ]").unresolved_coords == ()

    def test_cut_dimension(self):
        """A view cutting a text dimension equals the patches it loads."""
        view = dc.spool(_traces("A.HHE", "A.HHN", "B.HHZ")).select(trace="A.*")
        assert view == dc.spool(list(view))

    def test_load_coords_of_joined_cuts(self):
        """Outputs joining cut patches along text state their coordinates."""
        patches = [_traces("A.HHE", "B.HHE", "C.HHE"), _traces("A.HHZ", "B.HHZ")]
        view = dc.spool(patches).select(depth=(0, 2)).concatenate(trace=None)
        row = view.load_coords().get_contents().iloc[0]
        assert (row["station_min"], row["station_max"]) == ("A", "B")


class TestPlans:
    """A view plans as its loaded patches do, by the labels left in each."""

    plans = (
        ("chunk", {"time": None}),
        ("chunk", {"time": 3}),
        ("concatenate", {"time": None}),
        ("concatenate", {"trace": None}),
        ("fill_gaps", {"time": None}),
    )
    # each selection, and the shapes of the patches it leaves joined in time
    joined = (
        ({"trace": "B.*"}, [(1, 4), (1, 8), (1, 12)]),
        ({"trace": ["B.HHE", "B.HHZ"]}, [(1, 4), (1, 8), (1, 12)]),
        ({"station": "B"}, [(1, 4), (1, 8), (1, 12)]),
        ({"trace": "[AB].HHE"}, [(1, 4), (2, 8), (2, 4)]),
        ({"station": ["A", "B"], "channel": "*Z"}, [(2, 8)]),
        ({"channel": "HHE"}, [(3, 4), (3, 8), (3, 4)]),
        ({"trace": "B.*", "time": (2, 17)}, [(1, 2), (1, 6), (1, 10)]),
        ({"trace": "B.*", "depth": (0, 1)}, [(1, 4), (1, 8), (1, 12)]),
    )

    @pytest.fixture(scope="class", params=["memory", "directory"])
    def spool(self, request, tmp_path_factory):
        """Two channels of three stations, then one of others, and a gap."""
        groups = {t0: ["ABC.HHE", "ABC.HHZ"] for t0 in (0, 4)}
        groups |= {8: ["BDE.HHE"], 16: ["ABC.HHE"]}
        patches = [
            _traces(*(f"{x}.{name[4:]}" for x in name[:3]), t0=t0, depth=np.zeros(3))
            for t0, names in groups.items()
            for name in names
        ]
        if request.param == "memory":
            return dc.spool(patches)
        return _write(patches, tmp_path_factory.mktemp("plans") / "files")

    @staticmethod
    def _in_order(spool):
        """The patches by their traces and time, as files may come in any order."""
        ends = [(x.get_array("trace").tolist(), x.get_array("time")[0]) for x in spool]
        return [x for _, x in sorted(zip(ends, spool), key=lambda x: x[0])]

    @pytest.mark.parametrize("selection, shapes", joined)
    def test_joined(self, spool, selection, shapes):
        """Patches join where the labels left are equal, and only there."""
        with suppress_warnings(DASCoreWarning):
            out = spool.select(**selection).chunk(time=None)
            assert len(out) == len(shapes)
            assert sorted(x.shape for x in out) == sorted(shapes)

    @pytest.mark.parametrize("verb, kwargs", plans)
    def test_plans(self, spool, verb, kwargs):
        """Each plan's patches are those of the loaded patches."""
        with suppress_warnings(DASCoreWarning):
            for selection, _ in self.joined:
                view = spool.select(**selection)
                loaded = dc.spool(self._in_order(view))
                out, expected = (getattr(x, verb)(**kwargs) for x in (view, loaded))
                assert len(out) == len(expected) > 0
                _assert_same(self._in_order(out), self._in_order(expected))

    @pytest.mark.parametrize("report", ["get_gaps", "get_coverage"])
    def test_reports(self, spool, report):
        """A report groups the patches as it does the loaded ones."""
        with suppress_warnings(DASCoreWarning):
            for selection, _ in self.joined:
                view = spool.select(**selection)
                loaded = dc.spool(self._in_order(view))
                out, expected = (getattr(x, report)() for x in (view, loaded))
                names = sorted(expected)
                assert sorted(out) == names
                one, two = (
                    x[names].astype(str).sort_values(names).to_numpy().tolist()
                    for x in (out, expected)
                )
                assert one == two
                assert len(one) or report == "get_gaps"

    def test_gaps_in_text(self, spool):
        """A text dimension has no gaps, cut or not."""
        with suppress_warnings(DASCoreWarning):
            for one in (spool, spool.select(trace="B.*")):
                with pytest.raises(ParameterError, match="holds text"):
                    one.get_gaps("trace")

    def test_different_riders(self):
        """Patches left with equal dimensions but different riders conflict."""
        patches = [_traces("A.HHE", "B.HHE"), _traces("B.HHE", "C.HHE", t0=4)]
        view = dc.spool(patches).select(trace="B.*")
        with pytest.raises(CoordMergeError):
            view.chunk(time=None)[0]
        (out,) = view.chunk(time=None, conflict="drop")
        assert out.shape == (1, 8) and "depth" not in out.coords.coord_map

    def test_windows_of_a_cut(self, spool):
        """Windows follow the samples left, not those of the file."""
        with suppress_warnings(DASCoreWarning):
            view = spool.select(channel="HHZ", time=(1, 7)).chunk(time=2)
            times = [x.get_array("time").tolist() for x in view]
        assert times == [[1, 2], [3, 4], [5, 6]]


class TestCutNumericDimension:
    """Plans along a numeric dimension a label cut count the samples left."""

    @pytest.fixture(scope="class", params=["memory", "directory"])
    def view(self, request, tmp_path_factory):
        """Distances 0, 1, 2, 5, 6 and 7 of a fiber, the others cut by label."""
        labels = ["a", "a", "a", "b", "b", "a", "a", "a"]
        coords = {
            "distance": np.arange(8.0),
            "zone": ("distance", labels),
            "time": np.arange(4),
        }
        data = np.arange(32.0).reshape(8, 4)
        patch = dc.Patch(data, coords=coords, dims=("distance", "time"))
        spool = dc.spool(patch)
        if request.param == "directory":
            spool = _write([patch], tmp_path_factory.mktemp("zones") / "files")
        return spool.select(zone="a")

    @pytest.mark.parametrize(
        "plan",
        [
            lambda x: x.chunk(distance=None),
            lambda x: x.chunk(distance=2, keep_partial=True),
            lambda x: x.fill_gaps(distance=None),
            lambda x: x.cut(distance=np.array([[1, 6]])),
        ],
    )
    def test_plans(self, view, plan):
        """A plan of the view is that of its loaded patches."""
        with suppress_warnings(DASCoreWarning):
            out = plan(view)
            expected = plan(dc.spool([x.load() for x in view]))
            assert len(out) == len(expected) > 0
            _assert_same(out, expected)

    def test_contents(self, view):
        """The dimension states the range it had, and no step."""
        row = view.get_contents().iloc[0]
        assert (row["distance_min"], row["distance_max"]) == (0, 7)
        assert pd.isna(row["distance_step"])

    def test_gap(self, view):
        """The labels cut out leave a gap."""
        with suppress_warnings(DASCoreWarning):
            gaps = view.get_gaps(dim="distance")
        assert gaps[["distance_min", "distance_max"]].values.tolist() == [[2.0, 5.0]]

    def test_coverage(self, view):
        """One stretch of labels covers itself, not the range of its patch."""
        with suppress_warnings(DASCoreWarning):
            out = view.select(distance=(4, 9)).get_coverage("distance")
        assert out[["distance_min", "distance_max"]].values.tolist() == [[5.0, 7.0]]

    def test_whole_patch(self):
        """A patch whose labels all match plans as it was."""
        coords = {"distance": np.arange(4.0), "zone": ("distance", ["a"] * 4)}
        patch = dc.Patch(np.zeros(4), coords=coords, dims=("distance",))
        view = dc.spool(patch).select(zone="a")
        assert [x.shape for x in view.chunk(distance=2)] == [(2,), (2,)]
        pytest.importorskip("xarray")
        tree = view.io.to_xarray(dim="distance")
        assert tree.equals(dc.spool(patch).io.to_xarray(dim="distance"))


class TestFilesRead:
    """
    Which files a selection by label reads.

    The files the index decides are removed once indexed, so any read of one
    would raise.
    """

    @staticmethod
    def _without(spool, *numbers):
        """The spool, with the files of those numbers removed."""
        for num in numbers:
            (spool.spool_path / f"{num}.h5").unlink()
        return spool

    def test_stated_labels(self, tmp_path):
        """One channel or two, or none near, are told by the index alone."""
        patches = [
            _traces("A.HHE", "B.HHE", "C.HHE"),
            _traces("A.HHE", "A.HHZ"),
            _traces("A.BHE", "A.BHN", "A.BHZ"),
        ]
        spool = self._without(_write(patches, tmp_path / "a"), 0, 1, 2)
        sizes = {"HHE": 2, "HHZ": 1, "HHN": 0, "HH*": 2, "*": 3, "X": 0, "BHE": 1}
        sizes |= {"A*": 0, "X*": 0}
        for value, size in sizes.items():
            view = spool.select(channel=value)
            assert len(view) == len(view.get_contents()) == size
            assert len(view.get_patch_names()) == size
            if value != "HHE":  # one of whose patches is cut, and the other whole
                assert len(view.chunk(time=None)) == size
        assert len(spool.select(channel=["HHE", "HHZ"])) == 2
        assert len(spool.select(channel=["HHE", "HHZ"], time=(1, 2))) == 2

    def test_undecided_patches_are_read_once(self, tmp_path):
        """A name between the ends of several labels needs the file, once."""
        patches = [
            _traces("A.HHE", "B.HHE", "C.HHE"),
            _traces("A.HHE", "A.HHN", "A.HHZ"),
            _traces("A.HHE", "A.HHF", "A.HHZ"),
        ]
        spool = self._without(_write(patches, tmp_path / "a"), 0)
        view = spool.select(channel="HHN")
        with pytest.warns(DASCoreWarning, match=f"'channel' {READS} 2 file"):
            assert len(view) == 1
        assert _channels(view) == [["HHN"]]
        self._without(spool, 1, 2)
        assert len(view.select(time=(0, 2))) == 1
        assert len(spool.select(channel="HH[FN]")) == 2

    def test_equal_labels_are_read_once(self, tmp_path):
        """One file is read for all which state the same coordinates."""
        names = ["A.HHE", "A.HHN", "A.HHZ"]
        spool = _write([_traces(*names, t0=4 * x) for x in range(5)], tmp_path / "a")
        with pytest.warns(DASCoreWarning) as record:
            view = spool.select(channel="HHN")
            assert len(view) == 5
            assert [x.shape for x in view.chunk(time=None)] == [(1, 20)]
        assert [x for x in record if "1 file" in str(x.message)] == list(record)
        assert len(record) == 1

    @pytest.mark.parametrize(
        "counted",
        [
            dict(distance=(1, 3), samples=True),
            dict(depth=(1, 3), samples=True),
            dict(distance=(1, 4), relative=True),
        ],
    )
    def test_positions_count_what_labels_left(self, tmp_path, counted):
        """Positions count the samples a label left, not those of the file."""
        zones = ["ab", "b", "ab", "ab", "aa", "ab", "aa"]
        coords = {"distance": np.arange(7.0), "zone": ("distance", zones)}
        coords["depth"] = ("distance", np.arange(7.0) * 2)
        patch = dc.Patch(np.arange(7.0), coords=coords, dims=("distance",))
        files = _write([patch], tmp_path / "a")
        expected = patch.select(zone=["aa", "b"]).select(**counted)
        assert 0 < expected.size < 3
        for spool in (files, dc.spool(patch)):
            view = spool.select(zone=["aa", "b"]).select(**counted)
            _assert_same(view, [expected])
            with suppress_warnings(DASCoreWarning):
                joined = view.concatenate(distance=None)
                _assert_same(joined, dc.spool(expected).concatenate(distance=None))

    def test_members_which_do_not_fit(self):
        """Labels of a concatenation which can't load raise as loading does."""
        coords = {"distance": np.arange(3.0), "zone": ("distance", ["a", "b", "a"])}
        one = dc.Patch(np.zeros(3), coords=coords, dims=("distance",))
        two = one.update_coords(depth=("distance", np.arange(3.0)))
        view = dc.spool([two, one]).concatenate(distance=None).select(zone="a")
        with pytest.raises(CoordMergeError, match="'depth'"):
            view[0]

    @pytest.mark.parametrize("bounds", [(2.5, 9), (-2, None)])
    def test_range_after_positions(self, tmp_path, bounds):
        """A range after positions keeps the patch, and contents hold its labels."""
        patch = dc.Patch(
            np.arange(5.0),
            coords={"distance": np.arange(5.0), "zone": ("distance", list("ABABA"))},
            dims=("distance",),
        )
        local = {"relative" if bounds[1] is None else "samples": True}
        counted = dict(distance=bounds if "relative" in local else (1, 2), **local)
        expected = patch.select(zone="B").select(**counted).select(distance=(0.5, 9))
        assert expected.size
        for spool in (_write([patch], tmp_path / "a"), dc.spool(patch)):
            view = spool.select(zone="B").select(**counted).select(distance=(0.5, 9))
            assert len(view) == 1
            _assert_same(view, [expected])
            row = view.get_contents().iloc[0]
            labels = expected.get_array("distance")
            assert row["distance_min"] <= labels.min()
            assert row["distance_max"] >= labels.max()

    def test_windows_of_a_patch_left_whole(self, tmp_path):
        """Windows start at the first sample kept, where a label cut nothing."""
        labels = {"ABABAB": 6.0, "BBBBBB": 0.0}
        patches = [
            dc.Patch(
                np.arange(6.0) + start,
                coords={
                    "distance": np.arange(6.0) + start * 2,
                    "zone": ("distance", list(zones)),
                },
                dims=("distance",),
            )
            for zones, start in labels.items()
        ]
        positions = dict(distance=(1, 5), samples=True)
        kept = [x.select(zone="B").select(**positions) for x in patches]
        window = dict(distance=3.0, keep_partial=True)
        for spool in (_write(patches, tmp_path / "a"), dc.spool(patches)):
            view = spool.select(zone="B").select(**positions)
            _assert_same(view.chunk(**window), dc.spool(kept).chunk(**window))

    def test_plans_share_what_is_read(self, tmp_path, monkeypatch):
        """What a selection read is not read again by any plan of its view."""
        zones = ["a", "b", "b", "c", "a", "b", "b", "a"]
        coords = {"distance": np.arange(8.0) ** 2, "zone": ("distance", zones)}
        coords["depth"] = ("distance", np.arange(8.0))
        patch = dc.Patch(np.arange(8.0), coords=coords, dims=("distance",))
        view = _write([patch], tmp_path / "a").select(zone="b")
        with pytest.warns(DASCoreWarning, match=f"'zone' {READS} 1 file"):
            assert len(view) == 1
        loaded = dc.spool([x.load() for x in view])

        def scan(*args, **kwargs):
            raise AssertionError("a plan read the coordinates again")

        monkeypatch.setattr(dc, "scan_payloads", scan)
        with warnings.catch_warnings():
            warnings.simplefilter("error", DASCoreWarning)
            _assert_same(view.chunk(distance=None), loaded.chunk(distance=None))
            _assert_same(view.chunk(distance=9), loaded.chunk(distance=9))
            for report in ("get_gaps", "get_coverage"):
                one, two = (getattr(x, report)("distance") for x in (view, loaded))
                ends = ["distance_min", "distance_max"]
                assert len(one) == len(two)
                assert one[ends].to_numpy().tolist() == two[ends].to_numpy().tolist()
            assert view.load_coords().get_contents()["depth_max"].tolist() == [6]
            assert len(view.snap_coords("distance")) == 1

    def test_comparing_what_is_left(self, tmp_path):
        """Whether patches left alike join takes the labels of those cut."""
        names = ["A.HHE", "B.HHE"]
        patches = [_traces(*names), _traces(*names, "B.HHZ", t0=4)]
        spool = self._without(_write(patches, tmp_path / "a"), 0)
        view = spool.select(channel="HHE")
        with pytest.warns(DASCoreWarning, match="Planning read the 'channel' .* 1 fi"):
            assert len(view.chunk(time=None)) == 1

    def test_labels_and_ranges(self, tmp_path):
        """Two cuts of one dimension may leave nothing, which the file tells."""
        spool = _write([_traces("A.HHE", "A.HHZ")], tmp_path / "a")
        with pytest.warns(DASCoreWarning, match=READS):
            assert len(spool.select(channel="HHZ", depth=(0, 1))) == 0
            assert len(spool.select(channel="HHZ", station="A")) == 1
        spool = dc.spool(_traces("A.HHE", "B.HHZ"))
        assert len(spool.select(channel="HHZ", station="A")) == 0
        assert len(spool.select(channel="HHZ", station="A", trace="B.*")) == 0

    def test_plan_outputs(self, tmp_path):
        """An output is told by its own ends, or by reading its members."""
        patches = [_traces(f"{x}.HHZ", t0=t0) for x in "ABC" for t0 in (0, 4)]
        spool = _write(patches, tmp_path / "a")
        with suppress_warnings(UserWarning):
            joined = spool.chunk(time=None).concatenate(trace=None)
        assert len(joined) == len(joined.select(channel="HH?")) == 1
        with pytest.warns(DASCoreWarning, match=f"'station' {READS}"):
            view = joined.select(station="B")
            assert view.get_contents()["station_max"].item() == "B"
        self._without(spool, *range(6))
        assert len(joined.select(station="BB")) == 0
        assert len(joined.select(station="D*")) == 0

    def test_changed_file(self, tmp_path):
        """A file which lost the patch since it was indexed says so as it loads."""
        spool = _write([_traces("A.HHE", "A.HHN", "A.HHZ")], tmp_path / "a")
        others = dc.spool([_traces("A.HHE"), _traces("A.HHN", t0=4)])
        dc.write(others, tmp_path / "a" / "0.h5", "dasdae")
        with suppress_warnings(DASCoreWarning):
            view = spool.select(channel="HHN")
            assert len(view) == 1
            with pytest.raises(PatchError):
                view[0]

    def test_cut_members(self, tmp_path):
        """A range which cut a plan's members may have dropped their end labels."""
        patch = _traces("A.HHE", "B.HHZ")
        for spool in (dc.spool(patch), _write([patch], tmp_path / "a")):
            plan = spool.select(depth=(0, 1)).chunk(time=None)
            with suppress_warnings(DASCoreWarning):
                for value in ("B.*", "B.HHZ"):
                    assert len(plan.select(trace=value)) == 0

    def test_update(self, tmp_path):
        """A view of an updated directory follows its new files."""
        spool = _write([_traces("A.HHE", "A.HHN", "A.HHZ")], tmp_path / "a")
        view = spool.select(channel="HHN")
        with suppress_warnings(DASCoreWarning):
            assert len(view) == 1
            _traces("A.HHE", "B.HHN", "A.HHZ").io.write(tmp_path / "a/x.h5", "dasdae")
            _traces("A.HHE", "A.HHF", "A.HHZ").io.write(tmp_path / "a/0.h5", "dasdae")
            spool.update(progress=None)
            assert [x.get_array("trace").tolist() for x in view] == [["B.HHN"]]


class TestRefused:
    """What selecting by label does not take."""

    @pytest.fixture(scope="class")
    def spool(self):
        """A spool of one patch of three channels."""
        return dc.spool(_traces("A.HHE", "A.HHN", "B.HHZ"))

    @pytest.mark.parametrize("flag", ["samples", "relative"])
    def test_flags(self, spool, flag):
        """Labels have no sample numbers or offsets."""
        with pytest.raises(InvalidSpoolQueryError, match="neither samples nor"):
            spool.select(channel="HHZ", **{flag: True})

    def test_numeric_coordinate(self, spool):
        """Only text has labels."""
        with pytest.raises(InvalidSpoolQueryError, match="text coordinates only"):
            spool.select(depth="HHZ")

    def test_unselect(self, spool):
        """Removing labels would cut patches."""
        with pytest.raises(InvalidSpoolQueryError, match="or labels"):
            spool.unselect(channel="HHZ")

    def test_range(self, spool):
        """Tuples stay ranges, which text has none of."""
        with pytest.raises(CoordError, match="range selection"):
            spool.select(channel=("HHE", "HHN"))[0]

    def test_several_labels_with_flags(self, spool):
        """Nor do two labels, which are no range."""
        for flag in ("samples", "relative"):
            with pytest.raises(InvalidSpoolQueryError, match="neither samples nor"):
                spool.select(channel=["HHE", "HHN"], **{flag: True})

    def test_no_labels(self):
        """A patch without samples holds no label, whatever its name."""
        spool = dc.spool(_traces("A.HHE").select(trace=(0, 0), samples=True))
        assert len(spool.select(channel="None")) == 0
        assert len(spool.chunk(time=None).select(channel="None")) == 0

    def test_missing_labels(self):
        """A patch which can't be selected by label says so as it loads."""
        for last, value in (("c", "a"), ("c", "b"), ("a", "a")):
            labels = np.array(["a", None, last], dtype=object)
            patch = _traces("A.HHE", "A.HHN", "B.HHZ", mark=labels)
            view = dc.spool(patch).select(mark=value)
            assert len(view) == 1
            with pytest.raises(ParameterError, match="Range values"):
                view[0]

    def test_xarray(self, spool):
        """A cut by label can't size lazy arrays."""
        pytest.importorskip("xarray")
        with pytest.raises(PatchConversionError, match="value selections"):
            spool.select(channel="HHZ").io.to_xarray()

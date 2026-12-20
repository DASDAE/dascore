"""
Selecting a spool's patches by the labels of a text coordinate.

The index holds only the first and last label of each, so these check that a
spool gives what its patches do, and which files it reads to tell.
"""

from __future__ import annotations

import pickle
import re

import numpy as np
import pandas as pd
import pytest

import dascore as dc
from dascore.exceptions import (
    CoordError,
    InvalidSpoolQueryError,
    ParameterError,
    PatchConversionError,
    PatchError,
)
from dascore.utils.misc import suppress_warnings
from dascore.warnings import DASCoreWarning

READS = "read the labels of"


def _traces(*names, t0=0, **coords):
    """A patch of traces, one per "station.channel" name, with four times."""
    stations, channels = zip(*(x.split(".") for x in names), strict=True)
    size = len(names)
    labels = {"station": stations, "channel": channels, "depth": np.arange(size) * 2.0}
    coords = {k: ("trace", np.asarray(v)) for k, v in (labels | coords).items()}
    coords |= {"trace": np.array(names), "time": np.arange(4.0) + t0}
    data = np.arange(size * 4).reshape(size, 4) + 100 * t0
    return dc.Patch(data=data, coords=coords, dims=("trace", "time"))


def _write(patches, path):
    """A directory spool of the patches, one file each, and its files."""
    path.mkdir()
    for num, patch in enumerate(patches):
        patch.io.write(path / f"{num}.h5", "dasdae")
    return dc.spool(path).update(progress=None)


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
    def _check_ends(spool, name, patches):
        """The contents state the ends of a rider's labels, where they state any."""
        coords = [x.get_coord(name) for x in patches]
        ends = [(x.min(), x.max()) for x in coords if name != "trace"]
        stated = spool.get_contents().reindex(columns=[f"{name}_min", f"{name}_max"])
        for one, two in zip(stated.itertuples(index=False), ends, strict=False):
            assert pd.isna(one[0]) or tuple(one) == two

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
                for one, two in zip(out, expected, strict=True):
                    assert one.coords == two.coords
                    assert np.array_equal(one.data, two.data)
                self._check_ends(out, next(iter(selection)), expected)

    def test_ranges_after_labels(self, spool):
        """The order of selections does not matter."""
        with suppress_warnings(DASCoreWarning):
            one = spool.select(time=(1, 5), depth=(0, 4)).select(channel="HHZ")
            two = spool.select(channel="HHZ").select(time=(1, 5), depth=(0, 4))
            assert len(one) == len(two) > 0
            pairs = zip(one, two, strict=True)
            assert all(x.coords == y.coords for x, y in pairs)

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
        patch = dc.Patch(np.zeros((8, 4)), coords=coords, dims=("distance", "time"))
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
            for one, two in zip(out, expected, strict=True):
                assert np.array_equal(
                    one.get_array("distance"), two.get_array("distance")
                )

    def test_gap(self, view):
        """The labels cut out leave a gap."""
        with suppress_warnings(DASCoreWarning):
            gaps = view.get_gaps(dim="distance")
        assert gaps[["distance_min", "distance_max"]].values.tolist() == [[2.0, 5.0]]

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
        for value, size in sizes.items():
            view = spool.select(channel=value)
            assert len(view) == len(view.get_contents()) == size
            assert len(view.chunk(time=None)) == len(view.get_patch_names()) == size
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

    def test_labels_and_ranges(self, tmp_path):
        """Two cuts of one dimension may leave nothing, which the file tells."""
        spool = _write([_traces("A.HHE", "A.HHZ")], tmp_path / "a")
        with pytest.warns(DASCoreWarning, match=READS):
            assert len(spool.select(channel="HHZ", depth=(0, 1))) == 0
            assert len(spool.select(channel="HHZ", station="A")) == 1
        spool = dc.spool(_traces("A.HHE", "B.HHZ"))
        assert len(spool.select(channel="HHZ", station="A")) == 0

    def test_plan_outputs(self, tmp_path):
        """An output is told by its members' rows, of one label each."""
        patches = [_traces(f"{x}.HHZ", t0=t0) for x in "ABC" for t0 in (0, 4)]
        spool = self._without(_write(patches, tmp_path / "a"), *range(6))
        with suppress_warnings(UserWarning):
            joined = spool.chunk(time=None).concatenate(trace=None)
        assert len(joined) == 1
        assert joined.select(station="B").get_contents()["station_max"].item() == "B"
        assert len(joined.select(station="BB")) == 0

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

    def test_cut_members(self):
        """A range which cut a plan's members may have dropped their end labels."""
        spool = dc.spool(_traces("A.HHE", "B.HHZ")).select(depth=(0, 1))
        assert len(spool.chunk(time=None).select(trace="B.*")) == 0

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

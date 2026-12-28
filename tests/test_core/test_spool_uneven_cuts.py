"""
Tests that a view cut along a dimension plans by the labels it keeps.

The index holds only the ends of a coordinate with no step, so after a
selection along it, `view.verb(...)` must read what `dc.spool(list(view))`
knows to give the same patches.
"""

from __future__ import annotations

import warnings
from itertools import count
from pathlib import Path

import numpy as np
import pytest

import dascore as dc
from dascore.exceptions import CoordMergeError, MissingPatchError, ParameterError
from dascore.warnings import DASCoreWarning

# planning over labels in files reads them, and says so (`TestReads`)
pytestmark = pytest.mark.filterwarnings("ignore:Planning read")

START = np.datetime64("2024-01-01", "ns")
SOURCES = count()
UNEVEN = [[0, 1, 3, 4, 7, 9, 10], [4, 7, 8, 9, 12, 13, 17], [13, 15, 16, 20, 21, 25]]
SELECTIONS = {
    "samples": [dict(x=(1, 5), samples=True)],
    "last samples": [dict(x=(-3, None), samples=True)],
    "range": [dict(x=(2, 14))],
    "range between labels": [dict(x=(1.5, 19.5))],
    "relative": [dict(x=(2, -2), relative=True)],
    "several": [
        dict(x=(1, None), samples=True),
        dict(x=(0, 18.5)),
        dict(x=(None, -1), relative=True),
    ],
    "two labels": [dict(x=(0, 2), samples=True)],
}


def _seconds(first, *labels):
    """Times this many seconds in."""
    seconds = np.asarray([first, *labels]) * 1e9
    return START + seconds.round().astype("timedelta64[ns]")


def _patch(x, **coords):
    """A patch at these labels, whose samples no other patch holds."""
    data = np.arange(2.0 * len(x)).reshape(-1, 2) + 1000 * next(SOURCES)
    coords = {"x": np.asarray(x), "y": np.arange(2)} | coords
    return dc.Patch(data, coords=coords, dims=("x", "y"))


def _segments(*runs):
    """One patch of segments of even labels, with holes between them."""
    (patch,) = dc.spool([_patch(x) for x in runs]).concatenate(x=None)
    return patch


def _spool(patches, store, path):
    """The patches in memory, in files, or the first in memory beside files."""
    if store == "memory":
        return dc.spool(patches)
    rest = patches if store == "folder" else patches[1:]
    for num, patch in enumerate(rest):
        patch.io.write(path / f"{num}.h5", "DASDAE")
    files = dc.spool(path).update(progress=None)
    return files if store == "folder" else files + dc.spool(patches[:1])


def _selected(spool, selections):
    """The spool with each selection applied in turn."""
    for selection in selections:
        spool = spool.select(**selection)
    return spool


def _labels(spool):
    """Each patch's labels along the dimension cut."""
    return [x.get_array("x").tolist() for x in spool]


def _content(spool):
    """Everything each patch holds, in order."""
    out = []
    for patch in spool:
        coords = {
            name: (patch.coords.dim_map[name], x.dtype, x.units, x.values.tolist())
            for name, x in sorted(patch.coords.coord_map.items())
        }
        out.append(repr((patch.dims, coords, patch.data.tolist())))
    return out


def _loaded(view):
    """A spool of the patches the view loads."""
    return dc.spool([x for x in view if x.size])


def _assert_as_loaded(view, verb):
    """The view gives what the patches it loads give, and some of it."""
    wanted = verb(_loaded(view))
    out = verb(view)
    assert _content(out) == _content(wanted)
    assert len(out) == len(wanted) > 0


@pytest.fixture()
def scanned(monkeypatch):
    """The name of each file whose labels are read, as often as it is."""
    names, scan = [], dc.scan_payloads

    def _scan(path, **kwargs):
        names.append(Path(path).name)
        return scan(path, **kwargs)

    monkeypatch.setattr(dc, "scan_payloads", _scan)
    return names


VERBS = {
    "merge": lambda s: s.chunk(x=None),
    "tolerance": lambda s: s.chunk(x=None, tolerance=3),
    "windows": lambda s: s.chunk(x=4, keep_partial=True),
    "whole windows": lambda s: s.chunk(x=2),
    "overlap": lambda s: s.chunk(x=6, overlap=2, keep_partial=True),
    "cut": lambda s: s.cut(x=np.array([[2, 9], [8, 16]])),
    "concatenate": lambda s: s.concatenate(x=None),
}
# WebAssembly runs three of them under each selection
VERB_PARAMS = [
    x
    if x in ("merge", "windows", "concatenate")
    else pytest.param(x, marks=pytest.mark.wasm_skip)
    for x in VERBS
]


class TestIssue:
    """The smallest case, by its labels."""

    @pytest.mark.parametrize(
        "selection",
        [
            dict(x=(0, 2), samples=True),
            dict(x=(0, 2)),
            dict(x=(0, 1), relative=True),
        ],
    )
    @pytest.mark.parametrize("store", ["memory", "folder"])
    def test_no_label_lost_or_repeated(self, selection, store, tmp_path):
        """An overlap goes once, whichever way the labels past it were cut."""
        patches = [_patch([0.0, 1.0, 3.0]), _patch([1.0, 2.0, 4.0])]
        view = _spool(patches, store, tmp_path).select(**selection)
        assert sorted(_labels(view)) == [[0, 1], [1, 2]]
        assert _labels(view.chunk(x=None)) == [[0, 1, 2]]


class TestUneven:
    """Views of patches whose labels have no step."""

    @pytest.mark.parametrize("verb", VERB_PARAMS)
    @pytest.mark.parametrize("selections", SELECTIONS)
    def test_as_loaded(self, selections, verb):
        """Each way to cut the labels, under each way to join them."""
        spool = dc.spool([_patch(x) for x in UNEVEN])
        view = _selected(spool, SELECTIONS[selections])
        _assert_as_loaded(view, VERBS[verb])

    @pytest.mark.parametrize("store", ["folder", "union"])
    @pytest.mark.parametrize("selections", ["samples", "range", "relative", "several"])
    def test_files(self, selections, store, tmp_path):
        """Labels in files are read where the index can't tell them."""
        spool = _spool([_patch(x) for x in UNEVEN], store, tmp_path)
        _assert_as_loaded(_selected(spool, SELECTIONS[selections]), VERBS["merge"])

    @pytest.mark.parametrize("verb", ["merge", "windows", "concatenate"])
    @pytest.mark.parametrize("selections", ["samples", "range", "relative"])
    def test_falling(self, selections, verb):
        """Falling labels are taken from the top down, as once loaded."""
        spool = dc.spool([_patch(x[::-1]) for x in UNEVEN])
        view = _selected(spool, SELECTIONS[selections])
        _assert_as_loaded(view, VERBS[verb])

    def test_falling_pairs_in_order(self):
        """Two labels left have a step, whose sign orders their patches."""
        spool = dc.spool([_patch([9, 6, 1, 0]), _patch([20, 17, 13, 11])])
        view = spool.select(x=(-2, None), samples=True)
        assert _labels(view.concatenate(x=None)) == [[13, 11, 1, 0]]

    @pytest.mark.parametrize("length", [2, 3.5])
    def test_times(self, length):
        """Times are cut as numbers are."""
        spool = dc.spool([_patch(_seconds(*x)) for x in UNEVEN])
        window = (_seconds(1.5)[0], _seconds(19.5)[0])
        for view in (spool.select(x=window), spool.select(x=(1, 5), samples=True)):
            _assert_as_loaded(view, lambda s: s.chunk(x=None))
            _assert_as_loaded(view, lambda s: s.chunk(x=length, keep_partial=True))

    @pytest.mark.parametrize("selection", [(-6, None), (0.5, None)])
    def test_float32_relative(self, selection):
        """A label two float32 patches share is kept once after a relative cut."""
        first, second = [0.5, 2, 3.5, 5.5], [5, 5.5, 6.5, 8, 8.5]
        spool = dc.spool([_patch(np.array(x, "f4")) for x in (first, second)])
        view = spool.select(x=selection, relative=True)
        _assert_as_loaded(view, VERBS["merge"])
        _assert_as_loaded(view, VERBS["cut"])

    def test_beside_even_labels(self):
        """An even patch and an uneven one join as once loaded."""
        spool = dc.spool([_patch(UNEVEN[0]), _patch(np.arange(8, 20))])
        for name in ("samples", "range", "relative"):
            _assert_as_loaded(_selected(spool, SELECTIONS[name]), VERBS["merge"])


class TestPlans:
    """Views of a plan's outputs, and plans over a view."""

    @pytest.mark.parametrize("first", ["merge", "windows"])
    def test_selected_after(self, first):
        """A selection on a plan's outputs cuts their labels, not its members'."""
        planned = VERBS[first](dc.spool([_patch(x) for x in UNEVEN]))
        for name in ("range", "range between labels", "samples"):
            view = _selected(planned, SELECTIONS[name])
            _assert_as_loaded(view, VERBS["merge"])
            _assert_as_loaded(view, VERBS["windows"])

    def test_merged_again(self):
        """A merge of overlapping patches stays one patch when merged again."""
        merged = dc.spool([_patch([0, 1, 3, 4]), _patch([3, 4, 6, 7])]).chunk(x=None)
        assert _labels(merged.chunk(x=None)) == [[0, 1, 3, 4, 6, 7]]

    def test_concatenated_seams(self, scanned, tmp_path):
        """Uneven patches joined whole split where they were joined, unread."""
        spool = _spool([_patch([0, 1, 3]), _patch([7, 8, 10])], "folder", tmp_path)
        out = spool.concatenate(x=None).chunk(x=None)
        assert not scanned
        assert _labels(out) == [[0, 1, 3], [7, 8, 10]]

    def test_concatenations_beginning_alike(self):
        """Outputs whose first members are equal are still read apart."""
        pairs = (UNEVEN[0], UNEVEN[2]), (UNEVEN[0], [14, 18, 19, 25])
        patches = [
            _patch(x, y=[num, num + 5]) for num, pair in enumerate(pairs) for x in pair
        ]
        joined = dc.spool(patches).concatenate(x=None)
        _assert_as_loaded(joined, VERBS["windows"])

    @pytest.mark.parametrize("store", ["memory", "folder"])
    @pytest.mark.parametrize("selections", ["samples", "range between labels"])
    def test_selected_before(self, selections, store, tmp_path):
        """A chunk along another dimension doesn't hide what was cut."""
        spool = _spool([_patch(x) for x in UNEVEN], store, tmp_path)
        view = _selected(spool, SELECTIONS[selections]).chunk(y=None)
        _assert_as_loaded(view, VERBS["merge"])
        assert len(view.get_gaps("x")) == len(view.chunk(x=None)) - 1

    @pytest.mark.filterwarnings("ignore:Concatenating along")
    def test_concatenated_out_of_order(self):
        """Samples count along a concatenation as it lies, not as it would sort."""
        joined = dc.spool([_patch(x) for x in UNEVEN[::-1]]).concatenate(x=None)
        view = joined.select(x=(2, 5), samples=True)
        assert _labels(view.chunk(x=None)) == [UNEVEN[2][2:5]]

    @pytest.mark.parametrize("store", ["memory", "folder"])
    @pytest.mark.parametrize("step", [1, None])
    def test_concatenated_samples_cut_once(self, step, store, tmp_path):
        """Windows over joined files don't apply the files' selection again."""
        x = np.arange(10) if step else np.cumsum([0, 2, 1, 3, 1, 2, 1, 1, 2, 4])
        spool = _spool([_patch(x), _patch(x + 50)], store, tmp_path)
        joined = spool.select(x=(2, 7), samples=True).concatenate(x=None)
        out = joined.select(x=np.array([[0, 49], [50, 99]]))
        assert _labels(out) == [x[2:7].tolist(), (x[2:7] + 50).tolist()]


class TestSegments:
    """Views of patches with holes, which have no one step either."""

    @pytest.fixture()
    def spool(self):
        """Two patches of two segments each, the second's on the first's grid."""
        first = _segments(np.arange(6.0), np.arange(9.0, 15))
        second = _segments(np.arange(12.0, 20), np.arange(24.0, 30))
        return dc.spool([first, second])

    @pytest.mark.parametrize("verb", VERB_PARAMS)
    @pytest.mark.parametrize("selections", SELECTIONS)
    def test_as_loaded(self, spool, selections, verb):
        """The holes a selection leaves end a patch, and those it removes don't."""
        view = _selected(spool, SELECTIONS[selections])
        _assert_as_loaded(view, VERBS[verb])

    def test_grid_starts_at_a_label(self, spool):
        """A range between two samples doesn't move the ones it keeps."""
        (first, *_) = spool.select(x=(2.75, 12.25)).chunk(x=None)
        assert first.get_array("x").tolist() == [3, 4, 5]

    @pytest.mark.parametrize("falling", [False, True])
    def test_reports_place_whole_ticks(self, falling, scanned, tmp_path):
        """A report reads no file for segments the index places in a range."""
        runs = [_seconds(*np.arange(a, b) / 4) for a, b in ((0, 20), (30, 50))]
        if falling:
            runs = [x[::-1] for x in runs[::-1]]
        later = [x + np.timedelta64(20, "s") for x in runs]
        patches = [_segments(*runs), _segments(*later)]
        view = _spool(patches, "folder", tmp_path).select(
            x=(_seconds(1.1)[0], _seconds(30.1)[0])
        )
        gaps, coverage = view.get_gaps("x"), view.get_coverage("x")
        assert not scanned
        assert coverage["x_min"].tolist() == [_seconds(1.25)[0]]
        assert coverage["x_max"].tolist() == [_seconds(30)[0]]
        out = view.chunk(x=None)
        assert len(gaps) == len(out) - 1
        _assert_as_loaded(view, VERBS["merge"])

    @pytest.mark.parametrize(
        "selection",
        [
            dict(x=(6, None), samples=True),
            dict(x=(2, 9), samples=True),
            dict(x=(START + np.timedelta64(2, "s"), None)),
        ],
    )
    def test_fractional_step(self, selection):
        """Third-of-a-second samples keep their nanoseconds."""
        thirds = (np.arange(14, dtype=np.int64) * 10**9 // 3).astype("timedelta64[ns]")
        patch = _segments(START + thirds[:6], START + thirds[10:])
        later = _patch(START + np.timedelta64(4, "s") + thirds[:5])
        for patches in ([patch], [patch, later]):
            view = dc.spool(patches).select(**selection)
            _assert_as_loaded(view, VERBS["merge"])
            _assert_as_loaded(view, lambda s: s.fill_gaps(x=2))

    def test_one_segment_left_orders_by_its_step(self):
        """A patch cut to one segment has a step, so it joins in order."""
        patches = [_segments(_seconds(0, 1), _seconds(20, 21)), _patch(_seconds(2, 3))]
        view = dc.spool(patches).select(x=(_seconds(1.5)[0], None))
        (out,) = view.concatenate(x=None)
        assert out.get_array("x").tolist() == _seconds(2, 3, 20, 21).tolist()


class TestRiders:
    """Views cut through another coordinate along the dimension."""

    @pytest.mark.parametrize("x", [UNEVEN[:2], [range(8), range(5, 13)]])
    @pytest.mark.parametrize(
        "selection",
        [dict(depth=(3, 14)), dict(depth=(2, -3), relative=True)],
    )
    def test_as_loaded(self, x, selection):
        """Labels cut through uneven ones beside them are read too."""
        depths = np.array([0, 2, 3, 7, 8, 12, 15, 16])
        patches = [
            _patch(list(y), depth=("x", depths[: len(y)] + num))
            for num, y in enumerate(x)
        ]
        view = dc.spool(patches).select(**selection)
        _assert_as_loaded(view, lambda s: s.chunk(x=None, conflict="drop"))


class TestReports:
    """Reports along the dimension cut, which match `chunk`."""

    @pytest.mark.parametrize("report", ["get_gaps", "get_coverage"])
    @pytest.mark.parametrize("selections", SELECTIONS)
    def test_as_loaded(self, selections, report):
        """The reports state the labels left on either side of each seam."""
        spool = dc.spool([_patch(x) for x in [*UNEVEN, [40, 42, 43, 49]]])
        view = _selected(spool, SELECTIONS[selections])
        loaded = _loaded(view)
        out, wanted = (getattr(x, report)("x") for x in (view, loaded))
        names = [x for x in wanted if x.startswith(("x_m", "gap", "cov", "span"))]
        assert out[names].to_dict("list") == wanted[names].to_dict("list")

    def test_gaps_count_outputs(self):
        """Each gap is where `chunk` starts a new patch."""
        spool = dc.spool([_patch(x) for x in UNEVEN])
        view = spool.select(x=(0, 3), samples=True)
        gaps = view.get_gaps("x")
        assert gaps["x_min"].tolist() == [3, 8]
        assert gaps["x_max"].tolist() == [4, 13]
        assert len(view.chunk(x=None)) == 3

    def test_emptied_patch_is_not_covered(self):
        """A range between two labels leaves nothing to report."""
        spool = dc.spool([_patch([0, 1, 5, 6]), _patch([3, 4, 8])])
        view = spool.select(x=(2, 4.5))
        assert view.get_coverage("x")["x_min"].tolist() == [3]
        assert len(view.chunk(x=None)) == 1


class TestFill:
    """Filling a view's gaps."""

    @pytest.mark.parametrize("size", [1, 5, None])
    def test_as_loaded(self, size):
        """A fill counts missing samples from the labels kept."""
        first = _segments(np.arange(6.0), np.arange(9.0, 15))
        spool = dc.spool([first, _patch(np.arange(17.0, 25))])
        for name in ("samples", "range between labels", "relative"):
            view = _selected(spool, SELECTIONS[name])
            _assert_as_loaded(view, lambda s: s.fill_gaps(x=size, fill_value=-1))


class TestReads:
    """What planning opens, and what it does where it can't."""

    def test_warns_once_with_count(self, scanned, tmp_path):
        """Each file the selection may have cut is read once, and counted."""
        view = _spool([_patch(x) for x in UNEVEN], "folder", tmp_path)
        view = view.select(x=(1, 5), samples=True)
        for verb in (VERBS["windows"], lambda s: s.get_gaps("x")):
            scanned.clear()
            with pytest.warns(DASCoreWarning, match=r"of 3 file\(s\)") as record:
                verb(view)
            assert len(record) == 1
            assert sorted(scanned) == ["0.h5", "1.h5", "2.h5"]

    def test_window_of_a_plan_over_a_range(self, scanned, tmp_path):
        """A window of a plan reads no file for even labels a range cut (#1940)."""
        spool = _spool(
            [_patch(_seconds(*range(x, x + 10))) for x in (0, 10)], "folder", tmp_path
        )
        view = spool.select(x=(_seconds(2.5)[0], None)).chunk(x=None)
        cut = view.cut(x=[(_seconds(0)[0], _seconds(12)[0])])
        assert len(cut) == 1
        assert not scanned
        assert _labels(cut) == [_seconds(*range(3, 13)).tolist()]

    @pytest.mark.parametrize(
        "selection, depths, reads",
        [
            (dict(x=(1, 5), samples=True), [], 1),
            (dict(x=(1.5, 8)), [], 1),
            (dict(x=(1.5, 8), y=(0, 100)), [], 1),
            (dict(depth=(5, 8)), [[4, 5, 7, 8, 9, 11, 12]], 1),
            (dict(depth=(5, 8)), [[4, 5, 7, 8, 9, 11, 12], UNEVEN[1]], 2),
        ],
    )
    def test_equal_labels_are_read_once(
        self, selection, depths, reads, scanned, tmp_path
    ):
        """One file tells for all whose coordinates a selection cuts are equal."""
        patches = []
        for num in range(5):
            coords = {"y": [2 * num, 2 * num + 1]}
            if depths:
                coords["depth"] = ("x", depths[num % len(depths)])
            patches.append(_patch(UNEVEN[0], **coords))
        view = _spool(patches, "folder", tmp_path).select(**selection)
        for verb in (VERBS[x] for x in ("merge", "windows", "concatenate")):
            scanned.clear()
            out = verb(view)
            assert len(scanned) == reads
            # patches apart only in y come as the folder lists them
            assert sorted(_content(out)) == sorted(_content(verb(_loaded(view))))
        for report in (view.get_gaps, view.get_coverage):
            scanned.clear()
            report("x")
            assert len(scanned) == reads

    def test_equal_labels_under_others(self, tmp_path):
        """Reading equal labels once hides no conflict of coordinates beside them."""
        patches = [_patch(UNEVEN[0], depth=("x", x)) for x in UNEVEN[:2]]
        view = _spool(patches, "folder", tmp_path).select(x=(1.5, 8))
        for spool in (view, _loaded(view)):
            with pytest.raises(CoordMergeError):
                spool.chunk(y=None)

    def test_only_cut_patches_are_read(self, scanned, tmp_path):
        """A range reads the patches it ends in, not those it holds whole."""
        view = _spool([_patch(x) for x in UNEVEN], "folder", tmp_path)
        view.select(x=(0, 12.5)).chunk(x=None)
        assert scanned == ["1.h5"]

    @pytest.mark.parametrize("selections", ["samples", "range between labels"])
    def test_even_labels_are_not_read(self, selections, scanned, tmp_path):
        """The index knows every label on a grid."""
        patches = [_patch(np.arange(12)), _patch(np.arange(8, 20))]
        spool = _spool(patches, "folder", tmp_path)
        view = _selected(spool, SELECTIONS[selections])
        out = view.chunk(x=None)
        view.get_gaps("x")
        assert not scanned
        assert _content(out) == _content(_loaded(view).chunk(x=None))

    @pytest.mark.parametrize(
        "selection",
        [
            dict(y=(0, 1), samples=True),
            dict(x=(0, None), samples=True),
            dict(x=(0, None), relative=True),
        ],
    )
    def test_uncut_labels_are_not_read(self, selection, scanned, tmp_path):
        """Uneven labels no selection cut keep the ends the index states."""
        view = _spool([_patch(x) for x in UNEVEN], "folder", tmp_path)
        view = view.select(**selection)
        view.get_gaps("x")
        out = view.chunk(x=None)
        assert not scanned
        assert _content(out) == _content(_loaded(view).chunk(x=None))

    def test_uncut_segments_past_the_cap(self, tmp_path):
        """Segments the index doesn't store are read without a word, as before."""
        patch = _segments(np.arange(3.0), np.arange(5.0, 8), np.arange(11.0, 13))
        with dc.config_context(max_index_runs=2), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            spool = _spool([patch], "folder", tmp_path)
            warnings.simplefilter("error", DASCoreWarning)
            assert len(spool.get_gaps("x")) == 2
            assert len(spool.chunk(x=None)) == 3

    def test_windows_skip_a_file_replaced(self, tmp_path):
        """A file now holding none of the labels indexed has no windows there."""
        spool = _spool([_patch(x) for x in UNEVEN[::2]], "folder", tmp_path)
        assert len(spool) == 2
        (tmp_path / "0.h5").unlink()
        _patch([50, 51, 53, 57]).io.write(tmp_path / "0.h5", "DASDAE")
        out = spool.chunk(x=4, keep_partial=True)
        assert _labels(out) == [[13, 15, 16], [20], [21], [25]]

    @pytest.mark.parametrize("verb", ["merge", "concatenate"])
    def test_lost_labels_raise(self, verb, tmp_path):
        """A file rewritten without its patch can't say which labels were kept."""
        path = tmp_path / "two.h5"
        dc.write(dc.spool([_patch(x) for x in UNEVEN]), path, "DASDAE")
        view = dc.spool(path).select(x=(1, 5), samples=True)
        assert len(view) == 3
        path.unlink()
        _patch(UNEVEN[0]).update_attrs(tag="other").io.write(path, "DASDAE")
        with pytest.raises(MissingPatchError):
            VERBS[verb](view)


class TestText:
    """Views cut along a dimension of text, which has no runs to place."""

    @pytest.mark.parametrize("store", ["memory", "folder"])
    @pytest.mark.parametrize(
        "selection",
        [
            dict(depth=(1, 4)),
            dict(depth=(1, None), relative=True),
            dict(seed_id=(1, None), samples=True),
        ],
    )
    def test_cut_by_number(self, selection, store, tmp_path):
        """Channels cut by their depths join as once loaded, and aren't measured."""
        patches = []
        for station, depth in (("AR", [0, 1, 3]), ("BR", [1, 2, 7])):
            names = [f"UU.{station}..{x}" for x in ("HHE", "HHN", "HHZ")]
            patch = _patch(depth, depth=("x", depth)).rename_coords(x="seed_id")
            patches.append(patch.update_coords(seed_id=names))
        view = _spool(patches, store, tmp_path).select(**selection)
        _assert_as_loaded(view, lambda s: s.concatenate(seed_id=None))
        for report in (view.get_gaps, view.get_coverage):
            with pytest.raises(ParameterError, match="holds text"):
                report("seed_id")

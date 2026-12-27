"""Test for basic IO and related functions."""

from __future__ import annotations

import copy
import io
import os
import shutil
import threading
import warnings
from contextlib import suppress
from dataclasses import replace
from fractions import Fraction
from importlib.metadata import entry_points
from pathlib import Path
from typing import ClassVar, TypeVar

import h5py
import numpy as np
import pandas as pd
import pytest
import rich.progress as prog
from rich.console import Console
from upath import UPath

import dascore as dc
from dascore.config import config_context
from dascore.core.coordmanager import BaseCoordManager
from dascore.core.coords import _float_allowance, get_coord
from dascore.core.source import ArraySource
from dascore.exceptions import (
    DependencyError,
    InvalidFiberFileError,
    InvalidFiberIOError,
    MissingOptionalDependencyError,
    MissingPatchError,
    ParameterError,
    PatchAttributeError,
    RemoteCacheError,
    ScanError,
    UnknownFiberFormatError,
)
from dascore.io import core as io_core
from dascore.io.core import (
    STORED_ORIGIN_ID,
    FiberIO,
    H5ArrayMixin,
    _canonical_path,
    _check_snap_names,
    _FiberIOManager,
    _get_missing_install_name,
    _get_reloadable_source_path,
    _handle_missing_optionals,
    _iter_scan_steps,
    _reinit_manager_lock,
    _resolve_read_spool,
    _select_patch_from_spool,
    _size_and_mtime,
    _source_stats,
    _validate_metadata,
    _version_sort_key,
    is_directory_format,
)
from dascore.io.dasdae.core import DASDAEV1
from dascore.io.utils import (
    convert_attr_units,
    resolve_keyed_source,
    slice_dataset,
    step_from_interval,
    step_from_rate,
    stored_coord,
    windows_to_slices,
)
from dascore.utils import io as io_utils
from dascore.utils.downloader import fetch
from dascore.utils.hdf5 import H5Reader, H5Writer
from dascore.utils.identity import origin_id_for
from dascore.utils.io import (
    BinaryReader,
    BinaryWriter,
    IOResourceManager,
    LocalPath,
    TextReader,
)
from dascore.utils.misc import suppress_warnings
from dascore.utils.plugins import FIBER_IO_GROUP, get_entry_point_loaders
from dascore.utils.time import to_datetime64
from dascore.warnings import DASCoreWarning, SnapWarning

tvar = TypeVar("tvar", int, float, str, Path)


def _names_no_source(patch) -> bool:
    """Whether a patch's summary names no file, format, version or key."""
    summary = patch.summary
    named = (summary.source_path, summary.source_format, summary.source_version)
    return not any(str(x) for x in named) and not summary.source_patch_key


def _installed(monkeypatch, loaders=None) -> _FiberIOManager:
    """A manager of these entry points, as installed packages would report them."""
    loaders = dict(loaders or {})
    monkeypatch.setattr(io_core, "get_entry_point_loaders", lambda group: loaders)
    return _FiberIOManager("dascore.fiber_io")


class _FiberFormatTestV1(FiberIO):
    """A test format v1."""

    name = "_TestFormatter"
    version = "1"


class _FiberFormatTestV2(FiberIO):
    """A test format v2."""

    name = "_TestFormatter"
    version = "2"


class _FiberImplementer(FiberIO):
    """A fiber io which implements all the methods (poorly)."""

    name = "_Implementer"
    version = "2"

    def read_array(self, resource, windows, **kwargs):
        """Dummy read."""

    def write(self, spool, resource, **kwargs):
        """Dummy write."""

    def get_metadata(self, resource: BinaryReader, *, snap: bool = True, **kwargs):
        """Dummy scan."""

    def get_version(self, resource, **kwargs) -> str | None:
        """Dummy get_format."""


class _ScaledH5(FiberIO):
    """A reader whose logical array is the stored one, doubled."""

    name = "_test_scaled_h5"
    version = "1"

    def read_array(self, resource: H5Reader, windows=(), key=""):
        """Decode the stored array by doubling it."""
        return slice_dataset(resource["raw"], windows) * 2


class _FiberCaster(FiberIO):
    """A test class for casting inputs to certain types."""

    name = "_TestFormatter"
    version = "2"

    def read_array(self, resource: BinaryReader, windows, **kwargs):
        """Just ensure read was cast to correct type."""
        assert isinstance(resource, io.BufferedReader)

    def write(self, spool, resource: BinaryWriter, **kwargs):
        """Ditto for write."""
        assert isinstance(resource, io.BufferedWriter)

    def get_version(self, resource: Path, **kwargs) -> str | None:
        """And get format."""
        assert isinstance(resource, Path)
        return None

    def get_metadata(self, not_path: BinaryReader):
        """Ensure an off-name still works for type casting."""
        assert isinstance(not_path, io.BufferedReader)


class _FiberInheritsScan(FiberIO):
    """A FiberIO which implements only read, as the docs allow."""

    name = "_InheritsScan"
    version = "1"
    seen_snap: ClassVar[list] = []

    def get_metadata(self, resource, snap=True, **kwargs):
        """Record what the inherited scan forwarded."""
        self.seen_snap.append(snap)
        return [dc.get_example_patch().drop_data()]


class _FiberUnsupportedTypeHints(FiberIO):
    """A fiber io which implements typehints which have no casting meaning."""

    name = "_TypeHinterNotRight"
    version = "2"

    def get_metadata(self, resource: tvar, **kwargs):
        """Dummy read."""
        with open(resource) as fi:
            return fi.read()


class _FiberDirectory(FiberIO):
    """A FiberIO which accepts a directory."""

    name = "_directory_test_io"
    version = "0.1"
    input_type = "directory"

    def get_version(self, resource, **kwargs) -> str | None:
        """Only accept directories which have specific naming."""
        path = Path(resource)
        name = path.name
        if self.name in name:
            return self.version
        return None

    def get_metadata(self, resource, snap=True, **kwargs):
        """Return a payload that records the forwarded snap mode."""
        patch = dc.get_example_patch().update_attrs(tag=str(snap))
        return [
            dc.PatchMeta(
                attrs=patch.attrs,
                coords=patch.coords,
                dims=patch.dims,
                dtype=str(patch.dtype),
            )
        ]


class _ReadOnlySummaryFormatter(FiberIO):
    """A formatter that relies on FiberIO.scan falling back to read()."""

    name = "_read_only_summary_formatter"
    version = "1"

    def get_metadata(self, resource: Path, *, snap=True, **kwargs) -> dc.BaseSpool:
        """Return a simple spool for default scan conversion."""
        patch = dc.get_example_patch().update_attrs(tag="fallback")
        values = patch.get_coord("time").values.copy()
        values[len(values) // 2] += np.timedelta64(1, "ms")
        time = dc.get_coord(data=values)
        if snap:
            time = time.snap()
        return [patch.update_coords(time=time).drop_data()]

    def get_version(self, resource: Path, **kwargs) -> str | None:
        """Only accept the explicit fallback-scan test resource."""
        path = Path(resource)
        if path.suffix == ".h5" and path.name == "fallback_scan.h5":
            return self.version
        return None


class _MissingOptionalFormatter(FiberIO):
    """A formatter whose metadata needs an unavailable optional dependency."""

    name = "_missing_optional_formatter"
    version = "1"

    def get_metadata(self, resource: Path, **kwargs):
        """Raise a stable missing-optional error for scan coverage tests."""
        msg = (
            "not_optional_pkg is not installed but is required for the "
            "requested functionality."
        )
        raise MissingOptionalDependencyError(msg)

    def get_version(self, resource: Path, **kwargs) -> str | None:
        """Only accept the explicit missing-optional test resource."""
        path = Path(resource)
        if path.suffix == ".opt" and path.name == "missing_optional.opt":
            return self.version
        return None


class _ScanBehaviorFormatter(FiberIO):
    """A reader whose scan misbehaves in whichever way its file name asks.

    Module level, because registration is permanent and keyed by
    (name, version): a second definition of the same pair inside a test
    function is ignored and this one keeps answering. It claims only its
    own suffix, so no other get_format in the process changes.

    The alternative -- patching `scan` on the live terra15 reader -- edits
    an object every other test in the session shares.
    """

    name = "_scan_behavior_formatter"
    version = "1"

    def get_version(self, resource: Path, **kwargs) -> str | None:
        """Claim only this test's sentinel files."""
        return self.version if Path(resource).suffix == ".scanbehavior" else None

    def get_metadata(self, resource: Path, **kwargs):
        """Do what the file name says, rather than scanning it."""
        behavior = Path(resource).stem
        if behavior == "invalid_file":
            raise InvalidFiberFileError("Invalid file")
        if behavior == "os_error":
            raise OSError("Simulated OS issue")
        if behavior == "key_error":
            raise KeyError("Data/Temperature")
        if behavior == "index_error":
            raise IndexError("offset past the end")
        if behavior == "overflow_error":
            raise OverflowError("out of bounds for uint32")
        if behavior == "warning_error":
            raise SnapWarning("labels off the grid")
        if behavior == "remote_cache_error":
            raise RemoteCacheError("metadata cache blocked")
        if behavior == "patch_attrs":
            return [dc.PatchAttrs(tag="legacy")]
        if behavior == "missing_keys":
            return [{"unexpected": 1}]
        if behavior == "non_mapping":
            return ["not a payload"]
        if behavior == "summary_coords":
            patch = dc.get_example_patch()
            return [
                {
                    "attrs": patch.attrs,
                    "coords": patch.coords.to_summary_dict(),
                    "dims": patch.dims,
                    "shape": patch.shape,
                    "dtype": str(patch.data.dtype),
                }
            ]
        msg = f"no scan behavior called {behavior!r}"
        raise AssertionError(msg)


def _misbehaving_scan_path(tmp_path, behavior: str) -> Path:
    """Return a path _ScanBehaviorFormatter will scan in the named way."""
    path = tmp_path / f"{behavior}.scanbehavior"
    path.write_text("placeholder")
    return path


class _ManyPatchIO(FiberIO):
    """A reader of many small patches, as its file's text says: `count [keyed]`."""

    name = "_many_patch_io"
    version = "1"

    def get_version(self, resource: Path, **kwargs) -> str | None:
        """Claim only this test's files."""
        return self.version if Path(resource).suffix == ".manypatch" else None

    def get_metadata(self, resource: Path, *, snap=True, **kwargs):
        """Describe each patch; keyless ones are told apart by ordinal."""
        count, *keyed = Path(resource).read_text().split()
        base = dc.get_example_patch("random_das", shape=(3, 4))
        return [
            dc.PatchMeta(
                attrs=base.attrs.update(tag=str(number)),
                coords=base.coords,
                dims=base.dims,
                dtype="float64",
                source=ArraySource(key=f"band-{number}" if keyed else ""),
            )
            for number in range(int(count))
        ]

    def read_array(self, resource: Path, windows=(), key=""):
        """Return an array filled with the number of the patch it belongs to."""
        number = int(key.rsplit("-")[-1] or 0)
        shape = (3, 4)
        return np.full(shape, number, dtype="float64")[
            windows_to_slices(windows, shape)
        ]


class _DependencyErrorFormatter(FiberIO):
    """A formatter whose scan path hits a dependency/compatibility problem."""

    name = "_dependency_error_formatter"
    version = "1"

    def get_metadata(self, resource: Path, **kwargs):
        """Raise a stable dependency error for scan coverage tests."""
        msg = "simulated stack incompatibility while scanning"
        raise DependencyError(msg)

    def get_version(self, resource: Path, **kwargs) -> str | None:
        """Only accept the explicit dependency-error test resource."""
        path = Path(resource)
        if path.suffix == ".dep" and path.name == "dependency_error.dep":
            return self.version
        return None


class TestExactCoord:
    """Tests for constructing exact coordinates during scans."""

    def test_preserves_irregular_monotonic_values(self):
        """Irregular monotonic arrays should retain every stored value."""
        values = np.array([0.0, 1.0, 2.0, 5.0, 6.0])

        coord = get_coord(data=values, units="m", snap=False)

        np.testing.assert_array_equal(coord.values, values)
        assert coord.units == dc.get_quantity("m")

    def test_preserves_non_monotonic_values(self):
        """Non-monotonic arrays should use the exact generic fallback."""
        values = np.array([0.0, 2.0, 1.0])

        coord = get_coord(data=values, snap=False)

        np.testing.assert_array_equal(coord.values, values)

    def test_jittery_array_does_not_over_segment(self):
        """Sub-step jitter must not explode into a per-sample segmented coord."""
        rng = np.random.default_rng(0)
        n = 5_000
        values = np.maximum.accumulate(
            np.arange(n) * 1000 + rng.integers(-3, 4, size=n)
        ).astype("datetime64[ns]")

        coord = get_coord(data=values, snap=False)

        # Values are preserved exactly, but the degenerate segmented form is
        # avoided (it would hold roughly n / 2 short segments).
        np.testing.assert_array_equal(coord.values, values)
        assert coord.runs_count == 1

    @pytest.mark.parametrize("length", [999, 1000, 2000])
    @pytest.mark.parametrize("reverse", [False, True])
    def test_float_jitter_preserved(self, length, reverse):
        """Avoiding excessive segments must not approximate floating-point values."""
        values = np.arange(length, dtype=float)
        values += np.random.default_rng(4).uniform(-1e-5, 1e-5, length)
        values = values[::-1] if reverse else values

        coord = get_coord(data=values, units="m", snap=False)

        np.testing.assert_array_equal(coord.values, values)
        assert coord.runs_count == 1
        assert coord.units == dc.get_quantity("m")
        assert coord.reverse_sorted == reverse

    @pytest.mark.parametrize("repeats", [2, 250])
    def test_unsigned_unsorted_selection(self, repeats):
        """Unsigned difference wraparound must not select a monotonic search path."""
        values = np.tile(np.array([0, 2, 1, 3], dtype=np.uint16), repeats)
        coord = get_coord(data=values, snap=False)

        np.testing.assert_array_equal(coord.values, values)
        selected, indexer = coord.select((1, 1))
        expected = np.ones(repeats, dtype=values.dtype)
        np.testing.assert_array_equal(selected.values, expected)
        np.testing.assert_array_equal(values[indexer], expected)

    def test_large_non_monotonic_array_preserved(self):
        """A large non-monotonic array skips the segment guard and stays exact."""
        rng = np.random.default_rng(1)
        values = rng.permutation(2_000).astype(float)

        coord = get_coord(data=values, units="m", snap=False)

        np.testing.assert_array_equal(coord.values, values)

    def test_piecewise_uniform_array_stays_stored(self):
        """Piecewise-uniform arrays stay stored and report gaps."""
        values = np.concatenate([np.arange(0.0, 2_000.0), np.arange(3_000.0, 5_000.0)])

        coord = get_coord(data=values, units="m", snap=False)

        assert coord.runs_count == 1
        np.testing.assert_array_equal(coord.values, values)
        assert len(coord.get_discontinuities("gaps")) == 1


class _CountingLabels:
    """An array of stored labels which records which positions are read."""

    def __init__(self, values):
        self.values = np.asarray(values)
        self.dtype, self.ndim = self.values.dtype, self.values.ndim
        self.read = []

    def __len__(self):
        return len(self.values)

    def __getitem__(self, item):
        out = self.values[item]
        self.read.extend(np.atleast_1d(np.arange(len(self.values))[item]).tolist())
        return out


class TestStoredCoord:
    """Tests for the one helper which builds every snapped reader grid."""

    @pytest.fixture()
    def same_span(self):
        """An even array and a jittered one stating the same span."""
        n = 2_000
        even = np.linspace(850.0, 1049.9, n)
        jittered = even.copy()
        jittered[1:-1] += np.random.default_rng(1).normal(0, 5e-4, n - 2)
        return even, jittered

    @pytest.fixture()
    def jittered_times(self):
        """Epoch seconds from a 100 Hz clock with a little jitter."""
        jitter = np.random.default_rng(2).uniform(-5e-4, 5e-4, 1_000)
        return 1_700_000_000.0 + np.arange(1_000) / 100 + jitter

    def test_unnamed_labels_are_exact(self, jittered_times):
        """A coordinate snap does not name comes back as stored."""
        out = stored_coord(jittered_times, ("distance",), name="time")
        np.testing.assert_array_equal(out.values, jittered_times)
        assert not out.evenly_sampled

    @pytest.mark.parametrize("snap", [("time",), False])
    def test_unnamed_rounded_labels_are_their_grid(self, snap):
        """
        Float labels within the float allowance of a grid are held as that
        grid, on the step spanning them, even where snap does not name them.
        """
        labels = np.linspace(4000, 4009.9, 100, dtype=np.float32)
        out = stored_coord(labels, snap, name="distance")
        assert out.evenly_sampled and out.runs_count == 1
        assert out.step == (labels[-1] - labels[0]) / np.float32(99)
        moved = np.abs(out.values - labels).max()
        assert moved <= 2 * _float_allowance(labels, out.step)

    def test_named_labels_are_gridded(self, jittered_times):
        """A named coordinate spans its first and last labels evenly."""
        out = stored_coord(
            jittered_times, ("time",), name="time", decode=dc.to_datetime64
        )
        assert out.evenly_sampled
        assert len(out) == len(jittered_times)
        # the ends within the 256 ns float64 epoch seconds resolve here
        ends = dc.to_datetime64(jittered_times[[0, -1]])
        offsets = np.array([out.min(), out.max()]) - ends
        assert np.all(np.abs(offsets) <= np.timedelta64(256, "ns"))

    def test_grid_depends_only_on_span_and_count(self, same_span):
        """Arrays stating the same span agree on every sample."""
        first, second = (stored_coord(x, True, name="distance") for x in same_span)
        np.testing.assert_array_equal(first.values, second.values)
        assert first.max() == same_span[0][-1]

    def test_float32_grid_depends_only_on_span_and_count(self):
        """Float32 arrays one ulp apart in the interior grid identically."""
        values = [0.1, 0.11, 0.12, 0.13, 0.14, 0.14999999, 0.16]
        first = np.array(values, dtype=np.float32)
        second = first.copy()
        second[3] = np.nextafter(second[3], np.float32(1))
        out = [stored_coord(x, True, name="distance").values for x in (first, second)]
        np.testing.assert_array_equal(*out)

    def test_end_grid_reads_ends_and_quartiles(self, jittered_times):
        """A grid spanning the ends reads five labels, never the array."""
        labels = _CountingLabels(jittered_times)
        stored_coord(labels, True, name="time", decode=dc.to_datetime64)
        assert sorted(labels.read) == [0, 250, 500, 750, 999]

    def test_stated_grid_reads_only_ends(self, jittered_times):
        """A stated start and step are checked against the end labels."""
        labels = _CountingLabels(jittered_times)
        start = dc.to_datetime64(jittered_times[0])
        out = stored_coord(
            labels,
            True,
            name="time",
            decode=dc.to_datetime64,
            start=start,
            step=step_from_rate(100),
        )
        assert sorted(labels.read) == [0, 999]
        assert out.min() == start
        assert out.step == dc.to_timedelta64(0.01)

    def test_exact_fractional_step(self):
        """1024 Hz labels rounded to whole ns keep their exact grid."""
        grid = dc.get_coord(
            start=np.datetime64("2020-01-01"), step=(1, 1024), shape=(4097,)
        )
        out = stored_coord(grid.values, True, name="time")
        assert out.step_exact == 1 / 1024
        np.testing.assert_array_equal(out.values, grid.values)

    def test_central_hole_keeps_labels(self):
        """One missing sample moves the middle of an end grid half a step."""
        holed = np.delete(np.arange(1_001.0), 500)
        match = "holed.h5.*up to 0.5 steps.*kept as stored"
        with pytest.warns(SnapWarning, match=match):
            out = stored_coord(holed, True, name="distance", where="holed.h5")
        np.testing.assert_array_equal(out.values, holed)

    def test_nameless_resource(self):
        """A resource giving no name is called a file."""
        holed = np.delete(np.arange(1_001.0), 500)
        with pytest.warns(SnapWarning, match="^a file: "):
            stored_coord(holed, True, name="distance", where=io.BytesIO())

    def test_hole_near_an_end_keeps_labels(self):
        """The quartile labels see a hole wherever it sits."""
        for hole in (3, 400, 995):
            holed = np.delete(np.arange(1_001.0), hole)
            with pytest.warns(SnapWarning, match="kept as stored"):
                out = stored_coord(holed, True, name="distance")
            assert not out.evenly_sampled

    def test_stated_grid_disagreeing_keeps_labels(self, jittered_times):
        """A rate which does not match the stored end label warns."""
        start = dc.to_datetime64(jittered_times[0])
        with pytest.warns(SnapWarning, match="stated start and step"):
            out = stored_coord(
                jittered_times,
                True,
                name="time",
                decode=dc.to_datetime64,
                start=start,
                step=step_from_rate(100.1),
            )
        np.testing.assert_array_equal(out.values, dc.to_datetime64(jittered_times))

    @pytest.mark.parametrize(
        "labels",
        [
            np.array([0.0, 1.0, 2.0, 3.0, np.nan]),
            np.array(["2020-01-01", "2020-01-02", "NaT"], dtype="datetime64[ns]"),
        ],
    )
    def test_missing_end_label_keeps_labels(self, labels):
        """A missing end label spans no grid, so the labels are kept."""
        with pytest.warns(SnapWarning, match="missing"):
            out = stored_coord(labels, True, name="time")
        assert len(out) == len(labels)
        assert (
            np.isnat(out.values[-1])
            if labels.dtype.kind == "M"
            else np.isnan(out.values[-1])
        )

    def test_whole_tick_step_within_stored_precision(self):
        """A whole-nanosecond step is used where it keeps the ends in precision."""
        # float64 epoch seconds resolve 256 ns here, so their span is no
        # whole number of ns a step, but a 1 ms step keeps the ends within it
        labels = 1_600_000_000.0 + np.arange(2_000) * 0.001
        decoded = dc.to_datetime64(labels)
        span = (decoded[-1] - decoded[0]).astype(np.int64)
        assert span % 1999
        out = stored_coord(labels, True, name="time", decode=dc.to_datetime64)
        assert out.step == np.timedelta64(1_000_000, "ns")
        assert out.step_exact == Fraction(1, 1000)

    def test_names_open_resource(self, tmp_path):
        """The warning names the file an open HDF5 resource reads."""
        path = tmp_path / "holes.h5"
        with h5py.File(path, "w") as h5:
            h5["distance"] = np.delete(np.arange(101.0), 50)
        with h5py.File(path, "r") as h5, pytest.warns(SnapWarning, match="holes.h5"):
            stored_coord(h5["distance"], True, name="distance", where=h5)

    def test_jitter_within_max_shift_is_quiet(self, jittered_times):
        """Jitter under max_shift snaps without a word, above it warns."""
        decode = dc.to_datetime64
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            stored_coord(jittered_times, True, name="time", decode=decode)
        with config_context(max_shift=0.01), pytest.warns(SnapWarning):
            stored_coord(jittered_times, True, name="time", decode=decode)

    def test_float32_rounding_is_not_disagreement(self):
        """Labels a float32 cannot resolve better do not warn."""
        # A 27.264 ms grid stored as float32 seconds near 174000 s, where a
        # float32 resolves only 15.625 ms, so some labels repeat.
        stored = (173998.08 + np.arange(18_339) * 0.027264).astype(np.float32)
        start = np.datetime64("2023-03-28T15:56:53.619")
        decode = lambda x: start + dc.to_timedelta64(x.astype(np.float64))  # noqa: E731
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = stored_coord(stored, True, name="time", decode=decode)
        assert out.evenly_sampled

    def test_count_trims_unwritten_labels(self, jittered_times):
        """Only the first `count` labels are samples."""
        padded = np.concatenate([jittered_times, np.zeros(10)])
        out = stored_coord(
            padded,
            True,
            name="time",
            decode=dc.to_datetime64,
            count=len(jittered_times),
        )
        assert len(out) == len(jittered_times)
        offset = out.max() - dc.to_datetime64(jittered_times[-1])
        assert abs(offset) <= np.timedelta64(256, "ns")

    def test_lone_label(self):
        """One label keeps a stated step, and has none otherwise."""
        start = np.datetime64("2020-01-01")
        assert stored_coord([start], True, name="time").step is None
        step = np.timedelta64(1, "s")
        out = stored_coord([start], True, name="time", start=start, step=step)
        assert out.evenly_sampled and out.step == step

    @pytest.mark.parametrize(
        "labels",
        [np.array([4, 2, 0], np.uint32), np.array([-20000, 0, 20000], np.int16)],
    )
    def test_narrow_integer_labels(self, labels):
        """A span wider than the stored integer dtype still gives its grid."""
        out = stored_coord(labels, True, name="distance")
        assert out.evenly_sampled
        np.testing.assert_array_equal(out.values, labels.astype(np.int64))

    def test_unsigned_labels_beyond_int64(self):
        """Unsigned labels int64 cannot hold are kept, never wrapped negative."""
        labels = np.array([2**63, 2**63 + 10, 2**63 + 20], dtype=np.uint64)
        with pytest.warns(SnapWarning, match="kept as stored"):
            out = stored_coord(labels, True, name="distance")
        np.testing.assert_array_equal(out.values, labels)

    def test_checks_the_floored_labels(self):
        """A fractional-tick grid is checked at the labels it floors to."""
        labels = np.array([0, 3, 5, 8, 10, 13])  # 13/5 ticks; floors to 2 and 7
        with pytest.warns(SnapWarning, match="kept as stored"):
            out = stored_coord(labels, True, name="distance")
        np.testing.assert_array_equal(out.values, labels)

    def test_labels_which_do_not_advance(self):
        """Labels all alike cannot span a grid, so they stay as stored."""
        with pytest.warns(SnapWarning, match="do not advance.*kept as stored"):
            out = stored_coord(np.ones(4), True, name="distance")
        np.testing.assert_array_equal(out.values, np.ones(4))


class TestFormatManager:
    """Tests for the format manager."""

    @pytest.fixture(scope="class")
    def format_manager(self):
        """Deep copy manager to avoid changing state used by other objects."""
        manager = copy.deepcopy(FiberIO.manager)
        return manager

    def test_inherited_scan_delegates_to_read(self):
        """A FiberIO which implements only read still scans, snap and all."""
        fiber_io = _FiberInheritsScan()
        fiber_io.seen_snap.clear()
        assert len(fiber_io.scan("ignored")) == 1
        assert len(fiber_io.scan(resource="ignored", snap=False)) == 1
        assert fiber_io.seen_snap == [True, False]

    def test_get_fiberio_needs_a_registry(self):
        """get_fiberio promises a FiberIO; an empty registry cannot supply one."""
        manager = _FiberIOManager("dascore.fiber_io")
        manager.__dict__["_eps"] = pd.Series({}, dtype=object)
        with pytest.raises(AssertionError, match="no fiber_io"):
            manager.get_fiberio()

    def test_specific_format_and_version(self, format_manager):
        """
        Specifying a known format and version should return exactly one formatter.
        """
        out = list(format_manager.yield_fiberio("DASDAE", "1"))
        assert len(out) == 1
        assert isinstance(out[0], DASDAEV1)

    def test_get_all_formatters(self, format_manager):
        """Ensure getting all formatters through yield_fiberio works."""
        formatters = set(format_manager.yield_fiberio())
        # At least one per entry-point name; the manager keeps one loader each.
        names = {x.name for x in entry_points(group="dascore.fiber_io")}
        assert len(formatters) >= len(names)
        for name in format_manager.known_formats:
            with suppress(UnknownFiberFormatError):  # a plugin which failed to load
                assert set(format_manager.yield_fiberio(format=name)) <= formatters

    def test_extension_priority(self, format_manager):
        """Ensure the extension priority is honored."""
        ext = "h5"
        ext_formatters = list(format_manager.yield_fiberio(extension=ext))
        all_formatters = list(format_manager.yield_fiberio())
        in_formatter = [ext in x.preferred_extensions for x in ext_formatters]
        format_array = np.array(in_formatter).astype(bool)
        # ensure all the start of the arrays are True.
        assert np.argmin(format_array) == np.sum(format_array)
        # ensure all formats are represented.
        assert len(format_array) == len(all_formatters)
        # ensure V2 of the Test formatter appears first
        v2_arg = np.argmax([isinstance(x, _FiberImplementer) for x in ext_formatters])
        v1_arg = np.argmax([isinstance(x, _FiberFormatTestV1) for x in ext_formatters])
        assert v2_arg < v1_arg

    def test_format_raises_unknown_format(self, format_manager):
        """Ensure we raise for unknown formats."""
        with pytest.raises(UnknownFiberFormatError, match="format"):
            list(format_manager.yield_fiberio(format="bob_2"))

    def test_format_raises_just_version(self, format_manager):
        """Providing only a version should also raise."""
        with pytest.raises(UnknownFiberFormatError, match="version"):
            list(format_manager.yield_fiberio(version="1"))

    def test_format_bad_version(self, format_manager):
        """Ensure providing a bad version but valid format raises."""
        with pytest.raises(UnknownFiberFormatError, match="known versions"):
            iterator = format_manager.yield_fiberio(format="DASDAE", version="-1")
            list(iterator)

    def test_format_format_no_version(self, format_manager):
        """Ensure providing a bad version but valid format raises."""
        with pytest.raises(UnknownFiberFormatError, match="known versions"):
            iterator = format_manager.yield_fiberio(format="DASDAE", version="-1")
            list(iterator)

    def test_format_multiple_versions(self, format_manager):
        """Ensure multiple versions are returned when only format is specified."""
        file_format = _FiberFormatTestV1.name
        out = list(format_manager.yield_fiberio(format=file_format))
        assert len(out) == 2

    def test_unique_values_extensions(self, format_manager):
        """Ensure unique FiberIO are returned for an extension."""
        out = list(format_manager.yield_fiberio(extension="h5"))
        name_ver = [(x.name, x.version) for x in out]
        assert len(name_ver) == len(set(name_ver))

    def test_unique_values_no_extensions(self, format_manager):
        """Ensure unique FiberIO are returned when nothing specified."""
        out = list(format_manager.yield_fiberio())
        name_ver = [(x.name, x.version) for x in out]
        assert len(name_ver) == len(set(name_ver))

    def test_known_formats_empty_entry_points(self, monkeypatch):
        """Known formats should tolerate an empty/non-string entry-point index."""
        assert _installed(monkeypatch).known_formats == frozenset()

    def test_load_plugins_empty_entry_points(self, monkeypatch):
        """Loading plugins should no-op when no entry points are present."""
        manager = _installed(monkeypatch)
        manager.load_plugins()
        assert manager.unloaded_formats == []
        assert not list(manager.yield_fiberio())

    def test_load_entry_point_warns_on_broken_plugin(self, monkeypatch):
        """Broken plugin loaders should warn and be skipped."""

        def loader():
            raise ImportError("boom")

        manager = _installed(monkeypatch, {"BROKEN__V1": loader})
        match = "Failed to load FiberIO plugin 'BROKEN__V1'"
        with pytest.warns(UserWarning, match=match):
            manager.load_plugins()
        assert manager.unloaded_formats == []
        assert not list(manager.yield_fiberio())

    def test_load_entry_point_warns_on_runtime_plugin_error(self, monkeypatch):
        """Runtime plugin construction failures should warn and be skipped."""

        def loader():
            raise RuntimeError("boom")

        manager = _installed(monkeypatch, {"BROKEN__V1": loader})
        with pytest.warns(UserWarning, match="RuntimeError: boom"):
            manager.load_plugins()
        assert manager.unloaded_formats == []
        assert not list(manager.yield_fiberio())

    def test_prioritized_list_skips_unloaded_formats(self, monkeypatch):
        """Formats with no registered versions should not break prioritization."""
        loaders = {
            "BROKEN__V1": lambda: (_ for _ in ()).throw(ImportError("boom")),
            "GOOD__V1": lambda: _ReadOnlySummaryFormatter,
        }
        manager = _installed(monkeypatch, loaders)

        with pytest.warns(UserWarning, match="plugin 'BROKEN__V1'"):
            prioritized = list(manager.yield_fiberio(input_type="file"))

        assert [type(x) for x in prioritized] == [_ReadOnlySummaryFormatter]
        name = _ReadOnlySummaryFormatter.name
        registered = manager.get_fiberio(format=name, version="1")
        assert isinstance(registered, _ReadOnlySummaryFormatter)


class TestFiberIOOrder:
    """The order fiber_ios are tried in, which `before` and `after` adjust."""

    @pytest.fixture
    def manager(self, monkeypatch):
        """An empty manager the FiberIOs a test defines register on."""
        manager = _FiberIOManager("dascore.fiber_io")
        manager.__dict__["_eps"] = pd.Series({}, dtype=object)
        monkeypatch.setattr(FiberIO, "manager", manager)
        return manager

    @staticmethod
    def _names(manager, **kwargs):
        return [x.name for x in manager.yield_fiberio(**kwargs)]

    def test_order_ignores_registration_order(self, manager):
        """Formats are tried by name, whatever order they registered in."""
        for name in ("_f", "_c", "_e", "_a", "_d", "_b"):
            type(name, (FiberIO,), {"name": name, "version": "1"})
        assert self._names(manager) == ["_a", "_b", "_c", "_d", "_e", "_f"]

    def test_before_and_after(self, manager):
        """A reader goes just before the formats in `before`, after those in `after`."""

        class _A(FiberIO):
            name, version, after = "_a", "1", ("_c",)

        class _B(FiberIO):
            name, version = "_b", "1"

        class _C(FiberIO):
            name, version = "_c", "1"

        class _D(FiberIO):
            name, version, before = "_d", "1", ("_B",)

        assert self._names(manager) == ["_d", "_b", "_c", "_a"]

    def test_after_moves_its_declarer(self, manager):
        """`after` moves its reader back; one before it jumps no reader between."""
        for name, extra in [("_a", {"after": ("_c",)}), ("_b", {}), ("_c", {})]:
            type(name, (FiberIO,), {"name": name, "version": "1", **extra})
        type("_d", (FiberIO,), {"name": "_d", "version": "1", "before": ("_a",)})
        assert self._names(manager) == ["_b", "_c", "_d", "_a"]

    def test_older_versions_after_every_format(self, manager):
        """Each format's highest version is tried before any older version."""
        for name, version in [("_a", "1"), ("_a", "2"), ("_b", "1")]:
            type(name, (FiberIO,), {"name": name, "version": version})
        ios = manager.yield_fiberio()
        assert [(x.name, x.version) for x in ios] == [
            ("_a", "2"),
            ("_b", "1"),
            ("_a", "1"),
        ]

    def test_versions_keep_their_order(self, manager):
        """An older version moved before a format brings the newer one too."""

        class _A(FiberIO):
            name, version = "_a", "1"

        class _Z1(FiberIO):
            name, version, before = "_z", "1", ("_a",)

        class _Z2(_Z1):
            version, before = "2", ()

        ios = manager.yield_fiberio()
        assert [(x.name, x.version) for x in ios] == [
            ("_z", "2"),
            ("_z", "1"),
            ("_a", "1"),
        ]

    def test_extension_on_first_lookup(self, manager):
        """A manager's first lookup prefers an extension its plugins name."""

        class _A(FiberIO):
            name, version = "_a", "1"

        class _Z(FiberIO):
            name, version, preferred_extensions = "_z", "1", ("z",)

        cold = _FiberIOManager("dascore.fiber_io")
        eps = {"_A__1": lambda: _A, "_Z__1": lambda: _Z}
        cold.__dict__["_eps"] = pd.Series(eps, dtype=object)
        assert [x.name for x in cold.yield_fiberio(extension="z")] == ["_z", "_a"]

    def test_before_beats_extension(self, manager):
        """
        A reader stating `before` precedes one preferring the extension.

        The cache check is a performance guard: extensions no reader
        prefers must not each grow the manager's cache, and nothing public
        shows its size.
        """

        class _Zarr(FiberIO):
            name, version, preferred_extensions = "_zarr", "1", ("zarr",)

        class _Plugin(FiberIO):
            name, version, before = "_plugin", "1", ("_zarr",)

        class _Other(FiberIO):
            name, version = "_other", "1"

        class _Catch(FiberIO):  # a catch-all preferring the extension
            name, version, fallback = "_catch", "1", True
            preferred_extensions = ("zarr",)

        names = self._names(manager, extension="zarr")
        assert names == ["_plugin", "_zarr", "_catch", "_other"]
        # extensions no reader prefers share one cached order
        for ext in ("0001", "0002"):
            expected = ["_other", "_plugin", "_zarr", "_catch"]
            assert self._names(manager, extension=ext) == expected
        assert set(manager._prioritized_cache) == {(None, "zarr"), (None, None)}

    def test_chain_and_ties(self, manager):
        """
        A chain of `before` keeps readers naming nothing in place, and two
        readers naming one format keep their order by name.
        """
        for name, before in [("_a", ()), ("_b", ()), ("_c", ())]:
            type(name, (FiberIO,), {"name": name, "version": "1", "before": before})
        for name, before in [("_d", ("_e",)), ("_e", ("_b",)), ("_f", ("_b",))]:
            type(name, (FiberIO,), {"name": name, "version": "1", "before": before})
        assert self._names(manager) == ["_a", "_d", "_e", "_f", "_b", "_c"]

    def test_own_format_is_ignored(self, manager):
        """A version naming its own format is not a cycle; versions keep order."""

        class _A1(FiberIO):
            name, version, after = "_a", "1", ("_a",)

        class _A2(_A1):
            version = "2"

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            ios = list(manager.yield_fiberio())
        assert [x.version for x in ios] == ["2", "1"]

    def test_hint_waits_for_readers_before_it(self, manager):
        """A directory scan's last reader is not tried ahead of one named before it."""

        class _Generic(FiberIO):
            name, version = "_generic", "1"

        class _Plugin(FiberIO):
            name, version, before = "_plugin", "1", "_generic"  # a str is a name

        hint = {"file": _Generic()}
        ios = manager.yield_fiberio(fiber_io_hint=hint, input_type="file")
        assert [x.name for x in ios] == ["_plugin", "_generic"]

    def test_cycle_warns_and_is_ignored(self, manager):
        """Readers each asking to go before the other keep the order by name."""

        class _B(FiberIO):
            name, version, before = "_b", "1", ("_a",)

        class _A(FiberIO):
            name, version, before = "_a", "1", ("_b",)

        with pytest.warns(UserWarning, match="cycle"):
            assert self._names(manager) == ["_a", "_b"]


class TestBrokenEntryPoint:
    """Tests for graceful handling of unloadable FiberIO entry points."""

    @pytest.fixture()
    def broken_ep_manager(self, monkeypatch):
        """Return a manager with an entry point that cannot be loaded."""

        def bad_loader():
            raise ModuleNotFoundError("No module named 'dascore.io.not_real'")

        eps = dict(get_entry_point_loaders(FIBER_IO_GROUP))
        eps["NOT_REAL_FORMAT__V1"] = bad_loader
        return _installed(monkeypatch, eps)

    def test_load_plugins_warns_and_skips(self, broken_ep_manager):
        """A stale/broken entry point should warn, not raise."""
        with pytest.warns(UserWarning, match="Failed to load FiberIO"):
            broken_ep_manager.load_plugins()
        assert "NOT_REAL_FORMAT" not in broken_ep_manager.unloaded_formats

    def test_other_formats_still_usable(self, broken_ep_manager):
        """Remaining FiberIOs should work after a plugin fails to load."""
        with pytest.warns(UserWarning, match="Failed to load FiberIO"):
            broken_ep_manager.load_plugins()
        out = list(broken_ep_manager.yield_fiberio("DASDAE", "1"))
        assert len(out) == 1
        # The prioritized list (used by scan/read) must also not choke.
        assert len(list(broken_ep_manager.yield_fiberio()))


class _OnePassStream(io.BytesIO):
    """A stream which, like HTTP served without a size, cannot seek back."""

    def seek(self, offset, whence=0):
        """Only "seek" to where the stream already is."""
        if offset != self.tell():
            raise ValueError("Cannot seek streaming HTTP file")
        return offset


class _OnePassReader(BinaryReader):
    """A resource type handing out one-pass streams."""

    @classmethod
    def get_handle(cls, resource):
        """Read the file into a stream which cannot rewind."""
        return _OnePassStream(Path(resource).read_bytes())


class TestGetFormatErrors:
    """Errors which must not be mistaken for a format mismatch."""

    @pytest.fixture
    def needs_local_first(self, monkeypatch):
        """
        Register readers on a fresh manager: two versions needing a local
        file, a third which refuses the download itself and a fourth taking
        the same bytes, all asked before a fifth which reads text.

        Defining them after the swap keeps them off the real manager.
        """
        manager = _FiberIOManager("dascore.fiber_io")
        manager.__dict__["_eps"] = pd.Series({}, dtype=object)
        monkeypatch.setattr(FiberIO, "manager", manager)

        class _NeedsLocal(FiberIO):
            name = "_needs_local"
            version = "4"
            preferred_extensions = ("rcx",)

            def get_version(self, resource: LocalPath, **kwargs) -> str | None:
                return self.version

        class _NeedsLocalV2(_NeedsLocal):
            version = "3"

        class _RefusesItself(_NeedsLocal):
            version = "2"

            def get_version(self, resource: BinaryReader, **kwargs) -> str | None:
                raise RemoteCacheError("refused by the reader")

        class _ClaimsBytes(_NeedsLocal):
            version = "1"

            def get_version(self, resource: BinaryReader, **kwargs) -> str | None:
                return self.version

        class _ReadsText(FiberIO):
            name = "_reads_text"
            version = "1"

            def get_version(self, resource: TextReader, **kwargs) -> str | None:
                return self.version if resource.read(4) == "RCX1" else None

        assert len(list(manager.yield_fiberio(input_type="file"))) == 5

    @pytest.mark.parametrize(
        ("content", "expected"), [(b"RCX1", ("_reads_text", "1")), (b"none", None)]
    )
    def test_reader_needing_download_is_skipped(
        self, needs_local_first, monkeypatch, content, expected
    ):
        """
        Readers needing a refused download are passed over, and the refused
        resource is built only once and then dropped, even when it was the
        reader which refused; the first refusal surfaces only when no other
        reader claims the file.

        Asking for the dropped resource again builds it anew. The build
        count is a performance guard, which nothing public shows.
        """
        built, build = [], io_utils.get_handle_from_resource

        def _spy(resource, required_type):
            built.append(required_type)
            return build(resource, required_type)

        monkeypatch.setattr(io_utils, "get_handle_from_resource", _spy)
        path = UPath(f"memory://dascore/skip_local/{content.decode()}.rcx")
        path.write_bytes(content)
        with IOResourceManager(path) as manager:
            if expected is None:
                with pytest.raises(RemoteCacheError, match="allow_remote_cache_for"):
                    dc.get_format(manager)
            else:
                assert dc.get_format(manager) == expected
            manager.get_resource(BinaryReader)
        assert built.count(LocalPath) == 1
        assert built.count(BinaryReader) == 2

    def test_untyped_refusal_skips_only_that_reader(self, monkeypatch, tmp_path):
        """An untyped reader refusing a download does not skip later untyped ones."""
        manager = _FiberIOManager("dascore.fiber_io")
        manager.__dict__["_eps"] = pd.Series({}, dtype=object)
        monkeypatch.setattr(FiberIO, "manager", manager)

        class _UntypedRefuses(FiberIO):
            name = "_untyped_refuses"
            version = "1"
            preferred_extensions = ("rcx",)

            def get_version(self, resource, **kwargs) -> str | None:
                raise RemoteCacheError("refused by the reader")

        class _UntypedClaims(FiberIO):
            name = "_untyped_claims"
            version = "1"

            def get_version(self, resource, **kwargs) -> str | None:
                return self.version

        path = tmp_path / "file.rcx"
        path.write_bytes(b"RCX1")
        assert dc.get_format(path) == ("_untyped_claims", "1")

    def test_handle_which_cannot_rewind_is_reopened(self, monkeypatch, tmp_path):
        """A reader after one which read a stream it cannot rewind gets it fresh."""
        manager = _FiberIOManager("dascore.fiber_io")
        manager.__dict__["_eps"] = pd.Series({}, dtype=object)
        monkeypatch.setattr(FiberIO, "manager", manager)

        class _Peeks(FiberIO):
            name = "_peeks"
            version = "1"
            preferred_extensions = ("rcx",)

            def get_version(self, resource: _OnePassReader, **kwargs) -> str | None:
                resource.read(4)

        class _Claims(FiberIO):
            name = "_claims"
            version = "1"

            def get_version(self, resource: _OnePassReader, **kwargs) -> str | None:
                return self.version if resource.read(4) == b"RCX1" else None

        path = tmp_path / "stream.rcx"
        path.write_bytes(b"RCX1")
        assert dc.get_format(path) == ("_claims", "1")

    def test_remote_cache_error_propagates(self, monkeypatch, tmp_path):
        """A remote fetch failure is a real error, not a wrong-format signal.

        The loop over FiberIOs swallows exceptions so a reader which does
        not recognize a file can be skipped; when no reader claims the file,
        a cache failure has to escape that handler instead of being reported
        as an unknown format.
        """
        path = tmp_path / "unfetchable.h5"
        path.write_bytes(b"not really an h5 file")

        def _raise(*args, **kwargs):
            raise RemoteCacheError("cannot fetch this resource")

        monkeypatch.setattr(IOResourceManager, "get_resource", _raise)
        with pytest.raises(RemoteCacheError, match="cannot fetch this resource"):
            dc.get_format(path)


class TestFormatManagerConcurrency:
    """Concurrent plugin loading must never expose a partial registry."""

    def _make_manager(self, eps):
        """Return a manager whose entry points are the provided loaders."""
        manager = _FiberIOManager("dascore.fiber_io")
        manager.__dict__["_eps"] = pd.Series(eps)
        return manager

    @pytest.mark.concurrency
    def test_multi_version_format_never_partial(self, run_in_threads):
        """Every thread sees all versions, even mid-load."""
        entered, release, calls = threading.Event(), threading.Event(), []

        def slow_loader():
            """Stall inside the first version's loader."""
            calls.append("v1")
            entered.set()
            release.wait()
            return _FiberFormatTestV1

        manager = self._make_manager(
            {
                "_TESTFORMATTER__V1": slow_loader,
                "_TESTFORMATTER__V2": lambda: _FiberFormatTestV2,
            }
        )
        # Free the stalled loader once it has registered nothing but v1;
        # the other threads are queued behind the manager lock by then.
        releaser = threading.Thread(target=lambda: (entered.wait(), release.set()))
        releaser.start()
        results = run_in_threads(
            lambda _: tuple(
                x.version for x in manager.yield_fiberio(format="_TestFormatter")
            ),
            4,
        )
        releaser.join()
        # Newest version first, and the loader ran exactly once.
        assert all(x == ("2", "1") for x in results)
        assert calls == ["v1"]

    @pytest.mark.concurrency
    def test_concurrent_full_load_runs_each_loader_once(self, run_in_threads):
        """Loading all formats from several threads loads each entry point once."""
        calls = []

        def make_loader(fiber_io):
            """Return a loader which records that it ran."""

            def loader():
                calls.append(fiber_io.version)
                return fiber_io

            return loader

        manager = self._make_manager(
            {
                "_TESTFORMATTER__V1": make_loader(_FiberFormatTestV1),
                "_TESTFORMATTER__V2": make_loader(_FiberFormatTestV2),
            }
        )
        results = run_in_threads(lambda _: len(list(manager.yield_fiberio())))
        assert set(results) == {2}
        assert sorted(calls) == ["1", "2"]

    def test_snapshots_are_immutable(self):
        """
        Cached lookups hand back immutable snapshots.

        An engine test: the manager hands these snapshots to its own
        callers, and no public call returns them.
        """
        manager = self._make_manager({"_TESTFORMATTER__V1": lambda: _FiberFormatTestV1})
        assert isinstance(manager.known_formats, frozenset)
        assert isinstance(manager._get_prioritized_list(), tuple)
        assert isinstance(manager._get_fiber_io_by_input_type("file"), frozenset)

    def test_copy_gets_own_lock(self):
        """
        A copied manager must not share the original's lock.

        Asked of the lock itself (rule B): a shared lock shows only as one
        manager's loader blocking the other's, which a test could catch only
        by racing two threads against a loader held open, and timing decides
        whether such a race shows anything.
        """
        manager = self._make_manager({"_TESTFORMATTER__V1": lambda: _FiberFormatTestV1})
        copied = copy.deepcopy(manager)
        assert copied._lock is not manager._lock
        assert list(copied.yield_fiberio(format="_TestFormatter"))

    def test_fork_handler_replaces_held_lock(self):
        """
        A lock held at fork time is replaced so the child cannot deadlock.

        A regression with no public reproducer: it is the after-fork hook's
        own state, which only a forked child would show.
        """
        manager = FiberIO.manager
        old_lock = manager._lock
        try:
            with old_lock:
                _reinit_manager_lock()
                new_lock = manager._lock
                # The replacement is free even while the old lock is held.
                assert new_lock.acquire(blocking=False)
                new_lock.release()
            assert new_lock is not old_lock
        finally:
            manager._lock = old_lock


class TestFormatter:
    """Tests for adding file supports through Formatter."""

    # the methods a formatter can implement.

    class FormatterWithName(FiberIO):
        """A formatter with a file name."""

        name = "_test_format"

    def test_empty_formatter_raises(self):
        """An empty formatter can't exist; it at least needs a name."""
        with pytest.raises(InvalidFiberIOError):

            class EmptyFormatter(FiberIO):
                """formatter with no name."""

    def test_old_interface_warns(self):
        """Overriding only the removed reader methods warns at definition."""
        with pytest.warns(DASCoreWarning, match="get_version, get_metadata") as rec:

            class OldStyle(FiberIO):
                name = "_old_style_format"

                def get_format(self, resource: H5Reader, **kwargs):
                    return False

        assert rec[0].filename == __file__

    def test_old_interface_as_error_registers_nothing(self):
        """A warning raised as an error leaves the name free for a fixed class."""
        with suppress_warnings(DASCoreWarning, action="error"):
            with pytest.raises(DASCoreWarning):

                class Broken(FiberIO):
                    name = "_old_then_fixed_format"

                    def get_format(self, resource: H5Reader, **kwargs):
                        return False

            class Fixed(FiberIO):
                name = "_old_then_fixed_format"

                def get_version(self, resource: H5Reader):
                    return None

        found = FiberIO.manager.get_fiberio(format="_old_then_fixed_format")
        assert isinstance(found, Fixed)

    def test_old_interface_from_a_mixin_warns(self):
        """The removed methods warn when a mixin supplies them too."""

        class OldMixin:
            def get_format(self, resource: H5Reader, **kwargs):
                return False

        with pytest.warns(DASCoreWarning, match="overrides get_format"):

            class OldStyle(OldMixin, FiberIO):
                name = "_old_mixin_format"

    def test_new_interface_with_read_is_silent(self):
        """A reader which also overrides read, as Sintela does, is fine."""
        with warnings.catch_warnings():
            warnings.filterwarnings("error", category=DASCoreWarning)

            class NewStyle(FiberIO):
                name = "_new_style_format"

                def get_version(self, resource: H5Reader):
                    return None

                def read(self, resource, **kwargs):
                    return dc.spool([])

    def test_empty_formatter_undefined_methods(self, random_patch):
        """
        Ensure a Not Implemented error is raised for un-implemented methods
        of FormatterWithName.
        """
        instance = self.FormatterWithName()
        with pytest.raises(NotImplementedError):
            instance.read("empty_path")
        with pytest.raises(NotImplementedError):
            instance.write(random_patch, "empty_path")
        with pytest.raises(NotImplementedError):
            instance.get_format("empty_path")
        with pytest.raises(NotImplementedError):
            instance.scan("bad_path")

    def test_doesnt_implements(self):
        """Tests for implements_x methods."""
        # this test fiber io don't implement anything
        fio = _FiberFormatTestV1()
        assert not fio.implements_write

    def test_implements(self):
        """Tests for implements_x methods."""
        # this test fiber implements all the things
        fio = _FiberImplementer()
        assert fio.implements_write

    @pytest.mark.parametrize("version", [("MSEED", "2"), ("TDMS",), ("PRODML", "2.0")])
    @pytest.mark.parametrize("count", [1, 2])
    def test_write_unsupported(self, random_patch, tmp_path, version, count):
        """A format without a writer says so, for however many patches."""
        path = tmp_path / "out"
        spool = dc.spool([random_patch] * count)
        for kwargs in ({}, {"encoding": {}}):
            with pytest.raises(NotImplementedError, match="can't write format"):
                dc.write(spool, path, *version, **kwargs)
        assert not path.exists()


class TestGetFormat:
    """Tests to ensure formats can be retrieved."""

    @pytest.fixture(scope="class")
    def empty_h5_path(self, tmpdir_factory):
        """Create an empty HDF5 file."""
        path = tmpdir_factory.mktemp("empty") / "empty.h5"
        with h5py.File(path, "w"):
            pass
        return path

    def test_empty_hdf5_no_format(self, empty_h5_path):
        """Ensure the empty hdf5 doesn't have a format."""
        with pytest.raises(UnknownFiberFormatError):
            dc.get_format(empty_h5_path)

    def test_not_known(self, dummy_text_file):
        """Ensure a non-path/str object raises."""
        with pytest.raises(UnknownFiberFormatError):
            dc.get_format(dummy_text_file)

    def test_missing_file(self):
        """Ensure a missing file raises."""
        with pytest.raises(FileNotFoundError):
            dc.get_format("bad/file")

    def test_fiberio_directory(self, tmp_path_factory):
        """Ensure a directory can be recognized as a FiberIO."""
        fiber_io = _FiberDirectory()
        path = tmp_path_factory.mktemp(fiber_io.name)
        assert fiber_io.get_format(path)
        (name, version) = dc.get_format(path)
        assert fiber_io.name == name
        assert fiber_io.version == version

    def test_manager_get_format_invokes_fiberio_get_format(self, monkeypatch, tmp_path):
        """Format detection hands each reader the resource its detector asks for."""
        path = tmp_path / "format_loop.h5"
        path.write_text("placeholder")
        monkeypatch.setattr(FiberIO, "manager", _installed(monkeypatch))
        seen = {}

        class _SeesPath(FiberIO):
            name, version = "_sees_path", "1"

            def get_version(self, resource: Path, **kwargs) -> str | None:
                seen["resource"] = resource
                return self.version

        assert dc.get_format(path) == ("_sees_path", "1")
        assert seen["resource"] == path


class TestFileUri:
    """Local file:// URIs should behave like plain local paths."""

    @pytest.fixture(scope="class")
    def dasdae_path(self, tmp_path_factory):
        """Write an example patch to a local dasdae file."""
        path = tmp_path_factory.mktemp("file_uri") / "patch.h5"
        dc.get_example_patch().io.write(path, "dasdae")
        return path

    @pytest.fixture(scope="class")
    def file_uri(self, dasdae_path):
        """Return the file:// URI form of the local dasdae file."""
        return dasdae_path.resolve().as_uri()

    def test_get_format(self, file_uri, dasdae_path):
        """get_format should agree for path and file:// URI."""
        assert dc.get_format(file_uri) == dc.get_format(dasdae_path)

    def test_scan(self, file_uri, dasdae_path):
        """Scan should succeed for a file:// URI."""
        assert len(dc.scan(file_uri)) == len(dc.scan(dasdae_path))

    def test_read(self, file_uri, dasdae_path):
        """Read via file:// URI should equal read via plain path."""
        assert dc.read(file_uri)[0] == dc.read(dasdae_path)[0]


class TestExampleUri:
    """The examples:// scheme names a file in the data registry."""

    name = "terra15_das_1_trimmed.hdf5"

    @pytest.fixture(scope="class")
    def example_path(self):
        """The local path the example uri resolves to."""
        return fetch(self.name)

    @pytest.fixture(scope="class")
    def example_uri(self):
        """The uri form of the same file."""
        return f"examples://{self.name}"

    def test_get_format(self, example_uri, example_path):
        """get_format should agree for uri and path."""
        assert dc.get_format(example_uri) == dc.get_format(example_path)

    def test_scan(self, example_uri, example_path):
        """Scanning a uri names the resolved file, not the uri."""
        summary = dc.scan(example_uri)[0]
        assert summary == dc.scan(example_path)[0]
        assert str(summary.source_path) == str(example_path)

    def test_scan_to_df(self, example_uri, example_path):
        """scan_to_df should accept the uri."""
        df = dc.scan_to_df(example_uri)
        assert str(df["source_path"].iloc[0]) == str(example_path)

    def test_read(self, example_uri, example_path):
        """Read via uri should equal read via path."""
        assert dc.read(example_uri)[0] == dc.read(example_path)[0]

    def test_write_refused(self, example_uri, example_path):
        """Writing to a uri must not overwrite the cached example file."""
        before = example_path.read_bytes()
        with pytest.raises(ParameterError, match="read-only"):
            dc.write(dc.get_example_patch(), example_uri, "dasdae")
        assert example_path.read_bytes() == before

    def test_write_refused_through_manager(self, example_uri, example_path):
        """Wrapping the uri in a manager is not a way around the refusal."""
        before = example_path.read_bytes()
        with pytest.raises(ParameterError, match="read-only"):
            dc.write(dc.get_example_patch(), IOResourceManager(example_uri), "pickle")
        assert example_path.read_bytes() == before

    def test_manager_construction_is_lazy(self, monkeypatch, example_uri):
        """Building a manager must not reach the network."""

        def _no_fetch(*args, **kwargs):
            raise AssertionError("the manager resolved its source eagerly")

        monkeypatch.setattr("dascore.utils.downloader._fetch_cached", _no_fetch)
        manager = IOResourceManager(example_uri)
        assert manager.source == example_uri

    def test_scan_payloads(self, example_uri):
        """Payload scans accept the uri too."""
        payload = dc.scan_payloads(example_uri, snap=False)[0]
        assert isinstance(payload.coords, BaseCoordManager)

    def test_scan_through_manager_names_the_file(self, example_uri, example_path):
        """A manager wrapping a uri still reports a reloadable source path."""
        summary = dc.scan(IOResourceManager(example_uri))[0]
        assert str(summary.source_path) == str(example_path)

    def test_writer_handle_refused(self, example_uri, example_path):
        """A writer handle would truncate the example, so it is refused."""
        before = example_path.read_bytes()
        for required_type in (BinaryWriter, H5Writer):
            with pytest.raises(ParameterError, match="read-only"):
                IOResourceManager(example_uri).get_resource(required_type)
        assert example_path.read_bytes() == before

    def test_modeless_handle_refused(self, example_uri, example_path):
        """A handle which declares no mode is refused rather than trusted."""

        class _ModelessWriter:
            """A writer which forgot to say which mode it opens in."""

            @classmethod
            def get_handle(cls, resource):
                """Truncate the resource, as an undeclared writer would."""
                return open(resource, mode="wb")

        before = example_path.read_bytes()
        with pytest.raises(ParameterError, match="read-only"):
            IOResourceManager(example_uri).get_resource(_ModelessWriter)
        assert example_path.read_bytes() == before

    def test_path_handles_allowed(self, example_uri, example_path):
        """Types which name the file rather than open it stay allowed."""
        for required_type in (Path, UPath, LocalPath):
            resource = IOResourceManager(example_uri).get_resource(required_type)
            assert str(resource) == str(example_path)

    def test_reader_handle_allowed(self, example_uri):
        """Reading through a manager is unaffected by the write refusal."""
        with IOResourceManager(example_uri) as man:
            assert man.get_resource(BinaryReader).read(4)

    def test_ids_name_the_file(self, example_uri, example_path):
        """A patch read by uri has the id of one read by path."""
        by_uri = dc.read(example_uri)[0]
        by_path = dc.read(example_path)[0]
        assert by_uri.attrs.origin_id == by_path.attrs.origin_id
        assert by_uri.attrs.history == by_path.attrs.history


class TestScan:
    """Tests for scanning fiber files."""

    @pytest.mark.parametrize("known_format", [False, True])
    def test_unreadable_file(self, tmp_path, random_patch, monkeypatch, known_format):
        """An unreadable file warns without preventing readable files from scanning."""
        denied = tmp_path / "denied.h5"
        readable = tmp_path / "readable.h5"
        random_patch.io.write(denied, "dasdae")
        random_patch.io.write(readable, "dasdae")
        get_resource = IOResourceManager.get_resource

        def guarded_resource(manager, required_type):
            if Path(manager.source) == denied:
                raise PermissionError(f"Permission denied: {denied}")
            return get_resource(manager, required_type)

        monkeypatch.setattr(IOResourceManager, "get_resource", guarded_resource)
        kwargs = {"file_format": "DASDAE", "file_version": "1"} if known_format else {}
        with pytest.warns(UserWarning, match="Permission denied; skipping") as caught:
            out = dc.scan([denied, readable], progress=None, **kwargs)
        assert len(out) == 1
        assert str(denied) in str(caught[0].message)

    @pytest.mark.parametrize("method", ["_updated_after", "scan"])
    def test_unreadable_directory(self, tmp_path, random_patch, monkeypatch, method):
        """Directory permission errors warn, skip contents, and allow later scans."""
        fiber_io = FiberIO.manager.get_fiberio(
            format=_FiberDirectory.name, version=_FiberDirectory.version
        )
        denied = tmp_path / fiber_io.name
        denied.mkdir()
        readable = tmp_path / "readable.h5"
        random_patch.io.write(denied / "nested.h5", "dasdae")
        random_patch.io.write(readable, "dasdae")

        def raise_permission_error(*args, **kwargs):
            raise PermissionError(f"Permission denied: {denied}")

        monkeypatch.setattr(fiber_io, method, raise_permission_error)
        with pytest.warns(UserWarning, match="Permission denied; skipping") as caught:
            out = dc.scan([denied, readable], timestamp=1.0, progress=None)
        assert [Path(summary.source_path) for summary in out] == [readable]
        assert len(caught) == 1
        assert str(denied) in str(caught[0].message)

    def test_directory_probe_denied(self, tmp_path, random_patch, monkeypatch):
        """A directory whose format probe is denied warns; the scan goes on."""
        fiber_io = FiberIO.manager.get_fiberio(
            format=_FiberDirectory.name, version=_FiberDirectory.version
        )
        denied = tmp_path / fiber_io.name
        denied.mkdir()
        readable = tmp_path / "readable.h5"
        random_patch.io.write(readable, "dasdae")

        def raise_permission_error(*args, **kwargs):
            raise PermissionError(f"Permission denied: {denied}")

        monkeypatch.setattr(fiber_io, "get_format", raise_permission_error)
        with pytest.warns(UserWarning, match="Permission denied; skipping"):
            out = dc.scan([denied, readable], progress=None)
        assert [Path(summary.source_path) for summary in out] == [readable]

    @pytest.fixture
    def truncated_hdf5_dir(self, tmp_path, random_patch):
        """A directory with a good DASDAE file and one cut to half its bytes."""
        random_patch.io.write(tmp_path / "good.h5", "dasdae")
        truncated = tmp_path / "truncated.h5"
        random_patch.io.write(truncated, "dasdae")
        raw = truncated.read_bytes()
        truncated.write_bytes(raw[: len(raw) // 2])
        return tmp_path

    def test_truncated_hdf5_warns(self, truncated_hdf5_dir):
        """A truncated HDF5 file warns once and the good file still scans."""
        truncated = truncated_hdf5_dir / "truncated.h5"
        good = truncated_hdf5_dir / "good.h5"
        with pytest.warns(UserWarning, match="HDF5 signature") as caught:
            out = dc.scan([truncated, good], progress=None)
        assert [Path(summary.source_path) for summary in out] == [good]
        assert len(caught) == 1
        assert f"Failed to scan {truncated}" in str(caught[0].message)

    def test_truncated_hdf5_spool_update_warns(self, truncated_hdf5_dir):
        """A directory spool update warns once about a truncated HDF5 file."""
        with pytest.warns(UserWarning, match="HDF5 signature") as caught:
            spool = dc.spool(truncated_hdf5_dir).update()
        assert len(spool) == 1
        assert len(caught) == 1
        assert "truncated.h5" in str(caught[0].message)

    def test_foreign_files_stay_silent(self, tmp_path):
        """Text, empty and healthy unknown-format HDF5 files skip silently."""
        (tmp_path / "README.txt").write_text("not fiber data")
        (tmp_path / "empty.h5").write_bytes(b"")
        with h5py.File(tmp_path / "other.h5", "w") as handle:
            handle["data"] = [1, 2, 3]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert dc.scan(tmp_path, progress=None) == []


class TestScanOnError:
    """Tests for the on_error policy of scan and scan_payloads."""

    @pytest.fixture
    def truncated_dir(self, tmp_path, random_patch):
        """A directory with a good DASDAE file and a truncated one."""
        random_patch.io.write(tmp_path / "good.h5", "dasdae")
        truncated = tmp_path / "truncated.h5"
        random_patch.io.write(truncated, "dasdae")
        raw = truncated.read_bytes()
        truncated.write_bytes(raw[: len(raw) // 2])
        return tmp_path

    @pytest.mark.parametrize("func", [dc.scan, dc.scan_payloads])
    def test_raise_damaged(self, truncated_dir, func):
        """A damaged file raises ScanError naming it, chained to the cause."""
        with pytest.raises(ScanError, match=r"truncated\.h5") as info:
            func(truncated_dir, progress=None, on_error="raise")
        assert info.value.__cause__ is not None

    @pytest.fixture()
    def damaged_dir(self, tmp_path):
        """A directory of enough damaged files for a scan to draw its bar."""
        for num in range(20):
            damaged = b"\x89HDF\r\n\x1a\n" + bytes(2_000)
            (tmp_path / f"damaged_{num}.h5").write_bytes(damaged)
        return tmp_path

    @pytest.mark.concurrency
    @pytest.mark.parametrize(
        "call",
        [
            lambda path, bar: dc.scan(path, progress=bar, on_error="raise"),
            lambda path, bar: dc.spool(path).update(progress=bar, on_error="raise"),
        ],
        ids=["scan", "update"],
    )
    def test_raise_stops_bar(self, damaged_dir, call):
        """An error in a tracked scan stops the bar, its traceback still held."""
        console = Console(file=io.StringIO())
        bar = prog.Progress(console=console, auto_refresh=False)
        with config_context(debug=False):
            with pytest.raises(ScanError, match="damaged_") as info:
                call(damaged_dir, bar)
        assert info.value.__traceback__ is not None
        assert bar.tasks, "the scan drew no bar"
        assert not bar.live.is_started

    @pytest.mark.concurrency
    def test_raise_outlives_bar_error(self, damaged_dir):
        """A bar its output can't encode leaves the scan's error to be raised."""
        output = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
        console = Console(file=output, force_terminal=False)
        bar = prog.Progress(prog.SpinnerColumn(), console=console, auto_refresh=False)
        with config_context(debug=False):
            with pytest.raises(ScanError, match="damaged_"):
                dc.scan(damaged_dir, progress=bar, on_error="raise")
        assert bar.tasks, "the scan drew no bar"

    def test_ignore_damaged(self, truncated_dir):
        """A damaged file is skipped without a warning."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = dc.scan(truncated_dir, progress=None, on_error="ignore")
        assert [Path(x.source_path).name for x in out] == ["good.h5"]

    def test_raise_permission(self, tmp_path, random_patch, monkeypatch):
        """An inaccessible file raises ScanError chained to PermissionError."""
        denied = tmp_path / "denied.h5"
        random_patch.io.write(denied, "dasdae")
        get_resource = IOResourceManager.get_resource

        def guarded_resource(manager, required_type):
            if Path(manager.source) == denied:
                raise PermissionError(f"Permission denied: {denied}")
            return get_resource(manager, required_type)

        monkeypatch.setattr(IOResourceManager, "get_resource", guarded_resource)
        with pytest.raises(ScanError, match="Permission denied") as info:
            dc.scan(denied, progress=None, on_error="raise")
        assert isinstance(info.value.__cause__, PermissionError)

    def test_raise_reader_error(self, tmp_path, random_patch, monkeypatch):
        """A reader failing on a file raises ScanError chained to its error."""
        path = tmp_path / "patch.h5"
        random_patch.io.write(path, "dasdae")
        fiber_io = type(FiberIO.manager.get_fiberio(format="DASDAE", version="2"))

        def broken(*args, **kwargs):
            raise ValueError("reader bug")

        monkeypatch.setattr(fiber_io, "scan", broken)
        with pytest.raises(ScanError, match="reader bug") as info:
            dc.scan(path, progress=None, on_error="raise")
        assert isinstance(info.value.__cause__, ValueError)

    def test_foreign_files_do_not_raise(self, tmp_path):
        """Files no reader recognizes are skipped even with on_error='raise'."""
        (tmp_path / "README.txt").write_text("not fiber data")
        with h5py.File(tmp_path / "other.h5", "w") as handle:
            handle["data"] = [1, 2, 3]
        assert dc.scan(tmp_path, progress=None, on_error="raise") == []

    def test_bad_value(self, tmp_path):
        """An unknown on_error value raises ParameterError."""
        with pytest.raises(ParameterError, match="on_error"):
            dc.scan(tmp_path, progress=None, on_error="explode")

    def test_unreadable_bytes_stay_silent(self, tmp_path, monkeypatch):
        """A file whose bytes cannot be read for the signature skips silently."""
        path = tmp_path / "unknown.dat"
        path.write_text("not fiber data")
        get_resource = IOResourceManager.get_resource

        def guarded_resource(manager, required_type):
            if required_type is BinaryReader:
                raise OSError("cannot read")
            return get_resource(manager, required_type)

        monkeypatch.setattr(IOResourceManager, "get_resource", guarded_resource)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert dc.scan(path, progress=None) == []

    def test_path_filtered_out(self, tmp_path, random_patch):
        """A file its extension filter rejects scans as nothing."""
        path = tmp_path / "patch.h5"
        random_patch.io.write(path, "dasdae")
        assert dc.scan(path, ext="xyz") == []

    @pytest.fixture(scope="class")
    def nested_directory_with_patches(self, tmpdir_factory, random_patch):
        """Return a nested directory with patch files interlaced."""
        out = Path(tmpdir_factory.mktemp("nested_random_patch"))
        path_1 = out / "patch_1.h5"
        path_2 = out / "subdir" / "patch_2.h5"
        path_3 = out / "subdir" / "suber_dir" / "patch_3.h5"
        random_patch.io.write(path_1, "dasdae")
        random_patch.io.write(path_2, "dasdae")
        random_patch.io.write(path_3, "dasdae")
        return out

    @pytest.fixture(scope="class")
    def two_files(self, tmp_path_factory, random_patch):
        """Two patch files, for the tests which only scan them."""
        path = tmp_path_factory.mktemp("two_files")
        paths = (path / "patch_1.h5", path / "patch_2.h5")
        for each in paths:
            random_patch.io.write(each, "dasdae")
        return paths

    @pytest.mark.parametrize("func", [dc.scan, dc.scan_to_df, dc.scan_payloads])
    def test_scan_accepts_a_collection(self, func, two_files):
        """A collection of resources scans as the sum of its members."""
        path_1, path_2 = two_files
        expected = len(func(path_1)) + len(func(path_2))
        assert len(func([path_1, path_2])) == expected
        # A set is a collection too, and the dispatcher does not index.
        assert len(func({path_1, path_2})) == expected

    def test_scan_accepts_a_collection_of_patches(self, random_patch):
        """Patches can be scanned directly, one summary each."""
        assert len(dc.scan([random_patch, random_patch])) == 2

    @pytest.mark.parametrize("func", [dc.scan, dc.scan_to_df, dc.scan_payloads])
    def test_scan_accepts_a_one_shot_iterable(self, func, two_files):
        """A generator input scans every element, not silently nothing (#818)."""
        path_1, path_2 = two_files
        expected = len(func([path_1, path_2]))
        assert expected == 2
        assert len(func(p for p in [path_1, path_2])) == expected
        assert len(func(iter([path_1, path_2]))) == expected

    def test_scan_accepts_a_generator_of_patches(self, random_patch):
        """A generator of patches yields one summary each (#818)."""
        assert len(dc.scan(p for p in [random_patch, random_patch])) == 2

    def test_scan_no_good_files(self, tmp_path):
        """Scan with no fiber files should return []."""
        dummy_file = tmp_path / "data.txt"
        dummy_file.touch()
        out = dc.scan(dummy_file)
        assert not len(out)
        assert out == []

    def test_scan_directory(self, tmp_path):
        """Trying to scan an empty directory should return empty list."""
        out = dc.scan(tmp_path)
        assert len(out) == 0

    def test_scan_payloads_directory_forwards_snap(self, tmp_path):
        """Exact payload scans should forward snap to directory formatters."""
        path = tmp_path / _FiberDirectory.name
        path.mkdir()

        out = dc.scan_payloads(path, snap=False)

        assert len(out) == 1
        assert out[0].attrs.tag == "False"

    def test_scan_bad_files(self, tmp_path):
        """Trying to scan a directory should raise a nice error."""
        new = tmp_path / "myfile.txt"
        with pytest.raises(FileNotFoundError):
            _ = dc.scan(new)

    def test_scan_patch(self, random_patch):
        """Scan should also work on a patch."""
        out = dc.scan_to_df(random_patch)
        summary = random_patch.summary
        assert len(out) == 1
        ser = out.iloc[0]
        time_summary = summary.get_coord_summary("time")
        assert to_datetime64(ser["time_min"]) == to_datetime64(time_summary.min)
        assert to_datetime64(ser["time_max"]) == to_datetime64(time_summary.max)

    def test_scan_patch_returns_summary(self, random_patch):
        """Direct patch scan should normalize to a PatchSummary."""
        out = dc.scan(random_patch)
        assert len(out) == 1
        scanned = out[0]
        assert isinstance(scanned, dc.PatchSummary)
        assert scanned.dtype == str(random_patch.dtype)
        assert not scanned.source_patch_key

    def test_scan_payloads_patch_returns_full_coords(self, random_patch):
        """Direct patch payload scans should retain full coordinate values."""
        out = dc.scan_payloads(random_patch)

        assert len(out) == 1
        payload = out[0]
        assert isinstance(payload.coords, BaseCoordManager)
        assert payload.coords == random_patch.coords
        assert payload.summary.source_path == ""
        assert payload.summary.source_format == ""
        assert payload.summary.source_version == ""

    def test_scan_payloads_spool_returns_each_patch(self, random_patch):
        """Spool inputs should produce one raw payload per patch."""
        spool = dc.spool(
            [random_patch.update_attrs(tag="one"), random_patch.update_attrs(tag="two")]
        )

        out = dc.scan_payloads(spool)

        assert [payload.attrs.tag for payload in out] == ["one", "two"]
        assert all(isinstance(payload.coords, BaseCoordManager) for payload in out)

    def test_scan_multi_patch_includes_source_patch_key(self, tmp_path):
        """Multi-patch scan rows should include a stable source patch id."""
        path = tmp_path / "multi_patch.h5"
        spool = dc.examples.get_example_spool("random_das", length=2)
        dc.write(spool, path, "DASDAE", file_version="1")
        out = dc.scan_to_df(path)
        assert "source_patch_key" in out.columns
        assert out["source_patch_key"].astype(bool).all()

    @pytest.mark.parametrize("missing", [np.nan, pd.NA])
    def test_null_source_patch_key_reads_every_patch(self, tmp_path, missing):
        """A null key is a missing key, so it selects nothing out."""
        path = tmp_path / "multi_patch.h5"
        spool = dc.examples.get_example_spool("random_das", length=2)
        dc.write(spool, path, "DASDAE")
        assert len(dc.read(path, source_patch_key=missing)) == 2

    def test_scan_nested_directory(self, nested_directory_with_patches):
        """Ensure scan picks up files in nested directories."""
        out = dc.scan(nested_directory_with_patches)
        assert len(out) == 3

    def test_scan_single_file(self, terra15_v6_path):
        """Ensure scan works on a single file."""
        out = dc.scan(terra15_v6_path)
        assert len(out) == 1

    def test_scan_missing_optional_dependency_raises(self, tmp_path):
        """Scan should raise if optional deps are missing and nothing else loads."""
        path = tmp_path / "missing_optional.opt"
        path.write_text("placeholder")

        msg = "found files that can be read if additional packages"
        with pytest.raises(MissingOptionalDependencyError, match=msg) as exc_info:
            dc.scan(path)
        # The message should say how to install the missing package.
        assert "pip install not_optional_pkg" in str(exc_info.value)

    def test_scan_missing_optional_dependency_warns_with_other_outputs(self, tmp_path):
        """Scan should warn if optional deps are missing but other files load."""
        missing_path = tmp_path / "missing_optional.opt"
        missing_path.write_text("placeholder")
        readable_path = tmp_path / "fallback_scan.h5"
        readable_path.write_text("placeholder")

        msg = "found files that can be read if additional packages"
        with pytest.warns(UserWarning, match=msg):
            out = dc.scan([missing_path, readable_path])

        assert len(out) == 1
        assert out[0].source_format == _ReadOnlySummaryFormatter.name

    def test_scan_dependency_error_warns_and_skips(self, tmp_path):
        """
        A scan-time dependency/compatibility problem warns and keeps scanning.

        Scan is best-effort across many resources, so such problems must
        surface as warnings on the affected file rather than aborting the
        whole scan. (The DASVader legacy file used to exercise this branch,
        but whether it does depends on the installed HDF5 stack.)
        """
        dep_path = tmp_path / "dependency_error.dep"
        dep_path.write_text("placeholder")
        readable_path = tmp_path / "fallback_scan.h5"
        readable_path.write_text("placeholder")

        with pytest.warns(UserWarning, match="simulated stack incompatibility"):
            out = dc.scan([dep_path, readable_path])

        assert len(out) == 1
        assert out[0].source_format == _ReadOnlySummaryFormatter.name

    def test_local_upath_file_interfaces(self, terra15_v6_path):
        """Ensure core file IO accepts local UPath inputs."""
        path = UPath(terra15_v6_path)
        file_format, file_version = dc.get_format(path)
        assert file_format
        assert file_version
        assert len(dc.scan(path)) == 1
        assert len(dc.read(path)) == 1

    def test_updated_after_warns_when_remote_mtime_missing(self, monkeypatch):
        """Timestamp filtering should warn and continue on unsupported backends."""
        fiber_io = _FiberInheritsScan()
        resource = UPath("memory://dascore/fiberio/mtime.txt")
        resource.write_text("x")

        def _stat(self, *args, **kwargs):
            raise OSError("no mtime")

        monkeypatch.setattr(type(resource), "stat", _stat)
        with pytest.warns(UserWarning, match="does not expose reliable mtime"):
            assert len(fiber_io.scan(resource, timestamp=1)) == 1

    def test_local_stat_failure_returns_false(self, monkeypatch, tmp_path):
        """Local stat failures should conservatively skip timestamp-matched scans.

        Remote backends sometimes cannot provide mtimes at all, so DASCore warns
        and continues scanning in that case. For local files, a failed ``stat``
        usually means the path disappeared or became unreadable, so the scan
        skips it instead of treating that as an implicit update.
        """
        fiber_io = _FiberInheritsScan()
        path = tmp_path / "mtime.txt"
        path.write_text("x")
        assert len(fiber_io.scan(path, timestamp=1)) == 1

        def _stat(_self, *args, **kwargs):
            raise OSError("no stat")

        monkeypatch.setattr(Path, "stat", _stat)
        with suppress_warnings(action="always", record=True) as record:
            assert fiber_io.scan(path, timestamp=1) == []
        assert not record


class TestReloadableSourcePath:
    """Tests for reloading source path extraction."""

    def test_io_resource_manager_source(self, tmp_path):
        """IOResourceManager candidates should resolve to their source path."""
        path = tmp_path / "example.txt"
        path.write_text("x")
        manager = IOResourceManager(path)
        out = _get_reloadable_source_path(manager)
        assert isinstance(out, UPath)
        assert out == UPath(path)

    def test_can_raise(self):
        """
        Scan, when called from a FiberIO, should be able to raise if
        type coercion fails.
        """
        fio = _FiberImplementer()
        bad_input = _FiberFormatTestV1()
        with pytest.raises(NotImplementedError):
            fio.scan(bad_input)

    @pytest.mark.parametrize(
        ("behavior", "error"),
        [
            ("os_error", "OSError"),
            ("invalid_file", "InvalidFiberFileError"),
            ("key_error", "KeyError"),
            ("index_error", "IndexError"),
            ("overflow_error", "OverflowError"),
        ],
    )
    def test_bad_checksum(self, tmp_path, behavior, error):
        """A file that fails to scan warns, naming the error, and is skipped #346"""
        _misbehaving_scan_path(tmp_path, behavior)
        dc.write(dc.get_example_patch(), tmp_path / "good.h5", "DASDAE")
        with pytest.warns(UserWarning, match=f"Failed to scan .*{behavior}.*{error}"):
            scan = dc.scan(tmp_path)
        assert len(scan) == 1

    def test_warning_as_error_is_not_swallowed(self, tmp_path):
        """A warning a caller filtered into an error propagates from scan."""
        path = _misbehaving_scan_path(tmp_path, "warning_error")
        with pytest.raises(SnapWarning, match="off the grid"):
            dc.scan(path)

    def test_remote_cache_error_is_not_swallowed(self, tmp_path):
        """Remote cache policy errors during scan should propagate to callers."""
        path = _misbehaving_scan_path(tmp_path, "remote_cache_error")
        with pytest.raises(RemoteCacheError, match="metadata cache blocked"):
            dc.scan(path)

    def test_scan_legacy_patch_attrs_raises(self, tmp_path):
        """FiberIO returning PatchAttrs should now fail loudly."""
        path = _misbehaving_scan_path(tmp_path, "patch_attrs")
        with pytest.raises(TypeError, match="must return PatchMeta"):
            dc.scan(path)

    def test_scan_payloads_legacy_patch_attrs_raises(self, tmp_path):
        """Raw payload scans should reject legacy summary-only results."""
        path = _misbehaving_scan_path(tmp_path, "patch_attrs")
        with pytest.raises(TypeError, match="must return PatchMeta"):
            dc.scan_payloads(path)

    def test_scan_payloads_missing_keys_raises(self, tmp_path):
        """Raw payload scans should validate all required payload keys."""
        path = _misbehaving_scan_path(tmp_path, "missing_keys")
        with pytest.raises(TypeError, match="must return PatchMeta"):
            dc.scan_payloads(path)

    def test_scan_payloads_non_mapping_raises(self, tmp_path):
        """Raw payload scans should reject unsupported result types."""
        path = _misbehaving_scan_path(tmp_path, "non_mapping")
        with pytest.raises(TypeError, match="must return PatchMeta"):
            dc.scan_payloads(path)

    def test_scan_payloads_requires_coord_manager(self, tmp_path):
        """Raw payload scans should reject collapsed coordinate summaries."""
        path = _misbehaving_scan_path(tmp_path, "summary_coords")
        with pytest.raises(TypeError, match="must return PatchMeta"):
            dc.scan_payloads(path)

    def test_scan_payloads_rejects_loaded_patch(self, monkeypatch, terra15_v6_path):
        """Metadata providers must not sneak a loaded array through scanning."""
        fname, ver = dc.get_format(terra15_v6_path)
        fiber_io = FiberIO.manager.get_fiberio(format=fname, version=ver)
        monkeypatch.setattr(
            fiber_io, "get_metadata", lambda *a, **k: [dc.get_example_patch()]
        )
        with pytest.raises(TypeError, match="must return PatchMeta"):
            dc.scan_payloads(terra15_v6_path)

    def test_default_fiberio_scan_uses_reloadable_source_path(self, tmp_path):
        """Default FiberIO.scan should return structured scan payloads."""
        path = tmp_path / "fallback_scan.h5"
        path.write_text("placeholder")
        fio = _ReadOnlySummaryFormatter()

        out = fio.scan(path)

        assert len(out) == 1
        assert isinstance(out[0], dc.PatchMeta)
        assert _names_no_source(out[0])

    def test_default_fiberio_scan_forwards_snap_dims(self, tmp_path):
        """Default scans should forward exact-coordinate mode to read()."""
        path = tmp_path / "fallback_scan.h5"
        path.write_text("placeholder")
        fio = _ReadOnlySummaryFormatter()

        exact = fio.scan(path, snap=False)[0].coords.get_coord("time")
        snapped = fio.scan(path, snap=True)[0].coords.get_coord("time")
        read_exact = fio.get_metadata(path, snap=False)[0].get_coord("time")

        np.testing.assert_array_equal(exact.values, read_exact.values)
        assert not np.array_equal(exact.values, snapped.values)

    def test_default_fiberio_scan_forwards_snap(self, monkeypatch, tmp_path):
        """Default scans should also support a read() snap parameter."""
        path = tmp_path / "fallback_scan.h5"
        path.write_text("placeholder")
        fio = _ReadOnlySummaryFormatter()
        seen = {}

        def read(resource, snap=True):
            seen["snap"] = snap
            return [dc.get_example_patch().drop_data()]

        monkeypatch.setattr(fio, "get_metadata", read)

        fio.scan(path, snap=False)

        assert seen["snap"] is False

    def test_dc_scan_adds_source_metadata_to_raw_fiberio_scan(self, tmp_path):
        """dc.scan should add path/format/version on top of raw formatter scan."""
        path = tmp_path / "fallback_scan.h5"
        path.write_text("placeholder")

        raw = _ReadOnlySummaryFormatter().scan(path)
        assert len(raw) == 1
        assert _names_no_source(raw[0])

        out = dc.scan(path)
        assert len(out) == 1
        assert isinstance(out[0], dc.PatchSummary)
        assert str(out[0].source_path) == str(path)
        assert out[0].source_format == _ReadOnlySummaryFormatter.name
        assert out[0].source_version == _ReadOnlySummaryFormatter.version
        assert "path" not in out[0].attrs.model_dump()
        assert "file_format" not in out[0].attrs.model_dump()
        assert "file_version" not in out[0].attrs.model_dump()

    def test_scan_payloads_adds_provenance_and_forwards_snap(
        self, monkeypatch, tmp_path
    ):
        """Raw public scans should attach provenance and pass snap to FiberIO."""
        path = tmp_path / "fallback_scan.h5"
        path.write_text("placeholder")
        fiber_io = FiberIO.manager.get_fiberio(
            format=_ReadOnlySummaryFormatter.name,
            version=_ReadOnlySummaryFormatter.version,
        )
        original_scan = fiber_io.scan
        seen = {}

        def _scan(resource, snap=True, **kwargs):
            seen["snap"] = snap
            return original_scan(resource, snap=snap, **kwargs)

        monkeypatch.setattr(fiber_io, "scan", _scan)

        out = dc.scan_payloads(path, snap=False)

        assert seen["snap"] is False
        assert len(out) == 1
        assert isinstance(out[0].coords, BaseCoordManager)
        assert str(out[0].summary.source_path) == str(path)
        assert out[0].summary.source_format == fiber_io.name
        assert out[0].summary.source_version == fiber_io.version

    def test_default_fiberio_scan_multi_patch_does_not_set_source_patch_key(
        self, tmp_path, monkeypatch
    ):
        """Default scan should not invent source ids for multi-patch readers."""
        path = tmp_path / "fallback_scan.h5"
        path.write_text("placeholder")
        fio = _ReadOnlySummaryFormatter()

        def read_two_patches(resource: Path, **kwargs) -> dc.BaseSpool:
            patches = [
                dc.get_example_patch().update_attrs(tag="first"),
                dc.get_example_patch().update_attrs(tag="second"),
            ]
            return [p.drop_data() for p in patches]

        monkeypatch.setattr(fio, "get_metadata", read_two_patches)
        out = fio.scan(path)

        assert len(out) == 2
        assert all(_names_no_source(p) for p in out)

    @pytest.mark.concurrency
    def test_keyboard_interrupt(self, monkeypatch):
        """Ensure a keyboard interrupt works when progress bar is going"""

        class Progress(prog.Progress):
            """A dummy class for progress that just raises interrupt."""

            def track(self, *args, **kwargs):
                """Track progress."""
                raise KeyboardInterrupt("test interrupt")

        # Switch off debug to force progress bar, then make contents to scan.
        contents = list(dc.examples.get_example_spool(length=22))

        with config_context(debug=False):
            with pytest.raises(KeyboardInterrupt, match="test interrupt"):
                dc.scan(contents, progress=Progress())


class TestScanToDF:
    """Tests for scanning to dataframes."""

    def test_input_dataframe(self, random_spool):
        """Ensure a dataframe returns a dataframe."""
        df = random_spool.get_contents()
        out = dc.scan_to_df(df)
        assert out is df

    def test_spool_dataframe(self, random_directory_spool):
        """Ensure scan_to_df just gets the dataframe from the spool."""
        expected = random_directory_spool.get_contents()
        out = dc.scan_to_df(random_directory_spool)
        assert out.equals(expected)


class TestCastType:
    """Test suite to ensure types are intelligently cast to type hints."""

    def test_read(self, dummy_text_file):
        """Ensure write casts type."""
        io = _FiberCaster()
        # this passes if it doesnt raise.
        io.read_array(dummy_text_file, {})

    def test_write(self, tmp_path, random_spool):
        """Ensure write casts type."""
        path = tmp_path / "write_fiber_cast.txt"
        io = _FiberCaster()
        # this passes if it doesnt raise.
        io.write(random_spool, path)

    def test_non_standard_name(self, dummy_text_file):
        """Ensure non-standard names still work."""
        io = _FiberCaster()
        io.get_metadata(dummy_text_file)

    def test_unsupported_typehints(self, dummy_text_file):
        """Ensure FiberIO with non-"special" type hints still works."""
        fiberio = _FiberUnsupportedTypeHints()
        out = fiberio.get_metadata(dummy_text_file)
        assert out == Path(dummy_text_file).read_text()

    def test_unsupported_type(self, dummy_text_file):
        """Ensure FiberIO from above works with dascore.read."""
        name = _FiberUnsupportedTypeHints.name
        version = _FiberUnsupportedTypeHints.version
        out = FiberIO.manager.get_fiberio(format=name, version=version).get_metadata(
            dummy_text_file
        )
        assert out == Path(dummy_text_file).read_text()

    def test_handle_closed_when_method_raises(self, dummy_text_file, monkeypatch):
        """A handle opened by the caster must close when the method raises."""

        class _Recorder:
            closed = False

            def close(self):
                self.closed = True

        recorder = _Recorder()
        monkeypatch.setattr(
            "dascore.io.core.get_handle_from_resource",
            lambda resource, required_type: recorder,
        )

        class _Exploder(FiberIO):
            name = "_ExploderIO"
            version = "1"

            def read_array(self, resource: BinaryReader, windows, **kwargs):
                """Fail after coercion to exercise handle cleanup."""
                raise ValueError("mid-read failure")

        with pytest.raises(ValueError, match="mid-read failure"):
            _Exploder().read_array(dummy_text_file, {})
        assert recorder.closed

    def test_handle_aborted_when_write_raises(self, dummy_text_file, monkeypatch):
        """A failed write must discard its handle, not commit a partial file."""

        class _Recorder:
            aborted = False
            closed = False

            def abort(self):
                self.aborted = True

            def close(self):
                self.closed = True

        recorder = _Recorder()
        monkeypatch.setattr(
            "dascore.io.core.get_handle_from_resource",
            lambda resource, required_type: recorder,
        )

        class _BadWriter(FiberIO):
            name = "_BadWriterIO"
            version = "1"

            def write(self, patch, resource: BinaryWriter, **kwargs):
                raise ValueError("mid-write failure")

        with pytest.raises(ValueError, match="mid-write failure"):
            _BadWriter().write(None, dummy_text_file)
        assert recorder.aborted
        assert not recorder.closed


class TestGetSupportedIOTable:
    """A test for creating the supported io table."""

    def test_get_supported_io_table(self):
        """Test the get_supported_io_table function."""
        # call the function to get the result
        result_df = FiberIO.get_supported_io_table()

        # assert that the result is a DataFrame
        assert isinstance(result_df, pd.DataFrame)

        # assert that the length of the DataFrame is not 0
        assert len(result_df) > 0

    def test_only_optional_write_capability_is_reported(self):
        """All readers expose the three hooks; writing remains optional."""
        table = FiberIO.get_supported_io_table()
        assert set(table.columns) == {"name", "version", "write"}
        flags = table.groupby("name")["write"].any()
        assert flags["DASDAE"] and flags["PICKLE"]
        assert not flags["TDMS"]

    def test_combine_versions(self):
        """Combining gives one row per format, versions in numeric order."""
        table = FiberIO.get_supported_io_table()
        combined = FiberIO.get_supported_io_table(combine_versions=True)
        assert list(combined["name"]) == sorted(table["name"].unique())
        rows = combined.set_index("name")
        versions = rows.loc["OPTODAS", "version"].split(", ")
        assert versions == sorted(versions, key=_version_sort_key)
        assert versions.index("9") < versions.index("10")
        assert rows.loc["NETCDF_CF", "write"]
        assert not rows.loc["TDMS", "write"]

    def test_version_sort_key(self):
        """Numeric and textual version parts sort without comparing across."""
        versions = ["1.0rc1", "10", "1.0", "0.100", "9", "0.0"]
        ordered = sorted(versions, key=_version_sort_key)
        assert ordered == ["0.0", "0.100", "1.0", "1.0rc1", "9", "10"]


class TestMissingInstallName:
    """Tests for guessing the package to install from a dependency error."""

    def test_name_sources(self):
        """The name comes from the attr, the module, or the legacy message."""
        errors = [
            MissingOptionalDependencyError("blah", install_name="protobuf"),
            MissingOptionalDependencyError("blah", name="google.protobuf"),
            MissingOptionalDependencyError("protobuf is not installed but..."),
        ]
        assert [_get_missing_install_name(x) for x in errors] == ["protobuf"] * 3

    def test_unidentifiable_package(self):
        """Arbitrary messages should not be mistaken for package names."""
        error = MissingOptionalDependencyError("Optional dependency foo is missing")
        assert _get_missing_install_name(error) == ""
        assert _get_missing_install_name(MissingOptionalDependencyError()) == ""
        # Subclasses which skip the init still have an install name.
        assert MissingOptionalDependencyError.install_name is None

    def test_message_omits_unknown_packages(self):
        """Only identified packages belong in the install command."""
        with pytest.raises(MissingOptionalDependencyError) as exc_info:
            _handle_missing_optionals(0, {"": 2, "segyio": 1, "protobuf": 3})
        msg = str(exc_info.value)
        assert "unknown (2 files)" in msg
        assert "pip install protobuf segyio" in msg
        # Nothing should be recommended when no package was identified.
        with pytest.raises(MissingOptionalDependencyError) as exc_info:
            _handle_missing_optionals(0, {"": 2})
        assert "pip install" not in str(exc_info.value)


class TestCallerCountedMissingOptionals:
    """
    Tests for a scan in parts reporting missing packages once.

    An engine's own interface: an engine which scans a directory in
    batches passes one dict to every batch's scan and reports the totals.
    """

    @pytest.fixture
    def missing_paths(self, tmp_path):
        """Two files a missing optional package keeps unread."""
        paths = [tmp_path / name / "missing_optional.opt" for name in ("a", "b")]
        for path in paths:
            path.parent.mkdir()
            path.write_text("placeholder")
        return paths

    def test_shared_dict_accumulates_silently(self, missing_paths):
        """Scans sharing a dict add up their counts and report nothing."""
        counts = {}
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for path in missing_paths:
                steps = _iter_scan_steps(
                    path, progress=None, missing_optional_deps=counts
                )
                assert not [patch for patch, _ in steps if patch is not None]
        assert counts == {"not_optional_pkg": 2}

    def test_totals_report_as_one_scan(self, missing_paths):
        """Reporting the summed counts once matches one scan of every file."""
        counts = {}
        for path in missing_paths:
            list(_iter_scan_steps(path, progress=None, missing_optional_deps=counts))
        with pytest.raises(MissingOptionalDependencyError) as one_scan:
            dc.scan(missing_paths)
        with pytest.raises(MissingOptionalDependencyError) as batched:
            _handle_missing_optionals(0, counts)
        assert str(batched.value) == str(one_scan.value)
        assert "not_optional_pkg (2 files)" in str(batched.value)

    def test_scan_without_dict_reports(self, missing_paths):
        """Without a dict, each scan reports its own counts at its end."""
        for path in missing_paths:
            with pytest.raises(MissingOptionalDependencyError, match=r"\(1 files\)"):
                list(_iter_scan_steps(path, progress=None))


class TestIOCoreCoverageEdges:
    """Remaining io.core resolution/robustness branches."""

    def test_directory_format_ignores_unknown_format(self, monkeypatch, tmp_path):
        """An unsupported directory is not itself a scan unit."""

        def _raise_unknown_format(_path):
            raise UnknownFiberFormatError

        monkeypatch.setattr("dascore.io.core.get_format", _raise_unknown_format)
        assert not is_directory_format(tmp_path)

    def test_directory_format_propagates_unexpected_error(self, monkeypatch, tmp_path):
        """Unexpected format-detection failures remain visible to callers."""

        def _raise_unexpected_error(_path):
            raise RuntimeError("format detection failed")

        monkeypatch.setattr("dascore.io.core.get_format", _raise_unexpected_error)
        with pytest.raises(RuntimeError, match="format detection failed"):
            is_directory_format(tmp_path)

    def test_numeric_singleton_without_identity_not_trusted(self):
        """A positional ID cannot resolve an anonymous trimmed singleton."""
        spool = dc.spool([dc.get_example_patch()])
        with pytest.raises(PatchAttributeError, match="uniquely resolved"):
            _resolve_read_spool(spool, source_patch_key="1")

    def test_non_unique_patch_resolution_raises(self):
        """An unresolvable source id in a multi-patch read raises clearly."""
        spool = dc.spool([dc.get_example_patch(tag="a"), dc.get_example_patch(tag="b")])
        with pytest.raises(PatchAttributeError, match="uniquely resolved"):
            _select_patch_from_spool(spool, source_patch_key="neither-id-nor-index")

    @pytest.mark.parametrize("source_patch_key", ["", "node-1"])
    def test_empty_read_raises_missing_patch(self, source_patch_key):
        """A read trimmed to nothing raises MissingPatchError, not IndexError.

        MissingPatchError subclasses IndexError so spool iteration can skip
        these (see #583); the guard must fire before any identity matching,
        with or without a requested source id.
        """
        with pytest.raises(MissingPatchError, match="No patch remained"):
            _select_patch_from_spool(dc.spool([]), source_patch_key=source_patch_key)

    def test_single_patch_resolved_by_name(self):
        """A one-patch read resolves when the id matches the patch name."""
        patch = dc.get_example_patch()
        spool = dc.spool([patch])
        resolved = _select_patch_from_spool(
            spool, source_patch_key=str(patch.get_patch_name())
        )
        assert resolved == patch

    def test_corrupt_file_format_detection_is_robust(self, tmp_path):
        """A reader raising during format detection is caught, not propagated."""
        # valid HDF5 magic followed by garbage: an HDF5 reader raises while
        # probing, which format detection must swallow before giving up.
        bad = tmp_path / "bad.h5"
        bad.write_bytes(b"\x89HDF\r\n\x1a\n" + b"\x00" * 256)
        with pytest.raises(UnknownFiberFormatError):
            dc.get_format(bad)


class TestConvertAttrUnits:
    """Readers spend a file's unit declaration at the parse boundary."""

    def test_converts_and_drops_units(self):
        """The companion attr is consumed, the value converted."""
        attrs = {"gauge_length": 100.0, "gauge_length_units": "cm"}
        out = convert_attr_units(attrs, "gauge_length", "m")
        assert out["gauge_length"] == 1.0
        assert "gauge_length_units" not in out

    def test_documented_units(self):
        """A format whose units live in the key name states them itself."""
        attrs = {"pulse_width": 10.0}
        out = convert_attr_units(attrs, "pulse_width", "s", from_units="ns")
        assert out["pulse_width"] == pytest.approx(1e-8)

    def test_declared_units_win(self):
        """A file which states its units is believed over the default."""
        attrs = {"pulse_width": 10.0, "pulse_width_units": "us"}
        out = convert_attr_units(attrs, "pulse_width", "s", from_units="ns")
        assert out["pulse_width"] == pytest.approx(1e-5)

    def test_missing_units_keeps_value(self):
        """With no declaration the format's documented default stands."""
        assert convert_attr_units({"gauge_length": 5.0}, "gauge_length", "m") == {
            "gauge_length": 5.0
        }

    def test_missing_value_is_noop(self):
        """A file which omits the measure gets no measure."""
        assert (
            convert_attr_units({"gauge_length_units": "m"}, "gauge_length", "m") == {}
        )

    @pytest.mark.parametrize(
        "attrs",
        [
            {"gauge_length": 5.0, "gauge_length_units": "not-a-unit"},
            {"gauge_length": 5.0, "gauge_length_units": "s"},
            {"gauge_length": "ten", "gauge_length_units": "m"},
        ],
    )
    def test_unusable_conversion_drops_value(self, attrs):
        """
        A value whose stated units cannot be used has an unknown scale.

        Keeping the number would pass it off as canonical: a gauge length
        of "5 s" would be read downstream as 5 meters. Vendor headers do
        carry junk, so this warns rather than refusing the file.
        """
        with pytest.warns(UserWarning, match="Dropping gauge_length"):
            out = convert_attr_units(attrs, "gauge_length", "m")
        assert "gauge_length" not in out


class TestSummaryRoundTrip:
    """What a summary keeps when it is rebuilt from itself."""

    @pytest.fixture
    def remote_summary(self, random_patch):
        """A summary naming a source on a filesystem which is not local."""
        return random_patch.summary.new(
            source_path=UPath("memory://archive/one.h5"),
            source_format="DASDAE",
            source_version="1",
        )

    def test_a_remote_path_survives(self, remote_summary):
        """
        A remote path does not survive `model_dump` as a path.

        It comes back as its parts, and a summary which cannot read those
        back drops the path -- and then the format and version with it,
        because a summary with nothing to reload from states no reload
        metadata. Every `new` on a remote-backed summary went that way.
        """
        rebuilt = remote_summary.new(attrs=remote_summary.attrs.update(tag="x"))
        assert str(rebuilt.source_path) == "memory://archive/one.h5"
        assert rebuilt.source_format == "DASDAE"
        assert rebuilt.source_version == "1"
        assert rebuilt.attrs.tag == "x"

    @pytest.mark.parametrize("path", ["one.h5", "/tmp/one.h5"])
    def test_a_local_path_survives_too(self, random_patch, path):
        """Local paths dump as themselves; this is the control."""
        summary = random_patch.summary.new(source_path=path, source_format="DASDAE")
        rebuilt = summary.new(dtype="float32")
        assert str(rebuilt.source_path) == str(summary.source_path)
        assert rebuilt.source_format == "DASDAE"

    def test_a_mapping_naming_no_filesystem(self, random_patch):
        """The parts of a local path, which is the form with no protocol."""
        dumped = {"path": "/tmp/one.h5", "protocol": "", "storage_options": {}}
        summary = random_patch.summary.new(
            source_path=dumped, source_format="DASDAE", source_version="1"
        )
        # Compared as paths, not as text: windows spells this one with
        # backslashes, and what matters is that it is the same path.
        assert summary.source_path == UPath("/tmp/one.h5")
        assert summary.source_format == "DASDAE"

    def test_a_mapping_naming_no_such_filesystem(self, random_patch):
        """A protocol nothing implements is not a path either."""
        dumped = {"path": "/one.h5", "protocol": "nosuchfs", "storage_options": {}}
        summary = random_patch.summary.new(source_path=dumped, source_format="DASDAE")
        assert str(summary.source_path) == ""
        assert summary.source_format == ""

    def test_a_mapping_which_is_not_a_path(self, random_patch):
        """Something else shaped like one is not one, and is dropped."""
        summary = random_patch.summary.new(
            source_path={"not": "a path"}, source_format="DASDAE"
        )
        assert str(summary.source_path) == ""
        assert summary.source_format == ""


class TestSourceIds:
    """The id a patch gets from the file it was read out of."""

    @pytest.fixture
    def dasdae_path(self, random_patch, tmp_path):
        """A written file, and the patch which was written to it."""
        path = tmp_path / "one.h5"
        random_patch.io.write(path, "dasdae")
        return path

    @pytest.fixture
    def terra15_path(self):
        """A file written by something other than DASCore."""
        return fetch("terra15_das_1_trimmed.hdf5")

    def test_reading_twice_is_the_same_data(self, terra15_path):
        """Which is the whole point of deriving the id."""
        first = dc.read(terra15_path)[0]
        second = dc.read(terra15_path)[0]
        assert first.attrs.origin_id
        assert first.attrs.origin_id == second.attrs.origin_id

    def test_the_id_names_the_source(self, terra15_path):
        """Every field the index keeps, and nothing else."""
        patch = dc.read(terra15_path)[0]
        stat = Path(terra15_path).stat()
        fmt, version = dc.get_format(terra15_path)
        expected = origin_id_for(
            ArraySource(
                path=str(terra15_path),
                format=fmt,
                version=version,
                key=patch.summary.source_patch_key,
            ),
            stat.st_size,
            stat.st_mtime_ns,
            ordinal=0,
        )
        assert patch.attrs.origin_id == expected

    def test_a_rewritten_file_is_new_data(self, terra15_path, tmp_path):
        """Data written over a path does not inherit the id it replaced."""
        path = tmp_path / "rewritten.hdf5"
        shutil.copy(terra15_path, path)
        before = dc.read(path)[0].attrs.origin_id
        stat = path.stat()
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
        assert dc.read(path)[0].attrs.origin_id != before

    def test_a_stored_id_beats_a_derived_one(self, dasdae_path, tmp_path):
        """A DASDAE file carries its ids, so they survive being moved."""
        patch = dc.read(dasdae_path)[0]
        moved = tmp_path / "moved.h5"
        patch.io.write(moved, "dasdae")
        assert dc.read(moved)[0].attrs.origin_id == patch.attrs.origin_id

    @pytest.mark.parametrize("nameless", [False, True])
    @pytest.mark.parametrize("disabled", [False, True])
    def test_marker_removed_without_source_ids(self, dasdae_path, nameless, disabled):
        """Internal stored-ID markers never leak from pathless or IDs-off reads."""
        resource = (
            io.BytesIO(Path(dasdae_path).read_bytes()) if nameless else dasdae_path
        )
        mode = "disabled" if disabled else "ids"
        with config_context(patch_provenance=mode):
            patch = dc.read(resource, *dc.get_format(dasdae_path))[0]
        assert STORED_ORIGIN_ID not in dict(patch.attrs)

    def test_the_marker_does_not_survive(self, dasdae_path):
        """The stored id is consumed, not left lying on the attrs."""
        patch = dc.read(dasdae_path)[0]
        assert STORED_ORIGIN_ID not in dict(patch.attrs)

    def test_an_open_file_is_the_file_it_was_opened_on(self, terra15_path):
        """Reading by handle is reading the same data as reading by name."""
        name, version = dc.get_format(terra15_path)
        by_name = dc.read(terra15_path)[0]
        with Path(terra15_path).open("rb") as fid:
            by_handle = dc.read(fid, name, version)[0]
        assert by_handle.attrs.origin_id == by_name.attrs.origin_id

    def test_a_manager_names_what_it_was_built_around(self, terra15_path):
        """A manager is a way of holding a source, not a source of its own."""
        by_name = dc.read(terra15_path)[0]
        with IOResourceManager(terra15_path) as man:
            assert dc.read(man)[0].attrs.origin_id == by_name.attrs.origin_id

    def test_a_source_with_no_path_keeps_its_own_id(self, terra15_path):
        """Two streams must not derive one id out of having no path."""
        name, version = dc.get_format(terra15_path)
        data = Path(terra15_path).read_bytes()
        streams = (io.BytesIO(data), io.BytesIO(data))
        ids = {dc.read(x, name, version)[0].attrs.origin_id for x in streams}
        assert all(ids) and len(ids) == 2

    def test_a_key_naming_several_patches_names_none(self, idless_multi_patch):
        """Or every patch asked for at once would answer to one id."""
        spool = dc.read(idless_multi_patch)
        keys = [x.summary.source_patch_key for x in spool]
        ids = {
            x.attrs.origin_id
            for x in dc.read(idless_multi_patch, source_patch_key=keys)
        }
        assert len(ids) == len(keys)

    def test_the_readers_spelling_of_its_format(self, terra15_path):
        """Two spellings resolve to one reader, so they name one datum."""
        name, version = dc.get_format(terra15_path)
        spelled = dc.read(terra15_path, name.lower(), version)[0]
        assert spelled.attrs.origin_id == dc.read(terra15_path)[0].attrs.origin_id

    def test_the_index_is_not_part_of_a_directory(self, tmp_path):
        """A hidden member is part of a directory; its DASCore index is not."""
        (tmp_path / "member.h5").write_bytes(b"data")
        before = _source_stats(tmp_path)
        (tmp_path / ".dascore_index.sqlite3-journal").write_bytes(b"index")
        assert _source_stats(tmp_path) == before
        (tmp_path / ".zattrs").write_bytes(b"{}")
        assert _source_stats(tmp_path) != before

    def test_one_file_spelled_two_ways(self, terra15_path, monkeypatch):
        """
        A relative and an absolute spelling name one datum.

        The relative one is made by moving to the file's own directory:
        `relpath` refuses to answer across windows drives, and where the
        test data is cached is not this test's business.
        """
        absolute = dc.read(terra15_path)[0].attrs.origin_id
        monkeypatch.chdir(Path(terra15_path).parent)
        assert dc.read(Path(terra15_path).name)[0].attrs.origin_id == absolute

    def test_a_path_which_cannot_be_canonicalized(self, monkeypatch):
        """
        A spelling nothing can resolve is still the spelling given.

        Forced rather than found: which strings a filesystem refuses is
        the filesystem's business, and differs by platform and python.
        """

        def _refuse(_):
            raise OSError("no")

        monkeypatch.setattr(io_core, "coerce_to_local_path", _refuse)
        assert _canonical_path("one.h5") == "one.h5"

    def test_scanning_with_the_ids_disabled(self, terra15_path):
        """The config which turns the ids off turns scanning off too."""
        with config_context(patch_provenance="disabled"):
            assert dc.scan(terra15_path)[0].attrs.origin_id == ""

    def test_a_source_which_will_not_answer(self):
        """Nothing said is better than fields which pretend to be equal."""
        assert _source_stats(Path("no/such/file.h5")) == (None, None)

    def test_a_stat_which_counts_in_seconds(self):
        """Not every filesystem answers in nanoseconds."""

        class _Stat:
            st_size = 12
            st_mtime = 1.5

        assert _size_and_mtime(_Stat()) == (12, 1_500_000_000)

    def test_a_directory_format_covers_its_members(self, tmp_path):
        """A member rewritten in place is not the data which was there."""
        directory = fetch("dispersion_event.h5").parent
        stats = _source_stats(directory)
        assert all(x is not None for x in stats)
        # The directory's own stat says nothing about a rewritten member.
        assert stats != _size_and_mtime(Path(directory).stat())

    @pytest.fixture
    def idless_multi_patch(self, tmp_path):
        """
        A multi-patch file whose patches carry no ids of their own.

        Built with the ids turned off, which is what a file written
        before they existed holds, so the reader has to derive them.
        """
        path = tmp_path / "multi.h5"
        with config_context(patch_provenance="disabled"):
            first = dc.get_example_patch().update_attrs(tag="first")
            second = dc.get_example_patch().update_attrs(tag="second")
            assert not first.attrs.origin_id
            dc.write(dc.spool([first, second]), path, "dasdae")
        return path

    def test_each_patch_of_a_file_is_its_own_data(self, idless_multi_patch):
        """Or every patch of a file would answer to one id."""
        ids = {patch.attrs.origin_id for patch in dc.read(idless_multi_patch)}
        assert len(ids) == 2

    def test_one_patch_read_by_key(self, idless_multi_patch):
        """Asking for one patch gives the id reading them all would."""
        spool = dc.read(idless_multi_patch)
        wanted = spool[1]
        key = wanted.summary.source_patch_key
        alone = dc.read(idless_multi_patch, source_patch_key=key)[0]
        assert alone.attrs.origin_id == wanted.attrs.origin_id

    def test_disabled_mints_nothing(self, terra15_path):
        """The config which turns the ids off turns this off too."""
        with config_context(patch_provenance="disabled"):
            assert dc.read(terra15_path)[0].attrs.origin_id == ""


class TestReadStampsSelectedPatches:
    """Reading some patches of a resource derives ids for those patches only."""

    @pytest.fixture(params=[(1, ""), (5, ""), (5, "keyed")], ids=str)
    def many_patch_path(self, request, tmp_path):
        """A file of keyless, or natively keyed, patches."""
        count, keyed = request.param
        path = tmp_path / "file.manypatch"
        path.write_text(f"{count} {keyed}")
        return path

    @staticmethod
    def _ids_by_key(patches):
        """Map each patch's source key to its ids, tag and array value."""
        return {
            patch.summary.source_patch_key: (
                patch.attrs.origin_id,
                patch.attrs.data_id,
                patch.attrs.tag,
                float(patch.data.flat[0]),
            )
            for patch in patches
        }

    def test_key_read_matches_whole_read(self, many_patch_path):
        """Each patch read alone is the patch a whole read returned."""
        whole = self._ids_by_key(dc.read(many_patch_path))
        assert all(value[0] and value[1] for value in whole.values())
        assert len({value[0] for value in whole.values()}) == len(whole)
        for key, expected in whole.items():
            alone = dc.read(many_patch_path, source_patch_key=key or "0")
            assert self._ids_by_key(alone) == {key: expected}

    def test_indexed_spool_matches_whole_read(self, many_patch_path):
        """Patches resolved one at a time through an index keep their ids."""
        whole = self._ids_by_key(dc.read(many_patch_path))
        spool = dc.spool(many_patch_path.parent).update()
        assert self._ids_by_key(spool[i] for i in range(len(spool))) == whole

    def test_only_returned_patches_are_checked(self, tmp_path, monkeypatch):
        """A keyed read validates and derives ids for its patches alone, in order."""
        path = tmp_path / "large.manypatch"
        path.write_text("100")
        ordinals, checked, snapped = [], [], []

        def derive(*args, **kwargs):
            ordinals.append(kwargs["ordinal"])
            return origin_id_for(*args, **kwargs)

        def validate(patch):
            checked.append(patch.attrs.tag)
            return _validate_metadata(patch)

        monkeypatch.setattr("dascore.io.core.origin_id_for", derive)

        def check_snap(patches, *args):
            snapped.extend(x.attrs.tag for x in patches)
            return _check_snap_names(patches, *args)

        monkeypatch.setattr("dascore.io.core._validate_metadata", validate)
        monkeypatch.setattr("dascore.io.core._check_snap_names", check_snap)
        out = dc.read(path, source_patch_key=["7", "99"])
        assert ordinals == [7, 99]
        assert checked == snapped == ["7", "99"]
        assert [x.summary.source_patch_key for x in out] == ["7", "99"]

    def test_yielded_metadata(self, tmp_path, monkeypatch):
        """Metadata a reader yields, rather than lists, still reads by key."""
        path = tmp_path / "large.manypatch"
        path.write_text("3")
        monkeypatch.setattr(FiberIO, "manager", _installed(monkeypatch))

        class _YieldsMetadata(_ManyPatchIO):
            name = "_yields_metadata"

            def get_metadata(self, resource: Path, **kwargs):
                yield from super().get_metadata(resource, **kwargs)

        assert dc.read(path, source_patch_key="2")[0].data.flat[0] == 2

    def test_direct_read_keeps_positional_key(self, tmp_path):
        """A reader called directly names a lone result by its file position."""
        path = tmp_path / "large.manypatch"
        path.write_text("3")
        patch = _ManyPatchIO().read(path, source_patch_key="2")[0]
        assert patch.summary.source_patch_key == "2"
        assert patch.data.flat[0] == 2


class TestFiberIOReadArray:
    """Tests for the read_array data-only contract and its default."""

    @pytest.fixture(scope="class")
    def single_patch_path(self, tmp_path_factory):
        """One patch written to a DASDAE file."""
        path = tmp_path_factory.mktemp("read_array") / "single.h5"
        dc.write(dc.get_example_patch(), path, "dasdae")
        return path

    @pytest.fixture(scope="class")
    def multi_patch_path(self, tmp_path_factory):
        """Two patches with distinct data written to one DASDAE file."""
        path = tmp_path_factory.mktemp("read_array") / "multi.h5"
        spool = dc.examples.get_example_spool("random_das", length=2)
        # distinct arrays, or a wrong-patch resolution could pass parity
        patches = [patch.new(data=patch.data + num) for num, patch in enumerate(spool)]
        assert not np.array_equal(patches[0].data, patches[1].data)
        dc.write(dc.spool(patches), path, "dasdae")
        return path

    @pytest.fixture(scope="class")
    def dasdae_io(self, single_patch_path):
        """The FiberIO which read the file, resolved exactly."""
        fmt, version = dc.get_format(single_patch_path)
        return FiberIO.manager.get_fiberio(format=fmt, version=version)

    def test_default_matches_read_then_select(self, dasdae_io, single_patch_path):
        """Windows are half-open python indices: plain numpy slicing.

        DASDAE overrides read_array, so these tests call the base body
        unbound to pin the default rather than the override.
        """
        patch = dc.read(single_patch_path)[0]
        assert patch.dims == ("distance", "time")
        out = dasdae_io.read_array(single_patch_path, ((2, 9), (5, 50)))
        expected = patch.data[2:9, 5:50]
        assert np.array_equal(out, expected)
        # untransposed and uncast: the file's own order and dtype
        assert out.dtype == patch.data.dtype

    def test_absent_axes_load_whole(self, dasdae_io, single_patch_path):
        """An axis left out of windows, or given None, comes back whole."""
        patch = dc.read(single_patch_path)[0]
        out = dasdae_io.read_array(single_patch_path, ((0, 10),))
        assert np.array_equal(out, patch.data[:10])
        leading = dasdae_io.read_array(single_patch_path, (None, (0, 10)))
        assert np.array_equal(leading, patch.data[:, :10])
        whole = dasdae_io.read_array(single_patch_path, ())
        assert np.array_equal(whole, patch.data)

    def test_multi_patch_selects_keyed_patch(self, dasdae_io, multi_patch_path):
        """The key names which patch of the file the windows index."""
        for payload in dc.scan(multi_patch_path):
            key = payload.source_patch_key
            wanted = dc.read(multi_patch_path, source_patch_key=key)[0]
            out = dasdae_io.read_array(multi_patch_path, (None, (3, 17)), key=key)
            expected = wanted.select(time=(3, 17), samples=True).data
            assert np.array_equal(out, expected)

    def test_multi_patch_without_key_raises(self, dasdae_io, multi_patch_path):
        """Windows on an ambiguous grid never guess a patch."""
        with pytest.raises(PatchAttributeError, match="several patches"):
            dasdae_io.read_array(multi_patch_path, (None, (0, 5)))

    def test_override_resource_coercion(self, single_patch_path):
        """An override's resource annotation is honored like read's.

        The type-casting layer promises FiberIO authors that a method's
        resource parameter arrives as the annotated handle type; that
        must hold for read_array or an override written like a read
        method fails on the raw path it is handed.
        """
        seen = {}

        class ReadArrayCastFormat(FiberIO):
            name = "_test_read_array_cast"
            version = "1"

            def read_array(self, resource: BinaryReader, windows, **kwargs):
                seen["resource"] = resource
                return np.zeros(2)

        fiber_io = ReadArrayCastFormat()
        out = fiber_io.read_array(single_patch_path, ())
        assert np.array_equal(out, np.zeros(2))
        assert hasattr(seen["resource"], "read")  # a handle, not a path

    def test_missing_array_hook_raises(self):
        """A reader must implement array loading; no read fallback exists."""

        class PlainFormat(FiberIO):
            name = "_test_plain_read_array"
            version = "1"

        with pytest.raises(NotImplementedError):
            PlainFormat().read_array("unused", ())


class TestReadArrayFunction:
    """Tests for the format-independent half of `dc.read_array`."""

    @pytest.fixture(scope="class")
    def patch(self):
        """A non-square patch, so an axis mix-up cannot pass unnoticed."""
        return dc.get_example_patch("random_das", shape=(11, 7))

    @pytest.fixture(scope="class")
    def path(self, tmp_path_factory, patch):
        """The patch written to a DASDAE file."""
        path = tmp_path_factory.mktemp("read_array_function") / "one.h5"
        dc.write(patch, path, "dasdae")
        return path

    def test_stride_lands_on_its_own_axis(self, path, patch):
        """Each axis is strided by the step its own window asked for."""
        out = dc.read_array(path, (slice(None, None, 3), slice(None, None, 2)))
        assert np.array_equal(out, patch.data[::3, ::2])
        one = dc.read_array(path, (None, slice(1, 7, 2)))
        assert np.array_equal(one, patch.data[:, 1:7:2])

    def test_backwards_step_raises(self, path):
        """A window is read forwards; a negative step is refused."""
        with pytest.raises(ParameterError, match="steps backwards"):
            dc.read_array(path, (slice(None, None, -1),))

    @pytest.mark.parametrize(
        "windows",
        [(0, 10), 5, (None, 10), ..., ((0, 5, 1),), np.array([0, 10])],
    )
    def test_window_spelling_refused(self, path, windows):
        """A bare integer, or anything but a window, is never guessed at."""
        with pytest.raises(ParameterError):
            dc.read_array(path, windows)

    @pytest.mark.parametrize(
        "windows,index",
        [
            (((0, 10),), np.s_[0:10]),
            ([(0, 10)], np.s_[0:10]),
            ((None, (2, 7)), np.s_[:, 2:7]),
            ((slice(1, 9), None), np.s_[1:9]),
            (((np.int64(1), np.int64(9)),), np.s_[1:9]),
        ],
    )
    def test_window_spelling_accepted(self, path, patch, windows, index):
        """Every accepted spelling indexes as numpy does, by either route."""
        expected = patch.data[index]
        assert np.array_equal(dc.read_array(path, windows), expected)
        # the reader's own hook must read the same spelling the same way
        assert np.array_equal(DASDAEV1().read_array(path, windows), expected)

    def test_bare_slice_windows_the_first_axis(self, path, patch):
        """The one convenience, and it belongs to the function alone."""
        assert np.array_equal(dc.read_array(path, slice(0, 10)), patch.data[0:10])
        with pytest.raises(ParameterError):
            DASDAEV1().read_array(path, slice(0, 10))

    def test_missing_path_key_raises(self, path):
        """An absolute path naming no dataset is refused, not ignored."""
        with pytest.raises(PatchAttributeError, match="names no stored array"):
            dc.read_array(path, key="/waveforms/nope/data")

    def test_group_path_key_raises(self, path):
        """An absolute path naming a group holds no array."""
        with pytest.raises(PatchAttributeError, match="names no stored array"):
            dc.read_array(path, key="/waveforms")


class TestH5ArrayMixin:
    """Tests for the shared single-patch HDF5 array reader."""

    @pytest.fixture(scope="class")
    def array(self):
        """The values the mixin reader's file stores."""
        return np.arange(77, dtype=np.float64).reshape(11, 7)

    @pytest.fixture(scope="class")
    def path(self, tmp_path_factory, array):
        """A file with two datasets, so only the named one can pass."""
        path = tmp_path_factory.mktemp("h5_array_mixin") / "mixin.h5"
        with h5py.File(path, "w") as h5:
            h5.create_dataset("group/data", data=array)
            h5.create_dataset("group/other", data=-array)
        return path

    @pytest.fixture(scope="class")
    def mixin_io(self, array):
        """A reader which takes its array loading from the mixin."""

        class MixinFormat(H5ArrayMixin, FiberIO):
            name = "_test_h5_array_mixin"
            version = "1"

            def get_metadata(self, resource: H5Reader, *, snap=True):
                data = resource["group/data"]
                coords = {
                    "distance": np.arange(array.shape[0]),
                    "time": np.arange(array.shape[1]),
                }
                return [
                    dc.PatchMeta(
                        coords=coords,
                        dims=("distance", "time"),
                        dtype=data.dtype,
                        source=ArraySource(key=data.name),
                    )
                ]

        return MixinFormat()

    def test_key_names_the_dataset(self, mixin_io, path, array):
        """The key picks which dataset the windows index, not the metadata."""
        out = mixin_io.read_array(path, ((1, 9),), key="/group/other")
        assert np.array_equal(out, -array[1:9])

    def test_keyless_uses_the_metadata_key(self, mixin_io, path, array):
        """Without a key the metadata's own source key is read."""
        out = mixin_io.read_array(path, ((1, 9),))
        assert np.array_equal(out, array[1:9])

    def test_wrong_key_raises(self, mixin_io, path):
        """A key naming nothing in the file is h5py's to refuse."""
        with pytest.raises(KeyError):
            mixin_io.read_array(path, (), key="/group/nope")


class TestOpenArrayReader:
    """One loading context reads many sources of one resource."""

    @pytest.fixture
    def array(self):
        """The values the file stores."""
        return np.arange(24, dtype=np.float64).reshape(6, 4)

    @pytest.fixture
    def source(self, tmp_path, array):
        """A source of the logical array of a small file."""
        path = tmp_path / "scaled.h5"
        with h5py.File(path, "w") as h5:
            h5["raw"] = array
        source = ArraySource(path=str(path), format=_ScaledH5.name, version="1")
        return source.describe(array.shape, array.dtype)

    def test_stored_and_decoded_keys(self, source, array):
        """An absolute path gives stored values; any other key is decoded."""
        raw = replace(source, key="/raw")
        with io_core._open_array_reader(source) as load:
            decoded, stored, again = load(source[1:3]), load(raw[1:3]), load(source[4:])
        assert np.array_equal(decoded, 2 * array[1:3])
        assert np.array_equal(stored, array[1:3])
        assert np.array_equal(again, 2 * array[4:])

    def test_one_reader_per_key(self, source, monkeypatch):
        """
        A key is prepared once, however many windows read it.

        A performance guard at the loading context; preparing twice reads
        the same values, so only the hook's calls show it.
        """
        prepared = []
        original = FiberIO._prepare_array_reader

        def counted(self, resource, *, key=""):
            prepared.append(key)
            return original(self, resource, key=key)

        monkeypatch.setattr(FiberIO, "_prepare_array_reader", counted)
        with io_core._open_array_reader(source) as load:
            for start in range(5):
                load(source[start : start + 1])
            load(replace(source, key="other"))
        assert prepared == ["", "other"]

    def test_missing_stored_key_raises(self, source):
        """An absolute path naming nothing is refused, as dc.read_array does."""
        with pytest.raises(PatchAttributeError, match="names no stored array"):
            replace(source, key="/nope").load()

    def test_stale_shape_raises(self, source, array):
        """A source which no longer describes the file is refused."""
        stale = source.describe((6, 5), array.dtype)
        with pytest.raises(InvalidFiberIOError, match="may have changed"):
            stale.load()


class TestWindowsToSlices:
    """Tests for turning read_array windows into per-axis slices."""

    def test_absent_axis_is_whole(self):
        """An axis left out, or given None, spans its whole length."""
        assert windows_to_slices(((2, 5),), (7, 9)) == (slice(2, 5), slice(0, 9))
        assert windows_to_slices((None, (2, 5)), (7, 9)) == (slice(0, 7), slice(2, 5))

    def test_open_negative_and_overlong_bounds_resolve(self):
        """None, ..., negative, and past-the-end bounds resolve like numpy."""
        out = windows_to_slices(((..., 3), (-2, 50)), (9, 7))
        assert out == (slice(0, 3), slice(5, 7))
        assert windows_to_slices(((4, None),), (9,)) == (slice(4, 9),)
        assert windows_to_slices(((2, 50),), (9,)) == (slice(2, 9),)

    def test_empty_window_stays_empty(self):
        """A reversed window is empty, never negative-length."""
        assert windows_to_slices(((6, 2),), (9,)) == (slice(6, 6),)

    def test_more_windows_than_axes_raises(self):
        """A window past the last axis has nothing to index."""
        with pytest.raises(ParameterError, match="one positional range per axis"):
            windows_to_slices(((0, 1), (0, 1)), (9,))

    def test_mapping_raises(self):
        """Windows are positional; dimension names live above this layer."""
        with pytest.raises(ParameterError, match="one positional window per axis"):
            windows_to_slices({"time": (0, 1)}, (9,))

    def test_non_integer_bounds_raise(self):
        """Bounds are sample indices, never values."""
        with pytest.raises(ParameterError, match="sample indices"):
            windows_to_slices(((1.5, 3),), (9,))


class TestSliceDataset:
    """Tests for reading the windows of a stored array."""

    @pytest.fixture
    def dataset(self, tmp_path):
        """A 2-D HDF5 dataset of known values."""
        path = tmp_path / "array.h5"
        with h5py.File(path, "w") as h5:
            h5.create_dataset("data", data=np.arange(60).reshape(10, 6))
        with h5py.File(path, "r") as h5:
            yield h5["data"]

    def test_windows_read_in_the_file(self, dataset):
        """Only the window's values come back, in the dataset's order."""
        out = slice_dataset(dataset, ((2, 5),))
        assert np.array_equal(out, dataset[2:5, :])

    def test_shape_caps_a_shorter_grid(self, dataset):
        """A grid shorter than the stored array never reads past its end."""
        short = (4, 6)
        whole = slice_dataset(dataset, (), short)
        assert np.array_equal(whole, dataset[:4, :])
        # a window past the shortened grid clips to it, not to the file
        tail = slice_dataset(dataset, ((2, 50),), short)
        assert np.array_equal(tail, dataset[2:4, :])


class TestResolveKeyedSource:
    """Tests for resolving which source a key names."""

    def test_mapping_resolves_by_key(self):
        """A mapping is read as it is; a lone source needs no key."""
        assert resolve_keyed_source({"a": 1, "b": 2}, "b") == 2
        assert resolve_keyed_source({"a": 1}, "") == 1

    def test_pairs_resolve_by_key(self):
        """Pairs resolve like a mapping when the names are distinct."""
        assert resolve_keyed_source([("a", 1), ("b", 2)], "b") == 2
        assert resolve_keyed_source([("a", 1)], "") == 1

    def test_empty_is_missing(self):
        """Nothing to resolve is missing data, not a bad key."""
        for empty in ({}, []):
            with pytest.raises(MissingPatchError, match="No patches"):
                resolve_keyed_source(empty, "a")

    def test_unknown_key(self):
        """A key naming nothing is refused either way."""
        for sources in ({"a": 1}, [("a", 1)]):
            with pytest.raises(PatchAttributeError, match="No patch named"):
                resolve_keyed_source(sources, "b")

    def test_keyless_ambiguous(self):
        """Several sources and no key cannot be resolved."""
        for sources in ({"a": 1, "b": 2}, [("a", 1), ("b", 2)]):
            with pytest.raises(PatchAttributeError, match="pass an explicit key"):
                resolve_keyed_source(sources, "")

    def test_repeated_name_in_pairs(self):
        """A resource naming one key twice is ambiguous, never the last one."""
        with pytest.raises(PatchAttributeError, match="more than once"):
            resolve_keyed_source([("a", 1), ("a", 2)], "a")


class TestStepFromRate:
    """Readers turn a stated rate or interval into an exact step when they can."""

    def test_exact_rates(self):
        """Simple rates give exact steps."""
        assert step_from_rate(1024.0) == Fraction(1, 1024)
        assert step_from_rate(3000) == Fraction(1, 3000)
        assert step_from_rate(1000.0) == Fraction(1, 1000)

    def test_inexact_rate_keeps_nanoseconds(self):
        """An arbitrary rate keeps the rounded nanosecond step."""
        rate = 1234.56789012345
        out = step_from_rate(rate)
        assert isinstance(out, np.timedelta64)
        assert out == dc.to_timedelta64(1 / rate)

    def test_float32_rate(self):
        """A float32 rate recovers only what it holds exactly."""
        assert step_from_rate(np.float32(1024.0)) == Fraction(1, 1024)
        assert step_from_rate(np.float32(62.5)) == Fraction(2, 125)
        # A float32 999.9 is 999.9000244; nothing is claimed for it.
        assert isinstance(step_from_rate(np.float32(999.9)), np.timedelta64)
        assert step_from_rate(999.9) == Fraction(10, 9999)

    def test_nonpositive_falls_back(self):
        """A non-positive rate is not a grid."""
        assert isinstance(step_from_rate(-100.0), np.timedelta64)

    def test_coordinate_from_step(self):
        """The step feeds straight into get_coord."""
        t0 = np.datetime64("2020-01-01T00:00:00", "ns")
        coord = get_coord(start=t0, step=step_from_rate(1024.0), shape=(1024,))
        assert coord.step_exact == Fraction(1, 1024)
        assert coord.min() + coord.coord_range() == t0 + np.timedelta64(1, "s")

    def test_exact_intervals(self):
        """Simple intervals, as doubles or exact float32s, give exact steps."""
        assert step_from_interval(1 / 1024) == Fraction(1, 1024)
        assert step_from_interval(np.float32(1 / 1024)) == Fraction(1, 1024)
        assert step_from_interval(1 / 3000) == Fraction(1, 3000)
        assert step_from_interval(0.001) == Fraction(1, 1000)

    def test_inexact_interval_keeps_nanoseconds(self):
        """An interval already cut to nanoseconds claims nothing more."""
        for value in (0.000976562, np.float32(0.001), np.float32(1 / 3000)):
            out = step_from_interval(value)
            assert isinstance(out, np.timedelta64)
            assert out == dc.to_timedelta64(float(value))

    def test_nonpositive_interval_falls_back(self):
        """A non-positive interval is not a grid."""
        assert isinstance(step_from_interval(-0.001), np.timedelta64)


class TestOffsetReads:
    """A dataset reader's plain arrays load from their offsets alone."""

    @pytest.mark.parametrize(
        "name", ["ap_sensing_1.hdf5", "gdr_1.h5", "ai4eps_1.h5", "neubrex_das_1.h5"]
    )
    def test_mixin_readers(self, name, stored_reads):
        """
        Readers describing their arrays by dataset load them from offsets.

        An engine test: the source a patch's array loads from is the subject,
        and nothing public hands it out.
        """
        patch = dc.read(fetch(name))[0]
        source = patch._source
        assert source.offsets
        np.testing.assert_array_equal(source[2:9].load(), patch.data[2:9])
        assert not stored_reads

    def test_explicit_path_uses_reader(self, stored_reads):
        """
        A resource opened from a given path is read by its reader.

        An engine test of the loading context, given the source a patch's
        array loads from, which nothing public hands out.
        """
        path = fetch("gdr_1.h5")
        patch = dc.read(path)[0]
        with io_core._open_array_reader(patch._source, path=path) as load:
            np.testing.assert_array_equal(load(patch._source), patch.data)
        assert len(stored_reads) == 1

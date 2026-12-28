"""Tests for spool function."""

from __future__ import annotations

import copy
import functools
import pickle
import re
import shutil
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from unittest import mock

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from pandas.errors import PerformanceWarning

import dascore as dc
import dascore.core.spool as spool_module
from dascore._lazy.recipe import Recipe
from dascore.config import config_context
from dascore.core.coords import get_coord
from dascore.core.spool import BaseSpool, Spool, _bytes_to_load
from dascore.examples import ricker_moveout
from dascore.exceptions import (
    CoordError,
    CoordMergeError,
    IncompatiblePatchError,
    InsufficientMemoryError,
    InvalidSpoolError,
    InvalidSpoolQueryError,
    MissingOptionalDependencyError,
    ParameterError,
    ScanError,
    UnknownExampleError,
    UnknownFiberFormatError,
)
from dascore.io._index.catalog import PatchCatalog
from dascore.proc.basic import Abs
from dascore.utils.downloader import fetch
from dascore.utils.misc import suppress_warnings
from dascore.utils.patch_assembly import _estimate_merge_samples, _get_varying_dim
from dascore.utils.time import to_datetime64, to_timedelta64
from dascore.warnings import DASCoreWarning


def _gigo(garbage):
    """Dummy func which can be serialized."""
    return garbage


class _CallableObject:
    """A callable object, which has no `__name__`."""

    def __call__(self, patch):
        return patch


class _SerialClient:
    """Serial client for testing mapping logic."""

    def map(self, func, iterable_thing, **kwargs):
        for thing in iterable_thing:
            yield func(thing, **kwargs)


@pytest.fixture(scope="session")
def random_spool_len_10():
    """Return a spool of length 10."""
    return dc.examples.get_example_spool(length=10)


class TestMovedAttrQueryHint:
    """Selecting on a 0.1.x attr that moved into acquisition_key says so."""

    def test_station_points_to_acquisition_key(self, random_spool):
        """The error names acquisition_key for station, network, instrument_id."""
        for name in ("station", "network", "instrument_id"):
            with pytest.raises(InvalidSpoolQueryError, match="acquisition_key"):
                random_spool.select(**{name: "x"})

    def test_other_unknown_names_get_no_hint(self, random_spool):
        """An unrelated unknown name keeps the plain message."""
        with pytest.raises(InvalidSpoolQueryError) as info:
            random_spool.select(nonsense="x")
        assert "acquisition_key" not in str(info.value)


class TestSpoolBasics:
    """Tests for the basics of the spool."""

    def test_not_default_str(self, random_spool):
        """Ensure the default str is not used on the spool."""
        out = str(random_spool)
        assert "object at" not in out

    def test_spool_from_empty_sequence(self):
        """Ensure a spool can be created from empty list."""
        out = dc.spool([])
        assert isinstance(out, BaseSpool)
        assert len(out) == 0

    def test_updated_spool_eq(self, random_spool):
        """Ensure updating the spool doesn't change equality."""
        assert random_spool == random_spool.update()

    def test_spool_with_empty_patch_str(self):
        """A spool with an empty patch should have a str."""
        spool = dc.spool(dc.Patch())
        spool_str = str(spool)
        assert "Spool" in spool_str

    def test_invalid_input_raises(self):
        """A non-patch, non-spool input raises a clear error."""
        with pytest.raises(InvalidSpoolError, match="accepts a Patch"):
            Spool(42)

    def test_uninitialized_subclass_raises(self, random_spool):
        """A subclass which skips Spool.__init__ is refused, not copied."""

        class SubSpool(Spool):
            """A subclass which never builds a catalog."""

            def __init__(self, patches):
                pass

        with pytest.raises(InvalidSpoolError, match="has no catalog"):
            Spool(SubSpool(random_spool))


class TestLiveSpoolLazy:
    """
    Tests for lazy behavior of in-memory spools.

    Spools created directly from patches shouldn't build their managing
    dataframes until an operation requires them.
    """

    @pytest.fixture()
    def patch_list(self):
        """Get a list of contiguous patches."""
        return list(dc.examples.get_example_spool(length=3))

    def test_simple_access_builds_no_dataframes(self, patch_list):
        """
        len, integer access, and iteration should not build dataframes.

        A performance guard (rule C): nothing public tells whether the
        catalog has built its index backend, so that is read.
        """
        spool = dc.spool(patch_list)
        assert len(spool) == len(patch_list)
        assert spool[0] == patch_list[0]
        assert spool[-1] == patch_list[-1]
        assert list(spool) == patch_list
        assert spool._catalog._backend is None

    def test_out_of_bounds_raises(self, patch_list):
        """
        The fast path must raise the same IndexError as the df path.

        A performance guard (rule C): that the fast path was the one taken
        shows only in the catalog's unbuilt backend.
        """
        spool = dc.spool(patch_list)
        match = "out of bounds for spool"
        with pytest.raises(IndexError, match=match):
            _ = spool[len(patch_list)]
        assert spool._catalog._backend is None

    def test_access_unchanged_after_df_built(self, patch_list):
        """
        Patch access must return the same thing before/after df built.

        An engine test (rule E): only the catalog's backend shows that
        get_contents moved access off the fast path.
        """
        spool = dc.spool(patch_list)
        lazy_patches = list(spool)
        _ = spool.get_contents()  # forces the flat relation to build
        assert spool._catalog._backend is not None
        assert list(spool) == lazy_patches
        assert spool[0] == lazy_patches[0]

    def test_equality_independent_of_access(self, patch_list):
        """Equal spools must stay equal regardless of what was accessed."""
        spool1, spool2 = dc.spool(patch_list), dc.spool(patch_list)
        _ = spool1.get_contents()  # build one spool's dataframes only.
        assert spool1 == spool2
        assert spool2 == spool1

    def test_input_mutation_does_not_change_spool(self, patch_list):
        """The spool contents are snapshotted at creation."""
        data = list(patch_list)
        spool = dc.spool(data)
        data.pop()
        assert len(spool) == len(patch_list)
        assert list(spool) == patch_list

    def test_derived_spools_use_df_machinery(self, patch_list):
        """Chunked/selected spools must go through the instruction dfs."""
        spool = dc.spool(patch_list)
        merged = spool.chunk(time=None)
        assert len(merged) == 1
        time_coord = merged[0].get_coord("time")
        expected_min = min(x.summary.get_coord_summary("time").min for x in patch_list)
        assert time_coord.min() == expected_min

    def test_derived_spool_is_own_catalog(self, patch_list):
        """
        A chunked spool is a fresh derived catalog sharing patches.

        An engine test (rule E): which catalog and registry a spool holds
        is the state under test, and nothing public names them.
        """
        spool = dc.spool(patch_list)
        chunked = spool.chunk(time=1)
        assert chunked._catalog is not spool._catalog
        # member loading shares the parent's live patches, not copies
        registry = chunked._catalog.resolver.live_entries()
        assert {id(p) for p in registry.values()} <= {id(p) for p in patch_list}
        # no other patch containers exist on the instance
        assert "_patches" not in chunked.__dict__
        assert "_data" not in chunked.__dict__

    def test_single_patch_input_uses_lazy_storage(self, random_patch):
        """
        A single patch is held as it is, without realizing tables.

        A performance guard (rule C): nothing public tells whether the
        catalog has built its index backend, so that is read.
        """
        spool = Spool(random_patch)
        assert len(spool) == 1
        assert spool[0] is random_patch
        # simple access never bootstrapped the index backend
        assert spool._catalog._backend is None


class TestSpoolHelpers:
    """
    Tests for helper functions used by spool implementations.

    A pure helper's edge cases (rule A): no index writes these frames.
    """

    def test_get_varying_dim_ignores_missing_ranges(self):
        """Columns without min/max pairs should not count as varying dims."""
        df = pd.DataFrame(
            {"time_min": [0, 0], "time_max": [1, 1], "distance_min": [0, 1]}
        )
        assert _get_varying_dim(df) is None

    @pytest.mark.parametrize("dim", [None, "time"])
    def test_estimate_merge_samples_missing_columns(self, dim):
        """An unknown dimension or missing ranges disable streaming estimates."""
        df = pd.DataFrame({"time_min": [0], "time_max": [1]})
        assert _estimate_merge_samples(df, dim) is None

    def test_estimate_merge_samples_degenerate_step(self):
        """Non-finite sample counts should disable streaming estimates."""
        df = pd.DataFrame({"time_min": [0.0], "time_max": [1.0], "time_step": [0.0]})
        assert _estimate_merge_samples(df, "time") is None

    def test_estimate_merge_samples_negative_count(self):
        """Ranges with negative sample counts should disable streaming estimates."""
        df = pd.DataFrame({"time_min": [2.0], "time_max": [0.0], "time_step": [1.0]})
        assert _estimate_merge_samples(df, "time") is None


class TestSpoolEquals:
    """Tests for spool equality."""

    def test_other_type(self, random_spool):
        """Ensure other types return false equality."""
        assert random_spool != 1
        assert random_spool != (1, 2)
        assert random_spool != {}
        assert {1: 2} != random_spool

    def test_chunked_differently(self, random_spool):
        """Spools with different chunking should !=."""
        sp1 = random_spool.chunk(time=1.12)
        assert sp1 != random_spool
        sp2 = random_spool.chunk(time=1.00)
        assert sp2 != sp1

    def test_eq_self(self, random_spool):
        """A spool should always eq itself."""
        assert random_spool == random_spool

    def test_foreign_attrs_do_not_join_equality(self, random_spool):
        """Equality state is enumerated; stray instance attrs are ignored."""
        new1 = copy.deepcopy(random_spool)
        new1.__dict__["bad_attr"] = 1
        new2 = copy.deepcopy(random_spool)
        new2.__dict__["bad_attr"] = 2
        assert new1 == new2


class TestLoad:
    """Tests for reading a whole spool into memory."""

    @pytest.fixture()
    def budget(self, monkeypatch):
        """
        Set what load believes is available, in bytes.

        Patched where load asks (rule C): a stand-in psutil says the same
        thing in three times the lines.
        """

        def _set(value):
            monkeypatch.setattr(spool_module, "available_memory", lambda: value)

        return _set

    def test_file_spool_loads(self, random_directory_spool, budget):
        """Each patch comes back in memory, in order, holding the file's data."""
        budget(10**12)
        loaded = random_directory_spool.load()
        assert isinstance(loaded, BaseSpool)
        assert len(loaded) == len(random_directory_spool)
        for before, after in zip(random_directory_spool, loaded, strict=True):
            assert isinstance(after.data, np.ndarray)
            assert after == before

    def test_too_large_refused(self, random_directory_spool, budget):
        """A spool which will not fit is refused before any read."""
        budget(8)
        with pytest.raises(InsufficientMemoryError, match="is available"):
            random_directory_spool.load()

    def test_unknowable_budget_loads(self, random_directory_spool, budget):
        """Without a figure for what is free there is nothing to refuse."""
        budget(None)
        assert len(random_directory_spool.load()) == len(random_directory_spool)

    @staticmethod
    def _assert_needs(spool, budget, needed):
        """Loading the spool is refused below `needed` bytes and done at it."""
        if needed:
            budget(needed - 1)
            with pytest.raises(InsufficientMemoryError):
                spool.load()
        budget(needed)
        assert len(spool.load()) == len(spool)

    def test_in_memory_patches_cost_nothing(self, random_spool, budget):
        """Patches already held are not counted against the budget."""
        budget(0)
        assert random_spool.load() == random_spool

    def test_trimmed_rows_estimated(self, random_spool, budget):
        """A selection forgets a row's size; its ranges give the count."""
        patch = random_spool[0]
        start = patch.coords.min("time") + np.timedelta64(1, "s")
        trimmed = random_spool.select(time=(start, None))
        expected = patch.select(time=(start, None)).data.nbytes
        self._assert_needs(trimmed, budget, expected)

    def test_chunk_rows_estimated(self, random_spool, budget):
        """Plan outputs state no size; their ranges give the total."""
        chunked = random_spool.chunk(time=3)
        expected = sum(x.data.nbytes for x in random_spool)
        self._assert_needs(chunked, budget, expected)

    def test_unknown_step_or_dtype_counts_nothing(self):
        """
        A row whose size cannot be told does not inflate the figure.

        A pure helper's edge cases (rule A): no index writes a row without
        a dtype, or with one numpy cannot read. test_mixed_kinds_load shows
        the unknown step through a load.
        """
        df = pd.DataFrame(
            {
                "dims": ["time"] * 4,
                "_dtype": ["float64", None, "float32", "not a dtype"],
                "_data_size": [None, 10, None, 10],
                "time_min": [0.0] * 4,
                "time_max": [9.0] * 4,
                "time_step": [np.nan, 1.0, 1.0, 1.0],
            }
        )
        assert _bytes_to_load(df) == 10 * 4
        assert _bytes_to_load(df.iloc[:0]) == 0

    def test_dim_without_ranges_counts_nothing(self):
        """
        A dimension the frame has no ranges for leaves the row unknown.

        A pure helper's edge case (rule A): no index writes a frame without
        a dimension's range columns.
        """
        df = pd.DataFrame({"dims": ["time"], "_dtype": ["float64"]})
        assert _bytes_to_load(df) == 0

    @staticmethod
    def _line(data, x):
        """A one-dimensional patch over coordinate x."""
        return dc.Patch(data=data, coords={"x": x}, dims=("x",))

    def test_descending_coords_estimated(self, tmp_path, budget):
        """A negative step counts samples like a positive one."""
        path = tmp_path / "down.h5"
        dc.write(self._line(np.ones(10), np.arange(10)[::-1]), path, "dasdae")
        trimmed = dc.spool(path).select(x=(0, 1))
        self._assert_needs(trimmed, budget, sum(x.data.nbytes for x in trimmed))

    def test_off_grid_trim_counts_at_most_one_extra(self, tmp_path, budget):
        """A range ending between samples counts one more per dimension."""
        path = tmp_path / "grid.h5"
        dc.write(self._line(np.ones(10), np.arange(10)), path, "dasdae")
        trimmed = dc.spool(path).select(x=(0.1, 8.1))
        actual = sum(x.data.nbytes for x in trimmed)
        budget(actual - 1)
        with pytest.raises(InsufficientMemoryError):
            trimmed.load()
        budget(actual + 8)
        assert len(trimmed.load()) == 1

    def test_text_coords_load(self, budget):
        """Coordinates with no arithmetic leave the row's count unknown."""
        budget(0)
        patch = self._line(np.ones(3), np.array(["a", "b", "c"]))
        assert len(dc.spool(patch).load()) == 1
        # Trimmed along y, the row states no size and is counted from its
        # ranges, which the text labels of x cannot give.
        coords = {"x": np.array(["a", "b", "c"]), "y": np.arange(4.0)}
        grid = dc.Patch(data=np.ones((3, 4)), coords=coords, dims=("x", "y"))
        assert dc.spool(grid).select(y=(1, 2)).load()[0].shape == (3, 2)
        # A text range, which select takes where some patches hold numbers,
        # counts nothing either: the budget of none lets the load through to
        # the reader, which refuses it.
        numbered = self._line(np.ones(3), np.arange(3.0))
        selected = dc.spool([patch, numbered]).select(x=("a", "b"))
        assert selected.get_contents()["x_max"].tolist() == ["b"]
        with pytest.raises(CoordError, match="do not support range selection"):
            selected.load()

    def test_mixed_kinds_load(self, budget):
        """Rows whose values are of different kinds are counted one by one."""
        budget(1)
        start = np.datetime64("2020-01-01")
        times = start + np.arange(3) * np.timedelta64(1, "s")
        uneven = self._line(np.ones(3), np.array([0.0, 1.0, 3.0]))
        dated = self._line(np.ones(3, dtype=np.float32), times)
        assert len(dc.spool([uneven, dated]).load()) == 2
        # Trimmed rows state no size, so each is counted from its ranges: the
        # uneven floats have no step to count by, and the dated row keeps two
        # float32 samples.
        spool = dc.spool(uneven).select(x=(0.0, 1.0))
        spool = spool + dc.spool(dated).select(x=(times[1], None))
        self._assert_needs(spool, budget, 2 * 4)

    def test_live_lazy_patch_counted(self, budget):
        """A held patch whose array is not read yet costs its size."""
        from dascore.core.source import ArraySource  # noqa: PLC0415

        budget(1)
        lazy = Recipe.from_source(ArraySource.full((10,), 1.0))
        spool = dc.spool(self._line(lazy, np.arange(10)))
        with pytest.raises(InsufficientMemoryError):
            spool.load()

    def test_dask_patch_loaded(self, budget):
        """A dask array is read into memory like a lazy one, and counted."""
        da = pytest.importorskip("dask.array")
        spool = dc.spool(self._line(da.arange(10, chunks=5), np.arange(10)))
        budget(1)
        with pytest.raises(InsufficientMemoryError):
            spool.load()
        budget(10**9)
        assert isinstance(spool.load()[0].data, np.ndarray)

    def test_repeated_windows_kept(self, budget):
        """A patch presented twice by explicit windows is loaded twice."""
        budget(10**9)
        patch = self._line(np.arange(3.0), np.arange(3.0))
        windows = np.array([[0.0, 2.0], [0.0, 2.0]])
        spool = dc.spool(patch).select(x=windows)
        assert len(spool) == 2
        loaded = spool.load()
        assert len(loaded) == 2
        assert all(x == patch for x in loaded)

    def test_loaded_lazy_patch_keeps_data_id(self, budget):
        """The array read is the one described, so its id stands."""
        from dascore.core.source import ArraySource  # noqa: PLC0415

        budget(10**9)
        lazy = Recipe.from_source(ArraySource.full((10,), 1.0))
        patch = self._line(lazy, np.arange(10))
        loaded = dc.spool(patch).load()[0]
        assert loaded.attrs.data_id == patch.attrs.data_id
        assert isinstance(loaded.data, np.ndarray)

    def test_wide_time_span_loads(self, tmp_path, budget):
        """A span too wide for nanosecond arithmetic is unknown, not an error."""
        budget(1)
        step = np.timedelta64(50 * 365, "D").astype("timedelta64[ns]")
        start = np.datetime64("1700-01-01", "ns")
        x = get_coord(start=start, step=step, shape=(10,))
        path = tmp_path / "wide.h5"
        dc.write(self._line(np.ones(10), x), path, "dasdae")
        # Trimmed, the row is counted from its range: four centuries of ns.
        trimmed = dc.spool(path).select(x=(x.values[1], None))
        assert len(trimmed.load()) == 1

    def test_lazy_patch_is_read(self, random_patch, tmp_path, budget):
        """A patch holding a lazy array comes back holding the array itself."""
        budget(10**12)
        path = tmp_path / "lazy.h5"
        dc.write(random_patch, path, "dasdae")
        stored = dc.read(path)[0]
        lazy = dc.spool(path).set_backend("lazy")[0].set_backend(None)
        loaded = dc.spool(lazy).load()[0]
        assert isinstance(loaded.data, np.ndarray)
        assert np.array_equal(loaded.data, stored.data)

    def test_inventory_comes_along(self, budget):
        """Enrichment is applied on the way in and the inventory stays attached."""
        from dascore.examples import inventory_patch_pair  # noqa: PLC0415

        budget(10**12)
        patch, inventory = inventory_patch_pair()
        loaded = dc.spool(patch).attach_inventory(inventory).enrich().load()
        assert loaded[0].attrs.gauge_length == 10.0
        # enrich() with nothing passed raises unless an inventory is attached,
        # so the loaded spool still carries the one enriched before loading
        assert loaded.enrich()[0].attrs.gauge_length == 10.0
        plain = dc.spool(patch).attach_inventory(inventory).load()
        assert plain.enrich()[0].attrs.gauge_length == 10.0


class TestIndexing:
    """Tests for indexing spools to retrieve patches."""

    def test_simple_index(self, random_spool):
        """Ensure indexing a spool returns a patch."""
        for ind in range(len(random_spool)):
            patch = random_spool[ind]
            assert isinstance(patch, dc.Patch)

    def test_negative_index_random_spool(self, random_spool):
        """Like lists, negative index should start from end."""
        for ind in range(1, len(random_spool) + 1):
            patch1 = random_spool[-ind]
            patch2 = random_spool[-ind + len(random_spool)]
            assert isinstance(patch1, dc.Patch)
            assert patch1 == patch2

    def test_out_of_bounds_raises(self, random_spool):
        """Out of bounds queries to raise IndexError."""
        match = "out of bounds for spool"
        with pytest.raises(IndexError, match=match):
            _ = random_spool[len(random_spool)]


class TestSlicing:
    """Tests for slicing spools to get sub-spools."""

    slices = (
        slice(None, None),
        slice(1, 2),
        slice(1, -1),
        slice(2),
        slice(None, 2),
    )

    @pytest.mark.parametrize("sliz", slices)
    def test_slice_behaves_like_list(self, random_spool, sliz):
        """Ensure slicing as spool behaves like list."""
        patch_list = list(random_spool)[sliz]
        sub_spool = random_spool[sliz]
        assert len(sub_spool) == len(patch_list)
        for pa1, pa2 in zip(patch_list, sub_spool):
            assert pa1 == pa2

    def test_simple_slice(self, random_spool):
        """Ensure a slice works with get_item, should return spool."""
        new_spool = random_spool[1:]
        assert isinstance(new_spool, type(random_spool))
        assert len(new_spool) == (len(random_spool) - 1)

    def test_skip_slice(self, random_spool):
        """Skipping values should also work."""
        new_spool = random_spool[::2]
        assert new_spool[0].equals(random_spool[0])
        assert new_spool[1].equals(random_spool[2])


class TestPositionsAfterSelect:
    """Positions count the patches a selection kept, not those it dropped."""

    @pytest.fixture()
    def after_samples(self):
        """The second patch's samples in the range went with the first five."""
        patches = [
            dc.Patch(np.zeros(10), {"x": np.arange(10.0) + x}, ("x",)) for x in (0, 5)
        ]
        return dc.spool(patches).select(x=(5, None), samples=True).select(x=(0, 9))

    @pytest.fixture()
    def in_hole(self):
        """The first patch has x of 0-2 and 10-12, so none in the range."""
        runs = [dc.get_coord(data=np.arange(3.0) + x) for x in (0, 10)]
        xs = [dc.core.concat_coords(*runs), np.arange(4.0, 7)]
        patches = [dc.Patch(np.zeros(len(x)), {"x": x}, ("x",)) for x in xs]
        return dc.spool(patches).select(x=(4, 6))

    @pytest.fixture(params=["after_samples", "in_hole"])
    def dropped_spool(self, request):
        """A spool whose value range drops one of its two patches."""
        return request.getfixturevalue(request.param)

    @pytest.mark.parametrize(
        "name, sliz",
        [
            ("after_samples", slice(-1, None)),
            ("in_hole", slice(1)),
            ("in_hole", slice(1, None)),
        ],
    )
    def test_slice(self, request, name, sliz):
        """A slice holds what the same slice of a list does."""
        spool = request.getfixturevalue(name)
        out, expected = spool[sliz], list(spool)[sliz]
        assert len(out) == len(expected)
        assert list(out) == expected

    def test_mask(self, dropped_spool):
        """A mask fits the spool's length."""
        assert list(dropped_spool[np.array([True])]) == list(dropped_spool)

    def test_positions(self, in_hole):
        """An integer array picks the patch which the integer does."""
        assert list(in_hole[np.array([0])]) == [in_hole[0]]

    @pytest.mark.parametrize("kwargs", [{"size": 1}, {"count": 2}])
    def test_split(self, dropped_spool, kwargs):
        """No part of a split is empty."""
        (out,) = dropped_spool.split(**kwargs)
        assert list(out) == list(dropped_spool)

    @pytest.mark.parametrize("option", ["samples", "relative"])
    def test_pickled(self, option):
        """A pickled spool, as `map` sends it, slices as the spool does."""
        patches = [
            dc.Patch(np.zeros(5), {"x": np.arange(5.0) + x}, ("x",), {"tag": f"t{x}"})
            for x in range(4)
        ]
        cut = dc.spool(patches).select(x=(3, None), **{option: True})
        spool = cut.select(x=(6, 9))
        out = pickle.loads(pickle.dumps(spool))
        assert list(out[:2]) == list(out) == list(spool)
        assert len(out) == 2
        emptied = cut.select(x=(0, 2)).sort("tag")
        assert not len(pickle.loads(pickle.dumps(emptied)))


class TestSpoolBoolArraySelect:
    """Tests for selecting patches using a boolean array."""

    def test_bool_all_true(self, random_spool):
        """All True should return an equal spool."""
        bool_array = np.ones(len(random_spool), dtype=np.bool_)
        out = random_spool[bool_array]
        assert out == random_spool

    def test_bool_all_false(self, random_spool):
        """All False should return an empty spool."""
        bool_array = np.zeros(len(random_spool), dtype=np.bool_)
        out = random_spool[bool_array]
        assert len(out) == 0

    def test_bool_some_true(self, random_spool):
        """Some true values should return a spool with some values."""
        bool_array = np.ones(len(random_spool), dtype=np.bool_)
        bool_array[1] = False
        out = random_spool[bool_array]
        assert len(out) == sum(bool_array)
        df1 = out.get_contents().reset_index(drop=True)
        df2 = random_spool.get_contents()[bool_array].reset_index(drop=True)
        assert df1.equals(df2)

    def test_bool_series_from_contents(self, diverse_spool):
        """A mask built from get_contents should select like a select."""
        df = diverse_spool.get_contents()
        mask = df["tag"] == "some_tag"
        assert 0 < mask.sum() < len(mask)
        out = diverse_spool[mask]
        expected = diverse_spool.select(tag="some_tag")
        assert len(out) == len(expected) == mask.sum()
        for patch, expected_patch in zip(out, expected, strict=True):
            assert patch.equals(expected_patch)

    def test_bool_list(self, random_spool):
        """A list of bools should work like a bool array."""
        mask = [i != 1 for i in range(len(random_spool))]
        out = random_spool[mask]
        assert out == random_spool[np.array(mask)]

    def test_wrong_length_raises(self, random_spool):
        """A mask which doesn't have one value per patch is an error."""
        mask = np.ones(len(random_spool) + 1, dtype=np.bool_)
        with pytest.raises(ParameterError, match="one per patch"):
            random_spool[mask]

    def test_misaligned_series_raises(self, diverse_spool):
        """A mask which doesn't line up with get_contents must not be applied."""
        df = diverse_spool.get_contents()
        sub = df[df["tag"] == "some_tag"]
        mask = sub["category"] == sub["category"].iloc[0]
        with pytest.raises(ParameterError, match="match this spool"):
            diverse_spool[mask]

    def test_nullable_bool_series(self, diverse_spool):
        """Missing values in a nullable boolean mask count as False."""
        df = diverse_spool.get_contents()
        mask = (df["tag"] == "some_tag").astype("boolean")
        mask.iloc[0] = pd.NA
        out = diverse_spool[mask]
        assert len(out) == mask.fillna(False).sum()

    def test_empty_list(self, random_spool):
        """An empty list selects no patches."""
        assert len(random_spool[[]]) == 0

    def test_two_dimensional_raises(self, random_spool):
        """Selectors must be one dimensional."""
        mask = np.ones((len(random_spool), 1), dtype=np.bool_)
        with pytest.raises(ParameterError, match="one dimensional"):
            random_spool[mask]


class TestSpoolIntArraySelect:
    """Tests for selecting patches using an integer array."""

    def test_uniform(self, random_spool):
        """A uniform monotonic increasing array should return same spool."""
        array = np.arange(len(random_spool))
        spool = random_spool[array]
        assert spool == random_spool

    def test_out_of_bounds_raises(self, random_spool):
        """Ensure int values gt the spool len raises."""
        array = np.arange(len(random_spool))
        array[0] = len(random_spool) + 10
        with pytest.raises(IndexError):
            random_spool[array]

    def test_bad_array_type(self, random_spool):
        """Ensure a non-index or int array raises."""
        array = np.arange(len(random_spool)) + 0.01
        with pytest.raises(ValueError, match="Only bool or int dtypes"):
            random_spool[array]

    def test_bad_series_type(self, random_spool):
        """A Series which is neither bool nor int raises the same way."""
        series = pd.Series(np.arange(len(random_spool)) + 0.01)
        with pytest.raises(ValueError, match="Only bool or int dtypes"):
            random_spool[series]

    def test_rearrange(self, random_spool):
        """Ensure patch order can be changed."""
        array = np.array([len(random_spool) - 1, 0])
        out = random_spool[array]
        assert out[0] == random_spool[-1]
        assert out[-1] == random_spool[0]

    def test_int_series_and_list(self, random_spool):
        """A pandas Series or list of ints should select by position."""
        indices = [len(random_spool) - 1, 0]
        expected = random_spool[np.array(indices)]
        assert random_spool[indices] == expected
        assert random_spool[pd.Series(indices)] == expected
        assert random_spool[pd.Series(indices, dtype="Int64")] == expected
        assert random_spool[pd.Series(indices, dtype="UInt64")] == expected

    def test_negative_indices_count_from_end(self, random_spool):
        """Negative positions count from the end, as they do for an int."""
        assert random_spool[[-1]][0] == random_spool[-1]

    def test_missing_values_raise(self, random_spool):
        """A nullable integer selector holding NA has no position to select."""
        series = pd.Series([0, pd.NA], dtype="Int64")
        with pytest.raises(ParameterError, match="missing values"):
            random_spool[series]

    def test_unsigned_out_of_bounds_raises(self, random_spool):
        """A huge unsigned index must not wrap around to a valid position."""
        series = pd.Series([2**63 + 1], dtype="UInt64")
        with pytest.raises(IndexError):
            random_spool[series]


class TestSpoolIterable:
    """Tests for iterating Spools."""

    def test_list_o_patches(self, random_spool):
        """Ensure random_string can be iterated."""
        for pa in random_spool:
            assert isinstance(pa, dc.Patch)
        patch_list = list(random_spool)
        for pa in patch_list:
            assert isinstance(pa, dc.Patch)

    def test_index_returns_corresponding_patch(self, random_spool):
        """Ensure the index returns the correct patch."""
        spool_list = list(random_spool)
        for num, (patch1, patch2) in enumerate(zip(spool_list, random_spool)):
            patch3 = random_spool[num]
            assert patch1 == patch2 == patch3


class TestGetContents:
    """Ensure the contents of the spool can be returned via dataframe."""

    def test_no_filter(self, random_spool):
        """Ensure the entirety of the contents are returned."""
        df = random_spool.get_contents()
        assert isinstance(df, pd.DataFrame)
        assert len(df) == len(random_spool)

    def test_filter(self, random_spool):
        """Ensure the dataframe can be filtered."""
        full_df = random_spool.get_contents()
        new_max = full_df["time_min"].max() - to_timedelta64(1)
        sub = random_spool.select(time=(None, new_max)).get_contents()
        assert len(sub) == (len(full_df) - 1)
        assert (sub["time_min"] < new_max).all()

    def test_contents_are_caller_owned(self, random_spool):
        """Mutating the returned dataframe must not change the spool."""
        df = random_spool.get_contents()
        df["tag"] = "modified"
        assert (random_spool.get_contents()["tag"] != "modified").all()

    @pytest.mark.parametrize("name", ["random_spool", "diverse_directory_spool"])
    def test_no_private_columns(self, name, request):
        """What the index keeps for itself stays out of the frame."""
        spool = request.getfixturevalue(name)
        df = spool.get_contents()
        assert not [x for x in df.columns if str(x).startswith("_")]
        # the index's own size columns are presented under public names
        assert {"dtype", "data_size"}.issubset(df.columns)

    def test_units_survive_the_drop(self, random_spool):
        """A `_{name}_units` column is renamed, not dropped with the rest."""
        df = random_spool.get_contents()
        assert {"time_units", "distance_units"}.issubset(df.columns)

    @pytest.mark.parametrize("count", [1, 3, 12])
    def test_units_dtype_ignores_selection_size(self, count):
        """
        A units column is object, with None where a patch states no units,
        however many patches are selected and whatever the rest state.
        """
        patches = [
            dc.Patch(data=np.zeros(3), coords={"x": np.arange(3)}, dims=("x",))
            for _ in range(12)
        ]
        patches[-1] = patches[-1].set_units(x="m")
        units = dc.spool(patches)[:count].get_contents()["x_units"]
        assert units.dtype == object
        assert units.tolist() == [None] * min(count, 11) + ["m"] * (count == 12)

    @pytest.fixture(scope="class")
    @classmethod
    def station_patches(cls):
        """Three patches along x: only the first, and shortest, states a station."""
        patches = [
            dc.Patch(
                data=np.zeros(size), coords={"x": np.arange(size) + start}, dims="x"
            )
            for start, size in ((0, 3), (10, 10), (30, 10))
        ]
        patches[0] = patches[0].update_attrs(station="A1", gain=2.0, tag="a")
        patches[2] = patches[2].update_attrs(tag="t")
        return patches

    @pytest.fixture(scope="class", params=["memory", "directory"])
    @classmethod
    def station_spool(cls, request, station_patches, tmp_path_factory):
        """The station patches in an in-memory and in a directory spool."""
        if request.param == "memory":
            return dc.spool(station_patches)
        path = tmp_path_factory.mktemp("station_spool")
        for i, patch in enumerate(station_patches):
            dc.write(patch, path / f"p{i}.h5", "DASDAE")
        return dc.spool(path).update()

    @pytest.mark.parametrize(
        ("x", "expected"),
        [((None, None), ["A1", "", ""]), ((None, 15), ["A1", ""]), ((None, 5), ["A1"])],
    )
    def test_text_attr_dtype_ignores_selection(self, station_spool, x, expected):
        """
        A text attribute's column is str, with "" where a patch states none,
        whatever rows a selection keeps.
        """
        station = station_spool.select(x=x).get_contents()["station"]
        assert station.dtype == "str"
        assert station.tolist() == expected

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"x": (5, None)},
            {"x": (5, None), "relative": True},
            {"tag": re.compile("t")},
        ],
    )
    def test_unstated_attrs_have_no_column(self, station_spool, kwargs):
        """
        A selection keeping no patch which states an attr has no column for
        it, so the selection equals the spool of the patches it loads.
        """
        view = station_spool.select(**kwargs)
        assert not {"station", "gain"} & set(view.get_contents().columns)
        assert view == dc.spool(list(view))

    def test_data_description_survives_the_drop(self, random_spool):
        """`_dtype` and `_data_size` are renamed, not dropped."""
        df = random_spool.get_contents()
        patch = random_spool[0]
        assert df["dtype"].iloc[0] == str(patch.data.dtype)
        assert df["data_size"].iloc[0] == patch.size

    def test_trimmed_row_states_no_size(self, random_spool):
        """A row the selection trims no longer claims the source's size."""
        df = random_spool.get_contents()
        start, stop = df["time_min"].iloc[0], df["time_max"].iloc[0]
        trimmed = random_spool.select(time=(start, start + (stop - start) / 2))
        contents = trimmed.get_contents()
        assert contents["data_size"].isnull().all()
        # the element type is unchanged by a trim, so it is still stated
        assert contents["dtype"].iloc[0] == str(trimmed[0].data.dtype)

    def test_chunked_row_states_no_size(self, random_spool):
        """A chunk output describes a patch whose size is not yet known."""
        contents = random_spool.chunk(time=None).get_contents()
        assert contents["data_size"].isnull().all()
        # a subdivided output is a piece of a patch, not the patch
        assert random_spool.chunk(time=4).get_contents()["data_size"].isnull().all()

    def test_untrimmed_row_of_a_selection_keeps_its_size(self, random_spool):
        """A selection which leaves a row whole leaves its size alone."""
        df = random_spool.get_contents()
        last = df.iloc[-1]
        cut = last["time_min"] + (last["time_max"] - last["time_min"]) / 2
        view = random_spool.select(time=(None, cut))
        sizes = view.get_contents()["data_size"]
        assert sizes.iloc[:-1].tolist() == df["data_size"].iloc[:-1].tolist()
        assert pd.isnull(sizes.iloc[-1])

    def test_sample_trimmed_row_states_no_size(self, random_spool):
        """A samples selection trims at load, so no row states a size."""
        view = random_spool.select(time=(0, 10), samples=True)
        assert view.get_contents()["data_size"].isnull().all()
        # and a plan over that view cannot recover one either
        combined = view + dc.spool([])
        assert combined.get_contents()["data_size"].isnull().all()

    def test_whole_member_output_keeps_size(self, random_spool):
        """An output which is one whole patch still states that patch's size."""
        combined = random_spool + dc.spool([])
        want = random_spool.get_contents()["data_size"].tolist()
        assert combined.get_contents()["data_size"].tolist() == want


class TestGetUnreadSources:
    """Tests for listing the sources a directory index got no patches from."""

    @pytest.fixture()
    def mixed_dir(self, tmp_path):
        """A directory with a good file, a truncated file, and a text file."""
        patch = dc.get_example_patch()
        patch.io.write(tmp_path / "good.h5", "dasdae")
        patch.io.write(tmp_path / "trunc.h5", "dasdae")
        raw = (tmp_path / "trunc.h5").read_bytes()
        (tmp_path / "trunc.h5").write_bytes(raw[: len(raw) // 2])
        (tmp_path / "README.txt").write_text("not fiber data")
        return tmp_path

    def test_lists_failed_and_foreign(self, mixed_dir):
        """Files giving no patches are listed, readable ones are not."""
        with pytest.warns(UserWarning, match="Failed to scan"):
            spool = dc.spool(mixed_dir).update(progress=None)
        expected = [mixed_dir / "README.txt", mixed_dir / "trunc.h5"]
        assert spool.get_unread_sources() == expected

    def test_fixed_file_leaves_list(self, mixed_dir):
        """A file fixed and retried is no longer listed."""
        with pytest.warns(UserWarning, match="Failed to scan"):
            dc.spool(mixed_dir).update(progress=None)
        (mixed_dir / "trunc.h5").unlink()  # the DASDAE writer appends
        dc.get_example_patch().io.write(mixed_dir / "trunc.h5", "dasdae")
        spool = dc.spool(mixed_dir).update(progress=None, retry_unreadable=True)
        assert spool.get_unread_sources() == [mixed_dir / "README.txt"]

    def test_before_update(self, mixed_dir):
        """A spool never updated indexes on first use, as other queries do."""
        with pytest.warns(UserWarning, match="Failed to scan"):
            unread = dc.spool(mixed_dir).get_unread_sources()
        assert unread == [mixed_dir / "README.txt", mixed_dir / "trunc.h5"]

    def test_selection_does_not_narrow(self, mixed_dir):
        """A spool selected from a directory spool reports the whole index."""
        with pytest.warns(UserWarning, match="Failed to scan"):
            spool = dc.spool(mixed_dir).update(progress=None)
        sub = spool.select(tag="no_such_tag")
        assert sub.get_unread_sources() == spool.get_unread_sources()

    def test_read_only_index(self, mixed_dir):
        """A spool reading an index read-only reports from that index."""
        with pytest.warns(UserWarning, match="Failed to scan"):
            spool = dc.spool(mixed_dir).update(progress=None)
        index = spool.indexer.index_path
        read_only = dc.spool(index=index)
        names = [x.name for x in read_only.get_unread_sources()]
        assert names == ["README.txt", "trunc.h5"]

    def test_not_directory_spool(self, random_spool, tmp_path):
        """In-memory and single-file spools have no unread sources."""
        path = tmp_path / "patch.h5"
        dc.get_example_patch().io.write(path, "dasdae")
        assert random_spool.get_unread_sources() == []
        assert dc.spool(path).get_unread_sources() == []

    def test_update_on_error_raise(self, mixed_dir):
        """on_error='raise' raises and records nothing, so a later update rescans."""
        spool = dc.spool(mixed_dir)
        with pytest.raises(ScanError, match=r"trunc\.h5"):
            spool.update(progress=None, on_error="raise")
        with pytest.warns(UserWarning, match="Failed to scan"):
            spool = spool.update(progress=None)
        assert len(spool) == 1

    @pytest.mark.concurrency
    def test_update_on_error_raise_client(self, mixed_dir):
        """on_error reaches scans run on a caller's executor."""
        with ThreadPoolExecutor(2) as client:
            with pytest.raises(ScanError, match=r"trunc\.h5"):
                dc.spool(mixed_dir).update(
                    progress=None, client=client, on_error="raise"
                )

    def test_failed_strict_update_drops_removed_sources(self, tmp_path):
        """Sources an update removed before raising leave the cached contents."""
        patch = dc.get_example_patch()
        for name in ("keep.h5", "gone.h5"):
            patch.io.write(tmp_path / name, "dasdae")
        spool = dc.spool(tmp_path).update(progress=None)
        assert len(spool.get_contents()) == 2
        (tmp_path / "gone.h5").unlink()
        patch.io.write(tmp_path / "trunc.h5", "dasdae")
        raw = (tmp_path / "trunc.h5").read_bytes()
        (tmp_path / "trunc.h5").write_bytes(raw[: len(raw) // 2])
        with pytest.raises(ScanError):
            spool.update(progress=None, on_error="raise")
        paths = spool.get_contents()["source_path"]
        assert [Path(x).name for x in paths] == ["keep.h5"]

    def test_update_on_error_ignore(self, mixed_dir):
        """on_error='ignore' is silent; the skipped file is still listed."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            spool = dc.spool(mixed_dir).update(progress=None, on_error="ignore")
        assert mixed_dir / "trunc.h5" in spool.get_unread_sources()


class TestSelect:
    """Tests for selecting/trimming spools."""

    def test_select_acquisition_key(self, diverse_spool):
        """Ensure a set can be used to select spools within data sources."""
        source_set = {"DAS2.R2D1..RAW", "DAS3.R2D1..RAW"}
        out = diverse_spool.select(acquisition_key=source_set)
        assert len(out), "an empty selection would pass the check below"
        for patch in out:
            assert patch.attrs["acquisition_key"] in source_set

    def test_select_tag_wildcard(self, diverse_spool):
        """Ensure wildcards can be used on str columns."""
        out = diverse_spool.select(tag="some*")
        assert len(out), "an empty selection would pass the check below"
        for patch in out:
            assert patch.attrs["tag"].startswith("some")

    def test_multiple_selects(self, diverse_spool):
        """Ensure selects can be stacked."""
        contents = diverse_spool.get_contents()
        duration = contents["time_max"] - contents["time_min"]
        new_max = (contents["time_min"] + duration / 2).max()
        out = (
            diverse_spool.select(acquisition_key="DAS2.*")
            .select(tag="ran*")
            .select(time=(None, new_max))
        )
        assert len(out)
        for patch in out:
            assert patch.attrs["acquisition_key"] == "DAS2.R2D1..RAW"
            assert patch.attrs["tag"].startswith("ran")
            assert patch.get_coord("time").max() <= new_max

    def test_multiple_range_selects(self, adjacent_spool_no_overlap):
        """Ensure multiple range selects can be used in one call."""
        spool = adjacent_spool_no_overlap
        contents = spool.get_contents()
        # get new time/distance ranges and select them
        time_min = to_datetime64(contents["time_min"].min() + to_timedelta64(4))
        time_max = to_datetime64(contents["time_max"].max() - to_timedelta64(4))
        distance_min = contents["distance_min"].min() + 50
        distance_max = contents["distance_max"].max() - 50
        new_spool = spool.select(
            time=(time_min, time_max), distance=(distance_min, distance_max)
        )
        # First check content df honors new ranges
        new_contents = new_spool.get_contents()
        assert (new_contents["time_min"] >= time_min).all()
        assert (new_contents["time_max"] <= time_max).all()
        assert (new_contents["distance_min"] >= distance_min).all()
        assert (new_contents["distance_max"] <= distance_max).all()
        # then check patches
        for patch in new_spool:
            assert patch.get_coord("time").min() >= time_min
            assert patch.get_coord("time").max() <= time_max
            assert patch.get_coord("distance").min() >= distance_min
            assert patch.get_coord("distance").max() <= distance_max

    def test_split_ellipses(self, diverse_spool):
        """Ensure ... can be used for an open interval."""
        spool1 = diverse_spool.select(time=(..., "2020-01-01"))
        spool2 = diverse_spool.select(time=(None, "2020-01-01"))
        assert spool1 == spool2

    def test_non_coord_patches(self, spool_with_non_coords):
        """Ensure non-coords still can be selected."""
        first = spool_with_non_coords[0]
        time_coord = first.get_coord("time")
        time_sel = (time_coord.min(), time_coord.max())
        out = spool_with_non_coords.select(time=time_sel)
        # Ensure all remaining patches have valid time coords.
        for patch in out:
            assert isinstance(patch, dc.Patch)
            assert not np.any(pd.isnull(patch.get_array("time")))

    def test_samples_on_unstepped_int_labels(self):
        """A samples select works on integer labels which have no step."""
        coords = {
            "distance": np.array([3.14, 5.36, 7.49, 8.17]),
            "time": np.array([2, 3, 5, 6, 7]),
        }
        patch = dc.Patch(data=np.zeros((4, 5)), coords=coords, dims=tuple(coords))
        expected = patch.select(time=(1, 5), samples=True)
        out = dc.spool([patch]).select(time=(1, 5), samples=True)
        assert list(out) == [expected]

    @pytest.mark.parametrize(
        "query",
        [
            {"time": (np.datetime64("2021", "Y"), np.datetime64("2024", "Y"))},
            {"time": (np.datetime64("2020-06", "ns"), np.datetime64("2024-06", "ns"))},
            {"lag": (np.timedelta64(13, "M"), np.timedelta64(4, "Y"))},
            {"time": (np.timedelta64(1, "Y"), None), "relative": True},
            {"lag": (None, np.timedelta64(-13, "M")), "relative": True},
        ],
    )
    def test_select_calendar_units(self, query):
        """A spool selects coordinates in years as its patches do in memory,
        relative offsets in years or months included; a year after 2021 is
        2022, which an average year passes.
        """
        patches = []
        for start in (0, 3, 6):
            years = np.datetime64("2021", "Y") + np.arange(start, start + 2)
            lags = np.arange(start, start + 3).astype("m8[Y]")
            coords = {"time": years, "lag": lags}
            data = np.zeros((2, 3))
            patches.append(dc.Patch(data=data, coords=coords, dims=tuple(coords)))
        expected = [x.select(**query) for x in patches]
        out = dc.spool(patches).select(**query)
        labels = [(x.get_array("time"), x.get_array("lag")) for x in out]
        expected = [
            (x.get_array("time"), x.get_array("lag")) for x in expected if x.size
        ]
        assert len(labels) == len(expected) >= 2
        for (time, lag), (time_expected, lag_expected) in zip(labels, expected):
            assert np.array_equal(time, time_expected)
            assert np.array_equal(lag, lag_expected)

    @pytest.mark.filterwarnings("error:The 'generic' unit:DeprecationWarning")
    @pytest.mark.parametrize("first", [0, 2**60 + 1])
    def test_durations(self, random_patch, first):
        """A range of durations loads without NumPy's warning on their unit."""
        time = random_patch.get_array("time")
        time = time - time[0] + np.timedelta64(first, "ns")
        patch = random_patch.update_coords(time=time)
        window = (time[10], time[20])
        out = dc.spool([patch]).select(time=window)[0]
        assert out.equals(patch.select(time=window))


class TestSelectFromEmptySpool:
    """A spool without patches knows no names, so any may select from it."""

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"distance": (0, 10)},
            {"tag": "a*"},
            {"_coords": {"distance": (0, 10)}},
            {"_coords": {"distance": [[0, 1], [4, 6]]}},
            {"_attrs": {"tag": "a"}},
            {"distance": (0, 10), "samples": True},
            {"distance": (0, 10), "relative": True},
            {"distance": [[0, 1], [4, 6]]},
        ],
    )
    def test_any_name(self, kwargs):
        """The selection is an empty spool, which selects again."""
        out = dc.spool([]).select(**kwargs)
        assert len(out) == len(out.select(**kwargs)) == 0
        with pytest.raises(InvalidSpoolError, match="root spool"):
            out.update()  # as for any selection

    @pytest.mark.parametrize("read_only", [True, False])
    def test_folder_without_files(self, tmp_path, read_only, random_patch):
        """A folder may yet get files, so a name it lacks raises until then."""
        spool = dc.spool(tmp_path).update()
        if read_only:
            spool = dc.spool(index=tmp_path / ".dascore_index.sqlite3")
        for method in (spool.select, spool.unselect):
            with pytest.raises(InvalidSpoolQueryError, match="neither an attribute"):
                method(tag="random")
        random_patch.io.write(tmp_path / "patch.h5", "dasdae")
        assert len(dc.spool(tmp_path).update().select(tag="random")) == 1

    @pytest.mark.parametrize("counted", [True, False])
    def test_emptied_by_windows(self, random_spool, counted):
        """Windows which keep nothing leave a spool which selects by any name."""
        out = random_spool.select(distance=[[-20, -10]])
        assert not (counted and len(out))  # counting plans the windows
        assert len(out.select(distance=(0, 10))) == 0

    @pytest.mark.parametrize("counted", [True, False])
    def test_malformed_query_raises(self, random_spool, counted):
        """What no spool accepts is refused here too, counted before or not."""
        emptied = random_spool.select(distance=[[-20, -10]])
        assert not (counted and len(emptied))
        for spool in (dc.spool([]), emptied):
            with pytest.raises(InvalidSpoolQueryError, match="both _attrs and _coords"):
                len(spool.select(_attrs={"x": 1}, _coords={"x": (0, 1)}))
            with pytest.raises(ParameterError, match="require samples=False"):
                spool.select(distance=[[0, 1]], samples=True)
            with pytest.raises(ParameterError, match="needs something to remove"):
                spool.unselect(tag=None)

    def test_patch_without_names(self):
        """A spool may know no names and hold a patch, which it keeps."""
        flag, other = np.array([True, False]), np.arange(2)
        patches = [
            dc.Patch(np.zeros(2), {name: values}, (name,))
            for name, values in {"distance": other, "flag": flag}.items()
        ]
        spool = dc.spool(patches)[1:].select(distance=[[None, None]])
        assert len(spool) == len(spool.select(source_path="*")) == 1
        for method in (spool.select, spool.unselect):
            with pytest.raises(InvalidSpoolQueryError, match="neither an attribute"):
                len(method(tga="a"))

    def test_emptied_spool_checks_names(self, random_spool):
        """A spool a selection emptied knows its names, so a wrong one raises."""
        emptied = random_spool.select(tag="not_a_tag")
        with pytest.raises(InvalidSpoolQueryError, match="neither an attribute"):
            emptied.select(distnce=(0, 10))


class TestSelectSourcePath:
    """Tests for selecting on the stored source path."""

    @pytest.fixture(scope="class")
    def path_spool(self, tmp_path_factory):
        """A directory spool of two adjacent single-patch files."""
        path = tmp_path_factory.mktemp("select_source_path")
        patches = list(dc.get_example_spool("random_das"))[:2]
        for name, patch in zip(("first_1.h5", "second_2.h5"), patches):
            patch.io.write(path / name, "dasdae")
        return dc.spool(path).update()

    def test_glob(self, path_spool):
        """A glob keeps only the matching file's patch."""
        out = path_spool.select(source_path="*_2*")
        assert list(out.get_contents()["source_path"]) == ["second_2.h5"]

    def test_exact(self, path_spool):
        """An exact path matches only that file."""
        out = path_spool.select(source_path="first_1.h5")
        assert list(out.get_contents()["source_path"]) == ["first_1.h5"]

    def test_regex(self, path_spool):
        """A compiled pattern keeps only the matching file's patch."""
        out = path_spool.select(source_path=re.compile(r"^sec.*\.h5$"))
        assert list(out.get_contents()["source_path"]) == ["second_2.h5"]

    def test_no_match_is_empty(self, path_spool):
        """A pattern matching no file gives an empty spool."""
        assert len(path_spool.select(source_path="nothing*")) == 0

    def test_with_time(self, path_spool):
        """A source path and a time range must both match."""
        time = (path_spool.get_contents()["time_min"].max(), None)
        assert len(path_spool.select(source_path="first*"))
        assert len(path_spool.select(time=time))
        assert not len(path_spool.select(source_path="first*", time=time))

    def test_persists_through_chunk(self, path_spool):
        """Chunking a source path selection joins only the selected file."""
        out = path_spool.select(source_path="first*").chunk(time=None)
        assert len(out) == 1
        assert out[0] == path_spool.select(source_path="first*")[0]


def _assert_contents_match_patches(spool, names):
    """
    Each row advertises the extent of each named coordinate it loads.

    Times and integers are advertised exactly. A float range holds the
    one loaded and passes it by no more than a hundred-thousandth of a
    step, the room left for the rounding of a label the file stores.
    """
    contents = spool.get_contents()
    assert len(contents) == len(spool)
    for (_, row), patch in zip(contents.iterrows(), spool, strict=True):
        for name in names:
            coord = patch.get_coord(name)
            low, high = row[f"{name}_min"], row[f"{name}_max"]
            if np.asarray(coord.min()).dtype.kind != "f":
                assert (low, high) == (coord.min(), coord.max())
                continue
            slack = 1e-5 * abs(coord.step)
            assert 0 <= coord.min() - low <= slack
            assert 0 <= high - coord.max() <= slack


class TestSelectSharedDimension:
    """Selecting one coordinate trims every coordinate on its dimension."""

    @pytest.fixture(scope="class")
    def sensor_patch(self):
        """The example patch with a sensor coordinate riding distance."""
        patch = dc.get_example_patch()
        sensor = 1000.0 + 2 * np.arange(patch.shape[patch.get_axis("distance")])
        return patch.update_coords(sensor=("distance", sensor))

    @pytest.fixture(scope="class", params=["memory", "directory"])
    def sensor_spool(self, request, sensor_patch, tmp_path_factory):
        """The sensor patch in an in-memory and in a directory spool."""
        if request.param == "memory":
            return dc.spool([sensor_patch])
        path = tmp_path_factory.mktemp("shared_dim")
        dc.write(sensor_patch, path / "sensor.h5", "DASDAE")
        return dc.spool(path).update()

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"sensor": (1020, 1040)},
            {"sensor": (10, -10), "relative": True},
            {"sensor": (10, 21), "samples": True},
            {"distance": (10, 20)},
            {"distance": (10, 20), "relative": True},
            {"distance": (10, 21), "samples": True},
            {"distance": (10.5, 20.5)},
            {"sensor": (1020.5, 1040.5)},
        ],
    )
    def test_contents_match_patches(self, sensor_spool, kwargs):
        """The trimmed rows describe what each patch loads."""
        out = sensor_spool.select(**kwargs)
        _assert_contents_match_patches(out, ["distance", "sensor"])

    def test_coverage_and_chunk(self, sensor_spool):
        """Coverage and chunk outputs use the trimmed dimension."""
        out = sensor_spool.select(sensor=(1020, 1040))
        coverage = out.get_coverage("distance")
        assert (coverage["distance_min"].min(), coverage["distance_max"].max()) == (
            10,
            20,
        )
        chunked = out.chunk(distance=None)
        _assert_contents_match_patches(chunked, ["distance", "sensor"])

    def test_descending_rider(self, sensor_patch):
        """A coordinate descending along the dimension is trimmed too."""
        depth = sensor_patch.get_array("sensor")[::-1]
        spool = dc.spool([sensor_patch.update_coords(depth=("distance", depth))])
        for kwargs in ({"depth": (1100, 1200)}, {"distance": (10, 20)}):
            out = spool.select(**kwargs)
            _assert_contents_match_patches(out, ["distance", "sensor", "depth"])

    def test_exact_grid_rider(self):
        """A rider on an exact fractional grid keeps a matching grid."""
        start = np.datetime64("2020-01-01")
        patch = dc.get_example_patch()
        shape = (patch.shape[patch.get_axis("time")],)
        time = get_coord(start=start, step=(1, 1024), shape=shape)
        utc = get_coord(
            start=start + np.timedelta64(5, "s"), step=(1, 1024), shape=shape
        )
        patch = patch.update_coords(time=time).update_coords(utc=("time", utc))
        out = dc.spool([patch]).select(time=(10, 300), samples=True)
        _assert_contents_match_patches(out, ["time", "utc"])
        # the rider's grid states its new length, so selecting on it trims
        # time exactly in turn
        again = out.select(utc=(start + np.timedelta64(5100, "ms"), None))
        _assert_contents_match_patches(again, ["time"])

    def test_timedelta_rider(self):
        """A timedelta coordinate on an exact grid is trimmed like any other."""
        patch = dc.get_example_patch()
        shape = (patch.shape[patch.get_axis("time")],)
        time = get_coord(start=np.datetime64("2020-01-01"), step=(1, 1024), shape=shape)
        patch = patch.update_coords(time=time)
        lag = patch.get_array("time") - patch.get_array("time")[0]
        spool = dc.spool([patch.update_coords(lag=("time", lag))])
        for kwargs in ({"time": (10, 300)}, {"lag": (10, 300)}):
            out = spool.select(**kwargs, samples=True)
            _assert_contents_match_patches(out, ["time", "lag"])

    def test_integer_rider_beside_float_rider(self):
        """An integer rider is advertised exactly beside a float one (#1634)."""
        patches = [
            dc.Patch(
                data=np.zeros(5),
                coords={"x": np.arange(5), "y": ("x", rider)},
                dims=("x",),
            )
            for rider in (np.arange(5) * 10, np.arange(5) * 0.25 + 1.0)
        ]
        out = dc.spool(patches).select(x=(1, 2))
        _assert_contents_match_patches(out, ["x", "y"])

    def test_irregular_rider_is_unknown(self, sensor_patch):
        """A cut rider the row cannot rebuild states an unknown range."""
        rng = np.random.default_rng(0)
        arc = np.cumsum(rng.uniform(1, 3, len(sensor_patch.get_coord("distance"))))
        spool = dc.spool([sensor_patch.update_coords(arc=("distance", arc))])
        out = spool.select(distance=(10, 20))
        _assert_contents_match_patches(out, ["distance", "sensor"])
        contents = out.get_contents()
        assert contents[["arc_min", "arc_max"]].isna().all(axis=None)

    def test_loading_leaves_the_last_riders(self, sensor_spool):
        """
        Loading skips the last selection's riders, which it never reads.

        A performance guard (rule C): the relation loading reads, and
        whether the trimmed one was built, are the catalog's own.
        """
        out = sensor_spool.select(distance=(10, 20))
        catalog = out._catalog
        load = catalog._load_df()
        assert (load["sensor_min"].iloc[0], load["sensor_max"].iloc[0]) == (1000, 1598)
        # iterating reads from it, and never builds the trimmed relation
        assert [x.shape for x in out] == [x.shape for x in out]
        assert catalog._df_cache.get(catalog._revision.value) is None
        full = catalog.to_df()
        assert list(full["_patch_row"]) == list(load["_patch_row"])
        low, high = full["sensor_min"].iloc[0], full["sensor_max"].iloc[0]
        assert 1019.99 < low <= 1020 and 1040 <= high < 1040.01

    def test_loading_keeps_earlier_riders(self, sensor_spool):
        """
        A rider a later selection may select rows by is trimmed for loading.

        An engine test (rule E): loading trims each patch whatever the
        relation says, so only the catalog's loading relation shows this.
        """
        out = sensor_spool.select(sensor=(1020, 1040)).select(
            time=(1, None), samples=True
        )
        load = out._catalog._load_df()
        assert (load["distance_min"].iloc[0], load["distance_max"].iloc[0]) == (10, 20)

    def test_range_between_samples(self, sensor_spool):
        """A range holding no sample leaves the patch out (#1703)."""
        out = sensor_spool.select(sensor=(1020.5, 1021.5))
        assert len(out) == len(out.get_contents()) == len(list(out)) == 0


def _refuse_reading(*args, **kwargs):
    """Stand in for reading a coordinate where nothing may be read."""
    raise AssertionError("a coordinate's labels were read")


@pytest.mark.wasm_skip
class TestUnknownRiders:
    """A cut rider the index can't place states an unknown range."""

    @pytest.fixture(scope="class")
    def fiber_patches(self):
        """
        Three sections of one fiber, distance 0 to 29.

        Latitude and longitude ride distance with no step, depth rides it
        with one, and a clock rides time with no step.
        """
        rng = np.random.default_rng(42)
        time = dc.to_datetime64("2020-01-01") + np.arange(8) * dc.to_timedelta64(1)
        clock = np.cumsum(rng.uniform(0.9, 1.1, len(time)))
        out = []
        for num in range(3):
            distance = 10.0 * num + np.arange(10.0)
            coords = {
                "time": time,
                "distance": distance,
                "lat": ("distance", 40 + (distance + rng.uniform(0, 0.5, 10)) / 1e3),
                "lon": ("distance", -111 - (distance + rng.uniform(0, 0.5, 10)) / 1e3),
                "depth": ("distance", 2.0 * distance + 5),
                "clock": ("time", clock),
            }
            dims = ("time", "distance")
            patch = dc.Patch(data=rng.random((8, 10)), coords=coords, dims=dims)
            out.append(patch)
        return out

    @pytest.fixture(scope="class", params=["memory", "directory"])
    def spool(self, request, fiber_patches, tmp_path_factory):
        """The fiber sections in an in-memory and in a directory spool."""
        if request.param == "memory":
            return dc.spool(fiber_patches)
        path = tmp_path_factory.mktemp("unknown_riders")
        for num, patch in enumerate(fiber_patches):
            dc.write(patch, path / f"section_{num}.h5", "DASDAE")
        return dc.spool(path).update()

    def test_unresolved_until_loaded(self, spool):
        """Cut riders with no step are unresolved until their labels are read."""
        view = spool.select(distance=(5, 24))
        assert spool.unresolved_coords == ()
        assert view.unresolved_coords == ("lat", "lon")
        assert view.load_coords("lat").unresolved_coords == ("lon",)
        assert view.load_coords().unresolved_coords == ()
        assert spool.load_coords() is spool

    def test_contents_unknown_then_exact(self, spool):
        """Contents state NaN for a cut rider with no step, then what loads."""
        view = spool.select(distance=(5, 24))
        before = view.get_contents()
        cut = (before["distance_max"] - before["distance_min"] < 9).to_numpy()
        assert cut.sum() == 2
        for name in ("lat", "lon"):
            assert before[f"{name}_min"].isna().tolist() == cut.tolist()
            assert before[f"{name}_step"].isna().all()
        assert before["depth_step"].tolist() == [2.0, 2.0, 2.0]
        after = view.load_coords().get_contents()
        for (_, row), patch in zip(after.iterrows(), view, strict=True):
            for name in ("lat", "lon", "depth", "clock"):
                coord = patch.get_coord(name)
                assert (row[f"{name}_min"], row[f"{name}_max"]) == (
                    coord.min(),
                    coord.max(),
                )

    @pytest.mark.parametrize(
        "derive",
        [
            lambda x: x.select(distance=(5, 24)),
            lambda x: x.chunk(distance=5),
            lambda x: x.select(distance=(5, 24)).chunk(time=3, keep_partial=True),
            lambda x: x.select(distance=(5, 24)).chunk(distance=4, keep_partial=True),
            lambda x: x.chunk(distance=5).chunk(time=3, keep_partial=True),
        ],
    )
    def test_equals_what_loads(self, spool, derive):
        """A view with cut riders equals the spool of the patches it loads."""
        view = derive(spool)
        assert view == dc.spool(list(view))

    def test_stepped_rider_keeps_step(self, spool):
        """A later plan states a cut rider's step, as it loads (#1743)."""
        for view in (
            spool.select(distance=(5, 24)).chunk(time=3, keep_partial=True),
            spool.chunk(distance=5).chunk(time=3, keep_partial=True),
        ):
            steps = [x.get_coord("depth").step for x in view]
            assert (
                view.get_contents()["depth_step"].tolist() == steps == [2.0] * len(view)
            )

    def test_concatenation_keeps_step(self, fiber_patches):
        """A concatenation along time states a cut rider's step (#1743)."""
        later = fiber_patches[0].update_coords(time_min=np.datetime64("2020-01-02"))
        spool = dc.spool([fiber_patches[0], later])
        out = spool.select(distance=(2, 6)).concatenate(time=None)
        assert out.get_contents()["depth_step"].tolist() == [2.0]
        assert out == dc.spool(list(out))

    def test_select_on_unknown_rider(self, spool, fiber_patches):
        """A selection on a rider a cut left unknown keeps patches by its labels."""
        view = spool.select(distance=(5, 24))
        lat = np.concatenate([x.get_array("lat") for x in fiber_patches])
        # first only in the part of the first section the cut left out
        for low, high in [(lat[1], lat[4]), (lat[3], lat[12])]:
            out = view.select(lat=(low, high))
            held = [x for x in view if (x.get_array("lat") >= low).any()]
            held = [x for x in held if (x.get_array("lat") <= high).any()]
            assert len(out) == len(held) == len(list(out))
            assert [x.shape for x in out] == [
                x.select(lat=(low, high)).shape for x in held
            ]

    def test_reads_nothing_unasked(self, spool, monkeypatch):
        """
        Length, contents, loading and plans on other coordinates read nothing.

        A performance guard (rule C): a read changes no output, so reading
        a coordinate's labels is refused.
        """
        view = spool.select(distance=(5, 24))
        monkeypatch.setattr(Spool, "_read_coord", _refuse_reading)
        assert len(view) == len(view.get_contents()) == 3
        assert [x.shape for x in view] == [(8, 5), (8, 10), (8, 5)]
        chunked = view.chunk(time=3, keep_partial=True)
        assert len(chunked) == 9
        assert chunked.unresolved_coords == ("clock", "lat", "lon")
        assert len(view.select(time=(None, dc.to_datetime64("2020-01-01T00:00:04"))))

    def test_open_selection_reads_nothing(self, spool, monkeypatch):
        """
        A selection bounding no rider reads none of its labels.

        A performance guard (rule C), as in the test above.
        """
        view = spool.select(distance=(5, 24))
        monkeypatch.setattr(Spool, "_read_coord", _refuse_reading)
        for value in (None, ..., (None, None), (..., ...)):
            assert len(view.select(lat=value)) == 3

    def test_union_resolves_selected_rider(self, spool):
        """A union holding a cut rider resolves it before selecting on it."""
        union = spool.chunk(distance=5) + dc.spool(spool[0])
        assert union.unresolved_coords == ("lat", "lon")
        lat = spool[0].get_array("lat")
        out = union.select(lat=(lat[1], lat[3]))
        assert len(out) == 2
        assert all(len(x.get_coord("lat")) == 3 for x in out)

    def test_concatenate_known_beside_unknown(self, spool):
        """Sections a cut left unknown join one that stayed whole."""
        out = spool.select(distance=(5, 24)).concatenate(distance=None)
        assert out.unresolved_coords == ("lat", "lon")
        (row,), (patch,) = out.load_coords().get_contents().iterrows(), list(out)
        lat = patch.get_coord("lat")
        assert (row[1]["lat_min"], row[1]["lat_max"]) == (lat.min(), lat.max())

    @pytest.mark.parametrize("labels", ("abcd", "cadb", "baba"))
    @pytest.mark.parametrize("in_files", (False, True))
    def test_concatenate_cut_labels(self, tmp_path, labels, in_files):
        """Patches cut along text join there: sorted, unsorted or repeated."""
        patches = []
        for num in range(2):
            coords = {
                "station": np.array(list(labels)),
                "num": ("station", np.arange(4.0) + 4 * num),
                "net": ("station", np.array([f"{num}{x}" for x in "xywz"])),
            }
            patch = dc.Patch(np.arange(4.0), coords=coords, dims=("station",))
            patches.append(patch)
            if in_files:
                patch.io.write(tmp_path / f"{num}.h5", "dasdae")
        spool = dc.spool(tmp_path).update() if in_files else dc.spool(patches)
        # keeps samples 1 to 3 of the first patch and 0 to 1 of the second
        out = spool.select(num=(1, 5)).sort("num").concatenate(station=None)
        assert out.unresolved_coords == ("net",)
        ends = out.load_coords().get_contents()[["net_min", "net_max"]]
        assert ends.values.tolist() == [["0w", "1y"]]
        (patch,) = out
        assert "".join(patch.get_array("station")) == labels[1:] + labels[:2]
        assert patch.get_array("net").tolist() == ["0y", "0w", "0z", "1x", "1y"]
        assert out == out[:]

    def test_unfollowed_selection(self):
        """A cut no row can follow leaves its riders unknown, never stepped."""
        coords = {
            "t": np.arange(2.0),
            "x": np.arange(10.0) ** 2,
            "r": ("x", 3 * np.arange(10.0)),
        }
        patch = dc.Patch(data=np.zeros((2, 10)), dims=("t", "x"), coords=coords)
        out = dc.spool([patch]).select(x=(4, 36))
        assert out.unresolved_coords == ("r",)
        chunked = out.chunk(t=None)
        assert chunked.get_contents()[["r_min", "r_step"]].isna().all(axis=None)
        assert chunked == dc.spool(list(chunked))

    def test_rider_of_another_dimension(self):
        """A rider of a dimension no window cuts stays known on each member."""

        def make(along):
            """A patch whose rider rides ``along``."""
            size = 10 if along == "x" else 3
            coords = {
                "t": np.arange(3.0),
                "x": np.arange(10.0),
                "r": (along, 2 * np.arange(float(size))),
            }
            patch = dc.Patch(data=np.zeros((3, 10)), dims=("t", "x"), coords=coords)
            return patch.update_attrs(tag=along)

        spool = dc.spool([make("x"), make("t")]).select(tag="t")
        out = spool.select(x=(2, 6)).chunk(x=2, keep_partial=True)
        assert out.unresolved_coords == ()
        assert out.get_contents()["r_step"].tolist() == [2.0] * len(out)

    def test_warns_once_counting_files(self, fiber_patches, tmp_path):
        """Resolving many files warns once, counting them; memory never warns."""
        start = fiber_patches[0].get_coord("time").min()
        patches = [
            fiber_patches[0].update_coords(time_min=start + np.timedelta64(10 * x, "s"))
            for x in range(20)
        ]
        for num, patch in enumerate(patches):
            dc.write(patch, tmp_path / f"{num}.h5", "DASDAE")
        view = dc.spool(tmp_path).update().select(distance=(2, 6))
        with pytest.warns(DASCoreWarning, match="labels of 20 file") as got:
            out = view.load_coords()
        assert len([x for x in got if "labels of" in str(x.message)]) == 1
        assert out.unresolved_coords == ()
        with warnings.catch_warnings():
            warnings.simplefilter("error", DASCoreWarning)
            assert dc.spool(patches).select(distance=(2, 6)).load_coords()

    def test_unknown_names_raise(self, spool):
        """Only the spool's coordinates can be loaded."""
        with pytest.raises(CoordError, match="not_a_coord"):
            spool.load_coords("not_a_coord")

    def test_fill_windows_state_no_whole_range(self):
        """A chunk of a fill states no rider range it does not load (#1715)."""

        def part(start):
            """100 samples starting `start` seconds in, with a rider along time."""
            patch = dc.get_example_patch().select(time=(0, 100), samples=True)
            time = patch.get_coord("time")
            labels = time.values - time.min() + np.datetime64("2020-01-01")
            patch = patch.update_coords(time=labels + np.timedelta64(start, "s"))
            return patch.update_coords(depth=("time", np.arange(100) + 100.0 * start))

        spool = dc.spool([part(0), part(1)])
        for conflict in ("raise", "drop", "keep_first"):
            fill = spool.fill_gaps(time=1, conflict=conflict)
            chunked = fill.chunk(time=0.25, conflict=conflict)
            rows = chunked.get_contents()
            for (_, row), patch in zip(rows.iterrows(), chunked, strict=True):
                depth = patch.get_coord("depth")
                if not pd.isnull(row["depth_min"]):
                    assert (row["depth_min"], row["depth_max"]) == (
                        depth.min(),
                        depth.max(),
                    )


@pytest.mark.wasm_skip
class TestContentsStateWhatLoads:
    """The contents state of each coordinate and attribute what the patch holds."""

    @staticmethod
    def line(x, dims=("x",), **along_x):
        """A patch along x, with more coordinates along it."""
        coords = {"x": np.asarray(x, dtype=float), "y": np.arange(2.0)}
        coords |= {name: ("x", np.asarray(y)) for name, y in along_x.items()}
        coords = {x: y for x, y in coords.items() if x in (*dims, *along_x)}
        shape = [len(coords[x]) for x in dims]
        return dc.Patch(np.zeros(shape), coords=coords, dims=dims)

    @staticmethod
    def section(start, depth=(0, 1, 2.5, 3), **attrs):
        """Ten seconds of four channels, with a depth along distance."""
        time = dc.to_datetime64(np.arange(start, start + 10))
        coords = {"time": time, "distance": np.arange(4.0)}
        coords["depth"] = ("distance", np.array(depth, dtype=float))
        return dc.Patch(np.zeros((10, 4)), coords, ("time", "distance"), attrs)

    @pytest.fixture(params=["memory", "directory"])
    def spool_of(self, request, tmp_path):
        """Return a function putting patches in memory or in files into a spool."""

        def spool(*patches):
            if request.param == "memory":
                return dc.spool(patches)
            for num, patch in enumerate(patches):
                dc.write(patch, tmp_path / f"{num}.h5", "DASDAE")
            return dc.spool(tmp_path).update()

        return spool

    @staticmethod
    def assert_stated(spool, *names):
        """Assert each row states the ends and step of ``names`` its patch holds."""
        contents = spool.get_contents()
        assert len(contents) == len(spool)
        for (_, row), patch in zip(contents.iterrows(), spool, strict=True):
            for name in names:
                coord = patch.get_coord(name)
                held = [coord.min(), coord.max(), coord.step]
                stated = [row[f"{name}_{x}"] for x in ("min", "max", "step")]
                for one, two in zip(stated, held, strict=True):
                    assert one == two or (pd.isnull(one) and pd.isnull(two))

    @pytest.mark.parametrize(
        "derive",
        [
            lambda x: x.chunk(time=None),
            lambda x: x.chunk(time=3),
            lambda x: x.concatenate(time=None),
            lambda x: x.cut(time=[[2, 14]]),
            lambda x: x.chunk(time=None).chunk(distance=2),
        ],
    )
    def test_shared_duration_attr(self, spool_of, derive):
        """A plan's outputs state an attribute which is a duration."""
        span = np.timedelta64(1500, "ms")
        spool = spool_of(self.section(0, span=span), self.section(10, span=span))
        out = derive(spool)
        assert {x.attrs.span for x in out} == {span}
        assert (out.get_contents()["span"] == span).all()
        assert len(out.select(span=span)) == len(out)
        assert not len(out.select(span=(np.timedelta64(2, "s"), None)))

    def test_differing_duration_attr(self, spool_of):
        """Patches of different durations merge as those of different texts do."""
        spans = [np.timedelta64(x, "s") for x in (1, 2)]
        spool = spool_of(*[self.section(10 * x, span=spans[x]) for x in range(2)])
        parts = spool.chunk(distance=None)
        assert len(parts) == 2
        with pytest.raises(CoordMergeError, match="span"):
            parts.chunk(time=None)
        first = spool.chunk(time=None, conflict="keep_first")
        assert first.get_contents()["span"].tolist() == [first[0].attrs.span]
        dropped = spool.chunk(time=None, conflict="drop")
        assert "span" not in dropped.get_contents()

    @pytest.mark.parametrize(
        "depths",
        [
            [(0, 1, 2.5, 3), (0, 1.5, 2.5, 3)],
            [(0, 1, 2, 3), (5, 6, 7, 8)],
            [(0, 1, 2, 3), (0, 2, 4, 6)],
        ],
    )
    def test_dropped_coordinate(self, spool_of, depths):
        """A coordinate a merge dropped has no columns, whatever its ranges share."""
        spool = spool_of(*[self.section(10 * x, depths[x]) for x in range(2)])
        with pytest.warns(DASCoreWarning, match="depth"):
            out = spool.chunk(time=None, conflict="drop")
            (patch,) = out
        assert "depth" not in patch.coords.coord_map
        assert not [x for x in out.get_contents() if x.startswith("depth")]
        first = spool.chunk(time=None, conflict="keep_first").get_contents()
        ends = first[["depth_min", "depth_max"]]
        assert ends.values.tolist() == [[depths[0][0], depths[0][-1]]]

    def test_kept_coordinate_and_attr_like_one(self, spool_of):
        """A coordinate all share stays, as does an attribute named like a range."""
        parts = [self.section(x, channel_step=2.0) for x in (0, 10)]
        out = spool_of(*parts).chunk(time=None, conflict="drop")
        self.assert_stated(out, "depth", "distance")
        assert out.get_contents()["channel_step"].tolist() == [2.0]

    @pytest.mark.parametrize(
        "derive",
        [
            lambda x: x.chunk(time=None),
            lambda x: x.chunk(time=5),
            lambda x: x.concatenate(time=None),
            lambda x: x.cut(time=[[0, 20]]),
            lambda x: x.fill_gaps(time=None),
            lambda x: x.snap_coords("time", reverse=True),
        ],
    )
    def test_attr_named_like_a_range_of_another_patch(self, spool_of, derive):
        """An attribute stays though a patch left out has a coordinate of its name."""
        channel = ("distance", np.arange(4.0))
        other = self.section(20).update_coords(channel=channel)
        spool = spool_of(self.section(0, channel_step=2.0), other)
        out = derive(spool.select(channel_step=2.0))
        assert {x.attrs.channel_step for x in out} == {2.0}
        assert (out.get_contents()["channel_step"] == 2.0).all()
        assert len(out.select(channel_step=2.0)) == len(out)

    @pytest.mark.parametrize("reverse", (False, True))
    @pytest.mark.parametrize("x", ([9.5, 8, 7, 6, 5], [5, 4, 3, 2, 1], [1, 2, 3, 4, 5]))
    def test_snap_turns_riders(self, spool_of, x, reverse):
        """A snap which turns a dimension round turns what lies along it."""
        riders = {
            "depth": [0.0, 2, 4, 6, 8],
            "uneven": [0.0, 1, 5, 6, 9],
            "when": dc.to_datetime64(np.arange(5)),
            "word": np.array(list("abcde")),
        }
        spool = spool_of(self.line(x, ("x", "y"), **riders))
        for view in (spool, spool.select(x=(1, 4), samples=True)):
            for coords in ((), ("x",)):
                out = view.snap_coords(*coords, reverse=reverse)
                self.assert_stated(out, "x", "depth", "when", "y")
                assert out == dc.spool(list(out))
        # what is known of a turned rider places a later selection
        out = spool.snap_coords("x", reverse=reverse).select(depth=(2, 6))
        self.assert_stated(out, "x", "depth", "when")

    def test_snap_reads_no_rider_needlessly(self, spool_of, monkeypatch):
        """
        A snap which turns nothing round leaves the riders to the index.

        A performance guard (rule C): reading them changes no output.
        """
        spool = spool_of(self.line([1, 2, 3, 4, 5.5], depth=[0.0, 2, 4, 6, 8]))
        read, asked = spool_module._source_manager, []

        def spy(resolver, row, files, projection=None):
            asked.append(projection)
            return read(resolver, row, files, projection)

        monkeypatch.setattr(spool_module, "_source_manager", spy)
        self.assert_stated(spool.snap_coords("x"), "x", "depth")
        assert asked == ["x"]

    @pytest.mark.parametrize(
        "derive",
        [
            lambda x: x.cut(x=[[1, 6]]),
            lambda x: x.cut(x=[[0, 2], [3, 8]]),
            lambda x: x.chunk(x=4),
            lambda x: x.select(x=(1, 6)),
            lambda x: x.select(x=(2, None), relative=True),
            lambda x: x.select(x=(2, 7), samples=True).cut(x=[[3, 5]]),
        ],
    )
    def test_load_coords_after_fill(self, spool_of, derive):
        """Riders cut after a fill which filled nothing are read (#1715)."""
        spool = spool_of(
            self.line(np.arange(5), depth=[0, 1, 1.5, 3, 4]),
            self.line(np.arange(5, 9), depth=[5, 6, 6.5, 8]),
        )
        out = derive(spool.fill_gaps(x=None))
        assert out.unresolved_coords == ("depth",)
        known = out.load_coords()
        assert known.unresolved_coords == ()
        self.assert_stated(known, "x", "depth")

    def test_filled_riders_stay_unknown(self, spool_of):
        """Riders of an output holding filled samples stay unknown."""
        spool = spool_of(
            self.line(np.arange(5), depth=[0, 1, 1.5, 3, 4]),
            self.line(np.arange(7, 11), depth=[5, 6, 6.5, 8]),
        )
        # as many labels are left as the two patches hold
        out = spool.fill_gaps(x=None).select(x=(1, 9))
        assert out.load_coords().unresolved_coords == ("depth",)


class TestSelectAfterTrimOnExactGrid:
    """Selections after a trim on an exact grid count from its samples."""

    start = np.datetime64("2020-01-01")

    @pytest.fixture(scope="class")
    def grid_patch(self):
        """The example patch on a 1024 Hz grid with a utc coordinate on time."""
        patch = dc.get_example_patch()
        shape = (patch.shape[patch.get_axis("time")],)
        time = get_coord(start=self.start, step=(1, 1024), shape=shape)
        utc = self.start + np.timedelta64(5, "s")
        utc = get_coord(start=utc, step=(1, 1024), shape=shape)
        return patch.update_coords(time=time).update_coords(utc=("time", utc))

    @pytest.fixture(scope="class", params=["memory", "directory"])
    def grid_spool(self, request, grid_patch, tmp_path_factory):
        """The grid patch in an in-memory and in a directory spool."""
        if request.param == "memory":
            return dc.spool([grid_patch])
        path = tmp_path_factory.mktemp("exact_grid_trim")
        dc.write(grid_patch, path / "grid.h5", "DASDAE")
        return dc.spool(path).update()

    def _ms(self, value):
        """A time this many milliseconds after the start."""
        return self.start + np.timedelta64(value, "ms")

    def test_samples_after_value_select(self, grid_spool):
        """Sample positions count from the samples a value selection kept."""
        trimmed = grid_spool.select(time=(self._ms(100), self._ms(300)))
        for name in ("time", "utc"):
            out = trimmed.select(**{name: (10, 20)}, samples=True)
            _assert_contents_match_patches(out, ["time", "utc"])

    def test_rider_after_value_select(self, grid_spool):
        """A coordinate trimmed earlier still trims with a later selection."""
        trimmed = grid_spool.select(time=(self._ms(100), self._ms(300)))
        out = trimmed.select(utc=(self._ms(5150), None))
        _assert_contents_match_patches(out, ["time"])
        trimmed = grid_spool.select(utc=(self._ms(5100), None))
        out = trimmed.select(time=(None, self._ms(250)))
        _assert_contents_match_patches(out, ["utc"])

    def test_samples_after_range_between_samples(self, grid_spool):
        """A range holding no sample leaves the patch out (#1703)."""
        inside = self.start + np.timedelta64(100_100, "us")
        trimmed = grid_spool.select(time=(self._ms(100), inside))
        for name in ("time", "utc"):
            out = trimmed.select(**{name: (0, 1)}, samples=True)
            assert len(out.get_contents()) == len(out) == len(list(out)) == 0


class TestSelectSharedDimensionManyPatches:
    """Rows alike but for when they start are each trimmed from their own start."""

    start = np.datetime64("2020-01-01")

    @pytest.fixture(scope="class", params=["memory", "directory"])
    def staggered_spool(self, request, tmp_path_factory):
        """Patches on a 1024 Hz grid, 20 s apart, one of them shorter."""
        base = dc.get_example_patch()
        shape = (base.shape[base.get_axis("time")],)
        sensor = 1000.0 + 2 * np.arange(base.shape[base.get_axis("distance")])
        patches = []
        for num in range(4):
            start = self.start + np.timedelta64(20 * num, "s")
            time = get_coord(start=start, step=(1, 1024), shape=shape)
            utc = get_coord(
                start=start + np.timedelta64(5, "s"), step=(1, 1024), shape=shape
            )
            patch = base.update_coords(time=time).update_coords(
                utc=("time", utc), sensor=("distance", sensor)
            )
            patches.append(patch)
        patches[2] = patches[2].select(time=(0, 600), samples=True)
        if request.param == "memory":
            return dc.spool(patches)
        path = tmp_path_factory.mktemp("staggered")
        for num, patch in enumerate(patches):
            dc.write(patch, path / f"patch_{num}.h5", "DASDAE")
        return dc.spool(path).update()

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"time": (10, 300), "samples": True},
            {"utc": (10, -20), "samples": True},
            {"time": (0.25, -0.125), "relative": True},
            {"utc": (0.25, 0.5), "relative": True},
            {"distance": (10, 20)},
            {"sensor": (10, 21), "samples": True},
        ],
    )
    def test_contents_match_patches(self, staggered_spool, kwargs):
        """Each row is trimmed from its own start, not its group's."""
        out = staggered_spool.select(**kwargs)
        assert len(out) == len(staggered_spool)
        _assert_contents_match_patches(out, ["time", "utc", "distance", "sensor"])

    def test_value_select_across_patches(self, staggered_spool):
        """Rows cut at different places are trimmed apart."""
        low = self.start + np.timedelta64(500, "ms")
        high = self.start + np.timedelta64(20_250, "ms")
        out = staggered_spool.select(time=(low, high))
        assert len(out) == 2
        _assert_contents_match_patches(out, ["utc"])
        again = out.select(utc=(5, 100), samples=True)
        _assert_contents_match_patches(again, ["time", "utc"])


def _assert_contents_hold_patches(spool, names):
    """Each row advertises a range of each named coordinate holding what loads."""
    contents = spool.get_contents()
    assert len(contents) == len(spool)
    for (_, row), patch in zip(contents.iterrows(), spool, strict=True):
        for name in names:
            coord = patch.get_coord(name)
            assert row[f"{name}_min"] <= coord.min()
            assert row[f"{name}_max"] >= coord.max()


@pytest.mark.wasm_skip
class TestSelectSharedDimensionHoldsWhatLoads:
    """No coordinate on a selected dimension is advertised short of what loads."""

    def _spool(self, **coords):
        """The example patch with the given arrays along distance."""
        patch = dc.get_example_patch()
        size = patch.shape[patch.get_axis("distance")]
        arrays = {name: make(np.arange(size)) for name, make in coords.items()}
        distance = arrays.pop("distance", None)
        if distance is not None:
            patch = patch.update_coords(distance=distance)
        riders = {name: ("distance", array) for name, array in arrays.items()}
        return dc.spool([patch.update_coords(**riders)])

    def test_float32_labels(self):
        """Labels stored as float32 are not the ones a start and step rebuild."""
        spool = self._spool(
            distance=lambda x: (0.3 + 1.1 * x).astype(np.float32),
            sensor=lambda x: (100.3 - 0.7 * x).astype(np.float32),
        )
        patch = spool[0]
        distance, sensor = patch.get_array("distance"), patch.get_array("sensor")
        names = ["distance", "sensor"]
        _assert_contents_hold_patches(spool.select(sensor=(50.0, 80.0)), names)
        for num in range(0, len(distance) - 10, 29):
            out = spool.select(distance=(distance[num], distance[num + 10]))
            _assert_contents_hold_patches(out, names)
            out = spool.select(sensor=(sensor[num + 10], sensor[num]))
            _assert_contents_hold_patches(out, names)

    def test_chained_on_rounded_labels(self):
        """A second selection counts from the samples the first really left."""
        spool = self._spool(
            distance=lambda x: np.linspace(0, 0.7 * (len(x) - 1), len(x)),
            sensor=lambda x: np.linspace(0, 3.3 * (len(x) - 1), len(x)),
        )
        patch = spool[0]
        distance, sensor = patch.get_array("distance"), patch.get_array("sensor")
        first = spool.select(distance=(distance[62], distance[243]))
        names = ["distance", "sensor"]
        _assert_contents_hold_patches(first, names)
        for name in names:
            out = first.select(**{name: (2, -2)}, samples=True)
            _assert_contents_hold_patches(out, names)
        # the end sample itself is still found by its stored label
        end = first.select(sensor=(None, sensor[62]))
        assert len(end.get_contents()) == len(end) == 1

    def test_samples_after_an_unfollowed_selection(self):
        """Samples counted after a selection no row can follow state riders unknown."""
        arc = np.array([0, 1, 3, 6, 10, 15, 21, 28, 36, 45], dtype=np.float64)
        patch = dc.get_example_patch().select(distance=(0, 10), samples=True)
        patch = patch.update_coords(distance=np.arange(10.0))
        patch = patch.update_coords(
            sensor=("distance", 1000 + 2 * np.arange(10.0)), arc=("distance", arc)
        )
        out = dc.spool([patch]).select(arc=(6, 28))
        out = out.select(distance=(1, 3), samples=True)
        _assert_contents_hold_patches(out, ["distance"])
        assert out.unresolved_coords == ("arc", "sensor")
        _assert_contents_hold_patches(out.load_coords(), ["sensor", "arc"])
        assert np.array_equal(out[0].get_array("sensor"), [1008, 1010])
        assert len(out.select(sensor=(1007, 1011)).get_contents()) == 1

    @pytest.mark.parametrize("first", [{"relative": True}, {}])
    def test_samples_after_values(self, first):
        """Samples counted after a value or relative selection hold what loads."""
        spool = self._spool(sensor=lambda x: 1000.0 + 2 * x)
        out = spool.select(distance=(10.5, 40.2), **first)
        for name in ("distance", "sensor"):
            again = out.select(**{name: (3, -4)}, samples=True)
            _assert_contents_hold_patches(again, ["distance", "sensor"])

    def test_two_coordinates_in_one_call(self):
        """Two coordinates named together are both cut, in either order."""
        spool = self._spool(sensor=lambda x: 1000.0 + 2 * x)
        bounds = {"sensor": (1021, 1099), "distance": (15.5, 30.2)}
        names = ["distance", "sensor"]
        one = spool.select(**bounds)
        other = spool.select(**dict(reversed(bounds.items())))
        _assert_contents_hold_patches(one, names)
        columns = [f"{x}_{end}" for x in names for end in ("min", "max")]
        assert one.get_contents()[columns].equals(other.get_contents()[columns])
        # neither is advertised past the range it was itself selected to
        row = one.get_contents().iloc[0]
        for name, (low, high) in bounds.items():
            assert low <= row[f"{name}_min"] <= row[f"{name}_max"] <= high
        # samples one of the two excluded are not advertised
        assert len(one.select(distance=(40, 45)).get_contents()) == 0

    @pytest.mark.parametrize("second", [(15, -15), (30, None)])
    def test_relative_after_a_bound_near_a_sample(self, second):
        """A relative cut counts from the sample the bound left first."""
        spool = self._spool(distance=lambda x: x * 1.0, sensor=lambda x: 1000.0 + 2 * x)
        # within three float allowances of sample 10
        out = spool.select(distance=(9.999998, 40))
        out = out.select(distance=second, relative=True)
        _assert_contents_match_patches(out, ["distance", "sensor"])

    def test_patch_without_the_rider(self):
        """A patch lacking the rider leaves its neighbours' rows their own."""
        base = dc.get_example_patch()
        sensor = 1000.0 + 2 * np.arange(base.shape[base.get_axis("distance")])
        duration = base.get_coord("time").max() - base.get_coord("time").min()
        patches = []
        for num in range(3):
            shifted = base.update_coords(
                time_min=base.get_coord("time").min() + 2 * num * duration
            )
            if num != 1:
                shifted = shifted.update_coords(sensor=("distance", sensor))
            patches.append(shifted)
        out = dc.spool(patches).select(distance=(10, 20))
        contents = out.get_contents()
        assert len(contents) == 3
        for (_, row), patch in zip(contents.iterrows(), out, strict=True):
            if "sensor" not in patch.coords.coord_map:
                assert pd.isna(row["sensor_min"])
                continue
            coord = patch.get_coord("sensor")
            assert row["sensor_min"] <= coord.min() <= coord.max() <= row["sensor_max"]
            assert row["sensor_max"] - row["sensor_min"] < 25


@pytest.mark.wasm_skip
class TestFloatEndsStateWhatLoads:
    """A float end a row rebuilds holds the label that loads (#1678, #1692)."""

    @pytest.fixture(params=["directory", "memory"])
    def spool_of(self, request, tmp_path):
        """Make a directory or a memory spool of the patches given."""

        def _make(*patches):
            if request.param == "memory":
                return dc.spool(list(patches))
            for num, patch in enumerate(patches):
                dc.write(patch, tmp_path / f"p{num}.h5", "DASDAE")
            return dc.spool(tmp_path).update(progress=None)

        return _make

    @staticmethod
    def _states_what_loads(view, names):
        """Each row holds what it loads, and the view equals its loaded twin."""
        _assert_contents_hold_patches(view, names)
        assert view == dc.spool(list(view))

    @pytest.fixture()
    def rider(self, spool_of):
        """A spool of one patch with lat riding distance, on whole numbers."""
        distance = np.arange(5.0)
        coords = {"distance": distance, "lat": ("distance", 40 + 10 * distance)}
        patch = dc.Patch(data=np.zeros(5), coords=coords, dims=("distance",))
        return spool_of(patch)

    @pytest.mark.parametrize(
        "kwargs, ends",
        [
            ({"lat": (50, 70)}, [1, 3, 50, 70]),
            ({"distance": (1, 3)}, [1, 3, 50, 70]),
            # a bound just past a label leaves it out of both coordinates
            ({"lat": (50.5, 70)}, [2, 3, 60, 70]),
            ({"distance": (1.05, 3)}, [2, 3, 60, 70]),
            ({"distance": (2, 2)}, [2, 2, 60, 60]),
        ],
    )
    def test_riders_state_their_labels(self, rider, kwargs, ends):
        """A grid needing no rounding states every coordinate's labels."""
        view = rider.select(**kwargs)
        columns = ["distance_min", "distance_max", "lat_min", "lat_max"]
        assert view.get_contents()[columns].values.tolist() == [ends]
        assert view == dc.spool(list(view))

    def test_selection_of_a_cut_patch(self, spool_of):
        """A patch cut from a longer grid counts its labels from that grid."""
        distance = -15.335 + np.arange(18) * 0.3
        coords = {"distance": distance}
        parent = dc.Patch(data=np.zeros(18), coords=coords, dims=("distance",))
        spool = spool_of(parent.isel(distance=slice(1, 16)))
        self._states_what_loads(spool.select(distance=(-13.7, -12)), ["distance"])

    @pytest.mark.parametrize("cut", [slice(None), slice(1, 16)])
    def test_chunk_outputs(self, spool_of, cut):
        """Chunk outputs of a float grid hold the labels each loads."""
        distance = -15.335 + np.arange(18) * 1.1
        coords = {"distance": distance}
        patch = dc.Patch(data=np.zeros(18), coords=coords, dims=("distance",))
        chunked = spool_of(patch.isel(distance=cut)).chunk(distance=3.85)
        self._states_what_loads(chunked, ["distance"])

    @pytest.fixture(params=["recorded", "unrecorded"])
    def cut_grid(self, request, spool_of):
        """
        Make a spool of two consecutive parts of one float grid: float64, or
        float32 on a python step the index records no terms for.
        """

        def _make(count, first, cut, last):
            if request.param == "recorded":
                coord = -38.449 + np.arange(count) * 2.111
            else:
                start, shape = np.float32(-38.449), (count,)
                coord = dc.get_coord(start=start, step=2.111, shape=shape)
            data = np.arange(count, dtype=np.float64)
            coords = {"distance": coord}
            parent = dc.Patch(data=data, coords=coords, dims=("distance",))
            cuts = ((first, cut), (cut, last))
            return spool_of(*(parent.isel(distance=slice(*x)) for x in cuts))

        return _make

    def test_chunk_across_files_cut_from_one_grid(self, cut_grid):
        """Files cut from the stretch's own grid name what they load (#1697)."""
        spool = cut_grid(7, 0, 3, 7)
        chunked = spool.chunk(distance=5.0, keep_partial=True)
        self._states_what_loads(chunked, ["distance"])
        # named, not just alike: other data with the same rows differs
        assert chunked != dc.spool([x * 2 for x in chunked])

    @pytest.mark.parametrize(
        "cuts, derive",
        [
            # an output joining the two files
            ((7, 0, 3, 7), lambda x: x.chunk(distance=10.0, keep_partial=True)),
            # a re-chunk of such outputs
            (
                (19, 0, 8, 19),
                lambda x: x.chunk(distance=3.5 * 2.111, keep_partial=True).chunk(
                    distance=4.5 * 2.111, keep_partial=True
                ),
            ),
            # files cut from a longer grid than the stretch's
            ((13, 3, 6, 10), lambda x: x.chunk(distance=5.0, keep_partial=True)),
            # a stretch starting inside a file
            (
                (7, 0, 3, 7),
                lambda x: x.select(distance=(-37, None)).chunk(
                    distance=5.0, keep_partial=True
                ),
            ),
        ],
    )
    def test_chunks_of_files_cut_from_one_grid(self, cut_grid, cuts, derive):
        """Chunks of files cut from one grid equal what they load (#1697)."""
        chunked = derive(cut_grid(*cuts))
        self._states_what_loads(chunked, ["distance"])

    def test_rider_on_a_grid_at_its_precision(self):
        """Labels a float32 ulp apart are followed sample for sample."""
        distance = (1e7 + np.arange(100)).astype(np.float32)
        coords = {"distance": distance, "lat": ("distance", np.arange(100.0))}
        patch = dc.Patch(data=np.zeros(100), coords=coords, dims=("distance",))
        view = dc.spool([patch]).select(distance=(10000030, 10000050))
        assert view.get_contents()[["lat_min", "lat_max"]].values.tolist() == [[30, 50]]
        assert view == dc.spool(list(view))

    @pytest.mark.parametrize(
        "bounds",
        [(None, None), (1e7 + 10, 1e7 + 100), (1e7 + 10.3, 1e7 + 100.7)],
    )
    def test_chunk_on_a_grid_at_its_precision(self, spool_of, bounds):
        """Windows on labels a float32 ulp apart hold their own samples (#1716)."""
        distance = (1e7 + np.arange(120)).astype(np.float32)
        coords = {"distance": distance}
        patch = dc.Patch(data=np.zeros(120), coords=coords, dims=("distance",))
        view = spool_of(patch).select(distance=bounds)
        chunked = view.chunk(distance=7, keep_partial=True)
        self._states_what_loads(chunked, ["distance"])
        loaded = np.concatenate([x.get_array("distance") for x in chunked])
        assert np.array_equal(loaded, view[0].get_array("distance"))

    @pytest.fixture()
    def float32_half(self, spool_of):
        """A spool of one patch on float32 labels half a unit apart."""
        distance = (np.arange(120) * 0.5).astype(np.float32)
        coords = {"distance": distance}
        patch = dc.Patch(data=np.zeros(120), coords=coords, dims=("distance",))
        return spool_of(patch)

    @pytest.mark.parametrize(
        "kwargs, ends",
        [
            ({"distance": (4.8, 50.2)}, [5.0, 50.0]),
            ({"distance": (1.2, -2.3), "relative": True}, [1.5, 57.0]),
        ],
    )
    def test_float32_selection_states_samples(self, float32_half, kwargs, ends):
        """A selection on float32 labels needing no rounding states its samples."""
        view = float32_half.select(**kwargs)
        columns = ["distance_min", "distance_max"]
        assert view.get_contents()[columns].values.tolist() == [ends]
        self._states_what_loads(view, ["distance"])

    def test_float32_selection_between_samples(self, float32_half):
        """A float32 range holding no sample keeps no patch to count or load."""
        view = float32_half.select(distance=(5.1, 5.3))
        assert len(view) == len(list(view)) == 0

    def test_chunk_after_float32_selection(self, float32_half):
        """A chunk after a float32 selection counts only its samples (#1728)."""
        view = float32_half.select(distance=(4.8, 50.2))
        chunked = view.chunk(distance=3.5, keep_partial=True)
        assert len(chunked) == 13  # 91 samples, 7 to a window
        self._states_what_loads(chunked, ["distance"])
        loaded = np.concatenate([x.get_array("distance") for x in chunked])
        assert np.array_equal(loaded, view[0].get_array("distance"))

    def test_rounded_float32_states_samples(self, spool_of):
        """Float32 labels needing rounding in float32 state the samples kept too."""
        distance = (np.arange(1000) * 0.1).astype(np.float32)
        coords = {"distance": distance}
        patch = dc.Patch(data=np.arange(1000), coords=coords, dims=("distance",))
        view = spool_of(patch).select(distance=(1.05, 2.05))
        columns = ["distance_min", "distance_max"]
        ends = [float(distance[11]), float(distance[20])]
        assert view.get_contents()[columns].values.tolist() == [ends]
        assert view[0].data.tolist() == list(range(11, 21))

    @pytest.mark.parametrize(
        "labels, cut, size, pad",
        [
            # float32 labels near zero round as labels near 1000 do
            ((-1000.3 + np.arange(11000) * 0.1).astype(np.float32), 10003, 100, 0),
            ((-1000.3 + np.arange(11000) * 0.1).astype(np.float32), 10004, 990, 0),
            ((-1000.3 + np.arange(18001) * 0.1).astype(np.float32), 10003, 1401, 0),
            ((-100.3 + np.arange(2000) * 0.1).astype(np.float32), 987, 715, 0),
            (-100.3 + np.arange(2000) * 0.1, 1003, 100, 0.01),
        ],
    )
    def test_cut_from_a_grid_crossing_zero(self, spool_of, labels, cut, size, pad):
        """A patch cut near zero from a longer grid holds what loads, chunked too."""
        coords = {"distance": labels}
        data = np.arange(len(labels))
        parent = dc.Patch(data=data, coords=coords, dims=("distance",))
        patch = parent.isel(distance=slice(cut, cut + size))
        first, last = patch.get_array("distance")[[1, 10]].tolist()
        view = spool_of(patch).select(distance=(first - pad, last + pad))
        assert view[0].data.tolist() == list(range(cut + 1, cut + 11))
        _assert_contents_hold_patches(view, ["distance"])
        for value in (first, last):
            assert len(view.select(distance=(value, value))) == 1
        chunked = view.chunk(distance=0.35, keep_partial=True)
        loaded = np.concatenate([x.data for x in chunked])
        assert np.array_equal(loaded, view[0].data)

    @pytest.mark.parametrize(
        "labels, cut, derive",
        [
            # every fifth float32 label 0.3 apart, on a step of 1.5
            (
                (np.arange(100) * 0.3).astype(np.float32),
                slice(None, None, 5),
                lambda x: x.chunk(distance=4.5, keep_partial=True),
            ),
            (
                (-1000.3 + np.arange(11000) * 0.1).astype(np.float32),
                slice(10003, None, 5),
                lambda x: x.select(distance=(1, 4)),
            ),
            # float64 labels rounded to an eighth near 1e15, descending
            (
                1e15 + np.arange(30) * 1.1,
                slice(None, None, -1),
                lambda x: x.select(distance=(1e15 + 1.625, 1e15 + 11.5)),
            ),
        ],
    )
    def test_slice_whose_step_needs_no_rounding(self, spool_of, labels, cut, derive):
        """A slice keeping a rounded grid's labels holds them, its step exact."""
        coords = {"distance": labels}
        data = np.arange(len(labels))
        patch = dc.Patch(data=data, coords=coords, dims=("distance",)).isel(
            distance=cut
        )
        view = derive(spool_of(patch))
        _assert_contents_hold_patches(view, ["distance"])
        for found in view:
            for value in found.get_array("distance")[[0, -1]].tolist():
                assert len(view.select(distance=(value, value))) >= 1
        chunked = view.chunk(distance=3.3, keep_partial=True)
        loaded = np.concatenate([x.data for x in chunked])
        assert np.array_equal(loaded, np.concatenate([x.data for x in view]))

    def test_rider_slice_whose_step_needs_no_rounding(self, spool_of):
        """A float32 rider sliced to an exact step holds its rounded labels."""
        lat = ("distance", (np.arange(100) * 0.3).astype(np.float32))
        coords = {"distance": np.arange(100), "lat": lat}
        patch = dc.Patch(data=np.arange(100), coords=coords, dims=("distance",))
        view = spool_of(patch.isel(distance=slice(None, None, 5)))
        view = view.select(distance=(5, 45))
        _assert_contents_hold_patches(view, ["lat"])
        last = float(view[0].get_array("lat")[-1])
        assert len(view.select(lat=(last, last))) == 1

    @pytest.mark.parametrize(
        "labels, cut",
        [
            (
                (-3294 + np.arange(11000) * 0.3).astype(np.float32),
                slice(10985, None, 7),
            ),
            ((-35 + np.arange(100) * 0.7).astype(np.float32), slice(45, 60, 7)),
        ],
    )
    def test_slice_whose_ends_need_no_rounding(self, spool_of, labels, cut):
        """
        A slice whose start, step and ends need no rounding keeps its parent's
        rounding between them, so selecting a middle label finds and states it.
        """
        coords = {"distance": labels}
        data = np.arange(len(labels))
        patch = dc.Patch(data=data, coords=coords, dims=("distance",)).isel(
            distance=cut
        )
        value = float(patch.get_array("distance")[1])
        view = spool_of(patch).select(distance=(value, value))
        assert view[0].data.tolist() == [data[cut][1]]
        assert view.get_contents()["distance_min"].tolist() == [value]

    @staticmethod
    def _states_exactly(view, name="distance", find=True):
        """
        Each row states the first and last labels it loads, a selection of
        either finds it, and the view equals the patches it loads.
        """
        contents = view.get_contents()
        assert len(contents) == len(view)
        for (_, row), patch in zip(contents.iterrows(), view, strict=True):
            labels = patch.get_array(name)
            ends = [float(labels.min()), float(labels.max())]
            assert [row[f"{name}_min"], row[f"{name}_max"]] == ends
            for end in ends if find else ():
                assert len(view.select(**{name: (end, end)}))
        assert view == dc.spool(list(view))

    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    @pytest.mark.parametrize(
        "cut, start",
        [
            (slice(10003, 10103), -1000.3),  # near zero, far from its start
            (slice(503, 603), 1000.3),
            (slice(None, None, -1), -1000.3),
        ],
    )
    def test_cut_states_its_samples(self, spool_of, dtype, cut, start):
        """
        A range between samples of a grid cut from a longer one states the
        samples inside it (#1728), and a chunk of it neither drops nor
        repeats one.
        """
        labels = (start + np.arange(11000) * 0.1).astype(dtype)
        coords = {"distance": labels}
        parent = dc.Patch(data=np.arange(11000), coords=coords, dims=("distance",))
        patch = parent.isel(distance=cut)
        labels = patch.get_array("distance").astype(np.float64)
        ordered = np.sort(labels)
        low, high = ordered[7] + 0.037, ordered[41] + 0.041
        view = spool_of(patch).select(distance=(low, high))
        inside = patch.data[(labels >= low) & (labels <= high)]
        assert view[0].data.tolist() == inside.tolist()
        self._states_exactly(view)
        chunked = view.chunk(distance=0.35, keep_partial=True)
        loaded = np.concatenate([x.data for x in chunked])
        assert sorted(loaded) == sorted(inside)
        self._states_exactly(chunked, find=False)

    def test_selection_of_a_plan(self, spool_of):
        """A plan's outputs keep the grid of a coordinate it left alone."""
        labels = (-1000.3 + np.arange(11000) * 0.1).astype(np.float32)
        start, step = np.datetime64("2020-01-01"), np.timedelta64(1, "s")
        time = dc.get_coord(start=start, step=step, shape=(6,))
        coords = {"distance": labels, "time": time}
        parent = dc.Patch(
            data=np.zeros((11000, 6)), coords=coords, dims=("distance", "time")
        )
        patch = parent.isel(distance=slice(10003, 10103))
        chunked = spool_of(patch).chunk(time=np.timedelta64(2, "s"))
        ordered = np.sort(patch.get_array("distance").astype(np.float64))
        view = chunked.select(distance=(ordered[7] + 0.037, ordered[41] + 0.041))
        self._states_exactly(view, find=False)

    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    @pytest.mark.parametrize("cut", [slice(None), slice(10004, 10994)])
    def test_rider_states_its_samples(self, spool_of, dtype, cut):
        """A float rider, whole or cut from a longer grid, states what loads."""
        lat = (-1000.3 + np.arange(11000) * 0.1).astype(dtype)
        coords = {"distance": np.arange(11000), "lat": ("distance", lat)}
        parent = dc.Patch(data=np.arange(11000), coords=coords, dims=("distance",))
        patch = parent.isel(distance=cut)
        first = patch.get_array("distance")[0]
        view = spool_of(patch).select(distance=(first + 1, first + 10))
        self._states_exactly(view, "lat")

    def test_float32_and_float64_on_equal_terms(self, spool_of):
        """Grids of equal terms in float32 and float64 each keep their labels."""
        patches = []
        for dtype in (np.float32, np.float64):
            step = dtype(np.float32(0.1))
            coord = dc.get_coord(start=dtype(0), step=step, shape=(100,))
            coords = {"distance": coord}
            patches.append(
                dc.Patch(data=np.arange(100), coords=coords, dims=("distance",))
            )
        value = float(patches[1].get_array("distance")[90])
        view = spool_of(*patches).select(distance=(value, value))
        assert [x.data.tolist() for x in view] == [[90], [90]]

    def test_float64_on_a_float32_step(self, spool_of):
        """Float64 labels a float32 step spaces are found where they are."""
        coord = dc.get_coord(start=np.float64(0), step=np.float32(0.1), shape=(1000,))
        coords = {"distance": coord}
        patch = dc.Patch(data=np.arange(1000), coords=coords, dims=("distance",))
        spool = spool_of(patch)
        value = float(spool[0].get_array("distance")[900])
        view = spool.select(distance=(value, value))
        assert [x.data.tolist() for x in view] == [[900]]

    def test_cut_rounding_at_its_grids_scale(self, spool_of):
        """A cut near zero of a grid of labels near 2e6 rounds as they do."""
        start, step = np.float32(-2000000.1), np.float32(0.1)
        coord = dc.get_coord(start=start, step=step, shape=(20000001,))[-1000:]
        coords = {"distance": coord}
        patch = dc.Patch(data=np.arange(1000), coords=coords, dims=("distance",))
        view = spool_of(patch).select(distance=(-100.0, -100.0))
        assert [x.data.tolist() for x in view] == [[1]]

    def test_chunk_of_rounded_float32_selection(self, spool_of):
        """A grid whose ends end in zero bits chunks as its loaded twin does."""
        distance = (np.arange(11) * 0.1).astype(np.float32)
        coords = {"distance": distance}
        patch = dc.Patch(data=np.arange(11), coords=coords, dims=("distance",))
        view = spool_of(patch).select(distance=(0.12, 0.88))
        chunked = view.chunk(distance=0.35, keep_partial=True)
        assert [len(x.data) for x in chunked] == [4, 3]
        self._states_exactly(chunked, find=False)

    @pytest.mark.parametrize(
        "distance, first, last",
        [
            (0.1 * np.arange(10), (0.1, 0.5), (0.1, 0.6)),
            # labels a float32 ulp apart, where the allowance spans samples
            (
                (1e7 + np.arange(20)).astype(np.float32),
                (1e7 + 2, 1e7 + 10),
                (1e7 + 2, 1e7 + 11),
            ),
        ],
    )
    def test_ends_a_sample_apart_differ(self, distance, first, last):
        """Float ends compare within the float allowance, never a sample."""
        coords = {"distance": distance}
        patch = dc.Patch(
            data=np.zeros(len(distance)), coords=coords, dims=("distance",)
        )
        spool = dc.spool([patch])
        assert spool.select(distance=first) != spool.select(distance=last)


class TestUnselect:
    """Tests for removing the patches a selection would keep."""

    def test_complements_select(self, diverse_spool):
        """Every patch is in exactly one of the two halves."""
        kept = diverse_spool.select(tag="some_tag")
        dropped = diverse_spool.unselect(tag="some_tag")
        assert len(kept) + len(dropped) == len(diverse_spool)
        assert kept.get_contents()["tag"].eq("some_tag").all()
        assert not dropped.get_contents()["tag"].eq("some_tag").any()

    def test_removes_the_matches(self, diverse_spool):
        """What comes back is what the selection would not have kept."""
        out = diverse_spool.unselect(tag="some_tag")
        assert len(out), "an empty result would pass the check below"
        for patch in out:
            assert patch.attrs["tag"] != "some_tag"

    def test_selector_shapes(self, diverse_spool):
        """A keyword means what it means in select, then is negated."""
        keys = {"DAS2.R2D1..RAW", "DAS3.R2D1..RAW"}
        out = diverse_spool.unselect(acquisition_key=keys)
        assert len(out), "an empty result would pass the check below"
        for patch in out:
            assert patch.attrs["acquisition_key"] not in keys
        wild = diverse_spool.unselect(tag="some*")
        for patch in wild:
            assert not patch.attrs["tag"].startswith("some")

    def test_attrs_namespace(self, diverse_spool):
        """The explicit namespace form works as it does in select."""
        out = diverse_spool.unselect(_attrs={"tag": "some_tag"})
        assert len(out) == len(diverse_spool.unselect(tag="some_tag"))

    def test_matching_nothing_keeps_everything(self, diverse_spool):
        """Removing what is not there removes nothing."""
        assert len(diverse_spool.unselect(tag="not_a_tag")) == len(diverse_spool)

    def test_matching_everything_keeps_nothing(self, random_spool):
        """And removing what is all of it leaves an empty spool."""
        assert len(random_spool.unselect(tag="*")) == 0

    def test_coordinates_raise(self, diverse_spool):
        """
        A coordinate complement is subdivision, which this cannot do yet.

        Selecting on a coordinate trims each patch, so removing a range
        cuts every patch into the pieces outside it -- one patch becoming
        two -- rather than choosing between patches.
        """
        with pytest.raises(InvalidSpoolQueryError, match="unselect cannot take"):
            diverse_spool.unselect(time=("2020-01-03", None))
        with pytest.raises(InvalidSpoolQueryError, match="unselect cannot take"):
            diverse_spool.unselect(_coords={"time": ("2020-01-03", None)})

    def test_unknown_name_raises(self, diverse_spool):
        """A misspelling is one here too."""
        with pytest.raises(InvalidSpoolQueryError, match="neither an attribute"):
            diverse_spool.unselect(not_a_name=1)

    @pytest.mark.parametrize("flag", ["samples", "relative"])
    def test_samples_relative_are_not_attributes(self, diverse_spool, flag):
        """The select flags are keywords, refused when True."""
        out = diverse_spool.unselect(tag="some_tag", **{flag: False})
        assert len(out) == len(diverse_spool.unselect(tag="some_tag"))
        with pytest.raises(ParameterError, match="does not support samples"):
            diverse_spool.unselect(tag="some_tag", **{flag: True})

    def test_composes(self, diverse_spool):
        """A spool with patches removed is a spool."""
        tags = diverse_spool.get_contents()["tag"].tolist()
        removed = {"some_tag", "random"}
        out = diverse_spool.unselect(tag="some_tag").unselect(tag="random")
        assert len(out) == sum(x not in removed for x in tags)
        for patch in out:
            assert patch.attrs["tag"] not in removed

    def test_complements_within_a_window(self, diverse_spool):
        """
        A window fixes which rows are present, not which ones match.

        The complement of a selection over a windowed spool is the rest
        of the window, not nothing.
        """
        window = diverse_spool[2:8]
        tags = window.get_contents()["tag"].tolist()
        for tag in set(tags):
            expected = sum(x != tag for x in tags)
            assert len(window.unselect(tag=tag)) == expected
        assert len(window.unselect(tag="not_a_tag")) == len(window)

    def test_original_is_unchanged(self, diverse_spool):
        """As everywhere else, the spool it came from is left alone."""
        before = len(diverse_spool)
        diverse_spool.unselect(tag="some_tag")
        assert len(diverse_spool) == before

    def test_empty_spool_names_nothing(self):
        """A spool with no patches stays empty, exactly as for select."""
        assert len(dc.spool([]).unselect(tag="anything")) == 0

    def test_naming_nothing_raises(self, diverse_spool):
        """Emptying a spool is not something to guess at."""
        with pytest.raises(ParameterError, match="needs something to remove"):
            diverse_spool.unselect()

    def test_naming_only_a_no_op_raises(self, diverse_spool):
        """
        A no-op selector names nothing to remove either.

        `select(tag=None)` is the whole spool, so its complement is an
        empty one; that is the same guess bare `unselect()` refuses.
        """
        for empty in (None, ...):
            with pytest.raises(ParameterError, match="needs something to remove"):
                diverse_spool.unselect(tag=empty)

    def test_coords_tag_form_raises(self, diverse_spool):
        """The tag form names bare kwargs, and is refused the same way."""
        with pytest.raises(InvalidSpoolQueryError, match="unselect cannot take"):
            diverse_spool.unselect(_coords="time", time=("2020-01-03", None))


class TestSort:
    """Tests for sorting spools."""

    def test_sorting_attr_not_exists(self, diverse_spool):
        """Test sorting by an attribute that does not exist in the DataFrame."""
        expected_str = "Cannot sort by 'dummy_attribute'"
        with pytest.raises(ParameterError, match=expected_str):
            diverse_spool.sort("dummy_attribute")

    def test_sorting_refusal_names_spools_own(self):
        """The refusal lists what this spool can sort by, not a fixed name."""
        patch = dc.Patch(data=np.zeros(3), coords={"x": np.arange(3.0)}, dims=("x",))
        with pytest.raises(ParameterError, match=r"coordinates: \['x'\]") as info:
            dc.spool([patch]).sort("depth")
        assert "time" not in str(info.value)

    def test_sorting_attr_exists(self, diverse_spool):
        """Test sorting by an attribute that exists in the DataFrame."""
        sorted_spool = diverse_spool.sort("time_min")
        df = sorted_spool.get_contents()
        assert df["time_min"].is_monotonic_increasing

    def test_sorted_spool_iteration_matches_sorted_contents(self, diverse_spool):
        """Sorting should reorder loaded patches, not just the contents dataframe."""
        sorted_spool = diverse_spool.sort("time_min")
        patch_time_mins = [patch.get_coord("time").min() for patch in sorted_spool]
        assert patch_time_mins == sorted(patch_time_mins)

    def test_sorting_attr_time(self, diverse_spool):
        """Test sorting by the 'time' attribute that that may not be in the df."""
        sorted_spool = diverse_spool.sort("time")
        df = sorted_spool.get_contents()
        assert df["time_min"].is_monotonic_increasing

    def test_sorting_attr_distance(self, diverse_spool):
        """Test sorting by the 'distance' attribute that may not exist in the df."""
        sorted_spool = diverse_spool.sort("distance")
        df = sorted_spool.get_contents()
        assert df["distance_min"].is_monotonic_increasing


class TestOrder:
    """A spool, and a sum of spools, keep the order asked for last."""

    @pytest.fixture(params=["memory", "files", "file"])
    def lettered(self, request, tmp_path):
        """Patches b, d, a and c, in the order of their labels."""
        patches = [
            dc.Patch(np.arange(3), {"x": np.arange(3.0) + 5 * i}, ("x",), {"tag": x})
            for i, x in enumerate("bdac")
        ]
        if request.param == "memory":
            return dc.spool(patches)
        if request.param == "file":
            dc.write(dc.spool(patches), tmp_path / "all.h5", "dasdae")
            return dc.spool(tmp_path / "all.h5").sort("x")
        for patch in patches:
            patch.io.write(tmp_path / f"{patch.attrs.tag}.h5", "dasdae")
        return dc.spool(tmp_path).update(progress=None).sort("x")

    @pytest.fixture()
    def other(self):
        """A spool of the patch z."""
        patch = dc.Patch(np.arange(3), {"x": np.arange(3.0) + 90}, ("x",))
        return dc.spool([patch.update_attrs(tag="z")])

    @staticmethod
    def _tags(spool):
        """The tags as they load, which the contents state in the same order."""
        tags = "".join(x.attrs.tag for x in spool)
        assert "".join(spool.get_contents()["tag"]) == tags
        return tags

    def test_sorted_then_reversed(self, lettered):
        """A reversed slice of a sorted spool stays reversed in what follows."""
        out = lettered.sort("tag")[::-1]
        assert self._tags(out) == "dcba"
        assert out[0].attrs.tag == "d"
        assert self._tags(out[1:3]) == "cb"
        assert self._tags(out.select(tag="[ac]")) == "ca"
        assert [self._tags(x) for x in out.split(size=2)] == ["dc", "ba"]
        assert self._tags(out.sort("x")) == "bdac"

    def test_sorted_then_array(self, lettered):
        """An array picks patches of a sorted spool in its own order."""
        out = lettered.sort("tag")[np.array([3, 0, 1])]
        assert self._tags(out) == "dab"

    def test_sum(self, lettered, other):
        """A sum lists the patches of each spool as that spool does."""
        by_tag = lettered.sort("tag")
        assert self._tags(by_tag + other) == "abcdz"
        assert self._tags(by_tag[::-1] + other) == "dcbaz"
        assert self._tags(other + lettered[::-1]) == "zcadb"
        out = by_tag[np.array([2, 1, 0])].select(tag="[ab]") + other
        assert self._tags(out) == "baz"
        assert self._tags((lettered[::-1] + other)[::-1]) == "zbdac"

    def test_sum_in_between(self, lettered, other):
        """A sum of a sum, whose spools share patches, holds each once."""
        out = lettered[:1] + other + lettered[::-1]
        assert self._tags(out) == "bzcad"
        assert self._tags(pickle.loads(pickle.dumps(out))) == "bzcad"
        assert self._tags(lettered.sort("tag") + lettered) == "abcd"

    def test_sum_keeps_holes(self, other):
        """A patch that a sort and labels leave whole keeps its runs in a sum."""
        runs = [dc.get_coord(data=np.arange(3.0) + x) for x in (0, 10)]
        coords = {"x": dc.core.concat_coords(*runs), "flag": ("x", ["a"] * 6)}
        spool = dc.spool([dc.Patch(np.zeros(6), coords, ("x",))])
        whole = spool.sort("x").select(flag="a")
        assert len((whole + other).select(x=(4, 6))) == 0
        assert len(whole + spool) == 1

    def test_sum_with_emptied(self, lettered, tmp_path):
        """A spool which holds nothing brings no way of reading a file along."""
        path = tmp_path / "one.h5"
        lettered[0].io.write(path, "dasdae")
        empty = dc.spool(path, snap=False).sort("tag")[:0]
        assert len(empty + dc.spool(path, snap=True)) == 1

    def test_slice_after_loss(self, lettered, tmp_path):
        """Positions of a sorted slice count the files a folder still has."""
        folder = tmp_path / "folder"
        folder.mkdir()
        for patch in lettered:
            patch.io.write(folder / f"{patch.attrs.tag}.h5", "dasdae")
        spool = dc.spool(folder).update(progress=None)
        out = spool.sort("tag")[:]
        (folder / "a.h5").unlink()
        spool.update(progress=None)
        assert self._tags(out[:1]) == out[0].attrs.tag == "b"
        assert self._tags(out + dc.spool([])) == "bcd"


class TestSplit:
    """Tests splitting spools into smaller spools."""

    @pytest.fixture(scope="class")
    def split_10(self, random_spool_len_10):
        """Split the spools using spool size."""
        spools = tuple(random_spool_len_10.split(size=3))
        return spools

    @pytest.mark.parametrize("kwargs", [{"size": 1, "count": 2}, {}])
    def test_needs_exactly_one_parameter(self, random_spool, kwargs):
        """Ensure split raises unless exactly one of size/count is given."""
        msg = "requires exactly one of size or count"
        with pytest.raises(ParameterError, match=msg):
            list(random_spool.split(**kwargs))

    def test_spool_size(self, split_10):
        """Ensure spool size can be split."""
        # because there are 10 patches in the spool its len should be 4
        assert len(split_10) == 4
        for i in range(3):
            assert len(split_10[i]) == 3
        assert len(split_10[-1]) == 1

    def test_yielded_spools_indexable(self, split_10):
        """Ensure we can pull the first patch from each spool."""
        for spool in split_10:
            patch = spool[0]
            assert isinstance(patch, dc.Patch)

    def test_uneven_size(self, random_spool):
        """Ensure a size which doesn't divide evenly leaves a short last spool."""
        split = list(random_spool.split(size=2))
        assert len(split) == 2
        assert len(split[0]) == 2
        assert len(split[1]) == 1

    @pytest.mark.parametrize("kwargs", [{"size": 0}, {"size": -1}, {"count": 0}])
    def test_non_positive_raises(self, random_spool, kwargs):
        """A size or count of zero or less would never finish yielding."""
        msg = "requires a positive size or count"
        with pytest.raises(ParameterError, match=msg):
            list(random_spool.split(**kwargs))

    @pytest.mark.parametrize("kwargs", [{"size": 2.5}, {"count": 1.5}])
    def test_non_integral_raises(self, random_spool, kwargs):
        """A size or count counts patches or spools, so is a whole number."""
        (name,) = kwargs
        with pytest.raises(ParameterError, match=f"{name} to be a whole number"):
            list(random_spool.split(**kwargs))

    @pytest.mark.parametrize("kwargs", [{"count": np.inf}, {"size": np.inf}])
    def test_infinite_raises(self, random_spool, kwargs):
        """An infinite count or size is no whole number, so is refused by name."""
        (name,) = kwargs
        with pytest.raises(ParameterError, match=f"{name} to be a whole number"):
            # Bounded: an infinite count once yielded empty spools forever.
            list(islice(random_spool.split(**kwargs), 3))

    def test_whole_float_size(self, random_spool_len_10):
        """A float holding a whole number is that number."""
        split = list(random_spool_len_10.split(size=3.0))
        assert [len(x) for x in split] == [3, 3, 3, 1]

    def test_spool_count(self, random_spool_len_10):
        """Ensure we can split based on the desired number of spools."""
        split = list(random_spool_len_10.split(count=3))
        assert len(split) == 3
        assert sum(len(x) for x in split) == 10


class TestMap:
    """Test for mapping spool contents onto functions."""

    @pytest.fixture(scope="class")
    def thread_client(self):
        """A ThreadPoolExecutor."""
        return ThreadPoolExecutor()

    @pytest.fixture(scope="class")
    def proc_client(self):
        """A ProcessPoolExecutor."""
        try:
            return ProcessPoolExecutor()
        except (PermissionError, OSError, RuntimeError) as exc:
            pytest.skip(f"ProcessPoolExecutor unavailable: {exc}")

    @pytest.fixture(params=["partial", "callable_object", "processor"])
    def nameless_callable(self, request):
        """A callable with no `__name__`, of each kind DASCore makes."""
        callables = {
            "partial": functools.partial(_gigo),
            "callable_object": _CallableObject(),
            "processor": Abs(),
        }
        return callables[request.param]

    def test_simple(self, random_spool):
        """Simplest case for mapping a function on all patches."""
        out = list(random_spool.map(lambda x: x))
        assert len(out) == len(random_spool)
        assert dc.spool(out) == random_spool

    def test_non_patch_return(self, random_spool):
        """Ensure outputs don't have to be patches."""
        out = list(random_spool.map(lambda x: np.max(x.data)))
        for val in out:
            assert isinstance(val, np.float64)

    def test_dummy_client(self, random_spool):
        """Ensure a client arguments works."""
        out = list(random_spool.map(lambda x: x, client=_SerialClient()))
        assert len(out) == len(random_spool)
        assert dc.spool(out) == random_spool

    @pytest.mark.concurrency
    def test_thread_client(self, random_spool, thread_client):
        """Ensure a thread client works."""
        out = list(random_spool.map(lambda x: x, client=thread_client))
        assert len(out) == len(random_spool)
        assert dc.spool(out) == random_spool

    def test_process_client(self, random_spool, proc_client):
        """Ensure process pool also works."""
        out = list(random_spool.map(_gigo, client=proc_client))
        assert len(out) == len(random_spool)
        assert dc.spool(out) == random_spool

    def test_callable_without_name(self, random_spool, nameless_callable):
        """A callable with no `__name__` can be mapped."""
        out = list(random_spool.map(nameless_callable))
        assert len(out) == len(random_spool)

    def test_callable_without_name_client(self, random_spool, nameless_callable):
        """A client maps a nameless callable; the worker builds the label."""
        out = list(random_spool.map(nameless_callable, client=_SerialClient()))
        assert len(out) == len(random_spool)

    def test_map_docstring(self, random_spool):
        """Ensure the docstring examples work."""
        results_list = list(
            random_spool.chunk(time=5).map(lambda x: np.std(x.data, axis=0))
        )
        out = np.stack(results_list, axis=-1)
        assert out.size

    def test_map_docs(self, random_spool):
        """Test the doc code for map."""

        def get_dist_max(patch):
            """Function which will be mapped to each patch in spool."""
            return patch.select(time=10, samples=True)

        out = list(random_spool.chunk(time=5, overlap=1).map(get_dist_max))
        new_spool = dc.spool(out)
        merged = new_spool.chunk(time=None)
        assert merged
        assert isinstance(merged[0], dc.Patch)


class TestGetSpool:
    """Test getting spool from various sources."""

    def test_spool_from_spool(self, random_spool):
        """Ensure a spool is valid input to get spool."""
        out = dc.spool(random_spool)
        for p1, p2 in zip(out, random_spool):
            assert p1.equals(p2)

    def test_spool_from_patch_sequence(self, random_spool):
        """Ensure a list of patches returns a spool."""
        spool_list = dc.spool(list(random_spool))
        spool_tuple = dc.spool(tuple(random_spool))
        for p1, p2, p3 in zip(spool_tuple, spool_list, random_spool):
            assert p1.equals(p2)
            assert p2.equals(p3)

    def test_register_new_type(self, random_patch):
        """Other packages can teach dc.spool a new input type."""

        class Holder:
            def __init__(self, patch):
                self.patch = patch

        @dc.spool.register(Holder)
        def _from_holder(obj, **kwargs):
            return dc.spool([obj.patch])

        assert dc.spool.dispatch(Holder) is _from_holder
        out = dc.spool(Holder(random_patch))
        assert len(out) == 1
        assert out[0].equals(random_patch)

    def test_spool_from_single_file(self, terra15_das_example_path):
        """Ensure a single file path returns a spool."""
        out1 = dc.spool(terra15_das_example_path)
        assert isinstance(out1, BaseSpool)
        # ensure format works.
        out2 = dc.spool(terra15_das_example_path, file_format="terra15")
        assert isinstance(out2, BaseSpool)
        assert len(out1) == len(out2)

    def test_single_file_format_probed_once(self, terra15_das_example_path):
        """
        Opening one file sniffs its format once.

        A performance guard (rule C): a second sniff opens the file again,
        which for a remote source is a second round trip, and finds the same
        format, so the calls into the format's own `get_format` are counted.
        """
        fmt, version = dc.get_format(terra15_das_example_path)
        manager = dc.io.FiberIO.manager
        fiber_io = type(manager.get_fiberio(format=fmt, version=version))
        with mock.patch.object(
            fiber_io, "get_format", autospec=True, side_effect=fiber_io.get_format
        ) as probe:
            # Inside the block: a spool which sniffs while it builds rows
            # lazily would otherwise slip past the count.
            assert len(dc.spool(terra15_das_example_path))
        assert probe.call_count == 1

    def test_update_rereads_a_rewritten_format(self, tmp_path):
        """A file rewritten in another format is re-sniffed, not assumed."""
        path = tmp_path / "patch.h5"
        patch = dc.get_example_patch()
        patch.io.write(path, "dasdae")
        spool = dc.spool(path)
        assert len(spool) == 1
        path.unlink()
        patch.io.write(path, "pickle")
        updated = spool.update()
        assert len(updated) == 1
        assert updated[0].equals(patch)

    def test_stated_format_is_believed(self, terra15_das_example_path):
        """
        A stated format is used as given, as dc.read and dc.scan use it.

        Naming a format the file is not therefore yields what that reader
        makes of the file rather than an error, which is the contract the
        other two entry points already have.

        An engine test (rule E): dc.spool checks a stated format against
        the file first, so only the single-file constructor believes one.
        """
        spool = Spool._from_file(terra15_das_example_path, "DASDAE", "1")
        assert len(spool) == 0
        with pytest.raises(UnknownFiberFormatError):
            Spool._from_file(terra15_das_example_path, "not_a_format", "1")

    def test_non_existent_file_raises(self):
        """A path that doesn't exist should raise."""
        with pytest.raises(Exception, match="get spool from"):
            dc.spool("here_or_there?")

    def test_spool_from_example_uri(self, terra15_das_example_path):
        """An examples:// name should behave like the path it names."""
        out = dc.spool("examples://terra15_das_1_trimmed.hdf5")
        expected = dc.spool(terra15_das_example_path)
        assert isinstance(out, BaseSpool)
        assert len(out) == len(expected)
        assert out[0].equals(expected[0])

    def test_generated_example_uri_raises(self):
        """A generated example has no file, so the error says where to look."""
        with pytest.raises(UnknownExampleError, match="get_example_spool"):
            dc.spool("examples://random_das")

    def test_non_supported_type_raises(self):
        """A type that can't contain patches should raise."""
        with pytest.raises(Exception, match="not get spool from"):
            dc.spool(1.2)

    def test_file_spool(self, random_spool, tmp_path_factory):
        """
        Both formats construct file spools from data-less metadata.
        Pickle must deserialize to inspect metadata, but the spool does
        not retain those sample arrays.
        """
        path = tmp_path_factory.mktemp("file_spoolin")
        dasdae_path = path / "patch.h5"
        pickle_path = path / "patch.pkl"
        dc.write(random_spool, dasdae_path, "dasdae")
        dc.write(random_spool, pickle_path, "pickle")
        assert len(dc.spool(dasdae_path)) == len(random_spool)

        pickle_spool = dc.spool(pickle_path)
        assert len(pickle_spool) == len(random_spool)
        for loaded, expected in zip(pickle_spool, random_spool, strict=True):
            np.testing.assert_array_equal(loaded.data, expected.data)


class TestSpoolSnap:
    """A file spool reads its patches under the snap it was opened with."""

    @pytest.fixture(scope="class")
    def exact(self, terra15_das_example_path):
        """The file's patch with its stored time labels."""
        return dc.read(terra15_das_example_path, snap=False)[0]

    def test_rows_and_patches_follow_snap(self, terra15_das_example_path, exact):
        """Scanned rows and loaded patches both keep the stored labels."""
        spool = dc.spool(terra15_das_example_path, snap=False)
        default = dc.read(terra15_das_example_path)[0]
        assert exact.get_coord("time") != default.get_coord("time")
        assert spool[0].get_coord("time") == exact.get_coord("time")
        contents = spool.get_contents()
        assert contents["time_max"].iloc[0] == exact.get_coord("time").max()

    def test_snap_survives_chunk_update_and_pickle(
        self, terra15_das_example_path, exact
    ):
        """Derived and refreshed spools still read the stored labels."""
        spool = dc.spool(terra15_das_example_path, snap=False)
        others = (
            spool.chunk(time=None),
            spool.update(),
            copy.deepcopy(spool),
            dc.spool([dc.get_example_patch()]) + spool,
        )
        for other in others:
            patch = next(x for x in other if x.dims == exact.dims)
            assert patch.get_coord("time") == exact.get_coord("time")

    def test_one_file_under_two_snaps_does_not_combine(self, terra15_das_example_path):
        """Rows of one file read under two snaps cannot share a resolver."""
        exact = dc.spool(terra15_das_example_path, snap=False)
        with pytest.raises(ParameterError, match="snap"):
            exact + dc.spool(terra15_das_example_path)
        # spellings of the format's default are one snap
        default = dc.spool(terra15_das_example_path)
        combined = default + dc.spool(terra15_das_example_path, snap="time")
        assert combined[0].get_coord("time") == default[0].get_coord("time")

    def test_explicit_ranges_follow_snap(self, terra15_das_example_path, exact):
        """A range selection plans on the labels the spool's patches hold."""
        spool = dc.spool(terra15_das_example_path, snap=False)
        labels = exact.get_coord("time").values
        bounds = np.array([[labels[100], labels[200]]])
        out = spool.select(time=bounds)[0]
        assert out.equals(exact.select(time=(labels[100], labels[200])))


@pytest.fixture(scope="module")
def terra15_exact(terra15_das_example_path):
    """The Terra15 example's patch with its stored time labels."""
    return dc.read(terra15_das_example_path, snap=False)[0]


class TestDirectorySpoolSnap:
    """A directory index records the snap and max_shift it was scanned under."""

    @pytest.fixture()
    def directory(self, terra15_das_example_path, tmp_path):
        """A directory holding a copy of the Terra15 example file."""
        shutil.copy(terra15_das_example_path, tmp_path / "terra15.hdf5")
        return tmp_path

    def test_rows_and_patches_follow_snap(self, directory, terra15_exact):
        """Scanned rows and loaded patches both keep the stored labels."""
        spool = dc.spool(directory, snap=False).update()
        assert spool[0].get_coord("time") == terra15_exact.get_coord("time")
        contents = spool.get_contents()
        assert contents["time_max"].iloc[0] == terra15_exact.get_coord("time").max()
        # the index records the snap, so opening under it again keeps it
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            dc.spool(directory, snap=False)

    def test_another_snap_rescans(self, directory, terra15_exact):
        """Opened with another snap, the index is rebuilt; with the same, kept."""
        default = dc.spool(directory).update()
        assert default[0].get_coord("time") != terra15_exact.get_coord("time")
        with pytest.warns(UserWarning, match="rescanning"):
            spool = dc.spool(directory, snap=False)
        assert spool[0].get_coord("time") == terra15_exact.get_coord("time")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            again = dc.spool(directory, snap=False).update()
        assert again[0].get_coord("time") == terra15_exact.get_coord("time")

    def test_another_max_shift_rescans(self, directory):
        """The max_shift readers judge grids by is part of the decode."""
        dc.spool(directory).update()
        with dc.config_context(max_shift=0.3):
            with pytest.warns(UserWarning, match="rescanning"):
                dc.spool(directory).update()
            # the rescan recorded the new max_shift, so it is not redone
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                dc.spool(directory)

    def test_derived_spools_keep_the_snap(self, directory, terra15_exact):
        """Chunked and concatenated directory spools read under its snap."""
        spool = dc.spool(directory, snap=False).update()
        for derived in (spool.chunk(time=None), spool.concatenate(time=None)):
            patch = derived[0]
            assert patch.get_coord("time") == terra15_exact.get_coord("time")

    def test_lazy_reads_keep_the_snap(self, directory, terra15_exact):
        """A range plan reading coordinates reads them under the index's snap."""
        spool = dc.spool(directory, snap=False).update()
        labels = terra15_exact.get_coord("time").values
        out = spool.select(time=np.array([[labels[100], labels[200]]]))[0]
        assert out.equals(terra15_exact.select(time=(labels[100], labels[200])))

    def test_spools_opened_under_two_snaps_before_scanning(self, directory):
        """The index is scanned under the snap it records, whichever opened it."""
        first = dc.spool(directory)
        second = dc.spool(directory, snap=False)
        first.update()
        with pytest.warns(UserWarning, match="rescanning"):
            second.update()
        # the index now records snap=False, so opening under it rescans nothing
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            reopened = dc.spool(directory, snap=False)
        assert not reopened.get_contents()["time_step"].notna().any()

    def test_directory_and_file_under_two_snaps(self, directory):
        """A directory and one of its files read under two snaps do not combine."""
        path = directory / "terra15.hdf5"
        with pytest.raises(ParameterError, match="snap"):
            dc.spool(directory, snap=False).update() + dc.spool(path)
        with pytest.warns(UserWarning, match="rescanning"):
            default = dc.spool(directory)
        assert len(default + dc.spool(path)) == 1


class TestSpoolBehaviorOptionalImports:
    """
    Tests for spool behavior when handling optional formats which require
    optional dependencies.

    Essentially, if the spool is specific to the file (eg spool("file"))
    it should raise. If it is applied on a directory with such files
    (eg spool("directory/with/bad/files")) it should give a warning.
    """

    # The string to match against the warning/error.
    _msg = "found files that can be read if additional"

    @pytest.fixture(scope="function", autouse=True)
    def monkey_patch_segy(self, hide_module):
        """Make segyio look uninstalled."""
        hide_module("segyio")

    @pytest.fixture(scope="class")
    def segy_file_path(self, tmp_path_factory):
        """
        Create a directory structure like this:

        optional_import_test
        - h5_simple_1.h5
        - segy_only
          - small_channel_patch.sgy
        """
        dir_path = tmp_path_factory.mktemp("optional_import_test")
        simple_path = fetch("h5_simple_1.h5")
        shutil.copy(simple_path, dir_path)

        segy_only_path = dir_path / "segy_only"
        segy_only_path.mkdir(exist_ok=True, parents=True)
        segy_path = fetch("small_channel_patch.sgy")
        shutil.copy(segy_path, segy_only_path)
        return segy_only_path / segy_path.name

    def test_spool_on_directory_no_other_files(self, segy_file_path):
        """Ensure a directory with no other readable files raises."""
        with pytest.raises(MissingOptionalDependencyError, match=self._msg):
            dc.spool(segy_file_path.parent).update()

    def test_spool_on_single_file(self, segy_file_path):
        """Ensure a single file also raises."""
        with pytest.raises(MissingOptionalDependencyError, match=self._msg):
            dc.spool(segy_file_path).update()

    def test_spool_on_multiple_files(self, segy_file_path):
        """Ensure if other files exist the warning is issued."""
        top_level = segy_file_path.parent.parent
        with pytest.warns(UserWarning, match=self._msg):
            dc.spool(top_level).update()


class TestMisc:
    """Tests for misc. spool cases."""

    def test_chunk_timedelta_coord(self):
        """
        Chunking a spool whose time coordinate is timedelta64 (rather than
        datetime64) should work with a numeric chunk size (see #553).
        """
        patch = ricker_moveout()
        assert np.issubdtype(patch.get_coord("time").dtype, np.timedelta64)
        spool = dc.spool(patch)
        # Previously raised a TypeError comparing Timedelta with float.
        chunked = spool.chunk(time=0.02)
        assert len(chunked) > 1
        # The chunked patches retain the timedelta64 time coordinate.
        assert np.issubdtype(chunked[0].get_coord("time").dtype, np.timedelta64)
        # Overlap (also numeric) must work too.
        assert len(spool.chunk(time=0.02, overlap=0.005)) > 1

    def test_changed_memory_spool(self, random_patch):
        """
        Calling spool on a patch that was returned from None results in
        the spool contents reverting to original patch.
        """
        # setup patch with simple history
        patch = random_patch.pass_filter(time=(10, 20))
        assert patch.attrs.history
        # create new patch with cleared history
        new_attrs = dict(patch.attrs)
        new_attrs["history"] = []
        new_patch = patch.update(attrs=new_attrs)
        assert not new_patch.attrs.history
        # add new patch (w/ no history) to spool, get first patch out.
        spool = dc.spool([new_patch])
        assert len(spool) == 1
        # get first patch, assert it has no history
        out = spool[0]
        assert not out.attrs.history

    def test_nice_non_exist_message(self):
        """Ensure a nice message is raised for nonexistent paths. See #126."""
        with pytest.raises(InvalidSpoolError, match="may not exist"):
            dc.spool("Bad/file/path.h5")

    def test_dft_patch_access(self, random_dft_patch):
        """Ensure a dft patch can be retrieved from as spool. See #303."""
        spool = dc.spool(random_dft_patch)
        patch = spool[0]
        assert isinstance(patch, dc.Patch)


class TestSpoolCoverageEdges:
    """Cover remaining spool-machinery branches with real operations."""

    @pytest.fixture(scope="class")
    def many_contiguous(self):
        """Twelve contiguous patches (for >10-row merge handling)."""
        t0 = np.datetime64("2020-01-01", "ns")
        # Twelve is the point (the de-dup branch needs more than ten rows);
        # how much data is in each of them is not.
        shape = (10, 50)
        patch = dc.get_example_patch(time_min=t0, shape=shape)
        step = patch.get_coord("time").step
        out = [patch]
        for _ in range(11):
            nxt = dc.get_example_patch(
                time_min=out[-1].get_coord("time").max() + step, shape=shape
            )
            out.append(nxt)
        return out

    def test_equality(self):
        """Spool equality strips synthetic identity."""
        patch = dc.get_example_patch()
        left, right = dc.spool([patch]), dc.spool([patch])
        left.get_contents()  # realize so equality compares built frames
        right.get_contents()
        assert left == right

    def test_equality_of_empty_spools(self):
        """Empty spools (None frames) compare equal via the None-strip path."""
        assert Spool() == Spool()

    def test_large_merge_dedups(self, many_contiguous):
        """Merging >10 sources into one patch exercises the de-dup branch."""
        merged = dc.spool(many_contiguous).chunk(time=None)
        assert len(merged) == 1
        # 12 contiguous patches merge into one continuous coordinate.
        assert merged[0].get_coord("time").size == sum(
            p.get_coord("time").size for p in many_contiguous
        )

    def test_union_of_scanless_spool(self, tmp_path):
        """A scanless (pickle) spool wraps its read patches in a live
        catalog; union shares them like any in-memory member.
        """
        dc.get_example_patch().io.write(tmp_path / "a.pkl", "pickle")
        pickle_spool = dc.spool(tmp_path / "a.pkl")
        combined = pickle_spool + dc.spool([dc.get_example_patch(tag="other")])
        assert len(combined) == 2

    def test_union_of_chunked_spool(self, many_contiguous):
        """A chunked spool is a derived catalog; unions compose it."""
        chunked = dc.spool(many_contiguous).chunk(time=None)
        assert len(chunked) == 1 < len(many_contiguous)
        combined = chunked + dc.spool([dc.get_example_patch(tag="other")])
        assert len(combined) == 2
        assert all(isinstance(p, dc.Patch) for p in combined)

    def test_iteration_skips_unresolvable_patch(self, tmp_path):
        """A patch that fails to resolve is skipped with a #583 warning."""
        path = tmp_path / "patch.h5"
        dc.write(dc.get_example_patch(), path, "dasdae")
        spool = dc.spool(tmp_path).update()
        # The file loses its patch after indexing, so its row finds none.
        path.unlink()
        dc.write(dc.spool([]), path, "dasdae")
        with pytest.warns(UserWarning, match="Skipping patch"):
            assert list(spool) == []

    def test_derived_negative_and_bad_index(self):
        """Derived-catalog indexing handles negatives, raises out-of-bounds."""
        patches = list(dc.get_example_spool(length=2))
        derived = dc.spool(patches).concatenate(time=1)
        assert derived[-1] == derived[len(patches) - 1]
        with pytest.raises(IndexError, match="out of bounds"):
            _ = derived[len(patches)]
        with pytest.raises(IndexError, match="out of bounds"):
            _ = derived[-len(patches) - 1]

    def test_empty_memory_spool_len_iter_repr(self):
        """A bare Spool() is a valid empty spool, string and all. See #295."""
        empty = Spool()
        assert len(empty) == 0
        assert list(empty) == []
        assert "Spool" in str(empty)


@pytest.mark.wasm_skip
class TestConcatenatePartitions:
    """Spool.concatenate partitions and polices as chunk does, then joins in order."""

    @pytest.fixture
    def pair(self):
        """Two same-kind patches, the second following the first in time."""
        first = dc.get_example_patch()
        time = first.get_coord("time")
        return first, first.update_coords(time_min=time.max() + time.step)

    def test_different_kinds_land_in_separate_outputs(self, pair):
        """Kind partitions; nothing is skipped and nothing raises."""
        first, other = pair
        other = other.update_attrs(tag="other")
        with suppress_warnings(action="error"):
            out = dc.spool([first, other]).concatenate(time=None)
        assert len(out) == 2
        assert sorted(out.get_contents()["tag"]) == sorted([first.attrs.tag, "other"])
        for patch, row in zip(out, out.get_contents().to_dict("records")):
            assert patch.attrs.tag == row["tag"]
            assert patch.shape == first.shape

    def test_check_behavior_is_deprecated(self, pair):
        """The old skip-or-raise knob warns and changes nothing."""
        first, other = pair
        mixed = [first, other.update_attrs(tag="other")]
        with pytest.warns(DeprecationWarning, match="separate outputs"):
            out = dc.spool(mixed).concatenate(time=None, check_behavior="raise")
        assert len(out) == 2  # neither skipped nor refused
        # ... spells None, as it does for chunk
        assert len(dc.spool(pair).concatenate(time=...)) == 1

    def test_missing_kind_value_is_its_own_output(self, pair):
        """A member lacking the key is another kind; rows and patches agree."""
        first, other = pair
        other = other.update_attrs(acquisition_key="XX.R2D1..RAW")
        out = dc.spool([first, other]).concatenate(time=None)
        assert len(out) == 2
        keys = out.get_contents()["acquisition_key"].fillna("")
        assert sorted(keys) == ["", "XX.R2D1..RAW"]
        for patch, key in zip(out, keys):
            assert patch.attrs.acquisition_key == key
            assert patch.shape == first.shape

    def test_data_units_policed_by_conflict(self, pair):
        """Differing units conflict as in chunk; no units is a unit."""
        first, other = pair
        metres, km = first.set_units("m"), other.set_units("km")
        bare = other.set_units(None)
        for pair_ in ([metres, km], [metres, bare]):
            with pytest.raises(CoordMergeError, match="data_units"):
                dc.spool(pair_).concatenate(time=None)
        # equal units are one output, and the row says what the patch does
        out = dc.spool([metres, other.set_units("m")]).concatenate(time=None)
        assert len(out) == 1
        assert dc.get_quantity(out[0].attrs.data_units) == dc.get_quantity("m")
        assert dc.get_quantity(out.get_contents()["data_units"].iloc[0]) == (
            dc.get_quantity("m")
        )

    def test_members_convert_to_the_units_the_output_declares(self, pair):
        """A loosened policy must never splice differently scaled samples."""
        first, other = pair
        bare, km = first.set_units(None), other.set_units("km")
        metres = other.set_units("m")
        n = first.shape[first.get_axis("time")]
        for conflict in ("keep_first", "drop"):
            out = dc.spool([bare, km]).concatenate(time=None, conflict=conflict)
            assert len(out) == 1
            patch = out[0]
            # the output declares the units its samples are in ...
            assert dc.get_quantity(patch.attrs.data_units) == dc.get_quantity("km")
            # ... and the unitless member's samples are left as they were
            assert np.allclose(patch.data[:, :n], bare.data)
        # a member stated otherwise is rescaled, not spliced in raw
        out = dc.spool([km, metres]).concatenate(time=None, conflict="keep_first")
        assert np.allclose(out[0].data[:, n:], metres.data / 1000)

    def test_rows_state_the_reconciled_units(self, pair):
        """The row must declare the units assembly converts the members to."""
        first, other = pair
        bare, km = first.set_units(None), other.set_units("km")
        for conflict in ("keep_first", "drop"):
            out = dc.spool([bare, km]).concatenate(time=None, conflict=conflict)
            row_units = out.get_contents()["data_units"].iloc[0]
            assert dc.get_quantity(row_units) == dc.get_quantity("km")
            assert dc.get_quantity(out[0].attrs.data_units) == dc.get_quantity(
                row_units
            )

    def test_rows_state_the_dtype_the_conversion_produces(self, pair):
        """Converting an integer member floats it under every loosened policy."""
        first, other = pair
        km = first.new(data=first.data.astype("int32")).set_units("km")
        metres = other.new(data=other.data.astype("int32")).set_units("m")
        for conflict in ("keep_first", "drop"):
            out = dc.spool([km, metres]).concatenate(time=None, conflict=conflict)
            contents = out.get_contents()
            assert out[0].data.dtype.kind == "f"
            if "_dtype" in contents.columns:  # the relation may not state one
                assert np.dtype(contents["_dtype"].iloc[0]) == out[0].data.dtype

    def test_different_dims_partition(self, pair):
        """Other dimensions are another partition, not an error."""
        first, other = pair
        other = other.rename_coords(time="money")
        out = dc.spool([first, other]).concatenate(time=None)
        assert len(out) == 2

    def test_auxiliary_coordinates_must_agree(self, pair):
        """Coordinates are reconciled or refused; `conflict` does not police them."""
        first, other = pair
        n = first.shape[first.get_axis("distance")]
        lat_a = first.update_coords(latitude=("distance", np.arange(n) * 1.0))
        lat_b = other.update_coords(latitude=("distance", np.ones(n)))
        agree = other.update_coords(latitude=("distance", np.arange(n) * 1.0))
        joined = dc.spool([lat_a, agree]).concatenate(time=None)
        assert len(joined) == 1
        assert "latitude" in joined[0].coords.coord_map
        for conflict in ("raise", "drop", "keep_first"):
            spool = dc.spool([lat_a, lat_b]).concatenate(time=None, conflict=conflict)
            with pytest.raises(CoordMergeError, match="latitude"):
                spool[0]
        # values an envelope cannot tell apart are refused at load too
        shuffled = np.arange(n, dtype=float)
        shuffled[1], shuffled[2] = 2.0, 1.0
        lat_c = other.update_coords(latitude=("distance", shuffled))
        planned = dc.spool([lat_a, lat_c]).concatenate(time=None)
        assert len(planned) == 1
        with pytest.raises(CoordMergeError, match="latitude"):
            planned[0]

    def test_count_groups_within_partitions(self, pair):
        """Each partition's patches are grouped in order by the count."""
        first, other = pair
        time = other.get_coord("time")
        third = first.update_coords(time_min=time.max() + time.step)
        stranger = other.update_attrs(tag="other")
        out = dc.spool([first, stranger, third]).concatenate(time=2)
        assert len(out) == 2
        kinds = {(p.attrs.tag, p.shape[1]) for p in out}
        expected = {(first.attrs.tag, 2 * first.shape[1]), ("other", first.shape[1])}
        assert kinds == expected

    def test_order_follows_the_dimension(self, pair):
        """Within a partition, patches join in order of the dimension."""
        first, other = pair
        patch = dc.spool([other, first]).concatenate(time=None)[0]
        coord = patch.get_coord("time")
        assert coord.min() == first.get_coord("time").min()
        assert np.all(np.diff(coord.values.astype("int64")) > 0)

    def test_selection_before_concatenate_joins(self):
        """Coordinates a pending selection cuts alike are one, as once loaded."""
        base = dc.get_example_patch()
        time = base.get_coord("time")
        shifted = base.update_coords(time_min=time.max() + time.step, distance_min=5)
        selected = dc.spool([base, shifted]).select(distance=(5, 299))
        with suppress_warnings(action="error"):
            out = selected.concatenate(time=None)
        loaded = dc.spool(list(selected)).concatenate(time=None)
        assert len(out) == len(loaded) == 1
        assert out[0].equals(loaded[0])
        assert out[0].shape[1] == 2 * base.shape[1]

    def test_assembly_does_not_read_the_kind_config(self, pair):
        """A plan decides kind; assembly must not re-read the config later."""
        first, other = pair
        other = other.update_attrs(tag="other")
        with dc.config_context(patch_kind_attrs=("acquisition_key",)):
            # tag is not kind here, so these are one output
            out = dc.spool([first, other]).concatenate(time=None, conflict="keep_first")
            assert len(out) == 1
        # the config that built the plan is gone; the patch is still the
        # one the plan described, and its row still agrees
        assert out[0].shape[1] == 2 * first.shape[1]
        assert out[0].attrs.tag == out.get_contents()["tag"].iloc[0]

    def test_positional_check_behavior_still_works(self, pair):
        """The deprecated argument keeps its old positional slot."""
        with pytest.warns(DeprecationWarning, match="separate outputs"):
            out = dc.spool(pair).concatenate("warn", time=None)
        assert len(out) == 1

    def test_convertible_units_plan_together(self, pair):
        """Metres and centimetres along the dimension are one partition."""
        first, _ = pair
        distance = first.get_coord("distance")
        shifted = first.update_coords(distance_min=distance.max() + distance.step)
        in_cm = shifted.convert_units(distance="cm")
        out = dc.spool([first, in_cm]).concatenate(distance=None)
        assert len(out) == 1
        patch = out[0]
        assert patch.shape[0] == 2 * first.shape[0]
        assert np.all(np.diff(patch.get_coord("distance").values) > 0)

    def test_descending_data_keep_their_step(self, pair):
        """Contiguous descending members concatenate in their own direction."""
        first, _ = pair
        n = first.shape[first.get_axis("distance")]
        high = first.update_coords(distance=np.arange(2 * n - 1, n - 1, -1.0))
        low = first.update_coords(distance=np.arange(n - 1, -1, -1.0))
        out = dc.spool([low, high]).concatenate(distance=None)
        coord = out[0].get_coord("distance")
        assert coord.max() == 2 * n - 1 and coord.min() == 0
        assert np.all(np.diff(coord.values) < 0)
        assert out.get_contents()["distance_step"].iloc[0] == -1

    def test_auxiliary_name_becomes_a_dimension(self, pair):
        """Concatenating along a non-dimensional coordinate's name adds a dimension."""
        first, _ = pair
        n = first.shape[first.get_axis("distance")]
        aux = first.update_coords(sensor=("distance", np.arange(n, dtype=float)))
        out = dc.spool([aux, aux.new()]).concatenate(sensor=None)
        patch = out[0]
        assert "sensor" in patch.dims
        assert patch.shape[patch.get_axis("sensor")] == 2
        row = out.get_contents().iloc[0]
        assert "sensor" in str(row["dims"]).split(",")
        # a dimension without values claims no envelope
        assert "sensor_min" not in row.index or pd.isnull(row["sensor_min"])

    def test_string_dimension_keeps_input_order(self):
        """Labels have no orientation, so a string dimension keeps spool order."""
        base = dc.get_example_patch()
        data = base.data[:2]
        coords = {"station": np.array(["c", "d"]), "time": base.get_coord("time")}
        later = dc.Patch(data=data, coords=coords, dims=("station", "time"))
        early = later.update_coords(station=np.array(["a", "b"]))
        out = dc.spool([later, early]).concatenate(station=None)
        assert list(out[0].get_coord("station").values) == ["c", "d", "a", "b"]
        assert "station_step" not in out.get_contents().columns or pd.isnull(
            out.get_contents()["station_step"].iloc[0]
        )

    def test_irregular_descending_data_keep_input_order(self):
        """Without a step the envelopes cannot tell orientation; order is kept."""
        base = dc.get_example_patch()
        n = base.shape[base.get_axis("distance")]
        rng = np.random.default_rng(0)
        gaps = np.sort(rng.uniform(0.5, 1.5, n))[::-1].cumsum()
        high = base.update_coords(distance=2 * n + 10 - gaps)
        low = base.update_coords(distance=-gaps)
        out = dc.spool([high, low]).concatenate(distance=None)
        values = out[0].get_coord("distance").values
        assert np.all(np.diff(values) < 0)
        assert np.allclose(values[:n], high.get_coord("distance").values)

    def test_new_dimension_over_auxiliary_name_keeps_input_order(self, pair):
        """The vanishing coordinate's values do not order the new dimension."""
        first, _ = pair
        n = first.shape[first.get_axis("distance")]
        high = first.update_coords(sensor=("distance", np.arange(n) + 100.0))
        low = first.update_coords(sensor=("distance", np.arange(n) * 1.0))
        out = dc.spool([high, low]).concatenate(sensor=None)
        patch = out[0]
        axis = patch.get_axis("sensor")
        assert np.allclose(np.take(patch.data, 0, axis=axis), high.data)
        assert np.allclose(np.take(patch.data, 1, axis=axis), low.data)

    def test_later_only_coordinate_rides_along_or_is_refused(self, pair):
        """A coordinate one member lacks rides along, or refuses to be invented."""
        first, other = pair
        nd = first.shape[first.get_axis("distance")]
        nt = first.shape[first.get_axis("time")]
        lat = other.update_coords(latitude=("distance", np.arange(nd) * 1.0))
        out = dc.spool([first, lat]).concatenate(time=None)
        assert "latitude" in out[0].coords.coord_map
        assert out.get_contents()["latitude_min"].notna().all()
        # one riding the concatenated dimension has no values to ride with
        clock = other.update_coords(clock=("time", np.arange(nt) * 1.0))
        spool = dc.spool([first, clock]).concatenate(time=None)
        with pytest.raises(CoordMergeError, match="clock"):
            spool[0]

    def test_nanosecond_neighbours_keep_dimension_order(self):
        """Starts a float64 cannot tell apart still order the members."""
        base = dc.get_example_patch().select(time=(0, 10), samples=True)
        t0 = np.datetime64("2020-01-01T00:00:00.000000000")
        ticks = np.arange(10) * np.timedelta64(1, "ns")
        early = base.update_coords(time=t0 + ticks)
        late = base.update_coords(time=t0 + np.timedelta64(10, "ns") + ticks)
        out = dc.spool([late, early]).concatenate(time=None)
        values = out[0].get_coord("time").values
        assert values[0] == t0
        assert np.all(np.diff(values) > np.timedelta64(0, "ns"))

    def test_attrs_named_for_a_new_dimension_are_refused(self, pair):
        """An attr spelled like the new dimension's envelope cannot survive it."""
        first, _ = pair
        named = first.update_attrs(batch_step=3)
        with pytest.raises(ParameterError, match="batch_step"):
            dc.spool([named, named.new()]).concatenate(batch=None)

    def test_value_kinds_partition(self, pair):
        """A datetime coordinate and a numeric one of the same name stay apart."""
        first, _ = pair
        dated = first.rename_coords(time="epoch")
        nt = dated.shape[dated.get_axis("epoch")]
        numeric = dated.update_coords(epoch=np.arange(nt) * 1.0)
        out = dc.spool([dated, numeric]).concatenate(epoch=None)
        assert len(out) == 2
        kinds = {x.get_coord("epoch").values.dtype.kind for x in out}
        assert kinds == {"M", "f"}

    def test_coordinate_riding_the_dimension_is_joined(self, pair):
        """A coordinate every member carries along the dimension follows it."""
        first, other = pair
        nt = first.shape[first.get_axis("time")]
        a = first.update_coords(clock=("time", np.arange(nt) * 1.0))
        b = other.update_coords(clock=("time", np.arange(nt) * 1.0 + nt))
        out = dc.spool([a, b]).concatenate(time=None)
        patch = out[0]
        assert patch.coords.dim_map["clock"] == ("time",)
        assert np.array_equal(patch.get_array("clock"), np.arange(2 * nt) * 1.0)
        assert out.get_contents()["clock_max"].iloc[0] == 2 * nt - 1

    def test_first_row_without_step_keeps_input_order(self):
        """A later row's step does not lend the partition an orientation."""
        base = dc.get_example_patch()
        n = base.shape[base.get_axis("distance")]
        rng = np.random.default_rng(1)
        gaps = np.sort(rng.uniform(0.5, 1.5, n))[::-1].cumsum()
        irregular = base.update_coords(distance=2 * n + 10 - gaps)
        regular = base.update_coords(distance=np.arange(n)[::-1] * 1.0)
        out = dc.spool([irregular, regular]).concatenate(distance=None)
        values = out[0].get_coord("distance").values
        assert np.allclose(values[:n], irregular.get_coord("distance").values)
        assert np.all(np.diff(values) < 0)

    def test_coordinate_attached_differently_conflicts(self):
        """Equal values on different dimensions are different coordinates."""
        base = dc.get_example_patch()
        square = base.select(distance=(0, 50), samples=True)
        square = square.select(time=(0, 50), samples=True)
        t = square.get_coord("time")
        later = square.update_coords(time_min=t.max() + t.step)
        a = square.update_coords(quality=("distance", np.arange(50) * 1.0))
        b = later.update_coords(quality=("time", np.arange(50) * 1.0))
        for conflict in ("raise", "drop"):
            sp = dc.spool([a, b]).concatenate(time=None, conflict=conflict)
            with pytest.raises(CoordMergeError, match="quality"):
                sp[0]

    def test_stack_refuses_a_coordinate_attached_differently(self):
        """Stacking compares where a coordinate is attached, not just its values."""
        base = dc.get_example_patch()
        square = base.select(distance=(0, 50), samples=True)
        square = square.select(time=(0, 50), samples=True)
        a = square.update_coords(quality=("distance", np.arange(50) * 1.0))
        b = square.update_coords(quality=("time", np.arange(50) * 1.0))
        with pytest.raises(IncompatiblePatchError, match="quality"):
            dc.utils.patch.stack_patches([a, b], check_behavior="raise")

    def test_numeric_units_normalize_beside_another_kind(self, pair):
        """A text coordinate of the same name does not stop metres meeting cm."""
        first, _ = pair
        distance = first.get_coord("distance")
        shifted = first.update_coords(distance_min=distance.max() + distance.step)
        metres = first.rename_coords(distance="range")
        cm = shifted.convert_units(distance="cm").rename_coords(distance="range")
        n = first.shape[first.get_axis("distance")]
        labels = np.array([f"s{i:03d}" for i in range(n)])
        text = first.update_coords(distance=labels).rename_coords(distance="range")
        out = dc.spool([metres, cm, text]).concatenate(range=None)
        assert len(out) == 2
        joined = [x for x in out if x.shape[x.get_axis("range")] == 2 * n]
        assert len(joined) == 1

    def test_rider_units_survive(self, pair):
        """A unitful rider keeps its units; members in other spellings convert."""
        first, other = pair
        nt = first.shape[first.get_axis("time")]
        a = first.update_coords(clock=("time", np.arange(nt) * 1.0))
        a = a.convert_units(clock="s")
        b = other.update_coords(clock=("time", (np.arange(nt) + nt) * 1000.0))
        b = b.convert_units(clock="ms")
        out = dc.spool([a, b]).concatenate(time=None)[0]
        clock = out.get_coord("clock")
        assert clock.units == dc.get_quantity("s")
        assert np.allclose(clock.values, np.arange(2 * nt))
        # a unitless first member adopts the first stated units
        bare = first.update_coords(clock=("time", np.arange(nt) * 1.0))
        out = dc.spool([bare, b]).concatenate(time=None)[0]
        clock = out.get_coord("clock")
        assert clock.units == dc.get_quantity("ms")
        expected = np.concatenate([np.arange(nt), (np.arange(nt) + nt) * 1000.0])
        assert np.allclose(clock.values, expected)

    def test_holders_must_agree_before_riding_along(self, pair):
        """Two members holding one coordinate differently is a conflict."""
        first, other = pair
        third = dc.get_example_patch(
            time_min=other.get_coord("time").max() + other.get_coord("time").step
        )
        n = first.shape[first.get_axis("distance")]
        a = first.update_coords(latitude=("distance", np.arange(n) * 1.0))
        b = other.update_coords(latitude=("distance", np.ones(n)))
        spool = dc.spool([a, b, third]).concatenate(time=None)
        with pytest.raises(CoordMergeError, match="latitude"):
            spool[0]
        # holders which agree still ride along beside a member without it
        b_ok = other.update_coords(latitude=("distance", np.arange(n) * 1.0))
        out = dc.spool([a, b_ok, third]).concatenate(time=None)
        assert "latitude" in out[0].coords.coord_map

    def test_riders_are_joined_under_every_policy(self, pair):
        """`conflict` polices attrs; a rider is joined whatever it says."""
        first, other = pair
        nt = first.shape[first.get_axis("time")]
        a = first.update_coords(clock=("time", np.arange(nt) * 1.0))
        b = other.update_coords(clock=("time", np.arange(nt) * 1.0 + nt))
        for conflict in ("raise", "drop", "keep_first"):
            out = dc.spool([a, b]).concatenate(time=None, conflict=conflict)
            assert "clock" in out[0].coords.coord_map
            assert out.get_contents()["clock_max"].iloc[0] == 2 * nt - 1

    def test_rider_spellings_leave_no_envelope(self, pair):
        """Two spellings of one rider share no envelope, so none is claimed."""
        first, other = pair
        nt = first.shape[first.get_axis("time")]
        ticks = np.arange(nt) * 1.0
        a = first.update_coords(clock=("time", ticks)).convert_units(clock="s")
        b = other.update_coords(clock=("time", (ticks + nt) * 1000.0)).convert_units(
            clock="ms"
        )
        out = dc.spool([a, b]).concatenate(time=None)
        row = out.get_contents().iloc[0]
        assert pd.isnull(row["clock_min"]) and pd.isnull(row["clock_max"])
        # the patch settles it, in the spelling of its lowest member
        clock = out[0].get_coord("clock")
        assert clock.units == dc.get_quantity("s")
        assert np.allclose(clock.values, np.arange(2 * nt))

    def test_incompatible_rider_units_are_refused(self, pair):
        """Seconds beside metres cannot be joined under any policy."""
        first, other = pair
        nt = first.shape[first.get_axis("time")]
        ticks = np.arange(nt) * 1.0
        a = first.update_coords(clock=("time", ticks)).convert_units(clock="s")
        b = other.update_coords(clock=("time", ticks + nt)).convert_units(clock="m")
        for conflict in ("raise", "drop"):
            spool = dc.spool([a, b]).concatenate(time=None, conflict=conflict)
            with pytest.raises(CoordMergeError, match="clock"):
                spool[0]

    def test_rider_joins_in_the_lowest_spelling(self, pair):
        """The rider joins in the units of its lowest member, whatever the order."""
        first, other = pair
        nt = first.shape[first.get_axis("time")]
        ticks = np.arange(nt) * 1.0
        low = first.update_coords(clock=("time", ticks)).convert_units(clock="s")
        high = other.update_coords(clock=("time", (ticks + nt) * 1000)).convert_units(
            clock="ms"
        )
        out = dc.spool([high, low]).concatenate(time=None)[0]
        clock = out.get_coord("clock")
        assert clock.units == dc.get_quantity("s")
        assert np.allclose(np.sort(clock.values), np.arange(2 * nt))

    def test_contiguous_rider_keeps_its_step(self, pair):
        """A rider whose segments meet end to end is a range in the catalog too."""
        first, other = pair
        nt = first.shape[first.get_axis("time")]
        ticks = np.arange(nt) * 1.0
        a = first.update_coords(clock=("time", ticks))
        b = other.update_coords(clock=("time", ticks + nt))
        out = dc.spool([a, b]).concatenate(time=None)
        assert out.get_contents()["clock_step"].iloc[0] == 1.0
        assert out[0].get_coord("clock").step == 1.0
        # a gap between the segments leaves the joined coordinate irregular
        far = other.update_coords(clock=("time", ticks + 10 * nt))
        gapped = dc.spool([a, far]).concatenate(time=None)
        assert pd.isnull(gapped.get_contents()["clock_step"].iloc[0])
        assert gapped[0].get_coord("clock").step is None

    def test_keep_first_converts_the_data_it_labels(self, pair):
        """Keeping the first data units converts the members stated otherwise."""
        first, other = pair
        metres = first.set_units("m")
        km = other.set_units("km")
        out = dc.spool([metres, km]).concatenate(time=None, conflict="keep_first")[0]
        assert out.attrs.data_units == dc.get_quantity("m")
        nt = first.shape[first.get_axis("time")]
        assert np.allclose(out.data[:, nt:], km.data * 1000)
        assert np.allclose(out.data[:, :nt], metres.data)

    def test_rider_of_two_kinds_still_concatenates(self, pair):
        """Numeric and text rider segments join, the catalog claiming no envelope."""
        first, other = pair
        nt = first.shape[first.get_axis("time")]
        a = first.update_coords(clock=("time", np.arange(nt) * 1.0))
        words = np.array([f"t{i:04d}" for i in range(nt)])
        b = other.update_coords(clock=("time", words))
        out = dc.spool([a, b]).concatenate(time=None)
        contents = out.get_contents()
        assert "clock_min" not in contents.columns or pd.isnull(
            contents["clock_min"].iloc[0]
        )
        assert out[0].get_array("clock").shape == (2 * nt,)

    def test_descending_rider_keeps_its_sign(self, pair):
        """A descending rider is described as descending, not as ascending."""
        first, other = pair
        nt = first.shape[first.get_axis("time")]
        ticks = np.arange(nt) * 1.0
        a = first.update_coords(clock=("time", (2 * nt - 1) - ticks))
        b = other.update_coords(clock=("time", (nt - 1) - ticks))
        out = dc.spool([a, b]).concatenate(time=None)
        assert out.get_contents()["clock_step"].iloc[0] == -1.0
        assert out[0].get_coord("clock").step == -1.0

    def test_the_dimension_keeps_its_units(self, pair):
        """The joined dimension is spelled as the catalog says it is."""
        first, other = pair
        n = first.shape[first.get_axis("distance")]
        a = first.update_coords(distance=np.arange(n) * 1.0).convert_units(distance="m")
        b = other.update_coords(distance=(np.arange(n) + n) * 1.0).convert_units(
            distance="m"
        )
        out = dc.spool([a, b]).concatenate(distance=None)
        assert out.get_contents()["distance_units"].iloc[0] == "m"
        assert out[0].get_coord("distance").units == dc.get_quantity("m")
        # a member with no values along it states no units and adopts them
        blank = first.update_coords(distance=get_coord(shape=(n,)))
        out = dc.spool([blank, a]).concatenate(distance=None)
        assert out.get_contents()["distance_units"].iloc[0] == "m"
        assert out[0].get_coord("distance").units == dc.get_quantity("m")

    def test_value_less_member_joins_a_dated_dimension(self, pair):
        """Placeholders take the kind the stated members use."""
        first, _ = pair
        dated = first.rename_coords(time="stamp")
        nt = dated.shape[dated.get_axis("stamp")]
        blank = dated.update_coords(stamp=get_coord(shape=(nt,)))
        out = dc.spool([blank, dated]).concatenate(stamp=None)
        stamp = out[0].get_coord("stamp")
        assert stamp.dtype == dated.get_coord("stamp").dtype
        assert stamp.shape == (2 * nt,)

    def test_keep_first_dtype_follows_the_conversion(self, pair):
        """Converting an integer member to another unit floats it."""
        first, other = pair
        ints = first.new(data=first.data.astype("int32")).set_units("m")
        km = other.new(data=other.data.astype("int32")).set_units("km")
        out = dc.spool([ints, km]).concatenate(time=None, conflict="keep_first")
        assert out[0].data.dtype.kind == "f"
        contents = out.get_contents()
        if "_dtype" in contents.columns:  # the relation may not state one
            assert np.dtype(contents["_dtype"].iloc[0]) == out[0].data.dtype

    def test_all_null_rider_is_not_partial(self, pair):
        """A rider every member states, though all its values are NaN, stays."""
        first, other = pair
        nt = first.shape[first.get_axis("time")]
        a = first.update_coords(clock=("time", np.full(nt, np.nan)))
        b = other.update_coords(clock=("time", np.full(nt, np.nan)))
        out = dc.spool([a, b]).concatenate(time=None)
        assert "clock" in out[0].coords.coord_map
        # the catalog names it too, rather than denying a coordinate the
        # patch will have: selecting on it is not refused as unknown
        assert len(out.select(clock=(None, None))) == 1

    def test_value_less_dimension_reaches_the_catalog(self, pair):
        """A blank dimension is named by the catalog and joined by the patch."""
        first, other = pair
        blank_a, blank_b = first.mean("time"), other.mean("time")
        out = dc.spool([blank_a, blank_b]).concatenate(time=None)
        assert len(out.select(time=(None, None))) == 1
        assert out[0].shape[out[0].get_axis("time")] == 2
        # what identity such an output carries is pinned in test_plan.py

    def test_all_null_rider_is_named_without_claims(self, pair):
        """A rider nobody gives values keeps its identity and claims nothing."""
        first, other = pair
        nt = first.shape[first.get_axis("time")]
        blank = np.full(nt, np.nan)
        a = first.update_coords(clock=("time", blank)).convert_units(clock="s")
        b = other.update_coords(clock=("time", blank)).convert_units(clock="s")
        out = dc.spool([a, b]).concatenate(time=None)
        assert len(out.select(clock=(None, None))) == 1
        row = out.get_contents().iloc[0]
        assert pd.isnull(row["clock_min"]) and pd.isnull(row["clock_max"])
        # the patch still holds it, units and all
        assert out[0].get_coord("clock").units == dc.get_quantity("s")

    def test_a_blank_member_cannot_join_labels(self, pair):
        """No missing label exists, so nothing is invented for a blank member."""
        first, _ = pair
        renamed = first.rename_coords(distance="range")
        n = renamed.shape[renamed.get_axis("range")]
        labels = renamed.update_coords(range=np.array([f"s{i:03d}" for i in range(n)]))
        blank = renamed.update_coords(range=get_coord(shape=(n,)))
        out = dc.spool([blank, labels]).concatenate(range=None)
        # the catalog claims no envelope for an output of two kinds
        assert pd.isnull(out.get_contents()["range_min"].iloc[0])
        with pytest.raises(CoordMergeError, match="no missing value"):
            out[0]

    def test_constant_coordinate_keeps_input_order(self, pair):
        """A step of zero says nothing about which way the values run."""
        first, _ = pair
        n = first.shape[first.get_axis("distance")]
        flat = first.update_coords(distance=np.full(n, 5.0))
        ones = flat.new(data=np.ones_like(flat.data))
        zeros = flat.new(data=np.zeros_like(flat.data))
        out = dc.spool([ones, zeros]).concatenate(distance=None)
        assert len(out) == 1
        joined = out[0].data
        assert np.all(joined[:n] == 1) and np.all(joined[n:] == 0)

    def test_a_count_must_be_whole(self, pair):
        """A fractional count is refused rather than rounded down."""
        first, other = pair
        spool = dc.spool([first, other])
        with pytest.raises(ParameterError, match="whole number"):
            spool.concatenate(time=1.9)
        with pytest.raises(ParameterError, match="whole number"):
            spool.concatenate(time="2")

    def test_stack_refuses_differing_riders(self, pair):
        """Stacking keeps one coordinate manager, so riders must agree."""
        first, _ = pair
        nt = first.shape[first.get_axis("time")]
        a = first.update_coords(clock=("time", np.arange(nt) * 1.0))
        b = first.update_coords(clock=("time", np.arange(nt) * 2.0))
        with pytest.raises(IncompatiblePatchError, match="clock"):
            dc.utils.patch.stack_patches(
                [a, b], dim_vary="time", check_behavior="raise"
            )

    def test_dimensional_envelope_kept_beside_an_auxiliary_role(self, pair):
        """A name auxiliary elsewhere keeps its envelope where it is a dimension."""
        first, other = pair
        n = first.shape[first.get_axis("distance")]
        as_dim = first.rename_coords(distance="sensor")
        as_dim2 = other.rename_coords(distance="sensor")
        aux = first.update_coords(sensor=("distance", np.arange(n) * 1.0))
        out = dc.spool([as_dim, as_dim2, aux]).concatenate(time=None)
        contents = out.get_contents()
        dimensional = contents[contents["dims"].str.contains("sensor")]
        assert len(dimensional) == 1
        assert dimensional["sensor_min"].notna().all()
        assert dimensional["sensor_max"].iloc[0] == n - 1

    def test_vanishing_coordinate_kinds_do_not_partition(self, pair):
        """Auxiliaries the new dimension replaces do not split it by kind."""
        first, _ = pair
        n = first.shape[first.get_axis("distance")]
        numbers = first.update_coords(sensor=("distance", np.arange(n) * 1.0))
        labels = np.array([f"s{i}" for i in range(n)])
        text = first.update_coords(sensor=("distance", labels))
        out = dc.spool([numbers, text]).concatenate(sensor=None)
        assert len(out) == 1

    def test_numeric_order_beside_a_text_partition(self, pair):
        """Numbers rank as numbers even when labels share the dimension name."""
        first, _ = pair
        n = first.shape[first.get_axis("distance")]
        two = first.update_coords(distance=np.arange(n) + 2.0).rename_coords(
            distance="range"
        )
        ten = first.update_coords(distance=np.arange(n) + 2.0 + n).rename_coords(
            distance="range"
        )
        labels = np.array([f"s{i:03d}" for i in range(n)])
        text = first.update_coords(distance=labels).rename_coords(distance="range")
        out = dc.spool([ten, two, text]).concatenate(range=None)
        numeric = [x for x in out if x.get_coord("range").values.dtype.kind == "f"]
        assert len(numeric) == 1
        values = numeric[0].get_coord("range").values
        assert values[0] == 2.0 and np.all(np.diff(values) > 0)
        contents = out.get_contents()
        assert contents["range_step"].notna().sum() == 1

    def test_created_dimension_keeps_its_length_apart(self, pair):
        """Outputs of two and of one member do not merge along another dimension."""
        first, _ = pair
        trio = [first, first.new(), first.new()]
        ranked = dc.spool(trio).concatenate(rank=2)
        assert len(ranked) == 2
        again = ranked.concatenate(distance=None)
        assert len(again) == 2
        assert sorted(x.shape[x.get_axis("rank")] for x in again) == [1, 2]

    def test_vanishing_coordinate_units_do_not_partition(self, pair):
        """Auxiliary coordinates the new dimension replaces do not split by units."""
        first, _ = pair
        n = first.shape[first.get_axis("distance")]
        metres = first.update_coords(sensor=("distance", np.arange(n) * 1.0))
        metres = metres.convert_units(sensor="m")
        seconds = first.update_coords(sensor=("distance", np.arange(n) * 1.0))
        seconds = seconds.convert_units(sensor="s")
        out = dc.spool([metres, seconds]).concatenate(sensor=None)
        assert len(out) == 1
        assert out[0].shape[out[0].get_axis("sensor")] == 2

    def test_coordinate_identity_partitions_only_where_dimensional(self, pair):
        """A name dimensional in one patch is still auxiliary in the others."""
        first, other = pair
        n = first.shape[first.get_axis("distance")]
        values = np.arange(n) * 1.0
        aux_a = first.update_coords(sensor=("distance", values))
        aux_b = other.update_coords(sensor=("distance", values))
        as_dim = first.rename_coords(distance="sensor")
        out = dc.spool([aux_a, aux_b, as_dim]).concatenate(time=None)
        assert len(out) == 2
        joined = out[0]
        assert joined.shape[joined.get_axis("time")] == 2 * first.shape[1]
        assert "sensor" in joined.coords.coord_map
        assert out[1].dims == as_dim.dims

    def test_singleton_outputs_keep_weak_coordinates(self, pair):
        """An output of one member has nothing to conflict with, so nothing drops."""
        first, _ = pair
        n = first.shape[first.get_axis("distance")]
        irregular = np.arange(n, dtype=float)
        irregular[1], irregular[2] = 2.0, 1.0
        aux = first.update_coords(latitude=("distance", irregular))
        out = dc.spool([aux, aux.new()]).concatenate(time=1, conflict="drop")
        assert len(out) == 2
        assert all("latitude" in x.coords.coord_map for x in out)

    def test_replanning_after_a_drop_keeps_the_drop(self, pair):
        """Concatenating again along the same dimension does not resurrect metadata."""
        first, other = pair
        a, b = first.update_attrs(foo="a"), other.update_attrs(foo="b")
        dropped = dc.spool([a, b]).concatenate(time=None, conflict="drop")
        again = dropped.concatenate(time=None)
        assert len(again) == 1
        assert again[0].attrs.get("foo") is None

    def test_conflict_policy_is_part_of_the_identity(self, pair):
        """Drop and keep_first give different patches, so different ids."""
        first, other = pair
        a = first.update_attrs(foo="a")
        b = other.update_attrs(foo="b")
        kept = dc.spool([a, b]).concatenate(time=None, conflict="keep_first")[0]
        dropped = dc.spool([a, b]).concatenate(time=None, conflict="drop")[0]
        assert kept.attrs.data_id != dropped.attrs.data_id

    def test_new_dimension(self, pair):
        """A dimension no patch has is added, one sample per patch."""
        first, _ = pair
        # along a new dimension the existing coordinates must agree
        out = dc.spool([first, first.new()]).concatenate(wave_rank=None)
        assert len(out) == 1
        patch = out[0]
        assert "wave_rank" in patch.dims
        assert patch.shape[patch.get_axis("wave_rank")] == 2
        # patches whose time ranges differ cannot share a new dimension
        assert len(dc.spool(pair).concatenate(wave_rank=None)) == 2


class TestEmptyConcatenate:
    """Concatenating an empty spool returns an empty spool (F7)."""

    @pytest.mark.parametrize("kwargs", [{"time": None}, {"time": 2}, {"new_dim": None}])
    def test_empty_returns_empty(self, kwargs):
        """Empty in, empty out — matching chunk's behavior."""
        out = dc.spool([]).concatenate(**kwargs)
        assert len(out) == 0
        assert list(out) == []


class TestSpoolFromPaths:
    """dc.spool accepts a sequence of paths and spans them all."""

    @pytest.fixture(scope="class")
    def file_paths(self, tmp_path_factory):
        """Three single-patch DASDAE files."""
        path = tmp_path_factory.mktemp("spool_from_paths")
        out = []
        for index, patch in enumerate(dc.get_example_spool("random_das")):
            file_path = path / f"patch_{index}.h5"
            patch.io.write(file_path, "dasdae")
            out.append(file_path)
        return out

    def test_list_of_files(self, file_paths):
        """Each file's patches are in the spool, with their source paths."""
        spool = dc.spool(file_paths)
        assert len(spool) == len(file_paths)
        sources = set(spool.get_contents()["source_path"])
        assert {Path(x) for x in sources} == set(file_paths)
        assert isinstance(spool[0], dc.Patch)

    def test_one_catalog_union(self, file_paths):
        """
        The paths' catalogs combine in one union, not one per path.

        A performance guard (rule C): a union per path builds the same spool,
        only in time quadratic in the paths, so the unions are counted.
        """
        with mock.patch.object(
            PatchCatalog, "union", wraps=PatchCatalog.union
        ) as union:
            spool = dc.spool(file_paths)
        assert union.call_count == 1
        assert len(spool) == len(file_paths)

    def test_strings_and_tuple(self, file_paths):
        """Paths may be strings, and the sequence a tuple."""
        spool = dc.spool(tuple(str(x) for x in file_paths[:2]))
        assert len(spool) == 2

    def test_directory_and_file(self, file_paths, tmp_path):
        """A directory in the sequence is indexed and combined with files."""
        extra = tmp_path / "extra.h5"
        dc.get_example_patch().io.write(extra, "dasdae")
        spool = dc.spool([file_paths[0].parent, extra])
        assert len(spool) == len(file_paths) + 1

    def test_mixed_sequence_names_paths(self, file_paths):
        """A sequence mixing paths and patches says what it accepts."""
        with pytest.raises(InvalidSpoolError, match="only paths"):
            dc.spool([file_paths[0], dc.get_example_patch()])

    def test_missing_file_raises(self, tmp_path):
        """A path which does not exist is reported as such."""
        with pytest.raises(InvalidSpoolError, match="may not exist"):
            dc.spool([tmp_path / "nope.h5"])


class TestAllBlankConcatenate:
    """Joining a dimension no patch holds values for warns, naming dim_reduce."""

    @pytest.fixture(scope="class")
    def reduced_spool(self):
        """Each patch's time reduced away with the default dim_reduce."""
        spool = dc.get_example_spool()
        return dc.spool(spool.map(lambda p: p.mean("time"), progress=None))

    def test_all_blank_members_warn_at_plan_time(self, reduced_spool):
        """The plan warns, naming dim_reduce, and the join still happens."""
        with pytest.warns(DASCoreWarning, match="dim_reduce") as record:
            out = reduced_spool.concatenate(time=None)
        # The warning points at the user's call, not at dascore internals.
        assert record[0].filename == __file__
        time = out[0].get_array("time")
        assert len(time) == len(reduced_spool)
        assert np.all(pd.isnull(time))

    @pytest.mark.parametrize("blanks", [(), (1,)])
    def test_stated_labels_are_quiet(self, blanks):
        """
        dim_reduce='min' leaves a label per patch, which join silently; a
        blank member beside stated ones takes their null, as before.
        """
        spool = dc.get_example_spool()
        patches = [p.mean("time", dim_reduce="min") for p in spool]
        for index in blanks:
            patches[index] = spool[index].mean("time")
        with warnings.catch_warnings():
            warnings.simplefilter("error", DASCoreWarning)
            out = dc.spool(patches).concatenate(time=None)[0]
        time = out.get_array("time")
        assert len(time) == len(spool)
        assert pd.isnull(time).sum() == len(blanks)

    def test_new_dimension_is_quiet(self, reduced_spool):
        """Stacking along a new dimension states that dimension itself."""
        with warnings.catch_warnings():
            warnings.simplefilter("error", DASCoreWarning)
            out = reduced_spool.concatenate(stack=None)[0]
        assert "stack" in out.dims
        assert len(out.get_coord("stack")) == len(reduced_spool)


def _lane_labels(spool):
    """The lane names the spool's coverage plot draws along time."""
    ax = spool.viz.coverage()
    plt.close(ax.figure)
    return [x.get_text() for x in ax.get_yticklabels()]


class TestSpoolRepr:
    """What a spool says of itself when it is printed."""

    @pytest.fixture(scope="class")
    def off_the_time_axis(self):
        """A spool of patches which state no time."""
        data = np.random.default_rng().random((6, 4))
        coords = {"distance": np.arange(6), "frequency": np.arange(4.0)}
        patch = dc.Patch(data=data, coords=coords, dims=("distance", "frequency"))
        return dc.spool([patch])

    @pytest.fixture(scope="class")
    def indexed_directory(self, tmp_path_factory):
        """A directory spool of a few files, indexed."""
        path = tmp_path_factory.mktemp("repr_directory")
        spool = dc.get_example_spool("random_das")
        for index, patch in enumerate(spool):
            patch.io.write(path / f"patch_{index}.h5", "dasdae")
        return dc.spool(path).update()

    def test_span_reaches_the_last_patch_end(self):
        """The span ends where the data does, not where the last patch starts."""
        spool = dc.get_example_spool("random_das")
        df = spool.get_contents()
        # The bug this pins: reading both ends off time_min made every
        # single-patch spool span zero time.
        assert df["time_min"].max() != df["time_max"].max()
        # Written out rather than rendered here: an expectation built by
        # the same helper the repr uses would follow it into a wrong
        # answer, which is what a regression test is for catching.
        assert "2020-01-03T00:00:00 to …:23.996" in str(spool)

    def test_a_single_patch_spans_its_own_length(self):
        """One patch is a span of its duration, not a span of nothing."""
        rendered = str(dc.spool(dc.get_example_patch()))
        assert "<8 s>" in rendered

    def test_duration_is_readable(self):
        """A span of decades reads in years, not in seconds of float."""
        rendered = str(dc.get_example_spool("diverse_das"))
        assert "<40.7 y>" in rendered
        assert "e+09" not in rendered

    def test_directory_spool_is_summarized(self, indexed_directory):
        """An indexed directory states what it covers; it used to state nothing."""
        rendered = str(indexed_directory)
        assert "➤ Dimensions" in rendered
        assert "time:" in rendered

    def test_a_spool_off_the_time_axis(self, off_the_time_axis):
        """A spool states the dimensions it has, and only those."""
        rendered = str(off_the_time_axis)
        assert "distance:" in rendered
        assert "frequency:" in rendered
        # The relation carries time columns whatever the patches state.
        assert "time:" not in rendered

    def test_a_non_dimensional_coord_is_not_a_dimension(self):
        """A coord with an envelope is not thereby an axis of the patch."""
        patch = dc.get_example_patch()
        size = patch.coords.coord_size("time")
        # The relation gives every coord an envelope, dimensional or not,
        # so `dims` is what says which of them the repr may name.
        patch = patch.update_coords(temperature=("time", np.linspace(10.0, 20.0, size)))
        rendered = str(dc.spool([patch]))
        assert "➤ Dimensions (time, distance)" in rendered
        assert "temperature" not in rendered

    def test_dimension_names_holding_suffixes(self):
        """A dimension named like an envelope column is still a dimension."""
        coords = {"travel_step": np.arange(3.0), "lag_max": np.arange(4.0)}
        patch = dc.Patch(data=np.zeros((3, 4)), coords=coords, dims=tuple(coords))
        assert "➤ Dimensions (lag_max, travel_step)" in str(dc.spool([patch]))

    def test_tracks_are_named_as_the_plot_names_lanes(self):
        """A track and the lane of the same patches carry the same name."""
        spool = dc.get_example_spool("diverse_das")
        rendered = str(spool)
        # The plot's own labels, not a rebuild of them: a rebuild agrees
        # with itself no matter how the two drift.
        lanes = _lane_labels(spool)
        # A lane appends the coverage it measured; a track does not.
        names = [x.rsplit("  ", 1)[0] for x in lanes]
        # This spool's kinds and its coverage groups partition alike, so
        # here the two sets of names are the same set.
        assert len(names) == len(set(names)) == 7
        # Whole track lines, not substrings: "random" occurs inside
        # "DAS2.R2D1..RAW · random", so a substring check cannot tell
        # the two apart, and survives every name being decorated.
        drawn = [
            x.strip().split("  ")[0]
            for x in rendered.splitlines()
            if x.startswith("    ") and "patch" in x
        ]
        assert sorted(drawn) == sorted(names)

    def test_coverage_may_cut_a_track_finer(self):
        """A kind of patch is one track, whatever coverage makes of it."""
        first = dc.get_example_patch(time_step=0.004)
        second = dc.get_example_patch(time_step=0.008)
        spool = dc.spool([first, second])
        # Two sampling rates are two coverage groups of one kind, and a
        # kind is what a track is; the repr does not claim otherwise.
        rendered = str(spool)
        assert len(spool.get_coverage("time")) == 2
        # A presence assertion, so the summary failing outright -- which
        # the repr suppresses -- cannot satisfy the absence below.
        assert "➤ Dimensions" in rendered
        assert "➤ Tracks" not in rendered

    def test_tracks_are_bounded(self):
        """A repr says how many tracks it did not list."""
        with config_context(display_max_items=3):
            rendered = str(dc.get_example_spool("diverse_das"))
        assert "... 4 more" in rendered
        drawn = [x for x in rendered.splitlines() if "patch" in x and "➤" not in x]
        assert len(drawn) == 3
        # Measured over the lines drawn, not the frame: the widest name
        # here is "overlaps", so no line is padded out to the elided
        # "DAS2.R2D1..RAW · random".
        assert drawn[0] == "    big_gaps  3 patches  2020-01-03 <26 s>"

    def test_no_tracks_may_be_listed_at_all(self):
        """A zero limit lists nothing, and still says what it did not list."""
        with config_context(display_max_items=0):
            rendered = str(dc.get_example_spool("diverse_das"))
        assert "➤ Tracks (7 along time)" in rendered
        assert "... 7 more" in rendered

    def test_a_track_says_its_category_once(self):
        """A tag repeating the category is not printed twice. See #1044."""
        spool = dc.spool(
            [
                dc.get_example_patch("random_das", tag="DSS").update_attrs(
                    data_category="DSS"
                ),
                dc.get_example_patch("random_das", tag="DAS_LF").update_attrs(
                    data_category="DAS"
                ),
            ]
        )
        rendered = str(spool)
        assert "DSS · DSS" not in rendered
        assert "DAS · DAS_LF" in rendered

    def test_a_lone_group_shows_no_tracks(self):
        """One track is the whole spool, which the dimensions already state."""
        rendered = str(dc.get_example_spool("random_das"))
        assert "➤ Dimensions" in rendered
        assert "➤ Tracks" not in rendered
        assert "group 0" not in rendered

    def test_a_big_spool_degrades(self):
        """
        Past the limit a repr states its count and never reads the frame.

        A performance guard (rule C): reading the frame gives the same text,
        only slowly for a large index, so the frame's reads are watched.
        """
        spool = dc.get_example_spool("diverse_das")
        with config_context(display_max_patches=1):
            with mock.patch.object(
                Spool, "_df", new_callable=mock.PropertyMock
            ) as realize:
                rendered = str(spool)
        realize.assert_not_called()
        assert "display_max_patches=1" in rendered
        assert "➤ Dimensions" not in rendered

    def test_the_limit_holds_whatever_the_spool_was_asked_before(self):
        """Realizing a frame does not buy a summary the limit refuses."""
        spool = dc.get_example_spool("diverse_das")
        spool.get_contents()  # realize the relation
        with config_context(display_max_patches=1):
            rendered = str(spool)
        # One object, one repr: a summary which appeared only once
        # something happened to build the frame would print two.
        assert "➤ Dimensions" not in rendered
        assert "display_max_patches=1" in rendered

    def test_a_directory_spool_degrades(self, indexed_directory):
        """The case the limit exists for: an index too large to realize."""
        with config_context(display_max_patches=1):
            rendered = str(indexed_directory)
        assert "➤ Dimensions" not in rendered
        assert "display_max_patches=1" in rendered

    def test_a_repr_does_not_advise_on_pandas(self):
        """
        Typing a name asked for a glance, not for advice on pandas.

        A regression test (rule B): pandas warns only when assembling a large
        index fragments the frame, so the frame is replaced by one that warns.
        """
        spool = dc.get_example_spool("diverse_das")
        frame = spool.get_contents()
        real = Spool._df

        def _fragmented(self):
            # What assembling a directory index does, once per insert.
            warnings.warn("DataFrame is highly fragmented", PerformanceWarning)
            return frame

        with mock.patch.object(Spool, "_df", property(_fragmented)):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                rendered = str(spool)
        assert Spool._df is real  # the patch is undone
        assert "➤ Dimensions" in rendered
        assert not [x for x in caught if issubclass(x.category, PerformanceWarning)]

    def test_a_repr_does_not_eat_a_warning(self):
        """
        A realized frame warns once, and a repr must not be who hears it.

        A regression test (rule B): the warning is injected, since no small
        spool makes realizing its frame warn.
        """
        spool = dc.get_example_spool("diverse_das")
        message = "something worth saying"

        def _warn(self):
            warnings.warn(message, UserWarning, stacklevel=2)
            return pd.DataFrame()

        # Only pandas' own advice is suppressed. Anything else a repr
        # provokes is the first and only time it will be said, because
        # the frame it came from is cached.
        with mock.patch.object(Spool, "_df", property(_warn)):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                str(spool)
        assert any(message in str(x.message) for x in caught)

    def test_repr_never_raises(self, monkeypatch):
        """
        A summary which fails still leaves an object you can look at.

        Fault injection (rule B): no spool is known to fail its summary, so
        one part of the summary is made to.
        """

        def _boom(self, df, dims):
            raise ValueError("nope")

        monkeypatch.setattr(Spool, "_dims_text", _boom)
        rendered = str(dc.get_example_spool("diverse_das"))
        assert "Spool" in rendered
        assert "➤ Dimensions" not in rendered

    @pytest.mark.parametrize("spool", [Spool(), dc.spool([]), dc.spool(dc.Patch())])
    def test_empty_spools_render(self, spool):
        """A spool with nothing to summarize still says what it is."""
        rendered = str(spool)
        assert "Spool 🧵" in rendered
        # Nothing to summarize is a header and no blocks, not a header
        # standing in for blocks which failed.
        assert "➤ " not in rendered

    def test_a_patch_without_the_dimension_is_not_a_track(self):
        """A patch off the axis is dropped, as get_coverage drops it."""
        data = np.random.default_rng().random((6, 4))
        coords = {"distance": np.arange(6.0), "frequency": np.arange(4.0)}
        spool = dc.spool(
            [
                dc.get_example_patch().update_attrs(tag="timed"),
                dc.Patch(
                    data=data,
                    coords=coords,
                    dims=("distance", "frequency"),
                    attrs={"tag": "untimed"},
                ),
            ]
        )
        rendered = str(spool)
        # Presence first: removing the filter raises inside the summary
        # rather than printing NaT, and the repr swallows that.
        assert "➤ Dimensions" in rendered
        assert "time:" in rendered
        assert "NaT" not in rendered
        # One kind is left along time, and one track is no track block.
        assert len(spool.get_coverage("time")) == 1
        assert "➤ Tracks" not in rendered

    def test_a_track_off_the_time_axis_is_not_measured_in_seconds(self):
        """A distance span is as wide as distance is, not that many seconds."""
        data = np.random.default_rng().random((6, 4))
        coords = {"distance": np.arange(6.0), "frequency": np.arange(4.0)}
        patches = [
            dc.Patch(
                data=data,
                coords=coords,
                dims=("distance", "frequency"),
                attrs={"tag": tag},
            )
            for tag in ("a", "b")
        ]
        rendered = str(dc.spool(patches))
        assert "➤ Tracks (2 along distance)" in rendered
        assert "<5.000>" in rendered
        assert " s>" not in rendered

    def test_a_track_states_the_unit_its_dimension_agrees_on(self):
        """Where every patch measures in metres, a width is in metres."""
        data = np.random.default_rng().random((6, 4))
        patches = [
            dc.Patch(
                data=data,
                coords={"distance": np.arange(6.0), "frequency": np.arange(4.0)},
                dims=("distance", "frequency"),
                attrs={"tag": tag},
            ).convert_units(distance="m")
            for tag in ("a", "b")
        ]
        assert "<5.000 m>" in str(dc.spool(patches))

    def test_a_dimension_states_how_wide_it_is(self):
        """
        A dimension line states its width the way its coordinates do.

        Two ends do not carry it, and the same width read off the
        tracks under the line is said the same way there.
        """
        rendered = str(dc.get_example_spool())
        assert "distance: 0.000 to 299.000 m  <299.000 m>" in rendered
        assert "<24 s>" in rendered

    def test_a_dimension_of_labels_has_ends_and_no_width(self):
        """A string dimension cannot be subtracted, and must not be."""
        data = np.random.default_rng().random((3, 4))
        patches = [
            dc.Patch(
                data=data,
                coords={
                    "channel_id": np.array(["a", "b", "c"]),
                    "distance": np.arange(4.0),
                },
                dims=("channel_id", "distance"),
                attrs={"tag": tag},
            )
            for tag in ("one", "two")
        ]
        # channel_id sorts first, so it is the dimension tracks measure
        # along -- the path where a width would have to be subtracted.
        rendered = str(dc.spool(patches))
        assert "channel_id: a to c" in rendered
        # The whole summary used to vanish here, suppressed TypeError and all.
        assert "➤ Dimensions" in rendered
        assert "distance:" in rendered
        # Two ends, and no width claimed between them, on both lines.
        assert "➤ Tracks (2 along channel_id)" in rendered
        assert "<" not in rendered.split("➤ Tracks")[1]

    def test_an_extent_of_no_duration_states_none(self):
        """One sample spans an instant, which is not a span of nothing."""
        patch = dc.get_example_patch().select(time=(0, 1), samples=True)
        rendered = str(dc.spool([patch]))
        assert "time:" in rendered
        # human_duration says nothing of a zero, which read as "<>".
        assert "<>" not in rendered

    def test_tracks_are_not_measured_across_two_units(self):
        """A metre taken from a foot is a number standing for nothing."""
        data = np.random.default_rng().random((6, 4))
        patches = [
            dc.Patch(
                data=data,
                coords={"distance": np.arange(6.0), "frequency": np.arange(4.0)},
                dims=("distance", "frequency"),
                attrs={"tag": tag},
            ).convert_units(distance=units)
            for tag, units in (("metric", "m"), ("imperial", "ft"))
        ]
        rendered = str(dc.spool(patches))
        # distance is the dimension tracks would be measured along, and
        # its patches disagree; frequency is the one whose ends compare.
        assert "distance:  0.000 to 5.000  (mixed units: ft, m)" in rendered
        assert "➤ Tracks (2 along frequency)" in rendered
        # Both tracks read <5 ft> when the first unit stood for every one.
        assert "ft>" not in rendered
        assert " m>" not in rendered

    def test_a_nameless_track_is_named_as_its_lane_is(self):
        """A group nothing tells apart falls back where the plot does."""
        spool = dc.spool(
            [
                dc.get_example_patch().update_attrs(
                    acquisition_key="XM.A..HSF", station="A"
                ),
                dc.get_example_patch().update_attrs(acquisition_key="XM.A..HSF"),
            ]
        )
        rendered = str(spool)
        lanes = _lane_labels(spool)
        # The plot named this group by its acquisition; a track calling
        # it "group 0" would be one rule reaching two names.
        assert "XM.A..HSF" in rendered
        assert "group 0" not in rendered
        assert all(x.rsplit("  ", 1)[0] in rendered for x in lanes)

    def test_a_dimension_of_two_kinds_states_no_one_extent(self):
        """One name backed by times and by numbers has no two ends."""
        data = np.random.default_rng().random((3, 4))
        patches = [
            dc.Patch(
                data=data,
                coords={"epoch": epoch, "distance": np.arange(4.0)},
                dims=("epoch", "distance"),
                attrs={"tag": tag},
            )
            for tag, epoch in (
                ("dated", dc.to_datetime64(np.arange(3.0))),
                ("numeric", np.arange(3.0)),
            )
        ]
        rendered = str(dc.spool(patches))
        # Comparing the two raised, and the whole summary went with it.
        assert "epoch:" in rendered
        assert "mixed value kinds" in rendered
        assert "distance: 0.000 to 3.000" in rendered
        # Tracks are measured along a dimension whose ends compare.
        assert "➤ Tracks (2 along distance)" in rendered

    def test_an_instant_and_an_offset_are_two_kinds(self):
        """A date and a length are both times and do not compare."""
        data = np.random.default_rng().random((3, 4))
        patches = [
            dc.Patch(
                data=data,
                coords={"aepoch": epoch, "distance": np.arange(4.0)},
                dims=("aepoch", "distance"),
                attrs={"tag": tag},
            )
            for tag, epoch in (
                ("instant", dc.to_datetime64(np.arange(3.0))),
                ("offset", dc.to_timedelta64(np.arange(3.0))),
            )
        ]
        rendered = str(dc.spool(patches))
        assert "aepoch:   mixed value kinds" in rendered
        # Named to sort first, so it is the dimension tracks would be
        # measured along and the filter is the only thing moving them.
        assert "➤ Tracks (2 along distance)" in rendered

    def test_ends_too_far_apart_to_subtract_still_state_themselves(self):
        """A duration pandas cannot hold is not a reason to say nothing."""
        spool = dc.spool(
            [
                dc.get_example_patch(
                    time_min=dc.to_datetime64("1700-01-01")
                ).update_attrs(tag="old"),
                dc.get_example_patch(
                    time_min=dc.to_datetime64("2200-01-01")
                ).update_attrs(tag="new"),
            ]
        )
        rendered = str(spool)
        # 500 years overflows a Timedelta; the extents survive it.
        assert "1700-01-01T00:00:00 to 2200-01-01T00:00:07.996" in rendered
        assert "distance: 0.000 to 299.000 m" in rendered

    def test_a_dimension_states_the_units_of_its_own_rows(self):
        """A coordinate riding another axis does not name this one's unit."""
        data = np.random.default_rng().random((4, 5))
        as_dim = dc.Patch(
            data=data,
            coords={"quality": np.arange(4.0), "time": np.arange(5.0)},
            dims=("quality", "time"),
            attrs={"tag": "dim"},
        )
        as_rider = dc.Patch(
            data=data,
            coords={"channel": np.arange(4.0), "time": np.arange(5.0)},
            dims=("channel", "time"),
            attrs={"tag": "rider"},
        ).update_coords(quality=("channel", np.arange(4.0)))
        as_rider = as_rider.convert_units(quality="ft")
        rendered = str(dc.spool([as_dim, as_rider]))
        # The rider's feet are not the axis's units, and are not a
        # conflict with them either.
        assert "quality: 0.000 to 3.000" in rendered
        assert "mixed units" not in rendered
        assert "ft" not in rendered

    def test_a_coordinate_riding_another_axis_is_not_this_one(self):
        """A name may be a dimension on one patch and a rider on another."""
        data = np.random.default_rng().random((4, 5))
        as_dim = dc.Patch(
            data=data,
            coords={"quality": np.arange(4.0), "time": np.arange(5.0)},
            dims=("quality", "time"),
            attrs={"tag": "dim"},
        )
        as_rider = dc.Patch(
            data=data,
            coords={"channel": np.arange(4.0), "time": np.arange(5.0)},
            dims=("channel", "time"),
            attrs={"tag": "rider"},
        ).update_coords(quality=("channel", np.linspace(100.0, 200.0, 4)))
        rendered = str(dc.spool([as_dim, as_rider]))
        # The rider's 100-200 is not part of the quality axis, whose
        # only patch spans 0 to 3.
        assert "quality: 0.000 to 3.000" in rendered
        assert "200" not in rendered

    def test_a_kind_attr_named_twice_is_one_key(self):
        """A config may repeat an attribute; a groupby may not."""
        with config_context(patch_kind_attrs=("tag", "tag")):
            rendered = str(dc.get_example_spool("diverse_das"))
        assert "➤ Tracks" in rendered

    def test_mixed_units_are_not_one_extent(self):
        """Two ends read in different units are not two ends of one span."""
        first = dc.get_example_patch().convert_units(distance="m")
        second = dc.get_example_patch().convert_units(distance="ft")
        rendered = str(dc.spool([first, second]))
        assert "mixed units: ft, m" in rendered

    def test_the_count_is_asked_for_once(self):
        """
        Counting a view can project the relation; a repr does it once.

        A performance guard (rule C): counting again gives the same text, only
        slowly, so the count is its witness.
        """
        spool = dc.get_example_spool("diverse_das")
        with mock.patch.object(Spool, "__len__", return_value=18) as counted:
            str(spool)
        assert counted.call_count == 1


class TestSelectionBesideLabels:
    """A selection on one dimension keeps every label of another: text, or NaN."""

    labels = tuple(f"UU.S{x:02d}.01.HHZ" for x in range(5))
    start = np.datetime64("2024-01-01", "ns")
    # keeps part of each of two patches, or the first whole and part of the second
    windows = ((25, 160), (None, 160))

    def _patch(self, labels, number):
        """A patch of one row per label, 100 samples long, the number-th in time."""
        step = np.timedelta64(10, "ms")
        rows = np.array([self.labels.index(x) for x in labels])
        time = dc.get_coord(
            start=self.start + number * 100 * step, step=step, shape=(100,)
        )
        data = rows[:, None] * 1_000 + np.arange(100) + number * 100
        coords = {"seed_id": np.array(labels), "time": time}
        return dc.Patch(data=data, coords=coords, dims=("seed_id", "time"))

    def _window(self, window):
        """The time range from one sample to another."""
        step = np.timedelta64(10, "ms")
        return tuple(None if x is None else self.start + x * step for x in window)

    @pytest.fixture(params=("memory", "directory"))
    def make_spool(self, request, tmp_path):
        """A function putting patches in a spool."""

        def _make(patches):
            if request.param == "memory":
                return dc.spool(patches)
            for number, patch in enumerate(patches):
                patch.io.write(tmp_path / f"{number}.h5", "dasdae")
            return dc.spool(tmp_path).update(progress=None)

        return _make

    @pytest.mark.parametrize("window", windows)
    @pytest.mark.parametrize("length", (None, 50))
    def test_select_then_chunk(self, make_spool, window, length):
        """Chunking a selection along time keeps every label and its samples."""
        spool = make_spool([self._patch(self.labels, x) for x in (0, 1)])
        first, last = window[0] or 0, window[1] + 1
        size = length or last - first
        chunks = spool.select(time=self._window(window)).chunk(
            time=length and length * np.timedelta64(10, "ms")
        )
        starts = range(first, last - size + 1, size)
        assert len(chunks) == len(starts)
        for patch, start in zip(chunks, starts, strict=True):
            assert tuple(patch.get_array("seed_id")) == self.labels
            samples = np.arange(start, start + size)
            assert np.array_equal(patch.data, np.arange(5)[:, None] * 1_000 + samples)
            step = np.timedelta64(10, "ms")
            assert np.array_equal(patch.get_array("time"), self.start + samples * step)

    @pytest.mark.parametrize("window", windows)
    @pytest.mark.parametrize("select_first", (True, False))
    def test_select_then_concatenate(self, make_spool, window, select_first):
        """Patches cut in time join along the text dimension with every label."""
        groups = (self.labels[:3], self.labels[3:])
        spool = make_spool([self._patch(x, y) for x in groups for y in (0, 1)])
        cut = {"time": self._window(window)}
        if select_first:
            merged = spool.select(**cut).chunk(time=None)
        else:
            merged = spool.chunk(time=None).select(**cut)
        # files are listed in any order, which patches of equal times keep
        (patch,) = merged.sort("seed_id").concatenate(seed_id=None)
        assert tuple(patch.get_array("seed_id")) == self.labels
        first = window[0] or 0
        numbers = np.arange(first, window[1] + 1)
        assert np.array_equal(patch.data, np.arange(5)[:, None] * 1_000 + numbers)

    @pytest.mark.parametrize("method", ("chunk", "concatenate", "fill_gaps"))
    def test_missing_label(self, make_spool, method):
        """A row whose label is NaN stays when time is cut."""
        labels = np.array([0.0, np.nan, 2.0])
        data = np.arange(30.0).reshape(3, 10)
        patch = dc.Patch(
            data=data,
            coords={"distance": labels, "time": np.arange(10.0)},
            dims=("distance", "time"),
        )
        (out,) = getattr(make_spool([patch]).select(time=(2, 5)), method)(time=None)
        assert np.array_equal(out.get_array("distance"), labels, equal_nan=True)
        assert np.array_equal(out.data, data[:, 2:6])

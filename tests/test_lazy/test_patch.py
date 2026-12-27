"""Tests for a patch whose data are a lazy array."""

from __future__ import annotations

import copy
import pickle

import numpy as np
import pytest

import dascore as dc
from dascore._lazy.contract import Pointwise
from dascore._lazy.recipe import Recipe
from dascore.core.source import ArraySource
from dascore.exceptions import LazyOperationError, ParameterError
from dascore.utils.array_api import backend_name
from dascore.utils.identity import operation_context
from dascore.utils.patch import stack_patches

from .conftest import lazy_patch, stored, unreadable


class Negate(dc.PatchProcessor):
    """Negate every sample, one sample at a time."""

    name = None

    def chunk_contract(self, dtype, plan):
        """Each sample needs only itself."""
        return Pointwise()

    def kernel(self, data):
        """Negate."""
        return -data


@pytest.fixture()
def lazy(stored_float):
    """The stored float patch, its data not read yet."""
    return lazy_patch(stored_float)


@pytest.fixture()
def gone(stored_float, tmp_path):
    """The stored float patch read from a copy of its file, deleted since."""
    return unreadable(stored_float, tmp_path)


@pytest.fixture()
def gone_lazy(gone):
    """A lazy patch of the deleted copy: any read of it raises."""
    return lazy_patch(gone)


class TestRecipeInAPatch:
    """A recipe handed to a patch is held as a lazy array with nothing pending."""

    def test_wrapped(self, gone):
        """The patch holds a lazy array of the recipe, and reads nothing."""
        recipe = Recipe.from_source(gone._source)
        patch = dc.Patch(data=recipe, coords=gone.coords)
        assert patch.data.recipe is recipe
        assert len(patch.data.chain) == 0
        assert backend_name(patch.data) == "lazy"
        assert patch.shape == recipe.shape
        assert patch.dtype == recipe.dtype

    def test_to_patch_wraps(self, gone_lazy):
        """Giving metadata a recipe wraps it too."""
        assert backend_name(gone_lazy.data) == "lazy"

    def test_len_is_first_axis(self, lazy):
        """The data's length is the first axis, not the number of members."""
        assert len(lazy.data) == lazy.shape[0]
        assert len(lazy.data.recipe) == 1

    def test_bool_refused(self, gone_lazy):
        """As for an eager patch of more than one element, and nothing is read."""
        with pytest.raises(ValueError, match="ambiguous"):
            bool(gone_lazy)


class TestCopies:
    """A lazy patch can be pickled and copied before its data are read."""

    @pytest.mark.parametrize(
        "duplicate", [copy.deepcopy, lambda x: pickle.loads(pickle.dumps(x))]
    )
    def test_same_data(self, lazy, duplicate):
        """The copy is lazy, and loads the data of the original."""
        window = lazy.select(time=(5, 50), samples=True)
        for patch in (lazy, window, Negate().run(window)):
            out = duplicate(patch)
            assert backend_name(out.data) == "lazy"
            assert out.attrs == patch.attrs
            assert out.load().equals(patch.load())

    def test_nothing_read(self, gone_lazy):
        """Pickling reads nothing, so it needs no file."""
        out = pickle.loads(pickle.dumps(gone_lazy))
        assert out.shape == gone_lazy.shape

    def test_one_of_many(self, tmp_path):
        """A patch of a spool does not take the other patches' sources along."""
        for num in range(20):
            patch = dc.get_example_patch(time_min=f"2020-01-{num + 1:02d}")
            patch.io.write(tmp_path / f"{num}.h5", "dasdae")
        spool = dc.spool(tmp_path).update(progress=None).set_backend("lazy")
        assert b"19.h5" not in pickle.dumps(spool[0])


class TestLoad:
    """`Patch.load` reads the data into memory and keeps the id."""

    def test_keeps_id_and_attrs(self, lazy, stored_float):
        """The array read is the one described, so the id stands."""
        loaded = lazy.load()
        assert isinstance(loaded.data, np.ndarray)
        assert np.array_equal(loaded.data, stored_float.data)
        assert loaded.attrs == lazy.attrs
        assert loaded.attrs.data_id == lazy.attrs.data_id
        assert loaded.coords == lazy.coords

    def test_in_memory_is_itself(self, stored_float):
        """A patch already in memory is handed back as it is."""
        assert stored_float.load() is stored_float
        loaded = stored_float.load()
        assert loaded.load() is loaded

    def test_dask_is_read(self):
        """Dask data are not in memory either."""
        da = pytest.importorskip("dask.array")
        coords = {"x": np.arange(10)}
        patch = dc.Patch(data=da.arange(10, chunks=5), coords=coords, dims=("x",))
        loaded = patch.load()
        assert isinstance(loaded.data, np.ndarray)
        assert loaded.attrs.data_id == patch.attrs.data_id

    def test_subclass_kept(self):
        """A patch subclass comes back that subclass."""

        class Mine(dc.Patch):
            """A patch subclass."""

        recipe = Recipe.from_source(ArraySource.full((3,), 1.0))
        with operation_context():
            patch = Mine(data=recipe, coords={"x": range(3)}, dims=("x",))
        assert type(patch.load()) is Mine


class TestNoFallback:
    """Nothing outside an operation reads lazy data unasked."""

    @pytest.mark.parametrize("show", (repr, str, lambda x: x._repr_html_()))
    def test_repr_reads_nothing(self, gone_lazy, show):
        """The data are described, not printed."""
        text = show(Negate()(gone_lazy))
        assert "not read yet; 1 operation pending" in text
        assert "float64" in text

    def test_repr_counts_steps(self, lazy):
        """The number of pending operations is stated."""
        assert "0 operations pending" in str(lazy)
        assert "2 operations pending" in str(Negate()(Negate()(lazy)))

    @pytest.mark.parametrize(
        "run",
        (
            lambda x: x + 1,
            lambda x: -x,
            lambda x: x * x,
            lambda x: np.abs(x),
            lambda x: np.mean(x),
            lambda x: np.cumsum(x, axis=0),
        ),
        ids=("add", "negative", "multiply", "ufunc", "reduce", "array_function"),
    )
    def test_numpy_fallback_refused(self, gone_lazy, run):
        """What would convert to numpy raises the lazy error instead."""
        with pytest.raises(LazyOperationError, match=r"patch\.load\(\)"):
            run(gone_lazy)

    @pytest.mark.parametrize(
        "run",
        (
            lambda x, y: y + x,
            lambda x, y: x + y,
            lambda x, y: np.add(y, x),
            lambda x, y: np.subtract(y, x),
        ),
        ids=("other_first", "lazy_first", "np_add", "np_subtract"),
    )
    def test_any_operand_lazy_refused(self, lazy, gone_lazy, run):
        """Whichever operand comes first, a lazy one is refused, not read."""
        da = pytest.importorskip("dask.array")
        eager = lazy.load()
        dask_patch = eager.new(data=da.from_array(np.asarray(eager.data)))
        with pytest.raises(LazyOperationError):
            run(gone_lazy, dask_patch)

    def test_names_the_ufunc(self, lazy):
        """The message names the operation refused."""
        with pytest.raises(LazyOperationError, match=r"^add cannot run"):
            lazy + 1

    def test_asarray_reads(self, lazy, stored_float):
        """Asking numpy for the values reads them; the caller asked."""
        out = np.asarray(Negate()(lazy))
        assert np.array_equal(out, -np.asarray(stored_float.data))

    def test_write_reads(self, lazy, stored_float, tmp_path):
        """So does writing the patch to a file."""
        path = tmp_path / "written.h5"
        dc.write(Negate()(lazy), path, "dasdae")
        assert np.array_equal(dc.read(path)[0].data, -stored_float.data)


class TestOtherReaders:
    """Routes outside operations which would read lazy data refuse instead."""

    @pytest.mark.parametrize(
        "run",
        (
            lambda x: x.rolling(time=10, samples=True).mean(),
            lambda x: x.rolling(time=10, samples=True, engine="pandas").mean(),
            lambda x: x.viz.waterfall(show=False),
            lambda x: dc.spool([x, x]).stack(dim_vary="time"),
        ),
        ids=("rolling", "rolling_pandas", "waterfall", "stack"),
    )
    def test_refused(self, gone_lazy, run):
        """The lazy error, and nothing read."""
        with pytest.raises(LazyOperationError, match=r"patch\.load\(\)"):
            run(gone_lazy)

    def test_stack_with_one_lazy(self, lazy, gone_lazy):
        """A lazy patch anywhere in the stack is refused."""
        eager = lazy.load()
        with pytest.raises(LazyOperationError, match="stack"):
            dc.spool([eager, gone_lazy]).stack(dim_vary="time")

    def test_stack_passes_once(self, random_patch):
        """Stacking goes over its patches once; a spool reads on each pass."""

        class Counted(list):
            passes = 0

            def __iter__(self):
                type(self).passes += 1
                return super().__iter__()

        patches = Counted([random_patch, random_patch])
        stack_patches(patches, dim_vary="time")
        assert Counted.passes == 1

    def test_specplot(self):
        """A lazy patch with a Fourier coordinate is not drawn either."""
        # A file which was never written, so drawing it would raise.
        recipe = Recipe.from_source(stored((4, 3), dtype=np.float64))
        coords = {"x": np.arange(4.0), "ft_time": np.arange(3.0)}
        patch = dc.Patch(data=recipe, coords=coords, dims=("x", "ft_time"))
        with pytest.raises(LazyOperationError, match="specplot"):
            patch.viz.specplot(show=False)


_TO_CUBE = {"distance": ("line", "position")}


class TestUnstack:
    """A cube reads only the rows and samples a window of it needs."""

    @staticmethod
    def _with_lines(patch):
        """Put the rows on lines of seven, the last of which lacks some."""
        rows = np.arange(patch.shape[0])
        line, position = ("distance", rows // 7), ("distance", rows % 7)
        return patch.update_coords(distance=rows * 1.0, line=line, position=position)

    def test_reads_nothing(self, gone_lazy, stored_float):
        """The cube is described without its file, as the one in memory is."""
        cube = self._with_lines(gone_lazy).abs().unstack(**_TO_CUBE)
        eager = self._with_lines(stored_float).abs().unstack(**_TO_CUBE)
        assert backend_name(cube.data) == "lazy"
        assert cube.shape == eager.shape == (43, 7, 2000)
        assert cube.coords == eager.coords

    @pytest.mark.parametrize(
        ("window", "read"),
        (
            ({"time": (5, 9)}, (300, 4)),
            ({"line": (2, 3)}, (7, 2000)),
            ({"line": (2, 4), "position": (3, 4), "time": (5, 9)}, (8, 4)),
            ({"line": (42, 43), "position": (6, 7), "time": (5, 9)}, (1, 4)),
        ),
        ids=("time", "line", "position", "empty"),
    )
    def test_window_reads_itself(self, lazy, stored_float, reads, window, read):
        """A window reads its samples, of its rows and those between them."""
        cube = self._with_lines(lazy).abs().unstack(**_TO_CUBE)
        loaded = cube.select(**window, samples=True).load()
        assert [x.shape for x in reads] == [read]
        eager = self._with_lines(stored_float).abs().unstack(**_TO_CUBE)
        expected = eager.select(**window, samples=True)
        assert np.array_equal(loaded.data, expected.data, equal_nan=True)

    def test_unfit_fill_is_refused_unread(self):
        """Integers with an empty cell raise at the call, not at the load."""
        recipe = Recipe.from_source(stored((3, 5), dtype=np.int32))
        coords = {"distance": np.arange(3.0), "time": np.arange(5)}
        patch = dc.Patch(data=recipe, coords=coords, dims=("distance", "time"))
        line, position = ("distance", [0, 0, 1]), ("distance", [0, 1, 1])
        patch = patch.update_coords(line=line, position=position)
        with pytest.raises(ParameterError, match="fill_value=0"):
            patch.unstack(**_TO_CUBE)
        assert patch.unstack(**_TO_CUBE, fill_value=0).dtype == np.int32

"""Tests for Pipeline: recording patch operations and running them as one."""

from __future__ import annotations

import inspect
import pickle
import warnings
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest
from array_api_compat import array_namespace

import dascore as dc
from dascore._lazy.contract import Pointwise
from dascore.config import config_context
from dascore.core.processor import register_kernel
from dascore.exceptions import (
    CoordDataError,
    ParameterError,
    PatchAttributeError,
    PatchCoordinateError,
    PatchDataError,
)
from dascore.proc.tile_apply import TileApply
from dascore.proc.window import Windowed
from dascore.utils import plugins as plugins_module
from dascore.warnings import NumpyFallbackWarning
from tests.test_lazy.test_execute import _Compiling


class Double(dc.PatchProcessor):
    """Double the data, counting the kernel's calls; it states its dtype."""

    name = None
    calls: ClassVar[list] = []

    def get_dtype(self, dtype):
        """Keep the dtype."""
        return dtype

    def kernel(self, data):
        """Double the data."""
        type(self).calls.append(1)
        return data * 2


class NeedsX(dc.PatchProcessor):
    """Need an x dimension, which the example patch lacks."""

    name = None
    required_dims = ("x",)


class AbsUndeclared(dc.PatchProcessor):
    """Take the magnitude, which makes floats of complex data; no dtype stated."""

    name = None

    def kernel(self, data):
        """Take the magnitude."""
        return np.abs(data)


class NeedsColor(dc.PatchProcessor):
    """Need a color attr, which the example patch lacks."""

    name = None
    required_attrs = ("color",)


def _power(data, axis):
    """Sum the power along an axis; an aggregator DASCore does not know."""
    xp = array_namespace(data)
    return xp.sum(xp.abs(data) ** 2, axis=axis)


def _same(out, expected):
    """Assert two patches hold the same data, coords and attrs, history and ids."""
    assert out.drop_data() == expected.drop_data() and out.attrs == expected.attrs
    np.testing.assert_array_equal(np.asarray(out.data), np.asarray(expected.data))


@pytest.fixture(scope="module")
def patch():
    """The default example patch."""
    return dc.get_example_patch()


@pytest.fixture(scope="module")
def signed(patch):
    """The example patch detrended, so of both signs, with a NaN."""
    data = np.array(patch.detrend("time").data)
    data[0, 0] = np.nan
    return patch.new(data=data)


@pytest.fixture(scope="module")
def stored(signed, tmp_path_factory):
    """The path of a file holding the signed patch."""
    path = tmp_path_factory.mktemp("pipeline") / "patch.h5"
    signed.io.write(path, "dasdae")
    return path


@pytest.fixture()
def compiling(signed):
    """The signed patch on a backend which compiles each run it is handed."""
    pytest.importorskip("array_api_strict")
    _Compiling.sections.clear()
    _Compiling.compiled.clear()
    return signed.set_backend(_Compiling())


class TestRecord:
    """Methods record operations into new pipelines."""

    def test_branches(self):
        """A method returns a new pipeline and leaves its own unchanged."""
        base = dc.Pipeline().detrend("time")
        low = base.pass_filter(time=(None, 10))
        fewer = base.decimate(time=4)
        assert len(base.steps) == 1
        assert low.steps[0] == fewer.steps[0] == base.steps[0]
        assert low.steps[1] != fewer.steps[1]

    def test_identity_equal_picklable(self):
        """Pipelines compare by identity, and pickling round-trips their steps."""
        one = dc.Pipeline().abs()
        assert one != dc.Pipeline().abs()
        assert pickle.loads(pickle.dumps(one)).steps == one.steps
        assert "Abs()" in repr(one) and repr(dc.Pipeline()) == "Pipeline()"

    def test_flattens(self):
        """Pipelines given to the constructor or to pipe are spliced in, in order."""
        base = dc.Pipeline().detrend("time").abs()
        detrend, absolute = base.steps
        both = dc.Pipeline(base, Double(), base)
        assert both.steps == (detrend, absolute, Double(), detrend, absolute)
        piped = base.pipe(Double()).pipe(dc.Pipeline().abs())
        assert piped.steps == (detrend, absolute, Double(), absolute)

    @pytest.mark.parametrize("bad", [np.abs, Double, "detrend"])
    def test_refuses_non_processor(self, bad):
        """A function, a class or a name is refused, pointing at PatchProcessor."""
        with pytest.raises(ParameterError, match="PatchProcessor"):
            dc.Pipeline().pipe(bad)

    def test_not_an_operation(self):
        """A patch attribute which is no processor cannot be recorded."""
        for name in ("viz", "io", "load", "new", "set_backend"):
            with pytest.raises(AttributeError, match="records only patch op"):
                getattr(dc.Pipeline(), name)

    def test_method_documented(self):
        """A generated method carries the patch method's name, doc and signature."""
        method, original = dc.Pipeline.detrend, dc.Patch.detrend
        assert method.__name__ == "detrend" and method.__doc__ == original.__doc__
        assert method.__module__ == original.__module__
        signature = inspect.signature(method)
        assert signature.parameters == inspect.signature(original).parameters
        assert signature.return_annotation is dc.Pipeline


class TestRun:
    """Calling a pipeline matches chaining the methods."""

    @pytest.mark.parametrize("dtype", [np.float64, np.int32])
    @pytest.mark.parametrize(
        "build",
        [
            lambda x: x.pass_filter(time=(None, 10)).detrend("time").abs(),
            lambda x: x.set_units("m/s").rename_coords(time="t").decimate(t=2),
            lambda x: x.select(distance=(10, 50)).taper(time=0.1).abs(),
            lambda x: x.dropna("time").detrend("time"),
            lambda x: x.stft(time=0.2).istft().update_coords(time_min=0),
            lambda x: x.pipe(Windowed(dc.proc.Detrend(dim="time"), time=0.2)),
        ],
    )
    def test_matches_chain(self, patch, build, dtype):
        """Data, attrs, history and ids are those of the chained methods."""
        patch = patch.new(data=(patch.data * 1000).astype(dtype))
        out, expected = build(dc.Pipeline())(patch), build(patch)
        assert out == expected
        assert out.attrs == expected.attrs

    def test_meta_matches_patch(self, patch):
        """On metadata the result is the run's metadata: dtype, history and ids."""
        # Detrend makes floats of the integers, and set_units() is a no-op.
        ints = patch.new(data=(patch.data * 1000).astype(np.int32))
        pipe = dc.Pipeline().detrend("time").set_units().isel(time=slice(None, 100))
        pipe = pipe.pipe(Double()).rename_coords(time="t").aggregate("t", method=_power)
        meta, ran = pipe(ints.drop_data()), pipe(ints).drop_data()
        assert meta == ran and meta.attrs == ran.attrs

    def test_unnamed_dtype_chains(self, patch, monkeypatch):
        """
        Data of a dtype NumPy cannot name, as torch's bfloat16, are chained.

        Internal: no installed library makes such a dtype, so the lookup is patched.
        """

        def unnamed(dtype):  # float64 stands for one
            if np.dtype(dtype) == np.float64:
                raise TypeError("no NumPy name")
            return np.dtype(dtype)

        spectrum = patch.dft("time")
        monkeypatch.setattr("dascore.core.pipeline._as_numpy_dtype", unnamed)
        # As a step which runs by itself makes them.
        out = dc.Pipeline(AbsUndeclared()).abs()(spectrum)
        assert out == spectrum.pipe(AbsUndeclared()).abs()

    @pytest.mark.parametrize(
        ("dtype", "build"),
        [
            (complex, lambda x: x.pipe(TileApply(np.abs, mode="stack", time=0.1))),
            (np.longdouble, lambda x: x.hilbert("time")),
            (np.longdouble, lambda x: x.envelope("time")),
            (np.int32, lambda x: x.aggregate("distance", method=_power).abs()),
        ],
    )
    def test_dtype_known_after(self, patch, dtype, build):
        """Steps of unknown dtype run first; longdouble keeps its width, as chained."""
        data = patch.new(data=(patch.data * 1000).astype(dtype))
        _same(build(dc.Pipeline())(data), build(data))

    def test_meta_runs_own_check(self, patch):
        """A plugin's check is handed metadata, or the patch, which it may read."""

        class Unready(dc.PatchProcessor):
            name = None

            def check(self, patch):
                raise ParameterError(f"not ready: {type(patch).__name__}")

        with pytest.raises(ParameterError, match="ready: PatchMeta"):
            dc.Pipeline(Unready())(patch.drop_data())
        with pytest.raises(ParameterError, match=r"ready: Patch$"):
            dc.Pipeline(Unready())(patch)

    def test_meta_refuses_data_dependent(self, patch):
        """On metadata, the step whose metadata depend on the data is named."""
        with pytest.raises(PatchDataError, match="Dropna"):
            dc.Pipeline().dropna("time").detrend("time")(patch.drop_data())

    @pytest.mark.parametrize(
        ("step", "error"),
        [(NeedsX(), PatchCoordinateError), (NeedsColor(), PatchAttributeError)],
    )
    def test_meta_checks_requirements(self, patch, step, error):
        """On metadata, a step's required dims and attrs are checked."""
        with pytest.raises(error):
            dc.Pipeline(step)(patch.drop_data())

    def test_meta_warns_once(self, patch):
        """On metadata, which is the only run, a step's warning shows once."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            dc.Pipeline().radians_to_strain()(patch.drop_data())
        assert len(caught) == 1


class TestParity:
    """A run equals chaining the methods: data, attrs, history and ids."""

    def test_other_library_no_backend(self, patch):
        """Another library's data with no backend keep it, as chaining does."""
        xp = pytest.importorskip("array_api_strict")
        strict = patch.new(data=xp.asarray(patch.data))
        out = dc.Pipeline().abs().demean("time")(strict)
        assert type(out.data) is type(strict.data)
        _same(out, strict.abs().demean("time"))

    def test_on_a_backend(self, compiling):
        """A patch of a backend keeps it; a step through NumPy runs alone, warning."""

        def build(x):
            return x.abs().median_filter(time=3, samples=True).abs()

        with pytest.warns(NumpyFallbackWarning) as caught:
            out = build(dc.Pipeline())(compiling)
        assert len(caught) == 1 and out.backend == compiling.backend
        assert [len(x) for x in _Compiling.sections] == [1, 1]
        with pytest.warns(NumpyFallbackWarning):
            _same(out, build(compiling))

    def test_read_from_file(self, stored):
        """A patch read from a file ids its windows as chaining does."""
        read = dc.spool(stored)[0]
        pipe = dc.Pipeline().abs().isel(time=slice(0, 100))
        _same(pipe(read), read.abs().isel(time=slice(0, 100)))
        assert pipe(read.drop_data()).attrs == pipe(read).attrs
        # Selecting everything is no step, so a window is still named from the file.
        kept = dc.Pipeline().select(time=(None, None)).isel(time=slice(0, 50))
        _same(kept(read), read.isel(time=slice(0, 50)))

    def test_lazy(self, compiling, stored):
        """A lazy patch's steps reach run_chain as it loads."""
        lazy = dc.spool(stored).set_backend("lazy[compiling_strict]")[0]
        pipe = dc.Pipeline().angle().rename_coords(time="t").abs()
        out = pipe(lazy)
        assert not _Compiling.sections
        _same(out.load(), lazy.angle().rename_coords(time="t").abs().load())
        assert [len(x) for x in _Compiling.sections] == [2, 2]

    def test_unchanged_kernel_step_recorded(self, patch):
        """A kernel handing back its data in a run is recorded, unlike chained."""
        out, chained = dc.Pipeline().real()(patch), patch.real()
        assert chained is patch and out.equals(patch)
        assert len(out.attrs.history) == 1
        assert out.attrs.data_id != patch.attrs.data_id

    def test_unchanged_metadata_step(self, patch):
        """Steps which change nothing hand back the patch, as chaining does."""
        assert dc.Pipeline().set_units()(patch) is patch


class TestRunChain:
    """Runs of steps reach the backend's run_chain, checked against metadata."""

    def test_one_section(self, compiling):
        """Kernels, fillna's too, and metadata-only steps between are one section."""
        pipe = dc.Pipeline().abs().rename_coords(time="t").fillna(0).angle()
        pipe(compiling)
        (section,) = _Compiling.sections
        assert [x.processor.name for x in section] == ["abs", "fillna", "angle"]

    @pytest.mark.parametrize(
        "stop",
        [
            lambda x: x.dropna("time"),
            lambda x: x.aggregate("time", method=_power, dim_reduce="mean"),
            lambda x: x.pipe(AbsUndeclared()),
        ],
    )
    @pytest.mark.filterwarnings("ignore::dascore.warnings.NumpyFallbackWarning")
    def test_split(self, compiling, stop):
        """A step reading data, or of unknown dtype, runs between runs."""
        pipe = stop(dc.Pipeline().abs()).angle()
        _same(pipe(compiling), stop(compiling.abs()).angle())
        assert [len(x) for x in _Compiling.sections] == [1, 1]

    def test_selection_indices(self, compiling):
        """An index a compiled run hands over as its backend's array still selects."""
        pipe = dc.Pipeline().abs().order(distance=[2, 0, 1]).angle()
        _same(pipe(compiling), compiling.abs().order(distance=[2, 0, 1]).angle())

    def test_plugin_kernel_known(self, compiling, monkeypatch):
        """A kernel only a backend's plugin registers runs alone, as chained."""

        class Narrow(dc.PatchProcessor):
            name = None

        def narrow(self, data):
            xp = array_namespace(data)
            return xp.astype(data, xp.float32)

        def load():
            register_kernel(Narrow, _Compiling.name)(narrow)

        found = {_Compiling.name: [SimpleNamespace(value="fake", load=load)]}
        entries = lambda group, name: found.get(name, [])  # noqa: E731
        monkeypatch.setattr(plugins_module, "entry_points", entries)
        plugins_module.load_backend_plugins.cache_clear()
        try:
            pipe = dc.Pipeline(Narrow()).abs()
            _same(pipe(compiling), compiling.pipe(Narrow()).abs())
        finally:
            plugins_module.load_backend_plugins.cache_clear()

    @pytest.mark.parametrize("how", ["eager", "lazy", "whole"])
    @pytest.mark.parametrize("offset", [1, 2])
    def test_declined_kernel(self, compiling, stored, signed, how, offset):
        """A step its kernel declines runs the NumPy kernel, outside any run."""

        class Shift(dc.PatchProcessor):
            """Add an offset; the backend's kernel takes only an offset of one."""

            name = None
            offset: int = 1

            def get_dtype(self, dtype):
                """Keep the dtype."""
                return dtype

            def chunk_contract(self, dtype, plan):
                """Make each sample from its own, or read the data whole."""
                return None if how == "whole" else Pointwise()

            def numpy_kernel(self, data):
                """Add the offset."""
                return data + self.offset

        @register_kernel(Shift, _Compiling.name, accepts=lambda x: x.offset == 1)
        def add_hundred(processor, data):
            """Add 100, so it can be told apart."""
            return data + 100

        patch = compiling
        if how != "eager":
            patch = dc.spool(stored).set_backend("lazy[compiling_strict]")[0]
        with (
            config_context(numpy_fallback="warn"),
            warnings.catch_warnings(record=True) as caught,
        ):
            warnings.simplefilter("always")
            out = dc.Pipeline(Shift(offset=offset)).abs()(patch)
            out = out if how == "eager" else out.load()
        accepted = offset == 1
        expected = np.abs(np.asarray(signed.data) + (100 if accepted else offset))
        np.testing.assert_allclose(np.asarray(out.data), expected)
        # Reading lazy data whole warns too, whichever kernel runs.
        warned = not accepted or how == "whole"
        assert {x.category for x in caught} == (
            {NumpyFallbackWarning} if warned else set()
        )
        # A declined step never reaches run_chain, so no backend traces it.
        steps = [x for section in _Compiling.sections for x in section]
        shifts = {x.kernel for x in steps if isinstance(x.processor, Shift)}
        assert shifts == ({add_hundred} if accepted and how != "whole" else set())

    def test_declined_on_subclass(self, stored, signed):
        """A subclass's declined kernel leaves its parent's contract in force."""
        pytest.importorskip("array_api_strict")

        class Shift(dc.PatchProcessor):
            """Add an offset, each sample from its own."""

            name = None
            offset: int = 1

            def get_dtype(self, dtype):
                """Keep the dtype."""
                return dtype

            def chunk_contract(self, dtype, plan):
                """Make each sample from its own."""
                return Pointwise()

            def numpy_kernel(self, data):
                """Add the offset."""
                return data + self.offset

        class Child(Shift):
            """A class a plugin registers against."""

            name = None

        register_kernel(Child, _Compiling.name, accepts=lambda x: x.offset == 1)(
            lambda processor, data: data + 100
        )
        patch = dc.spool(stored).set_backend("lazy[compiling_strict]")[0]
        with (
            config_context(numpy_fallback="warn"),
            warnings.catch_warnings(record=True) as caught,
        ):
            warnings.simplefilter("always")
            out = Child(offset=2)(patch).load()
        # Chunk by chunk, by the parent's contract, not read whole.
        assert [str(x.message).split("; ")[1][:10] for x in caught] == ["each chunk"]
        np.testing.assert_allclose(np.asarray(out.data), np.asarray(signed.data) + 2)

    def test_keys(self, compiling):
        """Patches alike but for their sampling reuse what was compiled; others not."""
        pipe = dc.Pipeline().abs().angle()
        faster = compiling.update_coords(time_step=compiling.get_coord("time").step / 2)
        for one in (compiling, faster, compiling.isel(time=slice(0, 100))):
            pipe(one)
        assert len(_Compiling.sections) == 3 and len(_Compiling.compiled) == 2


class TestFailFast:
    """A run of steps is checked against metadata before any of it computes."""

    def test_raises_before_kernels(self, patch):
        """An invalid step raises before the kernels planned before it run."""
        Double.calls.clear()
        with pytest.raises(PatchCoordinateError):
            dc.Pipeline(Double(), NeedsX())(patch)
        assert not Double.calls

    def test_coords_must_fit_data(self, patch):
        """A metadata-only step misdescribing the data raises there, as chained."""
        pipe = dc.Pipeline(Double()).update_coords(distance=np.arange(400))
        Double.calls.clear()
        with pytest.raises(CoordDataError, match="shape of"):
            pipe.isel(distance=slice(0, 100))(patch)
        assert not Double.calls

    def test_warns_once(self, patch):
        """A step's metadata warning shows once, as chaining shows it."""
        pipe = dc.Pipeline().abs().radians_to_strain().abs()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pipe(patch)
        assert len(caught) == 1

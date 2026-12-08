"""Tests for Pipeline: recording patch operations and running them as one."""

from __future__ import annotations

import inspect
import pickle
import warnings
from typing import ClassVar

import numpy as np
import pytest
from array_api_compat import array_namespace

import dascore as dc
from dascore.backends import ArrayAPIBackend
from dascore.core import pipeline as pipeline_module
from dascore.exceptions import (
    ParameterError,
    PatchAttributeError,
    PatchCoordinateError,
    PatchDataError,
)
from dascore.warnings import NumpyFallbackWarning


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


class Recording(ArrayAPIBackend):
    """Arrays of array_api_strict, noting each run of steps it is handed."""

    name = "pipeline_recording"
    array_type = "array_api_strict._array_object.Array"
    sections: ClassVar[list] = []

    def run_chain(self, steps, data):
        """Note the steps, then run them."""
        type(self).sections.append(tuple(steps))
        return super().run_chain(steps, data)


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


@pytest.fixture(scope="module", params=["float64", "int32"])
def typed(request, patch):
    """The example patch with float or integer data."""
    return patch.new(data=(patch.data * 1000).astype(request.param))


@pytest.fixture(scope="module")
def stored(patch, tmp_path_factory):
    """The path of a file holding the example patch."""
    path = tmp_path_factory.mktemp("pipeline") / "patch.h5"
    patch.io.write(path, "dasdae")
    return path


@pytest.fixture()
def recording(patch):
    """The example patch on a backend which notes each run it is handed."""
    pytest.importorskip("array_api_strict")
    Recording.sections.clear()
    return patch.set_backend(Recording())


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

    @pytest.mark.parametrize(
        "build",
        [
            lambda x: x.detrend("time").pass_filter(time=(None, 10)),
            lambda x: x.set_units("m/s").rename_coords(time="t").decimate(t=2),
            lambda x: x.select(distance=(10, 50)).taper(time=0.1).abs(),
            lambda x: x.dropna("time").detrend("time"),
        ],
    )
    def test_matches_chain(self, patch, build):
        """Data, attrs, history and ids are those of the chained methods."""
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
        """Data of a dtype NumPy cannot name, as torch's bfloat16, are chained."""

        def unnamed(dtype):
            raise TypeError("no NumPy name")

        monkeypatch.setattr(pipeline_module, "_as_numpy_dtype", unnamed)
        pipe = dc.Pipeline().detrend("time").abs()
        assert pipe(patch) == patch.detrend("time").abs()

    def test_meta_runs_own_check(self, patch):
        """A metadata-only step's own check runs on metadata too."""

        class Unready(dc.PatchProcessor):
            name = None

            def check(self, patch):
                raise ParameterError("not ready")

        with pytest.raises(ParameterError, match="not ready"):
            dc.Pipeline(Unready())(patch.drop_data())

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

    @pytest.mark.parametrize(
        "build",
        [
            lambda x: x.detrend("time").pass_filter(time=(None, 10)).abs(),
            lambda x: x.decimate(time=4).taper(time=0.1).detrend("distance"),
            lambda x: x.isel(time=slice(10, 200)).dft("time").idft(),
            lambda x: x.hilbert("time").set_units("m").transpose().real(),
            lambda x: x.aggregate("distance", method=_power).mean("time"),
            lambda x: x.select(distance=(10, 50)).rename_coords(time="t").abs(),
            lambda x: x.set_units("m/s").dropna("time").pass_filter(time=(1, 10)),
            lambda x: x.abs().idxmax("time").rename_coords(distance="d"),
            lambda x: x.sobel_filter("time").median_filter(time=3, samples=True),
            lambda x: x.normalize("time").stalta(time=(5, 50), samples=True),
            lambda x: x.std("distance").pad(time=(2, 3)).roll(time=4, samples=True),
            lambda x: (
                x.whiten(time=None).resample(time=0.008).notch_filter(time=60, q=30)
            ),
            lambda x: x.stft(time=0.2).istft().update_coords(time_min=0),
            lambda x: x.sort_coords("distance", reverse=True).differentiate("time"),
        ],
    )
    def test_matches_chain(self, typed, build):
        """Planned runs, stops and metadata-only steps all match chaining."""
        _same(build(dc.Pipeline())(typed), build(typed))

    def test_on_a_backend(self, recording):
        """A patch of a backend keeps it; a step through NumPy runs alone, warning."""

        def build(x):
            return x.demean("time").detrend("time").abs().rename_coords(time="t")

        with pytest.warns(NumpyFallbackWarning) as caught:
            out = build(dc.Pipeline())(recording)
        assert len(caught) == 1 and out.backend == recording.backend
        assert [len(x) for x in Recording.sections] == [1, 1]
        with pytest.warns(NumpyFallbackWarning):
            _same(out, build(recording))

    def test_read_from_file(self, stored):
        """A patch read from a file ids its windows as chaining does."""
        read = dc.spool(stored)[0]
        pipe = dc.Pipeline().abs().isel(time=slice(0, 100))
        _same(pipe(read), read.abs().isel(time=slice(0, 100)))
        assert pipe(read.drop_data()).attrs == pipe(read).attrs
        # Still a window of the file, so a window of it is named from the file.
        window = dc.Pipeline().isel(time=slice(0, 100))(read).isel(time=slice(0, 50))
        assert window.attrs.data_id == read.isel(time=slice(0, 50)).attrs.data_id

    def test_lazy(self, recording, stored):
        """A lazy patch's steps reach run_chain as it loads."""
        lazy = dc.spool(stored).set_backend("lazy[pipeline_recording]")[0]
        pipe = dc.Pipeline().abs().rename_coords(time="t").angle()
        out = pipe(lazy)
        assert not Recording.sections
        _same(out.load(), lazy.abs().rename_coords(time="t").angle().load())
        assert [len(x) for x in Recording.sections] == [2, 2]

    def test_unchanged_kernel_step_recorded(self, patch):
        """A kernel handing back its data is recorded: compiled runs cannot see it."""
        out, chained = dc.Pipeline().fillna(0)(patch), patch.fillna(0)
        assert chained is patch and out.equals(patch)
        assert len(out.attrs.history) == 1
        assert out.attrs.data_id != patch.attrs.data_id

    def test_unchanged_metadata_step(self, patch):
        """Steps which change nothing hand back the patch, as chaining does."""
        assert dc.Pipeline().set_units()(patch) is patch


class TestRunChain:
    """Runs of steps reach the backend's run_chain, checked against metadata."""

    def test_one_section(self, recording):
        """Kernels with metadata-only steps between them are one section."""
        pipe = dc.Pipeline().demean("time").rename_coords(time="t").abs()
        pipe(recording)
        (section,) = Recording.sections
        assert [type(x.processor).__name__ for x in section] == ["Demean", "Abs"]

    @pytest.mark.parametrize(
        "stop",
        [
            lambda x: x.dropna("time"),
            lambda x: x.aggregate("time", method=_power, dim_reduce="mean"),
            lambda x: x.pipe(AbsUndeclared()),
        ],
    )
    @pytest.mark.filterwarnings("ignore::dascore.warnings.NumpyFallbackWarning")
    def test_split(self, recording, stop):
        """A step reading the data, or of unknown dtype, runs between sections."""
        pipe = stop(dc.Pipeline().abs()).abs()
        _same(pipe(recording), stop(recording.abs()).abs())
        assert [len(x) for x in Recording.sections] == [1, 1]

    def test_keys(self, recording):
        """Patches alike but for their sampling share keys; other shapes do not."""
        pipe = dc.Pipeline().taper(time=0.1).demean("time").abs()
        faster = recording.update_coords(time_step=recording.get_coord("time").step / 2)
        for one in (recording, faster, recording.isel(time=slice(0, 100))):
            pipe(one)
        same, faster, shorter = ([x.key for x in y] for y in Recording.sections)
        assert None not in same and same == faster and same != shorter


class TestFailFast:
    """A run of steps is checked against metadata before any of it computes."""

    def test_raises_before_kernels(self, patch):
        """An invalid step raises before the kernels planned before it run."""
        Double.calls.clear()
        with pytest.raises(PatchCoordinateError):
            dc.Pipeline(Double(), NeedsX())(patch)
        assert not Double.calls

    def test_warns_once(self, patch):
        """A step's metadata warning shows once, as chaining shows it."""
        pipe = dc.Pipeline().abs().radians_to_strain().abs()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pipe(patch)
        assert len(caught) == 1

    @pytest.mark.parametrize(
        "build",
        [
            lambda x: x.dft("time").aggregate("distance", method=_power),
            lambda x: x.dft("time").pipe(AbsUndeclared()),
        ],
    )
    def test_dtype_known_after_stop(self, patch, build):
        """A step of unknown dtype runs first, so the steps after see its dtype."""
        pipe = build(dc.Pipeline()).spectral_centroid(spectral_format="power")
        chained = build(patch).spectral_centroid(spectral_format="power")
        _same(pipe(patch), chained)

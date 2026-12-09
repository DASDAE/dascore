"""Tests for Pipeline: recording patch operations and running them as one."""

from __future__ import annotations

import inspect
import pickle
import warnings

import numpy as np
import pytest

import dascore as dc
from dascore.exceptions import (
    ParameterError,
    PatchAttributeError,
    PatchCoordinateError,
    PatchDataError,
)


class Double(dc.PatchProcessor):
    """Double the data."""

    name = None

    def kernel(self, data):
        """Double the data."""
        return data * 2


class NeedsX(dc.PatchProcessor):
    """Need an x dimension, which the example patch lacks."""

    name = None
    required_dims = ("x",)


class NeedsColor(dc.PatchProcessor):
    """Need a color attr, which the example patch lacks."""

    name = None
    required_attrs = ("color",)


@pytest.fixture(scope="module")
def patch():
    """The default example patch."""
    return dc.get_example_patch()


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
        pipe = pipe.pipe(Double()).rename_coords(time="t")
        meta, ran = pipe(ints.drop_data()), pipe(ints).drop_data()
        assert meta == ran and meta.attrs == ran.attrs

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

"""Tests for Pipeline: recording patch operations and running them as one."""

from __future__ import annotations

import inspect
import pickle
import warnings

import numpy as np
import pytest

import dascore as dc
from dascore.exceptions import ParameterError, PatchAttributeError, PatchDataError

# Each call of `Counted.kernel`, so a test can tell whether any kernel ran.
_CALLS: list[int] = []


class Counted(dc.PatchProcessor):
    """Double the data, counting each call."""

    name = None

    def kernel(self, data):
        """Count the call and double the data."""
        _CALLS.append(1)
        return data * 2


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

    def test_equal_hashable_picklable(self):
        """Pipelines with the same steps are equal, hash alike and round-trip."""
        one, two = dc.Pipeline().abs(), dc.Pipeline().abs()
        assert one == two and len({one, two}) == 1
        assert one != dc.Pipeline().detrend("time")
        assert pickle.loads(pickle.dumps(one)) == one
        assert "Abs()" in repr(one) and repr(dc.Pipeline()) == "Pipeline()"

    def test_flattens(self):
        """Pipelines given to the constructor or to pipe are spliced in."""
        base = dc.Pipeline().detrend("time").abs()
        both = dc.Pipeline(base, Counted(), base)
        assert both.steps == (*base.steps, Counted(), *base.steps)
        assert base.pipe(Counted()) == base.pipe(dc.Pipeline(Counted()))

    @pytest.mark.parametrize("bad", [np.abs, Counted, "detrend"])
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
        ],
    )
    def test_matches_chain(self, patch, build):
        """Data, attrs, history and ids are those of the chained methods."""
        out, expected = build(dc.Pipeline())(patch), build(patch)
        assert out == expected
        assert out.attrs == expected.attrs

    def test_meta_matches_patch(self, patch):
        """On metadata the result is the metadata of the run, history and ids too."""
        # Detrend keeps the metadata, and set_units() is a no-op.
        pipe = dc.Pipeline().detrend("time").set_units().isel(time=slice(None, 100))
        pipe = pipe.pipe(Counted()).rename_coords(time="t")
        meta, ran = pipe(patch.drop_data()), pipe(patch).drop_data()
        assert meta == ran and meta.attrs == ran.attrs

    def test_planned_with_result_dtypes(self, patch):
        """Later steps are checked against the dtype earlier ones make."""
        # Hilbert makes complex data, so stft keeps negative frequencies.
        pipe = dc.Pipeline().hilbert("time").stft(time=0.5)
        pipe = pipe.spectral_centroid(fmin=-50, fmax=-10, negative_frequencies="keep")
        assert pipe(patch) == pipe.steps[-1](pipe.steps[1](pipe.steps[0](patch)))
        ints = patch.new(data=(patch.data * 1000).astype(np.int32))
        pipe = dc.Pipeline().detrend("time").taper(time=0.05)
        assert pipe(ints.drop_data()).dtype == pipe(ints).dtype == np.float64

    def test_meta_refuses_data_dependent(self, patch):
        """A step whose metadata depend on the data cannot run on metadata."""
        with pytest.raises(PatchDataError, match="Dropna"):
            dc.Pipeline().detrend("time").dropna("time")(patch.drop_data())

    @pytest.mark.parametrize(
        ("pipe", "error"),
        [
            (dc.Pipeline(Counted()).detrend("money"), ParameterError),
            (dc.Pipeline(Counted()).velocity_to_strain_rate(), PatchAttributeError),
        ],
    )
    def test_checked_before_kernels(self, patch, pipe, error):
        """A step which cannot run fails before any kernel runs."""
        before = len(_CALLS)
        with pytest.raises(error):
            pipe(patch)
        assert len(_CALLS) == before

    def test_runs_after_data_dependent(self, patch):
        """Steps after a data-dependent one still run, as a chain does."""
        pipe = dc.Pipeline().dropna("time").detrend("time")
        assert pipe(patch).attrs == patch.dropna("time").detrend("time").attrs

    def test_warns_once(self, patch):
        """A warning from a step's metadata shows once, not again for the check."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            dc.Pipeline().radians_to_strain()(patch)
        assert len(caught) == 1

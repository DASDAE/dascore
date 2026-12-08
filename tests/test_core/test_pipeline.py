"""Tests for Pipeline: recording patch operations and running them as one."""

from __future__ import annotations

import inspect
import pickle

import numpy as np
import pytest

import dascore as dc
from dascore.core.pipeline import _add_recorders, _recorder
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

    def test_frozen(self):
        """The steps cannot be replaced."""
        with pytest.raises(AttributeError):
            dc.Pipeline().steps = ()

    def test_equal_hashable_picklable(self):
        """Pipelines with the same steps are equal, hash alike and round-trip."""
        one, two = dc.Pipeline().abs(), dc.Pipeline().abs()
        assert one == two and len({one, two}) == 1
        assert one != dc.Pipeline().detrend("time")
        assert pickle.loads(pickle.dumps(one)) == one
        assert "Abs()" in repr(one) and repr(dc.Pipeline()) == "Pipeline()"

    def test_flattens(self):
        """Pipelines given to the constructor or to pipe are spliced in."""
        base = dc.Pipeline().detrend("time")
        both = dc.Pipeline(base, Counted(), base)
        assert len(both.steps) == 3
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

    def test_body_reading_patch(self):
        """
        A method which reads the patch to build its operation is refused.

        Internal: every DASCore method builds its operation without reading.
        """

        def peek(self, /):
            return Counted().run(self.data)

        peek.__name__ = "peek"
        with pytest.raises(ParameterError, match="reads the patch"):
            _recorder(peek)(dc.Pipeline())

    def test_name_clash(self):
        """
        An operation named like a pipeline member is refused at generation.

        Internal: no DASCore operation is named so.
        """

        class Host:
            def steps(self):
                """An operation which would hide Pipeline.steps."""

            steps.__processor__ = Counted

        with pytest.raises(ParameterError, match="steps"):
            _add_recorders(Host)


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
        assert out.attrs.history == expected.attrs.history

    def test_meta_matches_patch(self, patch):
        """On metadata the result is the metadata of the run, history and ids too."""
        # Detrend keeps the metadata, and set_units() is a no-op.
        pipe = dc.Pipeline().detrend("time").set_units().isel(time=slice(None, 100))
        pipe = pipe.pipe(Counted()).rename_coords(time="t")
        meta, ran = pipe(patch.drop_data()), pipe(patch).drop_data()
        assert meta == ran and meta.attrs == ran.attrs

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

    def test_spool_map(self):
        """A pipeline maps over a spool's patches."""
        spool = dc.get_example_spool()
        pipe = dc.Pipeline().detrend("time").abs()
        assert spool.map(pipe) == [x.detrend("time").abs() for x in spool]

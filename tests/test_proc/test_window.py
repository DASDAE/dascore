"""Tests for windows of a patch: the declaration, reductions, and apply."""

from __future__ import annotations

import copy
import dataclasses
import pickle
import sys
import tracemalloc
import warnings
from fractions import Fraction
from typing import ClassVar

import numpy as np
import pytest
from scipy.signal import detrend

import dascore as dc
from dascore._lazy.recipe import Recipe
from dascore.core import processor as processor_module
from dascore.core.processor import (
    PatchProcessor,
    captured_operation,
    register_kernel,
)
from dascore.core.source import ArraySource
from dascore.exceptions import (
    FilterValueError,
    LazyOperationError,
    ParameterError,
    PatchAttributeError,
    PatchCoordinateError,
    PatchError,
)
from dascore.proc import window as window_module
from dascore.proc.basic import PowCoord
from dascore.proc.filter import SlopeFilter
from dascore.proc.rolling import _rolling_pandas
from dascore.proc.taper import TaperRange
from dascore.proc.whiten import Whiten
from dascore.proc.window import PatchWindow, Windowed, WindowReduce
from dascore.transform.hilbert import Envelope
from dascore.units import percent
from dascore.utils import array_api as array_api_module
from dascore.utils.array_api import (
    array_namespace,
    backend_name,
    device,
    to_numpy,
)
from dascore.warnings import NumpyFallbackWarning

REDUCERS = ("mean", "median", "min", "max", "std", "sum")


@pytest.fixture(scope="module")
def ramp():
    """Six samples counting up along time, labelled by their position."""
    return dc.Patch(data=np.arange(6.0), coords={"time": np.arange(6)}, dims=("time",))


@pytest.fixture(scope="module")
def patch():
    """A two dimensional patch of random values, so no reduction is trivial."""
    example = dc.get_example_patch()
    data = np.random.default_rng(0).standard_normal(example.shape)
    return example.new(data=data)


def _rolled(patch, name="mean", **kwargs):
    """What the deprecated rolling gives, with its warning swallowed."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return getattr(patch.rolling(**kwargs), name)()


class TestDeclaration:
    """`Patch.window` states a window and computes nothing."""

    def test_needs_a_dimension(self, patch):
        """A window of nothing is refused."""
        with pytest.raises(ParameterError, match="needs a dimension"):
            patch.window()

    def test_overlap_and_step_refused(self, patch):
        """The two say the same thing, so only one may be given."""
        with pytest.raises(ParameterError, match="mutually exclusive"):
            patch.window(time=0.5, overlap=0.1, step=0.1)

    @pytest.mark.parametrize("fill", ("zero", [0, 1], np.zeros(2)))
    def test_fill_must_be_one_number(self, patch, fill):
        """A fill which is not a single value is refused when declared."""
        with pytest.raises(ParameterError, match="single number"):
            patch.window(time=0.5, fill=fill)

    @pytest.mark.parametrize(
        "option, choice",
        (({"ends": "shift"}, "'partial'"), ({"align": "centre"}, "'middle'")),
    )
    def test_unknown_option_refused(self, patch, option, choice):
        """A misspelt option is refused when declared, naming every choice."""
        with pytest.raises(ParameterError, match=f"must be one of .*{choice}"):
            patch.window(time=0.5, **option)

    def test_the_operation_checks_too(self, patch):
        """The operation behind a reduction refuses the same misspellings."""
        with pytest.raises(ParameterError, match="must be one of"):
            WindowReduce("mean", time=3, samples=True, align="centre")(patch)

    def test_unknown_dimension_refused(self, patch):
        """A dimension the patch lacks is refused by the operation."""
        with pytest.raises(ParameterError, match="bob"):
            patch.window(bob=3, samples=True).mean()


class TestReduce:
    """A reduction gives one value for each window, labelled by a sample."""

    def test_keeps_the_shape(self, ramp):
        """Every sample gets a window; the incomplete ones at the ends are NaN."""
        out = ramp.window(time=3, samples=True).mean()
        np.testing.assert_array_equal(out.data, [np.nan, 1, 2, 3, 4, np.nan])
        np.testing.assert_array_equal(out.get_array("time"), np.arange(6))

    def test_drop_leaves_out_the_incomplete(self, ramp):
        """With ends='drop' only the complete windows remain, and their labels."""
        out = ramp.window(time=3, samples=True, ends="drop").mean()
        np.testing.assert_array_equal(out.data, [1, 2, 3, 4])
        np.testing.assert_array_equal(out.get_array("time"), [1, 2, 3, 4])

    def test_step(self, ramp):
        """A step keeps every step-th window, labelled by every step-th sample."""
        out = ramp.window(time=3, step=2, samples=True).mean()
        np.testing.assert_array_equal(out.data, [np.nan, 2, 4])
        np.testing.assert_array_equal(out.get_array("time"), [0, 2, 4])

    def test_step_and_drop(self, ramp):
        """The complete windows of a stepped window keep their own labels."""
        out = ramp.window(time=3, step=2, samples=True, ends="drop").mean()
        np.testing.assert_array_equal(out.data, [2, 4])
        np.testing.assert_array_equal(out.get_array("time"), [2, 4])

    @pytest.mark.parametrize(
        "align, expected",
        (
            ("center", [np.nan, np.nan, 1.5, 2.5, 3.5, np.nan]),
            ("right", [np.nan, np.nan, np.nan, 1.5, 2.5, 3.5]),
            ("left", [1.5, 2.5, 3.5, np.nan, np.nan, np.nan]),
        ),
    )
    def test_align(self, ramp, align, expected):
        """The label is the later middle sample, the last, or the first."""
        out = ramp.window(time=4, samples=True, align=align).mean()
        np.testing.assert_array_equal(out.data, expected)

    def test_window_as_long_as_the_data(self, ramp):
        """One window fits, and it is the middle sample's."""
        out = ramp.window(time=6, samples=True).mean()
        expected = np.full(6, np.nan)
        expected[3] = 2.5
        np.testing.assert_array_equal(out.data, expected)

    def test_longer_than_the_data_refused(self, ramp):
        """A window which could never be complete is refused."""
        with pytest.raises(ParameterError, match="larger than coordinate"):
            ramp.window(time=7, samples=True).mean()

    def test_no_complete_window(self, ramp):
        """With no window complete, every value is NaN, or nothing is left."""
        window = {"time": 6, "step": 4, "samples": True}
        np.testing.assert_array_equal(ramp.window(**window).mean().data, [np.nan] * 2)
        assert ramp.window(**window, ends="drop").mean().shape == (0,)

    @pytest.mark.parametrize("size", (3, 150))
    def test_one_dimension_uses_numpys_std(self, size):
        """A patch of one dimension is reduced as any other: ddof of zero."""
        data = np.arange(400.0) ** 2
        coords = {"time": np.arange(400)}
        squares = dc.Patch(data=data, coords=coords, dims=("time",))
        out = squares.window(time=size, samples=True, ends="drop").std()
        view = np.lib.stride_tricks.sliding_window_view(data, size)
        np.testing.assert_allclose(out.data, view.std(axis=-1), rtol=1e-9)

    def test_small_window_of_one_dimension(self):
        """The first complete windows of a short patch, by hand."""
        data = np.arange(6.0) ** 2
        squares = dc.Patch(data=data, coords={"time": np.arange(6)}, dims=("time",))
        out = squares.window(time=3, samples=True, align="right").std()
        np.testing.assert_allclose(
            out.data[2:], [np.std(data[i : i + 3]) for i in range(4)]
        )

    def test_other_layouts(self):
        """Three dimensions and a descending coordinate reduce the same way."""
        data = np.random.default_rng(3).standard_normal((3, 4, 20))
        coords = {"a": np.arange(3), "b": np.arange(4), "time": np.arange(20)[::-1]}
        cube = dc.Patch(data=data, coords=coords, dims=("a", "b", "time"))
        out = cube.window(time=5, step=2, samples=True, ends="drop").max()
        np.testing.assert_array_equal(
            out.get_array("time"), [17, 15, 13, 11, 9, 7, 5, 3]
        )
        np.testing.assert_array_equal(out.data[..., 0], data[..., 0:5].max(axis=-1))
        np.testing.assert_array_equal(out.data[..., -1], data[..., 14:19].max(axis=-1))

    def test_complex_stays_complex(self):
        """Complex data keep both parts."""
        data = np.arange(6) * 1j
        turned = dc.Patch(data=data, coords={"time": np.arange(6)}, dims=("time",))
        out = turned.window(time=3, samples=True, ends="drop").mean()
        np.testing.assert_array_equal(out.data, np.array([1j, 2j, 3j, 4j]))

    def test_unknown_name_refused(self, patch):
        """A reduction named by a string must be one of the six."""
        with pytest.raises(ParameterError, match="A reduction is a function"):
            patch.window(time=3, samples=True).reduce("var")

    def test_fast_engine_is_taken(self, patch, monkeypatch):
        """
        A long window named by a string goes to pandas; arguments keep it out.

        A performance guard that keeps its spy: NumPy's reduction gives the
        same values, only slower, and no input that fits in memory makes it
        unaffordable, so the calls are its only witness.
        """
        calls = []

        def counted(*args, **kwargs):
            """Note the call and make it."""
            calls.append(args[1])
            return _rolling_pandas(*args, **kwargs)

        monkeypatch.setattr(window_module, "_rolling_pandas", counted)
        window = patch.window(time=400, samples=True)
        window.std()
        window.reduce(np.std)
        window.reduce("std", ddof=1)
        patch.window(time=3, samples=True).std()
        assert calls == ["std"]

    def test_arguments_to_a_named_reduction(self, patch):
        """A named reduction given arguments is NumPy's with them, any length."""
        long = patch.window(time=400, samples=True, ends="drop")
        out = long.reduce("std", ddof=1)
        expected = np.std(patch.data[:, :400], ddof=1, axis=-1)
        np.testing.assert_allclose(out.data[:, 0], expected)
        assert out.attrs.history[-1].endswith(".reduce(ddof='1',function='std')")

    @pytest.mark.parametrize("ends, fill", (("drop", None), ("pad", 2.5)))
    @pytest.mark.parametrize("align", ("center", "right", "left"))
    def test_fast_engine_with_drop_and_fill(self, patch, ends, fill, align):
        """The fast engine agrees when windows are dropped or filled out."""
        window = patch.window(time=400, samples=True, align=align, ends=ends, fill=fill)
        np.testing.assert_allclose(
            window.mean().data, window.reduce(np.mean).data, rtol=1e-9, atol=1e-9
        )

    @pytest.mark.wasm_skip
    @pytest.mark.parametrize("name", REDUCERS)
    @pytest.mark.parametrize("align", ("center", "right", "left"))
    @pytest.mark.parametrize("step", (1, 3, 4))
    @pytest.mark.parametrize("size", (400, 401))
    def test_fast_engine_agrees(self, patch, name, align, step, size):
        """A long window, which another engine answers, gives NumPy's values."""
        # An odd window centres where pandas does, so its answer is used whole.
        window = patch.window(time=size, step=step, samples=True, align=align)
        named = getattr(window, name)()
        by_function = window.reduce(getattr(np, name))
        np.testing.assert_allclose(
            named.data, by_function.data, equal_nan=True, rtol=1e-9, atol=1e-9
        )
        assert np.isnan(named.data).sum() == np.isnan(by_function.data).sum() > 0

    def test_each_dimension(self, patch):
        """Either dimension can be windowed, and the other is untouched."""
        out = patch.window(distance=5, samples=True).max()
        assert out.shape == patch.shape
        expected = patch.data[0:5].max(axis=0)
        np.testing.assert_array_equal(out.data[2], expected)

    def test_arguments_reach_the_function(self, patch):
        """What is given after the function is passed on to it, by name too."""
        window = patch.window(time=50, samples=True, ends="drop")
        expected = np.percentile(patch.data[:, :50], 80, axis=-1)
        np.testing.assert_allclose(
            window.reduce(np.percentile, 80).data[:, 0], expected
        )
        np.testing.assert_allclose(
            window.reduce(np.percentile, q=80).data[:, 0], expected
        )

    def test_units_and_percent(self, patch):
        """A step in coordinate units and an overlap in percent say the same."""
        step = patch.get_coord("time").step
        by_step = patch.window(time=20 * step, step=5 * step).mean()
        by_overlap = patch.window(time=20, overlap=75 * percent, samples=True).mean()
        assert by_step.shape == by_overlap.shape == (300, 400)
        np.testing.assert_array_equal(by_step.data, by_overlap.data)

    def test_integers_become_floats(self, patch):
        """The result is float64, so an incomplete window can be NaN."""
        ints = patch.new(data=np.ones(patch.shape, np.int16))
        out = ints.window(time=3, samples=True).sum()
        assert out.dtype == out.data.dtype == np.float64
        assert np.isnan(out.data[:, 0]).all() and (out.data[:, 1:-1] == 3).all()
        # With nothing to pad, the values and the stated dtype are still floats.
        whole = ints.window(time=3, samples=True, ends="drop").reduce(np.sum)
        assert whole.dtype == whole.data.dtype == np.float64

    def test_one_dimension_only(self, patch):
        """A reduction over two windowed dimensions is refused."""
        with pytest.raises(ParameterError, match="exactly one dimension"):
            patch.window(time=3, distance=3, samples=True).mean()

    @pytest.mark.parametrize("option", ({"taper": "hann"}, {"analysis": "hann"}))
    def test_blending_options_refused(self, patch, option):
        """Nothing is blended, so a taper or analysis window is refused."""
        with pytest.raises(ParameterError, match="blends nothing"):
            patch.window(time=3, samples=True, **option).mean()

    def test_fill_completes_the_ends(self, ramp):
        """With a fill, the end windows are computed over the filled-out data."""
        out = ramp.window(time=3, samples=True, fill=0).mean()
        np.testing.assert_allclose(out.data, [1 / 3, 1, 2, 3, 4, 3])
        stepped = ramp.window(time=3, step=2, samples=True, fill=np.nan)
        np.testing.assert_allclose(stepped.reduce(np.nanmean).data, [0.5, 2, 4])

    def test_fill_on_integers(self):
        """A fill the data's dtype cannot hold is not cut down to fit it."""
        coords = {"time": np.arange(6)}
        ints = dc.Patch(data=np.arange(6), coords=coords, dims=("time",))
        out = ints.window(time=3, samples=True, fill=0.5).sum()
        np.testing.assert_allclose(out.data, [1.5, 3, 6, 9, 12, 9.5])
        holed = ints.window(time=3, samples=True, fill=np.nan).reduce(np.nanmean)
        np.testing.assert_allclose(holed.data, [0.5, 1, 2, 3, 4, 4.5])

    def test_complex_fill_on_doubles(self):
        """A complex fill makes the result complex, so it is kept."""
        ones = dc.Patch(data=np.ones(6), coords={"time": np.arange(6)}, dims=("time",))
        out = ones.window(time=3, samples=True, fill=1j).mean()
        assert out.dtype == out.data.dtype == np.complex128
        assert out.data[0] == pytest.approx(2 / 3 + 1j / 3)

    def test_fill_out_of_the_dtypes_range(self):
        """A fill outside what the data's integers hold is still itself."""
        coords = {"time": np.arange(6)}
        small = dc.Patch(data=np.arange(6, dtype="u1"), coords=coords, dims=("time",))
        out = small.window(time=3, samples=True, fill=-1).min()
        np.testing.assert_array_equal(out.data, [-1, 0, 1, 2, 3, -1])
        short = dc.Patch(data=np.arange(6, dtype="i2"), coords=coords, dims=("time",))
        out = short.window(time=3, samples=True, fill=100_000).max()
        np.testing.assert_array_equal(out.data, [100_000, 2, 3, 4, 5, 100_000])

    def test_fill_with_drop_refused(self, ramp):
        """A fill completes the windows which drop would leave out."""
        with pytest.raises(ParameterError, match="one or the other"):
            ramp.window(time=3, samples=True, ends="drop", fill=9.0).mean()

    def test_fill_agrees_with_no_fill_inside(self, patch):
        """A fill changes only the windows which reach past the data."""
        plain = patch.window(time=9, samples=True, align="right").std()
        filled = patch.window(time=9, samples=True, align="right", fill=1.0).std()
        np.testing.assert_allclose(filled.data[:, 8:], plain.data[:, 8:])
        assert not np.isnan(filled.data).any()

    def test_lazy_refused(self):
        """A lazy patch is refused, and nothing is read."""
        recipe = Recipe.from_source(ArraySource.full((4, 30), 1.0))
        coords = {"distance": np.arange(4), "time": np.arange(30)}
        lazy = dc.Patch(data=recipe, coords=coords, dims=("distance", "time"))
        with pytest.raises(LazyOperationError):
            lazy.window(time=3, samples=True).mean()


class TestBlocks:
    """align='middle' labels a window at its centre; ends='partial' keeps short ones."""

    @staticmethod
    def _ramp(coord):
        """A patch counting up along x, labelled by `coord`."""
        data = np.arange(float(len(coord)))
        return dc.Patch(data=data, coords={"x": coord}, dims=("x",))

    def test_pairs(self):
        """The issue's channel pairs: (0, 1), (2, 3), (4, 5), labelled between."""
        patch = dc.get_example_patch().select(distance=(0, 6), samples=True)
        patch = patch.new(data=np.arange(6.0)[:, None] * np.ones(patch.shape))
        window = {"distance": 2, "step": 2, "samples": True, "align": "middle"}
        out = patch.window(**window, ends="drop").mean()
        np.testing.assert_array_equal(out.data[:, 0], [0.5, 2.5, 4.5])
        np.testing.assert_array_equal(out.get_array("distance"), [0.5, 2.5, 4.5])
        assert out.get_coord("distance").step == 2

    @pytest.mark.parametrize(
        "size, values, labels",
        ((2, [0.5, 2.5, 4.5], [0.5, 2.5, 4.5]), (3, [1, 4], [1, 4])),
    )
    def test_odd_and_even(self, ramp, size, values, labels):
        """Blocks start at the first sample; integer labels stay whole when they can."""
        window = {"time": size, "step": size, "samples": True, "align": "middle"}
        out = ramp.window(**window, ends="drop").mean()
        np.testing.assert_array_equal(out.data, values)
        labels_out = out.get_array("time")
        np.testing.assert_array_equal(labels_out, labels)
        assert labels_out.dtype.kind == ("i" if size == 3 else "f")

    def test_overlapping(self, ramp):
        """Overlapping windows are labelled at their centres too; NaN past the end."""
        out = ramp.window(time=4, samples=True, align="middle").mean()
        np.testing.assert_array_equal(out.data, [1.5, 2.5, 3.5, np.nan, np.nan, np.nan])
        np.testing.assert_array_equal(out.get_array("time"), np.arange(6) + 1.5)

    def test_time(self, patch):
        """Time labels move on half a window: a window of 4 is 1.5 steps on."""
        window = patch.window(time=4, step=4, samples=True, align="middle", ends="drop")
        out = window.mean()
        time = patch.get_coord("time")
        assert out.get_coord("time").min() == time.min() + 1.5 * time.step
        assert out.get_coord("time").step == 4 * time.step

    @pytest.mark.parametrize(
        "start, step, labels",
        ((10, -1, [9.5, 7.5, 5.5]), (6.0, -0.5, [5.75, 4.75, 3.75])),
    )
    def test_descending(self, start, step, labels):
        """A descending coordinate is labelled between each pair, downwards."""
        patch = self._ramp(dc.get_coord(start=start, step=step, shape=(6,)))
        out = patch.window(x=2, step=2, samples=True, align="middle").mean()
        np.testing.assert_array_equal(out.data, [0.5, 2.5, 4.5])
        np.testing.assert_array_equal(out.get_array("x"), labels)

    def test_exact_fractional_step(self):
        """A 3 Hz time grid stays exact, its centres a sixth of a second on."""
        start = np.datetime64("2020-01-01")
        coord = dc.get_coord(start=start, step=Fraction(1, 3), shape=(6,))
        out = self._ramp(coord).window(x=2, step=2, samples=True, align="middle").mean()
        got = out.get_coord("x")
        assert got.step_exact == Fraction(2, 3)
        expected = dc.get_coord(start=start, step=Fraction(1, 6), shape=(12,))
        np.testing.assert_array_equal(got.values, expected.values[1::4][:3])

    @pytest.mark.parametrize(
        "align, labels, means, maxes",
        (
            ("left", [0, 2, 4], [0.5, 2.5, 4], [1, 3, 4]),
            ("middle", [0.5, 2.5, 4.5], [0.5, 2.5, 4], [1, 3, 4]),
            ("center", [0, 2, 4], [0, 1.5, 3.5], [0, 2, 4]),
            ("right", [0, 2, 4], [0, 1.5, 3.5], [0, 2, 4]),
        ),
    )
    def test_partial(self, align, labels, means, maxes):
        """Five samples in pairs: a short window is reduced over what it has."""
        patch = self._ramp(dc.get_coord(start=0, step=1, shape=(5,)))
        window = patch.window(x=2, step=2, samples=True, align=align, ends="partial")
        np.testing.assert_array_equal(window.mean().data, means)
        np.testing.assert_array_equal(window.max().data, maxes)
        np.testing.assert_array_equal(window.mean().get_array("x"), labels)

    def test_labels_run(self):
        """Evenly sampled labels stored as they are move on half a window too."""
        values = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
        coord = dc.get_coord(data=values, step=0.1, snap=False)
        out = self._ramp(coord).window(x=2, step=2, samples=True, align="middle").mean()
        np.testing.assert_array_equal(out.data, [0.5, 2.5, 4.5])
        np.testing.assert_allclose(out.get_array("x"), [0.05, 0.25, 0.45])

    def test_partial_windows_are_shaped_as_complete(self):
        """A short window reaches the function with the same axes as a whole one."""
        coords = {"x": np.arange(3), "time": np.arange(5)}
        patch = dc.Patch(data=np.ones((3, 5)), coords=coords, dims=("x", "time"))
        weights = np.arange(1.0, 4.0)

        def weighted(windows, axis):
            return np.mean(windows * weights[:, None, None], axis=axis)

        window = patch.window(time=2, step=2, samples=True, ends="partial")
        out = window.reduce(weighted)
        np.testing.assert_array_equal(out.data, np.repeat(weights[:, None], 3, 1))

    @pytest.mark.parametrize("size", (5, 401))
    def test_partial_keeps_the_shape(self, patch, size):
        """With a step of one, partial fills the ends pad leaves NaN."""
        padded = patch.window(time=size, samples=True).reduce(np.mean)
        partial = patch.window(time=size, samples=True, ends="partial").mean()
        assert not np.isnan(partial.data).any()
        inside = ~np.isnan(padded.data)
        np.testing.assert_allclose(partial.data[inside], padded.data[inside])
        first = patch.data[:, : size // 2 + 1].mean(axis=1)
        np.testing.assert_allclose(partial.data[:, 0], first)

    @pytest.mark.parametrize("option", ({"ends": "partial"}, {"align": "middle"}))
    def test_blended_refuse_them(self, patch, option):
        """Blended windows have no label to place and are always padded."""
        with pytest.raises(ParameterError, match="apply to reductions"):
            patch.window(time=0.5, **option).detrend("time")

    def test_fill_with_partial_refused(self, ramp):
        """A fill completes the windows which partial reduces as they are."""
        with pytest.raises(ParameterError, match="one or the other"):
            ramp.window(time=3, samples=True, ends="partial", fill=9.0).mean()


class TestRollingParity:
    """A window labelled like `rolling` gives what `rolling` gave."""

    @pytest.mark.parametrize("name", REDUCERS)
    @pytest.mark.parametrize("size, step", ((3, 1), (4, 1), (10, 3), (7, 7), (250, 2)))
    def test_right_is_rolling(self, patch, name, size, step):
        """align='right' is rolling's default label, step or no step."""
        window = patch.window(time=size, step=step, samples=True, align="right")
        out = getattr(window, name)()
        old = _rolled(patch, name, time=size, step=step, samples=True)
        assert out.coords == old.coords
        np.testing.assert_allclose(out.data, old.data, equal_nan=True)

    def test_stepped_center_is_not_rollings(self):
        """With a step, a window is on its label, where rolling's was off it."""
        coords = {"time": np.arange(12)}
        ramp = dc.Patch(data=np.arange(12.0), coords=coords, dims=("time",))
        out = ramp.window(time=3, step=2, samples=True).mean()
        np.testing.assert_array_equal(out.data, [np.nan, 2, 4, 6, 8, 10])
        old = _rolled(ramp, time=3, step=2, samples=True, center=True, engine="numpy")
        assert not np.array_equal(out.data, old.data, equal_nan=True)

    @pytest.mark.parametrize("size", (3, 4, 9, 250))
    def test_center_is_rolling_centered(self, patch, size):
        """With no step, the default label is rolling's center=True."""
        out = patch.window(time=size, samples=True).mean()
        old = _rolled(patch, time=size, samples=True, center=True)
        assert out.coords == old.coords
        np.testing.assert_allclose(out.data, old.data, equal_nan=True)

    def test_rolling_warns(self, patch):
        """`rolling` still works, and says what replaces it."""
        with pytest.warns(DeprecationWarning, match=r"Patch\.window"):
            patch.rolling(time=3, samples=True).mean()

    def test_operations_built_on_it_do_not_warn(self, patch):
        """The transforms which roll inside themselves warn of nothing."""
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            patch.stalta(time=(0.01, 0.1))
            patch.fbe(time=(10, 50), window=0.1)


class TestIdentity:
    """A windowed operation records its window in history and in its id."""

    def test_reduction_history(self, patch):
        """The call is written as it is made: the window, then the reduction."""
        out = patch.window(time=3, samples=True, ends="drop").mean()
        assert out.attrs.history[-1] == (
            "window(ends='drop',samples='True',time='3').mean()"
        )

    def test_reduce_history(self, patch):
        """A function is named, with what it was given."""
        out = patch.window(time=0.5, step=0.25).reduce(np.percentile, 80)
        assert out.attrs.history[-1] == (
            "window(step='0.25',time='0.5').reduce(args='(80)',function='percentile')"
        )

    def test_every_option_is_written(self, patch):
        """Each option a call set is in what history says of it."""
        window = {"time": 3, "samples": True, "align": "right", "fill": 1.0}
        out = patch.window(**window, overlap=1).max()
        assert out.attrs.history[-1] == (
            "window(align='right',fill='1.0',overlap='1',samples='True',time='3').max()"
        )
        tiles = patch.window(time=64, step=32, samples=True, fill=1.0)
        stacked = tiles.apply(np.positive, mode="stack", engine="numpy")
        assert stacked.attrs.history[-1] == (
            "window(fill='1.0',samples='True',step='32',time='64')"
            ".apply(engine='numpy',function='positive',mode='stack')"
        )

    def test_apply_history(self, patch):
        """An applied function is named after its window."""
        out = patch.window(time=0.5, taper="triang").apply(np.positive)
        assert out.attrs.history[-1] == (
            "window(taper='triang',time='0.5').apply(function='positive')"
        )

    @pytest.mark.parametrize(
        "change",
        ({"time": 4}, {"step": 2}, {"ends": "drop"}, {"align": "right"}, {"fill": 0}),
    )
    def test_window_is_part_of_the_id(self, patch, change):
        """The same call has one id; any change to the window makes another."""
        base = {"time": 3, "samples": True}
        first = patch.window(**base).mean()
        again = patch.window(**base).mean()
        other = patch.window(**(base | change)).mean()
        assert first.attrs.data_id == again.attrs.data_id != patch.attrs.data_id
        assert other.attrs.data_id != first.attrs.data_id


class TestApply:
    """`apply` hands the windows to a function and blends or stacks them."""

    def test_step_is_the_overlap_it_leaves(self, patch):
        """A step says what an overlap of the rest of the window says."""

        def demean(tiles):
            """Take each window's own mean from it, so the tiling shows."""
            return tiles - tiles.mean(axis=-1, keepdims=True)

        by_step = patch.window(time=64, step=48, samples=True).apply(demean)
        by_overlap = patch.window(time=64, overlap=16, samples=True).apply(demean)
        other = patch.window(time=64, overlap=32, samples=True).apply(demean)
        np.testing.assert_array_equal(by_step.data, by_overlap.data)
        assert not np.allclose(by_step.data, other.data)

    def test_gaps_refused(self, patch):
        """Windows which leave samples uncovered cannot be blended."""
        with pytest.raises(ParameterError, match="gaps"):
            patch.window(time=64, step=100, samples=True).apply(lambda x: x)

    @pytest.mark.parametrize("mode", ("overlap_add", "stack"))
    @pytest.mark.parametrize("compiled", (False, True))
    def test_fill_is_what_a_window_holds_past_the_data(self, patch, mode, compiled):
        """Either engine and either mode hand the function the fill."""
        numba = pytest.importorskip("numba") if compiled else None
        channel = patch.select(distance=0, samples=True).squeeze()

        def lowest(tiles):
            """Every sample replaced by the lowest its window (or stack) holds."""
            return np.full(tiles.shape, tiles.min())

        function = numba.njit(lowest) if compiled else lowest
        window = {"time": 64, "samples": True}
        plain = channel.window(**window).apply(function, mode=mode)
        filled = channel.window(**window, fill=-99.0).apply(function, mode=mode)
        # Only the fill is that low, and without one nothing is.
        assert filled.data.min() == -99.0 and plain.data.min() > -99.0

    def test_fill_widens_integers(self, patch):
        """An integer patch given a fractional fill holds it whole."""
        ints = patch.new(data=np.ones(patch.shape, np.int16))
        seen = []

        def peek(tiles):
            """Keep the lowest value handed over."""
            seen.append(tiles.min())
            return tiles

        ints.window(time=64, samples=True, fill=0.5).apply(peek)
        assert set(seen) == {0.5}

    def test_complex_fill_reaches_a_compiled_function(self, patch):
        """The compiled engine keeps both parts of a complex fill."""
        numba = pytest.importorskip("numba")
        window = patch.window(time=8, samples=True, fill=1 + 2j)
        # A window's sum reaches every sample of it, so the fill reaches the data.
        compiled = window.apply(numba.njit(lambda tile: tile + tile.sum()))
        plain = window.apply(lambda tiles: tiles + tiles.sum(axis=-1, keepdims=True))
        assert np.iscomplexobj(compiled.data)
        np.testing.assert_allclose(compiled.data, plain.data, atol=1e-6)

    def test_fill_is_part_of_the_id(self, patch):
        """Two fills are two results."""
        window = {"time": 64, "samples": True}
        first = patch.window(**window).apply(np.negative)
        other = patch.window(**window, fill=1.0).apply(np.negative)
        assert first.attrs.data_id != other.attrs.data_id

    @pytest.mark.parametrize("option", ({"ends": "drop"}, {"align": "right"}))
    def test_reduction_options_refused(self, patch, option):
        """Blended windows have no label to align and are always padded."""
        with pytest.raises(ParameterError, match="apply to reductions"):
            patch.window(time=64, samples=True, **option).apply(lambda x: x)


class _Shrinks(dc.PatchProcessor):
    """An operation whose kernel returns less than its metadata states."""

    name = None

    def kernel(self, data):
        """Return all but the last sample of the last axis."""
        return data[..., :-1]


class _Lags(dc.PatchProcessor):
    """
    Each sample less the one `lag` before it, on any array library.

    The first `lag` samples have none before them and are left NaN, which
    `halo` says. With `ahead` it is the sample `lag` after which is taken,
    and the last samples which are left NaN. Every `every`-th sample is
    kept, from sample `skip`.
    """

    name = None
    position_free = True

    lag: int = 3
    every: int = 1
    skip: int = 0
    ahead: bool = False

    def get_metadata(self, meta):
        """Return the samples kept along time, and its axis."""
        kept = slice(self.skip, None, self.every)
        coords, _ = meta.coords.isel(time=kept)
        return meta.new(coords=coords), {"axis": meta.get_axis("time")}

    def halo(self, plan):
        """Return how far before or after a sample the other one lies."""
        return {plan["axis"]: (0, self.lag) if self.ahead else (self.lag, 0)}

    def kernel(self, data, *, axis):
        """Return the differences, NaN where there is nothing to take."""
        xp = array_namespace(data)
        moved = xp.moveaxis(data, axis, -1)
        shape = (*moved.shape[:-1], self.lag)
        empty = xp.full(shape, xp.nan, dtype=moved.dtype, device=device(moved))
        made = moved[..., self.lag :] - moved[..., : -self.lag]
        parts = [-made, empty] if self.ahead else [empty, made]
        out = xp.concat(parts, axis=-1)[..., self.skip :: self.every]
        return xp.moveaxis(out, -1, axis)


def _numpy_warns() -> bool:
    """Whether this platform raises NumPy's floating-point warnings at all."""
    # WebAssembly has no floating-point exception flags for NumPy to read.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        np.zeros(1) / np.zeros(1)
    return bool(caught)


def _lagged(data: np.ndarray, lag: int, every: int = 1, ahead=False) -> np.ndarray:
    """What `_Lags` makes of the whole of some data: NaN where it has no pair."""
    empty = np.full((*data.shape[:-1], lag), np.nan)
    if ahead:
        other = np.concatenate([data, empty], axis=-1)[..., lag:]
    else:
        other = np.concatenate([empty, data], axis=-1)[..., :-lag]
    return (data - other)[..., ::every]


class _NameOnly(dc.PatchProcessor):
    """An operation which writes only its name into history."""

    name = None
    history = "method_name"

    def kernel(self, data):
        """Return the data doubled."""
        return data * 2


def _demeaned(tiles):
    """What a constant detrend along time makes of a stack of windows."""
    return detrend(tiles, axis=-1, type="constant")


class TestOperations:
    """A patch operation called on a window runs in each window."""

    @pytest.mark.parametrize(
        "window",
        (
            {"blend": "hann"},
            {"taper": "triang"},
            {"step": 75},
            {"overlap": 10},
            {"analysis": "hann", "overlap": 75},
            {"fill": 2.5},
            {"distance": 40},
        ),
        ids=lambda x: next(iter(x)),
    )
    def test_window_options_reach_the_blend(self, patch, window):
        """Each option gives what the same function gives through apply."""
        window = {k: v for k, v in window.items() if k != "blend"}
        declared = patch.window(time=100, samples=True, **window)
        out = declared.detrend("time", "constant")
        expected = declared.apply(_demeaned)
        np.testing.assert_allclose(out.data, expected.data, rtol=1e-10, atol=1e-10)
        # A mean along time is the same whichever distances share its window.
        if window and "distance" not in window:
            plain = patch.window(time=100, samples=True).detrend("time", "constant")
            assert not np.allclose(out.data, plain.data)

    def test_fill_widens_integers(self, patch):
        """A fill integers cannot hold is not cut down to one they can."""
        ints = patch.new(data=np.ones(patch.shape, np.int16))
        window = ints.window(time=100, samples=True, fill=2.5)
        out = window.detrend("time", "constant")
        expected = window.apply(_demeaned)
        np.testing.assert_allclose(out.data, expected.data, atol=1e-10)
        # The first window is half fill, so its ones are not its mean.
        assert not np.isclose(out.data[0, 0], 0) and np.isclose(out.data[0, 1000], 0)

    def test_taper_is_the_operation(self, patch):
        """`taper` on a window is the patch operation, not the window's option."""
        out = patch.window(time=100, samples=True).taper(time=0.1)
        expected = Windowed(dc.proc.Taper(time=0.1), time=100, samples=True)(patch)
        assert out.equals(expected)
        assert not np.allclose(out.data, patch.data)

    def test_no_option_hides_an_operation(self, patch):
        """No field of the window has the name of an operation it could run."""
        fields = {x.name for x in dataclasses.fields(PatchWindow)}
        operations = {
            x for x in dir(dc.Patch) if hasattr(getattr(dc.Patch, x), "__processor__")
        }
        assert len(operations) > 50 and not fields & operations

    def test_data_type_is_the_operations(self, patch):
        """What the operation says its result is, the windowed result is."""
        window = patch.window(time=100, samples=True)
        assert window.envelope("time").attrs.data_type == "envelope"
        assert window.hilbert("time").attrs.data_type == ""

    def test_what_is_returned_is_the_windowed_call(self, patch):
        """The method found on a window is named for the operation alone."""
        window = patch.window(time=100, samples=True)
        assert window.detrend.__name__ == "detrend"
        # The bypass of the operation is not the bypass of this call.
        assert not hasattr(window.detrend, "raw_function")
        assert copy.copy(window).detrend("time").equals(window.detrend("time"))

    def test_is_the_function_applied(self, patch):
        """An operation in a window is its kernel applied to each window."""
        window = patch.window(time=0.5, distance=40)
        out = window.abs()
        expected = window.apply(np.abs)
        assert out.shape == patch.shape and out.coords == patch.coords
        np.testing.assert_allclose(out.data, expected.data, rtol=1e-12, atol=1e-12)

    def test_each_window_is_treated_alone(self, patch):
        """Windows which abut each have their own trend taken out."""
        length = patch.shape[1] // 100 * 100
        whole = patch.select(time=(0, length), samples=True)
        out = whole.window(time=100, overlap=0, samples=True).detrend("time")
        pieces = [
            whole.select(time=(x, x + 100), samples=True).detrend("time").data
            for x in range(0, length, 100)
        ]
        np.testing.assert_allclose(out.data, np.concatenate(pieces, axis=1), atol=1e-12)
        assert not np.allclose(out.data, whole.detrend("time").data)

    def test_arguments_reach_the_operation(self, patch):
        """Positional and keyword arguments are the method's own."""
        window = patch.window(time=100, samples=True)
        by_position = window.detrend("time", "constant")
        by_name = window.detrend(dim="time", type="constant")
        assert by_position.equals(by_name)
        assert not np.allclose(by_position.data, window.detrend("time").data)

    def test_dimensions_in_any_order(self, patch):
        """The windows are the same whichever dimension is named first."""
        one = patch.window(time=100, distance=30, samples=True).detrend("time")
        other = patch.window(distance=30, time=100, samples=True).detrend("time")
        np.testing.assert_array_equal(one.data, other.data)

    def test_analysis_window(self, patch):
        """Under an analysis window an untouched window still comes back."""
        window = patch.window(time=64, overlap=48, samples=True, analysis="hann")
        np.testing.assert_allclose(window.real().data, patch.data, atol=1e-10)

    def test_fill_is_what_a_window_holds_past_the_data(self, patch):
        """The operation sees the fill where its window leaves either end."""
        window = {"time": 100, "samples": True}
        zeros = patch.window(**window).detrend("time", "constant")
        filled = patch.window(**window, fill=5.0).detrend("time", "constant")
        assert not np.allclose(zeros.data[:, :50], filled.data[:, :50])
        assert not np.allclose(zeros.data[:, -50:], filled.data[:, -50:])
        np.testing.assert_allclose(zeros.data[:, 100:-150], filled.data[:, 100:-150])

    def test_metadata_only_operation(self, patch):
        """An operation with no kernel sets its attrs and blends nothing."""
        ints = patch.new(data=np.ones(patch.shape, np.int16))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = ints.window(time=100, samples=True).set_units("m/s")
        assert out.attrs.data_units == dc.get_quantity("m/s")
        assert out.dtype == np.int16 and np.array_equal(out.data, ints.data)

    def test_history_of_an_operation_recording_its_name(self, patch):
        """An operation which records only its name is written as a call."""
        out = Windowed(_NameOnly(), time=100, samples=True)(patch)
        assert out.attrs.history[-1].endswith("time='100')._NameOnly()")

    def test_history(self, patch):
        """The window is written before the operation, as it is called."""
        out = patch.window(time=100, overlap=20, samples=True).detrend("time")
        expected = (
            "window(overlap='20',samples='True',time='100')"
            ".detrend(dim='time',type='linear')"
        )
        assert out.attrs.history[-1] == expected

    def test_window_and_operation_are_the_id(self, patch):
        """The same call has one id; another window or argument has another."""

        def run(size=100, kind="linear"):
            """The id of a detrend in a window."""
            window = patch.window(time=size, samples=True)
            return window.detrend("time", kind).attrs.data_id

        assert run() == run()
        assert len({run(), run(size=50), run(kind="constant")}) == 3
        assert run() != patch.detrend("time").attrs.data_id

    @pytest.mark.parametrize(
        "option",
        ({"taper": "triang"}, {"analysis": "hann"}, {"fill": 1.0}, {"step": 60}),
        ids=lambda x: next(iter(x)),
    )
    def test_every_option_is_the_id(self, patch, option):
        """Each option of the window changes the id and is written down."""
        plain = patch.window(time=100, samples=True).detrend("time")
        out = patch.window(time=100, samples=True, **option).detrend("time")
        assert out.attrs.data_id != plain.attrs.data_id
        assert next(iter(option)) in out.attrs.history[-1]

    def test_integers_warn_and_become_floats(self, patch):
        """Blended integers are floats, which the call says where it is made."""
        ints = patch.new(data=(patch.data * 100).astype(np.int16))
        match = "Blending windows of int16 data gives float32"
        with pytest.warns(UserWarning, match=match) as caught:
            out = ints.window(time=100, samples=True).abs()
        assert out.dtype == np.float32
        assert [x.filename for x in caught] == [__file__]

    def test_booleans_warn_too(self, patch):
        """Blended booleans are floats as blended integers are."""
        flags = patch.new(data=patch.data > 0)
        with pytest.warns(UserWarning, match="Blending windows of bool"):
            out = flags.window(time=100, samples=True).real()
        assert out.dtype.kind == "f"

    def test_floats_made_of_integers_do_not_warn(self, patch):
        """An operation which makes floats of integers blends floats."""
        ints = patch.new(data=(patch.data * 100).astype(np.int16))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = ints.window(time=100, samples=True).detrend("time")
        assert out.dtype == np.float64

    def test_processor_is_the_call(self, patch):
        """The processor built directly is the method on the window."""
        op = Windowed(dc.proc.Detrend(dim="time"), time=100, samples=True)
        out = patch.window(time=100, samples=True).detrend("time")
        assert op(patch).equals(out)
        assert op(patch).attrs.data_id == out.attrs.data_id


class TestEmptyEnds:
    """What an operation leaves empty at a window's ends is discarded."""

    WINDOWS: ClassVar = {
        "default": {"time": 100},
        # No more than is discarded, so what is kept of the windows abuts.
        "abutting": {"time": 100, "overlap": 7},
        "triang": {"time": 100, "taper": "triang"},
        "two_dims": {"time": 100, "distance": 30},
        "fill": {"time": 100, "fill": 2.5},
    }

    @pytest.mark.parametrize("name", WINDOWS)
    def test_every_sample_is_from_whole_windows(self, patch, name):
        """
        The blend is what the operation makes of the patch in one piece.

        A difference is the same in whichever window it is taken, so the
        windows agree wherever they overlap, and blending them gives it
        back. The patch's own first samples have nothing before them but
        the fill a window holds there, and stay empty.
        """
        out = Windowed(_Lags(lag=7), samples=True, **self.WINDOWS[name])(patch)
        expected = _lagged(patch.data, 7)
        assert np.isnan(expected[:, :7]).all() and not np.isnan(expected[:, 7:]).any()
        np.testing.assert_allclose(out.data, expected, rtol=0, atol=1e-12)

    def test_warm_up_of_a_real_nan_is_kept(self, patch):
        """Samples are discarded by where they are, not by what they hold."""
        data = patch.data.copy()
        data[:, 1000] = np.nan
        out = Windowed(_Lags(lag=7), time=100, samples=True)(patch.new(data=data))
        where = np.flatnonzero(np.isnan(out.data).any(axis=0))
        # The patch's own first samples, the NaN, and the sample it is
        # taken from: no more, though every window holds NaN somewhere.
        assert where.tolist() == [*range(7), 1000, 1007]

    @pytest.mark.parametrize("step", (None, 0.02), ids=("every", "stepped"))
    @pytest.mark.parametrize("db", (True, False))
    def test_fbe_is_the_plain_one_inside_a_window(self, patch, step, db):
        """
        Where the kept parts of windows abut, each holds its own energy.

        With an overlap of what is discarded nothing is blended, so the
        result over one window is the energy of that window alone.
        """
        # A rolling window of 25 samples leaves the first 24 empty; kept
        # every fifth sample, 5 of each window's 40.
        options = {"time": (10, 50), "window": 0.1, "step": step, "db": db}
        overlap = 24 if step is None else 25
        window = patch.window(time=200, overlap=overlap, samples=True)
        out = window.fbe(**options)
        whole = patch.fbe(**options)
        assert out.coords == whole.coords
        assert out.attrs.data_units == whole.attrs.data_units
        assert out.attrs.data_type == "frequency_band_energy"
        # Empty where the plain energy is, at the start of the patch alone.
        assert np.array_equal(np.isnan(out.data), np.isnan(whole.data))
        stride = 200 - overlap
        every, empty = (1, 24) if step is None else (5, 5)
        # The first window starts one stride before the patch.
        for start in (stride * 2, stride * 6):
            alone = patch.select(time=(start, start + 200), samples=True).fbe(**options)
            kept = slice(start // every + empty, (start + 200) // every)
            np.testing.assert_allclose(
                out.data[:, kept], alone.data[:, empty:], rtol=1e-10
            )

    @pytest.mark.parametrize("library", ("numpy", "array_api_strict", "dask"))
    def test_no_weight_adds_nothing_on_any_library(self, patch, library):
        """An infinity where a window has no weight stays out of the blend."""

        class Logs(dc.PatchProcessor):
            """The logarithm of the magnitudes, on any array library."""

            name = None

            def kernel(self, data):
                """Return the logarithms, minus infinity for a zero."""
                xp = array_namespace(data)
                return xp.log(xp.abs(data))

        data = patch.data.copy()
        data[5] = 0
        dead = patch.new(data=data)
        there = dead if library == "numpy" else _on(dead, library)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = to_numpy(Windowed(Logs(), time=100, samples=True)(there).data)
        assert np.isneginf(out[5]).all() and np.isfinite(np.delete(out, 5, 0)).all()

    def test_only_the_fill_is_quiet(self, patch):
        """NumPy is heard about the data, and not about a window's fill."""
        window = patch.window(time=200, samples=True)
        with warnings.catch_warnings():
            # A window reaching before the patch divides zeros by zeros.
            warnings.simplefilter("error")
            window.stalta(time=(5, 40), samples=True)
        data = patch.data.copy()
        # Forty zeros are behind samples 89 to 99 alone, which only two
        # windows hold: the one reaching before the patch, and the first
        # which lies wholly inside it, from sample 0 to 199.
        data[5, 50:100] = 0
        silent = patch.new(data=data).window(time=200, samples=True)
        if not _numpy_warns():
            pytest.skip("this platform raises no floating-point warnings")
        with pytest.warns(RuntimeWarning, match="invalid value"):
            silent.stalta(time=(5, 40), samples=True)

    def test_only_the_fill_is_quiet_in_dask_pieces(self, patch):
        """A piece knows which of its windows reach beyond the whole patch."""
        dask_array = pytest.importorskip("dask.array")
        data = patch.data.copy()
        chunked = dask_array.from_array(data, chunks=(300, 1000))
        out = patch.new(data=chunked).window(time=100, samples=True)
        quiet = out.stalta(time=(5, 40), samples=True)
        with warnings.catch_warnings():
            # The second piece's first windows hold data, not fill.
            warnings.simplefilter("error")
            quiet.data.compute(scheduler="synchronous")
        # Zeros behind the second piece's first samples are the data's own.
        data[5, 1000:1100] = 0
        chunked = dask_array.from_array(data, chunks=(300, 1000))
        out = patch.new(data=chunked).window(time=100, samples=True)
        heard = out.stalta(time=(5, 40), samples=True)
        if not _numpy_warns():
            pytest.skip("this platform raises no floating-point warnings")
        with pytest.warns(RuntimeWarning, match="invalid value"):
            heard.data.compute(scheduler="synchronous")

    @pytest.mark.parametrize("step", (None, 0.04), ids=("every", "stepped"))
    def test_fbe_is_close_to_the_plain_one(self, step):
        """Away from the ends, windows long beside the band change little."""
        patch = dc.get_example_patch("random_das", shape=(4, 20_000))
        options = {"time": (20, 60), "window": 0.5, "step": step, "db": False}
        out = patch.window(time=4000, overlap=1000, samples=True).fbe(**options)
        whole = patch.fbe(**options)
        assert out.coords == whole.coords
        inside = slice(*((500, -500) if step is None else (50, -50)))
        np.testing.assert_allclose(
            out.data[:, inside], whole.data[:, inside], rtol=1e-3
        )

    def test_stalta(self, patch):
        """The ratio in windows has a value wherever the plain one has."""
        out = patch.window(time=200, samples=True).stalta(time=(5, 40), samples=True)
        whole = patch.stalta(time=(5, 40), samples=True)
        assert out.coords == whole.coords
        # Rolling means reach no further back than a window's own samples,
        # so the ratio is the plain one everywhere: empty until the long
        # window is behind a sample, and never taken from a window's fill.
        assert np.isnan(whole.data[:, :39]).all()
        np.testing.assert_allclose(out.data, whole.data, rtol=1e-9, equal_nan=True)

    @pytest.mark.parametrize("length", (2000, 1999, 1998, 1997, 101))
    @pytest.mark.parametrize("every", (1, 4))
    def test_trailing_ends_are_empty_too(self, patch, length, every):
        """
        What has nothing after it is empty at the end of the patch too.

        How many samples that is depends on where the patch ends among
        the samples kept, not on where a window does.
        """
        short = patch.select(time=(0, length), samples=True)
        operation = _Lags(lag=7, every=every, ahead=True)
        out = Windowed(operation, time=100, overlap=20, samples=True)(short)
        expected = _lagged(short.data, 7, every=every, ahead=True)
        assert np.isnan(expected[:, -1]).all() and not np.isnan(expected[:, 0]).any()
        np.testing.assert_allclose(out.data, expected, rtol=0, atol=1e-12)
        np.testing.assert_allclose(operation(short).data, expected, rtol=0, atol=1e-12)


class TestEveryNthSample:
    """An operation may keep every n-th sample of a windowed dimension."""

    WINDOWS: ClassVar = {
        # A window of 25 samples kept, every 20, three of them left empty.
        "overlap": {"time": 100, "overlap": 20},
        # A window whose length is no multiple of the four.
        "ragged": {"time": 98, "overlap": 18},
        "two_dims": {"time": 80, "distance": 80, "overlap": 40},
        "triang": {"time": 100, "overlap": 20, "taper": "triang"},
    }

    @pytest.mark.parametrize("name", WINDOWS)
    def test_windows_land_on_one_grid(self, patch, name):
        """The blend is every fourth sample of the whole patch's result."""
        operation = _Lags(lag=10, every=4)
        out = Windowed(operation, samples=True, **self.WINDOWS[name])(patch)
        assert out.shape == (300, 500)
        assert out.coords == operation(patch).coords
        expected = _lagged(patch.data, 10, every=4)
        # Samples 0, 4 and 8 have nothing ten samples before them.
        assert np.isnan(expected[:, :3]).all() and not np.isnan(expected[:, 3:]).any()
        np.testing.assert_allclose(out.data, expected, rtol=0, atol=1e-12)

    def test_decimate(self, patch):
        """Samples picked out of windows are those picked out of the patch."""
        window = patch.window(time=100, overlap=20, samples=True)
        out = window.decimate(time=4, filter_type=None)
        whole = patch.decimate(time=4, filter_type=None)
        assert out.coords == whole.coords
        np.testing.assert_allclose(out.data, whole.data, rtol=0, atol=1e-12)

    def test_filtered_decimate(self, patch):
        """Filtered in each window, the samples are close to the plain ones."""
        smooth = patch.pass_filter(time=(None, 10))
        out = smooth.window(time=400, overlap=100, samples=True).decimate(time=4)
        whole = smooth.decimate(time=4)
        assert out.coords == whole.coords
        # But where a window reaches past the patch and holds the fill.
        np.testing.assert_allclose(
            out.data[:, 100:-100], whole.data[:, 100:-100], rtol=0, atol=1e-3
        )

    @pytest.mark.parametrize("window", ({"time": 200}, {"distance": 30}))
    def test_bounds_of_cells_go_with_the_grid(self, patch, window):
        """What `fbe` does to the bounds of time's cells, the window does."""
        time = patch.get_coord("time").values
        step = patch.get_coord("time").step
        edges = {"time_start": ("time", time), "time_stop": ("time", time + step)}
        bounded = patch.update_coords(**edges)
        whole = bounded.fbe(time=(10, 50), window=0.1)
        assert "time_start" not in whole.coords.coord_map
        windows = bounded.window(samples=True, **window)
        out = windows.fbe(time=(10, 50), window=0.1)
        assert out.coords == whole.coords
        assert set(out.coords.coord_map) == set(whole.coords.coord_map)
        # An operation which keeps them keeps them in a window too.
        kept = windows.detrend("time")
        assert kept.coords == bounded.coords


class _Typed(dc.PatchProcessor):
    """An operation which plans for a dtype, and is handed that dtype."""

    name = None
    position_free = True

    def get_metadata(self, meta):
        """Return whether the data are complex."""
        return meta, {"complex": np.dtype(meta.dtype).kind == "c"}

    def kernel(self, data, *, complex):
        """Return the data, which are what the plan was told."""
        assert (data.dtype.kind == "c") is complex
        return data


class TestWhatTheOperationIsHanded:
    """The operation plans for the window it will be given."""

    @pytest.mark.parametrize("window", ({"fill": 1 + 2j}, {"analysis": "hann"}))
    def test_plans_for_the_dtype_it_is_handed(self, patch, window):
        """A fill or an analysis window changes the dtype before the plan."""
        ints = patch.new(data=np.ones(patch.shape, np.int16))
        out = Windowed(_Typed(), time=100, overlap=20, samples=True, **window)(ints)
        assert out.dtype.kind == ("c" if "fill" in window else "f")


class TestOperationsRefused:
    """What cannot run in a window is refused when it is called."""

    @pytest.mark.parametrize("option", ({"ends": "drop"}, {"align": "right"}))
    def test_reduction_options(self, patch, option):
        """Ends and align say nothing about windows which are blended."""
        with pytest.raises(ParameterError, match="apply to reductions"):
            patch.window(time=100, samples=True, **option).detrend("time")

    def test_shape_changes(self, patch):
        """Only every n-th sample of a window, from its first, is blended."""
        with pytest.raises(ParameterError, match="or every n-th sample of it"):
            Windowed(_Lags(lag=3, skip=1, every=2), time=100, samples=True)(patch)
        # One sample for a window leaves nothing to blend.
        with pytest.raises(ParameterError, match="one sample for each window"):
            Windowed(_Lags(lag=3, every=100), time=100, samples=True)(patch)

    def test_windows_which_miss_the_grid(self, patch):
        """Windows must advance by a multiple of the samples skipped."""
        with pytest.raises(ParameterError, match="not a multiple of 4"):
            patch.window(time=100, overlap=30, samples=True).decimate(time=4)

    def test_shape_change_beside_the_window(self, patch):
        """A dimension which is not windowed keeps its length."""
        with pytest.raises(ParameterError, match="which is not windowed"):
            patch.window(distance=30, samples=True).decimate(time=4)

    def test_overlap_shorter_than_the_empty_ends(self, patch):
        """The windows must overlap by what is discarded of each."""
        # A rolling window of 25 samples leaves 24 of each window empty.
        window = patch.window(time=100, overlap=23, samples=True)
        with pytest.raises(ParameterError, match="they overlap by 23"):
            window.fbe(time=(10, 50), window=0.1)
        enough = patch.window(time=100, overlap=24, samples=True)
        assert enough.fbe(time=(10, 50), window=0.1).shape == patch.shape

    def test_analysis_window_with_empty_ends(self, patch):
        """A dual is worked out for whole windows, so neither is given."""
        window = {"time": 64, "overlap": 48, "samples": True, "analysis": "hann"}
        with pytest.raises(ParameterError, match="worked out for whole windows"):
            Windowed(_Lags(lag=3), **window)(patch)
        # Nor for an operation which keeps every n-th sample of a window.
        skipping = patch.window(time=64, overlap=48, samples=True, analysis="hann")
        with pytest.raises(ParameterError, match="worked out for whole windows"):
            skipping.decimate(time=4, filter_type=None)

    @pytest.mark.parametrize(
        "change",
        (
            lambda x: x.convert_units(distance="ft"),
            # Equality of coordinates passes over their units.
            lambda x: x.set_units(distance="ft"),
            lambda x: x.rename_coords(time="t"),
            lambda x: x.drop_private_coords(),
        ),
        ids=("values", "units", "dims", "private"),
    )
    def test_coordinate_changes(self, patch, change):
        """Nor one which changes the coordinates, which the result would lose."""
        hidden = patch.update_coords(_hidden=("time", np.arange(patch.shape[1])))
        with pytest.raises(ParameterError, match="dimensions or coordinates"):
            change(hidden.window(time=100, samples=True))

    def test_array_shaped_like_the_patch(self, patch):
        """An array which lines up with the whole patch cannot be cut yet."""
        mask = np.ones(patch.shape, bool)
        with pytest.raises(ParameterError, match="array shaped like the patch"):
            patch.window(time=100, samples=True).where(mask)

    def test_error_of_the_operation_names_the_window(self, patch):
        """What the operation raises for one window says that is where."""
        window = patch.window(time=100, samples=True)
        # A corner above what any window's sampling can hold.
        with pytest.raises(FilterValueError) as caught:
            window.pass_filter(time=(1, 1e9))
        assert "one window of Patch.window" in caught.value.__notes__[0]

    def test_absolute_values_are_refused_wherever_they_lie(self, patch):
        """Absolute values no window holds are refused as those in the first are."""
        window = patch.window(time=100, samples=True)
        start = patch.get_coord("time").min()
        for seconds in (0.0, 5.0):
            edges = [start + dc.to_timedelta64(seconds + x) for x in (0.1, 0.2)]
            with pytest.raises(ParameterError, match="has a `relative` argument"):
                window.line_mute(time=tuple(edges), relative=False)

    @pytest.mark.parametrize(
        "needs, error",
        (
            ({"required_attrs": {"data_type": "not_this"}}, PatchAttributeError),
            ({"required_dims": ("not_a_dim",)}, PatchCoordinateError),
            ({"required_coords": ("not_a_coord",)}, PatchCoordinateError),
        ),
    )
    def test_what_the_operation_requires(self, patch, needs, error):
        """A window is checked for what the operation needs of a patch."""
        needy = type("_Needy", (_NameOnly,), {"name": None, **needs})
        with pytest.raises(error):
            Windowed(needy(), time=100, samples=True)(patch)

    def test_taper_with_analysis(self, patch):
        """An analysis window is blended under its dual, never a taper too."""
        window = patch.window(time=64, samples=True, taper="triang", analysis="hann")
        with pytest.raises(ParameterError, match="a taper cannot be given"):
            window.abs()

    def test_reconciling_operation(self, patch):
        """An operation which settles its result from the data is refused."""
        with pytest.raises(ParameterError, match="from the data it computed"):
            patch.window(time=100, samples=True).dropna("time")

    def test_operation_taking_a_patch(self, patch):
        """So is one given another patch."""
        with pytest.raises(ParameterError, match="takes another patch"):
            patch.window(time=100, samples=True).where(patch > 0)

    def test_window_longer_than_the_dimension(self, patch):
        """There must be one whole window to decide from."""
        with pytest.raises(ParameterError, match="larger than coordinate"):
            patch.window(time=patch.shape[1] + 1, samples=True).detrend("time")

    def test_not_a_processor(self, patch):
        """The processor takes an operation, not a function."""
        with pytest.raises(ParameterError, match="runs a PatchProcessor"):
            Windowed(np.abs, time=100, samples=True)(patch)

    def test_kernel_which_changes_the_shape(self, patch):
        """A kernel which does not keep the shape it stated is caught."""
        with pytest.raises(PatchError, match="computed a window of shape"):
            Windowed(_Shrinks(), time=100, samples=True)(patch)

    @pytest.mark.parametrize("name", ("add", "rolling", "not_a_method", "_private"))
    def test_not_an_operation(self, patch, name):
        """Only an operation written as a processor is found on a window."""
        window = patch.window(time=100, samples=True)
        assert not hasattr(window, name)
        with pytest.raises(AttributeError):
            getattr(window, name)


def _subclasses(cls):
    """Yield every subclass of a class, at any depth."""
    for sub in cls.__subclasses__():
        yield sub
        yield from _subclasses(sub)


# Every one of DASCore's own operations which says its plan ignores position.
POSITION_FREE = sorted(
    {
        x.__name__
        for x in _subclasses(PatchProcessor)
        if x.__dict__.get("position_free") and x.__module__.startswith("dascore.")
    }
)

# How each is called. An operation declared later needs an entry.
FREE_CALLS = {
    "Abs": lambda x: x.abs(),
    "Real": lambda x: x.real(),
    "Imag": lambda x: x.imag(),
    "Angle": lambda x: x.angle(),
    "Demean": lambda x: x.demean("time"),
    "Demedian": lambda x: x.demedian("time"),
    "Standardize": lambda x: x.standardize("time"),
    "Normalize": lambda x: x.normalize("time", window=5, samples=True),
    "Detrend": lambda x: x.detrend("time"),
    "PassFilter": lambda x: x.pass_filter(time=(None, 20)),
    "SobelFilter": lambda x: x.sobel_filter("time"),
    # The class the median and Savitzky-Golay filters take their plan from.
    "_WindowFilter": lambda x: x.savgol_filter(polyorder=2, time=5, samples=True),
    "NotchFilter": lambda x: x.notch_filter(q=30, time=20),
    "GaussianFilter": lambda x: x.gaussian_filter(time=0.01),
    "HampelFilter": lambda x: x.hampel_filter(threshold=3, time=5, samples=True),
    "WienerFilter": lambda x: x.wiener_filter(time=5, samples=True),
    "Hilbert": lambda x: x.envelope("time"),
    "Taper": lambda x: x.taper(time=0.1),
    "SetUnits": lambda x: x.set_units("m/s"),
    "SimplifyUnits": lambda x: x.simplify_units(),
    "ConvertUnits": lambda x: x.convert_units("mm/s"),
    "Differentiate": lambda x: x.differentiate("time"),
    "Integrate": lambda x: x.integrate("time", definite=False),
    "Whiten": lambda x: x.whiten(smooth_size=5, time=None),
    "Roll": lambda x: x.roll(time=5, samples=True),
    "SlopeFilter": lambda x: x.slope_filter(filt=(2e3, 2.2e3, 8e3, 2e4)),
    "Kurtosis": lambda x: x.kurtosis(time=0.1),
    "VelocityToStrainRate": lambda x: x.velocity_to_strain_rate(),
    "RadiansToStrain": lambda x: x.radians_to_strain(gauge_length=10),
    "Where": lambda x: x.where(np.True_),
    "Flip": lambda x: x.flip("time", flip_coords=False),
    "AdaptiveSpectralFilter": lambda x: x.adaptive_spectral_filter(time=0.05),
    # These leave the first samples of a window empty, which are discarded.
    "Fbe": lambda x: x.fbe(time=(10, 50), window=0.1),
    "Stalta": lambda x: x.stalta(time=(0.02, 0.1)),
    # And this one keeps every second sample of a window.
    "Decimate": lambda x: x.decimate(time=2),
    # These three say so only for values measured from a coordinate's start.
    "LineMute": lambda x: x.line_mute(time=(0.1, 0.2)),
    "TaperRange": lambda x: x.taper_range(time=(0.01, 0.02, 0.1, 0.2), relative=True),
    "PowCoord": lambda x: x.pow_coord(distance=1),
}
# Declared although a length found against a float coordinate can round a
# sample either way between windows: one plan for every window is the point.
ROUNDED = {"Taper", "TaperRange"}


class _Sized(dc.PatchProcessor):
    """An operation which plans, and does not say its plan ignores position."""

    name = None

    def get_metadata(self, meta):
        """Return the length of the last axis."""
        return meta, {"length": meta.shape[-1]}

    def kernel(self, data, *, length):
        """Return the data over the length."""
        return data / length


class _Captures:
    """Stands in for a patch, and gives back the operation a method builds."""

    def __init__(self, patch):
        self._patch = patch

    def __getattr__(self, name):
        method = getattr(type(self._patch), name)
        return lambda *args, **kwargs: captured_operation(
            method, self._patch, *args, **kwargs
        )


def _for_operation(patch, name: str):
    """The patch with the attrs a declared operation asks for."""
    if name == "RadiansToStrain":
        return patch.update_attrs(data_units="radians")
    return patch.update_attrs(data_type="velocity")


def _same_plan(one, other) -> bool:
    """Whether two plans hold the same values, exactly, arrays included."""
    if isinstance(one, dict) and isinstance(other, dict):
        same = all(_same_plan(one[x], other[x]) for x in one if x in other)
        return one.keys() == other.keys() and same
    if isinstance(one, list | tuple) and isinstance(other, list | tuple):
        return len(one) == len(other) and all(map(_same_plan, one, other))
    if isinstance(one, np.ndarray) or isinstance(other, np.ndarray):
        nullable = np.asarray(one).dtype.kind in "fcmM"
        return np.array_equal(one, other, equal_nan=nullable)
    return type(one) is type(other) and (one == other or one != one)


class TestPositionFree:
    """Only an operation which says its plan ignores position runs in a window."""

    def test_the_declared_are_called(self):
        """Every operation which says so has a call here to hold it to it."""
        assert POSITION_FREE == sorted(FREE_CALLS)

    @pytest.mark.parametrize("name", FREE_CALLS)
    @pytest.mark.parametrize("time", ("datetime", "float"))
    def test_declaration_holds(self, patch, name, time):
        """Asked for its plan in many windows, a declared operation gives one."""
        if time == "float" and name in ROUNDED:
            pytest.skip("a length rounded against floats may differ by a sample")
        if time == "float":
            # Steps which no float holds exactly, so rounding has its say.
            floats = np.arange(patch.shape[1]) * 0.004 + 1e6 / 3
            patch = patch.update_coords(time=floats)
        patch = _for_operation(patch, name)
        operation = FREE_CALLS[name](_Captures(patch))
        assert operation._is_position_free(("time",))
        meta = patch.drop_data()
        plans = []
        for start in (0, 37, 250, 251, 999, 1400, 1899):
            coords, _ = meta.coords.isel(time=slice(start, start + 100))
            plans.append(operation.get_metadata(meta.new(coords=coords))[1])
        assert all(_same_plan(plans[0], x) for x in plans)

    @pytest.mark.wasm_skip
    @pytest.mark.parametrize("name", FREE_CALLS)
    def test_declared_runs_in_a_window(self, patch, name):
        """Each declared operation is run in windows and gives a patch back."""
        patch = _for_operation(patch, name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = FREE_CALLS[name](patch.window(time=100, samples=True))
            plain = FREE_CALLS[name](patch)
        assert out.shape == plain.shape and out.coords == plain.coords
        # Blended, and not a window of nothing: a value for every sample
        # the operation alone has one for.
        assert np.array_equal(np.isnan(out.data), np.isnan(plain.data))

    def test_who_is_free(self):
        """One which plans nothing is; one which overrides the plan says again."""

        class Planless(dc.PatchProcessor):
            """An operation with no plan."""

            name = None

        class Overridden(dc.proc.Detrend):
            """A detrend whose plan is its own, with nothing said of it."""

            name = None

            def get_metadata(self, meta):
                """Return the parent's plan."""
                return super().get_metadata(meta)

        class Mistaken(_Sized):
            """An operation whose declaration is no plain method."""

            name = None

            @property
            def position_free(self):
                """Return False, which a property is not asked for."""
                return False

            def get_metadata(self, meta):
                """Return the parent's plan."""
                return super().get_metadata(meta)

        class Unsaid(dc.proc.Detrend):
            """A detrend which takes back what its parent says."""

            name = None
            position_free = False

        class Heir(Unsaid):
            """A class which says nothing, below one which says no."""

            name = None

        class Below(_Sized):
            """A class which says nothing, below one whose plan says nothing."""

            name = None

        dims = ("time",)
        assert not Unsaid(dim="time")._is_position_free(dims)
        # The nearest class to say anything decides, not only the class itself.
        assert not Heir(dim="time")._is_position_free(dims)
        assert not Below()._is_position_free(dims)
        assert Planless()._is_position_free(dims)
        assert dc.proc.Detrend(dim="time")._is_position_free(dims)
        assert Envelope(dim="time")._is_position_free(dims)
        assert not Overridden(dim="time")._is_position_free(dims)
        assert not _Sized()._is_position_free(dims)
        assert not Mistaken()._is_position_free(dims)

    def test_undeclared_is_refused(self, patch):
        """An operation which does not say so is not run, however few windows."""
        with pytest.raises(ParameterError, match="says by position_free"):
            Windowed(_Sized(), time=100, samples=True)(patch)

    def test_arguments_can_decide(self, patch):
        """Values from a coordinate's start are every window's; absolute are not."""
        window = patch.window(time=100, samples=True)
        assert window.line_mute(time=(0.1, 0.2)).shape == patch.shape
        with pytest.raises(ParameterError, match="has a `relative` argument"):
            window.line_mute(time=(0.1, 0.2), relative=False)
        # A place along a dimension which is not windowed is every window's.
        far = patch.get_coord("distance").values[[10, 20]]
        out = window.line_mute(distance=tuple(far), relative=False)
        assert out.shape == patch.shape

    def test_values_no_window_can_plan_for(self, patch):
        """Absolute values the first window cannot even plan are refused the same."""
        start = patch.get_coord("time").min()
        edges = [start + dc.to_timedelta64(5 + x / 10) for x in range(4)]
        window = patch.window(time=100, samples=True)
        with pytest.raises(ParameterError, match="has a `relative` argument"):
            window.taper_range(time=tuple(edges))

    def test_ragged_arguments(self, patch):
        """Values which make no array, as a line's ends, are not taken for one."""
        window = patch.window(time=100, samples=True)
        out = window.line_mute(time=(0, [0, 0.3]), distance=(None, [0, 300]))
        assert out.shape == patch.shape

    def test_frequencies_are_places(self, patch):
        """A patch already transformed is weighted by where its frequencies are."""
        spectrum = patch.dft(("time", "distance"))
        window = spectrum.window(ft_time=100, samples=True)
        with pytest.raises(ParameterError, match="says by position_free"):
            window.slope_filter(filt=(2e3, 2.2e3, 8e3, 2e4))

    def test_many_windows(self, monkeypatch):
        """
        A declared operation is one plan, whatever the number of windows.

        A performance guard that keeps its spy: a plan per window gives the
        same values, only slower, so the count of plans is its only witness.
        """
        coords = {"distance": np.arange(2.0), "time": np.arange(30_000.0)}
        patch = dc.Patch(np.ones((2, 30_000)), coords, ("distance", "time"))
        planned = []
        original = dc.proc.Detrend.get_metadata
        monkeypatch.setattr(
            dc.proc.Detrend,
            "get_metadata",
            lambda self, meta: planned.append(1) or original(self, meta),
        )
        out = patch.window(time=10, samples=True).detrend("time")
        # Planned for the first window, not for each of the six thousand.
        assert out.shape == patch.shape and len(planned) < 5

    @pytest.mark.parametrize(
        "operation, dims, free",
        (
            (TaperRange(time=(1, 2, 3, 4), relative=True), ("time",), True),
            (TaperRange(time=(1, 2, 3, 4)), ("time",), False),
            (TaperRange(time=(1, 2, 3, 4), samples=True), ("time",), True),
            (TaperRange(time=(1, 2, 3, 4)), ("distance",), True),
            (PowCoord(distance=1), ("distance",), True),
            (PowCoord(distance=1, relative=False), ("distance",), False),
            (PowCoord(distance=1, relative=False), ("time",), True),
            (Whiten(time=None), ("time",), True),
            (Whiten(ft_time=None), ("ft_time",), False),
            (Whiten(time=None), ("time", "ft_distance"), False),
            (SlopeFilter(filt=(1, 2, 3, 4)), ("time", "distance"), True),
        ),
    )
    def test_what_decides(self, operation, dims, free):
        """The arguments and the windowed dimensions decide, as each says."""
        assert operation._is_position_free(dims) is free

    def test_taper_is_one_taper_in_every_window(self):
        """Every window gets the first one's ramps, whatever floats would round to."""
        coords = {
            "distance": np.arange(2.0),
            "time": 12345.678 + np.arange(30_000) / 1e4,
        }
        patch = dc.Patch(np.ones((2, 30_000)), coords, ("distance", "time"))
        window = patch.window(time=161, overlap=0, samples=True)
        out = window.taper(time=0.1).data[0, : 161 * 186].reshape(186, 161)
        # Ones in, so each row is its window's taper; every row is the first.
        np.testing.assert_array_equal(out, np.broadcast_to(out[0], out.shape))
        assert out[0, 0] == 0 and out[0, 80] == 1


class _NumpyAnswer(dc.PatchProcessor):
    """An operation whose kernel answers in NumPy whatever it is given."""

    name = None

    def kernel(self, data):
        """Return the magnitudes, as a NumPy array."""
        return np.abs(to_numpy(data))


def _on(patch, library: str):
    """The patch with its data on another array library, if it is installed."""
    if library == "dask":
        dask_array = pytest.importorskip("dask.array")
        return patch.new(data=dask_array.from_array(patch.data, chunks=(100, 500)))
    strict = pytest.importorskip("array_api_strict")
    return patch.new(data=strict.asarray(patch.data))


def _values(patch) -> np.ndarray:
    """The patch's data as a NumPy array, computed and brought to this device."""
    return to_numpy(patch.data)


@pytest.mark.parametrize("library", ("array_api_strict", "dask"))
class TestOtherBackends:
    """Windows are cut, run and blended on the array library the data are on."""

    # Each takes a mean out of its windows, so every sample of a window,
    # the fill among them, shows in every sample of the result.
    CASES: ClassVar = {
        "one_dim": lambda x: x.window(time=100, samples=True).demean("time"),
        "two_dims": lambda x: x.window(time=100, distance=30, samples=True).demean(
            "time"
        ),
        "step": lambda x: x.window(time=50, step=37, samples=True).demean("time"),
        "triang": lambda x: x.window(time=100, samples=True, taper="triang").demean(
            "time"
        ),
        "analysis": lambda x: x.window(
            time=64, overlap=48, samples=True, analysis="hann"
        ).demean("time"),
        "fill": lambda x: x.window(time=100, samples=True, fill=2.5).demean("time"),
        # The first samples of each window left empty, and discarded.
        "empty_ends": lambda x: Windowed(_Lags(lag=7), time=100, samples=True)(x),
        # Every fourth sample of each window kept.
        "every_nth": lambda x: Windowed(
            _Lags(lag=10, every=4), time=100, overlap=20, samples=True
        )(x),
        "every_nth_two_dims": lambda x: Windowed(
            _Lags(lag=10, every=4), time=80, distance=80, overlap=40, samples=True
        )(x),
        "decimate": lambda x: x.window(time=100, samples=True).decimate(
            time=2, filter_type=None
        ),
        # The last samples of each window, and of the patch, left empty.
        "empty_at_the_end": lambda x: Windowed(
            _Lags(lag=7, every=4, ahead=True), time=100, overlap=20, samples=True
        )(x),
    }

    @staticmethod
    def _refuse_numpy(monkeypatch):
        """Fail the test if anything turns the data into a NumPy array."""

        def refuse(*args, **kwargs):
            """Raise: nothing should be converted."""
            raise AssertionError("the data were converted to NumPy")

        # DASCore's way of taking an array through NumPy, under every name
        # a module of DASCore's has imported it by.
        assert array_api_module.to_numpy is to_numpy
        for name, module in list(sys.modules.items()):
            held = getattr(module, "to_numpy", None)
            if name.startswith("dascore") and held is to_numpy:
                monkeypatch.setattr(module, "to_numpy", refuse)
        assert processor_module.to_numpy is refuse

    @pytest.mark.parametrize("name", CASES)
    def test_stays_on_the_library(self, patch, library, name, monkeypatch):
        """Nothing is converted or computed, and the values are NumPy's."""
        expected = self.CASES[name](patch)
        there = _on(patch, library)
        computed = []
        with monkeypatch.context() as patched, warnings.catch_warnings():
            self._refuse_numpy(patched)
            # A conversion through NumPy would warn, and so fail here.
            warnings.simplefilter("error", NumpyFallbackWarning)
            if library == "dask":
                callbacks = pytest.importorskip("dask.callbacks")
                counter = callbacks.Callback(posttask=lambda *x: computed.append(1))
                with counter:
                    out = self.CASES[name](there)
            else:
                out = self.CASES[name](there)
        # On dask the windows are a graph still: no block was computed.
        assert backend_name(out.data) == library and not computed
        np.testing.assert_allclose(_values(out), expected.data, rtol=0, atol=1e-12)
        assert out.attrs.data_id != patch.attrs.data_id

    @pytest.mark.parametrize("dtype", ("float32", "complex64"))
    def test_keeps_single_precision(self, patch, library, dtype):
        """Single precision data are blended in single precision, as on NumPy."""
        single = patch.new(data=patch.data.astype(dtype))
        expected = single.window(time=100, samples=True).demean("time")
        out = _on(single, library).window(time=100, samples=True).demean("time")
        assert _values(out).dtype == expected.dtype == np.dtype(dtype)
        np.testing.assert_allclose(_values(out), expected.data, rtol=0, atol=1e-5)

    def test_integers(self, patch, library):
        """Integers are blended to floats without the library mixing kinds."""
        ints = patch.new(data=(patch.data * 100).astype(np.int16))
        with pytest.warns(UserWarning, match="Blending windows of int16"):
            expected = ints.window(time=100, samples=True).abs()
        with pytest.warns(UserWarning, match="Blending windows of int16"):
            out = _on(ints, library).window(time=100, samples=True).abs()
        with warnings.catch_warnings():
            # Said once, at the call: not again as each piece is computed.
            warnings.simplefilter("error")
            values = _values(out)
        assert backend_name(out.data) == library and values.dtype == expected.dtype
        np.testing.assert_allclose(_values(out), expected.data, rtol=0, atol=1e-5)

    def test_operation_without_the_library(self, patch, library):
        """
        An operation with no implementation for the library still runs.

        On dask each chunk is blended on the library it is held in when
        it is computed: NumPy here, so nothing is converted or said. On
        another library the array is converted once, for the whole of it,
        and the warning names the operation: said once for each conversion.
        """
        expected = patch.window(time=100, samples=True).detrend("time")
        there = _on(patch, library)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = there.window(time=100, samples=True).detrend("time")
        said = [str(x.message) for x in caught if x.category is NumpyFallbackWarning]
        if library == "dask":
            assert not said
        else:
            # Once, not once for each of the 39 windows.
            assert len(said) == 1 and "detrend has no" in said[0]
        assert backend_name(out.data) == library
        np.testing.assert_allclose(_values(out), expected.data, rtol=0, atol=1e-12)

    @pytest.mark.parametrize("step", (None, 0.02), ids=("every", "stepped"))
    def test_fbe(self, patch, library, step):
        """Energy in windows is NumPy's, with a step and without one."""
        options = {"time": (10, 50), "window": 0.1, "step": step}
        expected = patch.window(time=200, overlap=50, samples=True).fbe(**options)
        there = _on(patch, library).window(time=200, overlap=50, samples=True)
        computed = []
        with warnings.catch_warnings():
            # It has no kernel but NumPy's, which dask runs on NumPy chunks
            # and any other library is converted for, and told so.
            warnings.simplefilter("ignore", NumpyFallbackWarning)
            if library == "dask":
                callbacks = pytest.importorskip("dask.callbacks")
                counter = callbacks.Callback(posttask=lambda *x: computed.append(1))
                with counter:
                    out = there.fbe(**options)
            else:
                out = there.fbe(**options)
        assert backend_name(out.data) == library and not computed
        assert out.shape == expected.shape and out.coords == expected.coords
        values = _values(out)
        assert values.dtype == expected.dtype
        np.testing.assert_allclose(values, expected.data, rtol=0, atol=1e-10)

    @pytest.mark.parametrize("length", (1999, 1998, 1997))
    def test_ragged_length_of_every_nth_sample(self, patch, library, length):
        """A patch whose length is no multiple of four keeps a last short step."""
        ragged = patch.select(time=(0, length), samples=True)
        # Nor is the window's: 98 samples, of which 25 are kept.
        window = {"time": 98, "overlap": 18, "samples": True}
        operation = _Lags(lag=10, every=4)
        expected = _lagged(ragged.data, 10, every=4)
        assert expected.shape == (300, 500)
        out = Windowed(operation, **window)(ragged)
        np.testing.assert_allclose(out.data, expected, rtol=0, atol=1e-12)
        there = Windowed(operation, **window)(_on(ragged, library))
        assert there.shape == (300, 500) and there.coords == out.coords
        np.testing.assert_allclose(_values(there), expected, rtol=0, atol=1e-12)

    def test_dask_chunks_of_every_nth_sample(self, patch, library):
        """Where every n-th sample is kept, each chunk holds its own of them."""
        if library != "dask":
            pytest.skip("only dask has chunks")
        dask_array = pytest.importorskip("dask.array")
        # Chunks whose edges no multiple of four falls on.
        chunks = ((300,), (333, 334, 333, 1000))
        there = patch.new(data=dask_array.from_array(patch.data, chunks=chunks))
        window = {"time": 100, "overlap": 20, "samples": True}
        out = Windowed(_Lags(lag=10, every=4), **window)(there)
        assert out.data.chunks == ((300,), (84, 83, 83, 250))
        expected = Windowed(_Lags(lag=10, every=4), **window)(patch)
        np.testing.assert_array_equal(_values(out), expected.data)

    def test_dask_keeps_its_chunks(self, patch, library):
        """The result is chunked as the data were, not once for each window."""
        if library != "dask":
            pytest.skip("only dask has chunks")
        there = _on(patch, library)
        out = there.window(time=100, distance=30, samples=True).abs()
        assert out.data.chunks == there.data.chunks
        # And along a dimension the operation needs whole, which is
        # computed in one piece and cut back.
        out = there.window(time=100, samples=True).detrend("distance")
        assert out.data.chunks == there.data.chunks
        expected = patch.window(time=100, samples=True).detrend("distance")
        np.testing.assert_array_equal(_values(out), expected.data)

    def test_dask_pieces(self, patch, library, monkeypatch):
        """
        Short chunks are joined along a windowed axis; tasks take turns.

        A guard that keeps its spy: blending in more pieces, or without
        the turn, gives the same values, so the blends are its only
        witness.
        """
        if library != "dask":
            pytest.skip("only dask computes in pieces")
        dask_array = pytest.importorskip("dask.array")
        there = patch.new(data=dask_array.from_array(patch.data, chunks=(300, 50)))
        turns = []
        original = Windowed._blend

        def watched(self, *args, **kwargs):
            """Note whether the turn is held, and blend."""
            turns.append(window_module._DASK_TURN.locked())
            return original(self, *args, **kwargs)

        monkeypatch.setattr(Windowed, "_blend", watched)
        out = there.window(time=100, samples=True).demean("time")
        expected = patch.window(time=100, samples=True).demean("time")
        np.testing.assert_array_equal(_values(out), expected.data)
        # Forty chunks of 50 samples, computed as two pieces of 800 and more.
        assert out.data.chunks == there.data.chunks
        # Blends outside a dask task, as the dtype is found by, hold no turn.
        assert sum(turns) == 2
        # A dimension the operation needs whole is one piece, not its chunks.
        turns.clear()
        chunked = patch.new(data=dask_array.from_array(patch.data, chunks=(100, 500)))
        out = chunked.window(time=100, samples=True).detrend("distance")
        expected = patch.window(time=100, samples=True).detrend("distance")
        np.testing.assert_array_equal(_values(out), expected.data)
        assert sum(turns) == 2

    def test_dask_pieces_agree_on_a_dtype(self, library):
        """Every piece has the dtype stated, whatever its own values made."""
        if library != "dask":
            pytest.skip("only dask computes in pieces")
        dask_array = pytest.importorskip("dask.array")
        data = np.ones((12, 400), np.uint8)
        coords = {"distance": np.arange(12.0), "time": np.arange(400.0)}
        patch = dc.Patch(data, coords, ("distance", "time"))
        there = patch.new(data=dask_array.from_array(data, chunks=(12, 100)))
        # Half precision windows, which a detrend widens only where one holds NaN.
        out = there.window(time=8, samples=True, fill=np.nan).detrend("time")
        blocks = [x.compute().dtype for x in out.data.blocks]
        # What a window of zeros gives, which is what the result states.
        assert set(blocks) == {np.dtype(out.dtype)} == {np.dtype(np.float64)}

    def test_dask_dtype_is_found_from_a_short_window(self, library):
        """An operation which needs more than 64 samples is tried on 4096."""
        if library != "dask":
            pytest.skip("only a dask patch is planned before it is computed")
        dask_array = pytest.importorskip("dask.array")
        shape = (8, 2_000_000)
        coords = {"distance": np.arange(8.0), "time": np.arange(shape[1])}
        data = dask_array.zeros(shape, chunks=(8, 100_000))
        patch = dc.Patch(data, coords, ("distance", "time"))
        tracemalloc.start()
        try:
            # A fit to 201 samples of time, in windows of four distances.
            out = patch.window(distance=4, samples=True).savgol_filter(
                polyorder=2, time=201, samples=True
            )
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        # One window whole is 4 by two million samples: 64 MB.
        assert out.dtype == np.float64 and peak < 40e6

    @staticmethod
    def _piece(patch, operation, box=(slice(0, 300), slice(320, 384))):
        """One piece of a windowed operation on dask, its chunk on `strict`."""
        strict = pytest.importorskip("array_api_strict")
        windowed = Windowed(operation, time=64, samples=True)
        _, plan = windowed.get_metadata(patch.drop_data())
        plan = {**plan, "quiet": True}
        contract = windowed.chunk_contract(patch.dtype, plan)
        needed = contract.needs(box, patch.shape)
        shared = (contract, windowed, plan, np.dtype(np.float64))
        piece = strict.asarray(patch.data[needed])
        expected = windowed.numpy_kernel(patch.data, **plan)[box]
        return (shared, piece, box, needed), expected

    def test_dask_piece_is_cast_to_the_dtype_stated(self, patch, library):
        """A piece on another library comes back in the dtype the result states."""
        if library != "dask":
            pytest.skip("only dask computes in pieces")
        (shared, *rest), _ = self._piece(patch, dc.proc.Abs())
        single = (*shared[:3], np.dtype(np.float32))
        out = window_module._blended_piece(single, *rest)
        assert type(out) is type(rest[0]) and to_numpy(out).dtype == np.float32

    def test_dask_with_chunks_of_another_library(self, patch, library, monkeypatch):
        """A dask array whose chunk is another library's runs from end to end."""
        if library != "dask":
            pytest.skip("only dask holds chunks")
        strict = pytest.importorskip("array_api_strict")
        dask_array = pytest.importorskip("dask.array")
        # One chunk: dask itself cannot join chunks of this library.
        plain = dask_array.from_array(patch.data, chunks=patch.shape)
        meta = strict.asarray(np.empty((0, 0)))
        there = patch.new(data=plain.map_blocks(strict.asarray, meta=meta))
        expected = Windowed(_Lags(lag=7), time=100, samples=True)(patch)
        with warnings.catch_warnings():
            self._refuse_numpy(monkeypatch)
            warnings.simplefilter("error", NumpyFallbackWarning)
            out = Windowed(_Lags(lag=7), time=100, samples=True)(there)
            made = out.data.compute()
        assert type(made) is type(meta)
        np.testing.assert_allclose(to_numpy(made), expected.data, rtol=0, atol=1e-12)

    def test_dask_piece_runs_a_registered_kernel(self, patch, library, monkeypatch):
        """A kernel registered for the chunk's library is the one a piece runs."""
        if library != "dask":
            pytest.skip("only dask computes in pieces")
        calls = []

        class Halves(dc.PatchProcessor):
            """An operation written for NumPy alone."""

            name = None

            def numpy_kernel(self, data):
                """Return half the data."""
                return data / 2

        @register_kernel(Halves, "array_api_strict")
        def halves_there(self, data):
            """Return half the data, on the library they are on."""
            calls.append(type(data))
            return data / 2

        given, expected = self._piece(patch, Halves())
        with warnings.catch_warnings():
            self._refuse_numpy(monkeypatch)
            warnings.simplefilter("error", NumpyFallbackWarning)
            out = window_module._blended_piece(*given)
        # Once for each window the piece is under, and never NumPy's.
        assert calls and set(calls) == {type(given[1])}
        assert type(out) is type(given[1])
        np.testing.assert_allclose(np.asarray(out), expected, rtol=0, atol=1e-12)

    def test_dask_piece_never_converts_silently(self, patch, library):
        """With no kernel for the chunk's library, the conversion is said."""
        if library != "dask":
            pytest.skip("only dask computes in pieces")
        given, expected = self._piece(patch, dc.proc.Detrend(dim="time"))
        with pytest.warns(NumpyFallbackWarning, match="detrend has no"):
            out = window_module._blended_piece(*given)
        # And the result goes back to where the piece was.
        assert type(out) is type(given[1])
        np.testing.assert_allclose(np.asarray(out), expected, rtol=0, atol=1e-12)

    def test_dask_result_pickles(self, patch, library):
        """A windowed result on dask can be pickled, tasks and all."""
        if library != "dask":
            pytest.skip("only dask holds tasks")
        out = _on(patch, library).window(time=100, samples=True).demean("time")
        back = pickle.loads(pickle.dumps(out))
        np.testing.assert_array_equal(_values(back), _values(out))

    def test_integers_through_numpy_warn_too(self, patch, library):
        """Integers blended for an operation with no implementation still warn."""
        ints = _on(patch.new(data=(patch.data * 100).astype(np.int16)), library)
        with pytest.warns(UserWarning, match="Blending windows of int16"):
            out = ints.window(time=100, samples=True).median_filter(
                time=3, samples=True
            )
        assert _values(out).dtype == np.float32

    def test_operation_which_needs_its_axis_whole(self, patch, library):
        """A transform, which needs its axis in one piece, runs in a window."""
        expected = patch.window(time=100, samples=True).whiten(time=None)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = _on(patch, library).window(time=100, samples=True).whiten(time=None)
        np.testing.assert_allclose(_values(out), expected.data, rtol=0, atol=1e-10)

    @pytest.mark.parametrize("fill", (2.5, np.float32(2.5)), ids=("plain", "numpy"))
    @pytest.mark.parametrize("dtype", ("int8", "uint8", "bool"))
    def test_fill_on_small_integers(self, patch, library, fill, dtype):
        """A fill the data cannot hold widens them on any library."""
        small = patch.new(data=(patch.data > 0).astype(dtype))
        window = {"time": 100, "samples": True, "fill": fill}
        # A mean, so the fill a window holds shows in what it gives back.
        expected = small.window(**window).demean("time")
        plain = small.window(time=100, samples=True).demean("time")
        out = _on(small, library).window(**window).demean("time")
        assert backend_name(out.data) == library
        np.testing.assert_allclose(_values(out), expected.data, rtol=0, atol=1e-3)
        assert not np.allclose(_values(out), plain.data, atol=1e-3)

    def test_kernel_which_answers_in_numpy(self, patch, library):
        """An operation whose kernel hands back NumPy is put back on the library."""
        expected = patch.window(time=100, samples=True).abs()
        there = _on(patch, library)
        out = Windowed(_NumpyAnswer(), time=100, samples=True)(there)
        assert backend_name(out.data) == library
        np.testing.assert_allclose(_values(out), expected.data, rtol=0, atol=1e-12)

    @pytest.mark.wasm_skip
    def test_numpy_only_operation_is_converted_for(self, patch, library):
        """An operation which says it is NumPy's own is converted for, and says so."""
        window = {"time": 100, "samples": True}
        expected = patch.window(**window).adaptive_spectral_filter(time=0.05)
        there = _on(patch, library)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = there.window(**window).adaptive_spectral_filter(time=0.05)
        said = [x for x in caught if x.category is NumpyFallbackWarning]
        # On dask each piece is NumPy when it is blended, with nothing to say.
        assert len(said) == (0 if library == "dask" else 1)
        assert backend_name(out.data) == library
        np.testing.assert_allclose(_values(out), expected.data, rtol=0, atol=1e-10)

    @pytest.mark.parametrize(
        "window",
        (
            {"time": 50, "step": 37, "fill": 2.5},
            {"time": 64, "overlap": 48, "analysis": "hann"},
        ),
        ids=("fill", "analysis"),
    )
    def test_another_device(self, patch, library, window):
        """
        On a device NumPy cannot read, the windows are still cut and blended.

        Nothing on that device can be made a NumPy array, so a result at
        all says nothing was converted; the fill and the gaps between
        windows are made where the data are. A roll moves samples within a
        window, so the fill and the analysis window show in the result.
        """
        if library == "dask":
            pytest.skip("dask has one device")
        strict = pytest.importorskip("array_api_strict")
        elsewhere = strict.asarray(patch.data, device=strict.Device("device1"))
        with pytest.raises(RuntimeError, match="Can't convert"):
            np.asarray(elsewhere)
        there = patch.new(data=elsewhere).window(samples=True, **window)
        out = there.roll(time=7, samples=True)
        expected = patch.window(samples=True, **window).roll(time=7, samples=True)
        plain = patch.window(time=window["time"], samples=True)
        assert out.data.device == elsewhere.device
        home = np.asarray(out.data.to_device(strict.Device("CPU_DEVICE")))
        np.testing.assert_allclose(home, expected.data, rtol=0, atol=1e-12)
        assert not np.allclose(home, plain.roll(time=7, samples=True).data)

    def test_kernel_which_changes_the_shape(self, patch, library):
        """A kernel which does not keep the shape it stated is caught here too."""
        with pytest.raises(PatchError, match="computed a window of shape"):
            Windowed(_Shrinks(), time=100, samples=True)(_on(patch, library))

    def test_metadata_only_operation(self, patch, library):
        """An operation which computes nothing leaves the array where it is."""
        there = _on(patch, library)
        out = there.window(time=100, samples=True).set_units("m/s")
        assert out.data is there.data

    def test_a_box_of_windows(self, patch, library):
        """Given only some windows, as a lazy chunk gives, the result is the same."""
        operation = Windowed(dc.proc.Abs(), time=64, samples=True)
        _, plan = operation.get_metadata(patch.drop_data())
        whole = operation.numpy_kernel(patch.data, **plan)
        # Windows 10 to 13 of 64 samples every 32, the first starting at -32.
        box = _on(patch, library).data[:, 288:416]
        out = operation.kernel(box, **plan, tiles=((10, 13),))
        # Samples under every one of their windows: all but the outer halves.
        inner = np.asarray(out.compute() if hasattr(out, "compute") else out)
        np.testing.assert_allclose(inner[:, 32:96], whole[:, 320:384], atol=1e-13)

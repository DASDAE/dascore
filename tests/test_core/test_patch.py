"""Tests for Trace2D object."""

from __future__ import annotations

import gc
import operator
import pickle
import re
import warnings
import weakref
from fractions import Fraction
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from rich.text import Text

import dascore as dc
from dascore.compat import random_state
from dascore.core import Patch, PatchMeta
from dascore.core.coords import BaseCoord
from dascore.core.source import ArraySource
from dascore.core.summary import PatchSummary
from dascore.exceptions import (
    CoordDataError,
    CoordError,
    InvalidSpoolError,
    ParameterError,
    PatchAttributeError,
    PatchDataError,
)
from dascore.io.core import (
    _select_patch_from_spool,
)
from dascore.proc.basic import apply_operator
from dascore.utils.array import apply_ufunc
from dascore.utils.misc import suppress_warnings
from dascore.warnings import DASCoreWarning


class ArrayProtocolWrapper:
    """Minimal non-numpy array-like object for patch initialization tests."""

    def __init__(self, data):
        self._data = data
        self.shape = data.shape
        self.dtype = data.dtype

    def __array__(self, dtype=None, copy=None):
        out = self._data
        if dtype is not None:
            out = out.astype(dtype)
        if copy:
            out = out.copy()
        return out


def get_simple_patch() -> Patch:
    """
    Return a small simple array for memory testing.

    Note: This cant be a fixture as pytest seems to hold a reference,
    even for function scoped outputs.
    """
    pa = Patch(
        data=random_state.random((100, 100)),
        coords={"time": np.arange(100) * 0.01, "distance": np.arange(100) * 0.2},
        dims=("time", "distance"),
    )
    return pa


class TestInit:
    """Tests for init'ing Patch."""

    time1 = np.datetime64("2020-01-01")

    @pytest.fixture()
    def random_dt_coord(self):
        """Create a random patch with a datetime coord."""
        rand = np.random.RandomState(13)
        array = rand.random(size=(20, 200))
        dx = 1
        dt = 1 / 250.0
        attrs = dict(category="DAS", id="test_data1")
        time_deltas = dc.to_timedelta64(np.arange(array.shape[1]) * dt)
        coords = dict(
            distance=np.arange(array.shape[0]) * dx,
            time=self.time1 + time_deltas,
        )
        dims = tuple(coords)
        out: dict[str, Any] = dict(data=array, coords=coords, attrs=attrs, dims=dims)
        return Patch(**out)

    @pytest.fixture(scope="class")
    def patch_complex_coords(self):
        """Create a patch with 'complex' (non-dimensional) coords."""
        rand = np.random.RandomState(13)
        array = rand.random(size=(20, 100))
        dt = 1 / 250.0
        attrs = dict(category="DAS", id="test_data1")
        time_deltas = dc.to_timedelta64(np.arange(array.shape[1]) * dt)
        coords = dict(
            distance=np.arange(array.shape[0]),
            time=self.time1 + time_deltas,
            latitude=("distance", array[:, 0]),
            quality=(("distance", "time"), array),
        )
        dims = ("distance", "time")
        out: dict[str, Any] = dict(data=array, coords=coords, attrs=attrs, dims=dims)
        return Patch(**out)

    def test_start_time_inferred_from_dt64_coords(self, random_dt_coord):
        """Ensure the time_min and time_max attrs can be inferred from coord time."""
        patch = random_dt_coord
        assert patch.summary.get_coord_summary("time").min == self.time1

    def test_end_time_inferred_from_dt64_coords(self, random_dt_coord):
        """Ensure the time_min and time_max attrs can be inferred from coord time."""
        patch = random_dt_coord
        time = patch.coords.coord_map["time"].max()
        assert patch.summary.get_coord_summary("time").max == time

    def test_init_from_array(self, random_patch):
        """Ensure a trace can be created from raw components; array, coords, attrs."""
        assert isinstance(random_patch, Patch)

    def test_init_from_nested_lists(self):
        """Plain Python lists should still be valid array-like patch inputs."""
        patch = dc.Patch(
            data=[[1, 2], [3, 4]],
            coords={"x": [0, 1], "y": [0, 1]},
            dims=("x", "y"),
        )
        assert patch.shape == (2, 2)
        assert patch.dims == ("x", "y")
        np.testing.assert_array_equal(patch.data, np.array([[1, 2], [3, 4]]))

    def test_init_from_array_protocol_object(self, random_patch):
        """Ensure array-like objects can initialize a Patch without casting."""
        wrapped = ArrayProtocolWrapper(random_patch.data.copy())
        patch = dc.Patch(
            data=wrapped,
            coords=random_patch.coords,
            dims=random_patch.dims,
            attrs=random_patch.attrs,
        )

        assert isinstance(patch, Patch)
        assert type(patch.data) is type(wrapped)
        assert np.array_equal(patch.data, random_patch.data)

    def test_update_from_array_protocol_object(self, random_patch):
        """Ensure update preserves non-numpy array-like payload types."""
        wrapped = ArrayProtocolWrapper(random_patch.data.copy())
        patch = random_patch.update(data=wrapped)

        assert isinstance(patch, Patch)
        assert type(patch.data) is type(wrapped)
        assert np.array_equal(patch.data, random_patch.data)

    def test_numpy_input_remains_immutable(self, random_patch):
        """Ensure numpy arrays are still marked read-only on patch creation."""
        data = random_patch.data.copy()
        assert data.flags.writeable

        patch = dc.Patch(
            data=data,
            coords=random_patch.coords,
            dims=random_patch.dims,
            attrs=random_patch.attrs,
        )

        assert isinstance(patch.data, np.ndarray)
        assert not patch.data.flags.writeable

    def test_object_array_conversion_preserves_patch_object(self, random_patch):
        """Object-dtype conversion should keep the patch, not its array data."""
        out = np.asarray([random_patch], dtype=object)

        assert out.shape == (1,)
        assert out[0] is random_patch

    def test_max_time_populated(self, random_patch):
        """Ensure the time_max is populated when not explicitly given."""
        end_time = random_patch.summary.get_coord_summary("time").max
        assert not pd.isnull(end_time)

    def test_min_max_populated(self, random_patch):
        """The min/max values of the distance attrs should have been populated."""
        attrs = random_patch.attrs
        attr_class = type(attrs)
        expected_filled_in = [
            x
            for x in list(attr_class.model_fields)
            if x.startswith("distance") and "units" not in x
        ]
        for attr in expected_filled_in:
            assert not pd.isnull(attrs[attr])

    def test_had_default_attrs(self, patch):
        """Test that all patches used in the test suite have default attrs."""
        attr_set = set(patch.attrs.model_dump())
        assert attr_set.issubset(set(patch.attrs.model_dump()))

    def test_no_attrs(self):
        """Ensure a patch with no attrs can be created."""
        pa = Patch(
            data=random_state.random((100, 100)),
            coords={
                "time": random_state.random(100),
                "distance": random_state.random(100),
            },
            dims=("time", "distance"),
        )
        assert isinstance(pa, Patch)

    def test_seconds_as_coords_time_no_dt(self):
        """Ensure seconds passed as coordinates with no attrs still works."""
        ar = get_simple_patch()
        assert not np.any(pd.isnull(ar.coords.get_array("time")))

    def test_shape(self, random_patch):
        """Ensure shape returns the shape of the data array."""
        assert random_patch.shape == random_patch.data.shape

    def test_init_with_complex_coordinates(self, patch_complex_coords):
        """Ensure complex coordinates work."""
        patch = patch_complex_coords
        assert isinstance(patch, Patch)
        assert "latitude" in patch.coords
        assert "quality" in patch.coords
        assert np.all(patch.coords.get_array("quality") == patch.data)

    def test_incomplete_raises(self):
        """An incomplete patch should raise an error."""
        data = np.ones((10, 10))
        with pytest.raises(ValueError, match="data, coords, and dims"):
            Patch(data=data)

    def test_missing_data_raises(self):
        """Patch requires data for non-empty construction."""
        coords = {"time": np.arange(10), "distance": np.arange(10)}
        with pytest.raises(ValueError, match="data, coords, and dims"):
            Patch(coords=coords, dims=("time", "distance"))

    def test_coords_from_1_element_array(self):
        """Ensure an evenly sampled coord is still returned despite 1D array in time."""
        patch = dc.get_example_patch("random_das", shape=(100, 1))
        time_coord = patch.get_coord("time")
        assert time_coord.evenly_sampled

    def test_sin_wave_patch(self):
        """Ensure the sin wave patch is consistent with its coord dims."""
        # For some reason this combination can make coords with wrong shape.
        patch = dc.examples.sin_wave_patch(
            sample_rate=1000,
            frequency=[200, 10],
            channel_count=2,
        )
        assert patch.shape == patch.coords.shape == patch.data.shape
        time_shape = patch.shape[patch.get_axis("time")]
        assert time_shape == len(patch.coords.get_array("time"))
        assert time_shape == len(patch.coords.get_array("time"))

    def test_select_descending_frequency_value_bounds(self):
        """Value selection should not depend on descending coord order."""
        frequency = np.cumsum(np.abs(random_state.rand(100)))[::-1]
        coord = dc.get_coord(data=frequency, units="Hz")
        patch = dc.Patch(
            data=np.arange(len(frequency)),
            coords={"frequency": coord},
            dims=("frequency",),
        )
        eps = 0.000000001
        low, high = frequency[60] + eps, frequency[50] - eps
        low_first = patch.select(frequency=(low, high))
        high_first = patch.select(frequency=(high, low))
        mask = (frequency >= low) & (frequency <= high)
        expected = frequency[mask]
        expected_data = patch.data[mask]
        out_freq = low_first.get_coord("frequency")
        assert np.allclose(out_freq.values, expected)
        assert np.allclose(high_first.get_coord("frequency").values, expected)
        assert np.array_equal(low_first.data, expected_data)
        assert np.array_equal(high_first.data, expected_data)
        assert out_freq.min() >= low
        assert out_freq.max() <= high

    def test_init_no_coords(self, random_patch):
        """Attrs alone no longer provide enough information to build coords."""
        attrs = random_patch.attrs
        with pytest.raises(ValueError, match="data, coords, and dims"):
            random_patch.__class__(attrs=attrs, data=random_patch.data)

    def test_init_with_patch(self, random_patch):
        """Ensure a patch inited on a patch just returns a patch."""
        new = dc.Patch(random_patch)
        assert new == random_patch

    def test_patch_summary_from_patch_reads_source_key(self, random_patch):
        """Patch summaries built from patches should expose the private source id."""
        patch = random_patch.new(source=ArraySource(key="node-3"))
        summary = PatchSummary.from_patch(patch)
        assert summary.source_patch_key == "node-3"
        assert "_source_patch_key" not in summary.attrs

    def test_non_time_distance_dims(self):
        """Ensure dimensions other than time/distance work."""
        x = np.arange(10) * 2
        y = np.arange(10) * 3
        data = np.add.outer(y, x).astype(np.float64)
        patch = dc.Patch(data=data, coords={"x": x, "y": y}, dims=("x", "y"))
        assert isinstance(patch, dc.Patch)

    def test_patch_has_size(self, random_patch):
        """Ensure patches have same size as data."""
        assert random_patch.size == random_patch.data.size

    def test_new_patch_non_standard_dims(self):
        """Ensure a non-standard dimension is owned by the patch/coords layer."""
        data = random_state.rand(10, 5)
        coords = {"time": np.arange(10), "can": np.arange(5)}
        patch = dc.Patch(data=data, coords=coords, dims=("time", "can"))
        assert patch.dims == ("time", "can")
        assert "dims" not in patch.attrs.model_dump()

    def test_non_coord_dims(self):
        """Ensure non-coordinate dimensions can work and create non-coord."""
        data = random_state.rand(10, 5)
        coords = {"time": np.arange(10)}
        patch = dc.Patch(data=data, coords=coords, dims=("time", "money"))
        assert patch.dims == ("time", "money")


class TestNew:
    """Tests for `Patch.new` method."""

    def test_erase_history(self, random_patch):
        """Ensure new can erase history."""
        # do some processing, so history shows up.
        patch = random_patch.pass_filter(time=(None, 10)).decimate(time=5)
        assert patch.attrs.history
        new_attrs = dict(patch.attrs)
        new_attrs["history"] = []
        new_patch = patch.update(attrs=new_attrs)
        assert not new_patch.attrs.history

    def test_new_coord_dict_order(self, random_patch):
        """Ensure data can be init'ed with a dict of coords in any orientation."""
        patch = random_patch
        axis = patch.get_axis("time")
        data = np.std(patch.data, axis=axis, keepdims=True)
        new_time = patch.coords.get_array("time")[0:1]
        new_dist = patch.coords.get_array("distance")
        coords_1 = {"time": new_time, "distance": new_dist}
        coords_2 = {"distance": new_dist, "time": new_time}
        # the order the coords are defined shouldn't matter
        out_1 = patch.new(data=data, coords=coords_1)
        out_2 = patch.new(data=data, coords=coords_2)
        assert out_1 == out_2

    def test_attrs_preserved_when_not_specified(self, random_patch):
        """If attrs is not passed to new, old attrs should remain."""
        pa = random_patch.update_attrs(network="bob", tag="2", station="10")
        new_1 = pa.update(data=pa.data * 10)
        # Which data it is cannot survive the data being replaced.
        assert new_1.attrs.model_dump(exclude={"data_id"}) == pa.attrs.model_dump(
            exclude={"data_id"}
        )
        assert new_1.attrs.data_id != pa.attrs.data_id

    def test_new_dims_renames_dims(self, random_patch):
        """Ensure new can rename dimensions."""
        dims = ("tom", "jerry")
        out = random_patch.new(dims=dims)
        assert out.dims == dims

    def test_new_data_only_validates_shape(self, random_patch):
        """New should still reject data which doesn't match the coords."""
        data = random_patch.data[:-1]
        with pytest.raises(CoordDataError):
            random_patch.new(data=data)

    def test_new_coords_validates_shape(self, random_patch):
        """New should reject data which doesn't match passed coords."""
        coords = random_patch.coords
        with pytest.raises(CoordDataError):
            random_patch.new(data=random_patch.data[:, :-1], coords=coords)

    def test_new_same_coords_matches_default(self, random_patch):
        """Passing the patch's own coords should match passing nothing."""
        data = random_patch.data * 2
        out1 = random_patch.new(data=data)
        out2 = random_patch.new(data=data, coords=random_patch.coords)
        assert out1.equals(out2, only_required_attrs=False)

    def test_new_no_args_equals_input(self, random_patch):
        """New with no arguments should reproduce the patch."""
        assert random_patch.new().equals(random_patch, only_required_attrs=False)

    def test_new_from_patch_takes_over_metadata(self, random_patch):
        """Passing a patch as data should adopt its coords and attrs."""
        other = random_patch.decimate(time=2)
        out = random_patch.new(data=other)
        assert out.coords == other.coords
        assert out.shape == other.shape


class TestReplace:
    """Tests for `Patch.replace`, the wholesale rebuild `update` and `new` share."""

    def test_replace_rebuilds_coords(self, random_patch_with_lat_lon):
        """A coords mapping is the whole coordinate set; others are dropped."""
        patch = random_patch_with_lat_lon
        coords = {dim: patch.get_coord(dim) for dim in patch.dims}
        out = patch.replace(coords=coords)
        assert set(out.coords.coord_map) == set(patch.dims)
        assert out == patch.update(coords=coords) == patch.new(coords=coords)

    def test_metadata_replace(self, random_patch):
        """Metadata has the same rebuild."""
        meta = random_patch.drop_data()
        out = meta.replace(attrs={"station": "x"})
        assert isinstance(out, dc.PatchMeta)
        assert out.attrs.station == "x"


class TestPatchSummary:
    """Tests for patch summary helpers and selection fallbacks."""

    def test_legacy_attrs_restore_defaults(self, random_patch):
        """Summaries of old pickles restore missing identity defaults."""
        attrs = random_patch.attrs.model_copy()
        del attrs.__dict__["origin_id"]
        del attrs.__dict__["data_id"]
        summary = dc.PatchSummary(attrs=attrs, coords={})
        assert summary.attrs.origin_id == ""
        assert summary.attrs.data_id == ""
        assert summary.flat_dump()["data_id"] == ""
        assert not hasattr(attrs, "data_id")

    def test_summary_uses_structured_access(self, random_patch):
        """Summary should expose coord summaries explicitly."""
        summary = random_patch.summary
        time_summary = summary.get_coord_summary("time")
        assert time_summary.min == random_patch.coords.min("time")
        assert time_summary.step == random_patch.get_coord("time").step

    def test_scan_returns_summary(self, random_patch):
        """Scanning a patch should return a PatchSummary."""
        scanned = dc.scan(random_patch)[0]
        assert isinstance(scanned, dc.PatchSummary)

    def test_flat_dump_dim_tuple_and_exclude(self):
        """flat_dump should support dim tuples and exclusions."""
        coords = {"time": np.array([0.0, 1.5, 3.5]), "distance": np.array([1.0, 2.0])}
        data = np.arange(6).reshape(2, 3)
        patch = dc.Patch(data=data, coords=coords, dims=("distance", "time"))
        out = patch.summary.flat_dump(dim_tuple=True, exclude={"distance"})
        assert out["time"] == (patch.coords.min("time"), patch.coords.max("time"))
        assert "distance_min" not in out
        assert np.isnan(out["time_step"])

    def test_flat_dump_null_datetime_step(self, random_patch):
        """A datetime coord without a clean step flat-dumps a NaT sentinel."""
        time = random_patch.coords.get_array("time").copy()
        time[-1] += np.timedelta64(1, "s")  # break uniformity
        patch = random_patch.update_coords(time=time)
        out = patch.summary.flat_dump()
        step = out["time_step"]
        assert isinstance(step, np.timedelta64)
        assert pd.isnull(step)

    def test_select_from_spool_by_integer_source_patch_key(self, random_patch):
        """Integer-like source ids should fall back to positional selection."""
        spool = dc.spool(
            [
                random_patch.update_attrs(tag="first"),
                random_patch.update_attrs(tag="second"),
            ]
        )
        out = _select_patch_from_spool(spool, source_patch_key="1")
        assert out.attrs.tag == "second"

    def test_select_from_spool_by_generated_name_raises(self, random_patch):
        """Generated patch names should not be used as spool identity."""
        spool = dc.spool(
            [
                random_patch.update_attrs(tag="first"),
                random_patch.update_attrs(tag="second"),
            ]
        )
        patch_name = spool[1].get_patch_name()
        with pytest.raises(PatchAttributeError, match="uniquely resolved"):
            _select_patch_from_spool(spool, source_patch_key=patch_name)

    def test_select_from_single_patch_spool_requires_matching_source_patch_key(
        self, random_patch
    ):
        """A requested source id must not be ignored on a single-patch spool."""
        spool = dc.spool([random_patch])
        with pytest.raises(PatchAttributeError, match="uniquely resolved"):
            _select_patch_from_spool(spool, source_patch_key="999")

    def test_select_from_spool_ambiguous_raises(self):
        """Ambiguous spool selection should raise a patch error."""
        spool = dc.examples.get_example_spool("random_das", length=2)
        with pytest.raises(PatchAttributeError, match="uniquely resolved"):
            _select_patch_from_spool(spool, source_patch_key="not-found")

    def test_flat_dump_excludes_summary_fields(self, random_patch):
        """Excluding a summary field should drop it from all coord outputs."""
        out = random_patch.summary.flat_dump(exclude={"min"})
        assert "time_min" not in out
        assert "distance_min" not in out

    def test_summary_unknown_coord_field_raises(self, random_patch):
        """Flattened coord access should no longer be supported."""
        summary = random_patch.summary
        with pytest.raises(AttributeError, match="time_missing"):
            _ = summary.time_missing
        assert not hasattr(summary, "time_missing")

    def test_flat_dump_prefers_coord_values_over_attrs(self, random_patch):
        """flat_dump should overlay coord summaries on top of attrs."""
        attrs = dc.PatchAttrs(**(random_patch.attrs.model_dump() | {"time_step": 10}))
        summary = dc.PatchSummary(
            attrs=attrs,
            coords=random_patch.coords.to_summary_dict(),
            dims=random_patch.dims,
            shape=random_patch.shape,
            dtype=str(random_patch.dtype),
        )
        out = summary.flat_dump()
        assert out["time_step"] == random_patch.get_coord("time").step

    def test_summary_includes_string_coords(self, random_patch):
        """Patch summaries should retain lossy string coord summaries."""
        labels = np.array([f"ch_{num}" for num in range(random_patch.shape[0])])
        patch = random_patch.update_coords(distance=labels)
        summary = patch.summary
        distance = summary.get_coord_summary("distance")
        assert distance.min == "ch_0"
        assert distance.step is None
        assert not distance.is_range_like

    def test_flat_dump_includes_string_coord_fields(self, random_patch):
        """Flattened summaries should expose string coord metadata."""
        labels = np.array([f"ch_{num}" for num in range(random_patch.shape[0])])
        patch = random_patch.update_coords(distance=labels)
        out = patch.summary.flat_dump()
        assert out["distance_min"] == "ch_0"
        assert out["distance_max"] == max(labels)
        assert out["distance_step"] is None

    def test_from_patch_roundtrip(self, random_patch):
        """PatchSummary should normalize Patch inputs directly."""
        summary = dc.PatchSummary.model_validate(random_patch)
        assert summary.dtype == str(random_patch.dtype)
        assert summary.dims == random_patch.dims

    def test_model_validate_self(self, random_patch):
        """Model validation should accept PatchSummary instances unchanged."""
        summary = random_patch.summary
        assert dc.PatchSummary.model_validate(summary) is summary

    def test_summary_property_returns_self(self, random_patch):
        """PatchSummary.summary should mirror Patch.summary."""
        summary = random_patch.summary
        assert summary.summary is summary

    def test_summary_model_validate_normalizes_nested_string_dims(self):
        """Structured summary inputs should normalize serialized coord dims."""
        payload = {
            "attrs": {},
            "coords": {"time": {"min": 1, "max": 2, "dtype": "int64", "dims": "time"}},
            "dims": "time",
        }
        summary = dc.PatchSummary.model_validate(payload)
        assert summary.dims == ("time",)
        assert summary.get_coord_summary("time").dims == ("time",)

    def test_summary_model_validate_uses_outer_dims_for_coord_fallback(self):
        """Structured summary inputs should fall back to outer patch dims."""
        payload = {
            "attrs": {},
            "coords": {"time": {"min": 1, "max": 2, "dtype": "int64"}},
            "dims": "time",
        }
        summary = dc.PatchSummary.model_validate(payload)
        assert summary.dims == ("time",)
        assert summary.get_coord_summary("time").dims == ("time",)

    def test_dim_tuple_property_matches_dims(self, random_patch):
        """PatchSummary.dim_tuple should expose the normalized dims tuple."""
        summary = random_patch.summary
        assert summary.dim_tuple == summary.dims

    def test_flat_dump_includes_coord_data_id(self, random_patch):
        """Flattened summaries should preserve coord ids."""
        out = random_patch.summary.flat_dump()
        assert out["time_data_id"] == random_patch.get_coord("time").data_id

    def test_patch_summary_is_cached(self, random_patch):
        """Patch.summary should reuse the same summary instance."""
        assert random_patch.summary is random_patch.summary

    def test_summary_cache_does_not_keep_patch_alive(self):
        """Holding a summary must not keep the source patch from being GC'd."""
        patch = dc.get_example_patch()
        patch_ref = weakref.ref(patch)
        summary = patch.summary

        del patch
        gc.collect()

        assert patch_ref() is None
        assert summary.dims
        assert summary.dtype
        assert "time_min" in summary.flat_dump()

    def test_summary_uses_patch_source(self, random_patch):
        """Summary provenance comes from the source, without altering the input."""
        source = ArraySource(path="some_path", format="DASDAE", version="1", key="part")
        out = random_patch.new(source=source).summary
        assert str(out.source_path) == source.path
        assert out.source_format == source.format
        assert out.source_version == source.version
        assert out.source_patch_key == source.key
        assert not random_patch.summary.source_path

    def test_patch_summary_non_pathlike_source_metadata_is_dropped(self):
        """Non-pathlike source metadata should normalize to a detached summary."""
        out = dc.PatchSummary.model_validate(
            {
                "attrs": {"tag": "x"},
                "coords": {},
                "source_path": object(),
                "source_format": "PRODML",
                "source_version": "2.1",
            }
        )
        assert not out.source_path
        assert not out.source_format
        assert not out.source_version

    def test_non_mapping_validate_passthrough_raises(self):
        """Non-mapping validation should fall through to pydantic errors."""
        with pytest.raises(ValidationError):
            dc.PatchSummary.model_validate(1.23)

    def test_structured_summary_infers_dims(self):
        """Structured summary inputs should infer dims from coord summaries."""
        patch = dc.get_example_patch()
        coords = {
            "time": patch.summary.get_coord_summary("time"),
            "distance": patch.summary.get_coord_summary("distance"),
        }
        out = dc.PatchSummary.model_validate(
            {"attrs": {"tag": "x"}, "coords": coords, "dims": ""}
        )
        assert out.dims == ("time", "distance")

    def test_structured_summary_accepts_to_summary_coords(self):
        """Structured coord entries with to_summary should be normalized."""

        class SummaryLike:
            def to_summary(self, dims=()):
                return dc.core.CoordSummary(min=0, max=1, step=1, dims=dims)

        out = dc.PatchSummary.model_validate(
            {
                "attrs": {"tag": "x"},
                "coords": {"time": SummaryLike()},
                "dims": ("time",),
            }
        )

        assert out.coords["time"].min == 0
        assert out.dims == ("time",)

    def test_structured_summary_accepts_model_dump_coords(self):
        """Structured coord entries with model_dump should be normalized."""

        class DumpLike:
            def model_dump(self):
                return {"min": 1.0, "max": 2.0, "step": 0.5}

        out = dc.PatchSummary.model_validate(
            {
                "attrs": {"tag": "x"},
                "coords": {"distance": DumpLike()},
                "dims": ("distance",),
            }
        )

        assert out.coords["distance"].min == 1.0
        assert out.dims == ("distance",)

    def test_structured_summary_accepts_none_attrs(self):
        """Structured inputs should treat attrs=None as empty attrs."""
        out = dc.PatchSummary.model_validate(
            {
                "attrs": None,
                "coords": {"time": {"min": 1.0, "max": 2.0}},
                "dims": ("time",),
            }
        )

        assert out.attrs == dc.PatchAttrs()
        assert out.dims == ("time",)

    def test_flat_summary_input_raises(self):
        """Flat summary inputs should no longer reconstruct PatchSummary."""
        msg = "structured `attrs`/`coords` input"
        with pytest.raises(TypeError, match=msg):
            dc.PatchSummary.model_validate(
                {"time_min": 1.0, "time_max": 2.0, "dims": None}
            )

    def test_flat_summary_input_with_tuple_dims_raises(self):
        """Tuple dims should not make flat summary reconstruction valid."""
        msg = "structured `attrs`/`coords` input"
        with pytest.raises(TypeError, match=msg):
            dc.PatchSummary.model_validate(
                {"time_min": 1.0, "time_max": 2.0, "dims": ("time",)}
            )

    def test_top_level_coord_mapping_without_coords_key_raises(self):
        """Implicit coord summary mappings should no longer be accepted."""
        msg = "structured `attrs`/`coords` input"
        with pytest.raises(TypeError, match=msg):
            dc.PatchSummary.model_validate(
                {
                    "dims": ("time", "distance"),
                    "time": {"min": 1.0, "max": 2.0, "step": 1.0, "dims": ("time",)},
                    "distance": {"min": 0.0, "max": 10.0, "step": 5.0},
                }
            )


class TestLegacySummaryKeys:
    """Structured legacy summaries migrate their private selection key."""

    @pytest.mark.parametrize("key", [None, "current"])
    def test_private_key_migration(self, random_patch, key):
        """Migrate a legacy key while preserving an explicitly supplied current key."""
        payload = random_patch.summary.dump_structured()
        payload["attrs"]["_source_patch_key"] = "legacy"
        if key is None:
            payload.pop("source_patch_key")
        else:
            payload["source_patch_key"] = key
        summary = PatchSummary.model_validate(payload)
        assert summary.source_patch_key == (key or "legacy")
        assert "_source_patch_key" not in dict(summary.attrs)


class TestDisplay:
    """Tests for displaying patches."""

    def test_str(self, patch):
        """All patches should have str rep."""
        out = str(patch)
        assert isinstance(out, str)
        assert len(out)

    def test_rich(self, patch):
        """Patches should also have rich representation."""
        out = patch.__rich__()
        assert isinstance(out, Text)

    def test_empty_patch_str(self):
        """An empty patch should have both a str and repr of nonzero length."""
        patch = Patch()
        assert len(str(patch))
        assert len(repr(patch))


class TestEmptyPatch:
    """Tests for empty patch objects."""

    def test_no_dims(self):
        """An empty test patch should have no dims or related attrs."""
        patch = Patch()
        attrs = patch.attrs
        assert len(attrs)
        assert not len(patch.dims)


class TestDataless:
    """A `PatchMeta` describes data it does not hold."""

    @pytest.fixture(scope="class")
    @classmethod
    def source(cls, random_patch):
        """A float32 patch, so a fall back to numpy's default dtype shows."""
        return random_patch.new(data=np.asarray(random_patch.data, dtype=np.float32))

    @pytest.fixture(scope="class")
    @classmethod
    def described(cls, source):
        """The source patch with its data dropped."""
        return source.drop_data()

    def test_keeps_the_metadata(self, described, source):
        """Coords, attrs, dims, shape, size and dtype all survive."""
        assert described.coords == source.coords
        assert described.attrs == source.attrs
        assert described.dims == source.dims
        assert described.shape == source.shape
        assert described.size == source.size
        assert described.dtype == source.dtype

    def test_built_directly(self, random_patch):
        """Coords and a dtype build the metadata, not a patch."""
        out = PatchMeta(coords=random_patch.coords, dtype="float32")
        assert type(out) is dc.PatchMeta
        assert out.shape == random_patch.shape
        assert out.dtype == np.float32

    def test_needs_a_dtype(self, random_patch):
        """Nothing else says what the data would be."""
        with pytest.raises(ValueError, match="which is a PatchMeta"):
            Patch(coords=random_patch.coords)

    def test_data_is_not_there(self, described):
        """There is nothing to return, and no method offering to."""
        assert not hasattr(described, "data")
        assert not hasattr(described, "abs")

    def test_processing_raises(self, described):
        """A bare call, which no missing method stops, is refused."""
        with pytest.raises(PatchDataError, match="holds no data"):
            dc.proc.detrend(described, "time")
        with pytest.raises(PatchDataError):
            dc.proc.pass_filter(described, time=(1, 10))

    def test_set_units_without_data(self, described):
        """Setting units changes metadata without needing an array."""
        out = described.set_units("m", distance="km")
        assert type(out) is dc.PatchMeta
        assert out.attrs.data_units == dc.get_quantity("m")
        assert out.get_coord("distance").units == dc.get_quantity("km")
        assert out.shape == described.shape
        assert out.dtype == described.dtype

    def test_to_patch_fills_it(self, described, source):
        """`to_patch` is `drop_data` run backwards."""
        assert described.to_patch(source.data).equals(source)

    def test_new_refuses_data(self, described, source):
        """Metadata has nowhere to put data, and says where they go."""
        with pytest.raises(ParameterError, match="to_patch"):
            described.new(data=source.data)
        with pytest.raises(ParameterError, match="to_patch"):
            described.update(data=source.data)

    def test_new_restates_the_dtype(self, described, source):
        """Metadata takes the dtype it is given; a patch checks its own."""
        assert described.new(dtype="int16").dtype == np.int16
        with pytest.raises(ValueError, match="not the dtype given"):
            source.new(dtype="int16")

    def test_to_patch_checks_the_shape(self, described, source):
        """Data of the wrong shape are refused."""
        with pytest.raises(CoordDataError):
            described.to_patch(np.asarray(source.data)[:2])

    def test_new_without_data_keeps_it_dataless(self, described):
        """New coords are not checked against data it does not have."""
        coords = described.coords.transpose(*described.dims[::-1])
        out = described.new(coords=coords)
        assert out.shape == described.shape[::-1]
        assert out.dtype == described.dtype
        assert out.update_attrs(station="x").dtype == described.dtype

    def test_a_misspelled_dtype(self, random_patch):
        """A string numpy does not know is refused, not stored."""
        with pytest.raises(TypeError, match="flaot64"):
            PatchMeta(coords=random_patch.coords, dtype="flaot64")

    def test_a_subclass_without_dtype(self, random_patch):
        """A subclass whose `__init__` takes no dtype still copies with data."""

        class _Sub(Patch):
            def __init__(self, data=None, coords=None, dims=None, attrs=None):
                super().__init__(data=data, coords=coords, dims=dims, attrs=attrs)

        sub = _Sub(random_patch.data, coords=random_patch.coords)
        assert type(sub.new(attrs=sub.attrs)) is _Sub
        assert sub.update_attrs(station="x").attrs.station == "x"
        dropped = sub.drop_data()
        assert dropped.dtype == sub.dtype
        # The metadata remembers which patch it describes, so filling it
        # again gives the subclass back.
        assert type(dropped.to_patch(sub.data)) is _Sub

    def test_given_dtype_must_agree(self, random_patch):
        """A dtype which contradicts the data is refused."""
        with pytest.raises(ValueError, match="not the dtype given"):
            Patch(data=random_patch.data, coords=random_patch.coords, dtype="int8")

    def test_from_a_data_array(self, random_patch):
        """A DataArray converts as xarray_to_patch does."""
        pytest.importorskip("xarray")
        array = random_patch.io.to_xarray()
        assert Patch(array).equals(random_patch)
        assert Patch(array, dims=array.dims).equals(random_patch)

    def test_a_patch_cannot_be_built_from_metadata(self, described):
        """There is nothing to make one of, and the message says so."""
        with pytest.raises(ValueError, match="PatchMeta holds no data"):
            Patch(described)

    def test_copying_metadata(self, described):
        """A copy of metadata is metadata, and keeps its dtype."""
        assert described.dtype == np.float32
        copied = described.new()
        assert type(copied) is dc.PatchMeta
        assert copied.dtype == np.float32

    def test_a_spool_refuses_it_by_name(self, described):
        """A spool reads data, so it says which argument had none."""
        for value in (described, [described]):
            with pytest.raises(InvalidSpoolError, match="PatchMeta"):
                dc.spool(value)

    def test_a_summary_validates_from_it(self, described, source):
        """`from_patch` takes metadata, so the validator behind it does too."""
        assert PatchSummary.model_validate(described) == described.summary
        assert PatchSummary.model_validate(described) == source.summary

    def test_equals_agrees_with_the_patch_it_describes(self, source):
        """The two read one comparison, so odd attrs cannot split them."""
        odd = {"nan": float("nan"), "count": 3}
        one, two = source.update_attrs(**odd), source.update_attrs(**odd)
        assert one.equals(two, only_required_attrs=False)
        assert one.drop_data().equals(two.drop_data(), only_required_attrs=False)
        other = source.update_attrs(nan=float("nan"), count=4)
        assert not one.equals(other, only_required_attrs=False)
        assert not one.drop_data().equals(other.drop_data(), only_required_attrs=False)

    def test_it_needs_coords_dims_and_a_dtype(self, random_patch):
        """Built directly, it must say what it describes."""
        with pytest.raises(ValueError, match="describes data it does not hold"):
            PatchMeta(coords=random_patch.coords)
        with pytest.raises(ValueError, match="describes data it does not hold"):
            PatchMeta(dtype="float32")

    def test_another_dtype_is_another_description(self, described):
        """The dtype is most of what a description has to say."""
        other = described.new(dtype="int16")
        assert other.coords == described.coords
        assert not described.equals(other)

    def test_it_is_not_equal_to_other_kinds(self, described, source):
        """Only another PatchMeta describes the same data."""
        assert not described.equals(source)
        assert not described.equals("not metadata")
        assert described != source

    def test_attrs_with_different_keys_are_not_equal(self, described):
        """An attr one carries and the other does not is a difference."""
        other = described.update_attrs(station="added")
        assert not described.equals(other, only_required_attrs=False)

    def test_it_measures_the_data_it_describes(self, described, source):
        """The coordinate summaries answer without any data."""
        assert described.seconds == source.seconds
        assert described.channel_count == source.channel_count
        assert described.ndim == source.ndim
        assert described.coord_shapes == source.coord_shapes

    def test_it_scans_and_names_itself(self, described, source):
        """Naming and scanning read metadata, so metadata answers them."""
        assert described.get_patch_name() == source.get_patch_name()
        assert len(dc.scan(described)) == 1

    def test_repr_reads_no_data(self, described):
        """The repr says there is no data rather than raising."""
        text = str(described)
        assert "no data" in text
        assert str(described.dtype) in text

    def test_foreign_backend_dtype(self, random_patch):
        """A backend whose dtypes are not numpy's can still drop its data."""
        xp = pytest.importorskip("array_api_strict")
        patch = random_patch.new(data=xp.asarray(random_patch.data))
        assert patch.drop_data().dtype == patch.dtype

    def test_dropped_is_another_object(self, source):
        """A fresh identity, which is what a spool keys a patch by."""
        assert source.drop_data()._instance_id != source._instance_id
        assert source.drop_data()._instance_id != source.drop_data()._instance_id

    def test_pickle_round_trip(self, described):
        """Metadata pickles as metadata."""
        out = pickle.loads(pickle.dumps(described))
        assert out.dtype == described.dtype
        assert out.coords == described.coords

    def test_a_patch_reads_its_own_dtype(self, random_patch):
        """A patch's dtype is its data's, so no copy of it can go stale."""
        assert "_dtype" not in random_patch.__dict__
        assert random_patch.dtype == random_patch.data.dtype

    def test_empty_patch_takes_the_dtype(self):
        """A dtype alone gives an empty patch of that dtype."""
        assert Patch(dtype="i4").dtype == np.int32

    def test_summary(self, described, source):
        """A summary needs only the metadata."""
        assert described.summary == source.summary


class TestEquals:
    """Tests for checking equality."""

    def test_equal_self(self, random_patch):
        """Ensure a trace equals itself."""
        assert random_patch.equals(random_patch)

    def test_non_equal_array(self, random_patch):
        """Ensure the traces are not equal if the data are not equal."""
        new_data = random_patch.data + 1
        new = random_patch.new(data=new_data)
        assert not new.equals(random_patch)

    def test_coords_named_differently(self, random_patch):
        """Ensure if the coords are named differently patches are not equal."""
        dims = random_patch.dims
        with suppress_warnings():
            new_coords = dict(random_patch.coords)
        new_coords["bob"] = new_coords.pop(dims[-1])
        new_dims = tuple([*list(dims)[:-1], "bob"])
        patch_2 = random_patch.new(coords=new_coords, dims=new_dims)
        assert not patch_2.equals(random_patch)

    @pytest.mark.parametrize("name", ["distance", "depth"])
    def test_label_units(self, name):
        """Labels in other units, or with units on one side, differ (#1979)."""
        coords = {"distance": np.arange(5.0), "depth": ("distance", np.arange(5.0))}
        plain = dc.Patch(np.arange(5.0), coords, ("distance",))
        metres = plain.set_units(**{name: "m"})
        feet = plain.set_units(**{name: "ft"})
        converted = metres.convert_units(**{name: "ft"})
        scaled = plain.set_units(**{name: "100 cm"})
        for other in (plain, feet, converted, scaled):
            for one, two in ((metres, other), (other, metres)):
                assert one != two and not one.equals(two, close=True)
                assert one.drop_data() != two.drop_data()
                assert one.coords != two.coords
        assert metres == plain.set_units(**{name: "meter"})

    def test_coords_not_equal(self, random_patch):
        """Ensure if the coords are not equal neither are the arrays."""
        with suppress_warnings():
            new_coords = dict(random_patch.coords)
        new_coords["distance"] = new_coords["distance"].values + 10
        patch_2 = random_patch.new(coords=new_coords)
        assert not patch_2.equals(random_patch)

    def test_dimensions_in_another_order(self):
        """A patch doesn't equal its transpose, even where the data do."""
        labels = np.arange(3.0)
        data = labels[:, None] + labels[None]
        patch = dc.Patch(data, {"a": labels, "b": labels}, ("a", "b"))
        turned = patch.transpose("b", "a")
        assert patch != turned and not patch.equals(turned, close=True)
        assert patch.drop_data() != turned.drop_data()
        assert patch == turned.transpose("a", "b")
        assert patch.drop_data() == turned.transpose("a", "b").drop_data()

    def test_attrs_not_equal(self, random_patch):
        """Ensure if the attributes are not equal the arrays are not equal."""
        new_attr_dict = {"tag": "not_equal"}
        patch2 = random_patch.new(attrs=new_attr_dict)
        assert patch2.attrs.tag == new_attr_dict["tag"]
        assert not patch2.equals(random_patch)

    def test_one_null_value_in_attrs(self, random_patch):
        """Ensure setting a value to null in attrs doesn't eval to equal."""
        attrs = dict(random_patch.attrs)
        attrs["tag"] = ""
        patch2 = random_patch.new(attrs=attrs)
        patch2.equals(random_patch)
        assert not patch2.equals(random_patch)

    def test_extra_attrs(self, random_patch):
        """
        Ensure extra attrs in one patch still eval equal unless only_required
        is used.
        """
        attrs = dict(random_patch.attrs)
        attrs["new_label"] = "fun4eva"
        patch2 = random_patch.new(attrs=attrs)
        # they should be equal
        assert patch2.equals(random_patch)
        # until extra labels are allowed
        assert not patch2.equals(random_patch, only_required_attrs=False)

    def test_both_attrs_nan(self, random_patch):
        """If Both Attrs are some type of NaN the patches should be equal."""
        attrs1 = dict(random_patch.attrs)
        attrs1["label"] = np.nan
        patch1 = random_patch.new(attrs=attrs1)
        attrs2 = dict(attrs1)
        attrs2["label"] = None
        patch2 = random_patch.new(attrs=attrs2)
        assert patch1.equals(patch2)

    def test_transposed_patches_not_equal(self, random_patch):
        """Transposed patches are not considered equal."""
        transposed = random_patch.transpose()
        # make sure dims are NE
        assert transposed.dims != random_patch.dims
        # and test equality
        assert not random_patch.equals(transposed)

    def test_one_coord_not_equal(self, wacky_dim_patch):
        """Ensure coords being close but not equals fails equality."""
        patch = wacky_dim_patch
        coords = patch.coords
        coord_array = np.array(coords.coord_map["distance"].values)
        coord_array[20:30] *= 0.9
        assert not np.allclose(coord_array, coords.get_array("distance"))
        new_patch = patch.update_coords(distance=coord_array)
        new = patch.update(coords=new_patch.coords)
        assert new != patch

    def test_other_types(self, random_patch):
        """Ensure a non-patch is not equal."""
        assert not random_patch.equals(None)
        assert not random_patch.equals(1)
        assert not random_patch.equals(random_patch.data)

    def test_negative_equals(self, random_patch):
        """Ensure negative of random patch is equal to negative of same patch."""
        assert -random_patch == -random_patch
        assert (-random_patch).abs() == random_patch

    def test_close(self, random_patch):
        """Test the `close` parameter"""
        new = random_patch * 0.999999999999999
        assert not new.equals(random_patch, close=False)
        assert new.equals(random_patch, close=True)
        # Ensure equals returns false when arrays are not close.
        not_close = random_patch * 0.1
        assert not not_close.equals(random_patch, close=True)


class TestTranspose:
    """Tests for switching dimensions."""

    def test_simple_transpose(self, random_patch):
        """Just check dims and data shape are reversed."""
        dims = random_patch.dims
        dims_r = tuple(reversed(dims))
        pa1 = random_patch
        pa2 = pa1.transpose(*dims_r)
        assert pa2.dims == dims_r
        assert list(pa2.data.shape) == list(reversed(pa1.data.shape))

    def test_t_property(self, random_patch):
        """Ensure the .T property returns the same as the transpose."""
        assert random_patch.T == random_patch.transpose()


class TestUpdateAttrs:
    """
    Tests for updating the attrs.

    Note: Most of the testing for this functionality is actually done on
    dascore.util.patch.AttrsCoordsMixer.
    """

    def test_add_attr(self, random_patch):
        """Tests for adding an attribute."""
        new = random_patch.update_attrs(bob=1)
        assert "bob" in new.attrs.model_dump() and new.attrs["bob"] == 1

    def test_original_unchanged(self, random_patch):
        """Updating attributes shouldn't change original patch in any way."""
        old_attrs = random_patch.attrs.model_dump()
        _ = random_patch.update_attrs(bob=2)
        assert not hasattr(random_patch.attrs, "bob")
        assert random_patch.attrs.model_dump() == old_attrs

    def test_update_starttime1(self, random_patch):
        """Coordinate updates should happen through update_coords."""
        t1 = np.datetime64("2000-01-01")
        pa = random_patch.update_coords(time_min=t1)
        assert pa.summary.get_coord_summary("time").min == t1
        assert pa.coords.min("time") == t1

    def test_update_starttime2(self, random_patch):
        """Updating start time should update end time as well."""
        time_coord = random_patch.get_coord("time")
        duration = time_coord.max() - time_coord.min()
        new_start = np.datetime64("2000-01-01")
        pa1 = random_patch.update_coords(time_min=str(new_start))
        time_summary = pa1.summary.get_coord_summary("time")
        assert time_summary.min == new_start
        assert time_summary.max == new_start + duration

    def test_update_attrs_accepts_coordinate_shaped_names(self, random_patch):
        """Coord-shaped names are ordinary attrs; coords are never affected."""
        # Names of the patch's own dims once moved coords, so they warn.
        pairs = {
            "time_min": "time_min",
            "time_step": "time_step",
            "d_time": "time_step",
        }
        for key, coord_key in pairs.items():
            with pytest.warns(DASCoreWarning, match=rf"update_coords\({coord_key}="):
                out = random_patch.update_attrs(**{key: 10})
            assert out.attrs[key] == 10
            assert out.coords == random_patch.coords
        with warnings.catch_warnings():
            warnings.simplefilter("error", DASCoreWarning)
            assert random_patch.update_attrs(channel_step=3).attrs["channel_step"] == 3

    def test_coordinate_shaped_names_warn_in_patch_functions(self, random_patch):
        """The warning also reaches code inside a user's patch function."""

        @dc.patch_function()
        def restamp(patch):
            return patch.update_attrs(time_min=10)

        with pytest.warns(DASCoreWarning, match="update_coords"):
            restamp(random_patch)

    def test_update_non_sorted_coord(self, wacky_dim_patch):
        """Ensure update_coords updates non-sorted coordinates."""
        # test updating dist max
        pa = wacky_dim_patch.update_coords(distance_max=10)
        assert pa.summary.get_coord_summary("distance").max == 10
        assert not np.any(pd.isnull(pa.coords.get_array("distance")))
        # test update dist min
        pa = wacky_dim_patch.update_coords(distance_min=10)
        assert pa.summary.get_coord_summary("distance").min == 10
        assert not np.any(pd.isnull(pa.coords.get_array("distance")))

    def test_update_attrs_rejects_coordinate_units(self, random_patch):
        """Coordinate-like unit fields now behave like plain attrs updates."""
        out = random_patch.update_attrs(distance_units="ft")
        assert out.attrs.distance_units == "ft"


class TestReleaseMemory:
    """Ensure memory is released when the patch is deleted."""

    def test_single_patch(self):
        """Ensure a single patch is gc'ed when it leaves scope."""
        simple_patch = get_simple_patch()
        wr = weakref.ref(simple_patch.data)
        # delete pa and ensure the array was collected.
        del simple_patch
        assert wr() is None

    def test_decimated_patch(self):
        """
        Ensure a process which changes the array lets the first array get gc'ed.

        This is very important since the main reason to decimate is to preserve
        memory.
        """
        patch = get_simple_patch()
        new = patch.decimate(time=10)
        wr = weakref.ref(patch.data)
        del patch
        assert isinstance(new, Patch)
        assert wr() is None

    def test_select(self):
        """A similar test to ensure select releases old memory."""
        patch = get_simple_patch()
        new = patch.select(time=[0.1, 10], copy=True)
        wr = weakref.ref(patch.data)
        del patch
        assert isinstance(new, Patch)
        assert wr() is None


class TestPipe:
    """Tests for piping Patch to other functions."""

    @staticmethod
    def pipe_func(patch, positional_arg, keyword_arg=None):
        """Just add passed arguments to stats, return new patch."""
        out = patch.update_attrs(positional_arg=positional_arg, keyword_arg=keyword_arg)
        return out

    def test_pipe_basic(self, random_patch):
        """Test simple application of pipe."""
        out = random_patch.pipe(self.pipe_func, 2)
        assert out.attrs["positional_arg"] == 2
        assert out.attrs["keyword_arg"] is None

    def test_keyword_arg(self, random_patch):
        """Ensure passing a keyword arg works."""
        out = random_patch.pipe(self.pipe_func, 2, keyword_arg="bob")
        assert out.attrs["positional_arg"] == 2
        assert out.attrs["keyword_arg"] == "bob"


class TestCoords:
    """Test various things about patch coordinates."""

    @pytest.fixture(scope="class")
    def random_patch_with_lat(self, random_patch):
        """Create a random patch with added lat/lon coordinates."""
        dist = random_patch.coords.get_array("distance")
        lat = np.arange(0, len(dist)) * 0.001 - 109.857952
        # add a single coord
        out = random_patch.update_coords(latitude=("distance", lat))
        return out

    def test_add_single_dim_one_coord(self, random_patch_with_lat):
        """Tests that one coordinate can be added to a patch."""
        assert "latitude" in random_patch_with_lat.coords

    def test_add_single_dim_two_coord2(self, random_patch_with_lat_lon):
        """Ensure multiple coords can be added to patch."""
        out2 = random_patch_with_lat_lon
        assert {"latitude", "longitude"}.issubset(set(out2.coords.coord_map))
        assert out2.coords.get_array("longitude").shape
        assert out2.coords.get_array("latitude").shape

    def test_add_multi_dim_coords(self, multi_dim_coords_patch):
        """Ensure coords with multiple dimensions works."""
        out1 = multi_dim_coords_patch
        assert "quality" in out1.coords
        assert out1.coords.get_array("quality").shape
        assert np.all(out1.coords.get_array("quality") == 1)

    def test_coord_time_narrow_select(self, multi_dim_coords_patch):
        """Ensure the coord type doesn't change in narrow slice."""
        patch = multi_dim_coords_patch
        time = patch.coords.coord_map["time"]
        new = patch.select(time=(time.min(), time.min()))
        assert 1 in new.shape
        new_coords = new.coords.coord_map
        assert new_coords["time"].evenly_sampled

    def test_seconds(self, random_patch_with_lat):
        """Ensure we can get number of seconds in the patch."""
        time_coord = random_patch_with_lat.coords["time"]
        sampling_interval = time_coord.step / np.timedelta64(1, "s")
        expected = (time_coord.max() - time_coord.min()) / np.timedelta64(
            1, "s"
        ) + sampling_interval
        assert random_patch_with_lat.seconds == expected

    def test_channel_count(self, random_patch_with_lat):
        """Ensure we can get number of channels in the patch."""
        expected = len(random_patch_with_lat.get_coord("distance"))
        assert random_patch_with_lat.channel_count == expected


class TestApplyOperator:
    """Tests for applying various ufunc-type operators."""

    @pytest.mark.parametrize("other", [10, np.ones((300, 1))])
    def test_broadcastable_operand_adds_no_history(self, random_patch, other):
        """An operand numpy broadcasts leaves no internal step in the history."""
        out = random_patch * other
        assert out.attrs.history == random_patch.attrs.history

    ops = (
        operator.add,
        operator.sub,
        operator.mul,
        operator.truediv,
        operator.floordiv,
        operator.pow,
        operator.ge,
        operator.le,
        operator.gt,
        operator.lt,
    )
    bool_ops = (
        operator.and_,
        operator.or_,
    )

    @pytest.fixture(params=ops)
    def operation(self, request):
        """Parameterization to get operator."""
        return request.param

    def test_scalar1(self, random_patch, operation):
        """Tests for scalar operators."""
        new = operation(random_patch, 2)
        expected = operation(random_patch.data, 2)
        assert np.allclose(new.data, expected)

    def test_array_like(self, random_patch):
        """Ensure array-like operations work."""
        ones = np.ones(random_patch.shape)
        new = apply_operator(np.add, random_patch, ones)
        assert np.allclose(new.data, ones + random_patch.data)

    def test_comparison_ops(self, random_patch):
        """Simple tests for comparison operations."""
        out = random_patch > random_patch
        assert np.issubdtype(out.dtype, np.bool_)
        assert not out.all()

    @pytest.mark.parametrize(
        "op",
        [lambda a, b: a & b, lambda a, b: a | b, lambda a, b: a ^ b],
        ids=["and", "or", "xor"],
    )
    def test_logical_ops(self, random_patch, op):
        """Boolean patches combine with &, | and ^, either way round (#1328)."""
        mask, other = random_patch > 0.5, random_patch.data < 0.7
        expected = op(mask.data, other)
        assert np.array_equal(op(mask, mask.new(data=other)).data, expected)
        assert np.array_equal(op(mask, other).data, expected)
        assert np.array_equal(op(other, mask).data, expected)
        assert np.array_equal(op(True, mask).data, op(True, mask.data))

    def test_reflected_operand_names_the_result(self, random_patch):
        """A different left operand gives a different data id."""
        mask = random_patch > 0.5
        assert (10 - random_patch).attrs.data_id != (20 - random_patch).attrs.data_id
        assert (True ^ mask).attrs.data_id != (False ^ mask).attrs.data_id

    def test_patch_operand_data_is_not_hashed(self, random_patch):
        """
        Two patches' data never become operation parameters, so data no id
        can encode, fractions here, still gives a sum one repeatable id.
        """
        small = random_patch.select(time=(0, 3), distance=(0, 3), samples=True)
        patch = small.new(data=np.vectorize(Fraction, otypes=[object])(small.data))
        with warnings.catch_warnings():
            warnings.simplefilter("error", DASCoreWarning)
            first, second = patch + patch, patch + patch
        assert first.attrs.data_id and first.attrs.data_id == second.attrs.data_id

    def test_invert_and_abs(self, random_patch):
        """~ inverts a boolean patch and abs() is np.abs."""
        mask = random_patch > 0.5
        assert np.array_equal((~mask).data, ~mask.data)
        shifted = random_patch - 0.5
        assert np.array_equal(abs(shifted).data, np.abs(shifted.data))

    def test_reverse_subtraction(self):
        """Test that reverse subtraction works correctly."""
        patch = dc.get_example_patch("random_das")
        scalar = 10.0
        # Test reverse subtraction: scalar - patch
        result = scalar - patch
        # The result should be scalar - patch.data, not patch.data - scalar
        expected = scalar - patch.data
        assert np.allclose(result.data, expected)

    def test_reverse_subtraction_with_array(self):
        """Test reverse subtraction with array."""
        patch = dc.get_example_patch("random_das")
        array = np.ones_like(patch.data) * 5.0
        # Test array - patch
        result = array - patch
        # Should be array - patch.data
        expected = array - patch.data
        assert np.allclose(result.data, expected)


class TestBool:
    """Tests for boolean operators on Patches."""

    def test_multi_dimensional_patch_raises(self, random_patch):
        """
        Much like numpy, the boolean conversion of an array is ambiguous.
        """
        with pytest.raises(ValueError, match="is ambiguous"):
            bool(random_patch)

    def test_single_value_returns_array_bool(self, random_patch):
        """An array with a single value should return that values truthiness."""
        truthy = (random_patch.abs() >= 0).all()
        falsey = (random_patch.abs() < 0).all()

        assert truthy
        assert not falsey

    def test_boolean_comparisons(self, random_patch):
        """Test that boolean comps work with number first and patch first."""
        pa = random_patch
        gt = pa > 0
        assert isinstance(gt, dc.Patch)
        assert gt.data.dtype == np.bool_
        # Deliberately number-first: this exercises the reflected operator,
        # which int.__lt__ is declared to answer with a bool.
        rgt = cast("dc.Patch", 0 < pa)
        assert rgt.equals(gt)
        # equality across self should be all True for <= and >=
        assert np.all((pa <= pa).data)
        assert np.all((pa >= pa).data)

    def test_boolean_comparisons_with_units(self, random_patch):
        """Ensure boolean comps work with units."""
        pa = random_patch.set_units("m/s")
        m = dc.get_quantity("m")
        s = dc.get_quantity("s")
        q = 10 * m / s
        out = pa > q
        assert isinstance(out, dc.Patch)
        assert out.data.dtype == np.bool_
        # Units should be gone
        assert dc.get_quantity(out.attrs.data_units) is None

    def test_patch_units_dropped(self, patch):
        """Ensure data units are dropped with boolean ops"""
        patch1 = patch < 0
        patch2 = patch.isinf()
        assert dc.get_quantity(patch1.attrs.data_units) is None
        assert dc.get_quantity(patch2.attrs.data_units) is None


class TestGetCoord:
    """Tests for retrieving coords and imposing requirements."""

    def test_simple(self, random_patch):
        """Ensure a simple coordinate is returned."""
        coord = random_patch.get_coord("time")
        assert coord == random_patch.coords.coord_map["time"]

    def test_raises_not_evenly_sampled(self, wacky_dim_patch):
        """Ensure an error is raised when coord is not evenly sampled, if specified."""
        patch = wacky_dim_patch
        assert isinstance(patch.get_coord("time"), BaseCoord)
        match = "Coordinate time is not evenly sampled"
        with pytest.raises(CoordError, match=match):
            patch.get_coord("time", require_evenly_sampled=True)

    def test_raises_not_sorted(self, wacky_dim_patch):
        """Ensure an error is raised when coord is not sorted, if specified."""
        patch = wacky_dim_patch
        assert isinstance(patch.get_coord("distance"), BaseCoord)
        match = "Coordinate distance is not sorted"
        with pytest.raises(CoordError, match=match):
            patch.get_coord("distance", require_sorted=True)


class TestSetDims:
    """Tests for setting dimensions."""

    # note: patch.set_dims just passes work down too CoordManager.set_dims
    # which is tested more thoroughly
    def test_set_dim(self, random_patch_with_lat_lon):
        """Simple test for set_dims."""
        patch = random_patch_with_lat_lon
        out = patch.set_dims(distance="longitude")
        assert "longitude" in out.dims
        assert "longitude" in out.coords.dim_map["distance"]

    def test_doctest_example(self, random_patch):
        """Ensure the doctest example works."""
        patch = random_patch
        my_coord = random_state.random(patch.coord_shapes["time"])
        out = patch.update_coords(my_coord=("time", my_coord)).set_dims(  # add my_coord
            time="my_coord"
        )  # set mycoord as dim (rather than time)
        assert "my_coord" in out.dims

    def test_metadata_can_set_dims(self, random_patch_with_lat_lon):
        """Naming a dimension reaches no sample, so metadata can do it too."""
        meta = random_patch_with_lat_lon.drop_data()
        out = meta.set_dims(distance="longitude")
        assert not isinstance(out, dc.Patch)
        assert "longitude" in out.dims


class TestHistory:
    """Specific tests for tracking history of Patches."""

    def test_history_is_tuple(self, random_patch):
        """The history attribute should be immutable. See #417."""
        assert isinstance(random_patch.attrs.history, tuple)

    def test_history_tuple_after_operation(self, random_patch):
        """Ensure the history tuple remains after a patch operation."""
        patch = random_patch.pass_filter(time=(..., 20))
        assert isinstance(patch.attrs.history, tuple)

        old_len = len(random_patch.attrs.history)
        new_len = len(patch.attrs.history)
        assert old_len == new_len - 1

    def test_history_not_too_long(self, random_patch):
        """Ensure a single history entry doesnt get too long."""
        patch = random_patch
        dist = patch.get_array("distance")
        patch_new_dist = patch.update_coords(distance=(dist + 12))
        # this should use the contracted array rep
        hist = patch_new_dist.attrs.history
        entry = hist[-1]
        array_part = entry.split("'[")[-1].split("]'")[0]
        assert len(array_part) < 100


class TestGetPatchName:
    """Tests for getting the name of a patch."""

    def test_simple_get_name(self, random_patch):
        """Happy path test."""
        name = random_patch.get_patch_name()
        assert isinstance(name, str)


class TestNumpyFuncs:
    """Tests for apply numpy directly to patches."""

    def test_reducer_function(self, random_patch):
        """Ensure numpy functions can return patches."""
        out = np.min(random_patch, axis=1)
        assert isinstance(out, dc.Patch)
        # The functions should behave the same as the methods.
        assert random_patch.min(dim=random_patch.dims[1]).equals(out)

    def test_accumulator(self, random_patch):
        """Ensure accumulator method works."""
        out = np.add.accumulate(random_patch, axis=0)
        assert isinstance(out, dc.Patch)

    def test_reduce(self, random_patch):
        """Ensure reduce also works."""
        out = np.multiply.reduce(random_patch, axis=0)
        assert isinstance(out, dc.Patch)

    def test_non_reducer(self, random_patch):
        """Ensure a non-reducing function also works."""
        out = np.cumsum(random_patch, axis=0)
        assert isinstance(out, dc.Patch)
        assert out.shape == random_patch.shape

    def test_patch_on_patch(self, random_patch):
        """Ensure two patches can be passed to numpy functions."""
        funcs = [np.add, np.subtract, np.multiply, np.divide]
        for func in funcs:
            out = func(random_patch, random_patch)
            assert isinstance(out, dc.Patch)

    def test_at_raises(self, random_patch):
        """Ensure unsupported ufuncs raise."""
        msg = "ufuncs"
        with pytest.raises(ParameterError, match=msg):
            np.multiply.at(random_patch, [1, 20], random_patch)

    def test_complete_reduction(self, random_patch):
        """Ensure a compete reduction works."""
        out = np.min(random_patch)
        assert isinstance(out, dc.Patch)
        assert out.size == 1
        assert out.ndim == random_patch.ndim

    def test_multiple_axes(self, random_patch):
        """Ensure multiple axes work."""
        out = np.min(random_patch, axis=(0, 1))
        assert isinstance(out, dc.Patch)

    @pytest.mark.parametrize("name", ("add", "subtract", "divide"))
    def test_some_binary_ufuncs(self, name, random_patch):
        """Ensure some binary ufuncs on the patch work."""
        func = getattr(random_patch, name)
        # Test ufunc against other patch.
        out = func(random_patch)
        assert isinstance(out, dc.Patch)
        # Test ufunc reduce
        time_ind = random_patch.get_axis("time")
        out = func.reduce("time")
        assert isinstance(out, dc.Patch)
        assert out.shape[time_ind] == 1
        # Test ufunc accumulate
        out = func.accumulate("time")
        assert isinstance(out, dc.Patch)


class TestApplyUfunc:
    """Tests for the apply_ufunc patch method."""

    def test_unary_ufunc(self, random_patch):
        """The patch should be the ufunc's only operand."""
        out = random_patch.apply_ufunc(np.abs)
        assert isinstance(out, dc.Patch)
        assert np.allclose(out.data, np.abs(random_patch.data))

    def test_binary_ufunc_patch(self, random_patch):
        """A second patch operand should follow the patch."""
        out = random_patch.apply_ufunc(np.add, random_patch)
        assert np.allclose(out.data, random_patch.data * 2)

    def test_binary_ufunc_scalar(self, random_patch):
        """A scalar operand should also follow the patch."""
        out = random_patch.apply_ufunc(np.multiply, 10)
        assert np.allclose(out.data, random_patch.data * 10)

    def test_binary_ufunc_not_reversed(self, random_patch):
        """The patch is the first operand, not the second."""
        out = random_patch.apply_ufunc(np.subtract, 1)
        assert np.allclose(out.data, random_patch.data - 1)

    def test_keywords(self, random_patch):
        """`dim` is consumed on the reduce path, other keywords reach the ufunc."""
        axis = random_patch.get_axis("time")
        reduced = random_patch.apply_ufunc(np.add.reduce, dim="time")
        assert reduced.shape[axis] == 1
        assert np.allclose(
            reduced.data, random_patch.data.sum(axis=axis, keepdims=True)
        )
        cast = random_patch.apply_ufunc(np.multiply, 2, dtype="float32")
        assert cast.data.dtype == np.float32

    def test_function_form(self, random_patch):
        """The function form should still work and agree with the method."""
        out = apply_ufunc(np.abs, random_patch)
        assert out.equals(random_patch.apply_ufunc(np.abs))

    def test_unbound_form(self, random_patch):
        """The method should also work unbound, called off the class."""
        out = dc.Patch.apply_ufunc(random_patch, np.abs)
        assert out.equals(random_patch.apply_ufunc(np.abs))


class TestStringCoordinatePatch:
    """Tests for patch APIs using string dimension coordinates."""

    def test_select_string_dimension(self, random_patch):
        """Patch.select should support exact-match string dimension filters."""
        labels = np.array([f"ch_{num}" for num in range(random_patch.shape[0])])
        patch = random_patch.update_coords(distance=labels)
        out = patch.select(distance="ch_2")
        assert np.array_equal(out.get_coord("distance").values, np.array(["ch_2"]))
        assert out.shape[0] == 1

    def test_sort_string_dimension(self, random_patch):
        """Patch.sort_coords should order string dimension coordinates."""
        labels = np.array(["delta", "alpha", "charlie", "bravo"])
        patch = random_patch.select(distance=slice(0, 4), samples=True).update_coords(
            distance=labels
        )
        out = patch.sort_coords("distance")
        assert np.array_equal(
            out.get_coord("distance").values,
            np.array(["alpha", "bravo", "charlie", "delta"]),
        )

    def test_select_string_dimension_with_wildcard(self, random_patch):
        """Patch.select should support wildcard string dimension filters."""
        labels = np.array(["ch_1", "ch_2", "ch_10", "xx_1"])
        patch = random_patch.select(distance=slice(0, 4), samples=True).update_coords(
            distance=labels
        )
        out = patch.select(distance="ch_?")
        assert np.array_equal(
            out.get_coord("distance").values, np.array(["ch_1", "ch_2"])
        )
        assert out.shape[0] == 2

    def test_select_string_dimension_with_regex(self, random_patch):
        """Patch.select should support compiled regex string filters."""
        labels = np.array(["ch_1", "ch_2", "ch_10", "xx_1"])
        patch = random_patch.select(distance=slice(0, 4), samples=True).update_coords(
            distance=labels
        )
        out = patch.select(distance=re.compile(r"^ch_\d+$"))
        assert np.array_equal(
            out.get_coord("distance").values,
            np.array(["ch_1", "ch_2", "ch_10"]),
        )
        assert out.shape[0] == 3


class TestArraySource:
    """Source metadata belongs to framework assembly, not patch equality."""

    @pytest.mark.parametrize("dataless", [False, True])
    def test_flat_source_summary(self, random_patch, dataless, tmp_path):
        """Flattening loaded or data-less patches exposes source fields and dtype."""
        patch = random_patch.drop_data() if dataless else random_patch
        patch = patch.new(
            source=ArraySource(
                path=str(tmp_path / "record.h5"),
                format="DASDAE",
                version="2",
                key="waveform",
            )
        )
        flat = patch.flat_dump(exclude={"tag"})
        assert flat["source_patch_key"] == "waveform"
        assert str(flat["source_path"]) == str(tmp_path / "record.h5")
        assert flat["source_format"] == "DASDAE"
        assert flat["dtype"] == str(patch.dtype)
        assert "tag" not in flat

    @pytest.mark.parametrize("loaded", [True, False])
    def test_new_keeps_source(self, random_patch, loaded):
        """Metadata updates and attaching data retain the logical source."""
        source = ArraySource(
            path="/example.h5", format="DASDAE", version="2", key="one"
        )
        patch = random_patch if loaded else random_patch.drop_data()
        patch = patch.new(source=source)
        assert patch.new(attrs=patch.attrs.update(tag="test"))._source == source
        attached = patch.to_patch(random_patch.data)
        assert attached._source == source
        np.testing.assert_array_equal(attached.data, random_patch.data)

    def test_source_does_not_change_equality(self, random_patch):
        """Identical measurements compare equal independently of their source."""
        other = random_patch.new(source=ArraySource(path="/elsewhere.h5"))
        assert other.equals(random_patch)
        assert random_patch._source is None

    def test_new_can_replace_source(self, random_patch):
        """A new I/O resource replaces the earlier source during assembly."""
        first = random_patch.new(source=ArraySource(path="/one.h5"))
        second = first.new(source=ArraySource(path="/two.h5"))
        assert second._source.path == "/two.h5"
        assert first._source.path == "/one.h5"

    def test_old_pickle_has_no_source(self, random_patch):
        """Patches saved before source metadata existed still expose no source."""
        del random_patch._source
        assert random_patch._source is None
        assert random_patch.new()._source is None


class TestAttrValuesEqual:
    """Attrs an unvalidated model still holds compare without raising."""

    def test_unequal_arrays(self):
        """An array reaches here through a pickle or `model_construct`."""
        from dascore.core.patch_meta import _attr_values_equal  # noqa: PLC0415

        assert not _attr_values_equal(np.arange(3), np.arange(4))
        assert _attr_values_equal(np.arange(3), np.arange(3))

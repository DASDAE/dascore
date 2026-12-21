"""
Tests for derived catalogs (plan-as-catalog) and coverage of their edges.
"""

from __future__ import annotations

import os
import pickle
import re
from contextlib import contextmanager

import h5py
import numpy as np
import pandas as pd
import pytest

import dascore as dc
from dascore.config import config_context
from dascore.exceptions import (
    InvalidFiberIOError,
    InvalidSpoolQueryError,
    MissingPatchError,
    ParameterError,
)
from dascore.io import core as io_core
from dascore.io._index.planned import (
    PLAN_SCHEME,
    PlanResolver,
    _aux_coord_info,
    _coord_record_from_row,
    _extrema,
    _group_extreme,
    _record_once,
    _stated_units,
    collapse_working_df,
    derived_catalog,
)
from dascore.units import m
from dascore.utils._chunk_plan import patch_local_adjusted_envelopes
from dascore.utils.chunk import ChunkPlan


@pytest.fixture(scope="module")
def patches():
    """Three contiguous example patches."""
    return list(dc.get_example_spool("random_das"))


class TestHelpers:
    """Unit coverage for the conversion helpers."""

    def test_coord_record_numpy_datetimes(self):
        """np.datetime64 envelope values build the same record."""
        lo = np.datetime64("2020-01-01", "ns")
        hi = np.datetime64("2020-01-02", "ns")
        row = {"time_min": lo, "time_max": hi, "time_step": np.timedelta64(1, "s")}
        record = _coord_record_from_row(row, "time")
        assert record is not None
        assert record.value_kind == "time"
        assert record.min_int == pd.Timestamp(lo).value

    def test_coord_record_without_values(self):
        """A null envelope is a coordinate only with a data_id."""
        row = {"rank_min": None, "rank_max": None}
        assert _coord_record_from_row(row, "rank") is None
        row["_rank_def_key"] = "sum:abc"
        assert _coord_record_from_row(row, "rank") is None
        row["_rank_def_key"] = "fp:" + "a" * 32
        record = _coord_record_from_row(row, "rank")
        assert record is not None
        assert record.data_id == "a" * 32
        assert record.min_float is None and record.length is None

    def test_coord_record_half_null_timedelta(self):
        """A one-sided timedelta envelope keeps NaT rather than raising."""
        row = {"time_min": pd.Timedelta(seconds=1), "time_max": pd.NaT}
        record = _coord_record_from_row(row, "time")
        assert record is not None
        assert record.min_int == pd.Timedelta(seconds=1).value
        assert pd.isnull(np.timedelta64(record.max_int, "ns"))

    def test_coord_record_zero_step_length(self):
        """A degenerate step leaves length unknown instead of raising."""
        row = {"time_min": 0.0, "time_max": 1.0, "time_step": 0.0}
        record = _coord_record_from_row(row, "time")
        assert record is not None
        assert record.length is None

    def test_coord_record_empty_units_dropped(self):
        """An empty-string units cell normalizes to None (a real step keeps length)."""
        row = {
            "distance_min": 0.0,
            "distance_max": 10.0,
            "distance_step": 1.0,
            "_distance_units": "",
        }
        record = _coord_record_from_row(row, "distance")
        assert record is not None
        assert record.units is None
        assert record.length == 11

    def test_plan_resolver_requires_output_id(self):
        """member_rows without output_id is a construction error."""
        with pytest.raises(ValueError, match="output_id"):
            PlanResolver(
                token="x",
                dim="time",
                member_rows=pd.DataFrame({"source_path": []}),
                loader=None,
                merge_kwargs={},
            )

    def test_derived_catalog_adds_patch_rows(self, patches):
        """
        source_rows without _patch_row get positional row numbers.

        An engine test (rule E) of `derived_catalog`, handed rows no spool makes.
        """
        spool = dc.spool(patches)
        rows = spool._df.drop(columns=["_patch_row"]).reset_index(drop=True)
        members = pd.DataFrame(
            {"output_id": [0], "_patch_row": [0], "_modified": [False]}
        )
        outputs = rows.iloc[:1].assign(output_id=0)
        plan = ChunkPlan(outputs, members, "time", None, {})
        catalog = derived_catalog(
            source_rows=rows,
            plan=plan,
            parent=spool._catalog,
            merge_kwargs={},
            mode="concat",
        )
        assert len(catalog) == 1


@pytest.mark.wasm_skip
class TestDerivedComposition:
    """Operation-order coverage over derived catalogs."""

    @pytest.mark.parametrize("dim", ["data_id", "origin_id"])
    def test_lineage_named_dimension(self, tmp_path, dim):
        """Coordinate trims must not become lineage attribute filters."""
        patch = dc.get_example_patch(shape=(20, 100)).rename_coords(distance=dim)
        path = tmp_path / "patch.h5"
        patch.io.write(path, "dasdae")
        actual = dc.spool(path).chunk(**{dim: 5})[0]
        expected = patch.select(**{dim: (0, 5)}, samples=True)
        assert actual.coords == expected.coords
        np.testing.assert_array_equal(actual.data, expected.data)

    @pytest.mark.parametrize("units", ["ft", "cm"])
    @pytest.mark.parametrize("other_first", [False, True])
    def test_chunk_files_with_different_units(self, tmp_path, units, other_first):
        """Read hints must use the source file's coordinate units."""
        # Leave a partial tail so the file extent is not a chunk boundary.
        patch = dc.get_example_patch(shape=(21, 100)).set_units(distance="m")
        shifted = patch.update_coords(
            time=patch.get_coord("time").values + np.timedelta64(1, "D")
        )
        converted = shifted.convert_units(distance=units)
        first, second = (converted, patch) if other_first else (patch, converted)
        first.io.write(tmp_path / "first.h5", "dasdae")
        spool = dc.spool(tmp_path).update(progress=None)
        try:
            # Index each file separately to exercise both choices of plan units.
            second.io.write(tmp_path / "second.h5", "dasdae")
            spool = spool.update(progress=None)
            actual = spool.chunk(distance=5 * m).sort("time")
            expected = dc.spool([patch, shifted]).chunk(distance=5 * m).sort("time")
            assert len(actual) == len(expected) == 8
            for index in range(len(expected)):
                loaded = actual[index].convert_units(distance="m")
                wanted = expected[index]
                assert loaded.shape == wanted.shape == (5, 100)
                np.testing.assert_allclose(
                    loaded.get_coord("distance").values,
                    wanted.get_coord("distance").values,
                )
                assert loaded.get_coord("time") == wanted.get_coord("time")
                np.testing.assert_array_equal(loaded.data, wanted.data)
        finally:
            spool.indexer.close()

    def test_collapse_with_value_residual(self, patches):
        """Chunk of a selected chunked spool re-plans from trimmed members."""
        t0 = patches[0].get_coord("time").min()
        t1 = patches[1].get_coord("time").max()
        chunked = dc.spool(patches).chunk(time=2)
        selected = chunked.select(time=(t0, t1))
        merged = selected.chunk(time=None)
        assert len(merged) >= 1
        out = merged[0]
        assert out.get_coord("time").min() >= t0

    def test_sort_by_attr_on_windowed_regex_view(self, patches):
        """Regex selection + window + attr sort compose through SQL."""
        tagged = [
            p.update_attrs(tag=f"t{num}", history=[]) for num, p in enumerate(patches)
        ]
        spool = dc.spool(tagged)
        view = spool.select(tag=re.compile("t[0-9]"))[1:]
        out = view.sort("tag")
        tags = [p.attrs["tag"] for p in out]
        assert tags == sorted(tags)

    def test_attr_membership_array(self, patches):
        """Attr membership with a numpy array of values selects rows."""
        tagged = [
            p.update_attrs(tag=f"t{num}", history=[]) for num, p in enumerate(patches)
        ]
        spool = dc.spool(tagged)
        out = spool.select(tag=np.array(["t0", "t2"]))
        assert len(out) == 2

    def test_sort_by_envelope_column_name(self, patches):
        """Sort accepts the explicit `{dim}_min` column form."""
        spool = dc.spool(list(reversed(patches)))
        out = spool.sort("time_min")
        assert out.get_contents()["time_min"].is_monotonic_increasing

    def test_concatenate_requires_one_kwarg(self, patches):
        """Concatenate validates its dimension keyword."""
        with pytest.raises(ParameterError, match="exactly one dimension"):
            dc.spool(patches).concatenate(time=None, distance=None)

    def test_union_view_of_live_spools_pickles_composite(self, patches):
        """A selected union pickles a membership-restricted composite."""
        t0 = patches[0].get_coord("time")
        combined = dc.spool(patches[:2]) + dc.spool(patches[2:])
        view = combined.select(time=(None, t0.max()))
        assert len(view) == 1
        loaded = pickle.loads(pickle.dumps(view))
        assert len(loaded) == 1
        assert isinstance(loaded[0], dc.Patch)

    def test_missing_live_patch_getitem(self, patches):
        """A missing registry entry surfaces as MissingPatchError, not
        out-of-bounds.

        Fault injection (rule B): a held patch never leaves its registry, so
        the registry is emptied.
        """
        spool = dc.spool(patches[:1])
        _ = spool.get_contents()  # realize rows
        spool._catalog.resolver._registry.clear()
        with pytest.raises(MissingPatchError, match="not available"):
            spool[0]

    def test_samples_negative_index_skips_envelope_adjust(self, patches):
        """Negative samples windows stay candidacy supersets (no crash)."""
        spool = dc.spool(patches[:1]).select(time=(0, -10), samples=True)
        merged = spool.chunk(time=None)
        assert len(merged) == 1

    def test_complete_overlap_merge(self):
        """Two identical-envelope patches merge by keeping the first."""
        patch = dc.get_example_patch()
        twin = patch.new()
        merged = dc.spool([patch, twin]).chunk(time=None)
        assert len(merged) == 1
        assert isinstance(merged[0], dc.Patch)


class TestRemainingEdges:
    """Direct coverage of defensive/rare branches."""

    def test_collapse_with_quantity_residual(self, patches):
        """A quantity-selected chunked view re-chunks without applying
        unit-bearing bounds to envelopes (they stay load residuals).
        """
        chunked = dc.spool(patches).chunk(time=2)
        selected = chunked.select(_coords={"distance": (0 * m, 10 * m)})
        merged = selected.chunk(time=None)
        assert len(merged) == 1
        coord = merged[0].get_coord("distance")
        assert float(coord.max()) <= 10

    def test_samples_adjust_skips_missing_columns(self):
        """Residuals naming absent envelope columns pass through."""
        df = pd.DataFrame({"time_min": [0.0], "time_max": [1.0]})
        residuals = (({"depth": (0, 5)}, True, False),)
        out = patch_local_adjusted_envelopes(df, residuals)
        assert out.equals(df)


@pytest.mark.wasm_skip
class TestAuxiliaryCoords:
    """Derived catalogs keep non-dimension coords (2026-07-18 F2)."""

    @pytest.mark.parametrize("held_first", [False, True])
    def test_envelopes_are_not_attrs(self, held_first):
        """An aux coord's envelope is no attr, beside outputs without it."""
        p = dc.get_example_patch()
        lat = np.arange(p.shape[p.get_axis("distance")], dtype=float)
        held = p.update_attrs(station="B").update_coords(lat=("distance", lat))
        patches = [held, p.update_attrs(station="A")]
        chunked = dc.spool(patches if held_first else patches[::-1]).chunk(time=2)
        envelope = [x for x in chunked.get_contents().columns if x.startswith("lat")]
        assert len(chunked) and len(envelope) == 4
        for name in envelope:
            with pytest.raises(InvalidSpoolQueryError, match="not an attribute"):
                chunked.select(_attrs={name: 0.0})

    @pytest.fixture()
    def sensor_spool(self):
        """Two contiguous patches carrying an aux coord on distance."""
        p = dc.get_example_patch()
        sensor = np.arange(p.shape[p.get_axis("distance")], dtype=float)
        p = p.update_coords(sensor=("distance", sensor))
        t = p.get_coord("time")
        p2 = p.update_coords(time_min=t.max() + t.step)
        return dc.spool([p, p2])

    @pytest.mark.parametrize("op", ["chunk", "concatenate"])
    def test_aux_coord_survives(self, sensor_spool, op):
        """Chunk and concat outputs keep describing the aux coord."""
        if op == "chunk":
            derived = sensor_spool.chunk(time=None, conflict="drop")
        else:
            derived = sensor_spool.concatenate(time=None)
        contents = derived.get_contents()
        assert "sensor_min" in contents.columns
        assert "sensor_max" in contents.columns
        # and it stays selectable
        out = derived.select(sensor=(10, 20))
        assert len(out) == 1
        coord = out[0].get_coord("sensor")
        assert coord.min() == 10.0
        assert coord.max() == 20.0

    def test_aux_identity_preserved_when_unchanged(self, sensor_spool):
        """
        Members sharing one def key off the planned dim keep identity.

        An engine test (rule E): a def key is the index's own record of a
        coordinate, which no public call shows.
        """
        derived = sensor_spool.chunk(time=None, conflict="drop")
        source_key = sensor_spool._catalog.to_df()["_sensor_def_key"].iloc[0]
        derived_key = derived._catalog.to_df()["_sensor_def_key"].iloc[0]
        assert derived_key == source_key
        assert str(derived_key).startswith("fp:")

    def test_aux_identity_dropped_when_riding_trimmed_dim(self, sensor_spool):
        """
        A residual trim on distance voids sensor's identity claim.

        An engine test (rule E), for the reason the test above gives.
        """
        d = sensor_spool[0].get_coord("distance")
        lo, hi = d.min() + 5 * d.step, d.min() + 50 * d.step
        selected = sensor_spool.select(distance=(lo, hi))
        derived = selected.chunk(time=None, conflict="drop")
        key = derived._catalog.to_df()["_sensor_def_key"].iloc[0]
        assert not str(key).startswith("fp:")
        # loading still yields the trimmed coord
        assert derived[0].get_coord("sensor").min() == 5.0

    @pytest.fixture()
    def lat_two_ways(self):
        """Patches with `lat` along distance, then along time (high at its ends)."""
        patch = dc.get_example_patch()
        distance, time = patch.shape
        along_distance = patch.update_coords(
            lat=("distance", np.linspace(0, 1, distance))
        )
        later = patch.get_coord("time").values + np.timedelta64(100, "s")
        along_time = patch.update_coords(time=later).update_coords(
            lat=("time", np.abs(np.linspace(-1, 1, time)))
        )
        return along_distance, along_time

    @pytest.mark.parametrize("method", ["select", "cut"])
    @pytest.mark.parametrize("first", [0, 1])
    def test_rider_dims_of_each_output(self, lat_two_ways, method, first):
        """
        An output states the dims `lat` rides in its own members, so a window
        over the time the `lat` range removed keeps nothing (#1720).
        """
        along_time = lat_two_ways[1]
        start = along_time.get_coord("time").min()
        window = (start + np.timedelta64(3, "s"), start + np.timedelta64(5, "s"))
        spool = dc.spool([lat_two_ways[first], lat_two_ways[1 - first]])
        view = spool.select(distance=np.array([[0, 300]])).select(lat=(0.6, 1.0))
        out = getattr(view, method)(time=np.array([window]))
        assert len(out) == 0 and list(out) == []
        # a window over samples the range kept loads them
        window = (start, start + np.timedelta64(1, "s"))
        (patch,) = getattr(view, method)(time=np.array([window]))
        expected = along_time.select(lat=(0.6, 1.0), time=window)
        assert patch.get_coord("time") == expected.get_coord("time")

    @pytest.mark.parametrize("method", ["chunk", "concatenate"])
    def test_rider_joined_along_the_plan_dim(self, method):
        """
        Where `lat` rides time in an output's members but distance in the
        first patch, the time-joined output is judged on time, so a window
        after a selection on `lat` finds its samples (#1720).
        """

        def make(times, along):
            lat = np.arange(10.0) if along == "time" else np.arange(3.0)
            coords = {"distance": np.arange(3.0), "time": times, "lat": (along, lat)}
            dims = ("distance", "time")
            return dc.Patch(data=np.zeros((3, 10)), coords=coords, dims=dims)

        patches = [
            make(np.arange(-100.0, -90), "distance"),
            make(np.arange(10.0), "time"),
            make(np.arange(10.0, 20), "time"),
        ]
        joined = getattr(dc.spool(patches).select(time=(5, 14)), method)(time=None)
        (patch,) = joined.select(lat=(0, 4)).select(time=np.array([[10, 13]]))
        assert patch.get_array("time").tolist() == [10, 11, 12, 13]

    @pytest.mark.parametrize("first", ["distance", "time"])
    def test_concatenated_rider_a_selection_trimmed(self, first):
        """
        A rider a selection on its dimension trimmed claims no joined step,
        whichever dims the first patch has it on.
        """

        def make(times, along):
            n = 10 if along == "time" else 3
            sensor = np.abs(np.linspace(-1, 1, n))
            coords = {
                "distance": np.arange(3.0),
                "time": times,
                "lat": (along, np.arange(float(n))),
                "sensor": (along, sensor),
            }
            dims = ("distance", "time")
            return dc.Patch(data=np.zeros((3, 10)), coords=coords, dims=dims)

        spool = dc.spool(
            [make(np.arange(-100.0, -90), first), make(np.arange(10.0), "time")]
        )
        later = spool.select(time=(0, None)).select(sensor=(0.5, 1))
        joined = later.concatenate(time=None)
        (patch,) = joined
        assert patch.get_coord("lat").step is None
        assert pd.isnull(joined.get_contents()["lat_step"].iloc[0])

    def test_string_aux_coord(self):
        """String-valued aux coords survive with a lexicographic envelope."""
        p = dc.get_example_patch()
        n = p.shape[p.get_axis("distance")]
        labels = np.array([f"s{i:03d}" for i in range(n)])
        p = p.update_coords(station=("distance", labels))
        derived = dc.spool([p]).chunk(time=None)
        contents = derived.get_contents()
        assert contents["station_min"].iloc[0] == "s000"
        assert contents["station_max"].iloc[0] == f"s{n - 1:03d}"
        assert "station" in derived[0].coords.coord_map


def _bounds(contents, spool, name):
    """Each row's advertised and each patch's loaded extent of a coordinate."""
    advertised = list(zip(contents[f"{name}_min"], contents[f"{name}_max"]))
    loaded = [(x.get_coord(name).min(), x.get_coord(name).max()) for x in spool]
    return advertised, loaded


def _assert_holds(advertised, loaded, tolerance=1e-5):
    """
    Each advertised range holds what loads, and no more than float rounding.

    A float range may pass the loaded one by the float exactness of the
    coordinate contract; anything else matches exactly.
    """
    assert len(advertised) == len(loaded)
    for (low, high), (first, last) in zip(advertised, loaded, strict=True):
        if np.asarray(first).dtype.kind != "f":
            assert (low, high) == (first, last)
            continue
        assert 0 <= first - low <= tolerance
        assert 0 <= high - last <= tolerance


@pytest.mark.wasm_skip
class TestWindowedRiders:
    """A window on one coordinate trims every coordinate on its dimension."""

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
        path = tmp_path_factory.mktemp("windowed_riders")
        dc.write(sensor_patch, path / "sensor.h5", "DASDAE")
        return dc.spool(path).update()

    @pytest.mark.parametrize(
        "derive",
        [
            lambda x: x.chunk(distance=50),
            lambda x: x.cut(distance=np.array([[10, 20], [50, 55]])),
            lambda x: x.select(distance=np.array([[10, 20], [50, 55]])),
            lambda x: x.select(sensor=np.array([[1020, 1040], [1100, 1110]])),
        ],
    )
    def test_contents_match_patches(self, sensor_spool, derive):
        """Each output advertises the samples it loads on the dimension."""
        out = derive(sensor_spool)
        contents = out.get_contents()
        for name in ("distance", "sensor"):
            _assert_holds(*_bounds(contents, out, name))

    def test_windowed_identity(self, sensor_spool):
        """
        A trimmed coordinate no longer claims its source's identity.

        An engine test (rule E): a def key is the index's own record of a
        coordinate, which no public call shows.
        """
        source = sensor_spool._catalog.to_df()
        out = sensor_spool.select(sensor=np.array([[1020, 1040]]))
        key = out._catalog.to_df()["_distance_def_key"].iloc[0]
        assert key != source["_distance_def_key"].iloc[0]
        out = sensor_spool.select(distance=np.array([[10, 20]]))
        assert pd.isnull(out._catalog.to_df()["_sensor_def_key"].iloc[0])

    def test_trimmed_source_states_unknown(self, sensor_spool):
        """A window over sources trimmed on its dimension states riders unknown."""
        out = sensor_spool.select(distance=(10.5, 200)).chunk(distance=50)
        assert out.get_contents()[["sensor_min", "sensor_max"]].isna().all(axis=None)
        _assert_holds(*_bounds(out.load_coords().get_contents(), out, "sensor"))

    def test_window_in_another_unit_keeps_superset(self, sensor_patch):
        """A window in a unit the source does not use keeps its envelopes."""
        feet = sensor_patch.update_coords(distance_min=1000).set_units(distance="ft")
        spool = dc.spool([sensor_patch, feet])
        # the feet part joins in metres, a unit its source does not use
        out = spool.cut(distance=np.array([[290, 320]]) * m, conflict="drop")
        advertised, loaded = _bounds(out.get_contents(), out, "sensor")
        assert advertised[1] == (1000.0, 1598.0)
        assert loaded[1] == (1000.0, 1098.0)
        _assert_holds(advertised[:1], loaded[:1])
        # a window cut converts into each source's own unit, so trims exactly
        out = spool.cut(distance=np.array([[310, 320]]) * m, conflict="drop")
        advertised, loaded = _bounds(out.get_contents(), out, "sensor")
        assert loaded == [(1036.0, 1098.0)]
        _assert_holds(advertised, loaded)

    @pytest.fixture(scope="class", params=["memory", "directory"])
    def halves(self, request, sensor_patch, tmp_path_factory):
        """The sensor patch split across distance, in memory and in files."""
        parts = [sensor_patch.select(distance=x) for x in ((0, 149), (150, 299))]
        if request.param == "memory":
            return dc.spool(parts)
        path = tmp_path_factory.mktemp("windowed_halves")
        for num, part in enumerate(parts):
            dc.write(part, path / f"half_{num}.h5", "DASDAE")
        return dc.spool(path).update()

    @pytest.mark.parametrize(
        "derive",
        [
            lambda x: x.cut(distance=np.array([[100, 200], [140, 145]])),
            lambda x: x.select(distance=np.array([[100, 200], [140, 145]])),
            lambda x: x.cut(
                dc.AnnotationSet(
                    pd.DataFrame({"distance": [100.0, 200.0]}),
                    dims=("distance", "time"),
                ),
                distance=(-10, 10),
            ),
        ],
    )
    def test_joined_contents_match_patches(self, halves, derive):
        """Windows joined across sources, or by annotation, advertise their loads."""
        out = derive(halves)
        contents = out.get_contents()
        for name in ("distance", "sensor"):
            _assert_holds(*_bounds(contents, out, name))


class TestRecordOnce:
    """Outputs stating one coordinate share the record built for it."""

    def test_same_cells_share_a_record(self):
        """A second row with the same cells reuses the first's record."""
        cache = {}
        row = {"distance_min": 10.0, "distance_max": 20.0, "distance_step": 1.0}
        first = _record_once(cache, row, "distance")
        assert _record_once(cache, dict(row), "distance") is first
        assert first == _coord_record_from_row(row, "distance")

    def test_negative_zero_is_its_own_cell(self):
        """-0.0 equals 0.0 but is keyed apart, as its bits differ."""
        cache = {}
        row = {"distance_min": 0.0, "distance_max": 20.0, "distance_step": 1.0}
        _record_once(cache, row, "distance")
        _record_once(cache, {**row, "distance_min": -0.0}, "distance")
        assert len(cache) == 2


class TestExtrema:
    """Whole-column envelope ends agree with each group reduced alone."""

    @pytest.mark.parametrize("how", ["min", "max"])
    def test_signed_zeros(self, how):
        """A group holding 0.0 and -0.0 keeps the zero its own reduction picks."""
        values = pd.Series([0.0, -0.0, 1.0, -0.0, 0.0])
        keys = pd.Series([1, 1, 2, 2, 2])
        out = _extrema(values, keys, how)
        alone = [_group_extreme(x, how) for _, x in values.groupby(keys)]
        assert [float(x).hex() for x in out] == [float(x).hex() for x in alone]


class TestAuxInfoEdges:
    """Edge branches of the aux-coord aggregation helpers."""

    def test_coord_record_missing_envelope_returns_none(self):
        """A row without envelope values yields no coord record."""
        assert _coord_record_from_row({}, "time") is None

    def test_absent_envelope_columns_skipped(self):
        """A mapped coord with no envelope columns contributes nothing."""
        members = pd.DataFrame(
            {"output_id": [0], "_patch_row": [1], "_modified": [False]}
        )
        sources = pd.DataFrame({"_patch_row": [1]})
        assert _aux_coord_info(sources, members, "time", {"ghost": "distance"}) == {}

    def test_all_null_group_skipped(self):
        """An output whose members carry no values for a coord is skipped."""
        members = pd.DataFrame(
            {"output_id": [0], "_patch_row": [1], "_modified": [False]}
        )
        sources = pd.DataFrame(
            {"_patch_row": [1], "sensor_min": [np.nan], "sensor_max": [np.nan]}
        )
        assert _aux_coord_info(sources, members, "time", {"sensor": "distance"}) == {}


class TestCollapseGuard:
    """collapse_working_df only applies to plan-backed catalogs."""

    def test_non_plan_catalog_returns_none(self):
        """
        A live catalog has no plan to collapse.

        An engine test (rule E) of `collapse_working_df`.
        """
        catalog = dc.spool([dc.get_example_patch()])._catalog
        assert collapse_working_df(catalog) is None

    def test_collapse_keeps_modified(self):
        """
        The flag says a member is a trim rather than a whole source.

        Losing it makes the next plan mark such a member "load whole",
        and the loader then reads the entire file it was a slice of. An
        engine test (rule E): the read it saves changes no output.
        """
        chunked = dc.spool(dc.get_example_patch()).chunk(time=2)
        collapsed = collapse_working_df(chunked._catalog)
        assert "_modified" in collapsed.columns
        assert collapsed["_modified"].all()


class TestRePlanKeepsTheTrim:
    """Re-planning a dimension must not load back what was trimmed off."""

    def test_nested_chunk_matches_a_direct_one(self):
        """
        Chunking twice gives what chunking once does, data included.

        The example patch spans 8 s, so `chunk(time=3)` keeps two full
        chunks and drops the 2 s remainder; the nested form used to
        report 4500 samples from a 2000 sample patch instead.
        """
        patch = dc.get_example_patch()
        direct = dc.spool(patch).chunk(time=3)
        nested = dc.spool(patch).chunk(time=2).chunk(time=3)
        assert len(nested) == len(direct)
        assert sum(x.shape[1] for x in nested) == sum(x.shape[1] for x in direct)
        for one, two in zip(direct, nested, strict=True):
            assert np.array_equal(one.data, two.data)
            assert np.array_equal(one.get_array("time"), two.get_array("time"))

    def test_a_re_chunked_selection_keeps_its_range(self):
        """
        The reported case: the second chunk ignored the selection.

        A member reloaded whole overlaps its neighbour, so the merge
        repeated the overlap and the coordinate stopped increasing.
        """
        patch = dc.get_example_patch().set_units(distance="m")
        coord = patch.get_coord("distance")
        span = float(coord.max() - coord.min() + coord.step)
        moved = patch.update_coords(distance=coord.values + span).set_units(
            distance="m"
        )
        chunked = dc.spool([patch, moved]).chunk(
            distance=200, conflict="keep_first", keep_partial=True
        )
        selected = chunked.select(distance=(250 * m, 450 * m))
        wanted = sum(x.shape[x.get_axis("distance")] for x in selected)
        merged = selected.chunk(distance=None, conflict="keep_first")
        values = np.asarray(merged[0].get_coord("distance").values)
        assert len(values) == wanted
        assert len(np.unique(values)) == len(values)

    def test_merging_chunks_of_one_patch_rebuilds_it(self):
        """Every piece is a trim, so none of them may load whole."""
        patch = dc.get_example_patch()
        merged = dc.spool(patch).chunk(distance=100).chunk(distance=None)
        assert len(merged) == 1
        assert merged[0].shape == patch.shape
        assert np.array_equal(merged[0].data, patch.data)


def _at(steps):
    """Return the time some steps of `TestWindowedReads`' grid from its start."""
    # Not whole milliseconds, so a window in them lies between samples.
    start, step = np.datetime64("2020-01-01", "ns"), 2_000_001
    return start + np.timedelta64(round(steps * step), "ns")


class TestWindowedReads:
    """
    A window of a chunked or concatenated spool reads only its own samples.

    Performance guards which count what is read: loading whole files gives
    the same patches, only slower. The patches are held to those of a spool
    of the same patches in memory, which are whole before they are cut.
    """

    @staticmethod
    def _part(node, number, dtype="float32", late=0, **attrs):
        """Return one of the four parts, of 50 samples, of a node's record."""
        # Odd parts are off the grid by a fraction of a step, so that joining
        # them to the others moves their labels.
        first = 50 * number + 0.2 * (number % 2) + late
        data = np.random.default_rng([node, number]).random((3, 50)) * 100
        patch = dc.Patch(
            data=data.astype(dtype),
            coords={
                "seed_id": np.array([f"UU.N{node}.01.HH{x}" for x in "ENZ"]),
                "time": dc.get_coord(
                    start=_at(first), step=_at(1) - _at(0), shape=(50,)
                ),
            },
            dims=("seed_id", "time"),
            attrs=attrs,
        )
        return patch.abs()

    @staticmethod
    def _in_files(patches, path):
        """Return the spool of a directory with a file for each patch."""
        for number, patch in enumerate(patches):
            patch.io.write(path / f"{number:02}.h5", "DASDAE")
        return dc.spool(path).update(progress=None)

    @staticmethod
    def _cube(spool):
        """Return the nodes joined in time and then to each other, in one patch."""
        # Sorted as nodes which start together are in no order of their own.
        return spool.chunk(time=None).sort("seed_id").concatenate(seed_id=None)

    @pytest.fixture(scope="class")
    def files(self, tmp_path_factory):
        """The records of three nodes, each in four files."""
        parts = [self._part(node, part) for node in range(3) for part in range(4)]
        return self._in_files(parts, tmp_path_factory.mktemp("windowed_reads"))

    @pytest.fixture()
    def reads(self, monkeypatch):
        """The size of every array read from a file, by either route."""
        sizes = []
        open_reader, hook = io_core._open_array_reader, io_core._paired_hook

        def counted(data):
            sizes.append(data.size)
            return data

        @contextmanager
        def opened(source):
            with open_reader(source) as load:
                yield lambda window: counted(load(window))

        def paired(fiber_io, name):
            found = hook(fiber_io, name)
            if name != "_prepare_read":
                return found

            def prepare(*args, **kwargs):
                patches, load = found(*args, **kwargs)
                return patches, lambda requests: map(counted, load(requests))

            return prepare

        monkeypatch.setattr(io_core, "_open_array_reader", opened)
        monkeypatch.setattr(io_core, "_paired_hook", paired)
        return sizes

    @staticmethod
    def _assert_same(out, expected, names=("history", "data_id", "origin_id")):
        """Assert two patches agree, in their dtypes and the attrs named too."""
        assert out == expected
        assert out.data.dtype == expected.data.dtype
        for name in names:
            assert getattr(out.attrs, name) == getattr(expected.attrs, name)

    def _assert_windowed(self, files, derive, reads, **kwargs):
        """Assert each patch derived reads what it holds, and is as in memory."""
        held = derive(dc.spool(list(files)))
        out = derive(files)
        assert len(out) == len(held) > 0
        for index, expected in enumerate(held):
            reads.clear()
            patch = out[index]
            assert sum(reads) == patch.data.size
            self._assert_same(patch, expected, **kwargs)

    @pytest.mark.parametrize(
        "derive",
        [
            lambda x: x.chunk(time=None).sort("seed_id"),
            lambda x: x.chunk(time=None).sort("seed_id").concatenate(seed_id=None),
            lambda x: x.concatenate(time=None).sort("seed_id"),
            lambda x: x.chunk(time=None).concatenate(time=None).sort("seed_id"),
            lambda x: TestWindowedReads._cube(x.chunk(time=None).fill_gaps("time")),
        ],
        ids=["chunk", "across", "along", "chunk-along", "filled"],
    )
    @pytest.mark.parametrize(
        "window",
        [(10, 20), (10.5, 20.4), (48, 103), (49.6, 50.3), (190, 400), (None, 3)],
        ids=["samples", "between", "seams", "seam", "past-end", "open"],
    )
    def test_select(self, files, reads, derive, window):
        """A range reads its samples, wherever the files and the joins lie."""
        time = tuple(x if x is None else _at(x) for x in window)
        self._assert_windowed(files, lambda x: derive(x).select(time=time), reads)

    @pytest.mark.parametrize(
        "cut",
        [
            lambda x: x.chunk(time=_at(20) - _at(0), keep_partial=True),
            lambda x: x.select(time=(45, -100), samples=True),
            lambda x: x.select(time=(0.01, -0.02), relative=True),
            lambda x: x.select(seed_id=(2, 4), samples=True),
            lambda x: x.select(time=np.array([[_at(5), _at(9)], [_at(95), _at(105)]])),
        ],
        ids=["chunk", "samples", "relative", "text-dim", "windows"],
    )
    def test_other_cuts(self, files, reads, cut):
        """Every other way to cut a joined patch reads what it keeps."""

        def derive(spool):
            return cut(self._cube(spool))

        self._assert_windowed(files, derive, reads)

    @pytest.mark.parametrize("backend", [None, "numpy"])
    def test_pickled(self, files, reads, backend):
        """A spool sent to another process still reads the window alone."""
        spool = files if backend is None else files.set_backend(backend)
        view = spool.chunk(time=None).select(time=(_at(10), _at(19)))
        out = pickle.loads(pickle.dumps(view))[0]
        assert sum(reads) == out.data.size == 30
        assert isinstance(out.data, np.ndarray)
        assert out.backend == spool[0].backend

    def test_lazy(self, files, reads):
        """A window of a lazy spool is read when it is loaded."""
        spool = files.set_backend("lazy").chunk(time=None)
        patch = spool.select(time=(_at(10), _at(19)))[0]
        assert not reads
        assert patch.load().data.size == sum(reads) == 30

    @pytest.fixture(scope="class")
    def late_files(self, tmp_path_factory):
        """Three nodes in four files each, each started late by its own fraction."""
        parts = [
            self._part(node, part, late=late)
            for node, late in enumerate((0.1, 0.4, 0.55))
            for part in range(4)
        ]
        return self._in_files(parts, tmp_path_factory.mktemp("late_nodes"))

    @staticmethod
    def _shared_cube(spool):
        """Return the nodes joined in time, put on one grid, then joined in one."""
        snapped = spool.chunk(time=None).snap_coords("time", shared=True)
        return snapped.sort("seed_id").concatenate(seed_id=None)

    @pytest.mark.parametrize("joined", [True, False])
    @pytest.mark.parametrize(
        "window", [(10, 20), (10.5, 20.4), (48, 103), (None, 3)], ids=str
    )
    def test_shared_snap(self, late_files, reads, window, joined):
        """A window of nodes put on one grid reads its samples alone."""
        time = tuple(x if x is None else _at(x) for x in window)

        def derive(spool):
            snapped = spool.snap_coords("time", shared=True)
            return (self._shared_cube(spool) if joined else snapped).select(time=time)

        self._assert_windowed(late_files, derive, reads)

    def test_shared_snap_lazy(self, late_files, reads):
        """So does one of lazy nodes, when it is loaded."""
        window = (_at(10.5), _at(20.5))
        (expected,) = self._shared_cube(late_files).select(time=window)
        reads.clear()
        (patch,) = self._shared_cube(late_files.set_backend("lazy")).select(time=window)
        assert not reads
        loaded = patch.load()
        assert loaded.data.size == sum(reads) == 90
        assert loaded == expected

    def test_shared_snap_planned_unopened(self, late_files, monkeypatch):
        """The index states the nodes' grids, so planning opens no file."""
        opened, init = [], h5py.File.__init__

        def counted(self, *args, **kwargs):
            opened.append(args)
            init(self, *args, **kwargs)

        monkeypatch.setattr(h5py.File, "__init__", counted)
        cube = self._shared_cube(dc.spool(late_files.spool_path))
        assert len(cube.get_contents()) == 1 and not opened
        assert cube[0].shape == (9, 200) and opened

    def test_members_in_other_units(self, tmp_path, reads):
        """A member converted to its neighbour's units needs no more read."""
        first = dc.get_example_patch().select(distance=(0, 40), samples=True)
        first = first.set_units(distance="m").update_coords(distance_min=0)
        second = first.update_coords(distance_min=40).convert_units(distance="cm")
        files = self._in_files([first, second], tmp_path)

        def derive(spool):
            return spool.chunk(distance=None).select(distance=(35, 45))

        # Each load of a converted member is given a data_id of its own.
        self._assert_windowed(files, derive, reads, names=("history", "origin_id"))

    @pytest.mark.parametrize(
        "second, join, labels, whole",
        [
            ({"dtype": "float64"}, "chunk", "number", False),
            ({"dtype": "int16"}, "chunk", "number", False),
            ({"dtype": "float64"}, "chunk", "text", True),
            ({"dtype": "float64"}, "concatenate", "number", True),
            ({"data_units": "mm/s"}, "chunk", "number", True),
        ],
        ids=str,
    )
    def test_members_which_differ(self, tmp_path, reads, second, join, labels, whole):
        """
        Members of different dtypes or units are read whole to be joined.

        Not those `chunk` merges from the index alone, which holds no text
        labels. No fallback is reported or refused, as the data are not lazy.
        """
        first = {"data_units": "m/s"} if "data_units" in second else {}
        parts = [self._part(0, 0, **first), self._part(0, 1, **second)]
        if labels == "number":
            parts = [x.update_coords(seed_id=np.arange(3)) for x in parts]
        files = self._in_files(parts, tmp_path)

        def derive(spool):
            joined = getattr(spool, join)(time=None, conflict="keep_first")
            return joined.select(time=(_at(45), _at(55)))[0]

        expected = derive(dc.spool(list(files)))
        reads.clear()
        with config_context(numpy_fallback="raise"):
            out = derive(files)
        assert sum(reads) == (300 if whole else out.data.size)
        # The index holds no history to give what is merged from it.
        names = ("history", "origin_id") if whole else ("origin_id",)
        self._assert_same(out, expected, names)

    def test_decoded_to_open(self, tmp_path, monkeypatch):
        """A pickle, decoded to learn what it holds, isn't decoded again."""
        loads, load = [], pickle.load
        parts = [self._part(0, number) for number in range(2)]

        def counted(stream):
            loads.append(stream)
            return load(stream)

        def derive(spool):
            return spool.chunk(time=None).select(time=(_at(10), _at(19)))[0]

        with config_context(allow_pickle_format=True):
            for number, patch in enumerate(parts):
                patch.io.write(tmp_path / f"{number}.pkl", "pickle")
            files = dc.spool(tmp_path).update(progress=None)
            expected = derive(dc.spool(list(files)))
            monkeypatch.setattr(pickle, "load", counted)
            out = derive(files)
        assert len(loads) == len(parts)
        self._assert_same(out, expected)

    def test_of_a_fill(self, files, reads):
        """A fill places its window's members itself, and loads each whole."""

        def derive(spool):
            filled = spool.chunk(time=None).fill_gaps("time").sort("seed_id")
            return filled.select(time=(_at(10), _at(19)))[0]

        expected = derive(dc.spool(list(files)))
        reads.clear()
        self._assert_same(derive(files), expected)
        assert sum(reads) == 150

    def test_beside_memory(self, files, tmp_path):
        """An output with a patch in memory joins it to the files' samples."""
        first, *others = files
        mixed = self._in_files(others, tmp_path) + dc.spool(first)
        out, expected = (
            self._cube(x).select(time=(_at(45), _at(55)))[0] for x in (mixed, files)
        )
        self._assert_same(out, expected)

    @pytest.mark.parametrize("error", [InvalidFiberIOError, OSError])
    def test_failed_read(self, files, monkeypatch, error):
        """
        A file which does not hold the array its row states is read as a patch.

        Any other error of a file which did not change is raised. Fault
        injection (rule B): the stat check stops any file the index would
        not still describe, so the reader's error is injected.
        """
        view = files.chunk(time=None).select(time=(_at(45), _at(55)))
        expected = view[0]

        def fail(window):
            raise error("not the array which was declared")

        @contextmanager
        def opened(source):
            yield fail

        monkeypatch.setattr(io_core, "_open_array_reader", opened)
        if error is InvalidFiberIOError:
            self._assert_same(view[0], expected)
        else:
            with pytest.raises(error, match="not the array"):
                view[0]

    @pytest.mark.parametrize(
        "cut",
        [
            lambda x: x.select(time=(_at(10), _at(19))),
            lambda x: x.chunk(time=_at(10) - _at(0)),
        ],
        ids=["select", "chunk"],
    )
    def test_file_replaced_before_it_is_read(self, tmp_path, monkeypatch, cut):
        """
        A new file's samples never come under the labels of the old one.

        Fault injection (rule B): nothing else replaces a file between the
        steps which describe it and read it.
        """
        files = self._in_files([self._part(1, 0), self._part(2, 0)], tmp_path)
        view = cut(self._cube(files))
        assert len(view)
        # Other sensors at the same times, whose array has the same shape.
        other = tmp_path / "other"
        self._part(0, 0).io.write(other, "DASDAE")
        # A coarse clock can give both files one time, and their sizes may be equal.
        os.utime(other, ns=(10**18, 10**18))
        open_reader = io_core._open_array_reader

        @contextmanager
        def opened(source):
            if other.exists():
                other.replace(tmp_path / "00.h5")
            with open_reader(source) as load:
                yield load

        monkeypatch.setattr(io_core, "_open_array_reader", opened)
        out = view[0]
        assert not other.exists()
        self._assert_same(out, cut(self._cube(files.update(progress=None)))[0])

    def test_filled_without_a_step(self, tmp_path):
        """
        A window above a fill still names the samples of its file it holds.

        An engine test (rule E): a fill reads a record with no step, so the
        source on the patch is the only thing a window of it could lose.
        """
        times = _at(0) + np.arange(50) ** 2 * (_at(1) - _at(0))
        uneven = self._part(0, 0).update_coords(seed_id=np.arange(3), time=times)
        files = self._in_files([uneven], tmp_path)
        filled = files.chunk(time=None).fill_gaps("time").cut(time=times[None, [0, -1]])
        out = filled.select(time=(3, 20), samples=True)[0]
        assert out._source.windows == ((0, 3), (3, 20))

    def test_snap_is_read_once(self, files, reads):
        """A snap needs all its data, so a window after one reads no more."""
        snapped = self._cube(files.chunk(time=None).snap_coords("time"))
        out = snapped.select(time=(_at(45), _at(55)))[0]
        assert out.data.size < sum(reads) <= 3 * 4 * 150


class TestStatedUnits:
    """Row values arrive from dataframes, so absence is NaN."""

    @pytest.mark.parametrize("value", [None, "", np.nan, pd.NaT, pd.NA])
    def test_absent_units_read_as_none(self, value):
        """NaN never equals itself, so it must not look like a mismatch."""
        assert _stated_units(value) is None

    def test_stated_units_pass_through(self):
        """A real spelling survives as a string."""
        assert _stated_units("ft") == "ft"


class TestMemberArraySource:
    """
    Tests for naming a member's stored array, and the gates before it.

    Engine tests (rule E): the resolver's gates, on rows changed in ways no
    index writes; through a spool only the route a merge takes shows them.
    """

    @pytest.fixture(scope="class")
    def file_spool(self, tmp_path_factory):
        """A directory spool of single-patch DASDAE files."""
        path = tmp_path_factory.mktemp("load_member_array")
        for num, patch in enumerate(dc.get_example_spool()):
            patch.io.write(path / f"patch_{num}.h5", "dasdae")
        return dc.spool(path).update()

    @pytest.fixture
    def resolver(self, file_spool):
        """The plan resolver of the chunked file spool."""
        return file_spool.chunk(time=None)._catalog.resolver

    @pytest.fixture
    def row(self, resolver):
        """One member row of the plan."""
        return resolver.member_rows.iloc[0].to_dict()

    def test_a_file_row_resolves(self, resolver, row):
        """A plain file row names its reader, so its array can be windowed."""
        assert resolver._array_read_info(row) is not None
        assert resolver._can_load_member_from_index(row)

    def test_digit_key_refuses(self, resolver, row):
        """A synthesized positional key only binds against a full read."""
        assert resolver._array_read_info(dict(row, source_patch_key="3")) is None

    def test_null_row_cells_refuse(self, resolver, row):
        """NaN cells (a left merge's misses) refuse like absent ones."""
        for column in ("source_path", "source_format", "source_version"):
            bad = dict(row, **{column: float("nan")})
            assert resolver._array_read_info(bad) is None

    def test_residuals_refuse(self, file_spool):
        """A residual selection re-trims patches; windows cannot compose."""
        sub = file_spool.select(time=(2, 100), samples=True).chunk(time=None)
        resolver = sub._catalog.resolver
        assert resolver.parent_residuals
        row = resolver.member_rows.iloc[0].to_dict()
        assert not resolver._can_load_member_from_index(row)

    def test_missing_version_refuses(self, resolver, row):
        """Without an exact version the reader cannot be resolved."""
        assert resolver._array_read_info(dict(row, source_version="")) is None

    def test_unknown_format_refuses(self, resolver, row):
        """An unknown format falls back rather than raising here."""
        row = dict(row, source_format="not_a_real_format", source_version="1")
        assert resolver._array_read_info(row) is None

    def test_plan_path_refuses(self, resolver, row):
        """A nested plan row loads through its own resolver."""
        row = dict(row, source_path=f"{PLAN_SCHEME}deadbeef/0")
        assert resolver._array_read_info(row) is None

    def test_memory_row_refuses(self):
        """An in-memory patch has no file to slice.

        The scheme gate is defense in depth: a memory row's "memory"
        format is unregistered, so a later gate would refuse it too.
        """
        resolver = dc.get_example_spool().chunk(time=None)._catalog.resolver
        row = resolver.member_rows.iloc[0].to_dict()
        row["source_version"] = "1"
        assert resolver._array_read_info(row) is None

    def test_non_file_loader_refuses(self, resolver, row, monkeypatch):
        """A loader with no file leg cannot resolve a path."""
        monkeypatch.setattr(resolver, "loader", object())
        assert resolver._array_read_info(row) is None

    def test_member_source_names_the_whole_array(self, resolver, row):
        """The source a member row names reads exactly the member's array."""
        expected = resolver._load_member(row).data
        source = resolver._member_array_source(row, expected.shape)
        assert source.shape == expected.shape
        assert np.dtype(source.dtype) == expected.dtype
        assert source.windows == tuple((0, x) for x in expected.shape)
        assert source.extent == expected.shape
        assert np.array_equal(source.load(), expected)

    def test_member_source_without_a_dtype_returns_none(self, resolver, row):
        """A row which does not say what the array is cannot name it."""
        shape = resolver._load_member(row).shape
        for value in ("", None, float("nan")):
            blank = dict(row, _dtype=value)
            assert resolver._member_array_source(blank, shape) is None

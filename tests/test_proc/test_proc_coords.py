"""Tests for coordinate processing methods."""

from __future__ import annotations

import re
import tracemalloc
import warnings

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

import dascore as dc
import dascore.proc.coords as coords_module
from dascore.compat import is_array
from dascore.core.coords import (
    BaseCoord,
    concat_coords,
    get_coord,
)
from dascore.exceptions import (
    CoordError,
    ParameterError,
    PatchBroadcastError,
    PatchCoordinateError,
    PatchError,
    TimeError,
    UnitError,
    UnknownCoordinateError,
)
from dascore.units import get_quantity, percent
from dascore.utils.gaps import GapTolerance
from dascore.utils.misc import suppress_warnings
from dascore.warnings import DASCoreWarning
from tests.conftest import segment_layout


class TestSortCoords:
    """Test sorting patches' coordinates."""

    def test_forward_sort(self, wacky_dim_patch):
        """Test sort both dims forward."""
        # default sort should just sort both dims.
        out = wacky_dim_patch.sort_coords()
        for name, coord in out.coords.coord_map.items():
            if name not in out.dims:
                continue
            assert coord.sorted

    def test_reverse_sort(self, wacky_dim_patch):
        """Test sort both dims backward."""
        out = wacky_dim_patch.sort_coords(reverse=True)
        for name, coord in out.coords.coord_map.items():
            if name not in out.dims:
                continue
            assert coord.reverse_sorted

    def test_data_sorted_correctly(self, wacky_dim_patch):
        """Simple test to ensure data were sorted correctly."""
        patch = wacky_dim_patch
        shape = patch.shape
        dims = patch.dims
        # get array that counts cols and rows
        array_list = np.meshgrid(
            np.arange(shape[0]), np.arange(shape[1]), indexing="ij"
        )
        assert all([x.shape == patch.shape for x in array_list])
        # iterate each array and manually test sorting of data matches expected.
        for dim, array, ind in zip(dims, array_list, (1, 0)):
            coord = patch.coords.coord_map[dim]
            arg_sort = np.argsort(coord.values)
            new = patch.update(data=array).sort_coords(dim)
            data_along_slice = np.take(new.data, 0, ind)
            assert np.all(np.equal(arg_sort, data_along_slice))

    def test_noop_sort_returns_self(self, random_patch):
        """Sorting already-sorted coords should return the same objects."""
        coords = random_patch.coords
        new_coords, array = coords.sort(array=random_patch.data)
        assert new_coords is coords
        assert array is random_patch.data
        assert random_patch.sort_coords() is random_patch


class TestSnapDims:
    """Tests for snapping dimensions."""

    def test_snap_monotonic(self, wacky_dim_patch):
        """Ensure we can snap a single monotonic coordinate."""
        out = wacky_dim_patch.snap_coords("time")
        coord = out.coords.coord_map["time"]
        assert coord.sorted
        assert coord.evenly_sampled

    def test_snap_array(self, wacky_dim_patch):
        """Ensure we can snap a non monotonic coordinate."""
        out = wacky_dim_patch.snap_coords("distance")
        coord = out.coords.coord_map["distance"]
        assert coord.sorted
        assert coord.evenly_sampled

    def test_snap_dims(self, wacky_dim_patch):
        """Ensure we can snap a non monotonic coordinate."""
        out = wacky_dim_patch.snap_coords()
        for dim in out.dims:
            coord = out.coords.coord_map[dim]
            assert coord.sorted
            assert coord.evenly_sampled

    def test_step_places_labels_on_its_grid(self):
        """step= moves each label to its nearest position; skips are segments."""
        coord = get_coord(data=np.array([0.0, 1.1, 1.9, 5.05, 6.0]))
        patch = _gapped_patch(coord, dim="x")
        out = patch.snap_coords("x", step=1.0).get_coord("x")
        assert [(len(x), x.step) for x in out.segments] == [(3, 1.0), (2, 1.0)]
        assert np.allclose(out.values, [0, 1, 2, 5, 6])

    def test_step_on_time_in_seconds(self, random_patch):
        """A time step may be given in seconds."""
        time = random_patch.get_coord("time")
        # labels a third of a step off the grid, which the step puts back
        jitter = np.where(np.arange(len(time)) % 2, time.step // 3, 0)
        off = random_patch.update_coords(time=get_coord(data=time.values + jitter))
        out = off.snap_coords("time", step=dc.to_float(time.step))
        snapped = out.get_coord("time")
        assert snapped == time and snapped.evenly_sampled
        assert snapped.step == time.step

    def test_step_collision_raises(self):
        """Two labels nearest one position of the grid cannot both sit there."""
        patch = _gapped_patch(get_coord(data=np.array([0.0, 0.9, 1.2])), dim="x")
        with pytest.raises(CoordError, match="one position"):
            patch.snap_coords("x", step=1.0)

    @pytest.mark.parametrize(
        "labels",
        [
            np.full(3, 3.0),
            np.full(3, np.datetime64("2020-01-01", "ns")),
            np.datetime64("2020-01-01", "ns") + np.array([0, 1, 1, 2], "m8[ns]"),
        ],
    )
    def test_labels_spanning_too_little_raise(self, labels):
        """Labels spanning no range, or under a tick a sample, cannot spread."""
        patch = _gapped_patch(get_coord(data=labels), dim="x")
        with pytest.raises(CoordError, match="spread"):
            patch.snap_coords("x")

    def test_tick_a_sample_spreads(self):
        """Times spanning one nanosecond a sample spread onto a 1 ns grid."""
        start = np.datetime64("2020-01-01", "ns")
        patch = _gapped_patch(
            get_coord(data=start + np.array([0, 1, 1, 3], "m8[ns]")), dim="x"
        )
        out = patch.snap_coords("x").get_coord("x")
        assert np.array_equal(out.values, start + np.arange(4).astype("m8[ns]"))

    def test_max_shift_raises(self):
        """A move larger than max_shift raises; a smaller one passes."""
        patch = _gapped_patch(get_coord(data=np.array([0.0, 1.3, 2.0])), dim="x")
        with pytest.raises(CoordError, match="max_shift"):
            patch.snap_coords("x", max_shift=0.2)
        assert patch.snap_coords("x", max_shift=0.5).get_coord("x").evenly_sampled

    def test_move_over_one_step_warns(self):
        """Spreading labels across a gap moves them over a step, which warns."""
        coord = get_coord(data=np.r_[np.arange(10.0), np.arange(20.0, 30.0)])
        patch = _gapped_patch(coord, dim="x")
        with pytest.warns(UserWarning, match="gap"):
            out = patch.snap_coords("x")
        assert out.get_coord("x").evenly_sampled

    @pytest.fixture(scope="class")
    def even_time_uneven_distance_patch(self):
        """A patch with an evenly sampled time and monotonic-uneven distance."""
        time = dc.to_datetime64(np.arange(20))
        distance = np.cumsum(np.arange(1, 11) ** 1.5)
        data = np.arange(len(time) * len(distance)).reshape(len(time), len(distance))
        patch = dc.Patch(
            data=data.astype(np.float64),
            coords={"time": time, "distance": distance},
            dims=("time", "distance"),
        )
        # sanity: time is even, distance is monotonic but not evenly sampled
        assert patch.coords.coord_map["time"].evenly_sampled
        assert not patch.coords.coord_map["distance"].evenly_sampled
        return patch

    def test_snap_already_even_returns_self(self, random_patch):
        """Snapping an already-even, sorted patch returns the same objects."""
        coords = random_patch.coords
        new_coords, array = coords.snap(array=random_patch.data)
        assert new_coords is coords
        assert array is random_patch.data
        assert random_patch.snap_coords() is random_patch
        assert random_patch.snap_coords("time", "distance") is random_patch

    def test_snap_changes_only_uneven_coord(self, even_time_uneven_distance_patch):
        """Only the coordinate that must change is replaced; others are reused."""
        patch = even_time_uneven_distance_patch
        out = patch.snap_coords()
        # distance was uneven, so it should now be evenly sampled
        assert out.coords.coord_map["distance"].evenly_sampled
        # time was already even; its coordinate object should be reused as-is
        assert out.coords.coord_map["time"] is patch.coords.coord_map["time"]
        # data is unchanged because nothing needed reordering
        assert np.array_equal(out.data, patch.data)

    def test_snap_reverse_sorted(self, even_time_uneven_distance_patch):
        """Reverse snapping sorts descending and reorders data accordingly."""
        patch = even_time_uneven_distance_patch
        out = patch.snap_coords("distance", reverse=True)
        coord = out.coords.coord_map["distance"]
        assert coord.reverse_sorted
        assert coord.evenly_sampled
        # data columns should be reversed relative to the ascending snap
        ascending = patch.snap_coords("distance")
        assert np.array_equal(out.data, ascending.data[:, ::-1])


class TestDropCoords:
    """Tests for dropping coordinates."""

    def test_drop_non_dim(self, random_patch_with_lat_lon):
        """Ensure non_dim coords can be dropped."""
        out = random_patch_with_lat_lon.drop_coords("latitude")
        assert "latitude" not in out.coords.coord_map

    def test_drop_dim_raises(self, random_patch):
        """Ensure a dimensional coordinate can be dropped."""
        msg = "Cannot drop dimensional coordinates"
        with pytest.raises(ParameterError, match=msg):
            random_patch.drop_coords("time")

    @pytest.mark.parametrize(
        "form", [["latitude"], ("latitude",), {"latitude"}, iter(["latitude"])]
    )
    def test_drop_sequence(self, random_patch_with_lat_lon, form):
        """A sequence of names should behave exactly like the bare name."""
        patch = random_patch_with_lat_lon
        out = patch.drop_coords(form)
        expected = patch.drop_coords("latitude")
        assert "latitude" not in out.coords.coord_map
        # Compared to the bare-name call so that dropping too much fails too.
        assert set(out.coords.coord_map) == set(expected.coords.coord_map)

    def test_drop_mixed_args(self, random_patch_with_lat_lon):
        """Names and sequences of names should be usable together."""
        patch = random_patch_with_lat_lon
        out = patch.drop_coords("latitude", ["longitude"])
        dropped = {"latitude", "longitude"}
        assert not dropped & set(out.coords.coord_map)
        # Everything else has to survive.
        assert set(out.coords.coord_map) == set(patch.coords.coord_map) - dropped

    def test_drop_dim_in_sequence_raises(self, random_patch):
        """A dimension inside a sequence should raise like a bare one."""
        msg = "Cannot drop dimensional coordinates"
        with pytest.raises(ParameterError, match=msg):
            random_patch.drop_coords(["time"])


class TestDropCoordsToAttrs:
    """Tests for moving single-valued coordinates into the attrs."""

    @pytest.fixture()
    def patch(self, random_patch):
        """A patch with constant, varying, null and private coordinates."""
        (size,) = random_patch.coord_shapes["distance"]
        varied = np.arange(size, dtype=np.float64)
        return random_patch.update_coords(
            quality=("distance", np.full(size, 2.0)),
            station=("distance", np.full(size, "A")),
            when=("distance", np.full(size, np.datetime64("2020-01-01"))),
            varied=("distance", varied),
            nothing=("distance", np.full(size, np.nan)),
            tag=("distance", np.full(size, "B")),
            update=("distance", np.full(size, 1)),
            patch_id=("distance", np.full(size, "C")),
            _window=("distance", np.ones(size)),
        )

    def test_sweep(self, patch):
        """Every qualifying coordinate, and only those, becomes an attr."""
        out = patch.drop_coords(to_attrs=True)
        moved = {"quality", "station", "when"}
        assert set(out.coords.coord_map) == set(patch.coords.coord_map) - moved
        assert out.dims == patch.dims
        assert np.shares_memory(out.data, patch.data)

    def test_values(self, patch):
        """Times stay numpy datetimes, other values become python scalars."""
        out = patch.drop_coords(to_attrs=True)
        assert type(out.attrs["quality"]) is float
        assert out.attrs["quality"] == 2.0
        assert out.attrs["station"] == "A"
        assert out.attrs["when"] == np.datetime64("2020-01-01")
        assert isinstance(out.attrs["when"], np.datetime64)
        assert out.attrs.tag == patch.attrs.tag

    def test_object_values(self, random_patch):
        """Object coords move; one holding a missing value is left alone."""
        (size,) = random_patch.coord_shapes["distance"]
        held = np.full(size, 2, dtype=object)
        gappy = held.copy()
        gappy[1] = pd.NA
        patch = random_patch.update_coords(
            held=("distance", held), gappy=("distance", gappy)
        )
        out = patch.drop_coords(to_attrs=True)
        assert out.attrs["held"] == 2
        assert "gappy" in out.coords.coord_map

    def test_existing_attr_kept(self, patch):
        """A coordinate sharing an existing attr's name is not moved."""
        patch = patch.update_attrs(quality=3)
        assert patch.drop_coords(to_attrs=True).attrs["quality"] == 3
        with pytest.raises(CoordError, match="reserve"):
            patch.drop_coords("quality", to_attrs=True)

    def test_reader_attrs_reserved(self, random_patch):
        """A field a reader's attrs declare is not overwritten."""

        class _Attrs(dc.PatchAttrs):
            gauge_length: float = 1.0

        (size,) = random_patch.coord_shapes["distance"]
        patch = random_patch.update(attrs=_Attrs(**random_patch.attrs.model_dump()))
        patch = patch.update_coords(gauge_length=("distance", np.full(size, "x")))
        out = patch.drop_coords(to_attrs=True)
        assert "gauge_length" in out.coords.coord_map

    def test_named(self, patch):
        """Named coordinates, bare or in sequences, are the only ones moved."""
        out = patch.drop_coords("quality", ["station"], to_attrs=True)
        assert {"quality", "station"}.isdisjoint(out.coords.coord_map)
        assert "when" in out.coords.coord_map
        assert out.attrs["station"] == "A"

    @pytest.mark.parametrize(
        "name",
        ["bob", "varied", "nothing", "tag", "update", "patch_id", "_window"],
    )
    def test_named_refused(self, patch, name):
        """Named coordinates which cannot be moved raise."""
        with pytest.raises(CoordError, match="Cannot move"):
            patch.drop_coords("quality", name, to_attrs=True)

    def test_dimension_refused(self, patch):
        """A dimension is never dropped, into the attrs or not."""
        with pytest.raises(ParameterError, match="dimensional coordinates"):
            patch.drop_coords("time", to_attrs=True)

    def test_noop(self, patch, random_patch):
        """Nothing to move, or an empty selection, returns the patch."""
        assert random_patch.drop_coords(to_attrs=True) is random_patch
        assert patch.drop_coords([], to_attrs=True) is patch

    def test_length_one_dim(self, patch):
        """A length-one dimension is never moved."""
        flat = patch.select(time=0, samples=True)
        assert flat.drop_coords(to_attrs=True).dims == patch.dims

    def test_empty_coord(self, patch):
        """An empty coordinate holds no value to move."""
        empty = patch.select(distance=(None, -1))
        assert "quality" in empty.drop_coords(to_attrs=True).coords.coord_map

    def test_metadata(self, patch):
        """The operation runs on metadata alone."""
        out = patch.drop_data().drop_coords("quality", to_attrs=True)
        assert out.attrs["quality"] == 2.0

    def test_squeeze_coords_removed(self, patch):
        """The unreleased squeeze_coords spelling is gone."""
        assert not hasattr(patch, "squeeze_coords")


class TestCoordsFromDf:
    """Tests for attaching coordinate(s) to a patch."""

    def get_line_func(self, df, x_col, y_col):
        """Get a function which predicts value of y based on x."""
        assert len(df) == 2
        x1, x2 = df[x_col].min(), df[x_col].max()
        y1, y2 = df[y_col].min(), df[y_col].max()
        slope = (y2 - y1) / (x2 - x1)
        intercept = y1 - x1 * slope

        def _func(x):
            return x * slope + intercept

        return _func

    @pytest.fixture()
    def coord_df(self, brady_hs_das_dts_coords, random_patch):
        """Get a coordinate dataframe that is compatible with random_patch."""
        dist_max = random_patch.coords.max("distance")
        df = (
            brady_hs_das_dts_coords.rename(columns={"Channel": "distance"})
            .sample(frac=1 / 5)
            .loc[lambda x: x["distance"] <= dist_max]
            .sort_values("distance")
            .reset_index(drop=True)
        )
        return df

    def test_interpolation_no_extrapolate(self, random_patch, coord_df):
        """Ensure interpolated values follow expected line without extrapolation."""
        # get a dataframe with only two points and interpolate.
        sub_df = coord_df.iloc[[0, -1]]
        out = random_patch.coords_from_df(sub_df, extrapolate=False)
        dist = out.coords.get_array("distance")
        for col in set(sub_df.columns[1:]) - set(out.dims):
            vals = out.coords.get_array(col)
            expected = self.get_line_func(sub_df, "distance", col)(dist)
            close = np.isclose(vals, expected)
            nan = np.isnan(vals)
            assert np.all(close | nan)

    def test_interpolation_with_extrapolate(self, random_patch, coord_df):
        """Ensure interpolated values follow expected line with extrapolation."""
        # get a dataframe with only two points and interpolate.
        sub_df = coord_df.iloc[[0, -1]]
        out = random_patch.coords_from_df(sub_df, extrapolate=True)
        dist = out.coords.get_array("distance")
        for col in set(sub_df.columns[1:]) - set(out.dims):
            vals = out.coords.get_array(col)
            expected = self.get_line_func(sub_df, "distance", col)(dist)
            assert np.allclose(vals, expected)

    def test_no_extrapolate(self, random_patch, coord_df):
        """Ensure when out of range, we use nans when extrapolate is False."""
        out = random_patch.coords_from_df(coord_df, extrapolate=False)
        coords = out.coords
        dist = coords.get_array("distance")
        df_dist = coord_df["distance"]
        # iterate each new coord and ensure out of bound values are NaN
        # but in bound are not.
        in_dist = (dist <= df_dist.max()) & (dist >= df_dist.min())
        for name in set(coord_df.columns) - set(random_patch.dims):
            vals = out.coords.get_array(name)
            assert np.all(np.isnan(vals[~in_dist]))
            assert np.all(~np.isnan(vals[in_dist]))

    def test_extrapolate(self, random_patch, coord_df):
        """Ensure we can extrapolate outside coordinate range."""
        out = random_patch.coords_from_df(coord_df, extrapolate=True)
        # All values should be filled in when extrapolating.
        for name in set(coord_df.columns) - set(random_patch.dims):
            vals = out.coords.get_array(name)
            assert np.all(~np.isnan(vals))

    def test_units(self, random_patch, coord_df):
        """Test passing in unit dictionary."""
        units = {x: "m" for x in coord_df.columns[1:]}
        out = random_patch.coords_from_df(coord_df, units=units, extrapolate=True)
        for char in "XYZ":
            coord = out.get_coord(char)
            assert coord.units == get_quantity("m")

    @pytest.fixture()
    def end_df(self, random_patch):
        """Anchors at the two ends of distance and nothing between."""
        dist = random_patch.coords.get_array("distance")
        df = pd.DataFrame({"distance": dist[[0, 1, -2, -1]]})
        df["x"] = [0.0, 1.0, 100.0, 101.0]
        return df

    def test_unsorted_table_matches_sorted(self, random_patch, end_df):
        """Row order of the table does not change the result."""
        expected = random_patch.coords_from_df(end_df).coords.get_array("x")
        out = random_patch.coords_from_df(end_df.iloc[[3, 1, 0, 2]])
        assert np.array_equal(out.coords.get_array("x"), expected, equal_nan=True)

    def test_numeric_string_anchors(self, random_patch):
        """Anchors given as strings order by value, not lexically."""
        df = pd.DataFrame({"distance": [2, 10, 100], "x": [0.0, 1.0, 2.0]})
        expected = random_patch.coords_from_df(df, max_gap=50)
        out = random_patch.coords_from_df(df.astype({"distance": str}), max_gap=50)
        assert np.array_equal(
            out.coords.get_array("x"), expected.coords.get_array("x"), equal_nan=True
        )

    def test_narrow_int_anchors_gap(self, random_patch):
        """Gaps between narrow integer anchors are measured without wrapping."""
        patch = random_patch.update_coords(distance=np.arange(-100, 200))
        df = pd.DataFrame({"distance": np.array([-100, 100], dtype=np.int8)})
        df["x"] = [0.0, 1.0]
        x = patch.coords_from_df(df, max_gap=50).coords.get_array("x")
        assert np.isnan(x[1])

    def test_duplicate_anchor_raises(self, random_patch, end_df):
        """Two rows for one anchor value are ambiguous."""
        df = pd.concat([end_df, end_df.iloc[[0]]])
        with pytest.raises(ParameterError, match="duplicate"):
            random_patch.coords_from_df(df)

    @pytest.mark.parametrize("extrapolate", [False, True])
    def test_max_gap(self, random_patch, end_df, extrapolate):
        """Channels between anchors further apart than max_gap are NaN."""
        dist = random_patch.coords.get_array("distance")
        step = dist[1] - dist[0]
        out = random_patch.coords_from_df(
            end_df, max_gap=2 * step, extrapolate=extrapolate
        )
        x = out.coords.get_array("x")
        assert np.array_equal(x[[0, 1, -2, -1]], end_df["x"].values)
        assert np.all(np.isnan(x[2:-2]))

    def test_max_gap_keeps_close_anchors(self, random_patch, coord_df):
        """A max_gap wider than every spacing changes nothing."""
        expected = random_patch.coords_from_df(coord_df)
        out = random_patch.coords_from_df(coord_df, max_gap=np.inf)
        for name in set(coord_df.columns) - set(random_patch.dims):
            assert np.array_equal(
                out.coords.get_array(name),
                expected.coords.get_array(name),
                equal_nan=True,
            )

    def test_no_dim_column_raises(self, random_patch, coord_df):
        """Ensure when no columns overlap with coords an error is raised."""
        bad_df = coord_df.drop(columns="distance")
        with pytest.raises(ParameterError, match="Exactly one column"):
            random_patch.coords_from_df(bad_df)

    def test_overwrite_raises(self, random_patch, coord_df):
        """Overwriting an existing coordinate raises, naming it."""
        patch = random_patch.coords_from_df(coord_df)
        name = next(x for x in coord_df.columns if x != "distance")
        with pytest.raises(ParameterError, match=name):
            patch.coords_from_df(coord_df)


class TestSelect:
    """Tests for selecting data from patch."""

    def _add_non_dim_coords(self, patch, coord_dict):
        """Helper to add non-dimensional coordinates to a patch."""
        new_coords = patch.coords.update(**coord_dict)
        return patch.new(coords=new_coords)

    def test_scalar_suggests_an_array(self, random_patch):
        """A single value points to the forms select accepts, which work."""
        match = r"np\.array\(\[value\]\).*Patch\.sel on a dimension.*boolean mask"
        with pytest.raises(ParameterError, match=match):
            random_patch.select(distance=10)
        value = random_patch.get_array("distance")[10]
        assert random_patch.select(distance=np.array([value])).shape[0] == 1

    def _assert_coord_unchanged(self, original_patch, selected_patch, coord_name):
        """Helper to assert a coordinate remains unchanged."""
        assert np.array_equal(
            original_patch.coords.get_array(coord_name),
            selected_patch.coords.get_array(coord_name),
        )

    def _assert_data_shape_unchanged(self, original_patch, selected_patch):
        """Helper to assert data shape remains unchanged."""
        assert selected_patch.data.shape == original_patch.data.shape
        assert np.array_equal(selected_patch.data, original_patch.data)

    def test_select_infinite_bound(self, random_patch):
        """An infinite bound is an open one, like ... or None."""
        coord = random_patch.get_coord("distance")
        middle = coord.values[len(coord) // 2]
        expected = random_patch.select(distance=(middle, ...))
        assert random_patch.select(distance=(middle, np.inf)).equals(expected)
        assert random_patch.select(distance=(-np.inf, ...)).equals(random_patch)
        # The infinite side must not swallow the finite one.
        assert expected.shape != random_patch.shape

    def test_select_by_distance(self, random_patch):
        """Ensure distance can be used to filter patch."""
        dmin, dmax = 100, 200
        pa = random_patch.select(distance=(dmin, dmax))
        assert pa.data.shape < random_patch.data.shape
        # the attrs should have updated as well
        assert pa.get_coord("distance").min() >= 100
        assert pa.get_coord("distance").max() <= 200

    def test_select_by_absolute_time(self, random_patch):
        """Ensure the data can be sub-selected using absolute time."""
        shape = random_patch.data.shape
        t1 = random_patch.get_coord("time").min() + np.timedelta64(1, "s")
        t2 = t1 + np.timedelta64(3, "s")

        pa1 = random_patch.select(time=(None, t1))
        assert pa1.get_coord("time").max() <= t1
        assert pa1.data.shape < shape

        pa2 = random_patch.select(time=(t1, None))
        assert pa2.get_coord("time").min() >= t1
        assert pa2.data.shape < shape

        tr3 = random_patch.select(time=(t1, t2))
        assert tr3.get_coord("time").min() >= t1
        assert tr3.get_coord("time").max() <= t2
        assert tr3.data.shape < shape

    def test_select_calendar_units(self):
        """Coordinates in years select by a datetime in nanoseconds and by a
        duration in months.
        """
        years = np.array(["2020", "2021", "2022"], dtype="M8[Y]")
        lags = np.arange(3).astype("m8[Y]")
        coords = {"time": years, "lag": lags}
        patch = dc.Patch(data=np.zeros((3, 3)), coords=coords, dims=tuple(coords))
        out = patch.select(
            time=(np.datetime64("2020-06-01", "ns"), None),
            lag=(np.timedelta64(12, "M"), None),
        )
        assert np.array_equal(out.get_array("time"), years[1:])
        assert np.array_equal(out.get_array("lag"), lags[1:])
        assert out.shape == (2, 2)

    def test_select_out_of_bounds_time(self, random_patch):
        """Selecting out of coordinate range should leave patch unchanged."""
        # this equates to a timestamp of 1 (eg 1 sec after 1970)
        pa1 = random_patch.select(time=(1, None))
        assert pa1 == random_patch
        # it should also work with proper datetimes.
        t1 = random_patch.get_coord("time").min() - dc.to_timedelta64(1)
        pa2 = random_patch.select(time=(t1, None))
        assert pa2 == random_patch

    def test_select_distance_leaves_time_attr_unchanged(self, random_patch):
        """Ensure selecting on distance doesn't change time."""
        dist = random_patch.coords.get_array("distance")
        dist_max, dist_mean = np.max(dist), np.mean(dist)
        out = random_patch.select(distance=(dist_mean, dist_max - 1))
        assert out.get_coord("time").max() == out.coords.max("time")

    def test_select_emptify_array(self, random_patch):
        """If select range excludes data range patch should be emptied."""
        out = random_patch.select(distance=(-100, -10))
        assert len(out.shape) == len(random_patch.shape)
        deleted_axis = random_patch.get_axis("distance")
        assert out.shape[deleted_axis] == 0
        assert np.size(out.data) == 0

    def test_select_relative_start_end(self, random_patch):
        """Ensure relative select works on start to end."""
        patch1 = random_patch.select(time=(1, -1), relative=True)
        t1 = random_patch.get_coord("time").min() + dc.to_timedelta64(1)
        t2 = random_patch.get_coord("time").max() - dc.to_timedelta64(1)
        patch2 = random_patch.select(time=(t1, t2))
        assert patch1 == patch2

    def test_select_relative_end_end(self, random_patch):
        """Ensure relative works for end to end."""
        patch1 = random_patch.select(time=(-3, -1), relative=True)
        t1 = random_patch.get_coord("time").max() - dc.to_timedelta64(1)
        t2 = random_patch.get_coord("time").max() - dc.to_timedelta64(3)
        patch2 = random_patch.select(time=(t1, t2))
        assert patch1 == patch2

    def test_select_relative_start_start(self, random_patch):
        """Ensure relative start ot start."""
        patch1 = random_patch.select(time=(1, 3), relative=True)
        t1 = random_patch.get_coord("time").min() + dc.to_timedelta64(1)
        t2 = random_patch.get_coord("time").min() + dc.to_timedelta64(3)
        patch2 = random_patch.select(time=(t1, t2))
        assert patch1 == patch2

    def test_select_relative_start_open(self, random_patch):
        """Ensure relative start to open end."""
        patch1 = random_patch.select(time=(1, None), relative=True)
        t1 = random_patch.get_coord("time").min() + dc.to_timedelta64(1)
        patch2 = random_patch.select(time=(t1, None))
        assert patch1 == patch2

    def test_select_relative_end_open(self, random_patch):
        """Ensure relative start to open end."""
        patch1 = random_patch.select(time=(-1, None), relative=True)
        t1 = random_patch.get_coord("time").max() - dc.to_timedelta64(1)
        patch2 = random_patch.select(time=(t1, None))
        assert patch1 == patch2

    def test_time_slice_samples(self, random_patch):
        """Ensure a simple time slice works."""
        pa1 = random_patch.select(time=(1, 5), samples=True)
        pa2 = random_patch.select(time=slice(1, 5), samples=True)
        assert pa1 == pa2

    def test_non_slice_samples(self, random_patch):
        """Ensure a non-slice doesnt change patch."""
        pa1 = random_patch.select(distance=(..., ...), samples=True)
        pa2 = random_patch.select(distance=(None, ...), samples=True)
        pa3 = random_patch.select(distance=slice(None, None), samples=True)
        pa4 = random_patch.select(distance=...)
        assert pa1 == pa2 == pa3 == pa4

    def test_select_history_outside_bounds(self, random_patch):
        """Selecting outside the bounds should do nothing to history."""
        patch = random_patch
        dt = dc.to_timedelta64(1)
        time_coord = patch.get_coord("time")
        distance_coord = patch.get_coord("distance")
        time = (time_coord.min() - dt, time_coord.max() + dt)
        dist = (
            distance_coord.min() - 1,
            distance_coord.max() + 1,
        )
        new = patch.select(time=time, distance=dist)
        # if no select performed everything should be identical.
        assert new.equals(patch, only_required_attrs=False)

    def test_patch_non_coord(self, random_patch):
        """Test select for a patch with a non coord."""
        new_shape = tuple([*random_patch.shape, 10])
        patch = random_patch.append_dims("face_angle").make_broadcastable_to(new_shape)
        face_angle = patch.get_coord("face_angle")
        new = patch.select(face_angle=(face_angle.min(), face_angle.max()))
        assert new == patch

    def test_select_nonexistent_coordinate_raises_error(self, random_patch):
        """
        Test that selecting on a non-existing coordinate
        raises PatchCoordinateError.
        """
        # Try to select on a coordinate that doesn't exist
        with pytest.raises(PatchCoordinateError, match="nonexistent_coord"):
            random_patch.select(nonexistent_coord=(0, 10))

    def test_select_multiple_nonexistent_coordinates_raises_error(self, random_patch):
        """
        Test that selecting on multiple non-existing coordinates raises
        PatchCoordinateError.
        """
        # Try to select on multiple coordinates that don't exist
        with pytest.raises(PatchCoordinateError, match=r"coord1.*coord2"):
            random_patch.select(bad_coord1=(0, 10), bad_coord2=(5, 15))

    def test_select_mix_valid_invalid_coordinates_raises_error(self, random_patch):
        """
        Test that mixing valid and invalid coordinates raises
        PatchCoordinateError.
        """
        # Try to select on a mix of valid and invalid coordinates
        with pytest.raises(PatchCoordinateError, match="invalid_coord"):
            random_patch.select(time=(0, 1), invalid_coord=(0, 10))

    def test_select_non_dim_coord_with_boolean_mask(self, random_patch):
        """Test selecting non-dimensional coordinates using boolean masks on Patch."""
        # Add a non-dimensional coordinate to the patch
        quality_values = np.random.RandomState(42).rand(10)
        patch_with_coord = self._add_non_dim_coords(
            random_patch, {"quality": (None, quality_values)}
        )

        # Create boolean mask and select
        mask = quality_values > 0.5
        selected_patch = patch_with_coord.select(quality=mask)

        # Only the non-dimensional coordinate should be affected
        expected_quality = quality_values[mask]
        assert np.array_equal(
            selected_patch.coords.get_array("quality"), expected_quality
        )

        # Patch data and dimensional coordinates should remain unchanged
        self._assert_data_shape_unchanged(patch_with_coord, selected_patch)
        self._assert_coord_unchanged(patch_with_coord, selected_patch, "time")
        self._assert_coord_unchanged(patch_with_coord, selected_patch, "distance")

    def test_select_non_dim_coord_with_array_indices(self, random_patch):
        """Test selecting non-dimensional coordinates using array indices on Patch."""
        # Add non-dimensional coordinates to the patch
        sensor_ids = np.arange(100, 115)  # 15 values
        temperature_data = np.random.RandomState(42).rand(15) * 100
        patch_with_coords = self._add_non_dim_coords(
            random_patch,
            {"sensor_ids": (None, sensor_ids), "temperature": (None, temperature_data)},
        )

        # Select subset using array indices
        selected_indices = np.array([2, 5, 8, 12])
        selected_patch = patch_with_coords.select(
            sensor_ids=selected_indices, samples=True
        )

        # Check that only the selected coordinate was affected
        expected_ids = sensor_ids[selected_indices]
        assert np.array_equal(
            selected_patch.coords.get_array("sensor_ids"), expected_ids
        )
        # Temperature should remain unchanged since we only selected sensor_ids
        self._assert_coord_unchanged(patch_with_coords, selected_patch, "temperature")

        # Patch data and dimensional coordinates should be unchanged
        self._assert_data_shape_unchanged(patch_with_coords, selected_patch)
        for dim in patch_with_coords.dims:
            self._assert_coord_unchanged(patch_with_coords, selected_patch, dim)

    def test_select_mixed_dim_and_non_dim_coords(self, random_patch):
        """
        Test selecting both dimensional and non-dimensional coordinates
        simultaneously.
        """
        # Add non-dimensional coordinate with numeric values
        station_ids = np.array([101, 102, 103, 104, 105])
        patch_with_coord = self._add_non_dim_coords(
            random_patch, {"station_ids": (None, station_ids)}
        )

        # Select on both dimensional and non-dimensional coordinates
        time_coord = patch_with_coord.coords.get_array("time")
        time_subset = time_coord[: len(time_coord) // 2]  # First half of time
        station_mask = np.array(
            [True, False, True, False, True]
        )  # Select 101, 103, 105

        selected_patch = patch_with_coord.select(
            time=time_subset, station_ids=station_mask
        )

        # Check both selections worked
        expected_stations = station_ids[station_mask]  # [101, 103, 105]
        assert np.array_equal(
            selected_patch.coords.get_array("station_ids"), expected_stations
        )
        assert np.array_equal(selected_patch.coords.get_array("time"), time_subset)

        # Check dimensional selection affected patch shape
        assert selected_patch.data.shape != patch_with_coord.data.shape
        assert len(selected_patch.coords.get_array("time")) == len(time_subset)

    def test_select_non_dim_coord_associated_with_dimension(self, random_patch):
        """
        Test selecting non-dimensional coordinates that are associated with a
        dimension.
        """
        # Add a non-dimensional coordinate associated with distance dimension
        distance_coord = random_patch.coords.get_array("distance")
        elevation_values = np.random.RandomState(42).rand(len(distance_coord)) * 1000
        patch_with_coord = self._add_non_dim_coords(
            random_patch, {"elevation": ("distance", elevation_values)}
        )

        # Select using boolean mask on the elevation coordinate
        elevation_subset = elevation_values > 500  # Select high elevations
        selected_patch = patch_with_coord.select(elevation=elevation_subset)

        # Both elevation and distance coordinates should be affected
        expected_elevation = elevation_values[elevation_subset]
        expected_distance = distance_coord[elevation_subset]
        assert np.array_equal(
            selected_patch.coords.get_array("elevation"), expected_elevation
        )
        assert np.array_equal(
            selected_patch.coords.get_array("distance"), expected_distance
        )

        # Patch data shape should change because distance dimension changed
        assert selected_patch.data.shape != patch_with_coord.data.shape
        distance_axis = patch_with_coord.get_axis("distance")
        assert selected_patch.data.shape[distance_axis] == np.sum(elevation_subset)

        # Time coordinate should remain unchanged
        self._assert_coord_unchanged(patch_with_coord, selected_patch, "time")

    def test_select_non_dim_coord_with_array_values(self, random_patch):
        """Test selecting non-dimensional coordinates using specific array values."""
        # Add coordinates with same length as distance dimension
        distance_coord = random_patch.coords.get_array("distance")
        sensor_ids = np.arange(1000, 1000 + len(distance_coord))
        fiber_quality = np.random.RandomState(42).rand(len(distance_coord))
        patch_with_coord = self._add_non_dim_coords(
            random_patch,
            {
                "sensor_ids": ("distance", sensor_ids),
                "fiber_quality": ("distance", fiber_quality),
            },
        )

        # Select specific sensor IDs by array values (select a subset)
        selected_ids = sensor_ids[10:15]  # Select 5 sensors
        selected_patch = patch_with_coord.select(sensor_ids=selected_ids)

        # All coordinates tied to distance should be affected
        expected_quality = fiber_quality[10:15]
        expected_distance = distance_coord[10:15]
        assert np.array_equal(
            selected_patch.coords.get_array("sensor_ids"), selected_ids
        )
        assert np.array_equal(
            selected_patch.coords.get_array("fiber_quality"), expected_quality
        )
        assert np.array_equal(
            selected_patch.coords.get_array("distance"), expected_distance
        )

        # Data shape should change along distance axis
        distance_axis = patch_with_coord.get_axis("distance")
        assert selected_patch.data.shape[distance_axis] == 5

    def test_select_coord_tied_to_time_dimension(self, random_patch):
        """Test selecting coordinates associated with time dimension."""
        # Add a coordinate tied to time (e.g., measurement quality over time)
        time_coord = random_patch.coords.get_array("time")
        quality_over_time = np.random.RandomState(42).rand(len(time_coord))
        patch_with_coord = self._add_non_dim_coords(
            random_patch, {"measurement_quality": ("time", quality_over_time)}
        )

        # Select time periods with high quality measurements
        high_quality_mask = quality_over_time > 0.7
        selected_patch = patch_with_coord.select(measurement_quality=high_quality_mask)

        # Both quality and time coordinates should be affected
        expected_quality = quality_over_time[high_quality_mask]
        expected_time = time_coord[high_quality_mask]
        assert np.array_equal(
            selected_patch.coords.get_array("measurement_quality"), expected_quality
        )
        assert np.array_equal(selected_patch.coords.get_array("time"), expected_time)

        # Data shape should change along time axis
        time_axis = patch_with_coord.get_axis("time")
        assert selected_patch.data.shape[time_axis] == np.sum(high_quality_mask)

        # Distance coordinate should remain unchanged
        self._assert_coord_unchanged(patch_with_coord, selected_patch, "distance")

    def test_select_single_numpy_int(self, random_patch):
        """Ensure a single numpy int behaves the same as a python int."""
        sub1 = random_patch.select(time=10, samples=True)
        sub2 = random_patch.select(time=np.int64(10), samples=True)
        assert sub1 == sub2

    def test_single_sample_retains_step(self, random_patch):
        """Single-sample select of an evenly sampled coord keeps step. See #567."""
        orig = random_patch.get_coord("time")
        sub_patch = random_patch.select(time=1, samples=1)
        time = sub_patch.get_coord("time")
        assert time.step is not None
        assert time.step == orig.step


class TestSelectFromMissingLabels:
    """A range counted from an end needs a label there."""

    @pytest.mark.parametrize("dtype", ("float64", "float32", "M8[ns]", "m8[s]"))
    @pytest.mark.parametrize("count", (1, 2, 3))
    def test_relative_range_of_missing_labels(self, dtype, count):
        """Without a label to count from, nothing lies in the range (#2089)."""
        kind = np.dtype(dtype).kind
        flag = np.array([1] + ["NaN" if kind == "f" else "NaT"] * count, dtype=dtype)
        one = 1 if kind == "f" else np.timedelta64(1, "s")
        coords = {"x": np.arange(count + 1), "flag": ("x", flag)}
        patch = dc.Patch(np.arange(count + 1), coords, ("x",))
        patch = patch.select(x=(1, None), samples=True)  # its label goes
        ranges = [(0 * one, one), (0 * one, None), (None, -one), (one, -one)]
        with suppress_warnings(RuntimeWarning):  # numpy's, of no label at all
            for limits in ranges:
                assert not patch.select(flag=limits, relative=True).data.size
            assert not patch.select(flag=(0 * percent, 50 * percent)).data.size
        assert patch.select(flag=(None, None), relative=True).data.size == count

    @pytest.mark.parametrize("dtype", ("M8[ns]", "m8[ns]"))
    def test_infinite_ends(self, dtype):
        """An infinite end is open among missing times, as among known ones."""
        flag = np.array([1, "NaT", "NaT"], "m8[s]").astype("m8[ns]").astype(dtype)
        coords = {"x": np.arange(3), "flag": ("x", flag)}
        patch = dc.Patch(np.arange(3), coords, ("x",)).select(x=(1, None), samples=True)
        out = patch.select(flag=(-np.inf, np.inf), relative=True)
        assert np.array_equal(out.data, [1, 2])

    def test_emptied_coord_keeps_units(self):
        """A coordinate left without samples is still in its units."""
        coord = get_coord(data=np.array([1.0, np.nan, np.nan]), units="m")[1:]
        with suppress_warnings(RuntimeWarning):
            out, _ = coord.select((0, 1), relative=True)
        assert not len(out) and out.units == coord.units

    def test_single_label_without_dimension(self):
        """An open range of a coordinate with no dimension keeps its label."""
        coord = get_coord(data=np.array(-5.0))
        assert coord.select((None, None))[0] == coord

    def test_wrong_ends_still_raise(self):
        """Missing labels don't hide an end which can't be one."""
        flag = np.array([1, "NaT", "NaT"], "M8[s]")
        coords = {"x": np.arange(3), "flag": ("x", flag)}
        patch = dc.Patch(np.arange(3), coords, ("x",)).select(x=(1, None), samples=True)
        mixed = (10 * percent, np.timedelta64(1, "s"))
        with suppress_warnings(RuntimeWarning):
            with pytest.raises(UnitError):
                patch.select(flag=(get_quantity("1 kg"), None), relative=True)
            with pytest.raises(TimeError):
                patch.select(flag=("junk", None), relative=True)
            with pytest.raises(ParameterError):
                patch.select(flag=mixed)

    @pytest.mark.parametrize("relative", (False, True))
    def test_an_end_per_label(self, relative):
        """An array as an end is compared label by label."""
        patch = dc.Patch(np.arange(3), {"flag": np.array([1.0, 4.0, 2.0])}, ("flag",))
        ends = np.array([0.0, 4.5, 0.0])  # from the least label, 1, if relative
        out = patch.select(flag=(ends, None), relative=relative)
        assert np.array_equal(out.data, [0, 2])


class TestSelectInfiniteEnds:
    """An infinite end is open on the side it points to, empty on the other."""

    @pytest.fixture(params=("f8", "i8", "M8[ns]", "M8[s]", "m8[ns]", "m8[s]"))
    def dtype(self, request):
        """Numbers, dates and durations, which answer alike."""
        return request.param

    @pytest.fixture(
        params=(
            [1, 2, 3, 4],
            [1, 2, 4, 7],
            [4, 3, 2, 1],
            [7, 4, 2, 1],
            [1, 4, 2, 7],
            [3],
        )
    )
    def patch(self, request, dtype):
        """A patch along even, uneven, falling, unsorted labels or one."""
        labels = np.array(request.param).astype(dtype)
        return dc.Patch(np.arange(len(labels)), {"time": labels}, ("time",))

    @pytest.mark.parametrize("relative", (False, True))
    def test_each_side(self, patch, relative):
        """Patch and spool keep all samples or none, whatever the labels."""
        inf = np.inf
        everything = [(-inf, inf), (-inf, None), (None, inf)]
        nothing = [(inf, None), (None, -inf), (inf, inf), (-inf, -inf)]
        for limits in everything:
            out = patch.select(time=limits, relative=relative)
            assert np.array_equal(out.data, patch.data)
            (loaded,) = dc.spool(patch).select(time=limits, relative=relative)
            assert np.array_equal(loaded.data, patch.data)
        for limits in nothing:
            assert not patch.select(time=limits, relative=relative).data.size
            view = dc.spool(patch).select(time=limits, relative=relative)
            assert not sum(x.data.size for x in view)
            # an absolute range is settled before anything is loaded
            assert relative or not len(view)
            assert not sum(x.data.size for x in view.chunk(time=None))

    def test_beside_a_finite_end(self, patch):
        """The other end still trims, and absolute ends may come reversed."""
        labels = patch.get_array("time")
        middle = np.sort(labels)[len(labels) // 2]
        above, below = patch.data[labels >= middle], patch.data[labels <= middle]
        zero_d = (np.array(np.inf), np.array(middle))
        for limits in ((middle, np.inf), (np.inf, middle), zero_d):
            assert np.array_equal(patch.select(time=limits).data, above)
        for limits in ((-np.inf, middle), (middle, -np.inf)):
            assert np.array_equal(patch.select(time=limits).data, below)

    def test_reversed(self, patch):
        """Reversed infinite ends are swapped if absolute, crossed if relative."""
        limits = (np.inf, -np.inf)
        assert np.array_equal(patch.select(time=limits).data, patch.data)
        assert not patch.select(time=limits, relative=True).data.size

    @pytest.mark.parametrize("dtype", ("M8[ns]", "m8[ns]"), indirect=True)
    def test_quantities(self, patch):
        """An infinity in seconds or percent is one, too."""
        for infinity in (get_quantity("inf s"), np.inf * percent):
            assert np.array_equal(patch.select(time=(-infinity, None)).data, patch.data)
            assert not patch.select(time=(infinity, None)).data.size

    def test_two_dimensions(self, dtype):
        """The index is a mask along a coordinate of two dimensions."""
        coord = get_coord(data=np.array([[1, 4], [2, 7]]).astype(dtype))
        _, index = coord.select((np.inf, None))
        assert index.shape == coord.shape and not index.any()

    @pytest.mark.parametrize("dtype", ("M8[ns]", "m8[ns]"), indirect=True)
    def test_wrong_end_raises(self, patch):
        """An infinite end hides no wrong one."""
        with pytest.raises(UnitError):
            patch.select(time=(get_quantity("inf kg"), None))
        with pytest.raises((TimeError, ValueError)):  # numpy's, along dates
            patch.select(time=(np.inf, "junk"))


class TestSelectOnOneDimension:
    """Tests for selecting on several coordinates of one dimension."""

    near = np.arange(300) < 100
    good = np.arange(300) % 10 >= 5

    @pytest.fixture()
    def patch(self, random_patch):
        """A patch with three more coordinates along distance."""
        rating = np.arange(300) % 10
        return random_patch.update_coords(
            a_rating=("distance", rating),  # comes before distance in the alphabet
            rating=("distance", rating),
            place=("distance", np.where(self.near, "tunnel", "field")),
        )

    @pytest.mark.parametrize(
        "query",
        (
            {"distance": (0, 99), "rating": (5, None)},
            {"distance": near, "rating": (5, None)},
            {"distance": (0, 99), "rating": good},
            {"distance": near, "rating": good},
            {"distance": (0, 99), "a_rating": good},
            {"distance": near, "a_rating": good},
            {"place": "tun*", "rating": good},
            {"distance": near, "place": "tunnel", "rating": good},
        ),
    )
    def test_samples_kept_by_all_remain(self, patch, query):
        """Each value is read on the patch as given, whatever the names are."""
        out = patch.select(**query)
        assert out.equals(patch.select(distance=self.near & self.good))
        assert np.array_equal(out.data, patch.data[self.near & self.good])

    def test_nothing_left_for_the_mask(self, patch):
        """A mask after a range that keeps nothing leaves nothing."""
        out = patch.select(distance=(1_000, None), rating=self.good)
        assert out.shape == (0, patch.shape[1])

    def test_patch_from_file(self, patch, tmp_path):
        """A patch whose data are not read yet selects the same samples."""
        path = tmp_path / "patch.h5"
        patch.io.write(path, "dasdae")
        out = dc.spool(path)[0].select(distance=(0, 99), rating=self.good)
        assert np.array_equal(out.data, patch.data[self.near & self.good])

    @pytest.mark.parametrize(
        "bounds", ((50 * percent, None), slice(None, 50 * percent))
    )
    def test_percentages_are_refused(self, patch, bounds):
        """They are read on what is left of a coordinate, as relative values are."""
        with pytest.raises(CoordError, match="share a dimension"):
            patch.select(distance=bounds, a_rating=self.good)

    def test_percentages_on_another_dimension(self, patch):
        """Two coordinates of time do not matter to a percentage on distance."""
        time = patch.get_array("time")
        patch = patch.update_coords(count=("time", np.arange(len(time))))
        half = {"distance": (50 * percent, None)}
        out = patch.select(**half, time=(time[10], None), count=(None, 19))
        assert out.equals(patch.select(**half).select(time=(time[10], time[19])))

    @pytest.mark.parametrize("mask", (good[:-1], good[:100], good[None]))
    @pytest.mark.parametrize("others", ({}, {"distance": (0, 99)}))
    def test_mask_of_another_length(self, patch, mask, others):
        """The error names the coordinate, the mask's shape and the right one."""
        match = f"'rating'.*{re.escape(str(mask.shape))}.*{re.escape('(300,)')}"
        with pytest.raises(IndexError, match=match):
            patch.select(rating=mask, **others)


class TestUnselect:
    """Keeping what a selection would have removed."""

    @pytest.mark.parametrize("name", ["Select", "Unselect"])
    def test_pattern_items_change_ids(self, name, monkeypatch):
        """Reading listed patterns changed results, so it changed their ids."""
        coords = {"channel": list("AXCYBZ")}
        patch = dc.Patch(data=np.arange(6), coords=coords, dims=("channel",))
        method = getattr(patch.pin_id(), name.lower())
        now = method(channel=["A", "C", "B*"]).attrs.data_id
        monkeypatch.setattr(getattr(coords_module, name), "__version__", "1.0")
        assert method(channel=["A", "C", "B*"]).attrs.data_id != now

    def test_complements_select(self, random_patch):
        """Together the two account for every sample, and share none."""
        selector = (50, 200)
        kept = random_patch.select(distance=selector).get_array("distance")
        dropped = random_patch.unselect(distance=selector).get_array("distance")
        whole = random_patch.get_array("distance")
        assert not set(kept) & set(dropped)
        assert sorted([*kept, *dropped]) == sorted(whole)

    @pytest.mark.parametrize("every", [3, 300])  # past max_index_runs, and not
    def test_segments_as_select_leaves_them(self, random_patch, every):
        """Removing samples gives the coordinate a select of the rest gives."""
        size = len(random_patch.get_coord("time"))
        dropped = np.arange(5, size - 5, every)
        kept = np.setdiff1d(np.arange(size), dropped)
        with suppress_warnings(DASCoreWarning):  # one list past the limit
            out = random_patch.unselect(time=dropped, samples=True)
            want = random_patch.select(time=kept, samples=True)
        coord, other = out.get_coord("time"), want.get_coord("time")
        assert coord == other and segment_layout(coord) == segment_layout(other)
        assert (coord.runs_count == 1) == (every == 3)

    def test_interior_range_leaves_a_hole(self, random_patch):
        """
        The property which makes a range complement wrong for a spool.

        A patch can have samples removed from its middle; a spool would
        have to cut every patch into the pieces on either side.
        """
        out = random_patch.unselect(distance=(50, 200))
        values = out.get_array("distance")
        assert not ((values >= 50) & (values <= 200)).any()
        assert values.min() < 50 < 200 < values.max()

    @pytest.mark.parametrize("step", [None, (1, 1024), (1, 3000)])
    def test_hole_keeps_step(self, random_patch, step):
        """The removed interior samples leave two segments on the step."""
        coord = random_patch.get_coord("time")
        if step is not None:
            coord = get_coord(start=coord.min(), step=step, shape=coord.shape)
        patch = random_patch.update_coords(time=coord)
        out = patch.unselect(time=(coord[10], coord[19])).get_coord("time")
        assert out.runs_count == 2 and out.step is None
        assert [x.step_exact for x in out.segments] == [coord.step_exact] * 2
        assert len(out.get_discontinuities("gaps")) == 1

    def test_second_hole_keeps_step(self, random_patch):
        """Unselecting a segmented coordinate again keeps each segment's step."""
        once = random_patch.unselect(time=(10, 20), samples=True)
        twice = once.unselect(time=(40, 50), samples=True)
        coord = twice.get_coord("time")
        step = random_patch.get_coord("time").step
        assert coord.runs_count == 3 and {x.step for x in coord.segments} == {step}

    def test_no_op_keeps_metadata(self, random_patch):
        """An unselect removing nothing leaves the patch as it was."""
        out = random_patch.unselect(
            time=(None, random_patch.get_coord("time").min() - 1)
        )
        assert out is random_patch or out.get_metadata() is random_patch.get_metadata()

    def test_hole_in_samples_keeps_step(self, random_patch):
        """A sample range removed from the middle keeps the step too."""
        coord = random_patch.get_coord("time")
        out = random_patch.unselect(time=(10, 20), samples=True)
        new = out.get_coord("time")
        assert [(len(x), x.step) for x in new.segments] == [
            (10, coord.step),
            (len(coord) - 20, coord.step),
        ]
        assert np.array_equal(out.data, np.delete(random_patch.data, range(10, 20), 1))

    def test_edge_stays_one_grid(self, random_patch):
        """Removing a leading range of a fractional-rate grid keeps it exact."""
        time = random_patch.get_coord("time")
        coord = get_coord(start=time.min(), step=(1, 1024), shape=time.shape)
        patch = random_patch.update_coords(time=coord)
        out = patch.unselect(time=(..., coord[9])).get_coord("time")
        assert out == coord[10:]

    def test_data_follows_the_coordinate(self, random_patch):
        """The rows removed are the rows the selection would have kept."""
        axis = random_patch.dims.index("distance")
        values = random_patch.get_array("distance")
        out = random_patch.unselect(distance=(50, 200))
        wanted = random_patch.data.take(
            np.flatnonzero(~((values >= 50) & (values <= 200))), axis=axis
        )
        assert np.array_equal(out.data, wanted)

    def test_samples(self, random_patch):
        """A sample range is complemented in samples too."""
        out = random_patch.unselect(distance=(..., 10), samples=True)
        whole = random_patch.get_array("distance")
        assert np.array_equal(out.get_array("distance"), whole[10:])

    def test_relative(self, random_patch):
        """Relative selectors mean what they mean in select."""
        kept = random_patch.select(time=(1, None), relative=True)
        dropped = random_patch.unselect(time=(1, None), relative=True)
        assert len(kept.get_array("time")) + len(dropped.get_array("time")) == len(
            random_patch.get_array("time")
        )

    def test_unselecting_everything_empties_the_dimension(self, random_patch):
        """Removing the whole span is legal, and says so with a shape."""
        coord = random_patch.get_coord("distance")
        out = random_patch.unselect(distance=(coord.min(), coord.max()))
        assert out.shape[random_patch.dims.index("distance")] == 0

    def test_each_named_coordinate_is_complemented(self, random_patch):
        """
        Two names remove two ranges rather than the one intersection.

        The complement of a block is a frame around it, which no array
        can hold, so unselect removes the part which is expressible.
        """
        time = random_patch.get_array("time")
        window = (time[0], time[4])
        out = random_patch.unselect(distance=(50, 60), time=window)
        assert len(out.get_array("distance")) == len(
            random_patch.get_array("distance")
        ) - len(random_patch.select(distance=(50, 60)).get_array("distance"))
        assert len(out.get_array("time")) == len(time) - 5

    def test_unknown_coordinate_raises(self, random_patch):
        """A misspelled name is the error it is in select."""
        with pytest.raises(PatchCoordinateError, match="not found in patch"):
            random_patch.unselect(not_a_coord=(1, 2))

    def test_a_multidimensional_coordinate_raises(self, random_patch):
        """
        A range of one names no samples of a single dimension to drop.

        Its complement is a shape spanning both, which is the same reason
        two coordinates cannot be complemented jointly.
        """
        size = random_patch.shape
        grid = np.arange(size[0] * size[1]).reshape(size)
        patch = random_patch.update_coords(quality=(("distance", "time"), grid))
        with pytest.raises(PatchCoordinateError, match="spans"):
            patch.unselect(quality=(0, 10))

    def test_non_dimensional_coordinate(self, random_patch):
        """A coordinate along a dimension trims that dimension."""
        size = random_patch.coord_shapes["distance"][0]
        patch = random_patch.update_coords(quality=("distance", np.arange(size)))
        out = patch.unselect(quality=(0, 9))
        assert len(out.get_array("quality")) == size - 10


class TestUnknownCoordinate:
    """Every patch selector refuses an unknown name the same way."""

    @pytest.mark.parametrize("method", ["select", "unselect", "order", "sel", "isel"])
    def test_raises_unknown_coordinate_error(self, random_patch, method):
        """The error is both a coordinate and a parameter error."""
        with pytest.raises(UnknownCoordinateError) as info:
            getattr(random_patch, method)(bob=(1, 2))
        assert isinstance(info.value, ParameterError)


class TestOrder:
    """Tests for ordering Patches."""

    def test_simple_ordering(self, random_patch):
        """Ensure order changes to specify on patch."""
        dist = random_patch.get_array("distance")
        new_dist = dist[1:5][::-1]
        new = random_patch.order(distance=new_dist)
        assert np.all(new.get_array("distance") == new_dist)

    def test_duplicate_data(self, random_patch):
        """Duplicate the data along time dimension."""
        out = random_patch.order(time=[0, 0, 0], samples=True)
        assert isinstance(out, dc.Patch)

    def test_copy(self, random_patch):
        """Ensure copy creates a copy of the data array."""
        out = random_patch.order(time=[1, 2, 3], samples=True, copy=True)
        assert isinstance(out.data, np.ndarray)

    def test_missing_values_raise(self, random_patch):
        """Values the coordinate does not hold raise."""
        dist = random_patch.get_array("distance")
        with pytest.raises(CoordError, match="does not hold"):
            random_patch.order(distance=[dist[2], -1000.0, dist[1]])

    def test_missing_samples_raise(self, random_patch):
        """Positions past the end raise."""
        size = random_patch.coord_shapes["time"][0]
        with pytest.raises(CoordError, match="does not hold"):
            random_patch.order(time=[0, size], samples=True)

    def test_last_sample_is_held(self, random_patch):
        """Position -1 is held, so ordering by it works."""
        out = random_patch.order(time=[0, -1], samples=True)
        assert out.coord_shapes["time"] == (2,)


class TestAppendDims:
    """Tests for appending dummy dimensions to data array."""

    def test_no_dims_unchanged_patch(self, random_patch):
        """Ensure no kwargs yields equal patches."""
        out = random_patch.append_dims()
        assert out == random_patch

    def test_flat_dimension(self, random_patch):
        """Ensure a flat dimension only expands dimensionality."""
        out = random_patch.append_dims(new=[1])
        assert len(out.shape) == (len(random_patch.shape) + 1)
        # New dim should show up at the end.
        assert out.dims[-1] == "new"
        coord = out.coords.get_array("new")
        assert np.all(coord == np.array([1]))
        # The flatten data should remain the same.
        assert np.allclose(out.data.flatten(), random_patch.data.flatten())

    def test_non_coordinate_dim(self, random_patch):
        """Ensure we can add non dimensional coordinates."""
        out = random_patch.append_dims(new=2)
        assert "new" in out.dims
        assert out.size == random_patch.size * 2
        assert out.shape[-1] == 2

    def test_expand_dims(self, random_patch):
        """Ensure dimensions can be expanded."""
        out = random_patch.append_dims(new=[1, 2])
        assert len(out.shape) == (len(random_patch.shape) + 1)
        # New dim should show up at the end.
        assert out.dims[-1] == "new"
        coord = out.coords.get_array("new")
        assert np.all(coord == np.array([1, 2]))

    def test_expand_multiple_dims(self, random_patch):
        """Ensure several dimensions can be expanded."""
        small_patch = random_patch.select(
            time=(1, 4),
            distance=(1, 6),
            samples=True,
        )
        out = small_patch.append_dims(new=[1, 2], old=[1, 2])
        assert len(out.shape) == (len(random_patch.shape) + 2)
        # New dim should show up at the end, in order.
        assert out.dims[-2:] == ("new", "old")

    def test_append_with_args(self, random_patch):
        """Ensure we can append with just the name of the dim."""
        out = random_patch.append_dims("new", "dim")
        assert list(out.dims) == [*list(random_patch.dims), "new", "dim"]

    def test_append_with_args_and_kwargs(self, random_patch):
        """Ensure we can use both kwargs and args."""
        out = random_patch.append_dims("new", new2=2)
        assert list(out.dims) == [*list(random_patch.dims), "new", "new2"]


class TestSqueeze:
    """Tests for squeeze."""

    @pytest.fixture(scope="class")
    def flat_patch(self):
        """Create a patch with a degenerate dimension."""
        data = np.atleast_2d(np.arange(10))
        coords = {"time": np.arange(10), "distance": np.array([1])}
        dims = ("distance", "time")
        out = dc.Patch(data=data, dims=dims, coords=coords)
        assert 1 in out.shape
        return out

    def test_remove_dimension(self, flat_patch):
        """Tests for removing degenerate dimensions."""
        out = flat_patch.squeeze("distance")
        assert "distance" not in out.dims
        assert len(out.data.shape) == 1, "data should be 1d"

    def test_tutorial_example(self, random_patch):
        """Ensure the tutorial snippet works."""
        patch = random_patch.select(distance=0, samples=True)
        squeezed = patch.squeeze()
        assert len(squeezed.dims) < len(patch.dims)

    def test_non_zero_length_raises(self, flat_patch):
        """Ensure squeezing a non-flat dim raises helpful error."""
        msg = "because it has non-zero length"
        with pytest.raises(CoordError, match=msg):
            flat_patch.squeeze(dim="time")

    def test_coord_summary(self, flat_patch):
        """Ensure the coordinate summary doesn't contain squeezed dim."""
        patch = flat_patch.squeeze()
        attrs = patch.attrs
        coords = attrs.get("coords", None)
        if coords:
            assert set(coords) == set(patch.coords.coord_map)

    def test_noop_squeeze_returns_self(self, random_patch):
        """Squeeze on a patch with no length-1 dims returns the same patch."""
        assert 1 not in random_patch.shape
        assert random_patch.squeeze() is random_patch

    def test_noop_coord_squeeze_returns_self(self, random_patch):
        """CoordManager squeeze with no length-1 dims returns self."""
        coords = random_patch.coords
        assert coords.squeeze() is coords

    @pytest.mark.parametrize("dim", [None, ("distance", "time")])
    def test_squeeze_all_dimensions_raises(self, random_patch, dim):
        """Squeeze should not create an unsupported scalar patch."""
        patch = random_patch.select(distance=0, time=0, samples=True)
        msg = "at least one dimension"
        with pytest.raises(ParameterError, match=msg):
            patch.squeeze(dim)


class TestGetCoord:
    """Tests for the get_coord convenience function."""

    def test_returns_coord(self, random_patch):
        """Return a coordinate."""
        for dim in random_patch.dims:
            coord = random_patch.get_coord(dim)
            assert isinstance(coord, BaseCoord)

    def test_require_sorted(self, wacky_dim_patch):
        """Test required sorted raises if coord isn't sorted."""
        msg = "is not sorted"
        with pytest.raises(CoordError, match=msg):
            wacky_dim_patch.get_coord("distance", require_sorted=True)
        # but this should work
        coord = wacky_dim_patch.get_coord("time", require_sorted=True)
        assert isinstance(coord, BaseCoord)

    def test_non_existent_coord_raises(self, random_patch):
        """Ensure requesting non-existent coordinates raises CoordError."""
        msg = "not found in Patch"
        with pytest.raises(CoordError, match=msg):
            random_patch.get_coord("fire_house")

    def test_require_evenly_sampled(self, wacky_dim_patch):
        """Test required evenly sampled raises if coord isn't."""
        msg = "is not evenly sampled"
        with pytest.raises(CoordError, match=msg):
            wacky_dim_patch.get_coord("distance", require_evenly_sampled=True)
        with pytest.raises(CoordError, match=msg):
            wacky_dim_patch.get_coord("time", require_evenly_sampled=True)


class TestMakeBroadcastable:
    """Tests for making patches broadcastable to different shapes."""

    def test_broadcast_non_coords(self, random_patch):
        """Ensure non-coords of length 1 can broadcast."""
        collapsed_patch = random_patch.sum()
        shape = (2, 2)
        patch = collapsed_patch.make_broadcastable_to(shape)
        assert patch.shape == shape

    def test_raises_real_coord(self, random_patch):
        """If the dimension has values, it shouldn't be broadcastable."""
        patch = random_patch.select(time=1, distance=2, samples=True)
        # The shape is broadcastable, but the coords exist so it cant
        # broadcast.
        shape = (1, 2)
        msg = "Cannot broadcast non-empty coord"
        with pytest.raises(PatchBroadcastError, match=msg):
            patch.make_broadcastable_to(shape)

    def test_incompatible_shapes(self, random_patch):
        """Incompatible shapes should raise."""
        patch = random_patch.select(time=1, samples=True)
        shape = (12, 12)
        msg = "objects cannot be broadcast to a single shape"
        with pytest.raises(ValueError, match=msg):
            patch.make_broadcastable_to(shape)

    def test_broadcastable_to_current_shape(self, random_patch):
        """Making broadcastable to current shape should do nothing."""
        patch = random_patch
        out = patch.make_broadcastable_to(patch.shape)
        assert out == patch


class TestGetArray:
    """Tests for getting data/coordinate array."""

    def test_patch_data(self, random_patch):
        """Ensure no arguments returns patch data."""
        out = random_patch.get_array()
        assert out is random_patch.data

    def test_patch_coord_array(self, random_patch):
        """Ensure we can also get arrays from coordinates."""
        for dim in random_patch.dims:
            array = random_patch.get_array(dim)
            assert is_array(array)


class TestAddDistanceTo:
    """Tests for adding distance from a point to coords."""

    @pytest.fixture(scope="class")
    def shot_series(self):
        """Get the shot series."""
        shot = pd.Series({"x": 1000, "y": 42, "z": 15})
        return shot

    def test_coord(self, random_patch_with_xyz, shot_series):
        """Ensure coords have been added."""
        out = random_patch_with_xyz.add_distance_to(shot_series)
        assert "origin_distance" in out.coords.coord_map
        for name in shot_series.index:
            assert f"origin_{name}" in out.coords.coord_map

    def test_bad_name_raises(self, random_patch_with_xyz):
        """Ensure a PatchError is raised when index are not coords."""
        ser = pd.Series({"x": 1000, "y": 42, "q": 15})
        msg = "not patch coordinates"
        with pytest.raises(PatchError, match=msg):
            random_patch_with_xyz.add_distance_to(ser)

    def test_bad_association_raises(self, random_patch_with_xyz):
        """Ensure a PatchError is raised if coords don't share a dimension."""
        ser = pd.Series({"x": 1000, "y": 42, "time": 15})
        msg = "must be associated with the same dimension"
        with pytest.raises(PatchError, match=msg):
            random_patch_with_xyz.add_distance_to(ser)

    def test_sorting(self, random_patch_with_xyz, shot_series):
        """Ensure sorting can be done on the new patch."""
        out = random_patch_with_xyz.add_distance_to(shot_series)
        sorted_patch = out.sort_coords("origin_distance")
        coord = sorted_patch.get_array("origin_distance")
        assert np.all(np.sort(coord) == coord)


class TestGetAxis:
    """Tests for helper function to get get axis of dimension."""

    def test_index_comparable(self, random_patch):
        """Ensure get_axis is the same as patch.dims.index."""
        for dim in random_patch.dims:
            axis = random_patch.get_axis(dim)
            assert axis == random_patch.dims.index(dim)

    def test_raises(self, random_patch):
        """
        Ensure a nice error message is raised when asking for non-existent dim.
        """
        match = "has no dimension"
        with pytest.raises(CoordError, match=match):
            random_patch.get_axis(dim="money")


class TestTranspose:
    """Tests for transposing patches."""

    @pytest.fixture(scope="class")
    def patch_5d(self):
        """Create a 5D patch for testing transpose permutations."""
        shape = (3, 4, 5, 6, 7)
        dims = ("time", "distance", "x", "y", "z")
        data = np.arange(np.prod(shape)).reshape(shape)
        coords = {
            "time": np.arange(shape[0]),
            "distance": np.arange(shape[1]),
            "x": np.arange(shape[2]),
            "y": np.arange(shape[3]),
            "z": np.arange(shape[4]),
        }
        patch = dc.Patch(data=data, dims=dims, coords=coords)
        return patch

    def test_transpose_invalid_dimension_raises_parameter_error(self, random_patch):
        """Ensure transposing with invalid dimension raises clear ParameterError."""
        msg = "not_a_dim.*not found in Patch dimensions"
        with pytest.raises(ParameterError, match=msg):
            random_patch.transpose("time", "not_a_dim")

    def test_transpose_multiple_invalid_dimensions_raises(self, random_patch):
        """Ensure multiple invalid dimensions are reported."""
        msg = r"bad_dim1.*bad_dim2.*not found in Patch dimensions"
        with pytest.raises(ParameterError, match=msg):
            random_patch.transpose("bad_dim1", "bad_dim2")

    def test_transpose_valid_dimensions_works(self, random_patch):
        """Ensure transpose works with valid dimensions."""
        dims = random_patch.dims[::-1]
        # Transpose to reverse dimension order
        out = random_patch.transpose(*dims)
        # Should reverse the dimensions and shape
        assert out.dims == dims
        assert out.shape == (random_patch.shape[1], random_patch.shape[0])

    def test_transpose_no_args(self, random_patch):
        """Ensure transposing rotates dimensions."""
        pa = random_patch.transpose()
        assert pa.dims != random_patch.dims
        assert pa.dims == random_patch.dims[::-1]

    def test_transpose_5d_complete_reversal(self, patch_5d):
        """Test complete reversal of all dimensions."""
        out = patch_5d.transpose("z", "y", "x", "distance", "time")
        assert out.dims == ("z", "y", "x", "distance", "time")
        assert out.shape == (7, 6, 5, 4, 3)

    def test_transpose_5d_move_first_to_last(self, patch_5d):
        """Test moving first dimension to last."""
        out = patch_5d.transpose("distance", "x", "y", "z", "time")
        assert out.dims == ("distance", "x", "y", "z", "time")
        assert out.shape == (4, 5, 6, 7, 3)

    def test_transpose_5d_swap_adjacent(self, patch_5d):
        """Test swapping adjacent dimensions."""
        out = patch_5d.transpose("distance", "time", "x", "y", "z")
        assert out.dims == ("distance", "time", "x", "y", "z")
        assert out.shape == (4, 3, 5, 6, 7)

    def test_transpose_5d_arbitrary_permutation(self, patch_5d):
        """Test arbitrary permutation of dimensions."""
        out = patch_5d.transpose("y", "time", "z", "x", "distance")
        assert out.dims == ("y", "time", "z", "x", "distance")
        assert out.shape == (6, 3, 7, 5, 4)

    def test_transpose_5d_with_ellipsis(self, patch_5d):
        """Test using ellipsis to move last dimension to first."""
        out = patch_5d.transpose("z", ...)
        assert out.dims[0] == "z"
        assert out.shape[0] == 7
        # Remaining dims should be in original order
        assert out.dims == ("z", "time", "distance", "x", "y")

    def test_transpose_5d_data_integrity(self, patch_5d):
        """Test that transpose preserves data values."""
        out = patch_5d.transpose("z", "y", "x", "distance", "time")
        # Total size should be unchanged
        assert patch_5d.data.size == out.data.size
        # Data values should be the same, just rearranged
        assert np.array_equal(np.sort(patch_5d.data.flat), np.sort(out.data.flat))

    def test_noop_transpose_returns_self(self, random_patch):
        """Transposing to the current dim order returns the same patch."""
        assert random_patch.transpose(*random_patch.dims) is random_patch

    def test_noop_transpose_ellipsis_returns_self(self, patch_5d):
        """A trailing ellipsis that resolves to the same order returns self."""
        assert patch_5d.transpose(*patch_5d.dims[:-1], ...) is patch_5d

    def test_noop_coord_transpose_returns_self(self, random_patch):
        """CoordManager transpose to the current order returns self."""
        coords = random_patch.coords
        assert coords.transpose(*coords.dims) is coords


class TestCellBoundsOperations:
    """Bounds follow retained rows and are discarded for new grids."""

    @pytest.fixture
    def bounded_patch(self, random_patch):
        """A patch with non-centred cells on both dimensions."""
        updates = {}
        for dim in random_patch.dims:
            coord = random_patch.get_coord(dim)
            updates[f"{dim}_start"] = (dim, coord)
            updates[f"{dim}_stop"] = (dim, coord.update(min=coord.min() + coord.step))
        return random_patch.update_coords(**updates)

    @pytest.mark.parametrize("operation", ["select", "isel", "sel", "decimate"])
    def test_retained_rows(self, bounded_patch, operation):
        """Every selection path selects the same bounds as its labels."""
        patch = bounded_patch
        if operation == "select":
            out = patch.select(distance=(2, 8), samples=True)
        elif operation == "isel":
            out = patch.isel(distance=slice(2, 8))
        elif operation == "sel":
            values = patch.get_array("distance")
            out = patch.sel(distance=slice(values[2], values[7]))
        else:
            out = patch.decimate(distance=2, filter_type=None)
        np.testing.assert_array_equal(
            out.get_array("distance_start"), out.get_array("distance")
        )
        assert out.get_coord("time_start") == patch.get_coord("time_start")

    @pytest.mark.parametrize(
        "operation",
        [
            "resample",
            "decimate",
            "interpolate",
            "pad",
            "rolling",
            "rolling_stride",
            "window",
            "window_stride",
        ],
    )
    def test_new_grid(self, bounded_patch, operation):
        """Changing a grid drops only that dimension's pair."""
        patch = bounded_patch
        if operation == "resample":
            out = patch.resample(distance=2)
        elif operation == "decimate":
            out = patch.decimate(distance=2)
        elif operation == "interpolate":
            out = patch.interpolate(distance=patch.get_array("distance") + 0.25)
        elif operation == "pad":
            out = patch.pad(distance=2, samples=True)
        elif operation.startswith("window"):
            step = 2 if operation.endswith("stride") else 1
            out = patch.window(distance=4, step=step, samples=True).mean()
        else:
            step = 2 if operation.endswith("stride") else 1
            out = patch.rolling(distance=4, step=step, samples=True).mean()
        assert "distance_start" not in out.coords
        assert "distance_stop" not in out.coords
        assert out.get_coord("time_start") == patch.get_coord("time_start")

    def test_convert_units(self, bounded_patch):
        """Converting a dimension transforms both bounds in the same call."""
        out = bounded_patch.convert_units(distance="km")
        for name in ("distance", "distance_start", "distance_stop"):
            np.testing.assert_allclose(
                out.get_array(name), bounded_patch.get_array(name) / 1000
            )
            assert out.get_coord(name).units == out.get_coord("distance").units

    @pytest.mark.parametrize("suffix", ["min", "max"])
    def test_translate(self, bounded_patch, suffix):
        """Time envelope updates shift bounds by the label translation."""
        coord = bounded_patch.get_coord("time")
        delta = np.timedelta64(3, "s")
        target = getattr(coord, suffix)() + delta
        out = bounded_patch.update_coords(**{f"time_{suffix}": target})
        for name in ("time", "time_start", "time_stop"):
            np.testing.assert_array_equal(
                out.get_array(name), bounded_patch.get_array(name) + delta
            )

    def test_step_update(self, bounded_patch):
        """Changing the declared step discards the old cells."""
        out = bounded_patch.update_coords(distance_step=2)
        assert "distance_start" not in out.coords
        assert "distance_stop" not in out.coords

    def test_rename(self, bounded_patch):
        """Renaming a dimension retains the reserved pair's meaning."""
        out = bounded_patch.rename_coords(distance="channel")
        assert "channel_start" in out.coords
        assert "distance_start" not in out.coords
        assert out.coords.dim_map["channel_start"] == ("channel",)

    def test_translate_values(self, bounded_patch):
        """Replacing labels by a pure translation also translates the cells."""
        out = bounded_patch.update_coords(
            distance=bounded_patch.get_array("distance") + 10
        )
        for name in ("distance", "distance_start", "distance_stop"):
            np.testing.assert_array_equal(
                out.get_array(name), bounded_patch.get_array(name) + 10
            )

    def test_replace_grid(self, bounded_patch):
        """A same-length replacement grid must not retain stale bounds."""
        out = bounded_patch.update_coords(
            distance=bounded_patch.get_array("distance") * 2
        )
        assert "distance_start" not in out.coords
        assert "distance_stop" not in out.coords

    def test_set_units(self, bounded_patch):
        """Unit assignment changes the pair's units with the dimension."""
        out = bounded_patch.set_units(distance="km")
        for name in ("distance_start", "distance_stop"):
            assert out.get_coord(name).units == out.get_coord("distance").units
            np.testing.assert_array_equal(
                out.get_array(name), bounded_patch.get_array(name)
            )

    def test_zero_pad(self, bounded_patch):
        """An unchanged grid keeps its cell bounds."""
        out = bounded_patch.pad(distance=0, samples=True)
        assert out.coords == bounded_patch.coords

    def test_coordinate_slices(self, bounded_patch):
        """Coordinate bracket slicing reproduces the retained selection rows."""
        out = bounded_patch.isel(distance=slice(1, 20, 3))
        for name in ("distance", "distance_start", "distance_stop"):
            np.testing.assert_array_equal(
                out.get_array(name), bounded_patch.get_coord(name)[1:20:3].values
            )

    def test_tile_round_trip(self, bounded_patch):
        """Windowing replaces input cells and reassembly restores their bounds."""
        out = bounded_patch.window(time=16, samples=True).apply(
            lambda x: x, mode="stack"
        )
        assert out.get_coord("time_start") != bounded_patch.get_coord("time_start")
        assert out.reassemble().equals(bounded_patch, close=True)


class TestBoundedGridReplacement:
    """Translation detection distinguishes roundoff from new coordinate grids."""

    @pytest.fixture
    def patch(self):
        """A simple bounded numeric grid."""
        return dc.Patch(
            data=np.zeros(3),
            dims=("x",),
            coords={
                "x": [0.0, 1.0, 2.0],
                "x_start": ("x", [-0.5, 0.5, 1.5]),
                "x_stop": ("x", [0.5, 1.5, 2.5]),
            },
        )

    @pytest.mark.parametrize("shift", [0.2, -0.2, 1e-12])
    def test_decimal_translation(self, patch, shift):
        """Decimal shifts retain physical edges despite canonicalization roundoff."""
        out = patch.update_coords(x=patch.get_array("x") + shift)
        for name in ("x_start", "x_stop"):
            np.testing.assert_allclose(
                out.get_array(name), patch.get_array(name) + shift, rtol=0, atol=1e-15
            )

    def test_small_stretch(self, patch):
        """A small, real cadence change is not classified as roundoff."""
        out = patch.update_coords(x=patch.get_array("x") * (1 + 1e-9) + 0.2)
        assert "x_start" not in out.coords

    @pytest.mark.parametrize("values", [["a", "b", "c"], dc.to_datetime64([0, 1, 2])])
    def test_incompatible_replacement(self, patch, values):
        """Categorical and temporal replacements discard numeric bounds."""
        out = patch.update_coords(x=values)
        assert "x_start" not in out.coords
        assert "x_stop" not in out.coords

    def test_time_to_numeric(self, patch):
        """Changing time labels to numeric labels is a valid grid replacement."""
        updates = {
            name: (
                "x",
                dc.get_coord(data=dc.to_datetime64(patch.get_array(name)), units="s"),
            )
            for name in ("x", "x_start", "x_stop")
        }
        timed = patch.update_coords(**updates)
        out = timed.update_coords(x=np.arange(3.0))
        assert "x_start" not in out.coords

    @pytest.mark.parametrize(
        "replacement", [[0.0, 1.0], dc.get_coord(data=[0.0, 1.0, 2.0], units="m")]
    )
    def test_other_grid_replacement(self, patch, replacement):
        """Different lengths and units also invalidate the old bounds."""
        cm = patch.coords.update(x=replacement)
        assert "x_start" not in cm
        assert "x_stop" not in cm

    def test_empty_replacement(self, patch):
        """Replacing an empty grid has no translation to infer."""
        empty = patch.isel(x=slice(0, 0))
        out = empty.update_coords(x=np.array([]))
        assert out.shape == (0,)
        assert "x_start" not in out.coords

    def test_integer_to_float_translation(self, patch):
        """A fractional offset can promote integer labels without losing bounds."""
        integer = patch.update_coords(x=np.arange(3))
        out = integer.update_coords(x=integer.get_array("x") + 0.2)
        np.testing.assert_allclose(
            out.get_array("x_start"),
            patch.get_array("x_start") + 0.2,
            rtol=0,
            atol=1e-15,
        )

    def test_time_translation(self, patch):
        """A direct time-label shift translates the physical time bounds."""
        updates = {
            name: (
                "x",
                dc.get_coord(data=dc.to_datetime64(patch.get_array(name)), units="s"),
            )
            for name in ("x", "x_start", "x_stop")
        }
        timed = patch.update_coords(**updates)
        delta = np.timedelta64(2, "s")
        out = timed.update_coords(x=timed.get_array("x") + delta)
        np.testing.assert_array_equal(
            out.get_array("x_start"), timed.get_array("x_start") + delta
        )

    @pytest.mark.parametrize(
        "edge_kind", ["centred", "unsigned_range", "unsigned_irregular"]
    )
    def test_unsigned_translation(self, edge_kind):
        """A backward shift never wraps unsigned labels or cell edges."""
        values = np.array(
            [2, 4, 5] if edge_kind.endswith("irregular") else [2, 3, 4], dtype=np.uint64
        )
        width = 0.5 if edge_kind == "centred" else np.uint64(1)
        original = dc.Patch(
            data=np.zeros(3),
            dims=("x",),
            coords={
                "x": values,
                "x_start": ("x", values - width),
                "x_stop": ("x", values + width),
            },
        )
        out = original.update_coords(x=values - np.uint64(1))
        np.testing.assert_array_equal(
            out.get_array("x_start"), original.get_array("x_start").astype(float) - 1
        )
        np.testing.assert_array_equal(
            out.get_array("x_stop"), original.get_array("x_stop").astype(float) - 1
        )

    def test_unsigned_edges_cross_zero(self):
        """Physical edges can promote to signed values when a shift crosses zero."""
        values = np.arange(1, 4, dtype=np.uint64)
        original = dc.Patch(
            data=np.zeros(3),
            dims=("x",),
            coords={
                "x": values,
                "x_start": ("x", values - np.uint64(1)),
                "x_stop": ("x", values + np.uint64(1)),
            },
        )
        out = original.update_coords(x=values - np.uint64(1))
        np.testing.assert_array_equal(out.get_array("x_start"), [-1, 0, 1])


class TestIntegerCellTranslation:
    """Integer physical bounds promote when translated outside their dtype."""

    @pytest.mark.parametrize("dtype", [np.int8, np.int64, np.uint64])
    @pytest.mark.parametrize("shift", [0.5, 200])
    def test_promoted_bounds(self, dtype, shift):
        """Fractional and out-of-range shifts retain the actual physical edges."""
        values = np.arange(2, 5, dtype=dtype)
        patch = dc.Patch(
            data=np.ones(3),
            dims=("x",),
            coords={
                "x": values,
                "x_start": ("x", values - 1),
                "x_stop": ("x", values + 1),
            },
        )
        out = patch.update_coords(x=values.astype(float) + shift)
        for name in ("x_start", "x_stop"):
            np.testing.assert_array_equal(
                out.get_array(name), patch.get_array(name).astype(float) + shift
            )


class TestAppendDimsNames:
    """append_dims takes dimension names positionally or as keywords."""

    def test_both_spellings(self, random_patch):
        """A bare name is a length one dimension; a keyword gives its values."""
        assert random_patch.append_dims("end", "stop").dims[-2:] == ("end", "stop")
        assert random_patch.append_dims(face=[1, 2]).shape[-1] == 2

    def test_a_keyword_overrides_the_same_bare_name(self, random_patch):
        """Naming a dimension twice takes the values, as it always did."""
        assert random_patch.append_dims("end", end=[1, 2]).shape[-1] == 2

    def test_a_dimension_may_be_named_for_the_varargs(self, random_patch):
        """`empty_dims` is a dimension name like any other.

        A keyword never fills a `*args` parameter, so this has always named
        a dimension rather than filling the varargs. It stays that way only
        while the operation holds the bare names nowhere a caller could
        also name -- see `AppendDims.from_names`.
        """
        out = random_patch.append_dims(empty_dims=[1, 2])
        assert out.dims[-1] == "empty_dims"
        assert out.shape[-1] == 2

    @pytest.mark.parametrize("name", [3, ["a", "b"], None])
    def test_a_name_which_is_not_a_string(self, random_patch, name):
        """Dimensions are named with strings; the message says which value.

        Through the patch method, which is the way a caller reaches it.
        Both spellings reach CPython first otherwise: a number becomes a
        keyword ("keywords must be strings") and a list becomes a dict key
        ("unhashable type"), neither naming the operation.
        """
        with pytest.raises(ParameterError, match="names dimensions with strings"):
            random_patch.append_dims(name)

    def test_names_and_values_merge(self):
        """Bare names and keywords become one mapping, keywords last."""
        out = coords_module.AppendDims.from_names(("end", "stop"), {"end": [1, 2]})
        assert out.kwargs == {"end": [1, 2], "stop": 1}


class TestProcessorConstruction:
    """Building an operation directly names the field holding the names."""

    @pytest.mark.parametrize(
        ("cls", "field"),
        [
            (coords_module.SortCoords, "coords"),
            (coords_module.SnapCoords, "coords"),
            (coords_module.DropCoords, "coords"),
            (coords_module.Transpose, "dims"),
        ],
    )
    def test_one_bare_name_is_refused(self, cls, field):
        """The varargs spelling is the patch method's, not the operation's."""
        with pytest.raises(ValidationError, match=f"holds the names in `{field}`"):
            cls("distance")

    def test_a_sequence_of_names_is_how(self, random_patch):
        """Which is what the message says to write."""
        assert coords_module.SortCoords(coords=("distance",)).coords == ("distance",)
        assert coords_module.Transpose(dims=("time", "distance"))(
            random_patch
        ).dims == ("time", "distance")


class TestDropPrivateCoords:
    """Dropping the coordinates whose names begin with an underscore."""

    def test_private_coord_leaves_data_alone(self, random_patch):
        """A private coordinate which is not a dimension costs no samples."""
        patch = random_patch.update_coords(_private=(None, np.array([1, 2, 3])))
        out = patch.drop_private_coords()
        assert "_private" not in out.coords.coord_map
        assert out.shape == random_patch.shape
        assert np.array_equal(out.data, random_patch.data)

    def test_private_dimension_is_kept(self):
        """A dimension stays whatever its name; private coordinates on it go."""
        patch = dc.Patch(
            np.ones((3, 4)),
            coords={
                "_x": np.arange(3),
                "time": dc.to_datetime64(np.arange(4)),
                "_rider": ("_x", np.arange(3)),
            },
            dims=("_x", "time"),
        )
        out = patch.drop_private_coords()
        assert out.dims == patch.dims
        assert set(out.coords.coord_map) == {"_x", "time"}
        assert np.array_equal(out.data, patch.data)

    def test_only_private_dimensions(self):
        """A patch of nothing but private dimensions comes back as it was."""
        patch = dc.Patch(np.arange(3), coords={"_x": np.arange(3)}, dims=("_x",))
        out = patch.drop_private_coords()
        assert out.dims == ("_x",)
        assert out.equals(patch)


class TestProcessorSeam:
    """The coordinate operations split their metadata from their array work."""

    # Operations which only re-describe the data; they bind onto metadata.
    metadata_only = (
        coords_module.RenameCoords,
        coords_module.UpdateCoords,
        coords_module.DropCoords,
        coords_module.DropPrivateCoords,
        coords_module.CoordsFromDf,
    )
    # Operations which also move, drop or repeat samples.
    with_kernel = (
        coords_module.SnapCoords,
        coords_module.SortCoords,
        coords_module.Select,
        coords_module.Isel,
        coords_module.Sel,
        coords_module.Unselect,
        coords_module.Order,
        coords_module.Transpose,
        coords_module.AppendDims,
        coords_module.Squeeze,
        coords_module.MakeBroadcastableTo,
    )

    @pytest.fixture(scope="class")
    def described(self, random_patch_with_lat_lon):
        """A patch which has no data to fall back on."""
        return random_patch_with_lat_lon.drop_data()

    @pytest.mark.parametrize("cls", metadata_only)
    def test_metadata_only_has_no_kernel(self, cls):
        """A kernel would stop the operation binding onto metadata."""
        assert cls.kernel_for("numpy") is None

    @pytest.mark.parametrize("cls", with_kernel)
    def test_array_operations_have_a_kernel(self, cls):
        """An operation which moves samples has to say so with a kernel."""
        assert cls.kernel_for("numpy") is not None

    # Each case says what the operation should produce without asking the
    # operation: comparing the metadata path against the data path alone
    # only shows the two halves agree, which a broken operation also does.
    @pytest.mark.parametrize(
        ("processor", "expected"),
        [
            (coords_module.Select(distance=(10, 200)), ("distance", "time", 191, 2000)),
            (coords_module.Select(time=-1, samples=True), ("distance", "time", 300, 1)),
            (coords_module.Isel(distance=3), ("time", None, 2000, None)),
            (
                coords_module.Isel({"time": slice(0, 100, 2)}),
                ("distance", "time", 300, 50),
            ),
            (
                coords_module.Sel(distance=slice(10, 20)),
                ("distance", "time", 11, 2000),
            ),
            (
                coords_module.Unselect(distance=(10, 200)),
                ("distance", "time", 109, 2000),
            ),
            (
                coords_module.Order(time=[0, 0, 0], samples=True),
                ("distance", "time", 300, 3),
            ),
            (
                coords_module.Transpose(dims=("time", "distance")),
                ("time", "distance", 2000, 300),
            ),
            (coords_module.AppendDims(face=1), ("distance", "time", 300, 2000)),
            (
                coords_module.RenameCoords(distance="fragrance"),
                ("fragrance", "time", 300, 2000),
            ),
            (
                coords_module.DropCoords(coords=("latitude",)),
                ("distance", "time", 300, 2000),
            ),
        ],
    )
    def test_metadata_needs_no_data(
        self, processor, expected, described, random_patch_with_lat_lon
    ):
        """Each operation works out its result without reading the array."""
        first, second, length, width = expected
        out, _ = processor.get_metadata(described)
        assert out.dims[:2] == tuple(x for x in (first, second) if x is not None)
        assert out.shape[:2] == tuple(x for x in (length, width) if x is not None)
        # And the metadata half agrees with the same operation over the data.
        expected_patch = processor(random_patch_with_lat_lon)
        assert out.coords == expected_patch.coords
        assert out.dims == expected_patch.dims

    def test_dropped_coordinate_is_gone(self, described):
        """drop_coords is the one case a shape cannot show."""
        out, _ = coords_module.DropCoords(coords=("latitude",)).get_metadata(described)
        assert "latitude" not in out.coords.coord_map
        assert "latitude" in described.coords.coord_map

    def test_appended_dimension_is_there(self, described):
        """append_dims is the other: its new dimension is the third."""
        out, _ = coords_module.AppendDims(face=1).get_metadata(described)
        assert out.dims == (*described.dims, "face")

    @pytest.mark.parametrize(
        "processor",
        [
            coords_module.SnapCoords(coords=("time",)),
            coords_module.SnapCoords(coords=("distance",), reverse=True),
            # Not sort_coords("time"): that coordinate is already sorted, so
            # sorting it is the no-op this test exists to keep out.
            coords_module.SortCoords(coords=("distance",)),
            coords_module.SortCoords(coords=("time",), reverse=True),
        ],
    )
    def test_uneven_coords_need_no_data(self, processor, wacky_dim_patch):
        """Sorting and snapping are worked out from the coordinates alone.

        On a patch whose coordinates are already sorted and evenly sampled
        both operations are no-ops, which asserts nothing about either.
        """
        described = wacky_dim_patch.drop_data()
        out, _ = processor.get_metadata(described)
        for name in processor.coords:
            coord = out.coords.coord_map[name]
            assert coord.reverse_sorted if processor.reverse else coord.sorted
            if isinstance(processor, coords_module.SnapCoords):
                assert coord.evenly_sampled
        # The operation really had something to do on these coordinates.
        assert out.coords != described.coords
        # And the metadata half agrees with the same operation over the data.
        expected = processor(wacky_dim_patch)
        assert out.coords == expected.coords
        assert out.dims == expected.dims

    def test_plan_reaches_the_kernel(self, described, random_patch_with_lat_lon):
        """What select plans is the indexing its kernel replays."""
        select = coords_module.Select(distance=(10, 200))
        out, plan = select.get_metadata(described)
        data = np.arange(described.size).reshape(described.shape)
        assert select.kernel(data, **plan).shape == out.shape
        assert out.shape == select(random_patch_with_lat_lon).shape


def _gapped_patch(coord, dim="time", dtype=np.float64):
    """A 3 x len(coord) patch whose data counts up along the coordinate."""
    size = len(coord)
    data = np.arange(3 * size).reshape(3, size).astype(dtype)
    coords = {"distance": np.arange(3), dim: coord}
    return dc.Patch(data=data, coords=coords, dims=("distance", dim))


class TestFillGapsSegments:
    """Rule 10: segments join onto the earlier one's grid, moved under half a step."""

    def test_move_is_reported(self):
        """A segment moved onto the grid before it warns, saying how far."""
        first = get_coord(start=0, step=10, shape=(5,))
        second = get_coord(start=73, step=10, shape=(3,))
        patch = _gapped_patch(concat_coords(first, second), dim="x")
        with pytest.warns(UserWarning, match="0.3 of a step"):
            out = patch.fill_gaps("x")
        assert out.get_coord("x") == get_coord(start=0, step=10, shape=(10,))

    def test_exact_seam_is_silent(self):
        """A segment on the grid before it moves nowhere, so nothing warns."""
        first = get_coord(start=0, step=10, shape=(5,))
        second = get_coord(start=70, step=10, shape=(3,))
        patch = _gapped_patch(concat_coords(first, second), dim="x")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert patch.fill_gaps("x").shape == (3, 10)

    def test_labels_segment_fits_within_half_a_step(self):
        """Labels after a grid fill onto it where each is under half a step off."""
        first = get_coord(start=0.0, step=1.0, shape=(4,))
        later = get_coord(data=np.array([6.1, 6.9, 8.2]))
        patch = _gapped_patch(concat_coords(first, later), dim="x")
        with pytest.warns(UserWarning, match="of a step"):
            out = patch.fill_gaps("x")
        assert out.get_coord("x") == get_coord(start=0.0, step=1.0, shape=(9,))
        assert np.isnan(out.data[:, 4:6]).all()

    def test_labels_skipping_a_position_raise(self):
        """Labels which skip a position of the grid do not fit it."""
        first = get_coord(start=0.0, step=1.0, shape=(4,))
        later = get_coord(data=np.array([6.0, 7.0, 9.0]))
        patch = _gapped_patch(concat_coords(first, later), dim="x")
        with pytest.raises(CoordError, match="not within half a step"):
            patch.fill_gaps("x")

    @pytest.mark.parametrize(
        ("pieces", "size", "runs"),
        [
            ([[0.0, 1.1, 2.5], (10.0, 3)], 100.0, None),  # labels, then a grid
            ([[0.0, 1.1, 2.5], (10.0, 3)], 6.0, 2),  # the gap is wider
            ([(0.0, 4), [6.0, 7.0, 9.0]], 5.0, None),  # labels skip a position
            ([(0.0, 4), [6.0, 7.0, 9.0]], 1.0, 2),
            ([[0.0, 1.1, 3.0], (10.0, 3), (15.0, 3)], 2.0, 2),  # grids fill
            ([[0.0, 1.1, 3.0], (10.0, 3), (15.0, 3)], 8.0, None),
            ([[-3.0], (0.0, 5)], None, 1),  # a lone sample takes the grid's step
            ([[0.0, 1.1, 1.9], [4.0, 5.5, 5.7]], 2.5, None),  # no step either side
            ([[0.0, 1.1, 1.9], [4.0, 5.5, 5.7]], 2.0, 2),
        ],
    )
    def test_gaps_beside_labels(self, pieces, size, runs):
        """A gap within the size raises where it cannot fill, a wider one stays."""
        coords = [
            get_coord(data=np.array(x))
            if isinstance(x, list)
            else get_coord(start=x[0], step=1.0, shape=(x[1],))
            for x in pieces
        ]
        patch = _gapped_patch(concat_coords(*coords), dim="x")
        if runs is None:
            with pytest.raises(CoordError, match=r"no step|half a step"):
                patch.fill_gaps(x=size)
            return
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = patch.fill_gaps(x=size)
        assert out.get_coord("x").runs_count == runs
        assert out.get_coord("x").values[0] == coords[0].values[0]

    @pytest.mark.parametrize("start", [8, 9])  # contiguous, then a gap
    def test_steps_parts_per_million_apart_fill(self, start):
        """Segments whose steps differ by ppm fit the earlier grid, and fill."""
        t0, step = np.datetime64("2020-01-01", "ns"), np.timedelta64(4_000_000, "ns")
        first = get_coord(start=t0, step=step, shape=(2000,))
        later = t0 + (1992 + start) * step
        second = get_coord(start=later, step=step + 10, shape=(2000,))
        patch = _gapped_patch(concat_coords(first, second))
        with pytest.warns(UserWarning, match="0.005 of a step"):
            out = patch.fill_gaps("time")
        coord = out.get_coord("time")
        assert coord.step == step and segment_layout(coord) == [
            ("Grid", step, 4000 + start - 8)
        ]

    def test_wider_gap_keeps_another_step(self):
        """A gap past the limit stays a boundary, whatever the step after it."""
        first = get_coord(start=0.0, step=1.0, shape=(4,))
        second = get_coord(start=5.0, step=1.0, shape=(3,))
        third = get_coord(start=100.0, step=2.0, shape=(3,))
        coord = concat_coords(first, second, third)
        out = _gapped_patch(coord, dim="x").fill_gaps(x=5).get_coord("x")
        assert [(len(x), x.step) for x in out.segments] == [(8, 1.0), (3, 2.0)]


class TestFillGapsProcessor:
    """What the FillGaps class guarantees beyond the framework."""

    def test_metadata_without_data(self):
        """The grid and where each run lands come from metadata alone."""
        coord = concat_coords(
            get_coord(start=0.0, stop=5.0, step=1.0),
            get_coord(start=8.0, stop=10.0, step=1.0),
        )
        meta = _gapped_patch(coord, dim="x").drop_data()
        out, plan = coords_module.FillGaps(args=("x",)).get_metadata(meta)
        assert out.shape == (3, 10)
        assert plan == {"axis": 1, "length": 10, "blocks": ((0, 5, 0), (5, 7, 8))}

    def test_options_are_keyword_only(self):
        """Only the dimension is positional, as it always was."""
        with pytest.raises(TypeError):
            coords_module.FillGaps(("x",), 0)


class TestPartialDimension:
    """Gap operations on a dimension whose labels are unknown."""

    @pytest.fixture()
    def patch(self):
        """A patch whose only dimension states a step but no labels."""
        coord = get_coord(shape=4, step=1)
        return dc.Patch(data=np.ones(4), coords={"x": coord}, dims=("x",))

    def test_fill_gaps_is_a_no_op(self, patch):
        """Unknown labels hold no holes to fill."""
        assert patch.fill_gaps("x") == patch

    def test_split_gaps_keeps_step(self, patch):
        """Nothing is split, so nothing is lost."""
        (out,) = patch.split_gaps()
        assert out.get_coord("x").step == 1


class TestFillGaps:
    """Tests for filling holes along a dimension."""

    t0 = np.datetime64("2020-01-01", "ns")
    ms = np.timedelta64(1_000_000, "ns")

    @pytest.fixture()
    def gapped(self):
        """Five samples, three missing, then four more, at 1 ms."""
        first = get_coord(start=self.t0, step=self.ms, shape=(5,))
        second = get_coord(start=self.t0 + 8 * self.ms, step=self.ms, shape=(4,))
        return _gapped_patch(concat_coords(first, second))

    @pytest.fixture()
    def three_runs(self, gapped):
        """The gapped patch plus two samples after an 18-sample hole."""
        coord = gapped.get_coord("time")
        last = get_coord(start=self.t0 + 30 * self.ms, step=self.ms, shape=(2,))
        return _gapped_patch(concat_coords(coord, last))

    @pytest.mark.parametrize("unit", ["s", "ms", "us"])
    def test_coarse_time_unit(self, unit):
        """Fill works on a datetime grid of any unit, with or without a limit."""
        step = np.timedelta64(4, unit)
        full = get_coord(
            start=np.datetime64("2020-01-01", unit), step=step, shape=(50,)
        )
        patch = _gapped_patch(concat_coords(full[:20], full[30:]))
        out = patch.fill_gaps("time")
        assert np.array_equal(out.get_coord("time").values, full.values)
        assert patch.fill_gaps(time=5 * step).shape == patch.shape
        assert patch.fill_gaps(time=10 * step).shape == out.shape
        chunked = dc.spool([patch]).fill_gaps("time")
        assert chunked[0].shape == out.shape

    def test_fills_hole(self, gapped):
        """The hole becomes NaN and each run lands at its grid position."""
        out = gapped.fill_gaps("time")
        expected = get_coord(start=self.t0, step=self.ms, shape=(12,))
        assert out.get_coord("time") == expected
        assert np.isnan(out.data[:, 5:8]).all()
        assert np.array_equal(out.data[:, :5], gapped.data[:, :5])
        assert np.array_equal(out.data[:, 8:], gapped.data[:, 5:])

    @pytest.mark.parametrize(
        ("limit", "samples", "filled"),
        [
            (0.003, False, True),
            (0.0029, False, False),
            (np.timedelta64(3, "ms"), False, True),
            (3 * get_quantity("ms"), False, True),
            (3, True, True),
            (2, True, False),
            (0, True, False),
        ],
    )
    def test_limit(self, gapped, limit, samples, filled):
        """A hole is filled only when it is no wider than the limit."""
        out = gapped.fill_gaps(time=limit, samples=samples)
        assert out.shape[1] == (12 if filled else 9)

    def test_limit_leaves_wide_holes(self, three_runs):
        """Only the narrow hole is filled; the wide one stays a seam."""
        out = three_runs.fill_gaps(time=0.005)
        coord = out.get_coord("time")
        assert coord.runs_count == 2 and out.shape == (3, 14)
        assert coord.segments[-1] == three_runs.get_coord("time").segments[-1]
        assert np.array_equal(out.data[:, -2:], three_runs.data[:, -2:])

    @pytest.mark.parametrize(
        ("start", "step", "limit", "filled"),
        [
            (0.0, 0.5, 1.5, True),
            (0.0, 0.5, 1.4, False),
            (0, 2, 6, True),
            (0, 2, 5, False),
        ],
    )
    def test_limit_numeric_coord(self, start, step, limit, filled):
        """Float and integer coordinates take a limit in their own units."""
        first = get_coord(start=start, step=step, shape=(4,))
        second = get_coord(start=start + 7 * step, step=step, shape=(3,))
        patch = _gapped_patch(concat_coords(first, second), dim="x")
        assert patch.fill_gaps(x=limit).shape[1] == (10 if filled else 7)

    def test_value_not_castable(self, gapped):
        """A value which is not a number cannot fill numeric data."""
        with pytest.raises(ParameterError, match="Cannot fill"):
            gapped.fill_gaps("time", fill_value="bob")

    @pytest.mark.parametrize("limit", [-1, 1.5])
    def test_bad_sample_limit(self, gapped, limit):
        """A sample limit must be a non-negative integer."""
        with pytest.raises(ParameterError, match="non-negative integer"):
            gapped.fill_gaps(time=limit, samples=True)

    def test_range_unchanged(self, random_patch):
        """A patch with nothing to fill comes back as it is."""
        assert random_patch.fill_gaps("time") is random_patch

    @pytest.mark.parametrize("shift_us", [300, 490, -300, -600])
    def test_off_grid_seam(self, shift_us):
        """A run off the grid moves to the nearest position, by at most half a step."""
        first = get_coord(start=self.t0, step=self.ms, shape=(5,))
        start = self.t0 + 8 * self.ms + np.timedelta64(shift_us, "us")
        second = get_coord(start=start, step=self.ms, shape=(4,))
        patch = _gapped_patch(concat_coords(first, second))
        out = patch.fill_gaps("time")
        coord = out.get_coord("time")
        assert coord.evenly_sampled and coord.step == self.ms
        # every sample keeps its value, at a label at most half a step away
        kept = ~np.isnan(out.data[0])
        assert np.array_equal(out.data[:, kept], patch.data)
        moved = np.abs(coord.values[kept] - patch.get_coord("time").values)
        assert moved.max() <= self.ms // 2

    def test_colliding_runs_raise(self):
        """A run within half a step of the previous last sample cannot be placed."""
        first = get_coord(start=self.t0, step=self.ms, shape=(5,))
        start = self.t0 + 4 * self.ms + np.timedelta64(400, "us")
        second = get_coord(start=start, step=self.ms, shape=(4,))
        patch = _gapped_patch(concat_coords(first, second))
        with pytest.raises(CoordError, match="same grid position"):
            patch.fill_gaps("time")

    def test_descending(self):
        """A descending coordinate fills in its own direction."""
        first = get_coord(start=10.0, step=-1.0, shape=(3,))
        second = get_coord(start=5.0, step=-1.0, shape=(3,))
        out = _gapped_patch(concat_coords(first, second), dim="depth")
        out = out.fill_gaps("depth")
        assert np.array_equal(out.get_coord("depth").values, np.arange(10.0, 2.0, -1))
        assert np.isnan(out.data[0, 3:5]).all()

    def test_float_steps_nearly_equal(self):
        """Float runs whose steps differ in the last bits share one grid."""
        first = get_coord(start=0.0, step=0.1, shape=(10,))
        second = get_coord(start=1.5, step=0.1 * (1 + 1e-12), shape=(5,))
        out = _gapped_patch(concat_coords(first, second), dim="x").fill_gaps("x")
        assert np.allclose(out.get_coord("x").values, np.arange(20) * 0.1)

    def test_different_steps_raise(self):
        """Runs sampled at different steps cannot share a grid."""
        first = get_coord(start=self.t0, step=self.ms, shape=(5,))
        second = get_coord(start=self.t0 + 8 * self.ms, step=2 * self.ms, shape=(4,))
        patch = _gapped_patch(concat_coords(first, second))
        with pytest.raises(CoordError, match="not within half a step"):
            patch.fill_gaps("time")

    def test_no_step_raises(self):
        """A gap after labels without a step has no grid to fill onto."""
        labels = get_coord(data=np.array([0.0, 1.0, 5.0]))
        coord = concat_coords(labels, get_coord(start=9.0, step=1.0, shape=(3,)))
        with pytest.raises(CoordError, match="no step"):
            _gapped_patch(coord, dim="x").fill_gaps("x")

    def test_labels_beside_unfilled_gaps(self):
        """Labels are left as they are where no gap beside them fills."""
        grids = [get_coord(start=x, step=1.0, shape=(5,)) for x in (0.0, 7.0)]
        labels = get_coord(data=np.array([1000, 1001.3, 1005]))
        patch = _gapped_patch(concat_coords(*grids, labels), dim="x")
        out = patch.fill_gaps(x=5)
        assert out.get_coord("x") == get_coord(data=np.r_[0:12, 1000, 1001.3, 1005])
        alone = _gapped_patch(labels, dim="x")
        assert alone.fill_gaps("x") == alone
        jittered = get_coord(data=np.array([0.0, 1.1, 1.9, 5.05, 6.0]), step=1.0)
        patch = _gapped_patch(jittered, dim="x")
        assert patch.fill_gaps(x=1, samples=True) == patch

    def test_jittered_is_one_list(self):
        """Labels off their step's grid are one list, with no gap to fill."""
        coord = get_coord(data=np.array([0.0, 1.1, 1.9, 5.05, 6.0]), step=1.0)
        patch = _gapped_patch(coord, dim="x")
        assert coord.runs_count == 1 and patch.fill_gaps("x") is patch

    def test_dense_array_with_step(self):
        """A dense array placed by its declared step is segments, which fill."""
        values = np.delete(np.arange(3000), np.arange(5, 3000, 7))
        with dc.config_context(max_index_runs=1_000):
            coord = get_coord(data=values, step=1)
        assert coord.sorted and not coord.evenly_sampled and coord.runs_count > 1
        out = _gapped_patch(coord, dim="channel").fill_gaps("channel")
        assert out.get_coord("channel") == get_coord(start=0, stop=3000, step=1)
        assert np.isnan(out.data[0]).sum() == 3000 - len(values)
        assert np.array_equal(out.data[:, values], _gapped_patch(coord, "c").data)

    def test_integer_data(self, gapped):
        """NaN cannot fill integers; an integer value can."""
        patch = gapped.new(data=gapped.data.astype(np.int32))
        with pytest.raises(ParameterError, match="int32"):
            patch.fill_gaps("time")
        with pytest.raises(ParameterError, match="int32"):
            patch.fill_gaps("time", fill_value=1.5)
        out = patch.fill_gaps("time", fill_value=0)
        assert out.data.dtype == np.int32 and (out.data[:, 5:8] == 0).all()

    @pytest.mark.parametrize("offset", [0.5, -0.5])
    def test_half_a_step_off_raises(self, offset):
        """A later segment exactly half a step off a position is refused."""
        first = get_coord(start=0.0, step=1.0, shape=(4,))
        second = get_coord(start=6.0 + offset, step=1.0, shape=(3,))
        patch = _gapped_patch(concat_coords(first, second), dim="x")
        with pytest.raises(CoordError, match="half a step"):
            patch.fill_gaps("x")

    def test_flip_keeps_segments(self):
        """A flipped coordinate keeps its segments, so a gap is still refused."""
        full = get_coord(start=0.0, step=0.1, shape=(30,))
        patch = _gapped_patch(concat_coords(full[:10], full[16:]), dim="time")
        flipped = patch.flip("time").get_coord("time")
        assert [len(x) for x in flipped.segments] == [14, 10]
        with pytest.raises(CoordError, match="segments"):
            patch.flip("time").differentiate("time")

    def test_far_float_grid_fills_without_warning(self):
        """Segments cut from one far float grid move by no more than rounding."""
        full = get_coord(start=1e9, step=0.001, shape=(30,))
        patch = _gapped_patch(concat_coords(full[:10], full[20:]), dim="x")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = patch.fill_gaps("x")
        assert out.get_coord("x") == full

    def test_new_step_does_not_warn_of_a_snap(self):
        """Asking for a new step is not a snap, so it says nothing of one."""
        labels = np.array([0.0, 1, 2, 3, 10, 11, 12, 13])
        patch = _gapped_patch(get_coord(data=labels), dim="x")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = patch.update_coords(x_step=2.0)
        assert out.get_coord("x").step == 2.0

    def test_associated_coords_take_nan_or_nat(self, gapped):
        """Float and time coordinates along the dimension fill as the data does."""
        size = gapped.shape[1]
        stamps = np.datetime64("2020-01-01") + np.arange(size).astype("m8[s]")
        patch = gapped.update_coords(
            gain=("time", np.arange(size) * 1.0), stamp=("time", stamps)
        )
        out = patch.fill_gaps("time")
        gain, stamp = out.get_array("gain"), out.get_array("stamp")
        np.testing.assert_array_equal(gain, np.r_[0:5, [np.nan] * 3, 5:9])
        assert np.isnat(stamp[5:8]).all() and np.array_equal(stamp[8:], stamps[5:])

    def test_associated_coords_keep_units(self, gapped):
        """A filled coordinate along the dimension keeps its units."""
        gain = get_coord(data=np.arange(gapped.shape[1]) * 1.0, units="m")
        out = gapped.update_coords(gain=("time", gain)).fill_gaps("time")
        assert out.get_coord("gain").units == gain.units

    def test_drops_associated_coords(self, gapped):
        """A coordinate along the dimension no NaN fits is dropped, with a warning."""
        size = gapped.shape[1]
        patch = gapped.update_coords(quality=("time", np.arange(size)))
        with pytest.warns(DASCoreWarning, match="Filling gaps.*quality"):
            out = patch.fill_gaps("time")
        assert "quality" not in out.coords.coord_map

    def test_middle_axis(self, gapped):
        """The dimension may sit on any axis."""
        coord = gapped.get_coord("time")
        data = np.ones((2, len(coord), 4))
        coords = {"a": np.arange(2), "time": coord, "b": np.arange(4)}
        patch = dc.Patch(data=data, coords=coords, dims=("a", "time", "b"))
        out = patch.fill_gaps("time")
        assert out.shape == (2, 12, 4)
        assert np.isnan(out.data[:, 5:8]).all() and not np.isnan(out.data[:, 8:]).any()

    @pytest.mark.parametrize(
        "full",
        [
            get_coord(start=np.datetime64("2020-01-01"), step=(1, 1024), shape=(500,)),
            get_coord(start=0, step=3, shape=(500,)),
            get_coord(start=0.0, step=0.25, shape=(500,)),
            get_coord(start=2000, step=-3, shape=(500,)),
        ],
        ids=["1024Hz", "int", "float", "descending"],
    )
    def test_random_holes(self, full):
        """Random runs of a grid fill back to the grid with data in place."""
        rng = np.random.default_rng(42)
        for _ in range(20):
            edges = np.sort(rng.choice(np.arange(1, 499), size=8, replace=False))
            keep = [(0, edges[0]), *zip(edges[1::2], edges[2::2]), (edges[-1], 500)]
            keep = [(a, b) for a, b in keep if b > a]
            coord = concat_coords(*(full[a:b] for a, b in keep))
            patch = _gapped_patch(coord, dim="x")
            out = patch.fill_gaps("x")
            span = full[keep[0][0] : keep[-1][1]]
            got = out.get_coord("x")
            if full.runs[0].exact:
                assert got == span
            else:
                assert np.allclose(got.values, span.values)
            index = np.concatenate([np.arange(a, b) for a, b in keep])
            assert np.array_equal(out.data[:, index - keep[0][0]], patch.data)

    def test_jitter_seam_fuses(self):
        """A run landing on the next position fuses without a hole."""
        first = get_coord(start=self.t0, step=self.ms, shape=(5,))
        start = self.t0 + 5 * self.ms + np.timedelta64(400_000, "ns")
        second = get_coord(start=start, step=self.ms, shape=(4,))
        out = _gapped_patch(concat_coords(first, second)).fill_gaps("time")
        assert out.get_coord("time").evenly_sampled and out.shape == (3, 9)
        assert not np.isnan(out.data).any()

    def test_float_off_grid(self):
        """A float run 8.6 steps on lands at position 9, the nearest."""
        first = get_coord(start=0.0, step=0.1, shape=(5,))
        second = get_coord(start=0.86, step=0.1, shape=(3,))
        patch = _gapped_patch(concat_coords(first, second), dim="x")
        out = patch.fill_gaps("x")
        assert np.allclose(out.get_coord("x").values, np.arange(12) * 0.1)
        assert np.isnan(out.data[:, 5:9]).all()
        assert np.array_equal(out.data[:, 9:], patch.data[:, 5:])

    def test_array_segment_offset(self):
        """Labels placed on a stated step fill beside a grid, keeping their data."""
        array = get_coord(data=np.array([10, 11, 13]), step=1)
        coord = concat_coords(get_coord(start=0, step=1, shape=(4,)), array)
        patch = _gapped_patch(coord, dim="x")
        out = patch.fill_gaps("x")
        assert out.get_coord("x") == get_coord(start=0, stop=14, step=1)
        assert np.array_equal(out.data[:, [10, 11, 13]], patch.data[:, 4:])
        assert np.isnan(out.data[:, [4, 5, 6, 7, 8, 9, 12]]).all()

    def test_lone_sample_takes_step(self):
        """A single sample without a step joins its neighbours' grid."""
        first = get_coord(start=0.0, step=1.0, shape=(5,))
        last = get_coord(start=10.0, step=1.0, shape=(2,))
        coord = concat_coords(first, get_coord(data=np.array([8.0])), last)
        out = _gapped_patch(coord, dim="x").fill_gaps("x")
        assert out.get_coord("x") == get_coord(start=0.0, stop=12.0, step=1.0)

    def test_narrow_hole_after_wide(self):
        """A narrow hole after a wide one is measured from its own group."""
        runs = [(0, 5), (30, 3), (35, 2)]
        coord = concat_coords(
            *(
                get_coord(start=self.t0 + a * self.ms, step=self.ms, shape=(n,))
                for a, n in runs
            )
        )
        out = _gapped_patch(coord).fill_gaps(time=0.005)
        new = out.get_coord("time")
        assert new.runs_count == 2 and out.shape == (3, 12)
        assert new.segments[-1] == get_coord(
            start=self.t0 + 30 * self.ms, step=self.ms, shape=(7,)
        )

    def test_float_different_steps_raise(self):
        """Float runs at clearly different steps cannot share a grid."""
        first = get_coord(start=0.0, step=0.1, shape=(5,))
        second = get_coord(start=1.0, step=0.2, shape=(3,))
        patch = _gapped_patch(concat_coords(first, second), dim="x")
        with pytest.raises(CoordError, match="not within half a step"):
            patch.fill_gaps("x")

    def test_float_step_drift_raises(self):
        """Steps close in ratio but drifting over a long run do not share a grid."""
        first = get_coord(start=0.0, step=1.0, shape=(5,))
        second = get_coord(start=10.0, step=1.001, shape=(1000,))
        patch = _gapped_patch(concat_coords(first, second), dim="x")
        with pytest.raises(CoordError, match="not within half a step"):
            patch.fill_gaps("x")

    @pytest.mark.parametrize(
        ("first", "second", "limit", "filled"),
        [
            ((10.0, -1.0), (5.0, -1.0), 2.0, True),
            ((10.0, -1.0), (5.0, -1.0), 1.5, False),
            ((2000, -3), (1988, -3), 3, True),
            ((2000, -3), (1988, -3), 2, False),
        ],
    )
    def test_descending_limit(self, first, second, limit, filled):
        """A descending coordinate measures holes by the step's magnitude."""
        coord = concat_coords(
            get_coord(start=first[0], step=first[1], shape=(3,)),
            get_coord(start=second[0], step=second[1], shape=(3,)),
        )
        patch = _gapped_patch(coord, dim="x")
        missing = 2 if isinstance(first[0], float) else 1
        assert patch.fill_gaps(x=limit).shape[1] == 6 + (missing if filled else 0)

    def test_float_limit_equal_to_hole(self):
        """A limit equal to a float hole's width fills it despite rounding."""
        first = get_coord(start=0.0, step=0.1, shape=(5,))
        second = get_coord(start=0.8, step=0.1, shape=(3,))
        patch = _gapped_patch(concat_coords(first, second), dim="x")
        assert patch.fill_gaps(x=0.3).shape == (3, 11)

    def test_fractional_limit(self):
        """A 1024 Hz hole of one sample fills with a limit of one step."""
        full = get_coord(start=self.t0, step=(1, 1024), shape=(20,))
        patch = _gapped_patch(concat_coords(full[:7], full[8:]))
        out = patch.fill_gaps(time=1 / 1024)
        assert out.get_coord("time") == full

    def test_unsigned_coordinate(self):
        """An unsigned run off the grid moves to the nearest position."""
        first = get_coord(start=np.uint32(0), step=np.uint32(4), shape=(3,))
        second = get_coord(start=np.uint32(13), step=np.uint32(4), shape=(2,))
        out = _gapped_patch(concat_coords(first, second), dim="channel")
        out = out.fill_gaps("channel")
        assert np.array_equal(out.get_coord("channel").values, [0, 4, 8, 12, 16])
        assert not np.isnan(out.data).any()

    def test_float32_overflow(self, gapped):
        """A fill value past float32's range raises; a rounded one does not."""
        patch = gapped.new(data=gapped.data.astype(np.float32))
        with pytest.raises(ParameterError, match="float32"):
            patch.fill_gaps("time", fill_value=1e40)
        assert patch.fill_gaps("time", fill_value=0.1).data.dtype == np.float32

    def test_sample_tolerance_raises(self, gapped):
        """A sample-count tolerance points to samples=True."""
        with pytest.raises(ParameterError, match="samples=True"):
            gapped.fill_gaps(time=GapTolerance.samples(4))

    def test_foreign_backend(self, gapped):
        """Data from another array backend fills as numpy data."""
        xp = pytest.importorskip("array_api_strict")
        patch = gapped.new(data=xp.asarray(gapped.data))
        out = patch.fill_gaps("time")
        assert out.shape == (3, 12) and np.isnan(np.asarray(out.data)[:, 5:8]).all()

    def test_cell_edges_dropped_quietly(self, gapped):
        """Cell edges along the dimension are dropped without a warning."""
        labels = gapped.get_coord("time").values
        patch = gapped.update_coords(
            time_start=("time", labels), time_stop=("time", labels + self.ms)
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = patch.fill_gaps("time")
        assert "time_start" not in out.coords.coord_map

    def test_integer_nothing_to_fill(self, random_patch):
        """An integer patch with nothing to fill ignores the default NaN."""
        patch = random_patch.new(data=random_patch.data.astype(np.int32))
        assert patch.fill_gaps("time") is patch


@pytest.mark.wasm_skip
class TestFilledSpoolWindowRiders:
    """A window of a spool's fill cuts its riders, as a select of the fill does."""

    @staticmethod
    def _part(start: int, count: int = 100) -> dc.Patch:
        """A patch starting ``start`` seconds in, with float and integer riders."""
        patch = dc.get_example_patch().select(time=(0, count), samples=True)
        time = patch.get_coord("time")
        labels = time.values - time.min() + np.datetime64("2020-01-01")
        patch = patch.update_coords(time=labels + np.timedelta64(start, "s"))
        steps = np.arange(count) + start * count
        depth = get_coord(data=steps + 0.25, units="m")
        return patch.update_coords(depth=("time", depth), gain=("time", steps))

    @staticmethod
    def _assert_windows_of(spool, whole):
        """Each output holds the fill's riders within its time range."""
        for patch in spool:
            time = patch.get_coord("time")
            expected = whole.select(time=(time.min(), time.max()))
            for name in ("depth", "gain"):
                if name in expected.coords.coord_map:
                    got, want = (x.get_coord(name) for x in (patch, expected))
                    np.testing.assert_array_equal(got.values, want.values)
                    stated = get_quantity("m") if name == "depth" else None
                    assert got.units == want.units == stated

    @pytest.mark.parametrize("conflict", ["raise", "drop", "keep_first"])
    def test_window_of_a_gap_fill(self, conflict):
        """A window keeps the float rider the fill carries across its gap."""
        filled = dc.spool([self._part(0), self._part(1)]).fill_gaps(
            time=1, conflict=conflict
        )
        with pytest.warns(DASCoreWarning, match="dropped associated"):
            whole = filled[0]  # the gap leaves no value for the integer rider
        start = whole.get_coord("time").min()
        window = (start, start + np.timedelta64(200, "ms"))
        self._assert_windows_of(filled.select(time=window), whole)
        self._assert_windows_of(filled.chunk(time=0.25, conflict=conflict), whole)

    @pytest.mark.parametrize("conflict", ["drop", "keep_first"])
    def test_window_of_a_join_with_nothing_to_fill(self, conflict):
        """With no gap, windows cut riders of every kind and warn of none."""
        parts = [self._part(0, 250), self._part(1, 250)]  # the second continues
        filled = dc.spool(parts).fill_gaps(time=1, conflict=conflict)
        with warnings.catch_warnings():
            warnings.simplefilter("error", DASCoreWarning)
            (whole,) = filled
            self._assert_windows_of(filled.chunk(time=0.3, conflict=conflict), whole)


class TestAddDistanceToMetadata:
    """add_distance_to needs no data, so metadata runs it too."""

    def test_on_metadata(self, random_patch_with_xyz):
        """The distances are worked out from the coordinates alone."""
        meta = random_patch_with_xyz.drop_data()
        out = meta.add_distance_to(pd.Series({"x": 10, "y": 10}))
        assert isinstance(out, dc.PatchMeta)
        assert out.get_coord("origin_distance").values[0] == pytest.approx(200**0.5)

    def test_ord_picks_the_norm(self, random_patch_with_xyz):
        """ord=1 sums the offsets rather than taking the Euclidean norm."""
        shot = pd.Series({"x": 10, "y": 10})
        out = random_patch_with_xyz.add_distance_to(shot, ord=1)
        assert out.get_coord("origin_distance").values[0] == 20


_COMPLETE = [f"UU.{s}.01.{c}" for s in ("AR", "BZ") for c in ("HHE", "HHN", "HHZ")]
_INCOMPLETE = [x for x in _COMPLETE if x != "UU.BZ.01.HHN"]
_TO_CUBE = {"seed_id": ("station", "channel")}


def _nodal_patch(ids, dtype="float32", **riders):
    """A patch of (seed_id, time) with a row of its own values for each id."""
    codes = np.array([x.split(".") for x in ids]).reshape(-1, 4).T
    names = ("network", "station", "location", "channel")
    coords = {k: ("seed_id", v) for k, v in zip(names, codes, strict=True)}
    coords |= {k: ("seed_id", np.array(v)) for k, v in riders.items()}
    coords |= {"seed_id": np.array(ids, "U"), "time": dc.to_datetime64(np.arange(4))}
    data = np.arange(1, len(ids) * 4 + 1).reshape(-1, 4).astype(dtype)
    return dc.Patch(data=data, coords=coords, dims=("seed_id", "time"))


class TestUnstack:
    """Split a dimension into several, by coordinates along it."""

    @pytest.mark.parametrize("ids", (_COMPLETE, _INCOMPLETE, _INCOMPLETE[2:3]))
    @pytest.mark.parametrize("seed", (None, 0, 1))
    def test_each_row_in_its_cell(self, ids, seed):
        """Every row is in the cell of its station and channel, whatever the order."""
        if seed is not None:
            ids = list(np.random.default_rng(seed).permutation(ids))
        patch = _nodal_patch(ids)
        cube = patch.unstack(**_TO_CUBE)
        assert cube.dims == ("station", "channel", "time")
        stations, channels = cube.get_array("station"), cube.get_array("channel")
        assert stations.tolist() == sorted({x.split(".")[1] for x in ids})
        assert channels.tolist() == sorted({x.split(".")[3] for x in ids})
        assert cube.coords.dim_map["seed_id"] == ("station", "channel")
        labels = cube.get_array("seed_id")
        for i, station in enumerate(stations):
            for j, channel in enumerate(channels):
                seed_id = f"UU.{station}.01.{channel}"
                if seed_id in ids:
                    assert labels[i, j] == seed_id
                    assert np.array_equal(
                        cube.data[i, j], patch.data[ids.index(seed_id)]
                    )
                else:
                    assert labels[i, j] == ""
                    assert np.isnan(cube.data[i, j]).all()

    def test_new_dimensions_take_the_place_of_the_old(self):
        """The dimensions before and after the split one stay where they are."""
        patch = _nodal_patch(_INCOMPLETE).append_dims(sweep=[1, 2])
        patch = patch.transpose("time", "seed_id", "sweep")
        cube = patch.unstack(**_TO_CUBE)
        assert cube.dims == ("time", "station", "channel", "sweep")
        other = patch.transpose("seed_id", "time", "sweep").unstack(**_TO_CUBE)
        assert np.array_equal(
            cube.data, other.transpose(*cube.dims).data, equal_nan=True
        )

    def test_three_names(self):
        """More names make more dimensions, so two location codes have a cell each."""
        ids = [*_INCOMPLETE, "UU.AR.02.HHZ"]
        patch = _nodal_patch(ids)
        cube = patch.unstack(seed_id=("station", "location", "channel"))
        assert cube.shape == (2, 2, 3, 4)
        assert np.array_equal(cube.data[0, 1, 2], patch.data[-1])
        assert np.isfinite(cube.data).sum() == patch.data.size

    def test_one_name(self):
        """One name replaces the dimension, with the rows in its order."""
        patch = _nodal_patch(_COMPLETE).select(channel="HHZ")
        patch = patch.order(seed_id=["UU.BZ.01.HHZ", "UU.AR.01.HHZ"])
        out = patch.unstack(seed_id="station")
        assert out.dims == ("station", "time")
        assert out.get_array("station").tolist() == ["AR", "BZ"]
        assert out.coords.dim_map["seed_id"] == ("station",)
        assert np.array_equal(out.data, patch.data[::-1])

    def test_integers(self):
        """Integer data keep their dtype, and need a fill only for empty cells."""
        full = _nodal_patch(_COMPLETE, "int32").unstack(**_TO_CUBE)
        assert full.dtype == np.int32
        patch = _nodal_patch(_INCOMPLETE, "int32")
        with pytest.raises(ParameterError, match=r"such as 0.*float"):
            patch.unstack(**_TO_CUBE)
        cube = patch.unstack(**_TO_CUBE, fill_value=0)
        assert cube.dtype == np.int32
        assert not cube.data[1, 1].any()
        assert np.array_equal(cube.data[cube.data != 0], patch.data.ravel())

    def test_coordinates_of_the_rows(self):
        """One value for each station goes along it; others go over all cells."""
        patch = _nodal_patch(
            _INCOMPLETE,
            elevation=[10.0, 10, 10, np.nan, np.nan],
            azimuth=[90.0, 0, 0, 91, 1],
            serial=["e", "n", "z", "e2", "z2"],
            installed=np.arange(5).astype("datetime64[D]"),
        )
        quality = patch.get_array("azimuth")[:, None] + np.arange(4)
        patch = patch.update_coords(quality=(("seed_id", "time"), quality))
        cube = patch.set_units(azimuth="degrees").unstack(**_TO_CUBE)
        dims = cube.coords.dim_map
        assert dims["network"] == dims["location"] == dims["elevation"] == ("station",)
        assert cube.get_array("elevation").tolist()[0] == 10
        cells = ("station", "channel")
        assert dims["azimuth"] == dims["serial"] == dims["installed"] == cells
        assert dims["quality"] == (*cells, "time")
        # The empty cell has no value, in the spelling of each type.
        assert cube.get_array("serial").tolist() == [["e", "n", "z"], ["e2", "", "z2"]]
        for name in ("azimuth", "installed", "quality"):
            missing = pd.isnull(cube.get_array(name))
            assert missing[1, 1].all() and missing.sum() == missing[1, 1].size
        assert cube.get_array("azimuth")[1, 2] == 1
        assert cube.get_coord("azimuth").units == get_quantity("degrees")

    def test_integer_coordinate(self):
        """Integers can't say a cell is empty, so they are dropped if one is."""
        with suppress_warnings(action="error"):
            full = _nodal_patch(_COMPLETE, gain=np.arange(6)).unstack(**_TO_CUBE)
        assert full.get_array("gain").tolist() == [[0, 1, 2], [3, 4, 5]]
        patch = _nodal_patch(_INCOMPLETE, gain=np.arange(5), count=[3, 3, 3, 2, 2])
        with pytest.warns(DASCoreWarning, match="dropped associated coordinates: gain"):
            cube = patch.unstack(**_TO_CUBE)
        assert "gain" not in cube.coords.coord_map
        assert cube.get_array("count").tolist() == [3, 2]

    def test_numbers(self):
        """Any dimension can be split, by numbers as by text."""
        distance = get_coord(data=np.arange(12) * 0.5, units="m")
        patch = dc.Patch(
            data=np.arange(36.0).reshape(3, 12),
            coords={
                "time": np.arange(3),
                "distance": distance,
                "line": ("distance", np.arange(12) % 3 * 100),
                "position": ("distance", np.arange(12) // 3 * 2.5),
            },
            dims=("time", "distance"),
        ).set_units(position="ft")
        out = patch.unstack(distance=("line", "position"))
        assert out.shape == (3, 3, 4)
        assert out.get_coord("line").step == 100
        position = out.get_coord("position")
        assert position.step == 2.5 and position.units == get_quantity("ft")
        assert np.array_equal(out.get_array("distance")[1], [0.5, 2, 3.5, 5])
        assert out.get_coord("distance").units == distance.units
        assert np.array_equal(out.data[0, 1], [1, 4, 7, 10])

    def test_dimension_without_labels(self):
        """A dimension without labels leaves no coordinate behind."""
        coords = {"time": np.arange(4), "station": ("x", ["B", "A"])}
        data = np.arange(8).reshape(2, 4)
        patch = dc.Patch(data=data, coords=coords, dims=("x", "time"))
        out = patch.unstack(x="station")
        assert set(out.coords.coord_map) == {"station", "time"}
        assert np.array_equal(out.data, data[::-1])

    @pytest.mark.parametrize(
        ("names", "error", "match"),
        (
            ("stations", UnknownCoordinateError, "stations"),
            (("station", "time"), ParameterError, "already dimensions"),
            (("station", "seed_id"), ParameterError, "already dimensions"),
            (("station", "second"), ParameterError, "run along it.*'time'"),
            (("station", "station"), ParameterError, "different coordinate names"),
            ((), ParameterError, "one or more"),
            ("depth", ParameterError, "not every row has a value"),
        ),
    )
    def test_bad_names(self, names, error, match):
        """A name which can't be a new dimension is refused, saying why."""
        patch = _nodal_patch(_COMPLETE, depth=[np.nan, 1, 2, 3, 4, 5])
        patch = patch.update_coords(second=("time", np.arange(4)))
        with pytest.raises(error, match=match):
            patch.unstack(seed_id=names)

    def test_bad_dimension(self):
        """The keyword is one dimension of the patch."""
        patch = _nodal_patch(_COMPLETE)
        for kwargs in ({}, {"station": "channel"}, {"time": "a", "seed_id": "b"}):
            with pytest.raises(ParameterError, match="exactly one dimension"):
                patch.unstack(**kwargs)

    @pytest.mark.parametrize("extra", ("UU.BZ.02.HHZ", "UU.BZ.01.HHZ"))
    def test_shared_cell(self, extra):
        """Two location codes, or a repeated id, are refused with their rows."""
        patch = _nodal_patch([*_INCOMPLETE, extra])
        match = rf"station=BZ, channel=HHZ.*4 \(UU.BZ.01.HHZ\), 5 \({extra}\)"
        with pytest.raises(ParameterError, match=match):
            patch.unstack(**_TO_CUBE)

    def test_history(self):
        """The call is in the history once, and the input is left as it was."""
        patch = _nodal_patch(_INCOMPLETE)
        before = patch.data.copy()
        cube = patch.unstack(**_TO_CUBE)
        (line,) = cube.attrs.history
        assert line.startswith("unstack(") and "station" in line
        assert np.array_equal(patch.data, before)
        assert not patch.attrs.history

    def test_one_copy(self):
        """The data are copied once, even where cells are empty; a memory guard."""
        patch = _nodal_patch(_INCOMPLETE)
        coords = patch.coords.update(time=np.arange(200_000))
        patch = dc.Patch(data=np.ones(coords.shape), coords=coords)
        tracemalloc.start()
        try:
            cube = patch.unstack(**_TO_CUBE)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert peak < 1.2 * cube.data.nbytes

    def test_dasdae_round_trip(self, tmp_path):
        """Coordinates over two dimensions, blanks included, are stored."""
        cube = _nodal_patch(_INCOMPLETE, azimuth=np.arange(5.0)).unstack(**_TO_CUBE)
        dc.write(cube, tmp_path / "cube.h5", "dasdae")
        out = dc.read(tmp_path / "cube.h5")[0]
        assert out.coords == cube.coords
        assert np.array_equal(out.data, cube.data, equal_nan=True)

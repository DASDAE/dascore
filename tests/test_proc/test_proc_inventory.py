"""Tests for copying inventory metadata onto a patch."""

from __future__ import annotations

import gc
import weakref

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

import dascore as dc
from dascore.core import _spool_inventory
from dascore.core.coords import get_coord
from dascore.core.inventory import (
    Acquisition,
    CoordinateReferenceSystem,
    DistanceMap,
    FiberArray,
    FiberSegment,
    Geometry,
    Inventory,
    Network,
    OpticalMeasurement,
    OpticalPath,
    OpticalPathLabel,
)
from dascore.examples import inventory_patch_pair
from dascore.exceptions import (
    InvalidInventoryError,
    ParameterError,
    PatchError,
    UnitError,
    UnresolvedPatchError,
)
from dascore.models import ArrayLike
from dascore.models.base import model_values
from dascore.proc.inventory import Enrich
from dascore.utils import identity
from dascore.utils.misc import suppress_warnings


@pytest.fixture(scope="module")
def pair():
    """The example patch and the inventory which resolves it."""
    return inventory_patch_pair()


@pytest.fixture(scope="module")
def patch(pair):
    """The example patch."""
    return pair[0]


@pytest.fixture(scope="module")
def inventory(pair):
    """The example inventory."""
    return pair[1]


def _replace_acquisition(inventory, **kwargs):
    """Return the inventory with its one acquisition changed."""
    old = inventory.networks[0].fiber_arrays[0].acquisitions[0]
    return inventory.replace(old, old.new(**kwargs))


def _replace_path(inventory, **kwargs):
    """Return the inventory with its one optical path changed."""
    old = inventory.networks[0].fiber_arrays[0].optical_paths[0]
    return inventory.replace(old, old.new(**kwargs))


class TestResolution:
    """How a patch finds its inventory entry."""

    def test_uses_patch_id(self, patch, inventory):
        """The patch's own id needs no argument."""
        out = patch.enrich(inventory, coords=False)
        assert out.attrs.gauge_length == 10.0

    def test_explicit_id(self, patch, inventory):
        """A patch without an id can be told which entry it is."""
        bare = patch.update_attrs(acquisition_key="")
        out = bare.enrich(inventory, acquisition_key="DAS.R2D1..RAW", coords=False)
        assert out.attrs.gauge_length == 10.0

    def test_no_id_raises(self, patch, inventory):
        """A patch naming no entry cannot be resolved."""
        bare = patch.update_attrs(acquisition_key="")
        with pytest.raises(PatchError, match="no acquisition_key"):
            bare.enrich(inventory)

    def test_disagreeing_id_raises(self, patch, inventory):
        """Two different ids are two different data sources."""
        with pytest.raises(PatchError, match="disagree"):
            patch.enrich(inventory, acquisition_key="DAS.R2D1..OTHER")

    def test_agreeing_id_is_allowed(self, patch, inventory):
        """Repeating the patch's own id is not a disagreement."""
        out = patch.enrich(inventory, acquisition_key="DAS.R2D1..RAW", coords=False)
        assert out.attrs.gauge_length == 10.0

    def test_unknown_id_raises(self, patch, inventory):
        """An id the inventory does not contain resolves to nothing."""
        with pytest.raises(UnresolvedPatchError, match="resolves to 0"):
            patch.update_attrs(acquisition_key="XX.R2D1..RAW").enrich(inventory)

    def test_time_with_time_axis_raises(self, patch, inventory):
        """A patch with a real time axis already says when it was recorded."""
        with pytest.raises(PatchError, match="does not also accept a time"):
            patch.enrich(inventory, time="2017-09-18")

    def test_time_without_time_axis(self, patch, inventory):
        """A lag-time patch resolves at an explicit instant."""
        lags = patch.get_coord("time").values - patch.get_coord("time").min()
        relative = patch.update_coords(time=lags)
        out = relative.enrich(inventory, time="2017-09-18", coords=False)
        assert out.attrs.gauge_length == 10.0

    def test_no_time_and_no_axis_raises(self, patch, inventory):
        """Without either, no epoch can be chosen."""
        lags = patch.get_coord("time").values - patch.get_coord("time").min()
        relative = patch.update_coords(time=lags)
        with pytest.raises(PatchError, match="no physical time coordinate"):
            relative.enrich(inventory)

    def test_straddling_epoch_raises(self, patch, inventory):
        """Acquisition metadata is scalar per patch, so a straddle has two."""
        old = inventory.networks[0].fiber_arrays[0]
        acq = old.acquisitions[0]
        middle = patch.get_coord("time").values[len(patch.get_coord("time")) // 2]
        first = acq.new(time_max=middle, gauge_length=10.0)
        second = acq.new(time_min=middle, gauge_length=20.0)
        split = inventory.replace(old, old.new(acquisitions=(first, second)))
        with pytest.raises(PatchError, match="spans a change of acquisition"):
            patch.enrich(split, coords=False)

    def test_straddling_an_unchanged_acquisition(self, patch, inventory):
        """A network epoch inside the patch, repeating its acquisition, is no change."""
        network = inventory.networks[0]
        middle = patch.get_coord("time").values[len(patch.get_coord("time")) // 2]
        epochs = (network.new(time_max=middle), network.new(time_min=middle))
        split = inventory.new(networks=epochs).check()
        assert patch.enrich(split, coords=False).attrs.gauge_length == 10.0


class TestAttrs:
    """What blanket and named attr requests copy."""

    def test_blanket_copies_system_facts(self, patch, inventory):
        """The fields the inventory is authoritative for, under its names."""
        attrs = patch.enrich(inventory, coords=False).attrs
        assert attrs.gauge_length == 10.0
        assert attrs.pulse_width == 1e-8
        assert attrs.get("interrogator.serial_number") == "sn-1"
        assert attrs.get("interrogator.model") == "FI-1"

    def test_blanket_excludes_coord_redundant(self, patch, inventory):
        """The coordinates already state these, and decimating changes them."""
        decimated = patch.decimate(time=2)
        out = decimated.enrich(inventory, coords=False)
        assert "sample_rate" not in dict(out.attrs)
        assert "spatial_interval" not in dict(out.attrs)

    def test_named_coord_redundant_restores(self, patch, inventory):
        """Naming one asks for the as-acquired value, as for data state."""
        out = patch.enrich(inventory, attrs=("sample_rate",), coords=False)
        assert out.attrs.sample_rate == 250.0

    def test_blanket_excludes_data_state(self, patch, inventory):
        """Processing owns the data trio; blanket enrich must not undo it."""
        processed = patch.update_attrs(data_type="strain_rate")
        out = processed.enrich(inventory, coords=False)
        assert out.attrs.data_type == "strain_rate"

    def test_named_data_state_restores(self, patch, inventory):
        """Naming one asks for it; who wins a disagreement is `conflict`."""
        processed = patch.update_attrs(data_type="strain_rate")
        kwargs = dict(attrs=("data_type",), coords=False)
        out = processed.enrich(inventory, conflict="keep_first", **kwargs)
        assert out.attrs.data_type == "strain_rate"
        out = processed.enrich(inventory, conflict="keep_last", **kwargs)
        assert out.attrs.data_type == "velocity"

    def test_blanket_copies_data_category(self, patch, inventory):
        """The instrument family is a system fact, not a data state. See #1043."""
        bare = patch.update_attrs(data_category="")
        assert bare.enrich(inventory, coords=False).attrs.data_category == "DAS"

    def test_a_stated_data_category_is_settled_by_conflict(self, patch, inventory):
        """Now that it is copied, it disagrees like any other attr."""
        stated = patch.update_attrs(data_category="DTS")
        kwargs = dict(coords=False)
        keep_first = stated.enrich(inventory, conflict="keep_first", **kwargs)
        assert keep_first.attrs.data_category == "DTS"
        keep_last = stated.enrich(inventory, conflict="keep_last", **kwargs)
        assert keep_last.attrs.data_category == "DAS"
        dropped = stated.enrich(inventory, conflict="drop", **kwargs)
        assert not dict(dropped.attrs).get("data_category")
        with pytest.raises(PatchError, match="inventory says"):
            stated.enrich(inventory, conflict="raise", **kwargs)

    def test_attrs_false(self, patch, inventory):
        """No attrs are copied when none are wanted."""
        out = patch.enrich(inventory, attrs=False, coords=False)
        assert "gauge_length" not in dict(out.attrs)

    def test_missing_named_attr_raises(self, patch, inventory):
        """A name the inventory does not define is an error by default."""
        with pytest.raises(PatchError, match="defines no 'pulse_rate'"):
            patch.enrich(inventory, attrs=("pulse_rate",), coords=False)

    def test_missing_named_attr_null(self, patch, inventory):
        """It can instead be filled with the missing marker."""
        out = patch.enrich(
            inventory, attrs=("pulse_rate",), coords=False, on_missing="null"
        )
        assert np.isnan(out.attrs.pulse_rate)

    def test_missing_named_attr_ignore(self, patch, inventory):
        """Or omitted entirely."""
        out = patch.enrich(
            inventory, attrs=("pulse_rate",), coords=False, on_missing="ignore"
        )
        assert "pulse_rate" not in dict(out.attrs)

    def test_missing_named_attr_warn(self, patch, inventory):
        """Or omitted with a warning, the middle of the shared vocabulary."""
        with pytest.warns(UserWarning, match="defines no 'pulse_rate'"):
            out = patch.enrich(
                inventory, attrs=("pulse_rate",), coords=False, on_missing="warn"
            )
        assert "pulse_rate" not in dict(out.attrs)

    @pytest.mark.parametrize("kwargs", [{"attrs": None}, {"coords": None}])
    def test_none_is_not_the_off_switch(self, patch, inventory, kwargs):
        """False turns a half off; None is no longer a second spelling."""
        with pytest.raises(ParameterError, match="pass False to copy none"):
            patch.enrich(inventory, **kwargs)

    def test_adds_nothing_unasked(self, patch, inventory):
        """Enrich never leaves the patch holding inventory state."""
        out = patch.enrich(inventory, attrs=False, coords=False)
        assert dict(out.attrs.drop("history")) == dict(patch.attrs.drop("history"))

    def test_identity_and_native_untouched(self, patch, inventory):
        """acquisition_key and tag belong to the patch, not the inventory."""
        out = patch.enrich(inventory, coords=False)
        assert out.attrs.acquisition_key == patch.attrs.acquisition_key
        assert out.attrs.tag == patch.attrs.tag


class TestConflicts:
    """How disagreements between patch and inventory are settled."""

    def test_default_raises(self, patch, inventory):
        """A header disagreeing with the inventory is refused by default."""
        stale = patch.update_attrs(gauge_length=99.0)
        with pytest.raises(PatchError, match="inventory says"):
            stale.enrich(inventory, coords=False)

    def test_rounding_noise_agrees(self, patch, inventory):
        """A float32 or unit-converted header equal up to rounding agrees."""
        noisy = patch.update_attrs(gauge_length=np.float32(10.000001))
        out = noisy.enrich(inventory, coords=False)
        assert out.attrs.gauge_length == noisy.attrs.gauge_length

    def test_keep_first_prefers_the_patch(self, patch, inventory):
        """The patch stated it first, so it keeps it. See #1043."""
        stale = patch.update_attrs(gauge_length=99.0)
        out = stale.enrich(inventory, coords=False, conflict="keep_first")
        assert out.attrs.gauge_length == 99.0

    def test_keep_last_prefers_inventory(self, patch, inventory):
        """The inventory is asked to correct the file, so it wins."""
        stale = patch.update_attrs(gauge_length=99.0)
        out = stale.enrich(inventory, coords=False, conflict="keep_last")
        assert out.attrs.gauge_length == 10.0

    def test_an_unset_attr_is_filled_either_way(self, patch, inventory):
        """Filling an empty attr is not a disagreement, so both fill it."""
        for conflict in ("keep_first", "keep_last"):
            out = patch.enrich(inventory, coords=False, conflict=conflict)
            assert out.attrs.gauge_length == 10.0

    def test_a_bad_conflict_is_refused(self, patch, inventory):
        """The vocabulary is closed, so a typo says so."""
        with pytest.raises(ParameterError, match="must be one of"):
            patch.enrich(inventory, coords=False, conflict="keep_both")

    def test_raise_names_both_values(self, patch, inventory):
        """The misresolution guard says what disagreed and how."""
        stale = patch.update_attrs(gauge_length=99.0)
        with pytest.raises(PatchError, match=r"99\.0.*10\.0"):
            stale.enrich(inventory, coords=False, conflict="raise")

    def test_drop_removes_the_attr(self, patch, inventory):
        """A dropped conflict leaves neither value behind."""
        stale = patch.update_attrs(gauge_length=99.0)
        out = stale.enrich(inventory, coords=False, conflict="drop")
        assert "gauge_length" not in dict(out.attrs)

    def test_equal_values_are_not_conflicts(self, patch, inventory):
        """Agreement is not disagreement, whatever the policy."""
        agreeing = patch.update_attrs(gauge_length=10.0)
        out = agreeing.enrich(inventory, coords=False, conflict="raise")
        assert out.attrs.gauge_length == 10.0

    def test_filling_is_not_a_conflict(self, patch, inventory):
        """An unset attr is filled under the default, which raises otherwise."""
        out = patch.enrich(inventory, coords=False)
        assert out.attrs.gauge_length == 10.0

    def test_re_enrich_is_a_refresh(self, patch, inventory):
        """
        Enriching twice is not an error and changes nothing.

        Nothing but what the decorator maintains, that is: doing it twice
        is two operations, so `data_id` says so even though every
        attr it copied is the one it copied the first time.
        """
        once = patch.enrich(inventory, coords=False)
        twice = once.enrich(inventory, coords=False)
        managed = ("history", "data_id")
        assert dict(twice.attrs.drop(*managed)) == dict(once.attrs.drop(*managed))
        assert twice.attrs.data_id != once.attrs.data_id

    def test_bad_conflicts_raises(self, patch, inventory):
        """The flag shares chunking's vocabulary and its validation."""
        with pytest.raises(ParameterError, match="conflict"):
            patch.enrich(inventory, conflict="whatever")

    def test_bad_on_missing_raises(self, patch, inventory):
        """An unknown policy is a caller error, not a silent default."""
        with pytest.raises(ParameterError, match="on_missing"):
            patch.enrich(inventory, on_missing="whatever")


class TestChannelResolution:
    """Placing the patch's channels on the optical path."""

    def test_distance_map_maps_instrument_meters(self, patch, inventory):
        """The measured map moves the interrogator's axis onto the path."""
        out = patch.enrich(inventory, attrs=False, coords=("x",))
        assert len(out.get_coord("x")) == len(patch.get_coord("distance"))

    def test_channel_map_needs_a_channel_coord(self, patch, inventory):
        """A channel-axis map has nothing to read on a meters patch."""
        channel_map = _replace_acquisition(
            inventory,
            distance_map=DistanceMap(channel=(0.0,), optical_distance=(100.0,)),
        )
        with pytest.raises(PatchError, match=r"\['channel'\]"):
            patch.enrich(channel_map, attrs=False, coords=("x",))

    def test_channel_map_with_a_channel_coord(self, patch, inventory):
        """Given channel numbers, a one-point channel map resolves them."""
        channel_map = _replace_acquisition(
            inventory,
            distance_map=DistanceMap(channel=(0.0,), optical_distance=(100.0,)),
        )
        channels = np.arange(len(patch.get_coord("distance")))
        with_channel = patch.update_coords(channel=("distance", channels))
        out = with_channel.enrich(channel_map, attrs=False, coords=("zone",))
        assert out.get_coord("zone").values[0] == "north"

    def test_channel_codes_are_not_positions(self, patch, inventory):
        """Text channels, as seismic readers give, are refused or passed over."""
        both = DistanceMap(
            channel=(0.0, 299.0),
            acquisition_distance=(0.0, 299.0),
            optical_distance=(100.0, 399.0),
        )
        codes = np.array([f"{x:03d}" for x in range(len(patch.get_coord("distance")))])
        coded = patch.update_coords(channel=("distance", codes))
        # The map reads the distances, not the codes beside them.
        mapped = _replace_acquisition(inventory, distance_map=both)
        expected = patch.enrich(mapped, attrs=False, coords=("zone",))
        out = coded.enrich(mapped, attrs=False, coords=("zone",))
        assert np.array_equal(out.get_array("zone"), expected.get_array("zone"))
        seismic = coded.rename_coords(distance="seed_id")
        with pytest.raises(PatchError, match=r"'channel'.*these values are text"):
            seismic.enrich(mapped, attrs=False, coords=("zone",))

    def test_axis_follows_the_patch(self, patch, inventory):
        """A map written in both coordinates is read on the one present."""
        both = _replace_acquisition(
            inventory,
            distance_map=DistanceMap(
                channel=(0.0, 299.0),
                acquisition_distance=(0.0, 299.0),
                optical_distance=(100.0, 399.0),
            ),
        )
        by_meters = patch.enrich(both, attrs=False, coords=("zone",))
        channels = np.arange(len(patch.get_coord("distance")))
        by_channel = patch.update_coords(channel=("distance", channels)).enrich(
            both, attrs=False, coords=("zone",)
        )
        assert list(by_meters.get_coord("zone").values) == list(
            by_channel.get_coord("zone").values
        )

    def test_optical_distance_is_requestable(self, patch, inventory):
        """The path axis can be added once it does not collide."""
        renamed = patch.rename_coords(distance="acquisition_distance")
        out = renamed.enrich(inventory, attrs=False, coords=("distance",))
        assert out.get_coord("distance").min() == 100.0

    def test_distance_collision_raises(self, patch, inventory):
        """Overwriting the mapped axis would break the next resolution."""
        match = r"will not overwrite.*rename_coords\(distance='acquisition_distance'\)"
        with pytest.raises(PatchError, match=match):
            patch.enrich(inventory, attrs=False, coords=("distance",))


class TestCoordinateUnits:
    """The map reads its axis in its own units, not the patch's."""

    def test_feet_place_the_same_channels(self, patch, inventory):
        """Restating the axis in feet moves no channel along the fiber."""
        in_meters = patch.enrich(inventory)
        in_feet = patch.convert_units(distance="ft").enrich(inventory)
        for name in ("zone", "x", "y", "z"):
            first = in_meters.get_array(name)
            second = in_feet.get_array(name)
            if np.issubdtype(first.dtype, np.floating):
                assert np.allclose(first, second, equal_nan=True)
            else:
                assert np.array_equal(first, second)

    def test_incompatible_units_raise(self, patch, inventory):
        """A coordinate which is not a length cannot be a distance."""
        seconds = patch.set_units(distance="s")
        with pytest.raises(UnitError, match="acquisition_distance"):
            seconds.enrich(inventory, attrs=False, coords=("zone",))

    def test_a_channel_axis_ignores_units(self, patch, inventory):
        """Channel numbers count channels, so they state no unit."""
        channel_map = _replace_acquisition(
            inventory,
            distance_map=DistanceMap(channel=(0.0,), optical_distance=(100.0,)),
        )
        channels = np.arange(len(patch.get_coord("distance")))
        with_channel = patch.update_coords(channel=("distance", channels))
        bare = with_channel.enrich(channel_map, attrs=False, coords=("zone",))
        with_units = with_channel.set_units(channel="ft").enrich(
            channel_map, attrs=False, coords=("zone",)
        )
        assert np.array_equal(bare.get_array("zone"), with_units.get_array("zone"))


class TestGeometryColumns:
    """A geometry column which is not a position still reaches the patch."""

    @staticmethod
    def _with_depth(inventory, **kwargs):
        """Add a borehole-depth column over part of the path."""
        segment = Geometry(
            name="hole",
            optical_distance=(100.0, 200.0),
            columns={"borehole_depth": (0.0, 100.0)},
            units={"borehole_depth": "m"},
            **kwargs,
        )
        path = inventory.networks[0].fiber_arrays[0].optical_paths[0]
        return _replace_path(inventory, geometry=(*path.geometry, segment))

    def test_a_column_becomes_a_coordinate(self, patch, inventory):
        """With the units the segment states for it."""
        inv = self._with_depth(inventory)
        out = patch.enrich(inv, attrs=False, coords=("borehole_depth",))
        coord = out.get_coord("borehole_depth")
        # Channel 0 is path distance 100, the top of the hole.
        assert coord.values[0] == 0.0
        assert coord.units is not None and "m" in str(coord.units)

    def test_uncovered_channels_are_nan(self, patch, inventory):
        """The column covers 100 to 200; the path runs to 400."""
        inv = self._with_depth(inventory)
        out = patch.enrich(inv, attrs=False, coords=("borehole_depth",))
        values = out.get_coord("borehole_depth").values
        assert not np.isnan(values[0])
        assert np.isnan(values[-1])

    def test_a_blanket_request_includes_it(self, patch, inventory):
        """It is one of the things the path says about a channel."""
        inv = self._with_depth(inventory)
        out = patch.enrich(inv, attrs=False)
        assert "borehole_depth" in set(out.coords.coord_map)

    def test_get_names_lists_it(self, inventory):
        """So a reader can find it without opening the CSV."""
        inv = self._with_depth(inventory)
        assert "borehole_depth" in inv.get_names().coords

    def test_selection_trims_channels(self, patch, inventory):
        """Selecting on a column is selecting on the fiber it describes."""
        inv = self._with_depth(inventory)
        spool = dc.spool(patch).attach_inventory(inv)
        out = spool.select(borehole_depth=(0, 50))[0]
        depth = out.get_coord("distance")
        # 100 to 150 m of path is the upper half of the hole, and the
        # acquisition maps path distance 100 onto channel 0.
        assert depth.max() < patch.get_coord("distance").max()

    def test_an_axis_is_missing_where_nothing_places_the_fiber(self, patch, inventory):
        """Geometry which measures but does not place defines no axis."""
        segment = Geometry(
            name="hole",
            optical_distance=(100.0, 200.0),
            columns={"borehole_depth": (0.0, 100.0)},
        )
        inv = _replace_path(inventory, geometry=(segment,))
        with pytest.raises(PatchError, match="defines no 'x'"):
            patch.enrich(inv, attrs=False, coords=("x",))
        # And a blanket request does not offer one either.
        out = patch.enrich(inv, attrs=False)
        assert "x" not in set(out.coords.coord_map)
        assert "borehole_depth" in set(out.coords.coord_map)

    def test_a_column_does_not_bridge_segments(self, patch, inventory):
        """Two holes are two holes, and the fiber between them is neither."""
        first = Geometry(
            name="hole 1",
            optical_distance=(100.0, 150.0),
            columns={"borehole_depth": (0.0, 50.0)},
        )
        second = Geometry(
            name="hole 2",
            optical_distance=(300.0, 350.0),
            columns={"borehole_depth": (0.0, 50.0)},
        )
        path = inventory.networks[0].fiber_arrays[0].optical_paths[0]
        inv = _replace_path(inventory, geometry=(*path.geometry, first, second))
        out = patch.enrich(inv, attrs=False, coords=("borehole_depth",))
        values = out.get_coord("borehole_depth").values
        assert not np.isnan(values[10])  # in the first hole
        assert not np.isnan(values[200])  # channel 200 is the top of the second
        assert np.isnan(values[100])  # between them, and in neither


class TestCoords:
    """What the optical path projects onto the patch."""

    def test_blanket_adds_geometry_and_groups(self, patch, inventory):
        """A blanket request copies what the path says about each channel."""
        out = patch.enrich(inventory, attrs=False)
        names = set(out.coords.coord_map)
        assert {"x", "y", "z", "zone", "noisy"}.issubset(names)

    def test_blanket_names_axes_after_the_crs(self, patch, inventory):
        """A blanket request names positions as the CRS does. See #1381."""
        crs = CoordinateReferenceSystem(
            authority="EPSG",
            code="2056",
            coordinate_labels=("easting", "northing", "elevation"),
            units=("m", "m", "m"),
        )
        inv = inventory.new(coordinate_reference_system=crs)
        out = patch.enrich(inv, attrs=False)
        names = set(out.coords.coord_map)
        assert {"easting", "northing", "elevation"}.issubset(names)
        assert not {"x", "y", "z"} & names
        # The canonical spellings stay available by name, with the same values.
        named = patch.enrich(inv, attrs=False, coords=("x",))
        assert np.array_equal(
            named.get_array("x"), out.get_array("easting"), equal_nan=True
        )

    def test_blanket_keeps_canonical_names_for_the_default_crs(self, patch, inventory):
        """The default CRS keeps x, y, z, stated or not: equal inventories agree."""
        stated = inventory.new(coordinate_reference_system=CoordinateReferenceSystem())
        for inv in (inventory, stated):
            names = set(patch.enrich(inv, attrs=False).coords.coord_map)
            assert {"x", "y", "z"}.issubset(names)
            assert not {"longitude", "latitude"} & names

    def test_blanket_label_naming_another_axis(self, patch, inventory):
        """A label naming another canonical axis falls back to its own name."""
        crs = CoordinateReferenceSystem(
            authority="local",
            code="section",
            coordinate_labels=("x", "z"),
            units=("m", "m"),
        )
        old = inventory.networks[0].fiber_arrays[0].optical_paths[0]
        geometry = tuple(
            segment.new(
                columns={k: v for k, v in segment.columns.items() if k in ("x", "y")}
            )
            for segment in old.geometry
        )
        inv = inventory.new(coordinate_reference_system=crs).replace(
            old, old.new(geometry=geometry)
        )
        names = set(patch.enrich(inv, attrs=False).coords.coord_map)
        assert {"x", "y"}.issubset(names)
        assert "z" not in names

    def test_blanket_adds_coupling(self, patch, inventory):
        """How a channel is coupled is a per-channel fact. See #1043."""
        out = patch.enrich(inventory, attrs=False)
        named = patch.enrich(inventory, attrs=False, coords=("coupling",))
        assert "coupling" in set(out.coords.coord_map)
        blanket, by_name = (x.get_array("coupling") for x in (out, named))
        assert np.all(blanket == by_name)
        # Which is what makes the grouted-versus-hanging comparison a select.
        selected = out.select(coupling=blanket[0])
        assert set(np.unique(selected.get_array("coupling"))) == {blanket[0]}

    def test_a_patch_coupling_coordinate_collides(self, patch, inventory):
        """A blanket name the patch already holds is a collision, as ever."""
        held = patch.update_coords(
            coupling=("distance", np.full(patch.coord_shapes["distance"], "mine"))
        )
        with pytest.raises(PatchError, match="already has a 'coupling'"):
            held.enrich(inventory, attrs=False)
        # Naming the coordinates wanted is the way past it, as it is for
        # a label group of the same name.
        out = held.enrich(inventory, attrs=False, coords=("x", "y", "z"))
        assert np.all(out.get_array("coupling") == "mine")

    def test_re_enriching_coupling_is_a_refresh(self, patch, inventory):
        """The projection agreeing with itself is not a collision."""
        once = patch.enrich(inventory, attrs=False)
        assert np.array_equal(
            once.enrich(inventory, attrs=False).get_array("coupling"),
            once.get_array("coupling"),
        )

    def test_blanket_without_coupling(self, patch, inventory):
        """A path stating no coupling conditions projects none."""
        inv = _replace_path(inventory, coupling=())
        out = patch.enrich(inv, attrs=False)
        assert "coupling" not in set(out.coords.coord_map)

    def test_blanket_adds_buffer_type(self, patch, inventory):
        """A stated buffer type is copied per segment under its short name."""
        segments = (
            FiberSegment(distance_min=0.0, distance_max=250.0, buffer_type="bare"),
            FiberSegment(
                distance_min=250.0, distance_max=500.0, buffer_type="loose_tube"
            ),
        )
        inv = _replace_path(inventory, optical_components=segments)
        out = patch.enrich(inv, attrs=False)
        values = out.get_array("buffer_type")
        assert values[0] == "bare" and values[-1] == "loose_tube"
        named = patch.enrich(
            inv, attrs=False, coords=("optical_components.buffer_type",)
        )
        assert np.all(named.get_array("optical_components.buffer_type") == values)
        selected = out.select(buffer_type="loose_tube")
        assert set(np.unique(selected.get_array("buffer_type"))) == {"loose_tube"}

    def test_blanket_without_buffer_type(self, patch, inventory):
        """A path stating no buffer type projects none."""
        out = patch.enrich(inventory, attrs=False)
        assert "buffer_type" not in set(out.coords.coord_map)

    def test_coords_false(self, patch, inventory):
        """No coordinates are added when none are wanted."""
        out = patch.enrich(inventory, attrs=False, coords=False)
        assert set(out.coords.coord_map) == set(patch.coords.coord_map)

    def test_categorical_group(self, patch, inventory):
        """A string group is single valued, with None where uncovered."""
        out = patch.enrich(inventory, attrs=False, coords=("zone",))
        values = out.get_coord("zone").values
        assert values[0] == "north" and values[-1] == "south"

    def test_membership_group(self, patch, inventory):
        """A membership group is False where uncovered, never null."""
        out = patch.enrich(inventory, attrs=False, coords=("noisy",))
        values = out.get_coord("noisy").values
        assert values.dtype == bool
        assert not values[0] and values[len(values) // 2]

    def test_numeric_group(self, patch, inventory):
        """A numeric group carries NaN where uncovered."""
        labels = (
            OpticalPathLabel(
                distance_min=100.0, distance_max=200.0, group="frost", value=1.5
            ),
        )
        inv = _replace_path(inventory, labels=labels)
        out = patch.enrich(inv, attrs=False, coords=("frost",))
        values = out.get_coord("frost").values
        assert values[0] == 1.5
        assert np.isnan(values[-1])

    def test_track_field(self, patch, inventory):
        """Qualified names project one field of a typed track."""
        out = patch.enrich(inventory, attrs=False, coords=("coupling.medium",))
        values = out.get_coord("coupling.medium").values
        # A string coordinate has no null, so uncovered channels are empty.
        assert values[0] == "soil" and values[-1] == ""

    def test_component_field(self, patch, inventory):
        """Component intervals come from the cumulative layout."""
        out = patch.enrich(inventory, attrs=False, coords=("optical_components.name",))
        assert out.get_coord("optical_components.name").values[0] == "cable"

    def test_coordinate_alias(self, patch, inventory):
        """A label the CRS defines resolves to its canonical axis."""
        out = patch.enrich(inventory, attrs=False, coords=("latitude", "longitude"))
        assert out.get_coord("longitude").values[0] == -117.0

    def test_unknown_alias_is_missing(self, patch, inventory):
        """A label this CRS does not define is a name with no answer.

        It goes through on_missing like any other, rather than raising an
        inventory error the policy cannot intercept.
        """
        with pytest.raises(PatchError, match="defines no 'northing'"):
            patch.enrich(inventory, attrs=False, coords=("northing",))
        out = patch.enrich(
            inventory, attrs=False, coords=("northing",), on_missing="ignore"
        )
        assert "northing" not in set(out.coords.coord_map)

    def test_depth_alias(self, patch, inventory):
        """A depth-labeled CRS resolves depth like any other label."""
        crs = CoordinateReferenceSystem(
            coordinate_labels=("longitude", "latitude", "depth"),
            units=("degree", "degree", "meter"),
        )
        inv = inventory.new(coordinate_reference_system=crs)
        out = patch.enrich(inv, attrs=False, coords=("depth",))
        assert out.get_coord("depth").values[0] == 1500.0

    def test_existing_coord_collision_raises(self, patch, inventory):
        """A group may not silently replace a coordinate the patch has."""
        collides = patch.update_coords(
            zone=("distance", np.zeros(len(patch.get_coord("distance"))))
        )
        with pytest.raises(PatchError, match="already has a 'zone'"):
            collides.enrich(inventory, attrs=False, coords=("zone",))

    def test_missing_coord_raises(self, patch, inventory):
        """A group the path does not define is an error by default."""
        with pytest.raises(PatchError, match="defines no 'nope'"):
            patch.enrich(inventory, attrs=False, coords=("nope",))

    @pytest.mark.parametrize("on_missing", ["warn", "ignore", "null"])
    def test_missing_coord_keeps_the_patch_coord(self, patch, inventory, on_missing):
        """A name the path does not define leaves the patch's coordinate alone."""
        own = np.arange(len(patch.get_coord("distance")), dtype=float)
        held = patch.update_coords(nope=("distance", own))
        with suppress_warnings(UserWarning, message="The inventory defines no 'nope'"):
            out = held.enrich(
                inventory, attrs=False, coords=("nope",), on_missing=on_missing
            )
        assert np.array_equal(out.get_coord("nope").values, own)

    def test_uncovered_channels_keep_the_patch_coord(self, patch, inventory):
        """Channels the inventory leaves unset keep what the patch states."""
        medium = patch.enrich(inventory, attrs=False, coords=("coupling.medium",))
        projected = medium.get_coord("coupling.medium").values
        assert "" in projected  # the path covers only part of the patch
        own = np.full(len(projected), "soil")
        held = patch.update_coords(**{"coupling.medium": ("distance", own)})
        out = held.enrich(inventory, attrs=False, coords=("coupling.medium",))
        assert np.array_equal(out.get_coord("coupling.medium").values, own)

    def test_wholly_uncovered_patch_keeps_its_coord(self, patch, inventory):
        """An inventory stating nothing for any channel leaves the coord alone."""
        name = "coupling.medium"
        projected = patch.enrich(inventory, attrs=False, coords=(name,))
        unset = projected.get_coord(name).values == ""
        assert unset.any() and not unset.all()
        outside = patch.select(distance=unset)
        own = np.full(len(outside.get_coord("distance")), "soil")
        held = outside.update_coords(**{name: ("distance", own)})
        out = held.enrich(inventory, attrs=False, coords=(name,))
        assert out.get_coord(name) == held.get_coord(name)

    def test_unset_patch_channels_are_filled(self, patch, inventory):
        """The inventory fills the channels the patch leaves unset."""
        full = patch.enrich(inventory, attrs=False, coords=("x",)).get_coord("x")
        partial = full.values.copy()
        partial[: len(partial) // 2] = np.nan
        held = patch.update_coords(
            x=("distance", get_coord(data=partial, units=full.units))
        )
        out = held.enrich(inventory, attrs=False, coords=("x",))
        assert np.array_equal(out.get_coord("x").values, full.values, equal_nan=True)

    def test_unitless_unset_patch_coord_is_replaced(self, patch, inventory):
        """A patch coordinate with every channel unset takes the inventory's."""
        full = patch.enrich(inventory, attrs=False, coords=("x",)).get_coord("x")
        assert full.units is not None
        held = patch.update_coords(x=("distance", np.full(len(full), np.nan)))
        out = held.enrich(inventory, attrs=False, coords=("x",))
        assert out.get_coord("x") == full

    def test_rounding_noise_is_a_refresh(self, patch, inventory):
        """Float values within rounding of the inventory's keep the patch's."""
        full = patch.enrich(inventory, attrs=False, coords=("x",)).get_coord("x")
        noisy = full.values * (1 + 1e-12)
        assert not np.array_equal(noisy, full.values)
        held = patch.update_coords(
            x=("distance", get_coord(data=noisy, units=full.units))
        )
        out = held.enrich(inventory, attrs=False, coords=("x",))
        assert np.array_equal(out.get_coord("x").values, noisy)

    def test_float_difference_beyond_rounding_disagrees(self, patch, inventory):
        """A float value off by more than rounding is a real disagreement."""
        full = patch.enrich(inventory, attrs=False, coords=("x",)).get_coord("x")
        off = full.values.copy()
        off[0] *= 1 + 1e-3
        assert off[0] != full.values[0]
        held = patch.update_coords(
            x=("distance", get_coord(data=off, units=full.units))
        )
        with pytest.raises(PatchError, match="already has a 'x'"):
            held.enrich(inventory, attrs=False, coords=("x",))

    def test_object_strings_with_gaps_are_filled(self, patch, inventory):
        """A string coordinate held as objects with None gaps still merges."""
        name = "coupling.medium"
        full = patch.enrich(inventory, attrs=False, coords=(name,)).get_coord(name)
        gappy = full.values.astype(object)
        gappy[gappy == ""] = None
        gappy[np.flatnonzero(gappy != None)[:5]] = None  # noqa: E711
        held = patch.update_coords(**{name: ("distance", gappy)})
        out = held.enrich(inventory, attrs=False, coords=(name,))
        merged = out.get_coord(name).values
        assert set(merged[full.values != ""]) == {"soil"}

    def test_complementary_values_of_another_kind_disagree(self, patch, inventory):
        """Numbers where the inventory states strings are not merged into them."""
        name = "coupling.medium"
        projected = patch.enrich(inventory, attrs=False, coords=(name,))
        unset = projected.get_coord(name).values == ""
        own = np.where(unset, 1.0, np.nan)
        held = patch.update_coords(**{name: ("distance", own)})
        with pytest.raises(PatchError, match=f"already has a '{name}'"):
            held.enrich(inventory, attrs=False, coords=(name,))

    def test_coord_on_another_dim_is_not_merged(self, patch, inventory):
        """Matching length is not matching channels; another dim disagrees."""
        full = patch.enrich(inventory, attrs=False, coords=("x",)).get_coord("x")
        partial = full.values.copy()
        partial[:10] = np.nan
        short = patch.select(time=(0, len(partial)), samples=True)
        held = short.update_coords(
            x=("time", get_coord(data=partial, units=full.units))
        )
        with pytest.raises(PatchError, match="already has a 'x'"):
            held.enrich(inventory, attrs=False, coords=("x",))

    @pytest.mark.parametrize("on_missing", ["ignore", "null"])
    def test_no_path_honors_on_missing(self, patch, inventory, on_missing):
        """With no valid path, a named coordinate is missing like any other."""
        array = inventory.networks[0].fiber_arrays[0]
        no_path = inventory.replace(array, array.new(optical_paths=()))
        out = patch.enrich(
            no_path, attrs=False, coords=("nope",), on_missing=on_missing
        )
        assert ("nope" in out.coords.coord_map) == (on_missing == "null")

    def test_missing_coord_null(self, patch, inventory):
        """It can instead be filled with the missing marker."""
        out = patch.enrich(inventory, attrs=False, coords=("nope",), on_missing="null")
        assert np.isnan(out.get_coord("nope").values).all()

    def test_blanket_without_geometry(self, patch, inventory):
        """A path with no geometry has no axes to project."""
        inv = _replace_path(inventory, geometry=())
        out = patch.enrich(inv, attrs=False)
        assert "x" not in set(out.coords.coord_map)
        assert "zone" in set(out.coords.coord_map)

    def test_point_markers_cover_nothing(self, patch, inventory):
        """A label marking a spot documents it without covering it."""
        labels = (
            OpticalPathLabel(
                distance_min=150.0, distance_max=150.0, group="zone", value="clamp"
            ),
        )
        inv = _replace_path(inventory, labels=labels)
        out = patch.enrich(inv, attrs=False, coords=("zone",))
        values = out.get_coord("zone").values
        # Nothing is covered, so every channel takes the empty marker.
        assert (values == "").all()


class TestNoOpticalPath:
    """An acquisition may have no path at the patch's time."""

    @pytest.fixture(scope="class")
    def pathless(self, inventory):
        """The inventory with its optical path removed."""
        array = inventory.networks[0].fiber_arrays[0]
        return inventory.replace(array, array.new(optical_paths=()))

    def test_blanket_coords_are_empty(self, patch, pathless):
        """There is nothing to project, which is not an error."""
        out = patch.enrich(pathless, attrs=False)
        assert set(out.coords.coord_map) == set(patch.coords.coord_map)

    def test_named_coords_raise(self, patch, pathless):
        """A named request cannot be honored and says so."""
        with pytest.raises(PatchError, match="No optical path") as info:
            patch.enrich(pathless, attrs=False, coords=("zone",))
        assert repr(patch.attrs.acquisition_key) in str(info.value)

    def test_attrs_still_copy(self, patch, pathless):
        """The acquisition's own facts do not depend on a path."""
        out = patch.enrich(pathless, coords=False)
        assert out.attrs.gauge_length == 10.0


class TestNoInterrogator:
    """The interrogator is optional, like every other resource."""

    def test_blanket_skips_absent_interrogator(self, patch, inventory):
        """Absent facts are absent, not empty strings."""
        inv = _replace_acquisition(inventory, interrogator=None)
        out = patch.enrich(inv, coords=False)
        assert "interrogator.serial_number" not in dict(out.attrs)
        assert out.attrs.gauge_length == 10.0


class TestExampleIsUsable:
    """The shared example pair is a working inventory."""

    def test_example_resolves(self):
        """It is checked, and its patch resolves against it."""
        patch, inventory = inventory_patch_pair()
        assert isinstance(inventory, Inventory)
        context = inventory.resolve(patch.attrs.acquisition_key, time=None)
        assert isinstance(context.acquisition, Acquisition)
        assert isinstance(context.optical_path, OpticalPath)
        assert isinstance(context.fiber_array, FiberArray)
        assert isinstance(context.network, Network)


class TestEdgeCases:
    """Paths through enrich which only unusual inventories reach."""

    def test_straddling_path_epoch_raises(self, patch, inventory):
        """A fiber which breaks mid-recording splits the patch's context."""
        array = inventory.networks[0].fiber_arrays[0]
        path = array.optical_paths[0]
        time = patch.get_coord("time")
        middle = time.values[len(time) // 2]
        first = path.new(time_max=middle)
        second = path.new(time_min=middle, name="repaired")
        split = inventory.replace(array, array.new(optical_paths=(first, second)))
        with pytest.raises(PatchError, match="spans a change of optical path"):
            patch.enrich(split, coords=False)

    def test_incomparable_attr_is_a_conflict(self, patch, inventory):
        """A declared field may hold an array, which has not been shown to agree."""

        class _Attrs(dc.PatchAttrs):
            """Attrs whose gauge length is declared as an array."""

            gauge_length: ArrayLike = ()

        dumped = patch.attrs.model_dump(exclude_unset=True)
        attrs = _Attrs(**{**dumped, "gauge_length": np.array([1.0, 2.0])})
        odd = patch.new(attrs=attrs)
        with pytest.raises(PatchError, match="inventory says"):
            odd.enrich(inventory, coords=False, conflict="raise")

    def test_multidimensional_channel_coord_raises(self, patch, inventory):
        """One channel coordinate maps to one dimension of the patch."""
        affine = _replace_acquisition(
            inventory,
            distance_map=DistanceMap(channel=(0.0,), optical_distance=(100.0,)),
        )
        shape = patch.shape
        two_d = patch.update_coords(channel=(patch.dims, np.ones(shape, dtype=float)))
        with pytest.raises(PatchError, match="exactly one dimension"):
            two_d.enrich(affine, attrs=False, coords=("zone",))

    def test_empty_track_is_missing(self, patch, inventory):
        """A track with no items defines nothing to project."""
        inv = _replace_path(inventory, coupling=())
        with pytest.raises(PatchError, match=r"defines no 'coupling\.medium'"):
            patch.enrich(inv, attrs=False, coords=("coupling.medium",))

    def test_axis_missing_from_geometry(self, patch, inventory):
        """A two-axis CRS has no third axis to return."""
        flat = Geometry(
            name="flat",
            optical_distance=(100.0, 400.0),
            columns={"x": (0.0, 1.0), "y": (0.0, 1.0)},
        )
        crs = CoordinateReferenceSystem(
            coordinate_labels=("easting", "northing"), units=("meter", "meter")
        )
        inv = _replace_path(
            inventory.new(coordinate_reference_system=crs), geometry=(flat,)
        )
        with pytest.raises(PatchError, match="defines no 'z'"):
            patch.enrich(inv, attrs=False, coords=("z",))


class TestMultiValuedTrackFields:
    """A coordinate holds one value per channel, so containers cannot go in."""

    def test_mapping_field_raises_patch_error(self, patch, inventory):
        """`extra_fields` is a real field of every track, and holds a mapping."""
        old = inventory.networks[0].fiber_arrays[0].optical_paths[0]
        coupling = old.coupling[0]
        inv = inventory.replace(
            old, old.new(coupling=(coupling.new(extra_fields={"a": 1}),))
        )
        with pytest.raises(PatchError, match="multi-valued"):
            patch.enrich(inv, attrs=False, coords=("coupling.extra_fields",))


class TestProjectionDetails:
    """Units, maps, and refresh details of enrich's projection."""

    def test_geometry_coords_carry_crs_units(self, patch, inventory):
        """The CRS states its units, so the coordinates carry them."""
        out = patch.enrich(inventory, attrs=False, coords=("x", "z"))
        assert out.get_coord("x").units == dc.get_quantity("degree")
        assert out.get_coord("z").units == dc.get_quantity("meter")

    def test_optical_distance_is_in_meters(self, patch, inventory):
        """Path lengths are meters, so path distance is too."""
        renamed = patch.rename_coords(distance="acquisition_distance")
        out = renamed.enrich(inventory, attrs=False, coords=("distance",))
        assert out.get_coord("distance").units == dc.get_quantity("m")

    def test_default_enrich_is_idempotent(self, patch, inventory):
        """Re-enriching is a refresh, coordinates included."""
        once = patch.enrich(inventory)
        twice = once.enrich(inventory)
        assert set(twice.coords.coord_map) == set(once.coords.coord_map)
        assert twice.equals(once)

    def test_disagreeing_coord_still_raises(self, patch, inventory):
        """A coordinate the inventory contradicts is not silently replaced."""
        wrong = patch.enrich(inventory, attrs=False, coords=("zone",))
        values = np.array(["elsewhere"] * len(wrong.get_coord("zone")))
        wrong = wrong.update_coords(zone=("distance", values))
        with pytest.raises(PatchError, match="does not agree"):
            wrong.enrich(inventory, attrs=False, coords=("zone",))

    def test_no_map_raises_when_coords_are_wanted(self, patch, inventory):
        """Without a map there is nothing to project the tracks onto."""
        no_map = _replace_acquisition(inventory, distance_map=None)
        with pytest.raises(PatchError, match="no distance_map") as info:
            patch.enrich(no_map, attrs=False, coords=("zone",))
        # The full key, since an acquisition code repeats across arrays.
        assert repr(patch.attrs.acquisition_key) in str(info.value)

    def test_empty_coord_request_needs_no_map(self, patch, inventory):
        """Asking for no coordinates asks nothing of the channel map."""
        no_map = _replace_acquisition(inventory, distance_map=None)
        out = patch.enrich(no_map, coords=())
        assert out.attrs.gauge_length == 10.0

    def test_blanket_needs_no_map_when_path_is_bare(self, patch, inventory):
        """A path with nothing to project asks nothing of the map either."""
        no_map = _replace_acquisition(inventory, distance_map=None)
        bare = _replace_path(no_map, geometry=(), labels=(), coupling=())
        out = patch.enrich(bare)
        assert set(out.coords.coord_map) == set(patch.coords.coord_map)

    def test_unset_track_field_is_missing(self, patch, inventory):
        """A field no interval states defines nothing, so on_missing rules."""
        with pytest.raises(PatchError, match=r"defines no 'coupling\.depth'"):
            patch.enrich(inventory, attrs=False, coords=("coupling.depth",))

    def test_unknown_track_field_is_missing(self, patch, inventory):
        """A misspelled field is missing rather than an all-null coordinate."""
        out = patch.enrich(
            inventory, attrs=False, coords=("coupling.nope",), on_missing="ignore"
        )
        assert "coupling.nope" not in set(out.coords.coord_map)

    def test_track_field_units(self, patch, inventory):
        """Track fields the inventory documents in meters say so."""
        old = inventory.networks[0].fiber_arrays[0].optical_paths[0].coupling[0]
        inv = _replace_path(inventory, coupling=(old.new(depth=2.0),))
        out = patch.enrich(inv, attrs=False, coords=("coupling.depth",))
        assert out.get_coord("coupling.depth").units == dc.get_quantity("m")

    def test_re_enriching_a_selection_is_still_a_refresh(self, patch, inventory):
        """A string coordinate's width is fixed by the longest value present.

        A patch sliced down to the short values keeps the wider dtype, so
        comparing dtypes exactly made a fresh projection of the same values
        look like a disagreement.
        """
        path = inventory.networks[0].fiber_arrays[0].optical_paths[0]
        coupling = path.coupling[0]
        inv = _replace_path(
            inventory,
            coupling=(
                coupling.new(distance_max=200.0),
                coupling.new(
                    distance_min=200.0,
                    distance_max=300.0,
                    medium="clay_and_gravel_backfill",
                ),
            ),
        )
        full = patch.enrich(inv, attrs=False, coords=("coupling.medium",))
        narrow = full.select(distance=(0, 40), samples=True)
        out = narrow.enrich(inv, attrs=False, coords=("coupling.medium",))
        assert set(out.get_coord("coupling.medium").values) == {"soil"}

    def test_a_field_no_interval_records_is_missing(self, patch, inventory):
        """Every interval leaving a field at its empty default defines nothing.

        Handing back a blank coordinate would say the inventory had an
        answer, and would slip past on_missing entirely.
        """
        with pytest.raises(PatchError, match=r"defines no 'coupling\.attachment'"):
            patch.enrich(inventory, attrs=False, coords=("coupling.attachment",))


class TestManyPatches:
    """One inventory enriching many patches, as a spool does."""

    def test_each_channel_layout_gets_its_own_values(self, patch, inventory):
        """Every layout matches a fresh inventory's, the first time and again."""
        # Equal lengths, so only the channels' values tell these apart.
        subs = [patch.select(distance=(x, x + 60), samples=True) for x in (0, 90, 180)]
        # Equal lengths and first channels, on different steps.
        subs += [
            patch.decimate(distance=2, filter_type=None),
            patch.select(distance=(0, 150), samples=True),
        ]
        for sub in subs * 2:
            assert sub.enrich(inventory).equals(sub.enrich(inventory.model_copy()))

    def test_each_path_gets_its_own_values(self, patch, inventory):
        """Two epochs of a path, on the same channels, project their own."""
        array = inventory.networks[0].fiber_arrays[0]
        path = array.optical_paths[0]
        time = patch.get_coord("time")
        change = time.max() + time.step / 2
        labels = tuple(x.new(value="east") if x.value else x for x in path.labels)
        paths = (path.new(time_max=change), path.new(time_min=change, labels=labels))
        split = inventory.replace(array, array.new(optical_paths=paths))
        later = patch.update_coords(time_min=time.max() + time.step)
        outs = [x.enrich(split, attrs=False, coords=("zone",)) for x in (patch, later)]
        assert set(outs[0].coords.get_array("zone")) == {"north", "south"}
        assert set(outs[1].coords.get_array("zone")) == {"east"}

    def test_wide_layouts_past_what_is_kept(self, patch):
        """Layouts holding more than an inventory keeps still get their own."""
        inventory = inventory_patch_pair()[1]
        count, time = 100_000, patch.get_coord("time").values[:2]

        def wide(start):
            """A patch of many channels, whose projections take about 12 MB."""
            distance = np.linspace(start, start + 200, count)
            coords = {"distance": distance, "time": time}
            data = np.zeros((count, len(time)))
            return dc.Patch(
                data=data, coords=coords, dims=patch.dims, attrs=patch.attrs
            )

        first = wide(0).enrich(inventory)
        for start in range(1, 8):
            wide(start).enrich(inventory)
        assert wide(0).enrich(inventory).equals(first)

    def test_projection_past_what_is_kept_is_not_held(self, monkeypatch):
        """A projection larger than all an inventory keeps is handed out only."""
        monkeypatch.setattr(_spool_inventory, "_PROJECTION_BYTES", 0)
        inventory = inventory_patch_pair()[1]
        path = inventory.networks[0].fiber_arrays[0].optical_paths[0]
        values = _spool_inventory.get_coord_values(
            inventory, path, "distance", np.arange(10.0)
        )
        ref = weakref.ref(values)
        del values
        gc.collect()
        assert ref() is None

    def test_shared_values_stay_read_only(self, patch, inventory):
        """A projection serves later patches, so none can make it writable."""
        out = patch.enrich(inventory, attrs=False, coords=("zone",))
        with pytest.raises(ValueError, match="WRITEABLE"):
            out.coords.get_array("zone").flags.writeable = True

    def test_inventory_is_let_go(self, patch):
        """What enriching keeps is dropped with the inventory."""
        inventory = inventory_patch_pair()[1]
        path = weakref.ref(inventory.networks[0].fiber_arrays[0].optical_paths[0])
        patch.enrich(inventory)
        del inventory
        gc.collect()
        assert path() is None


class TestEnrichContracts:
    """Contracts enrich keeps at track ends, markers, and channel maps."""

    def test_endpoint_belongs_to_its_own_run(self, patch, inventory):
        """A track's coverage end is local: a later interval cannot move it."""
        path = inventory.networks[0].fiber_arrays[0].optical_paths[0]
        far = path.coupling[0].new(distance_min=300.0, distance_max=400.0)
        with_far = _replace_path(inventory, coupling=(path.coupling[0], far))
        near = patch.enrich(inventory, attrs=False, coords=("coupling.medium",))
        both = with_far.networks and patch.enrich(
            with_far, attrs=False, coords=("coupling.medium",)
        )
        # channel 150 sits at path distance 250, the end of the first run
        assert near.get_coord("coupling.medium").values[150] == "soil"
        assert both.get_coord("coupling.medium").values[150] == "soil"

    def test_geometry_endpoint_is_local(self, patch, inventory):
        """The same rule holds for the geometry track."""
        columns = {"x": (0.0, 1.0), "y": (0.0, 1.0), "z": (0.0, 1.0)}
        first = Geometry(optical_distance=(100.0, 200.0), columns=columns)
        second = Geometry(
            optical_distance=(300.0, 400.0),
            columns={"x": (3.0, 4.0), "y": (3.0, 4.0), "z": (3.0, 4.0)},
        )
        inv = _replace_path(inventory, geometry=(first, second))
        out = patch.enrich(inv, attrs=False, coords=("x",))
        # channel 100 is path distance 200, the last point of the first segment
        assert out.get_coord("x").values[100] == 1.0

    def test_multivalued_track_field_raises(self, patch, inventory):
        """A per-wavelength loss is not one value per channel."""
        path = inventory.networks[0].fiber_arrays[0].optical_paths[0]
        component = path.optical_components[0]
        measurements = (
            OpticalMeasurement(wavelength=1550.0),
            OpticalMeasurement(wavelength=1625.0),
        )
        multi = component.new(loss_db=(0.5, 0.3), loss_measurement=measurements)
        inv = _replace_path(inventory, optical_components=(multi,))
        with pytest.raises(PatchError, match="multi-valued"):
            patch.enrich(inv, attrs=False, coords=("optical_components.loss_db",))

    @pytest.mark.parametrize("missing", [np.nan, np.datetime64("NaT", "ns"), pd.NA])
    def test_nan_attr_is_filled_not_conflicted(self, patch, inventory, missing):
        """A null is how a reader spells unknown, so the inventory fills it."""
        unknown = patch.update_attrs(gauge_length=missing)
        out = unknown.enrich(inventory, coords=False, conflict="raise")
        assert out.attrs.gauge_length == 10.0

    def test_nan_marker_round_trips(self, patch, inventory):
        """Re-enriching a nan-filled attr is a refresh, not a conflict."""
        once = patch.enrich(
            inventory, attrs=("pulse_rate",), coords=False, on_missing="null"
        )
        twice = once.enrich(
            inventory,
            attrs=("pulse_rate",),
            coords=False,
            on_missing="null",
            conflict="raise",
        )
        assert np.isnan(twice.attrs.pulse_rate)

    @pytest.mark.parametrize("conflict", ["raise", "keep_last", "drop", "keep_first"])
    def test_null_marker_never_conflicts(self, patch, inventory, conflict):
        """The inventory having no answer leaves a stated attr standing."""
        stated = patch.update_attrs(pulse_rate=1.25)
        out = stated.enrich(
            inventory,
            attrs=("pulse_rate",),
            coords=False,
            on_missing="null",
            conflict=conflict,
        )
        assert out.attrs.pulse_rate == 1.25

    def test_unstated_closed_fiber_loop_does_not_conflict(self, patch, inventory):
        """An acquisition silent on the loop leaves the file's flag alone."""
        looped = patch.update_attrs(closed_fiber_loop=True)
        out = looped.enrich(inventory, coords=False, conflict="raise")
        assert out.attrs.closed_fiber_loop is True

    def test_missing_marker_matches_the_field(self, patch, inventory):
        """A string field's missing marker is not a float."""
        out = patch.enrich(
            inventory, attrs=("firmware_version",), coords=False, on_missing="null"
        )
        assert out.attrs.firmware_version is None

    def test_geometryless_path_honors_on_missing(self, patch, inventory):
        """Every axis of a path with no geometry is missing, not all-NaN."""
        inv = _replace_path(inventory, geometry=())
        with pytest.raises(PatchError, match="defines no 'x'"):
            patch.enrich(inv, attrs=False, coords=("x",))

    def test_single_point_instrument_map_is_an_offset(self, patch, inventory):
        """Interrogator meters map onto path meters one for one."""
        acq = inventory.networks[0].fiber_arrays[0].acquisitions[0]
        one_point = acq.new(
            spatial_interval=2.0,
            distance_map=DistanceMap(
                acquisition_distance=(0.0,), optical_distance=(100.0,)
            ),
        )
        inv = inventory.replace(acq, one_point)
        renamed = patch.rename_coords(distance="acquisition_distance")
        out = renamed.enrich(inv, attrs=False, coords=("distance",))
        assert out.get_coord("distance").values[10] == 110.0

    def test_former_coordinate_name_raises(self, patch, inventory):
        """
        A patch still carrying instrument_distance is told to rename it.

        Beside an optical distance coordinate, it would otherwise be read
        on that one instead, moving every channel by the map's offset.
        """
        dist_map = DistanceMap(acquisition_distance=(0.0,), optical_distance=(100.0,))
        inv = _replace_acquisition(inventory, distance_map=dist_map)
        old = patch.rename_coords(distance="instrument_distance")
        values = old.get_array("instrument_distance") + 100.0
        old = old.update_coords(distance=("instrument_distance", values))
        with pytest.raises(PatchError, match="former name of 'acquisition_distance'"):
            old.enrich(inv, attrs=False, coords=("x",))

    def test_former_coordinate_name_ignored_by_channel_map(self, patch, inventory):
        """A map read on channels never read the former name, so it is no issue."""
        inv = _replace_acquisition(
            inventory,
            spatial_interval=1.0,
            distance_map=DistanceMap(channel=(0.0,), optical_distance=(100.0,)),
        )
        channels = np.arange(len(patch.get_coord("distance")))
        old = patch.rename_coords(distance="instrument_distance")
        old = old.update_coords(channel=("instrument_distance", channels))
        out = old.enrich(inv, attrs=False, coords=("x",))
        assert "x" in out.coords.coord_map

    @pytest.mark.parametrize("group", ["time", "acquisition_distance"])
    def test_reserved_label_group_raises(self, inventory, group):
        """A group named after a coordinate would shadow it at enrichment."""
        path = inventory.networks[0].fiber_arrays[0].optical_paths[0]
        label = OpticalPathLabel(distance_min=100.0, distance_max=200.0, group=group)
        with pytest.raises(InvalidInventoryError, match="reserved name"):
            path.new(labels=(label,)).check()

    def test_membership_group_is_a_union(self, patch, inventory):
        """Membership groups overlap; a channel belongs if any interval has it."""
        labels = (
            OpticalPathLabel(distance_min=100.0, distance_max=250.0, group="wet"),
            OpticalPathLabel(distance_min=200.0, distance_max=400.0, group="wet"),
        )
        inv = _replace_path(inventory, labels=labels)
        out = patch.enrich(inv, attrs=False, coords=("wet",))
        assert out.get_coord("wet").values.all()

    def test_missing_marker_for_a_non_scalar_field(self, patch, inventory):
        """A field which is neither text nor number has no numeric marker."""
        out = patch.enrich(
            inventory, attrs=("data_units",), coords=False, on_missing="null"
        )
        assert out.attrs.data_units is None

    def test_coord_unit_change_is_a_disagreement(self, patch, inventory):
        """The same numbers in other units are other coordinates."""
        enriched = patch.enrich(inventory, attrs=False, coords=("x",))
        stripped = enriched.update_coords(x=("distance", enriched.get_array("x")))
        with pytest.raises(PatchError, match="does not agree"):
            stripped.enrich(inventory, attrs=False, coords=("x",))

    def test_coord_dtype_change_is_a_disagreement(self, patch, inventory):
        """A coordinate of another dtype is not the one enrich would add."""
        floats = np.zeros(len(patch.get_coord("distance")))
        collides = patch.update_coords(noisy=("distance", floats))
        with pytest.raises(PatchError, match="does not agree"):
            collides.enrich(inventory, attrs=False, coords=("noisy",))

    def test_disagreeing_axes_raise(self, patch, inventory):
        """A patch which contradicts the map about its own channels raises."""
        stretched = _replace_acquisition(
            inventory,
            distance_map=DistanceMap(
                channel=(0.0, 299.0),
                acquisition_distance=(0.0, 598.0),
                optical_distance=(100.0, 399.0),
            ),
        )
        channels = np.arange(len(patch.get_coord("distance")))
        both = patch.update_coords(channel=("distance", channels))
        with pytest.raises(PatchError, match="m apart on the path"):
            both.enrich(stretched, attrs=False, coords=("zone",))

    def test_agreeing_axes_are_fine(self, patch, inventory):
        """Two coordinates which say the same thing are not a contradiction."""
        both_axes = _replace_acquisition(
            inventory,
            distance_map=DistanceMap(
                channel=(0.0, 299.0),
                acquisition_distance=(0.0, 299.0),
                optical_distance=(100.0, 399.0),
            ),
        )
        channels = np.arange(len(patch.get_coord("distance")))
        both = patch.update_coords(channel=("distance", channels))
        out = both.enrich(both_axes, attrs=False, coords=("zone",))
        assert out.get_coord("zone").values[0] == "north"

    def test_axes_on_different_dimensions_raise(self, patch, inventory):
        """A coordinate named channel which is not the channel axis is caught."""
        both_axes = _replace_acquisition(
            inventory,
            distance_map=DistanceMap(
                channel=(0.0, 299.0),
                acquisition_distance=(0.0, 299.0),
                optical_distance=(100.0, 399.0),
            ),
        )
        mislabeled = patch.update_coords(
            channel=("time", np.arange(len(patch.get_coord("time"))))
        )
        with pytest.raises(PatchError, match="belong to different dimensions"):
            mislabeled.enrich(both_axes, attrs=False, coords=("zone",))

    def test_unreadable_axis_leaves_the_others(self, patch, inventory):
        """A channel axis with no spacing does not veto the other axis."""
        no_slope = _replace_acquisition(
            inventory,
            spatial_interval=None,
            distance_map=DistanceMap(
                channel=(0.0,), acquisition_distance=(0.0,), optical_distance=(100.0,)
            ),
        )
        channels = np.arange(len(patch.get_coord("distance")))
        both = patch.update_coords(channel=("distance", channels))
        out = both.enrich(no_slope, attrs=False, coords=("zone",))
        assert out.get_coord("zone").values[0] == "north"

    def test_no_readable_axis_raises(self, patch, inventory):
        """When no axis can be read, the reasons are reported together."""
        no_slope = _replace_acquisition(
            inventory,
            spatial_interval=None,
            distance_map=DistanceMap(channel=(0.0,), optical_distance=(100.0,)),
        )
        channels = np.arange(len(patch.get_coord("distance")))
        with_channel = patch.update_coords(channel=("distance", channels))
        with pytest.raises(PatchError, match="None of the patch's coordinates"):
            with_channel.enrich(no_slope, attrs=False, coords=("zone",))

    def test_update_coords_stays_safe_to_bypass(self):
        """Enrich calls update_coords.raw_function to skip its history entry.

        That is only legal while the operation does nothing else: a
        data_type added to update_coords would be silently skipped for
        enriched patches.
        """
        from dascore.proc.coords import UpdateCoords  # noqa: PLC0415

        assert UpdateCoords.data_type is None, (
            "update_coords now sets a data_type, which Patch.enrich would "
            "silently skip by calling raw_function."
        )

    def test_enrich_writes_one_history_entry(self, patch, inventory):
        """
        The operation is enrich; how it updates coords is its own business.

        The inventory is named rather than drawn.
        """
        history = patch.enrich(inventory).attrs.history
        assert len(history) == 1
        assert history[0].startswith("enrich(")
        assert "inventory='Inventory...'" in history[0]

    def test_enrich_encodes_the_inventory_once(self, patch, monkeypatch):
        """
        Enriching many patches walks the immutable inventory once.

        A performance guard that keeps its spy: walking the inventory again
        gives the same id, only slower, so the count of walks is its only
        witness.
        """
        inventory = inventory_patch_pair()[1]
        walked = []

        def spy(model):
            if isinstance(model, Inventory):
                walked.append(model)
            return model_values(model)

        monkeypatch.setattr(identity, "model_values", spy)
        outs = [patch.enrich(inventory) for _ in range(4)]
        assert len(walked) == 1
        assert len({x.attrs.data_id for x in outs}) == 1


class TestPartialStringCoverage:
    """A track covering part of a patch still yields a usable patch."""

    def test_uncovered_string_channels_are_a_str_coord(self, patch, inventory):
        """A coordinate has one dtype; None beside strings makes an object
        array which cannot be written, chunked, or sorted.
        """
        out = patch.enrich(inventory, attrs=False, coords=("coupling.medium",))
        values = out.get_coord("coupling.medium").values
        assert values.dtype.kind in "US"
        # The example coupling covers 100-250 m of a patch spanning 100-399.
        assert (values == "").any() and (values != "").any()

    def test_partly_covered_patch_can_be_written(self, patch, inventory, tmp_path):
        """The failure this guards against was a write, not a read."""
        out = patch.enrich(inventory, attrs=False, coords=("coupling.medium",))
        path = dc.write(out, tmp_path / "partial.h5", "dasdae")
        back = dc.read(path)[0]
        assert np.array_equal(
            back.get_coord("coupling.medium").values,
            out.get_coord("coupling.medium").values,
        )


class TestEmptyIsUnambiguous:
    """Absence has one spelling, so nothing legitimate can wear it."""

    def test_empty_label_value_rejected(self):
        """A group saying nothing would read as an uncovered channel."""
        with pytest.raises(ValidationError, match="may not be the empty string"):
            OpticalPathLabel(
                distance_min=0.0, distance_max=10.0, group="zone", value=""
            )

    def test_empty_key_is_not_resolvable(self, inventory):
        """The empty key is legal on a patch and names no entry."""
        with pytest.raises(InvalidInventoryError, match="empty acquisition_key"):
            inventory.resolve("")


class TestEnrichProcessor:
    """Enrich as a class: runs on metadata; only inventory is positional."""

    def test_on_metadata(self, patch, inventory):
        """Enrich needs no data, so metadata runs it too."""
        out = patch.drop_data().enrich(inventory, coords=False)
        assert isinstance(out, dc.PatchMeta)
        assert out.attrs.gauge_length == 10.0

    def test_options_are_keyword_only(self, inventory):
        """Only the inventory may be given by position."""
        with pytest.raises(TypeError, match="positional"):
            Enrich(inventory, False)

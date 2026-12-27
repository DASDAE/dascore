"""Tests for example fetching."""

from __future__ import annotations

import pathlib
import pickle
import tempfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

import dascore as dc
import dascore.examples as dc_examples
from dascore.examples import EXAMPLE_INVENTORIES, EXAMPLE_PATCHES
from dascore.exceptions import (
    DASDAEUnpickleError,
    InvalidSpoolError,
    PickleFormatDisabledError,
    UnknownExampleError,
)
from dascore.utils.downloader import fetch, get_fetcher
from dascore.utils.intervals import normalize_value, value_kind
from dascore.utils.time import to_float
from dascore.warnings import DASCoreWarning
from tests.conftest import _NO_LINK


class _Marker:
    """Harmless gadget: unpickling writes a marker file and nothing else."""

    def __init__(self, path):
        self.path = pathlib.Path(path)

    def __reduce__(self):
        """Rebuild by writing the marker file."""
        return pathlib.Path.write_text, (self.path, "unpickled")


def _write_legacy_dasdae(path, marker):
    """Write a legacy DASDAE file whose pickled coord payload writes a marker."""
    with h5py.File(path, "w") as h5:
        h5.attrs["__format__"] = "DASDAE"
        h5.attrs["__DASDAE_version__"] = "1"
        group = h5.create_group("waveforms").create_group("patch")
        group.attrs["_dims"] = "distance"
        group.attrs["_attrs_coords"] = np.bytes_(pickle.dumps(_Marker(marker)))
        group.attrs["_cdims_distance"] = "distance"
        group.create_dataset("_coord_distance", data=np.array([0.0, 1.0, 2.0]))
        group.create_dataset("data", data=np.zeros(3))
    return path


class TestGetExamplePatch:
    """Test suite for `get_example_patch`."""

    def test_default(self):
        """Ensure calling get_example_patch with no args returns patch."""
        patch = dc.get_example_patch()
        assert isinstance(patch, dc.Patch)

    def test_raises_on_bad_key(self):
        """Ensure a bad key raises expected error."""
        with pytest.raises(UnknownExampleError, match="No example patch"):
            dc.get_example_patch("NotAnExampleRight????")

    def test_get_example_patch_data_file_name(self):
        """Ensure get_example_patch can load file-backed registry entries."""
        patch = dc.get_example_patch("dispersion_event.h5")
        assert isinstance(patch, dc.Patch)

    @pytest.mark.parametrize("name", EXAMPLE_PATCHES)
    def test_load_example_patch(self, name):
        """Ensure the registered example patches can all be loaded."""
        patch = dc.get_example_patch(name)
        assert isinstance(patch, dc.Patch)


class TestExamplePatchLocalPath:
    """
    A local path given to get_example_patch is read under the caller's config.

    Reported by Aaron Girard in his pre-v1.0 review (s08-F4).
    """

    def test_legacy_dasdae_refused(self, tmp_path):
        """A legacy DASDAE pickle payload is refused, as dc.read refuses it."""
        marker = tmp_path / "marker"
        path = _write_legacy_dasdae(tmp_path / "legacy.h5", marker)
        with dc.config_context(allow_dasdae_format_unpickle=False):
            with pytest.raises(DASDAEUnpickleError):
                dc.read(path)
            with pytest.raises(DASDAEUnpickleError):
                dc.get_example_patch(str(path))
        assert not marker.exists()

    def test_pickle_refused(self, tmp_path):
        """A local pickle is refused unless the caller opted in."""
        marker = tmp_path / "marker"
        path = tmp_path / "payload.pkl"
        path.write_bytes(pickle.dumps((dc.Patch, _Marker(marker))))
        with dc.config_context(allow_pickle_format=False):
            with pytest.raises(PickleFormatDisabledError):
                dc.get_example_patch(str(path))
        assert not marker.exists()

    def test_local_file_reads(self, tmp_path):
        """A safe local file still loads as an example patch."""
        path = tmp_path / "patch.h5"
        dc.write(dc.get_example_patch(), path, "DASDAE")
        assert isinstance(dc.get_example_patch(path), dc.Patch)

    def test_registry_name_ignores_local_file(self, tmp_path, monkeypatch):
        """A registry example never reads a file of its name from the cwd."""
        marker = tmp_path / "marker"
        monkeypatch.chdir(tmp_path)
        _write_legacy_dasdae(tmp_path / "dispersion_event.h5", marker)
        assert isinstance(dc.get_example_patch("dispersion_event"), dc.Patch)
        assert isinstance(dc.get_example_patch("dispersion_event.h5"), dc.Patch)
        assert not marker.exists()


class TestGetExampleSpool:
    """Test suite for `get_example_spool`."""

    def test_default(self):
        """Ensure calling get_example_spool with no args returns a Spool."""
        patch = dc.get_example_spool()
        assert isinstance(patch, dc.BaseSpool)

    def test_raises_on_bad_key(self):
        """Ensure a bad key raises expected error."""
        with pytest.raises(UnknownExampleError, match="No example spool"):
            dc.get_example_spool("NotAnExampleRight????")

    def test_data_file_name(self):
        """Ensure get_example_spool works on a datafile."""
        spool = dc.get_example_spool("dispersion_event.h5")
        assert isinstance(spool, dc.BaseSpool)

    def test_legacy_registry_file_needs_no_opt_in(self):
        """A legacy DASDAE registry file loads under the default config."""
        with dc.config_context(allow_dasdae_format_unpickle=False):
            spool = dc.get_example_spool("UoU_lf_urban.hdf5")
            assert len(spool[0].data)

    def test_other_registry_formats_stay_lazy(self):
        """A registry file of another format is a file-backed spool."""
        spool = dc.get_example_spool("sample_tdms_file_v4713.tdms")
        assert spool.spool_path is not None
        assert len(spool[0].data)

    @pytest.mark.network
    def test_tampered_cache_file_is_replaced(self, tmp_path, monkeypatch):
        """A cached registry file changed after its first fetch is re-fetched."""
        # Keep the shared data cache, which other tests read, out of it.
        monkeypatch.delenv("DFS_DATA_DIR", raising=False)
        name = "UoU_lf_urban.hdf5"
        with dc.config_context(downloader_cache_dir=tmp_path):
            dc.get_example_spool(name)
            cached = Path(get_fetcher().abspath) / name
            assert cached.is_relative_to(tmp_path)
            original = cached.read_bytes()
            cached.write_bytes(original + b"tampered")
            dc.get_example_spool(name)
        assert cached.read_bytes() == original

    def test_local_copy_keeps_the_opt_in(self, tmp_path):
        """A file outside the registry is read under the caller's config."""
        path = tmp_path / "copy.hdf5"
        path.write_bytes(fetch("UoU_lf_urban.hdf5").read_bytes())
        with dc.config_context(allow_dasdae_format_unpickle=False):
            with pytest.raises(DASDAEUnpickleError):
                dc.get_example_spool(str(path))[0]


class TestSpoolToDirectory:
    """Tests for writing a spool's patches to a directory."""

    def test_str_path(self, tmp_path):
        """A directory given as a string works like a Path."""
        spool = dc.get_example_spool("random_das")
        dc.examples.spool_to_directory(spool, str(tmp_path))
        assert len(list(tmp_path.iterdir())) == len(spool)

    def test_equal_names_raise(self, random_patch, tmp_path):
        """A file just written is never replaced; one of an earlier call is."""
        spool = dc.spool([random_patch, random_patch + 1])
        with pytest.raises(InvalidSpoolError, match=r"Patches 0 and 1 .* both named"):
            dc.examples.spool_to_directory(spool, tmp_path)
        (path,) = tmp_path.iterdir()
        assert dc.read(path)[0].equals(random_patch)
        with pytest.warns(DASCoreWarning, match="Replaced another patch"):
            dc.examples.spool_to_directory(dc.spool(random_patch + 2), tmp_path)
        (path,) = tmp_path.iterdir()
        assert np.array_equal(dc.read(path)[0].data, random_patch.data + 2)

    def test_one_file_of_two_names_raises(self, tmp_path):
        """Names which reach one file, as by case or a link, are one name."""
        spool = dc.get_example_spool("random_das")
        names = [x.get_patch_name() for x in spool]
        first, last = (tmp_path / f"{names[x]}.hdf5" for x in (0, -1))
        first.touch()
        try:
            last.hardlink_to(first)
        except _NO_LINK:
            pytest.skip("this file system has no hard links")
        with pytest.raises(InvalidSpoolError, match="Patches 0 and 2 "):
            dc.examples.spool_to_directory(spool, tmp_path)
        assert dc.read(first)[0].equals(spool[0])


class TestRandomSpool:
    """The knobs on the random spool example."""

    def test_patches_are_one_length_by_default(self):
        """Every patch is the same length unless asked otherwise."""
        spool = dc_examples.random_spool(length=4)
        assert len({x.shape for x in spool}) == 1

    def test_var_varies_the_lengths(self):
        """A percent of variability gives the patches a spread of lengths."""
        spool = dc_examples.random_spool(length=6, var=20)
        samples = {x.shape[-1] for x in spool}
        assert len(samples) > 1
        # A spread, not a scattering: 20% of 2000 samples is a few hundred.
        assert max(samples) - min(samples) < 2_000

    def test_var_is_seeded(self):
        """An example which differs run to run is not one."""
        first = [x.shape for x in dc_examples.random_spool(length=4, var=20)]
        assert first == [x.shape for x in dc_examples.random_spool(length=4, var=20)]

    def test_var_respects_a_given_shape(self):
        """The caller's shape sets the channels; only the length varies."""
        spool = dc_examples.random_spool(length=3, var=20, shape=(7, 50))
        assert {x.shape[0] for x in spool} == {7}
        assert all(0 < x.shape[-1] < 150 for x in spool)


class TestGetExampleInventory:
    """Test suite for `get_example_inventory`."""

    def test_default(self):
        """Ensure calling get_example_inventory with no args returns one."""
        inventory = dc.get_example_inventory()
        assert isinstance(inventory, dc.Inventory)

    def test_raises_on_bad_key(self):
        """Ensure a bad key raises expected error."""
        with pytest.raises(UnknownExampleError, match="No example inventory"):
            dc.get_example_inventory("NotAnExampleRight????")

    @pytest.mark.parametrize("name", EXAMPLE_INVENTORIES)
    def test_load_example_inventory(self, name):
        """Each registered inventory loads and passes its own checks."""
        inventory = dc.get_example_inventory(name)
        assert isinstance(inventory, dc.Inventory)
        # check returns self, so this both validates and pins that.
        assert inventory.check() == inventory


class TestTunnelInventory:
    """The tunnel example is the deployment the tunnel recipe builds."""

    @pytest.fixture(scope="class")
    def inventory(self):
        """The tunnel example inventory."""
        return dc.get_example_inventory("tunnel")

    @pytest.fixture(scope="class")
    def original(self, inventory):
        """The optical path as it was before the repair."""
        return inventory.networks[0].fiber_arrays[0].optical_paths[0]

    def test_leaves_no_files(self, tmp_path, monkeypatch):
        """The files it is read from are gone once it is loaded."""
        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
        dc.get_example_inventory("tunnel")
        assert not any(tmp_path.iterdir())

    def test_repair_is_two_epochs_of_one_location(self, inventory):
        """One location code carries two paths which do not overlap."""
        paths = inventory.networks[0].fiber_arrays[0].optical_paths
        assert len(paths) == 2
        assert len({x.location_code for x in paths}) == 1
        assert not paths[0].overlaps(paths[1])
        # The repair spliced two meters of patch cord in.
        assert paths[1].optical_length == paths[0].optical_length + 2.0

    def test_epochs_are_open_at_the_ends(self, inventory):
        """The first path runs from the beginning, the second is ongoing."""
        first, second = inventory.networks[0].fiber_arrays[0].optical_paths
        assert pd.isnull(first.time_min)
        assert first.time_max == second.time_min
        assert pd.isnull(second.time_max)

    def test_geometry_gap_is_a_real_gap(self, inventory, original):
        """Fiber nobody surveyed gets no position rather than a guess."""
        crs = inventory.coordinate_reference_system
        # 1000 m along is slack cable in a tray; 1590 m is down borehole 3.
        coords = original.coordinates_at(np.array([1000.0, 1590.0]), crs)
        assert np.isnan(coords[0]).all()
        assert coords[1][2] == -10.0

    def test_every_label_group_appears(self, original):
        """A string group and a numeric one, which color differently."""
        kinds = {}
        for label in original.labels:
            kinds.setdefault(label.group, set()).add(
                value_kind(normalize_value(label.value))
            )
        assert kinds == {"section": {"string"}, "borehole": {"numeric"}}

    def test_holds_point_markers(self, original):
        """Splices and connectors have no length, so they are points."""
        points = [x for x in original.optical_components if x.optical_length == 0]
        assert len(points) > 1

    def test_coupling_covers_only_part_of_the_path(self, original):
        """Partial coverage is legal and is what a coverage plot must show."""
        assert len({x.coupling_type for x in original.coupling}) == 3
        covered = sum(x.optical_length for x in original.coupling)
        assert covered < original.optical_length

    def test_files_are_the_recipe_directory(self):
        """The example is its authoring files, which the recipe displays."""
        original = dc_examples.tunnel_inventory_files(repaired=False)
        repaired = dc_examples.tunnel_inventory_files(repaired=True)
        assert set(original) < set(repaired)
        # Before the repair neither its epoch nor its hardware exists.
        assert not any("@" in x for x in original)
        assert any("@2024-09-01" in x for x in repaired)

    def test_written_directory_reads_back(self, tmp_path, inventory):
        """Writing the files and reading them describes the same system."""
        path = dc_examples.write_tunnel_inventory(tmp_path / "tunnel")
        loaded = dc.inventory(path)
        assert loaded == inventory

    def test_unrepaired_directory_holds_one_epoch(self, tmp_path):
        """The deployment as installed is one path, not two."""
        path = dc_examples.write_tunnel_inventory(tmp_path / "first", repaired=False)
        loaded = dc.inventory(path)
        assert len(loaded.networks[0].fiber_arrays[0].optical_paths) == 1


class TestRickerMoveout:
    """Tests for Ricker moveout patch."""

    def test_moveout(self):
        """Ensure peaks of ricker wavelet line up with expected moveout."""
        velocity = 100
        patch = dc.get_example_patch("ricker_moveout", velocity=velocity)
        argmaxes = np.argmax(patch.data, axis=0)
        peak_times = patch.get_coord("time").values[argmaxes]
        moveout = to_float(peak_times - np.min(peak_times))
        distances = patch.get_coord("distance").values
        expected_moveout = distances / velocity
        assert np.allclose(moveout, expected_moveout)


class TestDeltaPatch:
    """Tests for the delta_patch example."""

    @pytest.mark.parametrize("invalid_dim", ["inv_dim", "", None, 123, 1.1])
    def test_delta_patch_invalid_dim(self, invalid_dim):
        """
        Test that passing an invalid dimension value raises a ValueError.
        """
        msg = "with 'time' and 'distance'"
        with pytest.raises(ValueError, match=msg):
            dc.get_example_patch("delta_patch", dim=invalid_dim)

    @pytest.mark.parametrize("dim", ["time", "distance"])
    def test_delta_patch_structure(self, dim):
        """Test that the delta_patch returns a Patch with correct structure."""
        patch = dc.get_example_patch("delta_patch", dim=dim)
        assert isinstance(patch, dc.Patch), "delta_patch should return a Patch instance"

        dims = patch.dims
        assert "time" in dims and "distance" in dims, (
            "Patch must have 'time' and 'distance' dimensions"
        )

    @pytest.mark.parametrize("dim", ["time", "distance"])
    def test_delta_patch_delta_location(self, dim):
        """
        Ensures the delta is at the center of the chosen dimension and zeros elsewhere.
        """
        # The default shape from the function signature: shape=(10, 200)
        # If dim="time", we end up with a single (distance=0) trace => shape (200,)
        # If dim="distance", we end up with a single (time=0) trace => shape (10,)
        patch = dc.get_example_patch("delta_patch", dim=dim)
        data = patch.squeeze().data

        # The expected midpoint and verify single delta at center
        mid_idx = len(data) // 2

        assert data[mid_idx] == 1.0, "Expected a unit delta at the center"
        # Check all other samples are zero
        # Replace the center value with zero and ensure all zeros remain
        test_data = np.copy(data)
        test_data[mid_idx] = 0
        assert np.allclose(test_data, 0), (
            "All other samples should be zero except the center"
        )

    @pytest.mark.parametrize("dim", ["time", "distance"])
    def test_delta_patch_with_patch(self, dim):
        """Test passing an existing patch to delta_patch and ensure delta is applied."""
        # Create a base patch
        base_patch = dc.get_example_patch("random_das", shape=(5, 50))
        # Apply the delta_patch function with the existing patch
        delta_applied_patch = dc.get_example_patch(
            "delta_patch", dim=dim, patch=base_patch
        )

        assert isinstance(delta_applied_patch, dc.Patch), "Should return a Patch"
        data = delta_applied_patch.squeeze().data

        # Check that only the center value is one and others are zero
        mid_idx = len(data) // 2
        assert data[mid_idx] == 1.0, "Center sample should be 1.0"
        test_data = np.copy(data)
        test_data[mid_idx] = 0
        assert np.allclose(test_data, 0), (
            "All other samples should be zero except the center"
        )

    @pytest.mark.parametrize("dim", ["lag_time", "distance"])
    def test_delta_patch_with_3d_patch(self, dim):
        """Test passing a 3D patch."""
        # Create a base patch
        base_patch = dc.get_example_patch("sin_wav")
        base_patch_3d = base_patch.correlate(distance=[2], samples=True)
        # Apply the delta_patch function with the existing patch
        delta_applied_patch = dc.get_example_patch(
            "delta_patch", dim=dim, patch=base_patch_3d
        )
        assert isinstance(delta_applied_patch, dc.Patch), "Should return a Patch"
        data = delta_applied_patch.squeeze().data
        # Check that only the center value is one and others are zero
        mid_idx = len(data) // 2
        assert data[mid_idx] == 1.0, "Center sample should be 1.0"
        test_data = np.copy(data)
        test_data[mid_idx] = 0
        assert np.allclose(test_data, 0), (
            "All other samples should be zero except the center"
        )

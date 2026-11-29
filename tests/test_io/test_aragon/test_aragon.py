"""Tests for Aragon Photonics HDAS strain files exported to netCDF-4."""

from __future__ import annotations

import shutil

import h5py
import numpy as np
import pytest

import dascore as dc
from dascore.io.aragon import AragonNetCDFV1
from dascore.utils.downloader import fetch

# Reading goes through the netCDF reader's xarray/h5netcdf engine.
pytest.importorskip("xarray")
pytest.importorskip("h5netcdf")

FIXTURE = "aragon_netcdf_1.h5"


@pytest.fixture(scope="module")
def path():
    """The synthetic Aragon file."""
    return fetch(FIXTURE)


@pytest.fixture(scope="module")
def raw(path):
    """The stored strain, time offsets (ns), positions and root attrs."""
    with h5py.File(path, "r") as h5:
        return h5["strain"][:], h5["time"][:], h5["position"][:], dict(h5.attrs)


@pytest.fixture(scope="module")
def patch(path):
    """The fixture read whole."""
    return dc.read(path)[0]


@pytest.fixture
def copy(path, tmp_path):
    """A writable copy of the fixture."""
    return shutil.copy(path, tmp_path / FIXTURE)


class TestGetFormat:
    """Tests for detecting the Aragon layout."""

    def test_detected(self, path):
        """The fixture is detected without a format hint."""
        assert dc.get_format(path) == ("ARAGON_NETCDF", "1")

    def test_unmarked_file_is_generic(self, copy):
        """Without das_type the file is left to the generic netCDF reader."""
        with h5py.File(copy, "r+") as h5:
            del h5.attrs["das_type"]
        assert dc.get_format(copy) == ("NETCDF_CF", "0")

    def test_no_strain_not_claimed(self, copy):
        """A marked file whose payload is not strain is not claimed."""
        with h5py.File(copy, "r+") as h5:
            h5.move("strain", "temperature")
        assert AragonNetCDFV1().get_format(copy) is False

    def test_not_netcdf_not_claimed(self, copy):
        """A marked strain file not written through netCDF is not claimed."""
        with h5py.File(copy, "r+") as h5:
            del h5.attrs["_NCProperties"]
        assert AragonNetCDFV1().get_format(copy) is False


class TestRead:
    """Tests for the patch the reader returns."""

    def test_attrs(self, patch, raw):
        """Nanostrain DAS strain, with the gauge length from the header."""
        attrs = patch.attrs
        assert dc.get_quantity(attrs.data_units) == dc.get_quantity("nanostrain")
        assert (attrs.data_type, attrs.data_category) == ("strain", "DAS")
        gauge = raw[3]["Global_RAM_User_SET_Pulse_Width_(meter)"][0]
        assert attrs.gauge_length == gauge

    def test_data_and_distance(self, patch, raw):
        """The strain comes back as stored, with position named distance."""
        assert patch.dims == ("time", "distance")
        np.testing.assert_array_equal(patch.data, raw[0])
        np.testing.assert_array_equal(patch.get_array("distance"), raw[2])

    def test_time_snapped_by_default(self, patch, raw, path):
        """
        The stored times snap from their ends, not from trigger_frequency,
        so filters run; snap=False keeps them with no step.
        """
        offsets = raw[1]
        time = patch.get_coord("time")
        start = np.datetime64("2023-03-14T15:09:26.535897", "ns")
        assert time.min() == start
        assert time.max() == start + np.timedelta64(int(offsets[-1]), "ns")
        assert time.step is not None
        patch.pass_filter(time=(None, 10))
        assert dc.read(path, snap=False)[0].get_coord("time").step is None

    @pytest.mark.parametrize("snap", ["distance", ("distance",), ["distance"]])
    def test_snap_names_distance(self, copy, snap):
        """A snap naming distance snaps the stored positions."""
        with h5py.File(copy, "r+") as h5:
            h5["position"][::2] += 0.01
        assert dc.read(copy)[0].get_coord("distance").step is None
        patch = dc.read(copy, snap=snap)[0]
        assert patch.get_coord("distance").step is not None

    def test_no_history(self, patch):
        """Renaming position to distance is part of the read, not a processing step."""
        assert patch.attrs.history == ()

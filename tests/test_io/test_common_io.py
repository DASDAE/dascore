"""
Common tests for IO operations.

The objective of this test file is to reduce the amount of repetition
in testing common operations with various formats. Format specific
tests should go in their respective test modules. Tests for *how* specific
IO functions (i.e., not that they work on various files) should go in
test_io_core.py
"""

from __future__ import annotations

import importlib.util
import inspect
import warnings
from contextlib import suppress
from functools import cache
from io import BufferedIOBase, BytesIO, UnsupportedOperation
from operator import eq, ge, le
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

import dascore as dc
import dascore.core.coords as coords_module
from dascore.constants import (
    INVENTORY_ATTRS,
    STORAGE_PROVENANCE_ATTRS,
    VALID_DATA_TYPES,
)
from dascore.core.coordmanager import BaseCoordManager
from dascore.exceptions import CoordError, ParameterError, UnknownFiberFormatError
from dascore.io import BinaryReader, FiberIO
from dascore.io import utils as io_utils
from dascore.io.ai4eps import AI4EPSV1
from dascore.io.ap_sensing import APSensingV10
from dascore.io.aragon import AragonNetCDFV1
from dascore.io.arrow import ArrowV1
from dascore.io.asdf import ASDFV1
from dascore.io.core import _default_snap, _required_resource_type
from dascore.io.dasdae import DASDAEV1, DASDAEV2
from dascore.io.dashdf5 import DASHDF5
from dascore.io.febus import Febus1, Febus2, FebusBSLH5V1, FebusMTXH5V1, FebusT1V1
from dascore.io.gdr import GDR_V1
from dascore.io.h5simple import H5Simple
from dascore.io.mseed.core import MSeedV2
from dascore.io.netcdf import NetCDF3V1, NetCDFCFV18, NetCDFNoCF
from dascore.io.neubrex import NeubrexDASV1, NeubrexRFSV1
from dascore.io.nokia import NokiaOFDRH5V1, NokiaOFDRV1
from dascore.io.odh4 import ODH4V1
from dascore.io.optodas import OptoDASV7, OptoDASV8
from dascore.io.pickle import PickleIO
from dascore.io.prodml import ProdMLFlatV1, ProdMLV2_0, ProdMLV2_1
from dascore.io.puniu import PuniuV1
from dascore.io.rsf import RSFV1
from dascore.io.sac import SacV6, SacV7
from dascore.io.segy import SegyV1_0
from dascore.io.sentek import SentekV5
from dascore.io.silixah5 import SilixaH5V1, SilixaH5V2, SilixaH5V3
from dascore.io.sintela import SintelaBinaryV3, SintelaProtobufV1
from dascore.io.sr4731 import SR4731V200
from dascore.io.tdms import TDMSFormatterV4713
from dascore.io.terra15 import (
    Terra15FormatterV4,
    Terra15FormatterV5,
    Terra15FormatterV6,
)
from dascore.io.uptech import UptechH5V1
from dascore.io.utils import should_snap
from dascore.io.witsml import WITSMLV1400, WITSMLV1411
from dascore.io.xdas import XdasV1
from dascore.io.zarr import ZarrV2, ZarrV3
from dascore.utils.downloader import fetch, get_registry_df
from dascore.utils.hdf5 import H5Reader
from dascore.utils.misc import all_close, iterate, order_range_tuple
from dascore.warnings import SnapWarning
from tests.test_io._common_io_test_utils import (
    FixtureFile,
    get_flat_io_test,
    get_matrix_path,
    skip_missing,
    skip_timeout,
)
from tests.test_io.test_asdf.test_asdf import write_asdf
from tests.test_io.test_puniu.test_puniu import write_puniu
from tests.test_io.test_sac.test_sac import write_sac
from tests.test_io.test_witsml.test_witsml import brady_like, cranfield_like

# No shipped file is DASDAE version 2 yet: the current writer makes one
# (see `written_matrix_dir`) so the format sits in the same matrix as the
# version it succeeds.
_DASDAE_V2_FILE = "example_dasdae_v2.h5"
# Nor any Arrow patch; one is written from the same example when pyarrow
# is installed.
_ARROW_IOS = (ArrowV1(),) if importlib.util.find_spec("pyarrow") else ()
_ARROW_FILE = "example.arrow"
# Nor is any zarr store; one is written for each zarr format when the
# optional dependencies are installed.
_HAS_ZARR = all(importlib.util.find_spec(x) for x in ("zarr", "xarray"))
_ZARR_IOS = (ZarrV3(), ZarrV2()) if _HAS_ZARR else ()
_ZARR_FILES = {io: f"example_v{io.version}.zarr" for io in _ZARR_IOS}
# The shipped NetCDF file is XDAS's layout, so generic NetCDF gets its own,
# with and without a CF version.
_HAS_NETCDF = all(importlib.util.find_spec(x) for x in ("h5netcdf", "xarray"))
_NETCDF_IOS = (NetCDFCFV18(), NetCDFNoCF()) if _HAS_NETCDF else ()
_NETCDF_FILES = {io: f"example_v{io.version}.nc" for io in _NETCDF_IOS}
# WITSML DTS logs are written from the synthetic examples their tests build.
_WITSML_FILES = {
    WITSMLV1411(): ("brady_like.xml", brady_like),
    WITSMLV1400(): ("cranfield_like.xml", cranfield_like),
}
# No shipped file is seismic ASDF, so the example its tests build is written.
_ASDF_FILE = "example_asdf.h5"
# Nor SAC: one file per version, the second in the other byte order, each
# big enough for the scan to be held to reading only its header.
_SAC_FILES = {SacV6(): "v6.sac", SacV7(): "v7.sac"}


def _written(name: str) -> FixtureFile:
    """The matrix entry for a file `written_matrix_dir` writes."""
    return FixtureFile("written_matrix_dir", name)


# --- Fixtures


@pytest.fixture(scope="session")
def written_matrix_dir(tmp_path_factory):
    """Write the matrix files no registry entry provides, and return their folder."""
    path = tmp_path_factory.mktemp("common_io")
    dc.write(dc.get_example_patch("random_das"), path / _DASDAE_V2_FILE, "dasdae")
    if _ARROW_IOS:
        dc.write(dc.get_example_patch("random_das"), path / _ARROW_FILE, "DASARROW")
    for io, name in (_ZARR_FILES | _NETCDF_FILES).items():
        writer = NetCDFCFV18() if isinstance(io, NetCDFNoCF) else io
        writer.write(dc.get_example_patch("random_das"), path / name)
    for io, name in _NETCDF_FILES.items():
        # H5Simple also claims a root "data" beside "time"; not under test here.
        with h5py.File(path / name, "r+") as handle:
            handle.move("data", "strain")
            if isinstance(io, NetCDFNoCF):
                del handle.attrs["Conventions"]
    for name, make_text in _WITSML_FILES.values():
        (path / name).write_text(make_text())
    write_asdf(path / _ASDF_FILE)
    for (io, name), byte_order in zip(_SAC_FILES.items(), "<>", strict=True):
        write_sac(path / name, 300_000, byte_order=byte_order, version=int(io.version))
    return path


@pytest.fixture(scope="session")
def puniu_matrix_file(tmp_path_factory):
    """A synthetic PUNIU file; no registry file exists for the format."""
    return write_puniu(tmp_path_factory.mktemp("puniu") / "puniu.h5")


# These fixtures are for attaching FiberIO objects to a suite of common
# read, scan, and get_format tests that all FiberIO instances which implement
# more than just a write method should pass.
# The format is {FiberIO class: [path_or_fetch_name]} where fetch_name
# is the name passed to dascore.utils.downloader.fetch to load the file.
# A FixtureFile entry instead names a session fixture returning the path,
# for a format with no registry file.
# See the docs on adding a new IO format, in the contributing section,
# for more details.
COMMON_IO_READ_TESTS = {
    AI4EPSV1(): ("ai4eps_1.h5",),
    APSensingV10(): ("ap_sensing_1.hdf5",),
    AragonNetCDFV1(): ("aragon_netcdf_1.h5",),
    **{io: (_written(_ARROW_FILE),) for io in _ARROW_IOS},
    ASDFV1(): (_written(_ASDF_FILE),),
    DASDAEV1(): ("example_dasdae_event_1.h5",),
    DASDAEV2(): (_written(_DASDAE_V2_FILE),),
    DASHDF5(): ("PoroTomo_iDAS_1.h5",),
    Febus1(): ("valencia_febus_example.h5",),
    Febus2(): ("febus_1.h5",),
    FebusBSLH5V1(): ("febusg1_C2_2026-06-03T17.18.13+0200.bsl.h5",),
    FebusMTXH5V1(): ("febus-g1-spectra_C2_2026-06-03T17.28.13+0200.mtx.h5",),
    FebusT1V1(): ("febus_dts.h5", "febus_dts_single_reading.h5"),
    GDR_V1(): ("gdr_1.h5",),
    H5Simple(): ("h5_simple_2.h5", "h5_simple_1.h5"),
    NeubrexDASV1(): ("neubrex_das_1.h5",),
    NeubrexRFSV1(): ("neubrex_dss_forge.h5", "neubrex_dts_forge.h5"),
    NokiaOFDRV1(): ("nokia_ofdr_1",),
    NokiaOFDRH5V1(): ("nokia_ofdr_downsampled_1.h5",),
    ODH4V1(): ("optasense_odh4_1.h5",),
    # decimated_optodas.hdf5 is the #419 regression file; it is in the matrix
    # so every contract runs over it, not only a read.
    OptoDASV8(): ("opto_das_1.hdf5", "decimated_optodas.hdf5"),
    OptoDASV7(): ("opto_das_v7_1.hdf5",),
    SR4731V200(): ("ofl100_1.sor", "ofl100_2.sor", "ofl100_3.sor"),
    ProdMLV2_0(): ("prodml_2.0.h5", "opta_sense_quantx_v2.h5"),
    ProdMLV2_1(): (
        "prodml_2.1.h5",
        "iDAS005_hdf5_example.626.h5",
    ),
    ProdMLFlatV1(): ("prodml_flat_1.h5",),
    PuniuV1(): (FixtureFile("puniu_matrix_file"),),
    RSFV1(): ("example_dascore.rsf",),
    **{io: (_written(name),) for io, name in _SAC_FILES.items()},
    TDMSFormatterV4713(): ("sample_tdms_file_v4713.tdms",),
    SegyV1_0(): ("conoco_segy_1.sgy",),
    SentekV5(): ("DASDMSShot00_20230328155653619.das",),
    SilixaH5V1(): ("silixa_h5_1.hdf5",),
    SilixaH5V2(): ("silixa_h5_ingv_1.h5",),
    SilixaH5V3(): ("silixa_h5_idas2_1.h5",),
    SintelaBinaryV3(): ("sintela_binary_v3_test_1.raw",),
    SintelaProtobufV1(): ("sintela_protobuf_1.pb",),
    Terra15FormatterV4(): (
        "terra15_das_1_trimmed.hdf5",
        "terra15_das_unfinished.hdf5",
    ),
    Terra15FormatterV5(): ("terra15_v5_test_file.hdf5",),
    Terra15FormatterV6(): ("terra15_v6_test_file.hdf5",),
    XdasV1(): ("xdas_netcdf.nc",),
    NetCDF3V1(): ("kolsass_dts_netcdf3.nc",),
    MSeedV2(): ("etna_9n_3chan_10s.mseed",),
    UptechH5V1(): ("uptech_as1000_1.hdf5",),
    **{io: (_written(name),) for io, name in (_ZARR_FILES | _NETCDF_FILES).items()},
    **{io: (_written(name),) for io, (name, _) in _WITSML_FILES.items()},
}

# This tuple is for fiber io which support a write method and can write
# generic patches. If the patch has to be in some special form, for example
# only flat patches can be written to WAV, don't put it here.
COMMON_IO_WRITE_TESTS = (
    *_ARROW_IOS,
    PickleIO(),
    DASDAEV1(),
    DASDAEV2(),
    RSFV1(),
    *_ZARR_IOS,
)

# Specifies data registry entries which should not be tested.
# DASVader is covered in its own test module to isolate its compatibility-path
# testing from the shared common-IO matrix.
SKIP_DATA_FILES = {
    "brady_hs_DAS_DTS_coords.csv",
    "das_vader_1.jld2",
    "febus_2.h5",  # PSD only. TestFebusA1PSD checks the unsupported product.
}

# Vendor-specific attrs the readers add on top of the shared vocabulary
# (`INVENTORY_ATTRS` plus the default `PatchAttrs` fields). Adding a name
# here is a decision, not a formality: check first whether the value is one
# of the inventory's facts under a vendor spelling, in which case it belongs
# under the canonical name, and whether it states units the reader should
# have converted away at the parse boundary.
# Formats which hand back the attrs stored in the file rather than mapping
# vendor fields to attrs, so the file, not the reader, chooses the names.
_PASS_THROUGH_FORMATS = frozenset(
    {"DASARROW", "DASDAE", "NETCDF3", "NETCDF_CF", "ZARR", "rsf"}
)

VENDOR_ATTRS = frozenset(
    {
        "acq_res",
        "acqres",
        "acquisition_id",
        "acquisition_range_m",
        "amp_scaling",
        "ampli_power",
        "amppower",
        "api",
        "average",
        "averaging_time",
        "n_averages",
        "channel",
        "channel_step",
        "distance_decimation_filter",
        "demod_data_type",
        "dtype",
        "end_frequency",
        "epsg_code",
        "event_depth_km",
        "event_id",
        "event_latitude",
        "event_longitude",
        "event_time",
        "experiment",
        "facility_id",
        "fiber_break",
        "fiber_from",
        "fiber_id",
        "fiber_length",
        "fiber_to",
        "fiberbreak",
        "fiberlength",
        "field_name",
        "folog_a1_software_version",
        "format_version",
        "freq_fiber",
        "freq_offset",
        "freq_offset_abs",
        "freq_ref",
        "freq_step",
        "freqfiber",
        "freqoffset",
        "freqoffsetabs",
        "freqref",
        "freqstep",
        "gps_status",
        "group",
        "index_of_refraction",
        "laser_wavelength",
        "long_name",
        "metadata_recording_time",
        "magnitude",
        "magnitude_type",
        "mode",
        "mseed_encoding",
        "mseed_publication_version",
        "mseed_record_length",
        "phase_to_strain",
        "packet_type",
        "project",
        "project_number",
        "pulse_length",
        "radians_to_nano_strain",
        "raw_reference",
        "recorder_namespace",
        "refractive_index",
        "sample_scale",
        "sample_type",
        "scale_factor_to_strain",
        "sample_spacing_usec",
        "sampling_resolution",
        "schema_version",
        "segy_text_header",
        "service_company_name",
        "signal_size",
        "start_channel",
        "signalsize",
        "source",
        "spatial_resolution",
        "start_frequency",
        "temperature",
        "time_decimation_filter",
        "trace_count",
        "transform_size",
        "transform_type",
        "triggered_time",
        "wavelength_nm",
        "well_bore_id",
        "well_id",
        "well_name",
        "window_function",
        "window_overlap",
        "window_size",
        "zone",
        "zone_count",
        "zonecount",
        "zones",
    }
)


def _replays_stored_attrs(path) -> bool:
    """
    Return True for a format which passes a file's own attrs through.

    A DASDAE file returns the attrs it was written with, so it speaks the
    vocabulary of its own era; a CF NetCDF file carries whatever attrs its
    writer chose. Only readers which build attrs from a header they parse
    are held to the shared vocabulary.
    """
    with suppress(UnknownFiberFormatError):
        return dc.get_format(path)[0] in _PASS_THROUGH_FORMATS
    return False


# A scan should read headers, not samples. Small files are exempt because
# fixed metadata cost can legitimately dominate them; measured formats
# currently sit under 15%.
_SCAN_COST_MIN_FILE_SIZE = 1_000_000
_SCAN_COST_MAX_FRACTION = 0.25

# These hand the resource to a library which opens the file itself, so no
# byte reaches our handle. Listed rather than detected: an empty count is
# also what a reader that just started bypassing the handle would produce.
# WITSML is XML, which has no index to seek by, so its scan parses the file.
IGNORE_SCAN_CHECK = frozenset({"SEGY", "MSEED", "WITSML"})


class _CountingHandle(BufferedIOBase):
    """
    A readable file object that counts returned bytes.

    This platform-independent measure excludes page-cache and allocator noise. It
    counts consumed bytes rather than kernel reads, which may differ by one small
    buffer fill but still detects scans that consume every sample.

    Accessors that expose the underlying file (``fileno``, ``raw``, ``peek``, and
    ``detach``) are refused because they bypass the counter. ``name`` remains
    available for readers that inspect or stat the path.
    """

    _refused = frozenset({"raw", "peek", "detach"})

    def __init__(self, fileobj):
        self._fileobj = fileobj
        self.bytes_read = 0

    def read(self, size=-1, /):
        """Read from the wrapped file, counting what comes back."""
        out = self._fileobj.read(size)
        self.bytes_read += len(out)
        return out

    read1 = read

    def readinto(self, buffer, /):
        """Read into a buffer, counting the bytes filled."""
        count = self._fileobj.readinto(buffer)
        self.bytes_read += count or 0
        return count

    readinto1 = readinto

    def readline(self, size=-1, /):
        """Read one line, counting its bytes."""
        out = self._fileobj.readline(size)
        self.bytes_read += len(out)
        return out

    def seek(self, offset, whence=0, /):
        """Seek the wrapped file; seeking reads nothing."""
        return self._fileobj.seek(offset, whence)

    def tell(self):
        """Return the wrapped file's position."""
        return self._fileobj.tell()

    def seekable(self):
        """Report the wrapped file as seekable."""
        return True

    def readable(self):
        """Report the wrapped file as readable."""
        return True

    def __getattr__(self, name):
        """Defer to the wrapped file, except where that would evade counting."""
        if name in self._refused:
            raise UnsupportedOperation(name)
        return getattr(self._fileobj, name)


def _scan_summary(scan_result):
    """Normalize scan output to the patch summary view."""
    return scan_result.summary if isinstance(scan_result, dc.Patch) else scan_result


@cache
def _cached_read(path, io=None):
    """
    A function to read data without any params and cache.
    This ensures each files is read at most twice.
    """
    if io is None:
        read = dc.read
    else:
        read = io.read
    with skip_missing():
        out = read(path)
    return out


@pytest.fixture(scope="session", params=list(COMMON_IO_READ_TESTS))
def io_instance(request):
    """Fixture for returning fiber io instances."""
    return request.param


@pytest.fixture(scope="session", params=get_flat_io_test(COMMON_IO_READ_TESTS))
def io_path_tuple(request):
    """
    A fixture which returns io instance, path_to_file.
    This is used for common testing.
    """
    io, entry = request.param
    return io, get_matrix_path(entry, request)


@pytest.fixture(scope="session", params=get_registry_df()["name"])
def data_file_path(request):
    """A fixture of all data files. Will download if needed."""
    param = request.param
    # Some files should be skipped if not DAS or too big.
    if str(param) in SKIP_DATA_FILES:
        pytest.skip(f"Skipping {param}")
    with skip_timeout():
        return fetch(request.param)


@pytest.fixture(scope="session")
def read_spool(data_file_path):
    """Read each file into a spool."""
    with skip_missing():
        out = dc.read(data_file_path)
    return out


@pytest.fixture(scope="session")
def scanned_summaries(data_file_path):
    """Read each file into a spool."""
    with skip_missing():
        out = dc.scan(data_file_path)
    return out


@pytest.fixture(scope="session", params=COMMON_IO_WRITE_TESTS)
def fiber_io_writer(request):
    """Meta fixture for IO that implement write."""
    return request.param


# --- Helper functions


def _assert_coords_attrs_match(patch):
    """Ensure patch summary and coordinates match."""
    summary = patch.summary
    coords = patch.coords
    assert summary.dims == coords.dims
    for dim in summary.dims:
        coord = patch.get_coord(dim)
        summary_coord = summary.get_coord_summary(dim)
        assert coord.min() == summary_coord.min
        assert coord.max() == summary_coord.max
        # a summary states the step of a grid and how many segments there are
        assert summary_coord.run_count == getattr(coord, "runs_count", None)
        assert summary_coord.step is None or summary_coord.step == coord.step


def _assert_op_or_close(val1, val2, op):
    """Assert op(val1, val2) or isclose(val1, val2)."""
    meets_eq = op(val1, val2)
    both_null = pd.isnull(val1) and pd.isnull(val2)
    all_close_vals = all_close(val1, val2)
    if meets_eq or both_null or all_close_vals:
        return
    msg = f"{val1} and {val2} do not pass {op} or all close."
    raise AssertionError(msg)


def _get_coord_trim_values(coord):
    """Return existing coordinate values to use for read selections."""
    values = coord.values
    if len(values) == 1:
        return values[0], values[0]
    start_ind = min(max(1, len(values) // 10), len(values) - 1)
    stop_ind = min(max(start_ind, 2 * len(values) // 10), len(values) - 1)
    return values[start_ind], values[stop_ind]


def _assert_spool_dim_selection(spool, dim, trim_tuple, start_op, stop_op):
    """Assert all patches in a selected spool respect a requested dim range."""
    assert len(spool)
    for patch in spool:
        _assert_coords_attrs_match(patch)
        coord = patch.get_coord(dim)
        summary = patch.summary.get_coord_summary(dim)
        start = summary.min if trim_tuple[0] in (None, ...) else trim_tuple[0]
        stop = summary.max if trim_tuple[1] in (None, ...) else trim_tuple[1]
        if start_op is ge and stop_op is le:
            start, stop = order_range_tuple((start, stop))
        _assert_op_or_close(coord.min(), start, start_op)
        _assert_op_or_close(coord.max(), stop, stop_op)


# --- Tests


class TestGetFormat:
    """Test suite for getting the version/format of files."""

    def test_expected_version(self, io_path_tuple):
        """Each io should get its own version/name for its test files."""
        io, path = io_path_tuple
        expected = (io.name, io.version)
        out = io.get_format(path)
        assert out == expected

    def test_each_file_has_version(self, data_file_path):
        """We should be able to get each file's format/version."""
        out = dc.get_format(data_file_path)
        assert out
        assert len(out) == 2
        format_str, version_str = out
        assert isinstance(format_str, str)
        assert isinstance(version_str, str)

    def test_random_textfile_isnt_format(self, io_instance, dummy_text_file):
        """Ensure a dummy text file the format (it isn't any fiber format)."""
        # The contract is False, not merely something falsy.
        assert io_instance.get_format(dummy_text_file) is False

    def test_random_h5_isnt_format(self, io_instance, generic_hdf5):
        """Ensure a dummy h5 file the format (it isn't any fiber format)."""
        assert io_instance.get_format(generic_hdf5) is False

    def test_all_other_files_arent_format(self, io_instance, request):
        """All other data files should not show up as this format."""
        for other_io, data_files in COMMON_IO_READ_TESTS.items():
            if isinstance(other_io, type(io_instance)):
                continue
            for entry in iterate(data_files):
                path = get_matrix_path(entry, request)
                out = io_instance.get_format(path)
                if out and isinstance(io_instance, NetCDFNoCF):
                    # It claims netCDF-written files with no CF version, such
                    # as Silixa's; being tried last leaves them to their formats.
                    assert dc.get_format(path) != out
                elif out:
                    _format_name, version = out
                    assert version != io_instance.version


class TestRead:
    """Test suite for reading formats."""

    def test_read_returns_spools(self, io_path_tuple):
        """Each read function must return a spool."""
        io, path = io_path_tuple
        out = _cached_read(path, io=io)
        assert isinstance(out, dc.BaseSpool)
        assert all([isinstance(x, dc.Patch) for x in out])

    def test_coord_attrs_match(self, read_spool):
        """The attributes and coordinate should match in min/max/step."""
        for patch in read_spool:
            _assert_coords_attrs_match(patch)

    def test_source_loads_patch_data(self, read_spool):
        """A source which says it can load gives the data of its own patch."""
        for patch in read_spool:
            source = patch._source
            if source.loadable:
                assert np.array_equal(source.load(), patch.data, equal_nan=True)
                part = source[1:]
                assert np.array_equal(part.load(), patch.data[1:], equal_nan=True)

    def test_path_key_needs_no_reader(self, read_spool):
        """A key which is a dataset path is all plain h5py needs."""
        for patch in read_spool:
            source = patch._source
            if source.loadable and source.key.startswith("/"):
                with h5py.File(source.path) as fi:
                    stored = fi[source.key][tuple(slice(*x) for x in source.windows)]
                assert np.array_equal(stored, patch.data, equal_nan=True)

    def test_selected_source_loads_patch_data(self, io_path_tuple):
        """A read which selects gives a source for the selection, or none."""
        _, path = io_path_tuple
        with skip_missing():
            spool = dc.read(path, time=(1, 4), samples=True)
        for patch in spool:
            source = patch._source
            if source.loadable:
                assert np.array_equal(source.load(), patch.data, equal_nan=True)

    def test_time_coords_are_datetimes(self, read_spool):
        """Ensure the time coordinates have the type of datetime."""
        for patch in read_spool:
            with suppress(KeyError):
                time = patch.get_coord("time")
                assert "datetime64" in str(np.dtype(time.dtype))

    def test_read_stream(self, io_path_tuple):
        """If the format supports reading from a stream, test it out."""
        io, path = io_path_tuple
        req_type = _required_resource_type(io.read_array)
        if req_type is not BinaryReader:
            pytest.skip(f"{io} doesn't support BinaryReader streams.")

        spool1 = _cached_read(path)
        # write file contents to bytes io and ensure it can be read.
        bio = BytesIO()
        bio.write(Path(path).read_bytes())
        bio.seek(0)
        try:
            spool2 = io.read(bio)
        except (AttributeError, OSError, UnsupportedOperation) as e:
            # Skip if the format doesn't support BytesIO (e.g., missing
            # 'name' attribute, fileno() not supported, or other BytesIO
            # incompatibilities)
            pytest.skip(f"{io} doesn't support BytesIO streams: {e}")
        for patch1, patch2 in zip(spool1, spool2):
            assert patch1.equals(patch2)

    @pytest.mark.parametrize("snap", [True, False])
    @pytest.mark.parametrize("keyed", [True, False])
    def test_read_window_matches_full_selection(self, io_path_tuple, snap, keyed):
        """Every reader selects original samples without changing source identity."""
        _io, path = io_path_tuple
        with skip_missing():
            full = dc.read(path, snap=snap)[0]
        bounds = {
            dim: (full.get_array(dim)[1], full.get_array(dim)[-2])
            for dim, size in zip(full.dims, full.shape, strict=True)
            if size > 4
        }
        key_query = {"source_patch_key": full._source.key} if keyed else {}
        selected = dc.read(path, snap=snap, **key_query, **bounds)[0]
        expected = full.select(**bounds)
        np.testing.assert_array_equal(selected.data, expected.data)
        assert selected.coords == expected.coords
        assert selected.dtype == expected.dtype
        assert selected.attrs.origin_id == full.attrs.origin_id
        assert selected._source.key == full._source.key
        # A bound pushed into the reader names what selecting the loaded
        # patch names, and not the whole file.
        assert selected.attrs.data_id == expected.attrs.data_id
        assert selected.attrs.data_id != full.attrs.data_id
        assert selected.attrs.history == full.attrs.history

    def test_read_array_matches_default(self, io_path_tuple):
        """A format's read_array override must agree with the read-and-trim default."""
        io, path = io_path_tuple
        with skip_missing():
            payload = dc.scan(path)[0]
        key = payload.source_patch_key
        kwargs = {"key": key} if key else {}
        every = tuple((1, size - 1) if size > 2 else None for size in payload.shape)
        first = next(i for i, x in enumerate(every) if x is not None)
        # the partial and empty cases pin the other half of the contract: an
        # axis given None, and one left off the end, both come back whole
        for windows in (every, every[: first + 1], ()):
            out = io.read_array(path, windows, **kwargs)
            select = {
                dim: window
                for dim, window in zip(payload.dims, windows, strict=False)
                if window is not None
            }
            expected = (
                dc.read(path, source_patch_key=key)[0]
                .select(samples=True, **select)
                .data
            )
            assert out.dtype == expected.dtype
            # a gap is stored as nan, which is never equal to itself
            nan = np.issubdtype(out.dtype, np.inexact)
            assert np.array_equal(out, expected, equal_nan=nan), windows

    def test_read_array_honors_labelling_options(self, io_path_tuple):
        """A labelling option selects the grid `scan` reports under it.

        Most formats' `snap` only labels samples, so it cannot move the
        window; where it decides how many samples the resource has, the
        array follows it. Either way the caller may forward what it gave
        `scan`, and the shapes have to agree.
        """
        io, path = io_path_tuple
        # what scan takes, read_array must take: the caller forwards it
        if "snap" not in inspect.signature(io.scan).parameters:
            pytest.skip(f"{io.name}.scan takes no labelling option")
        with skip_missing():
            payloads = {x: dc.scan_payloads(path, snap=x)[0] for x in (True, False)}
        key = payloads[True]._source.key
        kwargs = {"key": key} if key else {}
        for snap, payload in payloads.items():
            out = io.read_array(path, (), **kwargs)
            assert out.shape == tuple(payload.shape), snap

    def test_hdf5_read_array_never_reads_the_array_whole(
        self, io_path_tuple, monkeypatch
    ):
        """An HDF5 override slices its data array in the file."""
        io, path = io_path_tuple
        resource_type = _required_resource_type(io.read_array)
        if resource_type is None or not issubclass(resource_type, H5Reader):
            pytest.skip(f"{io.name} has no HDF5 read_array override")
        if io.name == "ASDF":
            pytest.skip("ASDF slices one 1D dataset per channel instead")
        with skip_missing():
            payload = dc.scan(path)[0]
        key = payload.source_patch_key
        kwargs = {"key": key} if key else {}
        # a small window, so reading the array whole is never mistaken
        # for reading what was asked for
        windows = tuple(
            (1, min(size - 1, 4)) if size > 2 else None for size in payload.shape
        )
        assert any(x is not None for x in windows), "no axis long enough to window"
        reads = []
        original = h5py.Dataset.__getitem__

        patch_size = int(np.prod(payload.shape))

        def spy(self, index):
            out = original(self, index)
            # the data array holds at least a sample per patch value;
            # a coordinate or metadata array is smaller
            if self.ndim > 1 and self.size >= patch_size:
                reads.append((self.shape, np.shape(out), index))
            return out

        monkeypatch.setattr(h5py.Dataset, "__getitem__", spy)
        io.read_array(path, windows, **kwargs)
        assert reads, "the data array was never read"
        stored = reads[0][0]
        if len(stored) == len(payload.dims):
            # the plain case: one read, sliced on every windowed axis
            assert len(reads) == 1, reads
            wanted = tuple(
                window if window is not None else (0, size)
                for window, size in zip(windows, payload.shape, strict=True)
            )
            index = reads[0][2]
            assert isinstance(index, tuple) and len(index) == len(wanted), index
            # xarray spells the same slice with an explicit unit step
            assert tuple((x.start, x.stop) for x in index) == wanted, index
        else:
            # a cube of blocks reads more than the window, never all of it
            for shape, got, _ in reads:
                assert got != shape, (shape, got)

    def test_read_array_function_matches_read(self, io_path_tuple):
        """`dc.read_array` gives each key's array, whole or windowed."""
        _io, path = io_path_tuple
        with skip_missing():
            payloads = dc.scan(path)
        for payload in payloads:
            key = payload.source_patch_key
            expected = dc.read(path, source_patch_key=key)[0].data
            out = dc.read_array(path, key=key)
            nan = np.issubdtype(out.dtype, np.inexact)
            assert np.array_equal(out, expected, equal_nan=nan), key
            # the windowed and strided reads run through the same route
            windows = tuple(
                (1, size - 1) if size > 2 else None for size in payload.shape
            )
            index = tuple(slice(*x) if x is not None else slice(None) for x in windows)
            windowed = dc.read_array(path, windows, key=key)
            assert np.array_equal(windowed, expected[index], equal_nan=nan), key
            strided = dc.read_array(path, slice(0, payload.shape[0], 2), key=key)
            assert np.array_equal(strided, expected[::2], equal_nan=nan), key

    def test_slice_single_dim_both_ends(self, io_path_tuple):
        """
        Ensure each dimension can be passed as an argument to `read` and
        a patch containing the requested data is returned.
        """
        io, path = io_path_tuple
        with skip_missing():
            summaries_from_file = [_scan_summary(x) for x in dc.scan(path)]
        assert len(summaries_from_file)
        patch_init = _cached_read(path, io=io)[0]
        for dim in patch_init.dims:
            coord = patch_init.get_coord(dim)
            if coord.dtype.kind == "U":
                # Text has no ranges; a label selects the rows which have it.
                labels = [x.get_array(dim) for x in io.read(path, **{dim: coord[0]})]
                assert labels and all(np.all(x == coord[0]) for x in labels)
                continue
            trim_start, trim_stop = _get_coord_trim_values(coord)
            # first test double ended query
            trim_tuple = (trim_start, trim_stop)
            spool = io.read(path, **{dim: trim_tuple})
            _assert_spool_dim_selection(spool, dim, trim_tuple, ge, le)
            # then single-ended query on start side
            trim_tuple = (trim_start, ...)
            spool = io.read(path, **{dim: trim_tuple})
            _assert_spool_dim_selection(spool, dim, trim_tuple, ge, eq)
            # then single-ended query on end side
            trim_tuple = (None, trim_start)
            spool = io.read(path, **{dim: trim_tuple})
            _assert_spool_dim_selection(spool, dim, trim_tuple, eq, le)

    def test_slice_out_all_patches_time(self, io_path_tuple):
        """Ensure slicing outside of file time range returns an empty spool."""
        io, path = io_path_tuple
        with skip_missing():
            scan_patches = dc.scan(path)
        dims = {y for x in scan_patches for y in x.dims}
        if "time" not in dims:
            pytest.skip("Test requires patch with time and distance dimensions.")
        # First test on selecting outside time range.
        end_time = np.max([x.get_coord_summary("time").max for x in scan_patches])
        one_second = np.timedelta64(1, "s")
        spool = io.read(path, time=(end_time + one_second, ...))
        assert len(spool) == 0

    def test_a_read_bound_names_the_window(self, io_path_tuple):
        """
        A patch read under a coordinate bound names the window it read.

        The bound reaches the same samples as selecting the whole patch
        would, so both routes name one array. `select` writes no history,
        and neither does the read.
        """
        io, path = io_path_tuple
        # Through `dc.read`, which says which data a patch is; a patch a
        # reader builds on its own is new data each time.
        kwargs = {"file_format": io.name, "file_version": io.version}
        with skip_missing():
            whole = dc.read(path, **kwargs)
        if len(whole) != 1 or "time" not in whole[0].dims:
            pytest.skip("Test requires a single patch with a time dimension.")
        patch = whole[0]
        values = patch.get_coord("time").values
        if len(values) < 6:
            pytest.skip("Test requires a time dimension with room to trim.")
        window = (values[2], values[-3])
        bounded = dc.read(path, time=window, **kwargs)
        assert len(bounded) == 1
        assert bounded[0].attrs.data_id == patch.select(time=window).attrs.data_id
        assert bounded[0].attrs.data_id != patch.attrs.data_id
        assert bounded[0].attrs.history == patch.attrs.history

    def test_slice_out_all_patches_distance(self, io_path_tuple):
        """Ensure slicing outside file distance range returns an empty spool."""
        io, path = io_path_tuple
        with skip_missing():
            scan_patches = dc.scan(path)
        dims = {y for x in scan_patches for y in x.dims}
        if "distance" not in dims:
            pytest.skip("Test requires patch with time and distance dimensions.")
        # The outside distance range.
        max_dist = np.max([x.get_coord_summary("distance").max for x in scan_patches])
        spool = io.read(path, distance=(max_dist + 1, ...))
        assert len(spool) == 0


class TestScan:
    """Tests for generic scanning."""

    def test_scan_basics(self, data_file_path):
        """Ensure each file can be scanned."""
        with skip_missing():
            summary_list = dc.scan(data_file_path)
        assert len(summary_list)

        for summary in summary_list:
            assert isinstance(summary, dc.PatchSummary)
            assert str(summary.source_path) == str(data_file_path)

    def test_scan_does_not_read_whole_file(self, io_path_tuple):
        """
        Scanning must not pull a file's sample data off disk.

        A full-data scan can return correct metadata while making directory indexing
        cost a full read per file. Byte counts catch streaming and C-extension
        buffers that Python memory tracing misses.
        """
        io, path = io_path_tuple
        if io.name.upper() in IGNORE_SCAN_CHECK:
            pytest.skip(f"{io.name} does not read through the handle it is given")
        size = Path(path).stat().st_size
        if size < _SCAN_COST_MIN_FILE_SIZE:
            pytest.skip(f"{Path(path).name} too small to hold to a scan budget")
        with skip_missing(), open(path, "rb") as fi:
            handle = _CountingHandle(fi)
            io.scan(handle)
        # Reading nothing means the handle was bypassed, not that scan is free.
        assert handle.bytes_read, (
            f"{type(io).__name__}.scan read nothing through the handle it was "
            f"given, so its cost cannot be measured; if it opens the file "
            f"itself, add {io.name} to IGNORE_SCAN_CHECK."
        )
        assert handle.bytes_read < size * _SCAN_COST_MAX_FRACTION, (
            f"{type(io).__name__}.scan read {handle.bytes_read:,} bytes of a "
            f"{size:,} byte file; a scan should read headers, not samples."
        )

    def test_registered_readers_share_framework_methods(self):
        """First-party readers provide the hooks and inherit the shared assembly."""
        FiberIO.manager.load_plugins()
        readers = [
            x
            for x in FiberIO.manager.yield_fiberio()
            if type(x).__module__.startswith("dascore.io.")
        ]
        assert len(readers) >= 30
        for reader in readers:
            for name in ("get_format", "scan", "read"):
                if name == "read" and reader.name == "Sintela_Protobuf":
                    # Preserve fast scans and complete streaming reads.
                    continue
                assert inspect.unwrap(getattr(type(reader), name)) is getattr(
                    FiberIO, name
                )
            if reader.name == "WAV":
                continue  # Write-only formats cannot describe or load a resource.
            for name in ("get_version", "get_metadata", "read_array"):
                assert inspect.unwrap(getattr(type(reader), name)) is not getattr(
                    FiberIO, name
                )

    def test_raw_scan_excludes_source_metadata(self, io_path_tuple):
        """Direct FiberIO scans should not attach source metadata."""
        io, path = io_path_tuple
        with skip_missing():
            summary_list = io.scan(path)
        for summary in summary_list:
            assert summary._source is None or not summary._source.path
            assert summary._source is None or not summary._source.format
            assert summary._source is None or not summary._source.version
            attr_dump = summary.attrs.model_dump()
            assert "path" not in attr_dump
            assert "file_format" not in attr_dump
            assert "file_version" not in attr_dump

    def test_public_scan_has_version_and_format(self, io_path_tuple):
        """Public scan output should contain source metadata."""
        io, path = io_path_tuple
        with skip_missing():
            summary_list = dc.scan(path)
        for summary in summary_list:
            assert str(summary.source_path) == str(path)
            assert summary.source_format == io.name
            assert summary.source_version == io.version

    def test_scan_snap_false_conforms(self, io_path_tuple):
        """Exact scans should work and match exact reads when supported."""
        io, path = io_path_tuple
        read_params = inspect.signature(io.read).parameters
        read_kwargs = {}
        supports_exact_read = False
        if "snap" in read_params:
            read_kwargs["snap"] = False
            supports_exact_read = True
        elif "snap_dims" in read_params:
            read_kwargs["snap_dims"] = False
            supports_exact_read = True
        with skip_missing():
            payloads = io.scan(path, snap=False)
            patches = io.read(path, **read_kwargs)

        assert len(payloads) == len(patches)
        for payload, patch in zip(payloads, patches, strict=True):
            coords = payload.coords
            assert isinstance(coords, BaseCoordManager)
            assert coords.dims == patch.dims
            assert coords.shape == patch.shape
            if not supports_exact_read:
                continue
            for name in coords.coord_map:
                assert getattr(coords.get_coord(name), "runs_count", 1) == 1
                assert getattr(patch.get_coord(name), "runs_count", 1) == 1
                np.testing.assert_array_equal(
                    coords.get_coord(name).values,
                    patch.get_coord(name).values,
                )

    def test_time_coord_is_time(self, scanned_summaries):
        """Ensure scanned summaries have correct dtype for time."""
        for summary in scanned_summaries:
            with suppress(KeyError):
                time = summary.get_coord_summary("time")
                assert "datetime64" in str(np.dtype(time.dtype))

    def test_dist_coord_is_float_or_int(self, scanned_summaries):
        """Distance can be either float or int, but must be numeric."""
        for summary in scanned_summaries:
            with suppress(KeyError, CoordError):
                distance = summary.get_coord_summary("distance")
                dtype = np.dtype(distance.dtype)
                assert np.issubdtype(dtype, np.number)

    def test_coord_dtype_non_empty(self, scanned_summaries):
        """Each coordinate summary should have a non-empty dtype string."""
        for summary in scanned_summaries:
            for coord_name, coord in summary.coords.items():
                assert coord.dtype, f"coord '{coord_name}' has empty dtype"

    def test_patch_dims_non_empty(self, scanned_summaries):
        """Scan results should carry at least one dimension."""
        for summary in scanned_summaries:
            assert summary.dims, "PatchSummary has empty dims"

    def test_patch_dtype_non_empty(self, scanned_summaries):
        """Scan results should carry a non-empty data dtype."""
        for summary in scanned_summaries:
            assert summary.dtype, "PatchSummary has empty dtype"

    def test_coord_min_max_ordered(self, scanned_summaries):
        """Coord min should be <= max for all coordinates."""
        for summary in scanned_summaries:
            for coord_name, coord in summary.coords.items():
                with suppress(TypeError):  # incomparable types (e.g. NaT/NaN)
                    assert coord.min <= coord.max, (
                        f"{coord_name}: min ({coord.min}) > max ({coord.max})"
                    )

    def test_no_bytes(self, scanned_summaries):
        """Sometimes bytes are returned from scanning, we need str."""
        for summary in scanned_summaries:
            model = _scan_summary(summary).model_dump()
            for key, value in model.items():
                assert not isinstance(value, bytes | np.bytes_)

    def test_no_coord_mirroring_attrs(self, scanned_summaries):
        """
        Shipped readers must not mirror coord metadata into attrs.

        Attrs and coords are fully independent; an attr named
        ``{coord}_{field}`` for one of the patch's own coords would shadow a
        coordinate envelope column in the flat spool contents. Vendor attrs
        that merely look coord-shaped (e.g. ``channel_step`` without a
        ``channel`` coord) are fine.
        """
        fields = tuple(dc.core.CoordSummary.model_fields)
        for raw in scanned_summaries:
            summary = _scan_summary(raw)
            names = set(summary.coords) | set(summary.dims)
            mirrored = {f"{c}_{f}" for c in names for f in fields}
            bad = mirrored & set(summary.attrs.model_dump())
            assert not bad, f"attrs mirror coord metadata: {sorted(bad)}"


def _snappable_dims(patch):
    """The dimensions of more than one numeric or time-like label."""
    return [
        dim
        for dim in patch.dims
        if len(coord := patch.get_coord(dim)) > 1
        and np.dtype(coord.dtype).kind in "iufmM"
    ]


def _refuse(*args, **kwargs):
    """Stand in for a way of moving labels, which must not run."""
    raise AssertionError("a label was regularized")


class TestSnapConformance:
    """
    Every format follows rule 3 of the coordinate guidelines.

    `snap=False` moves no label, a snapped dimension is evenly sampled and
    its grid is checked against the stored labels, the default is the names
    the reader's signature shows, and scans agree with reads.
    """

    def test_default_is_in_the_signature(self, io_path_tuple):
        """
        snap=None reads what the default the reader states reads; a default of
        None (DASDAE's) decodes as True does, without the reader warning.
        """
        io, path = io_path_tuple
        default = _default_snap(type(io))
        names = default is None or isinstance(default, bool)
        assert names or all(isinstance(x, str) for x in default)
        with skip_missing():
            implicit = dc.read(path)
        explicit = dc.read(path, snap=True if default is None else default)
        assert [x.coords for x in implicit] == [x.coords for x in explicit]

    def test_coordinates_are_one_segment(self, io_path_tuple):
        """Under the default snap, a reader splits no coordinate into segments."""
        _, path = io_path_tuple
        with skip_missing():
            spool = dc.read(path)
        for patch in spool:
            for name, coord in patch.coords.coord_map.items():
                assert getattr(coord, "runs_count", 1) == 1, name

    @pytest.mark.parametrize("snap", [None, True, False, ("time",)])
    def test_in_file_gap_is_one_segment(self, snap):
        """Labels with a gap in one file and a stated grid stay one segment."""
        labels = np.r_[np.arange(0.0, 10.0), np.arange(20.0, 30.0)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the gap is reported, not hidden
            out = io_utils.stored_coord(
                labels, snap, name="time", where="test", start=0.0, step=1.0
            )
        assert out.runs_count == 1
        np.testing.assert_array_equal(out.values, labels)

    def test_snap_false_moves_no_label(self, io_path_tuple, monkeypatch):
        """Nothing which puts labels on a grid runs under snap=False."""
        _, path = io_path_tuple
        with skip_missing():
            dc.read(path)  # downloads, and imports optional dependencies
        monkeypatch.setattr(io_utils, "_checked_positions", _refuse)
        monkeypatch.setattr(coords_module, "_released_or_exact", _refuse)
        monkeypatch.setattr(coords_module.NumericCoord, "snap", _refuse)
        dc.read(path, snap=False)
        dc.scan(path, snap=False)

    def test_snapped_dims_are_evenly_sampled(self, io_path_tuple):
        """
        snap=True, and the default, put each dimension they name on a grid.

        Unless the stored labels sit off it by more than max_shift: then the
        reader warns and keeps them as stored.
        """
        io, path = io_path_tuple
        default = _default_snap(type(io))
        with skip_missing():
            stored = dc.read(path, snap=False)
        for snap in (True, default):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                spool = dc.read(path, snap=snap)
            said = " ".join(str(x.message) for x in caught if x.category is SnapWarning)
            for patch, raw in zip(spool, stored, strict=True):
                for dim in _snappable_dims(patch):
                    if not should_snap(snap, dim):
                        continue
                    coord = patch.get_coord(dim)
                    kept = f"stored {dim} labels" in said and "kept as stored" in said
                    assert coord.evenly_sampled or (
                        kept and coord == raw.get_coord(dim)
                    ), (snap, dim)

    def test_stored_labels_are_checked(self, io_path_tuple, monkeypatch):
        """
        Each dimension stored unevenly is snapped by the shared, checked grid.

        Fault injection (rule B): no registered file holds labels far enough
        off its grid to warn, so the shared check is told each one is.
        """
        _, path = io_path_tuple
        with skip_missing():
            stored = dc.read(path, snap=False)
        uneven = {
            dim
            for patch in stored
            for dim in _snappable_dims(patch)
            if not patch.get_coord(dim).evenly_sampled
        }
        # every checked label is ten steps off: each such grid must say so
        far = lambda values, start, size, positions: np.full(len(positions), 10.0)  # noqa: E731
        monkeypatch.setattr(io_utils, "_offsets", far)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            dc.read(path, snap=True)
        said = " ".join(str(x.message) for x in caught if x.category is SnapWarning)
        for dim in uneven:
            assert f"stored {dim} labels" in said, dim

    @pytest.mark.parametrize("snap", [None, False, True])
    def test_scan_matches_read(self, io_path_tuple, snap):
        """Scans and reads under one snap describe the same coordinates."""
        _, path = io_path_tuple
        with skip_missing():
            read = dc.read(path, snap=snap)
        scanned = dc.scan_payloads(path, snap=snap)
        assert [x.coords for x in scanned] == [x.coords for x in read]

    @pytest.mark.parametrize("snap", [("not_a_dimension",), "not_a_dimension"])
    def test_unknown_name_raises(self, io_path_tuple, snap):
        """A name no patch has a dimension of raises, in reads and scans."""
        _, path = io_path_tuple
        with skip_missing():
            dc.scan(path)
        with pytest.raises(ParameterError, match="not_a_dimension"):
            dc.read(path, snap=snap)
        with pytest.raises(ParameterError, match="not_a_dimension"):
            dc.scan(path, snap=snap)


class TestWrite:
    """Tests for writing data to disk."""

    @pytest.fixture(scope="session")
    def written_fiber_path(self, random_patch, fiber_io_writer, tmp_path_factory):
        """Write patch to disk, return path."""
        tmp_path = Path(tmp_path_factory.mktemp("generic_write_test"))
        pre_ext = list(iterate(fiber_io_writer.preferred_extensions))
        ext = "" if not len(pre_ext) else pre_ext[0]
        path = tmp_path / f"{fiber_io_writer.name}.{ext}"
        fiber_io_writer.write(random_patch, path)
        return path

    def test_write_random_patch(self, written_fiber_path):
        """Ensure the random patch can be written."""
        assert written_fiber_path.exists()

    def test_accepts_patch_or_spool(self, random_patch, fiber_io_writer, tmp_path):
        """A writer takes a bare patch or a spool; dc.write only sends spools."""
        pre_ext = list(iterate(fiber_io_writer.preferred_extensions))
        ext = "" if not len(pre_ext) else pre_ext[0]
        from_patch = tmp_path / f"patch.{ext}"
        from_spool = tmp_path / f"spool.{ext}"
        fiber_io_writer.write(random_patch, from_patch)
        fiber_io_writer.write(dc.spool([random_patch]), from_spool)
        assert from_patch.exists() and from_spool.exists()

    def test_roundtrip(self, random_patch, written_fiber_path, fiber_io_writer):
        """If the writer can read, ensure round-tripping patch is equal."""
        if fiber_io_writer.name == "WAV":
            pytest.skip("FiberIO doesn't implement read")
        if fiber_io_writer.name == "rsf":
            pytest.skip("RSF stores float32 samples; the random patch is float64")
        new = fiber_io_writer.read(written_fiber_path)[0]
        assert new == random_patch


class TestAttrVocabulary:
    """Readers speak one vocabulary, shared with the inventory."""

    def test_no_unknown_attrs(self, data_file_path):
        """
        Every attr a reader emits is canonical, default, or a listed extra.

        Without this each new format is free to invent its own spelling of
        gauge length or channel spacing, and nothing downstream can treat
        two files as describing the same kind of thing.
        """
        if _replays_stored_attrs(data_file_path):
            return
        allowed = set(INVENTORY_ATTRS) | set(dc.PatchAttrs.model_fields) | VENDOR_ATTRS
        for patch in _cached_read(data_file_path):
            names = {x for x in dict(patch.attrs) if not x.startswith("_")}
            assert not (names - allowed)

    def test_no_unit_companion_attrs(self, data_file_path):
        """
        No attr states the units of another attr.

        Units are part of each attr's contract, so a companion means the
        reader skipped the conversion the contract requires.
        """
        for patch in _cached_read(data_file_path):
            names = {x for x in dict(patch.attrs) if not x.startswith("_")}
            companions = {x for x in names if x.endswith("_units")}
            assert companions <= {"data_units"}

    def test_no_storage_provenance_attrs(self, data_file_path):
        """Where the bytes live belongs to the spool, not to patch attrs."""
        if _replays_stored_attrs(data_file_path):
            return
        for patch in _cached_read(data_file_path):
            names = set(dict(patch.attrs))
            assert not names & set(STORAGE_PROVENANCE_ATTRS)

    def test_known_data_type(self, data_file_path):
        """Readers give each registry file a data_type in VALID_DATA_TYPES."""
        if _replays_stored_attrs(data_file_path):
            return
        for patch in _cached_read(data_file_path):
            assert patch.attrs.data_type in VALID_DATA_TYPES


class TestIntegration:
    """Test suite for generic scanning."""

    def test_scan_summary_matches_patch_summary(self, data_file_path):
        """We need to make sure scan and patch summaries are identical."""
        # Since dasdae format stores attrs and coords, we need to
        # skip events created before coords/attrs were more closely
        # aligned.
        if data_file_path.name == "example_dasdae_event_1.h5":
            return
        comp_attrs = (
            "data_type",
            "data_units",
            "tag",
            "acquisition_key",
        )
        with skip_missing():
            scan_summary_list = [_scan_summary(x) for x in dc.scan(data_file_path)]
        patch_summary_list = [x.summary for x in _cached_read(data_file_path)]
        assert len(scan_summary_list) == len(patch_summary_list)
        for patch_summary, scan_summary in zip(patch_summary_list, scan_summary_list):
            assert patch_summary.dims == scan_summary.dims
            # first compare dimensions are related attributes
            for dim in patch_summary.dim_tuple:
                patch_coord = patch_summary.get_coord_summary(dim)
                scan_coord = scan_summary.get_coord_summary(dim)
                assert patch_coord.min == scan_coord.min
                for attr_name in ("min", "max", "step"):
                    attr1 = getattr(patch_coord, attr_name)
                    attr2 = getattr(scan_coord, attr_name)
                    # Use close comparison for floating point values
                    if isinstance(attr1, float | np.floating) and isinstance(
                        attr2, float | np.floating
                    ):
                        np.testing.assert_allclose(attr1, attr2, rtol=1e-12)
                    else:
                        assert attr1 == attr2
            # then other expected attributes.
            for attr_name in comp_attrs:
                patch_value = getattr(patch_summary.attrs, attr_name)
                scan_value = getattr(scan_summary.attrs, attr_name)
                if scan_value in ("", None):
                    continue
                assert scan_value == patch_value

"""
Tests for optoDAS files.
"""

import json
import os
import shutil
import subprocess
import sys
import warnings
from fractions import Fraction

import h5py
import numpy as np
import pytest

import dascore as dc
from dascore.exceptions import MissingOptionalDependencyError, UnknownFiberFormatError
from dascore.io.optodas import OptoDASV8
from dascore.utils.downloader import fetch
from tests.test_io.test_puniu.test_puniu import write_puniu


class TestOptoDASIssues:
    """Test case related to issues in OptoDAS parser."""

    def test_scan_distance_units_preserved(self):
        """Snapped and exact scan coordinates should retain header units."""
        path = fetch("decimated_optodas.hdf5")
        fiber_io = OptoDASV8()

        for snap in (True, False):
            payload = fiber_io.scan(path, snap=snap)[0]
            distance = payload.coords.get_coord("distance")
            assert distance.units == dc.get_quantity("m")


class TestTimeStep:
    """The time step comes from the header's unitScale."""

    @pytest.mark.parametrize("first", [0, 3])
    def test_exact_step(self, tmp_path, first):
        """A unitScale of 1/1024 s gives an exact step, and a shifted start."""
        path = tmp_path / "hz_1024.hdf5"
        shutil.copyfile(fetch("opto_das_1.hdf5"), path)
        with h5py.File(path, "r+") as fi:
            crange = fi["header/dimensionRanges/dimension0"]
            crange["unitScale"][()] = 1 / 1024
            crange["min"][()] = first
            crange["max"][()] = first + fi["data"].shape[0] - 1
            t1 = dc.to_datetime64(fi["header/time"][()])
        for coord in (
            OptoDASV8().read(path)[0].get_coord("time"),
            OptoDASV8().scan(path)[0].get_coord("time"),
        ):
            assert coord.step_exact == Fraction(1, 1024)
            offset = round(first * 10**9 / 1024)
            assert coord.min() == t1 + np.timedelta64(offset, "ns")


class TestReadArray:
    """Tests for slicing the data dataset directly."""

    @pytest.fixture(scope="class")
    def transposed_path(self, tmp_path_factory):
        """An OptoDAS file whose header states the other dimension order."""
        source = fetch("opto_das_1.hdf5")
        path = tmp_path_factory.mktemp("optodas_transposed") / "transposed.hdf5"
        with h5py.File(source, "r") as src, h5py.File(path, "w") as dest:
            for name in src:
                src.copy(name, dest)
            names = [x.decode() for x in dest["header"]["dimensionNames"][:]]
            del dest["header"]["dimensionNames"]
            dest["header"]["dimensionNames"] = np.array(
                [x.encode() for x in names[::-1]]
            )
            data = dest["data"][:]
            del dest["data"]
            dest["data"] = data.T
        return path

    def test_dimension_order_follows_the_header(self, transposed_path):
        """The header names the stored order; a hardcoded one would transpose."""
        io = OptoDASV8()
        with h5py.File(transposed_path, "r") as h5:
            stored = h5["data"][:] * h5["header/dataScale"][()]
        # the header now calls the first axis distance, so the metadata's
        # order is (distance, time) and the time window is the second
        assert io.get_metadata(transposed_path)[0].dims == ("distance", "time")
        out = io.read_array(transposed_path, (None, (1, 4)))
        np.testing.assert_allclose(out, stored[:, 1:4], rtol=1e-6)


class TestDataScale:
    """Storage scaling must produce values matching the declared units."""

    @pytest.fixture
    def scaled_file(self, tmp_path):
        """Make a writable copy of the existing OptoDAS fixture."""
        path = tmp_path / "scaled.hdf5"
        shutil.copyfile(fetch("decimated_optodas.hdf5"), path)
        return path

    @pytest.mark.parametrize("version", [8, 9, 10, 11])
    @pytest.mark.parametrize("dtype", ["int16", "float32", "float64"])
    @pytest.mark.parametrize("scale", [0.004693713039159775, 1.0, None])
    def test_scaled_values(self, scaled_file, dtype, scale, version):
        """Scale all storage dtypes, preserving legacy files without a scale."""
        with h5py.File(scaled_file, "r+") as fi:
            shape = fi["data"].shape
            values = np.resize(np.array([-12, 0, 7, 103], dtype=dtype), shape)
            del fi["data"]
            fi["data"] = values
            del fi["fileVersion"]
            fi["fileVersion"] = version
            if "dataScale" in fi["header"]:
                del fi["header/dataScale"]
            if scale is not None:
                fi["header/dataScale"] = scale
        result = dc.read(scaled_file)[0]
        expected = values.astype("float64") * (1.0 if scale is None else scale)
        np.testing.assert_allclose(result.data, expected, rtol=1e-6)
        expected_dtype = dtype if scale is None else np.result_type(dtype, np.float32)
        assert result.data.dtype == expected_dtype
        summary = dc.scan(scaled_file)[0]
        assert summary.dtype == str(expected_dtype)
        assert result.attrs.data_units == summary.attrs.data_units

    def test_subset(self, scaled_file):
        """Reading a subset scales exactly once and keeps coordinates aligned."""
        with h5py.File(scaled_file, "r+") as fi:
            fi["header/dataScale"][...] = 0.25
            stored = fi["data"][:]
        full = dc.read(scaled_file)[0]
        np.testing.assert_allclose(full.data, stored.astype("float64") * 0.25)
        bounds = {
            dim: (full.get_array(dim)[1], full.get_array(dim)[-2]) for dim in full.dims
        }
        subset = dc.read(scaled_file, **bounds)[0]
        expected = full.select(**bounds)
        np.testing.assert_array_equal(subset.data, expected.data)
        assert subset.coords == expected.coords

    def test_read_array_scaled(self, scaled_file):
        """read_array applies the same scale as read, and scan reports its dtype."""
        with h5py.File(scaled_file, "r+") as fi:
            fi["header/dataScale"][...] = 0.25
        out = OptoDASV8().read_array(scaled_file, ((1, 4),))
        expected = dc.read(scaled_file)[0].select(samples=True, time=(1, 4))
        np.testing.assert_array_equal(out, expected.data)
        assert str(out.dtype) == dc.scan(scaled_file)[0].dtype


def _indexed_adjacent(path):
    """Index two adjacent OptoDAS files in path, the second shifted by 10 s."""
    for num in range(2):
        out = path / f"file_{num}.hdf5"
        shutil.copyfile(fetch("opto_das_1.hdf5"), out)
        with h5py.File(out, "r+") as h5:
            h5["header/time"][()] = 1695736872.0 + 10 * num
    dc.spool(path).update()
    return path


class TestIndexedMerge:
    """An index row restates the OptoDAS attrs, so merges plan from it."""

    @pytest.fixture(scope="class")
    def directory(self, tmp_path_factory):
        """Two adjacent OptoDAS files, the second shifted by 10 s."""
        return _indexed_adjacent(tmp_path_factory.mktemp("optodas_adjacent"))

    def test_merge_equals_reader_merge(self, tmp_path):
        """
        The indexed merge loads no member through the reader, so a start time
        overwritten after indexing, which the reader would decode, is unseen.
        """
        directory = _indexed_adjacent(tmp_path)
        files = sorted(directory.glob("*.hdf5"))
        patches = [dc.read(x)[0] for x in files]
        expected = dc.spool(patches).chunk(time=None)[0]
        for path in files:  # in place, so size and mtime stay as indexed
            stat = os.stat(path)
            with h5py.File(path, "r+") as h5:
                h5["header/time"][()] = np.nan
            os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        merged = dc.spool(directory).chunk(time=None)[0]
        assert merged.shape == (40000, 550)
        np.testing.assert_array_equal(merged.data, expected.data)
        assert merged.coords == expected.coords
        assert merged.attrs.model_dump() == expected.attrs.model_dump()
        assert merged.attrs.schema_version == ""
        assert merged.attrs.gauge_length == patches[0].attrs.gauge_length

    def test_reopened_index_keeps_defaults(self, directory):
        """
        A persisted index states the defaults it was written with.

        An engine test (rule E) of what a row stores; the merge it allows is
        test_vendor_model_merges_from_the_index.
        """
        row = dc.spool(directory)._df.iloc[0]
        assert row["_attrs_complete"]
        defaults = {"gauge_length": None, "schema_version": ""}
        assert json.loads(row["_attr_defaults"]) == defaults


class TestVersion7:
    """Version 7 files state their axes with dt, dx and nSamples only."""

    @pytest.fixture(scope="class")
    def path(self):
        """The trimmed version 7 fixture."""
        return fetch("opto_das_v7_1.hdf5")

    @pytest.fixture(scope="class")
    def patch(self, path):
        """The fixture read as one patch."""
        return dc.read(path)[0]

    def test_get_format(self, path):
        """Detection names version 7 without a hint."""
        assert dc.get_format(path) == ("OptoDAS", "7")

    def test_time(self, patch, path):
        """Time starts at header/time and steps by header/dt for nSamples."""
        time = patch.get_coord("time")
        with h5py.File(path, "r") as h5:
            start = dc.to_datetime64(h5["header/time"][()])
        # a float epoch near 1.6e9 s resolves to a few hundred ns
        stated = np.datetime64("2021-11-11T02:10:40.693")
        assert abs(start - stated) < np.timedelta64(1, "us")
        assert time.min() == start
        assert time.step == np.timedelta64(8, "ms")
        assert time.max() == start + 9 * np.timedelta64(8, "ms")
        assert time.units == dc.get_quantity("s")

    def test_distance(self, patch, path):
        """Distance is channels times dx, which the cable spec restates."""
        distance = patch.get_coord("distance")
        with h5py.File(path, "r") as h5:
            expected = h5["cableSpec/sensorDistances"][:]
        np.testing.assert_allclose(distance.values, expected)
        assert distance.min() == 0
        assert distance.step == pytest.approx(4 * 1.0213001907746815)
        assert distance.max() == pytest.approx(76 * 1.0213001907746815)
        assert distance.units == dc.get_quantity("m")

    def test_data_and_attrs(self, patch, path):
        """Values are the stored data times dataScale, in the header's unit."""
        with h5py.File(path, "r") as h5:
            stored = h5["data"][:] * h5["header/dataScale"][()]
        assert patch.dims == ("time", "distance")
        np.testing.assert_array_equal(patch.data, stored)
        assert patch.data.dtype == np.float32
        assert patch.attrs.data_units == dc.get_quantity("rad/m/s")
        assert patch.attrs.experiment == "concon001"
        assert patch.attrs.gauge_length == pytest.approx(8.170401526197452)

    def test_scan_matches_read(self, patch, path):
        """Scan reports the coordinates and attrs read returns."""
        summary = dc.scan(path)[0]
        for dim in patch.dims:
            coord, stated = patch.get_coord(dim), summary.coords[dim]
            assert (stated.min, stated.max, stated.step, stated.len) == (
                coord.min(),
                coord.max(),
                coord.step,
                len(coord),
            )
        assert summary.attrs.experiment == patch.attrs.experiment


def _zfp_copy(source, path, key):
    """Copy an HDF5 file to path, its dataset `key` losslessly ZFP-compressed."""
    hdf5plugin = pytest.importorskip("hdf5plugin")
    shutil.copyfile(source, path)
    with h5py.File(path, "r+") as h5:
        data, attrs = h5[key][:], dict(h5[key].attrs)
        del h5[key]
        zfp = hdf5plugin.Zfp(reversible=True)
        h5.create_dataset(key, data=data, **zfp).attrs.update(attrs)
    return path


class TestFilters:
    """Filters HDF5 lacks, such as ZFP (32013), come from hdf5plugin."""

    _code = "\n".join(
        [
            "import sys, numpy as np, dascore as dc",
            "assert 'hdf5plugin' not in sys.modules",
            "args = iter(sys.argv[1:])",
            "for zfp, source in zip(args, args):",
            "    assert np.array_equal(dc.read(zfp)[0].data, dc.read(source)[0].data)",
        ]
    )

    @pytest.fixture(scope="class")
    def paths(self, tmp_path_factory):
        """A ZFP copy of an OptoDAS file, and the original."""
        source = fetch("decimated_optodas.hdf5")
        path = tmp_path_factory.mktemp("zfp") / "optodas.hdf5"
        return _zfp_copy(source, path, "data"), source

    @pytest.fixture(scope="class")
    def puniu_paths(self, tmp_path_factory):
        """A ZFP copy of a Puniu file, whose reader slices h5py itself."""
        folder = tmp_path_factory.mktemp("zfp_puniu")
        source = write_puniu(folder / "source.h5")
        return _zfp_copy(source, folder / "puniu.h5", "default"), source

    @pytest.fixture
    def uninstalled(self, paths, monkeypatch, hide_module):
        """hdf5plugin as if not installed: ZFP unregistered and not importable."""
        hdf5plugin = pytest.importorskip("hdf5plugin")
        h5py.h5z.unregister_filter(hdf5plugin.ZFP_ID)
        # Dropped, so importing it again registers its filters again.
        for name in [x for x in sys.modules if x.split(".")[0] == "hdf5plugin"]:
            monkeypatch.delitem(sys.modules, name)
        hide_module("hdf5plugin")
        yield
        hdf5plugin.register("zfp")

    @pytest.mark.skipif(
        sys.platform == "emscripten", reason="emscripten does not support processes"
    )
    def test_read(self, puniu_paths, paths):
        """In a fresh process, where only dascore imports hdf5plugin, data read."""
        cmd = [sys.executable, "-c", self._code, *map(str, puniu_paths + paths)]
        out = subprocess.run(cmd, timeout=120, capture_output=True, text=True)
        assert out.returncode == 0, out.stderr

    @pytest.mark.parametrize("load", [dc.read, dc.spool])
    def test_install_after_error(self, paths, uninstalled, monkeypatch, load):
        """Without hdf5plugin, reading names the filter; once installed, it reads."""
        match = r"HDF5 filter 32013 H5Z-ZFP.*pip install hdf5plugin"
        with pytest.raises(MissingOptionalDependencyError, match=match):
            load(paths[0])[0]
        monkeypatch.delitem(sys.modules, "hdf5plugin")  # as if installed now
        expected = dc.read(paths[1])[0].data
        np.testing.assert_array_equal(load(paths[0])[0].data, expected)

    def test_other_read_error(self, tmp_path, hide_module):
        """With hdf5plugin hidden, a corrupt gzip chunk still raises HDF5's error."""
        hide_module("hdf5plugin")
        path = tmp_path / "corrupt.hdf5"
        shutil.copyfile(fetch("decimated_optodas.hdf5"), path)
        with h5py.File(path, "r+") as h5:
            data = h5["data"][:]
            del h5["data"]
            kwargs = {"chunks": data.shape, "compression": "gzip"}
            out = h5.create_dataset("data", data=data, **kwargs)
            out.id.write_direct_chunk((0, 0), b"not deflate")
        with pytest.raises(OSError, match="filter returned failure"):
            dc.read(path)


class TestUnsupportedVersion:
    """A detected version with no reader is reported, not dropped silently."""

    @pytest.fixture(scope="class")
    def directory(self, tmp_path_factory):
        """A folder holding one OptoDAS file of an unknown version."""
        path = tmp_path_factory.mktemp("optodas_unsupported")
        out = path / "future.hdf5"
        shutil.copyfile(fetch("opto_das_v7_1.hdf5"), out)
        with h5py.File(out, "r+") as h5:
            h5["fileVersion"][()] = 99
        return path

    def test_read_raises(self, directory):
        """Reading names the format and the missing version."""
        with pytest.raises(UnknownFiberFormatError, match=r"no version: \[99\]"):
            dc.read(directory / "future.hdf5")

    def test_spool_warns(self, directory):
        """A folder spool warns for the file it skips."""
        with pytest.warns(UserWarning, match=r"future.hdf5.*no version: \[99\]"):
            spool = dc.spool(directory).update()
        assert not len(spool)

    def test_requested_version_quiet(self, directory):
        """A version the caller asked for skips files without a warning."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = dc.scan(directory, file_format="OptoDAS", file_version="12")
        assert not len(out)

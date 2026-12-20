"""Tests for what the readers labelling rows by SEED id share: MiniSEED, SAC, ASDF."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from typing import get_args

import h5py
import numpy as np
import pytest

import dascore as dc
from dascore.constants import CONFLICT
from tests.test_io.test_asdf.test_asdf import write_asdf
from tests.test_io.test_mseed.test_mseed import _write_mseed
from tests.test_io.test_sac.test_sac import write_sac

_COORDS = {"seed_id", "source_id", "network", "station", "location", "channel", "time"}


def _mseed_trace(path, seed_id, ms, value):
    """Write a MiniSEED 3 file of one trace."""
    pytest.importorskip("pymseed")
    *codes, channel = seed_id.split(".")
    _write_mseed(
        path,
        source_ids=[f"FDSN:{'_'.join(codes)}_{'_'.join(channel)}"],
        starts=[1_704_067_200_000_000_000 + ms * 1_000_000],
        data_samples=[np.full(10, value, np.int32)],
    )


def _mseed2_trace(path, seed_id, ms, value):
    """Write a MiniSEED 2 file of one trace, its channel code padded by hand."""
    pytest.importorskip("pymseed")
    *codes, channel = seed_id.split(".")
    _write_mseed(
        path,
        format_version=2,
        source_ids=[f"FDSN:{'_'.join(codes)}_H_H_Z"],
        starts=[1_704_067_200_000_000_000 + ms * 1_000_000],
        data_samples=[np.full(10, value, np.int32)],
    )
    with path.open("r+b") as stream:
        stream.seek(15)
        stream.write(channel.ljust(3).encode())


def _sac_trace(path, seed_id, ms, value):
    """Write a SAC file."""
    codes = dict(zip(("knetwk", "kstnm", "khole", "kcmpnm"), seed_id.split(".")))
    fields = codes | {"delta": 0.1, "nzsec": ms // 1000, "nzmsec": ms % 1000}
    write_sac(path, np.full(10, value), **fields)


def _asdf_trace(path, seed_id, ms, value):
    """Write an ASDF file of one trace."""
    write_asdf(path, [(seed_id, ms * 1_000_000, 10.0, 10, "raw_data")])
    group = "Waveforms/" + ".".join(seed_id.split(".")[:2])
    with h5py.File(path, "r+") as h5:
        h5[f"{group}/{seed_id}__start__end__raw_data"][...] = value


# Each writes ten samples at 10 Hz, all of one value, starting `ms` in.
_WRITERS = {
    "mseed": (_mseed_trace, "mseed"),
    "mseed2": (_mseed2_trace, "mseed"),
    "sac": (_sac_trace, "sac"),
    "asdf": (_asdf_trace, "h5"),
}


@pytest.fixture(params=_WRITERS)
def write(request, tmp_path):
    """Return a function writing one trace a file to tmp_path, per format."""
    func, extension = _WRITERS[request.param]

    def _write(seed_id, ms, value):
        path = tmp_path / f"{seed_id}_{ms}.{extension}"
        func(path, seed_id, ms, value)
        return path

    return _write


@pytest.fixture(params=["memory", "directory"])
def open_spool(request, tmp_path):
    """Return a function opening tmp_path as each kind of spool."""

    def _open():
        spool = dc.spool(tmp_path).update(progress=None)
        return spool if request.param == "directory" else dc.spool(list(spool))

    return _open


class TestLabels:
    """One source has one label, whatever the format."""

    @pytest.mark.parametrize("channel", ["HHZ", "HZ", "Z", ""])
    def test_short_channel_codes(self, tmp_path, channel):
        """A short or blank code reads the same from every format."""
        seed_id = f"XX.STA.00.{channel}"
        for name in ("mseed2", "sac", "asdf"):
            func, extension = _WRITERS[name]
            path = tmp_path / f"{name}.{extension}"
            func(path, seed_id, 0, 1)
            (patch,) = dc.read(path)
            assert patch.get_array("seed_id").tolist() == [seed_id]
            assert patch.get_array("channel").tolist() == [channel]


class TestJoins:
    """Files of several traces join by trace, then stack by label."""

    @pytest.mark.parametrize("conflict", get_args(CONFLICT))
    @pytest.mark.parametrize("late", [0, 500])
    def test_stations_stay_apart(self, write, open_spool, conflict, late):
        """Two files of each station, B half a file late, join by station only."""
        expected = {}
        for num, seed_id in enumerate(("UU.A.01.HHZ", "UU.B.01.HHZ")):
            for hour in (0, 1):
                write(seed_id, hour * 1000 + num * late, 10 * num + hour)
            expected[seed_id] = [10 * num] * 10 + [10 * num + 1] * 10
        out = open_spool().chunk(time=None, conflict=conflict)
        assert {
            (x.get_array("seed_id").item(), x.get_array("station").item()): (
                x.data[0].tolist()
            )
            for x in out
        } == {(key, key.split(".")[1]): value for key, value in expected.items()}
        assert len(out) == 2

    def test_components_stack(self, write, open_spool):
        """Three components in files of their own stack, each under its id."""
        values = {"UU.AR.01.HHE": 1, "UU.AR.01.HHN": 2, "UU.AR.01.HHZ": 3}
        for seed_id, value in values.items():
            for hour in (0, 1):
                write(seed_id, hour * 1000, value)
        (patch,) = open_spool().chunk(time=None).concatenate(seed_id=None)
        assert patch.shape == (3, 20)
        rows = zip(patch.get_array("seed_id").tolist(), patch.data.tolist())
        assert dict(rows) == {key: [value] * 20 for key, value in values.items()}
        vertical = patch.select(channel="HHZ")
        assert vertical.get_array("seed_id").tolist() == ["UU.AR.01.HHZ"]
        assert np.all(vertical.data == 3)

    def test_stations_by_components(self, write, open_spool):
        """The stacked traces unstack by station and channel, one of them missing."""
        values = {"UU.AR.01.HHN": 1, "UU.AR.01.HHZ": 2, "UU.BZ.01.HHZ": 3}
        for seed_id, value in values.items():
            for hour in (0, 1):
                write(seed_id, hour * 1000, value)
        (patch,) = open_spool().chunk(time=None).concatenate(seed_id=None)
        cube = patch.unstack(seed_id=("station", "channel"), fill_value=0)
        assert cube.dims == ("station", "channel", "time")
        assert cube.dtype == patch.dtype
        assert cube.data[..., 0].tolist() == cube.data[..., -1].tolist()
        assert cube.data[..., 0].tolist() == [[1, 2], [0, 3]]
        for name in ("seed_id", "source_id"):
            assert cube.coords.dim_map[name] == ("station", "channel")
            assert (cube.get_array(name) == "").tolist() == [[0, 0], [1, 0]]
        assert cube.coords.dim_map["network"] == ("station",)

    def test_storage_does_not_stop_a_join(self, tmp_path, open_spool):
        """How a file stores its records is no reason to keep its traces apart."""
        pymseed = pytest.importorskip("pymseed")
        encodings = (pymseed.DataEncoding.STEIM1, pymseed.DataEncoding.STEIM2)
        # The length of a MiniSEED 3 record depends on that of its station code.
        for station in ("A", "BCD"):
            for num, encoding in enumerate(encodings):
                _write_mseed(
                    tmp_path / f"{station}{num}.mseed",
                    source_ids=[f"FDSN:UU_{station}_01_H_H_Z"],
                    starts=[1_704_067_200_000_000_000 + num * 1_000_000_000],
                    encoding=encoding,
                )
        merged = open_spool().chunk(time=None).sort("seed_id")
        (patch,) = merged.concatenate(seed_id=None)
        assert patch.shape == (2, 20)
        assert patch.get_array("station").tolist() == ["A", "BCD"]

    def test_merged_traces_have_names(self, write, open_spool, tmp_path_factory):
        """Merged traces of one time span go to files of their own."""
        seed_ids = ["UU.A.01.HHE", "UU.A.01.HHZ", "UU.B.01.HHZ"]
        for seed_id in seed_ids:
            for hour in (0, 1):
                write(seed_id, hour * 1000, 1)
        merged = open_spool().chunk(time=None)
        out = dc.examples.spool_to_directory(merged, tmp_path_factory.mktemp("out"))
        assert len(list(out.iterdir())) == 3
        names = merged.get_patch_names().tolist()
        assert names == [x.get_patch_name() for x in merged]
        assert sorted(y for x in names for y in x.split("__") if y in seed_ids) == (
            seed_ids
        )


class TestScan:
    """What a scan and an index state is what a read gives."""

    @pytest.fixture(params=["mseed", "sac", "asdf"])
    def path(self, request, tmp_path):
        """A file of each format, of several patches where the format allows."""
        path = tmp_path / f"file.{_WRITERS[request.param][1]}"
        if request.param == "sac":
            return write_sac(path)
        if request.param == "asdf":
            return write_asdf(path)
        ids = ["FDSN:XX_A__H_H_Z", "FDSN:XX_B__H_H_Z", "FDSN:XX_A_01_H_H_N", "x.y"]
        pytest.importorskip("pymseed")
        return _write_mseed(path, source_ids=ids)

    def test_scan_matches_read(self, path):
        """Every coordinate and attribute of every patch is the same."""
        scanned, read = dc.scan_payloads(path), list(dc.read(path))
        assert len(scanned) == len(read) > 0
        for meta, patch in zip(scanned, read, strict=True):
            assert set(patch.coords.coord_map) == _COORDS
            assert patch.dims == meta.dims == ("seed_id", "time")
            assert meta.coords == patch.coords
            assert dict(meta.attrs) == dict(patch.attrs)
        for summary, patch in zip(dc.scan(path), read, strict=True):
            assert summary.coords == patch.summary.coords

    def test_index_matches_read(self, path):
        """A directory spool gives the patches a read does."""
        read = {x._source.key: x for x in dc.read(path)}
        spool = dc.spool(path.parent).update(progress=None)
        assert len(spool) == len(read)
        for patch in spool:
            assert patch == read[patch._source.key]

    def test_older_index_rebuilt(self, path):
        """Rows of an index which numbered channels are read again."""
        spool = dc.spool(path.parent).update(progress=None)
        index_path = spool.indexer.index_path
        spool.indexer.close()
        with closing(sqlite3.connect(index_path)) as con, con:
            con.executescript(
                """
                UPDATE meta_data SET index_version = 46;
                UPDATE patches SET dims = 'channel,time';
                DELETE FROM patch_coords WHERE coord_name = 'channel';
                UPDATE patch_coords SET coord_name = 'channel', coord_dims = 'channel'
                    WHERE coord_name = 'seed_id';
                """
            )
        contents = dc.spool(path.parent).get_contents()
        assert set(contents["dims"]) == {"seed_id,time"}
        read = [str(x.get_coord("seed_id").min()) for x in dc.read(path)]
        assert sorted(contents["seed_id_min"]) == sorted(read)


class TestRoundTrip:
    """DASDAE keeps the ids."""

    def test_dasdae(self, write, tmp_path_factory):
        """A stack written and read back has its labels and coordinates."""
        paths = [write(f"UU.{x}..HHZ", 0, 1) for x in ("A", "B")]
        (patch,) = dc.spool([dc.read(x)[0] for x in paths]).concatenate(seed_id=None)
        path = tmp_path_factory.mktemp("dasdae") / "out.h5"
        patch.io.write(path, "DASDAE")
        (out,) = dc.read(path)
        assert out == patch
        assert out.get_array("seed_id").tolist() == ["UU.A..HHZ", "UU.B..HHZ"]

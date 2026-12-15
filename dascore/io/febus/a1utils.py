"""Utilities for Febus."""

from __future__ import annotations

import warnings
from collections import namedtuple
from collections.abc import Iterator

import numpy as np

import dascore as dc
from dascore.core import get_coord, get_coord_manager
from dascore.core.coordmanager import CoordManager
from dascore.exceptions import InvalidFiberFileError
from dascore.io.utils import (
    drop_blank_attrs,
    step_from_rate,
    windows_to_slices,
)
from dascore.utils.misc import (
    _maybe_unpack,
    maybe_get_items,
    tukey_fence,
    unbyte,
)
from dascore.utils.time import to_exact_fraction

# --- Getting format/version

_FebusSlice = namedtuple(
    "_FebusSlice",
    ["group", "group_name", "source", "source_name", "zone", "zone_name", "data_name"],
)


_FebusTime = namedtuple(
    "_FebusTime",
    ["block_time", "time_step", "idx_start", "idx_stop", "step"],
)


def _get_zone_time(feb):
    """
    Attempt to get time information for the current zone.

    The files are very inconsistent across versions, so, to try to support
    as many febus files as possible, this function does a lot of heavy lifting.

    Danger: Here be dragons.
    """

    def get_data_index(block_pad, block_no_pad) -> tuple[int, int]:
        """
        Compute the index of data, removing redundancy.

        # Note: This function is based on a similar function in Febus'
        febus_optics_lib.
        """
        to_remove = block_pad - block_no_pad
        # Need to handle even/odd cases to see which samples to remove.
        assert to_remove >= 0
        quotient, reminder = divmod(to_remove, 2)
        start = int(max(0, quotient))
        end = int(block_pad - 1 - (reminder + quotient))
        return start, end

    zone = feb.zone
    block_time = _get_block_time(feb)
    extents, spacing = zone.attrs["Extent"], zone.attrs["Spacing"]
    # different version use "Overlap" or "BlockOverlap"
    # if neither exist, default to 100 (according to the FEBUS template)
    overlap_attr = zone.attrs.get("Overlap", zone.attrs.get("BlockOverlap", 100))
    overlap = np.atleast_1d(_maybe_unpack(overlap_attr))[0]
    shape = feb.zone[feb.data_name].shape
    # We need to determine if this a v1 file (no version in attrs). See # 589
    # and # 587. This could perhaps be made more robust in the future.
    has_version = "Version" in feb.zone.attrs
    # When the file has a version, the spacing can be trusted, otherwise
    # use spatial sampling.
    if has_version:
        block_pad = 1 + extents[3] - extents[2]
        dt, step = spacing[1] / 1_000, _step_from_ms(spacing[1])
    else:
        # In these versions of the files the extents appear to be wrong, but
        # they don't have overlaps so we can just use the shape.

        # Really early versions (< 2021) seem to have a hardcoded value of
        # 250000000 stored in zone.attrs["SamplingRate"]
        # We then use then spacing[1] instead (converted from milli-seconds)
        fsamp = float(_maybe_unpack(zone.attrs["SamplingRate"]))
        if fsamp < 1e8:
            dt, step = 1 / fsamp, step_from_rate(fsamp)
        else:
            spacing_ms = float(_maybe_unpack(zone.attrs["Spacing"][1]))
            dt, step = spacing_ms / 1_000.0, _step_from_ms(spacing_ms)
        block_pad = shape[1]

    # Apparently, if the extents are set to 0 the overlapping edges are still
    # in the file, otherwise they have been removed.
    # This does not, however, mean the block dimension match the actual
    # data length. We need to handle that issue separately.
    assert block_pad > 1
    overlaps_removed = extents[2] != 0
    if overlaps_removed:
        block_no_pad = round(block_time / dt)
    else:
        block_no_pad = int(round(block_pad / (1 + (overlap / 100)), 0))
    # Perform checks to make sure this is DAS data. If not, you need to use
    # the Febus parser. Just assert for now.
    missing_gauge = feb.zone.attrs.get("GaugeLength", None) is None
    flat = len(shape) == 2
    msg = (
        "Complex Febus file found. Either contact the DASCore developers or "
        "use the python library made by Febus."
    )
    assert not (missing_gauge or flat), msg
    # Next determine where the data actually live.
    idx_start, idx_stop = get_data_index(
        block_pad,
        block_no_pad,
    )
    return _FebusTime(block_time, dt, idx_start, idx_stop, step)


def _step_from_ms(spacing_ms):
    """
    The time step a Febus file states as a sample spacing in milliseconds.

    A spacing that is a simple number (25.0, or 0.9765625 for 1024 Hz)
    gives an exact step in seconds; any other keeps the nearest nanosecond.
    """
    frac = to_exact_fraction(spacing_ms)
    if frac is not None and frac > 0:
        return frac / 1_000
    return dc.to_timedelta64(float(spacing_ms) / 1_000)


def _get_block_time(feb):
    """Get the block time (time in seconds between each block)."""
    # Some files have this set. We haven't yet seen any files where this
    # values exists and is wrong, so we trust it (for now). This is probably
    # much faster than reading the whole time vector.
    br = _maybe_unpack(feb.zone.attrs.get("BlockRate", 0) / 1_000)
    if br > 0:
        return float(1 / br)
    # Otherwise we have to try to use the time vector. Here be dragons.
    time_shape = feb.source["time"].shape
    # Not sure why but time has the shape of [1, n] for some files and just
    # n for others. The first might imply different times for different
    # zones? We aren't set up to handle that, but we don't know if it can happen
    # so just assert here.
    assert np.max(time_shape) == np.prod(time_shape), (
        "Non flat 2d time vector is not supported by DASCore Febus reader."
    )
    # Get the average time spacing in each block. These can vary a bit so
    # account for outliers.
    time = np.squeeze(feb.source["time"][:])
    d_time = time[1:] - time[:-1]
    tmin, tmax = tukey_fence(d_time)
    d_time = d_time[(d_time >= tmin) & (d_time <= tmax)]
    # After removing outliers, the mean seems to work better than the median
    # for the test files we have. There is still a concerning amount of
    # variability.
    return float(_maybe_unpack(np.mean(d_time)))


def _is_psd(zone, data_name: str) -> bool:
    """Identify a spectral zone before interpreting its bins as block rows."""
    # In febus_2.h5 the Source still has the time-domain code [4, 2, 0].
    # Check the zone itself, and accept a PSD label even without DataDomain.
    product = data_name.partition("[")[0].strip().casefold()
    return product == "psd" or np.array_equal(zone.attrs.get("DataDomain"), [4, 3, 13])


def _flatten_febus_info(fi, *, warn_skipped: bool = False) -> tuple[_FebusSlice, ...]:
    """Collect time-series zones. Only metadata reads warn about skipped spectra."""
    out = []
    spectra = []
    for group_name, group in fi.items():
        for source_name, source in group.items():
            for zone_name, zone in source.items():
                # Skip time dataset (we only want zone groups).
                if zone_name == "time":
                    continue
                # get dataset name (not always StrainRate for older data)
                possible_ds_names = list(zone.keys())
                assert len(possible_ds_names) == 1
                data_name = possible_ds_names[0]
                if _is_psd(zone, data_name):
                    spectra.append(zone.name)
                    continue
                zlice = _FebusSlice(
                    group, group_name, source, source_name, zone, zone_name, data_name
                )
                out.append(zlice)
    if spectra:
        msg = f"Unsupported Febus A1 PSD in {', '.join(spectra)}."
        if not out:
            raise InvalidFiberFileError(msg)
        if warn_skipped:
            warnings.warn(f"{msg} Reading only time-series zones.", stacklevel=2)
    return tuple(out)


def _get_febus_version_str(hdf_fi) -> str:
    """Return the version string for febus file."""
    # Define a few root attrs that act as a "fingerprint"
    # all Febus DAS files have folders that start with fa (I hope).
    # Edit: They do not. I have simply removed this requirement (#525).
    inst_keys = sorted(hdf_fi.keys())
    expected_source_attrs = {
        "AmpliPower",
        "Hostname",
        "WholeExtent",
        "SamplingRate",
    }
    is_febus = True
    # Version 1, or what I think is version one (eg Valencia PubDAS data)
    # did not include a Version attr in Source dataset, so we use that as
    # the default.
    version = "1"
    for inst_key in inst_keys:
        inst = hdf_fi[inst_key]
        source_keys = set(inst.keys())
        is_febus = is_febus and all(x.startswith("Source") for x in source_keys)
        for source_key in source_keys:
            source = inst[source_key]
            # If the version is set in a Source use that version.
            # Hopefully this is the file version...
            version = unbyte(source.attrs.get("Version", version)).split(".")[0]
            is_febus = is_febus and expected_source_attrs.issubset(set(source.attrs))
    if inst_keys and is_febus:
        return version
    return ""


def _get_febus_attrs(feb: _FebusSlice) -> dict:
    """Get non-coordinate attrs from febus slice."""
    zone_attrs = feb.zone.attrs
    attr_mapping = {
        "GaugeLength": "gauge_length",
        # Febus states the pulse as a length in meters: its own library
        # declares PulseWidth with unit "m" (febus_optics_lib 1.4.2,
        # plugins/plugins_das_febus.py). It therefore keeps terra15's name
        # for the same quantity rather than pulse_width, which the shared
        # vocabulary defines as a time in seconds.
        "PulseWidth": "pulse_length",
        "Version": "folog_a1_software_version",
    }
    out = maybe_get_items(zone_attrs, attr_mapping, unpack_names=set(attr_mapping))
    out["group"] = feb.group_name
    # Hostname states the interrogator host; the top-level group is named
    # for it but is a container key, which a rewrite can rename. Format
    # detection already requires Hostname on every Source.
    out.update(maybe_get_items(feb.source.attrs, {"Hostname": "interrogator.name"}))
    drop_blank_attrs(out, ("interrogator.name",))
    out["source"] = feb.source_name
    out["zone"] = feb.zone_name
    out["schema_version"] = out.get("folog_a1_software_version", "").split(".")[0]
    out["dims"] = ("time", "distance")
    out["data_type"] = "strain_rate"
    out["data_units"] = "nanostrain/s"
    return out


def _get_time_coord(feb):
    """Get the time coordinate contained in the febus slice."""
    time = feb.source["time"]
    # In older version time shape is different, always grab first element.
    first_slice = tuple(0 for _ in time.shape)
    t_0 = time[first_slice]
    # Number of time blocks in the data cube.
    shape = feb.zone[feb.data_name].shape
    num_blocks = shape[0]
    time_info = _get_zone_time(feb)
    time_step = time_info.time_step
    total_time_rows = time_info.idx_stop - time_info.idx_start + 1
    # Get origin info, these are offsets from time to get to the first simple
    # of the block. These should always be non-positive.
    time_offset = feb.zone.attrs["Origin"][1] / 1_000  # also convert to s
    assert time_offset <= 0, "time offset must be non positive"
    # Create time coord.
    # Need to account for removing overlap times. Also, time vector refers
    # to the center of the block, so this finds the first non-overlapping
    # sample.
    total_start = t_0 + time_offset + time_info.idx_start * time_step
    # The length comes from the blocks rather than a span divided by the
    # step, which a nanosecond-rounded step (1/3e-4 Hz, say) can miscount.
    return get_coord(
        start=dc.to_datetime64(total_start),
        step=time_info.step,
        shape=(total_time_rows * num_blocks,),
    )


def _get_distance_coord(feb):
    """Get the distance coordinate associated with febus slice."""
    data_shape = feb.zone[feb.data_name].shape
    total_distance_inds = data_shape[2]
    # Get spacing between channels (in m)
    distance_step = feb.zone.attrs["Spacing"][0]
    # Get origin info, these are absolute for distance.
    distance_origin = feb.zone.attrs["Origin"][0]
    # Get the start/stop indices for the zone
    extent = feb.zone.attrs["Extent"]
    dist_ids = (extent[0], extent[1])
    # Create distance coord
    # Need to account for removing overlap times.
    start = dist_ids[0] * distance_step + distance_origin
    return get_coord(
        start=start,
        step=distance_step,
        shape=(total_distance_inds,),
        units="m",
    )


def _get_febus_coord_manager(feb: _FebusSlice) -> CoordManager:
    """Get a coordinate manager for febus slice."""
    coords = dict(
        time=_get_time_coord(feb),
        distance=_get_distance_coord(feb),
    )
    cm = get_coord_manager(coords=coords, dims=("time", "distance"))
    return cm


def _yield_attrs_coords(fi) -> Iterator[tuple[dict, CoordManager, _FebusSlice]]:
    """Scan a febus file, return metadata."""
    febuses = _flatten_febus_info(fi, warn_skipped=True)
    for febus in febuses:
        attr = _get_febus_attrs(febus)
        cm = _get_febus_coord_manager(febus)
        yield attr, cm, febus


def _get_source_patch_key(feb: _FebusSlice) -> str:
    """Return a stable patch identifier for Febus multi-patch files."""
    return f"{feb.group_name}:{feb.source_name}:{feb.zone_name}"


def _read_febus_array(febus: _FebusSlice, windows) -> np.ndarray:
    """
    Read a window of one zone's data as a (time, distance) array.

    The zone stores a 3-D cube of ``(block, row, distance)`` whose rows
    outside ``idx_start`` to ``idx_stop`` are the blocks' padding. The
    time axis `scan` reports is what is left, flattened, so a time window
    names a range of blocks and an offset into the first of them; only
    those blocks are read.
    """
    time_info = _get_zone_time(febus)
    data = febus.zone[febus.data_name]
    rows = time_info.idx_stop - time_info.idx_start + 1
    shape = (rows * data.shape[0], data.shape[2])
    time_slice, dist_slice = windows_to_slices(windows, shape)
    length = time_slice.stop - time_slice.start
    width = dist_slice.stop - dist_slice.start
    if not length or not width:
        return np.empty((length, width), dtype=data.dtype)
    first = time_slice.start // rows
    # the last block the window touches, counted from its last sample
    last = (time_slice.stop - 1) // rows
    block = data[
        first : last + 1, time_info.idx_start : time_info.idx_stop + 1, dist_slice
    ]
    flat = block.reshape(-1, block.shape[2])
    offset = time_slice.start - first * rows
    return flat[offset : offset + length]

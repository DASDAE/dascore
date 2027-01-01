"""Utilities for segy."""

from __future__ import annotations

import re
import warnings

import numpy as np

# --- Getting format/version
import pandas as pd

import dascore as dc
from dascore import to_float
from dascore.core import get_coord_manager
from dascore.exceptions import InvalidFiberFileError, InvalidSpoolError, PatchError
from dascore.io.utils import require_grid
from dascore.utils.misc import optional_import

# Bytes per sample of each SEG-Y (rev 2.1) data sample format code.
_SAMPLE_BYTES = {1: 4, 2: 4, 3: 2, 4: 4, 5: 4, 6: 8, 7: 3, 8: 1}
_SAMPLE_BYTES |= {9: 8, 10: 4, 11: 2, 12: 8, 15: 3, 16: 1}

# Silixa's textual header line stating the start below the second, eg
# "C13 UTC File Time stamp: 2019/04/24 22:24:24.846233 (UTC)" (#1311) or
# "C11 UTC Time stamp: 2019/07/07 12:14:03.902170 (UTC)" (Booth et al., 2020,
# doi:10.6084/m9.figshare.12410390) or
# "C13 GPS Time stamp: 2017/07/28 18:05:57.734000 (UTC)" (conoco_segy_1.sgy).
_TEXT_START = re.compile(
    rb"(?:UTC|GPS) (?:File )?Time stamp: *(\d{4}/\d{2}/\d{2}) +"
    rb"(\d{2}:\d{2}:\d{2}\.\d{1,9})"
)

# Silixa's textual header line stating the data type, and maybe the scale, eg
# "C14 AMPLITUDE VALUES PROPORTIONAL TO STRAINRATE; SC= X11600 TO NM/M/S" or
# "C9 Amplitude values are proportional to strainrate." (conoco_segy_1.sgy).
_TEXT_STRAIN_RATE = re.compile(
    r"PROPORTIONAL TO STRAINRATE(?:; *SC= *X *(\d+(?:\.\d+)?) TO NM/M/S)?",
    re.IGNORECASE,
)


def twos_comp(bytes_, byteorder="big"):
    """Decode a signed integer from bytes."""
    return int.from_bytes(bytes_, byteorder, signed=True)


def _parse_binary_header(fp):
    """
    Return (byte order, version) if the file holds SEG-Y data, else None.

    The format code (1 to 16) is plausible in only one byte order, which
    settles it. A non-standard minor revision (eg 1.80) is reported as
    "major.0", and only when whole traces fill the file. Based on ObsPy's
    implementation written by Lion Krischer.
    https://github.com/obspy/obspy/blob/master/obspy/io/segy/core.py
    """
    # A SEG-Y file opens with a textual header, never an HDF5 signature;
    # the binary header checks alone can pass on an HDF5 file's bytes.
    fp.seek(0)
    if fp.read(8) == b"\x89HDF\r\n\x1a\n":
        return None
    # Read 400byte header into byte string.
    fp.seek(3200)
    header = fp.read(400)
    if len(header) < 400:
        return None
    major, minor = header[300:302]
    for endian in ("big", "little"):
        # The trace and sample counts and the sample interval are unsigned,
        # so none can be negative and only the sample count is checked;
        # the extended header count is signed, -1 meaning a variable number.
        samples, code, fixed_length = (
            int.from_bytes(header[i : i + 2], endian) for i in (20, 24, 302)
        )
        extended = twos_comp(header[304:306], endian)
        checks = (
            # First check that some samples are defined.
            samples > 0,
            # Ensure the data sample format code is valid (2.1 standard range).
            1 <= code <= 16,
            major in {0, 1, 2, 3},
            fixed_length in {0, 1},
        )
        if all(checks):
            break
    else:
        return None
    if endian == "little" and major == 0 and minor in {1, 2, 3}:
        # segyio writes the revision as one little-endian word (00 01 = 1.0).
        major, minor = minor, major
    if minor not in {0, 1, 2, 3, 100}:
        # Some producers write a non-standard minor revision (eg 1.80); read
        # those as the major revision when whole traces fill the file exactly.
        sample_bytes = _SAMPLE_BYTES.get(code, 0)
        size = fp.seek(0, 2) - 3600 - 3200 * max(extended, 0)
        if not sample_bytes or size <= 0 or size % (240 + samples * sample_bytes):
            return None
        minor = 0
    return endian, f"{major}.{minor}"


def _open_segy(path, segyio):
    """Return the segyio file, in its header's byte order, and raw text header."""
    with open(path, "rb") as fp:
        parsed = _parse_binary_header(fp)
        fp.seek(0)
        text = fp.read(3200)  # Raw, as segyio decodes ASCII text as EBCDIC.
    endian = parsed[0] if parsed else "big"
    return segyio.open(str(path), ignore_geometry=True, endian=endian), text


def _sample_count(fi, warn=True) -> int:
    """
    Return the number of samples per trace.

    segyio lays traces out with the binary header's count. Where every
    trace header states one smaller count, that count is used, with a
    warning; trace headers disagreeing among themselves, or stating more
    samples than a trace holds, raise.
    """
    segyio = optional_import("segyio")
    stored = len(fi.samples)
    # Unsigned two-byte counts, which segyio returns signed (40000 as -25536).
    stated = fi.attributes(segyio.TraceField.TRACE_SAMPLE_COUNT)[:] & 0xFFFF
    counts = np.unique(stated)
    if len(counts) > 1:
        stated = ", ".join(str(x) for x in counts)
        msg = (
            f"SEG-Y trace headers state different sample counts ({stated}); "
            f"the binary header states {stored}."
        )
        raise InvalidFiberFileError(msg)
    count = int(counts[0])
    if count > stored:
        msg = (
            f"Every SEG-Y trace header states {count} samples, more than the "
            f"{stored} the binary header lays each trace out with."
        )
        raise InvalidFiberFileError(msg)
    if count < stored and warn:
        msg = (
            f"The SEG-Y binary header states {stored} samples per trace, but "
            f"every trace header states {count}; reading {count}."
        )
        warnings.warn(msg, UserWarning)
    return count


def _get_coords(fi, text):
    """
    Get coordinates of the segy file.

    Time comes from the SEGY format of year, julian day, hour, minute, second,
    refined below the second by the textual header where it states the start.

    Distance axis is channel number. If the user knows the delta_x,
    then the axis should be modified.

    If a user knows the dx, change from channel to distance using
    patch.update_coords after reading

    Trace header positions, where stated, become x, y and z coordinates
    along channel.
    """
    segyio = optional_import("segyio")
    trace_field = segyio.TraceField
    header_0 = fi.header[0]

    # Get time array from SEGY headers.
    starttime = _get_time_from_text(text, _get_time_from_header(header_0))
    # An unsigned two-byte interval, which segyio returns signed.
    interval = int(header_0[trace_field.TRACE_SAMPLE_INTERVAL]) & 0xFFFF
    dt = np.timedelta64(interval, "us")
    time_array = starttime + dt * np.arange(_sample_count(fi))

    # Get distance array from SEGY header
    channel = np.arange(len(fi.header))

    coords = get_coord_manager(
        {"time": time_array, "channel": channel, **_get_trace_positions(fi)},
        dims=("time", "channel"),
    )
    return coords


def _scaled_field(fi, field, scalar):
    """Return a trace header field over all traces, with its scalar applied."""
    segyio = optional_import("segyio")
    values = fi.attributes(getattr(segyio.TraceField, field))[:].astype(np.float64)
    scale = fi.attributes(getattr(segyio.TraceField, scalar))[:].astype(np.float64)
    # A scalar of 0 means 1, and a negative one divides.
    scale[scale == 0] = 1
    return np.where(scale > 0, values * scale, values / np.abs(scale))


def _get_trace_positions(fi):
    """
    Return x, y and z coordinates along channel from the trace headers.

    x and y come from GroupX and GroupY, else CDP_X and CDP_Y, and z from
    ReceiverGroupElevation. Traces with x and y both zero are unlocated and
    get NaN. Nothing is returned when no trace is located.
    """
    for x_field, y_field in (("GroupX", "GroupY"), ("CDP_X", "CDP_Y")):
        x = _scaled_field(fi, x_field, "SourceGroupScalar")
        y = _scaled_field(fi, y_field, "SourceGroupScalar")
        located = (x != 0) | (y != 0)
        if located.any():
            break
    else:
        return {}
    out = {"x": x, "y": y}
    z = _scaled_field(fi, "ReceiverGroupElevation", "ElevationScalar")
    if z.any():
        out["z"] = z
    return {
        name: (("channel",), np.where(located, value, np.nan))
        for name, value in out.items()
    }


def _get_time_from_header(header):
    """
    Get the start time from the SEGY trace header date fields.

    The fields are added up, so a second of 60 rolls into the next minute.
    Without a usable year and day, warn and return timedelta64(0), so time
    is relative to the first sample.
    """
    segyio = optional_import("segyio")
    trace_field = segyio.TraceField

    year = header[trace_field.YearDataRecorded]
    julday = header[trace_field.DayOfYear]
    hour = header[trace_field.HourOfDay]
    minute = header[trace_field.MinuteOfHour]
    second = header[trace_field.SecondOfMinute]
    # Years outside datetime64[ns] (eg two-digit years) would wrap silently.
    if not (1678 <= year <= 2261 and 1 <= julday <= 366):
        msg = (
            f"SEG-Y trace header date (year {year}, day {julday}) is not "
            "valid, so the time coordinate is relative to the first sample. "
            "To set the start: patch.update_coords(time="
            'patch.get_coord("time") + dc.to_datetime64(start)).'
        )
        warnings.warn(msg, UserWarning)
        return np.timedelta64(0, "ns")
    start = np.datetime64(f"{year:04d}-01-01", "ns")
    seconds = (((julday - 1) * 24 + hour) * 60 + minute) * 60 + second
    return start + np.timedelta64(seconds, "s")


def _get_time_from_text(text, start):
    """
    Return the textual header's sub-second start, else the trace header start.

    Only Silixa's "UTC (File) Time stamp" or "GPS Time stamp" line is read,
    and only where it falls in the second the trace header gives, so a stamp
    from another clock or event never moves the start. The header may be
    ASCII or EBCDIC.
    """
    match = _TEXT_START.search(text + text.decode("cp037").encode("latin-1"))
    if match is None or not np.issubdtype(start.dtype, np.datetime64):
        return start
    date, clock = (group.decode().replace("/", "-") for group in match.groups())
    try:
        stamp = np.datetime64(f"{date}T{clock}", "ns")
    except ValueError:
        return start
    return stamp if stamp.astype("datetime64[s]") == start else start


def _decode_text(text):
    """Return the textual header as lines, decoded as EBCDIC or ASCII."""
    # The decoding giving more ASCII letters and digits is the file's; a tie
    # (eg a blank header) is EBCDIC, as the standard says.
    decoded = max(
        (text.decode("cp037"), text.decode("latin-1")),
        key=lambda x: sum(char.isascii() and char.isalnum() for char in x),
    )
    lines = (decoded[i : i + 80] for i in range(0, len(decoded), 80))
    return "\n".join(x.replace("\x00", " ").rstrip() for x in lines).rstrip()


def _get_text_attrs(text):
    """
    Return the textual header, and the data type and units it states.

    Only Silixa's "PROPORTIONAL TO STRAINRATE" line is read. Its scale, eg
    "SC= X11600 TO NM/M/S", means a value times 11600 is in nm/m/s, so the
    data units are "11600 nm/m/s".
    """
    header = _decode_text(text)
    out = {"segy_text_header": header} if header else {}
    if match := _TEXT_STRAIN_RATE.search(header):
        out["data_type"] = "strain_rate"
        if match[1]:
            out["data_units"] = f"{match[1]} nm/m/s"
    return out


def _get_patch_with_channel_coord(patch):
    """Ensure the patch has a channel coordinate."""
    dims = set(patch.dims)
    non_time = next(iter(dims - {"time"}))
    msg = (
        f"Currently the segy writer only handles 'channel' as the non-time "
        f"dimension; this results in a loss of the '{non_time}' dimension."
    )
    warnings.warn(msg)
    coord = patch.get_coord(non_time)
    array = np.arange(len(coord))
    patch = patch.update_coords(**{non_time: array}).rename_coords(
        **{non_time: "channel"}
    )
    return patch


def _get_segy_compatible_patch(spool, round_error_max=3e-9):
    """
    Get a patch that will be writable as a segy file.
    Ensure coords are ("channel", "time").
    """
    # Ensure we have a single patch with coordinates time and distance.
    spool = [spool] if isinstance(spool, dc.Patch) else spool
    if len(spool) != 1:
        msg = "Can only write a spool with as single patch as segy."
        raise InvalidSpoolError(msg)
    patch = spool[0]
    dims = set(patch.dims)
    for dim in dims - {"time"}:
        if (coord := patch.get_coord(dim)).dtype.kind == "U":
            numbers = f"dc.get_coord(start=0, step=1, shape={len(coord)})"
            msg = (
                f"SEG-Y numbers its traces, so it cannot store the text labels of "
                f"{dim!r}. To write the traces without them, number them first: "
                f"patch.update_coords(channel=({dim!r}, {numbers}))"
            )
            msg += "." if dim == "channel" else f".set_dims(**{{{dim!r}: 'channel'}})."
            raise PatchError(msg)
    has_distance_or_channel = dims & {"distance", "channel"}
    if len(dims) != 2 or "time" not in dims or not has_distance_or_channel:
        msg = (
            "Can only save 2D patches to SEGY with a time dimension and "
            "either channel or distance dimensions."
        )
        raise PatchError(msg)
    # Currently we only support channels not distance dimension.
    if "channel" not in dims:
        patch = _get_patch_with_channel_coord(patch)
    # Ensure there will be no loss in the time sampling.
    # segy supports us precision
    require_grid(patch, ("time", "channel"), "SEGY")
    time = patch.get_coord("time")
    time_step = dc.to_float(time.step)
    new_samp = np.round(time_step, 6)
    round_error = np.abs(new_samp - time_step).max()
    if round_error > round_error_max:
        msg = (
            f"The segy format support us precision for temporal sampling. "
            f"The input patch has a time step of {time_step} which will result "
            "in a loss of precision. Either manually set the time step with "
            "patch.update_coords or resample the time axis with patch.resample"
        )
        raise PatchError(msg)
    # The headers hold the count of samples and the step in two unsigned bytes each.
    if len(time) > 65_535:
        msg = (
            "The SEGY writer stores at most 65535 samples per trace, but the input "
            f"patch has {len(time)}. Split it into shorter patches first, as "
            "Spool.chunk does with keep_partial=True."
        )
        raise PatchError(msg)
    if not 1 <= round(time_step * 1_000_000) <= 65_535:
        msg = (
            "The SEGY writer stores a time step of 1 to 65535 microseconds, but "
            f"that of the input patch is {time_step} seconds. Falling times need "
            'patch.sort_coords("time"), and a step out of range patch.resample.'
        )
        raise PatchError(msg)
    if (start := pd.Timestamp(dc.to_datetime64(time.min()))) != start.floor("s"):
        msg = (
            "The SEGY writer stores the start time in whole seconds, so "
            f"{start} will be written as {start.floor('s')}."
        )
        warnings.warn(msg)
    return patch.transpose("channel", "time")


def _make_time_header_dict(time_coord):
    """Make the time header dict from a time coordinate."""
    header = {}
    timestamp = pd.Timestamp(dc.to_datetime64(time_coord.min()))
    time_step_ms = np.round(to_float(time_coord.step) * 1_000_000)

    segyio = optional_import("segyio")
    trace_field = segyio.TraceField

    header[trace_field.YearDataRecorded] = timestamp.year
    header[trace_field.DayOfYear] = timestamp.day_of_year
    header[trace_field.HourOfDay] = timestamp.hour
    header[trace_field.MinuteOfHour] = timestamp.minute
    header[trace_field.SecondOfMinute] = timestamp.second
    header[trace_field.TRACE_SAMPLE_INTERVAL] = int(time_step_ms)
    header[trace_field.TRACE_SAMPLE_COUNT] = len(time_coord)

    return header


def _write_segy(spool, resource, version, segyio):
    """
    Private function for writing a patch/spool as SEGY.
    """
    patch = _get_segy_compatible_patch(spool)
    time, channel = patch.get_coord("time"), patch.get_coord("channel")
    channel_step = channel.step

    time_dict = _make_time_header_dict(time)
    bin_field = segyio.BinField
    spec = segyio.spec()

    spec.format = 1  # 1 means float32 TODO look into supporting more
    spec.samples = np.ones(len(time)) * len(channel)
    spec.ilines = range(len(channel))
    spec.xlines = [1]

    # For 32 bit float for now.
    data = patch.data.astype(np.float32)

    with segyio.create(resource, spec) as f:
        # Update the file header info.
        f.bin.update(tsort=segyio.TraceSortingFormat.INLINE_SORTING)
        f.bin.update(
            {
                bin_field.Samples: time_dict[segyio.TraceField.TRACE_SAMPLE_COUNT],
                bin_field.Interval: time_dict[segyio.TraceField.TRACE_SAMPLE_INTERVAL],
                bin_field.SEGYRevision: int(version.split(".")[0]),
                bin_field.SEGYRevisionMinor: int(version.split(".")[1]),
            }
        )
        # Then iterate each channel and dump to segy.
        for num, data in enumerate(data):
            header = dict(time_dict)
            header.update(
                {
                    segyio.su.offset: channel_step,
                    segyio.su.iline: num,
                    segyio.su.xline: 1,
                }
            )
            f.header[num] = header
            f.trace[num] = data

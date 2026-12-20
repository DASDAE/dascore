"""Utilities for MiniSEED IO."""

from __future__ import annotations

import struct
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import groupby
from struct import unpack
from typing import Any, Literal, TypeVar

import numpy as np

import dascore as dc
from dascore.constants import ONE_BILLION, snap_type
from dascore.core import get_coord, get_coord_manager
from dascore.core.source import ArraySource
from dascore.io.utils import stored_coord, windows_to_slices
from dascore.utils.io import BinaryReader, LocalPath, read_exactly

_T = TypeVar("_T", bound="_TraceSummary")
_T2 = TypeVar("_T2", bound="_SourceTrace")

_TEXT_ENCODING = 0
_INT16_ENCODING = 1
_INT32_ENCODING = 3
_FLOAT32_ENCODING = 4
_FLOAT64_ENCODING = 5
_STEIM1_ENCODING = 10
_STEIM2_ENCODING = 11

_ENCODING_DTYPE_MAP = {
    _TEXT_ENCODING: "S1",
    _INT16_ENCODING: "int32",
    _INT32_ENCODING: "int32",
    _FLOAT32_ENCODING: "float32",
    _FLOAT64_ENCODING: "float64",
    _STEIM1_ENCODING: "int32",
    _STEIM2_ENCODING: "int32",
}
_SAMPLE_TYPE_DTYPE_MAP = {
    "i": "int32",
    "f": "float32",
    "d": "float64",
    "t": "S1",
}
_SEED_CHARS = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
_SEED_CHARS_WITH_SPACE = _SEED_CHARS + b" "


@dataclass(frozen=True)
class _SourceTrace:
    """A SEED-identified trace's identity and timing, shared with ASDF."""

    source_id: str
    network: str
    station: str
    location: str
    seed_channel: str
    format_version: str
    start_ns: int
    sample_rate: float
    sample_count: int
    dtype: str

    @property
    def sample_step_ns(self) -> int:
        """Return the sample spacing in nanoseconds."""
        return _duration_ns(self.sample_rate)

    @property
    def sample_step(self) -> Fraction:
        """Return the exact sample spacing in seconds."""
        return _step_ns(self.sample_rate) / ONE_BILLION

    @property
    def next_start_ns(self) -> int:
        """Return the expected start time of the next contiguous segment."""
        return self.start_ns + _duration_ns(self.sample_rate, self.sample_count)


@dataclass(frozen=True)
class _TraceSummary(_SourceTrace):
    """MiniSEED trace identity, timing and record metadata."""

    sample_type: str
    encoding: str
    publication_version: int
    record_length: int


@dataclass(frozen=True, order=True)
class _TraceGroupKey:
    """Compatibility fields that define one MiniSEED output patch."""

    format_version: str
    network: str
    location: str
    seed_channel: str
    start_ns: int
    sample_rate: float
    sample_count: int


# Cached, as every record of a file asks for the step of the same few rates.
@lru_cache(maxsize=256, typed=True)
def _step_ns(sample_rate: float) -> Fraction:
    """Convert a MiniSEED sample rate to the exact sample spacing in nanoseconds."""
    if sample_rate == 0:
        msg = "MiniSEED sample rate cannot be zero."
        raise ValueError(msg)
    # MiniSEED negative sample rates encode the sample period in seconds.
    rate = Fraction(str(sample_rate))
    return ONE_BILLION * (1 / rate if rate > 0 else abs(rate))


def _continues(expected_start_ns: int, start_ns: int, sample_rate: float) -> bool:
    """
    Whether a record starting at start_ns continues a trace.

    When the sample spacing is not a whole number of nanoseconds, a record's
    start time is the writer's rounding of a fractional time and may differ
    from the expected start by one nanosecond either way (1009 samples at
    1024 Hz end at .5 ns). On a whole-nanosecond grid a nanosecond is a gap.
    """
    tolerance = 0 if _step_ns(sample_rate).denominator == 1 else 1
    return abs(expected_start_ns - start_ns) <= tolerance


def _duration_ns(sample_rate: float, sample_count: int = 1) -> int:
    """Convert a sample count and MiniSEED sample rate to nanoseconds."""
    return round(sample_count * _step_ns(sample_rate))


# Cached, as every record of a file names one of the same few sources.
@lru_cache(maxsize=4096)
def _source_id_to_nslc(pymseed, source_id: str) -> tuple[str, str, str, str]:
    """Return NSLC codes from a MiniSEED source ID."""
    parse_errors = (ValueError, TypeError)
    if source_id_error := getattr(pymseed, "SourceIDError", None):
        parse_errors = (*parse_errors, source_id_error)
    try:
        nslc = pymseed.sourceid2nslc(source_id)
    except parse_errors:
        return "", source_id, "", ""
    network, station, location, seed_channel = nslc
    return (
        "" if network is None else str(network),
        "" if station is None else str(station),
        "" if location is None else str(location),
        "" if seed_channel is None else str(seed_channel),
    )


def _record_dtype(record) -> str:
    """Return the decoded NumPy dtype name from a MiniSEED record header."""
    if sample_type := getattr(record, "sampletype", None):
        return _SAMPLE_TYPE_DTYPE_MAP.get(str(sample_type), "")
    encoding = int(getattr(record, "encoding", -1))
    return _ENCODING_DTYPE_MAP.get(encoding, "")


def _record_to_summary(record, pymseed) -> _TraceSummary:
    """Convert a PyMseed record header without unpacking samples."""
    return _TraceSummary(**_header_fields(record, pymseed))


def _header_fields(record, pymseed) -> dict[str, Any]:
    """Return what a PyMseed record's header states of a trace."""
    network, station, location, seed_channel = _source_id_to_nslc(
        pymseed, str(record.sourceid)
    )
    dtype = _record_dtype(record)
    return dict(
        source_id=str(record.sourceid),
        network=network,
        station=station,
        location=location,
        seed_channel=seed_channel,
        format_version=str(record.formatversion),
        start_ns=int(record.starttime),
        sample_rate=float(record.samprate),
        sample_count=int(record.samplecnt),
        dtype=dtype,
        sample_type=str(
            record.sampletype
            or {value: key for key, value in _SAMPLE_TYPE_DTYPE_MAP.items()}.get(
                dtype, ""
            )
        ),
        encoding=str(record.encoding),
        publication_version=int(getattr(record, "pubversion", 0) or 0),
        record_length=int(getattr(record, "reclen", 0) or 0),
    )


def _coalesce_source_traces(
    traces: Sequence[_T],
    can_merge: Callable[[_T, _T], bool],
    merge: Callable[[_T, _T], _T],
) -> list[_T]:
    """Merge contiguous traces for each MiniSEED source ID."""
    traces = sorted(traces, key=lambda x: (x.source_id, x.start_ns))
    out = []
    for _, source_group in groupby(traces, key=lambda x: x.source_id):
        pending = None
        for trace in source_group:
            if pending is None:
                pending = trace
                continue
            if can_merge(pending, trace):
                pending = merge(pending, trace)
            else:
                out.append(pending)
                pending = trace
        if pending is not None:
            out.append(pending)
    return out


def _can_merge_summaries(pending: _TraceSummary, summary: _TraceSummary) -> bool:
    """Whether two headers belong to the same contiguous source segment."""
    return (
        pending.sample_rate == summary.sample_rate
        and pending.format_version == summary.format_version
        and _continues(pending.next_start_ns, summary.start_ns, pending.sample_rate)
        and pending.dtype == summary.dtype
        and pending.encoding == summary.encoding
    )


def _merge_summaries(pending: _T, summary: _T) -> _T:
    """Combine contiguous header counts while keeping the original grid."""
    fields: dict[str, Any] = dict(
        pending.__dict__,
        sample_count=pending.sample_count + summary.sample_count,
        record_length=max(pending.record_length, summary.record_length),
    )
    # What `replace` does in more time, for each of a file's many records.
    return type(pending)(**fields)


def _coalesce_source_summaries(summaries: list[_TraceSummary]) -> list[_TraceSummary]:
    """Merge contiguous record summaries for the same source ID."""
    return _coalesce_source_traces(summaries, _can_merge_summaries, _merge_summaries)


def _scan_segments(path: LocalPath, pymseed) -> list[_TraceSummary]:
    """Read and coalesce MiniSEED record metadata without unpacking samples."""
    summaries = []
    for record in pymseed.MS3Record.from_file(str(path), unpack_data=False):
        summary = _record_to_summary(record, pymseed)
        if summary.sample_count:
            summaries.append(summary)
    return _coalesce_source_summaries(summaries)


def _get_group_key(segment: _SourceTrace) -> _TraceGroupKey:
    """Return the compatibility key used to merge traces into a patch."""
    return _TraceGroupKey(
        format_version=segment.format_version,
        network=segment.network,
        location=segment.location,
        seed_channel=segment.seed_channel,
        start_ns=segment.start_ns,
        sample_rate=segment.sample_rate,
        sample_count=segment.sample_count,
    )


def _group_segments(
    segments: Sequence[_SourceTrace], get_key: Callable = _get_group_key
):
    """Yield compatible segment groups, each in channel order."""
    segments = sorted(segments, key=lambda x: (get_key(x), x.station, x.source_id))
    for key, group in groupby(segments, key=get_key):
        yield key, list(group)


def _allocate_rows(
    traces: Sequence[_T2], windows
) -> tuple[Sequence[_T2], slice, np.ndarray]:
    """Select a group's windowed traces and allocate their output rows."""
    dtype = np.result_type(*[item.dtype for item in traces])
    channels, time = windows_to_slices(windows, (len(traces), traces[0].sample_count))
    selected = traces[channels]
    return selected, time, np.empty((len(selected), time.stop - time.start), dtype)


def _get_channel_map(segments: Sequence[_SourceTrace]) -> dict[str, int]:
    """Return stable channel indices for MiniSEED sources."""
    source_ids = dict.fromkeys(
        x.source_id for x in sorted(segments, key=lambda y: (y.station, y.source_id))
    )
    return {source_id: ind for ind, source_id in enumerate(source_ids)}


def _source_patch_key(group_key: _TraceGroupKey) -> str:
    """Return a stable source patch ID for a MiniSEED group."""
    source_key = ".".join(
        (group_key.network, group_key.location, group_key.seed_channel)
    )
    rate_key = format(group_key.sample_rate, ".17g")
    return (
        f"v{group_key.format_version}:{source_key}:"
        f"{group_key.start_ns}:{rate_key}:{group_key.sample_count}"
    )


def _get_coords(
    segments: Sequence[_SourceTrace],
    channel_map: dict[str, int] | None = None,
    snap: snap_type = (),
):
    """Return DASCore coordinates from compatible MiniSEED segments."""
    segments = sorted(segments, key=lambda x: (x.station, x.source_id))
    first = segments[0]
    sample_count = first.sample_count
    source_ids = tuple(x.source_id for x in segments)
    channel_values = (
        tuple(channel_map[x.source_id] for x in segments)
        if channel_map is not None
        else tuple(range(len(segments)))
    )
    start = np.datetime64(first.start_ns, "ns")
    return {
        "channel": stored_coord(np.asarray(channel_values), snap, name="channel"),
        "time": get_coord(
            start=start,
            step=first.sample_step,
            shape=(sample_count,),
        ),
        "source_id": (("channel",), source_ids),
        "network": (("channel",), tuple(x.network for x in segments)),
        "station": (("channel",), tuple(x.station for x in segments)),
        "location": (("channel",), tuple(x.location for x in segments)),
        "seed_channel": (("channel",), tuple(x.seed_channel for x in segments)),
    }


def _metadata_from_segments(
    group_key,
    segments: list[_TraceSummary],
    channel_map: dict[str, int] | None = None,
    snap: snap_type = (),
) -> dc.PatchMeta:
    """Create the metadata of compatible MiniSEED record summaries."""
    first = min(segments, key=lambda item: (item.station, item.source_id))
    attrs = {
        "data_type": "",
        "tag": ".".join((first.network, first.location, first.seed_channel)),
        "sample_rate": first.sample_rate,
        "sample_type": first.sample_type,
        "mseed_encoding": first.encoding,
        "mseed_publication_version": first.publication_version,
        "mseed_record_length": first.record_length,
    }
    return _patch_meta(segments, attrs, _source_patch_key(group_key), channel_map, snap)


def _patch_meta(
    segments: Sequence[_SourceTrace],
    attrs: dict,
    key: str,
    channel_map: dict[str, int] | None = None,
    snap: snap_type = (),
) -> dc.PatchMeta:
    """Create the metadata of one group of compatible traces."""
    coords = get_coord_manager(
        _get_coords(segments, channel_map, snap), dims=("channel", "time")
    )
    return dc.PatchMeta(
        attrs=attrs,
        coords=coords,
        dtype=np.result_type(*[segment.dtype for segment in segments]),
        source=ArraySource(key=key),
    )


def _scan_patches(path, pymseed, snap: snap_type = ()) -> list[dc.PatchMeta]:
    """Return the metadata of each patch in a MiniSEED file."""
    return _metadata_from_summaries(_scan_segments(path, pymseed), snap)


def _metadata_from_summaries(all_segments, snap: snap_type = ()):
    """Build metadata without repeating the record scan."""
    payloads = []
    channel_map = _get_channel_map(all_segments)
    for group_key, segments in _group_segments(all_segments):
        payload = _metadata_from_segments(group_key, segments, channel_map, snap)
        payloads.append(payload)
    return sorted(payloads, key=lambda x: x.coords.get_coord("channel").min())


def _is_seed_code(value: bytes, *, allow_space: bool = True) -> bool:
    """Return True if bytes are plausible SEED code bytes."""
    allowed = _SEED_CHARS_WITH_SPACE if allow_space else _SEED_CHARS
    return bool(value.strip()) and all(char in allowed for char in value)


def _detect_mseed_v2_header(header: bytes) -> bool:
    """Return True if a fixed MiniSEED 2 header looks valid."""
    if len(header) < 48:
        return False
    if not header[:6].isdigit():
        return False
    if header[6] not in b"DRQM":
        return False
    if header[7] not in (0, 32):
        return False
    if not _is_seed_code(header[8:13]):
        return False
    channel = header[15:18].rstrip(b" ")
    if channel and not _is_seed_code(channel, allow_space=False):
        return False
    if not _is_seed_code(header[18:20]):
        return False
    # The numbers are big-endian or, as some writers store them, little-endian.
    return any(_v2_numbers_valid(header, order) for order in "><")


def _v2_numbers_valid(header: bytes, order: str) -> bool:
    """Return True if a fixed MiniSEED 2 header's numbers look valid in order."""
    try:
        year, day = unpack(f"{order}HH", header[20:24])
        hour, minute, second = header[24:27]
        _unused, frac_seconds, sample_count = unpack(f"{order}BHH", header[27:32])
        data_offset, blockette_offset = unpack(f"{order}HH", header[44:48])
    except struct.error:
        return False
    valid_time = (
        1900 <= year <= 2600
        and 1 <= day <= 366
        and hour <= 23
        and minute <= 59
        and second <= 60
        and frac_seconds <= 9_999
    )
    valid_offsets = data_offset >= 48 and (
        blockette_offset == 0 or blockette_offset >= 48
    )
    return valid_time and valid_offsets and sample_count > 0


def _detect_format(stream: BinaryReader) -> tuple[str, str] | Literal[False]:
    """Return the (format, version) of a MiniSEED byte stream, or False."""
    header = read_exactly(stream, 48)
    if header.startswith(b"MS\x03"):
        return "MSEED", "3"
    if _detect_mseed_v2_header(header):
        return "MSEED", "2"
    return False

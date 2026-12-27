"""Utilities for MiniSEED IO."""

from __future__ import annotations

import re
import struct
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from functools import lru_cache
from itertools import groupby
from struct import unpack
from typing import Any, Literal, TypeVar

import numpy as np

import dascore as dc
from dascore.constants import _DASCORE_DIR, ONE_BILLION
from dascore.core import get_coord, get_coord_manager
from dascore.core.source import ArraySource
from dascore.io.utils import windows_to_slices
from dascore.utils.identity import H
from dascore.utils.io import BinaryReader, LocalPath, read_exactly
from dascore.utils.time import to_exact_fraction
from dascore.warnings import DASCoreWarning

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
    channel: str
    format_version: str
    start_ns: int
    sample_rate: float
    sample_count: int
    dtype: str
    # Which record of its source and start its first one is, in file order.
    # Records added at the end of the file leave it as it is.
    repeat: int = field(default=0, kw_only=True)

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
    # The unit a version 2 header states its start in; 0 for version 3.
    precision_ns: int = field(default=0, kw_only=True)


@dataclass(frozen=True, order=True)
class _TraceGroupKey:
    """Compatibility fields that define one MiniSEED output patch."""

    format_version: str
    network: str
    location: str
    channel: str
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
    # MiniSEED negative sample rates encode the sample period in seconds. A
    # rate is the simple fraction it was rounded from, as 1/3 Hz is, if any,
    # else its shortest decimal, as SAC's are.
    rate = to_exact_fraction(sample_rate) or Fraction(str(sample_rate))
    return ONE_BILLION * (1 / rate if rate > 0 else abs(rate))


def _continues(
    expected_start_ns: int, start_ns: int, sample_rate: float, precision_ns: int = 0
) -> bool:
    """
    Whether a record starting at start_ns continues a trace.

    When the sample spacing is not a whole number of nanoseconds, a record's
    start time is the writer's rounding of a fractional time and may differ
    from the expected start by one nanosecond either way (1009 samples at
    1024 Hz end at .5 ns). On a whole-nanosecond grid a nanosecond is a gap.

    Headers of a coarser precision round this start and the trace's own, which
    may put them off by that precision in all. More is a gap, and so is as much
    as one missing or repeated sample can leave after the same rounding.
    """
    step, off = _step_ns(sample_rate), abs(expected_start_ns - start_ns)
    if off <= (0 if step.denominator == 1 else 1):
        return True
    # The expected start is rounded, so a nanosecond is kept from the step.
    return off <= precision_ns and off < step - precision_ns - 1


def _duration_ns(sample_rate: float, sample_count: int = 1) -> int:
    """Convert a sample count and MiniSEED sample rate to nanoseconds."""
    return round(sample_count * _step_ns(sample_rate))


# The underscores pymseed leaves for padding: "H_Z_" for a code of "HZ".
_PADDED_CHANNEL = re.compile("(?:[^_]_[^_]?|_)_")


# Cached, as every record of a file names one of the same few sources.
@lru_cache(maxsize=4096)
def _source_id_to_nslc(pymseed, source_id: str) -> tuple[str, str, str, str]:
    """Return a MiniSEED source ID's NSLC codes; one not FDSN is the station."""
    parse_errors = (ValueError, TypeError)
    if source_id_error := getattr(pymseed, "SourceIDError", None):
        parse_errors = (*parse_errors, source_id_error)
    try:
        nslc = pymseed.sourceid2nslc(source_id)
    except parse_errors:
        return "", source_id, "", ""
    network, station, location, channel = ("" if x is None else str(x) for x in nslc)
    if _PADDED_CHANNEL.fullmatch(channel):
        channel = channel.replace("_", "")
    return network, station, location, channel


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
    network, station, location, channel = _source_id_to_nslc(
        pymseed, str(record.sourceid)
    )
    dtype = _record_dtype(record)
    precision_ns = 0
    if record.formatversion == 2:
        # Only blockette 1001, which has the timing quality, adds microseconds.
        precision_ns = 1_000 if '"Quality"' in (record.extra or "") else 100_000
    return dict(
        source_id=str(record.sourceid),
        network=network,
        station=station,
        location=location,
        channel=channel,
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
        precision_ns=precision_ns,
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
        pending, start_ns, repeat = None, None, 0
        for trace in source_group:
            repeat = repeat + 1 if trace.start_ns == start_ns else 0
            start_ns = trace.start_ns
            if pending is not None and can_merge(pending, trace):
                pending = merge(pending, trace)
                continue
            if pending is not None:
                out.append(pending)
            pending = replace(trace, repeat=repeat) if repeat else trace
        if pending is not None:
            out.append(pending)
    return out


def _can_merge_summaries(pending: _TraceSummary, summary: _TraceSummary) -> bool:
    """Whether two headers belong to the same contiguous source segment."""
    precision_ns = max(pending.precision_ns, summary.precision_ns)
    return (
        pending.sample_rate == summary.sample_rate
        and pending.format_version == summary.format_version
        and _continues(
            pending.next_start_ns, summary.start_ns, pending.sample_rate, precision_ns
        )
        and pending.dtype == summary.dtype
        and pending.encoding == summary.encoding
    )


def _merge_summaries(pending: _T, summary: _T) -> _T:
    """Combine contiguous header counts while keeping the original grid."""
    fields: dict[str, Any] = dict(
        pending.__dict__,
        sample_count=pending.sample_count + summary.sample_count,
    )
    # What `replace` does in more time, for each of a file's many records.
    return type(pending)(**fields)


def _coalesce_source_summaries(summaries: list[_TraceSummary]) -> list[_TraceSummary]:
    """Merge contiguous record summaries for the same source ID."""
    return _coalesce_source_traces(summaries, _can_merge_summaries, _merge_summaries)


def _sampled_summaries(summaries: Sequence[_T]) -> list[_T]:
    """
    Return the record summaries holding samples along time.

    A record at 0 Hz, such as a digitizer's log, has samples but no times;
    it is left out, with a warning naming its source.
    """
    unsampled = {x.source_id for x in summaries if x.sample_count and not x.sample_rate}
    if unsampled:
        msg = (
            "MiniSEED records at 0 Hz have no times and are left out: "
            f"{', '.join(sorted(unsampled))}"
        )
        warnings.warn(msg, DASCoreWarning, skip_file_prefixes=(_DASCORE_DIR,))
    return [x for x in summaries if x.sample_count and x.sample_rate]


def _scan_segments(path: LocalPath, pymseed) -> list[_TraceSummary]:
    """Read and coalesce MiniSEED record metadata without unpacking samples."""
    records = pymseed.MS3Record.from_file(str(path), unpack_data=False)
    summaries = [_record_to_summary(record, pymseed) for record in records]
    return _coalesce_source_summaries(_sampled_summaries(summaries))


def _row_order(trace: _SourceTrace) -> tuple[str, str]:
    """Sort a patch's rows by station, then source ID."""
    return trace.station, trace.source_id


def _get_group_key(segment: _SourceTrace) -> _TraceGroupKey:
    """Return the compatibility key used to merge traces into a patch."""
    return _TraceGroupKey(
        format_version=segment.format_version,
        network=segment.network,
        location=segment.location,
        channel=segment.channel,
        start_ns=segment.start_ns,
        sample_rate=segment.sample_rate,
        sample_count=segment.sample_count,
    )


def _group_segments(
    segments: Sequence[_SourceTrace], get_key: Callable = _get_group_key
):
    """Return compatible segment groups, rows and groups in order of source."""
    segments = sorted(segments, key=lambda x: (get_key(x), *_row_order(x)))
    groups = [(key, list(group)) for key, group in groupby(segments, key=get_key)]
    return sorted(groups, key=lambda x: _row_order(x[1][0]))


def _split_repeats(groups):
    """
    Split each group so that it holds a source once.

    A file may hold a source twice over one time, as files of overlapping
    event windows do. The nth recording of a source goes to the nth group.
    """
    out = []
    for key, group in groups:
        seen, parts = {}, {}
        for trace in group:
            num = seen[trace.source_id] = seen.get(trace.source_id, -1) + 1
            parts.setdefault(num, []).append(trace)
        out.extend((key, part) for part in parts.values())
    return out


def _get_mseed_groups(segments: Sequence[_SourceTrace]) -> dict[str, list]:
    """Return MiniSEED's compatible groups by key, each holding a source once."""
    groups = _split_repeats(_group_segments(segments))
    return {_source_patch_key(key, rows): rows for key, rows in groups}


def _add_listed(groups: dict[str, list], keys) -> None:
    """Add the patches of `keys` which grew since, cut to their samples then."""
    for key in keys - groups.keys():
        name, _, count = str(key).rpartition(":")
        for held, rows in groups.items():
            if held.rpartition(":")[0] == name and rows[0].sample_count > int(count):
                groups[key] = [replace(x, sample_count=int(count)) for x in rows]
                break


def _allocate_rows(
    traces: Sequence[_T2], windows
) -> tuple[Sequence[_T2], slice, np.ndarray]:
    """Select a group's windowed traces and allocate their output rows."""
    dtype = np.result_type(*[item.dtype for item in traces])
    channels, time = windows_to_slices(windows, (len(traces), traces[0].sample_count))
    selected = traces[channels]
    return selected, time, np.empty((len(selected), time.stop - time.start), dtype)


def _source_patch_key(group_key: _TraceGroupKey, rows: Sequence[_SourceTrace]) -> str:
    """
    Return a group's source patch ID, which names its rows by a digest.

    Records added at the end of a file which lengthen a patch change only the
    count of samples at the end; see `_add_listed`.
    """
    source_key = ".".join((group_key.network, group_key.location, group_key.channel))
    rate_key = format(group_key.sample_rate, ".17g")
    ids = [[x.source_id, x.repeat] for x in rows]
    digest = H("mseed_rows", ids, encoded=True)[:16]
    return (
        f"v{group_key.format_version}:{source_key}:"
        f"{group_key.start_ns}:{rate_key}:{digest}:{group_key.sample_count}"
    )


def _seed_id(source) -> str:
    """
    Return a source's NET.STA.LOC.CHA, which no other source's codes give.

    The location may hold dots, as some ASDF files' do. In another code a
    dot would let two sources share an id, so it is written as %2E. A source
    whose ID is not an FDSN one has no codes to join, and is its own label.
    """
    network, station, channel = (
        x.replace("%", "%25").replace(".", "%2E")
        for x in (source.network, source.station, source.channel)
    )
    if source.station == source.source_id:
        return station
    return f"{network}.{station}.{source.location}.{channel}"


def _get_source_coords(sources: Sequence) -> dict[str, Any]:
    """Return the seed_id dimension and the codes along it, a row per source."""
    names = ("source_id", "network", "station", "location", "channel")
    codes = {x: ("seed_id", [getattr(y, x) for y in sources]) for x in names}
    return {"seed_id": [_seed_id(x) for x in sources]} | codes


def _get_coords(segments: Sequence[_SourceTrace]):
    """Return DASCore coordinates from compatible MiniSEED segments."""
    segments = sorted(segments, key=_row_order)
    first = segments[0]
    time = get_coord(
        start=np.datetime64(first.start_ns, "ns"),
        step=first.sample_step,
        shape=(first.sample_count,),
    )
    return _get_source_coords(segments) | {"time": time}


def _metadata_from_segments(key: str, segments: list[_TraceSummary]) -> dc.PatchMeta:
    """Create the metadata of compatible MiniSEED record summaries."""
    first = min(segments, key=_row_order)
    attrs = {
        "data_type": "",
        "sample_rate": first.sample_rate,
        "sample_type": first.sample_type,
        "mseed_publication_version": first.publication_version,
    }
    return _patch_meta(segments, attrs, key)


def _patch_meta(
    segments: Sequence[_SourceTrace],
    attrs: dict,
    key: str,
) -> dc.PatchMeta:
    """Create the metadata of one group of compatible traces."""
    coords = get_coord_manager(_get_coords(segments), dims=("seed_id", "time"))
    return dc.PatchMeta(
        attrs=attrs,
        coords=coords,
        dtype=np.result_type(*[segment.dtype for segment in segments]),
        source=ArraySource(key=key),
    )


def _scan_patches(path, pymseed) -> list[dc.PatchMeta]:
    """Return the metadata of each patch in a MiniSEED file."""
    return _metadata_from_groups(_get_mseed_groups(_scan_segments(path, pymseed)))


def _metadata_from_groups(groups: dict[str, list]) -> list[dc.PatchMeta]:
    """Build metadata without repeating the record scan."""
    return [_metadata_from_segments(key, rows) for key, rows in groups.items()]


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

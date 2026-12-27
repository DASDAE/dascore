"""IO support for MiniSEED files.

DASCore maps MiniSEED sources into 2D ``("seed_id", "time")`` patches with one
row per source. The label of a row is its network, station, location and
channel codes joined by dots, such as ``UU.AR.01.HHZ``, with blank codes left
blank (``UU.AR..HHZ``). Coordinates along ``seed_id`` hold each code
(``network``, ``station``, ``location`` and ``channel``) and the file's own
identifier (``source_id``).

Compatible MiniSEED sources are merged into one patch when they share the same
format version, network, location, channel, start time, sample rate, and
sample count. Sources with different channels, sample rates, start times, or
sample counts are returned as separate patches. Since the labels tell sources
apart, ``chunk`` along time joins each source's files and never mixes sources.
``concatenate`` then stacks channels such as HHZ and HNZ in one patch where
their times agree:

```python
import dascore as dc

spool = dc.spool("path/to/mseed_directory")
merged = spool.chunk(time=None).sort("seed_id")
patch = merged.concatenate(seed_id=None)[0]
vertical = patch.select(channel="HHZ")
```

A patch holds each source once. A source a file holds twice over one time, as
files of overlapping event windows do, comes in several patches, which `chunk`
merges.

Two separate traces of one source, such as those either side of a gap, have
the same label.

Records at 0 Hz, such as a digitizer's log, have no times along ``time``, so
they are left out with a warning naming their source.

The codes follow the FDSN source identifier convention, where a SEED NSLC
code maps to ``FDSN:<network>_<station>_<location>_<band>_<source>_<subsource>``.
Band, source or subsource codes which are not one letter each keep their
underscores in ``channel``, as in ``UU.AR.01.HH_HY_ZZ``. An identifier which
is not an FDSN one is the label and the station, as in ``my-sensor``. A dot
inside a network, station or channel code is written ``%2E`` in the label, so
two sources never share one. See
https://docs.fdsn.org/projects/source-identifiers/en/latest/definition.html.

MiniSEED 2 codes are read as they are, in lower case or with a hyphen too, and
any may be blank: a station alone gives ``.AR..``. Channel codes may be
right-padded with spaces, and are read without the padding: ``HZ`` gives
``UU.AR.01.HZ``.

MiniSEED holds no optical distance. It is usually stored in companion DAS
metadata rather than MiniSEED record headers and should be attached from that
metadata when available.

For DAS MiniSEED, GEOFON recommends representing each fiber sampling point as
a station because each sampling point has its own position; the channel code
``HSF`` is recommended for fiber optic DAS. See
https://geofon.gfz.de/redmine/projects/redmine/wiki/DAS.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

import dascore as dc
from dascore.constants import snap_type, windows_type
from dascore.exceptions import InvalidFiberFileError
from dascore.io import FiberIO
from dascore.io.utils import resolve_keyed_source
from dascore.utils.io import BinaryReader, LocalPath
from dascore.utils.misc import optional_import

from .utils import (
    _allocate_rows,
    _can_merge_summaries,
    _coalesce_source_traces,
    _detect_format,
    _get_mseed_groups,
    _header_fields,
    _merge_summaries,
    _metadata_from_summaries,
    _sampled_summaries,
    _scan_patches,
    _source_patch_key,
    _TraceSummary,
)


@dataclass(frozen=True)
class _ReadSummary(_TraceSummary):
    """A read-only header plus record ordinals retained for this read operation."""

    records: list[int]


def _scan_read_records(resource, pymseed):
    """Keep record membership while applying the scanner's grouping rules."""
    headers = [
        _ReadSummary(**_header_fields(record, pymseed), records=[index])
        for index, record in enumerate(
            pymseed.MS3Record.from_file(str(resource), unpack_data=False)
        )
    ]

    def merge(pending, summary):
        pending.records.extend(summary.records)
        return _merge_summaries(pending, summary)

    summaries = _coalesce_source_traces(
        _sampled_summaries(headers), _can_merge_summaries, merge
    )
    groups = {
        _source_patch_key(group): segments
        for group, segments in _get_mseed_groups(summaries)
    }
    return headers, summaries, groups


class MSeedV2(FiberIO):
    """Support MiniSEED version 2 files."""

    name = "MSEED"
    preferred_extensions = ("mseed", "msd", "miniseed")
    version = "2"

    def get_version(self, resource: BinaryReader, **kwargs) -> str | None:
        """Return the file version when the resource matches this family."""
        return _match[1] if (_match := _detect_format(resource)) else None

    def get_metadata(
        self, resource: LocalPath, *, snap: snap_type = ()
    ) -> list[dc.PatchMeta]:
        """Scan a MiniSEED file."""
        pymseed = optional_import("pymseed")
        return _scan_patches(resource, pymseed)

    def _prepare_read(self, manager, snap, keys=frozenset()):
        """Share one header scan across every logical patch in this read."""
        resource = manager.get_resource(LocalPath)
        pymseed = optional_import("pymseed")
        headers, summaries, groups = _scan_read_records(resource, pymseed)

        def load(requests):
            return self._read_arrays(resource, pymseed, headers, groups, requests)

        return _metadata_from_summaries(summaries), load

    def read_array(
        self,
        resource: LocalPath,
        windows: windows_type = (),
        key: str = "",
    ) -> np.ndarray:
        """Decode one compatible MiniSEED group in seed_id/time order."""
        pymseed = optional_import("pymseed")
        headers, _, groups = _scan_read_records(resource, pymseed)
        (array,) = self._read_arrays(
            resource, pymseed, headers, groups, [(windows, key)]
        )
        return array

    @staticmethod
    def _read_arrays(resource, pymseed, headers, groups, requests):
        """Copy selected record slices directly into their final output arrays."""
        arrays, copies = [], defaultdict(list)
        for windows, key in requests:
            selected, time, array = _allocate_rows(
                resolve_keyed_source(groups, key), windows
            )
            arrays.append(array)
            for row, summary in enumerate(selected):
                offset = 0
                for index in summary.records:
                    count = headers[index].sample_count
                    start, stop = (
                        max(time.start, offset),
                        min(time.stop, offset + count),
                    )
                    if start < stop:
                        target = array[row, start - time.start : stop - time.start]
                        copies[index].append(
                            (slice(start - offset, stop - offset), target)
                        )
                    offset += count
        if copies:
            record_count = 0
            for index, record in enumerate(
                pymseed.MS3Record.from_file(str(resource), unpack_data=False)
            ):
                record_count += 1
                targets = copies.pop(index, ())
                if not targets:
                    continue
                header = headers[index]
                if (
                    str(record.sourceid) != header.source_id
                    or int(record.starttime) != header.start_ns
                    or float(record.samprate) != header.sample_rate
                    or str(record.formatversion) != header.format_version
                    or int(record.samplecnt) != header.sample_count
                    or str(record.encoding) != header.encoding
                ):
                    raise InvalidFiberFileError(
                        "MiniSEED decoded segments disagree with scanned headers."
                    )
                record.unpack_data()
                data = np.asarray(record.np_datasamples)
                if data.shape != (header.sample_count,) or data.dtype != np.dtype(
                    header.dtype
                ):
                    raise InvalidFiberFileError(
                        "MiniSEED decoded segments have the wrong shape or dtype."
                    )
                for selection, target in targets:
                    target[:] = data[selection]
            if copies or record_count != len(headers):
                raise InvalidFiberFileError(
                    "MiniSEED decoded segments do not match the scanned record count."
                )
        yield from arrays


class MSeedV3(MSeedV2):
    """Support MiniSEED version 3 files."""

    version = "3"

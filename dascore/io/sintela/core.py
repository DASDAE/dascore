"""
Core module for reading Sintela binary format.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

import dascore as dc
from dascore.constants import snap_type, windows_type
from dascore.core.source import ArraySource
from dascore.core.summary import normalize_source_patch_keys
from dascore.io import FiberIO
from dascore.io.core import (
    _check_snap_names,
    _default_snap,
    _resolve_snap,
    _selected_read_attrs,
    _stamp_source_ids,
)
from dascore.io.utils import selection_windows, windows_to_slices
from dascore.models import OptionalFiniteFloat
from dascore.utils.io import (
    BinaryReader,
    IOResourceManager,
    LocalBinaryReader,
)

from .protobuf_utils import (
    _get_endpoint_metadata,
    get_supported_family_tag,
    read_payload,
    scan_payload,
)
from .utils import (
    _HEADER_SIZES,
    SYNC_WORD,
    _get_complete_header,
    _read_base_header,
    _read_sample_range,
    _run_blocks,
    _scan_runs,
)


class SintelaPatchAttrs(dc.PatchAttrs):
    """Patch Attributes for Sintela binary format."""

    gauge_length: OptionalFiniteFloat = None


class SintelaBinaryV3(FiberIO):
    """Version 3 of Sintela's binary format."""

    name = "Sintela_Binary"
    preferred_extensions = ("raw",)
    version = "3"

    def get_version(self, resource: BinaryReader, **kwargs) -> str | None:
        """Return the file version when the resource matches this family."""
        resource.seek(0)
        base = _read_base_header(resource)
        sync = base["sync_word"]
        version = str(base["version"])
        size = base["header_size"]
        expected_size = _HEADER_SIZES.get(version, 0)
        if sync == SYNC_WORD and version == self.version and (size == expected_size):
            return version
        return None

    def get_metadata(
        self, resource: BinaryReader, *, snap: snap_type = ()
    ) -> list[dc.PatchMeta]:
        """
        Scan a file, return summary information on the contents.

        A file with dropped or repeated packets gives one patch per run of
        contiguous packets, keyed by the run's first packet. Time follows the
        sample counts from the run's first packet start time. A scan warns
        when a run's end packet clock is more than half a packet off that
        grid; reading the data checks every packet.
        """
        header, runs = _scan_runs(resource, SintelaPatchAttrs)
        dtype = str(np.dtype(header["dtype"]))
        return [
            dc.PatchMeta(
                attrs=attrs,
                coords=coords,
                dtype=dtype,
                source=ArraySource(key=key) if key else None,
            )
            for key, attrs, coords in runs
        ]

    def read_array(
        self,
        resource: LocalBinaryReader,
        windows: windows_type = (),
        key: str = "",
    ) -> np.ndarray:
        """
        Slice the memory-mapped packet payloads.

        Copy only the requested samples and channels from each mapped packet
        into an array that owns the selected window.
        """
        header = _get_complete_header(resource)
        blocks = _run_blocks(resource, header, key)
        shape = (len(blocks) * int(header["num_samples"]), header["num_channels"])
        time_slice, dist_slice = windows_to_slices(windows, shape)
        return _read_sample_range(
            blocks, header, time_slice.start, time_slice.stop, dist_slice
        )


class SintelaProtobufV1(FiberIO):
    """IO class for Sintela protobuf MTLV recordings."""

    name = "Sintela_Protobuf"
    preferred_extensions = ("pb",)
    version = "1"

    def get_version(self, resource: BinaryReader, **kwargs) -> str | None:
        """Return the file version when the resource matches this family."""
        position = resource.tell()
        try:
            tag = get_supported_family_tag(resource)
        finally:
            resource.seek(position)
        return self.version if tag else None

    def get_metadata(
        self, resource: BinaryReader, *, snap: snap_type = ("time",)
    ) -> list[dc.PatchMeta]:
        """Scan a Sintela protobuf recording."""
        return scan_payload(resource, snap=snap)

    def read_array(
        self,
        resource: BinaryReader,
        windows: windows_type = (),
        key: str = "",
    ) -> np.ndarray:
        """Decode the requested TS window without allocating the full recording."""
        data, _, _ = read_payload(resource, windows=windows)
        return data

    def read(
        self,
        resource,
        *,
        snap: snap_type | None = None,
        samples: bool = False,
        source_patch_key: str | Iterable[str] = "",
        **kwargs,
    ) -> dc.Spool:
        """Load all packet metadata while decoding, preserving fast endpoint scans.

        META records can appear between data packets. Collecting them during
        indexing would require a header walk through every recording, so this
        reader retains its streaming assembly path instead of the shared read.
        """
        snap = _resolve_snap(self, snap, kwargs.pop("snap_dims", None))
        wanted = normalize_source_patch_keys(source_patch_key)
        if wanted and "0" not in wanted:
            return dc.spool([])
        with IOResourceManager(resource) as manager:
            stream = manager.get_resource(BinaryReader)
            stream.seek(0)
            selectors = {
                name: kwargs[name]
                for name in ("time", "distance", "band", "frequency")
                if name in kwargs and kwargs[name] is not None
            }
            endpoints = _get_endpoint_metadata(stream) if selectors else None
            options = {"samples": samples, "relative": kwargs.get("relative", False)}
            # the whole patch's coordinates, and what the selection takes of them
            whole, indexers = None, {}
            if endpoints is not None:
                metadata, meta = endpoints
                whole = metadata.coords
                selectors = {k: v for k, v in selectors.items() if k in whole.dims}
                _, indexers = whole.select_indexers(**options, **selectors)
                windows, residual = selection_windows(whole, indexers)
                data, coords, attrs = metadata.decode_stream(stream, meta, windows)
                coords, data = coords.isel(
                    dict(zip(coords.dims, residual, strict=True)), array=data
                )
            else:
                # BAND/FFT and unusual TS layouts already need a full decode.
                # A preliminary metadata walk would double their sample IO.
                data, coords, attrs = read_payload(stream, snap=snap)
                selectors = {k: v for k, v in selectors.items() if k in coords.dims}
                if selectors:
                    whole = coords
                    _, indexers = whole.select_indexers(**options, **selectors)
                    coords, data = coords.select(data, **options, **selectors)
            if not np.size(data):
                return dc.spool([])
            # Even a contiguous selection can keep a larger decode buffer alive.
            if data.base is not None and data.nbytes < data.base.nbytes:
                data = data.copy()
            patches = [dc.Patch(data=data, coords=coords, attrs=attrs)]
            _check_snap_names(patches, snap, self)
            if (source := kwargs.get("_provenance_source")) is not None:
                patches = _stamp_source_ids(
                    patches,
                    self.name,
                    self.version,
                    source,
                    snap=snap,
                    default_snap=_default_snap(type(self)),
                    path_attrs=kwargs.get("_path_attrs"),
                )
                if selectors:
                    # This reader never describes a loadable source, so a
                    # trim here names what the same select would.
                    index = tuple(indexers.get(x, slice(None)) for x in coords.dims)
                    attrs = _selected_read_attrs(
                        patches[0].attrs,
                        None,
                        None,
                        selectors,
                        coords=whole,
                        new_coords=coords,
                        indexer=index,
                        **options,
                    )
                    patches = [patches[0].update(attrs=attrs)]
            return dc.spool(patches)

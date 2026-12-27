"""Core module for reading and writing DASDAE format."""

from __future__ import annotations

import contextlib
import warnings
from functools import partial

import numpy as np
import pandas as pd

import dascore as dc
from dascore.constants import _DASCORE_DIR, snap_type, windows_type
from dascore.io import FiberIO
from dascore.io._index.catalog import LiveResolver
from dascore.io.core import _returns_stored_bytes
from dascore.io.utils import slice_dataset
from dascore.utils.attrs import _is_missing
from dascore.utils.hdf5 import H5Reader, H5Writer, h5_encoding, staged_group
from dascore.utils.misc import unbyte
from dascore.utils.patch import _unique_patch_names, get_patch_names
from dascore.warnings import DASCoreWarning

from .utils import (
    _get_contents_from_patch_groups_generic,
    _get_patch_group,
    _save_patch,
    _write_meta,
)


class DASDAEV1(FiberIO):
    """
    Provides IO support for the DASDAE format version 1.

    DASDAE format is loosely based on the Adaptable Seismic Data Format (ASDF)
    which uses hdf5. The hdf5 structure is the following:

    /root
    /root.attrs
        __format__ = "DASDAE"
        __DASDAE_version__ = '1'  # version str
    /root/waveforms/
        DAS__{net}__{sta}__{tag}__{start}__{end}
            data   # patch data array
            data.attrs
            _coords_{coord_name}  # each coordinate array is saved here
        DAS__{net}__{sta}__{tag}__{start}__{end}.attrs
            _attrs_{attr_nme}  # each patch attribute
            _dims  # a str of 'dim1, dim2, dim3'
    """

    name = "DASDAE"
    preferred_extensions = ("h5", "hdf5")
    version = "1"
    multi_patch_write = True
    # Version 2 writes ranges as descriptions, not values.
    _compact_coords = False

    def write(
        self,
        spool: dc.Patch | dc.Spool,
        resource: H5Writer,
        encoding: dict | None = None,
        **kwargs,
    ):
        """
        Write a collection of patches to a DASDAE file.

        A patch of the same name in the file is replaced, with a warning
        where its ``data_id`` says it is another patch.

        Parameters
        ----------
        spool:
            A collection of patches or a spool (same thing).
        resource
            The path to the file.
        encoding
            Per-variable storage options, as xarray's ``to_netcdf`` takes.
        """
        options = h5_encoding(encoding)
        # write out patches
        _write_meta(resource, self.version)
        # get an iterable of patches and save them
        patches = [spool] if isinstance(spool, dc.Patch) else spool
        with contextlib.suppress(ValueError):
            resource.create_group("waveforms")
        waveforms = resource["waveforms"]
        # A lone patch held in memory is named from its summary, as the spool
        # names it; asking the spool costs a catalog query, most of the write.
        resolver = getattr(getattr(patches, "_catalog", None), "resolver", None)
        lone = isinstance(resolver, LiveResolver) and len(patches) == 1
        if lone or isinstance(spool, dc.Patch):
            # Kept, so the patch is built (and enriched) only once.
            patches = [patches[0]]
            # A live spool's path names nothing, and an unset value is no column.
            summary = patches[0].summary.flat_dump()
            summary = {
                k: v
                for k, v in summary.items()
                if not _is_missing(v) and k != "source_path"
            }
            names = get_patch_names(pd.DataFrame([summary]))
        else:
            names = get_patch_names(patches)
        # A name is a group's, so it is not empty and holds no path.
        names = [str(x).replace("/", "%2F") or "patch" for x in names]
        names = _unique_patch_names(names)
        replaced = []
        variables = {"data"}  # a variable need only belong to one patch
        # Strict zip keeps streaming (no spool materialization) yet fails
        # loudly if the name and patch passes ever disagree in length.
        # Nothing is replaced before all is written: patches still to be read
        # may load from the groups which this write replaces.
        with staged_group(waveforms.file, waveforms.name, members=True) as staging:
            for patch, name in zip(patches, names, strict=True):
                variables.update(patch.coords.coord_map)
                if name in waveforms:
                    stored = unbyte(waveforms[name].attrs.get("_attrs_data_id", ""))
                    if stored and patch.attrs.data_id not in ("", stored):
                        replaced.append(name)
                _save_patch(patch, staging, name, self._compact_coords, options)
            h5_encoding(encoding, variables)
            if replaced:
                more = f" and {len(replaced) - 1} more" if len(replaced) > 1 else ""
                msg = (
                    f"Replaced another patch named {replaced[0]!r}{more} in "
                    f"{resource.filename}. To keep both, write them as one spool, "
                    "or each to a file of its own."
                )
                warnings.warn(msg, DASCoreWarning, skip_file_prefixes=(_DASCORE_DIR,))

    def get_version(self, resource: H5Reader, **kwargs) -> str | None:
        """Return the file version when the resource matches this family."""
        attrs = resource.attrs
        file_format = unbyte(attrs.get("__format__", ""))
        if file_format != self.name:
            return None
        version = unbyte(attrs.get("__DASDAE_version__", ""))
        return version

    def read_array(
        self, resource: H5Reader, windows: windows_type = (), key: str = ""
    ) -> np.ndarray:
        """
        Slice one patch's data dataset directly.

        Only the requested hyperslab leaves the file; the group's
        ``_dims``, patch attrs, and coordinates are never read. See
        `FiberIO.read_array` for the window contract. ``source_patch_key``
        is the waveform group name `scan` reports; a positional index is
        not accepted, because DASDAE never synthesizes one.
        """
        return self._prepare_array_reader(resource, key=key)(windows)

    @_returns_stored_bytes
    def _prepare_array_reader(self, resource: H5Reader, *, key: str = ""):
        """Find the patch's data dataset once, for any number of windows."""
        return partial(slice_dataset, _get_patch_group(resource, key)["data"])

    def _prepare_read(self, manager, snap, keys=frozenset()):
        """Decode only the waveform groups a keyed read wants."""
        resource = manager.get_resource(H5Reader)
        patches = _get_contents_from_patch_groups_generic(resource, snap, keys)

        def load(requests):
            for windows, key in requests:
                yield self._prepare_array_reader(resource, key=key)(windows)

        return patches, load

    def get_metadata(
        self, resource: H5Reader, *, snap: snap_type | None = None
    ) -> list[dc.PatchMeta]:
        """
        Get patch info by iterating waveform groups in the file.

        Parameters
        ----------
        resource
            A path to the file.
        snap
            None (default) snaps one list of labels only where every label is
            within `max_shift` of a grid, keeping others silently.
        """
        return _get_contents_from_patch_groups_generic(resource, snap=snap)


class DASDAEV2(DASDAEV1):
    """
    DASDAE format version 2.

    Reads and writes as version 1, except that each coordinate node
    states its class (``object_type``) and describes itself: a range is stored as its
    start, extent, and step (the exact grid where the coordinate holds
    one, so a fractional sampling rate never drifts) at the cost of a few
    attributes however long it is, and other coordinates as arrays of
    values, read back exactly when they hold several irregular runs.
    """

    version = "2"
    _compact_coords = True

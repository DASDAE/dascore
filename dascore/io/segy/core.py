"""IO module for reading SEGY file format support."""

from __future__ import annotations

import numpy as np

import dascore as dc
from dascore.constants import snap_type, windows_type
from dascore.io.core import FiberIO
from dascore.io.utils import windows_to_slices
from dascore.utils.io import LocalPath, StreamBinaryReader
from dascore.utils.misc import optional_import

from .utils import (
    _get_coords,
    _get_text_attrs,
    _open_segy,
    _parse_binary_header,
    _sample_count,
    _write_segy,
)


class SegyV1_0(FiberIO):  # noqa
    """An IO class supporting version 1.0 of the SEGY format."""

    name = "segy"
    preferred_extensions = ("segy", "sgy")
    # also specify a version so when version 2 is released you can
    # just make another class in the same module named JingleV2.
    version = "1.0"
    # The name of the package to import. This is here so the class can be
    # subclassed and this changed for debugging reasons.
    _package_name = "segyio"

    def get_version(self, resource: StreamBinaryReader, **kwargs) -> str | None:
        """Return the file version when the resource matches this family."""
        return _match[1] if (_match := _parse_binary_header(resource)) else None

    def read_array(
        self,
        resource: LocalPath,
        windows: windows_type = (),
        key: str = "",
    ) -> np.ndarray:
        """Read selected trace samples in time/channel order."""
        segyio = optional_import(self._package_name)
        stream, _ = _open_segy(resource, segyio)
        with stream:
            shape = (_sample_count(stream, warn=False), len(stream.header))
            time, channel = windows_to_slices(windows, shape)
            channels = range(shape[1])[channel]
            out = np.empty((len(range(shape[0])[time]), len(channels)), stream.dtype)
            # Filled in place, so the data are held once and in C order.
            for index, trace_index in enumerate(channels):
                out[:, index] = stream.trace[trace_index][time]
            return out

    def get_metadata(
        self, resource: LocalPath, *, snap: snap_type = ()
    ) -> list[dc.PatchMeta]:
        """
        Used to get metadata about a file without reading the whole file.

        Returns lightweight scan metadata without loading the data array.

        Notes
        -----
        Trace headers store the start in whole seconds; a Silixa textual
        header time stamp within that second refines it.

        Trace header positions become x, y and z coordinates along channel:
        GroupX and GroupY (else CDP_X and CDP_Y) and ReceiverGroupElevation,
        with their scalars applied. Traces with x and y both zero get NaN.
        z keeps the file's convention: Silixa writes receiver true vertical
        depth (positive down) in ReceiverGroupElevation, so there z is depth.
        Units are not set, since files often misstate their measurement system.

        The textual header is kept, one line per row, as the
        `segy_text_header` attr; it is per-file provenance, so merges do not
        compare it (the first file's is kept) and the index does not store
        it. Where it says the values are proportional to
        strain rate (Silixa), `data_type` is "strain_rate", and a stated scale
        to nm/m/s sets `data_units` (eg "11600 nm/m/s" for "SC= X11600 TO
        NM/M/S"), so `patch.convert_units("nm/m/s")` applies it.
        """
        segyio = optional_import(self._package_name)
        fi, text = _open_segy(resource, segyio)
        with fi:
            coords = _get_coords(fi, text)
            attrs = dc.PatchAttrs(**_get_text_attrs(text))
            dtype = str(fi.dtype)
        return [dc.PatchMeta(attrs=attrs, coords=coords, dtype=dtype)]

    def write(self, spool: dc.Patch | dc.Spool, resource, **kwargs):
        """
        Create a segy file from length 1 spool or patch.

        Parameters
        ----------
        spool
            The patch or length 1 spool to write.
        resource
            The target for writing patch.

        Notes
        -----
        Trace headers store the start time in whole seconds, so a fractional
        start second is dropped, with a warning.

        The time step is stored in whole microseconds, from 1 to 65535.
        A trace holds at most 65535 samples.

        Based on the example from segyio:
        https://github.com/equinor/segyio/blob/master/python/examples/make-file.py
        """
        segyio = optional_import(self._package_name)
        _write_segy(spool, resource, self.version, segyio)


class SegyV0_0(SegyV1_0):  # noqa
    """
    An IO class supporting version 0.0 of the SEGY format.

    Or if the version is not set.
    """

    version = "0.0"


class SegyV0_100(SegyV1_0):  # noqa
    """
    An IO class supporting version 0.100 of the SEGY format.

    This odd version is output by some Silixa (Carina) files.
    """

    version = "0.100"


class SegyV2_0(SegyV1_0):  # noqa
    """An IO class supporting version 2.0 of the SEGY format."""

    version = "2.0"


class SegyV2_1(SegyV1_0):  # noqa
    """An IO class supporting version 2.1 of the SEGY format."""

    version = "2.1"

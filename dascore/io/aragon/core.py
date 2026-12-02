"""Core module for Aragon Photonics HDAS strain files exported to netCDF-4."""

from __future__ import annotations

import dascore as dc
from dascore.constants import snap_type
from dascore.io.netcdf.core import NetCDFNoCF
from dascore.utils.hdf5 import H5Reader
from dascore.utils.misc import _maybe_unpack, iterate, unbyte

# The root attr holding the gauge length, in m.
_GAUGE_ATTR = "Global_RAM_User_SET_Pulse_Width_(meter)"


class AragonNetCDFV1(NetCDFNoCF):
    """
    Aragon Photonics HDAS strain exported to netCDF-4.

    A ``strain`` (time, position) array in nanostrain, with the HDAS header
    as root attrs and ``das_type = "aragon"``. It reads as NETCDF_CF
    version 0 does, with position named distance, those units, the header's
    pulse width as the gauge length, and time snapped by default: the
    stored times restate a grid, spaced (n - 1) / n of
    1 / ``trigger_frequency`` apart.
    """

    name = "ARAGON_NETCDF"
    version = "1"
    preferred_extensions = ("h5", "nc")
    fallback = False

    def get_version(self, resource: H5Reader, **kwargs) -> str | None:
        """
        Return "1" for a netCDF-4 file marked ``das_type = "aragon"`` with a
        ``strain`` variable.
        """
        marked = unbyte(resource.attrs.get("das_type")) == "aragon"
        if not (marked and "strain" in resource):
            return None
        return self.version if super().get_version(resource) else None

    def get_metadata(
        self, resource: H5Reader, *, snap: snap_type = ("time",)
    ) -> list[dc.PatchMeta]:
        """Describe the strain payload; see the class docstring."""
        if not isinstance(snap, bool):  # distance is stored as position
            snap = tuple("position" if x == "distance" else x for x in iterate(snap))
        gauge = float(_maybe_unpack(resource.attrs[_GAUGE_ATTR]))
        return [
            meta.update(
                coords=meta.coords.rename_coord(position="distance")
            ).update_attrs(
                data_category="DAS",
                data_type="strain",
                data_units="nanostrain",
                gauge_length=gauge,
            )
            for meta in super().get_metadata(resource, snap=snap)
        ]

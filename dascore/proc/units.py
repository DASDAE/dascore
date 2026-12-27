"""Processing functions dealing with units and unit conversions."""

from __future__ import annotations

from enum import Enum, auto
from typing import Any

from pydantic import ConfigDict, model_serializer

import dascore as dc
from dascore._lazy.contract import Unchanged
from dascore.core.processor import PatchProcessor
from dascore.models.base import DascoreBaseModel
from dascore.units import conversion_factors, get_factor_and_unit, units_match
from dascore.utils.array_api import _scaled_dtype


def _replace_data_units(
    attrs: dc.PatchAttrs, data_units, preserve_existing_data_units: bool = False
):
    """Return attrs with updated data units; coordinate units live on coords."""
    out = attrs.model_dump(exclude_unset=True)
    if data_units not in (None, ""):
        out["data_units"] = data_units
    elif preserve_existing_data_units:
        out["data_units"] = attrs.data_units
    else:
        out["data_units"] = None
    return dc.PatchAttrs.from_dict(out)


class _Unset(Enum):
    """Sentinel for data units not given, which None (remove them) cannot express."""

    UNSET = auto()


_UNSET = _Unset.UNSET


class SetUnits(PatchProcessor):
    """
    Set the units of a patch's data or coordinates.

    Parameters
    ----------
    patch
        The input patch.
    data_units
        New units for the patch data. Accepts both unit and quantity strings.
        None or "" removes the data units; if not given, they are kept.
    **kwargs
        Used to specify new units for any of the patch's coordinates.

    Warning
    -------
    Old units will be deleted without performing conversions. To *convert*
    units see [convert_units](`dascore.Patch.convert_units`).

    Examples
    --------
    >>> import dascore as dc
    >>> patch = dc.get_example_patch()
    >>>
    >>> # set the data units
    >>> patch_with_units = patch.set_units("km/ms")
    >>>
    >>> # set the units of the distance coordinate
    >>> patch_feet = patch.set_units(distance='feet')
    >>>
    >>> # remove data units
    >>> patch_removed_units = patch_with_units.set_units(None)
    """

    __version__ = "1.1"

    data_units: Any = _UNSET

    model_config = ConfigDict(extra="allow")

    @property
    def kwargs(self) -> dict[str, Any]:
        """Return the fields, data units left out when not given."""
        return {k: v for k, v in super().kwargs.items() if v is not _UNSET}

    @model_serializer(mode="wrap")
    def _write_object_type(self, handler, info):
        """Dump the fields, data units left out when not given."""
        out = DascoreBaseModel._write_object_type(self, handler, info)
        if self.data_units is _UNSET:
            out.pop("data_units", None)
        return out

    # The plan never reads where the coordinates start.
    position_free = True

    def get_metadata(self, meta):
        """Return the coordinates and data units with the units set."""
        data_units = self.data_units
        if data_units is _UNSET:
            data_units = meta.attrs.data_units
        coords = meta.coords.set_units(**(self.model_extra or {}))
        if coords is meta.coords and units_match(meta.attrs.data_units, data_units):
            return meta, {}
        attrs = _replace_data_units(meta.attrs, data_units)
        return meta.new(attrs=attrs, coords=coords), {}


class ConvertUnits(PatchProcessor):
    """
    Convert the patch data or coordinate units.

    Perform proper conversions from one unit to another, changing patch
    data and dimension labels to the new unit specified. If the data or
    coordinates whose units are to be converted are not set, the new units
    will simply be set without performing any conversions.

    See also [set_units](`dascore.Patch.set_units`) and
    [simplify_units](`dascore.Patch.simplify_units`)

    Parameters
    ----------
    patch
        The patch whose units should be converted.
    data_units
        If provided, new units for the patch data.
    **kwargs
        Used to specify the new units of the coordinates.

    Raises
    ------
    [UnitError](`dascore.exceptions.UnitError`) if any of the new units
    are not compatible with the old units.

    Examples
    --------
    >>> import dascore as dc
    >>> patch = dc.get_example_patch()
    >>>
    >>> # Set initial units
    >>> patch_with_units = patch.set_units("m/s", distance="m", time="s")
    >>>
    >>> # Convert data units from m/s to km/s
    >>> converted_data = patch_with_units.convert_units(data_units="km/s")
    >>>
    >>> # Convert coordinate units
    >>> converted_coords = patch_with_units.convert_units(distance="km")
    """

    __version__ = "1.1"
    data_units: Any = None

    model_config = ConfigDict(extra="allow")

    # The plan never reads where the coordinates start.
    position_free = True

    def get_metadata(self, meta):
        """Return converted metadata and the affine factors for the data."""
        coords = meta.coords.convert_units(**(self.model_extra or {}))
        data_units = self.data_units
        if coords is meta.coords and (
            data_units is None or units_match(meta.attrs.data_units, data_units)
        ):
            return meta, {}
        attrs = _replace_data_units(
            meta.attrs, data_units, preserve_existing_data_units=True
        )
        factors = (
            None
            if data_units is None
            else conversion_factors(meta.attrs.data_units, data_units)
        )
        plan = {} if factors is None else dict(zip(("mult1", "add", "mult2"), factors))
        # The data are promoted with the factors which scale them.
        dtype = meta.dtype if factors is None else _scaled_dtype(meta.dtype, *factors)
        return meta.new(coords=coords, attrs=attrs, dtype=dtype), plan

    def chunk_contract(self, dtype, plan):
        """Nothing to do for the data where they keep their units."""
        return None if plan else Unchanged()

    def kernel(self, data, *, mult1=None, add=None, mult2=None):
        """Return the data converted; the data if their units stand."""
        if mult1 is None:
            return data
        return (data * mult1 + add) * mult2


class SimplifyUnits(PatchProcessor):
    """
    Simplify the units contained by the patch to base metric units.

    All data and coordinate units will be converted to their
    base units and corresponding data/labels multiplied by a conversion factor.

    Examples
    --------
    >>> import dascore as dc
    >>> patch = dc.get_example_patch()
    >>>
    >>> # Set complex units
    >>> complex_units = patch.set_units("km/h", distance="km", time="h")
    >>>
    >>> # Simplify to base units (m/s, m, s)
    >>> simplified = complex_units.simplify_units()
    """

    __version__ = "1.2"

    # The plan never reads where the coordinates start.
    position_free = True

    def get_metadata(self, meta):
        """Return base-unit metadata, and the factor and offset for the data."""
        attrs = meta.attrs
        factor, units = get_factor_and_unit(attrs.get("data_units"), simplify=True)
        # The factor of a unit with its own zero, as degC, holds its offset too.
        affine = conversion_factors(attrs.get("data_units"), units) or (factor, 0, 1)
        add = affine[1]
        # a float, as whole numbers keep their dtype times an int
        factor = affine[0] if add else 1.0 * factor
        coords = meta.coords.simplify_units()
        out = meta
        if coords is not meta.coords or not units_match(attrs.get("data_units"), units):
            out = meta.new(coords=coords, attrs=_replace_data_units(attrs, units))
        if add:
            out = out.new(dtype=_scaled_dtype(meta.dtype, *affine))
            return out, {"factor": factor, "add": add}
        if factor != 1:
            out = out.new(dtype=_scaled_dtype(meta.dtype, factor))
        return out, {"factor": factor}

    def kernel(self, data, *, factor, add=0):
        """Return the data converted; the data themselves for a factor of one."""
        if add:
            return data * factor + add
        return data * factor if factor != 1 else data

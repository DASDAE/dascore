"""Validation of absolute windows shared by spool operations."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from dascore.config import config_context
from dascore.exceptions import ParameterError
from dascore.units import Quantity, convert_units
from dascore.utils._text_labels import left_to_cut
from dascore.utils.misc import express_range_for_coord, suppress_warnings


@dataclass(frozen=True)
class ExplicitRanges:
    """Immutable requested windows, retaining their original row numbers."""

    rows: tuple[tuple[object, object], ...]


def looks_explicit(value) -> bool:
    """Flag shapes needing explicit validation before ordinary query parsing."""
    if isinstance(value, Quantity):  # an (n, 2) array with units
        return np.ndim(value.magnitude) == 2
    return (isinstance(value, np.ndarray) and value.ndim > 1) or (
        isinstance(value, list | tuple)
        and (not value or isinstance(value[0], list | tuple | np.ndarray))
    )


def explicit_ranges(value) -> ExplicitRanges | None:
    """
    Return validated window rows, or None for an existing input form.

    An open end is None; an infinity opens its own side, so a row holding
    one keeps its other bound on the far side. Bounds are left in the
    order given, which `_absolute_bounds` swaps where reversed.
    """
    if not looks_explicit(value):
        if isinstance(value, np.ndarray) and value.ndim == 1:
            msg = "Explicit ranges must have shape (n, 2), not a 1D array."
            raise ParameterError(msg)
        return None
    if isinstance(value, Quantity):  # each bound a quantity
        value = [[x * value.units for x in row] for row in value.magnitude]
    candidate = np.asarray(
        value, dtype=None if isinstance(value, np.ndarray) else object
    )
    if candidate.ndim != 2 or candidate.shape[1] != 2:
        msg = f"Explicit ranges must have shape (n, 2), got {candidate.shape}."
        raise ParameterError(msg)
    rows: list[tuple[object, object]] = []
    for index in range(len(candidate)):
        bounds, opens = [], []
        for bound in candidate[index]:
            bound = str(bound) if isinstance(bound, np.str_) else bound
            if bound is None or bound is Ellipsis:
                bounds.append(None)  # an open end
                continue
            magnitude: Any = bound.magnitude if isinstance(bound, Quantity) else bound
            if isinstance(magnitude, bool | np.bool_) or np.ndim(magnitude):
                msg = f"Explicit range row {index} has a non-scalar bound."
                raise ParameterError(msg)
            inf = isinstance(magnitude, float | np.floating) and np.isinf(magnitude)
            opens += [magnitude > 0] if inf else []
            bounds.append(None if inf or pd.isna(magnitude) else bound)  # NaN, NaT
        if len(opens) == 2 and opens[0] == opens[1]:  # one sign twice: nothing
            msg = f"Explicit range row {index} has two infinities of one sign."
            raise ParameterError(msg)
        if opens:  # +inf leaves the row's other bound low, -inf high
            closed = [x for x in bounds if x is not None] if len(set(opens)) < 2 else []
            bounds = [*closed, None] if set(opens) == {True} else [None, *closed]
            bounds = [*bounds, None][:2]
        rows.append((bounds[0], bounds[1]))
    return ExplicitRanges(tuple(rows))


def explicit_windows(values: Mapping) -> dict[str, ExplicitRanges]:
    """Return the explicit ranges in ``values``; all must have one row count."""
    out = {k: r for k, v in values.items() if (r := explicit_ranges(v)) is not None}
    counts = {name: len(ranges.rows) for name, ranges in out.items()}
    if len(set(counts.values())) > 1:
        msg = f"Explicit ranges must have the same number of rows, got {counts}."
        raise ParameterError(msg)
    return out


def file_source_coords(resolver, row, files=None, scan=True):
    """
    Return a file source's full coordinate metadata without reading data.

    ``files`` holds the sources read so far; None for one it lacks unless
    ``scan``.
    """
    # The public scanner retains arbitrary and associated coordinate arrays.
    # Import locally because dascore imports this module during initialization.
    import dascore as dc  # noqa: PLC0415

    path = str(row.get("source_path") or "")
    files = {} if files is None else files
    file_resolver = getattr(resolver, "file", resolver)
    resolved = file_resolver.resolve_path(path)
    key = (
        str(resolved),
        str(row.get("source_format") or ""),
        str(row.get("source_version") or ""),
    )
    if key not in files and not scan:
        return None
    if key not in files:
        # the decode the source's patches are read under, as its rows were
        snap, shift = file_resolver.decode(path)
        with config_context(max_shift=shift):
            payloads = dc.scan_payloads(
                resolved,
                file_format=key[1] or None,
                file_version=key[2] or None,
                progress=None,
                snap=snap,
            )
        by_key = {
            str(payload._source.key): payload
            for payload in payloads
            if payload._source is not None
        }
        files[key] = (payloads, by_key)
    payloads, by_key = files[key]
    source_key = str(row.get("source_patch_key") or "")
    # The index stores no key for most sources of one patch.
    alone = payloads[0] if not source_key and len(payloads) == 1 else None
    payload = by_key.get(source_key, alone)
    return None if payload is None else payload.coords


def _select_manager(coords, residuals):
    """Replay coordinate selectors on metadata, including shared dimensions."""
    for selectors, samples, relative in residuals:
        usable = {
            name: express_range_for_coord(value, coords.coord_map[name])
            for name, value in left_to_cut(selectors, residuals, coords).items()
        }
        if usable:
            coords, _ = coords.select(samples=samples, relative=relative, **usable)
    return coords


def _one_coordinate(name, coord):
    """Wrap one known dimension grid for projected metadata recovery."""
    # CoordManager imports spool/chunk planning during initialization.
    from dascore.core.coordmanager import get_coord_manager  # noqa: PLC0415

    return get_coord_manager({name: coord}, dims=(name,))


def _project_manager(coords, name):
    """Return only the requested coordinate after any full recovery."""
    if name is None:
        return coords
    coord = coords.coord_map.get(name)
    return None if coord is None else _one_coordinate(name, coord)


def _row_coordinate(row, name):
    """Rebuild an indexed regular grid before scanning a file payload."""
    from dascore.utils import patch_assembly as pa  # noqa: PLC0415

    unit = row.get(f"_{name}_units")
    unit = None if unit is None or pd.isnull(unit) else str(unit)
    if (source := pa.source_coord_from_row(row, name, unit)) is None:
        return pa.coord_from_row(row, name, unit)
    # A trimmed member's bounds need not sit on its file's samples.
    return source.select(pa._row_bounds(row, name))[0]


def _source_manager(resolver, row, files=None, projection=None, scan=True, riders=()):
    """
    Recover source metadata, projecting a regular grid when sufficient.

    None where that takes a source ``files`` lacks and not ``scan``. An output
    of a fill holding filled samples has only those of its ``riders``.
    """
    path = str(row.get("source_path") or "")
    live = resolver.live_entries().get(path)
    if live is not None:
        coords = live.coords
    elif path.startswith("plan://"):
        plans = getattr(resolver, "plan_entries", dict)()
        plan = next(
            (item for prefix, item in plans.items() if path.startswith(prefix)), None
        )
        assert plan is not None, "plan source has no resolver"
        how = dict(projection=projection, scan=scan, riders=riders)
        return _planned_manager(plan, row, files, **how)
    else:
        if not path or path.startswith("memorypatch://"):
            return None
        if projection is not None:
            coord = _row_coordinate(row, projection)
            dtype = row.get(f"_{projection}_coord_dtype")
            # Float envelopes omit the expression that rounded each label.
            # Only integer/tick grids can supply exact samples from the index.
            if (
                coord is not None
                and isinstance(dtype, str)
                and np.dtype(dtype).kind in "iuMm"
            ):
                return _one_coordinate(projection, coord)
        loader = getattr(resolver, "loader", resolver)
        coords = file_source_coords(loader, row, files, scan)
    return None if coords is None else _project_manager(coords, projection)


def _fill_dims(resolver) -> dict[str, str]:
    """The dimension each fill's outputs are filled along, by their path's start."""
    plans = getattr(resolver, "plan_entries", dict)()
    fills = {}
    for path, plan in plans.items():
        if plan.merge_kwargs.get("fill_value") is not None:
            fills[path] = plan.dim
    return fills


def filled_rows(resolver, rows: pd.DataFrame) -> np.ndarray:
    """Whether each of ``rows`` loads an output of a fill, planned on or not."""
    out = np.zeros(len(rows), dtype=bool)
    plans = getattr(resolver, "plan_entries", dict)()
    if "source_path" not in rows or not plans:
        return out
    paths, fills = rows["source_path"].astype(str), _fill_dims(resolver)
    for prefix, plan in plans.items():
        mine = np.array(paths.str.startswith(prefix), dtype=bool)
        if prefix not in fills and mine.any():  # planned over a fill's outputs
            members = plan.member_rows
            held = members.loc[filled_rows(plan.loader, members), "output_id"]
            mine &= paths.isin([f"{prefix}{x}" for x in held.unique()]).to_numpy()
        out |= mine
    return out


def _filled_dim(resolver, row) -> str | None:
    """The dimension a fill gave the output a row states, if one did."""
    path = str(row.get("source_path") or "")
    fills = _fill_dims(resolver) if "://" in path else {}
    return next((y for x, y in fills.items() if path.startswith(x)), None)


def filled_outputs(catalog, rows: pd.DataFrame, dim: str) -> set[int]:
    """The patch rows of ``rows`` that are the catalog's, given by a fill of ``dim``."""
    fills = tuple(x for x, y in _fill_dims(catalog.resolver).items() if y == dim)
    if not fills:
        return set()
    paths = rows["source_path"].astype(str)
    own = paths.str.startswith(fills) & paths.isin(catalog.to_df()["source_path"])
    return set(rows.loc[own.astype(bool), "_patch_row"])


def _uncut_row(row, dim, resolver=None):
    """
    A member's row stating its whole source along ``dim``.

    One that doesn't hold that states no step, so that the source is read. An
    output of a fill is made of its members, whatever its row states.
    """
    if _filled_dim(resolver, row) is not None:
        return row | {"_cut": "count"}
    source = row.get(f"_{dim}_source_envelope")
    held = isinstance(source, dict) and f"{dim}_max" in source
    return row | (source if held else {f"{dim}_step": None})


def uncut_records(catalog, records: list[dict]) -> list[dict]:
    """
    A view's rows, those of filled outputs saying how its selections cut them.

    Such a row may state what is left, which a selection that counts from the
    ends would cut again.
    """
    if not catalog.residuals or not _fill_dims(catalog.resolver):
        return records
    out = []
    for row in records:
        if (dim := _filled_dim(catalog.resolver, row)) is not None:
            # a part cut by value loads from the plan's grid
            values = [x for x, *how in catalog.residuals if not any(how)]
            by_value = any(dim in x for x in values)
            row = {**row, "_cut": "value" if by_value else "count"}
        out.append(row)
    return out


def snap_names(given, dims) -> tuple | None:
    """The names a spool's snap passes a patch, or None to leave it as it is."""
    names = tuple(x for x in given if x in dims)
    return names if names or not given else None  # no names mean every dimension


def fill_grid(plan, member, cut: bool):
    """The grid loading places a fill's output on, None for its members' own."""
    from dascore.utils._chunk_plan import (  # noqa: PLC0415
        stated_units,
        stretch_coordinate,
    )

    spec, units = member.get(f"_{plan.dim}_stretch"), member.get(f"_{plan.dim}_units")
    if plan.merge_kwargs.get("fill_value") is None or not isinstance(spec, tuple):
        return None
    if spec[5:7] == (0, spec[3]) and not cut:  # a whole stretch
        return None
    return stretch_coordinate(spec, stated_units(units))


def _planned_manager(plan, row, files=None, projection=None, scan=True, riders=()):
    """Recover a plan's coordinates with optional single-grid projection."""
    requested_projection = projection
    projected = projection == plan.dim and all(
        set(selectors) <= {projection} for selectors, _, _ in plan.parent_residuals
    )
    projection = projection if projected else None
    if projected and plan.merge_kwargs.get("fill_value") is not None:
        grid = None if row.get("_cut") else _row_coordinate(row, projection)
        if grid is not None:
            return _one_coordinate(projection, grid)
    key = str(row.get("source_patch_key") or "")
    assert key.isdigit(), "plan source key is not an output ordinal"
    members = plan.member_rows[plan.member_rows["output_id"] == int(key)]
    # Patch utilities import spool/chunk planning; defer until plans are read.
    from dascore.utils import patch_assembly as pa  # noqa: PLC0415

    if plan.mode == "chunk" and len(members) > 1:  # in the order loading joins them
        spec = members.iloc[0].get(f"_{plan.dim}_stretch")
        down = pa._runs_down(members[f"{plan.dim}_step"].values, spec)
        name = f"{plan.dim}_min"
        members = members.sort_values(name, ascending=not down, kind="stable")
    rows, recovered = members.to_dict("records"), []
    grid = fill_grid(plan, rows[0], row.get("_cut") == "value")
    if projected and grid is not None:
        return _one_coordinate(projection, grid)
    # the selections made before the plan replay on what they name
    needed = {*riders, *(x for coords, _, _ in plan.parent_residuals for x in coords)}
    # these count from a source's ends, so they can't cut it a second time
    local = any(s or r for _, s, r in plan.parent_residuals)
    for member in rows:
        source = _uncut_row(member, plan.dim, plan.loader) if local else member
        coords = _source_manager(plan.loader, source, files, projection, scan, needed)
        if coords is None:
            return None
        coords = _select_manager(coords, plan.parent_residuals)
        planned = (plan.dim, *plan.trim_dims)
        for dim in [x for x in planned if x in coords.coord_map]:
            native = coords.coord_map[dim].units
            unit = member.get(f"_{dim}_units") if dim == plan.dim else None
            low, high = member.get(f"{dim}_min"), member.get(f"{dim}_max")
            # no range cuts text, so its range is always the whole extent
            if member.get("_modified") and not isinstance(low, str):
                if native is not None and unit is not None and not pd.isnull(unit):
                    if str(native) != str(unit):
                        low, high = (
                            convert_units(x, to_units=native, from_units=unit)
                            for x in (low, high)
                        )
                coords, _ = coords.select(**{dim: (low, high)})
            if native is not None and unit is not None and not pd.isnull(unit):
                if str(native) != str(unit):
                    coords = coords.convert_units(**{dim: unit})
        recovered.append(coords)
    if len(recovered) == 1:
        coords = recovered[0]
    else:
        from dascore.utils.patch import (  # noqa: PLC0415
            _concatenated_coords,
            _get_merged_coord,
            _split_coord_merge_kwargs,
        )

        # what loads the output warns of what it settled
        if plan.mode == "concat":
            with suppress_warnings(UserWarning):
                coords = _concatenated_coords(recovered, plan.dim)
        else:
            merge_dim = recovered[0].dim_map[plan.dim][0]
            _, kwargs = _split_coord_merge_kwargs(plan.merge_kwargs)
            coords = _get_merged_coord(merge_dim, recovered, warn=False, **kwargs)
    dim = plan.merge_kwargs.get("shared", plan.dim)  # the one a shared snap moved
    if grid is None or len(grid) != 1:  # that one's sample may lie beside it
        coords = pa.on_stretch_grid(coords, dim, rows[0])
    if (snap := plan.merge_kwargs.get("snap")) is not None:  # as the patch loads
        if (names := snap_names(snap[0], coords.dims)) is not None:
            with suppress_warnings(UserWarning):  # warned as it loads
                coords = coords.snap(*names, **snap[1])[0]
    for dim in coords.dims if "pad" in plan.merge_kwargs else ():
        if isinstance(spec := rows[0].get(f"_{dim}_stretch"), tuple):
            grid = pa.stretch_coordinate(spec, coords.coord_map[dim].units)
            coords = coords._update_grid(dim, **{dim: grid})
    if plan.merge_kwargs.get("fill_value") is not None and plan.dim in coords.dims:
        coords = pa.filled_coords(coords, plan.dim, grid, plan.merge_kwargs, riders)
    return _project_manager(coords, requested_projection)


def _row_dims(row, name: str, dims_map: Mapping) -> set[str]:
    """
    The dims ``name`` rides in a row's patch, none if it lacks it.

    A coordinate can ride other dimensions in other patches, so the row
    says; the map, which keeps the first patch's, stands in where the rows
    state no dims for the coordinate.
    """
    stated = row.get(f"_{name}_dims", dims_map.get(name, name))
    return set(stated.split(",")) if isinstance(stated, str) else set()


def known_coordinates(catalog, rows, name: str) -> dict:
    """Find exact coordinates, replaying shared-dimension residuals in metadata."""
    # Circular import: planned catalogs plan through this module.
    from dascore.io._index.planned import (  # noqa: PLC0415
        _member_residuals,
        _value_residuals_on,
    )

    out = {}
    files = {}
    # a plan's members load under the selections made before it, too
    residuals = _member_residuals(catalog, rows)
    own = len(residuals) - len(catalog.residuals)
    selectors = {x for coords, _, _ in residuals[own:] for x in coords}
    for coords, *how in residuals[:own]:
        # a member's ends state a plain range on the coordinate itself already
        ranged = _value_residuals_on([({name: coords.get(name)}, *how)], name)
        selectors |= {x for x in coords if x != name or not ranged}
    dims_map = catalog.backend.coord_dims_map() if selectors else {}
    for row in uncut_records(catalog, rows.to_dict("records")):
        target = _row_dims(row, name, dims_map)
        shared = any(target & _row_dims(row, x, dims_map) for x in selectors)
        projection = None if shared else name
        how = dict(projection=projection, riders={name, *selectors})
        coords = _source_manager(catalog.resolver, row, files, **how)
        if coords is None:
            if shared:
                # A regular index cannot prove a shared-dimension residual
                # after the source coordinate metadata is lost.
                out[row["_patch_row"]] = None
            continue
        if shared:
            coords = _select_manager(coords, residuals)
        if name in coords.coord_map:
            out[row["_patch_row"]] = coords.coord_map[name]
    return out

"""One grid shared by the patches of a spool (rule 10 of the coordinate notes)."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Hashable, Mapping
from fractions import Fraction

import numpy as np
import pandas as pd

import dascore as dc
from dascore.core.coords import (
    _NS_PER_S,
    BaseCoord,
    _declared_step,
    _float_allowance,
    _fraction_step,
)
from dascore.exceptions import CoordError, ParameterError
from dascore.units import get_quantity_str
from dascore.utils._chunk_plan import _roundness, _sampling_group
from dascore.utils.time import to_float, to_int


def _exact(value) -> Fraction:
    """A time in nanoseconds; any other number as it is written in decimals."""
    value = np.asarray(value)[()]
    return Fraction(int(to_int(value)) if value.dtype.kind in "mM" else str(value))


def _refusal(coord: BaseCoord) -> str | None:
    """Why a patch can be put on no grid, whatever its neighbours are."""
    if len(getattr(coord, "runs", ())) > 1:
        return "it has several segments"
    if (grid := coord._grid) is not None and grid.step_num:
        return "it descends" if coord.reverse_sorted else None
    lone = len(coord) == 1 and coord.dtype.kind in "iufmM"
    return None if lone and not pd.isnull(coord.values[0]) else "it has no step"


def _terms(coord: BaseCoord) -> tuple[Fraction, Fraction | None]:
    """The exact first label of a coordinate and its step, None for a lone sample."""
    if (grid := coord._grid) is None or not grid.step_num:
        return _exact(coord.values[0]), None
    if grid.exact:
        return grid.ideal_origin, Fraction(grid.step_num, grid.step_den)
    return _exact(coord.min()), _exact(coord.step)


def _stated_step(step, coord: BaseCoord) -> Fraction:
    """The ``step`` asked for, in the terms of a group's coordinate."""
    time = coord.dtype.kind in "mM"
    if (fraction := _fraction_step(step)) is None:
        step = _declared_step(dc.to_timedelta64(step) if time else step, coord.dtype)
        return abs(_exact(step))
    return abs(fraction) * _NS_PER_S if time else _exact(abs(float(fraction)))


def _by_rate(rows: list, terms: Mapping) -> list[list]:
    """Patches of one kind parted by sampling rate; lone samples join an only one."""
    steps = pd.Series([terms[x][1] for x in rows], index=rows, dtype=np.float64)
    codes = _sampling_group(steps, dc.get_config().sampling_group_tolerance)
    if codes[steps.notna()].nunique() == 1:
        return [rows]
    return [list(x) for x in codes.groupby(codes).groups.values()]


def _most_common(firsts: list[Fraction], step: Fraction, exact: bool) -> Fraction:
    """The earliest label of the phase most patches have; ties go to the earliest."""
    phases = [x % step for x in firsts]
    if not exact:  # labels of one grid differ by their rounding
        phases = [round(float(x / step), 6) % 1 for x in phases]
    counts = Counter(phases)
    return min(zip(phases, firsts, strict=True), key=lambda x: (-counts[x[0]], x[1]))[1]


def _group_grid(heads: list, coord: BaseCoord, shared, step):
    """A label of the grid a group shares and its step, or None without a step."""
    stated = [x for x in heads if x[1] is not None]
    if step is not None:
        step = _stated_step(step, coord)
    elif stated:
        step = min(stated, key=lambda x: (_roundness(float(x[1])), *x))[1]
    else:
        return None
    if shared is True:
        exact = coord.dtype.kind != "f"
        return _most_common([x for x, _ in heads], step, exact), step
    if (label := coord._get_compatible_value(shared)) is None:
        msg = f"shared must be True or a label the grid runs through, not {shared!r}."
        raise ParameterError(msg)
    return _exact(label), step


def _drift(count: int, own: Fraction, step: Fraction, coord) -> str | None:
    """Why a patch's own step cannot be read as the grid's, if it can't."""
    limit = dc.get_config().max_shift
    each = abs(own - step) / step
    if (total := (count - 1) * each) <= limit:
        return None
    fits = math.floor(Fraction(limit) / each) + 1
    scale, unit = 1, get_quantity_str(coord.units) or ""
    if coord.dtype.kind in "mM":
        scale, unit = _NS_PER_S, "s"
    return (
        f"its step drifts {float(total):.3g} steps from the grid's, past "
        f"config.max_shift ({limit}); a stretch of up to {fits} samples "
        f"(about {float(fits * own) / scale:.4g} {unit}) fits"
    )


def _stretch(coord: BaseCoord, first: Fraction, step: Fraction, count=None) -> tuple:
    """A coordinate's samples at positions from ``first``, as `_{dim}_stretch` says."""
    count, dtype, den = count or len(coord), coord.dtype, 0
    if dtype.kind == "f":
        start, width, phase = dtype.type(float(first)), dtype.type(float(step)), 0
    else:
        dtype = f"{dtype.kind}8[ns]" if dtype.kind in "mM" else dtype
        den = math.lcm(first.denominator, step.denominator)
        start, phase = divmod(int(first * den), den)
        width = int(step * den)
    return (start, width, den, count, phase, 0, count, str(dtype))


def shared_snap(
    coords: Mapping[int, BaseCoord],
    kinds: Mapping[int, Hashable],
    names: Mapping[int, str],
    *,
    shared=True,
    step=None,
    max_shift: float | None = None,
) -> dict[int, tuple]:
    """
    The slice of its group's grid each patch off it takes (`stretch_coordinate`).

    Parameters
    ----------
    coords
        Each patch's coordinate along the dimension to snap, none empty.
    kinds
        What patches must have in common to share a grid, besides their step.
    names
        What an error calls each patch.
    shared
        True, or a label the grid runs through.
    step
        The grid's step, else the roundest a patch of the group states.
    max_shift
        The furthest a label may move, in steps, if given.
    """
    terms, refused, by_kind, out = {}, {}, {}, {}
    for index, coord in coords.items():
        if (why := _refusal(coord)) is not None:
            refused[index] = why
        else:
            terms[index] = _terms(coord)
            by_kind.setdefault((kinds[index], coord.dtype.kind), []).append(index)
    for rows in [x for kind in by_kind.values() for x in _by_rate(kind, terms)]:
        head = coords[rows[0]]
        grid = _group_grid([terms[x] for x in rows], head, shared, step)
        if grid is None:
            why = "it holds one sample, and patches of its kind state no one step"
            refused |= dict.fromkeys(rows, why)
            continue
        through, width = grid
        exact = head.dtype.kind != "f"
        places, still = {}, {}
        for index in rows:
            coord, (first, own) = coords[index], terms[index]
            # the nearest position, the earlier of two equally near
            near = math.ceil((first - through) / width - Fraction(1, 2))
            places[index] = new = through + near * width
            end = (len(coord) - 1) * (width - (own or width))
            moved = float(max(abs(new - first), abs(new - first + end)) / width)
            if own and (why := _drift(len(coord), own, width, coord)) is not None:
                refused[index] = why
            elif max_shift is not None and moved > max_shift:
                why = f"its labels would move by up to {moved:.3g} steps, more than "
                refused[index] = f"{why}max_shift ({max_shift})"
            ends = np.array([coord.min(), coord.max()])
            slack = 0 if exact else _float_allowance(ends, width, coord.dtype)
            still[index] = own == width and abs(new - first) <= slack
        if not exact and not all(still.values()):
            still = {}  # placed as one, so that equal labels are spelled alike
        for index, new in places.items():
            if not still.get(index):
                out[index] = _stretch(coords[index], new, width)
    if refused:
        whys = "\n".join(f"  {names[x]}: {refused[x]}" for x in sorted(refused))
        raise CoordError(f"These patches cannot share a grid:\n{whys}")
    return out


def _grids_of(coords: Mapping) -> dict[Hashable, tuple]:
    """What coordinates on one grid share, a label and the step last, or an identity."""
    out, grids = {}, {}
    ranked = sorted(coords, key=lambda x: _roundness(to_float(coords[x].step or 0)))
    for index in ranked:  # the roundest step is the one floats are judged by
        coord = coords[index]
        key, slack = (str(coord.dtype), str(coord.units)), 0.0
        first, step = (0, None) if _refusal(coord) else _terms(coord)
        if step is None:
            out[index] = (*key, coord.data_id)
            continue
        steps = max(len(coord) - 1, 1)
        if coord.dtype.kind == "f":
            ends = np.array([first, first + steps * step], dtype=float)
            slack = 2 * _float_allowance(ends, step, coord.dtype)
        else:
            key += (step, first % step)
        for through, width in grids.setdefault(key, []):
            off = (first - through + width / 2) % width - width / 2
            if max(abs(off), abs(off + steps * (step - width))) <= slack:
                break
        else:
            grids[key].append((through := first, width := step))
        out[index] = (*key, through, width)
    return out


def shared_ranges(coords: Mapping[int, Mapping[str, BaseCoord]], kinds: list):
    """
    For each dimension, the stretch of grid holding a whole group, by patch.

    A group is of one kind, each dimension on one grid or equal in all of it; a
    dimension equal in all of it is left out.
    """
    flat = {(x, dim): y for x, held in coords.items() for dim, y in held.items()}
    grids, groups, out = _grids_of(flat), {}, {}
    for index, held in coords.items():
        key = (kinds[index], *(grids[index, x] for x in held))
        groups.setdefault(key, []).append(index)
    for rows in groups.values():
        for dim in coords[rows[0]]:
            held = [coords[x][dim] for x in rows]
            if len({x.data_id for x in held}) > 1:
                *_, through, step = grids[rows[0], dim]
                places = [round((_terms(x)[0] - through) / step) for x in held]
                low, stop = min(places), max(map(sum, zip(places, map(len, held))))
                spec = _stretch(held[0], through + low * step, step, stop - low)
                out.setdefault(dim, {}).update(dict.fromkeys(rows, spec))
    return out

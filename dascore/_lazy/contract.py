"""
Chunk contracts: what one chunk of an operation's output needs of its input.

An operation which can run on a lazy array says so by returning a contract
from `PatchProcessor.chunk_contract`, for the input's dtype and the plan
`get_metadata` worked out. The contract is what lets the work be split
into chunks without changing the result: each output chunk is computed
from the input it names, and nothing else. Returning `None` says the
operation cannot run on a lazy array.

A chunk is a box: one slice for each axis, with a start and a stop and a
step of one. A contract answers two questions about one.
`dascore._lazy.contract.ChunkContract.needs` says which box of
the input an output box is computed from, and
`dascore._lazy.contract.ChunkContract.apply` computes the output
box from that input. Neither chooses a chunk size or loops over chunks:
`dascore._lazy.execute` does both.

This module imports nothing from the rest of DASCore, because the
processors in `dascore.proc` and `dascore.transform` import it.

Examples
--------
>>> import numpy as np
>>> import dascore as dc
>>> from dascore._lazy.contract import Pointwise, Unchanged
>>>
>>> class Double(dc.PatchProcessor):
...     '''Double every sample.'''
...
...     name = None  # so this example claims no name of its own
...
...     def chunk_contract(self, dtype, plan):
...         return Pointwise()
...
...     def kernel(self, data):
...         return data * 2
>>>
>>> assert isinstance(Double().chunk_contract(np.dtype("f8"), {}), Pointwise)
>>> assert dc.PatchProcessor().chunk_contract(np.dtype("f8"), {}) is None
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass, field
from typing import Any

# One slice for each axis, each with an int start and stop and a step of one.
Box = tuple[slice, ...]


def _sizes(box: Box) -> tuple[int, ...]:
    """Return the shape of a box."""
    return tuple(x.stop - x.start for x in box)


def _relative(box: Box, needed: Box) -> tuple:
    """Return the shape of what is needed, where the box sits in it, and its shape."""
    spans = zip(box, needed, strict=True)
    return _sizes(needed), tuple(b.start - n.start for b, n in spans), _sizes(box)


@dataclass(frozen=True)
class ChunkContract:
    """What one chunk of an operation's output needs of its input."""

    def needs(self, box: Box, shape: tuple[int, ...]) -> Box:
        """
        Return the box of the input an output box is computed from.

        Parameters
        ----------
        box
            The box of the output wanted.
        shape
            The shape of the whole input.
        """
        return box

    def apply(self, run: Callable[[Any], Any], data, box: Box, needed: Box):
        """
        Return the output box, computed from the input it needs.

        Parameters
        ----------
        run
            The operation's kernel, taking the data alone.
        data
            The input over `needed`.
        box
            The box of the output wanted.
        needed
            What `dascore._lazy.contract.ChunkContract.needs`
            returned for `box`.
        """
        out = run(data)
        # A result which is not the shape of what went in is handed back as
        # it is, for the caller to refuse: trimming it would hide the fault.
        if tuple(out.shape) != tuple(data.shape):
            return out
        # The result starts where its input did, so the box sits in it at
        # the distance the input was grown by.
        spans = zip(box, needed, strict=True)
        return out[tuple(slice(b.start - n.start, b.stop - n.start) for b, n in spans)]

    def key(self, box: Box, needed: Box) -> Hashable:
        """
        Return what `apply` depends on of the boxes.

        Two pairs of boxes with the same key are applied alike, so a chain
        compiled for one is run for the other. The `apply` here depends on
        the shape of the input, where the output box sits in it, and its
        shape, and not on where they are in the array; for a contract
        which writes its own `apply` the key is the boxes themselves,
        unless it writes its own `key` too.
        """
        if type(self).apply is ChunkContract.apply:
            return _relative(box, needed)
        return box, needed


@dataclass(frozen=True)
class Pointwise(ChunkContract):
    """
    An output chunk needs only the input chunk at the same place.

    The output has the input's shape, and each sample is computed from the
    input sample at its own position alone.
    """


@dataclass(frozen=True)
class Unchanged(ChunkContract):
    """
    The kernel hands its input back, for this dtype and plan.

    The step does nothing, so it adds nothing to the chain; the patch is
    handed back as it is, with its own id, as the eager no-op does. Only
    for a no-op decided by the dtype or the plan, never by the values.
    """


@dataclass(frozen=True)
class Halo(ChunkContract):
    """
    An output chunk needs the input chunk and some samples around it.

    The output has the input's shape, and each sample is computed from the
    input samples within a fixed distance of its own position. A chunk is
    grown by that distance, stopping at the ends of the array, so the
    kernel treats the array's own ends as it does eagerly and what it
    makes of a cut end is trimmed off.

    Parameters
    ----------
    widths
        For each axis the kernel reaches along, how many samples before
        and after an output sample it reads.

    Examples
    --------
    >>> from dascore._lazy.contract import Halo
    >>> halo = Halo({0: (2, 3)})
    >>> box = (slice(10, 20), slice(0, 5))
    >>> assert halo.needs(box, (100, 5)) == (slice(8, 23), slice(0, 5))
    >>> assert halo.needs(box, (21, 5)) == (slice(8, 21), slice(0, 5))
    """

    widths: Mapping[int, tuple[int, int]]

    def needs(self, box: Box, shape: tuple[int, ...]) -> Box:
        """Return the box grown by the widths, inside the array."""
        out = list(box)
        for axis, (before, after) in self.widths.items():
            start = max(box[axis].start - before, 0)
            out[axis] = slice(start, min(box[axis].stop + after, shape[axis]))
        return tuple(out)


@dataclass(frozen=True)
class WholeAxis(ChunkContract):
    """
    An output chunk needs the whole of the input along some axes.

    Along every other axis it needs the input at the same place, so the
    work can still be split along those.

    Parameters
    ----------
    axes
        The axes the kernel needs whole.

    Examples
    --------
    >>> from dascore._lazy.contract import WholeAxis
    >>> box = (slice(10, 20), slice(2, 3))
    >>> assert WholeAxis((0,)).needs(box, (100, 5)) == (slice(0, 100), slice(2, 3))
    """

    axes: tuple[int, ...]

    def needs(self, box: Box, shape: tuple[int, ...]) -> Box:
        """Return the box with each of the axes whole."""
        out = list(box)
        for axis in self.axes:
            out[axis] = slice(0, shape[axis])
        return tuple(out)


def _margin(size: int, stride: int) -> int:
    """Return how far before an axis its first tile starts."""
    # As `dascore.utils.tiles.TilePlan.margin`, which this module cannot import.
    return (-(-size // stride) - 1) * stride


@dataclass(frozen=True)
class Tiles(ChunkContract):
    """
    An output chunk needs the tiles which overlap it.

    The operation cuts some axes into overlapping tiles, computes each tile
    from itself alone, and blends them. The tiles are placed by the array,
    not by the chunk: tile ``k`` of an axis starts at ``k * stride -
    margin``, where ``margin`` is the largest multiple of the stride less
    than the tile's size, so tile 0 is the earliest which holds the first
    sample. A chunk is grown out to the edges of the tiles which overlap
    it, so each of those tiles is computed whole and the chunk is the same
    however the work is cut.

    Along an axis which is not tiled a tile is computed from the chunk
    alone, unless `widths` or `whole` say what else it reads.

    The kernel is told which tiles it was given: it takes a ``tiles``
    keyword holding, for each tiled axis in the order of `spans`, the first
    tile and one past the last. A kernel which reads where they are only by
    how many there are, the first modulo the tiles between two which do
    not overlap, and how far they reach past the ends of the axis, as a
    window's does, says so by `periodic`; boxes cut alike from their tiles
    are then computed alike, see `key`.

    Parameters
    ----------
    spans
        For each tiled axis, the tile's size, its stride, and the length
        of the whole axis.
    widths
        For an axis which is not tiled, how many samples before and after
        an output sample are read, as for
        `dascore._lazy.contract.Halo`.
    whole
        The axes which are not tiled and are needed whole.
    factors
        For a tiled axis along which the operation keeps every n-th sample
        of a tile, that n, which the stride is a multiple of. The output is
        then shorter than the input along the axis: a box counts samples of
        the output, and what it needs counts samples of the input.
    periodic
        Whether the kernel reads where its tiles are only as above. False,
        the default, keys each box by itself.

    Examples
    --------
    >>> from dascore._lazy.contract import Tiles
    >>> # Tiles of 8 samples every 4, so one starts 4 before the array.
    >>> tiles = Tiles({0: (8, 4, 100)})
    >>> box = (slice(10, 20), slice(0, 5))
    >>> assert tiles.tiles(box) == ((2, 6),)
    >>> assert tiles.needs(box, (100, 5)) == (slice(4, 24), slice(0, 5))
    >>> # Every second sample kept: output samples 10 to 19 are input
    >>> # samples 20 to 38, read with the tiles which hold them.
    >>> halved = Tiles({0: (8, 4, 100)}, factors={0: 2})
    >>> assert halved.needs(box, (100, 5)) == (slice(16, 44), slice(0, 5))
    """

    spans: Mapping[int, tuple[int, int, int]]
    widths: Mapping[int, tuple[int, int]] = field(default_factory=dict)
    whole: tuple[int, ...] = ()
    factors: Mapping[int, int] = field(default_factory=dict)
    periodic: bool = False

    def tiles(self, box: Box) -> tuple[tuple[int, int], ...]:
        """Return the first tile overlapping a box, and one past the last."""
        out = []
        for axis, (size, stride, length) in self.spans.items():
            # In the samples made, which a box of the output is counted in.
            every = self.factors.get(axis, 1)
            size, stride = -(-size // every), stride // every
            length = -(-length // every)
            margin = _margin(size, stride)
            count = (length - 1 + margin) // stride + 1
            first = max((box[axis].start + margin - size) // stride + 1, 0)
            last = min((box[axis].stop - 1 + margin) // stride + 1, count)
            out.append((first, last))
        return tuple(out)

    def needs(self, box: Box, shape: tuple[int, ...]) -> Box:
        """Return the box grown to whole tiles, and by what else is read."""
        out = list(
            Halo(self.widths).needs(WholeAxis(self.whole).needs(box, shape), shape)
        )
        spans = zip(self.spans.items(), self.tiles(box), strict=True)
        for (axis, (size, stride, length)), (first, last) in spans:
            margin = _margin(size, stride)
            start = max(first * stride - margin, 0)
            out[axis] = slice(start, min((last - 1) * stride - margin + size, length))
        return tuple(out)

    def apply(self, run: Callable[..., Any], data, box: Box, needed: Box):
        """Return the output box, blended from the tiles which overlap it."""
        out = run(data, tiles=self.tiles(box))
        made = self._made(needed)
        # A result of another shape is handed back for the caller to refuse.
        if tuple(out.shape) != _sizes(made):
            return out
        spans = zip(box, made, strict=True)
        return out[tuple(slice(b.start - m.start, b.stop - m.start) for b, m in spans)]

    def _made(self, needed: Box) -> Box:
        """Return what the data needed make: where they are, in samples made."""
        made = list(needed)
        for axis, every in self.factors.items():
            span = needed[axis]
            made[axis] = slice(span.start // every, -(-span.stop // every))
        return tuple(made)

    def key(self, box: Box, needed: Box) -> Hashable:
        """
        Return how the box is cut from its tiles, for a periodic kernel.

        The shapes, in samples read and made, and where the box sits in
        what its tiles make, and for each tiled axis how many tiles there
        are and the first modulo the tiles between two which do not
        overlap, so boxes a whole number of such runs apart share a key.
        That says how far the tiles reach past the ends of the axis too: a
        box whose first tile starts before the array sits nearer the start
        of what it needs than any other can, and one whose last ends after
        it needs less of the axis. A kernel which is not periodic, or a
        subclass which writes its own `apply`, keys each box by itself.
        """
        if not self.periodic or type(self).apply is not Tiles.apply:
            return box, needed
        tiles = zip(self.spans.values(), self.tiles(box), strict=True)
        runs = tuple((b - a, a % -(-z // step)) for (z, step, _), (a, b) in tiles)
        return _relative(box, self._made(needed)), _sizes(needed), runs


@dataclass(frozen=True)
class Window(ChunkContract):
    """
    The output is a window of the input: a slice with a step of one per axis.

    Nothing is computed. An output chunk is the input chunk moved by where
    the window starts, so what is read is only what the window keeps.

    Parameters
    ----------
    index
        The slice of each axis the window keeps, as given to the array.

    Examples
    --------
    >>> from dascore._lazy.contract import Window
    >>> window = Window((slice(5, None), slice(None)))
    >>> box = (slice(0, 10), slice(0, 3))
    >>> assert window.needs(box, (100, 3)) == (slice(5, 15), slice(0, 3))
    """

    index: tuple[slice, ...]

    def needs(self, box: Box, shape: tuple[int, ...]) -> Box:
        """Return the box moved to where the window puts it in the input."""
        spans = zip(box, self.index, shape, strict=True)
        starts = [(b, item.indices(size)[0]) for b, item, size in spans]
        return tuple(slice(b.start + at, b.stop + at) for b, at in starts)

    def apply(self, run: Callable[[Any], Any], data, box: Box, needed: Box):
        """Return the input, which is already the window's samples."""
        return data

    def key(self, box: Box, needed: Box) -> Hashable:
        """Return the shapes, unless a subclass writes its own `apply`."""
        if type(self).apply is Window.apply:
            return _relative(box, needed)
        return box, needed


@dataclass(frozen=True)
class Cells(ChunkContract):
    """
    One axis of the input is split over several of the output, a row to a cell.

    An output chunk needs the rows of its cells, from the first to the last,
    whichever cells the rows between them go to. The kernel takes `rows` as a
    keyword, counted from the first row it is given.

    Parameters
    ----------
    axis
        The axis of the input which is split.
    rows
        An integer array over the axes it is split into: the row in each
        cell, negative where the cell is empty.

    Examples
    --------
    >>> import numpy as np
    >>> from dascore._lazy.contract import Cells
    >>> # Three rows over two by two cells, the last of which is empty.
    >>> cells = Cells(0, np.array([[0, 1], [2, -1]]))
    >>> box = (slice(1, 2), slice(0, 2), slice(5, 9))
    >>> assert cells.needs(box, (3, 100)) == (slice(2, 3), slice(5, 9))
    """

    axis: int
    rows: Any

    def needs(self, box: Box, shape: tuple[int, ...]) -> Box:
        """Return the box with the rows its cells span in place of its cells."""
        rows = self._rows(box)
        kept = rows[rows >= 0]
        # One row if all are empty: a step before may refuse an empty array.
        low, high = (int(kept.min()), int(kept.max())) if kept.size else (0, 0)
        after = box[self.axis + rows.ndim :]
        return (*box[: self.axis], slice(low, high + 1), *after)

    def apply(self, run: Callable[..., Any], data, box: Box, needed: Box):
        """Return the box, made from the rows it needs."""
        return run(data, rows=self._rows(box) - needed[self.axis].start)

    def _rows(self, box: Box):
        """Return the rows of a box's cells."""
        return self.rows[box[self.axis : self.axis + self.rows.ndim]]

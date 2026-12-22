"""Tests for `Spool.concatenate(join="outer")`, rule 7 of the coordinate notes."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

import dascore as dc
from dascore.core.coords import get_coord
from dascore.exceptions import CoordMergeError, ParameterError

T0 = np.datetime64("2024-01-01T00:00:00", "ns")
STEP = 10_000_000  # ns
FIBER = np.arange(400) * 0.1  # its slices state steps differing in the last place
THIRDS = get_coord(start=T0, step=Fraction(1, 300), shape=20_000)
MICROS = (T0 + np.arange(20) * np.timedelta64(STEP, "ns")).astype("M8[us]")


def _time(first, count=10, step=STEP):
    """Return a time coordinate starting some ns after T0."""
    first, step = np.timedelta64(first, "ns"), np.timedelta64(step, "ns")
    return get_coord(start=T0 + first, step=step, shape=count)


def _station(name, first=0, *args, time=None, dtype="float64", riders=None, **dims):
    """Return a patch of one station, with a dimension for each array given."""
    time = _time(first, *args) if time is None else time
    dims = {"seed_id": [f"XX.{name}..HHZ"], "time": time} | dims
    rng, shape = np.random.default_rng(ord(name)), [len(x) for x in dims.values()]
    data = rng.integers(1, 1000, shape).astype(dtype)
    beside = {"station": [name], "channel": ["HHZ"], "height": [float(ord(name))]}
    coords = dims | {x: ("seed_id", y) for x, y in beside.items()} | (riders or {})
    return dc.Patch(data=data, coords=coords, dims=tuple(dims))


def _outer(patches, **kwargs):
    """Return the patches' spool joined along seed_id, padded."""
    return dc.spool(patches).concatenate(seed_id=None, join="outer", **kwargs)


def _check(patch, sources, fill=np.nan):
    """Check each source's samples are at its labels, and the fill elsewhere."""
    assert patch.shape[0] == len(sources)
    for source in sources:
        block = patch.data[patch.get_array("seed_id") == source.get_array("seed_id")]
        held = np.ones(block.shape, dtype=bool)
        for axis, dim in enumerate(patch.dims[1:], 1):
            ours, theirs = patch.get_array(dim), source.get_array(dim)
            nearest = np.abs(ours[:, None] - theirs).argmin(axis=0)
            exact = ours.dtype.kind == "M"
            assert (np.array_equal if exact else np.allclose)(ours[nearest], theirs)
            shape = [-1 if x == axis else 1 for x in range(block.ndim)]
            held &= np.isin(np.arange(len(ours)), nearest).reshape(shape)
        assert np.array_equal(block[held], source.data.ravel())
        rest = block[~held]
        assert (np.isnan(rest) if np.isnan(fill) else rest == fill).all()


TWO = (("a", 0, FIBER[:50]), ("b", 4 * STEP, FIBER[7:90]), ("c", -STEP, FIBER[130:]))
CASES = {
    "one_rate": [_station("a"), _station("b", 90 * STEP, 20), _station("c", -2 * STEP)],
    "odd_step": [_station("a", 0, 50, 333), _station("b", 21 * 333, 5, 333)],
    "third_of_a_ns": [_station("a", time=THIRDS[:50]), _station("b", time=THIRDS[-5:])],
    "microseconds": [_station("a", time=MICROS), _station("b", time=MICROS[3:8])],
    "integers": [_station("a", dtype="int32"), _station("b", 3 * STEP, dtype="int32")],
    "two_dimensions": [_station(x, y, distance=z) for x, y, z in TWO],
    "float32_labels": [_station(x, distance=np.float32(z * 10.2)) for x, _, z in TWO],
}


class TestOuterJoin:
    """Patches on one grid, whatever their ranges, make one padded patch."""

    @pytest.mark.parametrize("case", CASES)
    @pytest.mark.parametrize("files", [False, True], ids=["memory", "files"])
    def test_samples_and_contents(self, case, files, tmp_path):
        """Each sample is at its label, and the contents say so without the data."""
        patches, fill = CASES[case], 0 if case == "integers" else np.nan
        spool, paths = dc.spool(patches), []
        if files:
            for num, patch in enumerate(patches):
                paths.append(tmp_path / f"{num}.h5")
                patch.io.write(paths[-1], "DASDAE")
            spool = dc.spool(tmp_path).update(progress=None)
        for path in paths:
            path.rename(path.with_suffix(".gone"))  # so nothing can be read
        assert len(spool.concatenate(seed_id=None)) == len(patches)
        joined = spool.concatenate(seed_id=None, join="outer", fill_value=fill)
        (row,) = joined.get_contents().to_dict("records")
        for path in paths:
            path.with_suffix(".gone").rename(path)
        (patch,) = joined
        _check(patch, patches, fill)
        assert patch.data.dtype == patches[0].data.dtype
        assert patch.attrs.data_id == joined[0].attrs.data_id
        for dim in patch.dims[1:]:
            coord = patch.get_coord(dim)
            assert coord.dtype == patches[0].get_coord(dim).dtype
            stated = [row[f"{dim}_{x}"] for x in ("min", "max", "step")]
            assert stated == [coord.min(), coord.max(), coord.step]

    def test_recipe(self):
        """Stations are selected, put on one grid, joined and unstacked."""
        patches = [_station("a", 1_000), _station("b", 7 * STEP), _station("c", 5)]
        window = (T0 + np.timedelta64(4 * STEP, "ns"), None)
        spool = dc.spool(patches).select(time=window).snap_coords("time", shared=True)
        (patch,) = spool.concatenate(seed_id=None, join="outer")
        _check(patch, list(spool))
        cube = patch.unstack(seed_id=("station", "channel"))
        assert cube.shape == (3, 1, 13)
        assert np.array_equal(cube.data[:, 0], patch.data, equal_nan=True)

    def test_select_and_chunk_after(self):
        """The joined patch is planned over by its padded range."""
        joined, tall = _outer(CASES["one_rate"], fill_value=0), (ord("b"), None)
        cut = joined.select(height=tall).chunk(time=0.05)
        expected = dc.spool([joined[0].select(height=tall)]).chunk(time=0.05)
        assert all(x.equals(y) for x, y in zip(cut, expected, strict=True))


class TestKeptApart:
    """What can't be padded is joined as it always was, or refused."""

    @pytest.mark.parametrize(
        "time",
        [
            _time(STEP // 2),
            _time(STEP, 10, 2 * STEP),
            _time(STEP)[::-1],
            get_coord(data=_time(0, 30).values[[0, 1, 4, 9]]),
            get_coord(data=_time(0).values[[0, 1, 5, 6]], step=_time(0).step),
        ],
        ids=["off_grid", "other_step", "descending", "no_step", "segments"],
    )
    def test_other_grids(self, time):
        """Coordinates which share no grid join only where they are equal."""
        near = [_station("a"), _station("b", STEP)]
        others = [_station("c", time=time), _station("d", time=time)]
        ours, theirs = _outer(near + others)
        _check(ours, near)
        _check(theirs, others)
        assert ours.shape[1] == 11  # the others' range plays no part

    def test_two_roundings_of_a_label(self):
        """Integers join where the labels differ in rounding only: nothing is filled."""
        fibers = zip("ab", (FIBER[3:13], get_coord(start=0.3, step=0.1, shape=10)))
        patches = [_station(x, distance=y, dtype="int32") for x, y in fibers]
        assert len(dc.spool(patches).concatenate(seed_id=None)) == 2
        (patch,) = _outer(patches)
        _check(patch, patches)
        assert patch.data.dtype == np.int32

    @pytest.mark.parametrize("label", ["other_units", "text", "time"])
    def test_left_apart_is_unchanged(self, label):
        """What the exact join keeps apart by its units or labels isn't padded."""
        others = {"other_units": get_coord(data=[1.0], units="s"), "time": [T0]}
        other = others.get(label, [label])
        fibers = [get_coord(data=[x], units="m") for x in (0.0, 1.0)]
        patches = [_station("a", x * STEP, distance=y) for x, y in enumerate(fibers)]
        patches.append(_station("a", 5 * STEP, distance=other, dtype="int32"))
        exact = dc.spool(patches).concatenate(distance=None)
        outer = dc.spool(patches).concatenate(distance=None, join="outer")
        assert [x.shape for x in outer] == [(1, 11, 2), (1, 10, 1)]
        assert outer[1].equals(exact[2], only_required_attrs=False)
        assert outer.get_contents()["data_size"][1] == 10

    def test_other_kinds(self):
        """Patches of another kind or fiber aren't padded for these."""
        fibers = [_station("c", distance=[0, 1, 7]), _station("d", distance=[0, 2, 7])]
        patches = [_station("a"), _station("b", STEP).update_attrs(tag="x"), *fibers]
        assert [x.shape for x in _outer(patches)] == [x.shape for x in patches]

    @pytest.mark.parametrize("empty", [{"time": (0, 0)}, {"seed_id": (0, 0)}], ids=str)
    def test_empty_patch(self, empty):
        """An empty patch adds no range, and stays as it is."""
        empty = _station("c", 90 * STEP).select(samples=True, **empty)
        joined = _outer([_station("a"), _station("b", STEP), empty])
        assert [x.shape for x in joined] == [(2, 11), empty.shape]

    def test_emptied_by_a_selection(self):
        """A patch which a selection empties is dropped, as by default."""
        patches = [_station("a"), _station("b", 0, 15), _station("c", 4 * STEP, 20)]
        cut = dc.spool(patches).select(time=(10, None), samples=True)
        (patch,) = cut.concatenate(seed_id=None, join="outer")
        _check(patch, [x.select(time=(10, None), samples=True) for x in patches[1:]])

    @pytest.mark.parametrize("dtype", ["float64", "int64"])
    def test_coordinate_along_a_dimension(self, dtype):
        """It raises at the call, by name, but only where padding is needed."""
        kwargs = {"dtype": dtype, "riders": {"heat": ("time", np.ones(10, dtype))}}
        patches = [_station(x, y, **kwargs) for x, y in zip("abc", (0, 0, STEP))]
        exact = dc.spool(patches[:2]).concatenate(seed_id=None)
        assert _outer(patches[:2]) == exact  # nor is NaN refused for integers
        with pytest.raises(CoordMergeError, match="heat"):
            _outer(patches, fill_value=0)
        assert len(_outer([x.drop_coords("heat") for x in patches], fill_value=0)) == 1

    def test_refused_arguments(self):
        """A fill the data can't hold, another join and a number of patches raise."""
        spool = dc.spool(CASES["integers"])
        with pytest.raises(ParameterError, match=r"fill_value=0.*cast"):
            spool.concatenate(seed_id=None, join="outer")
        with pytest.raises(ParameterError, match="join must be"):
            spool.concatenate(seed_id=None, join="inner")
        with pytest.raises(ParameterError, match="every patch in one"):
            spool.concatenate(seed_id=2, join="outer", fill_value=0)

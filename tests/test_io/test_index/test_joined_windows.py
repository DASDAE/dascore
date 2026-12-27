"""Tests that windows of one joined output put it together once."""

from __future__ import annotations

import gc
import pickle
import weakref

import numpy as np
import pytest

import dascore as dc
from dascore.io._index.planned import PlanResolver
from dascore.warnings import DASCoreWarning

SECONDS = np.array([0.5, 1.5, 1.2, 2.7, 2.5, 3.5, 0, 9])
WINDOWS = dc.to_datetime64(SECONDS).reshape(-1, 2)


def _parts(**last_coords):
    """Four seconds of two channels, each second a patch."""
    out = []
    for second in range(4):
        times = dc.to_datetime64(second + np.arange(10) / 10)
        coords = {"distance": np.arange(2.0), "time": times}
        coords["quality"] = ("distance", np.arange(2.0))
        if second == 3:
            coords.update(last_coords)
        data = np.arange(20.0).reshape(2, 10) + 100 * second
        out.append(dc.Patch(data, coords, ("distance", "time")))
    return out


@pytest.fixture()
def assembled(monkeypatch):
    """The outputs put together, as a list which grows."""
    made, assemble = [], PlanResolver._assemble

    def _assemble(self, row, members, **trim):
        if len(members) > 1:
            made.append(self.token)
        return assemble(self, row, members, **trim)

    monkeypatch.setattr(PlanResolver, "_assemble", _assemble)
    return made


@pytest.fixture(params=["memory", "files", "lazy"])
def spool(request, tmp_path):
    """The parts in memory, in files, or in files left unread."""
    if request.param == "memory":
        return dc.spool(_parts())
    for num, patch in enumerate(_parts()):
        patch.io.write(tmp_path / f"{num}.h5", "dasdae")
    out = dc.spool(tmp_path).update(progress=None)
    return out.set_backend("lazy") if request.param == "lazy" else out


class TestJoinedOnce:
    """The joined patch is kept for the windows which follow."""

    @pytest.mark.parametrize("method", ["chunk", "concatenate"])
    def test_same_as_apart(self, spool, method, assembled):
        """Each window is the one its own spool gives."""
        joined = getattr(spool, method)(time=None)
        together = list(joined.select(time=WINDOWS))
        # in memory it is kept from the second window on
        assert len(assembled) <= 2
        assert len({x._instance_id for x in together}) == len(WINDOWS)
        for window, patch in zip(WINDOWS, together):
            alone = getattr(spool, method)(time=None).select(time=tuple(window))[0]
            assert patch.attrs == alone.attrs and patch.coords == alone.coords
            assert np.array_equal(patch.load().data, alone.load().data)

    @pytest.mark.parametrize("spool", ["files", "lazy"], indirect=True)
    def test_files_taken_singly(self, spool, assembled):
        """Files are joined once for windows taken one at a time."""
        joined = spool.chunk(time=None)
        for window in WINDOWS:
            assert joined.select(time=tuple(window))[0].size
        assert len(assembled) == 1

    @pytest.mark.parametrize("spool", ["memory"], indirect=True)
    def test_memory_is_not_held(self, spool, assembled):
        """A joined copy of data in memory is not kept with the spool."""
        joined = spool.chunk(time=None)
        for window in WINDOWS:
            assert joined.select(time=tuple(window))[0].size
        assert len(assembled) == len(WINDOWS)

    def test_pickled_without(self, spool):
        """A pickled spool leaves the joined patch out and still loads."""
        joined, window = spool.chunk(time=None), tuple(WINDOWS[0])
        first = joined.select(time=window)[0]
        (plan,) = joined._catalog.resolver.plan_entries().values()
        assert "_unread" in vars(plan) or spool.backend is None
        assert "_unread" not in plan.__getstate__()
        again = pickle.loads(pickle.dumps(joined)).select(time=window)[0]
        assert again.load().equals(first.load())


class TestJoinedAnew:
    """The joined patch is not kept where the next one may differ."""

    def test_file_changed(self, tmp_path):
        """A file written again is read again."""
        parts = _parts()
        for num, patch in enumerate(parts):
            patch.io.write(tmp_path / f"{num}.h5", "dasdae")
        joined = dc.spool(tmp_path).update(progress=None).chunk(time=None)
        window = tuple(WINDOWS[1])
        old = joined.select(time=window)[0]
        (tmp_path / "1.h5").unlink()
        new = parts[1].update(data=np.full((2, 10), -1.0, dtype="float64"))
        new = new.update_attrs(history=["written again", "x" * 5000])
        new.io.write(tmp_path / "1.h5", "dasdae")
        out = joined.select(time=window)[0]
        assert out.shape == old.shape
        assert (out.select(time=(None, WINDOWS[1][0] + 500_000_000)).data == -1).all()

    def test_file_removed(self, tmp_path):
        """A file which is gone is missed, also outside the window."""
        for num, patch in enumerate(_parts()):
            patch.io.write(tmp_path / f"{num}.h5", "dasdae")
        joined = dc.spool(tmp_path).update(progress=None).chunk(time=None)
        assert joined.select(time=tuple(WINDOWS[0]))[0].size
        (tmp_path / "3.h5").unlink()
        with pytest.raises(FileNotFoundError):
            joined.select(time=tuple(WINDOWS[0]))[0]

    def test_each_window_warns(self):
        """Every window says what the conflict policy decided."""
        spool = dc.spool(_parts(quality=("distance", np.array([5.0, 6.0]))))
        joined = spool.chunk(time=None, conflict="drop")
        for window in WINDOWS[:2]:
            with pytest.warns(DASCoreWarning, match="coordinates differ"):
                joined.select(time=tuple(window))[0]
        with pytest.warns(DASCoreWarning, match="coordinates differ") as caught:
            assert len(list(joined.select(time=WINDOWS))) == len(WINDOWS)
        assert len(caught) == len(WINDOWS)

    def test_other_setting(self, tmp_path):
        """A setting changed in between applies to the next window."""
        for num, patch in enumerate(_parts()):
            patch.io.write(tmp_path / f"{num}.h5", "dasdae")
        joined = dc.spool(tmp_path).update(progress=None).chunk(time=None)
        window = tuple(WINDOWS[0])
        assert joined.select(time=window)[0].attrs.data_id
        with dc.config_context(patch_provenance="disabled"):
            apart = dc.spool(tmp_path).chunk(time=None).select(time=window)[0]
            assert joined.select(time=window)[0].attrs == apart.attrs

    @pytest.mark.parametrize("nested", [False, True])
    def test_histories_differ(self, nested):
        """Members processed differently are named for every window."""
        parts = _parts()
        parts[1] = parts[1].update_attrs(history=["filtered"])
        joined = dc.spool(parts).chunk(time=None)
        joined = joined.concatenate(time=None) if nested else joined
        with pytest.warns(UserWarning, match="histories differ") as caught:
            assert len(list(joined.select(time=WINDOWS))) == len(WINDOWS)
        assert len(caught) == len(WINDOWS)

    def test_file_beside_memory(self, tmp_path):
        """A file removed is missed where its neighbours are in memory."""
        first, *others = _parts()
        first.io.write(tmp_path / "0.h5", "dasdae")
        joined = (dc.spool(tmp_path / "0.h5") + dc.spool(others)).concatenate(time=None)
        patches = iter(joined.select(time=WINDOWS))
        assert next(patches).size and next(patches).size
        (tmp_path / "0.h5").unlink()
        with pytest.raises(FileNotFoundError):
            next(patches)

    def test_file_put_back(self, tmp_path):
        """What another file described is not used for the first one."""
        for num, patch in enumerate(_parts()):
            patch.io.write(tmp_path / f"{num}.h5", "dasdae")
        spool = dc.spool(tmp_path).update(progress=None).set_backend("lazy")
        joined, window = spool.concatenate(time=None), tuple(WINDOWS[0])
        right = joined.select(time=window)[0].load()
        stored, aside = tmp_path / "0.h5", tmp_path / "0.aside"
        stored.rename(aside)
        shifted = _parts()[0].update_coords(time_min=WINDOWS[3][0] - 200_000_000)
        # with another history joining would warn, and nothing be kept
        shifted = shifted.update_attrs(history=_parts()[0].attrs.history)
        shifted.io.write(stored, "dasdae")
        joined[0]
        stored.unlink()
        aside.rename(stored)
        assert joined.select(time=window)[0].load().equals(right)

    def test_union_holds_one(self):
        """Going on to another joined spool frees the one before."""
        spool = dc.spool(_parts()).concatenate(time=None)
        later = [x.update_coords(time_min="2020-01-01") for x in _parts()[:1]]
        later += [x.update_coords(time_min="2020-01-02") for x in _parts()[1:2]]
        both = spool + dc.spool(later).concatenate(time=None)
        whole = np.array(["1970-01-01", "1971-01-01"], "datetime64[ns]")
        after = np.array(["2019-12-31", "2020-01-03"], "datetime64[ns]")
        patches = iter(both.select(time=np.stack([whole, whole, after])))
        next(patches)
        array = weakref.ref(next(patches).data)
        next(patches)
        gc.collect()
        assert array() is None

"""Tests for PatchCatalog: the unified spool metadata engine."""

from __future__ import annotations

import fnmatch
import pickle
import re
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import dascore as dc
from dascore.io._index import PatchCatalog
from dascore.io._index.catalog import (
    _coord_from_envelope,
    _extremes_coord,
    _forget_what_a_trim_invalidates,
    _source_envelopes,
    resolve_against_root,
    resolve_texts_against_root,
)
from dascore.io._index.query import InvalidSpoolQueryError, glob_to_regex
from dascore.units import m
from dascore.utils._chunk_plan import _adjust_unit_segments
from dascore.utils.misc import _canonical_range, _CanonicalRange, sqlite_glob


@pytest.fixture(scope="class")
def patches():
    """Patches from the random example spool."""
    return tuple(dc.get_example_spool("random_das"))


@pytest.fixture()
def live_catalog(patches):
    """A catalog over live patches."""
    return PatchCatalog.from_patches(patches)


class TestResolveTextsAgainstRoot:
    """A column of stored paths resolves as each path does on its own."""

    @pytest.mark.parametrize("root", [Path("/data/index"), Path("."), Path("/")])
    def test_matches_one_at_a_time(self, root):
        """Relative paths join the root; absolute paths and URIs pass through."""
        paths = ["a.h5", "sub/b.h5", ".", "/abs/c.h5", "s3://bucket/d.h5"]
        out = resolve_texts_against_root(pd.Series(paths), root)
        assert out == [str(resolve_against_root(x, root)) for x in paths]
        # Windows before Python 3.13 takes "/abs/c.h5" as absolute, so it
        # passes through there rather than joining as pathlib joins it
        assert out[:3] == [str(root / x) for x in paths[:3]]


class TestLaziness:
    """Catalog construction does no metadata work."""

    def test_no_backend_until_needed(self, patches):
        """from_patches must not bootstrap a backend."""
        catalog = PatchCatalog.from_patches(patches)
        assert catalog._backend is None

    def test_len_serves_from_registry(self, live_catalog, patches):
        """Len (and patch access) never bootstrap a backend."""
        assert len(live_catalog) == len(patches)
        assert live_catalog.get_patch(0) is patches[0]
        assert live_catalog._backend is None

    def test_first_relation_op_bootstraps(self, live_catalog, patches):
        """Realizing the flat relation creates the backend and ingests."""
        df = live_catalog.to_df()
        assert len(df) == len(patches)
        assert live_catalog._backend is not None


class TestLiveRoundtrip:
    """Live patches come back identical."""

    def test_iteration_returns_same_patches(self, live_catalog, patches):
        """Iterated patches are the registered objects (construction order)."""
        out = list(live_catalog)
        assert len(out) == len(patches)
        starts = [p.get_coord("time").min() for p in out]
        assert starts == sorted(starts)
        assert {id(p) for p in out} == {id(p) for p in patches}

    def test_get_patch_by_index(self, live_catalog):
        """Integer access works."""
        patch = live_catalog.get_patch(0)
        assert isinstance(patch, dc.Patch)

    def test_add_more_patches(self, patches):
        """add() ingests additional live patches."""
        catalog = PatchCatalog.from_patches(patches[:1])
        assert len(catalog) == 1
        catalog.add(patches[1])
        assert len(catalog) == 2


class TestSelectComposition:
    """select composes lazily with eager validation."""

    def test_select_narrows(self, live_catalog, patches):
        """A time range select excludes non-overlapping patches."""
        t0 = patches[0].get_coord("time").min()
        t1 = patches[0].get_coord("time").max()
        view = live_catalog.select(time=(t0, t1))
        assert len(view) == 1

    def test_chained_selects_and(self, live_catalog, patches):
        """Chained selects AND together."""
        t0 = patches[0].get_coord("time").min()
        view = live_catalog.select(time=(t0, None)).select(
            time=(None, t0 + np.timedelta64(1, "s"))
        )
        assert len(view) == 1

    def test_two_stage_exact_trim(self, live_catalog, patches):
        """Coord range selects trim the loaded patch exactly."""
        t0 = patches[0].get_coord("time").min() + np.timedelta64(2, "s")
        view = live_catalog.select(time=(t0, None))
        patch = view.get_patch(0)
        assert patch.get_coord("time").min() >= t0

    def test_unknown_name_raises_at_select(self, live_catalog):
        """Validation is eager (#435)."""
        with pytest.raises(InvalidSpoolQueryError, match="neither an attribute"):
            live_catalog.select(bad_dim=(1, 2))

    def test_no_sql_at_select(self, live_catalog):
        """Selection composes without realizing the dataframe."""
        view = live_catalog.select(distance=(0, 10))
        assert view._df_cache.get(view._revision.value) is None

    def test_views_cannot_mutate(self, live_catalog, patches):
        """Mutation only on the root."""
        view = live_catalog.select(distance=(0, 10))
        with pytest.raises(InvalidSpoolQueryError, match="root catalog"):
            view.add(patches[0])


class TestResidualSelects:
    """samples/relative are patch-local (two-stage)."""

    def test_samples_never_excludes(self, live_catalog, patches):
        """samples=True keeps every patch, trims on load (#447)."""
        view = live_catalog.select(distance=(0, 10), samples=True)
        assert len(view) == len(patches)
        patch = view.get_patch(0)
        # patch-level samples semantics are authoritative (0..9)
        assert len(patch.get_coord("distance")) == 10

    def test_samples_unknown_coord_raises(self, live_catalog):
        """Samples selections validate coord names."""
        with pytest.raises(InvalidSpoolQueryError, match="neither an attribute"):
            live_catalog.select(wavelength=(0, 10), samples=True)

    def test_samples_attr_raises(self, live_catalog):
        """Samples selections reject attribute names."""
        with pytest.raises(InvalidSpoolQueryError, match="coordinate-only"):
            live_catalog.select(tag="test", samples=True)

    def test_relative_select(self, live_catalog, patches):
        """Relative bounds resolve independently against every patch."""
        selection = (0, 2)
        view = live_catalog.select(time=selection, relative=True)
        assert len(view) == len(patches)
        for source, selected in zip(patches, view, strict=True):
            expected = source.select(time=selection, relative=True)
            assert selected.equals(expected)

    def test_relative_requires_coordinate_presence(self, patches):
        """Relative bounds remain local but exclude patches without the coord."""
        patch = patches[0]
        without_time = patch.select(time=0, samples=True).squeeze()
        catalog = PatchCatalog.from_patches((patch, without_time))
        view = catalog.select(time=(0, 1), relative=True)
        assert len(view) == 1
        assert view.get_patch(0).dims == patch.dims


class TestRelativeTimeCoords:
    """Patches whose time axis is an offset rather than a date (#798)."""

    @pytest.fixture()
    def relative_time_catalog(self, patches):
        """A catalog over patches with a timedelta64 time coordinate."""
        out = []
        for patch in patches:
            coord = patch.get_coord("time")
            out.append(patch.update_coords(time=coord.values - coord.min()))
        return PatchCatalog.from_patches(tuple(out))

    def test_select_then_load(self, relative_time_catalog):
        """A selected relative range loads, trimmed to the requested bounds."""
        start, stop = np.timedelta64(1, "s"), np.timedelta64(3, "s")
        view = relative_time_catalog.select(time=(start, stop))
        assert len(view)
        coord = view.get_patch(0).get_coord("time")
        assert coord.min() >= start
        assert coord.max() <= stop

    def test_select_open_ended(self, relative_time_catalog):
        """One-sided relative ranges load as well."""
        stop = np.timedelta64(2, "s")
        coord = relative_time_catalog.select(time=(None, stop)).get_patch(0)
        assert coord.get_coord("time").max() <= stop

    @pytest.mark.parametrize(
        "bounds",
        [
            (np.timedelta64(1, "s"), np.timedelta64(3, "s")),
            (np.datetime64("2020-01-01"), np.datetime64("2020-01-02")),
            (None, np.timedelta64(3, "s")),
        ],
    )
    def test_time_ranges_are_not_canonical(self, bounds):
        """Time bounds keep their native form for the residual select."""
        assert _canonical_range(bounds) is None

    def test_bare_numeric_ranges_never_canonicalize(self):
        """A bare range means native units and stays its own residual."""
        assert _canonical_range((1, 10)) is None


class TestDirectoryCatalog:
    """Directory-backed catalogs share machinery with live ones."""

    @pytest.fixture(scope="class")
    def spool_dir(self, tmp_path_factory):
        """A directory of example files."""
        spool = dc.get_example_spool("random_das")
        return dc.examples.spool_to_directory(
            spool, path=tmp_path_factory.mktemp("catalog_dir")
        )

    def test_roundtrip(self, spool_dir):
        """Directory catalog serves the same patches."""
        catalog = PatchCatalog.from_directory(spool_dir).update(progress=None)
        patches = list(catalog)
        assert len(patches) == 3
        assert all(isinstance(p, dc.Patch) for p in patches)
        catalog.close()

    def test_select_and_trim(self, spool_dir):
        """Two-stage select works through files too."""
        catalog = PatchCatalog.from_directory(spool_dir).update(progress=None)
        df = catalog.to_df()
        t0 = df["time_min"].min().to_datetime64() + np.timedelta64(2, "s")
        view = catalog.select(time=(t0, None))
        patch = view.get_patch(0)
        assert patch.get_coord("time").min() >= t0
        catalog.close()


class TestCatalogEdges:
    """Remaining branches: errors, passthroughs, offsets."""

    def test_relative_on_unknown_coord_raises(self, live_catalog):
        """Relative select against an absent coord errors clearly."""
        with pytest.raises(InvalidSpoolQueryError, match="neither an attribute"):
            live_catalog.select(wavelength=(1, -1), relative=True)

    def test_relative_requires_range(self, live_catalog):
        """Relative selects take (start, stop) tuples only."""
        with pytest.raises(InvalidSpoolQueryError, match="range selectors"):
            live_catalog.select(time=5, relative=True)

    def test_add_on_file_catalog_not_implemented(self, tmp_path, patches):
        """add() is memory-only for now."""
        path = dc.examples.spool_to_directory(
            dc.spool(list(patches)), path=tmp_path / "d"
        )
        catalog = PatchCatalog.from_directory(path).update(progress=None)
        with pytest.raises(NotImplementedError, match="in-memory"):
            catalog.add(patches[0])
        catalog.close()

    def test_remove(self, patches):
        """remove() drops sources by identity."""
        catalog = PatchCatalog.from_patches(patches)
        target = catalog.sources()["source_path"].iloc[0]
        catalog.remove([target])
        assert len(catalog) == len(patches) - 1


class TestCount:
    """len(catalog) counts in SQL and agrees with the realized relation."""

    @pytest.fixture()
    def diverse_catalog(self):
        """A catalog with heterogeneous attrs and coords."""
        return PatchCatalog.from_patches(list(dc.get_example_spool("diverse_das")))

    def _selections(self, catalog):
        """Views spanning attr, coord range, regex, and chained forms."""
        df = catalog.to_df()
        t0 = df["time_min"].min()
        window = (t0, t0 + dc.to_timedelta64(1))
        return [
            catalog,
            catalog.select(tag="random"),
            catalog.select(time=window),
            catalog.select(distance=(0, 50)),
            catalog.select(tag=re.compile("rand.*")),  # regex residual path
            catalog.select(tag="random").select(time=window),
        ]

    def test_count_matches_realization(self, diverse_catalog):
        """Every view's len equals len(to_df()) (fresh, uncached)."""
        for view in self._selections(diverse_catalog):
            # a fresh view has no cached relation, so len() counts in SQL
            expected = len(view.to_df())
            fresh = view._view(view._queries, view._residuals)
            assert len(fresh) == expected

    def test_len_does_not_realize(self, diverse_catalog, monkeypatch):
        """A cold len() must not pivot coordinates or fetch the relation."""
        catalog = diverse_catalog.select(acquisition_key="DAS2.*")
        fresh = catalog._view(catalog._queries, catalog._residuals)

        def _boom(self):
            raise AssertionError("flat relation realized during len()")

        monkeypatch.setattr(type(fresh), "to_df", _boom)
        assert isinstance(len(fresh), int)

    def test_introspection(self, live_catalog):
        """Names, sources, and metadata pass through."""
        assert "time" in live_catalog.coord_names()
        assert "tag" in live_catalog.attr_names()
        assert len(live_catalog.sources()) == 3
        assert live_catalog.get_metadata()["what_is_this"] == "dascore_spool_index"
        live_catalog.close()

    def test_open_relative_bound(self, live_catalog):
        """Ellipsis/None bounds stay open through relative resolution."""
        view = live_catalog.select(time=(1, None), relative=True)
        assert len(view) >= 1

    def test_numeric_relative_offset(self, live_catalog):
        """Relative selects work on numeric coords too."""
        view = live_catalog.select(distance=(5, -5), relative=True)
        patch = view.get_patch(0)
        assert patch.get_coord("distance").min() >= 5


class TestCanonicalRange:
    """Value semantics of the deferred per-bound canonical range."""

    def test_eq_and_hash(self):
        """Equal bounds compare and hash equal; other types don't."""
        units = ("m", "m")
        given = (1 * m, 2 * m)
        r1 = _CanonicalRange((1.0, 2.0), units, given)
        r2 = _CanonicalRange((1.0, 2.0), units, given)
        assert r1 == r2
        assert hash(r1) == hash(r2)
        assert r1 != _CanonicalRange((1.0, 3.0), units, (1 * m, 3 * m))
        bare = _CanonicalRange((1.0, 2.0), ("m", None), (1 * m, 2.0))
        assert r1 != bare
        assert r1 != (1.0, 2.0)  # non-CanonicalRange comparand


class TestAdjustUnitSegments:
    """Defensive branches of the per-unit envelope adjustment."""

    def test_empty_frame_passes_through(self):
        """An empty frame has nothing to adjust."""
        canonical = _canonical_range((1 * m, 2 * m))
        df = pd.DataFrame(columns=["x_min", "x_max", "x_step"])
        assert _adjust_unit_segments(df, "x", canonical).empty

    def test_frame_without_units_column_uses_magnitudes(self):
        """A frame recording no units takes the SI magnitudes bare."""
        canonical = _canonical_range((1 * m, 2 * m))
        df = pd.DataFrame({"x_min": [0.0], "x_max": [5.0], "x_step": [1.0]})
        out = _adjust_unit_segments(df, "x", canonical)
        assert float(out["x_min"].iloc[0]) == 1.0
        assert float(out["x_max"].iloc[0]) == 2.0


class TestSourceEnvelopes:
    """What a view keeps of a coordinate before its selections trim it."""

    @pytest.fixture()
    def rows(self):
        """Three rows spanning 0-10, 5-15 and 20-30 on `time`."""
        return pd.DataFrame(
            {
                "time_min": [0.0, 5.0, 20.0],
                "time_max": [10.0, 15.0, 30.0],
                "time_step": [1.0, 1.0, 1.0],
            }
        )

    def test_a_hintable_selection_keeps_its_envelope(self, rows):
        """The bounds go to the reader, so the row must say what it had."""
        out = _source_envelopes(rows, (({"time": (2.0, None)}, False, False),))
        assert set(out) == {"_time_source_envelope"}
        assert out["_time_source_envelope"].iloc[0] == {
            "time_min": 0.0,
            "time_max": 10.0,
            "time_step": 1.0,
        }

    def test_a_selection_the_reader_cannot_take_keeps_nothing(self, rows):
        """It cuts on the patch, which records it without any help."""
        residual = ({"time": _canonical_range((1 * m, 2 * m))}, False, False)
        assert _source_envelopes(rows, (residual,)) == {}

    def test_a_relative_selection_keeps_the_source_grid(self, rows):
        """Its samples sit on the source's grid, which planning counts from."""
        residual = ({"time": (1.0, None)}, False, True)
        out = _source_envelopes(rows, (residual,))
        assert out["_time_source_envelope"].iloc[0]["time_min"] == 0.0

    def test_a_lone_sample_range_keeps_its_envelope(self, rows):
        """It counts from the source, which the envelope restates as values."""
        out = _source_envelopes(rows, (({"time": (0, 5)}, True, False),))
        assert set(out) == {"_time_source_envelope"}

    def test_one_such_selection_bars_the_whole_coordinate(self, rows):
        """What it left behind is not something the envelopes state."""
        residuals = (
            ({"time": (2.0, None)}, False, False),
            ({"time": (0, 5)}, True, False),
        )
        assert _source_envelopes(rows, residuals) == {}

    def test_an_associated_coordinate_bars_them_all(self, rows):
        """Selecting one trims the other, which the envelopes do not state."""
        rows = rows.assign(dims="time", depth_min=0.0, depth_max=8.0, depth_step=1.0)
        residuals = (
            ({"time": (2.0, None)}, False, False),
            ({"depth": (1.0, None)}, False, False),
        )
        assert _source_envelopes(rows, residuals) == {}

    def test_a_coordinate_the_frame_lacks_keeps_nothing(self, rows):
        """No envelope columns, nothing to keep."""
        assert _source_envelopes(rows, (({"depth": (1.0, 2.0)}, False, False),)) == {}


class TestCoordFromEnvelope:
    """Rebuilding the coordinate a kept envelope describes."""

    def test_an_even_envelope_rebuilds(self):
        """Three numbers are a range, and its samples are what select sees."""
        coord = _coord_from_envelope(
            {"time_min": 0.0, "time_max": 9.0, "time_step": 1.0}, "time"
        )
        assert len(coord) == 10
        assert coord.min() == 0.0 and coord.max() == 9.0

    @pytest.mark.parametrize(
        "envelope",
        [
            {"x_min": 0.0, "x_max": 9.0, "x_step": np.nan},  # uneven
            {"x_min": 0.0, "x_max": 9.0, "x_step": 0.0},  # no spacing
            {"x_min": np.nan, "x_max": 9.0, "x_step": 1.0},  # no start
            None,  # nothing kept
        ],
    )
    def test_an_envelope_which_describes_no_samples(self, envelope):
        """Nothing can be replayed on it, so the patch answers instead."""
        assert _coord_from_envelope(envelope, "x") is None

    def test_the_stored_precision_is_used(self):
        """A float32 coordinate rounds a bound differently than float64 does."""
        envelope = {"x_min": 538.14794921875, "x_max": 1000.0, "x_step": 3.3}
        wide = _coord_from_envelope(envelope, "x")
        narrow = _coord_from_envelope({**envelope, "_x_coord_dtype": "float32"}, "x")
        assert wide.dtype == np.dtype("float64")
        assert narrow.dtype == np.dtype("float32")


class TestExtremesCoord:
    """The two-sample stand-in for a coordinate whose samples are unknown."""

    def test_the_extremes_are_the_coordinate(self):
        """One selection cuts it exactly when it excludes one of them."""
        coord = _extremes_coord({"x_min": 0.0, "x_max": 9.0})
        assert len(coord) == 2
        assert coord.select((2.0, None))[0].shape[0] == 1
        assert coord.select((-1.0, None))[0].shape[0] == 2

    @pytest.mark.parametrize(
        "low,high,kind",
        [
            (pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-02"), np.datetime64),
            (pd.Timedelta("1s"), pd.Timedelta("2s"), np.timedelta64),
        ],
    )
    def test_pandas_scalars_become_numpy_ones(self, low, high, kind):
        """A frame hands temporal values back as pandas scalars, not numpy ones."""
        coord = _extremes_coord({"t_min": low, "t_max": high})
        assert np.issubdtype(coord.dtype, kind)

    @pytest.mark.parametrize(
        "envelope",
        [
            {"x_min": np.nan, "x_max": 9.0},  # no smallest value
            {"x_min": 5.0, "x_max": 5.0},  # one value is no interval
            None,  # nothing kept
        ],
    )
    def test_an_envelope_naming_no_interval(self, envelope):
        """Nothing to select on, so the patch answers instead."""
        assert _extremes_coord(envelope) is None

    def test_units_ride_along_here_too(self):
        """A bound bearing units is compared against a coordinate with them."""
        assert _extremes_coord({"x_min": 0.0, "x_max": 9.0}, "m").units is not None


class TestCoordFromEnvelopeUnits:
    """Units on a rebuilt range."""

    def test_units_ride_along(self):
        """A bound bearing units is compared against a coordinate with them."""
        envelope = {"x_min": 0.0, "x_max": 9.0, "x_step": 1.0}
        assert _coord_from_envelope(envelope, "x", "m").units is not None
        assert _coord_from_envelope(envelope, "x", "").units is None


class TestForgetTrimmedSizes:
    """Which rows keep the sample count the index stored for them."""

    @pytest.fixture()
    def sized(self):
        """Two rows carrying a stored size, neither of them trimmed."""
        return pd.DataFrame({"_data_size": [10, 20], "_modified": [False, False]})

    def test_frame_without_sizes_passes_through(self):
        """A relation which states no size has none to forget."""
        df = pd.DataFrame({"time_min": [0.0]})
        assert _forget_what_a_trim_invalidates(df, ()).equals(df)

    def test_frame_without_modified_passes_through(self):
        """Nothing marks a trim, so nothing is forgotten."""
        df = pd.DataFrame({"_data_size": [10]})
        assert _forget_what_a_trim_invalidates(df, ()).equals(df)

    def test_untrimmed_rows_keep_their_size(self, sized):
        """A selection which cuts no row leaves every size alone."""
        assert _forget_what_a_trim_invalidates(sized, ()).equals(sized)

    def test_trimmed_row_forgets_its_size(self, sized):
        """The row a selection cut no longer states a count."""
        df = sized.assign(_modified=[False, True])
        out = _forget_what_a_trim_invalidates(df, ())
        assert out["_data_size"].tolist() == [10, pd.NA]

    def test_selector_off_the_envelopes_forgets_every_size(self, sized):
        """A selector `adjust_segments` never saw marks no row, so all go."""
        residuals = ((({"time": [1, 2, 3]}), False, False),)
        out = _forget_what_a_trim_invalidates(sized, residuals)
        assert out["_data_size"].isnull().all()

    def test_unit_bearing_range_rides_the_envelopes(self, sized):
        """A canonical range is folded in, so `_modified` still decides."""
        residuals = (({"distance": _canonical_range((1 * m, 2 * m))}, False, False),)
        assert _forget_what_a_trim_invalidates(sized, residuals).equals(sized)


class TestViewSerialization:
    """Views serialize only the live entries their rows reference."""

    def test_view_pickles_membership_only(self):
        """A one-patch view of an N-patch live spool ships one patch."""
        base = dc.get_example_patch()
        patches = [
            base.update_attrs(tag=str(i)).new(
                data=np.random.default_rng(i).random(base.shape)
            )
            for i in range(5)
        ]
        spool = dc.spool(patches)
        view = spool.select(tag="0")
        assert len(view) == 1
        payload = pickle.dumps(view)
        baseline = pickle.dumps(dc.spool([patches[0]]))
        assert len(payload) < 2 * len(baseline)
        # the round trip serves the right patch
        loaded = pickle.loads(payload)
        assert len(loaded) == 1 and loaded[0] == patches[0]
        # and the root spool still holds every patch
        assert [x.attrs.tag for x in spool] == [str(i) for i in range(5)]


class TestCatalogConcurrency:
    """Catalog caches must stay coherent under concurrent readers."""

    @pytest.mark.concurrency
    def test_concurrent_realization(self, live_catalog, patches, run_in_threads):
        """Racing first realizations build one backend and one relation."""
        results = run_in_threads(lambda _: len(live_catalog.to_df()))
        assert set(results) == {len(patches)}
        # one cached relation, not one per thread
        assert live_catalog.to_df() is live_catalog.to_df()

    @pytest.mark.concurrency
    def test_concurrent_reads(self, live_catalog, patches, run_in_threads):
        """Mixed len/patch access from several threads agrees."""

        def read(index):
            """Read the catalog a few different ways."""
            return (len(live_catalog), live_catalog.get_patch(index).shape)

        results = run_in_threads(read, len(patches))
        assert {x[0] for x in results} == {len(patches)}
        assert [x[1] for x in results] == [x.shape for x in patches]

    def test_pickled_revision_gets_new_lock(self, live_catalog):
        """Unpickling a catalog installs a fresh revision lock."""
        rebuilt = pickle.loads(pickle.dumps(live_catalog))
        assert rebuilt._revision.lock is not live_catalog._revision.lock
        assert len(rebuilt) == len(live_catalog)


class TestSelectingWithinAMembership:
    """A view whose membership is fixed still applies later predicates."""

    def test_select_after_a_window(self):
        """
        A window says which rows are present, not that they all match.

        The membership was already the answer to the predicates composed
        before it, so returning it unfiltered would ignore every one
        composed after.
        """
        spool = dc.get_example_spool("diverse_das")
        window = spool[2:8]
        tags = window.get_contents()["tag"].tolist()
        for tag in set(tags):
            expected = sum(x == tag for x in tags)
            assert len(window.select(tag=tag)) == expected

    def test_window_after_a_window(self):
        """Windowing a windowed selection narrows rather than empties."""
        spool = dc.get_example_spool("diverse_das")
        assert len(spool[2:8].select(tag="big_gaps")[0:1]) == 1

    def test_membership_order_survives_a_predicate(self):
        """
        An integer array arranges the rows, and a predicate filters it.

        The arrangement is the presentation order, so re-deriving the
        order from SQL would quietly undo it.
        """
        spool = dc.get_example_spool("diverse_das")
        picked = spool[np.array([3, 1, 0])]
        before = picked.get_contents()
        assert not before["time_min"].is_monotonic_increasing
        assert picked.select(tag="*").get_contents().equals(before)


class TestGlobTranslation:
    """The in-memory glob has to mean what the index's GLOB means."""

    def test_agrees_with_sqlite(self):
        """
        SQLite decides what a glob means, since it is what answers one.

        It reads each pattern as `sqlite_glob` spells it, as the index's
        queries do.

        The patterns loop inside one test rather than parametrizing it:
        each is a fifth of a millisecond, and the assertion already names
        the pattern and value which disagreed.
        """
        patterns = ["a*", "a?c", "*", "?", "v[^x]*", "v[!x]*", "[abc]d", "[]]x"]
        patterns += ["a[b-d]e", "[^]]a", "x\\y*", "no_meta", "a[", "[]", "[z-a]"]
        patterns += ["[!]a", "[!]]a", "[!^]a", "[!a-c]*", "[a[!]*", "[!a", "[^!]*"]
        patterns += ["[^z-a]", "[]-a]", "[^]-a]", "[]a]"]
        values = ["abc", "a1c", "vax", "vxx", "ad", "]x", "ace", "", "a", "a["]
        values += ["x\\yz", "!a", "^a", "]a", "no_meta", "[]", "-", "]", "_"]
        with sqlite3.connect(":memory:") as connection:
            for pattern in patterns:
                regex = glob_to_regex(pattern)
                for value in values:
                    expected = connection.execute(
                        "SELECT ? GLOB ?", (value, sqlite_glob(pattern))
                    ).fetchone()[0]
                    assert bool(expected) == bool(regex.match(value)), (pattern, value)

    def test_both_negations(self):
        """`[!...]` and `[^...]` are one class, which fnmatch agrees on."""
        values = ["AB01", "AB02", "AB0!", "AB0]", "AB0^", "AB0[", "AB0-"]
        for body in ("1", "]", "]1", "12", "0-1", "^", "1!", "[", "!"):
            bang, caret = (glob_to_regex(f"AB0[{x}{body}]") for x in "!^")
            for value in values:
                expected = fnmatch.fnmatchcase(value, f"AB0[!{body}]")
                assert bool(bang.match(value)) == expected, (body, value)
                assert bool(caret.match(value)) == expected, (body, value)
        # with nothing to negate, or inside a class, it is a member
        assert glob_to_regex("a[!]").match("a!")
        assert glob_to_regex("[a[!]b").match("!b")

    def test_a_reversed_range_matches_its_low_endpoint(self):
        """
        A reversed range is not simply nothing.

        SQLite tests a range's low endpoint as a member before testing
        the range itself, so `[b-a]` matches `b` and nothing else.
        """
        pattern = glob_to_regex("[b-a]")
        assert pattern.match("b")
        assert pattern.match("a") is None
        assert pattern.match("-") is None

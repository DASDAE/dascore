"""
Selector-spec behavior of Spool.select (all spool types).

These encode the hard-break semantics adopted for 0.2: unknown names
raise (#435), samples selections are patch-local (#447), relative ranges
resolve against each patch (#362), and _attrs/_coords disambiguate
explicitly.
"""

from __future__ import annotations

import datetime
import pickle
from unittest import mock

import numpy as np
import pandas as pd
import pytest

import dascore as dc
from dascore.exceptions import (
    InvalidSpoolQueryError,
    ParameterError,
    UnitError,
)
from dascore.io._index.catalog import PatchCatalog
from dascore.io._index.planned import PlanResolver
from dascore.units import get_quantity, get_unit, m, percent, s
from dascore.utils.downloader import fetch
from dascore.utils.misc import suppress_warnings
from dascore.warnings import DASCoreWarning

ONE_SECOND = np.timedelta64(1, "s")


@pytest.fixture(
    scope="module",
    params=("memory", "directory", "memory_derived", "directory_derived"),
)
def spool(request, tmp_path_factory):
    """
    The same patches served by each spool type and catalog state.

    The ``*_derived`` params run every spec test over a derived
    (plan-backed) catalog via a content-preserving concatenate — the
    parity net proving one selector engine serves identity and
    restructured spools alike. That they are plan-backed shows only in the
    catalog's resolver, which nothing public names, so it is checked there
    (rule E): a derived spool's history would not tell a plan from an eager
    concatenation, and checking it reads every output.
    """
    # Use 8,000 samples over 8 seconds to keep time windows narrower than a patch.
    # Distance must exceed the 10-sample selection to make that trim meaningful.
    base = dc.get_example_spool(
        "random_das", shape=(40, 200), time_step=dc.to_timedelta64(0.04)
    )
    if request.param.startswith("memory"):
        out = dc.spool(list(base))
    else:
        path = dc.examples.spool_to_directory(
            base, path=tmp_path_factory.mktemp("select_spec")
        )
        out = dc.spool(path).update(progress=None)
    if request.param.endswith("_derived"):
        out = out.concatenate(time=1)
        assert isinstance(out._catalog.resolver, PlanResolver)
    return out


def _slow(value):
    """A parameter whose tests the WebAssembly suite leaves out."""
    return pytest.param(value, marks=pytest.mark.wasm_skip)


def _assert_as_loaded(selected, method, kwargs):
    """The plan's outputs are those of the same plan over the loaded patches."""
    got = list(getattr(selected, method)(**kwargs))
    expected = list(getattr(dc.spool(list(selected)), method)(**kwargs))
    assert len(got) == len(expected)
    assert all(x.equals(y) for x, y in zip(got, expected, strict=True))


class TestUnknownNames:
    """Unknown selector names raise eagerly (#435)."""

    def test_unknown_kwarg_raises(self, spool):
        """A name that is neither attr nor coord errors."""
        with pytest.raises(InvalidSpoolQueryError, match="neither an attribute"):
            spool.select(bad_dimension=(1, 2))

    def test_unknown_attr_namespace_raises(self, spool):
        """_attrs validates against attributes only."""
        with pytest.raises(InvalidSpoolQueryError, match="not an attribute"):
            spool.select(_attrs={"time": (None, None)})

    def test_unknown_coord_namespace_raises(self, spool):
        """_coords validates against coordinates only."""
        with pytest.raises(InvalidSpoolQueryError, match="not a coordinate"):
            spool.select(_coords={"tag": "random"})

    def test_double_specification_raises(self, spool):
        """A name can't be bare and namespaced at once."""
        with pytest.raises(InvalidSpoolQueryError, match="both"):
            spool.select(tag="random", _attrs={"tag": "random"})


class TestNamespaces:
    """Explicit namespaces select as their bare equivalents."""

    def test_attr_namespace(self, spool):
        """_attrs behaves like the bare attr kwarg."""
        assert len(spool.select(_attrs={"tag": "random"})) == len(spool)

    def test_coord_namespace(self, spool):
        """_coords behaves like the bare coord kwarg."""
        df = spool.get_contents()
        t0 = df["time_min"].min()
        out = spool.select(_coords={"time": (t0, t0 + np.timedelta64(2, "s"))})
        assert len(out) == 1


class TestCatalogPushdown:
    """Public spool selection composes a lazy SQLite query."""

    def test_coord_predicate_reaches_backend(self, spool, monkeypatch):
        """
        Selection does not query all rows before applying its predicate.

        A performance guard (rule C): the queries the catalog's backend runs
        are not public, so its backend is watched.
        """
        catalog = spool._catalog
        backend = catalog.backend
        calls = []
        original = backend.query

        def wrapped(query=None, **kwargs):
            calls.append(query)
            return original(query, **kwargs)

        monkeypatch.setattr(backend, "query", wrapped)
        selected = spool.select(time=("2020-01-03", "2020-01-04"))
        assert calls == []
        # realizing the relation (get_contents) runs the composed query;
        # len() alone counts in SQL and never fetches rows.
        selected.get_contents()
        queries = calls[0]
        assert isinstance(queries, list)
        assert queries[0].coords["time"] == ("2020-01-03", "2020-01-04")


class TestLazySelection:
    """Selection construction never realizes the flat relation (review P1).

    Cold spools must compose the selected view without an unfiltered
    backend query; realization happens on first content access. The
    module-scoped ``spool`` fixture is warm by then, so these tests
    build their own fresh spools.
    """

    @pytest.fixture()
    def forbid_realization(self, monkeypatch):
        """Return a callable that makes flat realization fail loudly."""

        def _boom(self):
            msg = "flat relation realized during selection construction"
            raise AssertionError(msg)

        def _arm():
            monkeypatch.setattr(PatchCatalog, "to_df", _boom)

        return _arm

    def test_cold_directory_select(self, tmp_path_factory, forbid_realization):
        """
        A cold directory spool selects without touching the relation.

        A performance guard (rule C): nothing public tells whether a
        selection stayed a lazy view, so the catalog is asked.
        """
        path = dc.examples.spool_to_directory(
            dc.get_example_spool("random_das"),
            path=tmp_path_factory.mktemp("lazy_select_dir"),
        )
        dc.spool(path).update(progress=None)  # build the index
        fresh = dc.spool(path)
        forbid_realization()
        selected = fresh.select(time=("2020-01-03", "2020-01-04"))
        assert selected._catalog.is_view

    def test_cold_memory_select(self, forbid_realization):
        """
        A fresh patch-list spool selects via the catalog, lazily.

        A performance guard (rule C): nothing public tells whether a
        selection stayed a lazy view, so the catalog is asked.
        """
        patches = list(dc.get_example_spool("random_das"))
        forbid_realization()
        fresh = dc.spool(patches)
        selected = fresh.select(tag="random")
        assert selected._catalog.is_view

    def test_cold_relative_select(self, forbid_realization):
        """
        Relative selection defers each patch-local coordinate envelope.

        A performance guard (rule C): nothing public tells whether a
        selection stayed a lazy view, so the catalog is asked.
        """
        patches = list(dc.get_example_spool("random_das"))
        fresh = dc.spool(patches)
        forbid_realization()
        selected = fresh.select(time=(0, 2), relative=True)
        assert selected._catalog.is_view


class TestSamples:
    """samples=True never excludes patches; trims on load (#447)."""

    @pytest.mark.parametrize("stepped_distance", (False, True))
    @pytest.mark.parametrize("window", ((1, 5), (None, 5)))
    def test_stepless_envelope(self, stepped_distance, window):
        """Unknown steps preserve envelopes and sample selections load (#1249)."""
        time = np.array([0, 1, 3, 4, 6, 7, 9, 10], dtype=float)
        distance = np.arange(4) if stepped_distance else [0.0, 1.5, 2.25, 4.0]
        patch = dc.Patch(
            data=np.zeros((8, 4)),
            coords={"time": time, "distance": distance},
            dims=("time", "distance"),
        )
        selected = dc.spool([patch]).select(time=window, samples=True)
        row = selected.get_contents().iloc[0]
        assert row["time_min"] == time.min()
        assert row["time_max"] == time.max()
        assert selected[0].equals(patch.select(time=window, samples=True))
        # the envelope keeps its dtype, so the selection still chunks
        assert selected.get_contents()["time_min"].dtype == np.float64
        assert len(selected.chunk(time=None)) == 1

    def test_descending_open_window(self):
        """An open-ended window on a descending grid keeps its samples."""
        time = dc.get_coord(start=7.0, step=-1.0, shape=(8,))
        patch = dc.Patch(data=np.arange(8.0), coords={"time": time}, dims=("time",))
        selected = dc.spool([patch]).select(time=(6, None), samples=True)
        expected = patch.select(time=(6, None), samples=True)
        assert (
            selected.get_contents()["time_min"].iloc[0]
            == expected.get_coord("time").min()
        )
        assert selected.chunk(time=None)[0].equals(expected)

    def test_length_preserved(self, spool):
        """The spool keeps every patch, and the window is a real trim."""
        out = spool.select(distance=(0, 10), samples=True)
        assert len(out) == len(spool)
        assert len(spool[0].get_coord("distance")) > 10

    def test_patch_trimmed_on_load(self, spool):
        """Loaded patches carry the sample trim."""
        out = spool.select(distance=(0, 10), samples=True)
        patch = out[0]
        assert len(patch.get_coord("distance")) == 10

    def test_survives_chunk(self, spool):
        """Post-selects propagate through derived spools."""
        out = spool.select(distance=(0, 10), samples=True).chunk(time=None)
        patch = out[0]
        assert len(patch.get_coord("distance")) == 10

    def test_non_coord_raises(self, spool):
        """Samples selections must name coordinates."""
        with pytest.raises(InvalidSpoolQueryError, match="coordinate-only"):
            spool.select(tag="random", samples=True)

    def test_samples_on_materialized_spool(self, spool):
        """Samples select works after chunk (the dataframe select path)."""
        materialized = spool.chunk(time=None)
        out = materialized.select(distance=(0, 10), samples=True)
        assert len(out) == len(materialized)
        assert len(out[0].get_coord("distance")) == 10

    def test_non_coord_on_materialized_raises(self, spool):
        """The coordinate-only rule also holds on the dataframe path."""
        materialized = spool.chunk(time=None)
        with pytest.raises(InvalidSpoolQueryError, match="coordinate-only"):
            materialized.select(tag="random", samples=True)

    def test_contents_match_loaded_window(self, spool):
        """Presented envelopes describe the trimmed patch, not its source."""
        out = spool.select(time=(0, 100), samples=True)
        for row, patch in zip(out.get_contents().itertuples(), out, strict=True):
            coord = patch.get_coord("time")
            assert row.time_min == coord.min()
            assert row.time_max == coord.max()

    def test_chunk_keeps_the_whole_selected_window(self, spool):
        """The sample trim also belongs to the source, not to each chunk."""
        chunked = spool.select(time=(25, 175), samples=True).chunk(time=2)
        assert len(chunked)
        rows = chunked.get_contents().itertuples()
        for row, patch in zip(rows, chunked, strict=True):
            coord = patch.get_coord("time")
            assert coord.min() == row.time_min
            assert coord.max() == row.time_max

    def test_chunk_output_of_one_label_beside_a_rider(self):
        """An output holding one label with no step selects as alone (#1679)."""
        stepless = {"time": np.array([2.0, 5.0, 6.0])}
        ridden = {"time": np.array([10.0, 11.0]), "label": ("time", np.array([0, 2.0]))}
        patches = [
            dc.Patch(data=np.zeros(len(x["time"])), coords=x, dims=("time",))
            for x in (stepless, ridden)
        ]
        chunked = dc.spool(patches).chunk(time=2, keep_partial=True)
        selected = chunked.select(time=(-2, None), samples=True)
        expected = [x.select(time=(-2, None), samples=True) for x in chunked]
        assert len(selected.get_contents()) == len(expected) == 4
        assert all(x.equals(y) for x, y in zip(selected, expected, strict=True))

    def test_union_keeps_emptied_members(self, spool):
        """An emptied sample window keeps its members."""
        out = spool.select(time=(5000, 6000), samples=True)
        assert len(out + dc.spool([])) == len(out) == len(spool)


class TestRelative:
    """relative=True resolves independently against each patch."""

    @staticmethod
    def _assert_patch_local(source, selected, selection):
        """The spool result is the patch-level relative selection."""
        expected = source.select(time=selection, relative=True)
        assert selected.equals(expected)

    def test_first_two_seconds_of_each_patch(self, spool):
        """A positive range starts at every patch's own beginning."""
        selection = (0, 2)
        out = spool.select(time=selection, relative=True)
        assert len(out) == len(spool)
        for source, selected in zip(spool, out, strict=True):
            self._assert_patch_local(source, selected, selection)

    def test_trims_both_ends_of_each_patch(self, spool):
        """Positive and negative bounds use each patch's endpoints."""
        selection = (1, -1)
        out = spool.select(time=selection, relative=True)
        assert len(out) == len(spool)
        for source, selected in zip(spool, out, strict=True):
            self._assert_patch_local(source, selected, selection)

    def test_contents_show_each_patch_local_window(self, spool):
        """Presented envelopes match every loaded relative selection."""
        out = spool.select(time=(0, 2), relative=True)
        contents = out.get_contents()
        for row, patch in zip(contents.itertuples(), out, strict=True):
            coord = patch.get_coord("time")
            assert row.time_min == coord.min()
            assert row.time_max == coord.max()

    def test_relative_then_absolute_preserves_order(self, spool):
        """A later absolute window intersects the relative result in order."""
        source = spool[0]
        start = source.get_coord("time").min()
        out = dc.spool([source]).select(time=(0, 2), relative=True)
        out = out.select(time=(start + np.timedelta64(1, "s"), None))
        expected = source.select(time=(0, 2), relative=True)
        expected = expected.select(time=(start + np.timedelta64(1, "s"), None))
        assert out[0].equals(expected)
        assert (
            out.get_contents()["time_max"].iloc[0] == expected.get_coord("time").max()
        )

    def test_requires_range(self, spool):
        """Scalars are rejected with a clear message."""
        with pytest.raises(InvalidSpoolQueryError, match="range selectors"):
            spool.select(time=5, relative=True)

    def test_namespaced_coord_with_attr(self, spool):
        """Attribute predicates still filter a patch-local relative view."""
        selection = (1, -1)
        out = spool.select(_coords={"time": selection}, tag="random", relative=True)
        assert len(out) == len(spool)
        assert set(out.get_contents()["tag"]) == {"random"}
        for source, selected in zip(spool, out, strict=True):
            self._assert_patch_local(source, selected, selection)

    def test_relative_on_materialized_spool(self, spool):
        """Patch-local relative selection survives a derived catalog."""
        materialized = spool.chunk(time=None)
        selection = (0, 2)
        out = materialized.select(time=selection, relative=True)
        assert len(out) == len(materialized)
        for source, selected in zip(materialized, out, strict=True):
            self._assert_patch_local(source, selected, selection)

    @pytest.mark.parametrize("selection", [(1000, None), (None, -1000)])
    def test_open_bound_past_the_patch_selects_nothing(self, spool, selection):
        """A one-sided window off the end keeps nothing, and reports that."""
        out = spool.select(time=selection, relative=True)
        assert len(out) == 0
        assert out.get_contents().empty
        assert list(out) == []
        assert not len(out.get_gaps())
        assert not len(out.chunk(time=None))

    def test_emptied_view_survives_union(self, spool):
        """Union does not restore members removed by relative selection."""
        empt = spool.select(time=(1000, 2000), relative=True)
        other = dc.get_example_spool("random_das", length=2)
        union = empt + other
        assert len(empt) == 0
        assert len(union) == len(other)
        assert union == other
        assert len(union.chunk(time=None)) >= 1

    def test_chunk_keeps_the_whole_selected_window(self, spool):
        """Chunking a relative view windows the selection, not each chunk."""
        chunked = spool.select(time=(1, -1), relative=True).chunk(time=2)
        assert len(chunked)
        rows = chunked.get_contents().itertuples()
        for row, patch in zip(rows, chunked, strict=True):
            coord = patch.get_coord("time")
            # a relative trim's labels are not known, so the rows state the
            # window's values, within a sample of them
            assert np.timedelta64(0) <= coord.min() - row.time_min < coord.step
            assert np.timedelta64(0) <= row.time_max - coord.max() < coord.step

    def test_absolute_after_relative_keeps_both_windows(self, spool):
        """A later absolute window narrows the relative one, not the source."""
        relative = spool.select(time=(1, -1), relative=True)
        start = relative.get_contents()["time_min"].min()
        window = (start + dc.to_timedelta64(1), start + dc.to_timedelta64(3))
        out = relative.select(time=window)
        assert len(out)
        for row, patch in zip(out.get_contents().itertuples(), out, strict=True):
            coord = patch.get_coord("time")
            assert coord.min() == row.time_min
            assert coord.max() == row.time_max

    def test_string_coordinate_rejected(self, spool):
        """String coordinates have no offset arithmetic; say so at select."""
        labelled = dc.spool(
            [
                patch.update_coords(
                    label=(
                        "distance",
                        np.array([f"s{i}" for i in range(patch.shape[0])]),
                    )
                )
                for patch in spool
            ]
        )
        with pytest.raises(InvalidSpoolQueryError, match="String coordinate"):
            labelled.select(label=("s1", "s3"), relative=True)

    def test_string_definitions_are_not_candidates(self):
        """Where a name is a string on some patches, only the rest answer."""
        patch = dc.get_example_patch("random_das")
        size = patch.shape[0]
        strings = patch.update_coords(
            label=("distance", np.array([f"s{i}" for i in range(size)]))
        )
        numbers = patch.update_coords(label=("distance", np.arange(size, dtype=float)))
        out = dc.spool([strings, numbers]).select(label=(0, 1), relative=True)
        assert len(out) == len(out.get_contents()) == len(list(out)) == 1

    @pytest.mark.parametrize(
        "selection", [(-2, 2), (6 * s, -6 * s), (75 * percent, -75 * percent)]
    )
    def test_crossed_bounds_drop_members(self, spool, selection):
        """A window whose resolved lower limit exceeds its upper limit is empty."""
        out = spool.select(time=selection, relative=True)
        assert len(out) == 0
        assert out.get_contents().empty
        assert list(out) == []
        assert len(out.chunk(time=None)) == 0

    @pytest.mark.parametrize("selection", [(5 * s, -1 * s), (5 * s, ...)])
    def test_short_patch_is_removed(self, spool, selection):
        """Trimming past the end of a three-second patch removes its entry."""
        short = spool.select(time=(0, 3), relative=True)
        out = short.select(time=selection, relative=True)
        assert len(out) == 0
        assert out.get_contents().empty
        assert list(out) == []

    @pytest.mark.wasm_skip
    def test_mixed_lengths_and_positions(self, spool):
        """Counts and positional views use surviving rows before and after caching."""
        short = spool[:1].select(time=(0, 3), relative=True)
        mixed = short + spool[1:]
        expected = [p.select(time=(5, -1), relative=True) for p in spool[1:]]
        # Slicing and array selection must also work on an unrealized view.
        assert mixed.select(time=(5, -1), relative=True)[:1][0].equals(expected[0])
        assert mixed.select(time=(5, -1), relative=True)[[0]][0].equals(expected[0])
        out = mixed.select(time=(5 * s, -1 * s), relative=True)
        assert len(out) == len(expected)
        assert out[0].equals(expected[0])
        assert out[-1].equals(expected[-1])
        assert out[:1][0].equals(expected[0])
        assert out[[0]][0].equals(expected[0])
        assert out[np.ones(len(out), dtype=bool)] == out
        assert out[out.get_contents()["time_min"].notna()] == out
        assert len(out.get_contents()) == len(out) == len(list(out))
        for selected, wanted in zip(out, expected, strict=True):
            assert selected.equals(wanted)

    def test_equal_bounds_keep_one_sample(self, spool):
        """A six-second patch trimmed by five and one seconds retains the endpoint."""
        six_seconds = spool.select(time=(0, 6), relative=True)
        out = six_seconds.select(time=(5 * s, -1 * s), relative=True)
        assert len(out) == len(spool)
        for patch in out:
            assert len(patch.get_coord("time")) == 1
        contents = out.get_contents()
        assert (contents["time_min"] == contents["time_max"]).all()

    def test_relative_drops_emptied_sample_window(self, spool):
        """A relative selection cannot restore samples an earlier selection removed."""
        samples = spool.select(time=(0, 0), samples=True)
        assert len(samples) == len(spool)
        samples = samples.select(time=(0, 1), samples=True)
        out = samples.select(time=(0, 1), relative=True)
        assert len(out) == len(list(out)) == 0
        assert out.get_contents().empty

    def test_independent_relative_dimensions(self, spool):
        """Trimming time does not change the origin of a distance selection."""
        out = spool.select(time=(0, 2), relative=True).select(
            distance=(5, 10), relative=True
        )
        assert len(out) == len(spool)
        for source, selected in zip(spool, out, strict=True):
            expected = source.select(time=(0, 2), relative=True).select(
                distance=(5, 10), relative=True
            )
            assert selected.equals(expected)

    @pytest.mark.parametrize("dtype", ["int64", "float32", "float16"])
    @pytest.mark.parametrize("first_relative", [False, True])
    def test_relative_drops_off_sample_window(self, first_relative, dtype):
        """
        A later relative trim drops a regular window that fell between samples,
        including on float32 labels.
        """
        coord = dc.get_coord(data=np.arange(4).astype(dtype), units="m")
        patch = dc.Patch(
            data=np.arange(4), coords={"distance": coord}, dims=("distance",)
        )
        out = (
            dc.spool([patch])
            .select(distance=(0.1, 0.2), relative=first_relative)
            .select(distance=(0, None), relative=True)
        )
        assert len(out) == len(list(out)) == 0
        assert out.get_contents().empty

    def test_existing_empty_patch_is_dropped(self):
        """An indexed zero sample count is sufficient to remove an empty patch."""
        patch = dc.get_example_patch().select(time=(100, None), relative=True)
        assert patch.size == 0
        out = dc.spool([patch]).select(time=(0, None), relative=True)
        assert len(out) == len(list(out)) == 0
        assert out.get_contents().empty

    @pytest.mark.parametrize("dtype", ["float16", "float32"])
    @pytest.mark.parametrize("units", [False, True])
    def test_rounded_bounds_keep_sample(self, dtype, units):
        """Metadata must not drop bounds that round to one low-precision sample."""
        coord = dc.get_coord(data=np.array([0, 0.5, 1], dtype=dtype), units="m")
        patch = dc.Patch(
            data=np.ones(3), coords={"distance": coord}, dims=("distance",)
        )
        selection = (0.50000001, -0.5)
        if units:
            selection = tuple(x * m for x in selection)
        out = dc.spool([patch]).select(distance=selection, relative=True)
        expected = patch.select(distance=selection, relative=True)
        assert expected.size == 1
        assert len(out) == 1
        assert out[0].equals(expected)
        contents = out.get_contents()
        assert contents["distance_min"].iloc[0] == 0.5
        assert contents["distance_max"].iloc[0] == 0.5

    @pytest.mark.parametrize("values", [[0, 1, 2, 3], [0, 1, 2, 4]])
    @pytest.mark.parametrize("first_coord", ["distance", "label"])
    def test_chained_bounds_use_selected_samples(self, values, first_coord):
        """A bound between samples must not move the origin of the next trim."""
        coord = dc.get_coord(data=np.array(values), units="m")
        patch = dc.Patch(
            data=np.arange(4), coords={"distance": coord}, dims=("distance",)
        )
        patch = patch.update_coords(label=("distance", np.array(values)))
        bounds = (2 - max(values), 1)
        first = {first_coord: (0.1, None)}
        expected = patch.select(**first, relative=True).select(
            distance=bounds, relative=True
        )
        assert expected.get_array("distance").tolist() == [2]
        out = (
            dc.spool([patch])
            .select(**first, relative=True)
            .select(distance=bounds, relative=True)
        )
        assert len(out) == 1
        assert out[0].equals(expected)

    @pytest.mark.parametrize("temporal", [False, True])
    @pytest.mark.parametrize("bounds", [(2, 1), (-1, -2), (2, -2)])
    def test_crossed_offsets_after_associated_trim(self, temporal, bounds):
        """Uncertain endpoints cannot rescue definitively crossed fixed offsets."""
        values = dc.to_datetime64(np.arange(4)) if temporal else np.arange(4)
        patch = dc.Patch(data=np.arange(4), coords={"x": values}, dims=("x",))
        patch = patch.update_coords(label=("x", np.arange(4)))
        out = (
            dc.spool([patch])
            .select(label=(0.1, None), relative=True)
            .select(x=bounds, relative=True)
        )
        assert len(out) == len(list(out)) == 0
        assert out.get_contents().empty

    @pytest.mark.parametrize("temporal", [False, True])
    def test_uncertain_percent_bounds_keep_singleton(self, temporal):
        """Crossed percentage bounds can coincide after an associated trim."""
        values = dc.to_datetime64(np.arange(4)) if temporal else np.arange(4)
        patch = dc.Patch(data=np.arange(4), coords={"x": values}, dims=("x",))
        patch = patch.update_coords(label=("x", np.arange(4)))
        bounds = (75 * percent, -75 * percent)
        expected = patch.select(label=(3, None), relative=True).select(
            x=bounds, relative=True
        )
        assert expected.size == 1
        out = (
            dc.spool([patch])
            .select(label=(3, None), relative=True)
            .select(x=bounds, relative=True)
        )
        assert len(out) == 1
        assert out[0].equals(expected)

    @pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
    def test_crossed_float_bounds_after_associated_noop(self, dtype):
        """A known no-op preserves the origin when resolving nearby bounds."""
        values = np.array([0, 0.5, 1], dtype=dtype)
        patch = dc.Patch(data=np.arange(3), coords={"x": values}, dims=("x",))
        patch = patch.update_coords(label=("x", np.arange(3)))
        bounds = (np.nextafter(dtype(0.5), dtype(1)).item(), 0.5)
        expected = patch.select(label=(0, None), relative=True).select(
            x=bounds, relative=True
        )
        assert expected.size == 0
        out = (
            dc.spool([patch])
            .select(label=(0, None), relative=True)
            .select(x=bounds, relative=True)
        )
        assert len(out) == len(list(out)) == 0
        assert out.get_contents().empty

    @pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
    def test_uncertain_offsets_can_round_equal(self, dtype):
        """Offsets crossing at the source minimum may coincide after a trim."""
        values = np.array([0, 0.5, 1], dtype=dtype)
        patch = dc.Patch(data=np.arange(3), coords={"x": values}, dims=("x",))
        patch = patch.update_coords(label=("x", np.arange(3)))
        bounds = (np.nextafter(dtype(0.5), dtype(1)).item(), 0.5)
        expected = patch.select(label=(1, None), relative=True).select(
            x=bounds, relative=True
        )
        assert expected.get_array("x").tolist() == [1]
        out = (
            dc.spool([patch])
            .select(label=(1, None), relative=True)
            .select(x=bounds, relative=True)
        )
        assert len(out) == 1
        assert out[0].equals(expected)

    def test_window_wider_than_the_patch_is_clipped(self, spool):
        """A window past the end reports the patch, not the window."""
        out = spool.select(time=(0, 100), relative=True)
        for row, patch in zip(out.get_contents().itertuples(), out, strict=True):
            coord = patch.get_coord("time")
            assert row.time_min == coord.min()
            assert row.time_max == coord.max()

    def test_trimmed_size_is_forgotten(self, spool):
        """A relative trim invalidates the source's recorded data size."""
        out = spool.select(time=(0, 2), relative=True)
        assert out.get_contents()["data_size"].isna().all()

    def test_equals_its_own_materialization(self, spool):
        """The emptied marker is internal and never splits equality."""
        out = spool.select(time=(0, 2), relative=True)
        assert out == (out + dc.spool([]))

    def test_len_agrees_with_iteration_after_narrowing(self, spool):
        """An emptied view narrowed again keeps len, contents and iteration together."""
        out = spool.select(distance=(500, 600), relative=True)
        out = out.select(distance=(0, 10))
        assert len(out) == len(out.get_contents()) == len(list(out))


class TestPlansOverLocalSelections:
    """A plan over a sample or relative view cuts members on its own dimensions."""

    @pytest.mark.parametrize(
        "method, kwargs",
        [
            ("concatenate", {"rank": None}),
            ("concatenate", {"distance": None}),
            ("chunk", {"distance": 1}),
        ],
        ids=["concatenate-new", "concatenate-distance", "chunk-distance"],
    )
    def test_emptied_member(self, method, kwargs):
        """A member the selection emptied is left out of the plan (#1640, #1668)."""
        patch = dc.Patch(
            data=np.ones((2, 5)),
            coords={"distance": [0.0, 1.0], "time": np.arange(5) * 2.0},
            dims=("distance", "time"),
        )
        # no sample lies one second in
        selected = dc.spool([patch]).select(time=(1, 1), relative=True)
        assert not list(getattr(selected, method)(**kwargs))

    @pytest.mark.parametrize(
        "selection",
        [{"time": (1, 9), "samples": True}, {"time": (1, -1), "relative": True}],
        ids=["samples", "relative"],
    )
    def test_other_dimension_kept_whole(self, selection):
        """A chunk along time keeps every channel, one labelled NaN included."""
        patch = dc.Patch(
            data=np.arange(30.0).reshape(3, 10),
            coords={"distance": [0.0, np.nan, 2.0], "time": np.arange(10.0)},
            dims=("distance", "time"),
        )
        selected = dc.spool([patch]).select(**selection)
        _assert_as_loaded(selected, "chunk", {"time": 4})


@pytest.mark.wasm_skip
class TestBoundBetweenSamples:
    """A range bound between samples states the samples it keeps (#1127)."""

    @pytest.fixture(params=["float", "integer", "datetime"])
    def kind(self, request):
        """Labels, a chunk of three samples, and bounds 2.5 and 10.5 samples in."""
        start, ms = np.datetime64("2020-01-01"), np.timedelta64(1, "ms")
        return {
            "float": (np.arange(24.0), 3.0, (2.5, 10.5)),
            "integer": (np.arange(24) * 10, 30, (25, 105)),
            "datetime": (
                start + np.arange(24) * 1000 * ms,
                3000 * ms,
                (start + 2500 * ms, start + 10500 * ms),
            ),
        }[request.param]

    @staticmethod
    def _patches(labels, count=1):
        """``count`` contiguous patches of twelve samples on two channels."""
        return [
            dc.Patch(
                data=np.arange(24.0).reshape(2, 12),
                coords={"distance": [0.0, 1.0], "time": labels[12 * x : 12 * x + 12]},
                dims=("distance", "time"),
            )
            for x in range(count)
        ]

    @staticmethod
    def _select(spool, labels, bounds, relative):
        """The spool selected to ``bounds``, as values or from its start."""
        if relative:
            bounds = tuple(x - labels[0] for x in bounds)
        return spool.select(time=bounds, relative=relative)

    @pytest.mark.parametrize("relative", [False, True])
    def test_contents_state_kept_samples(self, kind, relative):
        """Contents state the first and last samples loaded, not the bounds."""
        labels, _, bounds = kind
        out = self._select(dc.spool(self._patches(labels)), labels, bounds, relative)
        (row,) = out.get_contents().itertuples()
        coord = out[0].get_coord("time")
        assert (row.time_min, row.time_max) == (coord.min(), coord.max())
        assert (coord.min(), coord.max()) == (labels[3], labels[10])

    @pytest.mark.parametrize("relative", [False, True])
    @pytest.mark.parametrize("first", [None, {"distance": None}])
    def test_chunk_as_loaded(self, kind, relative, first):
        """Chunks count from the first kept sample, holding each once (#1658)."""
        labels, length, bounds = kind
        out = self._select(dc.spool(self._patches(labels)), labels, bounds, relative)
        out = out if first is None else out.chunk(**first)
        kwargs = {"time": length, "keep_partial": True}
        _assert_as_loaded(out, "chunk", kwargs)

    @pytest.mark.parametrize("relative", [False, True])
    @pytest.mark.parametrize("on_disk", [False, True])
    def test_holding_no_sample_left_out(self, kind, relative, on_disk, tmp_path):
        """A range between two samples leaves the patch out (#1703)."""
        labels, _, (low, _) = kind
        spool = dc.spool(self._patches(labels, count=2))
        if on_disk:
            path = dc.examples.spool_to_directory(spool, path=tmp_path)
            spool = dc.spool(path).update()
        step = labels[1] - labels[0]
        out = self._select(spool, labels, (low, low + step / 5), relative)
        assert len(out) == len(out.get_contents()) == len(list(out)) == 0

    @pytest.mark.parametrize("on_disk", [False, True])
    def test_positions_count_patches_held(self, kind, on_disk, tmp_path):
        """Items, slices and masks skip the patch a range holds no sample of."""
        labels, _, (low, _) = kind
        (first,) = self._patches(labels)
        # half a step later, so it holds the label the range is about
        second = first.update_coords(time=labels[:12] + (low - labels[2]))
        spool = dc.spool([first, second])
        if on_disk:
            for num, patch in enumerate(spool):  # of one second, so one name
                patch.io.write(tmp_path / f"{num}.h5", "dasdae")
            spool = dc.spool(tmp_path).update()
        step = labels[1] - labels[0]
        out = spool.select(time=(low - step / 5, low + step / 5))
        assert len(out) == 1
        held = [out[0], out[-1], out[0:1][0], out[np.ones(1, dtype=bool)][0]]
        assert all(x.get_coord("time").values.tolist() == [low] for x in held)

    @pytest.mark.parametrize("on_disk", [False, True])
    def test_ranges_on_one_dimension(self, on_disk, tmp_path):
        """Ranges on two coordinates of a dimension, holding no sample together."""
        coords = {"x": np.arange(10.0), "y": ("x", 2 * np.arange(10.0))}
        spool = dc.spool([dc.Patch(data=np.arange(10.0), coords=coords, dims=("x",))])
        if on_disk:
            path = dc.examples.spool_to_directory(spool, path=tmp_path)
            spool = dc.spool(path).update()
        out = spool.select(x=(0, 3)).select(y=(12, 18))
        assert len(out) == len(out.get_contents()) == len(list(out)) == 0

    @pytest.mark.parametrize("on_disk", [False, True])
    @pytest.mark.parametrize("riding_first", [False, True])
    def test_one_dimension_in_one_layout(self, riding_first, on_disk, tmp_path):
        """Ranges on two coordinates sharing a dimension in one patch only."""
        x, y = np.arange(10.0), 2 * np.arange(10.0)
        coords = {"x": x, "y": y}
        apart = dc.Patch(data=np.ones((10, 10)), coords=coords, dims=("x", "y"))
        riding = dc.Patch(data=x, coords={**coords, "y": ("x", y)}, dims=("x",))
        patches = [riding, apart] if riding_first else [apart, riding]
        spool = dc.spool(patches)
        if on_disk:
            for num, patch in enumerate(patches):
                patch.io.write(tmp_path / f"{num}.h5", "DASDAE")
            spool = dc.spool(tmp_path).update()
        out = spool.select(x=(0, 3)).select(y=(12, 18))
        assert len(out) == len(out.get_contents()) == len(list(out)) == 1

    def test_two_kinds_left_out(self):
        """Beside another kind of the coordinate, the patch is still left out."""
        dated = np.datetime64("2020-01-01") + np.arange(5) * np.timedelta64(1, "s")
        patches = [
            dc.Patch(data=np.zeros(5), coords={"time": x}, dims=("time",))
            for x in (np.arange(5.0), dated)
        ]
        out = dc.spool(patches).select(time=(1.2, 1.4))
        assert len(out) == len(list(out)) == 0

    def test_wide_range_counts_in_sql(self, kind):
        """
        A range a step wide holds a sample, so counting it projects nothing.

        A performance guard (rule C): how the catalog's backend counts is
        not public, so its coordinate projection is watched.
        """
        labels, _, _ = kind
        spool = dc.spool(self._patches(labels, count=2))
        out = spool.select(time=(labels[3], labels[4]))
        backend = out._catalog.backend
        with mock.patch.object(backend, "_pivot_coords") as pivot:
            assert len(out) == 1
        pivot.assert_not_called()

    def test_joined_patches_keep_labels(self, kind):
        """Patches joined after a selection keep their labels."""
        labels, _, (low, high) = kind
        spool = dc.spool(self._patches(labels, count=2))
        out = spool.select(time=(low, high + 10 * (labels[1] - labels[0])))
        _assert_as_loaded(out, "chunk", {"time": None})

    _start = np.datetime64("2020-01-01")

    @pytest.mark.parametrize(
        "time, chain",
        [
            # integers on a fractional step, which a float frame rounds
            (dc.get_coord(start=0, step=(1000, 3), shape=(400,)), [(850, 100500)]),
            # floats far from zero, where start + k * step rounds unlike a label
            (
                dc.get_coord(start=1e12, step=0.1, shape=(100,)),
                [(1e12 + 0.25, 1e12 + 9.75)],
            ),
            # a rounding margin wider than the step, at both ends of the grid
            (
                dc.get_coord(start=1e12, step=0.001, shape=(10,)),
                [(1e12 + 0.0001, 1e12 + 0.0089)],
            ),
            # a fractional time grid, sliced before the value selection
            (
                dc.get_coord(start=_start, step=(1, 1024), shape=(40,)),
                [
                    {"time": (0.0025, -0.0025), "relative": True},
                    {"time": (2, None), "samples": True},
                    (
                        _start + 6500 * np.timedelta64(1, "us"),
                        _start + 30500 * np.timedelta64(1, "us"),
                    ),
                ],
            ),
        ],
    )
    def test_contents_hold_what_loads(self, time, chain):
        """No end is advertised inside what loads, and a join keeps every sample."""
        patch = dc.Patch(
            data=np.zeros((2, len(time))),
            coords={"distance": [0.0, 1.0], "time": time},
            dims=("distance", "time"),
        )
        out = dc.spool([patch])
        for bounds in chain:
            out = out.select(**bounds if isinstance(bounds, dict) else {"time": bounds})
        (row,) = out.get_contents().itertuples()
        coord = out[0].get_coord("time")
        assert time.min() <= row.time_min <= coord.min()
        assert coord.max() <= row.time_max <= time.max()
        _assert_as_loaded(out, "chunk", {"time": None})

    def test_bound_near_a_sample_through_a_plan(self):
        """A plan's outputs over a bound just short of a sample state that sample."""
        (patch,) = self._patches(np.arange(24.0))
        out = dc.spool([patch]).select(time=(2.95, 10.5)).chunk(distance=None)
        view = out.select(distance=(0, 0))
        kwargs = {"time": 3.0, "keep_partial": True}
        _assert_as_loaded(view, "chunk", kwargs)
        chunked = view.chunk(**kwargs)
        assert chunked.get_contents()["time_min"].tolist() == [3.0, 6.0, 9.0]

    @pytest.mark.parametrize("order", [1, -1])
    def test_equal_steps_of_other_dtypes(self, order):
        """The sample a range is on is kept, though both steps are equal."""
        step = np.float32(0.1)
        patches = []
        for kind in (np.float32, np.float64)[::order]:
            x = dc.get_coord(start=np.float64(0), step=kind(step), shape=1_000)
            patches.append(dc.Patch(np.arange(1_000), {"x": x}, ("x",)))
        for patch in patches:
            label = patch.get_array("x")[900]
            kept = [x.select(x=(label, label)).data.tolist() for x in patches]
            spool = dc.spool(patches).select(x=(label, label))
            assert [900] in kept
            assert [x.data.tolist() for x in spool] == [x for x in kept if x]


class TestRangeOnRider:
    """A range on another coordinate of a dimension chunks as what it loads."""

    @pytest.fixture(params=["float", "datetime"])
    def labels(self, request):
        """The labels of 24 samples, evenly spaced."""
        if request.param == "float":
            return np.arange(24) * 0.5
        return np.datetime64("2020-01-01") + np.arange(24) * np.timedelta64(1000, "ms")

    @pytest.fixture(params=["memory", "files"])
    def spool(self, request, labels, tmp_path):
        """Two contiguous patches, whose ``num`` rises two a sample."""
        patches = []
        for part in (slice(0, 12), slice(12, 24)):
            num = np.arange(24)[part] * 2.0
            coords = {"time": labels[part], "num": ("time", num)}
            patches.append(dc.Patch(data=num, coords=coords, dims=("time",)))
        spool = dc.spool(patches)
        if request.param == "memory":
            return spool
        path = dc.examples.spool_to_directory(spool, path=tmp_path)
        return dc.spool(path).update()

    @staticmethod
    def _assert_chunks(view, dim="time", **kwargs):
        """Chunks hold, and state, the samples chunks of the loaded patches do."""
        _assert_as_loaded(view, "chunk", kwargs)
        ends = [
            x.chunk(**kwargs).get_contents()[[f"{dim}_min", f"{dim}_max"]]
            for x in (view, dc.spool(list(view)))
        ]
        pd.testing.assert_frame_equal(*ends)

    def test_each_sample_once(self, spool, labels):
        """Windows count from the first sample kept, repeating none."""
        view = spool.select(num=(3.0, 11.0))
        length = 3 * (labels[1] - labels[0])
        out = view.chunk(time=length, keep_partial=True)
        got = [x.get_array("time").tolist() for x in out]
        assert got == [labels[2:5].tolist(), labels[5:6].tolist()]
        self._assert_chunks(view, time=length, keep_partial=True)

    def test_overlap(self, spool, labels):
        """Windows share the samples of their overlap and no others."""
        step = labels[1] - labels[0]
        view = spool.select(num=(3.0, 21.0))
        self._assert_chunks(view, time=4 * step, overlap=step)

    def test_fractional_grid(self):
        """Labels rounded to a tick lose no sample to where they are counted from."""
        time = dc.get_coord(start=np.datetime64("2020-01-01"), step=(1, 1024), shape=12)
        coords = {"time": time, "num": ("time", np.arange(12) * 2.0)}
        patch = dc.Patch(data=np.arange(12), coords=coords, dims=("time",))
        view = dc.spool([patch]).select(num=(0.5, 19.0))
        out = view.chunk(time=2 / 1024, keep_partial=True)
        assert [x.data.tolist() for x in out] == [[1, 2], [3, 4], [5, 6], [7, 8], [9]]

    # slow, so WebAssembly runs two of the cases
    @pytest.mark.parametrize("on_disk", [False, _slow(True)])
    @pytest.mark.parametrize("sign", [1, _slow(-1)])
    @pytest.mark.parametrize("step", [(1, 1024), _slow((1, 3)), _slow(0.1), 2])
    def test_random_chains(self, step, sign, on_disk, tmp_path):
        """Ranges and chunks do to a view what they do to its loaded patches."""
        rng, data = np.random.default_rng(0), np.arange(24.0)
        if isinstance(step, tuple):  # not whole nanoseconds
            (num, den), start = step, np.datetime64("2020-01-01")
            x = dc.get_coord(start=start, step=(sign * num, den), shape=24)
            step = num / den
        else:
            x = dc.get_coord(data=5 + np.arange(24)[::sign] * step)
        patches = []
        for part in (slice(0, 12), slice(12, 24)):
            coords = {"x": x[part], "num": ("x", data[part] * 2)}
            patches.append(dc.Patch(data=data[part], coords=coords, dims=("x",)))
        spool = dc.spool(patches)
        if on_disk:
            dc.write(spool, tmp_path / "patches.h5", "DASDAE")
            spool = dc.spool(tmp_path).update()
        low, span = x.min(), x.max() - x.min()
        ranges = [
            lambda view, a, b: view.select(num=(a * 46, b * 46)),
            lambda view, a, b: view.select(x=(low + a * span, low + b * span)),
            lambda view, *_: view.select(x=(1.4 * step, -1.6 * step), relative=True),
        ]
        for chain in ([0], [1], [0, 1], [1, 0], [2, 0]):
            view = spool
            for num in chain:
                bounds = rng.uniform(0, 0.3), rng.uniform(0.7, 1)
                view = ranges[num](view, *bounds)
            first, second = rng.integers(2, 6, size=2) * step
            self._assert_chunks(view, "x", x=first, keep_partial=True)
            view = view.chunk(x=first, keep_partial=True)
            _assert_as_loaded(view, "chunk", {"x": second, "keep_partial": True})

    def test_range_with_units(self):
        """A range on the dimension itself, given in units, repeats none either."""
        x = dc.get_coord(data=np.arange(12.0), units="m")
        patch = dc.Patch(data=np.arange(12.0), coords={"x": x}, dims=("x",))
        view = dc.spool([patch]).select(x=(2.5 * m, 10.5 * m))
        _assert_as_loaded(view, "chunk", {"x": 3, "keep_partial": True})

    def test_later_range_between_samples(self, spool, labels):
        """A range on the dimension states the samples it keeps, not its bounds."""
        step = labels[1] - labels[0]
        bounds = labels[4] + step / 4, labels[9] + step / 4
        view = spool.select(num=(3.0, 39.0)).select(time=bounds)
        (row,) = view.get_contents().itertuples()
        assert (row.time_min, row.time_max) == (labels[5], labels[9])


class TestIntegerLabelsAtTheirLimits:
    """A range holds any integer labels its patch's own select holds (#1935)."""

    @pytest.fixture(params=["uint8", "int8"])
    def dtype(self, request):
        """An integer type of few numbers."""
        return request.param

    @pytest.fixture(params=[1, -1], ids=["rising", "falling"])
    def patch(self, request, dtype):
        """A patch whose labels are all the numbers of their type."""
        limits = np.iinfo(dtype)
        labels = np.arange(limits.min, limits.max + 1, dtype=dtype)[:: request.param]
        data = np.arange(len(labels))
        return dc.Patch(data=data, coords={"channel": labels}, dims=("channel",))

    @pytest.mark.parametrize("bounds", [(5, None), (0, 100), (None, 50)])
    def test_as_the_patch_selects(self, patch, bounds):
        """The spool loads the patch's own selection, and its contents state it."""
        expected = patch.select(channel=bounds)
        spool = dc.spool(patch).select(channel=bounds)
        (loaded,) = spool
        labels = expected.get_array("channel")
        assert loaded.get_array("channel").dtype == labels.dtype
        assert np.array_equal(loaded.get_array("channel"), labels)
        assert np.array_equal(loaded.data, expected.data)
        (row,) = spool.get_contents().itertuples()
        assert (row.channel_min, row.channel_max) == (labels.min(), labels.max())


class TestContentsStateWhatLoads:
    """Contents state what each coordinate's own ``select`` keeps, however chained."""

    NAMES = ("time", "shot", "distance", "lat", "chainage")

    @pytest.fixture(scope="class")
    def patches(self):
        """
        Three patches in a row, each with coordinates riding both dimensions.

        ``time`` runs at 1024 Hz, whose step is no whole nanosecond, ``distance`` by a
        float32 tenth, and ``chainage`` by nothing regular.
        """
        out, chainage = [], np.cumsum([0, 1, 0.3, 2, 0.5, 1, 0.2])
        for num, size in enumerate((12, 9, 15)):
            start = np.datetime64("2020-01-01", "ns") + np.timedelta64(num, "s")
            time = dc.get_coord(start=start, step=(1, 1024), shape=(size,))
            coords = {
                "distance": (0.3 + 0.1 * np.arange(7)).astype(np.float32),
                "time": time,
                "shot": ("time", 40 - 2 * np.arange(size) + num),
                "lat": ("distance", 40 + 0.01 * np.arange(7)),
                "chainage": ("distance", chainage),
            }
            data = np.arange(7.0 * size).reshape(7, size) + 1000 * num
            out.append(dc.Patch(data=data, coords=coords, dims=("distance", "time")))
        return out

    @pytest.fixture(scope="class", params=["memory", "files"])
    def spool(self, request, patches, tmp_path_factory):
        """The patches in memory and in files."""
        if request.param == "memory":
            return dc.spool(patches)
        path = tmp_path_factory.mktemp("state_what_loads")
        for num, patch in enumerate(patches):
            dc.write(patch, path / f"{num}.h5", "DASDAE")
        return dc.spool(path).update(progress=None).sort("time")

    @staticmethod
    def _random_selection(rng, patches):
        """Arguments of a selection by value, offset or position."""
        name = str(rng.choice(["time", "shot", "distance", "lat"]))
        form = rng.integers(3)
        if form == 0:
            low, high = sorted(rng.integers(-3, 10, 2).tolist())
            return {name: (low, high), "samples": True}
        values = patches[rng.integers(3)].get_array(name)
        if form == 1:
            return {name: tuple(np.sort(rng.choice(values, 2, replace=False)))}
        span = dc.to_timedelta64(0.004) if name == "time" else np.ptp(values) / 3
        offset = rng.random() * span
        bounds = [(offset, None), (None, -offset), (offset, -offset)]
        return {name: bounds[rng.integers(3)], "relative": True}

    @staticmethod
    def _loaded(patches, selections):
        """The patches selected one by one, but for those left empty."""
        for kwargs in selections:
            patches = [x.select(**kwargs) for x in patches]
            patches = [x for x in patches if x.size]
        return patches

    def _assert_states(self, view, loaded, names=NAMES):
        """The view's contents state the ends of the coordinates of ``loaded``."""
        contents = view.get_contents()
        # a selection of positions keeps the patches it empties
        contents = contents[[bool(x.size) for x in view]]
        assert len(contents) == len(loaded)
        for name in names if loaded else ():
            ends = contents[[f"{name}_min", f"{name}_max"]].to_numpy().tolist()
            coords = [x.get_coord(name) for x in loaded]
            expected = pd.DataFrame([(x.min(), x.max()) for x in coords])
            assert ends == expected.to_numpy().tolist()

    @pytest.mark.parametrize(
        "selections",
        [
            # the second range falls between samples
            [{"lat": (40.01, 40.05)}, {"distance": (0.45, 0.75)}],
            [{"distance": (0.35, 0.85)}, {"lat": (40.015, 40.045)}],
            # offsets count from the samples the first selection left
            [{"shot": (20, 35)}, {"time": (0.001, -0.001), "relative": True}],
            [{"lat": (40.01, None)}, {"distance": (0.1, None), "relative": True}],
        ],
    )
    def test_two_selections(self, spool, patches, selections):
        """The second selection counts from the samples the first one keeps."""
        view = spool
        for kwargs in selections:
            view = view.select(**kwargs)
        names = self.NAMES[:4]
        self._assert_states(view, self._loaded(patches, selections), names)

    @pytest.mark.parametrize("spool", ["memory", _slow("files")], indirect=True)
    def test_random_selections(self, spool, patches):
        """Contents, patches and chunks are those of the patches selected alone."""
        rng = np.random.default_rng(3)
        for _ in range(40):
            picks = [self._random_selection(rng, patches) for _ in range(3)]
            view, loaded = spool, self._loaded(patches, picks)
            for kwargs in picks:
                view = view.select(**kwargs)
            self._assert_states(view, loaded, self.NAMES[:4])
            kept = [x for x in view if x.size]
            assert all(x.equals(y) for x, y in zip(kept, loaded, strict=True))
            if loaded:
                step = loaded[0].get_coord("time").step
                kwargs = {"time": 3 * step, "keep_partial": True}
                chunks = [list(x.chunk(**kwargs)) for x in (view, dc.spool(loaded))]
                assert all(x.equals(y) for x, y in zip(*chunks, strict=True))

    @pytest.mark.parametrize("first", ["whole", "range", "positions"])
    @pytest.mark.parametrize("kind", ["half", "tenth", "float32", "1024 Hz"])
    @pytest.mark.parametrize("sign", [1, -1])
    def test_range_between_chunks(self, kind, sign, first):
        """A range on the pieces of a chunk keeps the labels of the data."""
        start, count = np.datetime64("2020-01-01", "ns"), sign * np.arange(24)
        labels = {
            "half": dc.get_coord(data=20.3 + count * 0.5),
            "tenth": dc.get_coord(data=5 + count * 0.1),
            "float32": dc.get_coord(data=(5 + count * 0.1).astype(np.float32)),
            "1024 Hz": dc.get_coord(start=start, step=(sign, 1024), shape=(24,)),
        }[kind]
        step, values = np.abs(labels.step), np.sort(labels.values)
        coords = {"x": labels, "depth": ("x", np.arange(24) * 0.3)}
        # each sample holds its position
        spool = dc.spool([dc.Patch(np.arange(24.0), coords=coords, dims=("x",))])
        if first == "range":
            spool = spool.select(depth=(0.5, 6.5))
        elif first == "positions":
            spool = spool.select(depth=(2, -2), samples=True)
        view = spool.chunk(x=4 * step, keep_partial=True)
        view = view.select(x=(values[5] + step / 3, values[19] + step / 3))
        # a plan can't state the rider of members already cut
        names = ("x", "depth") if first == "whole" else ("x",)
        self._assert_states(view, list(view), names)
        _assert_as_loaded(view, "chunk", {"x": 2 * step})
        chunks = list(view.chunk(x=2 * step, keep_partial=True))
        held = np.concatenate([x.data for x in chunks]).astype(int)
        assert np.array_equal(np.sort(labels.values[held]), values[6:20])
        got = np.concatenate([x.get_array("x") for x in chunks])
        close = dc.to_timedelta64(0) if kind == "1024 Hz" else 1e-6
        assert (np.abs(got - labels.values[held]) <= close).all()

    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    @pytest.mark.parametrize("length", [None, 4, 20])
    @pytest.mark.parametrize(
        "second",
        [
            {"distance": (0.25, 0.45)},
            {"distance": (0.05, None), "relative": True},
            {"distance": (1, 3), "samples": True},
            {"lat": (40.03, None)},
        ],
    )
    def test_cut_before_and_after_chunk(self, second, length, dtype):
        """A chunk along time states the distances an earlier selection left."""
        step, out = np.timedelta64(10, "ms"), []
        distance = (0.1 * np.arange(8)).astype(dtype)
        for num in range(3):
            start = np.datetime64("2020-01-01", "ns") + num * 12 * step
            coords = {
                "distance": distance,
                "time": dc.get_coord(start=start, step=step, shape=(12,)),
                "lat": ("distance", 40 + 0.01 * np.arange(8)),
            }
            out.append(dc.Patch(np.ones((8, 12)), coords, ("distance", "time")))
        length = None if length is None else length * step
        view = dc.spool(out).select(distance=(0.16, 0.54)).chunk(time=length)
        for view in (view.select(**second), view.chunk(time=3 * step).select(**second)):
            self._assert_states(view, list(view), ("distance", "lat"))

    @pytest.mark.parametrize("kind", ["range", "positions", "offset", "rider", "chunk"])
    @pytest.mark.parametrize("second", ["none", "range", "positions", "offset"])
    @pytest.mark.parametrize("first", [1, 4])
    def test_fractional_rate_after_other_chunk(self, first, second, kind):
        """A chunk along distance keeps the 1024 Hz grid of a record cut before."""
        time = dc.get_coord(start=np.datetime64("2020-01-01"), step=(1, 1024), shape=16)
        shot = ("time", np.arange(16.0))
        coords = {"distance": np.arange(4.0), "time": time, "shot": shot}
        data = np.arange(64.0).reshape(4, 16)
        patch = dc.Patch(data, coords, ("distance", "time"))
        labels, step = time.values, np.timedelta64(976_562, "ns")

        def cut(how, num):
            """One cut that leaves out the first ``num`` samples and the last."""
            if how == "chunk":  # none: the whole record is chunked twice
                return {"distance": ...}
            if how == "rider":
                return {"shot": (num, 14)}
            if how == "range":
                return {"time": (labels[num], labels[14])}
            if how == "positions":
                return {"time": (num, -1), "samples": True}
            return {"time": (num * step, -step), "relative": True}

        selects = [cut(kind, first)] + ([] if second == "none" else [cut(second, 6)])
        view, loaded = dc.spool([patch]).select(**selects[0]), [patch]
        view = view.chunk(distance=2.0, keep_partial=True)
        if kind == "chunk":
            view = view.chunk(distance=2.0, keep_partial=True)
        for select in selects:
            loaded = [x.select(**select) for x in loaded]
        view = view.select(**selects[1]) if len(selects) > 1 else view
        held = loaded[0].data[0]
        assert [x.data[0].tolist() for x in view] == [
            held.tolist(),
            (held + 32).tolist(),
        ]
        self._assert_states(view, list(view), ("time",))
        # every sample once, on the labels of the record
        chunks = list(view.chunk(time=3 * step, keep_partial=True))
        got = np.concatenate([x.data[0] for x in chunks])
        assert np.array_equal(np.sort(got), np.concatenate([held, held + 32]))
        for chunk in chunks:
            at = chunk.data[0].astype(int) % 16
            assert np.array_equal(chunk.get_array("time"), labels[at])

    @pytest.mark.parametrize("chunked", [False, True])
    @pytest.mark.parametrize("name", ["distance", "lat"])
    @pytest.mark.parametrize("past", [0, 1e-13, -1e-13, 3e-7, -3e-7])
    def test_ranges_meet_at_a_label(self, past, name, chunked):
        """Two ranges to one label keep it, with a bound just past it too."""
        time = dc.to_datetime64(np.arange(8))
        coords = {
            "time": time,
            "distance": 0.1 * np.arange(10),
            "lat": ("distance", 40 + 0.1 * np.arange(10)),
        }
        patch = dc.Patch(np.ones((8, 10)), coords, ("time", "distance"))
        label = patch.get_array(name)[3]
        ranges = [(label + 0.1 * past, None), (None, label)]
        for first, second in (ranges, ranges[::-1]):
            spool = dc.spool([patch])
            spool = spool.chunk(time=dc.to_timedelta64(4)) if chunked else spool
            view = spool.select(**{name: first}).select(**{name: second})
            loaded = [x.select(**{name: first}).select(**{name: second}) for x in spool]
            shapes = [(4, 1)] * 2 if chunked else [(8, 1)]
            assert [x.shape for x in loaded] == shapes
            self._assert_states(view, loaded, ("distance", "lat"))
        # with none between them the patch goes
        apart = spool.select(**{name: (label + 0.04, None)})
        assert not len(apart.select(**{name: (None, label + 0.02)}))

    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    def test_chunk_of_one_sample(self, dtype):
        """A range keeping one sample of narrow labels leaves it to a chunk."""
        labels = (5 + 0.1 * np.arange(24)).astype(dtype)
        patch = dc.Patch(np.arange(24.0), coords={"x": labels}, dims=("x",))
        view = dc.spool([patch]).select(x=(5.47, 5.53))
        assert [x.data.tolist() for x in view.chunk(x=0.2, keep_partial=True)] == [[5]]

    def test_positions_on_uneven_coordinate(self, spool, patches):
        """Positions are placed on a coordinate whose labels only its file holds."""
        kwargs = {"chainage": (1, 4), "samples": True}
        view = spool.select(**kwargs)
        self._assert_states(view, self._loaded(patches, [kwargs]), self.NAMES[:4])
        assert view.unresolved_coords == ("chainage",)

    # the second is wider than any patch
    @pytest.mark.parametrize("bounds, relative", [((1, None), True), ((0, 99), False)])
    def test_range_on_emptied_patch(self, spool, bounds, relative):
        """A range of a patch that earlier positions emptied leaves it out."""
        view = spool.select(shot=(9, 12), samples=True)
        assert len(view) == 3
        view = view.select(shot=bounds, relative=relative)
        assert len(view) == len(view.get_contents()) == len(list(view)) == 2


class TestDateText:
    """Text on a date coordinate is read as `Patch.select` reads it."""

    @staticmethod
    def _spool(kind, path, *coords):
        """A spool of a patch for each mapping of one dimension to its labels."""
        patches = [
            dc.Patch(np.zeros(len(*x.values())), coords=x, dims=tuple(x))
            for x in coords
        ]
        if kind == "memory":
            return dc.spool(patches)
        for num, patch in enumerate(patches):
            patch.io.write(path / f"{num}.h5", "DASDAE")
        return dc.spool(path).update(progress=None)

    @pytest.fixture(params=["memory", "directory"])
    def kind(self, request):
        """Where the patches are."""
        return request.param

    @pytest.mark.parametrize("name", ["time", "origin"])
    @pytest.mark.parametrize(
        "bounds",
        [
            ("2024-13-01", None),
            (None, "2024-02-30"),
            slice("bob", None),
            ("2024-01-01T00:00:60", ...),
            (np.datetime64("2024-01-01"), "2024-13-01"),
        ],
    )
    def test_no_date_raises(self, kind, name, bounds, tmp_path):
        """A date that doesn't exist raises, whatever the coordinate's name."""
        dates = np.datetime64("2024-01-01") + np.arange(4)
        spool = self._spool(kind, tmp_path, {name: dates}, {"x": np.arange(3.0)})
        with pytest.raises(ValueError, match="datetime string") as wanted:
            spool[0].select(**{name: bounds})
        with pytest.raises(ValueError, match="datetime string") as info:
            spool.select(**{name: bounds})
        assert str(info.value) == str(wanted.value)

    @pytest.mark.parametrize("name", ["time", "origin"])
    def test_no_date_among_numbers_raises(self, kind, name, tmp_path):
        """It raises too where patches hold numbers, alone or beside dates."""
        numbers = {name: np.arange(4.0)}
        dates = {name: np.datetime64("2024-01-01") + np.arange(4)}
        for num, coords in enumerate([(numbers,), (numbers, dates)]):
            (path := tmp_path / str(num)).mkdir()
            spool = self._spool(kind, path, *coords)
            with pytest.raises(ValueError, match="datetime string"):
                spool.select(**{name: ("noon", None)})
            assert len(spool.select(**{name: ("2024-01-02", None)})) == num

    @pytest.mark.parametrize("name", ["time", "origin"])
    @pytest.mark.parametrize(
        "bounds, count",
        [
            (("2024-01-02", None), 3),
            (("2024-01-02 00:00:00", "2024-01-03T00Z"), 2),
            ((None, "2024-01-02T02:00:00+02:00"), 2),
            (("2024", "2025"), 4),
            ((None, ...), 4),
        ],
    )
    def test_dates_select(self, kind, name, bounds, count, tmp_path):
        """Dates that exist select as they do on the patch."""
        dates = np.datetime64("2024-01-01") + np.arange(4)
        spool = self._spool(kind, tmp_path, {name: dates})
        (patch,) = spool.select(**{name: bounds})
        assert patch.shape == spool[0].select(**{name: bounds}).shape == (count,)

    @pytest.mark.parametrize("bounds", [(2 * ONE_SECOND, None), (2 * s, None)])
    def test_durations_on_dates_raise(self, kind, bounds, tmp_path):
        """An offset without `relative` raises, also where it reaches no row."""
        dates = np.datetime64("2024-01-01") + np.arange(4)
        spool = self._spool(kind, tmp_path, {"time": dates})
        with pytest.raises((ParameterError, NotImplementedError)):
            len(spool.select(time=bounds))

    def test_durations_name_relative(self, kind, tmp_path):
        """The error of a timedelta says how to select by an offset."""
        dates = np.datetime64("2024-01-01") + np.arange(4)
        spool = self._spool(kind, tmp_path, {"time": dates})
        with pytest.raises(ParameterError, match="relative=True"):
            spool.select(time=(0 * ONE_SECOND, 2 * ONE_SECOND))
        (path := tmp_path / "numbers").mkdir()
        numbers = self._spool(kind, path, {"time": np.arange(4)})
        with pytest.raises(ParameterError, match="are numbers"):
            numbers.select(time=(0 * ONE_SECOND, 2 * ONE_SECOND))

    def test_no_date_beside_durations_raises(self, kind, tmp_path):
        """Text which is neither raises along time."""
        dates = np.datetime64("2024-01-01") + np.arange(4)
        coords = ({"time": dates}, {"time": np.arange(4) * ONE_SECOND})
        spool = self._spool(kind, tmp_path, *coords)
        with pytest.raises(ValueError, match="datetime string"):
            len(spool.select(time=(None, "noon")))

    @pytest.mark.parametrize("labels", [["ab", "b"], np.arange(2) * ONE_SECOND])
    def test_other_kinds(self, kind, labels, tmp_path):
        """Text that is no date may name what another patch holds."""
        dates = np.datetime64("2024-01-01") + np.arange(4)
        coords = ({"origin": dates}, {"origin": np.asarray(labels)})
        spool = self._spool(kind, tmp_path, *coords)
        assert len(spool.select(origin=("aa", None))) == (labels[1] == "b")


class TestDurationBounds:
    """A duration coordinate reads bounds as `Patch.select` does (#1704)."""

    @pytest.fixture(scope="class")
    def patch(self):
        """Durations from 0 to 4 s."""
        time = np.arange(5) * np.timedelta64(1, "s")
        return dc.Patch(data=np.arange(5.0), coords={"time": time}, dims=("time",))

    @pytest.fixture(scope="class", params=["memory", "directory"])
    def durations(self, request, patch, tmp_path_factory):
        """The patch in a memory spool, or a directory spool of it."""
        if request.param == "memory":
            return dc.spool([patch])
        path = tmp_path_factory.mktemp("durations")
        patch.io.write(path / "p.h5", "DASDAE")
        return dc.spool(path).update()

    @pytest.mark.parametrize(
        "bounds",
        [
            (1.0, 3.0),
            (1, None),
            ("1 seconds", "3 seconds"),
            (1 * s, 3 * s),
            (get_quantity("1000 ms"), 3.0),
            (np.timedelta64(1, "s"), 3),
        ],
    )
    def test_as_patch_select(self, durations, patch, bounds):
        """Numbers and text are seconds, and quantities convert to them."""
        expected = patch.select(time=bounds)
        out = durations.select(time=bounds)
        (got,) = out
        assert got.equals(expected)
        (row,) = out.get_contents().itertuples()
        assert (row.time_min, row.time_max) == (
            expected.get_coord("time").min(),
            expected.get_coord("time").max(),
        )

    def test_outside_one(self, patch):
        """The patch a range reaches stays, and is cut by it."""
        late = patch.update_coords(time_min=20 * ONE_SECOND)
        (out,) = dc.spool([patch, late]).select(time=("21 seconds", None))
        assert out.equals(late.select(time=("21 seconds", None)))

    @pytest.mark.parametrize(
        "bounds",
        [("20 seconds", "30 seconds"), (20 * s, None), (20 * ONE_SECOND, None)],
    )
    def test_outside_all(self, durations, bounds):
        """A range past every patch leaves an empty spool (#1951)."""
        out = durations.select(time=bounds)
        assert len(out) == len(out.get_contents()) == len(list(out)) == 0
        assert len(out.select(time=(0, 2), samples=True).chunk(time=None)) == 0

    @pytest.mark.parametrize("last", [8, 20])
    def test_reversed(self, last):
        """Reversed bounds are ordered, also where one lies past the end."""
        times = np.arange(12) * ONE_SECOND
        patch = dc.Patch(np.arange(12), {"time": times}, ("time",))
        (out,) = dc.spool(patch).select(time=(last * s, 6 * s))
        assert out.data.tolist() == list(range(6, min(last, 11) + 1))

    def test_between_samples(self, durations):
        """Seconds between two samples hold none, so leave the patch out."""
        out = durations.select(time=(1.2, 1.4))
        assert len(out) == len(list(out)) == 0

    def test_beside_numbers(self, patch):
        """Beside numbers, a bare number keeps meaning each patch's own units."""
        numbers = patch.update_coords(time=np.arange(5.0))
        out = dc.spool([patch, numbers]).select(time=(1.0, 3.0))
        expected = [x.select(time=(1.0, 3.0)) for x in (patch, numbers)]
        assert all(x.equals(y) for x, y in zip(out, expected, strict=True))


class TestTwoKinds:
    """Patches stating a coordinate in two kinds each select as alone."""

    @pytest.fixture(params=("plain", "rider", "stepless"))
    def patches(self, request):
        """
        Patches timed in durations, plain numbers, then durations again.

        A rider rides time on each; stepless numbers have no step.
        """
        numbers = np.array([0, 1, 3, 4, 6.0])
        numbers = numbers if request.param == "stepless" else np.arange(5.0)
        durations = np.arange(5) * np.timedelta64(1, "s")
        out = []
        for time in (durations, numbers, durations + np.timedelta64(10, "s")):
            coords = {"time": time}
            if request.param == "rider":
                coords["label"] = ("time", np.arange(5.0))
            out.append(dc.Patch(data=np.zeros(5), coords=coords, dims=("time",)))
        return out

    @pytest.mark.wasm_skip
    @pytest.mark.parametrize(
        "selections",
        [
            [{"time": (1, None), "samples": True}],
            [{"time": (-2, None), "samples": True}],
            [{"time": (1, None), "relative": True}],
            [{"time": (None, -1), "relative": True}],
            [{"time": (np.inf, None), "relative": True}],
            [
                {"time": (1, None), "relative": True},
                {"time": (1, None), "samples": True},
            ],
            [
                {"time": (1, None), "samples": True},
                {"time": (1, None), "relative": True},
            ],
        ],
    )
    def test_rows_as_alone(self, patches, selections):
        """Contents and loaded patches match each patch's spool alone (#1632, #1633)."""
        mixed, alone = dc.spool(patches), [dc.spool([x]) for x in patches]
        for kwargs in selections:
            mixed = mixed.select(**kwargs)
            alone = [x.select(**kwargs) for x in alone]
        got = mixed.get_contents()
        # a kind left alone keeps its dtype, as a spool of it would
        contents = [x.get_contents() for x in alone]
        contents = [x for x in contents if len(x)] or contents[:1]
        expected = pd.concat(contents, ignore_index=True)
        columns = [x for x in expected if x.endswith(("_min", "_max", "data_size"))]
        for column in columns:
            assert got[column].dtype == expected[column].dtype
            values = [
                [None if pd.isna(y) else y for y in x[column]] for x in (got, expected)
            ]
            assert values[0] == values[1]
        expected = [y for x in alone for y in x]
        assert len(mixed) == len(expected)
        assert all(x.equals(y) for x, y in zip(mixed, expected, strict=True))

    @pytest.mark.parametrize("stepless", ["numbers", "durations"])
    @pytest.mark.parametrize("kwargs", [{"samples": True}, {"relative": True}])
    def test_missing_step_kept(self, stepless, kwargs):
        """A row with no step states the missing step it did before selecting."""
        irregular = np.array([0, 1, 3, 4, 6])
        numbers = irregular * 1.0 if stepless == "numbers" else np.arange(5.0)
        durations = np.arange(5) if stepless == "numbers" else irregular
        times = (durations * np.timedelta64(1, "s"), numbers)
        patches = [
            dc.Patch(data=np.zeros(5), coords={"time": x}, dims=("time",))
            for x in times
        ]
        spool = dc.spool(patches)
        out = spool.select(time=(1, None), **kwargs)
        expected = spool.get_contents()["time_step"]
        pd.testing.assert_series_equal(out.get_contents()["time_step"], expected)


class TestMaterializedNamespaces:
    """_attrs/_coords validation on the dataframe (materialized) path."""

    def test_namespaces_and_unknown_names(self, spool):
        """Namespaced selects and unknown-name errors on a chunked spool."""
        materialized = spool.chunk(time=None)
        assert len(materialized.select(_attrs={"tag": "random"})) == len(materialized)
        # a valid _coords range narrows the materialized spool
        df = materialized.get_contents()
        t0 = df["time_min"].min()
        narrowed = materialized.select(
            _coords={"time": (t0, t0 + np.timedelta64(2, "s"))}
        )
        assert len(narrowed) <= len(materialized)
        with pytest.raises(InvalidSpoolQueryError, match="not an attribute"):
            materialized.select(_attrs={"distance": (0, 10)})
        with pytest.raises(InvalidSpoolQueryError, match="not a coordinate"):
            materialized.select(_coords={"tag": "random"})
        with pytest.raises(InvalidSpoolQueryError, match="both"):
            materialized.select(tag="random", _attrs={"tag": "random"})
        with pytest.raises(InvalidSpoolQueryError, match="neither an attribute"):
            materialized.select(nope=1)

    def test_duplicate_namespace_raises(self, spool):
        """A name in both explicit namespaces raises on either path."""
        materialized = spool.chunk(time=None)
        for target in (spool, materialized):
            with pytest.raises(InvalidSpoolQueryError, match="both _attrs and _coords"):
                target.select(_attrs={"time": (None, None)}, _coords={"time": (1, 2)})

    def test_slice_range_form(self, spool):
        """Slice selectors resolve the same on either path (#435 spec)."""
        materialized = spool.chunk(time=None)
        t0 = spool.get_contents()["time_min"].min()
        window = slice(t0, t0 + np.timedelta64(2, "s"))
        for target in (spool, materialized):
            sliced = target.select(time=window)
            tupled = target.select(time=(window.start, window.stop))
            assert len(sliced) == len(tupled)
            assert len(sliced) >= 1


class TestExistingBehaviorKept:
    """The conventional selections still work."""

    def test_attr_glob(self, spool):
        """Unix-style attr matching."""
        assert len(spool.select(tag="rand*")) == len(spool)

    def test_time_range_narrows(self, spool):
        """Plain time range selection."""
        df = spool.get_contents()
        t0 = df["time_min"].min()
        out = spool.select(time=(t0, t0 + np.timedelta64(2, "s")))
        assert len(out) == 1

    @pytest.mark.parametrize(
        "value", [(None, None), (..., ...), (None, ...), slice(None)]
    )
    def test_open_coord_range_selects_all(self, spool, value):
        """A fully open coordinate range is no filter, like Patch.select."""
        assert spool.select(time=value) == spool

    def test_open_coord_range_keeps_patches_without_it(self, random_patch):
        """A fully open range is no filter, so patches lacking it stay."""
        other = random_patch.rename_coords(time="depth")
        spool = dc.spool([random_patch, other])
        assert len(spool.select(time=(None, None))) == 2


class TestOriginalUnitsPresentation:
    """The index stores and presents envelopes in original units (#863)."""

    def test_get_contents_shows_units_beside_native_values(self):
        """Envelope columns are native and carry their unit column."""
        spool = dc.spool([dc.get_example_patch().convert_units(distance="ft")])
        df = spool.get_contents()
        assert str(df["distance_units"].iloc[0]) == "ft"
        coord = spool[0].get_coord("distance")
        assert float(df["distance_min"].iloc[0]) == pytest.approx(float(coord.min()))
        assert float(df["distance_max"].iloc[0]) == pytest.approx(float(coord.max()))

    def test_quantity_select_presents_converted_envelopes(self):
        """A metre range shows as the feet interval it selects."""
        spool = dc.spool([dc.get_example_patch().convert_units(distance="ft")])
        df = spool.select(distance=(20 * m, 60 * m)).get_contents()
        assert float(df["distance_min"].iloc[0]) == pytest.approx(65.6, abs=0.1)
        assert float(df["distance_max"].iloc[0]) == pytest.approx(196.9, abs=0.1)

    def test_degree_coordinate_stays_degrees(self):
        """The motivating case: geographic degrees never show as radians."""
        patch = dc.get_example_patch()
        values = np.linspace(-117.05, -116.9, patch.coord_shapes["distance"][0])
        patch = patch.update_coords(distance=values).set_units(distance="degrees")
        spool = dc.spool([patch])
        df = spool.get_contents()
        assert str(df["distance_units"].iloc[0]) == "deg"
        assert float(df["distance_min"].iloc[0]) == pytest.approx(-117.05)
        # a bare geographic range selects, matching Patch.select
        got = spool.select(distance=(-117.0, -116.95))
        assert len(got) == 1
        direct = patch.select(distance=(-117.0, -116.95))
        assert got[0].get_coord("distance") == direct.get_coord("distance")


class TestDurationsBesideOtherLabels:
    """A range of one kind leaves out patches of the others (#2075)."""

    seconds = np.arange(10) * np.timedelta64(1_000_000_000, "ns")
    dates = np.datetime64("2024-01-01", "ns") + seconds

    @pytest.fixture(params=(False, True), ids=("sources", "chunked"))
    def mixed(self, request):
        """Patches along durations, dates, and numbers."""
        labels = (self.seconds, self.dates, np.arange(10), np.arange(10.0))
        spool = dc.spool([dc.Patch(x, {"time": x}, ("time",)) for x in labels])
        return spool.chunk(time=None) if request.param else spool

    def test_range_in_durations(self, mixed):
        """Only durations are selected, and none outside the range."""
        (out,) = mixed.select(time=(self.seconds[2], self.seconds[4]))
        assert np.array_equal(out.get_array("time"), self.seconds[2:5])
        for first in (mixed, mixed[1:]):
            outside = first.select(time=(self.seconds[2] * 10, self.seconds[4] * 10))
            assert len(outside) == 0 == len(list(outside))

    def test_range_in_dates(self, mixed):
        """Dates select only dates, also where a range left only durations."""
        (out,) = mixed.select(time=(self.dates[2], self.dates[4]))
        assert np.array_equal(out.get_array("time"), self.dates[2:5])
        durations = mixed.select(time=(self.seconds[2], self.seconds[4]))
        assert len(durations.select(time=(self.dates[2], self.dates[4]))) == 0

    @pytest.mark.parametrize("alone", (False, True))
    def test_python_durations(self, mixed, alone):
        """A `datetime.timedelta` selects what a NumPy one does (#2077)."""
        spool = dc.spool([mixed[0]]) if alone else mixed
        start, stop = (datetime.timedelta(seconds=x) for x in (2, 4))
        (out,) = spool.select(time=(start, stop))
        assert np.array_equal(out.get_array("time"), self.seconds[2:5])
        (out,) = spool.select(time=(None, stop))
        assert np.array_equal(out.get_array("time"), self.seconds[:5])

    @pytest.mark.parametrize("start", (0, 2, "NaT"))
    @pytest.mark.parametrize("stop", (5, -2))
    def test_offsets_in_durations(self, mixed, start, stop):
        """They select from dates and durations, and leave out numbers (#2077)."""
        bounds = tuple(np.timedelta64(x, "s") for x in (start, stop))
        expected = slice(2 if start == 2 else 0, 6 if stop == 5 else 8)
        out = mixed.select(time=bounds, relative=True)
        assert len(out) == 2
        for patch, labels in zip(out, (self.seconds, self.dates), strict=True):
            assert np.array_equal(patch.get_array("time"), labels[expected])
        assert len(out.chunk(time=None)) == 2
        # an open range is no duration
        nat = np.timedelta64("NaT", "s")
        assert len(mixed.select(time=(nat, None), relative=True)) == len(mixed)

    def test_offset_beside_a_wrong_unit(self, mixed):
        """Numbers without units don't hide that no patch can take a range."""
        bounds = (self.seconds[2], 5 * m)
        for spool in (mixed, mixed[:1]):
            with pytest.raises(UnitError, match="no units compatible"):
                spool.select(time=bounds, relative=True).get_contents()

    def test_the_error_names_the_bound_given(self, mixed):
        """It shows a `datetime.timedelta` as such."""
        bound = datetime.timedelta(seconds=2)
        for patch in mixed[1:]:
            with pytest.raises(ParameterError, match=r"datetime\.timedelta"):
                dc.spool([patch]).select(time=(bound, None))

    def test_offsets_along_numbers_alone(self, mixed):
        """Where no patch could take a duration, the selection raises (#2077)."""
        for patch in mixed[2:]:
            for bounds in ((None, self.seconds[3]), (self.seconds[2], None)):
                with pytest.raises(ParameterError, match="are numbers"):
                    dc.spool([patch]).select(time=bounds, relative=True)


class TestUnitCanonicalSelection:
    """Coordinate selection on non-SI patches (#863).

    The index stores numeric coordinate envelopes in each coordinate's
    original units, so a bare range means native units — exactly what
    `Patch.select` means by it — while quantities convert themselves to
    whatever units each stored definition uses.
    """

    @pytest.fixture(scope="class")
    def ft_patch(self):
        """An example patch with distance in feet (0..~984 ft)."""
        return dc.get_example_patch().convert_units(distance="ft")

    def test_bare_numbers_are_native_units(self, ft_patch):
        """(20, 60) means 20-60 ft on a feet patch, as Patch.select does."""
        spooled = dc.spool([ft_patch]).select(distance=(20, 60))[0]
        direct = ft_patch.select(distance=(20, 60))
        assert spooled.get_coord("distance") == direct.get_coord("distance")
        coord = spooled.get_coord("distance")
        assert float(coord.min()) >= 20
        assert float(coord.max()) <= 60

    def test_quantity_selector(self, ft_patch):
        """Quantity bounds select the same physical interval."""
        selected = dc.spool([ft_patch]).select(distance=(20 * m, 60 * m))
        assert len(selected.get_contents()) == 1  # no DimensionalityError
        coord = selected[0].get_coord("distance")
        assert float(coord.min()) >= 65
        assert float(coord.max()) <= 197

    def test_quantity_in_native_units(self, ft_patch):
        """Quantities in the coordinate's own units also work."""
        ft = get_quantity("ft")
        coord = (
            dc.spool([ft_patch])
            .select(distance=(100 * ft, 200 * ft))[0]
            .get_coord("distance")
        )
        assert float(coord.min()) >= 99
        assert float(coord.max()) <= 201

    def test_unitless_coords_unchanged(self):
        """Coordinates without units keep plain numeric semantics."""
        patch = dc.get_example_patch()
        coord = dc.spool([patch]).select(distance=(20, 60))[0].get_coord("distance")
        assert 20 <= float(coord.min()) and float(coord.max()) <= 60

    def test_directory_spool(self, ft_patch, tmp_path):
        """The same semantics hold for file-backed spools."""
        dc.write(ft_patch, tmp_path / "ft.h5", "dasdae")
        spool = dc.spool(tmp_path).update()
        coord = spool.select(distance=(20 * m, 60 * m))[0].get_coord("distance")
        assert float(coord.min()) >= 65
        assert float(coord.max()) <= 197

    def test_mixed_unitless_and_feet_bare(self, ft_patch):
        """A bare range trims each patch in its own native units."""
        plain = dc.get_example_patch()  # unitless distance 0..~300
        plain = plain.update_coords(
            distance=plain.get_coord("distance").set_units(None)
        )
        got = dc.spool([plain, ft_patch]).select(distance=(20, 60))
        materialized = [p.get_coord("distance") for p in got]
        assert len(materialized) == 2  # both overlap their own 20..60
        by_units = {str(c.units): c for c in materialized}
        # unitless patch: bare magnitudes applied directly
        assert float(by_units["None"].min()) >= 20
        assert float(by_units["None"].max()) <= 60
        # feet patch: 20..60 means 20..60 ft
        assert float(by_units["1 ft"].min()) >= 20
        assert float(by_units["1 ft"].max()) <= 60

    def test_mixed_unitless_and_feet_quantity(self, ft_patch):
        """A metre quantity range works across a mixed population."""
        plain = dc.get_example_patch()
        plain = plain.update_coords(
            distance=plain.get_coord("distance").set_units(None)
        )
        got = dc.spool([plain, ft_patch]).select(distance=(20 * m, 60 * m))
        assert len(got.get_contents()) == 2  # no UnitError on the unitless row
        # materializing applies the residual: the unitless coordinate reads
        # the canonical SI magnitudes bare (documented policy), the feet
        # coordinate converts.
        by_units = {str(p.get_coord("distance").units): p for p in got}
        plain_coord = by_units["None"].get_coord("distance")
        assert float(plain_coord.min()) >= 20
        assert float(plain_coord.max()) <= 60
        ft_coord = by_units["1 ft"].get_coord("distance")
        assert float(ft_coord.min()) >= 65  # 20 m == 65.6 ft
        assert float(ft_coord.max()) <= 197

    def test_scalar_coord_rejected(self, ft_patch):
        """A scalar coordinate selector is rejected eagerly, clearly."""
        with pytest.raises(InvalidSpoolQueryError, match="range selectors"):
            dc.spool([ft_patch]).select(distance=100)

    def test_value_membership_rejected(self, ft_patch):
        """A wrong-arity list is reported as a malformed range."""
        with pytest.raises(ParameterError, match="length 2 sequence"):
            dc.spool([ft_patch]).select(distance=[10, 20, 50])

    def test_chained_views(self, ft_patch):
        """Native reading holds across chained selections."""
        coord = (
            dc.spool([ft_patch])
            .select(distance=(0 * m, 90 * m))
            .select(distance=(20, 60))[0]
            .get_coord("distance")
        )
        # the quantity view keeps 0..295 ft; the bare view means feet
        assert float(coord.min()) >= 20
        assert float(coord.max()) <= 60

    def test_mixed_bare_and_quantity_bounds(self, ft_patch):
        """A bare bound stays feet beside a metre bound, as on the patch."""
        mixed = (20, 60 * m)
        direct = ft_patch.select(distance=mixed)
        via = dc.spool([ft_patch]).select(distance=mixed)[0]
        assert via.get_coord("distance") == direct.get_coord("distance")

    def test_mixed_bound_ordering_is_checked_after_conversion(self, ft_patch):
        """(100, 50*m) is a valid interval once both bounds speak feet.

        The bare bound means the coordinate's units and the quantity
        means its own, so comparing their raw magnitudes rejects a range
        the patch accepts.
        """
        value = (100, 50 * m)
        direct = ft_patch.select(distance=value)
        via = dc.spool([ft_patch]).select(distance=value)[0]
        assert via.get_coord("distance") == direct.get_coord("distance")

    def test_reversed_ranges_still_raise(self, ft_patch):
        """Bounds in one frame of reference keep their ordering check."""
        for value in ((60, 20), (60 * m, 20 * m)):
            with pytest.raises(InvalidSpoolQueryError, match="lo > hi"):
                len(dc.spool([ft_patch]).select(distance=value))

    def test_relative_excludes_dimensionally_incompatible(self, ft_patch):
        """A relative metre window drops a seconds coordinate, as absolute does."""
        seconds = ft_patch.set_units(distance="s")
        spool = dc.spool([ft_patch, seconds])
        out = spool.select(distance=(1 * m, 2 * m), relative=True)
        assert len(out) == len(out.get_contents()) == len(list(out)) == 1
        assert str(out[0].get_coord("distance").units) == "1 ft"

    def test_relative_only_unitless_survive_incompatible_units(self, ft_patch):
        """When no stored unit fits, only unitless definitions stay candidates."""
        seconds = ft_patch.set_units(distance="s")
        plain = ft_patch.update_coords(
            distance=ft_patch.get_coord("distance").set_units(None)
        )
        out = dc.spool([seconds, plain]).select(distance=(1 * m, 2 * m), relative=True)
        contents = out.get_contents()
        assert len(out) == len(contents) == 1
        assert contents["distance_units"].isna().all()
        # A unitless coordinate cannot answer a metre offset. The patch-level
        # selection says so, and the spool passes that through rather than
        # silently treating the magnitude as native.
        with pytest.raises(UnitError):
            list(out)

    def test_chunk_of_selected_view_converts_plan(self, ft_patch):
        """Chunking after a quantity select trims the converted interval."""
        sel = dc.spool([ft_patch]).select(distance=(20 * m, 60 * m))
        out = sel.chunk(distance=None)
        coord = out[0].get_coord("distance")
        assert float(coord.min()) >= 65.5  # 20 m in ft
        assert float(coord.max()) <= 197.0  # 60 m in ft

    def test_chunked_spool_keeps_units(self, ft_patch):
        """A derived (chunked) view still reports original units."""
        df = dc.spool([ft_patch]).chunk(distance=None).get_contents()
        assert str(df["distance_units"].iloc[0]) == "ft"

    def test_directory_spool_units_column(self, ft_patch, tmp_path):
        """The persisted directory index presents units too."""
        dc.write(ft_patch, tmp_path / "ft.h5", "dasdae")
        df = dc.spool(tmp_path).update().get_contents()
        assert str(df["distance_units"].iloc[0]) == "ft"

    def test_union_of_mixed_unit_spools(self):
        """A union keeps each member's native units and semantics."""
        pm = dc.get_example_patch().set_units(distance="m")
        pf = pm.convert_units(distance="ft")
        union = dc.spool([pm]) + dc.spool([pf])
        units = set(union.get_contents()["distance_units"])
        assert units == {"m", "ft"}
        for patch in union.select(distance=(20, 60)):
            coord = patch.get_coord("distance")
            assert float(coord.min()) >= 20
            assert float(coord.max()) <= 60

    def test_mixed_unit_archive(self):
        """Bare selects per-file native intervals; a quantity selects one."""
        pm = dc.get_example_patch().set_units(distance="m")
        pf = pm.convert_units(distance="ft")
        sp = dc.spool([pm, pf])
        for patch in sp.select(distance=(20, 60)):
            coord = patch.get_coord("distance")
            assert float(coord.min()) >= 20
            assert float(coord.max()) <= 60
        for patch in sp.select(distance=(20 * m, 60 * m)):
            coord = patch.get_coord("distance").convert_units("m")
            assert float(coord.min()) >= 19.9
            assert float(coord.max()) <= 60.1

    @pytest.mark.parametrize("in_file", [False, True])
    def test_boolean_coordinate_refused(self, in_file, tmp_path):
        """A coordinate of booleans is named as one, and whole numbers select."""
        kept = np.array([True, True, False, True])
        coords = {"time": np.arange(4), "kept": ("time", kept)}
        patch = dc.Patch(np.arange(4), coords, ("time",))
        spool = dc.spool(patch)
        if in_file:
            patch.io.write(tmp_path / "patch.h5", "dasdae")
            spool = dc.spool(tmp_path).update(progress=None)
        for query in ({"kept": (True, True)}, {"_coords": {"kept": (1, 1)}}):
            with pytest.raises(InvalidSpoolQueryError, match="labels are booleans"):
                spool.select(**query)
        with pytest.raises(InvalidSpoolQueryError, match="neither an attribute"):
            spool.select(keep=(True, True))
        numbers = dc.spool(patch.update_coords(kept=("time", kept.astype(int))))
        assert numbers.select(kept=(1, 1))[0].data.tolist() == [0, 1, 3]

    def test_boolean_mask_selectors_rejected(self, ft_patch):
        """Sample masks are patch-level only; the spool points at map()."""
        coord = ft_patch.get_coord("distance")
        mask = np.zeros(len(coord), dtype=bool)
        mask[:5] = True
        with pytest.raises(InvalidSpoolQueryError, match="boolean sample"):
            dc.spool([ft_patch]).select(distance=mask)
        with pytest.raises(InvalidSpoolQueryError, match="boolean sample"):
            dc.spool([ft_patch]).select(distance=list(mask))
        # the per-patch escape hatch still works
        got = ft_patch.select(distance=mask)
        assert len(got.get_coord("distance")) == 5


class TestQuantityDimensionality:
    """Quantity queries keep their dimensionality end to end (review P1)."""

    @pytest.fixture()
    def mixed_unit_spool(self):
        """Two patches whose distance coords are metres and seconds."""
        p_m = dc.get_example_patch()
        p_s = p_m.update_coords(
            distance=p_m.get_coord("distance").set_units("s")
        ).update_attrs(history=[])
        return dc.spool([p_m, p_s])

    def test_incompatible_coord_excluded(self, mixed_unit_spool):
        """A metre query never returns (or trims) a seconds coordinate."""
        out = mixed_unit_spool.select(_coords={"distance": (1 * m, 2 * m)})
        patches = list(out)
        assert len(patches) == 1
        units = get_quantity(str(patches[0].get_coord("distance").units))
        assert units.dimensionality == m.dimensionality

    def test_all_incompatible_raises(self):
        """A query incompatible with every stored unit raises UnitError."""
        p_s = dc.get_example_patch().update_coords(
            distance=dc.get_example_patch().get_coord("distance").set_units("s")
        )
        spool = dc.spool([p_s])
        with pytest.raises(UnitError, match="no units compatible"):
            spool.select(_coords={"distance": (1 * m, 2 * m)}).get_contents()


class TestLazyOrderAndWindow:
    """sort/slice/array selection are lazy Selection specs (D2)."""

    def test_sort_is_lazy_and_ordered(self, tmp_path_factory):
        """
        Sorting composes a spec; realization returns ordered rows.

        A performance guard (rule C): that the sort stayed lazy shows only
        in the catalog's view state.
        """
        patches = list(dc.get_example_spool("random_das"))
        spool = dc.spool(list(reversed(patches)))
        out = spool.sort("time")
        assert not out._catalog.is_view or out._catalog._order is not None
        df = out.get_contents()
        assert df["time_min"].is_monotonic_increasing
        assert list(out) == patches

    def test_slice_is_lazy_window(self):
        """
        Slicing keeps the catalog state and correct membership.

        A performance guard (rule C): that the slice stayed a lazy window
        shows only in the catalog's id membership.
        """
        patches = list(dc.get_example_spool("random_das"))
        spool = dc.spool(patches)
        part = spool[1:]
        assert part._catalog._ids is not None  # lazy id membership
        assert len(part) == len(patches) - 1
        assert list(part) == patches[1:]

    def test_select_after_slice_filters_within_window(self):
        """D2 composition: predicates apply inside the window."""
        patches = list(dc.get_example_spool("random_das"))
        spool = dc.spool(patches)
        t0 = patches[0].get_coord("time").min()
        # the first patch is outside the window, so selecting its time
        # range inside the window matches nothing
        windowed = spool[1:]
        assert len(windowed.select(time=(None, t0 + np.timedelta64(1, "s")))) == 0

    def test_slice_of_slice_composes(self):
        """Windows compose arithmetically."""
        patches = list(dc.get_example_spool("random_das"))
        part = dc.spool(patches)[1:][1:]
        assert list(part) == patches[2:]

    def test_sorted_spool_slice(self):
        """A slice of a sorted view respects the sort order."""
        patches = list(dc.get_example_spool("random_das"))
        spool = dc.spool(list(reversed(patches)))
        first = spool.sort("time")[0:1]
        assert list(first) == patches[0:1]

    def test_split_parts_pickle_small(self):
        """split() windows keep map() payloads at member size."""
        base = dc.get_example_patch()
        rng = np.random.default_rng(0)
        patches = [base.new(data=rng.random(base.shape)) for _ in range(5)]
        spool = dc.spool(patches)
        parts = list(spool.split(size=1))
        assert len(parts) == 5
        payload = len(pickle.dumps(parts[0]))
        baseline = len(pickle.dumps(dc.spool([patches[0]])))
        assert payload < 2 * baseline


class TestNamespaceTagForm:
    """_attrs/_coords accept names of bare kwargs (tag form)."""

    @pytest.fixture()
    def sensor_spool(self):
        """One patch with an aux coord whose name is not an attr."""
        patch = dc.get_example_patch()
        n = patch.shape[patch.get_axis("distance")]
        return dc.spool(
            [patch.update_coords(sensor=("distance", np.arange(n, dtype=float)))]
        )

    def test_coords_tag_string(self, sensor_spool):
        """A single name tags one bare kwarg as a coordinate."""
        out = sensor_spool.select(sensor=(10, 20), _coords="sensor")
        coord = out[0].get_coord("sensor")
        assert coord.min() == 10.0
        assert coord.max() == 20.0

    def test_coords_tag_collection(self, sensor_spool):
        """A collection of names tags several bare kwargs."""
        out = sensor_spool.select(sensor=(10, 20), _coords=["sensor"])
        assert len(out) == 1

    def test_attrs_tag_string(self, sensor_spool):
        """The attr side accepts the same tag form."""
        out = sensor_spool.select(tag="random", _attrs="tag")
        assert len(out) == 1

    def test_dict_form_unchanged(self, sensor_spool):
        """The general mapping form keeps working."""
        out = sensor_spool.select(_coords={"sensor": (10, 20)})
        assert len(out) == 1

    def test_tag_without_kwarg_raises(self, sensor_spool):
        """Tagging a name with no matching bare kwarg is an error."""
        with pytest.raises(InvalidSpoolQueryError, match="names no bare keyword"):
            sensor_spool.select(_coords="sensor")

    def test_non_string_tag_raises(self, sensor_spool):
        """Tag collections must contain strings."""
        with pytest.raises(InvalidSpoolQueryError, match="mapping of name"):
            sensor_spool.select(sensor=(1, 2), _coords=[3])

    def test_tagged_name_validates_namespace(self, sensor_spool):
        """A tagged name must belong to the claimed namespace."""
        with pytest.raises(InvalidSpoolQueryError, match="not an attribute"):
            sensor_spool.select(sensor=(1, 2), _attrs="sensor")


# plans over a spool, each loaded to its patches
PLANS = {
    "concatenate": lambda x: list(x.concatenate(time=None)),
    "chunk": lambda x: list(x.chunk(time=None)),
    "chunk_length": lambda x: list(x.chunk(time=2)),
    "concatenate_other": lambda x: list(x.concatenate(distance=None)),
}


class TestEmptiedMembers:
    """Plans drop the members a selection left without samples (#1668)."""

    @staticmethod
    def _patch(time):
        coords = {"distance": [0, 1], "time": time}
        data = np.arange(2.0 * len(time)).reshape(2, -1)
        return dc.Patch(data=data, coords=coords, dims=("distance", "time"))

    @pytest.mark.parametrize("relative", [False, True])
    @pytest.mark.parametrize("plan", list(PLANS))
    def test_all_emptied_plan_nothing(self, plan, relative):
        """A spool whose members a selection emptied plans to no outputs."""
        patches = [self._patch(np.arange(5.0) + x) for x in (0.0, 5.0)]
        spool = dc.spool(patches).select(time=(1.2, 1.4), relative=relative)
        # the selection leaves them out already (#1703)
        assert len(spool) == len(list(spool)) == 0
        assert PLANS[plan](spool) == []

    @pytest.mark.wasm_skip
    @pytest.mark.parametrize(
        "selection",
        [dict(time=(1.2, 1.4)), dict(time=(0.2, 0.3), relative=True)],
    )
    @pytest.mark.parametrize("plan", ["concatenate", "chunk", "concatenate_other"])
    def test_plan_the_rest(self, plan, selection):
        """A plan over members some emptied is the plan over the others."""
        # whole seconds, which the selection empties, beside tenths
        patches = [self._patch(np.arange(5.0)), self._patch(1 + np.arange(5) / 10)]
        got = PLANS[plan](dc.spool(patches).select(**selection))
        expected = PLANS[plan](dc.spool(patches[1:]).select(**selection))
        assert len(got) == len(expected) == 1
        assert got[0].equals(expected[0])

    def test_large_labels_keep_their_sample(self):
        """A one-sample selection on labels far from zero empties nothing."""
        patch = self._patch(1e9 + np.arange(5.0))
        spool = dc.spool([patch]).select(time=(1e9 + 2, 1e9 + 2))
        assert [x.shape for x in PLANS["chunk"](spool)] == [(2, 1)]

    @pytest.mark.wasm_skip
    @pytest.mark.parametrize("kind", ["memory", "directory"])
    @pytest.mark.parametrize("case", ["text", "durations"])
    def test_unmeasured_selection_plans(self, case, kind, tmp_path):
        """Text, and durations with no step, plan after a selection (#1687)."""
        second = np.timedelta64(1, "s")
        if case == "text":  # samples on text, as ranges refuse it
            coords = {"station": ["a", "b", "c"], "time": np.arange(4.0)}
            selections = [dict(station=(0, 2), samples=True), dict(time=(0, 1))]
        else:
            coords = {"station": ["a"], "time": np.array([0, 1, 5]) * second}
            selections = [dict(time=(0 * second, 2 * second))]
        shape = tuple(len(x) for x in coords.values())
        patch = dc.Patch(data=np.zeros(shape), coords=coords, dims=tuple(coords))
        spool = dc.spool([patch])
        if kind == "directory":
            patch.io.write(tmp_path / "p.h5", "DASDAE")
            spool = dc.spool(tmp_path).update()
        for selection in selections:
            spool = spool.select(**selection)
        (expected,) = spool
        for plan in ("chunk", "concatenate"):
            (got,) = PLANS[plan](spool)
            assert got.equals(expected)

    @pytest.mark.parametrize("relative", [False, True])
    def test_stepless_emptied_dropped(self, relative):
        """A member with no step a selection emptied is dropped by its labels."""
        patch = self._patch(np.array([0, 1, 3, 4, 6.0]))
        spool = dc.spool([patch]).select(time=(1.2, 1.4), relative=relative)
        assert PLANS["chunk"](spool) == []

    @pytest.mark.parametrize("verb", ["chunk", "concatenate"])
    def test_emptied_between_nanoseconds(self, verb):
        """A window left empty is dropped at 300 Hz too, whose step is rounded."""
        time = dc.get_coord(start=np.datetime64("2020-01-01"), step=(1, 300), shape=24)
        coords = {"time": time, "rider": ("time", np.arange(24.0))}
        spool = dc.spool([dc.Patch(np.arange(24), coords=coords, dims=("time",))])
        windows = time.values[[[8, 11], [12, 14]]]
        view = getattr(spool, verb)(time=None).cut(time=windows)
        view = view.select(time=(3, 14), samples=True)
        assert [x.data.tolist() for x in view] == [[11], []]
        for got in (view.select(rider=(0, 20)), view.load_coords()):
            assert [x.data.tolist() for x in got] == [[11]]

    @pytest.mark.wasm_skip
    @pytest.mark.parametrize("on_disk", [False, True])
    @pytest.mark.parametrize("stepped", [True, False])
    @pytest.mark.parametrize("plan", list(PLANS))
    def test_rider_emptied_dropped(self, plan, stepped, on_disk, tmp_path):
        """A member a selection on a coordinate riding a dimension emptied (#1702)."""
        depths = [[0, 10, 20, 30.0], [0, 15, 30, 45.0]]
        if not stepped:
            depths = [[0, 10, 25, 30.0], [0, 15, 25, 30.0]]
        patches = [
            dc.Patch(
                data=np.zeros((4, 4)),
                coords={"depth": ("distance", x), "time": t + np.arange(4.0)},
                dims=("distance", "time"),
            )
            for x, t in zip(depths, (0.0, 10.0), strict=True)
        ]
        spool = dc.spool(patches)
        if on_disk:
            path = dc.examples.spool_to_directory(spool, path=tmp_path)
            spool = dc.spool(path).update()
        # only the second patch has a depth from 12 to 18
        with suppress_warnings(DASCoreWarning):  # labels with no step are read
            outs = PLANS[plan](spool.select(depth=(12, 18)))
        assert outs and all(x.get_array("depth").tolist() == [15] for x in outs)


class TestUnitAttrSelection:
    """A unit attr's selector is read as units (#1761)."""

    @pytest.fixture(scope="class", params=("memory", "directory"))
    @classmethod
    def unit_spool(cls, request, tmp_path_factory):
        """Patches in strain, in m/s, and without units, tagged so."""
        base = dc.get_example_patch()
        patches = [
            base.update_attrs(data_units="strain", tag="strain"),
            base.update_attrs(data_units="m/s", tag="velocity"),
            base.update_attrs(tag="unitless"),
        ]
        if request.param == "memory":
            return dc.spool(patches)
        path = tmp_path_factory.mktemp("unit_select")
        for patch in patches:
            patch.io.write(path / f"{patch.attrs.tag}.h5", "DASDAE")
        return dc.spool(path).update(progress=None)

    @staticmethod
    def _tags(spool):
        return sorted(x.attrs.tag for x in spool)

    @pytest.mark.parametrize(
        "value", ["strain", "ϵ", get_quantity("strain"), get_unit("strain")]
    )
    def test_name_symbol_quantity(self, unit_spool, value):
        """The name, the stored symbol, a quantity and a unit select alike."""
        assert self._tags(unit_spool.select(data_units=value)) == ["strain"]
        assert self._tags(unit_spool.unselect(data_units=value)) == [
            "unitless",
            "velocity",
        ]

    @pytest.mark.parametrize(
        "value", ["m/s", "m / s", "meter/second", get_quantity("m/s")]
    )
    def test_compound_unit(self, unit_spool, value):
        """A compound unit selects in any spelling."""
        assert self._tags(unit_spool.select(data_units=value)) == ["velocity"]

    @pytest.mark.parametrize("container", [list, set, tuple, np.array])
    def test_membership(self, unit_spool, container):
        """Each member of a membership selector is read as units."""
        out = unit_spool.select(data_units=container(["strain", "meter/second", "K"]))
        assert self._tags(out) == ["strain", "velocity"]

    @pytest.mark.parametrize(
        ("value", "tags"), [("foo", []), ("", []), (1, []), ("m*", ["velocity"])]
    )
    def test_not_a_unit(self, unit_spool, value, tags):
        """A value which isn't a unit compares as before, a glob as a glob."""
        assert self._tags(unit_spool.select(data_units=value)) == tags

    def test_glob_spelling_a_unit(self, unit_spool):
        """A glob which spells a unit is read as that unit: m*s is not m / s."""
        for value in ("m*s", ["m*s"], get_quantity("m*s")):
            assert self._tags(unit_spool.select(data_units=value)) == []
        patch = dc.get_example_patch().update_attrs(extra_units="m*s")
        assert len(dc.spool([patch]).select(extra_units="m*s")) == 1

    @pytest.mark.parametrize("glob", ["m?", "m[ms]"])
    def test_glob_only_syntax(self, glob):
        """? and [ keep a glob a glob, though some unit parsers skip them."""
        base = dc.get_example_patch()
        units = ("m", "mm", "ms")
        spool = dc.spool([base.update_attrs(data_units=x, tag=x) for x in units])
        assert self._tags(spool.select(data_units=glob)) == ["mm", "ms"]

    @pytest.mark.parametrize("value", [get_quantity("ns"), [get_quantity("ns")]])
    def test_quantity_valued_attr(self, value):
        """An extra attr holding a quantity is still found by that quantity."""
        patch = dc.get_example_patch().update_attrs(
            pulse_width_units=get_quantity("ns"), tag="quantity"
        )
        out = dc.spool([patch]).select(pulse_width_units=value)
        assert self._tags(out) == ["quantity"]

    def test_other_unit_attr(self):
        """Any attr named for units is read as units, kept as given too."""
        base = dc.get_example_patch()
        patches = [
            base.update_attrs(pulse_width_units="ns", tag="symbol"),
            base.update_attrs(pulse_width_units="nanoseconds", tag="name"),
        ]
        spool = dc.spool(patches)
        assert self._tags(spool.select(pulse_width_units="nanosecond")) == ["symbol"]
        assert self._tags(spool.select(pulse_width_units="nanoseconds")) == [
            "name",
            "symbol",
        ]

    def test_reader_states_name(self):
        """A reader stating its unit by name is found by that name."""
        spool = dc.spool(fetch("febus_1.h5"))
        assert len(spool.select(data_units="nanostrain/s")) == len(spool)

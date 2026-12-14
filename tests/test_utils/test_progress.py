"""Test the progress bar."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from rich.progress import Progress

import dascore as dc
from dascore.config import config_context
from dascore.exceptions import ParameterError
from dascore.utils.progress import (
    get_progress_instance,
    get_track_length,
    track,
    validate_progress_level,
)

_DOCS = Path(__file__).resolve().parents[2] / "dascore" / "docs"


class TestGetTrackLength:
    """Tests for deciding the total a progress bar reports."""

    def test_sized_sequence_is_measured(self):
        """A sequence with no length given is measured."""
        assert get_track_length([1, 2, 3], None, 1) == 3

    def test_given_length_is_not_remeasured(self):
        """A length passed in is used as-is; the sequence is left alone."""

        class Unmeasurable(list):
            """A sequence which fails if anything asks for its length."""

            def __len__(self):
                raise AssertionError("the sequence should not be measured")

        assert get_track_length(Unmeasurable([1, 2, 3]), 10, 1) == 10

    def test_unsized_sequence_gets_no_bar(self):
        """A generator has no length to report."""
        assert get_track_length(iter([1, 2, 3]), None, 1) == 0

    def test_sized_but_unmeasurable_gets_no_bar(self):
        """A 0-d array is Sized but len() still raises on it."""
        assert get_track_length(np.array(5), None, 1) == 0

    def test_shorter_than_min_length_gets_no_bar(self):
        """A sequence below the minimum is not worth a bar."""
        assert get_track_length([1, 2], None, 5) == 0


class TestProgressBar:
    """Tests for the rich progress bar."""

    @pytest.mark.concurrency
    def test_progressbar_shows(self):
        """Undo debug patch to progress bar shows."""
        with config_context(debug=False):
            for _ in track([1, 2, 3], "testing_tracker"):
                pass

    def test_unsized_iterable(self):
        """Unsized iterables without a length just skip the progress bar."""
        with config_context(debug=False):
            assert list(track(iter([1, 2, 3]), "unsized_tracker")) == [1, 2, 3]

    def test_get_basic_progress(self):
        """Ensure we can return a basic progress bar."""
        pbar = get_progress_instance("basic")
        assert isinstance(pbar, Progress)

    def test_none_disables_the_bar(self):
        """None is the off switch, and iteration is unaffected."""
        with config_context(debug=False):
            assert list(track([1, 2, 3], "off_tracker", None)) == [1, 2, 3]

    def test_false_disables_the_bar(self):
        """False is the other off switch, and iteration is unaffected."""
        with config_context(debug=False):
            assert list(track([1, 2, 3], "off_tracker", False)) == [1, 2, 3]

    @pytest.fixture()
    def bars_fail(self, monkeypatch):
        """Make drawing any bar an error, with debug off."""

        def start(self):
            raise AssertionError("a bar was drawn")

        monkeypatch.setattr(Progress, "start", start)
        with config_context(debug=False):
            yield

    @pytest.mark.concurrency
    @pytest.mark.parametrize("level", ["standard", "basic"])
    def test_environment_variable_disables_every_bar(
        self, bars_fail, monkeypatch, level
    ):
        """DASCORE_NO_PROGRESS overrides the level a call asks for."""
        with pytest.raises(AssertionError, match="a bar was drawn"):
            list(track([1, 2, 3], "env_tracker", level))
        monkeypatch.setenv("DASCORE_NO_PROGRESS", "1")
        assert list(track([1, 2, 3], "env_tracker", level)) == [1, 2, 3]

    def test_docs_build_draws_no_bar(self, bars_fail, monkeypatch):
        """The docs project's environment file is what turns the bars off."""
        for line in (_DOCS / "_environment").read_text().splitlines():
            if line and not line.startswith("#"):
                monkeypatch.setenv(*line.split("=", 1))
        assert list(track([1, 2, 3], "docs_tracker")) == [1, 2, 3]

    def test_false_disables_the_bar_in_map(self):
        """The off switch has to survive the trip through Spool.map."""
        spool = dc.get_example_spool()
        with config_context(debug=False):
            assert len(spool.map(lambda patch: patch.shape, progress=False)) == 3

    def test_false_is_normalized_rather_than_passed_on(self):
        """Passed on unchanged it would fall through to the standard bar."""
        assert validate_progress_level(False) is None

    @pytest.mark.parametrize("bad", [True, "quiet"])
    def test_a_value_outside_the_levels_raises(self, bad):
        """Anything else would fall through to the standard bar."""
        with pytest.raises(ParameterError, match="progress must be one of"):
            list(track([1, 2, 3], "bad_tracker", bad))

    @pytest.mark.parametrize("zero", [0, 0.0, np.False_])
    def test_something_merely_equal_to_false_is_not_a_level(self, zero):
        """False is a level by identity only; zero equals it but is not one."""
        with pytest.raises(ParameterError, match="progress must be one of"):
            validate_progress_level(zero)

    def test_an_empty_spool_still_refuses_a_bad_level(self):
        """Acceptance must not depend on there being data to track."""
        client = ThreadPoolExecutor()
        try:
            with pytest.raises(ParameterError, match="progress must be one of"):
                dc.spool([]).map(lambda patch: patch, client=client, progress="quiet")
        finally:
            client.shutdown()

    def test_an_empty_spool_still_takes_the_off_switch(self):
        """False is a level, so it must be accepted on the same path."""
        client = ThreadPoolExecutor()
        try:
            assert (
                dc.spool([]).map(lambda patch: patch, client=client, progress=False)
                == []
            )
        finally:
            client.shutdown()

    def test_a_progress_instance_is_accepted(self):
        """A caller's own bar is not a level, and is still allowed."""
        with config_context(debug=False):
            assert list(track([1, 2, 3], "own_tracker", Progress())) == [1, 2, 3]

    def test_basic_progress_refresh_rate_comes_from_config(self, monkeypatch):
        """The basic progress bar should honor the configured refresh rate."""
        seen = {}

        class DummyProgress:
            def __init__(self, *_args, **kwargs):
                seen.update(kwargs)

        monkeypatch.setattr("dascore.utils.progress.Progress", DummyProgress)
        with config_context(progress_basic_refresh_per_second=0.5):
            get_progress_instance("basic")
        assert seen["refresh_per_second"] == 0.5

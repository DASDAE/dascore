"""Configuration for all visualization tests."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pytest

import dascore as dc


@pytest.fixture(scope="function", autouse=True)
def close_figures():
    """Close all figures after each test."""
    yield
    plt.close("all")


@pytest.fixture(autouse=True)
def shown(monkeypatch) -> list:
    """Record what `show=True` shows, rather than trying to show it.

    Agg makes the backend headless; this is what keeps `plt.show()` from
    warning that the canvas is non-interactive, and it gives a test asking
    whether `show=True` reached the call something to assert.

    It records rather than forwarding even under --pdb: a real show on an
    interactive backend blocks until the window is closed, once per viz
    test. At a breakpoint, `plt.gcf().show()` displays the figure in hand.
    """
    calls = []
    monkeypatch.setattr(plt, "show", lambda *args, **kwargs: calls.append(kwargs))
    return calls


@pytest.fixture(scope="session")
def make_text_patch():
    """Return a function making a patch of text rows, none in sorted order."""

    def make(rows: int, samples: int = 20) -> dc.Patch:
        numbers = np.roll(np.arange(rows), rows // 2)
        time = dc.get_coord(start=0.0, step=0.1, shape=(samples,))
        coords = {
            "sensor": np.array([f"UU.S{x:03d}.HHZ" for x in numbers], dtype="U12"),
            "time": time,
            "kind": ("sensor", np.array(["odd" if x % 2 else "even" for x in numbers])),
            "x": ("sensor", np.arange(rows, dtype=float)),
        }
        data = np.outer(np.arange(1, rows + 1), np.sin(time.values))
        return dc.Patch(data=data, coords=coords, dims=("sensor", "time"))

    return make


@pytest.fixture(scope="session")
def get_names():
    """Return a function giving the names shown within an axis, by position."""

    def get(axis) -> dict[float, str]:
        axis.axes.figure.canvas.draw()
        low, high = sorted(axis.get_view_interval())
        ticks = zip(axis.get_ticklocs(), axis.get_ticklabels(), strict=True)
        shown = [(x, y.get_text()) for x, y in ticks if low <= x <= high]
        assert len({x for x, _ in shown}) == len(shown)
        return {float(x): name for x, name in shown if name}

    return get

"""
Pin DASCore's public API to its checked-in snapshot.

A failure here means a public name was added, removed, or called
differently. If that was intended, run `python scripts/public_api.py
freeze` and add a changelog line to the pull request.
"""

from __future__ import annotations

import enum
import importlib.util
import inspect
from pathlib import Path, PurePosixPath

import numpy as np
import pytest

import dascore as dc

# scripts/ is not a package, so load the snapshot script by path.
_PATH = Path(__file__).absolute().parents[1] / "scripts" / "public_api.py"
_SPEC = importlib.util.spec_from_file_location("public_api", _PATH)
public_api = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(public_api)


class _Color(enum.Enum):
    """An enum used as a default."""

    RED = 1


class _Holder:
    """A class with one member of each kind the snapshot tells apart."""

    LIMIT = 3
    ufunc = np.add

    @property
    def size(self):
        """A property, which must not run."""
        raise AssertionError

    @classmethod
    def build(cls, value=1):
        """A classmethod."""

    def run(self, a: int, *, b: Path = Path.home()) -> None:
        """A method."""


class TestSnapshot:
    """The live API matches the baseline."""

    def test_matches_baseline(self):
        """Every public name and signature is the one frozen."""
        problem = public_api.check()
        assert problem is None, problem

    def test_all_is_sorted_and_unique(self):
        """`__all__` is kept sorted, so a diff shows only what changed."""
        assert list(dc.__all__) == sorted(set(dc.__all__))

    def test_no_shadowing_names(self):
        """A star import must not replace builtins or standard modules."""
        assert not {"print", "std_warnings", "io", "warnings"} & set(dc.__all__)
        assert not hasattr(dc, "print")
        assert not hasattr(dc, "std_warnings")

    def test_annotations_is_the_loader(self):
        """`dc.annotations` is the function, not the `__future__` feature."""
        assert inspect.isfunction(dc.annotations)
        assert dc.annotations.__module__ == "dascore.core.annotation_loader"


class TestRender:
    """Entries read the same on every platform and version."""

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            ((1,), "(1,)"),
            ([1, "b"], "[1, 'b']"),
            (frozenset({"b", "a"}), "{'a', 'b'}"),
            ({"a": None}, "{'a': None}"),
            (_Color.RED, "_Color.RED"),
            (np.float64(1.0), "float64(1.0)"),
            (np.datetime64("NaT", "ns"), "datetime64(NaT)"),
            (PurePosixPath("/home/x"), "<Path>"),
            (len, "len"),
            (object(), "<object>"),
        ],
    )
    def test_default_text(self, value, expected):
        """Defaults render by value or by name, never with an address."""
        assert public_api._default_text(value) == expected

    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("size", "attribute"),
            ("build", "(value=1)"),
            ("run", "(self, a, *, b=<Path>)"),
            ("LIMIT", "constant"),
            ("ufunc", "<ufunc>"),
        ],
    )
    def test_describe_member(self, name, expected):
        """Members are described without running descriptors or annotations."""
        assert public_api.describe_member(_Holder, name) == expected

    def test_foreign_namespace_skipped(self, monkeypatch):
        """A namespace registered outside DASCore is not pinned."""
        foreign = type("Foreign", (), {"go": lambda self: None})
        registered = {**dc.Patch.get_registered_namespaces(), "foreign": foreign}
        monkeypatch.setattr(dc.Patch, "get_registered_namespaces", lambda: registered)
        keys = public_api._class_entries(dc.Patch, "dascore.Patch")
        assert keys["dascore.Patch.io"] == "namespace"
        assert not any(x.startswith("dascore.Patch.foreign") for x in keys)

    def test_freeze_then_check(self, tmp_path, capsys):
        """A fresh freeze passes; a stale baseline fails with a fix."""
        path = tmp_path / "public_api.tsv"
        assert public_api.main(["freeze"], path) == 0
        assert public_api.main(["check"], path) == 0
        path.write_text(path.read_text().replace("dascore.read\t", "dascore.gone\t"))
        assert public_api.main(["check"], path) == 1
        out = capsys.readouterr().out
        assert "-dascore.gone" in out
        assert "+dascore.read" in out
        assert "public_api.py freeze" in out

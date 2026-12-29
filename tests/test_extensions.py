"""Guard the provisional extension API, including its implementer-only seams."""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

from dascore.extensions import LazyArray

# scripts/ is not a package, so load the renderer by path.
_PATH = Path(__file__).absolute().parents[1] / "scripts" / "extensions_api.py"
_SPEC = importlib.util.spec_from_file_location("extensions_api", _PATH)
_SCRIPT = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_SCRIPT)
BASELINE, render, FIX = _SCRIPT.BASELINE, _SCRIPT.render, _SCRIPT.FIX


class TestExtensions:
    """Guard engine interfaces, including their intentional private seams."""

    def test_baseline(self):
        """Changing a contract requires an explicit baseline and release-note update."""
        assert render() == BASELINE.read_text(encoding="utf-8"), FIX

    def test_missing_member(self, monkeypatch):
        """A promised member which goes missing fails the render."""
        monkeypatch.delattr(LazyArray, "chain")
        with pytest.raises(AttributeError, match="chain"):
            render()

    @pytest.mark.concurrency
    def test_import(self):
        """
        The re-exports add no optional imports or work beyond loading this module.

        A dependency may import pytest where it can, as NumPy 2.6 does for SciPy.
        """
        code = """
import importlib
import sys
sys.modules["pytest"] = None  # importing it raises, as where it isn't installed
import dascore
before = set(sys.modules)
from dascore import extensions
assert set(sys.modules) - before == {"dascore.extensions"}
for name in extensions.__all__:
    obj = getattr(extensions, name)
    assert obj is getattr(importlib.import_module(obj.__module__), name)
"""
        subprocess.run([sys.executable, "-c", code], check=True)

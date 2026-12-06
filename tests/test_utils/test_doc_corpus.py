"""Boundary checks for installed documentation sources and API inspection."""

from __future__ import annotations

from importlib.metadata import EntryPoint
from types import ModuleType, SimpleNamespace

import pytest

import dascore as dc
from dascore.utils import _doc_corpus as doc_corpus


class TestAuthoredDocuments:
    """Packaged prose becomes readable Markdown without executing examples."""

    @pytest.fixture
    def sources(self, tmp_path, monkeypatch):
        """Supply a small authored corpus without importing the full API."""
        source = tmp_path / "docs"
        source.mkdir()
        monkeypatch.setattr(doc_corpus, "DOC_PATH", source)
        monkeypatch.setattr(doc_corpus, "_api_documents", lambda: ({}, []))
        return source, tmp_path / "output"

    def test_include_and_keywords(self, sources):
        """Includes, scalar keywords, links, and unevaluated code survive the build."""
        source, output = sources
        (source / "fragment.md").write_text("Included instructions.")
        (source / "page.qmd").write_text(
            "---\ntitle: A procedure\nkeywords: filtering\n---\n"
            "{{< include fragment.md >}}\n"
            "[relative](fragment.qmd?mode=one#details)\n"
            "[absolute](/fragment.qmd)\n"
            "[directory](./)\n"
            "[unavailable](missing.qmd)\n"
            "[API](`dascore.missing.Plugin`)\n"
            "[page](`dascore/docs/fragment`#details)\n"
            "```{python}\nraise AssertionError('must not run')\n```\n"
        )
        for directory in ("api", "_site", ".quarto", "page_files"):
            path = source / directory / "stale.qmd"
            path.parent.mkdir()
            path.write_text("Do not index build output.")
        index = doc_corpus.write_corpus(output)
        assert {item["id"] for item in index["documents"]} == {"fragment", "page"}
        record = next(item for item in index["documents"] if item["id"] == "page")
        assert record["keywords"] == ["filtering"]
        text = (output / record["path"]).read_text()
        assert "Included instructions." in text
        assert "(fragment.md?mode=one#details)" in text
        assert "(fragment.md)" in text
        assert "[page](fragment.md#details)" in text
        assert "[directory](./)" in text
        assert "https://dascore.org/missing.html" in text
        assert "https://dascore.org/api/dascore.html" in text
        assert "```python\nraise AssertionError" in text

    def test_divs(self, sources):
        """Callouts keep a label, and text only for the website is left out."""
        source, output = sources
        (source / "page.qmd").write_text(
            "---\ntitle: Divs\n---\n"
            ":::{.callout-tip}\nTip text.\n:::\n"
            '::: {.content-visible when-format="html"}\n'
            ":::{.callout-note}\nWebsite only.\n:::\n:::\n"
            '::: {.content-hidden when-format="html"}\nAgents only.\n:::\n'
            "```markdown\n:::\n```\nAfter.\n"
        )
        doc_corpus.write_corpus(output)
        text = next(output.rglob("page.md")).read_text()
        assert "**Tip:**\nTip text." in text
        assert "Website only" not in text and "Note" not in text
        assert "Agents only." in text and "After." in text
        assert "```markdown\n:::\n```" in text

    @pytest.mark.parametrize(
        "body, message",
        [
            ("---\ntitle: no closing delimiter", "Unterminated"),
            ("{{< include ../outside.md >}}", "escapes"),
            ("---\njust text\n---\nBody", "mapping"),
            ("{{< include page.qmd >}}", "Circular"),
        ],
    )
    def test_invalid_source(self, sources, body, message):
        """Broken authored sources fail with specific errors."""
        source, output = sources
        (source / "page.qmd").write_text(body)
        with pytest.raises(doc_corpus.DocumentationError, match=message):
            doc_corpus.write_corpus(output)

    def test_include_beside_skills(self, sources, monkeypatch):
        """Only the skill directory may be included, not what sits beside it."""
        source, output = sources
        agents = source.parent / "agents"
        (agents / "skills").mkdir(parents=True)
        (agents / "notes.md").write_text("Private notes.")
        monkeypatch.setattr(doc_corpus, "SKILL_PATH", agents / "skills")
        (source / "page.qmd").write_text("{{< include ../agents/notes.md >}}")
        with pytest.raises(doc_corpus.DocumentationError, match="escapes"):
            doc_corpus.write_corpus(output)

    def test_included_skill(self, sources, monkeypatch):
        """A page takes its body and any metadata it lacks from an included skill."""
        source, _ = sources
        skill = source.parent / "skills" / "example" / "SKILL.md"
        skill.parent.mkdir(parents=True)
        skill.write_text(
            "---\nname: example\ndescription: From the skill\ntitle: Skill title\n"
            "---\n\nSkill procedure.\n"
        )
        monkeypatch.setattr(doc_corpus, "SKILL_PATH", skill.parent.parent)
        page = source / "page.qmd"
        page.write_text(
            "---\ntitle: Page title\n---\n\n"
            "{{< include ../skills/example/SKILL.md >}}\n"
        )
        front, body = doc_corpus._read_source(page)
        assert front == {
            "name": "example",
            "description": "From the skill",
            "title": "Page title",
        }
        assert body.strip() == "Skill procedure."

    @pytest.mark.parametrize(
        "version, ref",
        [
            ("0.2.0", "v0.2.0"),
            ("0.2.0rc1", "v0.2.0rc1"),
            ("0.2.0.dev4+gabc1234.d20260911", "abc1234"),
            ("0.2.0.dev4", "dev"),
            ("0.0.0", "dev"),
        ],
    )
    def test_hosted_images(self, sources, monkeypatch, version, ref):
        """Images stay hosted with versioned links, including without local assets."""
        source, output = sources
        page = source / "tutorial" / "page.qmd"
        page.parent.mkdir()
        page.write_text(
            "![diagram](../_static/diagram.svg?raw=1#view)\n"
            "[download](/_static/diagram.svg)\n"
            "![external](https://example.com/image.png)\n",
            encoding="utf-8",
        )
        asset = source / "_static" / "diagram.svg"
        asset.parent.mkdir()
        asset.write_text("Repository-only image", encoding="utf-8")
        monkeypatch.setattr(dc, "__version__", version)
        first = doc_corpus.write_corpus(output)
        asset.unlink()
        second = doc_corpus.write_corpus(output)
        assert first == second
        assert not (output / "_static").exists()
        text = (output / "tutorial/page.md").read_text(encoding="utf-8")
        base = f"https://raw.githubusercontent.com/DASDAE/dascore/{ref}/dascore/docs"
        assert f"![diagram]({base}/_static/diagram.svg?raw=1#view)" in text
        assert f"[download]({base}/_static/diagram.svg)" in text
        assert "![external](https://example.com/image.png)" in text


class TestApiInspection:
    """Only supported owned objects and modules are inspected."""

    @pytest.fixture
    def isolated_api(self, monkeypatch):
        """Use controlled modules and avoid loading file-format entry points."""
        monkeypatch.setattr(doc_corpus, "_API_PACKAGES", ())
        monkeypatch.setattr(doc_corpus, "_API_MODULES", ("dascore.doc_probe",))
        distribution = SimpleNamespace(
            entry_points=[
                EntryPoint(
                    name="unused",
                    value="not_installed:Format",
                    group="dascore.fiber_io",
                )
            ]
        )
        monkeypatch.setattr(
            doc_corpus.metadata, "distribution", lambda name: distribution
        )

    def test_uninspectable(self, isolated_api, monkeypatch):
        """Missing signatures and wrapped callable objects do not crash inspection."""
        module = ModuleType("dascore.doc_probe")

        class NoSignature:
            __signature__ = "not a signature"

        class Callable:
            def __call__(self):
                raise AssertionError("must not run")

        NoSignature.__module__ = Callable.__module__ = module.__name__
        NoSignature.__qualname__ = "NoSignature"

        def wrapped():
            raise AssertionError("must not run")

        wrapped.__wrapped__ = Callable()
        module.NoSignature = NoSignature
        module.wrapped = wrapped
        monkeypatch.setattr(doc_corpus, "import_module", lambda name: module)
        records, omitted = doc_corpus._api_documents()
        assert "dascore.doc_probe.NoSignature" in records
        assert "signature" not in records["dascore.doc_probe.NoSignature"]["body"]
        assert "dascore.doc_probe.wrapped" not in records
        assert not omitted

    @pytest.mark.parametrize("missing", ["optional_driver", "dascore.internal"])
    def test_missing_module(self, isolated_api, monkeypatch, missing):
        """Missing optional dependencies are reported; broken package imports fail."""

        def unavailable(name):
            raise ModuleNotFoundError(name=missing)

        monkeypatch.setattr(doc_corpus, "import_module", unavailable)
        if missing.startswith("dascore"):
            with pytest.raises(ModuleNotFoundError):
                doc_corpus._api_documents()
        else:
            records, omitted = doc_corpus._api_documents()
            assert not records
            assert omitted == ["dascore.doc_probe: missing optional_driver"]

    def test_private_modules(self, isolated_api, tmp_path, monkeypatch):
        """
        Private package subtrees and helper modules are excluded before import,
        so a private module which fails when run is never run.
        """
        for name in ("core/_private/helper.py", "core/_helper.py"):
            path = tmp_path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("raise AssertionError('must not run')")
        (tmp_path / "core/public.py").write_text("")
        monkeypatch.setattr(doc_corpus, "PACKAGE_PATH", tmp_path)
        monkeypatch.setattr(doc_corpus, "_API_MODULES", ())
        monkeypatch.setattr(doc_corpus, "_API_PACKAGES", ("core",))

        def import_owned(name):
            """Import a module of the temporary package by running its file."""
            module = ModuleType(name)
            path = tmp_path.joinpath(*name.split(".")[1:]).with_suffix(".py")
            exec(path.read_text(), vars(module))
            return module

        monkeypatch.setattr(doc_corpus, "import_module", import_owned)
        records, _ = doc_corpus._api_documents()
        assert list(records) == ["module:dascore.core.public"]

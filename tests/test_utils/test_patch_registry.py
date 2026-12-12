"""Tests for naming, resolving and identifying patch functions."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import Field

import dascore as dc
import dascore.utils.patch_registry as registry_module
from dascore.exceptions import ParameterError
from dascore.units import get_quantity
from dascore.utils.patch_registry import (
    _bind,
    _identifying_tag,
    call_operation_id,
    patch_function_tag,
    register_patch_function,
    resolve_patch_function,
)


@dc.patch_function()
def registry_test_scaled(patch, factor=2.0):
    """Scale a patch, for the tests which need a function of our own."""
    return patch.new(data=patch.data * factor)


@dc.patch_function()
def registry_test_field_default(patch, value=Field(default=7)):
    """Take a parameter whose default is spelled as a pydantic Field."""
    return patch.update_attrs(seen=value)


@dc.patch_function()
def registry_test_leading_then_group(patch, first, *rest, flag=False):
    """Take one named argument, then a group of them."""
    return patch.update_attrs(seen=f"{first}{rest}{flag}")


@dc.patch_function(version="1.0")
def registry_test_versioned(patch, factor=1):
    """Do nothing, at the version it is declared."""
    return patch


@pytest.fixture()
def own_registry(monkeypatch):
    """Work against a copy of the registry, so a tag left behind changes nothing."""
    monkeypatch.setattr(
        registry_module, "_REGISTERED", dict(registry_module._REGISTERED)
    )
    monkeypatch.setattr(registry_module, "_AMBIGUOUS", {})


class TestTags:
    """A tag names a function: bare for DASCore, namespaced otherwise."""

    def test_a_dascore_function_is_bare(self):
        """DASCore's own are unqualified."""
        assert patch_function_tag(dc.proc.normalize) == "normalize"

    def test_our_own_is_namespaced_by_its_package(self):
        """A function defined here is `tests:name`."""
        assert patch_function_tag(registry_test_scaled) == (
            "tests:registry_test_scaled"
        )
        assert resolve_patch_function("tests:registry_test_scaled") is (
            registry_test_scaled
        )

    def test_a_function_with_no_name(self):
        """A callable object has no `__name__`, so it takes no tag."""

        class Callable:
            """A callable object."""

            __qualname__ = "Callable"

            def __call__(self, patch):
                """Do nothing."""
                return patch

        assert patch_function_tag(Callable()) is None

    def test_a_plugin_never_resolves_to_dascores(self, own_registry):
        """A package's `normalize` is its own and cannot shadow DASCore's."""

        def normalize(patch, factor=1):
            """Share a name with a core patch function."""
            return patch

        normalize.__module__ = "myplugin.filters"
        normalize.__qualname__ = "normalize"
        tagged = dc.patch_function()(normalize)
        assert patch_function_tag(tagged) == "myplugin:normalize"
        assert resolve_patch_function("normalize") is dc.proc.normalize
        assert resolve_patch_function("myplugin:normalize") is tagged

    @pytest.mark.concurrency
    def test_a_deferred_function_resolves_in_a_fresh_process(self):
        """Nothing has imported `dascore.viz`; the sweep is what finds it."""
        code = (
            "import sys, dascore; "
            "assert 'dascore.viz' not in sys.modules; "
            "from dascore.utils.patch_registry import resolve_patch_function; "
            "assert resolve_patch_function('waterfall').__name__ == 'waterfall'; "
            "assert 'dascore.viz' in sys.modules"
        )
        subprocess.run(
            [sys.executable, "-c", code], check=True, timeout=120, capture_output=True
        )


class TestTheRegistry:
    """Two functions may not claim one tag."""

    @pytest.fixture(autouse=True)
    def _own(self, own_registry):
        """Every test here works against a copy."""

    def test_a_tag_the_sweep_finds(self, monkeypatch):
        """A tag missing until the install has been swept still resolves."""

        def late(patch):
            """Arrive only once the sweep has run."""
            return patch

        monkeypatch.setattr(registry_module, "_swept", False)
        monkeypatch.setattr(
            registry_module,
            "_sweep_patch_functions",
            lambda: registry_module._REGISTERED.update({"swept:late": late}),
        )
        assert resolve_patch_function("swept:late") is late

    def test_two_dascore_functions_may_not_share_a_tag(self):
        """DASCore's own tags are its own to keep unique."""

        def normalize(patch):
            """Claim a tag DASCore already uses."""
            return patch

        normalize.__module__ = "dascore.somewhere"
        normalize.__qualname__ = "normalize"
        with pytest.raises(ParameterError, match="claim the tag"):
            register_patch_function(normalize)

    def test_two_plugins_may_not_resolve_one_tag(self):
        """Both import, but the tag no longer resolves to either."""

        def denoise(patch):
            """Claim a tag another package also claims."""
            return patch

        denoise.__module__ = "pkga.filters"
        denoise.__qualname__ = "denoise"
        assert register_patch_function(denoise) == "pkga:denoise"

        def other(patch):
            """The other function of the same name."""
            return patch

        other.__module__ = "pkga.elsewhere"
        other.__name__ = other.__qualname__ = "denoise"
        with pytest.warns(UserWarning, match="claim the tag"):
            register_patch_function(other)
        with pytest.raises(ParameterError, match="names two functions"):
            resolve_patch_function("pkga:denoise")

    def test_a_module_re_imported_keeps_its_entry(self):
        """A reload makes a new function object at the same path."""

        def first(patch):
            """The function before a reload."""
            return patch

        def second(patch):
            """The same function after it."""
            return patch

        for func in (first, second):
            func.__module__ = "reloaded.filters"
            func.__name__ = func.__qualname__ = "denoise"
        assert register_patch_function(first) == "reloaded:denoise"
        assert register_patch_function(second) == "reloaded:denoise"
        assert resolve_patch_function("reloaded:denoise") is second

    @pytest.mark.parametrize(
        ("name", "match"),
        [
            ("not_a_patch_function", "DASCore defines none"),
            ("get_axis", "DASCore defines none"),
            ("nosuchpkg:denoise", "install nosuchpkg"),
            ("__main__:my_filter", "script or a notebook"),
        ],
    )
    def test_an_unknown_tag(self, name, match):
        """A tag nothing registers says what is missing."""
        with pytest.raises(ParameterError, match=match):
            resolve_patch_function(name)

    def test_an_unknown_tag_names_its_module(self):
        """Where the function was defined, when that is known."""
        with pytest.raises(ParameterError, match=r"defined in nosuchpkg\.filters"):
            resolve_patch_function("nosuchpkg:denoise", "nosuchpkg.filters")


class TestBinding:
    """Two spellings of one call are one mapping."""

    def test_positional_and_keyword(self):
        """Which is what binding against the signature is for."""
        expected = {"dim": "time"}
        assert _bind(dc.proc.normalize, ("time",), {}) == expected
        assert _bind(dc.proc.normalize, (), {"dim": "time"}) == expected

    def test_a_restated_default_is_left_out(self):
        """Passing a default is the call which leaves it out."""
        bound = _bind(dc.proc.normalize, ("time",), {"norm": "l2", "samples": False})
        assert bound == {"dim": "time"}
        assert _bind(dc.proc.normalize, ("time",), {"norm": "l1"})["norm"] == "l1"

    def test_a_star_args_group(self):
        """A `*args` group is one entry holding the tuple it is."""
        assert _bind(dc.proc.transpose, ("time", "distance"), {}) == {
            "dims": ("time", "distance")
        }

    def test_an_extra_is_kept_by_name(self):
        """A dimension the signature does not name is bound under its own."""
        bound = _bind(dc.proc.pass_filter, (), {"time": (10, 100)})
        assert bound == {"time": (10, 100)}

    def test_a_field_default(self):
        """A default spelled as a pydantic Field is the value it holds."""
        assert _bind(registry_test_field_default, (), {}) == {}
        assert _bind(registry_test_field_default, (), {"value": 7}) == {}
        assert _bind(registry_test_field_default, (), {"value": 8}) == {"value": 8}

    def test_an_extra_which_collides_with_a_parameter(self):
        """`append_dims(patch, *empty_dims, **kwargs)` given `empty_dims=3`."""
        with pytest.raises(ParameterError, match="both as a parameter"):
            _bind(dc.proc.append_dims, ("a",), {"empty_dims": 3})

    def test_an_extra_named_for_an_omitted_positional(self):
        """`f(p, 2)` and `f(p, factor=2)` are two calls, not one mapping."""

        @dc.patch_function()
        def transform(patch, factor=1, /, **kwargs):
            """Scale, and add an extra which shares the scale's name."""
            return patch.new(data=patch.data * factor + kwargs.get("factor", 0))

        assert _bind(transform, (2,), {}) == {"factor": 2}
        with pytest.raises(ParameterError, match="both as a parameter"):
            _bind(transform, (), {"factor": 2})

    def test_an_argument_the_signature_rejects(self):
        """An argument the function does not take is refused."""
        with pytest.raises(ParameterError, match="cannot be called that way"):
            _bind(dc.proc.normalize, (), {"dim": "time", "not_a_parameter": 1})

    def test_a_call_to_an_untagged_function_says_which(self):
        """A function with no tag is named in the message by where it lives."""

        @dc.patch_function()
        def local(patch, factor):
            """Need one argument."""
            return patch

        with pytest.raises(ParameterError, match=r"\.local cannot be called"):
            _bind(local, (), {"nope": 1})

    def test_a_positional_before_a_star_args_group(self):
        """A leading positional and a `*args` group bind to their names."""
        func = registry_test_leading_then_group
        bound = _bind(func, (1, 2, 3), {"flag": True})
        assert bound == {"first": 1, "rest": (2, 3), "flag": True}


class TestCallOperationId:
    """The operation id a call carries."""

    def test_an_argument_it_cannot_encode(self, random_patch):
        """An argument the encoder refuses costs a derived id, not the call."""
        deep = {}
        deep["self"] = deep

        @dc.patch_function()
        def takes_anything(patch, thing=None):
            """Accept whatever it is given, and change the patch."""
            return patch.new(data=patch.data)

        out = takes_anything(random_patch, thing=deep)
        # New data never keeps its input's id, and no two runs share one.
        assert out.attrs.data_id not in ("", random_patch.attrs.data_id)
        again = takes_anything(random_patch, thing=deep)
        assert again.attrs.data_id != out.attrs.data_id
        assert out.attrs.origin_id == random_patch.attrs.origin_id

    def test_the_version_is_part_of_it(self, monkeypatch):
        """An operation at a new version is a new operation."""
        before = call_operation_id(registry_test_versioned, (), {})
        monkeypatch.setattr(registry_test_versioned, "__version__", "2.0")
        assert call_operation_id(registry_test_versioned, (), {}) != before

    def test_the_name_is_part_of_it(self):
        """Two operations given the same arguments are still two."""
        assert call_operation_id(
            dc.proc.demean, (), {"dim": "time"}
        ) != call_operation_id(dc.proc.demedian, (), {"dim": "time"})

    def test_equal_quantities_are_two_calls(self):
        """Pint hashes 1 m and 100 cm alike; the cache must not merge them."""
        one_meter, hundred_cm = get_quantity("1 m"), get_quantity("100 cm")
        assert hash(one_meter) == hash(hundred_cm)
        first = call_operation_id(dc.proc.select, (), {"distance": one_meter})
        second = call_operation_id(dc.proc.select, (), {"distance": hundred_cm})
        assert first != second
        assert call_operation_id(dc.proc.select, (), {"distance": one_meter}) == first

    def test_a_script_function_is_its_source(self, own_registry):
        """Two scripts' `clean` share a tag, but not an operation id."""

        def first(patch, factor=1):
            return patch.new(data=patch.data * 2)

        def second(patch, factor=1):
            return patch.new(data=patch.data * 3)

        made = []
        for func in (first, second):
            func.__module__ = "__main__"
            func.__name__ = func.__qualname__ = "clean"
            made.append(dc.patch_function()(func))
        assert patch_function_tag(made[0]) == "__main__:clean"
        assert _identifying_tag(made[0]) is None
        assert resolve_patch_function("__main__:clean") is made[1]
        ids = [call_operation_id(x, (), {"factor": 2}) for x in made]
        assert ids[0] != ids[1]
        assert ids[0] == call_operation_id(made[0], (2,), {})

    def test_a_mutated_default_is_another_call(self):
        """A function named by its source is named by its defaults as they are now."""

        @dc.patch_function()
        def scaled(patch, factors=[2]):
            """Scale by a default which can be mutated."""
            return patch

        before = call_operation_id(scaled)
        scaled.raw_function.__defaults__[0][0] = 3
        assert call_operation_id(scaled) != before

    @pytest.mark.concurrency
    def test_an_edited_script_changes_the_data_id(self, tmp_path):
        """Run as a script, an edited body is a new `data_id`; the same one is not."""
        script = (
            "import dascore as dc\n"
            "@dc.patch_function()\n"
            "def clean(patch):\n"
            "    return patch.new(data=patch.data * {})\n"
            "print(clean(dc.get_example_patch().pin_id()).attrs.data_id)\n"
        )

        def data_id(name, factor):
            """Run the script with one body and return its result's data_id."""
            path = tmp_path / f"{name}.py"
            path.write_text(script.format(factor))
            cmd = [sys.executable, "-W", "ignore", str(path)]
            # The dascore under test, not whichever one is installed.
            env = dict(os.environ, PYTHONPATH=str(Path(dc.__file__).parents[1]))
            run = subprocess.run(
                cmd, check=True, timeout=120, capture_output=True, text=True, env=env
            )
            return run.stdout.split()[-1]

        doubled = data_id("first", 2)
        assert doubled != data_id("edited", 3)
        assert doubled == data_id("again", 2)

    @pytest.mark.parametrize(
        ("func", "args", "kwargs", "expected"),
        [
            ("abs", (), {}, "e892afd399ab1b60b387f1c28ce7e5e5"),
            (
                "pass_filter",
                (),
                {"time": (10, 100)},
                "abc1c65378f06302cbee223df35edd0d",
            ),
            ("transpose", ("time", "distance"), {}, "b4413ada5fe424cf0f227062c5e1f6b1"),
        ],
    )
    def test_it_is_stable(self, func, args, kwargs, expected):
        """An operation id written down last week names the same call today."""
        assert call_operation_id(getattr(dc.proc, func), args, kwargs) == expected

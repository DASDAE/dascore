"""
Pin DASCore's public API: python scripts/public_api.py freeze|check.

The baseline lists each public name with how it is called: a signature, or
`class`, `module`, `namespace`, `attribute` or `constant`. It covers
`dascore.__all__`, the public names of `MODULES`, and the public members of
`Patch` and `Spool`, DASCore's own namespaces included. The extension tier
keeps its own baseline (scripts/extensions_api.py).

Signatures leave out annotations and render defaults by value or type name,
so the baseline reads the same on every Python version and platform.
"""

from __future__ import annotations

import argparse
import difflib
import enum
import functools
import inspect
from importlib import import_module
from pathlib import Path, PurePath
from types import ModuleType

import dascore as dc

BASELINE = Path(__file__).parent / "_baselines" / "public_api.tsv"
# Modules whose public names, beyond `dascore.__all__`, are pinned.
MODULES = "config examples exceptions io units utils.time warnings xarray"
_HEADER = "# DASCore's public API. Refreeze: python scripts/public_api.py freeze\n"
_FIX = "Run `python scripts/public_api.py freeze` and add a changelog line to the PR."
_PRIMITIVES = (bool, int, float, complex, str, bytes, type(None), type(...))


def _default_text(value) -> str:
    """Render a default the same way on every platform and version."""
    if isinstance(value, enum.Enum):
        return f"{type(value).__name__}.{value.name}"
    if type(value).__module__ == "numpy" and hasattr(value, "dtype"):
        # A numpy scalar: its str is stable where its repr changed in 2.0.
        return f"{type(value).__name__}({value})"
    if isinstance(value, _PRIMITIVES):
        return repr(value)
    if isinstance(value, tuple | list | set | frozenset):
        items = [_default_text(x) for x in value]
        if isinstance(value, set | frozenset):
            items = sorted(items)
        inner = ", ".join(items)
        if isinstance(value, tuple):
            return f"({inner}{',' if len(items) == 1 else ''})"
        return f"[{inner}]" if isinstance(value, list) else f"{{{inner}}}"
    if isinstance(value, dict):
        pairs = (f"{_default_text(k)}: {_default_text(v)}" for k, v in value.items())
        return f"{{{', '.join(pairs)}}}"
    if isinstance(value, PurePath):
        return "<Path>"  # Path defaults are often machine specific.
    if inspect.isclass(value) or inspect.isroutine(value):
        return getattr(value, "__qualname__", type(value).__name__)
    # Anything else by type, never by a repr which may hold an address.
    return f"<{type(value).__name__}>"


class _Default(str):
    """A default's stable text, which a signature shows unquoted."""

    __repr__ = str.__str__


def render_signature(signature: inspect.Signature) -> str:
    """Return a signature without annotations and with stable defaults."""
    empty = inspect.Parameter.empty
    params = [
        x.replace(
            annotation=empty,
            default=empty if x.default is empty else _Default(_default_text(x.default)),
        )
        for x in signature.parameters.values()
    ]
    return str(signature.replace(parameters=params, return_annotation=empty))


def describe(obj) -> str:
    """Say how an object is used: a signature, or what kind of thing it is."""
    if isinstance(obj, ModuleType):
        return "module"
    if inspect.isclass(obj):
        return "class"
    if not callable(obj):
        return "constant"
    try:
        return render_signature(inspect.signature(obj))
    except (TypeError, ValueError):
        return "callable"


def describe_member(cls, name: str) -> str:
    """Describe a class member without running its descriptor."""
    static = inspect.getattr_static(cls, name)
    if isinstance(static, property | functools.cached_property):
        return "attribute"
    if isinstance(static, classmethod | staticmethod):
        return describe(getattr(cls, name))  # Bound, so without `cls`.
    if inspect.isfunction(static) or inspect.isclass(static):
        return describe(static)
    # A callable descriptor, such as a patch ufunc, is named by its type.
    return f"<{type(static).__name__}>" if callable(static) else "constant"


def _is_defined_in(obj, module: ModuleType) -> bool:
    """
    True for what a module defines, or a package gathers from DASCore.

    A module's imports are not its API, while a package's `__init__` exists
    to re-export. Values are kept unless their type is from another library.
    """
    if isinstance(obj, ModuleType):
        return False
    origin = getattr(obj, "__module__", None) if callable(obj) else None
    if origin is None:
        return type(obj).__module__.split(".")[0] in {"builtins", "dascore"}
    if hasattr(module, "__path__"):
        return origin.split(".")[0] == "dascore"
    return origin == module.__name__


def module_names(module: ModuleType) -> list[str]:
    """Return a module's public names: its `__all__`, or what it defines."""
    names = getattr(module, "__all__", None)
    if names is None:
        public = (k for k in vars(module) if not k.startswith("_"))
        names = [k for k in public if _is_defined_in(getattr(module, k), module)]
    return sorted(names)


def _class_entries(cls, key: str) -> dict[str, str]:
    """Return a class's public members, each DASCore namespace's included."""
    out = {f"{key}.{x}": describe_member(cls, x) for x in dir(cls) if x[0] != "_"}
    for name, space in cls.get_registered_namespaces().items():
        # Plugins, tests and doc examples register namespaces of their own.
        if space.__module__.split(".")[0] != "dascore":
            continue
        out[f"{key}.{name}"] = "namespace"
        members = (x for x in dir(space) if x[0] != "_")
        out.update({f"{key}.{name}.{x}": describe_member(space, x) for x in members})
    return out


def current_api() -> dict[str, str]:
    """Return the public API, name to description."""
    out = {f"dascore.{x}": describe(getattr(dc, x)) for x in dc.__all__}
    for module in (import_module(f"dascore.{x}") for x in MODULES.split()):
        for name in module_names(module):
            out[f"{module.__name__}.{name}"] = describe(getattr(module, name))
    for cls in (dc.Patch, dc.Spool):
        out.update(_class_entries(cls, f"dascore.{cls.__name__}"))
    return out


def render() -> str:
    """Return the baseline text: one sorted name and description per line."""
    return _HEADER + "".join(f"{k}\t{v}\n" for k, v in sorted(current_api().items()))


def check(path: Path = BASELINE) -> str | None:
    """Return how the API moved off the baseline, or None if it did not."""
    old = path.read_text(encoding="utf-8").splitlines()
    new = render().splitlines()
    diff = list(difflib.unified_diff(old, new, "baseline", "current", n=0, lineterm=""))
    return "\n".join([*diff, _FIX]) if diff else None


def main(args=None, path: Path = BASELINE) -> int:
    """Run `freeze` or `check`; return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "check"))
    if parser.parse_args(args).command == "freeze":
        path.write_text(render(), encoding="utf-8")
        return 0
    problem = check(path)
    print(problem or "The public API matches the baseline.")  # noqa: T201
    return 1 if problem else 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Freeze the provisional extension contract: python scripts/extensions_api.py."""

from __future__ import annotations

import ast
import importlib.util
import inspect
import sys
from collections import defaultdict
from pathlib import Path

import dascore as dc
from dascore import extensions, testing
from dascore.core.processor import _is_dascores

BASELINE = Path(__file__).parent / "_baselines" / "extensions.tsv"
# Each of DASCore's processor classes and the keys of its plans, from the
# dtype sweep of its processor tests, which runs every operation.
PLANS = BASELINE.with_name("plans.tsv")
SWEEP = Path(__file__).parents[1] / "tests" / "test_core" / "test_processor.py"
PATCH_MEMBERS = (
    "_data _backend _source _provider _instance_id _with_backend _kernel_key _reattach"
)
META_MEMBERS = (
    "_backend _source _provider _patch_type _instance_id _kernel_key _reattach"
)
# Members promised on exports which are not interfaces; a missing one fails.
MEMBERS = {
    "ArrayBackend": (
        "_check _native from_array from_recipe from_source result_dtype run_chain"
    ),
    "GapTolerance": "from_user resolve count excess seam nearest",
    "LazyArray": "recipe chain",
    "Recipe": "from_source from_sources shape ndim dtype to_frame load",
    "Step": "processor kernel plan contract given made shape dtype arrays static "
    "key run check",
}
# Built only through their members, so no constructor is promised.
OPAQUE = {"Recipe"}
# The chunk plan columns promised, by frame; {dim} is the chunked dimension.
PLAN_COLUMNS = {
    "members": "output_id _patch_row {dim}_min {dim}_max _modified",
    "outputs": "{dim}_min {dim}_max {dim}_step",
}


class _Default:
    """Keep default values stable without annotations or object addresses."""

    def __init__(self, value):
        self.value = value

    def __repr__(self):
        value = self.value
        if type(value) in (type(None), bool, int, float, str, bytes):
            return repr(value)
        if isinstance(value, tuple | list):
            items = ", ".join(repr(_Default(x)) for x in value)
            if isinstance(value, list):
                return f"[{items}]"
            return f"({items}{',' if len(value) == 1 else ''})"
        # Other defaults (a factory sentinel today) by type, never by address.
        return f"<{type(value).__name__}>"


def _describe(obj):
    """Describe a callable or property without evaluating a descriptor."""
    obj = getattr(obj, "__func__", obj)  # a classmethod by its function
    abstract = "abstract " if getattr(obj, "__isabstractmethod__", False) else ""
    if isinstance(obj, property):
        return abstract + "property"
    if not callable(obj):
        return "attribute"
    signature = inspect.signature(obj)
    empty = inspect.Parameter.empty
    params = [
        p.replace(
            annotation=empty,
            default=empty if p.default is empty else _Default(p.default),
        )
        for p in signature.parameters.values()
    ]
    kind = "class" if inspect.isclass(obj) else "function"
    signature = signature.replace(parameters=params, return_annotation=empty)
    return abstract + kind + str(signature)


def _declarations(nodes):
    """Read interface declarations, including fields only visible to type checkers."""
    for node in nodes:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            yield node.name
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            yield node.target.id
        elif isinstance(node, ast.Assign):
            yield from (
                t.id
                for t in node.targets
                if isinstance(t, ast.Name) and t.id != "__slots__"
            )
        elif isinstance(node, ast.If):
            yield from _declarations([*node.body, *node.orelse])


def render() -> str:
    """Render interfaces, other exports, promised members and probed schemas."""
    entries = {}
    for module in (extensions, testing):
        for name in module.__all__:
            obj = getattr(module, name)
            key = f"{module.__name__}.{name}"
            entries[key] = "class (opaque)" if name in OPAQUE else _describe(obj)
            # A dataclass field with no default is not on the class.
            fields = getattr(obj, "__dataclass_fields__", {})
            for member in MEMBERS.get(name, "").split():
                # Missing must fail.
                value = fields.get(member) or inspect.getattr_static(obj, member)
                entries[f"{key}.{member}"] = _describe(value)
            if inspect.isclass(obj) and obj.__module__ == "dascore.core.interfaces":
                entries[key] += " bases=" + ",".join(b.__name__ for b in obj.__bases__)
                entries[key] += " abstract=" + ",".join(sorted(obj.__abstractmethods__))
                node = ast.parse(inspect.getsource(obj)).body[0]
                for member in _declarations(node.body):
                    value = inspect.getattr_static(obj, member, None)
                    entries[f"{key}.{member}"] = _describe(value)
    patch = dc.Patch()
    for obj, members in ((patch, PATCH_MEMBERS), (patch.drop_data(), META_MEMBERS)):
        for member in members.split():
            inspect.getattr_static(obj, member)  # Missing seams must fail.
            value = inspect.getattr_static(type(obj), member, None)
            entries[f"dascore.{type(obj).__name__}.{member}"] = _describe(value)
    # Schemas another package's code reads, from probes; a missing column fails.
    source = extensions.ArraySource.full((2, 3), 0.0)
    frame = extensions.Recipe.from_source(source).to_frame()
    dtypes = " ".join(f"{k}:{v}" for k, v in frame.dtypes.items())
    entries["dascore.extensions.Recipe.to_frame()"] = f"columns {dtypes}"
    plan = dc.get_example_spool("random_das").chunk_plan(time=4)
    for part, columns in PLAN_COLUMNS.items():
        for column in columns.split():
            getattr(plan, part).columns.get_loc(column.format(dim=plan.dim))
            entries[f"dascore.extensions.ChunkPlan.{part}[{column}]"] = "column"
    return "".join(f"{key}\t{value}\n" for key, value in sorted(entries.items()))


def render_plans(swept) -> str:
    """Render each of DASCore's processor classes swept, and its plans' keys."""
    keys = defaultdict(set)
    for op, *_, plan in swept:
        if _is_dascores(type(op)):
            keys[op.tag].update(plan)
    return "".join("\t".join([x, *sorted(keys[x])]) + "\n" for x in sorted(keys))


def _sweep():
    """Return the runs of the sweep, loading its test module by path."""
    spec = importlib.util.spec_from_file_location("_swept", SWEEP)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # In sys.modules, so pydantic resolves its classes' annotations there.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.sweep()


if __name__ == "__main__":
    BASELINE.write_text(render(), encoding="utf-8")
    PLANS.write_text(render_plans(_sweep()), encoding="utf-8")

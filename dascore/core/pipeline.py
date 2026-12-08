"""
A linear pipeline of patch operations, recorded now and run later.

See [`Pipeline`](`dascore.Pipeline`).
"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, overload

from dascore.constants import PatchMetaType, PatchType
from dascore.core.patch import Patch
from dascore.core.patch_meta import PatchMeta
from dascore.core.processor import (
    PatchProcessor,
    _checked_plan,
    _has_kernel,
    captured_operation,
)
from dascore.core.provider import providing
from dascore.exceptions import ParameterError, PatchDataError
from dascore.utils.identity import operation_context
from dascore.utils.patch import check_patch_attrs, check_patch_coords


@dataclass(frozen=True, slots=True, init=False, repr=False)
class Pipeline:
    """
    Patch operations recorded in order, to run on a patch as one.

    Every patch method written as a [`PatchProcessor`](`dascore.PatchProcessor`)
    has a pipeline method of the same name and parameters, which records
    the operation and returns a new pipeline with it appended. The pipeline
    it was called on is unchanged, so pipelines branch. Calling a pipeline
    on a patch gives what chaining the methods gives: data, attrs, history
    and ids. The steps are first checked against the patch's metadata, up
    to any whose metadata depend on the data, such as `dropna`, so a step
    which cannot run fails before any data are computed. Called on a
    [`PatchMeta`](`dascore.PatchMeta`), it returns the metadata the steps
    give, and refuses a step whose metadata depend on the data.

    Parameters
    ----------
    *steps
        Processor instances, and pipelines whose steps are spliced in.

    Examples
    --------
    >>> import dascore as dc
    >>> patch = dc.get_example_patch()
    >>> # Record the steps; nothing runs yet.
    >>> pipe = dc.Pipeline().detrend("time").pass_filter(time=(None, 10))
    >>> out = pipe(patch)
    >>> assert out == patch.detrend("time").pass_filter(time=(None, 10))
    >>> # Each method returns a new pipeline, so one can branch.
    >>> decimated = pipe.decimate(time=4)
    >>> assert len(pipe.steps) == 2 and len(decimated.steps) == 3
    >>> # On metadata alone, the metadata the steps would give.
    >>> assert decimated(patch.drop_data()).shape == decimated(patch).shape
    """

    steps: tuple[PatchProcessor, ...]

    def __init__(self, *steps: PatchProcessor | Pipeline):
        flat = []
        for step in steps:
            if not isinstance(step, PatchProcessor | Pipeline):
                msg = (
                    f"A pipeline holds patch operations, not {step!r}. Give a "
                    "processor instance or a pipeline; to add a function, "
                    "write it as a subclass of dascore.PatchProcessor."
                )
                raise ParameterError(msg)
            flat.extend(step.steps if isinstance(step, Pipeline) else (step,))
        object.__setattr__(self, "steps", tuple(flat))

    def __repr__(self) -> str:
        """Show one step per line."""
        lines = "".join(f"    {x!r},\n" for x in self.steps)
        return f"Pipeline(\n{lines})" if lines else "Pipeline()"

    def __getattr__(self, name: str) -> Callable[..., Pipeline]:
        """Refuse a name which is not a recordable patch operation."""
        # Annotated so type checkers accept the generated methods.
        msg = f"'Pipeline' object has no attribute {name!r}"
        if not name.startswith("_"):
            msg += (
                ". A pipeline records only patch operations, the methods "
                "written as processors such as detrend or pass_filter; call "
                "anything else on its result."
            )
        raise AttributeError(msg)

    def pipe(self, processor: PatchProcessor | Pipeline) -> Pipeline:
        """
        Return a new pipeline with a processor, or a pipeline's steps, appended.

        For an operation no patch method runs, such as one from another
        package.

        Examples
        --------
        >>> import dascore as dc
        >>> class Double(dc.PatchProcessor):
        ...     name = None
        ...     def kernel(self, data):
        ...         return data * 2
        >>> pipe = dc.Pipeline().detrend("time").pipe(Double())
        >>> out = pipe(dc.get_example_patch())
        """
        return Pipeline(*self.steps, processor)

    @overload
    def __call__(self, patch: PatchType) -> PatchType: ...

    @overload
    def __call__(self, patch: PatchMetaType) -> PatchMetaType: ...

    def __call__(self, patch):
        """Run the steps on a patch, or work out the metadata they give."""
        is_patch = isinstance(patch, Patch)
        planned = _dry_run(self.steps, patch.drop_data() if is_patch else patch)
        if not is_patch:
            if len(planned) < len(self.steps):
                name = type(self.steps[len(planned)]).__name__
                msg = (
                    f"{name} works out its metadata from the data, so a "
                    "pipeline holding it cannot run on metadata alone."
                )
                raise PatchDataError(msg)
            return planned[-1][0] if planned else patch
        for step in self.steps:
            patch = step.run(patch)
        return patch


def _dry_run(
    steps: tuple[PatchProcessor, ...], meta: PatchMeta
) -> tuple[tuple[PatchMeta, dict[str, Any]], ...]:
    """
    Return each step's result metadata and kernel plan, from metadata alone.

    Stops before the first step whose `reconcile` reads the data. A step
    with a kernel is taken to change the data, so it is recorded even where
    its metadata stand.
    """
    out = []
    for step in steps:
        if type(step).reconcile is not PatchProcessor.reconcile:
            break
        check_patch_coords(meta, dims=step.required_dims, coords=step.required_coords)
        check_patch_attrs(meta, step.required_attrs)
        with operation_context(), providing(meta._builds_with()):
            new, plan = step.get_metadata(meta)
            plan = _checked_plan(step, plan)
            if new is meta and not _has_kernel(type(step)):
                new = step._unchanged(meta, record=True)
            else:
                new = meta._reattach(new, step._record(meta, new, plan))
        out.append((new, plan))
        meta = new
    return tuple(out)


class _StandIn:
    """What a patch method is given in place of a patch while it is recorded."""

    __slots__ = ("_name",)

    def __init__(self, name: str):
        self._name = name

    def __getattribute__(self, item: str):
        """Refuse every read: the method must build its operation without one."""
        name = object.__getattribute__(self, "_name")
        msg = (
            f"Patch.{name} reads the patch ({item!r}) to build its operation, "
            "so a pipeline cannot record it. Build its processor and add it "
            "with Pipeline.pipe."
        )
        raise ParameterError(msg)


def _recorder(method) -> Callable[..., Pipeline]:
    """Return a pipeline method recording the operation a patch method builds."""
    stand_in = _StandIn(method.__name__)

    def record(self: Pipeline, /, *args, **kwargs) -> Pipeline:
        step = captured_operation(method, stand_in, *args, **kwargs)
        return Pipeline(*self.steps, step)

    # The patch method's module and `__wrapped__`, so the doctests and API
    # docs, which document it there, do not again here.
    assigned = ("__module__", "__name__", "__doc__")
    out: Any = functools.update_wrapper(record, method, assigned, ())
    out.__qualname__ = f"Pipeline.{method.__name__}"
    out.__signature__ = inspect.signature(method).replace(return_annotation=Pipeline)
    return out


def _add_recorders(*hosts: type) -> None:
    """Give Pipeline a recording method for each operation the hosts write."""
    methods = {
        name: func
        for host in hosts
        for name, func in vars(host).items()
        if getattr(func, "__processor__", None) is not None
    }
    own = {x for x in dir(Pipeline) if not x.startswith("_")}
    if clashes := sorted(own & set(methods)):
        msg = f"Pipeline's own {clashes} would hide the patch operations named so."
        raise ParameterError(msg)
    for name, func in methods.items():
        setattr(Pipeline, name, _recorder(func))


_add_recorders(PatchMeta, Patch)

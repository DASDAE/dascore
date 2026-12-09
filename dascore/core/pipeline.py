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

import numpy as np

from dascore._lazy.execute import Step, _converted, run_steps
from dascore.backends import ArrayBackend, LazyBackend, NumpyBackend
from dascore.constants import PatchMetaType, PatchType
from dascore.core.patch import Patch
from dascore.core.patch_meta import PatchMeta
from dascore.core.processor import (
    PatchProcessor,
    _has_kernel,
    _is_dascores,
    _load_plugins,
    captured_operation,
)
from dascore.core.provider import providing
from dascore.exceptions import ParameterError, PatchDataError
from dascore.utils.array_api import NUMPY_BACKEND, _as_numpy_dtype, warn_numpy_fallback
from dascore.utils.identity import operation_context


@dataclass(frozen=True, slots=True, init=False, repr=False, eq=False)
class Pipeline:
    """
    Patch operations recorded in order, to run on a patch as one.

    Every patch method written as a [`PatchProcessor`](`dascore.PatchProcessor`)
    has a pipeline method of the same name and parameters, which records
    the operation and returns a new pipeline with it appended. The pipeline
    it was called on is unchanged, so pipelines branch. Calling a pipeline
    on a patch runs the steps in turn, so it gives what chaining the methods
    gives: data, attrs, history and ids. Called on a
    [`PatchMeta`](`dascore.PatchMeta`), it predicts the result's metadata
    from what each step states, and refuses a step whose metadata depend on
    the data, such as `dropna`. An operation which states no change of dtype
    is taken to keep the dtype, and a step with a kernel is recorded in the
    history and ids even where the data would show it changes nothing.
    Unlike chaining, so is a step of a run planned on NumPy data or a backend's
    arrays, since a compiled run cannot show it changes nothing. Each run is
    checked against metadata before any of it computes and then handed to the
    backend's [`run_chain`](`dascore.backends.ArrayBackend.run_chain`), which
    may compile what it can of it. A step runs by itself if its metadata depend
    on the data, if its dtype is not stated (see
    [`get_dtype`](`dascore.PatchProcessor.get_dtype`)), or if another package's
    `check` may read the data. A lazy patch, data of another library with no
    backend, and data of a dtype NumPy cannot name are chained.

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

        Use it for an operation with no patch method, such as one from
        another package.

        Examples
        --------
        >>> import dascore as dc
        >>> class Twice(dc.PatchProcessor):
        ...     name = None
        ...     def kernel(self, data):
        ...         return data * 2
        >>> pipe = dc.Pipeline().detrend("time").pipe(Twice())
        >>> out = pipe(dc.get_example_patch())
        """
        return Pipeline(*self.steps, processor)

    @overload
    def __call__(self, patch: PatchType) -> PatchType: ...

    @overload
    def __call__(self, patch: PatchMetaType) -> PatchMetaType: ...

    def __call__(self, patch):
        """Run the steps on a patch, or work out the metadata they give."""
        if isinstance(patch, Patch):
            return _ran(self.steps, patch)
        for step in self.steps:
            patch = _planned(step, patch)[0]
        return patch


def _reads_data(step: PatchProcessor) -> bool:
    """Whether a step overrides `reconcile`, the hook which may read the data."""
    return type(step).reconcile is not PatchProcessor.reconcile


def _stops(step: PatchProcessor, meta: PatchMeta) -> bool:
    """Whether a run stops before a step it cannot plan from metadata alone."""
    kind = type(step)
    own = _is_dascores(kind)
    # Another package's check may read the data, so it is handed the patch.
    if _reads_data(step) or (not own and kind.check is not PatchProcessor.check):
        return True
    # The default is a guess only outside DASCore; a test checks DASCore's dtypes.
    if kind.get_dtype is PatchProcessor.get_dtype:
        return not own and _has_kernel(kind)
    return step.get_dtype(_as_numpy_dtype(meta.dtype)) is None


def _computing(patch: Patch) -> ArrayBackend | None:
    """Return the backend a patch's data compute on, or None to chain steps."""
    try:
        _as_numpy_dtype(patch.dtype)
    except TypeError:  # one NumPy cannot name, as torch's bfloat16, is unplanned
        return None
    backend = patch._backend
    if backend is None and patch._kernel_key == NUMPY_BACKEND:
        return NumpyBackend()
    # A lazy patch's steps reach `run_chain` as it loads.
    return None if isinstance(backend, LazyBackend) else backend


def _planned(step: PatchProcessor, meta: PatchMeta):
    """
    Return the metadata a step gives, its plan and its kernel.

    The metadata carry the history and ids running the step writes.
    A step's dtype is the one its `get_metadata` or `get_dtype` states. A
    step with a kernel is taken to change the data, so it is recorded even
    where its metadata are unchanged. A step which overrides `reconcile`,
    the hook which may read the data, is refused. A selection whose metadata
    are unchanged selects nothing, so is no step.
    """
    if _reads_data(step):
        msg = (
            f"{type(step).__name__} works out its metadata from the data, "
            "so a pipeline holding it cannot run on metadata alone."
        )
        raise PatchDataError(msg)
    name = None if meta._backend is None else meta._backend.name
    with operation_context(), providing(meta._builds_with()):
        step.check(meta)
        out, plan, kernel = step._prepared(meta, resolve=True, name=name)
        if out is meta and (kernel is None or step._names_windows):
            return step._unchanged(meta, record=True), plan, None
        new = meta._reattach(out, step._record(meta, out, plan))
    if kernel is not None and out._source is meta._source:
        # What a kernel made is not what the source loads, unless it says so.
        new._source = meta._source and meta._source.detach()
    return new, plan, kernel


def _ran(steps, patch: Patch) -> Patch:
    """Return a patch run through the steps, in planned runs where it can be."""
    index = 0
    while index < len(steps):
        # As chained, a step runs alone where no backend computes or no run holds it.
        backend = _computing(patch)
        if backend is not None:  # Its plugins' kernels count when `_stops` asks.
            _load_plugins(patch._kernel_key, backend.name)
        if backend is None or _stops(steps[index], patch):
            patch, index = steps[index].run(patch), index + 1
            continue
        start = meta = patch.drop_data()
        run = []
        for step in steps[index:]:
            if _stops(step, meta):
                break
            new, plan, kernel = _planned(step, meta)
            if kernel is None:
                if new.shape != meta.shape:  # It keeps the data, refused as chained.
                    new.coords.validate_data(np.broadcast_to(0, meta.shape))
            else:
                # A NumPy fallback is let through or refused now.
                if (name := _converted(step, backend)) is not None:
                    warn_numpy_fallback(name, backend._native, skip_dascore=True)
                # Given the whole of its input, as a backend runs it.
                given, made = (tuple(slice(0, n) for n in x.shape) for x in (meta, new))
                dtype = _as_numpy_dtype(new.dtype)
                run += [Step(step, kernel, plan, None, given, made, new.shape, dtype)]
            meta, index = new, index + 1
        if meta is not start:
            data = run_steps(backend, run, patch.data)
            with operation_context(), providing(meta._builds_with()):
                patch = meta.to_patch(data)
            patch._source = meta._source
        if index < len(steps):
            patch, index = steps[index].run(patch), index + 1
    return patch


def _recorder(method) -> Callable[..., Pipeline]:
    """Return a pipeline method recording the operation a patch method builds."""

    def record(self: Pipeline, /, *args, **kwargs) -> Pipeline:
        # No patch: a method body only hands its patch to `run`.
        return self.pipe(captured_operation(method, None, *args, **kwargs))

    # The patch method's `__module__` and `__wrapped__` make doctest and the
    # API docs, which cover it on the patch, skip it here.
    assigned = ("__module__", "__name__", "__doc__")
    out: Any = functools.update_wrapper(record, method, assigned, ())
    out.__qualname__ = f"Pipeline.{method.__name__}"
    out.__signature__ = inspect.signature(method).replace(return_annotation=Pipeline)
    return out


def _add_recorders(*hosts: type) -> None:
    """Give Pipeline a recording method for each operation the hosts write."""
    for host in hosts:
        for name, func in vars(host).items():
            if getattr(func, "__processor__", None) is not None:
                setattr(Pipeline, name, _recorder(func))


_add_recorders(PatchMeta, Patch)

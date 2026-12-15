"""Patch operations written as classes.

A [`PatchProcessor`](`dascore.core.processor.PatchProcessor`) subclass is a
whole operation: its fields are the parameters, `get_metadata` works out the
result's metadata and the numbers the kernel needs without touching data, and
`kernel` computes the array. Subclassing registers the operation, so the
class is written once and the patch method is a two-line body which builds
it and runs it.

One of DASCore's own operations which writes no kernel changes metadata
alone, so its method is written in [`PatchMeta`](`dascore.PatchMeta`) and
runs on a patch's metadata as readily as on the patch; one with a kernel is
written in [`Patch`](`dascore.Patch`). A class defined outside DASCore is a
method of neither -- the data-less contract is one DASCore holds itself to,
and nothing outside it can write into `Patch` -- so it declares its own
staticmethod, which is what the registry holds.

Examples
--------
>>> import dascore as dc
>>>
>>> class ScaleExample(dc.PatchProcessor):
...     '''Multiply the data by a factor.'''
...
...     name = None  # so this example claims no name of its own
...     factor: float = 2.0
...
...     def kernel(self, data):
...         return data * self.factor
>>>
>>> patch = dc.get_example_patch()
>>> out = ScaleExample(3)(patch)
>>> assert ScaleExample(3).operation_id == ScaleExample(3.0).operation_id
"""

from __future__ import annotations

import ast
import builtins
import functools
import inspect
import numbers
import sys
import textwrap
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from types import FunctionType
from typing import TYPE_CHECKING, Any, ClassVar, Self, overload

import numpy as np
from pydantic import ConfigDict
from pydantic.alias_generators import to_snake

import dascore as dc
from dascore.compat import is_array_like
from dascore.config import get_config
from dascore.constants import PatchMetaType, PatchType
from dascore.core.provider import providing
from dascore.exceptions import LazyOperationError, ParameterError
from dascore.models.base import DascoreBaseModel, model_values
from dascore.utils.array_api import (
    LAZY_BACKEND,
    _as_numpy_dtype,
    _result_dtype,
    asarray_like,
    backend_name,
    to_numpy,
    warn_numpy_fallback,
)
from dascore.utils.attrs import _values_equal
from dascore.utils.identity import (
    _without_ids,
    callable_name,
    extract_patches,
    ids_enabled,
    narrowed_data_id,
    new_id,
    operation_context,
    result_ids,
    stamp,
    warn_random_id,
)
from dascore.utils.patch import (
    _call_str,
    _maybe_add_history_str,
    attr_type,
    check_patch_attrs,
    check_patch_coords,
    check_patch_data,
)
from dascore.utils.patch_registry import (
    _identifying_tag,
    _memoized_operation_id,
    _spell,
    is_default,
    register_patch_function,
    resolve_patch_function,
)
from dascore.utils.plugins import load_backend_plugins

if TYPE_CHECKING:
    from dascore._lazy.contract import ChunkContract
    from dascore.backends import ArrayBackend
    from dascore.core.attrs import PatchAttrs

# Whether the next operation to run writes its call into history and ids.
# A bypass (`patch_function.raw_function`) clears it for the one call it
# wraps; `run` spends it, so nothing further down is affected.
_RECORD: ContextVar[bool] = ContextVar("dascore_record_call", default=True)

# Where an operation is put instead of being run, when something wants the
# operation a patch method builds rather than its result; see
# `captured_operation`.
_CAPTURE: ContextVar[list | None] = ContextVar("dascore_capture", default=None)

# The backend the operation now running is of, so that an operation it
# runs inside itself, as a window does, can be resolved under it too; see
# `running_under` and `running_name`.
_UNDER: ContextVar[ArrayBackend | None] = ContextVar("dascore_running", default=None)
# How many kernels have been registered, which a step's key holds: a kernel
# resolved as a chain runs, as a window's operation's is, may be another
# after a registration, and what was compiled before it is not reused.
_REGISTERED = [0]


@contextmanager
def running_under(backend: ArrayBackend | None):
    """Say which backend the operation run inside the block is of."""
    token = _UNDER.set(backend)
    try:
        yield
    finally:
        _UNDER.reset(token)


def running_name(data) -> str | None:
    """
    Return the name of the running operation's backend, if `data` are its arrays.

    For an operation which runs another inside its own kernel, as a window
    does: the name to resolve that other one's kernel under, so the
    backend's kernels are not passed over. None where no backend is in
    force, or the data at hand are not its arrays, as they are not once a
    fallback has made NumPy arrays of them.
    """
    backend = _UNDER.get()
    return backend.name if backend is not None and backend._owns(data) else None


class PatchProcessor(DascoreBaseModel):
    """
    An operation on a patch, written as a class.

    Subclasses declare their parameters as fields and override some of:

    - `get_metadata(meta)`: the result's metadata and the arguments `kernel`
      needs, worked out together from metadata alone. Deriving the one
      usually computes the other.
    - `get_dtype(dtype)`: the result's dtype, given the data's, used when
      `get_metadata` leaves the dtype as the data's, or None where the
      data's dtype alone does not decide it.
    - `kernel(data, **plan)`: the array computation. None of it may see a
      patch, so a chain of kernels can be compiled.
    - `numpy_kernel(data, **plan)`: a numpy, scipy or numba computation.
      NumPy data prefer it; other backends use `kernel` if available,
      otherwise convert through NumPy as the `numpy_fallback` setting
      says: with a `NumpyFallbackWarning` unless it is changed.
    - `reconcile(result, out, meta)`: the one hook which sees both halves,
      given the input metadata as well. Return
      metadata to attach the result, or a patch holding the final data.
    - `chunk_contract(dtype, plan)`: what a chunk of the output needs of
      the input, which is what lets the operation run on a lazy array.
      None, the default, says it cannot.
    - `halo(plan)`: how many samples of the input a kernel reads before
      and after a sample to fill it, where it leaves the sample empty for
      want of them, as a rolling mean leaves its first. No axis by default.

    A class whose `get_metadata` returns the same plan wherever the
    patch's coordinates start sets `position_free = True`, beside the
    method. Where its arguments decide, it writes a method instead,
    `position_free(self, dims)`, given the dimensions whose start may move.
    A class which writes `get_metadata` runs in the windows of
    [`Patch.window`](`dascore.Patch.window`), where one plan is worked out
    and run in every window, only if it says so; one which plans nothing
    need not. A class which is linear as well, as a recursive filter is,
    sets `linear = True`: its response to one impulse then says what it
    does to any data, and it runs in an
    [`Patch.impulse_window`](`dascore.Patch.impulse_window`). It promises
    too that the response spreads from the impulse along each axis on its
    own and decays away from it, as a filter's does; a probe of finite
    length cannot see a response which starts far from the impulse, or off
    the lines through it. The word is for the kernel of the class which
    says it: a subclass with a kernel of its own says it again.

    Each subclass is registered under `name` (snake case of the class name
    unless set). One of DASCore's own is reached through a method of that
    name, written in the body of `Patch` or, for an operation with no
    kernel, `PatchMeta`:

        def scale(self, factor: float = 2.0) -> Self:
            '''Multiply the data by a factor.'''
            return Scale(factor=factor).run(self)

    A real method is one a type checker, an IDE and `help` can all read,
    which a synthesized function is not, and `-> Self` is what `run`
    promises: metadata comes back metadata and a subclass comes back a
    subclass. Every field must appear among its parameters; the method may
    take more, since a body may resolve something before building the
    instance. `cls.patch_function` is that method, and carries the class's
    docstring: the parameters, notes and examples are written once, with
    the class. A class with `name = None` has no method and is registered
    nowhere, and a class outside DASCore declares a staticmethod of that
    name itself, taking the patch positionally.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    # Bump when the same fields mean a different result.
    __version__: ClassVar[str] = "1.0"
    # The registry name, and the patch method's; None for neither.
    name: ClassVar[str | None] = None
    # What the patch must hold.
    required_dims: ClassVar[tuple[str, ...] | str | None] = None
    required_coords: ClassVar[tuple[str, ...] | str | None] = None
    required_attrs: ClassVar[attr_type] = None
    # The result's data_type: None keeps the input's, "" clears it.
    data_type: ClassVar[str | None] = None
    # Whether `get_metadata` returns the same plan wherever the patch's
    # coordinates start, as one which reads only axes, lengths, steps and
    # units does. A class which writes `get_metadata` runs in the windows
    # of `Patch.window`, where one plan is run in every window, only if it
    # says so. Read from the
    # class which writes `get_metadata`, so a subclass which overrides the
    # method says so again. An operation whose arguments decide it writes
    # a method of this name instead, `position_free(self, dims)`, given the
    # dimensions whose start may move.
    position_free: ClassVar[bool] = False
    # Whether the operation is linear and acts the same at every position,
    # so its response to one impulse says what it does to any data, which
    # is what `Patch.impulse_window` measures its reach from.
    linear: ClassVar[bool] = False
    # Names of plan entries to hand a backend which compiles a chain as
    # arrays though they are not, such as a float whose new values should
    # not mean compiling again; see `dascore._lazy.execute.Step`.
    plan_arrays: ClassVar[tuple[str, ...]] = ()
    # Fields, a patch or anything else, which a kernel reads only from the
    # plan, never from the processor: a step's key leaves them out, so a
    # compiled chain is not specialized to their values. A kernel which
    # reads one from the processor runs a chain compiled for another value.
    runtime_fields: ClassVar[tuple[str, ...]] = ()
    # How a call is written into history: "full", "method_name" or None.
    history: ClassVar[str | None] = "full"
    # The fields a call may give positionally, in order; None for all.
    _positional_fields: ClassVar[tuple[str, ...] | None] = None
    # Whether a plan whose `indexer` keeps one run of samples along each
    # axis makes the result that window of its input, named as one.
    _names_windows: ClassVar[bool] = False
    # Kernels registered per backend by `register_kernel`, looked up in each
    # class's own `__dict__` so a subclass never answers with its parent's.
    _kernels: ClassVar[dict[str, Any]] = {}
    # Each registered kernel's `accepts`, keyed as `_kernels`; None accepts all.
    _accepts: ClassVar[dict[str, Any]] = {}
    # The method which runs this operation, found at class creation:
    # written in `Patch` or `PatchMeta` for one of DASCore's own, and
    # declared on the class itself for anything out of tree.
    patch_function: ClassVar[Any] = None

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs):
        """Check the subclass, and find the method which runs it."""
        super().__pydantic_init_subclass__(**kwargs)
        if stale := {"derive", "plan"} & set(cls.__dict__):
            msg = (
                f"{cls.__name__} defines {', '.join(sorted(stale))}, which "
                "PatchProcessor no longer calls. The two are now one method, "
                "`get_metadata(meta)`, returning the result's metadata and "
                "the kernel's arguments together."
            )
            raise ParameterError(msg)
        if clashes := set(cls.model_fields) & _RESERVED:
            msg = (
                f"{cls.__name__} has fields {sorted(clashes)}, which would "
                "shadow names PatchProcessor itself uses; rename them."
            )
            raise ParameterError(msg)
        if "name" not in cls.__dict__:
            cls.name = to_snake(cls.__name__)
        if cls.name is not None and not cls.name.isidentifier():
            msg = f"{cls.__name__}.name must be a python identifier; got {cls.name!r}."
            raise ParameterError(msg)
        cls.patch_function = None
        if cls.name is not None:
            _check_patch_listing(cls)

    @classmethod
    def _positional_names(cls) -> tuple[str, ...]:
        """Return the fields a call may give positionally, in order."""
        names = tuple(cls.model_fields)
        if cls._positional_fields is None:
            return names
        return tuple(x for x in names if x in cls._positional_fields)

    def __init__(self, /, *args, **kwargs):
        """Take the fields positionally, in the order they are declared."""
        if args:
            names = type(self)._positional_names()
            if len(args) > len(names):
                msg = (
                    f"{type(self).__name__} takes {len(names)} positional "
                    f"argument(s); got {len(args)}."
                )
                raise TypeError(msg)
            given = dict(zip(names, args, strict=False))
            if repeated := sorted(set(given) & set(kwargs)):
                msg = f"{type(self).__name__} got repeated argument(s): {repeated}."
                raise TypeError(msg)
            kwargs = {**given, **kwargs}
        super().__init__(**kwargs)

    def _is_position_free(self, dims: Sequence[str]) -> bool:
        """
        Whether the plan is known not to depend on where `dims` start.

        The nearest class to say anything decides, and only True itself, or
        a plain method which answers True, says yes. A class which writes
        `get_metadata` and says nothing has not said so, whatever its
        parents say of the plan they wrote; one with no plan of its own
        anywhere has none which a position could change.
        """
        for klass in type(self).__mro__:
            if klass is PatchProcessor:
                break
            contents = klass.__dict__
            if "position_free" in contents:
                declared = contents["position_free"]
                if isinstance(declared, FunctionType):
                    return declared(self, tuple(dims)) is True
                return declared is True
            if "get_metadata" in contents:
                return False
        return True

    @property
    def kwargs(self) -> dict[str, Any]:
        """Return the validated fields, extras included."""
        return model_values(self)

    @property
    def tag(self) -> str:
        """Return the name this operation is identified by."""
        return type(self)._class_tag()

    @classmethod
    def _class_tag(cls) -> str:
        """Return the name the class's operations are identified by."""
        func = cls.patch_function
        if func is not None and (tag := _identifying_tag(func)) is not None:
            return tag
        return _class_name(cls)

    def _inputs(self, without: Sequence[str] = ()) -> tuple[dict, list]:
        """Return the non-default fields but `without`, and their patches."""
        fields = type(self).model_fields
        # A field which only restates its default is left out, so a field
        # added later does not change the id of every operation before it.
        # One never set holds its default, though a copy may not be the same
        # object, which is all an unkeyable default can be matched by.
        given = {
            name: value
            for name, value in self.kwargs.items()
            if name not in fields
            or fields[name].is_required()
            or (name in self.model_fields_set and not is_default(value, fields[name]))
        }
        for name in without:
            given.pop(name, None)
        return extract_patches(given)

    def _operation(self, without: Sequence[str] = ()) -> tuple[str, list]:
        """Return this operation's id, and the patches among its fields."""
        params, patches = self._inputs(without)
        found = _memoized_operation_id(type(self), self.tag, params, self.__version__)
        return found, patches

    @property
    def operation_id(self) -> str:
        """Return the id of the tag, version and non-default fields."""
        return self._operation()[0]

    def _identity(self, without: Sequence[str] = ()) -> tuple[str, str]:
        """Return the id this operation has as another's parameter."""
        found, patches = self._operation(without)
        if patches:
            # Its id does not say which patches it holds, so an operation
            # given it could not tell two of them apart.
            msg = f"{type(self).__name__} holds a patch, so it has no id of its own."
            raise ParameterError(msg)
        return "operation", found

    def _compared(self) -> tuple[str, tuple[str, ...]]:
        """Return the operation id and the data ids of the patches it holds."""
        found, patches = self._operation()
        ids = tuple(x.attrs.data_id for x in patches)
        if not all(ids):
            raise ParameterError("A patch this operation holds has no data_id.")
        return found, ids

    def __eq__(self, other) -> bool:
        """Two processors are equal if they are the same operation."""
        if not isinstance(other, PatchProcessor):
            return NotImplemented
        if type(self) is not type(other):
            return False
        try:
            return self._compared() == other._compared()
        except Exception:
            # A field with no faithful spelling, or a patch with no id:
            # only itself is surely equal.
            return self is other

    def __hash__(self) -> int:
        """Hash a processor the way it compares."""
        try:
            return hash(self._compared())
        except Exception:
            return object.__hash__(self)

    @overload
    def __call__(self, patch: PatchType) -> PatchType: ...

    @overload
    def __call__(self, patch: PatchMetaType) -> PatchMetaType: ...

    def __call__(self, patch):
        """Run the operation; see `run`."""
        return self.run(patch)

    @classmethod
    def kernel_for(
        cls,
        backend: str,
        name: str | None = None,
        *,
        processor: PatchProcessor | None = None,
    ):
        """
        Return the kernel this class runs for a backend, or None.

        Each class in the MRO is asked for a kernel registered for the
        backend, then `numpy_kernel` for NumPy or `kernel` for other arrays,
        with a NumPy fallback if needed, before moving up: a subclass
        which wrote its own kernel means it, and a backend kernel
        registered against its parent must not answer for it. A backend
        other than NumPy first loads its `dascore.kernels` entry points, once.

        `backend` is what the data are, as
        [`backend_name`](`dascore.utils.array_api.backend_name`) reports
        them, and `name` that of the backend their patch is of, if any. A
        kernel a class has registered under the name answers before
        whatever the class runs for the data as they are, which takes no
        conversion. With no name, the kernel is the array's own.

        Given the `processor` to run, a registered kernel whose `accepts`
        declines it is passed over, as if it were not registered.

        The lazy backend never falls back unasked: the first class which
        computes anything is answered by its own registered lazy kernel, or
        else by `dascore._lazy.kernels.lazy_kernel`, which
        runs the operation by its chunk contract, or refuses it unless the
        `numpy_fallback` setting lets the data be read into memory.
        """
        _load_plugins(backend, name)
        for klass in cls.__mro__:
            contents = klass.__dict__
            kernels = contents.get("_kernels", {})
            for key in (name, backend):
                found = kernels.get(key)
                if found is not None and not _declined(contents, key, processor):
                    return found
            if backend == LAZY_BACKEND:
                # Never the array api kernel or the numpy fallback; a kernel
                # registered for any backend says the class computes too.
                if _computes(klass, processor):
                    return _lazy_kernel()
                continue
            numpy_only = contents.get("numpy_kernel")
            if numpy_only is not None and backend == "numpy":
                return numpy_only
            if (generic := contents.get("kernel")) is not None:
                return generic
            if numpy_only is not None:
                return _via_numpy(numpy_only, cls.name or cls.__name__)
        return None

    def check(self, patch: PatchMetaType) -> PatchMetaType:
        """
        Refuse a patch which does not carry what the operation needs.

        A pipeline hands DASCore's own a [`PatchMeta`](`dascore.PatchMeta`),
        to check a run before any of it computes, and runs another package's
        override alone, on the patch. Whether an operation which computes
        has data is checked when it runs, not here.

        Raises
        ------
        PatchCoordinateError
            If a required dimension or coordinate is missing.
        PatchAttributeError
            If a required attr is missing, or holds a different value.
        """
        check_patch_coords(patch, dims=self.required_dims, coords=self.required_coords)
        return check_patch_attrs(patch, self.required_attrs)

    def get_metadata(self, meta: dc.PatchMeta) -> tuple[dc.PatchMeta, dict[str, Any]]:
        """
        Return the result's metadata and the arguments `kernel` needs.

        Given a [`PatchMeta`](`dascore.PatchMeta`), so it cannot read
        `.data`. Work through the coord manager and `meta.new`. Returning
        the argument itself says the metadata did not change, which is how
        `run` spots a no-op; an empty dict says the kernel takes nothing
        beyond the data, which most kernels do.
        """
        return meta, {}

    def get_dtype(self, dtype: np.dtype) -> np.dtype | None:
        """
        Return the dtype of the result, given the dtype of the data.

        Both are NumPy dtypes. Asked only where the dtype is needed before the
        data are read, as on a lazy patch, so it reads only the dtype and the
        operation's own fields. It applies when `get_metadata` leaves the
        dtype as the data's, even if it states that dtype outright, and not to
        a dtype NumPy cannot name. The default keeps it. None says the data's
        dtype alone does not decide it, as for an aggregator a user passes;
        `get_metadata`'s dtype then stands. A [`Pipeline`](`dascore.Pipeline`)
        asks it too, and runs a step by itself, as chaining does, if it
        returns None, or if the step computes, keeps this default and is
        written outside DASCore.

        Examples
        --------
        >>> import numpy as np
        >>> import dascore as dc
        >>>
        >>> class Halve(dc.PatchProcessor):
        ...     '''Halve the data, which makes floats of integers.'''
        ...
        ...     name = None  # so this example claims no name of its own
        ...
        ...     def get_dtype(self, dtype):
        ...         return np.result_type(dtype, 1.0)
        ...
        ...     def kernel(self, data):
        ...         return data / 2
        >>>
        >>> assert Halve().get_dtype(np.dtype("int32")) == np.float64
        """
        return dtype

    def _resolved(self, meta: dc.PatchMeta) -> tuple[dc.PatchMeta, dict[str, Any]]:
        """Return `get_metadata`'s result, with `get_dtype` for a dtype it kept."""
        out, plan = self.get_metadata(meta)
        try:
            given, stated = _as_numpy_dtype(meta.dtype), _as_numpy_dtype(out.dtype)
        except TypeError:  # a dtype NumPy has no name for, as torch's bfloat16
            return out, plan
        dtype = self.get_dtype(given) if stated == given else None
        if dtype is not None and dtype != given:
            out = out.new(dtype=_result_dtype(dtype, like=meta.dtype))
        return out, plan

    def _prepared(self, meta: dc.PatchMeta, resolve: bool, name: str | None):
        """
        Return the result's metadata, the kernel's plan, and the kernel or None.

        The planning half of a run, which reads no data; `resolve` asks
        `get_dtype` for a dtype `get_metadata` kept.
        """
        out, plan = self._resolved(meta) if resolve else self.get_metadata(meta)
        kernel = self.kernel_for(meta._kernel_key, name, processor=self)
        return out, _checked_plan(self, plan), kernel

    def reconcile(self, data, out: dc.PatchMeta, meta: dc.PatchMeta) -> dc.PatchMeta:
        """Return metadata or a patch holding the final data; default as is."""
        return out

    def chunk_contract(self, dtype, plan: dict[str, Any]) -> ChunkContract | None:
        """
        Return what a chunk of the output needs of the input, or None.

        Asked when the operation runs on a lazy array, with the input's
        dtype and the plan `get_metadata` returned, before anything is read.
        A contract from `dascore._lazy.contract`
        lets it run there; None, the default, says it cannot, and the
        operation is refused rather than the data loaded for it, unless
        the `numpy_fallback` setting allows that.
        """
        return None

    def halo(self, plan: dict[str, Any]) -> Mapping[int, tuple[int, int]]:
        """
        Return how far along an axis the kernel reads to fill a sample.

        For each axis along which the kernel leaves a sample empty (NaN)
        when the data it needs lie beyond the array: how many samples of
        the input before and after that sample it reads. A rolling mean
        over ten samples, labelled at the last, reads nine before and none
        after, so its first nine samples are empty. Counted in samples of
        the input, from the plan `get_metadata` returned, and the same
        whatever the data hold. An axis not named has none, which is the
        default.

        [`Patch.window`](`dascore.Patch.window`) discards from every
        window the samples which reach beyond it and blends what is left,
        so the windows must overlap by at least as much; the samples which
        reach beyond the patch itself are left NaN.
        """
        return {}

    @overload
    def run(self, patch: PatchType) -> PatchType: ...

    @overload
    def run(self, patch: PatchMetaType) -> PatchMetaType: ...

    def run(self, patch):
        """
        Run the operation: check, get_metadata, kernel, reconcile, record.

        A patch comes back a patch and metadata comes back metadata, which
        is what the two overloads say. An operation which changes neither
        the metadata nor the data hands back what it was given, and records
        nothing.
        """
        if (captured := _CAPTURE.get()) is not None:
            # Wanted as an operation, not run: see `captured_operation`.
            captured.append(self)
            return patch
        record = _RECORD.get()
        if not record:
            # Spent on this one call, which is the one a bypass wrapped: an
            # operation running another inside itself records that one.
            _RECORD.set(True)
        # The body is an operation, which names itself; the replacements it
        # makes on the way do not. It builds with the patch's provider.
        with operation_context(), providing(patch._builds_with()):
            return self._run(patch, record=record)

    def _finished(self, patch, out, record: bool):
        """Return a result, given the ids of a bypass if it was one."""
        return out if record else self._unrecorded(patch, out)

    def _unrecorded(self, patch, out):
        """Return the result of a bypass, which records neither history nor ids."""
        # Nothing was written down, so nothing names the array; what it came
        # from still stands. The patch itself, handed back, is what it was.
        if out is patch or not isinstance(out, dc.Patch):
            return out
        return out.update(attrs=_unrecorded_attrs(out.attrs))

    def _run(self, patch: dc.PatchMeta, record: bool) -> dc.PatchMeta:
        """Run the operation; `record=False` writes no history or ids."""
        meta = patch.drop_data() if isinstance(patch, dc.Patch) else patch
        # Before the check, which asks whether the class has any kernel.
        name = None if meta._backend is None else meta._backend.name
        _load_plugins(meta._kernel_key, name)
        # Only an operation which computes needs data, asked of the class: a
        # kernel for another backend still means to compute.
        if _has_kernel(type(self)):
            check_patch_data(patch)
        self.check(patch)
        # An eager result takes its kernel's dtype; only a lazy one needs it stated.
        lazy = meta._kernel_key == LAZY_BACKEND
        out, plan, kernel = self._prepared(meta, resolve=lazy, name=name)
        if kernel is None:
            if out is meta:
                return self._finished(patch, self._unchanged(patch, record), record)
            # The hook which sees both halves runs whether or not a kernel
            # computed anything: the data are the ones which came in, and
            # metadata has none to show.
            unchanged = patch._data if isinstance(patch, dc.Patch) else None
            out = self.reconcile(unchanged, out, meta)
            attrs = (
                self._record(patch, out, plan) if record else self._result_attrs(out)
            )
            # The data are whatever they were: a patch puts its own back,
            # and metadata has none to put.
            return self._finished(patch, patch._reattach(out, attrs), record)
        # `check` refused metadata for an operation with a kernel, so what
        # is left here holds data; the assert is what says so statically.
        assert isinstance(patch, dc.Patch)
        data = patch.data
        # A kernel says "nothing to do" by handing its argument back, so it
        # must not write into that argument and return it.
        # What it runs inside itself is of the patch's backend too.
        with running_under(meta._backend):
            result = kernel(self, data, **plan)
        if out is meta and result is data:
            return self._finished(patch, self._unchanged(patch, record), record)
        out = self.reconcile(result, out, meta)
        reconciled = isinstance(out, dc.Patch)
        attrs = self._record(patch, out, plan) if record else self._result_attrs(out)
        if not (record or reconciled):
            # The ids a bypass ends with, given before a lazy step is settled
            # so the step is settled once, with them. A patch from reconcile
            # gets them as any other result does, below.
            attrs = _unrecorded_attrs(attrs)
        out = out.update(attrs=attrs)
        if meta._kernel_key == LAZY_BACKEND:
            result = self._settled(result, out)
        # A patch `reconcile` made is of the backend its input was of, as
        # one made from the metadata is.
        new = out._with_backend(patch._backend) if reconciled else out.to_patch(result)
        # Only an operation which set a source of its own says it loads the result.
        if out._source is not meta._source:
            new._source = out._source
        return self._finished(patch, new, record) if reconciled else new

    def _settled(self, result, out: dc.PatchMeta):
        """Give a step pending on lazy data the shape, dtype and id it made."""
        # Imported here: dascore._lazy reads files through dascore.core.source,
        # which imports the processors.
        from dascore._lazy.array import LazyArray  # noqa: PLC0415

        last = result.chain.last if isinstance(result, LazyArray) else None
        if last is None or not last.pending:
            return result
        if isinstance(out, dc.Patch):
            name = type(self).__name__
            msg = (
                f"{name}.reconcile returns a patch, which drops what its "
                "kernel made, so it cannot run on a lazy patch. Call "
                "patch.load() to read the data into memory first."
            )
            raise LazyOperationError(msg)
        return result._settled(out.shape, out.dtype, out.attrs.data_id)

    def _unchanged(self, patch: dc.PatchMeta, record: bool) -> dc.PatchMeta:
        """Return the patch an operation did nothing to; nothing is recorded."""
        # A declared data_type still applies, as it does for a decorated
        # patch function.
        if self.data_type is None:
            return patch
        return patch.update_attrs(data_type=self.data_type)

    def _result_attrs(self, out: dc.PatchMeta) -> PatchAttrs:
        """Return the result metadata, including the type on bypass calls."""
        attrs = out.attrs
        return (
            attrs if self.data_type is None else attrs.update(data_type=self.data_type)
        )

    def _spelled(self, name: str) -> str:
        """Return how this call is written into history."""
        return _call_str(name, self.kwargs) if self.history == "full" else name

    def _record(self, patch: dc.PatchMeta, out: dc.PatchMeta, plan) -> PatchAttrs:
        """Return attrs carrying the data_type, history and ids of this call."""
        attrs = self._result_attrs(out)
        name = self.name or type(self).__name__
        if self.history is not None and get_config().patch_history != "disabled":
            attrs = _maybe_add_history_str(attrs, self._spelled(name))
        if not ids_enabled():
            return stamp(attrs, (), None)
        try:
            operation, others = self._operation()
        except Exception as error:
            # As for a patch function: a field the encoder refuses still
            # made new data, so the result gets a random id.
            warn_random_id(type(self).__name__, error)
            # The patches it holds still say where the data came from.
            operation, others = None, self._inputs()[1]
        members = [patch.attrs, *(x.attrs for x in others)]
        # A selection keeping one run of samples along each axis names a
        # window of the same array rather than something derived from it.
        # Only a source the operation set itself says the result is still
        # something that source loads, which counts the window from it.
        after = out._source if out._source is not patch._source else None
        indexer = plan.get("indexer") if self._names_windows else None
        window = narrowed_data_id(
            patch.attrs, patch._source, after, patch.coords, out.coords, indexer
        )
        return attrs.update(**result_ids(members, operation, data_id=window))


# Names a subclass field may not take: the base's own settings and methods.
_RESERVED = frozenset(x for x in vars(PatchProcessor) if not x.startswith("_")) | {
    "name",
    "data_type",
    "history",
    "patch_function",
}


# Dotted names which are modules, so no operation's function is bound over
# them: `dascore.proc.aggregate` stays the aggregations' module.
_MODULE_SPELLINGS = frozenset({"dascore.proc.aggregate"})

# Classes created before `dascore.core.patch` has finished importing, which
# is every one of DASCore's own; they are checked once both classes exist to
# be checked against.
_UNCHECKED: list[type[PatchProcessor]] = []
# `[Patch, PatchMeta]`, once there are such classes to check against.
_HOSTS: list[type] = []


def _position_free_if_relative(self, dims) -> bool:
    """
    Say an operation given coordinate values ignores where `dims` start.

    A `position_free` for a class which takes values along dimensions as
    keywords, and a `relative` field. Values measured from the start of a
    coordinate, or counted in samples, are the same wherever it starts;
    absolute ones name a place, which matters only along a dimension they
    are given for.
    """
    relative = self.relative or getattr(self, "samples", False)
    return bool(relative or not set(dims) & set(self.model_extra or {}))


def _position_free_off_frequencies(self, dims) -> bool:
    """
    Say an operation which works on a spectrum ignores where `dims` start.

    A `position_free` for a class which transforms a patch itself, when
    its plan is made of steps and lengths. Given a
    patch already transformed it weights by the frequencies themselves,
    which a window along a frequency dimension does not all hold.
    """
    return not any(x.startswith("ft_") for x in dims)


def captured_operation(method, patch, /, *args, **kwargs) -> PatchProcessor:
    """
    Return the operation a patch method would run, without running it.

    A method's body resolves its arguments and builds its processor, so
    calling it is the one way to get the processor a call means. Nothing is
    computed and the patch is not changed.

    Raises
    ------
    ParameterError
        If the method is not one operation: a function which is not a
        processor, or a method which runs several.
    """
    token = _CAPTURE.set(found := [])
    try:
        method(patch, *args, **kwargs)
    finally:
        _CAPTURE.reset(token)
    if len(found) != 1:
        name = getattr(method, "__name__", repr(method))
        msg = (
            f"{name} is not a single patch operation, so it cannot be taken "
            f"as one: calling it ran {len(found)} operations."
        )
        raise ParameterError(msg)
    return found[0]


def _unrecorded_attrs(attrs: PatchAttrs) -> PatchAttrs:
    """Return the attrs a bypass leaves: a new id, or none with ids disabled."""
    if not ids_enabled():
        return _without_ids(attrs)
    return attrs.update(data_id=new_id())


def _computes(klass: type, processor: PatchProcessor | None = None) -> bool:
    """
    Whether a class's own body, or a registration on it, gives it a kernel;
    given a processor, a registration declining it does not count.
    """
    contents = klass.__dict__
    kernels = contents.get("_kernels", {})
    return (
        contents.get("kernel") is not None
        or contents.get("numpy_kernel") is not None
        or any(not _declined(contents, x, processor) for x in kernels)
    )


def _declined(contents, key, processor) -> bool:
    """Whether a class's kernel registered under a key declines a processor."""
    test = contents.get("_accepts", {}).get(key)
    return processor is not None and test is not None and not test(processor)


def _has_kernel(cls: type[PatchProcessor]) -> bool:
    """Whether anything in the MRO computes data; see `kernel_for`."""
    return any(_computes(x) for x in cls.__mro__)


def _is_dascores(cls) -> bool:
    """Whether a class is DASCore's own rather than a plugin's."""
    # Spelled as the package a module belongs to, the rule
    # `patch_function_tag` uses to tell DASCore's own names apart.
    return cls.__module__.split(".", 1)[0] == "dascore"


def _meta_hosted(cls) -> bool:
    """Whether `PatchMeta` is the class whose body writes the method."""
    # An operation with no kernel changes metadata alone, so every PatchMeta
    # can run it and Patch inherits it. One with a kernel needs data, so its
    # method belongs to Patch.
    # A trust boundary, not a namespace detail: the data-less contract is
    # one DASCore holds itself to, so a plugin's is never PatchMeta's.
    return _is_dascores(cls) and not _has_kernel(cls)


def _home(host: type) -> str:
    """Return the file a class is written in, for a message to point at."""
    leaf = "patch_meta" if host.__name__ == "PatchMeta" else "patch"
    return f"dascore/core/{leaf}.py"


def _check_patch_listing(cls) -> None:
    """Find an operation's method, check it, and give it what reads it."""
    if not _HOSTS:
        _UNCHECKED.append(cls)
        return
    # Only reached for a named class, which is the one with a method.
    assert cls.name is not None
    own = _is_dascores(cls)
    func = _hosted_method(cls) if own else _declared_method(cls)
    _check_signature(cls, func)
    _check_forwarding(cls, func)
    if own:
        _check_returns_self(cls, func)
    cls.patch_function = _prepare_patch_function(cls, func)
    register_patch_function(cls.patch_function)
    if not own:
        return
    # The operation's long-standing functional spellings, both the method
    # itself rather than a copy of it: `dascore.proc.coords.select` is a
    # documented URL, and `dascore.proc.select` is how a body holding no
    # patch reaches it. Set here because the method is written in a class
    # which cannot exist when either module is read.
    module, package = cls.__module__, cls.__module__.rsplit(".", 1)[0]
    # A star import of the package must not shadow a builtin, other than
    # the long-public `dascore.proc.abs`.
    shadows = hasattr(builtins, cls.name) and cls.name != "abs"
    for target in (module,) if shadows else (module, package):
        if f"{target}.{cls.name}" not in _MODULE_SPELLINGS:
            setattr(sys.modules[target], cls.name, cls.patch_function)


def _hosted_method(cls: type[PatchProcessor]):
    """Return the method DASCore's own class writes for an operation."""
    patch_class, meta_class = _HOSTS
    host, other = (meta_class, patch_class)
    if not _meta_hosted(cls):
        host, other = other, host
    if _method_for(cls, other) is not None:
        because = "writes no kernel" if host is meta_class else "computes data"
        msg = (
            f"{other.__name__} defines {cls.name!r}, but {cls.__name__} "
            f"{because}, so it belongs to {host.__name__}. Move the method "
            f"from {_home(other)} to {_home(host)}."
        )
        raise ParameterError(msg)
    if (func := _method_for(cls, host)) is not None:
        # Checked before anything is stamped onto it: two classes claiming
        # one name would otherwise leave the first one's method pointing at
        # the second, and only then be refused.
        owner = getattr(func, "__processor__", None)
        # Spelled rather than compared by identity, the rule
        # `register_patch_function` already applies: a module reloaded makes
        # a new class object for the same name, and replacing its own entry
        # is what reloading means.
        if owner is not None and _spell(owner) != _spell(cls):
            msg = (
                f"Two classes claim the tag {cls.name!r}: {owner.__name__} "
                f"and {cls.__name__}. {host.__name__}.{cls.name} is "
                f"{owner.__name__}'s, so {cls.__name__} needs a name of its "
                "own, or `name = None` to claim none."
            )
            raise ParameterError(msg)
        return func
    msg = (
        f"{host.__name__} defines no {cls.name!r} method, which "
        f"{cls.__name__} is registered as, so nothing can reach it. Add "
        f"`def {cls.name}(self, ...) -> Self` to {_home(host)}, whose body "
        f"is `return {cls.__name__}(...).run(self)`."
    )
    raise ParameterError(msg)


def _declared_method(cls: type[PatchProcessor]):
    """Return the method a class outside DASCore declares for itself."""
    # Only reached for a named class, which is the one with a method.
    assert cls.name is not None
    # Nothing outside DASCore can write into `Patch`, and the data-less
    # contract which puts a method on `PatchMeta` is one DASCore holds only
    # itself to, so the class carries its own doorway. Its own body, never
    # a parent's: a subclass reaching one would stamp the parent's function
    # with its own class.
    if not isinstance(cls.__dict__.get(cls.name), staticmethod):
        msg = (
            f"{cls.__name__} is registered as {cls.name!r} and is not "
            f"DASCore's own, so it must declare `@staticmethod def "
            f"{cls.name}(patch, /, ...)` itself, whose parameters are the "
            "operation's. A subclass which is a variation rather than an "
            f"operation of its own sets `name = None`: inheriting a parent's "
            "method would build the parent, not this class."
        )
        raise ParameterError(msg)
    # Resolved through the class, which is the plain function a staticmethod
    # holds: the object itself would never be handed the patch.
    return getattr(cls, cls.name)


def _subclasses(cls):
    """Yield every subclass of a class, at any depth."""
    for sub in cls.__subclasses__():
        yield sub
        yield from _subclasses(sub)


def _recheck_for_kernel(cls) -> None:
    """Refuse a kernel which would move an operation between the classes."""
    # Nothing is listed yet, and the deferred check asks the question fresh.
    if not _HOSTS:
        return
    patch_class, meta_class = _HOSTS
    # `kernel_for` walks the MRO, so this kernel answers for every subclass
    # as well: each of DASCore's own which metadata still lists belongs on
    # `Patch` now, and a class body is not something a process can rewrite.
    moved = [
        x.name
        for x in (cls, *_subclasses(cls))
        if x.name is not None
        and _is_dascores(x)
        and _method_for(x, meta_class) is not None
    ]
    if not moved:
        return
    msg = (
        f"A kernel registered for {cls.__name__} gives {moved} data to "
        f"compute, so their methods must move from {_home(meta_class)} to "
        f"{_home(patch_class)}. Move them first, or write the kernel into "
        "the class body where it is read at class creation."
    )
    raise ParameterError(msg)


def check_patch_listings(patch_class, meta_class) -> None:
    """Check the classes made before there was anything to check against."""
    _HOSTS[:] = [patch_class, meta_class]
    unchecked, _UNCHECKED[:] = list(_UNCHECKED), []
    for cls in unchecked:
        _check_patch_listing(cls)


def register_kernel(
    cls: type[PatchProcessor] | str,
    backend: str | tuple[str, ...],
    *,
    accepts: Callable[[PatchProcessor], bool] | None = None,
):
    """
    Say that a function is how an operation runs on given array backends.

    Used as a decorator. The kernel has the class's own `kernel` signature,
    `(processor, data, **plan)`, and returns an array.

    Parameters
    ----------
    cls
        The processor the kernel belongs to, or its registry tag.
    backend
        The backend it is for, as
        [`backend_name`](`dascore.utils.array_api.backend_name`) spells
        it -- "numpy", "cupy", "dask" -- or the name of an
        [`ArrayBackend`](`dascore.backends.ArrayBackend`), or a tuple of
        them.
    accepts
        A function of the processor returning False where the kernel does
        not apply; the processor then runs as if the kernel were not
        registered. Asked while a run is planned, so it reads the
        processor alone, never the data. None accepts every processor.
    """
    owner = _processor_named(cls) if isinstance(cls, str) else cls
    backends = (backend,) if isinstance(backend, str) else tuple(backend)

    def decorate(func):
        """Record the kernel against the class and hand it back."""
        # A class body which wrote no kernel looked metadata-only when its
        # method was checked; this kernel says otherwise, for the class and
        # for everything which inherits it. Refused before anything changes.
        _recheck_for_kernel(owner)
        kernels = owner.__dict__.get("_kernels", {})
        owner._kernels = {**kernels, **dict.fromkeys(backends, func)}
        accepted = owner.__dict__.get("_accepts", {})
        owner._accepts = {**accepted, **dict.fromkeys(backends, accepts)}
        _REGISTERED[0] += 1
        return func

    return decorate


def _load_plugins(*names: str | None) -> None:
    """Load the `dascore.kernels` entry points of each name but NumPy's, once."""
    for name in names:
        if name is not None and name != "numpy":
            load_backend_plugins(name)


def _processor_named(name: str) -> type[PatchProcessor]:
    """Return the processor a registry tag names."""
    owner = getattr(resolve_patch_function(name), "__processor__", None)
    if owner is None:
        msg = f"{name!r} is a patch function, not a PatchProcessor, so takes no kernel."
        raise ParameterError(msg)
    return owner


def _method_for(cls: type[PatchProcessor], host: type):
    """Return the method a class's host defines for it, or None."""
    # Only reached for a named class, which is the one with a method.
    assert cls.name is not None
    # Its own body, not what it inherits: `Patch` answers for every name
    # `PatchMeta` defines, which is the point of defining them there.
    found = host.__dict__.get(cls.name)
    return found if isinstance(found, FunctionType) else None


def _check_signature(cls: type[PatchProcessor], func) -> None:
    """Refuse a method whose parameters have drifted from the fields."""
    parameters = inspect.signature(func).parameters
    # One way only: a field the method cannot be given is unreachable, while
    # a parameter which is not a field is a value the body resolves for
    # itself before building the instance.
    if missing := sorted(set(cls.model_fields) - set(parameters)):
        msg = (
            f"{cls.name} does not take {missing}, which the class declares "
            "as fields, so no call can reach them. Add them to the method's "
            "parameters."
        )
        raise ParameterError(msg)
    # A class which takes extras needs somewhere for a call to spell them:
    # `median_filter(time=0.05)` is a window, not a field, and a method with no
    # var-keyword would refuse it before the class ever saw it.
    if cls.model_config.get("extra") == "allow" and not any(
        x.kind is x.VAR_KEYWORD for x in parameters.values()
    ):
        msg = (
            f"{cls.name} takes no `**kwargs`, but the class allows extras, "
            "so no call can reach them. Add a var-keyword parameter, or set "
            "the class's `extra` to forbid them."
        )
        raise ParameterError(msg)
    positional = cls._positional_names()
    for name, field in cls.model_fields.items():
        parameter = parameters[name]
        # `*args` and `**kwargs` collect rather than default.
        if parameter.kind in {parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD}:
            continue
        # A field the class refuses by position must be refused by the
        # method too, or a call places a value the class would not have.
        if name not in positional and parameter.kind is not parameter.KEYWORD_ONLY:
            msg = (
                f"{cls.name} takes {name} by position, which the class "
                "refuses: it is not in `_positional_fields`. Put a bare `*` "
                "before it, or add it to `_positional_fields`."
            )
            raise ParameterError(msg)
        default = (
            inspect.Parameter.empty
            if field.is_required()
            else field.get_default(call_default_factory=True)
        )
        # Identity first: a NaN default is itself, and equal to nothing.
        same = parameter.default is default
        if not (same or _values_equal(parameter.default, default)):
            msg = (
                f"{cls.name} defaults {name} to {parameter.default!r} where "
                f"{cls.__name__} defaults it to {default!r}; the two must "
                "agree on what unset means."
            )
            raise ParameterError(msg)


def _check_forwarding(cls: type[PatchProcessor], func) -> None:
    """Refuse a body which builds its class without one of its fields."""
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(func)))
    except (OSError, TypeError, SyntaxError):
        # Nothing to read for a function built at runtime. The parameters
        # and their defaults are still checked, which is the drift a class
        # written in a file can have.
        return
    for node in ast.walk(tree):
        # The call which builds the class, named as the body spells it --
        # bare, or through the module it is imported from.
        if not isinstance(node, ast.Call):
            continue
        spelled = getattr(node.func, "attr", None) or getattr(node.func, "id", None)
        if spelled != cls.__name__:
            continue
        given = {x.arg for x in node.keywords}
        # `**something` may carry anything, so it answers for every field.
        if None in given:
            return
        if missing := sorted(set(cls.model_fields) - given):
            msg = (
                f"{cls.name} takes {missing} but does not pass them to "
                f"{cls.__name__}, so the values a caller gives are dropped. "
                "Pass each one by name."
            )
            raise ParameterError(msg)
        return


def _check_returns_self(cls: type[PatchProcessor], func) -> None:
    """Refuse a method which claims a kind other than the one it was given."""
    # `run` gives back what it was handed, so metadata comes back metadata
    # and a `Patch` subclass comes back that subclass. Only `Self` says so;
    # a class named outright would flatten both.
    returns = inspect.signature(func).return_annotation
    # Both spellings: a module with postponed annotations hands back the
    # name as a string, and one without hands back `Self` itself.
    if returns in ("Self", Self):
        return
    spelled = (
        "is not annotated"
        if returns is inspect.Signature.empty
        else f"is annotated `-> {returns}`"
    )
    msg = (
        f"{cls.name} {spelled}, but `run` gives back the kind it was given, "
        "which only `-> Self` says. Annotate it `-> Self`."
    )
    raise ParameterError(msg)


# Cached: `inspect.getsource` of a class is slow. Holding it keeps its id unique.
@functools.lru_cache(maxsize=2048)
def _class_name(cls: type[PatchProcessor]) -> str:
    """Name an untagged or script class by its source, else by its id."""
    try:
        return callable_name(cls)
    except ParameterError:
        return f"{_spell(cls)}#{id(cls):x}"


def _make_bypass(func):
    """Return the operation without the history and the ids."""

    @functools.wraps(func)
    def raw_function(patch, /, *args, **kwargs):
        """Run the operation, recording nothing of this call."""
        # The method builds the processor itself, so the flag is where the
        # two meet. `run` spends it, so an operation which runs another
        # inside itself still records that one.
        token = _RECORD.set(False)
        try:
            return func(patch, *args, **kwargs)
        finally:
            _RECORD.reset(token)

    # `wraps` marks a wrapper as a view of what it wraps, and two things
    # read that mark: `inspect.signature` to see the real parameters
    # through it, which `call_operation_id` needs, and the docs builder to
    # resolve a wrapper back to what it wraps. Left in place, the second
    # makes `select.raw_function` resolve to `select` and gives every
    # converted operation a page holding a table of itself. Written out
    # rather than pointed at, so the signature survives and the pointer
    # does not: a bypass is a second way to call the operation, not a
    # stand-in for it.
    # `Any`, because `wraps` types its result as a view of the wrapped
    # function, which is the very thing being written out here.
    bypass: Any = raw_function
    bypass.__signature__ = inspect.signature(func)
    del bypass.__wrapped__
    # The path which actually resolves, so a process pool can pickle it:
    # `functools.wraps` copied the method's, which names no attribute of
    # its own. Distinct per operation, so two bypasses given as arguments
    # to another operation id as two callables rather than one closure.
    raw_function.__qualname__ = f"{func.__qualname__}.raw_function"
    return raw_function


def _prepare_patch_function(cls: type[PatchProcessor], func):
    """Give a class's method what the framework and the docs read."""
    # `Any`, because the attributes below are ones a plain function lacks.
    out: Any = func
    # The registry tags an operation by the function's name, which must be
    # the one the class registered: a doorway written as
    # `scale = staticmethod(_scale_impl)` would otherwise be tagged
    # `package:_scale_impl`, which nothing resolves and no history replays.
    out.__name__ = cls.name
    # Built after the rename and before the attributes below, because
    # `functools.wraps` copies both the name and the function's `__dict__`,
    # and the attributes would then point the bypass back at itself.
    raw = _make_bypass(func)
    out.__version__ = cls.__version__
    # The operation is documented once, with the processor: its parameters,
    # notes and examples are there, and the method's own docstring is the
    # one-line summary a reader of the class wants.
    out.__doc__ = cls.__doc__
    # `_history` is read by `record_call`; `__processor__` by the docs
    # builder, which reads the class for the source file and lines.
    out._history = cls.history
    out.__processor__ = cls
    # What a decorated function's `.func` always was: the operation without
    # the history and ids, for a body calling another operation.
    out.func = out.raw_function = raw
    return out


def _checked_plan(processor: PatchProcessor, plan: dict[str, Any]) -> dict[str, Any]:
    """Refuse a plan holding anything but numbers, indices, or arrays."""
    for key, value in plan.items():
        if not _is_plain(value):
            msg = (
                f"{type(processor).__name__}.get_metadata returned "
                f"{key}={value!r}; a plan may hold only ints, floats, bools, "
                "slices, None, Ellipsis, tuples, lists or str-keyed dicts of "
                "those, and non-object arrays, so the kernel never sees a patch."
            )
            raise ParameterError(msg)
    return plan


def _is_plain(value) -> bool:
    """
    Whether a plan value is one a kernel may take.

    Numbers and arrays are the computation's; slices, None, Ellipsis and
    sequences of them are how an index into the data is spelled. Anything
    else -- a patch, a coord manager, a string -- would put metadata back
    in front of a kernel.
    """
    if value is None or value is Ellipsis:
        return True
    if isinstance(value, numbers.Number | np.bool_):
        return True
    if isinstance(value, slice):
        return all(_is_plain(x) for x in (value.start, value.stop, value.step))
    if isinstance(value, tuple | list):
        return all(_is_plain(x) for x in value)
    # A composite's plan nests the plans of the operations it runs.
    if isinstance(value, dict):
        return all(isinstance(x, str) and _is_plain(y) for x, y in value.items())
    # Data of any dtype but object, which could hold anything: `where`
    # fills with datetime and string data.
    return isinstance(value, np.ndarray) and not value.dtype.hasobject


def _lazy_kernel():
    """Return the kernel the lazy backend runs; see `dascore._lazy.kernels`."""
    # Imported here: dascore._lazy reads files through dascore.core.source,
    # which imports the processors.
    from dascore._lazy.kernels import lazy_kernel  # noqa: PLC0415

    return lazy_kernel


def _via_numpy(numpy_kernel, name: str):
    """Return `numpy_kernel` run on numpy copies, its result sent back."""

    def run_on_numpy(processor, data, **plan):
        warn_numpy_fallback(name, backend_name(data), skip_dascore=True)
        numpy_data = to_numpy(data)
        result = numpy_kernel(processor, numpy_data, **plan)
        # Handed back unchanged is still "nothing to do".
        return data if result is numpy_data else _back_to(result, data)

    # Says that this is a conversion and not the backend's own kernel, and
    # under what name the conversion is warned of. `Any`, because the
    # attribute is one a plain function lacks.
    out: Any = run_on_numpy
    out._converts = name
    return out


def _back_to(result, like):
    """Return a numpy kernel's result on the backend of `like`, tuples included."""
    if isinstance(result, tuple):
        return tuple(_back_to(x, like) for x in result)
    if is_array_like(result) or isinstance(result, np.generic):
        return asarray_like(result, like)
    return result

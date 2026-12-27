"""
Base functionality for reading, writing, determining file formats, and scanning
Das Data.
"""

from __future__ import annotations

import inspect
import os
import re
import warnings
from collections.abc import (
    Callable,
    Generator,
    Iterable,
    Iterator,
    Sequence,
)
from contextlib import ExitStack, closing, contextmanager, suppress
from dataclasses import replace
from functools import cache, cached_property, wraps
from graphlib import CycleError, TopologicalSorter
from math import prod
from pathlib import Path
from threading import RLock
from typing import (
    Any,
    Literal,
    Protocol,
    TypeVar,
    cast,
    get_type_hints,
)

import numpy as np
import pandas as pd
from h5py import Dataset as H5pyDataset

import dascore as dc
from dascore.backends import ArrayBackend, LazyBackend, read_backend, reading_onto
from dascore.compat import Progress, UPath
from dascore.constants import (
    INDEX_NAME,
    PROGRESS_LEVELS,
    WARN_LEVELS,
    float_select_type,
    path_types,
    snap_type,
    time_select_type,
    windows_type,
)
from dascore.core.provider import active_readers
from dascore.core.source import ArraySource
from dascore.core.spool import BaseSpool
from dascore.core.summary import (
    PatchSummary,
    normalize_source_patch_key,
    normalize_source_patch_keys,
)
from dascore.exceptions import (
    DASDAEUnpickleError,
    DependencyError,
    InvalidFiberIOError,
    MissingOptionalDependencyError,
    MissingPatchError,
    ParameterError,
    PatchAttributeError,
    PickleFormatDisabledError,
    RemoteCacheError,
    UnknownFiberFormatError,
    UnknownFiberVersionError,
)
from dascore.io.utils import (
    _DASCORE_DIR,
    _changed_hint,
    selection_windows,
    slice_dataset,
    validate_windows,
)
from dascore.utils.array_api import _as_numpy_dtype, decide_fallback
from dascore.utils.downloader import resolve_example_uri
from dascore.utils.hdf5 import H5Reader, _ManagedH5pyFile, stored_byte_layout
from dascore.utils.identity import (
    _PathAttrs,
    _without_ids,
    derive,
    ids_enabled,
    narrowed_data_id,
    operation_context,
    origin_id_for,
    read_operation_id,
    result_ids,
    warn_random_id,
)
from dascore.utils.io import (
    BinaryReader,
    IOResourceManager,
    get_handle_from_resource,
    release_handle,
)
from dascore.utils.mapping import FrozenDict
from dascore.utils.misc import (
    _apply_union_indexers,
    _get_install_message,
    _get_install_name,
    _iter_filesystem,
    _locked,
    _reinit_after_fork,
    cached_method,
    iterate,
    report_skipped_source,
    validate_warn_level,
    warn_or_raise,
)
from dascore.utils.paths import (
    coerce_to_local_path,
    coerce_to_upath,
    is_example_uri,
    is_local_path,
)
from dascore.utils.pd import filter_df
from dascore.utils.plugins import FIBER_IO_GROUP, get_entry_point_loaders
from dascore.utils.progress import track
from dascore.utils.remote_io import (
    get_remote_cache_scope,
    remote_cache_scope,
    suppress_gc_pause_warning,
)
from dascore.warnings import DASCoreWarning

# What the scan dispatchers accept: one resource or patch, or an
# iterable of them (`_iterate_scan_inputs` flattens its input with
# `iterate` before resolving each element). The dispatcher walks its
# input twice, once to size the progress bar, so one-shot iterators
# (e.g. generators) are materialized up front rather than silently
# scanning nothing (see #818).
ScanInput = (
    path_types
    | dc.PatchMeta
    | dc.BaseSpool
    | IOResourceManager
    | Iterable[path_types | dc.PatchMeta | IOResourceManager]
)


def _validate_metadata(patch):
    """Require metadata, not a patch, at the reader's metadata boundary."""
    if not isinstance(patch, dc.PatchMeta) or isinstance(patch, dc.Patch):
        # A Patch is a PatchMeta, so a reader which loaded the array lands
        # here too, and that is the likelier mistake of the two.
        kind = type(patch).__name__
        msg = (
            f"FiberIO.get_metadata() must return PatchMeta objects; got "
            f"{kind}. Build one directly, or call drop_data() on a patch "
            "the reader already has."
        )
        raise TypeError(msg)
    return patch


def _resolve_read_spool(spool, source_patch_key: object = "", path="") -> dc.Patch:
    """
    Resolve one patch from a read result by source identity.

    Readers that consume source_patch_key may return the single matching
    patch without preserving that reload metadata on it; only trust that
    when the patch doesn't claim a different identity.
    """
    source_patch_key = normalize_source_patch_key(source_patch_key)
    if source_patch_key and len(spool) == 1:
        found = normalize_source_patch_key((spool[0]._source or ArraySource()).key)
        if found == source_patch_key or (not found and not source_patch_key.isdigit()):
            return spool[0]
    return _select_patch_from_spool(spool, source_patch_key, path)


def _select_patch_from_spool(spool, source_patch_key: object = "", path="") -> dc.Patch:
    """Select one loaded patch from a spool using source identity."""
    hint = f" {_changed_hint(path)}" if path else ""
    if len(spool) == 0:
        # Iteration skips these with a warning, see #583.
        why = " The requested range may have trimmed it to nothing."
        msg = (
            "No patch remained after applying load filters."
            f"{hint if source_patch_key and hint else why}"
        )
        raise MissingPatchError(msg)
    if source_patch_key not in (None, ""):
        source_patch_key = str(source_patch_key)
        # Native source ids are preserved on patch attrs by their readers.
        matches = [
            patch
            for patch in spool
            if normalize_source_patch_key((patch._source or ArraySource()).key)
            == source_patch_key
        ]
        if len(matches) == 1:
            return matches[0]
        # Synthesized ids are positional within the full source read.
        try:
            index = int(source_patch_key)
        except (TypeError, ValueError):
            index = None
        if index is not None and 0 <= index < len(spool):
            return spool[index]
        if len(spool) == 1 and spool[0].get_patch_name() == source_patch_key:
            return spool[0]
    elif len(spool) == 1:
        return spool[0]
    msg = f"Patch could not be uniquely resolved after applying load filters.{hint}"
    raise PatchAttributeError(msg)


def _get_reloadable_source_path(
    resource, fallback: str | Path | UPath | None = None
) -> UPath | str:
    """Return a normalized reloadable path for resources that expose one."""
    candidates = [fallback, resource]
    for name in ("source", "filename", "name", "path"):
        candidates.append(getattr(resource, name, None))
    for candidate in candidates:
        if candidate in {None, ""}:
            continue
        if isinstance(candidate, IOResourceManager):
            candidate = candidate.source
        # A reloadable path names the file, never the examples:// name,
        # which no filesystem knows how to reopen.
        candidate = resolve_example_uri(candidate)
        if isinstance(candidate, str | Path | UPath):
            return coerce_to_upath(candidate)
    return ""


def _format_names(names: str | tuple[str, ...]) -> set[str]:
    """Return the upper-cased format names a `before` or `after` gives."""
    return {x.upper() for x in ((names,) if isinstance(names, str) else names)}


def _order_fiber_ios(fiber_ios: list[FiberIO]) -> tuple[FiberIO, ...]:
    """
    Move each fiber_io just before or after the formats it names.

    Readers naming nothing move only to make room. Constraints forming a
    cycle are ignored with a warning, keeping the order given.
    """
    rank = {io: float(i) for i, io in enumerate(fiber_ios)}
    shift = 0.5 / (len(fiber_ios) + 1)  # so a chain never passes a neighbour
    graph = {io: set() for io in fiber_ios}  # each reader: those tried first
    edges = []  # (reader, the reader it names, its offset from it)
    for io in fiber_ios:
        before, after = _format_names(io.before), _format_names(io.after)
        for other in fiber_ios:
            if (name := other.name.upper()) == io.name.upper():
                if rank[other] < rank[io]:  # a format's versions keep their order
                    graph[io].add(other)
                continue
            if name in before:
                graph[other].add(io)
                edges.append((io, other, -shift))
            if name in after:
                graph[io].add(other)
                edges.append((io, other, shift))
    key = dict(rank)
    for _ in fiber_ios:  # each pass carries a move one link along a chain
        for io, other, offset in edges:
            pick = min if offset < 0 else max
            key[io] = pick(key[io], key[other] + offset)
    sorter, ready, out = TopologicalSorter(graph), [], []
    try:
        sorter.prepare()
    except CycleError as exc:
        msg = f"FiberIO before/after constraints form a cycle, ignored: {exc}"
        warnings.warn(msg, UserWarning, stacklevel=2)
        return tuple(fiber_ios)
    while sorter.is_active():
        ready = sorted([*ready, *sorter.get_ready()], key=lambda x: (key[x], rank[x]))
        out.append(io := ready.pop(0))
        sorter.done(io)
    return tuple(out)


class _FiberIOManager:
    """
    A structure for intelligently storing, loading, and return FiberIO objects.

    This should only be used in conjunction with `FiberIO`.
    """

    def __init__(self, entry_point: str):
        self._entry_point = entry_point
        # One lock guards all mutable state below; it is held for the whole
        # of load_plugins so no caller can observe a half-loaded format.
        self._lock = RLock()
        self._loaded_eps: set[str] = set()
        # Formats whose load attempt finished, successfully or not. The
        # outcome lives in _format_version/_failed_formats.
        self._loaded_formats: set[str] = set()
        # True once no format is left to load; keeps the (hot) repeat call
        # to load_plugins() off the lock entirely.
        self._all_loaded = False
        self._failed_formats: set[str] = set()
        # Plain dicts, not defaultdicts: these are shared state, and a
        # missing-key read must not register anything.
        self._format_version: dict[str, dict[str, FiberIO]] = {}
        self._extension_list: dict[str, list[FiberIO]] = {}
        # This is a dict of {input_type: {fiberio, ...}}
        self._fiber_io_by_input_type: dict[str, set[FiberIO]] = {}
        self._fiber_io_name_ver = set()
        # Snapshots derived from the registry; cleared when it changes.
        # Kept as two dicts rather than one keyed by a discriminating
        # prefix so each stays a single value type.
        self._input_type_cache: dict[str, frozenset[FiberIO]] = {}
        self._prioritized_cache: dict[tuple, tuple[FiberIO, ...]] = {}

    def __getstate__(self) -> dict:
        """Return copy/pickle state without the process-local lock."""
        with self._lock:
            state = dict(self.__dict__)
        state.pop("_lock", None)
        return state

    def __setstate__(self, state: dict) -> None:
        """Restore state with a fresh process-local lock."""
        self.__dict__.update(state)
        self._lock = RLock()

    @cached_property
    def _eps(self):
        """
        Get the unloaded entry points registered to this domain into a dict of
        {name: ep}.
        """
        return pd.Series(get_entry_point_loaders(FIBER_IO_GROUP))

    @cached_property
    @_locked("_lock")
    def known_formats(self) -> frozenset[str]:
        """Return names of known formats."""
        formats = [name.split("__", maxsplit=1)[0] for name in self._eps.index]
        return frozenset(formats) | frozenset(self._format_version)

    @property
    @_locked("_lock")
    def unloaded_formats(self) -> list[str]:
        """Return names of known formats which have not been loaded."""
        loaded_or_failed = set(self._format_version) | self._failed_formats
        return sorted(self.known_formats - loaded_or_failed)

    @_locked("_lock")
    def _get_fiber_io_by_input_type(self, input_type) -> frozenset[FiberIO]:
        """Get a set of FiberIO instances that meet input type."""
        if (cached := self._input_type_cache.get(input_type)) is None:
            if (out := self._fiber_io_by_input_type.get(input_type)) is None:
                out = set()
                for input_set in self._fiber_io_by_input_type.values():
                    out |= input_set
            cached = self._input_type_cache[input_type] = frozenset(out)
        return cached

    @_locked("_lock")
    def _get_prioritized_list(
        self, input_type="file", extension: str | None = None
    ) -> tuple[FiberIO, ...]:
        """
        Return the fiber_ios to try, in order.

        Readers are sorted by, in turn: preferring ``extension`` first,
        catch-alls (``fallback``) last, each format's highest version (as a
        string) before any format's other versions, then format name. Each
        is then moved before or after the formats it names.
        """
        # must load all plugins before reading their extensions
        self.load_plugins()
        if extension not in self._extension_list:
            extension = None  # same order; keeps the cache to known extensions
        key = (input_type, extension)
        if (cached := self._prioritized_cache.get(key)) is not None:
            return cached
        valid = self._get_fiber_io_by_input_type(input_type)
        preferred = set(self._extension_list.get(extension, ()))
        ranked = []
        for name in sorted(self._format_version):
            versions = self._format_version[name]
            for age, ver in enumerate(sorted(versions, reverse=True)):
                io = versions[ver]
                if io in valid:
                    ranked.append(((io not in preferred, io.fallback, age > 0), io))
        fiber_ios = [io for _, io in sorted(ranked, key=lambda x: x[0])]
        out = self._prioritized_cache[key] = _order_fiber_ios(fiber_ios)
        return out

    def load_plugins(self, format: str | None = None):
        """Load plugin for specific format or ensure all formats are loaded."""
        # A format only lands in _loaded_formats (or _all_loaded) once every
        # one of its entry points is registered, so these fast paths (and
        # the lock below) keep multi-version formats from being seen half
        # loaded.
        if self._all_loaded or (format is not None and format in self._loaded_formats):
            return
        with self._lock:
            # Anything already registered (directly, or by another thread
            # while this one waited) is not pending; it only needs stamping.
            pending = set(self.unloaded_formats)
            formats = {format} if format is not None else pending
            self._loaded_formats |= formats
            # known_formats is fixed once computed, so what stays pending
            # here stays pending until it is loaded.
            self._all_loaded = not (pending - formats)
            if not (todo := formats & pending):
                return  # nothing left to load; already registered or failed
            # Plugin imports deliberately run under the lock: tracking
            # in-flight formats instead would need a claim/wait graph for a
            # step which happens once per format. The cost is that a thread
            # importing a module which defines a FiberIO waits here until
            # any in-progress load finishes.
            for form in todo:
                entries = [name for name in self._eps.index if name.startswith(form)]
                for name, loader in self._eps.loc[entries].items():
                    fiberio = self._load_entry_point(name, loader)
                    if fiberio is not None:
                        self.register_fiberio(fiberio)
                if form not in self._format_version:
                    self._failed_formats.add(form)
            # The selected format(s) should now be loaded
            assert formats.isdisjoint(self.unloaded_formats)

    def _load_entry_point(self, name: str, loader) -> FiberIO | None:
        """Load one FiberIO entry point, skipping broken registrations."""
        try:
            return loader()()
        except Exception as exc:
            msg = (
                f"Failed to load FiberIO plugin {name!r} "
                f"({exc.__class__.__name__}: {exc}); skipping it. "
                "This can happen when an entry point from a previous install "
                "is stale; reinstalling dascore (or the package providing the "
                "plugin) may fix it."
            )
            warnings.warn(msg, UserWarning, stacklevel=2)
            return None

    @_locked("_lock")
    def register_fiberio(self, fiberio: FiberIO):
        """Register a new fiber IO to manage."""
        format_name, ver = fiberio.name.upper(), fiberio.version
        id_tuple = (format_name, ver)
        if id_tuple in self._fiber_io_name_ver:
            return
        self._loaded_eps.add(fiberio.name)
        for ext in iter(fiberio.preferred_extensions):
            self._extension_list.setdefault(ext, []).append(fiberio)
        self._format_version.setdefault(format_name, {})[ver] = fiberio
        self._fiber_io_by_input_type.setdefault(fiberio.input_type, set()).add(fiberio)
        self._fiber_io_name_ver.add(id_tuple)
        # Snapshots derived from the registry are now stale.
        self._input_type_cache.clear()
        self._prioritized_cache.clear()

    @cached_method
    def get_fiberio(
        self,
        *,
        format: str | None = None,
        version: str | None = None,
        extension: str | None = None,
    ) -> FiberIO:
        """
        Return the most likely fiber_io for given inputs.

        If no such fiber_io exists, raise UnknownFiberFormat error.

        Parameters
        ----------
        format
            The format string indicating the format name
        version
            The version string of the format
        extension
            The extension of the file.
        """
        iterator = self.yield_fiberio(
            format=format,
            version=version,
            extension=extension,
        )
        fiber_io = next(iterator, None)
        # yield_fiberio raises rather than yield nothing for a format or
        # version it does not know, and with nothing named at all it yields
        # the whole registry, which is never empty.
        assert fiber_io is not None, "no fiber_io for the requested inputs"
        return fiber_io

    def yield_fiberio(
        self,
        format: str | None = None,
        version: str | None = None,
        extension: str | None = None,
        fiber_io_hint: dict[str, FiberIO] | None = None,
        input_type: str | None = None,
    ) -> Generator[FiberIO, None, None]:
        """
        Yields fiber IO object based on input priorities.

        The order is sorted in likelihood of the fiber_io being correct. For
        example, if file format is specified but file_version is not, all
        fiber_ios for the format will be yielded with the newest versions
        first in the list.

        If neither version nor format are specified but extension is all fiber_ios
        specifying the extension will be first in the list, sorted by format name
        and format version.

        If nothing is specified, all fiber_ios will be returned starting with
        the newest (the highest version) of each fiber_io, followed by older
        versions.

        Parameters
        ----------
        format
            The format string indicating the format name.
        version
            The version string of the format
        extension
            The extension of the file.
        fiber_io_hint
            If not None, a suspected fiber_io to use first. This is an
            optimization for file archives which tend to have many files of
            the same format.
        """
        fiber_io_hint = {} if fiber_io_hint is None else fiber_io_hint
        if version and not format:
            msg = "Providing only a version is not sufficient to determine format"
            raise UnknownFiberFormatError(msg)
        elif format is not None:
            self.load_plugins(format)
            yield from self._yield_format_version(format, version)
            return
        ordered = self._get_prioritized_list(input_type, extension)
        hint = fiber_io_hint.get(input_type) if input_type is not None else None
        # A hint first would pass over readers which must be tried before it.
        if hint is not None and not hint.after:
            if not any(hint.name.upper() in _format_names(x.before) for x in ordered):
                yield hint
        yield from ordered

    def _yield_format_version(self, format, version):
        """Yield file format/version prioritized fiber_ios."""
        assert isinstance(format, str), "Only works once format is known."
        format = format.upper()
        self.load_plugins(format)
        with self._lock:
            # Snapshot; the generator must not read shared state while paused.
            fiber_ios = dict(self._format_version.get(format, {}))
        # no format found
        if not fiber_ios:
            format_list = list(self.known_formats)
            msg = f"Unknown format {format}, known formats are {format_list}"
            raise UnknownFiberFormatError(msg)
        # a version is specified
        if version:
            fiber_io = fiber_ios.get(version, None)
            if fiber_io is None:
                msg = (
                    f"Format {format} has no version: [{version}] "
                    f"known versions of this format are: {list(fiber_ios)}"
                )
                raise UnknownFiberVersionError(msg)
            yield fiber_io
            return
        # reverse sort fiber_ios and yield latest version first.
        for fiber_io in dict(sorted(fiber_ios.items(), reverse=True)).values():
            yield fiber_io
        return

    def _get_format(
        self,
        path: path_types | IOResourceManager,
        file_format: str | None = None,
        file_version: str | None = None,
        fiber_io_hint: dict[str, FiberIO] | None = None,
        **kwargs,
    ) -> tuple[str, str]:
        """
        Return the file's format name and version.

        See [`dascore.io.core.get_format`](`dascore.io.core.get_format`)
        for docs.
        """
        # Probing must not announce a remote gc pause: the resource is not
        # known to be HDF5 yet, and under warnings-as-errors the warning
        # would be caught by the robustness handler below and read as
        # "wrong format", silently skipping the reader which does match.
        with IOResourceManager(path) as man, suppress_gc_pause_warning():
            # Another package's readers may find the format themselves.
            if (readers := active_readers()) is not None and (
                found := readers.get_format(
                    man, file_format, file_version, fiber_io_hint
                )
            ) is not None:
                return found
            # The source may still be an examples:// name if a manager was
            # handed in already wrapping one; the checks below need a path.
            path = resolve_example_uri(man.source)
            if isinstance(path, UPath):
                exists = path.exists()
                suffix = path.suffix
            else:
                local_path = (
                    coerce_to_local_path(path)
                    if is_local_path(path)
                    else coerce_to_upath(path)
                )
                exists = local_path.exists()
                suffix = local_path.suffix
            if not exists:
                raise FileNotFoundError(f"{path} does not exist.")
            # get extension (str minus .)
            ext = suffix[1:] if suffix else None
            input_type = self._get_input_type_name(path)
            iterator = self.yield_fiberio(
                file_format,
                file_version,
                extension=ext,
                fiber_io_hint=fiber_io_hint,
                input_type=input_type,
            )
            # Pass over a reader whose resource needs a download the config
            # refuses, to be built or read further, and drop that resource so
            # no later reader builds or reuses it. Raise the first refusal only
            # if no reader claims the file; a format the config disables is
            # refused the same way.
            cache_error, refused, disabled = None, set(), None
            for fiber_io in iterator:
                # We need to wrap this in try except to make it robust to what
                # may happen in each fiber_ios get_format method, many of which
                # may be third party code.
                func = fiber_io.get_format
                required_type = _required_resource_type(fiber_io.get_version)
                if required_type in refused:
                    continue
                func_input, format_version = None, False
                try:
                    # Get resource has to be in the try block because it can also
                    # raise, in which case the format doesn't belong.
                    func_input = man.get_resource(required_type)
                    format_version = func(func_input, _pre_cast=True)
                except RemoteCacheError as exc:
                    cache_error = cache_error or exc
                    # An untyped reader builds no shared resource to refuse.
                    if required_type is not None:
                        refused.add(required_type)
                        man.discard(required_type)
                except PickleFormatDisabledError as exc:
                    disabled = disabled or exc
                except PermissionError:
                    # Denied access is a real error, not a "wrong format"
                    # signal, so it must propagate rather than be swallowed
                    # by the robustness handler below.
                    raise
                # For robustness, we need to catch everything else here.
                except Exception:
                    pass
                finally:
                    # Seek back to 0 so the next reader can reuse the handle; one
                    # which cannot seek back (a stream) is dropped for a fresh one.
                    try:
                        getattr(func_input, "seek", lambda x: None)(0)
                    except Exception:
                        man.discard(required_type)
                if format_version:
                    return format_version
            if cache_error is not None:
                raise cache_error
            if disabled is not None:
                raise disabled
            msg = f"Could not determine file format of {man.source}"
            raise UnknownFiberFormatError(msg)

    def _get_input_type_name(self, obj):
        """Get the name of the IO type."""
        # This effectively acts as a dispatch to determine which type of
        # FiberIO could possibly read the obj.
        out = "file"
        if isinstance(obj, str | Path | UPath):
            path = coerce_to_upath(obj)
            if path.exists():
                out = "directory" if path.is_dir() else "file"
        return out


# ------------- Protocol for File Format support


class _TypeCasterMethod(Protocol):
    """
    A FiberIO method wrapped by the type caster.

    The caster stamps these markers onto the wrapped method so the io
    machinery can find the original function and the resource type the
    method wants its input coerced to.
    """

    func: Callable
    _type_caster_wrapped: bool
    _required_type: type | None

    def __call__(self, *args, **kwargs): ...


def _backend_data(fiber_io, source: ArraySource, backend: ArrayBackend):
    """
    Return the array a backend makes of a narrowed source, or None.

    None says the data are to be read into memory after all, which for a
    lazy backend the `numpy_fallback` setting allowed. A source is not
    loadable when the selection was not one window of it; see
    `ArraySource.narrow`.
    """
    if source.loadable:
        return backend.from_source(source.anchored())
    if isinstance(backend, LazyBackend):
        decide_fallback(
            f"A {fiber_io.name} patch cannot be read lazily here: it selects "
            "samples which are not next to each other, or the format names "
            "no stored array to read later",
            "it was read into memory",
        )
    return None


def _required_resource_type(method) -> type | None:
    """
    Return the resource type a FiberIO method's caster coerces its input to.

    None when the method's resource parameter carries no type hint, or
    when the method was never wrapped at all (only the base FiberIO's
    own methods, which __init_subclass__ does not visit).
    """
    return getattr(method, "_required_type", None)


def _type_caster(func, sig, required_type, arg_name):
    """A decorator for casting types for arguments of cast ind."""
    fun_name = func.__name__

    # this is a subclass of a FiberIO subclass and its key methods
    # have already been wrapped. Just return.
    if getattr(func, "_type_caster_wrapped", False):
        return func

    @wraps(func)
    def _wrapper(*args, _pre_cast=False, **kwargs):
        """Wraps args but performs coercion to get proper stream."""
        # TODO look at replacing this with pydantic's type_guard thing.

        # this allows us to fast-track calls from generic functions
        if required_type is None or _pre_cast:
            return func(*args, **kwargs)
        bound = sig.bind(*args, **kwargs)
        new_kw = bound.arguments
        resource = new_kw.pop(arg_name)
        new_resource = None
        try:
            new_resource = get_handle_from_resource(resource, required_type)
            new_kw[arg_name] = new_resource
            # kwargs is included in bound arguments, need to re-attach
            new_kw.update(new_kw.pop("kwargs", {}))
            out = func(**new_kw)
        except BaseException as e:
            # A handle created here must be released even on failure,
            # including on KeyboardInterrupt: leaking a remote handle leaves
            # garbage collection paused for as long as the traceback is
            # retained. Abort rather than close, so a failed remote write
            # discards its temp file instead of uploading a partial one.
            if new_resource is not None and new_resource is not resource:
                with suppress(Exception):
                    release_handle(new_resource, abort=True)
            # get_format reports "not my format" by returning False rather
            # than raising, so an ordinary Exception becomes False here.
            # Everything else propagates, including a BaseException raised
            # inside get_format: the catch is only this wide so the cleanup
            # above runs on a KeyboardInterrupt, not to swallow one.
            if fun_name not in {"get_format", "get_version"} or not isinstance(
                e, Exception
            ):
                raise
            out = None if fun_name == "get_version" else False
        else:
            # if a new file handle was created we need to close it now. But it
            # shouldn't close any passed in, that should happen up the stack.
            if new_resource is not resource:
                release_handle(new_resource)
        return out

    # attach the function and required type for later use
    caster = cast(_TypeCasterMethod, _wrapper)
    caster.func = func
    # subclasses of FIBERIO subclasses can wrap this twice, so we mark
    # it to avoid that scenario.
    caster._type_caster_wrapped = True
    # also specify required type
    caster._required_type = required_type

    return caster


def _is_wrapped_func(func1, func2):
    """Small helper function to determine if func1 is func2, unwrapping decorators."""
    func = func1
    while hasattr(func, "func") or hasattr(func, "__func__"):
        func = getattr(func, "func", func)
        func = getattr(func, "__func__", func)
    return func is func2


# The array hooks marked as returning stored bytes. A registry rather than
# an attribute, which `functools.wraps` would copy onto any wrapper.
_BYTE_HOOKS: set[Callable] = set()


def _returns_stored_bytes(func: Callable) -> Callable:
    """
    Mark an array hook as returning its dataset's stored bytes.

    The source's offsets may then stand in for it; a wrapper is not marked.
    """
    _BYTE_HOOKS.add(func)
    return func


def _version_sort_key(version: str) -> list[tuple[int, int | str]]:
    """Order version strings numerically, e.g. 0.100 after 0.0 and 10 after 9."""
    # Tag each part so numbers and text never compare directly.
    return [(0, int(x)) if x.isdigit() else (1, x) for x in version.split(".")]


class FiberIO:
    """
    Interface for a fiber data format; subclass it to add format support.
    """

    name: str = ""
    version: str = ""
    preferred_extensions: tuple[str, ...] = ()
    # Whether this format expects a directory or a single file.
    input_type: Literal["file", "directory"] = "file"
    # True when a single resource can hold more than one patch.
    multi_patch_write: bool = False
    # True for a catch-all reader, tried after every other reader and never
    # as the next file's first guess.
    fallback: bool = False
    # Format names this is tried before, or after, whatever the order
    # otherwise; e.g. a plugin reading some zarr stores sets ("ZARR",).
    before: tuple[str, ...] = ()
    after: tuple[str, ...] = ()

    manager = _FiberIOManager(FIBER_IO_GROUP)

    # The public methods each private hook this class itself defines was
    # written against, as the class had them; see `_paired_hook`.
    _hook_pairs: FrozenDict = FrozenDict()

    # Methods using automatic type casting and the parameter index to cast.
    _automatic_type_casters = FrozenDict(
        {
            "read_array": 1,
            "get_metadata": 1,
            "write": 2,
            "get_version": 1,
        }
    )

    def unit_members(self, path) -> list | None:
        """
        Return the files identifying a directory unit of this format, if any.

        None means the whole unit, every member file, identifies it.
        """
        return None

    def get_version(self, resource) -> str | None:
        """Return this family's file version, or None for another family."""
        msg = f"FiberIO: {self.name} has no get_version method"
        raise NotImplementedError(msg)

    def get_metadata(self, resource, *, snap: snap_type = True) -> list[dc.PatchMeta]:
        """
        Return the metadata of each logical patch in a resource.

        The coordinates declare the array's dimensions and shape, and the
        metadata declares its dtype. Multi-patch readers put their logical key
        in `ArraySource`. The framework supplies the source path, format,
        and version. `snap` names the dimensions whose stored labels come
        back on a grid (built by `dascore.io.utils.stored_coord`): True for
        every one-dimensional numeric or time-like dimension, False for
        none, or a name or tuple of names. Its default here is the format's
        default, which `read` and `scan` use when given None. Neither setting
        includes unwritten samples.
        """
        msg = f"FiberIO: {self.name} has no get_metadata method"
        raise NotImplementedError(msg)

    def read_array(
        self, resource, windows: windows_type = (), key: str = ""
    ) -> np.ndarray:
        """
        Read one logical patch's array over half-open positional windows.

        `windows` holds a `(start, stop)` sample range for each axis of the
        returned array, in order, as `array[start:stop, ...]` would; an entry
        of `None`, or an axis left off the end, is returned whole; the
        framework really does pass `None`, so an implementer must take it.
        The array has the axis order, shape, and dtype declared by
        `get_metadata`, including format-specific layout and scaling. `key`
        names the array: the logical patch of a multi-patch resource, or a
        path inside the resource. Readers which cannot slice storage decode
        and then slice.
        """
        msg = f"FiberIO: {self.name} has no read_array method"
        raise NotImplementedError(msg)

    def _prepare_array_reader(
        self, resource, *, key: str = ""
    ) -> Callable[[windows_type], np.ndarray]:
        """Return a reader of `key`'s windows in a borrowed, open resource.

        `resource` is already the type `read_array` asks for, and the
        caller owns it: the reader, and anything it retains such as a
        dataset, is valid only until the caller closes it. The reader
        takes and returns what `read_array` does. A reader may resolve
        what it needs to find or decode the array here, but must not read
        the payload. This default calls `read_array` for every request.
        """
        array_func = cast(_TypeCasterMethod, self.read_array)
        seek = getattr(resource, "seek", lambda x: None)

        def read(windows):
            seek(0)
            return array_func(resource, windows, key=key, _pre_cast=True)

        return read

    def _prepare_read(self, manager, snap, keys=frozenset()):
        """Return metadata and a loader for ordered ``(windows, key)`` requests.

        Built-in readers can retain parsed headers in the loader's closure.
        This hook is never used by scans; it must preserve the public metadata
        and array contracts and retain nothing after the read completes.
        Non-empty `keys` are the only native keys the read wants; a reader
        may then omit the metadata of other keyed patches.
        """
        resource = manager.get_resource(_required_resource_type(self.get_metadata))
        metadata_func = cast(_TypeCasterMethod, self.get_metadata)
        patches = metadata_func(resource, snap=snap, _pre_cast=True)
        getattr(resource, "seek", lambda x: None)(0)

        def load(requests):
            prepare = _paired_hook(self, "_prepare_array_reader")
            readers = {}
            for windows, key in requests:
                if (read := readers.get(key)) is None:
                    resource = manager.get_resource(
                        _required_resource_type(self.read_array)
                    )
                    read = readers[key] = prepare(resource, key=key)
                yield read(windows)

        return patches, load

    def read(
        self,
        resource,
        *,
        snap: snap_type | None = None,
        samples: bool = False,
        source_patch_key: str | Iterable[str] = "",
        **select,
    ) -> dc.Spool:
        """
        Read patches by selecting metadata and loading the resulting array windows.

        Coordinate queries are resolved on the original sample grid without
        recording a processing operation. `source_patch_key` selects logical
        patches, and matching attribute queries filter metadata before data
        are read. `snap` names the dimensions whose stored labels come back
        on a grid: None (the default) the format's own names, True every
        one-dimensional numeric or time-like dimension, False none, or a
        name or tuple of names, each of which must be such a dimension. The
        deprecated `snap_dims` spelling still works, with a warning, and an
        explicit `snap` wins. `samples=True` interprets coordinate selections
        as sample indices. `source_patch_key` accepts one logical key or an
        iterable of keys.
        """
        provenance_source = select.pop("_provenance_source", None)
        path_attrs = select.pop("_path_attrs", None)
        snap = _resolve_snap(self, snap, select.pop("snap_dims", None))
        wanted = normalize_source_patch_keys(source_patch_key)
        relative = select.pop("relative", False)
        out = []
        identity = None
        if provenance_source is not None:
            identity = source_identity(provenance_source)
        with IOResourceManager(resource) as manager:
            prepared = _prepared(self, manager, snap, wanted)
            patches, load = prepared or _paired_hook(self, "_prepare_read")(
                manager, snap, keys=wanted
            )
            # Filter before validating and stamping; ids and positional keys
            # keep the whole-resource ordinal. A bad entry fails validation.
            patches = list(patches)  # a reader may yield its metadata
            indices = [
                index
                for index, patch in enumerate(patches)
                if not wanted
                or (
                    (getattr(patch, "_source", None) or ArraySource()).key or str(index)
                )
                in wanted
            ]
            chosen = [_validate_metadata(patches[index]) for index in indices]
            _check_snap_names(chosen, snap, self)
            if provenance_source is not None:
                chosen = _stamp_source_ids(
                    patches,
                    self.name,
                    self.version,
                    provenance_source,
                    indices=indices,
                    describe=self.input_type != "directory",
                    snap=snap,
                    default_snap=_default_snap(type(self)),
                    identity=identity,
                    path_attrs=path_attrs,
                )
            selected, requests = [], []
            for index, patch in zip(indices, chosen, strict=True):
                origin = patches[index]._source or ArraySource()
                source = patch._source or ArraySource()
                key = source.key or (str(index) if len(patches) > 1 else "")
                queries = {
                    name: value
                    for name, value in select.items()
                    if name in patch.coords.coord_map
                    and patch.coords.coord_map[name].ndim == 1
                    and value is not None
                }
                flat_attrs = patch.attrs.flat_dump() if select else {}
                attr_queries = {
                    name: value
                    for name, value in select.items()
                    if name in flat_attrs
                    and not (pd.api.types.is_scalar(value) and pd.isna(value))
                }
                if (
                    attr_queries
                    and not filter_df(pd.DataFrame([flat_attrs]), **attr_queries)[0]
                ):
                    continue
                coords, indexers = patch.coords.select_indexers(
                    relative=relative, samples=samples, **queries
                )
                if not coords.size and queries:
                    continue
                windows, residual = selection_windows(patch.coords, indexers)
                # Directory member paths pin array loading to the metadata entry,
                # while public keys and source-derived IDs retain their ordinals.
                array_key = (
                    origin.path
                    if self.input_type == "directory" and origin.path
                    else key
                )
                requests.append((windows, array_key))
                index = tuple(indexers.get(x, slice(None)) for x in patch.dims)
                # Only a contiguous read is what the source alone would load.
                source = replace(source, key=key).narrow(index)
                selected.append(
                    (patch, coords, source, windows, residual, queries, index)
                )
            backend = read_backend()
            # Which arrays the backend made of a stored window, whole.
            made = [False] * len(selected)
            if backend is None:
                arrays = load(requests)
            else:
                # What the backend cannot make of a stored array is read
                # now, where the setting allows a lazy one to.
                arrays: list[Any] = [
                    _backend_data(self, x[2], backend) for x in selected
                ]
                made = [x is not None for x in arrays]
                eager = [n for n, x in enumerate(arrays) if x is None]
                loaded = load([requests[n] for n in eager]) if eager else ()
                for n, data in zip(eager, loaded, strict=True):
                    arrays[n] = data
            for selection, data, whole in zip(selected, arrays, made, strict=True):
                patch, coords, source, windows, residual, queries, index = selection
                expected = (
                    tuple(stop - start for start, stop in windows)
                    if patch.dims
                    else patch.shape
                )
                # A backend which reads for itself states its library's dtype.
                held = _as_numpy_dtype(data.dtype)
                if data.shape != expected or held != np.dtype(patch.dtype):
                    msg = (
                        f"{self.name}.read_array returned {data.shape}/{data.dtype}; "
                        f"metadata declared {expected}/{patch.dtype}."
                    )
                    raise InvalidFiberIOError(msg)
                # What a backend made is the window itself, and is its own
                # to keep as it is: indexing it could read or convert it.
                if not whole:
                    data = _apply_union_indexers(residual, data)
                attrs = _selected_read_attrs(
                    patch.attrs,
                    patch._source,
                    source,
                    queries,
                    coords=patch.coords,
                    new_coords=coords,
                    indexer=index,
                    relative=relative,
                    samples=samples,
                )
                # The ids were worked out above; the read is the operation.
                with operation_context():
                    new = patch.update(coords=coords, attrs=attrs).to_patch(data)
                # A patch whose array a backend made keeps where its file
                # is from wherever it was read, as the array itself does.
                new._source = source if backend is None else source.anchored()
                out.append(new)
        return dc.spool(out)

    def scan(
        self, resource, *, snap: snap_type | None = None, timestamp=None, **kwargs
    ) -> list[dc.PatchMeta]:
        """
        Return patch metadata; the dispatcher attaches source provenance.

        `snap` is as for `read`.
        """
        snap = _resolve_snap(self, snap)
        if self.input_type == "directory":
            resource = coerce_to_upath(resource)
            resource = resource if resource.is_dir() else resource.parent
        with IOResourceManager(resource) as manager:
            found = _prepared(self, manager, snap)
            # Cast outside the best-effort scan handler: invalid input types
            # are caller errors, not an unsupported file variant. A scan hands
            # over the manager uncast where another package's readers read it.
            cast = kwargs.get("_pre_cast") and not isinstance(
                resource, IOResourceManager
            )
            metadata_resource = (
                resource
                if cast or found is not None
                else manager.get_resource(_required_resource_type(self.get_metadata))
            )
            metadata_kwargs = {"snap": snap}
            if getattr(self.get_metadata, "_type_caster_wrapped", False):
                metadata_kwargs["_pre_cast"] = True
            try:
                patches = (
                    self.get_metadata(metadata_resource, **metadata_kwargs)
                    if found is None
                    else list(found[0])
                )
            except NotImplementedError as exc:
                if _is_wrapped_func(self.get_metadata, FiberIO.get_metadata):
                    raise
                warnings.warn(str(exc), UserWarning, stacklevel=2)
                return []
        _check_snap_names(patches, snap, self)
        if timestamp is not None:
            patches = [
                patch
                for patch in patches
                if self._updated_after(
                    (patch._source or ArraySource()).path or resource, timestamp
                )
            ]
        return patches

    def write(self, spool: dc.Patch | dc.Spool, resource, **kwargs):
        """Write the spool to a resource (eg path, stream, etc.)."""
        msg = f"DASCore can't write format {self.name} version {self.version}."
        raise NotImplementedError(msg)

    def get_format(self, resource, **kwargs) -> tuple[str, str] | Literal[False]:
        """Derive the format name and version from the family detector."""
        detector = cast(_TypeCasterMethod, self.get_version)
        version = detector(resource, _pre_cast=kwargs.get("_pre_cast", False))
        return (self.name, version) if version is not None else False

    @property
    def implements_write(self) -> bool:
        """Return whether the reader supports writing."""
        return not _is_wrapped_func(self.write, FiberIO.write)

    @classmethod
    def get_supported_io_table(cls, combine_versions: bool = False):
        """
        Return the supported formats, versions, and optional write capability.

        Parameters
        ----------
        combine_versions
            If True, return one row per format, sorted by name: its versions
            joined in numeric order, and `write` True if any version writes.
        """
        cls.manager.load_plugins()
        table = pd.DataFrame(
            [
                {"name": name, "version": version, "write": io.implements_write}
                for name, versions in cls.manager._format_version.items()
                for version, io in versions.items()
            ]
        )
        if not combine_versions:
            return table

        def _join(versions):
            return ", ".join(sorted(map(str, versions), key=_version_sort_key))

        return (
            table.groupby("name", sort=True)
            .agg(version=("version", _join), write=("write", "any"))
            .reset_index()
        )

    def _updated_after(self, resource, timestamp):
        """Determine if the resource was updated after specified mtime."""
        if not timestamp:
            return True
        is_remote = not is_local_path(resource)
        try:
            path = (
                coerce_to_upath(resource)
                if is_remote
                else coerce_to_local_path(resource)
            )
            return path.stat().st_mtime > timestamp
        except Exception:
            if not is_remote:
                return False
            warnings.warn(
                "Remote path backend does not expose reliable mtime; "
                "continuing scan without timestamp filtering.",
                UserWarning,
                stacklevel=2,
            )
            return True

    def __hash__(self):
        """FiberIO instances should be uniquely defined by (format, version)."""
        return hash((self.name, self.version))

    def __init_subclass__(cls, **kwargs):
        """Hook for registering subclasses."""
        # check that the subclass is valid
        if not cls.name:
            msg = "You must specify the file format with the name field."
            raise InvalidFiberIOError(msg)
        # register fiber_io; a mixin may sit ahead of the FiberIO ancestor
        parent = next(x for x in cls.__mro__[1:] if issubclass(x, FiberIO))
        _warn_old_interface(cls)  # first, so an error leaves nothing registered
        parent.manager.register_fiberio(cls())
        # decorate methods for type-casting
        for name, param_ind in cls._automatic_type_casters.items():
            method = getattr(cls, name)
            sig = inspect.signature(method)
            arg_name = list(sig.parameters)[param_ind]
            required_type = get_type_hints(method).get(arg_name)
            method_wrapped = _type_caster(method, sig, required_type, arg_name)
            if method in _BYTE_HOOKS:  # the caster's wrapper keeps the mark
                _BYTE_HOOKS.add(method_wrapped)
            setattr(cls, name, method_wrapped)
        # Keep the methods each hook was written against, so subclass and
        # runtime wrappers of them take effect.
        own = {
            hook: {name: getattr(cls, name) for name in names}
            for hook, names in _HOOK_METHODS.items()
            if hook in cls.__dict__
        }
        # Only the class's own hooks: another base may supply the rest.
        cls._hook_pairs = FrozenDict(own)


def _warn_old_interface(cls):
    """Warn when a subclass only overrides the removed reader methods."""

    def overridden(name):
        return not _is_wrapped_func(getattr(cls, name), getattr(FiberIO, name))

    new = ("get_version", "get_metadata", "read_array")
    over = [x for x in ("get_format", "scan", "read") if overridden(x)]
    if over and not any(overridden(x) for x in new):
        msg = (
            f"FiberIO {cls.__name__} overrides {', '.join(over)} but none of "
            f"{', '.join(new)}, through which DASCore now detects and reads "
            "formats; without them its files may not be found or read."
        )
        skip = (str(Path(dc.__file__).parent),)
        warnings.warn(msg, DASCoreWarning, skip_file_prefixes=skip)


# The public methods each private FiberIO hook is paired with.
_HOOK_METHODS = FrozenDict(
    {
        "_prepare_read": ("get_metadata", "read_array"),
        "_prepare_array_reader": ("read_array",),
    }
)


def _paired_hook(fiber_io: FiberIO, hook: str) -> Callable:
    """
    Return a private hook, or FiberIO's own if a method it pairs with changed.

    A reader's hook is valid only for the public methods it was written
    against; a subclass or runtime override of one must not be bypassed.
    The record checked is the one kept by the class which defines the
    selected hook, whichever base that is; a hook with no record, such as
    one a plain mixin supplies, is not trusted.
    """
    owner = next(x for x in type(fiber_io).__mro__ if hook in x.__dict__)
    paired = owner.__dict__.get("_hook_pairs", {}).get(hook)
    if paired is None or any(
        getattr(getattr(fiber_io, name), "__func__", None) is not expected
        for name, expected in paired.items()
    ):
        return getattr(FiberIO, hook).__get__(fiber_io)
    return getattr(fiber_io, hook)


def _prepared(fiber_io: FiberIO, manager, snap, keys=frozenset()):
    """What active readers of another package prepare to read, or None."""
    readers = active_readers()
    return (
        None if readers is None else readers.prepare_read(fiber_io, manager, snap, keys)
    )


def _default_snap(cls: type[FiberIO]) -> snap_type:
    """The names a format snaps unless told otherwise: its hook's default."""
    # Keyed on the hook, not the class: a class can swap its hook.
    return _hook_default_snap(cls.get_metadata)


@cache
def _hook_default_snap(get_metadata) -> snap_type:
    """The default of a metadata hook's snap parameter, True if it has none."""
    param = inspect.signature(get_metadata).parameters.get("snap")
    if param is None or param.default is inspect.Parameter.empty:
        return True
    return param.default


def _resolve_snap(fiber_io: FiberIO, snap, snap_dims=None) -> snap_type:
    """
    Return the snap a read or scan uses: the format's default for None.

    `snap_dims` is the spelling DASCore 0.1.24's Terra15 reader took; it
    still works, with a warning, and an explicit `snap` wins.
    """
    if snap_dims is not None:
        msg = (
            "snap_dims is deprecated and will be removed in a future version; "
            "pass snap, which takes the same values."
        )
        warnings.warn(msg, DeprecationWarning, skip_file_prefixes=(_DASCORE_DIR,))
        snap = snap_dims if snap is None else snap
    return _default_snap(type(fiber_io)) if snap is None else snap


def _check_snap_names(patches, snap: snap_type, fiber_io: FiberIO) -> None:
    """Raise if `snap` names what a patch has no snappable dimension of."""
    if snap is None or isinstance(snap, bool):
        return
    for patch in patches:
        for name in iterate(snap):
            coord = patch.coords.coord_map.get(name)
            if name in patch.dims and np.dtype(coord.dtype).kind in "iufmM":
                continue
            msg = (
                f"snap names {name!r}, but this {fiber_io.name} patch has no "
                f"numeric or time-like dimension of that name; its dimensions "
                f"are {patch.dims}. Name only those, or pass snap=True to "
                "snap them all."
            )
            raise ParameterError(msg)


class H5ArrayMixin:
    """
    Describe and slice a single-patch HDF5 format's array from its dataset.

    List this class before `FiberIO` in the bases. `get_metadata` must name
    its data with `ArraySource(key=<dataset>.name)`, as `_dataset_meta` does.
    """

    # Supplied by the FiberIO this is mixed into.
    get_metadata: Callable[..., list[dc.PatchMeta]]

    @staticmethod
    def _dataset_meta(attrs, coords, dataset: H5pyDataset) -> list[dc.PatchMeta]:
        """Return a one-item PatchMeta list whose array is `dataset`."""
        source = _dataset_source(dataset, key=dataset.name)
        dtype = str(dataset.dtype)
        return [dc.PatchMeta(attrs=attrs, coords=coords, dtype=dtype, source=source)]

    @_returns_stored_bytes
    def read_array(
        self, resource: H5Reader, windows: windows_type = (), key: str = ""
    ) -> np.ndarray:
        """Slice the dataset `key` names, defaulting to the metadata's own."""
        if not key:
            metadata_func = cast(_TypeCasterMethod, self.get_metadata)
            key = metadata_func(resource, _pre_cast=True)[0]._source.key
        return slice_dataset(resource[key], windows)


def _dataset_source(dataset: H5pyDataset, key: str = "") -> ArraySource:
    """
    Return a source for a dataset, with its offsets if plain reads find them.

    The stored shape and the stat of the file holding the dataset come
    with them, for `_stamp_source_ids` to check against what was scanned.
    """
    layout = stored_byte_layout(dataset)
    if layout is None:
        return ArraySource(key=key)
    size, mtime = _size_and_mtime(os.fstat(dataset.file.id.get_vfd_handle()))
    offsets, rows = layout
    return ArraySource(
        key=key,
        offsets=offsets,
        chunk_rows=rows,
        extent=tuple(dataset.shape),
        mtime_ns=mtime,
        size_bytes=size,
    )


@_reinit_after_fork
def _reinit_manager_lock():
    """Install a fresh lock on the FiberIO manager; see _reinit_after_fork."""
    FiberIO.manager._lock = RLock()


# What a reader which keeps its own patch ids leaves behind for `read` to
# find. Only a format which stores an id sets it; see the DASDAE reader.
STORED_ORIGIN_ID = "_stored_origin_id"
# A reader which knows exactly which dimensions it snapped states them in
# this private attr, comma-separated ("" for none, and stated even then).
# The read then derives an id only where labels moved: nothing moved reads
# the stored thing however `snap` was spelled, and moved labels are an
# operation on it. Attrs hold no sequences, hence the text.
SNAPPED_DIMS = "_snapped_dims"


def _source_stats(source) -> tuple[int | None, int | None]:
    """
    Return a source's size and modification time, or nothing for both.

    Nothing is not a failure: a stream and some remote backends have
    neither, and an id which says so is better than one which pretends
    the fields were equal.

    A remote source is stat-ed too. One metadata request is nothing
    beside reading the bytes, and an object rewritten under the same key
    would otherwise keep the id of what it replaced.

    A directory is covered by its members rather than by itself: a
    directory's own mtime moves when members come and go, but not when
    one of them is rewritten, which is exactly the case worth catching.
    """
    try:
        path = (
            coerce_to_local_path(source)
            if is_local_path(source)
            else coerce_to_upath(source)
        )
        if path.is_dir():
            return _directory_stats(path)
        return _size_and_mtime(path.stat())
    except Exception:
        # A source which will not answer is one with no size and no
        # mtime, which is what the id then says of it.
        return None, None


def _directory_members(path) -> list:
    """
    Return the files which identify a directory-format unit, in a fixed order.

    A unit whose format names its `unit_members` is identified by those
    alone, so a store of many chunks costs a few stats rather than one per
    chunk; a member rewritten in place with those untouched goes unseen.
    Otherwise every file counts, sorted by relative path. Hidden files are
    members (zarr format 2 keeps its metadata in them); only a DASCore index
    inside the unit (an older version put one there) is not.
    """
    for fiber_io in FiberIO.manager._get_prioritized_list("directory"):
        if members := fiber_io.unit_members(path):
            return members
    members = (
        x for x in path.rglob("*") if x.is_file() and not x.name.startswith(INDEX_NAME)
    )
    return sorted(members, key=lambda x: x.relative_to(path).as_posix())


def _size_and_mtime(stat) -> tuple[int | None, int | None]:
    """Return one stat result's size and modification time in nanoseconds."""
    size = getattr(stat, "st_size", None)
    mtime = getattr(stat, "st_mtime_ns", None)
    if mtime is None and (seconds := getattr(stat, "st_mtime", None)) is not None:
        mtime = int(seconds * 1_000_000_000)
    return (None if size is None else int(size), None if mtime is None else int(mtime))


def _directory_stats(path) -> tuple[int, int]:
    """
    Return the total size and latest modification time of a directory.

    A directory-format source is one scan unit made of many files, and
    the two numbers stand for all of them: a member rewritten in place
    moves the latest mtime, and one which changes length moves the total
    even if a clock does not. A directory's own stat says neither, which
    is why it is not used. The members are those `_directory_members` names.
    """
    stats = [_size_and_mtime(x.stat()) for x in _directory_members(path)]
    return (
        sum(size or 0 for size, _ in stats),
        max((mtime or 0 for _, mtime in stats), default=0),
    )


def _source_path_string(source) -> str:
    """
    Return how a source spells itself, or nothing if it does not.

    An open file names the path it was opened on, and a manager names
    what it was built around, so reading a file by handle is reading the
    same data as reading it by name.
    """
    if isinstance(source, IOResourceManager):
        source = source.source
    # An id names the file an examples:// name resolves to, not the name.
    source = resolve_example_uri(source)
    if isinstance(source, str | Path | UPath):
        return _canonical_path(source)
    for attribute in ("_dascore_source_path", "name", "filename"):
        if value := getattr(source, attribute, ""):
            # A file object opened on a descriptor names an int, which is
            # not a path and is not the same one twice.
            if isinstance(value, str | Path | UPath):
                return _canonical_path(value)
    return ""


def _canonical_path(path) -> str:
    """
    Return the one spelling of a path an id is derived from.

    A local path resolves, so a relative spelling, an absolute one and the
    one a spool absolutizes out of its index all name a single datum --
    which is what lets a patch scanned through a spool and the same patch
    read straight off disk agree about which data they are.

    A URI is left alone: it is already absolute, and resolving one would
    only mangle it.
    """
    text = str(path)
    if not is_local_path(text):
        return text
    try:
        # `coerce_to_local_path` rather than `Path`: a local file may be
        # spelled as a `file://` URI, which `Path` would read as a
        # relative directory called `file:` and resolve against the
        # working directory.
        return str(coerce_to_local_path(text).resolve())
    except Exception:
        # A path the filesystem will not answer for is still a path, and
        # a spelling nothing can canonicalize is better than none.
        return text


def source_identity(source) -> tuple[str, int | None, int | None]:
    """
    Return what a source is: its canonical path, its size and its mtime.

    The three fields of a derived id which come from the source rather
    than from the reader; see
    [`origin_id_for`](`dascore.utils.identity.origin_id_for`).
    """
    if not (path := _source_path_string(source)):
        return "", None, None
    return path, *_source_stats(path)


def _array_reader(
    fiberio: FiberIO, resource, key: str
) -> Callable[[windows_type], np.ndarray]:
    """
    Return a reader of `key`'s windows in an open resource.

    An absolute HDF5 path is answered here, with the stored values; any
    other key goes to the format's prepared reader.
    """
    if key.startswith("/") and isinstance(resource, _ManagedH5pyFile):
        stored = resource[key] if key in resource else None
        if not isinstance(stored, H5pyDataset):
            # A reader which never consults `key` would answer with its
            # own default array, so the path is refused here instead.
            msg = f"'{key}' names no stored array in {resource.filename}."
            raise PatchAttributeError(msg)
        return lambda windows: np.asarray(slice_dataset(stored, windows))
    return _paired_hook(fiberio, "_prepare_array_reader")(resource, key=key)


def _returns_bytes(fiberio: FiberIO) -> bool:
    """Whether a reader's arrays are its datasets' bytes as stored."""
    hook = _paired_hook(fiberio, "_prepare_array_reader")
    if getattr(hook, "__func__", None) is FiberIO._prepare_array_reader:
        hook = fiberio.read_array
    return getattr(hook, "__func__", None) in _BYTE_HOOKS


def _open_bytes(source: ArraySource):
    """Open the local file a source records offsets in, or return None."""
    if not is_local_path(source.path):
        return None
    try:
        return open(coerce_to_local_path(source.path), "rb", buffering=0)
    except OSError:
        return None


def _read_bytes(handle, stat, source: ArraySource) -> np.ndarray | None:
    """
    Read a source's window from its offsets, or return None for its reader.

    The window's rows are read at full width, abutting chunks in one read,
    then sliced. None when that is over four times the bytes asked for, the
    file's stat is not the one recorded, before or after the reads (nothing
    locks the file), or a read reaches the end of the file.
    """
    if not source.offsets or stat != (source.size_bytes, source.mtime_ns):
        return None
    dtype, (start, stop), *rest = np.dtype(source.dtype), *source.windows
    row, per = prod(source.extent[1:]) * dtype.itemsize, source.chunk_rows
    if (stop - start) * row > 4 * source.size * dtype.itemsize:
        return None
    spans: list[list[int]] = []
    for chunk in range(start // per, -(-stop // per)):
        low, high = max(start, chunk * per), min(stop, (chunk + 1) * per)
        offset = source.offsets[chunk] + (low - chunk * per) * row
        if spans and sum(spans[-1]) == offset:
            spans[-1][1] += (high - low) * row
        else:
            spans.append([offset, (high - low) * row])
    out = np.empty((stop - start, *source.extent[1:]), dtype)
    view, done = memoryview(out.reshape(-1).view(np.uint8)), 0
    for offset, size in spans:
        handle.seek(offset)
        stop = done + size
        while done < stop:  # one read returns at most about 2 GiB
            if not (got := handle.readinto(view[done:stop])):
                return None
            done += got
    if _size_and_mtime(os.fstat(handle.fileno())) != stat:
        return None
    return np.ascontiguousarray(out[(slice(None), *(slice(*x) for x in rest))])


@contextmanager
def _open_array_reader(
    source: ArraySource, path=None
) -> Iterator[Callable[[ArraySource], np.ndarray]]:
    """
    Open the resource a source names, and yield a loader of sources in it.

    The loader takes any source of the same path, format and version, and
    checks what it reads against the source's description. The resource is
    opened once, a reader is prepared once per key, and all are released
    when the context exits, however it exits; the arrays stay valid.
    ``path`` opens the resource in place of the source's string, for a
    path which carries more (a remote store's options).

    Without `path`, a source recording where its bytes are in a local file,
    unchanged since, is read with plain file reads when its reader is marked
    as returning stored bytes; the resource is opened only for the sources
    which cannot be.
    """
    fiberio = FiberIO.manager.get_fiberio(format=source.format, version=source.version)
    with ExitStack() as stack:
        handle = stat = fallback = None
        if path is None and source.offsets and _returns_bytes(fiberio):
            handle = _open_bytes(source)
        if handle is not None:
            stack.enter_context(handle)
            stat = _size_and_mtime(os.fstat(handle.fileno()))

        def load(source: ArraySource) -> np.ndarray:
            nonlocal fallback
            if (
                handle is not None
                and (out := _read_bytes(handle, stat, source)) is not None
            ):
                return out
            if fallback is None:
                fallback = stack.enter_context(
                    _open_stored_reader(fiberio, source, path)
                )
            return fallback(source)

        yield load


@contextmanager
def _open_stored_reader(fiberio: FiberIO, source: ArraySource, path=None):
    """Open a source's resource, and yield a loader of sources in it."""
    readers = {}

    def load(source: ArraySource) -> np.ndarray:
        if (read := readers.get(source.key)) is None:
            read = readers[source.key] = _array_reader(fiberio, resource, source.key)
        out = read(source.windows)
        if out.shape != source.shape or np.dtype(out.dtype) != np.dtype(source.dtype):
            msg = (
                f"{source.path} gave {out.shape}/{out.dtype}; its source declared "
                f"{source.shape}/{source.dtype}. The resource may have changed."
            )
            raise InvalidFiberIOError(msg)
        return out

    with IOResourceManager(source.path if path is None else path) as manager:
        resource = manager.get_resource(_required_resource_type(fiberio.read_array))
        try:
            yield load
        finally:
            # A retained dataset must not outlive the handle it was found in.
            readers.clear()


def _load_array_source(source: ArraySource) -> np.ndarray:
    """Read the array a source describes, checking it against the description."""
    with _open_array_reader(source) as load:
        return load(source)


def _selected_read_attrs(
    attrs,
    before,
    after,
    queries,
    *,
    coords=None,
    new_coords=None,
    indexer=None,
    relative: bool = False,
    samples: bool = False,
):
    """
    Return the attrs of a patch a read trimmed as it loaded.

    A selection pushed into the reader names what the same selection on
    the loaded patch names: a window of it where the read kept one run of
    samples along each dimension, and otherwise what `Patch.select`
    derives from it.

    Parameters
    ----------
    attrs
        The attrs of the whole patch the reader described.
    before, after
        The sources of the whole and the trimmed arrays, if any.
    queries
        The coordinate selections the reader carried out.
    coords, new_coords, indexer
        The coordinates before and after the trim, and what it took along
        each dimension; see
        [`narrowed_data_id`](`dascore.utils.identity.narrowed_data_id`).
    relative, samples
        How those selections were meant.
    """
    # Without a selection the read kept no window of the patch it described.
    kept = indexer if queries else None
    window = narrowed_data_id(attrs, before, after, coords, new_coords, kept)
    if window is None and not queries:
        return attrs
    if not ids_enabled():
        # A trimmed read claims no id rather than the whole file's.
        return _without_ids(attrs)
    operation = None
    if window is None:
        # Imported here rather than at module scope: the operations are
        # built on top of the I/O framework this module holds.
        from dascore.proc.coords import Select  # noqa: PLC0415

        try:
            operation = Select(
                **queries, relative=relative, samples=samples
            ).operation_id
        except Exception as error:
            # A bound the encoder cannot spell still read the data it asked
            # for; only its id is unknown, and never the whole file's.
            warn_random_id("select", error)
    return attrs.update(**result_ids([attrs], operation, data_id=window))


def _stamp_source_ids(
    patches: list[dc.Patch],
    file_format: str,
    file_version: str,
    source,
    *,
    indices: Sequence[int] | None = None,
    describe: bool = False,
    snap: snap_type | None = None,
    default_snap: snap_type = True,
    identity: tuple[str, int | None, int | None] | None = None,
    path_attrs: _PathAttrs | None = None,
) -> list[dc.Patch]:
    """
    Stamp selected patches, retaining their original source ordinals and keys.

    `describe` makes each source loadable; only for whole, unselected arrays
    which `read_array` can find by key. `snap` is the decode option the
    metadata were read under: one other than the format's `default_snap`
    makes a different array of the same bytes, so it is an operation on the
    stored thing. `identity` is the source's stat, taken before its metadata
    were read; byte offsets are kept only when their recorded stat matches it
    and the patch has the stored shape. `path_attrs` is what the folders
    above the source state over its patches, which names them apart from it.
    """
    indices = range(len(patches)) if indices is None else indices
    if not indices:
        return []
    path, size_bytes, mtime_ns = identity or source_identity(source)
    reload_path = str(_get_reloadable_source_path(source) or "")
    decode = read_operation_id(snap, default_snap)
    out = []
    for index in indices:
        patch = patches[index]
        origin = patch._source or ArraySource()
        snapped = patch.attrs.get(SNAPPED_DIMS)
        patch_decode = (
            decode
            if snapped is None
            else read_operation_id(filter(None, snapped.split(",")), default=False)
        )
        stated = (tuple(patch.shape), size_bytes, mtime_ns)
        if (
            origin.offsets
            and (origin.extent, origin.size_bytes, origin.mtime_ns) != stated
        ):
            origin = origin._without_layout()
        origin = replace(
            origin,
            path=reload_path,
            format=file_format,
            version=file_version,
        )
        if describe and reload_path:
            origin = origin.describe(patch.shape, patch.dtype)
        attrs = patch.attrs
        if path and ids_enabled():
            stored = attrs.get(STORED_ORIGIN_ID, "")
            origin_id = stored or origin_id_for(
                replace(origin, path=path),
                size_bytes,
                mtime_ns,
                ordinal=index,
            )
            # A freshly read patch is its origin, unless the file says what
            # was done before it was written, or it was decoded some other
            # way than the stored thing itself.
            data_id = (attrs.data_id if stored else "") or origin_id
            if patch_decode is not None:
                data_id = derive([data_id], patch_decode)
            # before anything is cut, so that a cut is one of the restated
            if path_attrs is not None:
                data_id = path_attrs.name(data_id)
            ids = {"origin_id": origin_id, "data_id": data_id}
            # Validate IDs supplied by a reader; derived IDs are trusted strings
            # and need no second validation of every scientific attribute.
            attrs = attrs.update(**ids) if stored else attrs.model_copy(update=ids)
            # The array the source loads is the one the patch holds, so a
            # window of it builds on that rather than on the whole file.
            origin = replace(origin, origin_id=data_id)
        if present := [
            x for x in (STORED_ORIGIN_ID, SNAPPED_DIMS) if hasattr(attrs, x)
        ]:
            attrs = attrs.drop(*present)
        # Expose positional keys after deriving IDs with the original ordinal.
        if len(patches) > 1 and not origin.key:
            origin = replace(origin, key=str(index))
        out.append(patch.new(attrs=attrs, source=origin))
    return out


def read(
    path: path_types | IOResourceManager,
    file_format: str | None = None,
    file_version: str | None = None,
    time: time_select_type | None = None,
    distance: float_select_type | None = None,
    snap: snap_type | None = None,
    **kwargs,
) -> dc.Spool:
    """
    Read a fiber file.

    For most cases, [`dascore.spool`](`dascore.spool`) is preferable to
    this function.

    Parameters
    ----------
    path
        A path to the file to read.
    file_format
        A string indicating the file format. If not provided dascore will
        try to estimate the format.
    file_version
        An optional string indicating the format version.
    time
        An optional tuple of time ranges.
    distance
        An optional tuple of distances.
    snap
        The dimensions whose stored labels come back on a grid. None (the
        default) snaps the names the format's reader defaults to, shown in
        its `get_metadata` signature; True every one-dimensional numeric or
        time-like dimension; False none, returning every coordinate exactly
        as stored; a name or tuple of names those dimensions, raising if a
        patch has no such dimension. Where a stored label sits more than
        `dascore.config.max_shift` steps off its grid, a reader keeps the
        labels as stored and warns, naming the file. See rule 3 of the
        [coordinate guidelines](`dascore/docs/notes/coordinates.qmd`).
    *kwargs
        All kwargs are passed to the format-specific read functions.

    Notes
    -----
    This function loads the requested samples immediately. Use
    [`spool`](`dascore.spool`) to defer loading until patches are accessed.

    Examples
    --------
    >>> import numpy as np
    >>> import dascore as dc
    >>>
    >>> patch = dc.read("examples://terra15_das_1_trimmed.hdf5")
    """
    # Held because `path` is reassigned to whatever the reader wanted; the
    # id names the source the caller asked for, not the handle it became.
    # An examples:// name resolves first so the id names the file, not the URI.
    source = path = resolve_example_uri(path)
    with remote_cache_scope("read"):
        with IOResourceManager(path) as man:
            fiber_io, file_version = _resolve_read_fiberio(
                man, file_format, file_version
            )
            own_read = type(fiber_io).read is not FiberIO.read
            backend = read_backend()
            if isinstance(backend, LazyBackend) and own_read:
                # Its own read is not known to read lazily, so it reads
                # into memory, which the fallback setting must allow.
                decide_fallback(
                    f"A {fiber_io.name} patch cannot be read lazily: the format "
                    "reads its files by a method of its own",
                    "it was read into memory",
                )
            # And it does so with lazy reading off, whatever it calls.
            with reading_onto(None if own_read else backend):
                out = fiber_io.read(
                    man,
                    file_version=file_version,
                    _provenance_source=source,
                    time=time,
                    distance=distance,
                    snap=snap,
                    _pre_cast=True,
                    **kwargs,
                )
            # The reader's own spelling of its format, not the caller's:
            # `dc.read(path, "netcdf_cf")` and `dc.read(path, "NETCDF_CF")`
            # resolve to one FiberIO and must name one datum.
            return out


def _resolve_read_fiberio(man, file_format, file_version):
    """Return the FiberIO which reads an open resource, and its version."""
    if not file_format or not file_version:
        file_format, file_version = get_format(
            man, file_format=file_format, file_version=file_version
        )
        # If we had to probe metadata first, reopen the resource for the
        # actual read. Some remote HDF5/fileobj stacks do not reliably
        # tolerate reusing the same handle across sniffing and full reads.
        man.clear_cache()
    fiber_io = FiberIO.manager.get_fiberio(format=file_format, version=file_version)
    return fiber_io, file_version


def _split_strided_windows(windows):
    """Split windows into contiguous reads and the strides applied afterwards."""
    if isinstance(windows, slice):  # the one convenience: a bare slice is axis 0
        windows = (windows,)
    windows = validate_windows(windows)
    reads, residual = [], []
    for window in windows:
        step = window.step if isinstance(window, slice) else None
        if step is not None and step != 1:
            if step < 0:
                msg = f"A window is read forwards; {window!r} steps backwards."
                raise ParameterError(msg)
            window = slice(window.start, window.stop)
            residual.append(slice(None, None, step))
        else:
            residual.append(slice(None))
        reads.append(window)
    return tuple(reads), tuple(residual)


def read_array(
    path: path_types | IOResourceManager,
    windows: Sequence[Any] | slice = (),
    key: str = "",
    file_format: str | None = None,
    file_version: str | None = None,
) -> np.ndarray:
    """
    Read an array, or part of one, out of a fiber file.

    Parameters
    ----------
    path
        A path to the file to read.
    windows
        A half-open ``(start, stop)`` sample range, a slice, or ``None`` for
        a whole axis, one per axis of the array in order; trailing axes left
        out are read whole. A bare slice is the first axis's window. A slice
        may step, in which case the enclosing contiguous range is read and
        strided afterwards.
    key
        Which array to read: the logical patch of a multi-patch resource, or
        an absolute path ("/...") to an array stored in an HDF5 file.
    file_format
        A string indicating the file format. If not provided dascore will
        try to estimate the format.
    file_version
        An optional string indicating the format version.

    Notes
    -----
    The array has the axis order, shape and dtype
    [`scan`](`dascore.scan`) reports; dimension names play no part here.

    An absolute HDF5 dataset path returns the stored values as they are: no
    reader runs, so nothing is scaled, reshaped or trimmed. OptoDAS then
    gives unscaled int16, and Terra15 includes its unwritten trailing rows.
    A single-patch format ignores a key which is not such a path.

    Examples
    --------
    >>> import dascore as dc
    >>>
    >>> array = dc.read_array("examples://terra15_das_1_trimmed.hdf5")
    >>> window = dc.read_array("examples://terra15_das_1_trimmed.hdf5", ((0, 10),))
    >>> window.shape == (10, array.shape[1])
    True
    """
    path = resolve_example_uri(path)
    reads, residual = _split_strided_windows(windows)
    with remote_cache_scope("read"), IOResourceManager(path) as man:
        fiber_io, _ = _resolve_read_fiberio(man, file_format, file_version)
        resource = man.get_resource(_required_resource_type(fiber_io.read_array))
        out = _array_reader(fiber_io, resource, key)(reads)
    if any(x != slice(None) for x in residual):
        out = _apply_union_indexers(residual, out)
    return out


def scan_to_df(
    path: ScanInput | pd.DataFrame,
    file_format: str | None = None,
    file_version: str | None = None,
    ext: str | None = None,
    timestamp: float | None = None,
    progress: PROGRESS_LEVELS = "standard",
    exclude=("history",),
) -> pd.DataFrame:
    """
    Scan a path, return a dataframe of contents.

    The columns of the dataframe depend on the attributes and coordinates
    found in the data files.

    Parameters
    ----------
    path
        The path to the to file to scan
    file_format
        Format of the file. If not provided DASCore will try to determine it.
    file_version
        The version string of the file.
    ext
        The extensions to map.
    timestamp
        Minimum modification time.
    progress
        The type of progress bar to use. None disables progress bar and
        "basic" is best for low latency scenarios.
    exclude
        A sequence of column names to exclude in the final dataframe.

    Examples
    --------
    >>> import dascore as dc
    >>>
    >>> df = dc.scan_to_df("examples://terra15_das_1_trimmed.hdf5")
    """
    if isinstance(path, pd.DataFrame):
        return path
    if isinstance(path, BaseSpool):
        return path.get_contents()
    info = scan(
        path=path,
        file_format=file_format,
        file_version=file_version,
        ext=ext,
        timestamp=timestamp,
        progress=progress,
    )
    records = []
    for item in info:
        records.append(item.flat_dump(exclude=exclude))
    df = pd.DataFrame(records)
    if "dims" in df.columns:
        df["dims"] = df["dims"].astype(str)
    return df


def _iterate_scan_inputs(patch_source, ext, mtime, on_error="warn", **kwargs):
    """Yield scan candidates; send "skip" after a directory to skip its contents."""
    for el in iterate(patch_source):
        el = resolve_example_uri(el)
        if isinstance(el, str | Path | UPath):
            path = (
                coerce_to_local_path(el) if is_local_path(el) else coerce_to_upath(el)
            )
            if path.exists():
                generator = _iter_filesystem(
                    path,
                    ext=ext,
                    timestamp=mtime,
                    include_directories=True,
                    on_error=on_error,
                )
                try:
                    candidate = next(generator)
                except StopIteration:
                    continue
                while True:
                    signal = yield candidate
                    try:
                        candidate = generator.send(signal)
                    except StopIteration:
                        break
                continue
        yield el


def _get_fiber_io_and_req_type(
    manager,
    file_format: str | None = None,
    file_version: str | None = None,
    fiber_io_hint=None,
):
    """
    Get the fiber IO for a patch source.

    Raises
    ------
    UnknownFileFormatError if no format is determinable from the
    patch_source

    """
    if not file_format or not file_version:
        file_format_, file_version_ = FiberIO.manager._get_format(
            path=manager,
            file_format=file_format,
            file_version=file_version,
            fiber_io_hint=fiber_io_hint,
        )
    else:
        # we need separate loop variables so this doesn't get assumed
        # to be the version/format in all subsequent values for the loop.
        file_format_, file_version_ = file_format, file_version
    fiber_io_hint = FiberIO.manager.get_fiberio(
        format=file_format_, version=file_version_
    )
    # Another package's readers which read the file themselves need no
    # resource. Only FiberIO's own scan asks them, and casts the file if
    # they leave it to the reader.
    readers = active_readers()
    asked = (
        readers is not None
        and fiber_io_hint.input_type != "directory"
        and _is_wrapped_func(fiber_io_hint.scan, FiberIO.scan)
    )
    if asked and readers.reads(fiber_io_hint, manager):
        return fiber_io_hint, manager
    req_type = _required_resource_type(fiber_io_hint.get_metadata)
    resource = manager.get_resource(req_type)
    # this will get the required resource type to pass to scan.
    return fiber_io_hint, resource


def _report_permission_denied(source, on_error, cause):
    """Report that an inaccessible scan source is skipped."""
    report_skipped_source(f"Permission denied; skipping {source}", on_error, cause)


def _report_if_damaged_hdf5(manager, source, on_error):
    """Report that a file with an HDF5 signature h5py cannot open is skipped."""
    try:
        header = manager.get_resource(BinaryReader).read(8)
    except Exception:
        return
    if header != b"\x89HDF\r\n\x1a\n":
        return
    try:
        # Cached, so not reopened, when format detection opened the file.
        manager.get_resource(H5Reader)
    except Exception as exc:
        msg = (
            f"Failed to scan {source}: it has an HDF5 signature but could not "
            "be opened (likely truncated or damaged)"
        )
        report_skipped_source(msg, on_error, exc)


def _scan_candidates(
    path, file_format, file_version, ext, timestamp, hint, on_error="warn"
) -> list:
    """
    Return the scan inputs, each with the format and version to read it as.

    Each directory is probed here, once: a directory-format unit is kept
    whole with the format found and its members are never walked, and any
    other directory is dropped for its contents.
    """
    out = []
    generator = _iterate_scan_inputs(path, ext=ext, mtime=timestamp, on_error=on_error)
    signal = None
    while True:
        try:
            candidate = generator.send(signal)
        except StopIteration:
            return out
        signal = None
        if candidate is None:  # the reply to a "skip" send
            continue
        found = (file_format, file_version)
        if isinstance(candidate, Path | UPath) and candidate.is_dir():
            try:
                found = get_format(candidate, file_format, file_version, hint)
            except UnknownFiberFormatError:
                continue
            except PermissionError as exc:
                _report_permission_denied(candidate, on_error, exc)
                continue
            signal = "skip"
        out.append((candidate, found))


_MISSING_MODULE_PATTERN = re.compile(r"^(\S+) is not installed")


def _get_missing_install_name(exception: MissingOptionalDependencyError) -> str:
    """Get the installable package name from a missing dependency error."""
    if exception.install_name:
        return exception.install_name
    # Errors raised outside of optional_import (eg by a third party FiberIO)
    # identify the module, if at all, with the module name or the message form
    # optional_import used to use. Any other message could say anything, so
    # nothing is recommended for installation.
    if not (name := exception.name or ""):
        match = _MISSING_MODULE_PATTERN.match(exception.msg or "")
        name = match.group(1) if match else ""
    return _get_install_name(name)


def _handle_missing_optionals(output_count, optional_dep_dict):
    """
    Inform the user there are files that can be read but the proper
    dependencies are not installed.

    If there are other readable files that were found, raise a warning.
    Otherwise, raise a MissingOptionalDependencyError.
    """
    counts = ", ".join(
        f"{name or 'unknown'} ({count} files)"
        for name, count in sorted(optional_dep_dict.items())
    )
    # Unidentifiable packages can't be included in an install command.
    packages = [x for x in optional_dep_dict if x]
    install = f" {_get_install_message(packages)}" if packages else ""
    msg = (
        f"DASCore found files that can be read if additional packages are "
        f"installed. The needed packages and the found number of files are: "
        f"{counts}.{install}"
    )
    warn_or_raise(
        msg,
        exception=MissingOptionalDependencyError,
        warning=UserWarning,
        behavior="warn" if output_count else "raise",
    )


def _iter_scan_results(
    path: ScanInput, *args, **kwargs
) -> Generator[tuple[dc.PatchMeta, int], None, None]:
    """
    Yield raw scan results with dispatcher-owned source information.

    Each result is tagged with the index of the input it came from, which
    is the only thing that tells a file's second patch apart from the same
    file scanned twice: both spell one source path and, for a format which
    names no patch within a file, one key.
    """
    with closing(_iter_scan_steps(path, *args, **kwargs)) as steps:
        for patch, tag in steps:
            if patch is not None:
                yield patch, tag


def _close_tracker(tracker):
    """Close a scan's tracker, its display's errors not replacing the scan's."""
    # Closing draws the bar once more, which an output of few characters may
    # fail to encode; rich exits where the output is a closed pipe.
    with suppress(Exception, SystemExit):
        tracker.close()


def _iter_scan_steps(
    path: ScanInput,
    file_format: str | None = None,
    file_version: str | None = None,
    ext: str | None = None,
    timestamp: float | None = None,
    progress: PROGRESS_LEVELS | Progress = "standard",
    *,
    snap: snap_type | None = None,
    on_error: WARN_LEVELS = "warn",
    missing_optional_deps: dict[str, int] | None = None,
) -> Generator[tuple[dc.PatchMeta, int] | tuple[None, Any], None, None]:
    """
    Yield `_iter_scan_results`' results, and (None, input) as the scan
    reaches each input, whether it gives patches or not.

    Files an optional dependency is missing for are counted by package and
    reported once the scan ends. A caller scanning in parts passes its own
    `missing_optional_deps` dict instead: each scan adds its counts to it
    and reports nothing, and the caller reports the totals once with
    `_handle_missing_optionals`.
    """
    output_count = 0
    input_index = -1
    fiber_io_hint: dict[str, FiberIO] = {}
    # A dict for keeping track of missing optional dependencies.
    missing = {} if missing_optional_deps is None else missing_optional_deps
    # We want to avoid printing long object str reprs, so only print paths.
    resource_str = path if isinstance(path, str | Path | UPath) else ""
    try:
        # An error in the loop leaves the tracker suspended with its display
        # running, which can hang the interpreter's exit; the stack closes it.
        with remote_cache_scope("metadata"), ExitStack() as stack:
            candidates = _scan_candidates(
                path, file_format, file_version, ext, timestamp, fiber_io_hint, on_error
            )
            tracker = track(
                candidates,
                f"scan {resource_str}",
                progress=progress,
                length=len(candidates),
                min_length=20,
            )
            stack.callback(_close_tracker, tracker)
            for patch_source, (format_, version) in tracker:
                yield None, patch_source
                input_index += 1
                if isinstance(patch_source, dc.PatchMeta):
                    # A patch scans as the metadata describing it, which is
                    # what metadata handed in already is.
                    result = (
                        patch_source.drop_data()
                        if isinstance(patch_source, dc.Patch)
                        else patch_source
                    )
                    output_count += 1
                    yield result, input_index
                    continue
                with IOResourceManager(patch_source) as man:
                    try:
                        fiber_io, resource = _get_fiber_io_and_req_type(
                            man,
                            file_format=format_,
                            file_version=version,
                            fiber_io_hint=fiber_io_hint,
                        )
                    except PickleFormatDisabledError as exc:
                        msg = f"Skipping {patch_source}: {exc}"
                        report_skipped_source(msg, on_error, exc)
                        continue
                    except UnknownFiberVersionError as exc:
                        # Only a version read from the file is news to the caller.
                        if file_version is None:
                            msg = f"Skipping {patch_source}: {exc}"
                            report_skipped_source(msg, on_error, exc)
                        continue
                    except UnknownFiberFormatError:  # skip bad entities
                        _report_if_damaged_hdf5(man, patch_source, on_error)
                        continue
                    except PermissionError as exc:
                        _report_permission_denied(patch_source, on_error, exc)
                        continue
                    # Cache this fiber io to given preferential treatment next
                    # iteration. This speeds up the common case of many files
                    # with the same format.
                    if not fiber_io.fallback:
                        fiber_io_hint[fiber_io.input_type] = fiber_io
                    scan_kwargs = {"_pre_cast": True}
                    if snap is not None:
                        scan_kwargs["snap"] = snap
                    identity = source_identity(man.source)
                    try:
                        source = fiber_io.scan(resource, **scan_kwargs)
                    except MissingOptionalDependencyError as ex:
                        name = _get_missing_install_name(ex)
                        missing[name] = missing.get(name, 0) + 1
                        continue
                    # scan() is best-effort across many resources, so surface
                    # dependency/compatibility problems as warnings and keep
                    # scanning the remaining files.
                    except DependencyError as exc:
                        report_skipped_source(str(exc), on_error, exc)
                        continue
                    # A caller's error, such as a snap naming no dimension or a
                    # warning filtered into an error, is not a broken file.
                    except (
                        RemoteCacheError,
                        DASDAEUnpickleError,
                        ParameterError,
                        Warning,
                        MemoryError,
                    ):
                        raise
                    except PermissionError as exc:
                        _report_permission_denied(patch_source, on_error, exc)
                        continue
                    # A corrupt file (#346) or a reader bug on one file, such
                    # as an overflow, skips that file rather than ending the
                    # scan of a whole archive.
                    except Exception as exc:
                        error = f"{type(exc).__name__}: {exc}"
                        msg = f"Failed to scan {patch_source}: {error}"
                        report_skipped_source(msg, on_error, exc)
                        continue
                    # Existing directory members can change without updating
                    # its mtime. Keep every member until source IDs and positional
                    # keys are assigned; filtering first renumbers survivors.
                    members = [_validate_metadata(patch) for patch in source]
                    indices = None
                    if fiber_io.input_type == "directory" and timestamp is not None:
                        try:
                            indices = [
                                index
                                for index, member in enumerate(members)
                                if fiber_io._updated_after(
                                    (member._source or ArraySource()).path or resource,
                                    timestamp,
                                )
                            ]
                        except PermissionError as exc:
                            _report_permission_denied(patch_source, on_error, exc)
                            continue
                    patches = _stamp_source_ids(
                        members,
                        fiber_io.name,
                        fiber_io.version,
                        man.source,
                        indices=indices,
                        describe=fiber_io.input_type != "directory",
                        snap=snap,
                        default_snap=_default_snap(type(fiber_io)),
                        identity=identity,
                    )
                    for result in patches:
                        output_count += 1
                        yield result, input_index
    # Stop the progress display before propagating Ctrl+C.
    except KeyboardInterrupt:
        getattr(progress, "stop", lambda: None)()
        raise
    if missing_optional_deps is None and missing:
        _handle_missing_optionals(output_count, missing)


def scan_payloads(
    path: ScanInput,
    file_format: str | None = None,
    file_version: str | None = None,
    ext: str | None = None,
    timestamp: float | None = None,
    progress: PROGRESS_LEVELS | Progress = "standard",
    snap: snap_type | None = None,
    on_error: WARN_LEVELS = "warn",
) -> list[dc.PatchMeta]:
    """
    Scan a potential patch source and return full coordinate payloads.

    Parameters
    ----------
    path
        A resource containing fiber data.
    file_format
        File format. DASCore detects it when omitted. Only applies to path-like inputs.
    file_version
        File version. DASCore detects it when omitted. Only applies to path-like inputs.
    ext
        The extensions to map.
    timestamp
        Minimum modification time.
    progress
        The type of progress bar to use. None disables the progress bar.
    snap
        The dimensions whose stored labels come back on a grid. None (the
        default) snaps the names the format's reader defaults to, shown in
        its `get_metadata` signature; True every one-dimensional numeric or
        time-like dimension; False none, returning every coordinate exactly
        as stored; a name or tuple of names those dimensions, raising if a
        patch has no such dimension. Where a stored label sits more than
        `dascore.config.max_shift` steps off its grid, a reader keeps the
        labels as stored and warns, naming the file. See rule 3 of the
        [coordinate guidelines](`dascore/docs/notes/coordinates.qmd`).
    on_error
        What to do about a source that looks like fiber data but cannot be
        scanned (damaged, truncated, inaccessible, an unsupported version,
        or a reader error): "warn" (the default) skips it with a warning,
        "raise" raises a [`ScanError`](`dascore.exceptions.ScanError`)
        chained to the original error, and "ignore" skips it silently.
        Files no reader recognizes are always skipped silently, and
        missing optional dependencies are reported as before.

    Returns
    -------
    A list of [`PatchMeta`](`dascore.PatchMeta`) objects with full coordinate
    managers, dtype, and private source provenance.

    Notes
    -----
    Scan payloads retain real coordinate arrays and can use substantially more
    memory than [`scan`](`dascore.scan`) summaries. Prefer scanning specific
    files and discard payloads promptly when probing many resources.
    """
    return [
        patch
        for patch, _ in _iter_scan_results(
            path=path,
            file_format=file_format,
            file_version=file_version,
            ext=ext,
            timestamp=timestamp,
            progress=progress,
            snap=snap,
            on_error=validate_warn_level(on_error, "on_error"),
        )
    ]


def scan(
    path: ScanInput,
    file_format: str | None = None,
    file_version: str | None = None,
    ext: str | None = None,
    timestamp: float | None = None,
    progress: PROGRESS_LEVELS | Progress = "standard",
    snap: snap_type | None = None,
    on_error: WARN_LEVELS = "warn",
) -> list[PatchSummary]:
    """
    Scan a potential patch source and return its patch summaries.

    Inaccessible files and subdirectories are skipped as `on_error` says.
    An inaccessible root directory raises PermissionError.
    Legacy DASDAE pickled coordinates raise DASDAEUnpickleError unless
    ``allow_dasdae_format_unpickle=True`` is enabled for trusted files.
    DASCore pickles are skipped with a warning unless
    ``allow_pickle_format=True`` is enabled for trusted files; unpickling
    can run arbitrary code.

    Parameters
    ----------
    path
        A resource containing Fiber data.
    file_format
        File format. DASCore detects it when omitted. Only applies to path-like inputs.
    file_version
        File version. DASCore detects it when omitted. Only applies to path-like inputs.
    ext
        The extensions to map.
    timestamp
        Minimum modification time.
    progress
        Progress display. None disables it, ``"basic"`` suits low-latency
        operations, and a ``rich.progress.Progress`` subclass customizes it.
    snap
        The dimensions whose stored labels come back on a grid. None (the
        default) snaps the names the format's reader defaults to, shown in
        its `get_metadata` signature; True every one-dimensional numeric or
        time-like dimension; False none, returning every coordinate exactly
        as stored; a name or tuple of names those dimensions, raising if a
        patch has no such dimension. Where a stored label sits more than
        `dascore.config.max_shift` steps off its grid, a reader keeps the
        labels as stored and warns, naming the file. See rule 3 of the
        [coordinate guidelines](`dascore/docs/notes/coordinates.qmd`).
    on_error
        What to do about a source that looks like fiber data but cannot be
        scanned (damaged, truncated, inaccessible, an unsupported version,
        or a reader error): "warn" (the default) skips it with a warning,
        "raise" raises a [`ScanError`](`dascore.exceptions.ScanError`)
        chained to the original error, and "ignore" skips it silently.
        Files no reader recognizes are always skipped silently, and
        missing optional dependencies are reported as before.

    Returns
    -------
    A list of [`PatchSummary`](`dascore.PatchSummary`) instances.

    Examples
    --------
    >>> import dascore as dc
    >>>
    >>> summary = dc.scan("examples://terra15_das_1_trimmed.hdf5")[0]

    See Also
    --------
    [`scan_payloads`](`dascore.scan_payloads`)
        Return full coordinate managers instead of envelope summaries.
    """
    return [
        patch.summary
        for patch, _ in _iter_scan_results(
            path=path,
            file_format=file_format,
            file_version=file_version,
            ext=ext,
            timestamp=timestamp,
            progress=progress,
            snap=snap,
            on_error=validate_warn_level(on_error, "on_error"),
        )
    ]


def get_format(
    path: path_types | IOResourceManager,
    file_format: str | None = None,
    file_version: str | None = None,
    fiber_io_hint: dict[str, FiberIO] | None = None,
    **kwargs,
) -> tuple[str, str]:
    """
    Return the file's format name and version.

    Parameters
    ----------
    path
        The path to the file.
    file_format
        The known file format.
    file_version
        The known file version.
    fiber_io_hint
        Mapping of input type to the last-used FiberIO, used as a detection hint.

    Returns
    -------
    A tuple of (file_format_name, version) both as strings.

    Raises
    ------
    dascore.exceptions.UnknownFiberFormat - Could not determine the fiber format.
    dascore.exceptions.PickleFormatDisabledError - The file is a DASCore pickle
        but ``allow_pickle_format`` is off (unpickling can run arbitrary code).

    Examples
    --------
    >>> import dascore as dc
    >>>
    >>> file_format, file_version = dc.get_format("examples://prodml_2.1.h5")
    """
    path = resolve_example_uri(path)
    scope = get_remote_cache_scope()
    if scope == "read":
        return FiberIO.manager._get_format(
            path, file_format, file_version, fiber_io_hint, **kwargs
        )
    with remote_cache_scope("metadata"):
        out = FiberIO.manager._get_format(
            path, file_format, file_version, fiber_io_hint, **kwargs
        )
    return out


def is_directory_format(path) -> bool:
    """
    Return True if a directory is itself one FiberIO scan unit.

    A directory-format source (e.g. XMLBinary) is read as a whole rather
    than by traversing its members. This is the single definition of that
    condition; dc.scan's traversal skips such a directory's contents and
    the directory indexer treats it as one stat unit.
    """
    if not Path(path).is_dir():
        return False
    try:
        get_format(path)
    except (UnknownFiberFormatError, OSError):
        # An unreadable directory (e.g. PermissionError) is simply not a
        # scan unit; it should not abort a directory index traversal.
        return False
    return True


def _check_write_kwargs(fiber_io, kwargs):
    """Refuse options the format's writer does not name."""
    params = list(inspect.signature(fiber_io.write).parameters.values())[2:]
    allowed = [x.name for x in params if x.kind != x.VAR_KEYWORD]
    if unknown := sorted(set(kwargs) - set(allowed)):
        msg = f"The {fiber_io.name} writer does not accept option(s) {unknown}"
        raise ParameterError(f"{msg}; it accepts {allowed}.")


# write hands back the path it was given, so the return follows the
# argument rather than collapsing to the union: a Path in, a Path out.
_PathT = TypeVar("_PathT", bound=path_types)


def write(
    patch_or_spool,
    path: _PathT,
    file_format: str,
    file_version: str | None = None,
    **kwargs,
) -> _PathT:
    """
    Write a Patch or Spool to disk.

    Parameters
    ----------
    patch_or_spool
        The [`Patch`](`dascore.Patch`) or spool to write to disk.
    path
        The path to the file.
    file_format
        The string indicating the format to write.
    file_version
        Optionally specify the version of the file, else use the latest
        version for the format.
    **kwargs
        Options the format's writer names, such as ``encoding``.

    Raises
    ------
    [`UnknownFiberFormatError`](`dascore.exceptions.UnknownFiberFormatError`)
        - Could not determine the fiber format.
    NotImplementedError
        - DASCore can't write the format.
    [`ParameterError`](`dascore.exceptions.ParameterError`)
        - The path is an ``examples://`` name, which is read-only.
        - An option the format's writer does not accept.
    [`CoordError`](`dascore.exceptions.CoordError`)
        - The format cannot store a coordinate's segments or step.

    Notes
    -----
    A patch reaches the format's writer whole. Writers keep each
    coordinate's segments and their steps, or refuse, saying to regularize
    ([`Patch.snap_coords`](`dascore.Patch.snap_coords`),
    [`Patch.fill_gaps`](`dascore.Patch.fill_gaps`)) or split
    ([`Patch.split_gaps`](`dascore.Patch.split_gaps`)) first.

    Examples
    --------
    >>> from pathlib import Path
    >>> import dascore as dc
    >>>
    >>> patch = dc.get_example_patch()
    >>> path = Path("output.h5")
    >>> _ = dc.write(patch, path, "dasdae")
    >>>
    >>> assert path.exists()
    >>> path.unlink()
    """
    # Example files are read-only; writing to one would land on top of the
    # downloader's cached copy. A manager is unwrapped first so wrapping the
    # uri is not a way around this.
    target = path.source if isinstance(path, IOResourceManager) else path
    if is_example_uri(target):
        msg = (
            f"Cannot write to {target}; examples:// names are read-only. "
            f"Give a path to write to instead."
        )
        raise ParameterError(msg)
    fiber_io = FiberIO.manager.get_fiberio(format=file_format, version=file_version)
    if not fiber_io.implements_write:
        # Raises, before anything asks for other options or fewer patches.
        fiber_io.write(patch_or_spool, path)
    _check_write_kwargs(fiber_io, kwargs)
    if not isinstance(patch_or_spool, BaseSpool):
        # a spool holds a patch with gaps whole; its writer keeps or refuses them
        patch_or_spool = dc.spool([patch_or_spool])
    if not fiber_io.multi_patch_write and (count := len(patch_or_spool)) > 1:
        msg = (
            f"Format {fiber_io.name} writes one patch per file, but there are "
            f"{count}. Write each patch to its own file."
        )
        raise ParameterError(msg)
    # A writer refusing a patch may do so after its file was opened; a file
    # this call created is then removed rather than left empty.
    local = is_local_path(target) and coerce_to_local_path(target)
    fresh = bool(local) and not local.exists()
    try:
        with IOResourceManager(path) as man:
            func = fiber_io.write
            required_type = _required_resource_type(func)
            resource = man.get_resource(required_type)
            func(patch_or_spool, resource, _pre_cast=True, **kwargs)
    except Exception:
        if fresh and local.is_file():
            local.unlink()
        raise
    return path

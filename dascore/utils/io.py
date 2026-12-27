"""Utilities for basic IO tasks."""

from __future__ import annotations

import io
import typing
from contextlib import contextmanager, suppress
from functools import cache
from inspect import isfunction, ismethod
from pathlib import Path
from threading import RLock
from typing import Any, get_type_hints

import numpy as np

import dascore as dc
from dascore.compat import UPath
from dascore.constants import ONE_BILLION, PatchType
from dascore.core.attrs import drop_unheld_attrs
from dascore.exceptions import ParameterError, PatchConversionError
from dascore.utils.downloader import resolve_example_uri
from dascore.utils.misc import (
    _maybe_make_parent_directory,
    optional_import,
    suppress_warnings,
)
from dascore.utils.paths import (
    coerce_to_local_path,
    coerce_to_upath,
    is_example_uri,
    is_local_path,
    is_pathlike,
)
from dascore.utils.remote_io import ensure_local_file as _ensure_local_file
from dascore.utils.remote_io import get_local_handle, remote_first_handle
from dascore.utils.time import to_int
from dascore.xarray.patch import (  # noqa: F401  published under this module
    patch_to_xarray,
    xarray_to_patch,
)

HANDLE_FUNCTIONS = {
    Path: lambda x: Path(x),
    UPath: lambda x: coerce_to_upath(x),
}


RequiredType = typing.TypeVar("RequiredType")

# The codes which make an ObsPy trace's id.
_SEED_CODES = ("network", "station", "location", "channel")


def ensure_local_file(resource) -> Path:
    """Return a stable local path for one resource for the current session."""
    if isinstance(resource, IOResourceManager):
        resource = resource.source
    return _ensure_local_file(resource)


def _normalize_resource_identity(resource):
    """Normalize one pathlike input to a local Path or remote UPath."""
    # An examples:// name has no filesystem behind it, so it becomes a real
    # path before anything asks what protocol it speaks. It happens here,
    # when a handle is actually wanted, rather than when a manager is built:
    # constructing one must not reach the network, and the manager's source
    # must keep naming the uri so a write of it can still be refused.
    resource = resolve_example_uri(resource)
    if is_local_path(resource):
        return coerce_to_local_path(resource)
    return coerce_to_upath(resource)


def _resolve_resource(resource, required_type):
    """Resolve resource to a form suitable for required_type."""
    # already have a resource thing of some kind; just pass through.
    if not is_pathlike(resource):
        return resource
    # Otherwise get Upath or Path, if Path ensure it is downloaded.
    resource = _normalize_resource_identity(resource)
    if isinstance(resource, Path):
        return resource
    if required_type is Path:
        return ensure_local_file(resource)
    return resource


def _annotate_handle_path(handle, resource):
    """Attach lightweight source-path metadata to a remote handle when absent."""
    path_str = str(resource)
    # Compatibility hack for readers which inspect handle.name/path. Remote
    # text handles can come back as TextIOWrapper(name=None) whose name is
    # not writable, so keep a private fallback for format sniffers.
    for attr_name in ("_dascore_source_path",):
        with suppress(AttributeError, TypeError):
            setattr(handle, attr_name, path_str)
    if getattr(handle, "name", None) in (None, ""):
        with suppress(AttributeError, TypeError):
            setattr(handle, "name", path_str)
    return handle


def read_exactly(handle, size: int) -> bytes:
    """Read `size` bytes, or up to the end, from a handle that may return fewer."""
    chunks, remaining = [], size
    while remaining > 0 and (chunk := handle.read(remaining)):
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


class BinaryReader(io.BytesIO):
    """Base file for reading binary files."""

    mode = "rb"
    reset_offset = True

    @classmethod
    def get_handle(cls, resource):
        """Get the handle object from various sources."""
        if isinstance(resource, (cls, io.BufferedIOBase)):
            if cls.reset_offset:
                resource.seek(0)  # reset byte offset
            return resource
        if isinstance(resource, UPath):
            return _annotate_handle_path(resource.open(cls.mode), resource)
        try:
            _maybe_make_parent_directory(resource)
            return open(resource, mode=cls.mode)
        except TypeError:
            msg = f"Couldn't get handle from {resource} using {cls}"
            raise NotImplementedError(msg)


class LocalBinaryReader(BinaryReader):
    """A binary reader which first materializes remote resources locally."""

    @classmethod
    def get_handle(cls, resource):
        """Get the binary handle, materializing remote resources if needed."""
        if isinstance(resource, (cls, io.BufferedIOBase)):
            if cls.reset_offset:
                resource.seek(0)
            return resource
        return get_local_handle(resource, super().get_handle)


class StreamBinaryReader(BinaryReader):
    """
    A binary reader which streams remote resources.

    If the server cannot serve byte ranges, a read past the first block
    switches to a local copy, which the remote-cache settings may refuse.
    """

    @classmethod
    def get_handle(cls, resource):
        """Get the binary handle, streaming remote resources when possible."""
        if not isinstance(resource, UPath):
            return super().get_handle(resource)
        return remote_first_handle(
            resource, cls.mode, lambda: BinaryReader.get_handle(resource)
        )


class BinaryWriter(BinaryReader):
    """Dummy class for streams which write binary."""

    mode = "wb"
    reset_offset = False


class TextReader(BinaryReader):
    """Base class for reading text files."""

    mode = "r"

    @classmethod
    def get_handle(cls, resource):
        """Get a text handle from a resource."""
        if isinstance(resource, (cls, io.TextIOBase)):
            if cls.reset_offset:
                resource.seek(0)
            return resource
        if isinstance(resource, UPath):
            return _annotate_handle_path(
                resource.open(cls.mode, encoding="utf-8"), resource
            )
        try:
            _maybe_make_parent_directory(resource)
            return open(resource, mode=cls.mode, encoding="utf-8")
        except TypeError:
            msg = f"Couldn't get handle from {resource} using {cls}"
            raise NotImplementedError(msg)


class TextWriter(BinaryWriter):
    """Base class for writing text files."""

    mode = "w"


class LocalPath:
    """A local path adapter for callsites that require a concrete filename."""

    @classmethod
    def get_handle(cls, resource):
        """Return a local path for the supplied resource."""
        return get_local_handle(resource, Path)


@cache
def _get_required_type(required_type, arg_name=None):
    """Get the type hint for the first argument."""
    if required_type not in HANDLE_FUNCTIONS:
        # here we try to get the type from the function type hints
        # but we need to skip things that aren't functions
        is_func_y = isfunction(required_type) or ismethod(required_type)
        if not is_func_y or not (hints := get_type_hints(required_type)):
            return required_type
        arg_name = arg_name if arg_name is not None else next(iter(hints))
        return hints.get(arg_name)
    return required_type


def get_handle_from_resource(uri, required_type):
    """
    Get a handle for a file of preferred type.

    Return uri unchanged if required type is not specified or supported in
    either handle functions or has no `get_handle` method.
    """
    if hasattr(required_type, "get_handle"):
        uri = required_type.get_handle(uri)
    elif required_type in HANDLE_FUNCTIONS:
        uri = HANDLE_FUNCTIONS[required_type](uri)
    return uri


def release_handle(handle, abort: bool = False):
    """
    Release a file handle, closing it or discarding its uncommitted work.

    Only a few handles can ``abort``; a remote HDF5 writer does, because
    closing it uploads whatever was written so far. Everything else is
    closed, and a handle with no ``close`` needs no release at all.
    """
    if abort and hasattr(handle, "abort"):
        handle.abort()
    else:
        getattr(handle, "close", lambda: None)()


@contextmanager
def staged_path(path: UPath):
    """
    Yield a hidden sibling of ``path`` which replaces it once the block succeeds.

    The block must create the sibling afresh, as ``mode="w"`` writers do. A
    failed block leaves ``path`` as it was; a killed one leaves only hidden
    siblings, which scans skip and the next call replaces.
    """
    fs = path.fs
    staging, old = (path.parent / f".{path.name}.{x}" for x in ("partial", "old"))

    def _remove(target):
        if target.exists():
            fs.rm(target.path, recursive=True)

    try:
        yield staging
    except BaseException:
        _remove(staging)
        raise
    if path.exists():
        fs.mv(path.path, old.path, recursive=True)
    try:
        fs.mv(staging.path, path.path, recursive=True)
    except BaseException:
        _remove(path)  # a move may copy part of the store before failing
        if old.exists():
            fs.mv(old.path, path.path, recursive=True)
        raise
    _remove(old)


# Handle classes name the mode they open in. Everything else truncates or
# appends, so an example file must not be opened through one.
_READ_MODES = frozenset({"r", "rb"})


def _refuse_example_write(source, required_type) -> None:
    """Refuse a handle which would write over a downloaded example file."""
    if not is_example_uri(source):
        return
    # A type with no get_handle opens nothing: the resolved path is handed
    # through as it is. LocalPath has one, but it returns a filename rather
    # than an open file, so neither can truncate anything by itself.
    if not hasattr(required_type, "get_handle"):
        return
    if isinstance(required_type, type) and issubclass(required_type, LocalPath):
        return
    # Any other handle must say it opens to read. A missing mode is refused
    # rather than assumed harmless: every reader here declares one, so
    # silence is more likely an unknown writer than a safe default.
    if getattr(required_type, "mode", None) in _READ_MODES:
        return
    msg = (
        f"Cannot open {source} for writing; examples:// names are read-only. "
        f"Give a path to write to instead."
    )
    raise ParameterError(msg)


class IOResourceManager:
    """
    A class for managing opening/closing files.

    One manager serves one IO operation. Creating and closing its
    resources is synchronized, so concurrent callers share a single
    handle per type; a handle it hands back is not itself safe to use
    from several threads at once.
    """

    def __init__(self, source: Any):
        self._source = source
        self._cache = {}
        self._lock = RLock()

    @property
    def source(self):
        """Get the source of the IO manager."""
        # Not cached: the walk is a couple of isinstance checks, and
        # memoizing it into _cache would let close_all close the source.
        source = self._source
        # this handles IO managers derived from other IO managers;
        # effectively, we need to go back to the original, non-io manager source
        while isinstance(source, self.__class__):
            source = source.source
        return source

    def get_resource(self, required_type: RequiredType) -> RequiredType:
        """Get the requested resource, opening each handle exactly once."""
        # no required type, just return source of manager.
        if required_type is None:
            return self.source
        # this is so the context managers can be nested and the child
        # context manager only calls to the parent. Then, the resources
        # get closed only after the original exists its context.
        if isinstance(self._source, self.__class__):
            return self._source.get_resource(required_type)
        required_type = _get_required_type(required_type)
        _refuse_example_write(self._source, required_type)
        with self._lock:
            if required_type not in self._cache:
                source = _resolve_resource(self._source, required_type)
                out = get_handle_from_resource(source, required_type)
                self._cache[required_type] = out
            return self._cache[required_type]

    def discard(self, required_type):
        """Close and forget one type's resource, so a later request reopens it."""
        if isinstance(self._source, self.__class__):
            return self._source.discard(required_type)
        with self._lock:
            handle = self._cache.pop(_get_required_type(required_type), None)
        if handle is not None and handle is not self.source:
            with suppress(Exception):
                release_handle(handle)

    def close_all(self, abort: bool = False):
        """
        Close any open file handles.

        With ``abort=True``, handles that support it discard uncommitted
        work (e.g. remote writers skip uploading a partial file). One
        handle failing must not skip cleanup of the others (remote handles
        resume garbage collection in close), so the first error is
        re-raised only after every handle was attempted. BaseException is
        caught for that reason too: a Ctrl-C mid-close would otherwise
        strand the GC pause of every handle after it.
        """
        first_exc = None
        with self._lock:
            for handle in self._cache.values():
                if handle is self.source:
                    continue  # The caller owns a supplied handle.
                try:
                    release_handle(handle, abort=abort)
                except BaseException as exc:
                    first_exc = first_exc if first_exc is not None else exc
        if first_exc is not None:
            raise first_exc

    def clear_cache(self):
        """Close and forget any cached resources so they can be reopened fresh."""
        with self._lock:
            try:
                self.close_all()
            finally:
                self._cache.clear()

    def __enter__(self):
        """Entering context manager."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Close all handles; on error, abort uncommitted writes instead."""
        if exc_type is None:
            self.close_all()
            return
        try:
            self.close_all(abort=True)
        except Exception as cleanup_error:
            # A cleanup failure must not replace the error which caused it.
            exc_val.add_note(f"Aborting IO resources also failed: {cleanup_error!r}")

    def __del__(self):
        with suppress(Exception):
            self.close_all()


def patch_to_obspy(patch: PatchType):
    """
    Convert a patch to an ObsPy Stream.

    The patch must have a dimension named time.

    Parameters
    ----------
    patch
        The input patch object.

    Notes
    -----
    Each trace's stats hold the patch's attributes, the trace's label along
    the other dimension, and its network, station, location and channel codes
    where these are coordinates of text along that dimension.
    """
    obspy = optional_import("obspy")

    def _check_patch(patch):
        """Ensure the patch can be converted to a stream else raise."""
        is_2d = len(patch.dims) == 2
        has_time = "time" in patch.dims
        if not has_time and is_2d:
            msg = "Can only convert 2d patches with a time dimension to stream."
            raise PatchConversionError(msg)

    def _get_time_stats(patch):
        """Get stats dict with time values."""
        coord = patch.get_coord("time", require_evenly_sampled=True)
        first = dc.to_datetime64(coord[0])
        time_stats = {
            "starttime": obspy.UTCDateTime(ns=int(to_int(first))),
            "sampling_rate": float(1 / (coord.step_exact or coord.step)),
        }
        return time_stats

    _check_patch(patch)
    # ensure time is last axis
    patch = patch.transpose(..., "time")
    other_dim = next(iter(set(patch.dims) - {"time"}))
    other_vals = patch.coords.get_array(other_dim)
    base_stats = _get_time_stats(patch)
    dim_map, get_array = patch.coords.dim_map, patch.coords.get_array
    codes = {x: get_array(x) for x in _SEED_CODES if dim_map.get(x) == (other_dim,)}

    traces = []
    for num, (data, other_val) in enumerate(zip(patch.data, other_vals)):
        stats = patch.attrs.model_dump()
        stats.update(base_stats)
        stats[other_dim] = other_val
        # Only text is a code: a cable's channel numbers are not. A missing one
        # is blank, whatever code the attributes hold.
        for name, values in codes.items():
            if isinstance(values[num], str) or values[num] is None:
                stats[name] = str(values[num] or "")
        trace = obspy.Trace(data=data, header=stats)
        traces.append(trace)
    return obspy.Stream(traces)


def obspy_to_patch(stream, dim="distance") -> dc.Patch:
    """
    Convert an obspy stream to a patch.

    Each trace must have some common value in its stats dict which can be used
    to create a new dimension. Also, the traces must have the same data length,
    start time and sampling rate.

    Parameters
    ----------
    stream
        The input ObsPy Stream object.
    dim
        The new dimension whose data is contained in the stats dict.

    Notes
    -----
    The ``seed_id`` and the network, station, location and channel codes become
    coordinates along the new dimension where they differ between traces; the
    last trace's other stats become attributes, but for those which no attribute
    can hold, such as ``stats.mseed``.
    """
    # Imported here, as its module imports this one. A stream read from a
    # MiniSEED file has the times which DASCore reads from it.
    from dascore.io.mseed.utils import _step_ns  # noqa: PLC0415

    def _check_stream(stream):
        """Run simple checks on stream."""
        times = {
            (len(x.data), x.stats.starttime.ns, x.stats.sampling_rate) for x in stream
        }
        has_dim = all([dim in x.stats for x in stream])
        if not (len(times) == 1 and has_dim):
            msg = (
                "Cannot convert stream without specified value in all stats "
                f"dicts {dim} or with traces of different lengths, start times "
                "or sampling rates to a Patch"
            )
            raise PatchConversionError(msg)

    def _get_attrs(tr):
        """Get stats from one of the traces."""
        # these are mainly obspy-specific things.
        to_remove = {"starttime", "endtime", "sampling_rate", "delta", "npts", "calib"}
        attrs = {i: v for i, v in tr.stats.items() if i not in to_remove}
        # No attr holds the details of a file, as in stats.mseed.
        with suppress_warnings(UserWarning):
            return drop_unheld_attrs(attrs)

    if not len(stream):
        return dc.Patch()

    _check_stream(stream)
    data = []
    new_dim = []
    for tr in stream:
        data.append(tr.data)
        new_dim.append(tr.stats[dim])

    dims = (dim, "time")
    # In ObsPy a negative rate has falling times, in MiniSEED it is a period.
    rate = tr.stats.sampling_rate
    step = _step_ns(abs(rate)) * (1 if rate > 0 else -1) / ONE_BILLION
    coords = {
        dim: ((dim,), np.asarray(new_dim)),
        "time": dc.get_coord(
            start=np.datetime64(tr.stats.starttime.ns, "ns"),
            step=step,
            shape=(len(tr.data),),
        ),
    }
    attrs = _get_attrs(tr)
    # The last trace's id or code describes the patch only if all share it.
    for name in ("seed_id", *_SEED_CODES):
        values = [x.stats.get(name) for x in stream]
        if len(set(values)) > 1:
            coords[name] = ((dim,), np.asarray(values))
            attrs.pop(name, None)
    patch = dc.Patch(
        data=np.stack(data),
        dims=dims,
        attrs=attrs,
        coords=coords,
    )
    return patch

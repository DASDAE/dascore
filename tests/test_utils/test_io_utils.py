"""Tests for IO utilities."""

from __future__ import annotations

import gc
import os
import threading
import warnings
from contextlib import closing
from io import BufferedReader, BufferedWriter, BytesIO, StringIO, TextIOBase
from pathlib import Path
from tempfile import gettempdir

import h5py
import numpy as np
import pytest
from fsspec.asyn import AsyncFileSystem
from upath import UPath

import dascore as dc
import dascore.utils.hdf5 as hdf5_module
import dascore.utils.remote_io as remote_io
from dascore.config import _get_remote_cache_root, config_context
from dascore.exceptions import PatchConversionError, RemoteCacheError
from dascore.utils.hdf5 import (
    H5Reader,
    H5Writer,
    open_h5_resource,
)
from dascore.utils.io import (
    BinaryReader,
    BinaryWriter,
    IOResourceManager,
    LocalBinaryReader,
    LocalPath,
    TextReader,
    ensure_local_file,
    get_handle_from_resource,
    read_exactly,
)
from dascore.utils.misc import suppress_warnings
from dascore.utils.remote_io import (
    _FallbackFileObj,
    _get_cached_local_file,
    _warn_remote_cache_download,
    clear_remote_file_cache,
    get_remote_cache_path,
    get_remote_cache_scope,
    is_no_range_http_error,
    remote_cache_scope,
)
from dascore.utils.remote_io import (
    ensure_local_file as ensure_remote_local_file,
)


class _DummyHandle:
    """A file-like stand-in that only records being closed."""

    closed = False

    def close(self):
        self.closed = True


class _FakeAsyncFS(AsyncFileSystem):
    """A stand-in async fsspec filesystem which needs no event loop."""

    def __init__(self):
        pass


class _FakeRemoteFile(BytesIO):
    """A file object whose fsspec filesystem serves reads on a loop thread."""

    fs = _FakeAsyncFS()


class _BadType:
    """A dummy type for testing."""


def _dummy_func(arg: Path, arg2: _BadType) -> int:
    """A dummy function."""


class _FailOnSeek(BytesIO):
    """A test handle which raises once on seek."""

    def __init__(self, data: bytes, exc: Exception):
        super().__init__(data)
        self._exc = exc
        self.triggered = False

    def seek(self, offset, whence=0):
        """Raise once, then defer to BytesIO."""
        if not self.triggered:
            self.triggered = True
            raise self._exc
        return super().seek(offset, whence)


class _NoTellHandle(BytesIO):
    """A test handle whose tell method fails."""

    def tell(self):
        """Raise to exercise fallback position tracking."""
        raise OSError("tell failed")


class _PlainHandle:
    """A simple handle without writable/flush helpers."""

    def __init__(self):
        self.closed = False
        self.extra_attr = "value"

    def read(self, _size=-1):
        return b""

    def seek(self, offset, _whence=0):
        return offset

    def tell(self):
        return 0

    def close(self):
        self.closed = True


class _WritableHandle(_PlainHandle):
    """A handle exposing a writable method."""

    def writable(self):
        return True


class TestGetHandleFromResource:
    """Tests for getting the file handle from specific resources."""

    def test_bad_type(self):
        """
        In order to not break anything, unsupported types should just
        return the original argument.
        """
        out = get_handle_from_resource("here", _BadType)
        assert out == "here"

    def test_path_to_buffered_reader(self, tmp_path):
        """Ensure we get a reader from tmp path reader."""
        path = tmp_path / "test_read_buffer.txt"
        path.touch()
        with closing(get_handle_from_resource(path, BinaryReader)) as handle:
            assert isinstance(handle, BufferedReader)

    def test_path_to_buffered_writer(self, tmp_path):
        """Ensure we get a reader from tmp path reader."""
        path = tmp_path / "test_buffered_writer.txt"
        with closing(get_handle_from_resource(path, BinaryWriter)) as handle:
            assert isinstance(handle, BufferedWriter)

    def test_path_to_text_reader(self, tmp_path):
        """Ensure text reader opens text streams."""
        path = tmp_path / "test_text_reader.txt"
        path.write_text("hello")
        with closing(get_handle_from_resource(path, TextReader)) as handle:
            assert isinstance(handle, TextIOBase)

    def test_stringio_to_text_reader(self):
        """Ensure StringIO is accepted by TextReader."""
        resource = StringIO("abc")
        out = get_handle_from_resource(resource, TextReader)
        assert out is resource

    def test_binary_stream_not_text_reader(self):
        """Ensure binary streams are rejected by TextReader."""
        with pytest.raises(NotImplementedError):
            get_handle_from_resource(BytesIO(b"abc"), TextReader)

    def test_path_to_hdf5_reader(self, generic_hdf5):
        """Ensure we get a reader from tmp path reader."""
        with closing(get_handle_from_resource(generic_hdf5, H5Reader)) as handle:
            assert "bob" in handle  # h5py-file-like

    def test_path_to_hdf5_writer(self, tmp_path):
        """Ensure we get a writer from tmp path."""
        path = tmp_path / "test_hdf_writer.h5"
        with closing(get_handle_from_resource(path, H5Writer)) as handle:
            handle.create_group("waveforms")
            assert "waveforms" in handle

    def test_get_path(self, tmp_path):
        """Ensure we can get a path."""
        path = get_handle_from_resource(tmp_path, Path)
        assert isinstance(path, Path)

    def test_get_str(self, tmp_path):
        """Unsupported string targets should keep richer path objects."""
        out = get_handle_from_resource(tmp_path, str)
        assert isinstance(out, Path)
        assert out == tmp_path

    def test_get_upath(self, tmp_path):
        """Ensure we can get a UPath."""
        path = get_handle_from_resource(tmp_path, UPath)
        assert isinstance(path, UPath)

    def test_already_file_handle(self, tmp_path):
        """Ensure an input that is already the requested type works."""
        path = tmp_path / "pass_back.txt"
        with open(path, "wb") as fi:
            out = get_handle_from_resource(fi, BinaryWriter)
            assert out is fi

    def test_binary_reader_from_upath(self, tmp_path):
        """Ensure binary readers can open UPath resources directly."""
        path = UPath(tmp_path / "upath.bin")
        path.write_bytes(b"abc")
        with closing(get_handle_from_resource(path, BinaryReader)) as handle:
            assert handle.read() == b"abc"

    def test_binary_reader_resets_buffered_stream(self):
        """Ensure BinaryReader resets offsets on binary streams."""
        resource = BytesIO(b"abc")
        _ = resource.read(1)
        out = BinaryReader.get_handle(resource)
        assert out is resource
        assert out.tell() == 0
        assert out.read(1) == b"a"

    def test_text_reader_from_upath(self, tmp_path):
        """Ensure text readers can open UPath resources directly."""
        path = UPath(tmp_path / "upath.txt")
        path.write_text("abc")
        with closing(get_handle_from_resource(path, TextReader)) as handle:
            assert handle.read() == "abc"

    def test_binary_writer_to_remote_upath(self):
        """Binary writers should create remote UPath files."""
        path = UPath("memory://dascore/upath-write.bin")
        with closing(get_handle_from_resource(path, BinaryWriter)) as handle:
            handle.write(b"abc")
        assert path.read_bytes() == b"abc"

    def test_local_binary_reader_passthrough_resets_offset(self):
        """Ensure LocalBinaryReader preserves passthrough stream behavior."""
        resource = BytesIO(b"abc")
        _ = resource.read(1)
        out = LocalBinaryReader.get_handle(resource)
        assert out is resource
        assert out.tell() == 0

    def test_h5_reader_from_open_file_handle(self, tmp_path):
        """Ensure h5py-backed readers support open file handles."""
        path = tmp_path / "handle.h5"
        with h5py.File(path, "w") as handle:
            handle.create_dataset("data", data=[1, 2, 3])
        with open(path, "rb") as raw:
            handle = H5Reader.get_handle(raw)
            try:
                assert type(handle).__name__ == "_ManagedH5pyFile"
                assert list(handle["data"][:]) == [1, 2, 3]
            finally:
                handle.close()

    def test_h5_reader_close_closes_owned_fileobj(self, tmp_path):
        """Closing the reader should close the file object passed to h5py."""
        path = tmp_path / "owned_handle.h5"
        with h5py.File(path, "w") as handle:
            handle.create_dataset("data", data=[1, 2, 3])
        raw = open(path, "rb")
        handle = H5Reader.get_handle(raw)
        assert not raw.closed
        handle.close()
        assert raw.closed

    def test_h5_reader_managed_handle_context_manager_and_closed(self, tmp_path):
        """Managed HDF5 handles should support context-manager helpers."""
        path = tmp_path / "managed_context.h5"
        with h5py.File(path, "w") as handle:
            handle.create_dataset("data", data=[1, 2, 3])
        raw = open(path, "rb")
        with H5Reader.get_handle(raw) as handle:
            assert "data" in handle
            assert list(iter(handle)) == ["data"]
            assert not handle.closed
        assert handle.closed
        assert raw.closed

    def test_h5_reader_prefers_existing_cached_local_file(self, monkeypatch, tmp_path):
        """Cached remote HDF5 resources should reopen locally, not remotely."""
        local_path = tmp_path / "cached.h5"
        with h5py.File(local_path, "w") as handle:
            handle.create_dataset("data", data=[1, 2, 3])

        path = UPath("http://example.com/cached.h5")
        monkeypatch.setattr(
            "dascore.utils.hdf5._get_cached_local_file", lambda _: local_path
        )
        monkeypatch.setattr(
            type(path),
            "open",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(
                AssertionError("remote open should not be used")
            ),
        )

        handle = H5Reader.get_handle(path)
        try:
            assert list(handle["data"][:]) == [1, 2, 3]
        finally:
            handle.close()

    def test_h5_reader_wraps_existing_h5py_handle(self, tmp_path):
        """Ensure h5py-backed readers wrap existing open handles consistently."""
        path = tmp_path / "passthrough.h5"
        with h5py.File(path, "w") as handle:
            handle.create_dataset("data", data=[1, 2, 3])
        with h5py.File(path, "r") as raw:
            handle = H5Reader.get_handle(raw)
            assert type(handle).__name__ == "_ManagedH5pyFile"
            assert list(handle["data"][:]) == [1, 2, 3]
            handle.close()
            assert raw.id.valid == 0

    def test_h5_reader_wraps_local_path(self, tmp_path):
        """Local path opens should use the same managed HDF5 handle type."""
        path = tmp_path / "managed_local.h5"
        with h5py.File(path, "w") as handle:
            handle.create_dataset("data", data=[1, 2, 3])
        handle = H5Reader.get_handle(path)
        try:
            assert type(handle).__name__ == "_ManagedH5pyFile"
            assert list(handle["data"][:]) == [1, 2, 3]
        finally:
            handle.close()

    def test_open_h5_resource_passthrough_managed_handle(self, tmp_path):
        """The low-level helper should return managed handles unchanged."""
        path = tmp_path / "managed_passthrough.h5"
        with h5py.File(path, "w") as handle:
            handle.create_dataset("data", data=[1, 2, 3])
        handle = H5Reader.get_handle(path)
        try:
            out = open_h5_resource(
                handle,
                mode=H5Reader.mode,
                constructor=H5Reader.constructor,
                open_kwargs_getter=H5Reader._get_open_kwargs,
            )
            assert out is handle
        finally:
            handle.close()

    def test_h5_reader_passthrough_managed_handle(self, tmp_path):
        """Reader-level get_handle should return managed handles unchanged."""
        path = tmp_path / "managed_reader_passthrough.h5"
        with h5py.File(path, "w") as handle:
            handle.create_dataset("data", data=[1, 2, 3])
        handle = H5Reader.get_handle(path)
        try:
            assert H5Reader.get_handle(handle) is handle
        finally:
            handle.close()

    def test_open_h5_resource_raises_on_unsupported_resource(self):
        """Unsupported HDF5 resources should raise a clear error."""
        with pytest.raises(NotImplementedError, match="Couldn't get handle"):
            open_h5_resource(
                _BadType(),
                mode=H5Reader.mode,
                constructor=H5Reader.constructor,
                open_kwargs_getter=H5Reader._get_open_kwargs,
            )

    def test_h5_reader_closes_upath_handle_on_constructor_error(
        self, tmp_path, monkeypatch
    ):
        """Ensure constructor failures close UPath-opened file handles."""
        handle = _DummyHandle()
        path = UPath(tmp_path / "error.h5")
        path.write_bytes(b"not an hdf5")
        monkeypatch.setattr(type(path), "open", lambda self, *args, **kwargs: handle)
        monkeypatch.setattr(
            H5Reader,
            "constructor",
            staticmethod(
                lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("boom"))
            ),
        )
        with pytest.raises(RuntimeError, match="boom"):
            H5Reader.get_handle(path)
        assert handle.closed

    @pytest.mark.parametrize(
        ("url", "options", "expected"),
        [
            (
                "s3://example-bucket/example.h5",
                {"anon": True},
                {"cache_type": "readahead"},
            ),
            (
                "http://example.com/example.h5",
                {},
                {"cache_type": "blockcache", "cache_options": {"maxblocks": 8}},
            ),
            (
                "https://example.com/example.h5",
                {},
                {"cache_type": "blockcache", "cache_options": {"maxblocks": 8}},
            ),
        ],
    )
    def test_remote_h5_open_kwargs_are_tuned(self, monkeypatch, url, options, expected):
        """Remote HDF5 opens must override backend defaults that overfetch.

        s3fs defaults to 50 MB readahead blocks. HTTP instead needs a block
        LRU: the h5py metadata probe alternates between the file header and
        footer, and a single-window cache refetches on every jump.
        """
        opened = {}
        path = UPath(url, **options)

        def _open(_self, _mode, **kwargs):
            opened.update(kwargs)
            return _DummyHandle()

        monkeypatch.setattr(type(path), "open", _open)
        monkeypatch.setattr(
            H5Reader,
            "constructor",
            staticmethod(lambda *args, **kwargs: _DummyHandle()),
        )
        with config_context(remote_hdf5_block_size=1234):
            H5Reader.get_handle(path).close()
        assert opened["block_size"] == 1234
        for key, value in expected.items():
            assert opened[key] == value

    def test_remote_h5_handle_pauses_gc(self, monkeypatch):
        """Automatic collection stays paused while a remote handle is open."""
        path = UPath("http://example.com/gc-pause.h5")
        # Stand in for the real filesystem, which needs aiohttp; some
        # platforms DASCore supports (wasm, free-threaded) do not have it.
        monkeypatch.setattr(type(path), "fs", property(lambda _self: _FakeAsyncFS()))
        monkeypatch.setattr(type(path), "open", lambda *a, **k: _DummyHandle())
        monkeypatch.setattr(
            H5Reader,
            "constructor",
            staticmethod(lambda *args, **kwargs: _DummyHandle()),
        )
        assert gc.isenabled()
        handle = H5Reader.get_handle(path)
        try:
            assert not gc.isenabled()
        finally:
            handle.close()
        assert gc.isenabled()
        # Closing twice must not unbalance the pause bookkeeping.
        handle.close()
        assert gc.isenabled()

    def test_dropped_wrapper_leaves_caller_handle_open(self, generic_hdf5):
        """Collecting a wrapper must not close the handle its caller owns."""
        file = h5py.File(generic_hdf5, "r")
        try:
            wrapper = H5Reader.get_handle(file)
            assert wrapper is not file
            del wrapper
            gc.collect()
            assert file  # h5py files are falsey once closed
        finally:
            file.close()

    def test_failed_open_leaves_caller_fileobj_usable(self):
        """A caller's file object must survive a failed HDF5 open.

        get_format hands the same object to every FiberIO in turn, so an
        HDF5 miss cannot close it out from under the next one.
        """
        buffer = BytesIO(b"not an hdf5 file")
        with pytest.raises(OSError):
            H5Reader.get_handle(buffer)
        assert not buffer.closed

    def test_local_upath_does_not_pause_gc(self, generic_hdf5):
        """A synchronous backend has no loop thread, so it must not pause gc."""
        handle = H5Reader.get_handle(UPath(generic_hdf5))
        try:
            assert gc.isenabled()
        finally:
            handle.close()

    def test_loop_backed_fileobj_pauses_gc(self, monkeypatch):
        """User-supplied fsspec async file objects need the GC pause too."""
        monkeypatch.setattr(
            H5Reader,
            "constructor",
            staticmethod(lambda *args, **kwargs: BytesIO()),
        )
        assert gc.isenabled()
        handle = H5Reader.get_handle(_FakeRemoteFile())
        try:
            assert not gc.isenabled()
        finally:
            handle.close()
        assert gc.isenabled()

    def test_loop_backed_fileobj_constructor_error_resumes_gc(self, monkeypatch):
        """A failed h5py construction must rebalance the GC pause."""

        def _explode(*args, **kwargs):
            raise ValueError("not an hdf5 fileobj")

        monkeypatch.setattr(H5Reader, "constructor", staticmethod(_explode))
        assert gc.isenabled()
        with pytest.raises(ValueError, match="not an hdf5 fileobj"):
            H5Reader.get_handle(_FakeRemoteFile())
        assert gc.isenabled()

    def test_h5_writer_to_remote_upath(self):
        """HDF5 writers should create remote UPath files via write-back."""
        path = UPath("memory://dascore/upath-write.h5")
        handle = H5Writer.get_handle(path)
        try:
            handle.create_dataset("data", data=[1, 2, 3])
        finally:
            handle.close()
        with path.open("rb") as raw:
            with h5py.File(raw, "r", driver="fileobj") as reopened:
                assert list(reopened["data"][:]) == [1, 2, 3]

    def test_h5_writer_to_remote_upath_aborts_on_context_error(self):
        """Remote HDF5 writers should not upload partial files on exceptions."""
        path = UPath("memory://dascore/upath-write-abort.h5")
        with pytest.raises(RuntimeError, match="boom"):
            with H5Writer.get_handle(path) as handle:
                handle.create_dataset("data", data=[1, 2, 3])
                raise RuntimeError("boom")
        assert not path.exists()

    def test_h5_writer_remote_context_commits(self):
        """Leaving the context without an error uploads the file."""
        path = UPath("memory://dascore/upath-write-commit.h5")
        with H5Writer.get_handle(path) as handle:
            handle.create_dataset("data", data=[1, 2, 3])
        assert path.exists()
        with path.open("rb") as raw, h5py.File(raw, "r", driver="fileobj") as reopened:
            assert list(reopened["data"][:]) == [1, 2, 3]

    def test_h5_writer_remote_append_keeps_existing(self):
        """Reopening an existing remote file downloads it before writing."""
        path = UPath("memory://dascore/upath-write-append.h5")
        with H5Writer.get_handle(path) as handle:
            handle.create_dataset("first", data=[1, 2, 3])
        with H5Writer.get_handle(path) as handle:
            handle.create_dataset("second", data=[4, 5, 6])
        with path.open("rb") as raw, h5py.File(raw, "r", driver="fileobj") as reopened:
            assert list(reopened["first"][:]) == [1, 2, 3]
            assert list(reopened["second"][:]) == [4, 5, 6]

    def test_h5_writer_remote_setitem_and_contains(self):
        """The remote writer proxies item assignment and membership."""
        path = UPath("memory://dascore/upath-write-setitem.h5")
        with H5Writer.get_handle(path) as handle:
            handle["data"] = [1, 2, 3]
            assert "data" in handle
            assert "missing" not in handle

    def test_h5_writer_remote_cleans_up_after_open_failure(self, monkeypatch, tmp_path):
        """A failed local open removes the temp file and raises."""
        temp_dir = tmp_path / "temp"
        temp_dir.mkdir()

        def _raise(*args, **kwargs):
            assert any(temp_dir.iterdir())  # the open fails on a made temp file
            raise RuntimeError("boom")

        monkeypatch.setattr(hdf5_module.tempfile, "tempdir", str(temp_dir))
        monkeypatch.setattr(hdf5_module, "H5pyFile", _raise)
        path = UPath("memory://dascore/upath-write-open-failure.h5")
        with pytest.raises(RuntimeError, match="boom"):
            H5Writer.get_handle(path)
        assert not any(temp_dir.iterdir())

    def test_h5_writer_remote_abort_is_idempotent(self):
        """Remote writer aborts should be safe to call more than once."""
        path = UPath("memory://dascore/upath-write-abort-twice.h5")
        handle = H5Writer.get_handle(path)
        handle.create_dataset("data", data=[1, 2, 3])
        handle.abort()
        handle.abort()
        assert not path.exists()

    def test_not_implemented(self):
        """Tests for raising not implemented errors for types not supported."""
        bad_instance = _BadType()
        with pytest.raises(NotImplementedError):
            get_handle_from_resource(bad_instance, BinaryReader)
        with pytest.raises(NotImplementedError):
            get_handle_from_resource(bad_instance, BinaryWriter)
        with pytest.raises(NotImplementedError):
            get_handle_from_resource(bad_instance, H5Writer)
        with pytest.raises(NotImplementedError):
            get_handle_from_resource(bad_instance, H5Reader)


@pytest.fixture
def clear_remote_cache():
    """Ensure remote cache state doesn't leak between tests."""
    with config_context(warn_on_remote_cache=False):
        clear_remote_file_cache()
        yield
        clear_remote_file_cache()


@pytest.mark.usefixtures("clear_remote_cache")
class TestIOResourceManager:
    """Tests for the IO resource manager."""

    def test_basic_context_manager(self, tmp_path):
        """Ensure it works as a context manager."""
        write_path = tmp_path / "io_writer"

        with IOResourceManager(write_path) as man:
            path_from_hint = man.get_resource(_dummy_func)
            assert isinstance(path_from_hint, Path)
            path = man.get_resource(Path)
            assert isinstance(path, Path)
            hf = man.get_resource(H5Writer)
            fi = man.get_resource(BinaryWriter)
            assert not hf.closed
            assert not fi.closed
        # after the context manager exits everything should be closed.
        assert hf.closed
        assert fi.closed

    def test_get_none_resource_returns_source(self):
        """Requesting no specific resource should return the original source."""
        source = object()
        with IOResourceManager(source) as man:
            assert man.get_resource(None) is source

    def test_error_in_context_aborts_handles(self):
        """An exception inside the context must abort, not commit, handles."""

        class _Recorder:
            aborted = False
            closed = False

            def abort(self):
                self.aborted = True

            def close(self):
                self.closed = True

        recorder = _Recorder()
        man = IOResourceManager("unused")
        man._cache["key"] = recorder
        with pytest.raises(ValueError, match="boom"):
            with man:
                raise ValueError("boom")
        assert recorder.aborted
        assert not recorder.closed
        # A clean exit closes normally.
        recorder2 = _Recorder()
        man2 = IOResourceManager("unused")
        man2._cache["key"] = recorder2
        with man2:
            pass
        assert recorder2.closed
        assert not recorder2.aborted

    def test_failed_abort_does_not_mask_original_error(self):
        """A cleanup failure must not replace the error which caused it."""

        class _BadAbort:
            def abort(self):
                raise OSError("abort failed")

        man = IOResourceManager("unused")
        man._cache["key"] = _BadAbort()
        with pytest.raises(ValueError, match="boom") as exc_info:
            with man:
                raise ValueError("boom")
        assert any("abort failed" in note for note in exc_info.value.__notes__)

    def test_close_all_survives_failing_handle(self):
        """One handle raising must not skip cleanup of the others."""

        class _Exploder:
            def close(self):
                raise OSError("close failed")

        class _Recorder:
            closed = False

            def close(self):
                self.closed = True

        recorder = _Recorder()
        man = IOResourceManager("unused")
        man._cache["bad"] = _Exploder()
        man._cache["good"] = recorder
        with pytest.raises(OSError, match="close failed"):
            man.close_all()
        assert recorder.closed

    def test_non_pathlike_resource_passthrough(self):
        """Non-pathlike resources should bypass path coercion entirely."""
        source = BytesIO(b"abc")
        with IOResourceManager(source) as man:
            out = man.get_resource(BinaryReader)
            assert out is source

    def test_nested_context(self, tmp_path):
        """Ensure nested context works as well."""
        write_path = tmp_path / "io_writer"
        with IOResourceManager(write_path) as man:
            fi1 = man.get_resource(BinaryWriter)
            with IOResourceManager(man):
                fi2 = man.get_resource(BinaryWriter)
                # nested IOManager should just return value from previous
                assert fi1 is fi2
            # on first exist the resource should remain open
            assert not fi2.closed
        # then closed.
        assert fi2.closed

    def test_closed_after_exception(self, tmp_path):
        """Ensure the file resources are closed after an exception."""
        path = tmp_path / "closed_resource_test.txt"
        path.touch()
        try:
            with IOResourceManager(path) as man:
                fi = man.get_resource(BinaryReader)
                raise ValueError("Waaagh!")
        except ValueError:
            assert fi.closed

    def test_remote_path_is_materialized_in_cache(self):
        """Remote resources that need local paths should be cache-backed."""
        path = UPath("memory://dascore/io_resource_test.txt")
        path.write_text("hello")
        with IOResourceManager(path) as man:
            local_path = man.get_resource(Path)
            assert isinstance(local_path, Path)
            assert local_path.exists()
            assert local_path.read_text() == "hello"
        assert local_path.exists()
        assert get_remote_cache_path() in local_path.parents

    def test_remote_cache_dir_comes_from_config(self, tmp_path):
        """Configured remote cache directories should be used for materialization."""
        path = UPath("memory://dascore/io_resource_test_custom_cache.txt")
        path.write_text("hello")
        cache_dir = tmp_path / "remote-cache"
        with config_context(remote_cache_dir=cache_dir):
            local_path = ensure_local_file(path)
        assert cache_dir in local_path.parents
        assert local_path.exists()

    def test_remote_path_can_return_upath(self):
        """Remote resources should be returned unchanged for UPath consumers."""
        path = UPath("memory://dascore/io_resource_test_upath.txt")
        path.write_text("hello")
        with IOResourceManager(path) as man:
            out = man.get_resource(UPath)
            assert isinstance(out, UPath)
            assert out == path

    def test_remote_path_as_string_preserves_remote_identity(self):
        """Remote string requests should preserve remote identity without caching."""
        path = UPath("memory://dascore/io_resource_test_str.txt")
        path.write_text("hello")
        with IOResourceManager(path) as man:
            out = man.get_resource(str)
            assert isinstance(out, UPath)
            assert out == path
        assert not list(get_remote_cache_path().rglob(path.name))

    def test_remote_path_to_binary_reader(self):
        """Binary readers should consume remote resources directly when possible."""
        path = UPath("memory://dascore/io_resource_test_binary.bin")
        path.write_bytes(b"abc")
        with IOResourceManager(path) as man:
            out = man.get_resource(BinaryReader)
            assert out.read() == b"abc"

    def test_remote_path_to_local_binary_reader(self):
        """Local binary readers should materialize remote resources once."""
        path = UPath("memory://dascore/io_resource_test_local_binary.bin")
        path.write_bytes(b"abc")
        with IOResourceManager(path) as man:
            out = man.get_resource(LocalBinaryReader)
            assert out.read() == b"abc"
        cached_files = list(
            get_remote_cache_path().rglob("io_resource_test_local_binary.bin")
        )
        assert len(cached_files) == 1

    def test_remote_path_to_local_path(self):
        """LocalPath should return a cache-backed local path."""
        path = UPath("memory://dascore/io_resource_test_local_path.bin")
        path.write_text("hello")
        with IOResourceManager(path) as man:
            out = man.get_resource(LocalPath)
            assert isinstance(out, Path)
            assert out.exists()
            assert out.read_text() == "hello"

    def test_remote_path_reuses_cached_local_file(self):
        """Repeated materialization of one remote file should reuse the cache entry."""
        path = UPath("memory://dascore/io_resource_test_reuse.txt")
        path.write_text("hello")
        with IOResourceManager(path) as man:
            first = man.get_resource(Path)
        with IOResourceManager(path) as man:
            second = man.get_resource(Path)
        assert first == second
        assert first.exists()

    def test_clear_remote_cache_removes_cached_files(self):
        """Clearing the remote cache should remove cached local artifacts."""
        path = UPath("memory://dascore/io_resource_test_clear.txt")
        path.write_text("hello")
        with IOResourceManager(path) as man:
            local_path = man.get_resource(Path)
            assert local_path.exists()
        clear_remote_file_cache()
        assert not local_path.exists()

    def test_ensure_local_file_reuses_cached_path(self):
        """Repeated ensure_local_file calls should return one stable local path."""
        path = UPath("memory://dascore/io_resource_test_ensure.txt")
        path.write_text("hello")
        first = ensure_local_file(path)
        second = ensure_local_file(path)
        assert first == second
        assert first.exists()
        assert first.read_text() == "hello"

    def test_ensure_local_file_revalidate_fetches_changed_file(self):
        """A resource changed since it was cached is downloaded again."""
        path = UPath("memory://dascore/io_resource_test_revalidate.txt")
        path.write_text("hello")
        first = ensure_remote_local_file(path, revalidate=True)
        assert ensure_remote_local_file(path, revalidate=True) == first
        path.write_text("goodbye!")
        changed = ensure_remote_local_file(path, revalidate=True)
        assert changed.read_text() == "goodbye!"

    def test_get_cached_local_file_returns_existing_cached_path(self):
        """The cache helper should find already materialized remote resources."""
        path = UPath("memory://dascore/io_resource_test_cached_lookup.txt")
        path.write_text("hello")
        local_path = ensure_local_file(path)
        assert _get_cached_local_file(path) == local_path

    def test_ensure_local_file_respects_cache_dir_changes(self, tmp_path):
        """Changing the configured cache dir should change future materialization."""
        path = UPath("memory://dascore/io_resource_test_reconfigure.txt")
        path.write_text("hello")
        first_cache = tmp_path / "remote-cache-a"
        second_cache = tmp_path / "remote-cache-b"

        with config_context(remote_cache_dir=first_cache):
            first = ensure_local_file(path)
        with config_context(remote_cache_dir=second_cache):
            second = ensure_local_file(path)

        assert first_cache in first.parents
        assert second_cache in second.parents
        assert first != second
        assert first.exists()
        assert second.exists()
        assert first.read_text() == "hello"
        assert second.read_text() == "hello"

    def test_ensure_local_file_preserves_upath_storage_options(self, monkeypatch):
        """Remote cache materialization should keep UPath storage options intact."""
        path = UPath(
            "s3://gdr-data-lake/soda_lake/raw_seismic/2010/v1.0.0/F1000R1.SGY",
            anon=True,
        )
        seen = {}

        def _fake_download(resource, local_path):
            seen["storage_options"] = dict(resource.storage_options)
            local_path.parent.mkdir(parents=True, exist_ok=True)
            local_path.write_bytes(b"abc")

        monkeypatch.setattr(remote_io, "_download_remote_file", _fake_download)
        local_path = ensure_local_file(path)
        assert local_path.exists()
        assert local_path.read_bytes() == b"abc"
        assert seen["storage_options"] == {"anon": True}

    def test_remote_download_uses_configured_block_size(self, monkeypatch):
        """Remote file materialization should honor configured read chunk size."""

        class _RemoteHandle:
            def __init__(self):
                self.read_sizes = []

            def read(self, size=-1):
                self.read_sizes.append(size)
                return b"a" if len(self.read_sizes) == 1 else b""

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

        handle = _RemoteHandle()
        path = UPath("memory://dascore/io_resource_test_block_size.bin")
        monkeypatch.setattr(type(path), "open", lambda *_args, **_kwargs: handle)

        with config_context(remote_download_block_size=321):
            local_path = ensure_local_file(path)

        assert local_path.exists()
        assert local_path.read_bytes() == b"a"
        assert handle.read_sizes == [321, 321]

    def test_http_remote_download_uses_upath_open(self, monkeypatch, tmp_path):
        """HTTP cache downloads should preserve the fsspec transport."""

        class _HTTPResource:
            def __init__(self):
                self.protocol = "http"
                self.storage_options = {
                    "headers": {"User-Agent": "dascore-test"},
                    "client_kwargs": {"trust_env": True},
                }
                self.open_args = None

            def open(self, *args, **kwargs):
                self.open_args = (args, kwargs)
                return response

        class _HTTPResponse:
            def __init__(self):
                self._chunks = [b"ab", b"c", b""]
                self.read_sizes = []

            def read(self, size=-1):
                self.read_sizes.append(size)
                return self._chunks.pop(0)

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

        response = _HTTPResponse()
        resource = _HTTPResource()

        monkeypatch.setattr(remote_io, "coerce_to_upath", lambda resource: resource)
        with config_context(remote_download_block_size=2):
            local_path = tmp_path / "downloaded.bin"
            remote_io._download_remote_file(resource, local_path)

        assert local_path.read_bytes() == b"abc"
        assert resource.open_args == (("rb",), {"block_size": 0})
        assert response.read_sizes == [2, 2, 2]

    def test_ensure_local_file_can_unwrap_io_resource_manager(self):
        """ensure_local_file should accept IOResourceManager instances."""
        path = UPath("memory://dascore/io_resource_test_manager.txt")
        path.write_text("hello")
        with IOResourceManager(path) as man:
            local_path = ensure_local_file(man)
        assert local_path.exists()
        assert local_path.read_text() == "hello"

    def test_ensure_local_file_uses_local_named_resource(self, tmp_path):
        """Local named resources should resolve to their local file path."""
        path = tmp_path / "named_resource.txt"
        path.write_text("hello")
        with path.open() as handle:
            assert ensure_local_file(handle) == path

    def test_ensure_local_file_invalid_resource_raises(self):
        """Objects without local or remote path semantics should fail."""
        with pytest.raises(TypeError, match="Cannot ensure a local file"):
            ensure_local_file(object())

    def test_ensure_local_file_warns_on_first_remote_download(self):
        """First-time remote cache materialization should warn."""
        path = UPath("memory://dascore/io_resource_test_warn.txt")
        path.write_text("hello")
        with config_context(warn_on_remote_cache=True):
            with pytest.warns(
                UserWarning,
                match=r"Downloading remote file memory://\.\.\./io_resource_test_warn\.txt",
            ):
                local_path = ensure_local_file(path)
        assert local_path.exists()

    def test_ensure_local_file_reuse_is_silent_after_first_download(self):
        """Cache hits should not warn after a remote file is already cached."""
        path = UPath("memory://dascore/io_resource_test_warn_reuse.txt")
        path.write_text("hello")
        with config_context(warn_on_remote_cache=True):
            with pytest.warns(UserWarning, match="Downloading remote file"):
                first = ensure_local_file(path)
            with suppress_warnings(action="always", record=True) as record:
                second = ensure_local_file(path)
        assert not record
        assert first == second

    def test_ensure_local_file_warning_can_be_disabled(self):
        """Configured warning suppression should keep downloads silent."""
        path = UPath("memory://dascore/io_resource_test_warn_off.txt")
        path.write_text("hello")
        with config_context(warn_on_remote_cache=False):
            with suppress_warnings(action="always", record=True) as record:
                local_path = ensure_local_file(path)
        assert not record
        assert local_path.exists()

    def test_remote_warning_redacts_multi_protocol_names(self, monkeypatch):
        """Warning messages should redact tuple/list-style protocol values."""

        class _Resource:
            protocol = ("zip", "s3")
            name = "archive.h5"
            suffix = ".h5"

        monkeypatch.setattr(remote_io, "coerce_to_upath", lambda resource: resource)
        out = remote_io._redact_remote_resource(_Resource())
        assert out == "zip+s3://.../archive.h5"

    def test_signed_url_query_not_in_names(self):
        """A URL's query, e.g. a signed URL's token, is not in names or labels."""
        path = UPath("https://host/a/index.sqlite3?token=SECRET")
        assert remote_io._safe_remote_name(path) == "index.sqlite3"
        assert remote_io._redact_remote_resource(path) == "https://.../index.sqlite3"

    def test_ensure_local_file_raises_when_remote_cache_disabled(self):
        """Disabling remote caching should block local materialization."""
        path = UPath("memory://dascore/io_resource_test_disabled.txt")
        path.write_text("hello")
        with config_context(allow_remote_cache=False):
            with pytest.raises(RemoteCacheError, match="Remote caching is disabled"):
                ensure_local_file(path)
        assert not list(get_remote_cache_path().rglob(path.name))

    def test_metadata_scope_raises_when_metadata_cache_disabled(self):
        """Metadata scope should reject downloads unless explicitly enabled."""
        path = UPath("memory://dascore/io_resource_test_metadata_disabled.txt")
        path.write_text("hello")
        with remote_cache_scope("metadata"):
            with pytest.raises(
                RemoteCacheError, match="allow_remote_cache_for_metadata"
            ):
                ensure_local_file(path)
        assert not list(get_remote_cache_path().rglob(path.name))

    def test_metadata_scope_allows_download_when_enabled(self):
        """Metadata scope should permit downloads when opted in."""
        path = UPath("memory://dascore/io_resource_test_metadata_enabled.txt")
        path.write_text("hello")
        with config_context(
            allow_remote_cache_for_metadata=True, warn_on_remote_cache=False
        ):
            with remote_cache_scope("metadata"):
                local_path = ensure_local_file(path)
        assert local_path.exists()

    def test_read_scope_overrides_metadata_default(self):
        """Read scope should still allow downloads with default metadata policy."""
        path = UPath("memory://dascore/io_resource_test_read_scope.txt")
        path.write_text("hello")
        with remote_cache_scope("read"):
            assert get_remote_cache_scope() == "read"
            local_path = ensure_local_file(path)
        assert local_path.exists()

    def test_remote_cache_scope_restores_previous_value_after_exception(self):
        """Nested scope changes should unwind even when the body raises."""
        assert get_remote_cache_scope() == "default"
        with pytest.raises(RuntimeError, match="boom"):
            with remote_cache_scope("metadata"):
                assert get_remote_cache_scope() == "metadata"
                raise RuntimeError("boom")
        assert get_remote_cache_scope() == "default"

    def test_metadata_scope_download_warning_guidance(self, tmp_path):
        """Metadata scope yields metadata-specific download-warning guidance."""
        resource = UPath("memory://dascore/metadata_warning.txt")
        with remote_cache_scope("metadata"):
            with pytest.warns(UserWarning, match="allow_remote_cache_for_metadata"):
                _warn_remote_cache_download(resource, tmp_path / "metadata_warning.txt")


def _new_session():
    """Forget what this process knows of the cache, as a new session would."""
    remote_io._materialize_remote_file.cache_clear()
    remote_io._CURRENT_COPIES.clear()


@pytest.mark.usefixtures("clear_remote_cache")
class TestRemoteCacheTrust:
    """Tests that a cached copy is used only while it matches its remote."""

    @pytest.fixture
    def remote(self):
        """A remote file already copied into the cache."""
        path = UPath("memory://dascore/cache_trust/data.bin")
        path.write_bytes(b"old")
        ensure_local_file(path)
        return path

    def test_rewritten(self, remote):
        """A remote rewritten at the same size is downloaded again."""
        remote.write_bytes(b"new")
        _new_session()
        assert _get_cached_local_file(remote) is None
        assert ensure_local_file(remote).read_bytes() == b"new"

    def test_unchanged(self, remote, monkeypatch):
        """An unchanged remote is read from the cache without a download."""
        _new_session()
        monkeypatch.setattr(remote_io, "_download_remote_file", None)
        assert _get_cached_local_file(remote).read_bytes() == b"old"
        assert ensure_local_file(remote).read_bytes() == b"old"

    @staticmethod
    def _info_raises(monkeypatch, remote, error):
        """Make the remote's info() raise, as a new session would see it."""
        _new_session()

        def _raise(*_args, **_kwargs):
            raise error

        monkeypatch.setattr(type(remote.fs), "info", _raise)

    @staticmethod
    def _unrecorded_copy(contents):
        """Place a copy with no version record, as older DASCore left them."""
        path = UPath("memory://dascore/cache_trust/unrecorded.bin")
        path.write_bytes(b"real")
        remote_id = remote_io.normalize_remote_id(path)
        cache_root = get_remote_cache_path()
        local = remote_io._remote_cache_local_path(remote_id, cache_root, path)
        local.parent.mkdir(parents=True)
        local.write_bytes(contents)
        return path

    def test_unreachable(self, remote, monkeypatch):
        """A remote which cannot be asked keeps the copy it has."""
        self._info_raises(monkeypatch, remote, OSError("offline"))
        assert _get_cached_local_file(remote).read_bytes() == b"old"

    @pytest.mark.parametrize("error", [FileNotFoundError, PermissionError])
    def test_gone_or_forbidden(self, remote, monkeypatch, error):
        """A remote which is gone or forbidden is not read from the cache."""
        self._info_raises(monkeypatch, remote, error("nope"))
        assert _get_cached_local_file(remote) is None

    def test_extra_info_fields(self, remote, monkeypatch):
        """Fields info() reports on only some calls do not force a download."""
        _new_session()
        info = type(remote.fs).info
        monkeypatch.setattr(
            type(remote.fs), "info", lambda *a, **k: {**info(*a, **k), "ETag": "x"}
        )
        assert _get_cached_local_file(remote).read_bytes() == b"old"

    def test_unrecorded_same_size_adopted(self, monkeypatch):
        """A copy from before records were kept is used if its size agrees."""
        path = self._unrecorded_copy(b"same")
        monkeypatch.setattr(remote_io, "_download_remote_file", None)
        with config_context(allow_remote_cache=False):
            assert ensure_local_file(path).read_bytes() == b"same"

    def test_unrecorded_other_size_refetched(self):
        """A copy with no record and a different size is downloaded again."""
        path = self._unrecorded_copy(b"stale copy")
        assert _get_cached_local_file(path) is None
        assert ensure_local_file(path).read_bytes() == b"real"


@pytest.mark.skipif(not hasattr(os, "getuid"), reason="POSIX owners and modes")
class TestRemoteCacheDir:
    """Tests that the remote cache directory is private to its user."""

    def test_default_not_in_temp(self):
        """The default directory is not in the shared temp directory."""
        assert gettempdir() not in str(_get_remote_cache_root())

    def test_created_private(self, tmp_path):
        """A new cache directory is open to its owner alone."""
        with config_context(remote_cache_dir=tmp_path / "new"):
            assert not get_remote_cache_path().stat().st_mode & 0o077

    @pytest.fixture(
        params=[0o770, 0o707, "other_owner", "symlink"],
        ids=["group_writable", "other_writable", "other_owner", "symlink"],
    )
    def refused_dir(self, request, tmp_path, monkeypatch):
        """A cache directory which is not private to the current user."""
        if isinstance(request.param, int):  # Writable by the group or others.
            tmp_path.chmod(request.param)
        elif request.param == "other_owner":
            uid = tmp_path.stat().st_uid + 1
            monkeypatch.setattr(os, "getuid", lambda: uid)
        else:
            (target := tmp_path / "target").mkdir(mode=0o700)
            (tmp_path := tmp_path / "link").symlink_to(target)
        return tmp_path

    def test_readable_by_others(self, tmp_path):
        """A directory others can read but not write to is accepted."""
        tmp_path.chmod(0o755)
        with config_context(remote_cache_dir=tmp_path):
            assert get_remote_cache_path() == tmp_path

    def test_refused(self, refused_dir):
        """A directory which is not private is refused for caching."""
        with config_context(remote_cache_dir=refused_dir):
            with pytest.raises(RemoteCacheError, match="private directory"):
                get_remote_cache_path()

    def test_refused_probe_is_miss(self, refused_dir):
        """Probing a refused directory is a cache miss, so reads can stream."""
        path = UPath("memory://dascore/cache_dir/data.bin")
        path.write_bytes(b"data")
        with config_context(remote_cache_dir=refused_dir):
            assert _get_cached_local_file(path) is None


class TestRemoteIOFallback:
    """Tests for remote fallback helpers."""

    def test_no_range_error_predicate_matches_expected_message(self):
        """The helper should only match the known no-range HTTP failure."""
        exc = ValueError(
            "The HTTP server doesn't appear to support range requests. "
            "Only reading this file from the beginning is supported."
        )
        assert is_no_range_http_error(exc)
        assert not is_no_range_http_error(ValueError("different error"))
        assert not is_no_range_http_error(RuntimeError("range requests"))

    def test_no_range_error_predicate_matches_streaming_seek(self):
        """Seeking a streaming (size-less) HTTP file needs the same fallback."""
        exc = ValueError("Cannot seek streaming HTTP file")
        assert is_no_range_http_error(exc)
        assert not is_no_range_http_error(RuntimeError(str(exc)))


class TestFallbackFileObj:
    """Tests for switching failed remote handles to local cache files."""

    def test_fallback_file_obj_switches_once_and_preserves_position(self):
        """_FallbackFileObj should retry on the local file and preserve cursor."""
        remote = _FailOnSeek(
            b"abcdef",
            ValueError(
                "The HTTP server doesn't appear to support range requests. "
                "Only reading this file from the beginning is supported."
            ),
        )
        local_handles = []

        def _open_local():
            assert remote.closed
            handle = BytesIO(b"abcdef")
            local_handles.append(handle)
            return handle

        handle = _FallbackFileObj(
            remote_opener=lambda: remote,
            local_opener=_open_local,
            error_predicate=is_no_range_http_error,
        )
        try:
            assert handle.read(2) == b"ab"
            assert handle.seek(4) == 4
            assert handle.read(2) == b"ef"
            assert len(local_handles) == 1
        finally:
            handle.close()

    def test_fallback_file_obj_uses_fallback_position_when_tell_fails(self):
        """Fallback position should be used if the wrapped handle cannot tell."""
        handle = _FallbackFileObj(
            remote_opener=lambda: _NoTellHandle(b"abcdef"),
            local_opener=lambda: BytesIO(b"abcdef"),
            error_predicate=is_no_range_http_error,
        )
        handle._handle = _NoTellHandle(b"abcdef")
        handle._set_pos_from_handle(fallback=3)
        assert handle._pos == 3
        handle.close()

    def test_fallback_file_obj_switch_to_local_is_idempotent(self):
        """A second local switch should return immediately."""
        remote = _PlainHandle()
        local_handles = []

        def _open_local():
            handle = _PlainHandle()
            local_handles.append(handle)
            return handle

        handle = _FallbackFileObj(
            remote_opener=lambda: remote,
            local_opener=_open_local,
            error_predicate=is_no_range_http_error,
        )
        try:
            handle._switch_to_local()
            handle._switch_to_local()
            assert len(local_handles) == 1
        finally:
            handle.close()

    def test_fallback_file_obj_propagates_non_matching_errors(self):
        """_FallbackFileObj should not hide unrelated transport errors."""
        handle = _FallbackFileObj(
            remote_opener=lambda: _FailOnSeek(b"abcdef", RuntimeError("boom")),
            local_opener=lambda: BytesIO(b"abcdef"),
            error_predicate=is_no_range_http_error,
        )
        try:
            with pytest.raises(RuntimeError, match="boom"):
                handle.seek(1)
        finally:
            handle.close()

    def test_fallback_file_obj_exposes_basic_handle_state(self):
        """Basic helpers should proxy or report sensible state."""
        plain = _PlainHandle()
        handle = _FallbackFileObj(
            remote_opener=lambda: plain,
            local_opener=lambda: _PlainHandle(),
            error_predicate=is_no_range_http_error,
        )
        try:
            assert handle.seekable() is True
            assert handle.readable() is True
            assert handle.writable() is False
            assert handle.extra_attr == "value"
            assert handle.closed is False
            assert handle.flush() is None
            handle.close()
            assert handle.closed is True
            handle.close()
        finally:
            if not handle.closed:
                handle.close()

    def test_fallback_file_obj_uses_wrapped_writable_when_available(self):
        """The writable helper should defer to the wrapped handle when present."""
        handle = _FallbackFileObj(
            remote_opener=lambda: _WritableHandle(),
            local_opener=lambda: _WritableHandle(),
            error_predicate=is_no_range_http_error,
        )
        try:
            assert handle.writable() is True
        finally:
            handle.close()

    def test_h5_reader_warns_when_no_range_fallback_downloads(self, monkeypatch):
        """HDF5 remote fallback should warn when it materializes a local cache file."""
        clear_remote_file_cache()
        path = UPath("memory://dascore/io_resource_test_fallback_warn.h5")
        path.write_bytes(b"abcdef")
        monkeypatch.setattr(
            type(path),
            "open",
            lambda *_args, **_kwargs: _FailOnSeek(
                b"abcdef",
                ValueError(
                    "The HTTP server doesn't appear to support range requests. "
                    "Only reading this file from the beginning is supported."
                ),
            ),
        )
        monkeypatch.setattr(
            H5Reader,
            "constructor",
            staticmethod(lambda handle, **_kwargs: handle.seek(1) or object()),
        )

        with config_context(warn_on_remote_cache=True):
            with pytest.warns(UserWarning, match="Downloading remote file"):
                H5Reader.get_handle(path)

    def test_h5_reader_raises_when_no_range_fallback_cache_disabled(self, monkeypatch):
        """HDF5 remote fallback should fail fast when remote caching is disabled."""
        path = UPath("memory://dascore/io_resource_test_fallback_disabled.h5")
        path.write_bytes(b"abcdef")
        monkeypatch.setattr(
            type(path),
            "open",
            lambda *_args, **_kwargs: _FailOnSeek(
                b"abcdef",
                ValueError(
                    "The HTTP server doesn't appear to support range requests. "
                    "Only reading this file from the beginning is supported."
                ),
            ),
        )
        monkeypatch.setattr(
            H5Reader,
            "constructor",
            staticmethod(lambda handle, **_kwargs: handle.seek(1) or object()),
        )

        with config_context(allow_remote_cache=False):
            with pytest.raises(RemoteCacheError, match="Remote caching is disabled"):
                H5Reader.get_handle(path)


class TestReadExactly:
    """Tests for reading a fixed byte count from short-reading handles."""

    class _Trickle(BytesIO):
        """A handle returning at most three bytes per read, like a stream."""

        def read(self, size=-1):
            return super().read(min(3, size) if size >= 0 else 3)

    def test_collects_short_reads(self):
        """Short reads are joined until the count is reached."""
        handle = self._Trickle(b"MS\x03" + bytes(60))
        assert read_exactly(handle, 48) == b"MS\x03" + bytes(45)

    def test_stops_at_end(self):
        """A handle ending early returns what it holds."""
        assert read_exactly(self._Trickle(b"Map"), 4) == b"Map"


class TestTextReader:
    """Tests for TextReader behavior."""

    def test_get_handle_from_path_reads_text(self, tmp_path):
        """Ensure TextReader opens paths in text mode."""
        path = tmp_path / "text_reader_path.txt"
        path.write_text("line1\nline2\n")
        with closing(TextReader.get_handle(path)) as handle:
            assert isinstance(handle, TextIOBase)
            assert handle.readline() == "line1\n"

    def test_get_handle_stringio_resets_offset(self):
        """Ensure StringIO input has its offset reset."""
        resource = StringIO("abc")
        _ = resource.read(1)
        out = TextReader.get_handle(resource)
        assert out is resource
        assert out.tell() == 0
        assert out.read(1) == "a"

    def test_get_handle_text_file_resets_offset(self, tmp_path):
        """Ensure open text handles are accepted and reset."""
        path = tmp_path / "text_reader_reset.txt"
        path.write_text("abcdef")
        with open(path, encoding="utf-8") as fi:
            _ = fi.read(2)
            out = TextReader.get_handle(fi)
            assert out is fi
            assert out.tell() == 0
            assert out.read(1) == "a"


class TestObsPy:
    """Tests for converting patches to/from ObsPy streams."""

    @pytest.fixture
    def short_patch(self, random_patch):
        """Just shorten the patch distance dim to speed up these tests."""
        return random_patch.select(distance=(0, 10), samples=True)

    @pytest.fixture
    def stream_from_patch(self, short_patch):
        """Get a stream from a patch."""
        pytest.importorskip("obspy")
        st = short_patch.io.to_obspy()
        return st

    def test_convert_to_obspy(self, stream_from_patch):
        """Ensure a patch can be converted to a stream."""
        import obspy  # noqa: PLC0415

        assert isinstance(stream_from_patch, obspy.Stream)

    def test_obspy_to_patch(self, stream_from_patch):
        """Ensure we can convert back to patch from stream."""
        out = dc.io.obspy_to_patch(stream_from_patch)
        assert isinstance(out, dc.Patch)

    def test_patch_no_time_raises(self, random_patch):
        """Ensure a patch without time dimension raises."""
        pytest.importorskip("obspy")
        patch = random_patch.rename_coords(time="not_time")
        with pytest.raises(PatchConversionError):
            patch.io.to_obspy()

    def test_bad_stream_raises(self):
        """Ensure a stream without even length or require param raises."""
        obspy = pytest.importorskip("obspy")
        st = obspy.read()
        # since st doesn't have a value of "distance" in each of its traces
        # attrs dict this should raise.
        with pytest.raises(PatchConversionError):
            dc.io.obspy_to_patch(st)

    @pytest.mark.parametrize(
        "rate",
        [10, -10, 1 / (1 / 99.98), 100, 1024, 200.0003, 100.00000001, 44100.1015625],
    )
    def test_times_there_and_back(self, rate):
        """The times are on the exact grid the stream's rate states."""
        obspy = pytest.importorskip("obspy")
        header = {
            "station": "AAA",
            "sampling_rate": rate,
            "starttime": obspy.UTCDateTime(ns=1_767_225_600_123_456_789),
        }
        stream = obspy.Stream([obspy.Trace(np.arange(2000.0), header)])
        patch = dc.io.obspy_to_patch(stream, dim="station")
        labels = np.round(np.arange(2000) * 1e9 / rate).astype("timedelta64[ns]")
        off = patch.get_array("time") - np.datetime64("2026-01-01T00:00:00.123456789")
        assert abs(off - labels).max() <= np.timedelta64(1, "ns")
        (back,) = patch.io.to_obspy()
        assert back.stats.starttime.ns == stream[0].stats.starttime.ns
        assert back.stats.delta == stream[0].stats.delta

    def test_rate_and_interval(self):
        """Traces made from a rate and from its interval go together."""
        obspy = pytest.importorskip("obspy")
        headers = [{"sampling_rate": 50_000}, {"delta": 0.00002}]
        stream = obspy.Stream([obspy.Trace(np.arange(4.0), x) for x in headers])
        assert dc.io.obspy_to_patch(stream, dim="network").shape == (2, 4)

    @pytest.mark.parametrize("name, value", [("starttime", 1), ("sampling_rate", 50)])
    def test_traces_of_other_times_raise(self, stream_from_patch, name, value):
        """Traces which start apart or have another rate make no patch."""
        stream_from_patch[0].stats[name] += value
        with pytest.raises(PatchConversionError, match="start times or sampling"):
            dc.io.obspy_to_patch(stream_from_patch)

    def test_empty_stream(self):
        """An empty Stream should return an empty Patch."""
        obspy = pytest.importorskip("obspy")
        st = obspy.Stream([])
        patch = dc.io.obspy_to_patch(st)
        assert not patch.dims

    def test_example_event(self, event_patch_2):
        """Ensure example event can be converted to stream."""
        obspy = pytest.importorskip("obspy")
        # make patch smaller to make test faster
        patch = event_patch_2.select(distance=(500, 550))
        st = patch.io.to_obspy()
        assert isinstance(st, obspy.Stream)
        assert len(st) == len(patch.get_coord("distance"))

    @pytest.mark.parametrize("name", ["MSEED", "SAC"])
    def test_stream_of_a_file(self, tmp_path, name):
        """A file's own details in the stats are left out. See #1973."""
        obspy = pytest.importorskip("obspy")
        header = {"network": "XX", "station": "AAA", "channel": "HHZ"}
        data = np.arange(100, dtype="float32")
        stream = obspy.Stream([obspy.Trace(data, header)])
        stream.write(str(tmp_path / "a"), format=name)
        read = obspy.read(str(tmp_path / "a"))
        out = dc.io.obspy_to_patch(read, dim="channel")
        assert np.array_equal(out.data, [data])
        assert out.get_coord("time").step == dc.to_timedelta64(1)
        assert (out.attrs["network"], out.attrs["station"]) == ("XX", "AAA")
        assert name.lower() not in dict(out.attrs)
        # A processed patch keeps its history, of one step or of several.
        for patch in (out.abs(), out.abs().abs()):
            back = dc.io.obspy_to_patch(patch.io.to_obspy(), dim="channel")
            assert back.attrs.history == patch.attrs.history

    def test_codes_there_and_back(self, tmp_path):
        """The codes of a file of three stations are in the traces and back."""
        obspy = pytest.importorskip("obspy")
        pytest.importorskip("pymseed")
        header = {"network": "XX", "location": "00", "channel": "HHZ"}
        stream = obspy.Stream(
            [
                obspy.Trace(np.arange(10, dtype="int32"), {**header, "station": x})
                for x in ("AAA", "BBB", "CCC")
            ]
        )
        stream.write(str(tmp_path / "three.mseed"), format="MSEED")
        patch = dc.read(tmp_path / "three.mseed")[0]
        out = patch.io.to_obspy()
        assert [x.id for x in out] == [x.id for x in stream]
        assert all(type(x.stats.station) is str for x in out)
        back = dc.io.obspy_to_patch(out, dim="seed_id")
        for name in ("seed_id", "station"):
            assert back.get_array(name).tolist() == patch.get_array(name).tolist()
        assert not {"seed_id", "station"} & set(dict(back.attrs))
        back = dc.io.obspy_to_patch(out, dim="station")
        assert back.get_array("station").tolist() == ["AAA", "BBB", "CCC"]
        assert back.get_array("seed_id").tolist() == [x.id for x in stream]
        assert not {"seed_id", "station"} & set(dict(back.attrs))
        # What all traces share describes the patch.
        assert back.attrs["network"] == "XX"
        assert np.array_equal(back.data, patch.data)

    def test_codes_of_sac(self, tmp_path):
        """The trace of a SAC file has its codes, also in a file ObsPy writes."""
        obspy = pytest.importorskip("obspy")
        header = {"network": "XX", "station": "AAA", "channel": "HHZ"}
        trace = obspy.Trace(np.arange(10, dtype="float32"), header)
        trace.write(str(tmp_path / "one.sac"), format="SAC")
        out = dc.read(tmp_path / "one.sac")[0].io.to_obspy()
        out.write(str(tmp_path / "two.mseed"), format="MSEED")
        for stream in (out, obspy.read(str(tmp_path / "two.mseed"))):
            assert [x.id for x in stream] == ["XX.AAA..HHZ"]

    def test_numbered_channels(self, short_patch):
        """Coordinates of a cable, its channel numbers too, change no header."""
        pytest.importorskip("obspy")
        numbers = ("distance", np.arange(len(short_patch.get_array("distance"))))
        patch = short_patch.update_coords(channel=numbers, delta=numbers, x=numbers)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = patch.io.to_obspy()
        made = {"history", "origin_id", "data_id"}  # by update_coords
        for old, new in zip(short_patch.io.to_obspy(), out, strict=True):
            assert old.stats.keys() == new.stats.keys()
            assert all(new.stats[x] == old.stats[x] for x in old.stats.keys() - made)

    @pytest.mark.parametrize("missing", [None, np.nan])
    def test_missing_code_is_blank(self, short_patch, missing):
        """A trace without a code has a blank one, as in ObsPy."""
        pytest.importorskip("obspy")
        patch = short_patch.select(distance=(0, 2), samples=True)
        codes = np.array(["AAA", missing], dtype=object)
        patch = patch.update_attrs(station="ZZZ")
        out = patch.update_coords(station=("distance", codes)).io.to_obspy()
        assert [x.stats.station for x in out] == ["AAA", ""]


class TestRemoteCacheConcurrency:
    """The remote cache serializes per resource, not globally."""

    @pytest.fixture(autouse=True)
    def isolated_cache(self, tmp_path, permanent_config):
        """
        Give each test its own cache directory.

        Uses the permanent config: worker threads start with a fresh
        context, so a scoped config_context override would not reach them.
        """
        with permanent_config(
            remote_cache_dir=tmp_path / "remote_cache", warn_on_remote_cache=False
        ):
            clear_remote_file_cache()
            yield
            clear_remote_file_cache()

    def _memory_file(self, name: str) -> UPath:
        """Write a small file into the in-memory filesystem."""
        path = UPath(f"memory://dascore/concurrent/{name}")
        with path.open("wb") as fi:
            fi.write(b"dascore" * 64)
        return path

    @pytest.mark.concurrency
    def test_racing_callers_download_once(self, monkeypatch, run_in_threads):
        """
        Callers wanting one resource agree on the path and download it once.

        A performance guard that keeps its spy: racing downloads publish the
        same file, only slower, so the count of downloads is its only
        witness.
        """
        resource = self._memory_file("shared.bin")
        downloads = []
        original = remote_io._download_remote_file

        def _counted(path, local_path):
            downloads.append(local_path)
            return original(path, local_path)

        monkeypatch.setattr(remote_io, "_download_remote_file", _counted)
        results = run_in_threads(lambda _: ensure_local_file(resource))
        assert len({str(x) for x in results}) == 1
        assert len(downloads) == 1
        assert results[0].exists()

    @pytest.mark.concurrency
    def test_distinct_resources_are_not_serialized(self, monkeypatch, run_in_threads):
        """Unrelated downloads run at once; one global lock would time out here."""
        resources = [self._memory_file(f"file_{i}.bin") for i in range(4)]
        barrier = threading.Barrier(len(resources), timeout=30)
        original = remote_io._download_remote_file

        def _synchronized(path, local_path):
            # Every download has to be in flight together to get past this.
            barrier.wait()
            return original(path, local_path)

        monkeypatch.setattr(remote_io, "_download_remote_file", _synchronized)
        results = run_in_threads(lambda index: ensure_local_file(resources[index]))
        assert all(x is not None and x.exists() for x in results)

    def test_failed_download_is_retried(self, monkeypatch):
        """
        A failed download publishes nothing, so the next caller retries and
        gets the whole file rather than what the failure left behind.
        """
        resource = self._memory_file("flaky.bin")
        failed = False
        original = remote_io._download_remote_file

        def _fail_once(path, local_path):
            """The first download leaves part of the file, then fails."""
            nonlocal failed
            if failed:
                return original(path, local_path)
            failed = True
            local_path.parent.mkdir(parents=True, exist_ok=True)
            local_path.write_bytes(b"partial")
            raise OSError("download failed")

        monkeypatch.setattr(remote_io, "_download_remote_file", _fail_once)
        with pytest.raises(OSError, match="download failed"):
            ensure_local_file(resource)
        assert ensure_local_file(resource).read_bytes() == resource.read_bytes()

    def test_unregistered_remote_id_is_coerced(self):
        """An id missing from the resource cache is rebuilt from the id itself."""
        resource = self._memory_file("unregistered.bin")
        remote_io._REMOTE_RESOURCE_CACHE.clear()
        cache_root = remote_io._normalize_cache_root(remote_io.get_remote_cache_path())
        local_path = remote_io._materialize_remote_file(str(resource), cache_root)
        assert local_path.exists()

    def test_reinit_drops_download_locks(self):
        """The fork hook drops locks a dead thread may have been holding."""
        resource = self._memory_file("forked.bin")
        ensure_local_file(resource)
        assert remote_io._REMOTE_KEY_LOCKS
        old_locks = remote_io._REMOTE_KEY_LOCKS
        remote_io._reinit_remote_cache_locks()
        assert not remote_io._REMOTE_KEY_LOCKS
        assert remote_io._REMOTE_KEY_LOCKS is not old_locks


class TestIOResourceManagerConcurrency:
    """One manager hands every caller the same handle per type."""

    @pytest.mark.concurrency
    def test_racing_callers_share_one_handle(self, tmp_path, run_in_threads):
        """get_resource opens each required type exactly once."""
        path = tmp_path / "concurrent_resource.bin"
        path.write_bytes(b"dascore")
        with IOResourceManager(path) as man:
            handles = run_in_threads(lambda _: man.get_resource(BinaryReader))
            assert len({id(x) for x in handles}) == 1
            assert not handles[0].closed
        assert handles[0].closed

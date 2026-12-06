"""
Provisional contracts for another package's DASCore implementations.

This tier may change in a minor release; each change is listed in the release
notes. It also covers `dascore.testing`, imported separately because it needs
pytest. See [Interfaces](`dascore/docs/notes/interfaces.qmd`) for the contract.
"""

from dascore.backends import (
    ArrayBackend,
    LazyBackend,
    NumpyBackend,
    get_backend,
    read_backend,
    reading_onto,
    spool_backend,
)
from dascore.core.coords import Blank, Grid, Labels
from dascore.core.interfaces import (
    BaseCoord,
    BaseCoordManager,
    BaseLazyArray,
    BaseNumericCoord,
    BaseSpool,
    BaseStringCoord,
)
from dascore.core.processor import register_kernel
from dascore.core.provider import Provider, Readers, reading_with
from dascore.core.source import ArraySource
from dascore.models.registry import resolve_tagged_model
from dascore.utils._chunk_plan import ChunkPlan
from dascore.utils.identity import (
    derive,
    merge_operation,
    operation_context,
    operation_id,
    stamp,
    window_data_id,
)

__all__ = [
    "ArrayBackend",
    "ArraySource",
    "BaseCoord",
    "BaseCoordManager",
    "BaseLazyArray",
    "BaseNumericCoord",
    "BaseSpool",
    "BaseStringCoord",
    "Blank",
    "ChunkPlan",
    "Grid",
    "Labels",
    "LazyBackend",
    "NumpyBackend",
    "Provider",
    "Readers",
    "derive",
    "get_backend",
    "merge_operation",
    "operation_context",
    "operation_id",
    "read_backend",
    "reading_onto",
    "reading_with",
    "register_kernel",
    "resolve_tagged_model",
    "spool_backend",
    "stamp",
    "window_data_id",
]

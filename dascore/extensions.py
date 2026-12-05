"""
Provisional contracts for another package's DASCore implementations.

This tier may change in a minor release; each change is listed in the release
notes. It also covers `dascore.testing`, imported separately because it needs
pytest. See [Interfaces](`dascore/docs/notes/interfaces.qmd`) for the contract.
"""

from dascore.backends import ArrayBackend, get_backend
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
from dascore.utils.chunk_plan import ChunkPlan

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
    "Provider",
    "Readers",
    "get_backend",
    "reading_with",
    "register_kernel",
]

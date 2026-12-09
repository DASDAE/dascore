"""
Provisional contracts for another package's DASCore implementations.

This tier may change in a minor release; each change is listed in the release
notes. It also covers `dascore.testing`, imported separately because it needs
pytest. See [Interfaces](`dascore/docs/notes/interfaces.qmd`) for the contract.
"""

from dascore._lazy.array import LazyArray, lazy_array
from dascore._lazy.execute import Step
from dascore._lazy.recipe import Recipe
from dascore.backends import (
    ArrayBackend,
    LazyBackend,
    NumpyBackend,
    get_backend,
    read_backend,
    reading_onto,
    spool_backend,
)
from dascore.core.coords import (
    Blank,
    CoordString,
    CoordSummary,
    Grid,
    Labels,
    NumericCoord,
)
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
from dascore.utils.chunk import ChunkPlan
from dascore.utils.gaps import GapTolerance, RunRecord
from dascore.utils.identity import (
    derive,
    merge_operation,
    operation_context,
    operation_id,
    stamp,
    window_data_id,
)
from dascore.utils.pd import (
    drop_selector_names,
    requested_selector_names,
    resolve_selector_namespaces,
    selector_spec_names,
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
    "CoordString",
    "CoordSummary",
    "GapTolerance",
    "Grid",
    "Labels",
    "LazyArray",
    "LazyBackend",
    "NumericCoord",
    "NumpyBackend",
    "Provider",
    "Readers",
    "Recipe",
    "RunRecord",
    "Step",
    "derive",
    "drop_selector_names",
    "get_backend",
    "lazy_array",
    "merge_operation",
    "operation_context",
    "operation_id",
    "read_backend",
    "reading_onto",
    "reading_with",
    "register_kernel",
    "requested_selector_names",
    "resolve_selector_namespaces",
    "resolve_tagged_model",
    "selector_spec_names",
    "spool_backend",
    "stamp",
    "window_data_id",
]

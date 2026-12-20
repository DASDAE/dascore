"""
PatchCatalog: one metadata engine for every spool type.

The catalog owns the index tables (through a backend) and the composed
selection state; a resolver turns flat-relation rows into patches
(from files via dc.read, or from a live registry for in-memory spools);
a syncer (the directory indexer) keeps directory-backed catalogs in step
with the filesystem. See the spool index design doc and discussion #648.

Laziness contract: creating a catalog from patches does no metadata work
until the first metadata operation (select/len/iteration), because
backend bootstrap costs ~10s of ms while holding a patch list is free.
Selection composes Query predicates without running SQL; realization
(len, to_df, iteration) runs exactly one query per view.
"""

from __future__ import annotations

import abc
import json
import operator
import os
import re
import sys
import warnings
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

import dascore as dc
from dascore.backends import (
    LazyBackend,
    NumpyBackend,
    read_backend,
    reading_onto,
    spool_backend,
)
from dascore.compat import UPath
from dascore.config import config_context, get_config
from dascore.constants import (
    _DASCORE_DIR,
    PROGRESS_LEVELS,
    SOURCE_ATTRS,
    WARN_LEVELS,
    ExecutorType,
    namespace_select_type,
)
from dascore.core.summary import normalize_source_patch_key
from dascore.exceptions import (
    InvalidFiberIOError,
    InvalidIndexError,
    MissingPatchError,
    ParameterError,
)
from dascore.io._index.backend import _LINEAGE_ATTRS, get_backend
from dascore.io._index.indexer import DBDirectoryIndexer, scan_unit_stats, snap_text
from dascore.io._index.ingest import SourceRecord, patch_record, summaries_to_records
from dascore.io._index.query import (
    CoordExists,
    InvalidSpoolQueryError,
    Query,
    UndecidedLabels,
    resolve_query,
)
from dascore.io._index.schema import SPOOL_LATE_RENAMES
from dascore.io.core import FiberIO, _resolve_read_spool, _resolve_snap
from dascore.utils._text_labels import (
    LabelCuts,
    as_labels,
    label_cuts,
    split_labels,
    with_label_cuts,
)
from dascore.utils.identity import (
    _PathAttrs,
    _snap_names,
    hive_data_id,
    operation_context,
)
from dascore.utils.misc import (
    _canonical_range,
    express_range_for_coord,
    is_range,
)
from dascore.utils.paths import coerce_to_local_path, is_local_path, is_memory_uri
from dascore.utils.pd import _is_number
from dascore.utils.time import to_float, to_int, to_timedelta64
from dascore.warnings import DASCoreWarning

if TYPE_CHECKING:
    from dascore.core.coords import BaseCoord

# Directory archives present in per-patch time order (source ordinals
# alone cannot interleave multi-patch files); ordinal and patch row stay
# the deterministic tiebreak inside the ORDER BY.
_DIRECTORY_ORDER = ("coord", "time", True)


def _as_durations(value: tuple) -> tuple:
    """
    A range on durations: numbers and text in seconds, time quantities too.

    A range of numbers alone stays one, which the query reads in seconds on
    durations (`_numbers_on_times`), so a number past what nanoseconds hold
    raises only at load, as `Patch.select` does.
    """
    if all(x is None or _is_number(x) for x in value):
        return value
    out = []
    for bound in value:
        if hasattr(bound, "units"):
            bound = to_timedelta64(to_float(bound)) if bound.check("[time]") else bound
        elif isinstance(bound, str) or np.asarray(bound).dtype.kind in "iuf":
            bound = to_timedelta64(bound)
        out.append(bound)
    return tuple(out)


def _canonical_coord_selectors(backend, coords: dict) -> tuple[dict, dict]:
    """
    Split coordinate selectors into query-side and residual-side forms.

    The query side keeps the *original* values: the SQL builder coerces
    quantities itself and needs their units to constrain candidacy to
    dimensionally compatible coordinate definitions (a metre query must
    exclude — or raise on — a seconds coordinate, never trim it).

    A bare numeric range means each coordinate's native units, so it is
    its own residual: `Patch.select` reads it natively at load, exactly
    matching the index candidacy. A range with any unit-bearing bound
    becomes a `_CanonicalRange` (canonical SI magnitude and base unit
    per bound, bare bounds staying raw) so each patch decides its own
    representation at load time, which keeps mixed unitful/unitless
    populations correct.

    Selectors on non-numeric coordinates (time ranges, string ranges)
    pass through unchanged, except on a coordinate held only as durations,
    where numbers, text and time quantities become durations as
    `Patch.select` reads them.
    """
    meta = backend._coord_rows(coords)
    numeric = {x for x in coords if "num" in meta.named(x)["value_kind"]}
    query_coords, residual_coords = {}, {}
    for name, value in coords.items():
        kinds = zip(*(meta.named(name)[x] for x in ("value_kind", "is_relative")))
        durations = [x == "time" and bool(y) for x, y in kinds]
        if is_range(value) and durations and all(durations):
            value = _as_durations(value)
        canonical = _canonical_range(value) if name in numeric else None
        query_coords[name] = value
        residual_coords[name] = value if canonical is None else canonical
    return query_coords, residual_coords


def _reject_string_coords(backend, coords: dict) -> None:
    """Refuse a relative selection a string coordinate cannot answer.

    `Patch.select` has no offset arithmetic for strings, so such a view
    could only raise at load. The index records each definition's kind,
    and a name spelled as a string everywhere can be answered now.
    """
    meta = backend._coord_rows(coords)
    for name in coords:
        kinds = set(meta.named(name)["value_kind"])
        if kinds and kinds <= {"str"}:
            msg = f"String coordinate {name!r} does not support relative selection."
            raise InvalidSpoolQueryError(msg)


def _row_source_patch_key(row: Mapping) -> str:
    """Return the row's source_patch_key as a normalized string."""
    return normalize_source_patch_key(row.get("source_patch_key"))


def _row_path_attrs(row: Mapping) -> _PathAttrs | None:
    """Return what the folders above a row's file state, if they state any."""
    stated = row.get("_path_attrs")
    return _PathAttrs(stated) if isinstance(stated, str) and stated else None


def _state_path_attrs(patch: dc.Patch, path_attrs: _PathAttrs) -> dc.Patch:
    """Return a patch as the folders above its file restate it."""
    stated = json.loads(path_attrs.stated)
    if path_attrs.named:
        with operation_context():  # the read gave it the id this makes
            return patch.update_attrs(**stated)
    # The read gave no id: it keeps none, or the reader reads for itself.
    data_id = hive_data_id(patch.attrs.data_id, path_attrs.stated)
    return patch.update_attrs(**stated, data_id=data_id)


def apply_exact_residuals(patch: dc.Patch, residuals) -> dc.Patch:
    """
    Apply a view's exact residual selections to a loaded patch.

    Shared by catalog row resolution and plan-member loading so the
    two-stage select contract has exactly one implementation.

    A bound pushed into the reader leaves its `select` here nothing to
    do, and nothing to record: the reader already gave the loaded patch
    the id of the window it read.
    """
    for coords, samples, relative in residuals:
        coord_map = patch.coords.coord_map
        usable = {
            k: express_range_for_coord(v, coord_map[k])
            for k, v in coords.items()
            if k in coord_map
        }
        if usable:
            called = dict(usable)
            if samples:
                called["samples"] = True
            if relative:
                called["relative"] = True
            patch = patch.select(**called)
    return patch


def read_what_is_kept(
    make: Callable[[], dc.Patch], unchanged: Callable[[], bool]
) -> dc.Patch:
    """
    Return the patch ``make`` cuts from a larger one, reading only the cut.

    The larger patch is put together unread, so its labels, attrs and ids
    are those it has when read whole, and the cut takes its own from them.
    What cannot wait for the cut (samples a step computes on) is read as
    ``make`` asks for it, so ``make`` must load only what files hold.

    This describes a file and reads it apart, and one replaced in between can
    give its samples under the labels of the old one. So what was read is
    returned only if all files are ``unchanged`` afterwards.
    """
    backend = spool_backend()
    if read_backend() is not None or not isinstance(backend, NumpyBackend | None):
        # Unread already, or of a library whose conversions are asked about.
        return make()
    lazy = LazyBackend(compute=backend or NumpyBackend())
    try:
        with reading_onto(lazy), config_context(numpy_fallback="ignore"):
            patch = make()
        # Unlike `Patch.load`, this keeps where the samples are stored.
        patch = patch._with_backend(lazy.compute)
    except (InvalidFiberIOError, ParameterError):
        # A file does not hold the array its index row describes, which
        # reading its members as patches finds out, or says.
        return make()
    except Exception:
        if unchanged():
            raise
        return make()
    return patch._with_backend(backend) if unchanged() else make()


class PatchResolver(abc.ABC):
    """Turn one flat-relation row into a Patch."""

    @abc.abstractmethod
    def resolve(self, row: Mapping, **trim) -> dc.Patch:
        """
        Return the patch for a row.

        Trim kwargs are hints (a slice of the plan, not the query):
        implementations may use them to read less, but exact trimming is
        re-applied above, so ignoring them is slower, never wrong.
        """

    def live_entries(self) -> dict[str, dc.Patch]:
        """
        Return the live patches this resolver serves (path -> patch).

        This is the registry itself, not a copy: dropping an entry from it
        is how a removed source's live patch stops being served.
        """
        return {}


class LiveResolver(PatchResolver):
    """
    Serve patches from an in-memory registry.

    The registry *is* the store for live catalogs: a dict from each
    patch's synthetic path (`memorypatch://<instance_id>`) to the patch
    itself. Dict construction deduplicates identical patch instances
    (set semantics by lineage), and merging catalogs unions the dicts.
    """

    def __init__(self, patches: Sequence[dc.Patch] = ()):
        self._registry: dict[str, dc.Patch] = _live_entries(patches)

    def live_entries(self) -> dict[str, dc.Patch]:
        """Return the live patch registry."""
        return self._registry

    def resolve(self, row: Mapping, **trim) -> dc.Patch:
        """Look the patch up; live patches ignore trim hints."""
        path = str(row["source_path"])
        try:
            return self._registry[path]
        except KeyError:
            msg = (
                f"The in-memory patch for {path} is not available in this "
                "session (e.g. the row came from a reopened index). "
                "In-memory patches only persist by writing them to files."
            )
            raise MissingPatchError(msg) from None


def resolve_against_root(
    path: str | Path, root: Path | UPath | None
) -> str | Path | UPath:
    """
    Resolve a stored source path against a catalog root.

    Relative paths resolve against the root; URIs and absolute paths
    pass through untouched. This is the one rule for turning a stored
    spelling into one a reader can open. `os.path.isabs` rather than
    `Path.is_absolute`: it answers the same question per platform
    without building a path object for every row of an index.
    """
    text = str(path)
    if root is None or "://" in text or os.path.isabs(text):
        return path
    return root / path


def resolve_texts_against_root(paths: pd.Series, root: Path) -> list[str]:
    """
    Apply `resolve_against_root` to a column of paths under a local root.

    The index stores relative paths in POSIX form, which join the root as
    text just as pathlib prints the joined path, so a whole index resolves
    without a path object per row; "." (a source that is the root itself)
    is the root. Other platforms join through pathlib.
    """
    if os.sep != "/":
        return [str(resolve_against_root(x, root)) for x in paths]
    base = str(root)
    prefix = "" if base == "." else base if base.endswith("/") else f"{base}/"
    texts = (str(x) for x in paths)
    return [
        x if "://" in x or x.startswith("/") else base if x == "." else prefix + x
        for x in texts
    ]


def _patch_path(patch: dc.Patch) -> str:
    """Return the synthetic source path identifying a live patch."""
    return f"memorypatch://{patch._instance_id}"


def _live_entries(patches: Sequence[dc.Patch]) -> dict[str, dc.Patch]:
    """
    Key live patches by identity, holes and all.

    A patch with holes is one entry, as it is one row; the index states
    its runs, so reports and plans see the holes inside it.
    """
    return {_patch_path(x): x for x in patches}


class FileResolver(PatchResolver):
    """Load patches through dc.read; remoteness is the path layer's job."""

    def __init__(
        self,
        root: Path | UPath | str | None = None,
        upaths: Mapping | None = None,
        snaps: Mapping | None = None,
        snap=None,
        max_shift: float | None = None,
    ):
        # A UPath root is kept as given: relative rows then resolve against
        # a remote root, with its storage options (e.g. auth headers).
        self._root = root if root is None or isinstance(root, UPath) else Path(root)
        # Rows hold path strings; a remote path's storage options live only
        # on the UPath it was given as, so that is kept to reopen it.
        self._upaths = dict(upaths or {})
        # Likewise the snap a source was scanned under, which its reads use,
        # by path, or for every source (a directory's); and the max_shift
        # its readers judged grids by.
        self._snaps = dict(snaps or {})
        self._snap = snap
        self._shifts: dict[str, float] = {}
        shift = get_config().max_shift if max_shift is None else max_shift
        self._max_shift = shift

    def decode(self, path: str):
        """The snap and max_shift a source was scanned under, which reads repeat."""
        return self._snaps.get(path, self._snap), self._shifts.get(
            path, self._max_shift
        )

    def hold_decodes(self, decodes: Mapping) -> None:
        """
        Read these sources under these decodes, refusing one held otherwise.

        Rows of one source decoded two ways cannot share a resolver, which
        reads each path one way.
        """
        for path, (snap, shift) in decodes.items():
            held_snap = self._snaps.setdefault(path, snap)
            held_shift = self._shifts.setdefault(path, shift)
            snaps = (held_snap, snap)
            if _snap_names(held_snap) != _snap_names(snap) or held_shift != shift:
                msg = (
                    f"Spools reading {path} under different snap options "
                    f"({snaps[0]!r} and {snaps[1]!r}, max_shift {held_shift} and "
                    f"{shift}) cannot be combined; open the file once."
                )
                raise ParameterError(msg)

    def _read(self, path, row: Mapping, trim: dict, source_patch_key, path_attrs=None):
        """
        Read one row's patch through dc.read.

        The recorded format/version are forwarded so dc.read skips format
        probing; it reads the file exactly once (an earlier fast path that
        called the reader directly re-read the file whenever the reader
        returned patches lazily).
        """
        id_kwargs = {"source_patch_key": source_patch_key} if source_patch_key else {}
        kwargs = {"path": path}
        if row.get("source_format"):
            kwargs["file_format"] = row["source_format"]
        if row.get("source_version"):
            kwargs["file_version"] = row["source_version"]
        snap, shift = self.decode(str(row.get("source_path")))
        if snap is not None:
            kwargs["snap"] = snap
        if path_attrs is not None:
            kwargs["_path_attrs"] = path_attrs
        with config_context(max_shift=shift):
            return dc.read(**kwargs, **id_kwargs, **trim)

    def resolve_path(self, path: str | Path) -> str | Path | UPath:
        """Resolve a row's source path against the catalog root."""
        if upath := self._upaths.get(str(path)):
            return upath
        return resolve_against_root(path, self._root)

    def resolve(self, row: Mapping, **trim) -> dc.Patch:
        """Read the patch, passing range trims down as read hints."""
        path = self.resolve_path(row["source_path"])
        source_patch_key = _row_source_patch_key(row)
        if source_patch_key.isdigit():
            # Positional (synthesized) ids index the full source read; a
            # trimmed read would shift or drop patches and bind the wrong
            # one, so these rows read the whole source.
            trim = {}
        path_attrs = _row_path_attrs(row)
        spool = self._read(path, row, trim, source_patch_key, path_attrs)
        patch = _resolve_read_spool(spool, source_patch_key)
        # Hive-style path attrs override what the file recorded (renaming
        # a path is the user's way of correcting metadata), so loaded
        # patches agree with the index contents.
        if path_attrs is not None:
            patch = _state_path_attrs(patch, path_attrs)
        return patch


class CompositeResolver(PatchResolver):
    """
    Route rows to a live registry, a plan, or the filesystem by scheme.

    Union catalogs mix file-backed rows (absolute paths), in-memory rows
    (memorypatch:// paths), and plan-output rows (plan://token/... paths);
    this resolver dispatches accordingly.
    """

    def __init__(self):
        self.live = LiveResolver()
        self.file = FileResolver(root=None)
        # plan://<token>/ prefix -> the PlanResolver that owns it
        self.plans: dict[str, PatchResolver] = {}

    def live_entries(self) -> dict[str, dc.Patch]:
        """Return the merged live patch registry."""
        return self.live._registry

    def plan_entries(self) -> Mapping[str, PatchResolver]:
        """Return the plan-prefix routing table."""
        return self.plans

    def absorb_upaths(self, resolver: PatchResolver):
        """Keep the paths, and decodes, another resolver reopens sources by."""
        file = getattr(resolver, "file", resolver)
        self.file._upaths.update(getattr(file, "_upaths", {}))
        if isinstance(file, FileResolver):
            self.file.hold_decodes({x: file.decode(x) for x in file._snaps})

    def absorb(self, resolver: PatchResolver, paths=None) -> None:
        """
        Take over another resolver's live and plan entries.

        ``paths`` restricts absorption to the given synthetic paths
        (the entries a transfer actually references); None takes all.
        """
        entries = resolver.live_entries()
        if paths is not None:
            entries = {k: v for k, v in entries.items() if k in paths}
        self.live._registry.update(entries)
        self.absorb_upaths(resolver)
        plans = getattr(resolver, "plan_entries", dict)()
        if paths is not None:
            plans = {
                prefix: plan
                for prefix, plan in plans.items()
                if any(str(p).startswith(prefix) for p in paths)
            }
        self.plans.update(plans)

    def resolve(self, row: Mapping, **trim) -> dc.Patch:
        """Dispatch by scheme: live registry, plan, or file reader."""
        path = str(row.get("source_path", ""))
        if is_memory_uri(path):
            return self.live.resolve(row, **trim)
        for prefix, plan in self.plans.items():
            if path.startswith(prefix):
                return plan.resolve(row, **trim)
        return self.file.resolve(row, **trim)


def _live_records(registry: Mapping[str, dc.Patch]):
    """Build source records for live patches keyed by their identity."""
    records = []
    for path, patch in registry.items():
        # patch.summary is a cached_property: reuse ids and
        # summaries the patch already computed instead of rebuilding.
        record = patch_record(patch.summary)
        records.append(
            SourceRecord(
                source_path=path,
                source_format="memory",
                format_version="",
                patches=(record,),
            )
        )
    return records


def directory_decodes(resolver, sources) -> dict:
    """
    The decode each source a directory resolver reads is read under, by path.

    ``sources`` are ``(path, format, version)``; its one snap is spelled per
    source as the format's names, so a file spool of one can be compared.
    """
    if not isinstance(resolver, FileResolver) or resolver._root is None:
        return {}
    out, by_format = {}, {}
    for path, file_format, version in sources:
        # a format's decode is the same for every one of its sources
        if (decode := by_format.get((file_format, version))) is None:
            io = FiberIO.manager.get_fiberio(format=file_format, version=version)
            decode = (_resolve_snap(io, resolver._snap), resolver._max_shift)
            by_format[(file_format, version)] = decode
        out[str(path)] = decode
    return out


def _absolutize_record(record, root, upaths: dict):
    """
    Return a source record whose relative path is resolved against root.

    A path under a remote root becomes a URL; `upaths` records the UPath
    which reopens it with the root's storage options.
    """
    path = record.source_path
    if "://" in path or Path(path).is_absolute():
        return record
    if isinstance(root, UPath) and not is_local_path(root):
        upath = root / path
        upaths[str(upath)] = upath
        return replace(record, source_path=str(upath))
    # POSIX, as the index stores paths, so one file's rows and decodes match
    resolved = (Path(root) / (path if path != "." else "")).as_posix()
    return replace(record, source_path=resolved)


def _membership_resolver(
    resolver: PatchResolver, keep: dict, paths=()
) -> PatchResolver:
    """
    Return a copy of resolver whose live registry holds only `keep`.

    ``paths`` are the synthetic paths the view's rows reference: plan
    routes serving any of them must survive the restriction or mixed
    planned/live views lose their plan-backed rows on serialization.
    """
    if isinstance(resolver, LiveResolver):
        out = LiveResolver()
        out._registry = dict(keep)
        return out
    out = CompositeResolver()
    out.live._registry = dict(keep)
    out.absorb_upaths(resolver)
    plans = getattr(resolver, "plan_entries", dict)()
    out.plans = {
        prefix: plan
        for prefix, plan in plans.items()
        if any(str(p).startswith(prefix) for p in paths)
    }
    return out


def _merge_source_records(existing, new):
    """
    Merge two partial records for the same source.

    Union members export only their selected patches, so two members can
    hold disjoint (or overlapping) slices of one multi-patch file. Two
    records which measured the same source alike describe one revision of
    it, so their patch lists union by source_patch_key: a patch keeps its
    first-occurrence position, a duplicate identity takes the last
    occurrence's metadata (dict-merge semantics, matching the ordering
    contract). Two records which measured it differently describe two
    revisions, and the later one replaces the earlier whole -- rows and
    stats together, since a row of one revision beside the stats of
    another says a file is what it is not. Records of two revisions
    which measured alike cannot arise: the measurement is what makes a
    revision one.
    """
    if existing is None:
        return new
    if (existing.mtime_ns, existing.size_bytes) != (new.mtime_ns, new.size_bytes):
        return new
    patches = {p.source_patch_key: p for p in existing.patches}
    patches.update({p.source_patch_key: p for p in new.patches})
    return replace(new, patches=tuple(patches.values()))


@dataclass
class _CatalogRevision:
    """Shared mutation revision, and its lock, for live catalog views."""

    value: int = 0
    # A root and all its views share this; it guards the revision counter
    # and every cache keyed on it.
    lock: RLock = field(default_factory=RLock, repr=False, compare=False)
    # the sources read for their labels, which the views share
    files: dict = field(default_factory=dict, repr=False, compare=False)

    def __getstate__(self) -> dict:
        """Pickle the revision without its process-local lock."""
        return {"value": self.value}

    def __setstate__(self, state: dict) -> None:
        """Restore the revision with a fresh process-local lock."""
        self.value = state["value"]
        self.lock, self.files = RLock(), {}


@dataclass
class _RevisionCache:
    """
    A value cached against the catalog revision which produced it.

    Reads and writes happen under the revision lock; a value built at an
    older revision is simply not returned.
    """

    value: Any = None
    revision: int = -1

    def get(self, revision: int):
        """Return the cached value, or None when empty or stale."""
        return self.value if self.revision == revision else None

    def set(self, value, revision: int):
        """Store (and return) a value built at the given revision."""
        self.value, self.revision = value, revision
        return value

    def clear(self) -> None:
        """Drop the cached value."""
        self.value, self.revision = None, -1


class _Keep:
    """Sentinel: _view keeps the current order/ids spec unless told otherwise.

    A dedicated class rather than a bare object so that testing against it
    narrows the parameter to the spec type it otherwise holds.
    """


_KEEP = _Keep()


def _rides_the_envelopes(value) -> bool:
    """True when a coord selector is one `adjust_segments` folds in."""
    # A unit-bearing range arrives as a `_CanonicalRange`, which
    # `_adjust_unit_segments` folds in per row unit.
    return getattr(value, "magnitudes", None) is not None or is_range(value)


def _residual_cuts_unmarked_rows(residuals) -> bool:
    """
    True when a residual selection can trim a row nothing marks trimmed.

    Absolute and relative ranges are projected onto the presented
    envelopes, so `_modified` already names every row they cut or cannot
    project. Sample indices do not mark their trims, and a
    selector which is not a range never reached `adjust_segments`;
    either trims at load with the row still claiming to be whole.
    """
    return any(
        samples or not all(_rides_the_envelopes(x) for x in coords.values())
        for coords, samples, _ in residuals
    )


# What a row states about the whole of its source patch, which a trim
# leaves untrue. `origin_id` is deliberately not here; see below.
_FORGOTTEN_ON_TRIM = ("_data_size", "data_id")


def _forget_what_a_trim_invalidates(df: pd.DataFrame, residuals=()) -> pd.DataFrame:
    """
    Blank what a trimmed row states about the whole of its source.

    A trimmed row describes fewer samples than its source patch holds,
    and how many is known only once the trim is applied, so it states no
    size rather than the source's. `data_id` goes the same way: the
    loaded patch names the window it read, and the row's id names the
    whole patch. Attribute queries still match the whole patch's id;
    clearing this presented value does not change SQL candidacy.

    `origin_id` stays. A trim does not change which stored data this came
    from, so the stored id is still the loaded patch's and selecting on it
    still finds the row -- the two ids parting company here is what having
    two of them is for.

    A row a selection leaves whole keeps both: only what a selection
    actually cuts loses what the cut invalidates.
    """
    present = [x for x in _FORGOTTEN_ON_TRIM if x in df.columns]
    if not present:
        return df
    if _residual_cuts_unmarked_rows(residuals):
        trimmed = np.ones(len(df), dtype=bool)
    elif "_modified" in df.columns:
        trimmed = df["_modified"].to_numpy(dtype=bool)
    else:
        return df
    if not trimmed.any():
        return df
    forgotten = {name: df[name].where(~trimmed) for name in present}
    if "_data_size" in forgotten:
        # nullable rather than float: a sample count is a count, and the
        # column is compared and presented as one.
        forgotten["_data_size"] = df["_data_size"].astype("Int64").where(~trimmed)
    return df.assign(**forgotten)


def _without_unstated_attrs(df: pd.DataFrame, backend) -> pd.DataFrame:
    """
    Drop the attr columns none of the rows state ("" or null).

    The index of the patches the rows load would hold no such attr. The
    envelope columns of a coordinate the query pivoted (marked by its
    private `_{name}_dims`) keep a name an attr shares, and the ids every
    patch carries keep theirs where the index forgot them.
    """
    pivoted = [
        x[1 : -len("_dims")]
        for x in map(str, df.columns)
        if x.startswith("_") and x.endswith("_dims")
    ]
    shadowed = {f"{x}_{y}" for x in pivoted for y in ("min", "max", "step", "units")}
    names = df.columns.intersection(
        list(backend.attr_names() - shadowed - set(_LINEAGE_ATTRS))
    )
    unstated = [x for x in names if not (df[x].notna() & (df[x] != "")).any()]
    return df.drop(columns=unstated)


def _coord_from_envelope(envelope, name: str, units=None) -> BaseCoord | None:
    """
    The coordinate a stashed envelope describes, or None if it cannot.

    An envelope which states no step describes samples the index does
    not hold, so nothing can be replayed on it and its bounds are not
    sent to the reader. A numeric one is rebuilt at the precision the
    coordinate was stored in: the frame widens a float32 coordinate to
    float64, and a bound lands on its first sample in one and not the
    other.
    """
    if not isinstance(envelope, Mapping):
        return None
    # function-level: patch_assembly imports the index package
    from dascore.utils.patch_assembly import coord_from_row  # noqa: PLC0415

    units = units if isinstance(units, str) and units else None
    return coord_from_row(envelope, name, units)


def _extremes_coord(envelope, units=None) -> object | None:
    """
    A coordinate of just the two values an envelope names.

    An uneven coordinate's samples are not in the index, but its
    smallest and largest are, and one selection cuts it exactly when it
    excludes one of them. Selecting on those two answers that question
    with the coordinate's own code. It answers only one, though: what
    the first selection left is a sample this cannot name, so a
    coordinate selected twice is left to the patch.
    """
    if not isinstance(envelope, Mapping):
        return None
    values = []
    for key in ("min", "max"):
        value = next(v for k, v in envelope.items() if k.endswith(f"_{key}"))
        if value is None or (np.ndim(value) == 0 and pd.isnull(value)):
            return None
        if isinstance(value, pd.Timestamp):
            value = value.to_datetime64()
        elif isinstance(value, pd.Timedelta):
            value = value.to_timedelta64()
        values.append(value)
    low, high = values
    if low >= high:
        return None
    from dascore.core.coords import get_coord  # noqa: PLC0415

    units = units if isinstance(units, str) and units else None
    return get_coord(values=np.array(values), units=units)


def _bound_numbers(value, unit, kind: str) -> list:
    """
    A range's bounds as numbers, in ``unit`` or as epoch or duration ns.

    A quantity on a coordinate with no unit gives its SI magnitudes.
    """
    if hasattr(value, "magnitudes"):
        nameless = unit is None or pd.isna(unit)
        value = value.magnitudes if nameless else value.magnitudes_in(unit)
    if kind == "num":
        return [None if x is None else float(x) for x in value]
    convert = dc.to_datetime64 if kind == "time" else dc.to_timedelta64
    return [None if x is None else to_int(convert(x)) for x in value]


_SOURCE_SUFFIX = "_source_envelope"


def _source_column(name: str) -> str:
    """The private column holding a coordinate's untrimmed envelope."""
    return f"_{name}{_SOURCE_SUFFIX}"


def _is_reader_hintable(value) -> bool:
    """
    Whether a coordinate selector can be pushed into the reader.

    Readers take numbers in their coordinate's own units, so a bound
    converted from other units could narrow the read past what exactness
    can restore. Only a bare range, meaning native units on both sides,
    is safe to send.
    """
    return isinstance(value, tuple) and not any(
        hasattr(bound, "units") for bound in value
    )


def _hintable_names(residuals) -> set[str]:
    """
    The coordinates whose bounds may be sent to the reader.

    A sample-index, relative or unit-bearing selection anywhere in a
    chain takes its coordinate out: what it leaves behind is not
    something the envelopes state, so a later bound on the same
    coordinate cannot be judged against them either. The exception is
    a coordinate's only selection being a sample range: it counts from
    the source, so the source envelope restates it as values.
    """
    once = Counter(name for coords, _, _ in residuals for name in coords)
    out, barred = set(), set()
    for coords, samples, relative in residuals:
        for name, value in coords.items():
            if samples and once[name] == 1:
                out.add(name)
            elif samples or relative or not _is_reader_hintable(value):
                barred.add(name)
            elif name not in barred:
                out.add(name)
    return out - barred


def _dims_of(df: pd.DataFrame, name: str) -> set[str]:
    """The dimensions a coordinate lies along in any row."""
    stated = df.get(f"_{name}_dims", pd.Series(dtype=object)).dropna().unique()
    return {x for dims in stated for x in dims.split(",")}


def _countable_residuals(df: pd.DataFrame, residuals) -> tuple[tuple, set[str]]:
    """
    The ranges whose ends the rows can tell, and the coordinates with others.

    Positions and relative bounds count from what an earlier selection by
    label left along the dimension, which only the patch can say.
    """
    cut, uncounted, out = set(), set(), []
    for residual in residuals:
        by_label, ranges = split_labels((residual,))
        for coords, samples, relative in ranges:
            if samples or relative:
                lost = {x for x in coords if cut & _dims_of(df, x)}
                uncounted |= lost
                coords = {x: y for x, y in coords.items() if x not in lost}
            if coords:
                out.append((coords, samples, relative))
        for name in (x for coords, _, _ in by_label for x in coords):
            cut |= _dims_of(df, name)
    return tuple(out), uncounted


def _source_envelopes(df: pd.DataFrame, residuals) -> dict[str, pd.Series]:
    """
    Each hintable coordinate's envelope, before any selection trims it.

    A reader given a bound applies it before the patch exists, so the
    `select` which follows finds nothing to do and records nothing. What
    the reader did has to be recovered from the coordinate the row
    describes, and the envelope columns are about to be replayed onto,
    so the untrimmed values are kept aside here while they are still
    true. Relative selections keep them too, as planning's sample grid.
    """
    _, uncounted = _countable_residuals(df, residuals)
    _, residuals = split_labels(residuals)
    names = _hintable_names(residuals) | {x for c, _, r in residuals if r for x in c}
    if not (names := names - uncounted):
        return {}
    # A coordinate riding a dimension is trimmed by a selection on that
    # dimension, and the reverse; the envelopes follow that only as a
    # range holding what loads, not the samples themselves, so a view
    # naming one leaves every coordinate in it to the patch.
    named = {name for coords, _, _ in residuals for name in coords}
    if "dims" in df and any(
        named - set(str(dims).split(",")) for dims in df["dims"].unique()
    ):
        return {}
    out = {}
    for name in names:
        columns = [f"{name}_{end}" for end in ("min", "max", "step")]
        if not set(columns).issubset(df.columns):
            continue
        # what rebuilds the coordinate exactly: its grid, dtype, and the
        # units which say whether the grid still applies
        suffixes = ("_grid", "_coord_dtype", "_units", "_units_source")
        columns += [c for s in suffixes if (c := f"_{name}{s}") in df]
        envelopes = df[columns].to_dict("records")
        out[_source_column(name)] = pd.Series(envelopes, index=df.index, dtype=object)
    return out


class PatchCatalog:
    """
    Query-composable metadata catalog over the spool index tables.

    Instances are lightweight views: `select` returns a new catalog
    sharing the backend and resolver with composed predicates. Mutation
    (`add`, `update`, `remove`) is only allowed on the root view.
    """

    def __init__(
        self,
        *,
        resolver: PatchResolver,
        backend=None,
        syncer=None,
        queries: tuple[Query, ...] = (),
        residuals: tuple[tuple[dict, bool, bool], ...] = (),
        revision: _CatalogRevision | None = None,
        order: tuple | None = None,
        ids: tuple | None = None,
        default_order: tuple | None = None,
        stamps: Mapping | None = None,
        presented: Mapping | None = None,
    ):
        self._backend = backend
        # attrs an operation stamped on every row, name -> presented dtype
        self._stamps = dict(stamps or {})
        # and those only some rows state, as a union's members, presented
        # in their dtype but not stamped by plans over this catalog
        self._presented = dict(presented or {})
        self.resolver = resolver
        self._syncer = syncer
        self._queries = tuple(queries)
        self._residuals = tuple(residuals)
        self._by_label, self.range_residuals = split_labels(self._residuals)
        # presentation specs (D2): an order override ("attr"|"coord",
        # name, ascending) and/or an ordered patch-id membership
        self._order = order
        # the catalog's own presentation contract when no user order is
        # set (directory archives present in per-patch time order —
        # source ordinals alone cannot interleave multi-patch files).
        # Not view state: a root with a default order still updates.
        self._default_order = default_order
        self._ids = None if ids is None else tuple(int(x) for x in ids)
        self._revision = revision or _CatalogRevision()
        self._df_cache = _RevisionCache()
        # the relation without the last selection's riders trimmed: enough
        # to load from, and cheaper (see `_load_df`)
        self._load_cache = _RevisionCache()
        self._item_read_revision = -1
        self._live_cache = _RevisionCache()
        # whether labels cut some row (see `residuals`)
        self._cutting = _RevisionCache()
        # Source records for rebuilding an in-memory backend (set by
        # __getstate__ so pickled catalogs survive losing the connection).
        self._rebuild_records: tuple = ()

    # --- construction -------------------------------------------------

    @classmethod
    def from_patches(cls, patches: Sequence[dc.Patch] = ()) -> PatchCatalog:
        """
        Catalog over live patches. No backend work happens until the
        first metadata operation.

        The resolver's registry is the store; identical patch instances
        collapse to a single entry (set semantics by lineage).
        """
        return cls(resolver=LiveResolver(patches))

    @classmethod
    def union(cls, catalogs: Sequence[PatchCatalog]) -> PatchCatalog:
        """
        Materialize several catalogs into one in-memory catalog.

        Metadata rows are merged table-to-table (coord definitions
        deduplicate by def key); file-backed rows get absolute paths so
        members with different roots coexist, and the same source
        appearing in several members keeps a single entry (last one
        wins). For catalog views, only the selected patches transfer —
        note this respects row membership, not range trims; re-select
        on the result for exact envelopes.
        """
        resolver = CompositeResolver()
        # stamps hold only when every member states the same ones
        stamps = catalogs[0]._stamps if catalogs else {}
        stamps = stamps if all(x._stamps == stamps for x in catalogs) else {}
        # but each keeps its presented dtype unless a member states it
        # otherwise or carries it unstamped
        shown = [x._presented | x._stamps for x in catalogs]
        stated = {x: y for own in shown for x, y in own.items()}
        presented = {
            name: dtype
            for name, dtype in stated.items()
            if all(
                own.get(name) == dtype or name not in {*own, *x.attr_names()}
                for own, x in zip(shown, catalogs, strict=True)
            )
        }
        out = cls(resolver=resolver, stamps=stamps, presented=presented)
        backend = out.backend
        # Collect and merge every member's records before writing:
        # write_sources replaces at source_path grain, so
        # partial records for the same source — two members selecting
        # different patches of one multi-patch file — must merge into a
        # complete record or the later write would delete the earlier
        # member's patches. Dict insertion order keeps first-occurrence
        # position; the merge keeps last-occurrence metadata.
        merged: dict[str, SourceRecord] = {}
        for catalog in catalogs:
            # a view transfers only the rows it presents; a root transfers
            # all of them, which lets the whole table move as-is
            patch_rows = (
                catalog.to_df()["_patch_row"].tolist() if catalog.is_view else None
            )
            records = catalog.backend.export_records(patch_rows=patch_rows)
            root = getattr(catalog.resolver, "_root", None)
            if root is not None:
                upaths = resolver.file._upaths
                records = [_absolutize_record(x, root, upaths) for x in records]
            for record in records:
                path = record.source_path
                merged[path] = _merge_source_records(merged.get(path), record)
            # only the live entries this member actually transfers ride
            # along; the rest of the registry stays with its own catalog
            member_paths = {record.source_path for record in records}
            resolver.absorb(catalog.resolver, paths=member_paths)
            # a directory's sources read under its one decode
            sources = [
                (x.source_path, x.source_format, x.format_version) for x in records
            ]
            resolver.file.hold_decodes(directory_decodes(catalog.resolver, sources))
        backend.write_sources(list(merged.values()))
        out._invalidate()
        return out

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        file_format: str | None = None,
        file_version: str | None = None,
        snap=None,
    ) -> PatchCatalog:
        """
        Catalog over a single fiber file.

        The file is scanned eagerly (one row per contained patch) into an
        in-memory backend; patches load through the file resolver on
        demand, under the `snap` it was scanned with. There is no syncer —
        a changed file needs a new catalog.
        """
        # Measured the way the directory indexer measures it, so a row
        # from either carries the same promise about its source. The scan
        # is bracketed because a reading taken only afterwards can belong
        # to the file which replaced the one the rows describe; a source
        # which moved between the two, or which the filesystem will not
        # answer for, is left unmeasured, which refuses the recipe rather
        # than promising a window of it.
        source = coerce_to_local_path(path)
        mtime, size = scan_unit_stats(source)
        summaries = dc.scan(
            path,
            file_format=file_format,
            file_version=file_version,
            progress=None,
            snap=snap,
        )
        mtimes, sizes = {}, {}
        if mtime is not None and scan_unit_stats(source) == (mtime, size):
            mtimes[str(source)], sizes[str(source)] = mtime, size
        records = summaries_to_records(summaries, mtimes_ns=mtimes, sizes_bytes=sizes)
        remote = isinstance(path, UPath) and not is_local_path(path)
        upaths = {str(path): path} if remote else {}
        # the format's default named, so a union can compare two spools;
        # keyed as the rows store the path, which is POSIX
        snaps = {
            str(x.source_path).replace(os.sep, "/"): _resolve_snap(
                FiberIO.manager.get_fiberio(
                    format=x.source_format, version=x.source_version
                ),
                snap,
            )
            for x in summaries
        }
        out = cls(resolver=FileResolver(upaths=upaths, snaps=snaps))
        out.backend.write_sources(records)
        out._invalidate()
        return out

    @classmethod
    def from_directory(
        cls,
        path: str | Path | DBDirectoryIndexer,
        index_path: str | Path | None = None,
        snap=None,
    ) -> PatchCatalog:
        """Catalog over a directory of fiber files, read under `snap`."""
        syncer = (
            path
            if isinstance(path, DBDirectoryIndexer)
            else DBDirectoryIndexer(path, index_path=index_path, snap=snap)
        )
        resolver = FileResolver(
            root=syncer.path, snap=syncer.snap, max_shift=syncer.max_shift
        )
        return cls(
            backend=syncer._backend,
            resolver=resolver,
            syncer=syncer,
            default_order=_DIRECTORY_ORDER,
        )

    @classmethod
    def from_index(cls, index: Path, root: Path | UPath, snap=None) -> PatchCatalog:
        """
        Catalog over an existing index, opened read-only.

        Rows resolve against `root`, which may be remote. Nothing scans:
        an index scanned under another snap or max_shift raises rather
        than rescanning.
        """
        if not Path(index).is_file():
            raise FileNotFoundError(f"Spool index {index} does not exist")
        backend = get_backend(index, read_only=True)
        metadata = backend.get_metadata()
        if metadata["last_indexed_ns"] <= 0:
            backend.close()
            msg = f"The read-only index {index} has not completed its first update."
            raise InvalidIndexError(msg)
        stored = (metadata["snap"], metadata["max_shift"])
        decode = (snap_text(snap), get_config().max_shift)
        if stored != decode:
            backend.close()
            msg = (
                f"The read-only index {index} was scanned with snap={stored[0]} "
                f"and max_shift={stored[1]}, but was opened with snap={decode[0]} "
                f"and max_shift={decode[1]}; open it with the values it records."
            )
            raise ParameterError(msg)
        resolver = FileResolver(root=root, snap=snap, max_shift=decode[1])
        return cls(backend=backend, resolver=resolver, default_order=_DIRECTORY_ORDER)

    # --- internals ------------------------------------------------------

    @property
    def read_only(self) -> bool:
        """True for a catalog over an index opened read-only."""
        return getattr(self._backend, "read_only", False)

    @property
    def backend(self):
        """
        The index backend, bootstrapping lazily on first use.

        Every metadata operation funnels through here, so this is also
        where a brand-new directory index gets its one automatic update.
        Bootstrapping runs under the revision lock so concurrent first
        use cannot build (or ingest into) two backends.

        The one-time directory scan stays under the lock as well: it is
        what serializes the build, and there is nothing for a blocked
        reader to read until it finishes. Once done, ensure_updated is a
        flag check. A later explicit update() re-scans an index which is
        already usable, so that one runs outside the lock.
        """
        with self._revision.lock:
            if self._backend is None:
                if self._syncer is not None:
                    # Directory catalogs re-adopt the (unpickled) syncer's
                    # backend; both must keep sharing one connection.
                    self._backend = self._syncer._backend
                else:
                    self._backend = get_backend(":memory:")
                    if self._rebuild_records:
                        self._backend.write_sources(list(self._rebuild_records))
                        self._rebuild_records = ()
                    elif registry := getattr(self.resolver, "_registry", None):
                        self._backend.write_sources(_live_records(registry))
            if self._syncer is not None and self._syncer.ensure_updated():
                self._invalidate()
            return self._backend

    def __getstate__(self) -> dict:
        """
        Pickle without the live DB connection.

        In-memory backends (live and union catalogs) ride along as
        source records and are re-ingested on next use; the resolver
        registry (the store for live patches) pickles with its patches.
        Directory catalogs rebuild from their index file instead, and a
        read-only catalog's backend reopens its file.
        """
        state = dict(self.__dict__)
        reopens = self._syncer is not None or self.read_only
        state["_backend"] = self._backend if self.read_only else None
        # In-memory backends are rebuilt on the other side with FRESH
        # patch ids, so a stored id membership would bind to the wrong
        # rows. Restrict the rebuilt content to the current membership
        # instead (records/registry in presentation order, so re-ingest
        # ordinals preserve it) and drop the id spec; a catalog which
        # reopens the same database file keeps valid ids.
        rebuilt_membership = not reopens and self._ids is not None
        if rebuilt_membership:
            state["_ids"] = None
        # Live catalogs rebuild from their registry without touching the
        # connection (which may belong to another thread during pickling);
        # other in-memory catalogs (e.g. unions) capture their rows.
        needs_records = (
            self._backend is not None
            and not reopens
            and not isinstance(self.resolver, LiveResolver)
        )
        if needs_records:
            patch_rows = self._ids if rebuilt_membership else None
            state["_rebuild_records"] = tuple(
                self._backend.export_records(patch_rows=patch_rows)
            )
        # A view shares the root's resolver, but must not drag the whole
        # live registry across the wire: keep only the entries its rows
        # reference (a one-patch view of an N-patch spool serializes one
        # patch, not N — the payload Spool.map ships per task) — in
        # presentation order, so a rebuilt registry keeps the view's
        # ordering.
        resolver = self.resolver
        if self.is_view and resolver.live_entries():
            df = self.to_df()
            paths = list(dict.fromkeys(df["source_path"].astype(str)))
            entries = resolver.live_entries()
            keep = {k: entries[k] for k in paths if k in entries}
            state["resolver"] = _membership_resolver(resolver, keep, paths)
        return state

    def _view(
        self,
        queries,
        residuals,
        order: tuple | _Keep | None = _KEEP,
        ids: tuple | _Keep | None = _KEEP,
    ) -> PatchCatalog:
        out = PatchCatalog(
            backend=self.backend,
            resolver=self.resolver,
            syncer=self._syncer,
            queries=queries,
            residuals=residuals,
            revision=self._revision,
            order=self._order if isinstance(order, _Keep) else order,
            ids=self._ids if isinstance(ids, _Keep) else ids,
            default_order=self._default_order,
            stamps=self._stamps,
            presented=self._presented,
        )
        return out

    def order_by(self, attribute: str, ascending: bool = True) -> PatchCatalog:
        """
        Return a view presenting rows ordered by an attribute or coord.

        A lazy presentation spec (D2): realization adds ORDER BY with
        the ordinal contract as the deterministic tiebreak; no rows are
        copied and no relation is realized here.
        """
        name = str(attribute)
        coords, attrs = self.backend.coord_names(), self.backend.attr_names()
        if name in coords:
            spec = ("coord", name, ascending)
        elif name in attrs:
            spec = ("attr", name, ascending)
        elif name.endswith("_min") and name.removesuffix("_min") in coords:
            spec = ("coord", name.removesuffix("_min"), ascending)
        else:
            msg = (
                f"Cannot sort by {name!r}: it is neither an attribute nor a "
                f"coordinate of this spool. Attributes: {sorted(attrs)}; "
                f"coordinates: {sorted(coords)}."
            )
            raise ParameterError(msg)
        return self._view(self._queries, self._residuals, order=spec)

    @property
    def _effective_order(self) -> tuple | None:
        """The presentation order: a user order spec, else the default."""
        return self._order if self._order is not None else self._default_order

    def transfer_is_lossy(self) -> bool:
        """
        Whether a table-level transfer of this view would lose state.

        Row membership (attr predicates, windows, id arrays) survives a
        table union as-is, but residual trims and order specs live
        Python-side and would silently vanish. A catalog default order
        (directory time presentation) is lost only when ordinal-grain
        transfer would actually present rows differently — an
        interleaved multi-patch file — so ordinary archives keep
        record-grain transfer and its same-source deduplication.
        """
        if self.residuals or self._order is not None:
            return True
        if self._default_order is None:
            return False
        by_ordinal = tuple(
            self.backend.query_rows(
                list(self._queries) or None,
                order_by=None,
                patch_rows=self._ids,
            )
        )
        return tuple(self.ordered_rows()) != by_ordinal

    @property
    def residuals(self) -> tuple[tuple[dict, bool, bool], ...]:
        """
        The selections applied per patch when it is materialized.

        Each is a ``(coords, samples, relative)`` tuple: the coordinate
        selectors SQL could not answer exactly, whether they index samples,
        and whether their bounds are relative to each patch. Selections by
        label are left out where none of them cuts a row, so a view of whole
        patches is just those patches; telling that realizes the relation.
        """
        return self._residuals if self.cuts_labels else self.range_residuals

    @property
    def cuts_labels(self) -> bool:
        """Whether a selection by label takes samples from some row."""
        if not self._by_label:
            return False
        with self._revision.lock:
            if self._cutting.get(self._revision.value) is None:
                self._load_df()
            return self._cutting.get(self._revision.value)

    @property
    def label_names(self) -> set[str]:
        """The coordinates of which labels are selected."""
        return {x for coords, _, _ in self._by_label for x in coords}

    @property
    def files(self) -> dict:
        """Where to keep the files read for their coordinates, which labels share."""
        return self._revision.files if self._by_label else {}

    @property
    def syncer(self):
        """The directory syncer keeping this catalog current, or None."""
        return self._syncer

    def unread_sources(self) -> list[Path | UPath]:
        """
        Sources the index walked whose scans gave no patches, sorted.

        Only a catalog over an indexed directory, live or read-only, walks
        sources; any other catalog returns an empty list.
        """
        root = getattr(self.resolver, "_root", None)
        if root is None:
            return []
        return [root / rel for rel in sorted(self.backend.unread_sources())]

    def ordered_rows(self) -> tuple[int, ...]:
        """
        The view's patch ids in presentation order (ids only, cheap).

        A fixed membership is its own presentation order — an integer
        array may have reordered it — so predicates composed *after* it
        was fixed filter that order rather than replacing it. Returning
        the membership unfiltered would ignore them entirely, and letting
        SQL order the result would undo the arrangement.
        """
        if self._drops_sql_rows():
            return tuple(self.to_df()["_patch_row"])
        if self._ids is not None and self._order is None:
            if not self._queries:
                return self._ids
            matched = set(
                self.backend.query_rows(list(self._queries), patch_rows=self._ids)
            )
            return tuple(x for x in self._ids if x in matched)
        return tuple(
            self.backend.query_rows(
                list(self._queries) or None,
                order_by=self._effective_order,
                patch_rows=self._ids,
            )
        )

    def window(self, item: slice, ids: Sequence[int] | None = None) -> PatchCatalog:
        """
        Return a view restricted to a slice of the presented rows.

        Forward contiguous slices limit the SQL membership query. A caller
        splitting the view can supply its already-fetched ordered ids.
        """
        start = 0 if item.start is None else operator.index(item.start)
        stop = None if item.stop is None else operator.index(item.stop)
        step = 1 if item.step is None else operator.index(item.step)
        if ids is None and self._drops_sql_rows():
            ids = self.ordered_rows()
        if (
            ids is None
            and (self._ids is None or self._order is not None)
            and step == 1
            and start >= 0
            and (stop is None or stop >= 0)
        ):
            start, stop, _ = item.indices(sys.maxsize)
            ids = self.backend.query_rows(
                list(self._queries) or None,
                order_by=self._effective_order,
                patch_rows=self._ids,
                limit=None if item.stop is None else max(0, stop - start),
                offset=start,
            )
        else:
            ids = (self.ordered_rows() if ids is None else ids)[item]
        return self._view(self._queries, self._residuals, ids=tuple(ids))

    def restrict(self, indices, ids=None) -> PatchCatalog:
        """
        Return a view keeping the presented rows an array selects.

        ``indices`` is a boolean mask over rows or an array of integer
        positions (order-preserving; duplicate positions collapse to
        one row, matching the spool's set semantics). ``ids`` is this
        view's presented ids, for a caller which has just read them.
        """
        ids = np.asarray(self.ordered_rows() if ids is None else ids)
        picked = ids[np.asarray(indices)]
        deduped = tuple(dict.fromkeys(int(x) for x in picked))
        return self._view(self._queries, self._residuals, ids=deduped)

    def _invalidate(self) -> None:
        with self._revision.lock:
            self._revision.value += 1
            self._df_cache.clear()
            self._load_cache.clear()
            self._live_cache.clear()
            self._cutting.clear()
            self._revision.files.clear()

    def _cold_live_values(self) -> tuple | None:
        """
        The patches, in registry (construction) order, when the registry
        alone defines contents — a root live catalog whose backend was
        never realized. None whenever the registry is not authoritative.

        This keeps len/iteration/indexing on freshly-built patch-list
        spools allocation-free: no ingest, no SQL, no flat relation.

        Callers must hold the revision lock.
        """
        cold = (
            self._backend is None
            and self._syncer is None
            and not self.is_view
            and not self._rebuild_records
            and isinstance(self.resolver, LiveResolver)
        )
        if not cold:
            return None
        revision = self._revision.value
        if (live := self._live_cache.get(revision)) is None:
            live = self._live_cache.set(
                tuple(self.resolver.live_entries().values()), revision
            )
        return live

    def __deepcopy__(self, memo) -> PatchCatalog:
        """
        Derived spools share the catalog (live registry + connection).

        Spool copies its state on select/chunk; catalog state
        is read-shared, matching the single-writer model.
        """
        return self

    @property
    def is_view(self) -> bool:
        """True when this catalog carries selection or presentation state."""
        return bool(
            self._queries
            or self._residuals
            or self._order is not None
            or self._ids is not None
        )

    def _require_root(self, operation: str) -> None:
        if self.is_view:
            msg = f"{operation} is only allowed on a root catalog, not a view."
            raise InvalidSpoolQueryError(msg)

    # --- selection ------------------------------------------------------

    def select(
        self,
        *,
        _attrs: namespace_select_type = None,
        _coords: namespace_select_type = None,
        samples: bool = False,
        relative: bool = False,
        **kwargs,
    ) -> PatchCatalog:
        """
        Compose a selection; validation is eager, execution is lazy.

        samples=True selectors are patch-local and never become index
        predicates. Relative coordinate bounds remain patch-local, while an
        existence-only predicate excludes patches without the coordinate.
        """
        query = resolve_query(
            self.backend.attr_names() | SOURCE_ATTRS,
            self.backend.coord_names(),
            self.backend.text_coord_names(),
            _attrs=_attrs,
            _coords=_coords,
            **kwargs,
        )
        labels = [k for k, v in query.coords.items() if as_labels(v) is not None]
        if labels and (samples or relative):
            msg = (
                f"Coordinates {labels} are selected by label, which takes "
                "neither samples nor relative."
            )
            raise InvalidSpoolQueryError(msg)
        if samples:
            if query.attrs:
                msg = (
                    "samples=True selections are coordinate-only; got attrs "
                    f"{sorted(query.attrs)}."
                )
                raise InvalidSpoolQueryError(msg)
            residual = (dict(query.coords), True, relative)
            return self._view(self._queries, (*self._residuals, residual))
        if relative and query.coords:
            _reject_string_coords(self.backend, query.coords)
            residual = (dict(query.coords), False, True)
            exists = {
                name: CoordExists(value if is_range(value) else None)
                for name, value in query.coords.items()
            }
            queries = (*self._queries, Query(attrs=query.attrs, coords=exists))
            return self._view(queries, (*self._residuals, residual))
        # coord range predicates are re-applied exactly at patch load;
        # bare ranges are their own residual (native units on both
        # sides), unit-bearing ones carry canonical quantities so each
        # patch converts them to its own units.
        residuals = self._residuals
        if query.coords:
            si_coords, residual_coords = _canonical_coord_selectors(
                self.backend, query.coords
            )
            query = Query(attrs=query.attrs, coords=si_coords)
            residuals = (*residuals, (residual_coords, False, False))
        return self._view((*self._queries, query), residuals)

    def trim(self, _coords: dict) -> PatchCatalog:
        """
        Return a view trimming patches on load without narrowing membership.

        This is a coordinate selection's exact half alone: a patch lacking
        one of the coordinates loads as it is, so a caller which chooses
        the rows itself keeps the trim on the rows which hold them.
        """
        picked = self.select(_coords=_coords)
        return self._view(self._queries, picked._residuals)

    # --- realization ------------------------------------------------------

    def to_df(self) -> pd.DataFrame:
        """
        The spool-facing flat patch-row relation under the selection.

        Unique-per-patch structural columns (patch_row and friends) are
        hidden or renamed private so chunk merge-compatibility (which
        compares all non-private columns) is not spuriously blocked.
        """
        return self._frame(riders=True)

    def _load_df(self) -> pd.DataFrame:
        """
        `to_df` as loading needs it, with the same rows.

        Loading applies every selection to the patch it reads, so it needs
        no coordinate's envelope trimmed by a selection which did not name
        it. The last selection's riders are left as they were, wider than
        what loads, which saves rebuilding them for a spool that is only
        loaded. Earlier selections trim theirs, as later ones select rows
        by them, so the rows are those of `to_df`.
        """
        with self._revision.lock:
            if (cached := self._df_cache.get(self._revision.value)) is not None:
                return cached
        return self._frame(riders=False)

    def _frame(self, riders: bool) -> pd.DataFrame:
        """Build (or fetch) the relation, trimming riders only if ``riders``."""
        cache = self._df_cache if riders else self._load_cache
        with self._revision.lock:
            if (cached := cache.get(self._revision.value)) is not None:
                return cached
            df = self.backend.query(
                list(self._queries) or None,
                order_by=self._effective_order,
                patch_rows=self._ids,
            )
            if self._ids is not None and self._order is None:
                # id membership presents in its own (window/array) order
                position = {pid: i for i, pid in enumerate(self._ids)}
                df = df.sort_values(
                    "_patch_row", key=lambda s: s.map(position), kind="stable"
                ).reset_index(drop=True)
            # The early ones are already done; see SPOOL_EARLY_RENAMES.
            df = df.rename(columns=dict(SPOOL_LATE_RENAMES))
            # An envelope kept aside answers this view's residuals, not
            # its parent's, so a parent's is dropped before one is taken.
            df = df.drop(
                columns=[
                    c
                    for c in df.columns
                    if str(c).startswith("_") and str(c).endswith(_SOURCE_SUFFIX)
                ]
            )
            cuts = self._label_cuts(df) if self._by_label else None
            df = df[cuts.kept[cuts.groups]] if cuts else df
            if sources := _source_envelopes(df, self._residuals):
                df = df.assign(**sources)
            # Circular import: chunk planning also uses the catalog.
            from dascore.utils._chunk_plan import (  # noqa: PLC0415
                join_replayed,
                patch_local_adjusted_envelopes,
            )

            args = dict(drop_empty=False, riders=riders)
            ranges, uncounted = _countable_residuals(df, self._residuals)
            if uncounted and cuts:
                # a row no label cuts counts as before
                cut = cuts.groups[df.index].map(lambda x: bool(cuts.left[x]))
                parts = ((df[~cut], self.range_residuals), (df[cut], ranges))
                parts = [patch_local_adjusted_envelopes(*x, **args) for x in parts]
                df = join_replayed(parts, df)
            else:
                df = patch_local_adjusted_envelopes(df, self.range_residuals, **args)
            df = self._clipped_to_runs(df)
            df = with_label_cuts(df, cuts) if cuts else df
            df = _forget_what_a_trim_invalidates(df, self.range_residuals)
            # only judging labels needs their number
            counts = [x for x in df if str(x)[0] == "_" and str(x).endswith("_count")]
            df = df.drop(columns=counts).reset_index(drop=True)
            # after every step which drops rows, so it follows the rows kept
            df = _without_unstated_attrs(df, self.backend)
            # the index drops blanks, so a stamp's column may be partial or absent
            for name, dtype in (self._presented | self._stamps).items():
                column = df.get(name, pd.Series(None, index=df.index, dtype=object))
                filled = column.fillna("") if dtype == "str" else column
                df[name] = filled.astype(dtype)
            # Re-read the revision: bootstrapping the backend above can
            # bump it, and this frame reflects the state after that.
            cutting = bool(cuts and cuts.lost)
            self._cutting.set(cutting, self._revision.value)
            return cache.set(df, self._revision.value)

    def _label_cuts(self, df: pd.DataFrame) -> LabelCuts:
        """What selections by label keep of the rows, read where none can tell."""
        known = len(self.files)
        cuts = label_cuts(df, self._residuals, self.resolver, self.files)
        if count := len(self.files) - known:
            names = ", ".join(map(repr, sorted(self.label_names)))
            msg = (
                f"Selecting {names} read the labels of {count} file(s), "
                "since the index holds only the smallest and largest label of each "
                "patch, in text order."
            )
            warnings.warn(msg, DASCoreWarning, skip_file_prefixes=(_DASCORE_DIR,))
        return cuts

    def _labels_may_empty(self) -> bool:
        """
        Whether labels may leave a row SQL kept holding no sample.

        The index can't tell labels it doesn't hold, nor which samples two
        selections along one dimension share.
        """
        chosen = [(k, v) for coords, _, _ in self._by_label for k, v in coords.items()]
        names = [x for coords, _, _ in self._residuals for x in coords]
        if chosen and len(names) > 1:
            dims = self.backend.coord_spans()
            count = Counter(y for x in names for y in dims[x])
            if any(count[y] > 1 for x, _ in chosen for y in dims[x]):
                return True
        undecided = (Query(coords={k: UndecidedLabels(v)}) for k, v in chosen)
        return any(
            self.backend.count([*self._queries, x], patch_rows=self._ids)
            for x in undecided
        )

    def _trimmed_names(self) -> set[str]:
        """The coordinates a value range trims, which may end in a hole."""
        return {
            name
            for coords, samples, relative in self.range_residuals
            if not (samples or relative)
            for name in coords
        }

    def _runs_may_trim(self) -> bool:
        """Whether a value range may land in a hole, which SQL cannot see."""
        return bool(self._trimmed_names()) and self.backend.holds_runs()

    def _clipped_to_runs(self, df: pd.DataFrame) -> pd.DataFrame:
        """Narrow trimmed envelopes to the runs they reach (see `clip_to_runs`)."""
        if df.empty or "_patch_row" not in df.columns or not self._runs_may_trim():
            return df
        # Circular imports: chunk planning and range lookups use the catalog.
        from dascore.utils._chunk_plan import clip_to_runs  # noqa: PLC0415
        from dascore.utils._explicit_ranges import _source_manager  # noqa: PLC0415

        files: dict = {}
        for name in self._trimmed_names():
            indexed = self.backend.coord_runs(name, df["_patch_row"])

            def read(row, name=name):
                """The row's coordinate, read from its source."""
                row = row.to_dict()
                coords = _source_manager(self.resolver, row, files, projection=name)
                return None if coords is None else coords.coord_map.get(name)

            df = clip_to_runs(df, name, indexed, read)
        return df

    def _ranges_may_empty(self) -> bool:
        """
        Whether value ranges may leave a row SQL kept holding no sample.

        A range narrower than a step may fall between two samples, so the
        widest step the index states for the coordinate in each unit settles
        it; ranges on one coordinate bound it together, and one open on a
        side reaches the row's last label. Ranges on coordinates sharing a
        dimension trim each other, which SQL can't see; a coordinate riding
        another's dimension in any patch may share one.
        """
        ranges: dict[str, list] = {}
        for coords, samples, relative in self.range_residuals:
            for name, value in () if samples or relative else coords.items():
                ranges.setdefault(name, []).append(value)
        if len(ranges) > 1 and set(ranges) & self.backend.associated_coord_names():
            return True
        for name, values in ranges.items():
            meta = self.backend._coord_rows([name]).named(name)
            kinds = {
                "dur" if kind == "time" and relative else kind
                for kind, relative in zip(meta["value_kind"], meta["is_relative"])
            }
            if kinds <= {"str"}:  # labels have no lattice
                continue
            if len(kinds) > 1:
                return True
            kind = kinds.pop()
            for unit, (number, ticks) in self.backend.widest_steps(name).items():
                if (step := number if kind == "num" else ticks) is None:
                    continue
                try:
                    bounds = [_bound_numbers(x, unit, kind) for x in values]
                except (TypeError, ValueError, NotImplementedError):
                    return True
                lows, highs = (
                    [y[i] for y in bounds if y[i] is not None] for i in (0, 1)
                )
                if not (lows and highs):
                    break
                if min(highs) - max(lows) < step:
                    return True
        return False

    def _drops_sql_rows(self) -> bool:
        """Whether the relation can drop rows SQL kept, so positions need it."""
        relative = any(rel and not samples for _, samples, rel in self._residuals)
        return relative or self._labels_may_empty() or self._ranges_may_empty()

    def _requires_full_relation(self) -> bool:
        """Keep exact positional filtering for regex and complex coordinate trims."""
        if any(
            isinstance(value, re.Pattern)
            for query in self._queries
            for value in query.attrs.values()
        ):
            return True
        for coords, samples, relative in self.range_residuals:
            if (
                samples
                or relative
                or any(
                    getattr(value, "magnitudes", None) is not None
                    for value in coords.values()
                )
            ):
                return True
        return (
            self._runs_may_trim()
            or self._labels_may_empty()
            or self._ranges_may_empty()
        )

    def __len__(self) -> int:
        with self._revision.lock:
            if (live := self._cold_live_values()) is not None:
                return len(live)
            # either relation counts: they hold the same rows
            for cache in (self._df_cache, self._load_cache):
                if (df := cache.get(self._revision.value)) is not None:
                    return len(df)
            # Relative windows and absolute windows after a sample trim can
            # remove rows SQL kept. Count their projected relation so length
            # agrees with positional access, contents, and iteration.
            patch_local = False
            for _, samples, relative in self._residuals:
                if relative and not samples:
                    return len(self._load_df())
                if samples or relative:
                    patch_local = True
                elif patch_local:
                    return len(self._load_df())
            # A range landing in a hole, or holding no sample, drops a row SQL
            # kept, and so do labels none of which a patch holds.
            if (
                self._runs_may_trim()
                or self._labels_may_empty()
                or self._ranges_may_empty()
            ):
                return len(self._load_df())
            # Otherwise SQL candidacy already accounts for every drop, so the
            # count matches len(to_df()) without projecting or pivoting.
            return self.backend.count(list(self._queries) or None, patch_rows=self._ids)

    def get_patch(self, index: int) -> dc.Patch:
        """Materialize one patch: resolve, then exact two-stage trim."""
        with self._revision.lock:
            if (live := self._cold_live_values()) is not None:
                return live[index]
            df = self._df_cache.get(self._revision.value)
            if df is None:
                if (
                    self._requires_full_relation()
                    or getattr(self, "_item_read_revision", -1) == self._revision.value
                ):
                    # Repeated positional reads amortize projection through the
                    # existing full-frame cache; a one-off preview stays bounded.
                    df = self._load_df()
                else:
                    if index < 0:
                        index = range(len(self))[index]
                    df = self.window(slice(index, index + 1))._load_df()
                    index = 0
            row = df.iloc[index].to_dict()
            self._item_read_revision = self._revision.value
        # Reading (and trimming) the patch happens outside the lock; only
        # the row it starts from must come from a consistent relation.
        return self.resolve_row(row)

    def resolve_row(self, row: Mapping, extra_trim: Mapping | None = None) -> dc.Patch:
        """
        Resolve one flat-relation row and apply exact residual selects.

        extra_trim carries caller-side read hints (e.g. chunk instruction
        ranges) merged over the view's own residual ranges; like all trim
        hints they only reduce reading, exactness is re-applied above.
        """
        hints, exact = self._samples_as_values(row)
        trim_hint = {}
        patch_local: set = set()
        for coords, samples, relative in hints:
            if samples or relative:
                patch_local.update(coords)
                continue
            # Canonical-SI and quantity bounds stay out of reader hints:
            # readers take numbers in their native units, so a
            # converted-narrower hint could drop data exactness cannot
            # restore. A coordinate an earlier patch-local residual owns
            # stays out too -- that residual resolves against the source
            # patch, so narrowing the read first would move its bounds.
            trim_hint.update(
                {
                    k: v
                    for k, v in coords.items()
                    if k not in patch_local and _is_reader_hintable(v)
                }
            )
        trim_hint.update(extra_trim or {})
        for name in patch_local:
            trim_hint.pop(name, None)
        coords = self._source_coords(row, set(trim_hint))
        if self._residuals:
            # A coordinate the row cannot describe cannot say what a
            # reader did to it; it replays on the loaded patch instead.
            trim_hint = {k: v for k, v in trim_hint.items() if k in coords}

        def cut() -> dc.Patch:
            patch = self.resolver.resolve(row, **trim_hint)
            return apply_exact_residuals(patch, exact)

        if exact and (plan := self._plan_cut_unread(row)) is not None:
            return read_what_is_kept(cut, lambda: plan.output_unchanged(row))
        return cut()

    def _plan_cut_unread(self, row: Mapping):
        """The plan whose output the row is, if it can be cut before it is read."""
        path = str(row.get("source_path", ""))
        plans = getattr(self.resolver, "plan_entries", dict)()
        plan = next((y for x, y in plans.items() if path.startswith(x)), None)
        return plan if getattr(plan, "cuts_unread", lambda _: False)(row) else None

    def _samples_as_values(self, row: Mapping) -> tuple[tuple, tuple]:
        """
        Restate the sample ranges the row's source envelope can count.

        Returns the residuals to hint the reader with and those to apply
        exactly. The hint takes the value range from half a step before the
        first sample to half a step after the last; the exact select takes
        the first and last sample's own values, which rounding cannot move.
        """
        path = str(row.get("source_path", ""))
        plans = getattr(self.resolver, "plans", {})
        # Only a file read gets narrower; data in memory or from a plan
        # keeps the selection it was given.
        if is_memory_uri(path) or any(path.startswith(p) for p in plans):
            return self.residuals, self.residuals
        names = _hintable_names(self.residuals)
        hints, exact = [], []
        for coords, samples, relative in self.residuals:
            hint, values = {}, {}
            for name in set(coords) & names if samples else ():
                envelope = row.get(_source_column(name))
                coord = _coord_from_envelope(envelope, name, row.get(f"_{name}_units"))
                if coord is None:
                    continue
                picked = coord.select(coords[name], samples=True)[0]
                if len(picked):
                    half = abs(picked.step) / 2
                    hint[name] = (picked.min() - half, picked.max() + half)
                    values[name] = (picked.min(), picked.max())
            if values:
                hints.append((hint, False, False))
                exact.append((values, False, False))
                coords = {k: v for k, v in coords.items() if k not in values}
                if not coords:
                    continue
            hints.append((coords, samples, relative))
            exact.append((coords, samples, relative))
        return tuple(hints), tuple(exact)

    def _source_coords(self, row: Mapping, names: set[str]) -> dict:
        """Rebuild each hintable coordinate as the row had it untrimmed."""
        once = Counter(name for coords, _, _ in self.residuals for name in coords)
        out = {}
        for name in names:
            envelope = row.get(_source_column(name))
            units = row.get(f"_{name}_units")
            coord = _coord_from_envelope(envelope, name, units)
            if coord is None and once[name] == 1:
                coord = _extremes_coord(envelope, units)
            if coord is not None:
                out[name] = coord
        return out

    def __iter__(self):
        """
        Yield every patch under the selection.

        The relation is snapshotted once, then each patch is read and
        trimmed outside the revision lock. A patch which cannot be
        resolved is skipped with a warning rather than ending iteration
        (see #583); indexing with get_patch still raises.
        """
        with self._revision.lock:
            live = self._cold_live_values()
            df = None if live is not None else self._load_df()
        if live is not None:
            yield from live
            return
        assert df is not None  # the frame is fetched when there are no live values
        for index in range(len(df)):
            try:
                yield self.resolve_row(df.iloc[index].to_dict())
            except MissingPatchError as e:
                # Usually a coordinate mismatch trimmed the patch to nothing.
                msg = f"Skipping patch at index {index} (see #583): {e}"
                warnings.warn(msg, UserWarning, stacklevel=2)

    # --- mutation (root only) ----------------------------------------------

    def add(self, patches: Sequence[dc.Patch] | dc.Patch) -> PatchCatalog:
        """Add live patches to the catalog."""
        with self._revision.lock:
            self._require_root("add")
            if not isinstance(self.resolver, LiveResolver):
                msg = "add() currently supports in-memory catalogs only."
                raise NotImplementedError(msg)
            patches = [patches] if isinstance(patches, dc.Patch) else list(patches)
            additions = _live_entries(patches)
            self.resolver._registry.update(additions)
            # Re-adding a patch replaces its row (same identity), so this
            # stays idempotent.
            self.backend.write_sources(_live_records(additions))
            self._invalidate()
            return self

    def update(
        self,
        progress: PROGRESS_LEVELS = "standard",
        *,
        client: ExecutorType | None = None,
        paths=None,
        retry_unreadable: bool = False,
        on_error: WARN_LEVELS = "warn",
    ) -> PatchCatalog:
        """Sync a directory-backed catalog with the filesystem."""
        # The scan itself is long-running file IO; it manages its own
        # state, so only the cache invalidation needs the revision lock.
        try:
            if self._syncer is not None:
                self._syncer.update(
                    paths,
                    progress=progress,
                    client=client,
                    retry_unreadable=retry_unreadable,
                    on_error=on_error,
                )
        finally:
            # A strict update can raise after committing removals and moves.
            self._invalidate()
        return self

    def remove(self, source_paths: Sequence[str]) -> PatchCatalog:
        """Remove sources (and their patches) from the catalog."""
        with self._revision.lock:
            self._require_root("remove")
            source_paths = list(source_paths)
            self.backend.delete_sources(source_paths)
            # The live registry is the store for in-memory patches; it must
            # stay in step with the backend rows (pickling rebuilds from it).
            registry = self.resolver.live_entries()
            for path in source_paths:
                registry.pop(path, None)
            self._invalidate()
            return self

    # --- introspection -------------------------------------------------------

    def attr_names(self) -> set[str]:
        """Attr names known to the index."""
        return self.backend.attr_names()

    def coord_names(self) -> set[str]:
        """Coord names known to the index."""
        return self.backend.coord_names()

    def sources(self) -> pd.DataFrame:
        """The sources table."""
        return self.backend.get_sources()

    def get_metadata(self) -> dict:
        """Index-level metadata."""
        return self.backend.get_metadata()

    def close(self) -> None:
        """Close the backend (root and all views share it)."""
        with self._revision.lock:
            if self._backend is not None:
                self._backend.close()

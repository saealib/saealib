"""Named archives of an optimization and the access versions of its values."""

from __future__ import annotations

import copy
from collections.abc import Iterator
from types import MappingProxyType
from typing import Any, cast

import numpy as np

from saealib._component_names import _component_name
from saealib.component._access import (
    effective_reads,
    require_read,
    require_write,
    resolved_names,
)
from saealib.component._bindings import _binding_of
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.problem._view import _frozen_array

LIBRARY_ARCHIVES = ("main", "pareto", "evaluations")

_MISSING = object()


def _position_key(component: Any) -> Any:
    """Return the position key of one component for read and write versions."""
    binding = _binding_of(component)
    position = None if binding is None else binding.position
    return id(component) if position is None else position


class AccessVersions:
    """Last-read and current versions of shared values and named archives.

    A component may replace a value after its own write, or replace a name it
    never read.  A replacement after another component changed the value since
    the component last read it is refused.  Both maps are updated through a
    trial journal when one is open, so a failed step restores them.
    """

    __slots__ = ("last_read", "versions")

    def __init__(self) -> None:
        self.versions: dict[str, int] = {}
        self.last_read: dict[tuple[Any, str], int] = {}

    def note_read(self, component: Any, path: str, journal: Any) -> None:
        """Record that ``component`` read ``path`` at its current version."""
        key = (_position_key(component), path)
        old = self.last_read.get(key, _MISSING)
        current = int(self.versions.get(path, 0))
        if old == current:
            return
        self.last_read[key] = current
        if journal is None:
            return
        if old is _MISSING:
            journal.record_restore(lambda key=key: self.last_read.pop(key, None))
        else:
            previous = cast(int, old)
            journal.record_restore(
                lambda key=key, previous=previous: self.last_read.__setitem__(
                    key, previous
                )
            )

    def check_write(self, component: Any, path: str) -> None:
        """Refuse a replacement made stale by another component's write."""
        key = (_position_key(component), path)
        if key not in self.last_read:
            return
        current = int(self.versions.get(path, 0))
        if int(self.last_read[key]) != current:
            raise ConfigurationError(
                f"{_component_name(component)} replaces {path!r}, which another "
                "component changed after this component last read it; read the "
                "value again and build the replacement from the current value",
                code="stale_access_write",
            )

    def record_write(self, component: Any, path: str, journal: Any) -> None:
        """Bump ``path`` after one replacement and update its own last read."""
        self.check_write(component, path)
        key = (_position_key(component), path)
        current = int(self.versions.get(path, 0))
        new = current + 1
        if journal is not None:
            if current == 0:
                journal.record_restore(lambda path=path: self.versions.pop(path, None))
            else:
                journal.record_restore(
                    lambda path=path, old=current: self.versions.__setitem__(path, old)
                )
        self.versions[path] = new
        if key in self.last_read:
            old_read = int(self.last_read[key])
            if journal is not None:
                journal.record_restore(
                    lambda key=key, old=old_read: self.last_read.__setitem__(key, old)
                )
            self.last_read[key] = new

    def forget_position(self, position: Any) -> None:
        """Forget every last-read version recorded at one tree position."""
        for key in [key for key in self.last_read if key[0] == position]:
            del self.last_read[key]


class ArchiveSnapshotView:
    """Read-only snapshot view of one named archive collection.

    The row count and captured column values are fixed when the view is made,
    so later appends or in-place changes to the backing archive do not change
    what this view reads.  ``extract`` and ``empty_like`` return independent
    mutable collections.
    """

    __slots__ = ("_collection", "_rows")

    def __init__(self, collection: Any) -> None:
        snapshot = (
            collection._snapshot() if hasattr(collection, "_snapshot") else collection
        )
        object.__setattr__(self, "_collection", snapshot)
        object.__setattr__(self, "_rows", len(snapshot))

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("a named archive view is read-only")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("a named archive view is read-only")

    def _slice(self, value: Any) -> Any:
        if (
            isinstance(value, np.ndarray)
            and value.ndim >= 1
            and value.shape[0] != self._rows
        ):
            return value[: self._rows]
        return value

    def __len__(self) -> int:
        return self._rows

    def __iter__(self) -> Iterator[Any]:
        raise TypeError(
            "a named archive view is read-only; read a column with get_array()"
        )

    def __getitem__(self, index: Any) -> Any:
        raise TypeError(
            "a named archive view is read-only; read a column with get_array()"
        )

    def get_array(self, key: str, *args: Any, **kwargs: Any) -> Any:
        """Return a frozen read-only copy of one column."""
        value = self._collection.get_array(key, *args, **kwargs)
        return _named_frozen(self._slice(value))

    def get(self, key: str, default: Any = None) -> Any:
        """Return a frozen read of one column, or ``default`` when absent."""
        value = self._collection.get(key, _MISSING)
        if value is _MISSING:
            return default
        return _named_frozen(self._slice(value))

    def extract(self, indices: Any) -> Any:
        """Return an independent collection of the selected rows."""
        return self._collection.extract(indices)

    def empty_like(self, capacity: int | None = None) -> Any:
        """Return an independent empty collection with the same schema."""
        return self._collection.empty_like(capacity=capacity)

    def resolve(self, ids: Any) -> Any:
        """Return the retained row ID for each candidate ID."""
        return self._collection.resolve(ids)

    @property
    def columns(self) -> Any:
        """Return a read-only mapping of frozen column arrays."""
        return MappingProxyType(
            {
                key: _named_frozen(self._slice(value))
                for key, value in self._collection.columns.items()
            }
        )

    @property
    def candidate_ids(self) -> Any:
        """Return a frozen read of the candidate IDs."""
        if "id" in self._collection.schema:
            return self.get_array("id")
        return _named_frozen(self._slice(self._collection.candidate_ids))

    @property
    def schema(self) -> Any:
        """Return a read-only mapping of the column declarations."""
        return MappingProxyType(dict(self._collection.schema))

    @property
    def direction(self) -> Any:
        """Return a frozen read of the objective direction when defined."""
        return _named_frozen(self._collection.direction)

    def __getattr__(self, name: str) -> Any:
        collection = object.__getattribute__(self, "_collection")
        if not name.startswith("_") and name in collection.schema:
            return self.get_array(name)
        raise AttributeError(f"a named archive view has no attribute {name!r}")

    @property
    def genomes(self) -> Any:
        """Return an independent copy of the archive genomes."""
        collection = object.__getattribute__(self, "_collection")
        return collection.genomes.take(np.arange(self._rows, dtype=np.intp))

    def __repr__(self) -> str:
        return f"<named archive view of {self._rows} rows>"

    def __getstate__(self) -> Any:
        raise TypeError(
            "a named archive view cannot be copied or pickled; read its values instead"
        )

    def __reduce__(self) -> Any:
        raise TypeError(
            "a named archive view cannot be copied or pickled; read its values instead"
        )


def _named_frozen(value: Any) -> Any:
    """Return a frozen copy of one archive array without sharing memory."""
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            try:
                copied = copy.deepcopy(value)
            except Exception as error:
                raise ValidationError(
                    "object values in a named archive must be copyable "
                    f"({type(error).__name__}: {error})"
                ) from error
            frozen = np.array(copied, copy=True, subok=False)
            frozen.setflags(write=False)
            return frozen
        return _frozen_array(value)
    return value


def _archive_name_from_path(path: str) -> str:
    return path.partition(".")[2]


class ArchivesView:
    """The named archives one component may read and replace.

    Item access checks the component's declarations on every use; a component
    that declares dynamic names can therefore use names computed from its
    configuration.  Library archives are read-only for components, while a
    method archive is replaced as a whole with ``self.archives[name] = rows``.
    """

    __slots__ = ("_access", "_component")

    def __init__(self, component: Any, access: Any) -> None:
        self._component = component
        self._access = access

    def _names(self) -> tuple[str, ...]:
        return tuple(
            name.partition(".")[2]
            for name in effective_reads(self._component)
            if name.startswith("archives.")
        )

    def __getitem__(self, name: str) -> Any:
        """Return a read-only snapshot of one declared archive."""
        if type(name) is not str or not name:
            raise ValidationError("archive names must be non-empty strings")
        path = f"archives.{name}"
        require_read(self._component, path)
        return self._access.read(name, path)

    def __setitem__(self, name: str, rows: Any) -> None:
        """Replace one declared method archive with an independent copy."""
        if type(name) is not str or not name:
            raise ValidationError("archive names must be non-empty strings")
        path = f"archives.{name}"
        if name in LIBRARY_ARCHIVES:
            raise ConfigurationError(
                f"{_component_name(self._component)} cannot write the library "
                f"archive {name!r}; only the library updates "
                f"{', '.join(LIBRARY_ARCHIVES)}",
                code="reserved_archive_name",
            )
        require_write(self._component, path)
        self._access.write(name, path, rows)

    def __contains__(self, name: object) -> bool:
        return name in self._names()

    def __iter__(self) -> Iterator[str]:
        return iter(self._names())

    def __len__(self) -> int:
        return len(self._names())


class OptimizationArchiveAccess:
    """Delegate one component's named-archive accesses to its optimization."""

    __slots__ = ("_component", "_optimization")

    def __init__(self, optimization: Any, component: Any) -> None:
        self._optimization = optimization
        self._component = component

    def read(self, name: str, path: str) -> Any:
        """Return the snapshot of one archive as ``component`` reads it."""
        return self._optimization._read_named_archive(self._component, name, path)

    def write(self, name: str, path: str, rows: Any) -> None:
        """Replace one method archive as ``component`` writes it."""
        self._optimization._write_named_archive(self._component, name, path, rows)


class _TemporaryArchiveAccess:
    """Archive access of one component in a temporary copy."""

    __slots__ = ("_component", "_store")

    def __init__(self, store: Any, component: Any) -> None:
        self._store = store
        self._component = component

    def read(self, name: str, path: str) -> Any:
        """Return a snapshot of one archive of the temporary copy."""
        return self._store.read(self._component, name, path)

    def write(self, name: str, path: str, rows: Any) -> None:
        """Replace one method archive inside the temporary copy."""
        self._store.write(self._component, name, path, rows)


class _TemporaryArchiveStore:
    """Named archives of a component copy, taken from its source on first use."""

    __slots__ = ("_journal", "_optimization", "_values", "_versions")

    def __init__(self, optimization: Any, journal: Any) -> None:
        self._optimization = optimization
        self._journal = journal
        self._versions = AccessVersions()
        self._values: dict[str, Any] | None = None

    def access(self, component: Any) -> _TemporaryArchiveAccess:
        """Return the archive access of one copied component."""
        return _TemporaryArchiveAccess(self, component)

    def _collections(self) -> dict[str, Any]:
        if self._values is None:
            from saealib.execution._step_execution import _copy_collection

            optimization = self._optimization
            source = (
                optimization._trial
                if optimization._trial is not None
                else optimization._published
            )
            values = {
                "main": _copy_collection(source.archive),
                "pareto": _copy_collection(source.pareto_archive),
            }
            if source.evaluations is not None:
                values["evaluations"] = _copy_collection(source.evaluations)
            for name, value in source.method_archives.items():
                values[name] = _copy_collection(value)
            self._values = values
        return self._values

    def read(self, component: Any, name: str, path: str) -> Any:
        """Return a frozen snapshot of one archive for a copied component."""
        from saealib.component.base import _write_is_internal

        values = self._collections()
        if name not in values:
            raise ConfigurationError(
                f"{_component_name(component)} reads the named archive {name!r}, "
                "which this optimization does not hold",
                code="unknown_archive_name",
            )
        if _write_is_internal(component):
            self._versions.note_read(component, path, self._journal())
        return ArchiveSnapshotView(values[name])

    def write(self, component: Any, name: str, path: str, rows: Any) -> None:
        """Replace one method archive inside a temporary copy."""
        from saealib.component.base import _write_is_internal
        from saealib.execution._step_execution import (
            _archive_from_rows,
            _empty_archive_like,
        )

        journal = self._journal()
        if journal is None or not _write_is_internal(component):
            raise ConfigurationError(
                f"{_component_name(component)} can write the archive {name!r} only "
                "inside the methods the run calls while a step runs",
                code="archive_write_outside_step",
            )
        self._versions.check_write(component, path)
        values = self._collections()
        base = values.get(name)
        if base is None:
            base = _empty_archive_like(values["main"])
        replacement = _archive_from_rows(base, rows, optimization=self._optimization)
        self._versions.record_write(component, path, journal)
        old = values.get(name, _MISSING)
        if old is _MISSING:
            journal.record_restore(
                lambda values=values, name=name: values.pop(name, None)
            )
        else:
            journal.record_restore(
                lambda values=values, name=name, old=old: values.__setitem__(name, old)
            )
        values[name] = replacement


def declared_archive_names(component: Any) -> tuple[str, ...]:
    """Return the archive names a component declares in reads and writes."""
    names: list[str] = []
    for attribute in ("reads", "writes"):
        for path in resolved_names(component, attribute):
            if path.startswith("archives."):
                name = _archive_name_from_path(path)
                if name not in names:
                    names.append(name)
    return tuple(names)


def method_archive_names(part: Any) -> tuple[str, ...]:
    """Return the method archive names declared by one optimization part."""
    names: list[str] = []
    for position in part.positions:
        for name in declared_archive_names(part.tree[position]):
            if name not in LIBRARY_ARCHIVES and name not in names:
                names.append(name)
    return tuple(names)


def archive_declarations(
    part: Any,
) -> tuple[dict[str, list[Any]], dict[str, list[Any]]]:
    """Return archive writers and readers of one optimization part.

    The keys are archive names without the ``archives.`` prefix and the values
    are the positions that write or read the archive, in part order.
    """
    writers: dict[str, list[Any]] = {}
    readers: dict[str, list[Any]] = {}
    for position in part.positions:
        component = part.tree[position]
        reads = effective_reads(component)
        writes = resolved_names(component, "writes")
        for path in writes:
            if path.startswith("archives."):
                writers.setdefault(_archive_name_from_path(path), []).append(position)
        for path in reads:
            if path.startswith("archives."):
                readers.setdefault(_archive_name_from_path(path), []).append(position)
    return writers, readers

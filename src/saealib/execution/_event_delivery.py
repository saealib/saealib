"""The delivery path and the runtime views of the runtime's callback events.

The runtime delivers a callback event through one method.  The handlers run
with the role context suspended and the boundary's active invocation cleared,
and every external write a handler makes is held for a commit point.  The
translation table maps one role call to one callback event or a tuple of
events with a fixed builder signature ``(ctx, inputs, output, position, receiver)``.

The values the runtime owns and a handler could not reach otherwise are
protected explicitly where an event is built: the published population,
archive, and Pareto archive (as the observation's collection views), the plan
candidates of a plan event, and the candidate ID arrays of the request and plan
events.  A collection view exposes only read-only arrays, scalar metadata,
``candidate_ids``, and ``extract`` (an independent copy).  A borrowed array is
read-only in a way a handler cannot undo.

Not protected, on purpose:

- components, the problem, the search space, comparators, and evaluators:
  these are objects the user built and can hold in a closure.  A write to a
  bound component is an external write (held during a trial or a dispatch and
  validated at the next commit point); a write to the problem or the space is
  not supported at run time and bypasses the commit point.
- in-place changes inside containers and arrays held by those objects,
  including elements of object genomes.
- writes and stream draws of a role a handler calls.
- values a translated event carries, including dataclass payloads: a translated
  event carries the values its builder made.
- private names and slots of a collection view or observation, such as its raw
  stored collection.
- external writes held by handlers of the publication that finishes the run:
  no commit point follows, so they are never applied and `close()` drops them.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from saealib.callback._events import Event


RoleEventBuilder = Callable[
    [Any, Mapping[str, Any], Any, Any, Any], "Event | tuple[Event, ...]"
]
"""Build one event or a tuple of events from the observation, inputs, output,
position, and receiver."""

_ROLE_EVENTS: dict[tuple[str, str, str], RoleEventBuilder] = {}

_READING = frozenset(
    {
        "atol",
        "candidate_ids",
        "columns",
        "direction",
        "duplicate_policy",
        "eps_cv",
        "extract",
        "get_array",
        "key_attr",
        "rtol",
        "structure_version",
        "value_version",
    }
)


def register_role_event(
    role: str, method: str, phase: str, builder: RoleEventBuilder
) -> None:
    """Map one role call to the callback event it publishes.

    Parameters
    ----------
    role : str
        Role the call belongs to.
    method : str
        Role method the call runs.
    phase : str
        ``"before"`` or ``"after"``.
    builder : callable
        Called with the observation, the call's inputs, its output, the call's
        position, and the call's receiver.  It returns the event or events to dispatch.
    """
    _ROLE_EVENTS[(role, method, phase)] = builder


def unregister_role_event(role: str, method: str, phase: str) -> None:
    """Remove one translation, if the table holds it."""
    _ROLE_EVENTS.pop((role, method, phase), None)


def role_event_roles() -> tuple[str, ...]:
    """Return the roles the translation table mentions, without repeats."""
    return tuple(dict.fromkeys(role for role, _, _ in _ROLE_EVENTS))


def role_event_builder(role: str, method: str, phase: str) -> RoleEventBuilder | None:
    """Return the builder of one role call, or ``None`` when it has none."""
    return _ROLE_EVENTS.get((role, method, phase))


def borrow_array(value: np.ndarray) -> np.ndarray:
    """Return a read-only copy backed by immutable bytes for a numeric array.

    The copy keeps the source shape and element layout: an F-contiguous
    two-dimensional array is copied and reshaped in column-major order, and
    every other layout is copied in row-major order.  No array or memoryview
    owner in the returned base chain can be made writable.  An array whose
    dtype has object fields cannot be backed by bytes; it is returned as an
    independent copy with ``write=False`` and is not protected beyond that
    copy.
    """
    if value.dtype.hasobject:
        owned = np.array(value, copy=True)
        owned.setflags(write=False)
        return owned
    if value.flags.f_contiguous and not value.flags.c_contiguous:
        raw = value.tobytes(order="F")
        borrowed = np.frombuffer(raw, dtype=value.dtype, count=int(value.size))
        return borrowed.reshape(value.shape, order="F")
    borrowed = np.frombuffer(value.tobytes(), dtype=value.dtype, count=int(value.size))
    return borrowed.reshape(value.shape)


class CollectionView:
    """A read-only view of one published collection.

    The view exposes arrays, scalars, ``candidate_ids``, and ``extract`` (which
    returns an independent collection).  It does not expose members that return
    an internal object, such as ``space``, ``schema``, ``attrs``, ``genomes``,
    ``empty_like``, indexes, or iterators.
    """

    __slots__ = ("_value",)

    def __init__(self, value: Any) -> None:
        object.__setattr__(self, "_value", value)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("read-only collection view")

    def __len__(self) -> int:
        return len(self._value)

    def get_array(self, key: str, *args: Any, **kwargs: Any) -> np.ndarray:
        """Return a protected read-only view of one column."""
        return borrow_array(self._value.get_array(key, *args, **kwargs))

    def extract(self, indices: Any) -> Any:
        """Return an independent copy of the selected rows."""
        return self._value.extract(indices)

    @property
    def columns(self) -> Any:
        """Return the read-only column mapping."""
        return MappingProxyType(
            {key: borrow_array(item) for key, item in self._value.columns.items()}
        )

    @property
    def candidate_ids(self) -> np.ndarray:
        """Return the read-only candidate ID array."""
        return borrow_array(self._value.candidate_ids)

    @property
    def value_version(self) -> int:
        """Return the value-version counter."""
        return self._value.value_version

    @property
    def structure_version(self) -> int:
        """Return the structure-version counter."""
        return self._value.structure_version

    @property
    def direction(self) -> Any:
        """Return the protected direction array when the collection defines one."""
        return borrow_array(self._value.direction)

    @property
    def atol(self) -> Any:
        """Return the absolute tolerance when the collection defines one."""
        return self._value.atol

    @property
    def rtol(self) -> Any:
        """Return the relative tolerance when the collection defines one."""
        return self._value.rtol

    @property
    def key_attr(self) -> Any:
        """Return the identity key when the collection defines one."""
        return self._value.key_attr

    @property
    def duplicate_policy(self) -> Any:
        """Return the duplicate policy when the collection defines one."""
        return self._value.duplicate_policy

    @property
    def eps_cv(self) -> Any:
        """Return the constraint tolerance when the collection defines one."""
        return self._value.eps_cv

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(f"read-only collection view has no attribute {name!r}")
        if name in _READING:
            value = getattr(self._value, name)
        elif name in self._value.schema:
            return self.get_array(name)
        else:
            raise AttributeError(f"read-only collection view has no attribute {name!r}")
        if isinstance(value, np.ndarray):
            return borrow_array(value)
        return value

    def __delattr__(self, name: str) -> None:
        raise AttributeError("read-only collection view")

    def __getitem__(self, index: Any) -> Any:
        raise AttributeError("read-only collection view has no indexed access")

    def __iter__(self) -> Iterator[Any]:
        raise AttributeError("read-only collection view has no iterator")

    def __repr__(self) -> str:
        return f"<collection view of {len(self._value)} rows>"

    def __getstate__(self) -> Any:
        raise TypeError(
            "a borrowed collection view cannot be copied or pickled; read its "
            "values instead"
        )

    def __reduce__(self) -> Any:
        raise TypeError(
            "a borrowed collection view cannot be copied or pickled; read its "
            "values instead"
        )

"""Read-only view of a problem bound to a component or published in a state."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Any

import numpy as np

from saealib._public_module import _publish_public_module

__all__ = ["ProblemView"]

_DENIED_OBJECTIVE_NAMES = frozenset({"evaluate", "evaluate_batch", "func"})


def _objective_denial(name: str) -> str:
    return (
        f"ProblemView.{name} is unavailable; in an active component role use "
        "self.solve with the default evaluator and problem=self.problem "
        "(shared count, max_gen) or problem=self.problem.derive() (own max_fe)"
    )


def _frozen_array(value: Any) -> np.ndarray:
    """Return a copy that no base in its chain can make writable."""
    array = np.asarray(value)
    if array.dtype.hasobject:
        frozen = np.array(array, copy=True, subok=False)
        frozen.setflags(write=False)
        return frozen
    contiguous = np.ascontiguousarray(array)
    frozen = np.frombuffer(contiguous.tobytes(), dtype=contiguous.dtype)
    return frozen.reshape(array.shape)


def _fresh(value: Any) -> Any:
    """Return a fresh read of a stored value so its metadata is not shared."""
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            return _frozen_array(value)
        return value.view()
    return value


def _shares_without_copy(value: np.ndarray) -> bool:
    """Return whether an array and its base chain cannot become writable."""
    current: Any = value
    while isinstance(current, np.ndarray):
        if current.flags.writeable:
            return False
        current = current.base
    return current is None or isinstance(current, bytes)


def _read_only_value(
    value: Any,
    *,
    collection: Callable[[Any], Any] | None = None,
) -> Any:
    """Return a read-only form of arrays and containers read through a problem.

    An array is shared as a read-only view only when nothing in its base chain
    can make it writable; otherwise it is frozen by copy.  A collection callback
    wraps collection values when the caller has one.
    """
    if collection is not None:
        wrapped = collection(value)
        if wrapped is not value:
            return wrapped
    if isinstance(value, np.ndarray):
        if _shares_without_copy(value):
            return value.view()
        return _frozen_array(value)
    if isinstance(value, Mapping):
        return MappingProxyType(
            {
                key: _read_only_value(item, collection=collection)
                for key, item in value.items()
            }
        )
    if isinstance(value, (list, tuple)):
        return tuple(_read_only_value(item, collection=collection) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(
            _read_only_value(item, collection=collection) for item in value
        )
    return value


def _unwrap_problem(problem: Any) -> Any:
    """Return the evaluated problem behind a view, or the value itself."""
    if isinstance(problem, ProblemView):
        return object.__getattribute__(problem, "_problem")
    return problem


class _ConstraintReference:
    """Read-only reference to one constraint through a problem view.

    Ordinary public methods and members, and ``isinstance`` checks against
    the wrapped constraint class, are supported.  Special methods such as
    ``__call__``, equality between two reads, and pickling are not.
    """

    __slots__ = ("_constraint",)

    def __init__(self, constraint: Any) -> None:
        object.__setattr__(self, "_constraint", constraint)

    @property
    def __class__(self) -> type:
        return type(object.__getattribute__(self, "_constraint"))

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"read-only constraint reference; cannot set {name!r}")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"read-only constraint reference; cannot delete {name!r}")

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(
                f"read-only constraint reference has no attribute {name!r}"
            )
        wrapped = object.__getattribute__(self, "_constraint")
        return _read_only_value(getattr(wrapped, name))

    def __repr__(self) -> str:
        wrapped = object.__getattribute__(self, "_constraint")
        return f"read-only {type(wrapped).__name__} reference"

    def __copy__(self) -> _ConstraintReference:
        """Return the reference itself, as copies share the wrapped constraint."""
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> _ConstraintReference:
        """Return the reference itself, as copies share the wrapped constraint."""
        del memo
        return self


class ProblemView:
    """Read-only view of the problem a run evaluates.

    Attributes and ordinary methods are read live from the wrapped problem;
    assignment and deletion on the view are refused.  Direct objective fields
    ``evaluate``, ``evaluate_batch``, and ``func`` are refused with
    ``AttributeError``; the message names an evaluation counted by the run
    through an active component role's ``self.solve(...)`` with the default
    evaluator, either sharing this problem's count with a condition such as
    ``max_gen`` or using ``self.problem.derive()`` for its own ``max_fe``.
    ``constraints`` is a tuple of read-only
    references (or ``None`` when the wrapped value is ``None``) that still
    expose ordinary public methods and members (values, violations, gradients,
    custom constraint members) and the wrapped constraint class for
    ``isinstance``; copying or deep-copying a reference returns the reference
    itself.  ``direction`` and ``n_obj`` are the facts the run froze when the
    view was created, and arrays are read-only.  Containers read through the
    view are tuples and read-only mappings (and frozensets for sets).  Special
    methods such as ``__call__``, equality between two reads of a constraint,
    and pickling a constraint reference are not supported.
    ``Problem(source=view)`` and ``branch``/``solve`` accept a view.

    Not protected: the ``Problem`` the user holds, ``source`` and derived
    problems (returned as real ``Problem`` values), indirect evaluation
    inside user methods, and other attributes such as the search space, which
    remain live objects read through the view.

    Parameters
    ----------
    problem : Problem
        Problem the view reads.
    """

    __slots__ = ("__weakref__", "_direction", "_n_obj", "_problem")

    def __init__(self, problem: Any) -> None:
        object.__setattr__(self, "_problem", problem)
        object.__setattr__(self, "_direction", _frozen_array(problem.direction))
        object.__setattr__(self, "_n_obj", int(problem.n_obj))

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"read-only problem view; cannot set {name!r}")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"read-only problem view; cannot delete {name!r}")

    def __repr__(self) -> str:
        return f"read-only {type(self._problem).__name__} view"

    def __getattr__(self, name: str) -> Any:
        if name in _DENIED_OBJECTIVE_NAMES:
            raise AttributeError(_objective_denial(name))
        if name == "direction":
            return _fresh(self._direction)
        if name == "n_obj":
            return self._n_obj
        if name == "constraints":
            constraints = getattr(self._problem, name)
            if constraints is None:
                return None
            return tuple(_ConstraintReference(item) for item in constraints)
        return _read_only_value(getattr(self._problem, name))

    def __reduce__(self) -> tuple[Any, ...]:
        """Rebuild the view from the wrapped problem when unpickling."""
        return (ProblemView, (self._problem,))

    def __copy__(self) -> ProblemView:
        """Return the view itself, as a copy shares the wrapped problem."""
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> ProblemView:
        """Return the view itself, as a copy shares the wrapped problem."""
        del memo
        return self


_publish_public_module("saealib.core", [ProblemView])

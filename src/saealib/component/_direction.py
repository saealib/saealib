"""How a component learns which objectives are maximized.

`Problem.direction` is the only stored direction.  A comparator, an acquisition
function, or a constraint rule reads it through a read-only attribute, and a
direct call may pass one that counts for the duration of that call.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from typing import TYPE_CHECKING, Any, Final, TypeVar, cast

import numpy as np

from saealib._component_names import _component_name
from saealib.component._bindings import _binding_of
from saealib.exceptions import ConfigurationError, ValidationError

if TYPE_CHECKING:
    from saealib.component.base import Component

_F = TypeVar("_F", bound=Callable[..., Any])

_REFUSES_AT: Final = "_refuses_direction_at"
_DIRECTED_METHODS: Final[Mapping[str, frozenset[str]]] = {
    "comparator": frozenset(
        {"sort_population", "rank_population", "compare_population"}
    ),
    "acquisition": frozenset({"prepare", "evaluate"}),
}


@dataclass(eq=False, slots=True)
class _Passed:
    """The direction one call of ``component`` was given.

    ``running`` ends with the call, because a context copied during the call
    keeps the frame.
    """

    component: Any
    direction: np.ndarray
    outer: _Passed | None
    running: bool = True


_PASSED: ContextVar[_Passed | None] = ContextVar(
    "saealib_passed_direction", default=None
)


def _running_calls() -> Generator[_Passed]:
    """Yield the running calls that were passed a direction, innermost first."""
    passed = _PASSED.get()
    while passed is not None:
        if passed.running:
            yield passed
        passed = passed.outer


def _passed_to(component: Any) -> np.ndarray | None:
    """Return the innermost direction passed to a running call of ``component``."""
    for call in _running_calls():
        if call.component is component:
            return call.direction
    return None


@contextmanager
def _passing(component: Any, direction: Any) -> Generator[None]:
    """Make ``component`` follow ``direction`` inside the block."""
    call = _Passed(component, np.asarray(direction, dtype=float), _PASSED.get())
    token = _PASSED.set(call)
    try:
        yield
    finally:
        call.running = False
        _PASSED.reset(token)


def _checked_direction(value: Any, columns: int | None) -> np.ndarray:
    """Return a passed direction as an array of +1 and -1."""
    try:
        direction = np.atleast_1d(np.asarray(value, dtype=float))
    except (TypeError, ValueError):
        direction = np.empty(0)
    if (
        direction.ndim != 1
        or not len(direction)
        or not np.all(np.abs(direction) == 1.0)
    ):
        raise ValidationError(
            "direction must hold +1 (maximize) or -1 (minimize) per objective; "
            f"got {value!r}"
        )
    if columns is not None and len(direction) != columns:
        raise ValidationError(
            f"direction has {len(direction)} entries, but there are {columns} columns"
        )
    return direction


def _unpassed_direction(component: Any) -> Any:
    """Return the direction of the problem ``component`` belongs or belonged to."""
    binding = _binding_of(component)
    if binding is not None and binding.problem is not None:
        return getattr(binding.problem, "direction", None)
    return component._last_direction


def _remember_direction(component: Component, problem: Any) -> None:
    """Keep the problem's direction readable after the run lets go of its copy."""
    if isinstance(component, _Directed):
        vars(component)["_last_direction"] = getattr(problem, "direction", None)


def _direction_key(direction: Any) -> bytes | None:
    """Return a hashable key of ``direction``; minimizing everything is ``None``."""
    if direction is None:
        return None
    values = np.asarray(direction, dtype=float)
    return None if np.all(values == -1.0) else values.tobytes()


def _refuse_assignment(component: Any) -> None:
    raise ConfigurationError(
        f"{_component_name(component)}.direction is read-only: it is the direction of "
        "the Problem being solved. Set it on the Problem, or pass direction= to the "
        "method in a call outside a run.",
        code="reserved_attribute",
    )


class _DirectionAttribute:
    """Read-only access to the direction that counts for a component now."""

    def __get__(self, obj: Any, owner: type | None = None) -> Any:
        return self if obj is None else obj._current_direction()

    def __set__(self, obj: Any, value: Any) -> None:
        _refuse_assignment(obj)

    def __delete__(self, obj: Any) -> None:
        _refuse_assignment(obj)


_DIRECTION: Final = _DirectionAttribute()


class _Directed:
    """Base of the components that follow the direction of the problem."""

    direction: Any = _DIRECTION
    _last_direction: Any = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if inspect.getattr_static(cls, "direction") is not _DIRECTION:
            raise ConfigurationError(
                f"{_component_name(cls)} "
                f"cannot define 'direction': it is the direction of "
                "the Problem being solved. Use another name for a separate setting.",
                code="reserved_attribute",
            )

    def _current_direction(self) -> Any:
        passed = _passed_to(self)
        return _unpassed_direction(self) if passed is None else passed

    def _direction_columns(
        self, method: str, arguments: Mapping[str, Any]
    ) -> int | None:
        """Return the length a direction passed to ``method`` must have, if known."""
        del method, arguments
        return None


def _refuse_direction(position: int | None = None) -> Callable[[_F], _F]:
    """Refuse a ``direction`` argument with advice instead of a bare TypeError.

    ``None`` means that the problem decides and is dropped.  ``position`` is the
    index at which a direction may arrive by position.
    """

    def decorate(function: _F) -> _F:
        function_name = getattr(function, "__name__", "")
        method = function_name == "__init__"
        offset = 1 if method else 0

        @wraps(function)
        def guarded(*args: Any, **kwargs: Any) -> Any:
            rest, kwargs = _drop_unset_direction(guarded, args[offset:], kwargs)
            given = kwargs.get("direction")
            if given is None and position is not None and len(rest) == position + 1:
                given = rest[position]
            if given is not None:
                name = _component_name(args[0]) if method else function_name
                raise ValidationError(
                    f"{name} does not take a direction (got {given!r}). Set it on "
                    "the Problem; in a call outside a run, pass direction= to the "
                    "method, such as sort_population() or evaluate()."
                )
            return function(*args[:offset], *rest, **kwargs)

        setattr(guarded, _REFUSES_AT, position)
        return cast(_F, guarded)

    return decorate


def _drop_unset_direction(
    function: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Remove a ``None`` direction from the call of a function that refuses one."""
    position = getattr(function, _REFUSES_AT, _REFUSES_AT)
    if position == _REFUSES_AT:
        return args, kwargs
    if "direction" in kwargs and kwargs["direction"] is None:
        kwargs = {name: v for name, v in kwargs.items() if name != "direction"}
    if position is not None and len(args) == position + 1 and args[position] is None:
        args = args[:position]
    return args, kwargs

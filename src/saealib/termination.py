"""
Termination module.

Termination class defines criteria to stop the optimization process.
Users can specify arbitrary termination conditions as callable objects.
"""

from __future__ import annotations

import operator
from collections.abc import Callable
from functools import reduce
from typing import TYPE_CHECKING
from typing import Any as _Any

import numpy as np

from saealib._argument_checks import (
    _finite_min,
    _integer_count,
    _non_negative_int,
    _not_nan_real,
)
from saealib._component_names import _component_name
from saealib._public_module import _publish_public_module
from saealib.component.base import Component as _Component
from saealib.component.parameters import updates as _updates
from saealib.component.roles import ParameterSpec as _ParameterSpec
from saealib.component.roles import Role as _Role
from saealib.component.roles import RoleMethod as _RoleMethod
from saealib.component.roles import register_role as _register_role
from saealib.exceptions import ValidationError
from saealib.problem.constraint import _best_feasible_row
from saealib.registry import register, to_spec

if TYPE_CHECKING:
    from saealib.execution.observation import OptimizationState


#: Type alias for a plain termination condition function.
#: A callable that takes an ``OptimizationState`` and returns ``True``
#: when the optimization should stop. Accepted everywhere a
#: :class:`TerminationCondition` is, and wrapped automatically when composed.
ConditionFunc = Callable[["OptimizationState"], bool]

_TERMINATION_ROLE = _Role(
    name="termination",
    methods=(
        _RoleMethod(
            name="is_terminated",
            parameters=(_ParameterSpec("state"),),
            returns="whether the run should stop",
        ),
    ),
)


def _fe_reached(ctx: OptimizationState, value: int) -> bool:
    return ctx.fe >= value


def _gen_reached(ctx: OptimizationState, value: int) -> bool:
    return ctx.gen >= value


def _steps_reached(ctx: OptimizationState, value: int) -> bool:
    return ctx.step >= value


class TerminationCondition(_Component):
    """
    Composable termination condition.

    Wraps a callable ``ctx -> bool`` and adds logical operators so that
    conditions can be combined declaratively:

    - ``a | b`` : terminate when **either** ``a`` or ``b`` is met (OR)
    - ``a & b`` : terminate when **both** ``a`` and ``b`` are met (AND)
    - ``~a``    : terminate when ``a`` is **not** met (NOT)

    The other operand may be a plain ``Callable[[ctx], bool]``; it is
    wrapped automatically. Reflected operators (``__ror__`` / ``__rand__``)
    let a plain callable appear on the left-hand side as well.

    Every condition is a component: the built-in factories return conditions
    that hold their threshold as a runtime parameter, and the operator results
    hold their operands as child components. A run places them in its component
    tree and evaluates them through :meth:`is_terminated`.

    Parameters
    ----------
    func : Callable[[OptimizationState], bool]
        The underlying condition callable.
    name : str, optional
        Human-readable name used for ``repr`` and ``__qualname__``.
        Defaults to ``func.__qualname__`` when available.
    doc : str, optional
        Docstring for the wrapped condition. Defaults to ``func.__doc__``.
    spec : dict, optional
        Recorded registry spec of the wrapped condition, when a factory built it.

    Raises
    ------
    TypeError
        If ``func`` is not callable.

    Examples
    --------
    >>> cond = max_fe(2000) & (lambda ctx: ctx.archive.get("f").min() < 1e-6)
    >>> cond = max_gen(100) | max_fe(2000)
    >>> cond = ~stalled(20)
    """

    def __init__(
        self,
        func: ConditionFunc,
        *,
        name: str | None = None,
        doc: str | None = None,
        spec: dict | None = None,
    ) -> None:
        if not callable(func):
            raise TypeError(
                f"termination.Termination "
                f"condition must be callable, got {_component_name(func)}."
            )
        self._func = func
        self.__qualname__ = (
            name if name is not None else getattr(func, "__qualname__", repr(func))
        )
        resolved_doc = doc if doc is not None else getattr(func, "__doc__", None)
        if resolved_doc is not None:
            self.__doc__ = resolved_doc
        # Registry.to_spec() reads this instead of reflecting the constructor
        # (``func`` is an arbitrary callable and cannot be serialized
        # generically). A factory-built condition overrides it with a property
        # derived from its threshold attributes. A callable that has a
        # registry spec records it here, so ``Termination(fn)`` serializes.
        if spec is None:
            try:
                spec = to_spec(func)
            except ValidationError:
                spec = None
        self._registry_spec = spec

    @staticmethod
    def _coerce(cond: ConditionFunc | TerminationCondition) -> TerminationCondition:
        if isinstance(cond, TerminationCondition):
            return cond
        return TerminationCondition(cond)

    def __call__(self, ctx: OptimizationState) -> bool:
        """Evaluate the condition against ``ctx``."""
        return bool(self.is_terminated(ctx))

    def is_terminated(self, state: OptimizationState) -> bool:
        """Return whether the wrapped callable asks the run to stop."""
        return bool(self._func(state))

    def __or__(
        self, other: ConditionFunc | TerminationCondition
    ) -> TerminationCondition:
        """Compose with OR: terminate when either condition is met."""
        return _OrCondition(self, self._coerce(other))

    def __ror__(
        self, other: ConditionFunc | TerminationCondition
    ) -> TerminationCondition:
        """Compose with OR when a plain callable is on the left-hand side."""
        return self._coerce(other) | self

    def __and__(
        self, other: ConditionFunc | TerminationCondition
    ) -> TerminationCondition:
        """Compose with AND: terminate when both conditions are met."""
        return _AndCondition(self, self._coerce(other))

    def __rand__(
        self, other: ConditionFunc | TerminationCondition
    ) -> TerminationCondition:
        """Compose with AND when a plain callable is on the left-hand side."""
        return self._coerce(other) & self

    def __invert__(self) -> TerminationCondition:
        """Negate the condition with NOT."""
        return _NotCondition(self)

    def __repr__(self) -> str:
        """Return a readable representation including the condition name."""
        return f"TerminationCondition({self.__qualname__})"


_register_role(TerminationCondition, _TERMINATION_ROLE)


class _MaxFe(TerminationCondition):
    """Stop when the evaluation count reaches ``value``."""

    def __init__(self, value: int | float) -> None:
        self.value = _non_negative_int("max_fe value", value)
        self.__qualname__ = f"max_fe({value})"
        self.__doc__ = f"Terminate when fe >= {value}."

    @_updates("value")
    def _change_value(self, value: int | float) -> None:
        self.value = _non_negative_int("max_fe value", value)

    @property
    def _registry_spec(self) -> dict[str, _Any]:
        return {"type": "termination.max_fe", "params": {"value": self.value}}

    def is_terminated(self, state: OptimizationState) -> bool:
        return bool(_fe_reached(state, self.value))


class _MaxGen(TerminationCondition):
    """Stop when the generation count reaches ``value``."""

    def __init__(self, value: int | float) -> None:
        self.value = _non_negative_int("max_gen value", value)
        self.__qualname__ = f"max_gen({value})"
        self.__doc__ = f"Terminate when gen >= {value}."

    @_updates("value")
    def _change_value(self, value: int | float) -> None:
        self.value = _non_negative_int("max_gen value", value)

    @property
    def _registry_spec(self) -> dict[str, _Any]:
        return {"type": "termination.max_gen", "params": {"value": self.value}}

    def is_terminated(self, state: OptimizationState) -> bool:
        return bool(_gen_reached(state, self.value))


class _MaxSteps(TerminationCondition):
    """Stop when the completed flow count reaches ``value``."""

    def __init__(self, value: int | float) -> None:
        self.value = _non_negative_int("max_steps value", value)
        self.__qualname__ = f"max_steps({value})"
        self.__doc__ = f"Terminate when step >= {value}."

    @_updates("value")
    def _change_value(self, value: int | float) -> None:
        self.value = _non_negative_int("max_steps value", value)

    @property
    def _registry_spec(self) -> dict[str, _Any]:
        return {"type": "termination.max_steps", "params": {"value": self.value}}

    def is_terminated(self, state: OptimizationState) -> bool:
        return bool(_steps_reached(state, self.value))


def _best_feasible_score(state: OptimizationState) -> float | None:
    archive = state.archive
    f = archive.get("f")
    if f is None or len(f) == 0:
        return None
    constraints = getattr(getattr(state, "problem", None), "constraints", ())
    direction = state.direction
    row = _best_feasible_row(archive, constraints, direction)
    if row is None:
        return None
    return float(np.sum(np.asarray(f[row], dtype=float) * direction))


class _FTarget(TerminationCondition):
    """Stop when the best feasible objective in the archive reaches ``value``.

    With constraints it does not stop before the first feasible row, so
    combine it with a limit such as ``max_fe(...) | f_target(...)``.
    """

    def __init__(self, value: float) -> None:
        self.value = _not_nan_real("f_target value", value)
        self.__qualname__ = f"f_target({value})"
        self.__doc__ = f"Terminate when the best feasible objective reaches {value}."

    @_updates("value")
    def _change_value(self, value: float) -> None:
        self.value = _not_nan_real("f_target value", value)

    @property
    def _registry_spec(self) -> dict[str, _Any]:
        return {"type": "termination.f_target", "params": {"value": self.value}}

    def is_terminated(self, state: OptimizationState) -> bool:
        best_score = _best_feasible_score(state)
        if best_score is None:
            return False
        direction = state.direction
        return bool(best_score >= self.value * float(direction[0]))


class _Stalled(TerminationCondition):
    """Stop after ``window`` generations without feasible-objective improvement.

    With constraints it does not stop before the first feasible row, so
    combine it with a limit such as ``max_fe(...) | stalled(...)``.
    """

    def __init__(self, window: int | float, tol: float = 1e-8) -> None:
        self.window = _integer_count("stalled window", window, 1)
        self.tol = _finite_min("stalled tol", tol, 0.0)
        self._best: float | None = None
        self._stall_gen: int | None = None
        self.__qualname__ = f"stalled({window})"
        self.__doc__ = f"Terminate after {window} generations without improvement."

    @_updates("window", "tol")
    def _change_window_tol(self, window: int | float, tol: float) -> None:
        checked_window = _integer_count("stalled window", window, 1)
        checked_tol = _finite_min("stalled tol", tol, 0.0)
        self.window = checked_window
        self.tol = checked_tol

    @property
    def _registry_spec(self) -> dict[str, _Any]:
        return {
            "type": "termination.stalled",
            "params": {"window": self.window, "tol": self.tol},
        }

    def is_terminated(self, state: OptimizationState) -> bool:
        best_score = _best_feasible_score(state)
        if best_score is None:
            return False
        if self._best is None or best_score > self._best + self.tol:
            self._best = best_score
            self._stall_gen = state.gen
            return False
        stall_gen = self._stall_gen
        assert stall_gen is not None
        return bool((state.gen - stall_gen) >= self.window)


@register("termination.Termination")
class Termination(_Component):
    """
    Termination class to determine when to stop the optimization process.

    Accepts one or more callable conditions. Each condition receives
    an ``OptimizationState`` and returns ``True`` when the process
    should terminate. The optimization stops when **any** condition
    evaluates to ``True``.

    The conditions are the component's children, in the order they were given;
    the run evaluates them left to right and stops at the first one that holds.

    Parameters
    ----------
    *conditions : ConditionFunc or TerminationCondition
        One or more callable conditions. Each must accept an
        ``OptimizationState`` and return ``bool``.

    Raises
    ------
    ValueError
        If no conditions are provided.
    TypeError
        If any condition is not callable.

    Examples
    --------
    >>> termination = Termination(max_fe(2000))
    >>> termination = Termination(max_fe(2000), max_gen(100))
    >>> termination = Termination(
    ...     max_fe(2000),
    ...     lambda ctx: ctx.archive.get("f").min() < 1e-6,
    ... )
    >>> termination = Termination.all_of(max_fe(2000), max_gen(100))
    >>> termination = Termination.not_(max_gen(100))
    """

    def __init__(self, *conditions: ConditionFunc | TerminationCondition):
        if not conditions:
            raise ValidationError(
                "At least one termination condition must be provided."
            )
        for cond in conditions:
            if not callable(cond):
                raise TypeError(
                    "termination.Termination condition must be callable, "
                    f"got {_component_name(cond)}."
                )
        # The only place the children are stored, so Registry.to_spec() can
        # serialize each original condition and the tree places them once.
        self.conditions: tuple[TerminationCondition, ...] = tuple(
            TerminationCondition._coerce(cond) for cond in conditions
        )

    @property
    def condition(self) -> TerminationCondition:
        """Return the composed termination condition (read-only)."""
        return reduce(_OrCondition, self.conditions)

    @classmethod
    def any_of(cls, *conditions: ConditionFunc | TerminationCondition) -> Termination:
        """
        Build a Termination that stops when **any** condition is met (OR).

        Equivalent to ``Termination(*conditions)``; provided for symmetry
        with :meth:`all_of` and :meth:`not_`.

        Parameters
        ----------
        *conditions : ConditionFunc or TerminationCondition
            One or more callable conditions.

        Returns
        -------
        Termination
            A termination combining the conditions with OR.
        """
        return cls(*conditions)

    @classmethod
    def all_of(cls, *conditions: ConditionFunc | TerminationCondition) -> Termination:
        """
        Build a Termination that stops when **all** conditions are met (AND).

        Parameters
        ----------
        *conditions : ConditionFunc or TerminationCondition
            One or more callable conditions.

        Returns
        -------
        Termination
            A termination combining the conditions with AND.

        Raises
        ------
        ValueError
            If no conditions are provided.
        """
        if not conditions:
            raise ValidationError(
                "At least one termination condition must be provided."
            )
        combined = reduce(
            operator.and_,
            (TerminationCondition._coerce(cond) for cond in conditions),
        )
        return cls(combined)

    @classmethod
    def not_(cls, condition: ConditionFunc | TerminationCondition) -> Termination:
        """
        Build a Termination that stops when ``condition`` is **not** met (NOT).

        Parameters
        ----------
        condition : ConditionFunc or TerminationCondition
            The condition to negate.

        Returns
        -------
        Termination
            A termination that negates the given condition.
        """
        return cls(~TerminationCondition._coerce(condition))

    def is_terminated(self, state: OptimizationState) -> bool:
        """
        Check if any of the conditions is met.

        Parameters
        ----------
        state : OptimizationState
            The current optimization context.

        Returns
        -------
        bool
            True if a condition is met, False otherwise.
        """
        # A generator expression would turn a StopIteration raised by a
        # condition into RuntimeError.
        for condition in self.conditions:  # noqa: SIM110
            if condition(state):
                return True
        return False

    def __setstate__(self, state: _Any) -> None:
        """Restore the conditions a saved termination carries."""
        attributes, slots = state if isinstance(state, tuple) else (state, None)
        if attributes and "_condition" in attributes:
            attributes = dict(attributes)
            condition = attributes.pop("_condition")
            attributes.setdefault("conditions", (condition,))
        if attributes:
            self.__dict__.update(attributes)
        for name, value in (slots or {}).items():
            setattr(self, name, value)


_register_role(Termination, _TERMINATION_ROLE)


class _OrCondition(TerminationCondition):
    """Stop when either operand stops."""

    def __init__(self, left: TerminationCondition, right: TerminationCondition) -> None:
        self.left = left
        self.right = right
        self.__qualname__ = f"({left.__qualname__} | {right.__qualname__})"

    def is_terminated(self, state: OptimizationState) -> bool:
        if self.left(state):
            return True
        return bool(self.right(state))


class _AndCondition(TerminationCondition):
    """Stop when both operands stop."""

    def __init__(self, left: TerminationCondition, right: TerminationCondition) -> None:
        self.left = left
        self.right = right
        self.__qualname__ = f"({left.__qualname__} & {right.__qualname__})"

    def is_terminated(self, state: OptimizationState) -> bool:
        if not self.left(state):
            return False
        return bool(self.right(state))


class _NotCondition(TerminationCondition):
    """Stop when the operand does not stop."""

    def __init__(self, child: TerminationCondition) -> None:
        self.child = child
        self.__qualname__ = f"~{child.__qualname__}"

    def is_terminated(self, state: OptimizationState) -> bool:
        return not self.child(state)


def _fe_total(condition: _Any) -> int | None:
    """Return the evaluation bound a termination condition determines, if known."""
    kind = type(condition)
    if (
        isinstance(condition, Termination)
        and kind.is_terminated is Termination.is_terminated
    ):
        known = [_fe_total(part) for part in condition.conditions]
        known = [value for value in known if value is not None]
        return min(known) if known else None
    if kind is _MaxFe:
        return int(condition.value)
    if kind in (_OrCondition, _AndCondition):
        both = [_fe_total(condition.left), _fe_total(condition.right)]
        known = [value for value in both if value is not None]
        if kind is _OrCondition:
            return min(known) if known else None
        return max(known) if len(known) == 2 else None
    return None


def _known_max_fe(termination: _Any, problem: _Any) -> int | None:
    """Return the smallest evaluation bound from *termination* and *problem*."""
    known = [_fe_total(termination)]
    while problem is not None:
        known.append(getattr(problem, "hard_max_fe", None))
        problem = getattr(problem, "source", None)
    values = [value for value in known if value is not None]
    return min(values) if values else None


# Built-in termination condition factories


@register("termination.max_fe")
def max_fe(value: int | float) -> TerminationCondition:
    """
    Create a termination condition based on maximum function evaluations.

    Parameters
    ----------
    value : int
        Maximum number of function evaluations.

    Returns
    -------
    TerminationCondition
        A composable condition that returns True when ``ctx.fe >= value``.

    Examples
    --------
    >>> termination = Termination(max_fe(2000))
    >>> condition = max_fe(2000) & max_gen(100)
    """
    return _MaxFe(value)


@register("termination.max_gen")
def max_gen(value: int | float) -> TerminationCondition:
    """
    Create a termination condition based on maximum generations.

    Parameters
    ----------
    value : int
        Maximum number of generations.

    Returns
    -------
    TerminationCondition
        A composable condition that returns True when ``ctx.gen >= value``.

    Examples
    --------
    >>> termination = Termination(max_gen(100))
    >>> condition = max_gen(100) | max_fe(2000)
    """
    return _MaxGen(value)


@register("termination.max_steps")
def max_steps(value: int | float) -> TerminationCondition:
    """Create a termination condition based on completed flow executions.

    Parameters
    ----------
    value : int
        Maximum number of completed flow executions.

    Returns
    -------
    TerminationCondition
        A composable condition that returns True when ``ctx.step >= value``.
    """
    return _MaxSteps(value)


@register("termination.f_target")
def f_target(value: float) -> TerminationCondition:
    """
    Create a termination condition based on a target objective value.

    Intended for single-objective problems. The direction is taken from
    ``ctx.direction`` (``-1`` for minimization, ``+1`` for maximization), so the
    condition is met when the best feasible objective found reaches ``value``
    from the correct side (``best <= value`` when minimizing, ``best >= value``
    when maximizing). Returns ``False`` while the archive is empty or holds no
    feasible row. With constraints it does not stop before the first feasible
    row, so combine it with a limit such as ``max_fe(...) | f_target(...)``;
    combining with ``&`` or ``all_of`` does not provide that limit. Feasibility
    comes from the constraint definitions, not from the search-time ``eps_cv``
    relaxation.

    Parameters
    ----------
    value : float
        Target objective value.

    Returns
    -------
    TerminationCondition
        A composable condition that returns True when the best feasible
        objective in the archive reaches ``value``.

    Examples
    --------
    >>> termination = Termination(max_fe(2000), f_target(1e-6))
    """
    return _FTarget(value)


@register("termination.stalled")
def stalled(window: int | float, tol: float = 1e-8) -> TerminationCondition:
    """
    Create a termination condition based on lack of improvement (stagnation).

    Terminates when the best feasible score (``f @ direction``, higher is
    better) has not improved by more than ``tol`` for ``window`` consecutive
    generations. Before the first feasible row appears it returns False and
    records no history; once feasible rows exist only they update the history.
    With constraints it does not stop before the first feasible row, so combine
    it with a limit such as ``max_fe(...) | stalled(...)``; combining with ``&``
    or ``all_of`` does not provide that limit. Feasibility comes from the
    constraint definitions, not from the search-time ``eps_cv`` relaxation.
    Improvement is tracked across calls using ``ctx.gen``; the returned
    condition is therefore stateful and intended to be used once per run.

    Parameters
    ----------
    window : int
        Number of generations without improvement before terminating.
    tol : float, optional
        Minimum score increase counted as an improvement, by default ``1e-8``.

    Returns
    -------
    TerminationCondition
        A composable condition that returns True after ``window`` stagnant
        generations.

    Examples
    --------
    >>> termination = Termination(max_fe(2000), stalled(20))
    """
    return _Stalled(window, tol)


__all__ = [
    "Termination",
    "TerminationCondition",
    "f_target",
    "max_fe",
    "max_gen",
    "max_steps",
    "stalled",
]

_publish_public_module("saealib", [Termination, TerminationCondition])

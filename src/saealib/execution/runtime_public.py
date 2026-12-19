"""The public runtime handle and the preparation of an optimizer copy."""

from __future__ import annotations

import copy
import types
from collections import deque
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

import numpy as np

from saealib.callback import CallbackManager, GenerationStartEvent, logging_generation
from saealib.component.config import _CONSTRUCTION_KEY, _ConstructionRecord
from saealib.component.position import Position
from saealib.component.tree import _instance_dictionary, _slot_values, build_tree
from saealib.diagnostics import Diagnostic, Severity
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.execution._optimization_parts import _explicit_problem
from saealib.execution.bindings import _fill_defaults
from saealib.execution.conversion import _convert_components
from saealib.execution.evaluator import SerialEvaluator
from saealib.execution.preparation import preparation_diagnostics
from saealib.problem import Problem

if TYPE_CHECKING:
    from saealib.component.base import Component
    from saealib.execution.driver import _Runtime
    from saealib.execution.driving import Optimizer, StepStatus
    from saealib.execution.observation import OptimizationState

__all__ = ["Runtime"]

_ATOMIC = (
    str,
    bytes,
    bytearray,
    int,
    float,
    complex,
    bool,
    range,
    slice,
    type,
    types.ModuleType,
    types.FunctionType,
    types.BuiltinFunctionType,
)
_LEAF = (*_ATOMIC, np.ndarray)


class Runtime:
    """One run prepared from an optimizer.

    A runtime drives the run's copy of the optimizer.  It evaluates nothing
    until :meth:`step`, :meth:`iterate`, or :meth:`run` asks the run to
    advance, and it exposes the run's callback manager and optimizer copy.
    Create it with :meth:`saealib.execution.driving.Optimizer.create_runtime`;
    users do not construct it directly.

    Attributes
    ----------
    callbacks : CallbackManager
        Manager that receives the run's lifecycle events.
    optimizer : Optimizer
        The run's converted optimizer copy.
    """

    __slots__ = ("_runtime",)

    def __init__(self, runtime: _Runtime) -> None:
        self._runtime = runtime

    @property
    def callbacks(self) -> CallbackManager:
        """Return the manager that receives the run's events."""
        return self._runtime.callbacks

    @property
    def optimizer(self) -> Optimizer:
        """Return the run's converted optimizer copy."""
        return self._runtime.optimization.root

    def step(self) -> StepStatus:
        """Advance the run by one step."""
        return self._runtime.step()

    def iterate(self) -> Iterator[OptimizationState]:
        """Yield the observation of every advancing publication until it ends."""
        return self._runtime.iterate()

    def run(self) -> OptimizationState:
        """Drive the run to its end and return its last observation."""
        return self._runtime.run()

    def request(self, command: Any) -> None:
        """Queue one change for the next commit point."""
        self._runtime.request(command)

    def add_controller(self, controller: Any) -> None:
        """Register one controller the commit point consults once per step."""
        self._runtime.add_controller(controller)

    def close(self) -> None:
        """Release the run's resources and bindings."""
        self._runtime.close()

    def __enter__(self) -> Runtime:
        return self

    def __exit__(self, exception_type: Any, exception: Any, traceback: Any) -> None:
        del exception_type, exception, traceback
        self._runtime.close()


def _create_runtime(
    optimizer: Component,
    *,
    seed: Any = None,
    evaluator: Any = None,
    history_channels: Any = None,
    on_rejection: str = "continue",
) -> Runtime:
    """Return a run over a prepared copy of ``optimizer``."""
    problem = _explicit_problem(optimizer)
    if problem is None:
        raise ConfigurationError(
            "the outermost optimization has no problem; pass problem to "
            "Optimizer(problem, ...)"
        )
    if evaluator is None:
        evaluator = SerialEvaluator()
    copied = _prepared_copy(optimizer, problem, evaluator=evaluator)
    channels = ("summary",) if history_channels is None else history_channels
    callbacks = CallbackManager()
    callbacks.register(GenerationStartEvent, logging_generation)
    from saealib.execution.driver import _Runtime

    return Runtime(
        _Runtime(
            copied,
            problem,
            evaluator,
            seed=seed,
            on_rejection=on_rejection,
            callbacks=callbacks,
            history_channels=channels,
        )
    )


def _mapping_child(position: Position | None, key: Any) -> Position | None:
    if position is None:
        return None
    if type(key) is str or type(key) is int:
        return position.child_key(key)
    return position


def _iter_reachable(root: Any) -> Iterator[tuple[Any, Position | None]]:
    """Yield every reachable value with its position path, or ``None``.

    The walk covers instance attributes, slots, dictionary keys and values,
    lists, tuples, sets, frozensets, deques, and the arguments kept in a
    component's construction record.  Construction-record arguments are yielded
    without a position path because they are shared values, not tree places.
    """
    seen: set[int] = set()
    stack: list[tuple[Any, Position | None]] = [(root, Position.root())]
    while stack:
        value, position = stack.pop()
        if value is None or isinstance(value, _LEAF):
            continue
        identity = id(value)
        if identity in seen:
            continue
        seen.add(identity)
        yield value, position
        if isinstance(value, Problem):
            continue
        value_type = type(value)
        if value_type is dict:
            for key, item in reversed(list(value.items())):
                path = _mapping_child(position, key)
                stack.append((item, path))
                stack.append((key, path))
            continue
        if value_type in (list, tuple, deque):
            for index in range(len(value) - 1, -1, -1):
                path = None if position is None else position.child_index(index)
                stack.append((value[index], path))
            continue
        if value_type in (set, frozenset):
            for item in value:
                stack.append((item, position))
            continue
        construction: list[tuple[Any, Position | None]] = []
        normal: list[tuple[Any, Position | None]] = []
        old_style = callable(getattr(type(value), "_for_driver", None))
        attributes, _ = _instance_dictionary(value)
        if attributes:
            for name, attribute in list(attributes.items()):
                if name == _CONSTRUCTION_KEY:
                    if isinstance(attribute, _ConstructionRecord):
                        for argument in attribute.arguments:
                            construction.append((argument.value, None))
                    continue
                if type(name) is not str or not name.isidentifier():
                    continue
                if old_style and name == "children" and type(attribute) is dict:
                    for key, item in list(attribute.items()):
                        if type(key) is str and key.isidentifier():
                            path = (
                                None
                                if position is None
                                else position.child_attribute(key)
                            )
                        else:
                            path = _mapping_child(position, key)
                        normal.append((item, path))
                        normal.append((key, path))
                    continue
                path = None if position is None else position.child_attribute(name)
                normal.append((attribute, path))
        slots = _slot_values(value)
        for name, attribute in list(slots.items()):
            if type(name) is str and name.isidentifier() and name != _CONSTRUCTION_KEY:
                path = None if position is None else position.child_attribute(name)
                normal.append((attribute, path))
        stack.extend(reversed(construction))
        stack.extend(reversed(normal))


def _prepared_copy(
    optimizer: Component,
    problem: Any,
    *,
    evaluator: Any = None,
) -> Any:
    """Return a filled and converted deep copy of ``optimizer``."""
    memo: dict[int, Any] = {}
    if isinstance(problem, Problem):
        memo[id(problem)] = problem
    for value, _ in _iter_reachable(optimizer):
        if isinstance(value, Problem):
            memo.setdefault(id(value), value)
    if evaluator is not None:
        memo.setdefault(id(evaluator), evaluator)
    try:
        copied = copy.deepcopy(optimizer, memo)
    except Exception as error:
        target = _failing_object(error, copy_failure=True)
        position = _position_of(optimizer, target)
        message = (
            f"the optimizer cannot be copied at {_where(position)}: "
            f"{type(error).__name__}: {error}"
        )
        diagnostic = _error_diagnostic(message, position, "component_protocol_mismatch")
        raise ConfigurationError(
            message, code=diagnostic.code, diagnostics=(diagnostic,)
        ) from error
    try:
        _fill_defaults(copied, problem)
    except Exception as error:
        diagnostics = _error_diagnostics(error, "filling defaults")
        first = diagnostics[0]
        raise ConfigurationError(
            str(error) if str(error) else first.message,
            code=first.code,
            diagnostics=diagnostics,
        ) from error
    try:
        return _convert_components(copied, problem=problem)
    except Exception as error:
        target = _failing_object(error, copy_failure=False)
        position = _position_of(copied, target)
        message = (
            f"converting the optimizer failed at {_where(position)}: "
            f"{type(error).__name__}: {error}"
        )
        diagnostic = _error_diagnostic(message, position, "component_protocol_mismatch")
        raise ConfigurationError(
            message, code=diagnostic.code, diagnostics=(diagnostic,)
        ) from error


def _inspect_diagnostics(
    optimizer: Component, evaluator: Any = None
) -> tuple[Diagnostic, ...]:
    """Return the preparation diagnostics of a prepared optimizer copy."""
    problem = _explicit_problem(optimizer)
    if problem is None:
        return (
            Diagnostic(
                severity=Severity.ERROR,
                code="missing_required_component",
                message=(
                    "problem is not set for the outermost optimization; pass "
                    "problem to Optimizer(problem, ...)."
                ),
                path=Position.root(),
                resolutions=("Pass problem to Optimizer(problem, ...).",),
            ),
        )
    if evaluator is None:
        evaluator = SerialEvaluator()
    try:
        copied = _prepared_copy(optimizer, problem, evaluator=evaluator)
        _, diagnostics = preparation_diagnostics(copied, problem, evaluator=evaluator)
        return diagnostics
    except (ConfigurationError, ValidationError) as error:
        existing = tuple(
            diagnostic
            for diagnostic in getattr(error, "diagnostics", ())
            if isinstance(diagnostic, Diagnostic)
        )
        if existing:
            return existing
        position, message = _message_position(str(error))
        return (
            _error_diagnostic(
                message,
                position,
                getattr(error, "code", None) or "missing_required_component",
            ),
        )


def _describe_optimizer(optimizer: Component) -> list[dict[str, str | None]]:
    """Return the component tree rows of a prepared optimizer copy."""
    problem = _explicit_problem(optimizer)
    if problem is None:
        raise ConfigurationError(
            "the outermost optimization has no problem; pass problem to "
            "Optimizer(problem, ...)"
        )
    copied = _prepared_copy(optimizer, problem)
    try:
        return build_tree(copied).describe()
    except ValidationError as error:
        raise ConfigurationError(str(error)) from error


def _failing_object(error: BaseException, *, copy_failure: bool) -> Any:
    candidate: Any = None
    traceback = error.__traceback__
    while traceback is not None:
        frame = traceback.tb_frame
        filename = frame.f_code.co_filename.replace("\\", "/")
        if copy_failure and filename.endswith("/copy.py"):
            value = frame.f_locals.get("x")
            if value is not None:
                candidate = value
        if (
            copy_failure
            and frame.f_code.co_name == "__deepcopy__"
            and "self" in frame.f_locals
        ):
            candidate = frame.f_locals["self"]
        if not copy_failure and filename.endswith("/execution/conversion.py"):
            value = frame.f_locals.get("value")
            if value is not None:
                candidate = value
        traceback = traceback.tb_next
    return candidate


def _position_of(root: Any, target: Any) -> Position:
    if target is None:
        return Position.root()
    try:
        return build_tree(root).position_of(target)
    except Exception:
        pass
    for value, position in _iter_reachable(root):
        if value is target and position is not None:
            return position
    return Position.root()


def _where(position: Position) -> str:
    text = str(position)
    return text if text else "<root>"


def _error_diagnostic(message: str, position: Position, code: str) -> Diagnostic:
    return Diagnostic(
        severity=Severity.ERROR,
        code=code,
        message=message,
        path=position,
    )


def _error_diagnostics(error: Exception, action: str) -> tuple[Diagnostic, ...]:
    existing = tuple(
        diagnostic
        for diagnostic in getattr(error, "diagnostics", ())
        if isinstance(diagnostic, Diagnostic)
    )
    if existing:
        return existing
    position, message = _message_position(str(error))
    if position == Position.root() and action:
        message = f"{action} failed: {message}"
    return (
        _error_diagnostic(
            message,
            position,
            getattr(error, "code", None) or "missing_required_component",
        ),
    )


def _message_position(message: str) -> tuple[Position, str]:
    prefix, separator, rest = message.partition(": ")
    if separator:
        try:
            position = Position.parse(prefix)
        except Exception:
            position = None
        if position is not None:
            return position, rest
    return Position.root(), message

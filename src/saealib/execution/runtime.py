"""The public runtime handle and the preparation of an optimizer copy."""

from __future__ import annotations

import copy
import types
import warnings
from collections import deque
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

import numpy as np

from saealib._public_module import _publish_public_module
from saealib.callback import CallbackManager, GenerationStartEvent, logging_generation
from saealib.component.config import _CONSTRUCTION_KEY, _ConstructionRecord
from saealib.component.position import Attribute, Index, Key, Position
from saealib.component.tree import _instance_dictionary, _slot_values, build_tree
from saealib.diagnostics import Diagnostic, Severity
from saealib.evaluator import Serial
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.execution._composition_defaults import _fill_defaults
from saealib.execution._optimization_parts import (
    _carries_optimization_role,
    _explicit_problem,
    _optimization_parts,
)
from saealib.execution.commit import same_evaluated_problem
from saealib.execution.preparation import (
    _configuration_error,
    _preparation_diagnostics,
    preparation_diagnostics,
)
from saealib.problem import Problem
from saealib.result import Result, _result_from_observation

if TYPE_CHECKING:
    from saealib.component.base import Component
    from saealib.execution._step_execution import (
        _HistoryEntry,
        _Runtime,
    )
    from saealib.execution.observation import OptimizationState
    from saealib.execution.optimizer import (
        Optimizer,
    )
    from saealib.execution.step_status import (
        StepStatus,
    )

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

    A runtime advances the run's copy of the optimizer.  It evaluates nothing
    until :meth:`step`, :meth:`iterate`, or :meth:`run` asks the run to
    advance, and it exposes the run's callback manager and optimizer copy.
    Create it with :meth:`saealib.execution.optimizer.Optimizer.create_runtime`;
    users do not construct it directly.

    Attributes
    ----------
    callbacks : CallbackManager
        Manager that receives the run's lifecycle events.
    optimizer : Optimizer
        The run's prepared optimizer copy.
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
        """Return the run's prepared optimizer copy."""
        return self._runtime.optimization.root

    def step(self) -> StepStatus:
        """Advance the run by one step."""
        return self._runtime.step()

    def iterate(self) -> Iterator[OptimizationState]:
        """Yield the observation of every advancing publication until it ends."""
        return self._runtime.iterate()

    def run(self) -> OptimizationState:
        """Run to its end and return its last observation."""
        return self._runtime.run()

    def result(self, optimizer: Any = None) -> Result:
        """Return the result of the outermost or another run-long optimization.

        Parameters
        ----------
        optimizer : Optimizer or None, optional
            Another optimization that lives for the whole run, such as an
            island or one held by a custom component.  It may be the object the
            run was copied from or one in :attr:`optimizer`.  ``None`` selects
            the outermost optimization.

        Returns
        -------
        Result
            The optimization's current and final result, with its recorded
            history when it has one.

        Notes
        -----
        When the main archive has no true answer inside the bounds, the result
        has ``x`` and ``f`` set to ``None``, ``feasible`` set to ``False``, an
        empty ``pareto_archive``, and emits one ``RuntimeWarning`` naming the
        first skipped evaluation failure when there is one.
        """
        if optimizer is None:
            target = self._runtime.optimization
        else:
            target = self._optimization_for_result(optimizer)
        observation = target.observation
        cause = target._skipped_failure
        if (
            len(observation.archive) == 0
            and getattr(target.root, "strategy", None) is None
        ):
            merged, child_cause = self._merged_child_observation(target)
            if merged is not None:
                observation = merged
            elif cause is None:
                cause = child_cause
        return _result_from_observation(
            observation, history=target.history, cause=cause
        )

    def _collect_result_children(
        self, target: Any, tree: Any, optimizations: dict[Position, Any]
    ) -> list[Any]:
        """Collect evaluating descendants of a strategy-less optimization."""
        collected: list[Any] = []
        for position in tree:
            child = optimizations.get(position)
            if child is None:
                continue
            parent = tree.parent_of(position)
            while parent is not None and parent not in optimizations:
                parent = tree.parent_of(parent)
            if parent != target.position:
                continue
            if (
                getattr(child.root, "strategy", None) is None
                and len(child.published.archive) == 0
            ):
                nested = self._collect_result_children(child, tree, optimizations)
                if nested:
                    collected.extend(nested)
                    continue
            if int(child.observation.fe) > 0:
                collected.append(child)
        return collected

    def _merged_child_observation(
        self, target: Any
    ) -> tuple[Any | None, BaseException | None]:
        """Merge child archives, or return the first skipped failure if empty."""
        tables = self._runtime._tables
        children = self._collect_result_children(
            target, tables.tree, tables.optimizations
        )
        if not children:
            return None, None
        representative = children[0].observation
        first_problem = representative.problem
        for child in children[1:]:
            if not same_evaluated_problem(first_problem, child.observation.problem):
                raise ValidationError(
                    "Cannot merge archives of child optimizations with different "
                    "evaluation components; call runtime.result(child) for each "
                    "child optimization."
                )
        archives = [child.published.archive for child in children]
        total_fe = tables.ledger.published_charges(
            target.observation, (child.observation for child in children)
        )
        if all(len(archive) == 0 for archive in archives):
            cause = next(
                (
                    child._skipped_failure
                    for child in children
                    if child._skipped_failure is not None
                ),
                None,
            )
            return None, cause
        non_empty = [archive for archive in children if len(archive.published.archive)]
        archives = [child.published.archive for child in non_empty]
        merged = archives[0].empty_like(
            capacity=max(sum(len(archive) for archive in archives), 1)
        )

        merged._extend_internal(archives[0], preserve_ids=True)
        seen_ids = {int(cid) for cid in merged.get_array("id")}
        id_remap: dict[int, int] = {}
        deduplicate = getattr(merged, "duplicate_policy", "keep_first") != "append"
        for archive in archives[1:]:
            archive_ids = np.asarray(archive.get_array("id"), dtype=np.int64)
            matches = (
                merged._first_point_matches(merged.genomes, archive.genomes)
                if deduplicate and len(merged)
                else np.full(len(archive), -1, dtype=np.intp)
            )
            keep: list[int] = []
            for idx, cid in enumerate(archive_ids):
                candidate_id = int(cid)
                if candidate_id in seen_ids:
                    continue
                match = int(matches[idx]) if deduplicate else -1
                if match >= 0:
                    existing_id = int(merged.get_array("id")[match])
                    id_remap[candidate_id] = existing_id
                    continue
                keep.append(int(idx))
                id_remap[candidate_id] = candidate_id
            if not keep:
                continue
            keep_array = np.asarray(keep, dtype=np.intp)
            subset = archive.extract(keep_array)
            merged._extend_internal(subset, preserve_ids=True)
            seen_ids.update(int(archive_ids[idx]) for idx in keep)
        for archive in archives:
            for source_id, target_id in getattr(archive, "_aliases", {}).items():
                resolved, _ = archive._resolved_alias(int(target_id))
                if resolved not in archive._present_ids:
                    resolved = int(target_id)
                mapped = id_remap.get(resolved, resolved)
                merged._record_alias(int(source_id), int(mapped))
        for old_id, new_id in id_remap.items():
            if old_id != new_id:
                merged._record_alias(int(old_id), int(new_id))
        aggregators = [
            getattr(child.root, "violation_aggregator", None) for child in children
        ]
        if not all(_same_aggregator(aggregators[0], item) for item in aggregators[1:]):
            from saealib.execution._violation_values import rederive_collection_cv
            from saealib.problem._view import _unwrap_problem

            warnings.warn(
                "island aggregators differ; merged archive cv uses the default sum",
                RuntimeWarning,
                stacklevel=2,
            )
            rederive_collection_cv(
                merged,
                constraints=_unwrap_problem(first_problem).constraints,
                aggregator=None,
                true_only=False,
            )
        return (
            target.observation._with_merged_archive(
                merged,
                total_fe,
                representative,
            ),
            None,
        )

    @property
    def histories(self) -> tuple[_HistoryEntry, ...]:
        """Return the recorded optimization histories of the run.

        Each entry has ``position``, ``step``, ``key``, and ``history``.
        ``step`` is the outer run step and ``key`` the ``branch`` or ``solve``
        call key of a short-lived copy; both are ``None`` for an optimization
        that lives for the whole run.
        """
        return tuple(self._runtime._histories)

    def _optimization_for_result(self, optimizer: Any) -> Any:
        """Resolve one optimizer object to the run's optimization state."""
        tree = self._runtime.tree
        parts = _optimization_parts(tree)
        try:
            position = tree.position_of(optimizer)
        except KeyError:
            position = None
        if position is not None and position in parts and tree[position] is optimizer:
            return self._runtime._optimization_for_component(optimizer)
        if position is None:
            original = self._runtime._original_optimizations.get(id(optimizer))
            if original is not None and original[0] is optimizer:
                _original_object, copied_component, original_position = original
                if (
                    original_position in parts
                    and tree[original_position] is copied_component
                ):
                    return self._runtime._optimization_for_component(copied_component)
                raise ConfigurationError(
                    f"the optimization built from this object is no longer placed at "
                    f"{original_position}",
                    code="component_unbound",
                )
        raise ConfigurationError(
            "runtime.result(optimizer) needs an optimization of this run that "
            "lives for the whole run: pass runtime.optimizer, one of its islands "
            "or component-held optimizations, or the optimizer passed to "
            "create_runtime; a nested optimization copy made by branch()/solve() "
            "is not part of the run",
            code="component_unbound",
        )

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


def _same_aggregator(first: Any, second: Any) -> bool:
    if first is second:
        return True
    if first is None or second is None or type(first) is not type(second):
        return False
    try:
        return bool(first._criterion_key() == second._criterion_key())
    except Exception:
        return False


def _value_at_position(root: Any, position: Position) -> Any:
    """Return the value the original object holds at ``position``, if any."""
    value = root
    for segment in position.parts:
        if type(segment) is Attribute:
            attributes, _ = _instance_dictionary(value)
            if attributes is not None and segment.name in attributes:
                value = attributes[segment.name]
                continue
            slots = _slot_values(value)
            if segment.name not in slots:
                return None
            value = slots[segment.name]
        elif type(segment) is Index:
            if type(value) not in (list, tuple) or segment.value >= len(value):
                return None
            value = value[segment.value]
        elif type(segment) is Key:
            if type(value) is not dict or segment.value not in value:
                return None
            value = value[segment.value]
        else:
            return None
    return value


def _original_optimizations(
    optimizer: Component, prepared_tree: Any
) -> dict[int, tuple[Any, Any, Position]]:
    """Map the user's optimization objects to their copies and positions."""
    found: dict[int, tuple[Any, Any, Position]] = {}
    for position in _optimization_parts(prepared_tree):
        candidate = _value_at_position(optimizer, position)
        if candidate is None or not _carries_optimization_role(candidate):
            continue
        found[id(candidate)] = (candidate, prepared_tree[position], position)
    return found


def _warn_preparation(diagnostics: Any) -> None:
    """Emit the actionable preparation warnings before the first evaluation."""
    seen: set[tuple[str, str, str]] = set()
    for diagnostic in diagnostics:
        if (
            diagnostic.severity is not Severity.WARNING
            or diagnostic.code == "uninferable_attribute"
        ):
            continue
        key = (str(diagnostic.path), diagnostic.code, diagnostic.message)
        if key in seen:
            continue
        seen.add(key)
        warnings.warn(
            f"{diagnostic.path}: {diagnostic.code}: {diagnostic.message}",
            RuntimeWarning,
            stacklevel=4,
        )


def _create_runtime(
    optimizer: Component,
    *,
    seed: Any = None,
    evaluator: Any = None,
    record: Any = None,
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
        evaluator = Serial()
    copied = _prepared_copy(optimizer, problem, evaluator=evaluator)
    warnable: list[Any] = []
    tree, diagnostics = _preparation_diagnostics(
        copied, problem, evaluator=evaluator, hooks=False, warnable=warnable
    )
    refusal = _configuration_error(diagnostics)
    if refusal is not None:
        raise refusal
    originals = _original_optimizations(optimizer, tree)
    tables = ("summary",) if record is None else record
    callbacks = CallbackManager()
    callbacks.register(GenerationStartEvent, logging_generation)
    from saealib.execution._step_execution import _Runtime

    runtime = _Runtime(
        copied,
        problem,
        evaluator,
        seed=seed,
        on_rejection=on_rejection,
        callbacks=callbacks,
        record=tables,
        original_optimizations=originals,
        preparation_warnings=warnable,
    )
    _warn_preparation(warnable)
    return Runtime(runtime)


def _mapping_child(position: Position | None, key: Any) -> Position | None:
    if position is None:
        return None
    if type(key) is str or type(key) is int:
        return position.child_key(key)
    return position


def _iter_reachable(
    root: Any, *, arrays: bool = False
) -> Iterator[tuple[Any, Position | None]]:
    """Yield every reachable value with its position path, or ``None``.

    The walk covers instance attributes, slots, dictionary keys and values,
    lists, tuples, sets, frozensets, deques, the elements of their subclasses,
    and the arguments kept in a component's construction record.  A container
    subclass also yields its own attributes and slots.  Construction-record
    arguments are yielded without a position path because they are shared
    values, not tree places.  With ``arrays=True``, NumPy arrays are yielded
    too and object arrays are descended into.
    """
    seen: set[int] = set()
    stack: list[tuple[Any, Position | None]] = [(root, Position.root())]
    while stack:
        value, position = stack.pop()
        if value is None:
            continue
        if isinstance(value, np.ndarray):
            if not arrays:
                continue
            identity = id(value)
            if identity in seen:
                continue
            seen.add(identity)
            yield value, position
            if value.dtype.hasobject:
                for item in reversed(list(value.flat)):
                    stack.append((item, position))
            continue
        if isinstance(value, _LEAF):
            continue
        identity = id(value)
        if identity in seen:
            continue
        seen.add(identity)
        yield value, position
        if isinstance(value, Problem):
            continue
        if isinstance(value, dict):
            for key, item in reversed(list(value.items())):
                path = _mapping_child(position, key)
                stack.append((item, path))
                stack.append((key, path))
        elif isinstance(value, (list, tuple, deque)):
            for index in range(len(value) - 1, -1, -1):
                path = None if position is None else position.child_index(index)
                stack.append((value[index], path))
        elif isinstance(value, (set, frozenset)):
            for item in value:
                stack.append((item, position))
        construction: list[tuple[Any, Position | None]] = []
        normal: list[tuple[Any, Position | None]] = []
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
                path = None if position is None else position.child_attribute(name)
                normal.append((attribute, path))
        slots = _slot_values(value)
        for name, attribute in list(slots.items()):
            if type(name) is str and name.isidentifier() and name != _CONSTRUCTION_KEY:
                path = None if position is None else position.child_attribute(name)
                normal.append((attribute, path))
        stack.extend(reversed(construction))
        stack.extend(reversed(normal))


def _pin_problem(memo: dict[int, Any], problem: Any) -> None:
    node = problem
    seen: set[int] = set()
    while node is not None and id(node) not in seen:
        seen.add(id(node))
        memo[id(node)] = node
        node = getattr(node, "source", None)


def _pin_reachable_problems(memo: dict[int, Any], root: Any) -> None:
    for value, _ in _iter_reachable(root):
        if isinstance(value, Problem):
            _pin_problem(memo, value)


def _deepcopy_preserving_readonly(value: Any, memo: dict[int, Any]) -> Any:
    """Deep-copy ``value`` and keep read-only NumPy arrays read-only.

    ``copy.deepcopy`` creates writable copies of NumPy arrays even when the
    original is read-only.  Keeping the flag lets boundary snapshots skip these
    constant arrays in the run's copy as well.
    """
    readonly = [
        id(item)
        for item, _ in _iter_reachable(value, arrays=True)
        if isinstance(item, np.ndarray) and not item.flags.writeable
    ]
    copied = copy.deepcopy(value, memo)
    for marker in readonly:
        target = memo.get(marker)
        if isinstance(target, np.ndarray) and target.flags.writeable:
            target.setflags(write=False)
    return copied


def _prepared_copy(
    optimizer: Component,
    problem: Any,
    *,
    evaluator: Any = None,
) -> Any:
    """Return a filled deep copy of ``optimizer``.

    Every reachable ``Problem`` and its ``source`` chain is shared rather than
    copied.
    """
    memo: dict[int, Any] = {}
    _pin_problem(memo, problem)
    _pin_reachable_problems(memo, optimizer)
    if evaluator is not None:
        memo.setdefault(id(evaluator), evaluator)
    try:
        copied = _deepcopy_preserving_readonly(optimizer, memo)
    except Exception as error:
        target = _failing_object(error)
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
    return copied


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
        evaluator = Serial()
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


def _failing_object(error: BaseException) -> Any:
    candidate: Any = None
    traceback = error.__traceback__
    while traceback is not None:
        frame = traceback.tb_frame
        filename = frame.f_code.co_filename.replace("\\", "/")
        if filename.endswith("/copy.py"):
            value = frame.f_locals.get("x")
            if value is not None:
                candidate = value
        if frame.f_code.co_name == "__deepcopy__" and "self" in frame.f_locals:
            candidate = frame.f_locals["self"]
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


_publish_public_module("saealib", [Runtime])

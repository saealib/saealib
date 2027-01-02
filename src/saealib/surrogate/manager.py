"""Fit every target column and predict candidates for one model."""

from __future__ import annotations

import contextlib
import warnings
import weakref
from collections.abc import Callable, Mapping, Sequence
from typing import Any, ClassVar, NamedTuple, cast

import numpy as np

from saealib._component_names import _component_name
from saealib.algorithm.base import _require_role
from saealib.component._transformed_calls import _search_transform
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.population._population import _in_bounds_rows
from saealib.registry import register
from saealib.surrogate._learning import (
    _checked_groups,
    _checked_rows,
    _split,
)
from saealib.surrogate._learning import _distances as _array_distances
from saealib.surrogate._learning_state import (
    _Learned,
    _PredictionShapeError,
    _quantity_joints,
    _take_state,
)
from saealib.surrogate._manager import (
    _MANAGER_OWNER,
    Composite,
    Global,
    Local,
    Pairwise,
    SurrogateManager,
    _call_post_fit,
    _has_post_fit,
    product_combine,
    rank_weighted_combine,
)
from saealib.surrogate._prediction import (
    _CONSTRAINT_TARGET,
    _OBJECTIVE_TARGET,
    PredictedQuantity,
    SurrogatePrediction,
)
from saealib.surrogate.accuracy_evaluator import (
    AccuracyEvaluator,
    SurrogateAccuracy,
)
from saealib.surrogate.base import Surrogate
from saealib.surrogate.fit_scope import (
    FitScope,
    PerCandidate,
    Shared,
)
from saealib.surrogate.rows import (
    AllRows,
    RowSelector,
)
from saealib.surrogate.training_set import (
    Data,
    F,
    G,
    _collection_features,
    _learned_constraint_indices,
    _warn_excluded_target_rows,
)


class _TargetSpec(NamedTuple):
    quantity_name: str
    kind: str
    quantity: Callable[[int], Any]
    count: Callable[[Any], int]
    indices: Callable[[Any], tuple[int, ...]]
    column: str
    objective: bool


class _Column(NamedTuple):
    name: str
    quantity_name: str
    kind: str
    quantity: Any
    objective: int | None
    constraint: int | None


class _FitColumn(NamedTuple):
    quantity_name: str


class _TargetInfo(NamedTuple):
    name: str
    levels: Any = None


class _Table(NamedTuple):
    specs: tuple[_TargetSpec, ...]
    columns: tuple[_Column, ...]
    names: list[str]
    kinds: list[str]
    accuracy: list[bool]
    column_objectives: tuple[int | None, ...]
    constraint_indices: tuple[int | None, ...]
    x: np.ndarray
    f: np.ndarray
    y: np.ndarray
    in_bounds: np.ndarray
    population_x: np.ndarray | None


def _objective_count(problem: Any) -> int:
    return int(problem.n_obj)


def _constraint_count(problem: Any) -> int:
    return len(problem.constraints or ())


def _objective_indices(problem: Any) -> tuple[int, ...]:
    return tuple(range(int(problem.n_obj)))


_TARGETS: Mapping[str, _TargetSpec] = {
    "f": _TargetSpec(
        "objective",
        _OBJECTIVE_TARGET,
        F,
        _objective_count,
        _objective_indices,
        "f",
        True,
    ),
    "g": _TargetSpec(
        "constraint",
        _CONSTRAINT_TARGET,
        G,
        _constraint_count,
        _learned_constraint_indices,
        "g",
        False,
    ),
}


def _fit_scope_of(value: Any) -> FitScope:
    if value is None or value == "shared":
        return Shared()
    if value == "candidate":
        return PerCandidate()
    return cast(FitScope, _require_role(value, "fit_scope", owner=_MANAGER_OWNER))


def _row_selector_of(value: Any) -> RowSelector:
    if value is None:
        return AllRows()
    return cast(RowSelector, _require_role(value, "row_selector", owner=_MANAGER_OWNER))


def _configure_targeted(
    manager: Any,
    surrogate: Any,
    targets: Any,
    *,
    rows: RowSelector,
    fit_scope: FitScope,
    accuracy_evaluator: AccuracyEvaluator | None,
) -> None:
    manager.surrogate = cast(
        Surrogate, _require_role(surrogate, "surrogate", owner=_MANAGER_OWNER)
    )
    if targets is None:
        raise ValidationError(f"{_component_name(manager)} needs targets")
    specs = []
    for target in targets:
        try:
            spec = _TARGETS[target]
        except (KeyError, TypeError) as error:
            raise ValidationError(
                f"targets currently accepts 'f' and 'g', got {target!r}"
            ) from error
        specs.append(spec)
    if not specs:
        raise ValidationError(f"{_component_name(manager)} needs at least one target")
    manager.targets = list(targets)
    if len(set(manager.targets)) != len(manager.targets):
        raise ValidationError(
            f"targets must not repeat an entry, got {manager.targets!r}"
        )
    manager._target_declarations = tuple(specs)
    manager.rows = rows
    manager.fit_scope = fit_scope
    if accuracy_evaluator is not None and not manager.fit_scope.one_fit:
        raise ConfigurationError(
            f"{_component_name(manager.fit_scope)} does not have one_fit=True, so "
            "accuracy_evaluator cannot be used with it; use a fit_scope with "
            "one_fit=True or omit accuracy_evaluator"
        )
    if accuracy_evaluator is not None and not any(
        spec.quantity(0).accuracy_target for spec in specs
    ):
        raise ConfigurationError(
            f"{_component_name(manager)} cannot use accuracy_evaluator: "
            f"targets={manager.targets!r} have no accuracy target; "
            "include 'f' or omit accuracy_evaluator"
        )
    manager.accuracy_evaluator = accuracy_evaluator
    manager.predicts = {
        spec.quantity_name: spec.kind for spec in manager._target_declarations
    }


def _quantity_kind_of(manager: Any, name: str) -> str | None:
    kinds = {spec.quantity_name: spec.kind for spec in manager._target_declarations}
    if name in kinds:
        return kinds[name]
    if name == "objective":
        return ""
    return None


def _columns_for_specs(specs: Sequence[_TargetSpec], problem: Any) -> list[_Column]:
    columns: list[_Column] = []
    for spec in specs:
        for index in spec.indices(problem):
            columns.append(
                _Column(
                    f"{spec.column}[{index}]",
                    spec.quantity_name,
                    spec.kind,
                    spec.quantity(index),
                    index if spec.objective else None,
                    None if spec.objective else index,
                )
            )
    return columns


def _target_columns(
    manager: Any, problem: Any
) -> tuple[tuple[str, str, str, bool], ...]:
    columns: list[tuple[str, str, str, bool]] = []
    for spec in manager._target_declarations:
        for index in spec.indices(problem):
            columns.append(
                (
                    f"{spec.column}[{index}]",
                    spec.quantity_name,
                    spec.kind,
                    bool(spec.quantity(index).accuracy_target),
                )
            )
    return tuple(columns)


def _target_quantity_counts(manager: Any, problem: Any) -> dict[str, int]:
    counts: dict[str, int] = {}
    for spec in manager._target_declarations:
        counts[spec.quantity_name] = counts.get(spec.quantity_name, 0) + spec.count(
            problem
        )
    return counts


def _accepted_fit_answer(answer: Any) -> bool:
    return answer is True or answer is None


def _refused_fit_answer(answer: Any) -> bool:
    return isinstance(answer, str) and bool(answer)


class _FitDecision(NamedTuple):
    kind: str
    answer: Any = None
    reason: str | None = None
    error: BaseException | None = None
    fallback: bool = False


class _ConstraintShapeFallbackError(Exception):
    """The default manager saw objective-only predictions for constrained targets."""


_CONSTRAINT_FALLBACK_ADVICE = (
    "Use surrogate.manager.Local(model) to keep objective-only learning without the "
    "warning, or surrogate.PerObjective([...]) to learn the constraints too."
)


def _allows_constraint_fallback(manager: Any) -> bool:
    from saealib.surrogate._manager import _has_library_targets

    return _has_library_targets(manager)


def _check_fit_targets(
    surrogate: Any,
    items: Sequence[Any],
    objective_items: Sequence[Any],
    n_features: int | None,
    *,
    allow_fallback: bool,
) -> _FitDecision:
    try:
        answer = surrogate.check_fit(Data(n_features=n_features, targets=tuple(items)))
    except Exception as error:
        return _FitDecision("error", error=error)
    if _accepted_fit_answer(answer):
        return _FitDecision("accepted", answer=answer)
    if not _refused_fit_answer(answer):
        return _FitDecision("invalid", answer=answer)
    fallback = False
    if allow_fallback and objective_items:
        try:
            objective_answer = surrogate.check_fit(
                Data(n_features=n_features, targets=tuple(objective_items))
            )
        except Exception:
            objective_answer = None
        else:
            fallback = _accepted_fit_answer(objective_answer)
    return _FitDecision("refused", answer=answer, reason=str(answer), fallback=fallback)


def _rows_fit_reason(surrogate: Any, train_x: np.ndarray, n_columns: int) -> str | None:
    """Return why ``surrogate`` cannot fit these rows, or None when it can."""
    answer = surrogate._check_training_rows(train_x, n_columns)
    if answer is True or answer is None:
        return None
    if isinstance(answer, str) and answer:
        return answer
    return None


def _selection_data(
    x: np.ndarray,
    f: np.ndarray,
    indexes: np.ndarray,
    candidates: Any,
    population_x: np.ndarray | None,
) -> Data:
    """Return the data a row selector sees on ``indexes``."""
    here = x[indexes]

    def distances_to(points: Any) -> np.ndarray:
        return _array_distances(here, points)

    return Data(
        x=here,
        f=f[indexes],
        distances=distances_to,
        candidates=candidates,
        population_x=population_x,
    )


def _fit_plan(
    manager: Any, table: _Table, candidates: Any
) -> list[tuple[list[int], np.ndarray, np.ndarray]]:
    """Return the output groups and the rows the model would fit for each."""
    x = np.asarray(table.x, dtype=float)
    y = table.y
    ok = np.isfinite(y) & np.all(np.isfinite(x), axis=1)[:, None]
    groups = _split(
        ok, not bool(getattr(manager.surrogate, "independent_outputs", False))
    )
    planned: list[tuple[list[int], np.ndarray, np.ndarray]] = []
    for cols, usable in groups:
        at = np.flatnonzero(usable)
        data = _selection_data(x, table.f, at, candidates, table.population_x)
        local = _checked_rows(manager.rows.select(data), len(at))
        planned.append((list(cols), at, at[local]))
    return planned


def _unlearnable_constraints_reason(
    surrogate: Any,
    columns: Sequence[_Column],
    x: np.ndarray,
    y: np.ndarray,
    plans: Sequence[Sequence[tuple[list[int], np.ndarray, np.ndarray]]],
) -> str | None:
    """Return why the constraint columns cannot be fitted from selected rows."""
    constraint_positions = [
        index
        for index, column in enumerate(columns)
        if column.quantity_name == _CONSTRAINT_TARGET
    ]
    if not constraint_positions:
        return None
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(y) & np.all(np.isfinite(x), axis=1)[:, None]
    together = not bool(getattr(surrogate, "independent_outputs", False))
    no_finite_constraint = all(
        not bool(np.any(ok[:, index])) for index in constraint_positions
    )
    for cols, usable in _split(ok, together):
        if not any(
            columns[index].quantity_name == _CONSTRAINT_TARGET for index in cols
        ):
            continue
        rows = np.flatnonzero(usable)
        if not len(rows):
            if no_finite_constraint:
                return "the constraint targets contain no finite values"
            if together and len(constraint_positions) > 1:
                return "no rows have finite values in every learned target column"
            names = ", ".join(columns[index].name for index in cols)
            return f"no finite rows are available for {names}"
    for planned in plans:
        for cols, _at, pick in planned:
            if not any(
                columns[index].quantity_name == _CONSTRAINT_TARGET for index in cols
            ):
                continue
            if not len(pick):
                continue
            reason = _rows_fit_reason(surrogate, x[pick], len(cols))
            if reason is not None:
                return reason
    return None


def _target_decision(
    surrogate: Any,
    columns: Sequence[_Column],
    n_features: int | None,
    *,
    allow_fallback: bool,
) -> _FitDecision:
    """Decide whether the target columns can be fitted by shape and kind."""
    items = tuple(_TargetInfo(column.name) for column in columns)
    objective_columns = [
        column for column in columns if column.quantity_name == _OBJECTIVE_TARGET
    ]
    constraint_columns = [
        column for column in columns if column.quantity_name == _CONSTRAINT_TARGET
    ]
    objective_items = tuple(_TargetInfo(column.name) for column in objective_columns)
    decision = _check_fit_targets(
        surrogate,
        items,
        objective_items,
        n_features,
        allow_fallback=allow_fallback,
    )
    if decision.kind in ("error", "invalid"):
        return decision
    if decision.kind == "refused":
        if (
            allow_fallback
            and decision.fallback
            and objective_items
            and constraint_columns
        ):
            return _FitDecision(
                "fallback",
                answer=decision.answer,
                reason=decision.reason,
                fallback=True,
            )
        if not allow_fallback and objective_items and constraint_columns:
            return _FitDecision(
                "refused",
                answer=decision.answer,
                reason=f"{decision.reason}. {_CONSTRAINT_FALLBACK_ADVICE}",
            )
        return decision
    return decision


def _warn_constraint_fallback(manager: Any, reason: str) -> None:
    memory = getattr(manager, "_constraint_fallback_warning_memory", None)
    if memory is not None and memory.matches(manager.surrogate):
        return
    manager._constraint_fallback_warning_memory = _FallbackModelMemory(
        manager.surrogate
    )
    warnings.warn(
        f"{_component_name(manager)} cannot learn the problem's constraints with "
        f"{_component_name(manager.surrogate)}: {reason}; learning objective values "
        f"only. {_CONSTRAINT_FALLBACK_ADVICE}",
        RuntimeWarning,
        stacklevel=3,
    )


class _FallbackModelMemory:
    """Identify the surrogate a default manager stopped fitting constraints for."""

    __slots__ = ("_identifier", "_reference")

    def __init__(self, model: Any) -> None:
        self._identifier = id(model)
        try:
            self._reference: weakref.ReferenceType[Any] | None = weakref.ref(model)
        except TypeError:
            self._reference = None

    def matches(self, model: Any) -> bool:
        if self._reference is not None:
            return self._reference() is model
        return self._identifier == id(model)

    def __deepcopy__(self, memo: dict[int, Any]) -> _FallbackModelMemory:
        memo[id(self)] = self
        return self

    def __reduce__(self) -> tuple[Any, tuple[None]]:
        return (type(self), (None,))


def _remember_constraint_fallback(manager: Any, reason: str) -> None:
    manager._constraint_fallback_memory = _FallbackModelMemory(manager.surrogate)
    _warn_constraint_fallback(manager, reason)


def _warn_constraint_fit_failure(manager: Any, error: Exception) -> None:
    with contextlib.suppress(Warning):
        warnings.warn(
            f"{_component_name(manager)} could not fit the problem's constraints with "
            f"{_component_name(manager.surrogate)}: {error}; "
            f"{_CONSTRAINT_FALLBACK_ADVICE}",
            RuntimeWarning,
            stacklevel=3,
        )


def _rows_objectives(rows: Any, n_rows: int) -> np.ndarray:
    getter = getattr(rows, "get_array", None)
    if callable(getter):
        schema = getattr(rows, "schema", None)
        if schema is None or "f" in schema:
            try:
                values = np.asarray(getter("f"), dtype=float)
            except (AttributeError, KeyError, TypeError, ValueError):
                values = None
            if values is not None:
                if values.ndim == 1:
                    values = values[:, None]
                return values
    return np.empty((n_rows, 0), dtype=float)


def _objective_only_prediction_reason(
    columns: Sequence[_Column], cols: Sequence[int], error: _PredictionShapeError
) -> str | None:
    """Return why ``error`` means the model returned only the objective columns."""
    requested = [columns[index] for index in cols]
    objective_count = sum(
        column.quantity_name == _OBJECTIVE_TARGET for column in requested
    )
    constraint_count = len(requested) - objective_count
    if not objective_count or not constraint_count:
        return None
    got, expected = error.got, error.expected
    if (
        len(got) == 2
        and len(expected) == 2
        and got[0] == expected[0]
        and got[1] == objective_count
        and got != expected
    ):
        return (
            f"{error.model_name}.predict returned {got[1]} objective columns "
            f"although {len(requested)} objective and constraint columns were "
            "requested"
        )
    return None


def _shape_error_with_advice(error: _PredictionShapeError) -> ValidationError:
    return ValidationError(f"{error} {_CONSTRAINT_FALLBACK_ADVICE}")


def _without_constraints(table: _Table) -> _Table:
    """Return ``table`` with its constraint target columns removed."""
    keep = [
        index
        for index, column in enumerate(table.columns)
        if column.quantity_name == _OBJECTIVE_TARGET
    ]
    specs = tuple(
        spec for spec in table.specs if spec.quantity_name != _CONSTRAINT_TARGET
    )
    columns = tuple(table.columns[index] for index in keep)
    return _Table(
        specs,
        columns,
        [column.quantity_name for column in columns],
        [column.kind for column in columns],
        [bool(column.quantity.accuracy_target) for column in columns],
        tuple(column.objective for column in columns),
        tuple(column.constraint for column in columns),
        table.x,
        table.f,
        table.y[:, keep],
        table.in_bounds,
        table.population_x,
    )


def _table_of(manager: Any, archive, population, encoder) -> _Table:
    problem = manager.problem
    space = problem.space
    rows = manager.rows.source(Data(archive=archive, population=population))
    x = np.asarray(_collection_features(rows, space, encoder), dtype=float)
    declarations = tuple(manager._target_declarations)
    columns = _columns_for_specs(declarations, problem)
    if columns:
        y = np.column_stack(
            [
                np.asarray(column.quantity.values(Data(rows=rows)), dtype=float)
                for column in columns
            ]
        )
    else:
        y = np.empty((len(rows), 0), dtype=float)
    has_constraints = any(
        column.quantity_name == _CONSTRAINT_TARGET for column in columns
    )
    has_objectives = any(
        column.quantity_name == _OBJECTIVE_TARGET for column in columns
    )
    if columns and len(y) and has_constraints and has_objectives:
        decision = _target_decision(
            manager.surrogate,
            columns,
            x.shape[1] if x.ndim == 2 else None,
            allow_fallback=_allows_constraint_fallback(manager),
        )
        if decision.kind == "error" and decision.error is not None:
            raise decision.error
        if decision.fallback:
            _warn_constraint_fallback(
                manager, decision.reason or "the constraints cannot be fitted"
            )
            keep = [
                index
                for index, column in enumerate(columns)
                if column.quantity_name == _OBJECTIVE_TARGET
            ]
            columns = [columns[index] for index in keep]
            declarations = tuple(
                spec
                for spec in declarations
                if spec.quantity_name != _CONSTRAINT_TARGET
            )
            y = y[:, keep]
    specs = declarations
    f = _rows_objectives(rows, len(rows))
    names = [column.quantity_name for column in columns]
    kinds = [column.kind for column in columns]
    accuracy = [bool(column.quantity.accuracy_target) for column in columns]
    column_objectives = tuple(column.objective for column in columns)
    constraint_indices = tuple(column.constraint for column in columns)
    in_bounds = _in_bounds_rows(rows)
    population_x = (
        None
        if population is None
        else np.asarray(_collection_features(population, space, encoder), dtype=float)
    )
    return _Table(
        specs,
        tuple(columns),
        names,
        kinds,
        accuracy,
        column_objectives,
        constraint_indices,
        x,
        f,
        y,
        in_bounds,
        population_x,
    )


def _objective_fallback_accepted(
    surrogate: Any,
    columns: Sequence[_Column],
    n_features: int | None,
) -> bool:
    """Return whether ``surrogate`` accepts the objective-only target columns."""
    objectives = tuple(
        _TargetInfo(column.name)
        for column in columns
        if column.quantity_name == _OBJECTIVE_TARGET
    )
    if not objectives:
        return False
    try:
        answer = surrogate.check_fit(Data(n_features=n_features, targets=objectives))
    except Exception:
        return False
    return _accepted_fit_answer(answer)


def _apply_row_constraint_fallback(
    manager: Any,
    table: _Table,
    candidate_batches: Sequence[Any],
) -> tuple[_Table, list[list[tuple[list[int], np.ndarray, np.ndarray]]] | None]:
    """Fall back to objective-only learning when selected rows cannot fit them."""
    has_constraints = any(
        column.quantity_name == _CONSTRAINT_TARGET for column in table.columns
    )
    has_objectives = any(
        column.quantity_name == _OBJECTIVE_TARGET for column in table.columns
    )
    if not (
        has_constraints
        and has_objectives
        and len(table.y)
        and _allows_constraint_fallback(manager)
    ):
        return table, None
    memory = getattr(manager, "_constraint_fallback_memory", None)
    if memory is not None and memory.matches(manager.surrogate):
        return _without_constraints(table), None
    plans = [_fit_plan(manager, table, candidates) for candidates in candidate_batches]
    reason = _unlearnable_constraints_reason(
        manager.surrogate, table.columns, table.x, table.y, plans
    )
    if reason is None:
        return table, plans
    n_features = table.x.shape[1] if table.x.ndim == 2 else None
    if not _objective_fallback_accepted(manager.surrogate, table.columns, n_features):
        return table, plans
    _warn_constraint_fallback(manager, reason)
    return _without_constraints(table), None


def _learn_with(
    manager: Any,
    table: _Table,
    candidates,
    *,
    keep: bool,
    query: np.ndarray | None = None,
    planned: list[tuple[list[int], np.ndarray, np.ndarray]] | None = None,
):
    accuracy = table.accuracy
    column_objectives = table.column_objectives
    x = np.asarray(table.x, dtype=float)
    f, y = table.f, table.y
    in_bounds, population_x = table.in_bounds, table.population_x
    constraint_columns = [
        index
        for index, column in enumerate(table.columns)
        if column.quantity_name == _CONSTRAINT_TARGET
    ]
    if constraint_columns and len(y):
        constraint_values = y[:, constraint_columns]
        infinite = np.isinf(constraint_values).any(axis=1)
        count = int(np.count_nonzero(infinite))
        if (
            count
            and np.any(np.isfinite(constraint_values))
            and not getattr(manager, "_constraint_rows_warned", False)
        ):
            manager._constraint_rows_warned = True
            _warn_excluded_target_rows(count)
    if y.shape[1] == 0:
        if keep:
            if manager.accuracy_evaluator is not None:
                manager.last_accuracy = SurrogateAccuracy()
            learned = _Learned(manager.surrogate, [], 0)
            learned.remember(manager.surrogate)
            return learned
        if query is None:
            raise ValidationError("candidate learning needs rows to predict")
        return np.empty((len(query), 0), dtype=float), None, {}
    ok = np.isfinite(y) & np.all(np.isfinite(x), axis=1)[:, None]
    parts: list[tuple[Any, Any]] = []
    value = std = None
    joints: dict[tuple[int, ...], tuple[Any, Any]] = {}
    if not keep:
        if query is None:
            raise ValidationError("candidate learning needs rows to predict")
        value = np.full((len(query), y.shape[1]), np.nan, dtype=float)
    source, _scale = _search_transform(manager.rows, x.shape[1])

    def data_at(indexes: np.ndarray) -> Data:
        return _selection_data(x, f, indexes, candidates, population_x)

    def learn(at: np.ndarray, cols: Any, pick: np.ndarray) -> None:
        if source is not None:
            source.learn(
                y[np.ix_(at[in_bounds[at]], cols)],
                tuple(cols),
                tuple(column_objectives[column] for column in cols),
            )
        targets = y[np.ix_(pick, cols)]
        try:
            manager.surrogate.fit(x[pick], targets)
        except Exception as error:
            if _allows_constraint_fallback(manager) and any(
                column.quantity_name == _CONSTRAINT_TARGET for column in table.columns
            ):
                _warn_constraint_fit_failure(manager, error)
            raise
        if _has_post_fit(manager.surrogate):
            _call_post_fit(manager.surrogate, x[pick], targets, manager.progress)

    if planned is None:
        planned = _fit_plan(manager, table, candidates)
    missing: list[int] = []
    last_cols: list[int] = []
    last_pick = np.empty(0, dtype=np.intp)
    for cols, at, pick in planned:
        if not len(pick):
            missing.extend(cols)
            continue
        learn(at, cols, pick)
        last_cols, last_pick = cols, pick
        if keep:
            parts.append((cols, _take_state(manager.surrogate)))
        else:
            assert value is not None
            try:
                one_value, one_std, one_joint = _Learned(
                    manager.surrogate, [(cols, None)], y.shape[1]
                )(query)
            except _PredictionShapeError as error:
                reason = _objective_only_prediction_reason(table.columns, cols, error)
                if reason is None:
                    raise
                if _allows_constraint_fallback(manager):
                    raise _ConstraintShapeFallbackError(reason) from error
                raise _shape_error_with_advice(error) from error
            value[:, cols] = one_value[:, cols]
            if one_std is not None:
                if std is None:
                    std = np.full_like(value, np.nan)
                std[:, cols] = one_std[:, cols]
            joints.update(one_joint)
    if missing:
        columns = ", ".join(str(column) for column in sorted(set(missing)))
        raise ValidationError(
            f"target columns {columns} cannot be predicted because the row "
            "selector returned no rows"
        )
    if keep:
        learned = _Learned(manager.surrogate, parts, y.shape[1])
        if manager.accuracy_evaluator is not None:
            cols = [column for column, used in enumerate(accuracy) if used]
            manager.last_accuracy = SurrogateAccuracy()
            if cols:
                at = np.flatnonzero(ok[:, cols].all(axis=1))
                local = _checked_rows(manager.rows.select(data_at(at)), len(at))
                pick = at[local]
                if len(pick):
                    targets = y[np.ix_(pick, cols)]
                    if last_cols != cols or not np.array_equal(last_pick, pick):
                        learn(at, cols, pick)
                    manager.last_accuracy = manager.accuracy_evaluator.evaluate(
                        manager.surrogate, x[pick], targets
                    )
        learned.remember(manager.surrogate)
        return learned
    return value, std, joints


def _fit_targeted(manager: Any, archive, population, comparator, feature_encoder):
    del comparator
    if not manager.fit_scope.one_fit:
        return
    if manager.rows.needs_candidates:
        raise ConfigurationError(
            f"{_component_name(manager.rows)} needs candidates; give "
            'fit_scope="candidate"'
        )
    table = _table_of(manager, archive, population, feature_encoder)
    table, plans = _apply_row_constraint_fallback(manager, table, [None])
    manager._names, manager._kinds = table.names, table.kinds
    manager._fit_specs = table.specs
    manager._fit_columns = tuple(
        _FitColumn(column.quantity_name) for column in table.columns
    )
    manager._fit_constraint_indices = table.constraint_indices
    manager._learned = _learn_with(
        manager,
        table,
        None,
        keep=True,
        planned=None if plans is None else plans[0],
    )


def _prediction_quantities(
    manager: Any,
    specs: Sequence[_TargetSpec],
    names: list[str],
    constraint_indices: tuple[int | None, ...],
    value: np.ndarray,
    std: np.ndarray | None,
    joints: dict[str, tuple[Any, Any]],
    n_rows: int,
) -> dict[str, PredictedQuantity]:
    quantities: dict[str, PredictedQuantity] = {}
    problem = manager.problem
    constraint_width = len(problem.constraints or ())
    order = list(dict.fromkeys(spec.quantity_name for spec in specs))
    kinds = {spec.quantity_name: spec.kind for spec in specs}
    for quantity_name in order:
        positions = [index for index, name in enumerate(names) if name == quantity_name]
        covariance, samples = joints.get(quantity_name, (None, None))
        if quantity_name == _CONSTRAINT_TARGET:
            if constraint_width == 0:
                continue
            quantity_value = np.full((n_rows, constraint_width), np.nan, dtype=float)
            for position in positions:
                target = constraint_indices[position]
                if target is not None:
                    quantity_value[:, target] = value[:, position]
            quantity_std = None
            if std is not None:
                quantity_std = np.full((n_rows, constraint_width), np.nan, dtype=float)
                for position in positions:
                    target = constraint_indices[position]
                    if target is not None:
                        quantity_std[:, target] = std[:, position]
            if len(positions) != constraint_width:
                covariance = samples = None
            if quantity_std is not None:
                for target, constraint in enumerate(problem.constraints or ()):
                    if getattr(constraint, "computed", False):
                        quantity_std[:, target] = 0.0
            quantities[quantity_name] = PredictedQuantity(
                value=quantity_value,
                std=quantity_std,
                covariance=covariance,
                samples=samples,
                kind=kinds[quantity_name],
            )
            continue
        if not positions:
            continue
        quantity_value = value[:, positions]
        quantity_std = None if std is None else std[:, positions]
        quantities[quantity_name] = PredictedQuantity(
            value=quantity_value,
            std=quantity_std,
            covariance=covariance,
            samples=samples,
            kind=kinds[quantity_name],
        )
    return quantities


def _predict_targeted(
    manager: Any, xs, archive, refit, population, comparator, encoder
):
    q = np.asarray(xs, dtype=float)
    if manager.fit_scope.one_fit:
        learned = getattr(manager, "_learned", None)
        if refit or learned is None or not learned.still_fits(manager.surrogate):
            _fit_targeted(manager, archive, population, comparator, encoder)
        specs = manager._fit_specs
        names = manager._names
        constraint_indices = manager._fit_constraint_indices
        try:
            value, std, found = manager._learned(q)
        except _PredictionShapeError as error:
            columns = getattr(manager, "_fit_columns", ())
            reason = _objective_only_prediction_reason(
                columns, list(range(len(columns))), error
            )
            if reason is not None:
                raise _shape_error_with_advice(error) from error
            raise
        joints = _quantity_joints(manager.surrogate, names, found)
    else:
        table = _table_of(manager, archive, population, encoder)
        groups = _checked_groups(manager.fit_scope.groups(Data(candidates=q)), len(q))
        while True:
            table, plans = _apply_row_constraint_fallback(
                manager, table, [q[group] for group in groups]
            )
            specs = table.specs
            names = table.names
            constraint_indices = table.constraint_indices
            value = np.full((len(q), len(names)), np.nan, dtype=float)
            std = None
            joints: dict[str, tuple[Any, Any]] = {}
            retry = False
            for index, group in enumerate(groups):
                try:
                    values, deviations, found = _learn_with(
                        manager,
                        table,
                        q[group],
                        keep=False,
                        query=q[group],
                        planned=None if plans is None else plans[index],
                    )
                except _ConstraintShapeFallbackError as fallback:
                    _remember_constraint_fallback(manager, str(fallback))
                    table = _without_constraints(table)
                    retry = True
                    break
                quantity_joints = _quantity_joints(manager.surrogate, names, found)
                value[group] = values
                if deviations is not None:
                    if std is None:
                        std = np.full_like(value, np.nan)
                    std[group] = deviations
                if len(group) == len(q):
                    joints = quantity_joints
            if not retry:
                break
    quantities = _prediction_quantities(
        manager, specs, names, constraint_indices, value, std, joints, len(q)
    )
    return SurrogatePrediction(quantities=quantities)


@register("surrogate.manager.Single")
class Single(SurrogateManager):
    """Fit one model on full ``"f"`` and ``"g"`` targets and predict quantities.

    ``rows`` selects the learning rows and ``fit_scope`` sets ``"shared"`` or
    ``"candidate"`` learning. Custom ``RowSelector``, ``FitScope``, and
    ``check_fit`` models are accepted; custom target types and nesting in
    another manager are not supported yet.
    """

    _child_roles: ClassVar[Mapping[str, str]] = {
        "surrogate": "surrogate",
        "rows": "row_selector",
        "fit_scope": "fit_scope",
    }

    def __init__(
        self,
        surrogate: Surrogate,
        *,
        targets: Sequence[Any],
        rows: RowSelector | None = None,
        fit_scope: Any = "shared",
        accuracy_evaluator: AccuracyEvaluator | None = None,
    ) -> None:
        _configure_targeted(
            self,
            surrogate,
            targets,
            rows=_row_selector_of(rows),
            fit_scope=_fit_scope_of(fit_scope),
            accuracy_evaluator=accuracy_evaluator,
        )

    def _derived_quantity_kind(self, name: str) -> str | None:
        return _quantity_kind_of(self, name)

    def _fit(self, archive, population, comparator, feature_encoder):
        return _fit_targeted(self, archive, population, comparator, feature_encoder)

    def _predict(self, xs, archive, refit, population, comparator, encoder):
        return _predict_targeted(
            self, xs, archive, refit, population, comparator, encoder
        )


__all__ = [
    "Composite",
    "Global",
    "Local",
    "Pairwise",
    "Single",
    "SurrogateManager",
    "product_combine",
    "rank_weighted_combine",
]


def __getattr__(name: str) -> object:
    if name == "__path__":
        return []
    from saealib._migration import _missing_attribute

    raise _missing_attribute(__name__, name)

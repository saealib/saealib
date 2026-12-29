"""Fit every target column and predict candidates for one model."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, ClassVar, NamedTuple, cast

import numpy as np

from saealib.algorithms.base import _require_role
from saealib.component._transformed_calls import _search_transform
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.population.population import _in_bounds_rows
from saealib.registry import register
from saealib.surrogate._learning_state import _channel_joints, _Learned, _take_state
from saealib.surrogate.accuracy import AccuracyEvaluator, SurrogateAccuracy
from saealib.surrogate.base import Surrogate
from saealib.surrogate.learning import (
    AllRows,
    Data,
    F,
    FitScope,
    G,
    PerCandidate,
    RowSelector,
    Shared,
    _checked_groups,
    _checked_rows,
    _split,
)
from saealib.surrogate.learning import (
    _distances as _array_distances,
)
from saealib.surrogate.manager import (
    _MANAGER_OWNER,
    SurrogateManager,
    _call_post_fit,
    _has_post_fit,
)
from saealib.surrogate.prediction import (
    _CONSTRAINT_TARGET,
    _OBJECTIVE_TARGET,
    PredictionChannel,
    SurrogatePrediction,
)
from saealib.surrogate.training_set import _collection_features


class _TargetSpec(NamedTuple):
    channel: str
    kind: str
    quantity: Callable[[int], Any]
    count: Callable[[Any], int]
    column: str
    objective: bool


def _objective_count(problem: Any) -> int:
    return int(problem.n_obj)


def _constraint_count(problem: Any) -> int:
    return len(problem.constraints or ())


_TARGETS: Mapping[str, _TargetSpec] = {
    "f": _TargetSpec("objective", _OBJECTIVE_TARGET, F, _objective_count, "f", True),
    "g": _TargetSpec(
        "constraint", _CONSTRAINT_TARGET, G, _constraint_count, "g", False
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
        raise ValidationError(f"{type(manager).__name__} needs targets")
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
        raise ValidationError(f"{type(manager).__name__} needs at least one target")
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
            f"{type(manager.fit_scope).__name__} does not have one_fit=True, so "
            "accuracy_evaluator cannot be used with it; use a fit_scope with "
            "one_fit=True or omit accuracy_evaluator"
        )
    if accuracy_evaluator is not None and not any(
        spec.quantity(0).accuracy_target for spec in specs
    ):
        raise ConfigurationError(
            f"{type(manager).__name__} cannot use accuracy_evaluator: "
            f"targets={manager.targets!r} have no accuracy target; "
            "include 'f' or omit accuracy_evaluator"
        )
    manager.accuracy_evaluator = accuracy_evaluator
    manager.predicts = {
        spec.channel: spec.kind for spec in manager._target_declarations
    }


def _channel_kind_of(manager: Any, name: str) -> str | None:
    kinds = {spec.channel: spec.kind for spec in manager._target_declarations}
    if name in kinds:
        return kinds[name]
    if name == "objective":
        return ""
    return None


def _columns_of(manager: Any) -> list[tuple[str, str, Any, int | None]]:
    problem = manager.problem
    columns: list[tuple[str, str, Any, int | None]] = []
    for spec in manager._target_declarations:
        columns.extend(
            (
                spec.channel,
                spec.kind,
                spec.quantity(index),
                index if spec.objective else None,
            )
            for index in range(spec.count(problem))
        )
    return columns


def _target_columns(
    manager: Any, problem: Any
) -> tuple[tuple[str, str, str, bool], ...]:
    columns: list[tuple[str, str, str, bool]] = []
    for spec in manager._target_declarations:
        columns.extend(
            (
                f"{spec.column}[{index}]",
                spec.channel,
                spec.kind,
                bool(spec.quantity(index).accuracy_target),
            )
            for index in range(spec.count(problem))
        )
    return tuple(columns)


def _target_channel_counts(manager: Any, problem: Any) -> dict[str, int]:
    counts: dict[str, int] = {}
    for spec in manager._target_declarations:
        counts[spec.channel] = counts.get(spec.channel, 0) + spec.count(problem)
    return counts


def _table_of(manager: Any, archive, population, encoder):
    space = manager.problem.space
    columns = _columns_of(manager)
    rows = manager.rows.source(Data(archive=archive, population=population))
    x = np.asarray(_collection_features(rows, space, encoder), dtype=float)
    if columns:
        y = np.column_stack(
            [
                np.asarray(quantity.values(Data(rows=rows)), dtype=float)
                for _, _, quantity, _ in columns
            ]
        )
    else:
        y = np.empty((len(rows), 0), dtype=float)
    names = [name for name, _, _, _ in columns]
    kinds = [kind for _, kind, _, _ in columns]
    accuracy = [bool(quantity.accuracy_target) for _, _, quantity, _ in columns]
    column_objectives = tuple(objective for _, _, _, objective in columns)
    in_bounds = _in_bounds_rows(rows)
    population_x = (
        None
        if population is None
        else np.asarray(_collection_features(population, space, encoder), dtype=float)
    )
    return names, kinds, accuracy, column_objectives, x, y, in_bounds, population_x


def _learn_with(
    manager: Any, table, candidates, *, keep: bool, query: np.ndarray | None = None
):
    _names, _kinds, accuracy, column_objectives, x, y, in_bounds, population_x = table
    ok = np.isfinite(y) & np.isfinite(x).all(axis=1)[:, None]
    parts: list[tuple[Any, Any]] = []
    value = std = None
    joints: dict[tuple[int, ...], tuple[Any, Any]] = {}
    if not keep:
        if query is None:
            raise ValidationError("candidate learning needs rows to predict")
        value = np.full((len(query), y.shape[1]), np.nan, dtype=float)
    source, scale = _search_transform(manager.rows, x.shape[1])
    unit = (
        (lambda values: np.asarray(values, dtype=float))
        if scale is None
        else scale.forward
    )

    def data_at(indexes: np.ndarray) -> Data:
        here = unit(x[indexes])

        def distances_to(points: Any) -> np.ndarray:
            return _array_distances(here, unit(points))

        return Data(
            x=x[indexes],
            distances=distances_to,
            candidates=candidates,
            population_x=population_x,
        )

    def learn(at: np.ndarray, cols: Any, pick: np.ndarray) -> None:
        if source is not None:
            source.learn(
                y[np.ix_(at[in_bounds[at]], cols)],
                tuple(cols),
                tuple(column_objectives[column] for column in cols),
            )
        targets = y[np.ix_(pick, cols)]
        manager.surrogate.fit(x[pick], targets)
        if _has_post_fit(manager.surrogate):
            _call_post_fit(manager.surrogate, x[pick], targets, manager.progress)

    groups = _split(
        ok, not bool(getattr(manager.surrogate, "independent_outputs", False))
    )
    missing: list[int] = []
    last_cols: list[int] = []
    last_pick = np.empty(0, dtype=np.intp)
    for cols, usable in groups:
        at = np.flatnonzero(usable)
        local = _checked_rows(manager.rows.select(data_at(at)), len(at))
        pick = at[local]
        if not len(pick):
            missing.extend(cols)
            continue
        learn(at, cols, pick)
        last_cols, last_pick = cols, pick
        if keep:
            parts.append((cols, _take_state(manager.surrogate)))
        else:
            assert value is not None
            one_value, one_std, one_joint = _Learned(
                manager.surrogate, [(cols, None)], y.shape[1]
            )(query)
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
        return learned
    return value, std, joints


def _fit_targeted(manager: Any, archive, population, comparator, feature_encoder):
    del comparator
    if not manager.fit_scope.one_fit:
        return
    if manager.rows.needs_candidates:
        raise ConfigurationError(
            f"{type(manager.rows).__name__} needs candidates; give "
            'fit_scope="candidate"'
        )
    table = _table_of(manager, archive, population, feature_encoder)
    manager._names, manager._kinds = table[0], table[1]
    manager._learned = _learn_with(manager, table, None, keep=True)


def _predict_targeted(
    manager: Any, xs, archive, refit, population, comparator, encoder
):
    q = np.asarray(xs, dtype=float)
    if manager.fit_scope.one_fit:
        if refit or getattr(manager, "_learned", None) is None:
            _fit_targeted(manager, archive, population, comparator, encoder)
        names, kinds = manager._names, manager._kinds
        channel_names = list(dict.fromkeys(names))
        value, std, found = manager._learned(q)
        joints = _channel_joints(manager.surrogate, names, found)
    else:
        table = _table_of(manager, archive, population, encoder)
        names, kinds = table[0], table[1]
        channel_names = list(dict.fromkeys(names))
        value = np.full((len(q), len(names)), np.nan, dtype=float)
        std = None
        joints = {}
        groups = _checked_groups(manager.fit_scope.groups(Data(candidates=q)), len(q))
        for group in groups:
            values, deviations, found = _learn_with(
                manager, table, q[group], keep=False, query=q[group]
            )
            channel_joints = _channel_joints(manager.surrogate, names, found)
            value[group] = values
            if deviations is not None:
                if std is None:
                    std = np.full_like(value, np.nan)
                std[group] = deviations
            if len(group) == len(q):
                joints = channel_joints
    channels: dict[str, PredictionChannel] = {}
    for name in channel_names:
        positions = [index for index, item in enumerate(names) if item == name]
        covariance, samples = joints.get(name, (None, None))
        channels[name] = PredictionChannel(
            value=value[:, positions],
            std=None if std is None else std[:, positions],
            covariance=covariance,
            samples=samples,
            kind=kinds[positions[0]],
        )
    return SurrogatePrediction(channels=channels)


@register()
class SingleSurrogateManager(SurrogateManager):
    """Fit one model on full ``"f"`` and ``"g"`` targets and predict channels.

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

    def _derived_channel_kind(self, name: str) -> str | None:
        return _channel_kind_of(self, name)

    def _fit(self, archive, population, comparator, feature_encoder):
        return _fit_targeted(self, archive, population, comparator, feature_encoder)

    def _predict(self, xs, archive, refit, population, comparator, encoder):
        return _predict_targeted(
            self, xs, archive, refit, population, comparator, encoder
        )

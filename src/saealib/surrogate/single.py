"""Fit every target column and predict candidates for one model."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import Any, ClassVar, cast

import numpy as np

from saealib.algorithms.base import _require_role
from saealib.component._bindings import _binding_of
from saealib.component._transforms import _choose, _Fitted
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.population.population import _in_bounds_rows
from saealib.registry import register
from saealib.surrogate.accuracy import AccuracyEvaluator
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
    _Learned,
    _take_state,
    _transformed_targets,
    checked_groups,
    checked_rows,
    split,
)
from saealib.surrogate.learning import (
    distances as _array_distances,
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

_TARGETS: Mapping[str, tuple[str, str, Callable[[int], Any], Callable[[Any], int]]] = {
    "f": (
        "objective",
        _OBJECTIVE_TARGET,
        F,
        lambda problem: int(problem.n_obj),
    ),
    "g": (
        "constraint",
        _CONSTRAINT_TARGET,
        G,
        lambda problem: len(problem.constraints or ()),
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


@register()
class SingleSurrogateManager(SurrogateManager):
    """Fit one surrogate on the requested targets and predict named channels."""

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
        self.surrogate = cast(
            Surrogate, _require_role(surrogate, "surrogate", owner=_MANAGER_OWNER)
        )
        if targets is None:
            raise ValidationError("SingleSurrogateManager needs targets")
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
            raise ValidationError("SingleSurrogateManager needs at least one target")
        self.targets = list(targets)
        self._targets = tuple(specs)
        self.rows = _row_selector_of(rows)
        self.fit_scope = _fit_scope_of(fit_scope)
        self.accuracy_evaluator = accuracy_evaluator

    def _derived_channel_kind(self, name: str) -> str | None:
        kinds = {channel: kind for channel, kind, _, _ in self._targets}
        if name in kinds:
            return kinds[name]
        if name == "objective":
            return ""
        return None

    def _columns(self) -> list[tuple[str, str, Any]]:
        problem = self.problem
        columns: list[tuple[str, str, Any]] = []
        for name, kind, factory, count in self._targets:
            columns.extend((name, kind, factory(i)) for i in range(count(problem)))
        return columns

    def _table(self, archive, population, encoder):
        space = self.problem.space
        columns = self._columns()
        rows = self.rows.source(Data(archive=archive, population=population))
        x = np.asarray(_collection_features(rows, space, encoder), dtype=float)
        if columns:
            y = np.column_stack(
                [
                    np.asarray(quantity.values(Data(rows=rows)), dtype=float)
                    for _, _, quantity in columns
                ]
            )
        else:
            y = np.empty((len(rows), 0), dtype=float)
        names = [name for name, _, _ in columns]
        kinds = [kind for _, kind, _ in columns]
        accuracy = [bool(quantity.accuracy_target) for _, _, quantity in columns]
        binding = _binding_of(self.surrogate)
        steps = (
            _choose(binding.settings, binding.position, self.surrogate, "f").steps
            if binding is not None
            else ()
        )
        inside = _in_bounds_rows(rows)
        maps: list[tuple[float, float]] = []
        for column in range(y.shape[1]):
            ok = inside & np.isfinite(y[:, column])
            if steps and ok.any():
                shift, width = _Fitted(
                    tuple(steps), y[ok, column : column + 1], None, 1
                ).shift_and_width
                maps.append((float(shift[0]), float(width[0])))
            else:
                maps.append((0.0, 1.0))
        population_x = (
            None
            if population is None
            else np.asarray(
                _collection_features(population, space, encoder), dtype=float
            )
        )
        return names, kinds, accuracy, x, y, maps, population_x

    def _learn(self, table, candidates, *, keep: bool, query: np.ndarray | None = None):
        _names, _kinds, accuracy, x, y, maps, population_x = table
        ok = np.isfinite(y) & np.isfinite(x).all(axis=1)[:, None]
        parts: list[tuple[Any, Any, Any]] = []
        value = std = joint = None
        if not keep:
            if query is None:
                raise ValidationError("candidate learning needs rows to predict")
            value = np.full((len(query), y.shape[1]), np.nan, dtype=float)
        binding = _binding_of(self.rows)
        problem = self.problem
        scale = None
        steps = (
            _choose(binding.settings, binding.position, self.rows, "x").steps
            if binding is not None
            else ()
        )
        if steps and x.shape[1] == len(problem.lb):
            inside = (
                np.isfinite(x).all(axis=1)
                & (x >= problem.lb).all(axis=1)
                & (x <= problem.ub).all(axis=1)
            )
            scale = _Fitted(
                tuple(steps), x[inside], (problem.lb, problem.ub), x.shape[1]
            )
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

        groups = split(
            ok, not bool(getattr(self.surrogate, "independent_outputs", False))
        )
        missing: list[int] = []
        for cols, usable in groups:
            at = np.flatnonzero(usable)
            local = checked_rows(self.rows.select(data_at(at)), len(at))
            pick = at[local]
            if not len(pick):
                missing.extend(cols)
                continue
            targets = np.column_stack(
                [
                    (y[pick, column] - maps[column][0]) / maps[column][1]
                    for column in cols
                ]
            )
            with _transformed_targets(self.surrogate):
                self.surrogate.fit(x[pick], targets)
                if _has_post_fit(self.surrogate):
                    _call_post_fit(self.surrogate, x[pick], targets, self.progress)
            column_maps = [maps[column] for column in cols]
            if keep:
                parts.append((cols, _take_state(self.surrogate), column_maps))
                objectives = [column for column in cols if accuracy[column]]
                if objectives and self.accuracy_evaluator is not None:
                    self.last_accuracy = self.accuracy_evaluator.evaluate(
                        self.surrogate, x[pick], y[np.ix_(pick, objectives)]
                    )
            else:
                assert value is not None
                one_value, one_std, one_joint = _Learned(
                    self.surrogate, [(cols, None, column_maps)], y.shape[1]
                )(query)
                value[:, cols] = one_value[:, cols]
                if one_std is not None:
                    if std is None:
                        std = np.full_like(value, np.nan)
                    std[:, cols] = one_std[:, cols]
                if one_joint is not None and len(cols) == y.shape[1]:
                    joint = one_joint
        if missing:
            columns = ", ".join(str(column) for column in sorted(set(missing)))
            warnings.warn(
                f"{type(self).__name__} could not learn target columns {columns}: "
                "the row selector returned no rows",
                RuntimeWarning,
                stacklevel=3,
            )
            raise ValidationError(
                f"target columns {columns} cannot be predicted because the row "
                "selector returned no rows"
            )
        if keep:
            return _Learned(self.surrogate, parts, y.shape[1])
        return value, std, joint

    def _fit(self, archive, population, comparator, feature_encoder):
        del comparator
        if not self.fit_scope.one_fit:
            return
        if self.rows.needs_candidates:
            raise ConfigurationError(
                f"{type(self.rows).__name__} needs candidates; give "
                'fit_scope="candidate"'
            )
        table = self._table(archive, population, feature_encoder)
        self._names, self._kinds = table[0], table[1]
        self._learned = self._learn(table, None, keep=True)

    def _predict(self, xs, archive, refit, population, comparator, encoder):
        q = np.asarray(xs, dtype=float)
        if self.fit_scope.one_fit:
            if refit or getattr(self, "_learned", None) is None:
                self._fit(archive, population, comparator, encoder)
            names, kinds = self._names, self._kinds
            value, std, joint = self._learned(q)
        else:
            table = self._table(archive, population, encoder)
            names, kinds = table[0], table[1]
            value = np.full((len(q), len(names)), np.nan, dtype=float)
            std = None
            joint = None
            groups = checked_groups(self.fit_scope.groups(Data(candidates=q)), len(q))
            for group in groups:
                values, deviations, one = self._learn(
                    table, q[group], keep=False, query=q[group]
                )
                value[group] = values
                if deviations is not None:
                    if std is None:
                        std = np.full_like(value, np.nan)
                    std[group] = deviations
                if len(group) == len(q):
                    joint = one
        channels: dict[str, PredictionChannel] = {}
        for name in dict.fromkeys(names):
            positions = [index for index, item in enumerate(names) if item == name]
            covariance, samples = (
                joint
                if joint is not None and len(positions) == len(names)
                else (None, None)
            )
            channels[name] = PredictionChannel(
                value=value[:, positions],
                std=None if std is None else std[:, positions],
                covariance=covariance,
                samples=samples,
                kind=kinds[positions[0]],
            )
        return SurrogatePrediction(channels=channels)

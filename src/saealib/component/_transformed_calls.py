"""Transform what a component reads, right before its role method runs.

Values that pass between components are in the units of the problem. The role
boundary changes the arguments of the innermost component of a role and changes a
prediction back afterwards. Shifts and widths are measured on the archive, once in
each call of a surrogate manager, and are dropped with that call; only a fitted
surrogate keeps the ones it was fitted with.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from functools import cached_property
from typing import Any, Final

import numpy as np

from saealib._component_names import _component_name
from saealib._deprecation import _warn_outside_package
from saealib.component._transform_selection import (
    _ENCODED_TEXT,
    _NOT_APPLICABLE,
    _decide,
    _needs_rows,
    _Part,
    _text,
    _uses_bounds,
)
from saealib.component._transforms import _Fitted, _own_setting
from saealib.exceptions import ConfigurationError, ValidationError

_FITTED: Final = "_fitted_transform"


class _Arguments:
    """The arguments of one role call, read and replaced by parameter name."""

    __slots__ = ("args", "kwargs", "places")

    def __init__(
        self,
        places: Mapping[str, int],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> None:
        self.places = places
        self.args = args
        self.kwargs = kwargs

    def get(self, name: str) -> Any:
        """Return the argument, or ``None`` when the call does not give it."""
        place = self.places.get(name, len(self.args))
        return self.args[place] if place < len(self.args) else self.kwargs.get(name)

    def replace(self, name: str, value: Any) -> None:
        """Hand over ``value`` instead."""
        place = self.places.get(name, len(self.args))
        if place < len(self.args):
            self.args = (*self.args[:place], value, *self.args[place + 1 :])
        else:
            self.kwargs = {**self.kwargs, name: value}


class _Source:
    """The archive one call reads, and what was measured on it for its readers."""

    def __init__(self, archive: Any, problem: Any, encoder: Any = None) -> None:
        from saealib.surrogate.training_set import (
            _dense_feature_path,
            _effective_feature_encoder,
        )

        space = getattr(problem, "space", None)
        self.archive = archive
        self.problem = problem
        if space is not None:
            encoder = _effective_feature_encoder(space, encoder)
        self.encoder = encoder
        self.replaced = getattr(archive, "_encoded", False)
        self.encoded = self.replaced or not _dense_feature_path(space, self.encoder)
        self.parts: dict[Any, dict[str, _Part]] = {}
        self.fitted: dict[tuple[Any, str, int], _Fitted | None] = {}
        self._searched: tuple[_Fitted, np.ndarray] | None = None
        self.targets: np.ndarray | None = None
        self.target_objectives: tuple[int | None, ...] | None = None
        self._learning: tuple[int, ...] | None = None

    def learn(
        self,
        targets: np.ndarray,
        columns: tuple[int, ...],
        objectives: tuple[int | None, ...],
    ) -> None:
        """Take the rows and problem objectives of the targets now learned."""
        objectives = tuple(objectives)
        if (
            self.targets is None
            or columns != self._learning
            or objectives != self.target_objectives
        ):
            self._learning = columns
            self.targets = targets
            self.target_objectives = objectives
            for found in [key for key in self.fitted if key[1] == "f"]:
                del self.fitted[found]

    @cached_property
    def features(self) -> np.ndarray:
        """The variables of all rows, encoded where the call encodes them."""
        from saealib.surrogate.training_set import _collection_features

        if self.replaced:
            return self.archive.get_array("x")
        return _collection_features(self.archive, self.problem.space, self.encoder)

    def rows(self, name: str) -> np.ndarray:
        """Return the rows a step is measured on: finite and inside the bounds."""
        from saealib.population._population import _in_bounds_rows

        if name == "f" and self.targets is not None:
            return self.targets
        values = self.features if name == "x" else self.archive.get_array("f")
        values = np.asarray(values, dtype=float)
        return values[_in_bounds_rows(self.archive) & np.isfinite(values).all(axis=1)]

    def searched(self, fitted: _Fitted) -> np.ndarray:
        """Return all rows in the coordinates neighbours are searched in."""
        if self._searched is None or self._searched[0] is not fitted:
            self._searched = fitted, fitted.forward(self.features)
        return self._searched[1]


def _source_of(frame: Any) -> _Source | None:
    """Return the source of the surrogate manager call that is running."""
    while frame is not None and frame._open:
        if frame.role == "surrogate_manager":
            archive = frame.arguments.get("archive")
            if frame.source is None and archive is not None:
                frame.source = _Source(
                    archive,
                    frame.component.problem,
                    frame.arguments.get("feature_encoder"),
                )
            return frame.source
        frame = frame.parent
    return None


def _running_source() -> _Source | None:
    """Return the source of the nearest running surrogate manager call."""
    from saealib.component.base import _ACTIVE_ROLE

    return _source_of(_ACTIVE_ROLE.get())


def _parts_of(component: Any, binding: Any, source: _Source | None) -> dict[str, _Part]:
    """Return what counts for ``component`` in the call around it."""
    key = binding.position
    if source is not None and key in source.parts:
        return source.parts[key]
    parts = _decide(
        component,
        binding.settings,
        key,
        binding.owners(),
        binding.problem,
        encoded=not _has_bounds(binding.problem) if source is None else source.encoded,
    )
    for part in parts.values():
        if part.refusal is not None:
            raise ConfigurationError(
                f"{_component_name(component)} at {key}: {part.refusal}.",
                code=_NOT_APPLICABLE,
            )
    if source is not None and key is not None:
        source.parts[key] = parts
    return parts


def _has_bounds(problem: Any) -> bool:
    from saealib.space._vector import VectorSpace

    return isinstance(getattr(problem, "space", None), VectorSpace)


def _fit_x(
    part: _Part | None, position: Any, source: _Source | None, width: int, own: Any
) -> _Fitted | None:
    """Measure the steps for variables that arrive in ``width`` columns.

    ``own`` are the rows to measure when the archive has none like them.
    """
    if part is None or not part.steps:
        return None
    count = None
    if part.bounds is not None:
        count = len(part.bounds[0])
    elif source is not None:
        count = source.features.shape[1]
    if count is not None and width in (count, 2 * count):
        return _measured(part.steps, count, source, position, "x", own, part.bounds)
    if not part.chosen.explicit:
        return None
    if _uses_bounds(part.steps):
        raise ConfigurationError(
            _ENCODED_TEXT.format(steps=_text(part.steps)) + ".", code=_NOT_APPLICABLE
        )
    return _measured(part.steps, width, None, position, "x", own)


def _target_steps(
    steps: tuple[Any, ...], objectives: tuple[int | None, ...]
) -> tuple[Any, ...]:
    """Return the steps whose columns name problem objectives, for a target table."""
    found = []
    for step in steps:
        if step.columns is None:
            found.append(step)
            continue
        places = tuple(
            index
            for index, objective in enumerate(objectives)
            if objective is not None and objective in step.columns
        )
        if not places:
            continue
        step = copy.copy(step)
        step.columns = places
        found.append(step)
    return tuple(found)


def _fit_f(
    part: _Part | None, position: Any, source: _Source | None, width: int, own: Any
) -> _Fitted | None:
    """Measure the steps for objectives, or targets, in ``width`` columns."""
    if part is not None and source is not None and source.targets is not None:
        steps = part.steps
        if not steps:
            return None
        whole = width == source.targets.shape[1]
        columns = list(range(width)) if whole else list(part.objectives)
        known = source.target_objectives or ()
        objectives = tuple(known[column] for column in columns)
        steps = _target_steps(steps, objectives)
        if not steps:
            return None
        return _measured(steps, width, source, position, "f", own, columns=columns)
    steps = () if part is None else part.objective_steps(width)
    if part is None or not steps:
        return None
    if width != len(part.objectives):
        source = None
    return _measured(
        steps, width, source, position, "f", own, columns=list(part.objectives)
    )


def _measured(
    steps: tuple[Any, ...],
    count: int,
    source: _Source | None,
    position: Any,
    name: str,
    own: Any,
    bounds: tuple[np.ndarray, np.ndarray] | None = None,
    columns: Any = slice(None),
) -> _Fitted | None:
    """Return ``steps`` measured on the archive, else on ``own``, else ``None``."""
    key = position, name, count
    if source is not None and key in source.fitted:
        return source.fitted[key]
    rows = None
    if _needs_rows(steps):
        if source is not None:
            rows = source.rows(name)[:, columns]
            if not len(rows):
                if position is not None:
                    source.fitted[key] = None
                return None
        else:
            if own is None:
                return None
            rows = np.asarray(own, dtype=float).reshape(-1, count)
            rows = rows[np.isfinite(rows).all(axis=1)]
            if not len(rows):
                return None
    fitted = _Fitted(steps, rows, bounds, count)
    if source is not None and position is not None:
        source.fitted[key] = fitted
    return fitted


def _declared_quantity_kind(outer: Any, name: str) -> str | None:
    """Return what the manager around the surrogate explicitly declares for ``name``."""
    from saealib.surrogate._manager import (
        _FROM_TRAINING_SET,
        _KIND_NAMES,
        _PREDICTS,
        _stated_kind,
    )
    from saealib.surrogate.manager import SurrogateManager

    frame = outer
    while frame is not None and getattr(frame, "_open", False):
        manager = getattr(frame, "component", None)
        if isinstance(manager, SurrogateManager):
            stated = _PREDICTS.read(manager)
            if isinstance(stated, Mapping) and name in stated:
                statement = _stated_kind(stated, name)
                if statement.kind in _KIND_NAMES:
                    return statement.kind
                if statement.kind == _FROM_TRAINING_SET:
                    return manager._prediction_kind()
            return None
        frame = frame.parent
    return None


def _change_prediction(
    prediction: Any, fitted: _Fitted, *, back: bool, outer: Any = None
) -> Any:
    """Return ``prediction`` with every quantity of objectives rescaled.

    A quantity that does not say what it holds counts as objectives, like everywhere,
    unless it has other columns than they do. A non-objective quantity without a
    kind follows what the manager around the surrogate declares for its name.
    """
    from saealib.surrogate._prediction import _OBJECTIVE_TARGET, _quantity_kind

    shift, width = fitted.shift_and_width
    changed = copy.copy(prediction)
    changed.quantities = dict(prediction.quantities)
    for name, quantity in prediction.quantities.items():
        declared = None
        if back and quantity.kind is None and name != "objective":
            declared = _declared_quantity_kind(outer, name)
        kind = declared if declared is not None else _quantity_kind(quantity)
        if kind != _OBJECTIVE_TARGET:
            continue
        count = quantity.value.shape[1]
        if count != len(width):
            if quantity.kind is None and name != "objective" and declared is None:
                continue
            raise ValidationError(
                f"prediction quantity {name!r} holds {count} columns, but the "
                f"objectives were transformed in {len(width)}"
            )
        new = copy.copy(quantity)
        new.value = _rescaled(quantity.value, shift, width, back)
        if quantity.std is not None:
            new.std = quantity.std * width if back else quantity.std / width
        if quantity.covariance is not None:
            if count != 1:
                raise _unknown_layout("covariance", back)
            square = width[0] ** 2
            new.covariance = (
                quantity.covariance * square if back else quantity.covariance / square
            )
        if quantity.samples is not None:
            new.samples = _rescaled_samples(quantity.samples, shift, width, back)
        changed.quantities[name] = new
    return changed


def _rescaled(values: Any, shift: Any, width: Any, back: bool) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return values * width + shift if back else (values - shift) / width


def _rescaled_samples(
    samples: np.ndarray, shift: np.ndarray, width: np.ndarray, back: bool
) -> np.ndarray:
    if len(width) == 1:
        return _rescaled(samples, shift[0], width[0], back)
    axes = [i for i in range(1, samples.ndim) if samples.shape[i] == len(width)]
    if len(axes) != 1:
        raise _unknown_layout("samples", back)
    columns = np.moveaxis(samples, axes[0], -1)
    return np.moveaxis(_rescaled(columns, shift, width, back), -1, axes[0])


def _unknown_layout(what: str, back: bool) -> ValidationError:
    owner = "the surrogate" if back else "the acquisition function"
    return ValidationError(
        f"the {what} of a prediction of several objectives cannot be rescaled: which "
        f"axis holds the objectives is not known. Call with_transform(f=None) on "
        f"{owner}."
    )


def _fit_surrogate(
    run: Any, component: Any, binding: Any, call: _Arguments, outer: Any
) -> Any:
    source = _source_of(outer)
    parts = _parts_of(component, binding, source)
    fitted_x = fitted_f = None
    x, y = call.get("train_x"), call.get("train_y")
    if x is not None and y is not None and parts:
        if parts["x"].steps:
            x = np.asarray(x, dtype=float)
            fitted_x = _fit_x(parts["x"], binding.position, source, x.shape[1], x)
        if parts["f"].steps:
            y = np.asarray(y, dtype=float)
            columns = y.reshape(len(y), -1)
            fitted_f = _fit_f(
                parts["f"], binding.position, source, columns.shape[1], columns
            )
            if fitted_f is not None:
                columns = _rescaled(columns, *fitted_f.shift_and_width, back=False)
                call.replace("train_y", columns.reshape(y.shape))
        if fitted_x is not None:
            call.replace("train_x", fitted_x.forward(x))
    result = run()
    if fitted_x is not None or fitted_f is not None or _FITTED in vars(component):
        setattr(component, _FITTED, (fitted_x, fitted_f))
    return result


def _predict_surrogate(
    run: Any, component: Any, binding: Any, call: _Arguments, outer: Any
) -> Any:
    fitted_x, fitted_f = vars(component).get(_FITTED, (None, None))
    given = call.get("test_x")
    if fitted_x is not None and given is not None:
        call.replace("test_x", fitted_x.forward(given))
    prediction = run()
    if fitted_f is not None:
        prediction = _change_prediction(prediction, fitted_f, back=True, outer=outer)
    if fitted_x is not None and prediction.x is not None:
        prediction = copy.copy(prediction)
        prediction.x = np.atleast_2d(np.asarray(given, dtype=float))
    return prediction


def _select_rows(
    run: Any, component: Any, binding: Any, call: _Arguments, outer: Any
) -> Any:
    """Give one row selector its own distances in its own coordinates."""
    from saealib.surrogate._learning import _distances
    from saealib.surrogate.training_set import Data

    data = call.get("data")
    if not isinstance(data, Data):
        return run()
    source = _source_of(outer)
    parts = _parts_of(component, binding, source)
    raw_x = np.asarray(data.x, dtype=float)
    width = raw_x.shape[1] if raw_x.ndim == 2 else 0
    part = parts.get("x")
    fitted = None
    if part is not None and part.steps:
        fitted = _fit_x(part, binding.position, source, width, raw_x)

    def distances(points: Any) -> np.ndarray:
        raw_points = np.atleast_2d(np.asarray(points, dtype=float))
        rows = raw_x
        targets = raw_points
        if fitted is not None:
            rows = fitted.forward(raw_x)
            targets = fitted.forward(raw_points)
        return _distances(rows, targets)

    values = {**vars(data), "distances": distances}
    f_part = parts.get("f")
    raw_f = getattr(data, "_raw_f", getattr(data, "f", None))
    if raw_f is not None:
        objective_values = np.asarray(raw_f, dtype=float)
        values["f"] = objective_values
        values["_raw_f"] = objective_values
        if f_part is not None and f_part.steps:
            fitted_f = _fit_f(
                f_part,
                binding.position,
                source,
                objective_values.shape[1],
                objective_values,
            )
            if fitted_f is not None:
                values["f"] = fitted_f.forward(objective_values)
    changed = Data(**values)
    call.replace("data", changed)
    return run()


def _score(run: Any, component: Any, binding: Any, call: _Arguments, outer: Any) -> Any:
    """Run ``prepare`` or ``evaluate`` of an acquisition function."""
    from saealib.population._replaced import _ReplacedColumns

    archive = call.get("archive")
    if archive is None or not hasattr(archive, "get_array"):
        return run()
    source = _Source(archive, binding.problem)
    parts = _parts_of(component, binding, source)
    fitted_x = fitted_f = None
    columns: dict[str, np.ndarray] = {}
    if parts and parts["x"].steps:
        x = source.features
        fitted_x = _fit_x(parts["x"], binding.position, source, x.shape[1], None)
    if parts and parts["f"].steps and "f" in archive.schema:
        f = archive.get_array("f")
        fitted_f = _fit_f(parts["f"], binding.position, source, f.shape[1], None)
    if fitted_x is None and fitted_f is None:
        return run()
    prediction = call.get("prediction")
    if fitted_x is not None:
        columns["x"] = fitted_x.forward(source.features)
        candidates = call.get("candidates_x")
        if candidates is not None and len(candidates):
            call.replace("candidates_x", fitted_x.forward(candidates))
        if prediction is not None and prediction.x is not None:
            prediction = copy.copy(prediction)
            prediction.x = fitted_x.forward(prediction.x)
    if fitted_f is not None:
        columns["f"] = _rescaled(
            archive.get_array("f"), *fitted_f.shift_and_width, back=False
        )
        if prediction is not None:
            prediction = _change_prediction(prediction, fitted_f, back=False)
    call.replace("archive", _ReplacedColumns(archive, columns))
    if prediction is not None:
        call.replace("prediction", prediction)
    return run()


_ADAPTERS: Final = {
    ("surrogate", "fit"): _fit_surrogate,
    ("surrogate", "predict"): _predict_surrogate,
    ("comparison_surrogate", "predict_proba"): _predict_surrogate,
    ("row_selector", "select"): _select_rows,
    ("acquisition", "prepare"): _score,
    ("acquisition", "evaluate"): _score,
}


def _warn_unbound(component: Any, role: str, method: str) -> None:
    """Say that a setting does not count in a call outside a run."""
    if _own_setting(component) is not None and (role, method) in _ADAPTERS:
        _warn_outside_package(
            f"{_component_name(component)}.{method}() was called outside a run, so "
            "its with_transform() setting is not applied: the values are used as "
            "they are given.",
            UserWarning,
        )


def _search_transform(
    training_set: Any, width: int, source: _Source | None = None
) -> tuple[_Source | None, _Fitted | None]:
    """Return what maps rows to the coordinates neighbours are searched in.

    It is measured on the archive of the running surrogate manager call, else on
    ``source``, and returned with the one it was measured on.
    """
    from saealib.component._bindings import _binding_of
    from saealib.component.base import _ACTIVE_ROLE

    binding = _binding_of(training_set)
    if binding is None or binding.problem is None:
        return source, None
    source = _source_of(_ACTIVE_ROLE.get()) or source
    parts = _parts_of(training_set, binding, source)
    return source, _fit_x(parts.get("x"), binding.position, source, width, None)

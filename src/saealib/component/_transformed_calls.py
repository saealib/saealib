"""Transform what a component reads, right before its role method runs.

Values that pass between components are in the units of the problem. The role
boundary changes the arguments of the innermost component of a role and changes a
prediction back afterwards. Shift and width are measured anew in each call; only a
fitted surrogate keeps the ones it was fitted with.
"""

from __future__ import annotations

import copy
import warnings
from dataclasses import dataclass
from typing import Any, Final

import numpy as np

from saealib.component._transforms import (
    _choose,
    _Chosen,
    _Fitted,
    _own_setting,
)
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.transforms import BoundsScaling, Scaling, Transform

_FITTED: Final = "_fitted_transform"
_OBJECTIVE: Final = "objective"


def _chosen(component: Any, binding: Any, name: str) -> _Chosen:
    return _choose(binding.settings, binding.position, component, name)


def _same_role_inside(component: Any, role: str) -> bool:
    """Return whether ``component`` holds a component of ``role`` as a child."""
    from saealib.component.base import Component
    from saealib.component.roles import roles_of

    def carries(value: Any) -> bool:
        if isinstance(value, dict):
            return any(carries(item) for item in value.values())
        if isinstance(value, (list, tuple)):
            return any(carries(item) for item in value)
        return isinstance(value, Component) and any(
            held.name == role for held in roles_of(type(value))
        )

    return any(carries(value) for value in vars(component).values())


@dataclass
class _Data:
    """The archive a surrogate manager was called with."""

    manager: Any
    archive: Any
    encoded: bool


def _call_data(frame: Any) -> _Data | None:
    """Return the data of the surrogate manager call that is running."""
    while frame is not None and frame._open:
        if frame.role == "surrogate_manager" and frame.arguments is not None:
            from saealib.surrogate.training_set import (
                _dense_feature_path,
                _effective_feature_encoder,
            )

            arguments = frame.arguments()
            archive = arguments.get("archive")
            if archive is None:
                return None
            space = frame.component.problem.space
            encoder = _effective_feature_encoder(
                space, arguments.get("feature_encoder")
            )
            return _Data(
                frame.component, archive, not _dense_feature_path(space, encoder)
            )
        frame = frame.parent
    return None


def _needs_rows(steps: tuple[Any, ...]) -> bool:
    return any(
        isinstance(step, Scaling) and not isinstance(step, BoundsScaling)
        for step in steps
    )


def _uses_bounds(steps: tuple[Any, ...]) -> bool:
    return any(isinstance(step, (BoundsScaling, Transform)) for step in steps)


def _fit_x(
    component: Any, binding: Any, rows: Any, width: int, *, encoded: bool
) -> _Fitted | None:
    """Measure the steps for variables; ``rows`` returns the rows to measure."""
    chosen = _chosen(component, binding, "x")
    if not chosen.steps:
        return None
    problem = binding.problem
    dim = int(getattr(problem, "dim", 0))
    known = not encoded and _has_bounds(problem) and width in (dim, 2 * dim)
    if not known:
        if not chosen.explicit:
            return None
        if _uses_bounds(chosen.steps):
            raise ConfigurationError(
                _ENCODED_TEXT.format(steps=_text(chosen.steps)) + ".",
                code=_NOT_APPLICABLE,
            )
    values = rows() if _needs_rows(chosen.steps) else None
    columns = dim if known else width
    if values is not None and values.shape[1] == 2 * columns:
        values = values.reshape(-1, columns)
    bounds = (
        (np.asarray(problem.lb, float), np.asarray(problem.ub, float))
        if known
        else None
    )
    return _Fitted(chosen.steps, values, bounds, columns)


def _has_bounds(problem: Any) -> bool:
    from saealib.space.vector import VectorSpace

    return isinstance(getattr(problem, "space", None), VectorSpace)


_NOT_APPLICABLE: Final = "transform_not_applicable"
_ENCODED_TEXT: Final = (
    "{steps} needs the bounds of the variables, but the component reads encoded "
    "variables, which have none. Transform inside the feature_encoder, or use "
    "RangeScaling() or StandardScaling()"
)


def _text(steps: tuple[Any, ...]) -> str:
    return ", ".join(map(repr, steps)) if steps else "none"


def _finite_objectives(archive: Any) -> np.ndarray:
    """Return the objectives of the rows inside the bounds that are finite."""
    from saealib.population.population import _in_bounds_rows

    f = np.asarray(archive.get_array("f"), dtype=float)
    return f[_in_bounds_rows(archive) & np.isfinite(f).all(axis=1)]


def _fit_f(component: Any, binding: Any, rows: np.ndarray) -> _Fitted | None:
    chosen = _chosen(component, binding, "f")
    if not chosen.steps or not len(rows):
        return None
    return _Fitted(chosen.steps, rows, None, rows.shape[1])


def _change_f(values: Any, fitted: _Fitted) -> np.ndarray:
    shift, width = fitted.shift_and_width()
    return (np.asarray(values, dtype=float) - shift) / width


def _change_prediction(
    prediction: Any, names: Any, fitted: _Fitted, *, back: bool
) -> Any:
    """Return ``prediction`` with the channels ``names`` rescaled."""
    shift, width = fitted.shift_and_width()
    if not back:
        shift, width = -shift / width, 1.0 / width
    changed = copy.copy(prediction)
    changed.channels = dict(prediction.channels)
    for name in names:
        channel = changed.channels.get(name)
        if channel is None:
            continue
        if channel.value.shape[1] != len(width):
            raise ValidationError(
                f"the prediction holds {channel.value.shape[1]} columns, but the "
                f"objectives were transformed in {len(width)}"
            )
        new = copy.copy(channel)
        new.value = channel.value * width + shift
        if channel.std is not None:
            new.std = channel.std * width
        if channel.covariance is not None or channel.samples is not None:
            if len(width) != 1:
                raise ValidationError(
                    "covariance and samples can be changed back only for one "
                    "objective; use with_transform(f=None) for this surrogate"
                )
            if channel.covariance is not None:
                new.covariance = channel.covariance * width[0] ** 2
            if channel.samples is not None:
                new.samples = channel.samples * width[0] + shift[0]
        changed.channels[name] = new
    return changed


def _objective_rows(frame: Any, component: Any, data: _Data | None, y: np.ndarray):
    """Return the rows whose objectives set the scale of a surrogate."""
    if data is not None:
        rows = _finite_objectives(data.archive)
        if len(rows):
            if rows.shape[1] == y.shape[1]:
                return rows
            column = _objective_of(frame, component)
            if column is not None and y.shape[1] == 1:
                return rows[:, [column]]
    return y[np.isfinite(y).all(axis=1)]


def _learned_kind(manager: Any) -> str | None:
    """Return what the surrogates of ``manager`` are trained on, if it tells."""
    from saealib.surrogate.manager import SurrogateManager
    from saealib.surrogate.training_set import _target_kind_of

    training_set = getattr(manager, "training_set", None)
    if training_set is not None:
        return _target_kind_of(training_set)
    if isinstance(manager, SurrogateManager):
        return manager._channel_kind()
    return None


def _objective_of(frame: Any, component: Any) -> int | None:
    """Return the objective ``component`` learns below a parent with one each."""
    parent = None if frame is None else frame.component
    name = getattr(type(parent), "_one_child_per_objective", None)
    if name is None:
        return None
    for index, child in enumerate(getattr(parent, name)):
        if child is component:
            return index
    return None


def _fit_surrogate(run: Any, component: Any, binding: Any, a: dict, outer: Any) -> Any:
    from saealib.surrogate.training_set import _OBJECTIVE_TARGET, _collection_features

    data = _call_data(outer)
    x = np.asarray(a["train_x"], dtype=float)

    def rows() -> np.ndarray:
        if data is None or data.encoded:
            return x
        return np.asarray(
            _collection_features(data.archive, binding.problem.space, None), float
        )

    kind = _OBJECTIVE_TARGET if data is None else _learned_kind(data.manager)
    fitted_x = _fit_x(
        component,
        binding,
        rows,
        x.shape[1],
        encoded=data is not None and data.encoded,
    )
    fitted_f = None
    y = np.asarray(a["train_y"])
    if kind == _OBJECTIVE_TARGET:
        column = np.asarray(y, dtype=float).reshape(len(y), -1)
        fitted_f = _fit_f(
            component, binding, _objective_rows(outer, component, data, column)
        )
        if fitted_f is not None:
            a["train_y"] = _change_f(column, fitted_f).reshape(y.shape)
    if fitted_x is not None:
        a["train_x"] = fitted_x.forward(x)
    result = run(a)
    if fitted_x is not None or fitted_f is not None or _FITTED in vars(component):
        setattr(component, _FITTED, (fitted_x, fitted_f))
    return result


def _predict_surrogate(run: Any, component: Any, binding: Any, a: dict, outer: Any):
    fitted_x, fitted_f = vars(component).get(_FITTED, (None, None))
    given = a["test_x"]
    if fitted_x is not None:
        a["test_x"] = fitted_x.forward(given)
    prediction = run(a)
    if fitted_f is not None:
        prediction = _change_prediction(prediction, (_OBJECTIVE,), fitted_f, back=True)
    if fitted_x is not None and prediction.x is not None:
        prediction = copy.copy(prediction)
        prediction.x = np.atleast_2d(np.asarray(given, dtype=float))
    return prediction


def _score(run: Any, component: Any, binding: Any, a: dict, outer: Any) -> Any:
    """Run ``prepare`` or ``evaluate`` of an acquisition function."""
    from saealib.population._replaced import _ReplacedColumns
    from saealib.population.population import _in_bounds_rows

    archive = a.get("archive")
    if archive is None or not hasattr(archive, "get_array"):
        return run(a)
    encoded = getattr(archive, "_encoded", False) or not _has_bounds(binding.problem)
    chosen = _chosen(component, binding, "x")
    x = None
    if chosen.steps and (chosen.explicit or not encoded):
        x = np.asarray(archive.get_array("x"), dtype=float)
    fitted_x = None
    if x is not None:
        fitted_x = _fit_x(
            component,
            binding,
            lambda: x[_in_bounds_rows(archive)],
            x.shape[1],
            encoded=encoded,
        )
    fitted_f = None
    if "f" in archive.schema:
        fitted_f = _fit_f(component, binding, _finite_objectives(archive))
    if fitted_x is None and fitted_f is None:
        return run(a)
    columns = {}
    if fitted_x is not None:
        columns["x"] = fitted_x.forward(archive.get_array("x"))
        if a.get("candidates_x") is not None and len(a["candidates_x"]):
            a["candidates_x"] = fitted_x.forward(a["candidates_x"])
    if fitted_f is not None:
        columns["f"] = _change_f(archive.get_array("f"), fitted_f)
    a["archive"] = _ReplacedColumns(archive, columns)
    prediction = a.get("prediction")
    if prediction is not None:
        if fitted_f is not None:
            prediction = _change_prediction(
                prediction, _objective_channels(prediction), fitted_f, back=False
            )
        if fitted_x is not None and prediction.x is not None:
            prediction = copy.copy(prediction)
            prediction.x = fitted_x.forward(prediction.x)
        a["prediction"] = prediction
    return run(a)


def _objective_channels(prediction: Any) -> list[str]:
    from saealib.surrogate.prediction import _OBJECTIVE_TARGET, _channel_kind

    return [
        name
        for name, channel in prediction.channels.items()
        if _channel_kind(channel) == _OBJECTIVE_TARGET
    ]


_ADAPTERS: Final = {
    ("surrogate", "fit"): _fit_surrogate,
    ("surrogate", "predict"): _predict_surrogate,
    ("comparison_surrogate", "predict_proba"): _predict_surrogate,
    ("acquisition", "prepare"): _score,
    ("acquisition", "evaluate"): _score,
}


def _warn_unbound(component: Any, role: str, method: str) -> None:
    """Say that a setting does not count in a call outside a run."""
    if _own_setting(component) is not None and (role, method) in _ADAPTERS:
        warnings.warn(
            f"{type(component).__name__}.{method}() was called outside a run, so "
            "its with_transform() setting is not applied: the values are used as "
            "they are given.",
            UserWarning,
            stacklevel=4,
        )


def _search_coordinates(component: Any, features: np.ndarray, *, encoded: bool) -> Any:
    """Return what maps rows to the coordinates neighbours are searched in."""
    from saealib.component._bindings import _binding_of

    binding = _binding_of(component)
    if binding is None:
        return None
    return _fit_x(
        component,
        binding,
        lambda: np.asarray(features, dtype=float),
        features.shape[1],
        encoded=encoded,
    )

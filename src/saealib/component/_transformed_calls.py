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
    _Fitted,
    _own_setting,
)
from saealib.exceptions import ConfigurationError
from saealib.transforms import BoundsScaling, Scaling, Transform

_FITTED: Final = "_fitted_transform"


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
    chosen = _choose(component, "x")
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


def _fit_surrogate(run: Any, component: Any, binding: Any, a: dict, outer: Any) -> Any:
    from saealib.surrogate.training_set import _collection_features

    data = _call_data(outer)
    x = np.asarray(a["train_x"], dtype=float)

    def rows() -> np.ndarray:
        if data is None or data.encoded:
            return x
        return np.asarray(
            _collection_features(data.archive, binding.problem.space, None), float
        )

    fitted = _fit_x(
        component,
        binding,
        rows,
        x.shape[1],
        encoded=data is not None and data.encoded,
    )
    if fitted is not None:
        a["train_x"] = fitted.forward(x)
    result = run(a)
    if fitted is not None or _FITTED in vars(component):
        setattr(component, _FITTED, fitted)
    return result


def _predict_surrogate(run: Any, component: Any, binding: Any, a: dict, outer: Any):
    fitted = vars(component).get(_FITTED)
    if fitted is None:
        return run(a)
    given = a["test_x"]
    a["test_x"] = fitted.forward(given)
    prediction = run(a)
    if prediction.x is not None:
        prediction = copy.copy(prediction)
        prediction.x = np.atleast_2d(np.asarray(given, dtype=float))
    return prediction


_ADAPTERS: Final = {
    ("surrogate", "fit"): _fit_surrogate,
    ("surrogate", "predict"): _predict_surrogate,
    ("comparison_surrogate", "predict_proba"): _predict_surrogate,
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

"""Test helpers that attach evaluator limits to existing evaluator instances."""

from __future__ import annotations

from typing import Any

from _support.sticky import StickyDict

from saealib.evaluator import EvaluationLimits
from saealib.execution._step_execution import _Runtime

_LIMIT_KEYS = (
    "max_pending",
    "timeout",
    "max_reserved_fe",
    "max_reserved_cost",
    "retry_limit",
    "on_failure",
)


def attach_limits(evaluator: Any, **limits: Any) -> Any:
    """Return *evaluator* carrying the given limits."""
    if not limits:
        return evaluator
    current = evaluator.evaluation_limits
    base = {
        "max_pending": current.max_pending,
        "timeout": current.timeout,
        "max_reserved_fe": current.max_reserved_fe,
        "max_reserved_cost": current.max_reserved_cost,
        "retry_limit": current.retry_limit,
        "on_failure": current.on_failure,
    }
    base.update(
        {
            key: value
            for key, value in limits.items()
            if value is not None or key == "max_pending"
        }
    )
    configured = EvaluationLimits(**base)
    cls = type(evaluator)
    if "_configured_limits" not in cls.__dict__:
        cls = type(
            f"_{cls.__name__}WithLimits",
            (cls,),
            {
                "evaluation_limits": property(
                    lambda self: self.__dict__["_configured_limits"]
                )
            },
        )
        evaluator.__class__ = cls
    evaluator._configured_limits = configured
    return evaluator


def split_limits(options: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Pop limit keywords from *options* and return both mappings."""
    limits: dict[str, Any] = StickyDict({})
    for key in _LIMIT_KEYS:
        if key in options:
            limits[key] = options.pop(key)
    return options, limits


def configure_evaluator(evaluator: Any, options: dict[str, Any]) -> Any:
    """Attach any limit keywords in *options* to *evaluator*."""
    options, limits = split_limits(options)
    if limits:
        attach_limits(evaluator, **limits)
    return evaluator


def _runtime_configured(
    root: Any, problem: Any, evaluator: Any, **options: Any
) -> _Runtime:
    """Build a runtime whose evaluator carries any limits given as keywords."""
    options, limits = split_limits(options)
    if limits:
        attach_limits(evaluator, **limits)
    return _Runtime(root, problem, evaluator, **options)

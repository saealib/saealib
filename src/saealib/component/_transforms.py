"""The transform a component is given, and its steps applied to rows."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, Final

from saealib.exceptions import ConfigurationError, ValidationError
from saealib.transforms import BoundsScaling, Scaling, _Step

_KEY: Final = "_transform_setting"


class _Unset:
    def __repr__(self) -> str:
        return "<not set>"

    def __reduce__(self) -> str:
        return "_UNSET"


_UNSET: Final = _Unset()


@dataclass(frozen=True)
class _Setting:
    """What one component states; ``()`` keeps the units of the problem."""

    x: Any = _UNSET
    f: Any = _UNSET


def _as_steps(value: Any) -> tuple[Any, ...]:
    if value is None:
        return ()
    return tuple(value) if isinstance(value, (list, tuple)) else (value,)


def _steps_of(value: Any, name: str) -> tuple[Any, ...]:
    """Return ``value`` as independent steps, or refuse it."""
    steps = _as_steps(value)
    for step in steps:
        if not isinstance(step, _Step):
            hint = " (call the class)" if isinstance(step, type) else ""
            raise ValidationError(
                f"{name} takes None, one step such as BoundsScaling(), or a list of "
                f"steps, got {step!r}{hint}"
            )
        if name == "f" and not isinstance(step, Scaling):
            raise ValidationError(
                f"f takes only steps that subtract and divide, got "
                f"{type(step).__name__}: a predicted mean and standard deviation "
                "cannot be changed back exactly. Return the transformed objective "
                "from the objective function instead."
            )
        if name == "f" and isinstance(step, BoundsScaling):
            raise ValidationError(
                "f does not take BoundsScaling: objectives have no bounds. Use "
                "RangeScaling() or StandardScaling()."
            )
    return copy.deepcopy(steps)


def _check_default(cls: type) -> None:
    """Refuse a class whose ``default_transform`` cannot be used."""
    declared = cls.__dict__.get("default_transform", {})
    if not isinstance(declared, Mapping) or not set(declared) <= {"x", "f"}:
        raise ConfigurationError(
            f"{cls.__name__}.default_transform must be a dict with the keys 'x' "
            f"and 'f', such as {{'f': StandardScaling()}}, got {declared!r}"
        )
    for name, value in declared.items():
        _steps_of(value, name)


def _own_setting(component: Any) -> _Setting | None:
    """Return what ``with_transform`` stored on ``component``."""
    return getattr(component, "__dict__", {}).get(_KEY)


def _given_steps(setting: _Setting) -> dict[str, tuple[Any, ...]]:
    """Return the parts of ``setting`` that are set."""
    return {
        name: getattr(setting, name)
        for name in ("x", "f")
        if getattr(setting, name) is not _UNSET
    }


def _store_setting(component: Any, setting: _Setting | None) -> None:
    held = component.__dict__
    if setting is None:
        held.pop(_KEY, None)
    else:
        held[_KEY] = setting


def _set_transform(component: Any, given: Mapping[str, Any]) -> None:
    """Merge the parts of ``given`` that are set into the setting."""
    changes = {
        name: _steps_of(value, name)
        for name, value in given.items()
        if value is not _UNSET
    }
    _store_setting(component, replace(_own_setting(component) or _Setting(), **changes))

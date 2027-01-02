"""Shared internal helpers for differential-evolution parts."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from saealib._component_names import _component_name
from saealib.algorithm.base import _require_role
from saealib.exceptions import ValidationError

if TYPE_CHECKING:
    from saealib.algorithm.de._replacement import Replacement
    from saealib.crossover._crossover import Crossover
    from saealib.survivor_selection import SurvivorSelection


_BUILTIN_DE_CROSSOVER_MODULE = "saealib.crossover._de_crossover"


def _overrides_builtin_crossover_batch_only(crossover: Crossover) -> bool:
    """Return true when a built-in DE crossover subclass skips the rate method."""
    cls = type(crossover)
    for base in cls.__mro__:
        if (
            base.__module__ == _BUILTIN_DE_CROSSOVER_MODULE
            and "crossover_batch" in base.__dict__
            and "crossover_batch_with_rate" in base.__dict__
        ):
            if getattr(cls, "crossover_batch", None) is getattr(
                base, "crossover_batch", None
            ):
                return False
            return getattr(cls, "crossover_batch_with_rate", None) is getattr(
                base, "crossover_batch_with_rate", None
            )
    return False


def _supports_child_rate(crossover: Crossover) -> bool:
    if not callable(getattr(crossover, "crossover_batch_with_rate", None)):
        return False
    return not _overrides_builtin_crossover_batch_only(crossover)


def _child_rate_error(owner: str, crossover: Crossover) -> str:
    name = _component_name(crossover)
    if _overrides_builtin_crossover_batch_only(crossover):
        return (
            f"{owner} needs a crossover that implements crossover_batch_with_rate "
            f"when control is set, and {name} overrides crossover_batch without "
            "crossover_batch_with_rate; implement crossover_batch_with_rate or "
            "keep the inherited crossover_batch"
        )
    return (
        f"{owner} needs a crossover that accepts a per-child rate when control is "
        f"set: {name} must provide a public "
        "crossover_batch_with_rate(parents_batch, rates, bounds=None, rng=None) "
        "method"
    )


def _checked_component(
    component: object,
    role: str,
    *,
    owner: str,
) -> object:
    return _require_role(component, role, owner=owner)


def _checked_bool(name: str, value: object) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise ValidationError(f"{name} must be true or false, got {value!r}")
    return bool(value)


def _default_replacement() -> Replacement:
    from saealib.algorithm.de._replacement import OneToOneReplacement

    return OneToOneReplacement()


def _default_survivor_selection() -> SurvivorSelection:
    from saealib.survivor_selection import Truncation

    return Truncation()


__all__: list[str] = []

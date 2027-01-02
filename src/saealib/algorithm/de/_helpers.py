"""Shared internal helpers for differential-evolution parts."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from saealib.algorithm.base import _require_role
from saealib.exceptions import ValidationError

if TYPE_CHECKING:
    from saealib.algorithm.de._replacement import Replacement
    from saealib.crossover._crossover import Crossover
    from saealib.survivor_selection import SurvivorSelection


def _supports_child_rate(crossover: Crossover) -> bool:
    return callable(getattr(crossover, "_crossover_batch_with_rate", None)) or callable(
        getattr(crossover, "crossover_batch_with_rate", None)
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

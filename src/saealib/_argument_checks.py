"""Validation helpers for numeric construction and runtime arguments."""

from __future__ import annotations

import math
import numbers
from typing import Any

import numpy as np

from saealib.exceptions import ValidationError


def _is_bool(value: Any) -> bool:
    return isinstance(value, (bool, np.bool_))


def _integral_count(name: str, value: Any, minimum: int = 0) -> int:
    """Return a non-boolean integer or integral float at least ``minimum``."""
    if _is_bool(value):
        raise ValidationError(
            f"{name} must be an integer or an integral float >= {minimum}, "
            f"got {value!r}"
        )
    if isinstance(value, numbers.Integral):
        count = int(value)
    elif isinstance(value, numbers.Real):
        number = float(value)
        if not math.isfinite(number) or not number.is_integer():
            raise ValidationError(
                f"{name} must be an integer or an integral float >= {minimum}, "
                f"got {value!r}"
            )
        count = int(number)
    else:
        raise ValidationError(
            f"{name} must be an integer or an integral float >= {minimum}, "
            f"got {value!r}"
        )
    if count < minimum:
        raise ValidationError(
            f"{name} must be an integer or an integral float >= {minimum}, "
            f"got {value!r}"
        )
    return count


def _integer_count(name: str, value: Any, minimum: int = 1) -> int:
    """Return a non-boolean integer at least ``minimum``."""
    if _is_bool(value) or not isinstance(value, numbers.Integral):
        raise ValidationError(f"{name} must be an integer >= {minimum}, got {value!r}")
    count = int(value)
    if count < minimum:
        raise ValidationError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return count


def _positive_int(name: str, value: Any) -> int:
    """Return an integer of at least one."""
    return _integer_count(name, value, 1)


def _non_negative_int(name: str, value: Any) -> int:
    """Return an integer of at least zero."""
    return _integer_count(name, value, 0)


def _probability(name: str, value: Any) -> float:
    """Return a finite probability in ``[0, 1]``."""
    if _is_bool(value) or not isinstance(value, numbers.Real):
        raise ValidationError(f"{name} must be a probability in [0, 1], got {value!r}")
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValidationError(f"{name} must be a probability in [0, 1], got {value!r}")
    return number


def _finite_min(name: str, value: Any, minimum: float = 0.0) -> float:
    """Return a finite real number at least ``minimum``."""
    if _is_bool(value) or not isinstance(value, numbers.Real):
        raise ValidationError(
            f"{name} must be a finite number >= {minimum}, got {value!r}"
        )
    number = float(value)
    if not math.isfinite(number) or number < minimum:
        raise ValidationError(
            f"{name} must be a finite number >= {minimum}, got {value!r}"
        )
    return number


def _not_nan_real(name: str, value: Any) -> float:
    """Return a real number that is not NaN."""
    if _is_bool(value) or not isinstance(value, numbers.Real):
        raise ValidationError(
            f"{name} must be a real number that is not NaN, got {value!r}"
        )
    number = float(value)
    if math.isnan(number):
        raise ValidationError(
            f"{name} must be a real number that is not NaN, got {value!r}"
        )
    return number

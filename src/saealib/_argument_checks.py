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
    """Return a non-boolean integer or integral float at least ``minimum``."""
    if _is_bool(value):
        raise ValidationError(f"{name} must be an integer >= {minimum}, got {value!r}")
    if isinstance(value, numbers.Integral):
        count = int(value)
    elif isinstance(value, numbers.Real):
        number = float(value)
        if not math.isfinite(number) or not number.is_integer():
            raise ValidationError(
                f"{name} must be an integer >= {minimum}, got {value!r}"
            )
        count = int(number)
    else:
        raise ValidationError(f"{name} must be an integer >= {minimum}, got {value!r}")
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


def _variable_probability(name: str, value: Any) -> float | np.ndarray:
    """Return a scalar or per-variable probability in ``[0, 1]``."""
    if _is_bool(value):
        raise ValidationError(f"{name} must be a probability in [0, 1], got {value!r}")
    if isinstance(value, numbers.Real):
        return _probability(name, value)
    try:
        array = np.asarray(value)
    except (TypeError, ValueError):
        array = None
    try:
        items = np.asarray(value, dtype=object).reshape(-1)
    except (TypeError, ValueError):
        items = ()
    if any(isinstance(item, (bool, np.bool_)) for item in items):
        raise ValidationError(f"{name} must be a probability in [0, 1], got {value!r}")
    if array is not None and array.ndim == 0:
        if array.dtype.kind not in "iuf":
            raise ValidationError(
                f"{name} must be a probability in [0, 1], got {value!r}"
            )
        return _probability(name, array.item())
    if (
        array is None
        or array.ndim != 1
        or not len(array)
        or array.dtype.kind not in "iuf"
    ):
        raise ValidationError(f"{name} must be a probability in [0, 1], got {value!r}")
    numbers_array = np.array(array, dtype=float, copy=True)
    if not np.all(np.isfinite(numbers_array)) or np.any(
        (numbers_array < 0.0) | (numbers_array > 1.0)
    ):
        raise ValidationError(f"{name} must be a probability in [0, 1], got {value!r}")
    return numbers_array


def _positive_probability(name: str, value: Any) -> float:
    """Return a finite probability in ``(0, 1]``."""
    if _is_bool(value) or not isinstance(value, numbers.Real):
        raise ValidationError(f"{name} must be in (0, 1], got {value!r}")
    number = float(value)
    if not math.isfinite(number) or not 0.0 < number <= 1.0:
        raise ValidationError(f"{name} must be in (0, 1], got {value!r}")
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

"""Global random-state helpers for tests that touch process-wide generators."""

from __future__ import annotations

import random
from collections.abc import Generator
from typing import Any

import numpy as np
import pytest


def numpy_global_state_equals(left: tuple[Any, ...], right: tuple[Any, ...]) -> bool:
    """Return whether two NumPy global generator states are the same."""
    return (
        left[0] == right[0]
        and np.array_equal(left[1], right[1])
        and left[2:] == right[2:]
    )


@pytest.fixture(autouse=True)
def restore_global_rngs() -> Generator[None]:
    """Restore both global generators after each test of the importing module."""
    python_state = random.getstate()
    numpy_state = np.random.get_state()  # noqa: NPY002
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)  # noqa: NPY002

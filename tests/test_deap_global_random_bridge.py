"""Tests for the DEAP global-random-state bridge helpers."""

from __future__ import annotations

import random
from collections.abc import Mapping
from typing import Any

import numpy as np
import pytest
from _support.narrowing import random_state_tuple

from saealib._rng import (
    seeded_global_numpy_random,
    seeded_global_random,
)


def _state_after_one_seed_draw(seed: int) -> Mapping[str, Any]:
    rng = np.random.default_rng(seed)
    rng.integers(0, 2**32)
    return rng.bit_generator.state


def _numpy_global_state_equals(left: tuple[Any, ...], right: tuple[Any, ...]) -> bool:
    return (
        left[0] == right[0]
        and np.array_equal(left[1], right[1])
        and left[2:] == right[2:]
    )


def test_seeded_global_random_restores_state_after_success() -> None:
    random.seed(123)
    before = random.getstate()
    with seeded_global_random(np.random.default_rng(1)):
        assert random.getstate() != before
    assert random.getstate() == before


def test_seeded_global_random_restores_state_when_body_raises() -> None:
    random.seed(123)
    before = random.getstate()
    with (
        pytest.raises(RuntimeError, match="body failure"),
        seeded_global_random(np.random.default_rng(1)),
    ):
        raise RuntimeError("body failure")
    assert random.getstate() == before


def test_seeded_global_numpy_random_restores_state_after_success() -> None:
    np.random.seed(123)  # noqa: NPY002
    before = random_state_tuple(np.random.get_state())  # noqa: NPY002
    with seeded_global_numpy_random(np.random.default_rng(1)):
        current = random_state_tuple(np.random.get_state())  # noqa: NPY002
        assert not _numpy_global_state_equals(current, before)
    after = random_state_tuple(np.random.get_state())  # noqa: NPY002
    assert _numpy_global_state_equals(after, before)


def test_seeded_global_numpy_random_restores_state_when_body_raises() -> None:
    np.random.seed(123)  # noqa: NPY002
    before = random_state_tuple(np.random.get_state())  # noqa: NPY002
    with (
        pytest.raises(RuntimeError, match="body failure"),
        seeded_global_numpy_random(np.random.default_rng(1)),
    ):
        raise RuntimeError("body failure")
    current = random_state_tuple(np.random.get_state())  # noqa: NPY002
    assert _numpy_global_state_equals(current, before)


def test_seeded_global_random_body_sees_state_derived_from_generator() -> None:
    draws = []
    for _ in range(2):
        with seeded_global_random(np.random.default_rng(7)):
            draws.append([random.random() for _ in range(3)])
    assert draws[0] == draws[1]

    rng = np.random.default_rng(7)
    with seeded_global_random(rng):
        pass
    assert rng.bit_generator.state == _state_after_one_seed_draw(7)


def test_seeded_global_numpy_random_body_sees_state_derived_from_generator() -> None:
    draws = []
    for _ in range(2):
        with seeded_global_numpy_random(np.random.default_rng(7)):
            draws.append(np.random.random(3))  # noqa: NPY002
    np.testing.assert_array_equal(draws[0], draws[1])

    rng = np.random.default_rng(7)
    with seeded_global_numpy_random(rng):
        pass
    assert rng.bit_generator.state == _state_after_one_seed_draw(7)

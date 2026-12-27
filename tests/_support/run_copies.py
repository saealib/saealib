"""Find the copy a run made of a component a test handed in."""

from __future__ import annotations

import inspect
from typing import Any

import numpy as np
import pytest

from saealib.component import Component
from saealib.exceptions import ConfigurationError


def assert_unbound(component: Any) -> None:
    """Check that no open run binds ``component``."""
    with pytest.raises(ConfigurationError) as refused:
        component.rng
    assert refused.value.code == "component_unbound"


def assert_same_arguments(left: Any, right: Any, skip: tuple[str, ...] = ()) -> None:
    """Compare what two components show for each argument of their constructors.

    ``skip`` names arguments left out, in the components and in their children.
    """
    assert type(left) is type(right)
    for name in inspect.signature(type(left)).parameters:
        if name in skip or name in ("problem", "shared") or not hasattr(left, name):
            continue
        _assert_same(getattr(left, name), getattr(right, name), skip, name)


def _assert_same(left: Any, right: Any, skip: tuple[str, ...], name: str) -> None:
    assert type(left) is type(right), name
    if isinstance(left, Component):
        assert left is not right, name
        assert_same_arguments(left, right, skip)
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right), name
        for pair in zip(left, right, strict=True):
            _assert_same(*pair, skip, name)
    elif isinstance(left, dict):
        assert list(left) == list(right), name
        for key in left:
            _assert_same(left[key], right[key], skip, name)
    elif isinstance(left, (np.ndarray, int, float, str)):
        np.testing.assert_array_equal(left, right, name)


def run_copy(runtime: Any, original: Any, *, changed: tuple[str, ...] = ()) -> Any:
    """Return the run's component for ``original`` after checking both.

    The run holds another object of the same class with the same constructor
    arguments, and the object the test handed in is unbound.  ``changed`` names the
    arguments the run has written in its own copy since.
    """
    run = getattr(runtime, "_runtime", runtime)
    known = run._replacement_copies[id(original)]
    assert known.original() is original
    assert known.copied is not original
    assert_unbound(original)
    assert_same_arguments(original, known.copied, changed)
    return known.copied

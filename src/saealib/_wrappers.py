"""Shared state and declaration helpers for wrapper components."""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

import numpy as np

from saealib.component.config import _picklable_value
from saealib.exceptions import ValidationError

_CrossoverHook = Callable[
    [np.ndarray, np.ndarray, np.random.Generator],
    np.ndarray,
]
_MutationHook = Callable[
    [np.ndarray, tuple, np.random.Generator],
    np.ndarray,
]
_SurrogateHook = Callable[
    [np.ndarray, np.ndarray, np.random.Generator],
    None,
]
_DECLARATION_NAMES = (
    "_assumptions",
    "_required_runtime_capabilities",
    "_offered_runtime_capabilities",
    "_representation_requirement",
    "_requires_complete_batch",
)
_NO_DECLARATION = object()


def _wrapper_state(wrapper: Any) -> dict[str, Any]:
    """Return the pickled state of a wrapper, dropping an unpicklable hook tuple."""
    state = dict(vars(wrapper))
    hooks = state.get("hooks")
    if type(hooks) is tuple and any(not _picklable_value(hook) for hook in hooks):
        state["hooks"] = ()
    return state


def _wrapper_copy(wrapper: Any) -> Any:
    """Return a shallow copy of a wrapper that keeps its hooks."""
    clone = type(wrapper).__new__(type(wrapper))
    clone.__dict__.update(vars(wrapper))
    return clone


def _wrapper_deepcopy(wrapper: Any, memo: dict[int, Any]) -> Any:
    """Return a deep copy of a wrapper that keeps its hooks."""
    clone = type(wrapper).__new__(type(wrapper))
    memo[id(wrapper)] = clone
    for name, value in vars(wrapper).items():
        object.__setattr__(clone, name, copy.deepcopy(value, memo))
    return clone


def _hook_rng(wrapper: Any, rng: np.random.Generator | None) -> Any:
    return wrapper.rng if rng is None else rng


def _copy_declarations(wrapper: Any, inner: Any) -> None:
    for name in _DECLARATION_NAMES:
        value = getattr(inner, name, _NO_DECLARATION)
        if value is not _NO_DECLARATION:
            setattr(wrapper, name, value)


def _fit_hooks(
    wrapper: Any,
    train_x: np.ndarray,
    train_y: np.ndarray,
) -> None:
    if not wrapper.hooks:
        return
    rng = wrapper.rng
    for hook in wrapper.hooks:
        hook(train_x, train_y, rng)


def _checked_hook_result(
    hook: Callable[..., Any],
    result: Any,
    expected_shape: tuple[int, ...],
) -> np.ndarray:
    """Return one hook result as an array after checking its shape."""
    array = np.asarray(result)
    if array.shape != expected_shape:
        name = getattr(hook, "__name__", type(hook).__name__)
        raise ValidationError(
            f"post hook {name} returned shape {array.shape}, expected {expected_shape}"
        )
    return array

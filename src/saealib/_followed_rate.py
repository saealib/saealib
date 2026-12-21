"""Support for default typed operators whose rate follows a GA slot."""

from __future__ import annotations

import copy
from typing import Any

from saealib.exceptions import ValidationError

FOLLOW_OWNED = "_follow_owned"


class UnrepresentableFollowedDefaultError(ValidationError):
    """Raised when a changed following default operator cannot be saved."""


def _state(operator: Any) -> dict[str, Any] | None:
    """Return the instance dictionary of one operator, when it has one."""
    state = getattr(operator, "__dict__", None)
    return state if isinstance(state, dict) else None


def _follows_default(operator: Any) -> bool:
    """Return whether the operator's rate belongs to its owning GA slot."""
    state = _state(operator)
    return state is not None and bool(state.get(FOLLOW_OWNED))


def _mark_following(operator: Any) -> Any:
    """Mark a newly built default typed operator as following its GA slot."""
    state = _state(operator)
    if state is not None:
        state[FOLLOW_OWNED] = True
    return operator


def _freeze_followed_copy(operator: Any) -> Any:
    """Copy one following default operator with its current rate made fixed."""
    state = _state(operator)
    if state is None or not state.get(FOLLOW_OWNED):
        return operator
    copied = copy.copy(operator)
    copied_state = _state(copied)
    if copied_state is not None:
        copied_state.pop(FOLLOW_OWNED, None)
    return copied

"""Which optimization is running a role call on the current thread."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

_ACTIVE_OPTIMIZATION: ContextVar[Any] = ContextVar(
    "saealib_active_optimization", default=None
)


@contextmanager
def _activating(optimization: Any) -> Generator[None]:
    """Make ``optimization`` the optimization whose role code runs."""
    token = _ACTIVE_OPTIMIZATION.set(optimization)
    try:
        yield
    finally:
        _ACTIVE_OPTIMIZATION.reset(token)


def _current_optimization() -> Any:
    """Return the optimization whose role code runs, or ``None``."""
    return _ACTIVE_OPTIMIZATION.get()

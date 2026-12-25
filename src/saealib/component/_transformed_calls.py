"""Change what a component reads, right before its role method runs."""

from __future__ import annotations

from typing import Any, Final


def _same_role_inside(component: Any, role: str) -> bool:
    """Return whether ``component`` holds a component of ``role`` as a child."""
    from saealib.component.base import Component
    from saealib.component.roles import roles_of

    def carries(value: Any) -> bool:
        if isinstance(value, dict):
            return any(carries(item) for item in value.values())
        if isinstance(value, (list, tuple)):
            return any(carries(item) for item in value)
        return isinstance(value, Component) and any(
            held.name == role for held in roles_of(type(value))
        )

    return any(carries(value) for value in vars(component).values())


_ADAPTERS: Final[dict[tuple[str, str], Any]] = {}

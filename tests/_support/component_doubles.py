"""Small component, problem, and marker doubles shared by component tests."""

from __future__ import annotations

import enum
from typing import Any

from saealib.component import Component, Role, RoleMethod


class ConfigValue(Component):
    def __init__(self, value: Any) -> None:
        self.value = value


class SingleObjectiveProblemStub:
    direction = (-1.0,)
    n_obj = 1


class _DefaultMode(enum.Enum):
    DEFAULT = 0


class SharedDefaultMarker:
    def __reduce__(self) -> str:
        return "SHARED_DEFAULT"


SHARED_DEFAULT = SharedDefaultMarker()


def role_with_methods(name: str, *methods: RoleMethod) -> Role:
    return Role(name=name, methods=methods)

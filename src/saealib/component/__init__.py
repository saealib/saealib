"""The component base, positions, tree, and the captured configuration."""

from saealib.component._standalone import standalone
from saealib.component.base import Component
from saealib.component.parameters import runtime_parameters, updates
from saealib.component.roles import (
    NO_DEFAULT,
    ParameterKind,
    ParameterSpec,
    Role,
    RoleMethod,
    register_role,
    role_method,
    roles_of,
)

__all__ = [
    "NO_DEFAULT",
    "Component",
    "ParameterKind",
    "ParameterSpec",
    "Role",
    "RoleMethod",
    "register_role",
    "role_method",
    "roles_of",
    "runtime_parameters",
    "standalone",
    "updates",
]


def __getattr__(name: str) -> object:
    from saealib._migration import _missing_attribute

    raise _missing_attribute(__name__, name)

"""The component base, positions, tree, and the captured configuration."""

from saealib.component._standalone import standalone
from saealib.component.base import Component
from saealib.component.config import (
    ComponentReference,
    Configuration,
    ConfigurationEntry,
    UnrecordedValue,
    UnverifiedValue,
    build_from_spec,
    capture_configuration,
)
from saealib.component.parameters import (
    diagnostic_for,
    runtime_parameters,
    settable_parameters,
    updates,
)
from saealib.component.position import (
    Attribute,
    Index,
    Key,
    Position,
    PositionSegment,
)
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
from saealib.component.tree import ComponentTree, build_tree

__all__ = [
    "NO_DEFAULT",
    "Attribute",
    "Component",
    "ComponentReference",
    "ComponentTree",
    "Configuration",
    "ConfigurationEntry",
    "Index",
    "Key",
    "ParameterKind",
    "ParameterSpec",
    "Position",
    "PositionSegment",
    "Role",
    "RoleMethod",
    "UnrecordedValue",
    "UnverifiedValue",
    "build_from_spec",
    "build_tree",
    "capture_configuration",
    "diagnostic_for",
    "register_role",
    "role_method",
    "roles_of",
    "runtime_parameters",
    "settable_parameters",
    "standalone",
    "updates",
]

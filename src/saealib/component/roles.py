"""The role table: library-owned method contracts carried by base classes.

A role names a base class, the methods that base class contributes, and for each
method the parameters a caller may pass and a short description of the return
value.  The role of a component is found through its MRO: a class carries every
role registered for a base it inherits from, nearest first.  A user declares
nothing.

A role method has a receiver (``self`` or ``cls``) and a fixed list of
parameters after it.  ``*args`` and ``**kwargs`` belong to an override, not to
the role table.  A subclass may override a role method as long as the override
can receive the receiver by position, keeps every role parameter in the same
position and under the same name, accepts by keyword every role parameter a
caller may pass by keyword, and does not make an optional role parameter
required.  An override may add only parameters with defaults and trailing
``*args`` or ``**kwargs``; it may not absorb a named role parameter into a
variadic parameter.  Methods that are not role methods are free.  Two roles in
one class lineage may not define the same role name or the same method name.

The registry is keyed by class identity only.  It holds each base class weakly,
and the default values in a role table are limited to values that do not hold a
class, so a temporary class and its registration are collected together.  The
same `Role` instance may be registered on several bases; a class that inherits
those bases reports the role once, at the nearest registration in its MRO.

Only a class that inherits `Component` carries the contract.  A role may be
registered for a mixin, so that a component class combining the mixin and
`Component` picks it up, but `roles_of` and `role_method` report nothing for a
class that does not inherit `Component`.
"""

from __future__ import annotations

import inspect
import threading
import types
import weakref
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any, Final, NamedTuple, cast

from saealib.exceptions import ConfigurationError, ValidationError

__all__ = [
    "NO_DEFAULT",
    "ParameterKind",
    "ParameterSpec",
    "Role",
    "RoleMethod",
    "register_role",
    "role_method",
    "roles_of",
]


class ParameterKind(str, Enum):
    """Kind of a parameter or of an override parameter.

    Attributes
    ----------
    POSITIONAL_ONLY : str
        Passed by position only.
    POSITIONAL_OR_KEYWORD : str
        Passed by position or by name.
    VAR_POSITIONAL : str
        Accepts any number of extra positional arguments; not a role-table kind.
    KEYWORD_ONLY : str
        Passed by name only.
    VAR_KEYWORD : str
        Accepts any number of extra named arguments; not a role-table kind.
    """

    POSITIONAL_ONLY = "positional_only"
    POSITIONAL_OR_KEYWORD = "positional_or_keyword"
    VAR_POSITIONAL = "var_positional"
    KEYWORD_ONLY = "keyword_only"
    VAR_KEYWORD = "var_keyword"


class _NoDefault:
    """Marker of a parameter without a default."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "NO_DEFAULT"


NO_DEFAULT: Final = _NoDefault()

_ORDER: Final = {
    ParameterKind.POSITIONAL_ONLY: 0,
    ParameterKind.POSITIONAL_OR_KEYWORD: 1,
    ParameterKind.VAR_POSITIONAL: 2,
    ParameterKind.KEYWORD_ONLY: 3,
    ParameterKind.VAR_KEYWORD: 4,
}
_POSITIONAL_KINDS: Final = frozenset(
    (ParameterKind.POSITIONAL_ONLY, ParameterKind.POSITIONAL_OR_KEYWORD)
)
_VARIADIC_KINDS: Final = frozenset(
    (ParameterKind.VAR_POSITIONAL, ParameterKind.VAR_KEYWORD)
)
_LITERAL_TYPES: Final = frozenset((bool, int, float, str))
_UNKNOWN_ROLE: Final = "unknown_role"
_ROLE_SIGNATURE_MISMATCH: Final = "role_signature_mismatch"
_ROLE_CONFLICT: Final = "role_conflict"

_CLASS_DICT_DESCRIPTOR: Final[Any] = type.__dict__["__dict__"]
_MRO_DESCRIPTOR: Final[Any] = type.__dict__["__mro__"]
_CLASS_NAME_DESCRIPTOR: Final[Any] = type.__dict__["__name__"]
_COMPONENT_BASE: type | None = None
_ROLE_LOCK: Final = threading.RLock()
_REJECTED_CLASSES: dict[int, weakref.ref[type]] = {}


def _bind_component_base(base: type) -> None:
    """Record the component base whose subclasses carry role contracts."""
    global _COMPONENT_BASE
    _COMPONENT_BASE = base


def _mro(cls: type) -> tuple[type, ...]:
    """Return the real method resolution order without a metaclass attribute."""
    return cast(tuple[type, ...], _MRO_DESCRIPTOR.__get__(cls, type))


def _class_dict(cls: type) -> Mapping[str, Any]:
    """Return a class namespace without a metaclass attribute."""
    return cast(Mapping[str, Any], _CLASS_DICT_DESCRIPTOR.__get__(cls, type))


def _class_name(cls: type) -> str:
    """Return the class name without a metaclass attribute."""
    return cast(str, _CLASS_NAME_DESCRIPTOR.__get__(cls, type))


def _is_component_class(cls: type) -> bool:
    base = _COMPONENT_BASE
    return base is not None and any(ancestor is base for ancestor in _mro(cls))


def _is_dunder(name: str) -> bool:
    return len(name) > 4 and name.startswith("__") and name.endswith("__")


def _is_role_default(value: Any) -> bool:
    if value is None or type(value) in _LITERAL_TYPES:
        return True
    if type(value) is tuple:
        return all(_is_role_default(item) for item in value)
    return False


@dataclass(frozen=True)
class ParameterSpec:
    """One parameter of a role method.

    Attributes
    ----------
    name : str
        Name the caller may use, and that an override must keep.
    kind : ParameterKind
        Whether the caller passes the parameter by position, by name, or both.
        A role table takes fixed-length parameters only.
    default : object
        Default value, or `NO_DEFAULT` when the parameter is required.  A
        default is ``None``, ``bool``, ``int``, ``float``, ``str``, or a tuple
        of those values; the table never holds a class through a default.
    """

    name: str
    kind: ParameterKind = ParameterKind.POSITIONAL_OR_KEYWORD
    default: Any = NO_DEFAULT

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.isidentifier():
            raise ValidationError("A role parameter name must be a Python identifier")
        if not isinstance(self.kind, ParameterKind):
            raise ValidationError("A role parameter kind must be a ParameterKind")
        if self.kind in _VARIADIC_KINDS:
            raise ValidationError(
                "A role table takes fixed-length parameters; *args and **kwargs "
                "belong to an override"
            )
        if self.default is not NO_DEFAULT and not _is_role_default(self.default):
            raise ValidationError(
                "A role parameter default must be None, bool, int, float, str, "
                "or a tuple of those values"
            )

    @property
    def has_default(self) -> bool:
        """Return whether a caller may omit the parameter."""
        return self.default is not NO_DEFAULT


@dataclass(frozen=True)
class RoleMethod:
    """One method a role contributes.

    Attributes
    ----------
    name : str
        Method name; dunder names are not role methods.
    parameters : tuple of ParameterSpec
        Fixed-length parameters after ``self`` or ``cls``, in call order.
    returns : str
        Short description of the return value.
    """

    name: str
    parameters: tuple[ParameterSpec, ...]
    returns: str

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.isidentifier():
            raise ValidationError("A role method name must be a Python identifier")
        if _is_dunder(self.name):
            raise ValidationError(
                f"{self.name!r} is a dunder method, so it is not a role method"
            )
        parameters = tuple(self.parameters)
        names: set[str] = set()
        last_order = -1
        default_seen = False
        for parameter in parameters:
            if not isinstance(parameter, ParameterSpec):
                raise ValidationError(
                    "Role method parameters must be ParameterSpec values"
                )
            if parameter.name in names:
                raise ValidationError(
                    f"Role method {self.name!r} repeats parameter {parameter.name!r}"
                )
            names.add(parameter.name)
            order = _ORDER[parameter.kind]
            if order < last_order:
                raise ValidationError(
                    f"Role method {self.name!r} does not order its parameters"
                )
            last_order = order
            if parameter.kind in _POSITIONAL_KINDS:
                if parameter.has_default:
                    default_seen = True
                elif default_seen:
                    raise ValidationError(
                        f"Role method {self.name!r} puts a required positional "
                        "parameter after one with a default"
                    )
            else:
                default_seen = False
        if not isinstance(self.returns, str) or not self.returns:
            raise ValidationError("A role method needs a short return description")
        object.__setattr__(self, "parameters", parameters)

    @property
    def parameter_names(self) -> tuple[str, ...]:
        """Return the parameter names in call order."""
        return tuple(parameter.name for parameter in self.parameters)


@dataclass(frozen=True)
class Role:
    """A library-owned role carried by a base class.

    Attributes
    ----------
    name : str
        Role name.
    methods : tuple of RoleMethod
        Methods the role contributes.
    """

    name: str
    methods: tuple[RoleMethod, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.isidentifier():
            raise ValidationError("A role name must be a Python identifier")
        methods = tuple(self.methods)
        names: set[str] = set()
        for method in methods:
            if not isinstance(method, RoleMethod):
                raise ValidationError("Role methods must be RoleMethod values")
            if method.name in names:
                raise ValidationError(
                    f"Role {self.name!r} repeats method {method.name!r}"
                )
            names.add(method.name)
        object.__setattr__(self, "methods", methods)

    @property
    def method_names(self) -> frozenset[str]:
        """Return the method names the role contributes."""
        return frozenset(method.name for method in self.methods)

    def method(self, name: str) -> RoleMethod | None:
        """Return the method named ``name``, or ``None`` when the role has none."""
        for method in self.methods:
            if method.name == name:
                return method
        return None


class _Registration(NamedTuple):
    """The role bound to one class, with a weak reference to that class."""

    base_ref: weakref.ref[type]
    role: Role


class _ActualParameter(NamedTuple):
    """One parameter of the function that overrides a role method."""

    name: str
    kind: ParameterKind
    has_default: bool


_REGISTRATIONS: dict[int, tuple[_Registration, ...]] = {}


def _registrations_for(
    table: Mapping[int, tuple[_Registration, ...]], cls: type
) -> tuple[_Registration, ...]:
    registrations = table.get(id(cls), ())
    if any(registration.base_ref() is not cls for registration in registrations):
        return ()
    return registrations


def _registrations_in_mro(
    table: Mapping[int, tuple[_Registration, ...]], cls: type
) -> tuple[_Registration, ...]:
    found: list[_Registration] = []
    seen: set[int] = set()
    for ancestor in _mro(cls):
        for registration in _registrations_for(table, ancestor):
            if id(registration.role) not in seen:
                found.append(registration)
                seen.add(id(registration.role))
    return tuple(found)


def _forget(identifier: int) -> Callable[[weakref.ref[type]], None]:
    def remove(reference: weakref.ref[type]) -> None:
        registrations = _REGISTRATIONS.get(identifier)
        if registrations is not None and any(
            registration.base_ref is reference for registration in registrations
        ):
            del _REGISTRATIONS[identifier]

    return remove


def _forget_rejected(identifier: int) -> Callable[[weakref.ref[type]], None]:
    def remove(reference: weakref.ref[type]) -> None:
        if _REJECTED_CLASSES.get(identifier) is reference:
            del _REJECTED_CLASSES[identifier]

    return remove


def _remember_rejected(cls: type) -> None:
    _REJECTED_CLASSES[id(cls)] = weakref.ref(cls, _forget_rejected(id(cls)))


def _is_rejected(cls: type) -> bool:
    reference = _REJECTED_CLASSES.get(id(cls))
    if reference is None:
        return False
    if reference() is cls:
        return True
    del _REJECTED_CLASSES[id(cls)]
    return False


def _descendants(cls: type) -> Iterator[type]:
    pending = list(type.__subclasses__(cls))
    seen: set[int] = set()
    while pending:
        descendant = pending.pop()
        if id(descendant) in seen:
            continue
        seen.add(id(descendant))
        yield descendant
        pending.extend(type.__subclasses__(descendant))


def _function_parameters(
    function: types.FunctionType,
) -> tuple[tuple[_ActualParameter, ...] | None, str | None]:
    if "__signature__" in function.__dict__:
        return None, "has an explicit __signature__"
    code = function.__code__
    names = code.co_varnames
    positional_count = code.co_argcount
    positional_only_count = code.co_posonlyargcount
    keyword_only_count = code.co_kwonlyargcount
    defaults = function.__defaults__
    if defaults is None:
        defaults = ()
    elif type(defaults) is not tuple:
        return None, "has a non-plain __defaults__"
    keyword_defaults = function.__kwdefaults__
    if keyword_defaults is None:
        keyword_defaults = {}
    elif type(keyword_defaults) is not dict:
        return None, "has a non-plain __kwdefaults__"
    first_default = positional_count - len(defaults)
    parameters: list[_ActualParameter] = []
    for index in range(positional_count):
        kind = (
            ParameterKind.POSITIONAL_ONLY
            if index < positional_only_count
            else ParameterKind.POSITIONAL_OR_KEYWORD
        )
        parameters.append(_ActualParameter(names[index], kind, index >= first_default))
    name_index = positional_count
    keyword_only_names = names[name_index : name_index + keyword_only_count]
    name_index += keyword_only_count
    var_positional: str | None = None
    if code.co_flags & inspect.CO_VARARGS:
        var_positional = names[name_index]
        name_index += 1
    var_keyword: str | None = None
    if code.co_flags & inspect.CO_VARKEYWORDS:
        var_keyword = names[name_index]
    if var_positional is not None:
        parameters.append(
            _ActualParameter(
                var_positional, ParameterKind.VAR_POSITIONAL, has_default=False
            )
        )
    for name in keyword_only_names:
        parameters.append(
            _ActualParameter(
                name,
                ParameterKind.KEYWORD_ONLY,
                has_default=name in keyword_defaults,
            )
        )
    if var_keyword is not None:
        parameters.append(
            _ActualParameter(var_keyword, ParameterKind.VAR_KEYWORD, has_default=False)
        )
    return tuple(parameters), None


def _effective_method(
    cls: type, name: str
) -> tuple[type | None, tuple[_ActualParameter, ...] | None, str | None]:
    for definer in _mro(cls):
        class_dict = _class_dict(definer)
        if name not in class_dict:
            continue
        raw = class_dict[name]
        receiver = True
        if type(raw) is staticmethod:
            function = raw.__func__
            receiver = False
        elif type(raw) is classmethod:
            function = raw.__func__
        elif type(raw) is types.FunctionType:
            function = raw
        else:
            return definer, None, "is not a Python function"
        if type(function) is not types.FunctionType:
            return definer, None, "does not hold a Python function"
        parameters, problem = _function_parameters(function)
        if problem is not None:
            return definer, None, problem
        assert parameters is not None
        if not receiver:
            return definer, parameters, None
        if not parameters:
            return definer, None, "does not accept a receiver"
        first = parameters[0]
        if first.kind in (
            ParameterKind.KEYWORD_ONLY,
            ParameterKind.VAR_KEYWORD,
        ):
            return definer, None, "does not accept a receiver by position"
        return definer, parameters[1:], None
    return None, None, "is not defined by the class or its bases"


def _mismatch(
    role_method_definition: RoleMethod, actual: tuple[_ActualParameter, ...]
) -> str | None:
    actual_by_name = {parameter.name: parameter for parameter in actual}
    role_names = set(role_method_definition.parameter_names)
    for role_parameter in role_method_definition.parameters:
        parameter = actual_by_name.get(role_parameter.name)
        if parameter is None:
            return (
                f"does not accept parameter {role_parameter.name!r}; a role "
                "parameter is not renamed, removed, or absorbed by *args or **kwargs"
            )
        if parameter.kind in _VARIADIC_KINDS:
            return (
                f"does not accept parameter {role_parameter.name!r} by itself; "
                "a role parameter is not absorbed by *args or **kwargs"
            )
        if role_parameter.kind is ParameterKind.POSITIONAL_ONLY:
            if parameter.kind not in _POSITIONAL_KINDS:
                return f"does not accept parameter {role_parameter.name!r} by position"
        elif role_parameter.kind is ParameterKind.POSITIONAL_OR_KEYWORD:
            if parameter.kind is not ParameterKind.POSITIONAL_OR_KEYWORD:
                return (
                    f"does not accept parameter {role_parameter.name!r} by name and "
                    "position"
                )
        elif (
            role_parameter.kind is ParameterKind.KEYWORD_ONLY
            and parameter.kind
            not in (
                ParameterKind.KEYWORD_ONLY,
                ParameterKind.POSITIONAL_OR_KEYWORD,
            )
        ):
            return f"does not accept parameter {role_parameter.name!r} by name"
        if role_parameter.has_default and not parameter.has_default:
            return f"makes optional parameter {role_parameter.name!r} required"
    role_positional = [
        parameter
        for parameter in role_method_definition.parameters
        if parameter.kind in _POSITIONAL_KINDS
    ]
    actual_positional = [
        parameter for parameter in actual if parameter.kind in _POSITIONAL_KINDS
    ]
    if len(actual_positional) < len(role_positional):
        return "accepts fewer positional parameters than the role"
    for index, (role_parameter, parameter) in enumerate(
        zip(role_positional, actual_positional)
    ):
        if parameter.name != role_parameter.name:
            return f"moves parameter {role_parameter.name!r} away from position {index}"
    for parameter in actual:
        if parameter.name in role_names:
            continue
        if parameter.kind in _VARIADIC_KINDS:
            continue
        if not parameter.has_default:
            return f"adds required parameter {parameter.name!r}"
    return None


def _signature_error(
    cls: type, role: Role, method: RoleMethod, reason: str
) -> ConfigurationError:
    return ConfigurationError(
        f"{_class_name(cls)}.{method.name} does not satisfy role {role.name!r}: "
        f"the override {reason}",
        code=_ROLE_SIGNATURE_MISMATCH,
    )


def _conflict_message(base: type, role: Role, other: Role, other_base: type) -> str:
    if role.name == other.name:
        return (
            f"{_class_name(base)} would carry role {role.name!r} together with "
            f"the role of the same name registered for {_class_name(other_base)}"
        )
    shared = role.method_names & other.method_names
    name = min(shared)
    return (
        f"{_class_name(base)} would carry role {role.name!r} and role "
        f"{other.name!r} registered for {_class_name(other_base)}, which both "
        f"define {name!r}"
    )


def _validate_class(table: Mapping[int, tuple[_Registration, ...]], cls: type) -> None:
    registrations = _registrations_in_mro(table, cls)
    if not registrations:
        return
    for index, registration in enumerate(registrations):
        for other in registrations[index + 1 :]:
            left = registration.role
            right = other.role
            if left.name == right.name or left.method_names & right.method_names:
                left_base = registration.base_ref()
                right_base = other.base_ref()
                assert left_base is not None and right_base is not None
                raise ConfigurationError(
                    _conflict_message(left_base, left, right, right_base)
                    + f", which both reach {_class_name(cls)}",
                    code=_ROLE_CONFLICT,
                )
    for registration in registrations:
        role = registration.role
        for method in role.methods:
            definer, actual, problem = _effective_method(cls, method.name)
            if problem is not None:
                raise _signature_error(cls, role, method, problem)
            assert definer is not None and actual is not None
            mismatch = _mismatch(method, actual)
            if mismatch is not None:
                raise _signature_error(cls, role, method, mismatch)


def register_role(base: type, definition: Role) -> Role:
    """Register ``definition`` as the role carried by ``base``.

    The candidate table is checked against the base and every class already
    derived from it before the table changes, so a failed registration leaves
    the registry as it was.  A role registered for a mixin becomes effective
    when a component class inherits both the mixin and `Component`.  The same
    `Role` instance may be registered on several bases; when a class inherits
    several of them, `roles_of` reports the role once, at the nearest base in
    the MRO, and conflict checks treat the repeated registrations as one role.

    Parameters
    ----------
    base : type
        Class that carries the role, including through inheritance.
    definition : Role
        Role to bind to the class.

    Returns
    -------
    Role
        The registered role.

    Raises
    ------
    ConfigurationError
        A component class in the lineage already carries a role with the same
        name, or a role with a method name the new role defines, or an
        effective method does not satisfy its role.
    ValidationError
        ``base`` is not a class or ``definition`` is not a `Role`.
    """
    with _ROLE_LOCK:
        return _register_role(base, definition)


def _register_role(base: type, definition: Role) -> Role:
    if not isinstance(base, type):
        raise ValidationError("A role is registered for a class")
    if not isinstance(definition, Role):
        raise ValidationError("A registered role must be a Role value")
    existing = _registrations_for(_REGISTRATIONS, base)
    for registration in existing:
        if registration.role is definition:
            return definition
    reference = weakref.ref(base, _forget(id(base)))
    registration = _Registration(base_ref=reference, role=definition)
    candidate = dict(_REGISTRATIONS)
    candidate[id(base)] = (*existing, registration)
    for cls in (base, *_descendants(base)):
        if _is_component_class(cls) and not _is_rejected(cls):
            _validate_class(candidate, cls)
    _REGISTRATIONS[id(base)] = candidate[id(base)]
    return definition


def roles_of(cls: type) -> tuple[Role, ...]:
    """Return the roles carried by ``cls``, nearest base first.

    A class that does not inherit `Component` carries no contract, even when a
    role was registered for one of its bases.

    Parameters
    ----------
    cls : type
        Class to inspect.

    Returns
    -------
    tuple of Role
        Registered roles in method resolution order; empty when the class
        carries none.
    """
    if not isinstance(cls, type):
        raise ValidationError("Roles are looked up for a class")
    if not _is_component_class(cls):
        return ()
    return tuple(
        registration.role for registration in _registrations_in_mro(_REGISTRATIONS, cls)
    )


def _unknown_role(cls: type) -> ConfigurationError:
    return ConfigurationError(
        f"{_class_name(cls)} carries no registered role; a class without a role is an "
        "ordinary object with no role method contract",
        code=_UNKNOWN_ROLE,
    )


def _role_and_method(cls: type, name: str) -> tuple[Role, RoleMethod] | None:
    """Return the role and its method named ``name`` in one search."""
    if not _is_component_class(cls):
        return None
    with _ROLE_LOCK:
        for registration in _registrations_in_mro(_REGISTRATIONS, cls):
            method = registration.role.method(name)
            if method is not None:
                return registration.role, method
        return None


def role_method(cls: type, name: str) -> RoleMethod | None:
    """Return the role method named ``name`` for ``cls``.

    A class that does not inherit `Component` carries no contract and returns
    ``None``.  A component class that carries no registered role raises
    `ConfigurationError` with the code ``unknown_role``.

    Parameters
    ----------
    cls : type
        Class to inspect.
    name : str
        Method name.

    Returns
    -------
    RoleMethod or None
        The role method the class carries, or ``None`` when the class does not
        inherit `Component` or the name is not one of its role methods.

    Raises
    ------
    ConfigurationError
        The class inherits `Component` but carries no registered role; the code
        is ``unknown_role``.
    """
    if not isinstance(cls, type):
        raise ValidationError("Role methods are looked up for a class")
    if not isinstance(name, str) or not name:
        raise ValidationError("A role method lookup needs a method name")
    if not _is_component_class(cls):
        return None
    pair = _role_and_method(cls, name)
    if pair is not None:
        return pair[1]
    if not roles_of(cls):
        raise _unknown_role(cls)
    return None


def _check_class_roles(cls: type) -> None:
    if not _is_component_class(cls):
        return
    with _ROLE_LOCK:
        try:
            _validate_class(_REGISTRATIONS, cls)
        except Exception:
            _remember_rejected(cls)
            raise

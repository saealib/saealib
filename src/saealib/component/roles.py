"""The role table: library-owned method contracts carried by base classes.

A role names a base class, the methods that base class contributes, and for each
method the parameters a caller may pass and a short description of the return
value.  The role of a component is found through its MRO: a class carries every
role registered for a base it inherits from, nearest first.  A user declares
nothing.

A role is registered for a `Component` subclass before that class has any
subclass, and the class itself declares the role methods.  A role method is a
plain instance method with a receiver and a fixed list of parameters after it;
a static method, a class method, and a method that another class of the MRO
declares are refused.  ``*args`` and ``**kwargs`` belong to an override, not to
the role table.  A subclass may override a role method as long as the override
can receive the receiver by position, keeps every role parameter in the same
position and under the same name, accepts by keyword every role parameter a
caller may pass by keyword, and does not make an optional role parameter
required.  An override may add only parameters with defaults and trailing
``*args`` or ``**kwargs``; it may not absorb a role parameter into a variadic
parameter, except that ``**kwargs`` may take a keyword-only role parameter with
a default that the override does not name.  The receiver may not be a
positional-or-keyword parameter of that name, since the keyword would then pass
it twice; a positional-only receiver of that name is accepted, and a variadic
receiver of that name is refused, since a variadic parameter never stands for a
named role parameter.
A role method cannot default a parameter to a `Population`.
Methods that are not role methods are free.  Two roles in one class lineage may
not define the same role name or the same method name.

The registry is keyed by class identity only.  It holds each base class weakly,
and the default values in a role table are limited to values that do not hold a
class, so a temporary class and its registration are collected together.  The
same `Role` instance may be registered on several bases; a class that inherits
those bases reports the role once, at the nearest registration in its MRO.

Only a class that inherits `Component` carries the contract, and only a
`Component` subclass other than the component base itself can be registered.
`roles_of` and `role_method` report nothing for a class that does not inherit
`Component`.

The role-call boundary wraps each role method in the namespace of the class that
declares it, so inheritance is ordinary Python lookup and the wrapper of a
class always calls the function of that class.  A role method declared by
another class of the MRO is refused with a located diagnostic that asks the
author to declare the method in the component and call ``super()``.  Wrappers
are installed when a class is created and when a role is registered; a
registration is refused once the base has subclasses.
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

from saealib._component_names import _component_name
from saealib._public_module import _publish_public_module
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
_ROLE_BASE: Final = "role_base_not_component"
_ROLE_DESCENDANTS: Final = "role_has_descendants"
_ROLE_DEFINITION_LOCATION: Final = "role_definition_location"
_ROLE_METHOD_KIND: Final = "role_method_kind"
_ROLE_DEFAULT_POPULATION: Final = "role_default_population"
_REMOVED_ROLE_PARAMETERS: Final = {
    "progress": (
        "adds parameter 'progress'; the role no longer passes it, "
        "read self.progress instead"
    ),
}

_CLASS_DICT_DESCRIPTOR: Final[Any] = type.__dict__["__dict__"]
_MRO_DESCRIPTOR: Final[Any] = type.__dict__["__mro__"]
_COMPONENT_BASE: type | None = None
_ROLE_LOCK: Final = threading.RLock()
_CREATED_CLASSES: dict[int, weakref.ref[type]] = {}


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
    """Return the user-facing class name without a metaclass attribute."""
    return _component_name(cls)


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
        A role table takes fixed-length parameters only; the receiver of the
        role method is not a parameter.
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
        Fixed-length parameters after the receiver, in call order.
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
    """A library-owned role carried by a component class.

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


def _forget_created(identifier: int) -> Callable[[weakref.ref[type]], None]:
    def remove(reference: weakref.ref[type]) -> None:
        if _CREATED_CLASSES.get(identifier) is reference:
            del _CREATED_CLASSES[identifier]

    return remove


def _mark_class_created(cls: type) -> None:
    """Record that the creation of ``cls`` completed."""
    _CREATED_CLASSES[id(cls)] = weakref.ref(cls, _forget_created(id(cls)))


def _is_created(cls: type) -> bool:
    """Return whether the creation of ``cls`` completed."""
    reference = _CREATED_CLASSES.get(id(cls))
    if reference is None:
        return False
    if reference() is cls:
        return True
    del _CREATED_CLASSES[id(cls)]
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


class _Resolution(NamedTuple):
    """How one role method name resolves for a class."""

    definer: type | None
    parameters: tuple[_ActualParameter, ...] | None
    problem: str | None
    code: str


def _effective_method(cls: type, role: Role, method: RoleMethod) -> _Resolution:
    name = method.name
    for definer in _mro(cls):
        class_dict = _class_dict(definer)
        if name not in class_dict:
            continue
        raw = class_dict[name]
        contract = _role_wrapper_contract(raw)
        if contract is not None:
            if contract.role != role.name or contract.method != method.name:
                return _Resolution(
                    definer,
                    None,
                    f"is the boundary wrapper of role {contract.role!r} method "
                    f"{contract.method!r}; declare {name!r} in {_class_name(cls)} "
                    "and call super()",
                    _ROLE_DEFINITION_LOCATION,
                )
            function = contract.function
        elif definer is not cls:
            return _Resolution(
                definer,
                None,
                f"is declared by {_class_name(definer)}, which does not carry "
                f"the role; declare {name!r} in {_class_name(cls)} and call "
                "super()",
                _ROLE_DEFINITION_LOCATION,
            )
        else:
            problem = _kind_problem(raw)
            if problem is not None:
                return _Resolution(definer, None, problem, _ROLE_METHOD_KIND)
            function = raw
        if type(function) is not types.FunctionType:
            return _Resolution(
                definer,
                None,
                "does not hold a Python function",
                _ROLE_METHOD_KIND,
            )
        problem = _deferred_body(function)
        if problem is not None:
            return _Resolution(definer, None, problem, _ROLE_SIGNATURE_MISMATCH)
        default = _population_default(function)
        if default is not None:
            return _Resolution(
                definer,
                None,
                f"defaults parameter {default!r} to a Population; pass the "
                "population as an argument instead",
                _ROLE_DEFAULT_POPULATION,
            )
        parameters, problem = _function_parameters(function)
        if problem is not None:
            return _Resolution(definer, None, problem, _ROLE_SIGNATURE_MISMATCH)
        assert parameters is not None
        if not parameters:
            return _Resolution(
                definer,
                None,
                "does not accept a receiver",
                _ROLE_SIGNATURE_MISMATCH,
            )
        first = parameters[0]
        if first.kind in (
            ParameterKind.KEYWORD_ONLY,
            ParameterKind.VAR_KEYWORD,
        ):
            return _Resolution(
                definer,
                None,
                "does not accept a receiver by position",
                _ROLE_SIGNATURE_MISMATCH,
            )
        return _Resolution(definer, parameters, None, _ROLE_SIGNATURE_MISMATCH)
    return _Resolution(
        None,
        None,
        "is not defined by the class or its bases",
        _ROLE_SIGNATURE_MISMATCH,
    )


def _role_wrapper_contract(raw: Any) -> Any:
    """Return the contract of a role boundary wrapper, if ``raw`` is one."""
    from saealib.component.boundary import _role_wrapper_contract as contract_of

    return contract_of(raw)


def _kind_problem(raw: Any) -> str | None:
    """Return why a class attribute is not a plain instance method."""
    if type(raw) is types.FunctionType:
        return None
    if isinstance(raw, staticmethod):
        return "is a static method; a role method is an instance method"
    if isinstance(raw, classmethod):
        return "is a class method; a role method is an instance method"
    if isinstance(raw, property):
        return "is a property; a role method is an instance method"
    return "is not a plain Python function; a role method is an instance method"


def _deferred_body(function: types.FunctionType) -> str | None:
    """Return why a deferred role body is refused, if it is one."""
    if inspect.iscoroutinefunction(function) or inspect.isasyncgenfunction(function):
        return "is a coroutine function, and a role method runs synchronously"
    if inspect.isgeneratorfunction(function):
        return "is a generator function, and a role method runs synchronously"
    return None


def _population_default(function: types.FunctionType) -> str | None:
    """Return the parameter a role method defaults to a population, if any."""
    from saealib.population import Population

    defaults = function.__defaults__
    if type(defaults) is tuple and defaults:
        code = function.__code__
        names = code.co_varnames[: code.co_argcount]
        for name, value in zip(names[-len(defaults) :], defaults):
            if isinstance(value, Population):
                return name
    keyword_defaults = function.__kwdefaults__
    if type(keyword_defaults) is dict and keyword_defaults:
        for name, value in keyword_defaults.items():
            if isinstance(value, Population):
                return name
    return None


def _mismatch(
    role_method_definition: RoleMethod, actual: tuple[_ActualParameter, ...]
) -> str | None:
    receiver = actual[0]
    actual = actual[1:]
    role_names = set(role_method_definition.parameter_names)
    for parameter in actual:
        if (
            parameter.kind not in _VARIADIC_KINDS
            and parameter.name in _REMOVED_ROLE_PARAMETERS
            and parameter.name not in role_names
        ):
            return _REMOVED_ROLE_PARAMETERS[parameter.name]
    actual_by_name = {parameter.name: parameter for parameter in actual}
    if receiver.kind is ParameterKind.VAR_POSITIONAL:
        actual_by_name[receiver.name] = receiver
    var_keyword = any(
        parameter.kind is ParameterKind.VAR_KEYWORD for parameter in actual
    )
    for role_parameter in role_method_definition.parameters:
        parameter = actual_by_name.get(role_parameter.name)
        if parameter is None:
            if (
                var_keyword
                and role_parameter.kind is ParameterKind.KEYWORD_ONLY
                and role_parameter.has_default
                and receiver.kind is ParameterKind.POSITIONAL_OR_KEYWORD
                and receiver.name == role_parameter.name
            ):
                return (
                    f"does not accept parameter {role_parameter.name!r} through "
                    "**kwargs; the receiver is named the same, so the keyword "
                    "would pass it twice"
                )
            if role_parameter.has_default:
                continue
            if (
                var_keyword
                and role_parameter.kind is ParameterKind.KEYWORD_ONLY
                and role_parameter.has_default
            ):
                continue
            return (
                f"does not accept parameter {role_parameter.name!r}; a role "
                "parameter is not renamed or removed, and only a keyword-only "
                "parameter with a default is absorbed by **kwargs"
            )
        if parameter.kind in _VARIADIC_KINDS:
            return (
                f"does not accept parameter {role_parameter.name!r} by itself; "
                "only a keyword-only parameter with a default is absorbed by "
                "**kwargs"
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
    required_positional = [
        parameter for parameter in role_positional if not parameter.has_default
    ]
    actual_positional = [
        parameter for parameter in actual if parameter.kind in _POSITIONAL_KINDS
    ]
    if len(actual_positional) < len(required_positional):
        return "accepts fewer positional parameters than the role"
    actual_names = {parameter.name for parameter in actual}
    retained_positional = [
        parameter for parameter in role_positional if parameter.name in actual_names
    ]
    for index, (role_parameter, parameter) in enumerate(
        zip(retained_positional, actual_positional)
    ):
        if parameter.name != role_parameter.name:
            return f"moves parameter {role_parameter.name!r} away from position {index}"
    for parameter in actual:
        if parameter.name in role_names:
            continue
        if parameter.kind in _VARIADIC_KINDS:
            continue
        return f"adds parameter {parameter.name!r} that the role does not take"
    return None


def _role_error(
    cls: type, role: Role, method: RoleMethod, reason: str, code: str
) -> ConfigurationError:
    return ConfigurationError(
        f"{_class_name(cls)}.{method.name} does not satisfy role {role.name!r}: "
        f"the role method {reason}",
        code=code,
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
            resolution = _effective_method(cls, role, method)
            if resolution.problem is not None:
                raise _role_error(
                    cls, role, method, resolution.problem, resolution.code
                )
            actual = resolution.parameters
            assert actual is not None
            mismatch = _mismatch(method, actual)
            if mismatch is not None:
                raise _role_error(cls, role, method, mismatch, _ROLE_SIGNATURE_MISMATCH)


def register_role(base: type, definition: Role) -> Role:
    """Register ``definition`` as the role carried by ``base``.

    ``base`` must be a `Component` subclass other than the component base, and
    it must not have a subclass yet, so the role is registered before the
    classes that inherit it exist.  The candidate table is checked against the
    base before anything changes.  The wrappers of the base are installed with a
    rollback when the installation fails, and only then is the registration
    published, so a failed registration leaves the registry and the class as
    they were.  The same `Role` instance may be registered on several bases;
    when a class inherits several of them, `roles_of` reports the role once, at
    the nearest base in the MRO, and conflict checks treat the repeated
    registrations as one role.

    Parameters
    ----------
    base : type
        `Component` subclass that carries the role.
    definition : Role
        Role to bind to the class.

    Returns
    -------
    Role
        The registered role.

    Raises
    ------
    ConfigurationError
        ``base`` is not a `Component` subclass other than the component base
        (``role_base_not_component``), it already has a subclass
        (``role_has_descendants``), a role in the lineage has the same name or a
        method name the new role defines (``role_conflict``), a role method is
        not a plain instance method of ``base`` or does not satisfy the role,
        or the wrappers cannot be installed (``role_install_failed``).
    ValidationError
        ``base`` is not a class or ``definition`` is not a `Role`.
    """
    with _ROLE_LOCK:
        return _register_role(base, definition)


def _base_optionals(base: type, definition: Role) -> Role:
    """Add the optional parameters the role base method declares.

    A library role method may later add an optional argument.  The role table
    keeps it so a caller may pass it, while an override that does not name it
    is still accepted and called without it.
    """
    methods: list[RoleMethod] = []
    changed = False
    for method in definition.methods:
        raw = _class_dict(base).get(method.name)
        if type(raw) is not types.FunctionType:
            methods.append(method)
            continue
        try:
            parameters = inspect.signature(raw, follow_wrapped=False).parameters
        except (TypeError, ValueError):
            methods.append(method)
            continue
        known = set(method.parameter_names)
        extra: list[ParameterSpec] = []
        for parameter in tuple(parameters.values())[1:]:
            if parameter.name in known:
                continue
            if parameter.kind not in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            ):
                continue
            if parameter.default is inspect.Parameter.empty:
                continue
            if not _is_role_default(parameter.default):
                continue
            extra.append(
                ParameterSpec(
                    parameter.name,
                    kind=ParameterKind.KEYWORD_ONLY,
                    default=parameter.default,
                )
            )
        if extra:
            changed = True
            methods.append(
                RoleMethod(
                    name=method.name,
                    parameters=(*method.parameters, *extra),
                    returns=method.returns,
                )
            )
        else:
            methods.append(method)
    return Role(name=definition.name, methods=tuple(methods)) if changed else definition


def _register_role(base: type, definition: Role) -> Role:
    if not isinstance(base, type):
        raise ValidationError("A role is registered for a class")
    if not isinstance(definition, Role):
        raise ValidationError("A registered role must be a Role value")
    definition = _base_optionals(base, definition)
    existing = _registrations_for(_REGISTRATIONS, base)
    for registration in existing:
        if registration.role is definition:
            return definition
    _require_registration_base(base)
    reference = weakref.ref(base, _forget(id(base)))
    registration = _Registration(base_ref=reference, role=definition)
    candidate = dict(_REGISTRATIONS)
    candidate[id(base)] = (*existing, registration)
    _validate_class(candidate, base)
    plan = _prepare_role_wrappers(base, definition)
    _install_role_wrappers(plan)
    _REGISTRATIONS[id(base)] = candidate[id(base)]
    return definition


def _require_registration_base(base: type) -> None:
    """Refuse a base that cannot carry a role, or that already has subclasses."""
    if not _is_component_class(base) or base is _COMPONENT_BASE:
        raise ConfigurationError(
            f"{_class_name(base)} cannot carry a role; register the role for a "
            "component.Component subclass, not for the component base or another "
            "class",
            code=_ROLE_BASE,
        )
    descendants = [cls for cls in _descendants(base) if _is_created(cls)]
    if descendants:
        raise ConfigurationError(
            f"{_class_name(base)} already has a subclass "
            f"({_class_name(descendants[0])}); register the role before any "
            "subclass of the base is created",
            code=_ROLE_DESCENDANTS,
        )


def _prepare_role_wrappers(cls: type, role: Role) -> list[tuple[type, str, Any]]:
    """Prepare the wrappers of one role for the methods ``cls`` declares."""
    from saealib.component.boundary import _prepare_role_wrappers as prepare

    return prepare(cls, role)


def _prepare_class_wrappers(cls: type) -> list[tuple[type, str, Any]]:
    """Prepare the wrappers of every role method ``cls`` declares."""
    from saealib.component.boundary import _prepare_class_wrappers as prepare

    return prepare(cls)


def _install_role_wrappers(plan: list[tuple[type, str, Any]]) -> None:
    """Install prepared role-call wrappers, restoring the class on failure."""
    from saealib.component.boundary import _install_wrappers

    _install_wrappers(plan)


def roles_of(cls: type) -> tuple[Role, ...]:
    """Return the roles carried by ``cls``, nearest base first.

    A class that does not inherit `Component` carries no contract.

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
        _validate_class(_REGISTRATIONS, cls)
        _install_role_wrappers(_prepare_class_wrappers(cls))


_publish_public_module(
    "saealib.component",
    [
        ParameterKind,
        ParameterSpec,
        Role,
        RoleMethod,
    ],
)

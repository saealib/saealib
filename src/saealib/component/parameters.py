"""Declare the values a component may change during a run.

A component keeps its settings in plain attributes, and a run may change a
setting while it runs only when the component says so.  ``runtime_parameters``
declares values that a plain assignment changes; ``updates`` declares a method
that keeps the values it lists consistent, and receives them as keyword
arguments.  A component without declarations keeps every setting fixed for the
run.

A value declared with ``runtime_parameters`` is written as it is.  A handler is
called once with every name of its own declaration, including a name that a
subclass declares again as a plain value or as another handler; a name the call
did not pass is read from the current attribute immediately before that handler
runs, so a write an earlier handler made is visible to a later one.  A subclass
may declare a name again, as a plain value or as a handler, and the declaration
nearest the class decides whether the handler runs.

``Component.set_params`` applies the changes as one validated call: an unknown
name rejects the call before anything is written, and the writes it makes count
as the component's own, so a bound run does not report them as external writes.
The new values of construction arguments are copied before any write, by the
same rules as at construction, and the new record is attached only after every
write and handler succeeded.  The captured configuration and its fingerprint
follow the change.

Example
-------
>>> from saealib.component import Component, runtime_parameters, updates
>>> @runtime_parameters("sigma")
... class CMAES(Component):
...     def __init__(self, pop_size, sigma=0.3):
...         self.pop_size = pop_size
...         self.sigma = sigma
...         self.weights = [1.0] * pop_size
...
...     @updates("pop_size")
...     def _resize(self, pop_size):
...         self.pop_size = pop_size
...         self.weights = [1.0] * pop_size
...
>>> algorithm = CMAES(10)
>>> algorithm.set_params(sigma=0.5)
>>> algorithm.sigma
0.5
>>> algorithm.set_params(pop_size=20)
>>> len(algorithm.weights)
20

The declarations are kept in a registry the library owns, keyed by the
identity of each class and held weakly.  A handler is recorded by the name of
its method and the class that declares it, never by a reference to the
function, so a handler that uses a zero-argument ``super()`` does not keep its
class alive.  A declaration adds neither a class attribute nor an instance
attribute and leaves nothing for tree inference or configuration capture to
read.
"""

from __future__ import annotations

import inspect
import keyword
import types
import weakref
from collections.abc import Callable, Generator, Iterable, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from types import MappingProxyType
from typing import Any, Final, TypeVar, cast

import saealib.component.base as _base
import saealib.diagnostics as _diagnostics
from saealib._annotations import signature
from saealib._component_names import _component_name
from saealib.component._bindings import (
    _RESTORING,
    _binding_of,
)
from saealib.component.base import Component, _HandlerDeclaration, _role_context
from saealib.component.config import (
    _CONSTRUCTION_KEY,
    _class_namespace,
    _init_signature,
    _namespace_entry,
    _publish_construction,
    _snapshot_construction,
)
from saealib.component.position import Position
from saealib.exceptions import ConfigurationError, ValidationError

__all__ = [
    "diagnostic_for",
    "runtime_parameters",
    "settable_parameters",
    "updates",
]


_NOT_SETTABLE: Final = "parameter_not_settable"
_RESERVED_PARAMETER_NAMES: Final = frozenset(
    {"problem", "rng", "seed", "pending", "progress", "shared", _CONSTRUCTION_KEY}
)
_VARIADIC_KINDS: Final = (
    inspect.Parameter.VAR_POSITIONAL,
    inspect.Parameter.VAR_KEYWORD,
)

_F = TypeVar("_F", bound=Callable[..., Any])
_C = TypeVar("_C", bound=Component)

_RUNTIME_CALL: Final[ContextVar[tuple[int, ...]]] = ContextVar(
    "saealib_runtime_set_params", default=()
)


class _SimpleDeclaration:
    """One name that a plain assignment changes."""

    __slots__ = ("name",)

    def __init__(self, name: str) -> None:
        self.name = name


class _HandlerEntry:
    """One handler, recorded by the method name and its declared names."""

    __slots__ = ("method_name", "names")

    def __init__(self, method_name: str, names: tuple[str, ...]) -> None:
        self.method_name = method_name
        self.names = names


_Declaration = _SimpleDeclaration | _HandlerEntry
_CLASS_DECLARATIONS: dict[
    int, tuple[object, weakref.ref[type[Component]], list[_Declaration]]
] = {}


def _forget(key: int, token: object) -> None:
    """Drop the declarations of one class once the class is collected."""
    current = _CLASS_DECLARATIONS.get(key)
    if current is not None and current[0] is token:
        del _CLASS_DECLARATIONS[key]


def _remember(cls: type[Component], declaration: _Declaration) -> None:
    """Record one declaration for the identity of ``cls``."""
    key = id(cls)
    current = _CLASS_DECLARATIONS.get(key)
    if current is not None and current[1]() is cls:
        current[2].append(declaration)
        return
    token = object()
    reference = weakref.ref(cls, lambda collected: _forget(key, token))
    _CLASS_DECLARATIONS[key] = (token, reference, [declaration])


def _declarations_of(cls: type) -> tuple[_Declaration, ...]:
    """Return the declarations one class makes, without any inherited name."""
    current = _CLASS_DECLARATIONS.get(id(cls))
    if current is None or current[1]() is not cls:
        return ()
    return tuple(current[2])


def _names_of(declaration: _Declaration) -> tuple[str, ...]:
    """Return the names one declaration covers, in declaration order."""
    if isinstance(declaration, _HandlerEntry):
        return declaration.names
    return (declaration.name,)


def _is_component_class(cls: object) -> bool:
    """Return whether ``cls`` is a component class, matched by identity."""
    if not isinstance(cls, type):
        return False
    return any(base is Component for base in cls.__mro__)


def _handler_function(
    declared_in: type, declaration: _HandlerEntry
) -> Callable[..., Any]:
    """Return the handler a class namespace holds, without running its lookup."""
    namespace = _class_namespace(declared_in)
    function = _namespace_entry(namespace, declaration.method_name)
    if type(function) is not types.FunctionType:
        raise ConfigurationError(
            f"{_component_name(declared_in)}.{declaration.method_name} no longer holds "
            "the function that declared its runtime parameter updates; declare "
            "the method again in the class body"
        )
    return function


def _checked_names(names: Iterable[object], origin: str) -> tuple[str, ...]:
    """Return the names one declaration lists, each once and settable by name."""
    listed = tuple(names)
    if not listed:
        raise ConfigurationError(f"{origin} needs at least one runtime parameter name")
    checked: list[str] = []
    for name in listed:
        reason = _declaration_reason(None, name)
        if reason is not None:
            if type(name) is str and name in _RESERVED_PARAMETER_NAMES:
                raise ConfigurationError(
                    f"{origin} lists the reserved name {name!r}; the base class "
                    "keeps it, so a component cannot make it a runtime parameter",
                    code="reserved_attribute",
                )
            raise ConfigurationError(
                f"{origin} cannot declare {name!r} because {reason}"
            )
        if name in checked:
            raise ConfigurationError(
                f"{origin} lists the runtime parameter {name!r} twice"
            )
        checked.append(cast(str, name))
    return tuple(checked)


def _declaration_reason(cls: type | None, name: object) -> str | None:
    """Return why ``name`` cannot be declared, or ``None`` when it can."""
    if type(name) is not str or not name:
        return "it is not a non-empty string"
    if not name.isidentifier() or keyword.iskeyword(name):
        return "it is not a Python identifier"
    if name in _RESERVED_PARAMETER_NAMES:
        return "the component base reserves it"
    if cls is not None:
        constructor_signature = _init_signature(cls)
        if constructor_signature is not None:
            for parameter in constructor_signature.parameters.values():
                if parameter.kind in _VARIADIC_KINDS and parameter.name == name:
                    return (
                        f"{_component_name(cls)} collects it in a variadic constructor "
                        "parameter"
                    )
    return None


def _check_handler_signature(
    function: Callable[..., Any], names: tuple[str, ...]
) -> None:
    """Check the call a handler receives with the component and its names.

    The outer function is the one a handler call executes, so its own signature
    is checked; a ``__wrapped__`` chain is inspected only for a function this
    synchronous API cannot run.
    """
    label = getattr(function, "__name__", repr(function))
    seen: set[int] = set()
    current: Any = function
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if (
            inspect.iscoroutinefunction(current)
            or inspect.isgeneratorfunction(current)
            or inspect.isasyncgenfunction(current)
        ):
            raise ConfigurationError(
                f"updates needs a synchronous plain function, and {label} is or "
                "wraps a coroutine, generator, or asynchronous generator function"
            )
        current = getattr(current, "__wrapped__", None)
    try:
        handler_signature = signature(function, follow_wrapped=False)
    except (TypeError, ValueError):
        raise ConfigurationError(
            f"updates needs the signature of {label} to check the names it declares"
        ) from None
    variadic = {
        parameter.name
        for parameter in handler_signature.parameters.values()
        if parameter.kind in _VARIADIC_KINDS
    }
    for name in names:
        if name in variadic:
            raise ConfigurationError(
                f"updates lists {name!r}, which the handler {label} takes as a "
                "variadic parameter; declare the individual values"
            )
    arguments = dict.fromkeys(names, object())
    try:
        handler_signature.bind(object(), **arguments)
    except TypeError as error:
        raise ConfigurationError(
            f"updates on {label} declares {_parameter_text(names)}, but a call "
            "with the component as the first argument and the declared names as "
            f"keywords does not fit its signature: {error}"
        ) from None


def _check_constructor_names(cls: type[Component], names: Iterable[str]) -> None:
    """Refuse a name the constructor collects in a variadic parameter."""
    constructor_signature = _init_signature(cls)
    if constructor_signature is None:
        return
    variadic = {
        parameter.name
        for parameter in constructor_signature.parameters.values()
        if parameter.kind in _VARIADIC_KINDS
    }
    for name in names:
        if name in variadic:
            raise ConfigurationError(
                f"{_component_name(cls)} collects {name!r} in a variadic constructor "
                "parameter, so a run cannot set it by name"
            )


def _check_existing_names(cls: type[Component], names: Iterable[str]) -> None:
    """Refuse a name the same class already declares."""
    existing = {
        name for declaration in _declarations_of(cls) for name in _names_of(declaration)
    }
    for name in names:
        if name in existing:
            raise ConfigurationError(
                f"{_component_name(cls)} "
                f"declares the runtime parameter {name!r} more than once"
            )


def runtime_parameters(
    *names: str,
) -> Callable[[type[_C]], type[_C]]:
    """Declare the values a plain assignment may change during a run.

    Parameters
    ----------
    *names : str
        Attribute names the component accepts from ``set_params``.  A name is
        declared once per class; a subclass may declare it again.

    Returns
    -------
    callable
        Class decorator that records the declarations for the class and returns
        the class unchanged.

    Raises
    ------
    ConfigurationError
        If a name is empty, is not a Python identifier, is reserved by the base
        class, is a variadic constructor parameter in the class or an ancestor,
        or is declared twice in the same class.  The decorator raises when it is
        called on a class that is not a component subclass.
    """
    checked = _checked_names(names, "runtime_parameters")

    def decorate(cls: type[_C]) -> type[_C]:
        if not _is_component_class(cls):
            raise ConfigurationError(
                "runtime_parameters is only valid on a component.Component subclass"
            )
        _check_existing_names(cls, checked)
        prospective = tuple(_effective_declarations(cls)) + checked
        _check_constructor_names(cls, prospective)
        for name in checked:
            _remember(cls, _SimpleDeclaration(name))
        return cls

    return decorate


def updates(*names: str) -> Callable[[_F], _F]:
    """Declare a method that applies the listed values during a run.

    The decorated method is an ordinary method: ``set_params`` calls it with the
    declared names as keyword arguments.  The declaration is recorded when the
    class of the method is created, and the method itself is left in place.

    Parameters
    ----------
    *names : str
        Attribute names the handler receives.  Each one must be a keyword
        parameter of the handler, or any name is accepted when the handler takes
        ``**kwargs``.

    Returns
    -------
    callable
        Method decorator.

    Raises
    ------
    ConfigurationError
        If a name is empty, is not a Python identifier, is reserved by the base
        class, is declared twice, is the name of a variadic parameter, or the
        call ``handler(component, **names)`` does not fit the handler signature.
        A decorated object that is not a synchronous plain function is refused.
    """
    checked = _checked_names(names, "updates")

    def decorate(function: _F) -> _F:
        if type(function) is not types.FunctionType:
            raise ConfigurationError(
                "updates is only valid on a plain function defined in a "
                "component class body"
            )
        _check_handler_signature(function, checked)
        return cast(_F, _HandlerDeclaration(function, checked))

    return decorate


def _adopt_handler_declarations(
    cls: type[Component],
    declarations: list[tuple[str, _base._HandlerDeclaration]],
) -> None:
    """Validate and record the handlers a class body declares.

    ``ComponentMeta`` calls this after the class exists, having replaced each
    decorated method with the plain function it wraps.  The handler is recorded
    by the name of the attribute and the names it declares, so the registry
    holds neither the function nor the class strongly.  Every declaration of the
    class is checked before any is recorded, so a class creation that fails
    leaves no declaration behind.
    """
    if not _is_component_class(cls):
        raise ConfigurationError(
            "updates is only valid on a plain function defined in a "
            "component.Component subclass body"
        )
    names = [name for _, declaration in declarations for name in declaration.names]
    seen: set[str] = set()
    for name in names:
        if name in seen:
            raise ConfigurationError(
                f"{_component_name(cls)} "
                f"declares the runtime parameter {name!r} more than once"
            )
        seen.add(name)
    _check_existing_names(cls, names)
    prospective = tuple(_effective_declarations(cls)) + tuple(names)
    _check_constructor_names(cls, prospective)
    for attribute_name, declaration in declarations:
        function = declaration.function
        qualname = getattr(function, "__qualname__", "")
        module = getattr(function, "__module__", None)
        if qualname.rpartition(".")[0] != cls.__qualname__ or module != cls.__module__:
            raise ConfigurationError(
                f"{_component_name(cls)}.{attribute_name} assigns a function defined "
                "outside the class body or in another module as a runtime "
                "parameter handler; define the method in the class body"
            )
        _remember(cls, _HandlerEntry(attribute_name, declaration.names))


def _effective_declarations(
    cls: type,
) -> dict[str, tuple[type, _Declaration]]:
    """Return the declaration nearest to ``cls`` for every declared name."""
    effective: dict[str, tuple[type, _Declaration]] = {}
    for declared_in in reversed(cls.__mro__):
        for declaration in _declarations_of(declared_in):
            for name in _names_of(declaration):
                effective[name] = (declared_in, declaration)
    return effective


def _validate_effective_declarations(cls: type) -> None:
    """Check the declarations a class inherits against its own constructor."""
    _check_constructor_names(
        cast(type[Component], cls), tuple(_effective_declarations(cls))
    )


def settable_parameters(
    cls: type[Component],
) -> Mapping[str, Callable[..., Any] | None]:
    """Return the values ``cls`` declares settable during a run.

    Parameters
    ----------
    cls : type
        Component class to read.

    Returns
    -------
    Mapping
        Effective declarations merged over the method resolution order, in
        declaration order, with the nearest class winning for a name.  A name
        declared by a plain assignment maps to ``None``; a name declared by a
        handler maps to the handler function read from the declaring class.

    Raises
    ------
    ValidationError
        If ``cls`` is not a component class.
    ConfigurationError
        If a declaring class no longer holds the function of a handler.
    """
    if not _is_component_class(cls):
        raise ValidationError(
            "settable_parameters takes a component.Component subclass"
        )
    effective = _effective_declarations(cls)
    return MappingProxyType(
        {
            name: None
            if isinstance(declaration, _SimpleDeclaration)
            else _handler_function(declared_in, declaration)
            for name, (declared_in, declaration) in effective.items()
        }
    )


def _parameter_text(names: Iterable[str]) -> str:
    """Render the names of one rejected write for a message."""
    return ", ".join(repr(name) for name in names)


def _decorator_line(names: Iterable[str]) -> str:
    """Render the class decorator that would declare ``names``."""
    return "@runtime_parameters(" + ", ".join(f'"{name}"' for name in names) + ")"


def _updates_line(names: Iterable[str]) -> str:
    """Render the method decorator that would handle ``names``."""
    return "@updates(" + ", ".join(f'"{name}"' for name in names) + ")"


def _split_declarable(
    cls: type, names: Iterable[str]
) -> tuple[list[str], list[tuple[str, str]]]:
    """Split rejected names into the declarable ones and their reasons."""
    declarable: list[str] = []
    blocked: list[tuple[str, str]] = []
    for name in names:
        reason = _declaration_reason(cls, name)
        if reason is None:
            declarable.append(name)
        else:
            blocked.append((name, reason))
    return declarable, blocked


def _parameter_advice(cls: type, name: str) -> str | None:
    """Return the class's replacement advice for one undeclared parameter name."""
    advice = getattr(cls, "_parameter_replacement_advice", None)
    if not isinstance(advice, Mapping):
        return None
    hint = advice.get(name)
    return hint if isinstance(hint, str) and hint else None


def _not_settable_message(cls: type, names: Iterable[str]) -> str:
    """Build the message of a write that names undeclared values."""
    listed = tuple(names)
    declarable, blocked = _split_declarable(
        cls, [name for name in listed if _parameter_advice(cls, name) is None]
    )
    message = (
        f"{_component_name(cls)} "
        f"does not declare {_parameter_text(listed)} as settable "
        "during a run"
    )
    if declarable:
        message += (
            f"; declare {_parameter_text(declarable)} with "
            f"{_decorator_line(declarable)} on {_component_name(cls)}, or with "
            f"{_updates_line(declarable)} on a handler"
        )
    for name, reason in blocked:
        message += f"; {name!r} cannot be declared because {reason}"
    for name in listed:
        hint = _parameter_advice(cls, name)
        if hint is not None:
            message += f"; {name!r}: {hint}"
    return message


def diagnostic_for(
    cls: type[Component], names: Iterable[str], position: Position
) -> _diagnostics.Diagnostic:
    """Build the diagnostic of a write that names undeclared values.

    Parameters
    ----------
    cls : type
        Component class the write targets.
    names : iterable of str
        Value names the write asked for and the class does not declare.
    position : Position
        Position of the component in the run's tree.

    Returns
    -------
    Diagnostic
        An error with the code ``parameter_not_settable``, the class and the
        names in its message, and resolutions for the names.  A declarable
        name shows the ``@runtime_parameters`` and the ``@updates``
        alternative, and notes that declaring one name with both is not
        allowed; a reserved, invalid, or variadic name gets its reason and the
        replacement advice instead.  A name with class replacement advice
        shows only that advice and no declaration resolution.

    Raises
    ------
    ValidationError
        If ``cls`` is not a component class or ``position`` is not a position.
    """
    if not _is_component_class(cls):
        raise ValidationError("diagnostic_for takes a component.Component subclass")
    if type(position) is not Position:
        raise ValidationError("diagnostic_for takes a component position")
    listed = tuple(names)
    declarable, blocked = _split_declarable(
        cls, [name for name in listed if _parameter_advice(cls, name) is None]
    )
    resolutions: list[str] = []
    if declarable:
        resolutions.append(
            f"Declare {_parameter_text(declarable)} with "
            f"{_decorator_line(declarable)} on {_component_name(cls)} to assign it "
            f"directly, or with {_updates_line(declarable)} on a handler to keep "
            "derived state consistent; declaring one name with both is not "
            "allowed."
        )
        resolutions.append(
            "Replace the component with one built for the new value (ReplaceComponent)."
        )
    for name, reason in blocked:
        resolutions.append(
            f"{name!r} cannot be declared as a runtime parameter because "
            f"{reason}; replace the component with one built for the new value "
            "(ReplaceComponent)."
        )
    for name in listed:
        hint = _parameter_advice(cls, name)
        if hint is not None:
            resolutions.append(f"For {name!r}, {hint}.")
    return _diagnostics.Diagnostic(
        severity=_diagnostics.Severity.ERROR,
        code=_NOT_SETTABLE,
        message=_not_settable_message(cls, listed),
        path=position,
        resolutions=tuple(resolutions),
    )


def _handler_calls(
    cls: type[Component],
    effective: Mapping[str, tuple[type, _Declaration]],
    changes: Mapping[str, Any],
) -> list[tuple[type, _HandlerEntry]]:
    """Return the handlers to call, in declaration order.

    A handler runs when the call changes a name whose nearest declaration is
    that handler.  The returned entry names every value the handler declared, so
    a name whose nearest declaration is elsewhere is still passed to the
    handler that declares it.
    """
    calls: list[tuple[type, _HandlerEntry]] = []
    for declared_in in reversed(cls.__mro__):
        for declaration in _declarations_of(declared_in):
            if not isinstance(declaration, _HandlerEntry):
                continue
            owned = tuple(
                name
                for name in declaration.names
                if effective[name][0] is declared_in
                and effective[name][1] is declaration
            )
            if any(name in changes for name in owned):
                calls.append((declared_in, declaration))
    return calls


@contextmanager
def _runtime_set_params(component: Component) -> Generator[None]:
    """Mark one ``set_params`` call the runtime itself makes on ``component``.

    The mark lives in the context and names the component, so an override of
    ``set_params`` that reaches the base implementation through ``super()``
    sees it as well, while a call the handler makes to another component is
    still captured by the run.
    """
    token = _RUNTIME_CALL.set((*_RUNTIME_CALL.get(), id(component)))
    try:
        yield
    finally:
        _RUNTIME_CALL.reset(token)


def _set_parameters(component: Component, changes: Mapping[str, Any]) -> None:
    """Validate one ``set_params`` call, apply it, and publish the new record.

    The construction record copies the passed values before the first write.
    Each handler receives a name the call passed as that value, and a name the
    call left out as the value the attribute holds immediately before that
    handler runs.  A run that bound the component may capture the call before
    anything is validated, and checks the call between its setters and handlers.
    """
    binding = _binding_of(component)
    if (
        binding is not None
        and binding.on_set_params is not None
        and id(component) not in _RUNTIME_CALL.get()
    ):
        binding.on_set_params(component, changes)
    check = None if binding is None else binding.on_set_params_check

    def checked() -> None:
        """Check the call between its call-outs, unless a rollback restores."""
        if check is not None and not _RESTORING.get():
            check()

    cls = type(component)
    effective = _effective_declarations(cls)
    listed = tuple(changes)
    undeclared = tuple(name for name in listed if name not in effective)
    if undeclared:
        raise ConfigurationError(
            _not_settable_message(cls, undeclared),
            code=_NOT_SETTABLE,
        )
    record = _snapshot_construction(component, changes)
    with _role_context(component):
        checked()
        for name in effective:
            declaration = effective[name][1]
            if isinstance(declaration, _SimpleDeclaration) and name in changes:
                checked()
                setattr(component, name, changes[name])
                checked()
        for declared_in, declaration in _handler_calls(cls, effective, changes):
            function = _handler_function(declared_in, declaration)
            arguments: dict[str, Any] = {}
            for name in declaration.names:
                if name in changes:
                    arguments[name] = changes[name]
                    continue
                arguments[name] = getattr(component, name)
                checked()
            checked()
            function(component, **arguments)
            checked()
    if record is not None:
        _publish_construction(component, record)


_base._VALIDATE_COMPONENT_DECLARATIONS = _validate_effective_declarations

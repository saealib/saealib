"""The construction configuration of a component tree.

A component records the arguments of its own construction.  ``ComponentMeta``
binds the call to the signature of ``__init__``, resolves the defaults, and
snapshots the arguments *before* ``__init__`` runs, so a value the constructor
mutates is recorded as the caller passed it.  A placed component is kept by
identity and every other value is recorded as an independent copy; a value that
cannot be copied is recorded by reference and marked as not copied.  A
``Problem`` is the evaluation target and is kept by reference whether passed
directly or inside a list, tuple, or dictionary; a problem nested inside another
custom object (such as a dataclass, a namespace, or a set) is part of that
object's opaque value and is copied with it.  The record is attached only when
the construction returns an instance of the called class.

The record lives in the instance dictionary under the reserved name
``__saealib_construction__`` as a `_ConstructionRecord`: ``copy.copy``,
``copy.deepcopy``, and pickle carry the dictionary with the component, so the
record travels with every copy without a hook of its own.  The record compares
equal to every other record, so ``vars(a) == vars(b)`` never fails on a recorded
array; ``copy.deepcopy`` copies a child into the child of the copy and keeps only
a value it cannot copy by reference; pickle keeps a value whose type and shape it
can carry and drops the rest, keeping such a parameter as an argument the record
no longer carries.  A component that restores its state with ``setattr`` may
assign the record back, and a component whose ``__getstate__`` drops it has no
record, which the configuration reports as not captured.  The entry is written without
passing through ``__setattr__``, so a run never observes it as an external write,
and neither a class nor an instance may declare or assign the reserved name for
another purpose.

A configuration is a tree keyed by position.  At capture, every recorded value is
turned into an immutable `_Value`: a placed component becomes a reference to its
position, a known value becomes a canonical encoding, and any other value becomes
opaque.  The encoding compares values by type, never through ``repr``,
``__hash__``, ``__eq__``, or ``__iter__``.  A float is encoded by ``float.hex``, so
``-0.0`` differs from ``0.0`` and every NaN, whatever its sign or payload, is the
one value ``nan``.  A dictionary keeps the order of its items in the record and
the spec, while the digest orders its pairs by the encodings of the key and the
value together.  An opaque value keeps its place in the encoding, and a container
that contains itself is opaque at the point where the cycle closes.  An opaque
value is left out of the digest and listed in `Configuration.unverified` in
canonical position, parameter, and traversal order, so a caller can report that
the fingerprint cannot verify it.

A component class may define a private class method
``_external_configuration(name, value)`` that returns ``None`` or a comparison
value and an optional rebuild descriptor.  The comparison enters the encoding
while its opaque parts stay in `unverified`; the descriptor rebuilds the object.

`Configuration.to_spec` writes tagged plain data: every value is a mapping with
one tag, so an ordinary dictionary can never be read as a marker, and a child is a
nested component spec.  An external value is written as ``{"external":
descriptor}`` when its rebuild value is writable, and is refused otherwise.  A
spec cannot express a child that two arguments share, a placed component that no
argument reaches, or a component whose construction was not recorded, so the
export refuses such a configuration instead of losing it.
"""

from __future__ import annotations

import base64
import copy
import enum
import hashlib
import importlib
import inspect
import types
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final

import numpy as np

# The diagnostics module reads component positions, so it is imported as a
# module: importing its names here would see it half initialized when a caller
# imports the diagnostics module before this package.
import saealib.diagnostics as _diagnostics
from saealib.component._bindings import _binding_of
from saealib.component.position import Position
from saealib.exceptions import ValidationError

if TYPE_CHECKING:
    from saealib.component.base import Component
    from saealib.component.tree import ComponentTree

__all__ = [
    "ComponentReference",
    "Configuration",
    "ConfigurationEntry",
    "UnrecordedValue",
    "UnverifiedValue",
    "build_from_spec",
    "capture_configuration",
]


_CONSTRUCTION_KEY: Final = "__saealib_construction__"
_REQUIRED_IMPORTABLE_ATTRIBUTE: Final = "_required_importable_parameters"
_EXTERNAL_CONFIGURATION: Final = "_external_configuration"
_NOT_CAPTURED: Final = "configuration_not_captured"
_CLASS_NAMESPACE: Final = type.__dict__["__dict__"]
_CLASS_MODULE: Final = type.__dict__["__module__"]
_CLASS_MRO: Final = type.__dict__["__mro__"]
_CLASS_QUALNAME: Final = type.__dict__["__qualname__"]
_GETSET_DESCRIPTOR: Final = types.GetSetDescriptorType
_FUNCTION_TYPES: Final = (types.FunctionType, types.BuiltinFunctionType)
_MISSING: Final = object()
_INSTANCE: Final = object()
_COMPONENT_TYPE: list[type] = []

_VALUE_TAGS: Final = frozenset(
    {
        "array",
        "bool",
        "bytes",
        "component",
        "dict",
        "enum",
        "external",
        "float",
        "int",
        "list",
        "none",
        "opaque",
        "scalar",
        "str",
        "symbol",
        "tuple",
    }
)


def _component_type() -> type:
    """Return the component base class, imported on first use."""
    if not _COMPONENT_TYPE:
        from saealib.component.base import Component

        _COMPONENT_TYPE.append(Component)
    return _COMPONENT_TYPE[0]


def _mro_of(cls: type) -> tuple[type, ...]:
    """Return the real method resolution order of a type."""
    return _CLASS_MRO.__get__(cls)


def _mro_has(cls: type, candidate: type) -> bool:
    """Return whether ``candidate`` is one of the types of ``cls``, by identity."""
    return any(declared_in is candidate for declared_in in _mro_of(cls))


def _type_name(cls: type) -> str:
    """Return the qualified name of a type, with its module."""
    module = _CLASS_MODULE.__get__(cls)
    if type(module) is not str or not module:
        module = ""
    qualname = _CLASS_QUALNAME.__get__(cls)
    return f"{module}.{qualname}"


def _namespace_entry(namespace: Mapping[str, Any], name: str) -> Any:
    """Return the entry of an exact string key, without a lookup by hash."""
    for key, value in namespace.items():
        if type(key) is str and key == name:
            return value
    return _MISSING


def _class_namespace(cls: type) -> Mapping[str, Any]:
    """Return the namespace a class declares, without running a metaclass hook."""
    return _CLASS_NAMESPACE.__get__(cls)


def _required_importable_parameters(cls: type) -> tuple[str, ...]:
    """Return the construction parameters a class requires to be importable."""
    for declared_in in _mro_of(cls):
        value = _namespace_entry(
            _class_namespace(declared_in), _REQUIRED_IMPORTABLE_ATTRIBUTE
        )
        if value is _MISSING:
            continue
        if type(value) is tuple and all(type(name) is str for name in value):
            return value
        return ()
    return ()


def _external_configuration_hook(cls: type) -> Any:
    """Return the external configuration class method of a class, if declared."""
    for declared_in in _mro_of(cls):
        value = _namespace_entry(_class_namespace(declared_in), _EXTERNAL_CONFIGURATION)
        if value is _MISSING:
            continue
        if type(value) is classmethod:
            return value.__get__(None, cls)
        return None
    return None


def _instance_dictionary(instance: Any) -> dict[str, Any] | None:
    """Return the instance dictionary, or ``None`` when the class hides it.

    The dictionary is read through the descriptor a class declares for it, so a
    class that overrides ``__dict__`` with a property runs no code and keeps no
    record.
    """
    for declared_in in _mro_of(type(instance)):
        entry = _namespace_entry(_class_namespace(declared_in), "__dict__")
        if entry is _MISSING:
            continue
        if type(entry) is not _GETSET_DESCRIPTOR:
            return None
        try:
            dictionary = entry.__get__(instance, declared_in)
        except AttributeError:
            return None
        return dictionary if type(dictionary) is dict else None
    return None


def _init_signature(cls: type) -> inspect.Signature | None:
    """Return the signature of the constructor, or ``None`` when it cannot be read.

    A class that keeps ``object.__init__`` declares its construction arguments
    on ``__new__``. A class that keeps both object constructors has an empty
    signature.
    """
    try:
        if cls.__init__ is object.__init__:
            if cls.__new__ is object.__new__:
                return inspect.Signature()
            return inspect.signature(cls.__new__)
        return inspect.signature(cls.__init__)
    except (TypeError, ValueError):
        return None


def _recordable_parameters(
    signature: inspect.Signature,
) -> tuple[inspect.Parameter, ...]:
    """Return the parameters a construction records, in signature order.

    A signature that starts with a variadic parameter has no instance parameter,
    because the instance is the first item of the tuple Python passes; every
    parameter of such a signature is recorded.  Otherwise the first parameter
    holds the instance and the rest are recorded.
    """
    parameters = tuple(signature.parameters.values())
    if not parameters:
        return ()
    first = parameters[0]
    if first.kind is inspect.Parameter.VAR_POSITIONAL:
        return parameters
    if first.kind is inspect.Parameter.POSITIONAL_ONLY or (
        first.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    ):
        return parameters[1:]
    return ()


def _is_problem(value: Any) -> bool:
    """Return whether *value* is a Problem kept by reference in a record."""
    from saealib.problem.problem import Problem

    return isinstance(value, Problem)


class _Recorder:
    """One snapshot of one construction argument.

    The recorder copies a value and keeps a component by identity and a problem
    by reference.  A built-in list, tuple, or dictionary is rebuilt item by item,
    so the copying applies at any depth and a cycle is rebuilt as a cycle.

    Attributes
    ----------
    uncopied : bool
        Whether any value was recorded by reference because it cannot be copied.
    """

    __slots__ = ("_component_type", "_memo", "uncopied")

    def __init__(self, component_type: type) -> None:
        self._component_type = component_type
        self._memo: dict[int, Any] = {}
        self.uncopied = False

    def value(self, value: Any) -> Any:
        """Return the value to record in place of ``value``."""
        if _mro_has(type(value), self._component_type):
            return value
        if _is_problem(value):
            return value
        value_type = type(value)
        if value_type is list or value_type is tuple or value_type is dict:
            return self._container(value)
        if _mro_has(value_type, np.ndarray) and _array_holds_component(
            value, self._component_type
        ):
            self.uncopied = True
            return value
        try:
            return copy.deepcopy(value)
        except Exception:
            self.uncopied = True
            return value

    def _container(self, value: Any) -> Any:
        """Rebuild a built-in container, keeping the components it holds."""
        value_type = type(value)
        if value_type is list:
            key = id(value)
            copied_list = self._memo.get(key)
            if copied_list is not None:
                return copied_list
            copied_list = []
            self._memo[key] = copied_list
            for item in list.__iter__(value):
                copied_list.append(self.value(item))
            return copied_list
        if value_type is dict:
            key = id(value)
            copied_dict = self._memo.get(key)
            if copied_dict is not None:
                return copied_dict
            copied_dict = {}
            self._memo[key] = copied_dict
            try:
                for name, item in dict.items(value):
                    copied_dict[self.value(name)] = self.value(item)
            except Exception:
                self._memo[key] = value
                self.uncopied = True
                return value
            return copied_dict
        return tuple(self.value(item) for item in tuple.__iter__(value))


def _array_holds_component(array: np.ndarray, component_type: type) -> bool:
    """Return whether the object fields of an array hold a component."""
    if not array.dtype.hasobject:
        return False
    return any(
        _mro_has(type(item), component_type)
        for item in np.ndarray.__dict__["flat"].__get__(array, np.ndarray)
    )


@dataclass(frozen=True, kw_only=True)
class _RecordedArgument:
    """One recorded construction argument."""

    name: str
    value: Any = None
    copied: bool = True
    type_name: str = ""
    recorded: bool = True
    omitted: bool = False


def _construction_record(state: Iterable[tuple[Any, ...]]) -> _ConstructionRecord:
    """Build a record from the state a pickle holds."""
    arguments: list[_RecordedArgument] = []
    for entry in state:
        if len(entry) == 5:
            name, value, copied, type_name, recorded = entry
            omitted = False
        else:
            name, value, copied, type_name, recorded, omitted = entry
        arguments.append(
            _RecordedArgument(
                name=name,
                value=value,
                copied=copied,
                type_name=type_name,
                recorded=recorded,
                omitted=bool(omitted),
            )
        )
    return _ConstructionRecord(tuple(arguments))


class _ConstructionRecord:
    """The arguments of one construction, kept on the instance.

    The record compares equal to every other record, so comparing the instance
    dictionaries of two components never compares a recorded array.  A copy
    copies each value it can and keeps only the rest by reference; a pickle keeps
    the values whose kind it carries and keeps a parameter it drops as not
    recorded.
    """

    __slots__ = ("arguments",)
    arguments: tuple[_RecordedArgument, ...]

    def __init__(self, arguments: tuple[_RecordedArgument, ...]) -> None:
        self.arguments = arguments

    def __eq__(self, other: object) -> bool:
        return type(other) is _ConstructionRecord

    def __hash__(self) -> int:
        return hash(_ConstructionRecord)

    def __repr__(self) -> str:
        count = len(self.arguments)
        label = "argument" if count == 1 else "arguments"
        return f"{type(self).__name__}({count} {label})"

    def __deepcopy__(self, memo: dict[int, Any]) -> _ConstructionRecord:
        existing = memo.get(id(self))
        if existing is not None:
            return existing
        copied = _ConstructionRecord.__new__(_ConstructionRecord)
        memo[id(self)] = copied
        arguments: list[_RecordedArgument] = []
        for argument in self.arguments:
            if not argument.recorded or argument.omitted:
                arguments.append(argument)
                continue
            attempt = _CopyAttempt()
            value = _copy_value(argument.value, memo, attempt)
            arguments.append(
                _RecordedArgument(
                    name=argument.name,
                    value=value,
                    copied=not attempt.uncopied,
                    type_name=argument.type_name,
                )
            )
        copied.arguments = tuple(arguments)
        return copied

    def __reduce_ex__(self, protocol: Any) -> tuple[Any, ...]:
        state: list[tuple[Any, ...]] = []
        for argument in self.arguments:
            if argument.omitted:
                state.append(
                    (
                        argument.name,
                        None,
                        argument.copied,
                        argument.type_name,
                        True,
                        True,
                    )
                )
                continue
            if not argument.recorded or not _picklable_value(argument.value):
                state.append(
                    (
                        argument.name,
                        None,
                        False,
                        argument.type_name or _type_name(type(argument.value)),
                        False,
                    )
                )
                continue
            state.append((argument.name, argument.value, argument.copied, "", True))
        return (_construction_record, (tuple(state),))


class _CopyAttempt:
    """One copied argument, marking whether a value stayed by reference."""

    __slots__ = ("uncopied",)

    def __init__(self) -> None:
        self.uncopied = False


def _copy_value(value: Any, memo: dict[int, Any], attempt: _CopyAttempt) -> Any:
    """Copy one recorded value with the memo of the copy in progress.

    A child component is copied through the memo, so the record points at the
    child of the copy.  A value that cannot be copied stays by reference and
    marks the argument as not copied.
    """
    existing = memo.get(id(value))
    if existing is not None:
        return existing
    value_type = type(value)
    if value_type is list or value_type is tuple or value_type is dict:
        return _copy_container(value, memo, attempt)
    try:
        return copy.deepcopy(value, memo)
    except Exception:
        attempt.uncopied = True
        return value


def _copy_container(value: Any, memo: dict[int, Any], attempt: _CopyAttempt) -> Any:
    """Rebuild one built-in container, keeping the values it cannot copy."""
    existing = memo.get(id(value))
    if existing is not None:
        return existing
    value_type = type(value)
    if value_type is list:
        copied_list: list[Any] = []
        memo[id(value)] = copied_list
        for item in list.__iter__(value):
            copied_list.append(_copy_value(item, memo, attempt))
        return copied_list
    if value_type is dict:
        copied_dict: dict[Any, Any] = {}
        memo[id(value)] = copied_dict
        try:
            for name, item in dict.items(value):
                copied_dict[_copy_value(name, memo, attempt)] = _copy_value(
                    item, memo, attempt
                )
        except Exception:
            memo[id(value)] = value
            attempt.uncopied = True
            return value
        return copied_dict
    copied_tuple = tuple(
        _copy_value(item, memo, attempt) for item in tuple.__iter__(value)
    )
    memo[id(value)] = copied_tuple
    return copied_tuple


def _picklable_value(value: Any, active: set[int] | None = None) -> bool:
    """Return whether a value is of a kind a pickle carries without a probe.

    The check looks at the type and the shape of a value, never at a pickle
    stream, so a record never walks its descendants more than once.  A value of
    a kind the check does not know is left out of a pickle and the argument it
    belongs to is kept as not recorded.
    """
    value_type = type(value)
    if (
        value is None
        or value_type is bool
        or value_type is int
        or value_type is float
        or value_type is complex
        or value_type is str
        or value_type is bytes
        or value_type is bytearray
    ):
        return True
    if _mro_has(value_type, _component_type()):
        return True
    if value_type is np.ndarray or _mro_has(value_type, np.generic):
        return not value.dtype.hasobject
    if _mro_has(value_type, enum.Enum):
        return _resolvable_identity(value_type) is not None
    if _mro_has(value_type, type):
        return _resolvable_identity(value) is not None
    if value_type is _FUNCTION_TYPES[0] or value_type is _FUNCTION_TYPES[1]:
        return _resolvable_identity(value) is not None
    if (
        value_type is list
        or value_type is tuple
        or value_type is set
        or value_type is frozenset
        or value_type is dict
    ):
        return _picklable_items(value, active)
    return False


def _picklable_items(value: Any, active: set[int] | None) -> bool:
    """Return whether every item of a built-in container survives a pickle."""
    if active is None:
        active = set()
    key = id(value)
    if key in active:
        return True
    active.add(key)
    try:
        if type(value) is dict:
            return all(
                _picklable_value(name, active) and _picklable_value(item, active)
                for name, item in dict.items(value)
            )
        return all(_picklable_value(item, active) for item in value)
    finally:
        active.discard(key)


def _default_is_opaque(cls: type, name: str, value: Any, component_type: type) -> bool:
    """Return whether the encoder can only write one omitted default as opaque."""
    if _mro_has(type(value), component_type):
        return False
    if _canonical_value(value, {}, set()).tag != "opaque":
        return False
    hook = _external_configuration_hook(cls)
    if hook is not None:
        try:
            configured = hook(name, value)
        except Exception:
            return False
        if configured is not None:
            return False
    return True


def _parameter_default(cls: type, name: str) -> tuple[bool, Any]:
    """Return whether ``name`` is a constructor parameter with a default."""
    signature = _init_signature(cls)
    if signature is None:
        return False, None
    for parameter in _recordable_parameters(signature):
        if parameter.name == name and parameter.default is not inspect.Parameter.empty:
            return True, parameter.default
    return False, None


def _signature_default(cls: type, name: str) -> Any:
    """Return one constructor parameter default for copy and pickle restore."""
    found, default = _parameter_default(cls, name)
    if not found:
        raise ValidationError(
            f"{_type_name(cls)} has no default for the omitted parameter {name!r}"
        )
    return default


class _OmittedDefault:
    """Copy and pickle token that restores a constructor default by identity."""

    __slots__ = ("component_type", "name")

    def __init__(self, component_type: type, name: str) -> None:
        self.component_type = component_type
        self.name = name

    def __deepcopy__(self, memo: dict[int, Any]) -> Any:
        del memo
        return _signature_default(self.component_type, self.name)

    def __reduce__(self) -> tuple[Any, tuple[type, str]]:
        return (_signature_default, (self.component_type, self.name))


def _omitted_default_value(cls: type, argument: _RecordedArgument) -> Any:
    """Return the default object an omitted argument stands for."""
    if argument.value is not None:
        return argument.value
    found, default = _parameter_default(cls, argument.name)
    return default if found else None


def _replace_omitted_defaults(
    value: Any,
    tokens: Mapping[int, tuple[Any, _OmittedDefault]],
    seen: dict[int, Any],
) -> Any:
    """Replace occurrences of omitted defaults in a pickle state with tokens."""
    matched = tokens.get(id(value))
    if matched is not None and matched[0] is value:
        return matched[1]
    kind = type(value)
    if kind not in (list, dict, tuple):
        return value
    if id(value) in seen:
        return seen[id(value)]
    if kind is list:
        copied_list: list[Any] = []
        seen[id(value)] = copied_list
        copied_list.extend(
            _replace_omitted_defaults(item, tokens, seen) for item in value
        )
        return copied_list
    if kind is dict:
        copied_dict: dict[Any, Any] = {}
        seen[id(value)] = copied_dict
        copied_dict.update(
            (
                _replace_omitted_defaults(key, tokens, seen),
                _replace_omitted_defaults(item, tokens, seen),
            )
            for key, item in dict.items(value)
        )
        return copied_dict
    copied_tuple = tuple(
        _replace_omitted_defaults(item, tokens, seen) for item in tuple.__iter__(value)
    )
    seen[id(value)] = copied_tuple
    return copied_tuple


def _with_omitted_default_tokens(
    component: Any, reduced: tuple[Any, ...]
) -> tuple[Any, ...]:
    """Keep omitted defaults by identity when a component is pickled or copied."""
    record = _construction_of(component)
    if record is None or len(reduced) < 3 or reduced[2] is None:
        return reduced
    cls = type(component)
    tokens: dict[int, tuple[Any, _OmittedDefault]] = {}
    for argument in record.arguments:
        if argument.omitted:
            default = _omitted_default_value(cls, argument)
            tokens[id(default)] = (default, _OmittedDefault(cls, argument.name))
    if not tokens:
        return reduced
    state = _replace_omitted_defaults(reduced[2], tokens, {})
    return (reduced[0], reduced[1], state, *reduced[3:])


def _snapshot_arguments(
    cls: type, args: tuple[Any, ...], kwargs: dict[str, Any], component_type: type
) -> tuple[_RecordedArgument, ...] | None:
    """Return the arguments of one call, or ``None`` if they are unknown."""
    signature = _init_signature(cls)
    if signature is None:
        return None
    parameters = tuple(signature.parameters.values())
    if not parameters:
        return ()
    recordable = _recordable_parameters(signature)
    try:
        if parameters[0].kind is inspect.Parameter.VAR_POSITIONAL:
            bound = signature.bind(*args, **kwargs)
        else:
            bound = signature.bind(_INSTANCE, *args, **kwargs)
    except TypeError:
        return None
    supplied = set(bound.arguments)
    bound.apply_defaults()
    arguments = bound.arguments
    recorded: list[_RecordedArgument] = []
    for parameter in recordable:
        name = parameter.name
        if name not in arguments:
            continue
        value = arguments[name]
        if parameter.kind is inspect.Parameter.VAR_KEYWORD:
            value = dict(sorted(dict.items(value)))
        if (
            name not in supplied
            and value is parameter.default
            and type(value) is not object
            and _default_is_opaque(cls, name, value, component_type)
        ):
            recorded.append(
                _RecordedArgument(name=name, value=value, copied=True, omitted=True)
            )
            continue
        if value is parameter.default and type(value) is object:
            recorded.append(_RecordedArgument(name=name, value=value, copied=True))
            continue
        recorder = _Recorder(component_type)
        recorded.append(
            _RecordedArgument(
                name=name, value=recorder.value(value), copied=not recorder.uncopied
            )
        )
    return tuple(recorded)


def _record_construction(
    instance: Any, cls: type, arguments: tuple[_RecordedArgument, ...] | None
) -> None:
    """Attach the snapshot of one construction to the instance it built."""
    if arguments is None or type(instance) is not cls:
        return
    instance_dictionary = _instance_dictionary(instance)
    if instance_dictionary is None:
        return
    instance_dictionary[_CONSTRUCTION_KEY] = _ConstructionRecord(arguments)


def _construction_of(component: Any) -> _ConstructionRecord | None:
    """Return the record of one component, or ``None`` if it has none."""
    instance_dictionary = _instance_dictionary(component)
    if instance_dictionary is None:
        return None
    record = instance_dictionary.get(_CONSTRUCTION_KEY)
    if type(record) is not _ConstructionRecord:
        return None
    if any(type(argument) is not _RecordedArgument for argument in record.arguments):
        return None
    return record


def _construction_argument_names(component: Any) -> tuple[str, ...] | None:
    """Return the constructor arguments a component's record holds.

    Parameters
    ----------
    component : Component
        Component whose construction record is read.

    Returns
    -------
    tuple of str or None
        Recorded parameter names in signature order, or ``None`` when the
        component has no construction record.
    """
    record = _construction_of(component)
    if record is None:
        return None
    return tuple(argument.name for argument in record.arguments)


def _construction_argument_value(component: Any, name: str) -> tuple[bool, Any]:
    """Return one recorded construction argument value, when it is carried.

    Parameters
    ----------
    component : Component
        Component whose construction record is read.
    name : str
        Recorded constructor parameter name.

    Returns
    -------
    tuple of (bool, object)
        Whether the record carries ``name`` and its recorded value.
    """
    record = _construction_of(component)
    if record is None:
        return False, None
    for argument in record.arguments:
        if argument.name == name:
            if argument.omitted:
                return argument.recorded, _omitted_default_value(
                    type(component), argument
                )
            return argument.recorded, argument.value if argument.recorded else None
    return False, None


def _copy_recorded_value(value: Any) -> Any:
    """Return an independent copy of one value under the recording rules."""
    return _Recorder(_component_type()).value(value)


def _live_public_argument(component: Any, name: str) -> tuple[bool, Any]:
    """Return the live public attribute or property named ``name``, if any."""
    instance = _instance_dictionary(component)
    if instance is not None and name in instance:
        return True, instance[name]
    for declared_in in _mro_of(type(component)):
        entry = _namespace_entry(_class_namespace(declared_in), name)
        if entry is _MISSING:
            continue
        if type(entry) is property:
            if entry.fget is None:
                return False, None
            try:
                return True, getattr(component, name)
            except Exception:
                return False, None
        if isinstance(entry, (types.FunctionType, types.BuiltinFunctionType)):
            return False, None
        if isinstance(entry, (staticmethod, classmethod)):
            return False, None
        if hasattr(entry, "__get__"):
            try:
                return True, getattr(component, name)
            except Exception:
                return False, None
        return False, None
    return False, None


def _constructor_call(
    cls: type,
    parameters: tuple[inspect.Parameter, ...],
    entries: Mapping[str, tuple[bool, Any]],
) -> tuple[list[Any], dict[str, Any], dict[str, Any]]:
    """Build a constructor call that leaves omitted arguments out where possible."""
    arguments: list[Any] = []
    keywords: dict[str, Any] = {}
    gaps: dict[str, Any] = {}
    positional_only = [
        p for p in parameters if p.kind is inspect.Parameter.POSITIONAL_ONLY
    ]
    positional_or_keyword = [
        p for p in parameters if p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    ]
    keyword_only = [p for p in parameters if p.kind is inspect.Parameter.KEYWORD_ONLY]
    variadic_positional = next(
        (p for p in parameters if p.kind is inspect.Parameter.VAR_POSITIONAL), None
    )
    variadic_keyword = next(
        (p for p in parameters if p.kind is inspect.Parameter.VAR_KEYWORD), None
    )
    variadic_values: tuple[Any, ...] = ()
    if variadic_positional is not None and not entries[variadic_positional.name][0]:
        value = entries[variadic_positional.name][1]
        if type(value) not in (list, tuple):
            raise ValidationError(
                f"{_type_name(cls)} takes {variadic_positional.name!r} as a sequence"
            )
        variadic_values = tuple(value)
    if variadic_values:
        for parameter in (*positional_only, *positional_or_keyword):
            omitted, value = entries[parameter.name]
            if omitted:
                gaps[parameter.name] = value
            arguments.append(value)
        arguments.extend(variadic_values)
    else:
        last = max(
            (i for i, p in enumerate(positional_only) if not entries[p.name][0]),
            default=-1,
        )
        for parameter in positional_only[: last + 1]:
            omitted, value = entries[parameter.name]
            if omitted:
                gaps[parameter.name] = value
            arguments.append(value)
        keywords.update(
            (p.name, entries[p.name][1])
            for p in positional_or_keyword
            if not entries[p.name][0]
        )
    keywords.update(
        (p.name, entries[p.name][1]) for p in keyword_only if not entries[p.name][0]
    )
    if variadic_keyword is not None and not entries[variadic_keyword.name][0]:
        value = entries[variadic_keyword.name][1]
        if type(value) is not dict:
            raise ValidationError(
                f"{_type_name(cls)} takes {variadic_keyword.name!r} as a dictionary"
            )
        keywords.update(value)
    return arguments, keywords, gaps


def _mark_omitted(component: Any, gaps: Mapping[str, Any]) -> None:
    """Keep gap-filling positional-only defaults marked omitted in the record."""
    record = _construction_of(component)
    dictionary = _instance_dictionary(component)
    if record is None or dictionary is None or not gaps:
        return
    arguments = tuple(
        replace(argument, value=gaps[argument.name], omitted=True)
        if argument.name in gaps
        else argument
        for argument in record.arguments
    )
    dictionary[_CONSTRUCTION_KEY] = _ConstructionRecord(arguments)


def _rebuild_construction(component: Any, name: str, value: Any) -> Any:
    """Rebuild a component from the configuration in effect with one argument changed.

    Constructor parameter names come from the construction record and signature;
    every unchanged value is read from the component's live public attribute or
    property of the same name and copied by the constructor's rules.  Derived
    attributes are therefore recomputed by the constructor, and pre-run writes,
    committed updates, and live children are kept.  A record whose constructor
    parameter has no readable public attribute is refused instead of falling
    back to the original construction value.

    Parameters
    ----------
    component : Component
        Component whose public configuration supplies the other arguments.
    name : str
        Recorded constructor parameter to replace.
    value : object
        New value for ``name``.

    Returns
    -------
    Component
        The freshly constructed component of the same class.
    """
    record = _construction_of(component)
    if record is None:
        raise ValidationError(
            f"{_type_name(type(component))} has no construction record, so its "
            "arguments cannot be rebuilt"
        )
    cls = type(component)
    signature = _init_signature(cls)
    if signature is None:
        raise ValidationError(
            f"{_type_name(cls)} has no constructor signature to rebuild from"
        )
    parameters = _recordable_parameters(signature)
    recorded = {argument.name: argument for argument in record.arguments}
    if name not in {parameter.name for parameter in parameters} or name not in recorded:
        raise ValidationError(
            f"{_type_name(cls)} does not take the constructor argument {name!r}"
        )
    entries: dict[str, tuple[bool, Any]] = {}
    for parameter in parameters:
        parameter_name = parameter.name
        if parameter_name == name:
            raw = value
            entries[parameter_name] = (
                False,
                raw
                if raw is parameter.default and type(raw) is object
                else _copy_recorded_value(raw),
            )
            continue
        if parameter_name not in recorded:
            raise ValidationError(
                f"{_type_name(cls)} cannot be rebuilt for {name!r}: its "
                f"constructor parameter {parameter_name!r} was not recorded"
            )
        recorded_argument = recorded[parameter_name]
        if recorded_argument.omitted:
            entries[parameter_name] = (True, parameter.default)
            continue
        found, live = _live_public_argument(component, parameter_name)
        if not found:
            raise ValidationError(
                f"{_type_name(cls)} cannot be rebuilt for {name!r}: its "
                f"constructor parameter {parameter_name!r} has no readable "
                "public attribute, so the construction record cannot be "
                "mapped to the public configuration"
            )
        supplied = (
            live
            if live is parameter.default and type(live) is object
            else _copy_recorded_value(live)
        )
        entries[parameter_name] = (False, supplied)
    arguments, keywords, gaps = _constructor_call(cls, parameters, entries)
    rebuilt = cls(*arguments, **keywords)
    _mark_omitted(rebuilt, gaps)
    return rebuilt


def _snapshot_construction(
    component: Any, changes: Mapping[str, Any]
) -> dict[str, _RecordedArgument] | None:
    """Copy the values one change supplies, before it applies them.

    Parameters
    ----------
    component : Component
        Component whose record supplies the argument names.
    changes : mapping of str to object
        New values by construction parameter name, copied now by the same rules
        as at construction, so a handler that mutates its input cannot change
        the record.

    Returns
    -------
    dict or None
        The recorded arguments this call supplies, with an argument whose value
        a pickle dropped recorded again.  The missing type name is not carried
        over, so a later pickle that drops the new value reports its own type.
        ``None`` when the component has no record or the call names no
        construction argument; nothing is attached in either case.
    """
    record = _construction_of(component)
    if record is None:
        return None
    updates: dict[str, _RecordedArgument] = {}
    for argument in record.arguments:
        if argument.name not in changes:
            continue
        recorder = _Recorder(_component_type())
        updates[argument.name] = _RecordedArgument(
            name=argument.name,
            value=recorder.value(changes[argument.name]),
            copied=not recorder.uncopied,
        )
    if not updates:
        return None
    return updates


def _publish_construction(
    component: Any, updates: Mapping[str, _RecordedArgument]
) -> None:
    """Merge the arguments one change supplied into the latest record.

    Only the named arguments are replaced, so a nested change that already
    published another argument keeps its value.  The record is written into the
    instance dictionary without passing through ``__setattr__``, so a run never
    observes the update as a write.  A trial that is open records the record it
    replaces, so a rollback puts the construction back with the attributes.
    """
    record = _construction_of(component)
    if record is None:
        return
    instance_dictionary = _instance_dictionary(component)
    if instance_dictionary is None:
        return
    _journal_construction(component, instance_dictionary, record)
    arguments = [updates.get(argument.name, argument) for argument in record.arguments]
    instance_dictionary[_CONSTRUCTION_KEY] = _ConstructionRecord(tuple(arguments))


def _journal_construction(
    component: Any, instance_dictionary: dict[str, Any], record: Any
) -> None:
    """Let the trial the component belongs to restore the record it replaces."""
    binding = _binding_of(component)
    hooks = None if binding is None else binding.hooks
    journal = None if hooks is None else hooks.journal
    if journal is None:
        return

    def restore() -> None:
        instance_dictionary[_CONSTRUCTION_KEY] = record

    journal.record_restore(restore)


@dataclass(frozen=True, kw_only=True)
class ComponentReference:
    """A placed component, represented by the position it holds.

    Attributes
    ----------
    position : Position
        Position the component holds in the tree the configuration was captured
        from.
    """

    position: Position


@dataclass(frozen=True, kw_only=True)
class UnverifiedValue:
    """One recorded value the fingerprint cannot verify.

    Attributes
    ----------
    position : Position
        Position of the component that recorded the value.
    parameter : str
        Name of the parameter that recorded it.
    type_name : str
        Qualified name of the type of the value, with its module.
    """

    position: Position
    parameter: str
    type_name: str


@dataclass(frozen=True, kw_only=True)
class UnrecordedValue:
    """A construction argument whose value the record no longer carries.

    A pickle drops a value it cannot pickle, and the record keeps the parameter
    with the name of the type the value had.

    Attributes
    ----------
    type_name : str
        Qualified name of the type the dropped value had, with its module.
    """

    type_name: str


@dataclass(frozen=True)
class _ExternalRebuild:
    """Plain descriptor for rebuilding an external value from its type and params."""

    type: str
    params: dict[str, Any]


class _Value:
    """One recorded value in the canonical form a configuration keeps.

    Attributes
    ----------
    tag : str
        Kind of the value.
    payload : object
        Content of the kind, such as the items of a sequence.
    encoded : bytes
        Canonical encoding of the value, used by the fingerprint.
    """

    __slots__ = ("encoded", "payload", "tag")

    def __init__(self, tag: str, payload: Any, *parts: bytes) -> None:
        self.tag = tag
        self.payload = payload
        self.encoded = _frame(tag.encode("ascii"), *parts)


def _chunk(data: bytes) -> bytes:
    """Prefix a byte string with its length, so a frame stays unambiguous."""
    return str(len(data)).encode("ascii") + b":" + data


def _frame(tag: bytes, *parts: bytes) -> bytes:
    """Join one tagged group of byte strings into one unambiguous segment."""
    counted = _chunk(str(len(parts)).encode("ascii"))
    return tag + b":" + counted + b"".join(_chunk(part) for part in parts)


def _encode_plain(value: Any) -> bytes:
    """Encode one plain-data value of a spec canonically."""
    value_type = type(value)
    if value is None:
        return _frame(b"none")
    if value_type is bool:
        return _frame(b"bool", b"1" if value else b"0")
    if value_type is int:
        return _frame(b"int", hex(value).encode("ascii"))
    if value_type is float:
        return _frame(b"float", _float_text(value).encode("ascii"))
    if value_type is str:
        return _frame(b"str", value.encode("utf-8", "surrogatepass"))
    if value_type is bytes:
        return _frame(b"bytes", value)
    if value_type is list:
        return _frame(b"list", *[_encode_plain(item) for item in value])
    if value_type is tuple:
        return _frame(b"tuple", *[_encode_plain(item) for item in value])
    if value_type is dict:
        pairs = [
            (_encode_plain(name), _encode_plain(item))
            for name, item in dict.items(value)
        ]
        pairs.sort()
        return _frame(b"dict", *[part for pair in pairs for part in pair])
    raise ValidationError(
        f"A spec value of type {_type_name(value_type)} is not plain data"
    )


def _float_text(value: float) -> str:
    """Return the canonical text of a float, which turns every NaN into ``nan``."""
    return float(value).hex()


def _float_value(text: str) -> float:
    """Return the float one canonical text names."""
    try:
        return float.fromhex(text)
    except ValueError as error:
        raise ValidationError(f"{text!r} is not a float in hexadecimal form") from error


def _plain_desc(value: Any) -> Any:
    """Return a dtype description as plain data, with tuples as lists."""
    if type(value) is tuple or type(value) is list:
        return [_plain_desc(item) for item in value]
    return value


def _desc_value(value: Any) -> Any:
    """Return plain data of a dtype description as tuples for NumPy."""
    if type(value) is list:
        return tuple(_desc_value(item) for item in value)
    return value


def _dtype_spec(dtype: Any) -> Any:
    """Return the plain-data description of a dtype, or ``None`` if unknown."""
    if dtype.metadata is not None:
        return None
    if dtype.subdtype is not None:
        base, shape = dtype.subdtype
        base_spec = _dtype_spec(base)
        if base_spec is None:
            return None
        return {"subarray": {"base": base_spec, "shape": [int(size) for size in shape]}}
    if dtype.fields is None:
        return dtype.str
    fields = []
    for name in dtype.names or ():
        entry = dtype.fields[name]
        format_spec = _dtype_spec(entry[0])
        if format_spec is None:
            return None
        fields.append({"offset": int(entry[1]), "format": format_spec, "name": name})
    return {
        "aligned": bool(dtype.isalignedstruct),
        "descr": _plain_desc(dtype.descr),
        "fields": fields,
        "itemsize": int(dtype.itemsize),
    }


def _dtype_from_spec(spec: Any) -> Any:
    """Return the dtype one plain-data description names."""
    if type(spec) is str:
        return np.dtype(spec)
    if type(spec) is not dict:
        raise ValidationError("A dtype spec is a name or a description")
    keys = frozenset(spec)
    if keys == {"subarray"}:
        inner = spec["subarray"]
        if type(inner) is not dict or frozenset(inner) != {"base", "shape"}:
            raise ValidationError("A subarray dtype holds a base and a shape")
        base = _dtype_from_spec(inner["base"])
        shape = tuple(int(size) for size in inner["shape"])
        return np.dtype((base, shape))
    if keys == {"descr"}:
        return np.dtype([_desc_value(item) for item in spec["descr"]])
    if keys != {"aligned", "descr", "fields", "itemsize"}:
        raise ValidationError("A structured dtype spec has an unknown shape")
    names: list[Any] = []
    formats: list[Any] = []
    offsets: list[int] = []
    for field in spec["fields"]:
        if type(field) is not dict or frozenset(field) != {"offset", "format", "name"}:
            raise ValidationError("A field of a structured dtype has an unknown shape")
        if type(field["name"]) is not str:
            raise ValidationError("A field of a structured dtype needs a name")
        names.append(field["name"])
        formats.append(_dtype_from_spec(field["format"]))
        offsets.append(int(field["offset"]))
    description = {
        "formats": formats,
        "itemsize": int(spec["itemsize"]),
        "names": names,
        "offsets": offsets,
    }
    return np.dtype(description, align=bool(spec["aligned"]))


def _is_packed(dtype: Any) -> bool:
    """Return whether the fields of a dtype fill its bytes without a gap.

    A dtype may leave a gap between its fields, as an aligned structured dtype
    does; the bytes in a gap belong to no field, so an array of such a dtype
    cannot be encoded by its bytes.
    """
    if dtype.subdtype is not None:
        base, shape = dtype.subdtype
        size = base.itemsize
        for extent in shape:
            size *= int(extent)
        return _is_packed(base) and dtype.itemsize == size
    if dtype.fields is None:
        return True
    offset = 0
    for name in dtype.names or ():
        field = dtype.fields[name]
        if int(field[1]) != offset or not _is_packed(field[0]):
            return False
        offset += field[0].itemsize
    return offset == dtype.itemsize


def _dtype_description(dtype: Any) -> tuple[Any, bytes] | None:
    """Return the exact plain-data description of a dtype and its encoding.

    A dtype whose values cannot be rebuilt from a buffer is not described: an
    empty dtype has no bytes to hold the element count, and a dtype with
    metadata carries settings a buffer cannot restore.
    """
    if dtype.itemsize <= 0 or dtype.metadata is not None or not _is_packed(dtype):
        return None
    candidates = [_dtype_spec(dtype)]
    if dtype.fields is not None:
        candidates.append({"descr": _plain_desc(dtype.descr)})
    for spec in candidates:
        if spec is None:
            continue
        try:
            if _dtype_from_spec(spec) == dtype:
                return spec, _encode_plain(spec)
        except (TypeError, ValueError):
            continue
    return None


def _opaque_value(value: Any) -> _Value:
    """Return the canonical value of a value the encoding does not know."""
    payload = (_type_name(type(value)), value)
    return _Value("opaque", payload)


def _canonical_external(descriptor: _ExternalRebuild, active: set[int]) -> _Value:
    """Return the canonical value of one external rebuild descriptor."""
    if (
        type(descriptor.type) is not str
        or type(descriptor.params) is not dict
        or any(type(key) is not str for key in dict.keys(descriptor.params))
    ):
        raise ValidationError(
            "An external rebuild descriptor holds a type name and a string-keyed "
            "parameter mapping"
        )
    params = _canonical_value(descriptor.params, {}, active, rebuild=True)
    payload = (descriptor.type, params)
    return _Value(
        "external",
        payload,
        descriptor.type.encode("utf-8", "surrogatepass"),
        params.encoded,
    )


def _external_value(
    component_type: type,
    position: Position,
    parameter: str,
    value: Any,
    configured: Any,
    places: Mapping[int, Any],
) -> _Value:
    """Return the canonical value of an external value whose hook answered."""
    label = (
        f"{_type_name(component_type)} at {_position_label(position)} "
        f"argument {parameter!r}"
    )
    if type(configured) is not tuple or len(configured) != 2:
        raise ValidationError(f"{label} must return a comparison and a rebuild value")
    comparison, rebuild = configured
    comparison_value = _canonical_value(comparison, places, set())
    if rebuild is None:
        rebuild_value = None
    elif type(rebuild) is _ExternalRebuild:
        try:
            rebuild_value = _canonical_external(rebuild, set())
        except ValidationError as error:
            raise ValidationError(
                f"{label} has an invalid rebuild descriptor: {error}"
            ) from error
    else:
        raise ValidationError(f"{label} must return a rebuild descriptor or None")
    type_name = _type_name(type(value))
    payload = (type_name, rebuild_value, comparison_value, value)
    return _Value(
        "external_argument",
        payload,
        type_name.encode("utf-8", "surrogatepass"),
        comparison_value.encoded,
    )


def _reference_value(position: Position) -> _Value:
    """Return the canonical value of a placed component."""
    text = str(position).encode("utf-8", "surrogatepass")
    return _Value("component", position, text)


def _canonical_value(
    value: Any,
    places: Mapping[int, Any],
    active: set[int],
    *,
    rebuild: bool = False,
) -> _Value:
    """Return the canonical value of one recorded argument value."""
    place = places.get(id(value))
    if place is not None and place[1] is value:
        return _reference_value(place[0])
    value_type = type(value)
    if value is None:
        return _Value("none", None)
    if value_type is bool:
        return _Value("bool", value, b"1" if value else b"0")
    if value_type is int:
        return _Value("int", value, hex(value).encode("ascii"))
    if value_type is float:
        text = _float_text(value)
        return _Value("float", value, text.encode("ascii"))
    if value_type is str:
        return _Value("str", value, value.encode("utf-8", "surrogatepass"))
    if value_type is bytes:
        return _Value("bytes", value, value)
    if value_type is list or value_type is tuple:
        return _canonical_sequence(value, places, active, rebuild=rebuild)
    if value_type is dict:
        return _canonical_mapping(value, places, active, rebuild=rebuild)
    if rebuild and value_type is _ExternalRebuild:
        return _canonical_external(value, active)
    if value_type is np.ndarray:
        return _canonical_array(value)
    if _mro_has(value_type, np.generic):
        return _canonical_scalar(value)
    if _mro_has(value_type, enum.Enum):
        return _canonical_enum(value)
    identity = _resolvable_identity(value)
    if identity is not None:
        return _Value("symbol", (identity, value), identity.encode())
    return _opaque_value(value)


def _canonical_sequence(
    value: Any,
    places: Mapping[int, Any],
    active: set[int],
    *,
    rebuild: bool = False,
) -> _Value:
    """Return the canonical value of a built-in list or tuple."""
    tag = "list" if type(value) is list else "tuple"
    key = id(value)
    if key in active:
        return _opaque_value(value)
    active.add(key)
    items = [_canonical_value(item, places, active, rebuild=rebuild) for item in value]
    active.discard(key)
    return _Value(tag, tuple(items), *[item.encoded for item in items])


def _canonical_mapping(
    value: dict[Any, Any],
    places: Mapping[int, Any],
    active: set[int],
    *,
    rebuild: bool = False,
) -> _Value:
    """Return the canonical value of a built-in dictionary."""
    key = id(value)
    if key in active:
        return _opaque_value(value)
    active.add(key)
    pairs = [
        (
            _canonical_value(name, places, active, rebuild=rebuild),
            _canonical_value(item, places, active, rebuild=rebuild),
        )
        for name, item in dict.items(value)
    ]
    active.discard(key)
    ordered = sorted(pairs, key=lambda pair: (pair[0].encoded, pair[1].encoded))
    parts = [part for pair in ordered for part in (pair[0].encoded, pair[1].encoded)]
    return _Value("dict", tuple(pairs), *parts)


def _canonical_array(value: np.ndarray) -> _Value:
    """Return the canonical value of one array."""
    dtype = value.dtype
    if dtype.hasobject:
        return _opaque_value(value)
    description = _dtype_description(dtype)
    if description is None:
        return _opaque_value(value)
    spec, dtype_encoded = description
    shape = tuple(int(size) for size in value.shape)
    data = value.tobytes()
    sizes = [str(size).encode("ascii") for size in shape]
    return _Value("array", (spec, shape, data), dtype_encoded, *sizes, data)


def _canonical_scalar(value: Any) -> _Value:
    """Return the canonical value of one NumPy scalar."""
    array = np.asarray(value)
    if array.dtype.hasobject:
        return _opaque_value(value)
    description = _dtype_description(array.dtype)
    if description is None:
        return _opaque_value(value)
    spec, dtype_encoded = description
    data = array.tobytes()
    return _Value("scalar", (spec, data), dtype_encoded, data)


def _canonical_enum(value: Any) -> _Value:
    """Return the canonical value of one enum member.

    A member is identified by the name of its enum class and its own name, so two
    members whose values compare equal, such as two distinct NaN values, stay
    distinct.
    """
    identity = _resolvable_identity(type(value))
    if identity is None or type(value.name) is not str:
        return _opaque_value(value)
    return _Value(
        "enum",
        (identity, value),
        identity.encode("utf-8", "surrogatepass"),
        value.name.encode("utf-8", "surrogatepass"),
    )


def _resolvable_identity(value: Any) -> str | None:
    """Return the dotted path of an importable class or function.

    The path is returned only when the module binds that path to the object
    itself, so a spec that names it rebuilds the same object.
    """
    value_type = type(value)
    if _mro_has(value_type, type):
        identity = _type_name(value)
    elif value_type is _FUNCTION_TYPES[0] or value_type is _FUNCTION_TYPES[1]:
        module = value.__module__
        qualname = value.__qualname__
        if type(module) is not str or type(qualname) is not str:
            return None
        identity = f"{module}.{qualname}" if module else qualname
    else:
        return None
    if not _is_dotted_identity(identity):
        return None
    try:
        resolved = _import_symbol(identity)
    except ValidationError:
        return None
    return identity if resolved is value else None


def _is_dotted_identity(identity: str) -> bool:
    """Return whether a text is a dotted path of identifiers."""
    module, _, qualname = identity.partition(".")
    if not module or not qualname:
        return False
    return all(part.isidentifier() for part in identity.split("."))


def _plain_value(value: _Value, *, detached: bool = True) -> Any:
    """Return one canonical value as an independent plain value.

    A value is copied so a caller cannot reach the capture through it, except a
    Problem, which is the evaluation target and is returned as the same object.
    A dictionary whose copied keys cannot be inserted falls back to the keys the
    record kept, so reading ``parameters`` never fails on such a dictionary.
    """
    tag = value.tag
    payload = value.payload
    if tag == "none":
        return None
    if tag in ("bool", "int", "float", "str", "bytes"):
        return payload
    if tag == "list":
        return [_plain_value(item) for item in payload]
    if tag == "tuple":
        return tuple(_plain_value(item) for item in payload)
    if tag == "dict":
        try:
            return {_plain_value(name): _plain_value(item) for name, item in payload}
        except TypeError:
            return {
                _plain_value(name, detached=False): _plain_value(item)
                for name, item in payload
            }
    if tag == "array":
        spec, shape, data = payload
        dtype = _dtype_from_spec(spec)
        return np.frombuffer(data, dtype=dtype).reshape(shape).copy()
    if tag == "scalar":
        spec, data = payload
        dtype = _dtype_from_spec(spec)
        return np.frombuffer(data, dtype=dtype)[0]
    if tag == "enum":
        return payload[1]
    if tag == "symbol":
        return payload[1]
    if tag == "component":
        return ComponentReference(position=payload)
    if tag == "external_argument":
        type_name, _, _, original = payload
        if not detached:
            return original
        try:
            return copy.deepcopy(original)
        except Exception:
            return original
    if tag == "opaque":
        type_name, original = payload
        if original is _MISSING:
            return UnrecordedValue(type_name=type_name)
        if _is_problem(original) or not detached:
            return original
        try:
            return copy.deepcopy(original)
        except Exception:
            return original
    raise ValidationError(f"A canonical value of tag {tag!r} has no plain value")


def _collect_unverified(
    value: _Value, position: Position, parameter: str, found: list[UnverifiedValue]
) -> None:
    """List every opaque value of one canonical value, in its canonical order."""
    tag = value.tag
    if tag == "opaque":
        found.append(
            UnverifiedValue(
                position=position, parameter=parameter, type_name=value.payload[0]
            )
        )
        return
    if tag == "external_argument":
        _collect_unverified(value.payload[2], position, parameter, found)
        return
    if tag == "external":
        _collect_unverified(value.payload[1], position, parameter, found)
        return
    if tag == "list" or tag == "tuple":
        for item in value.payload:
            _collect_unverified(item, position, parameter, found)
        return
    if tag == "dict":
        ordered = sorted(
            value.payload, key=lambda pair: (pair[0].encoded, pair[1].encoded)
        )
        for name, item in ordered:
            _collect_unverified(name, position, parameter, found)
            _collect_unverified(item, position, parameter, found)
        return


class ConfigurationEntry:
    """The construction of the component at one position.

    Attributes
    ----------
    position : Position
        Position of the component in the captured tree.
    class_name : str
        Qualified name of the class, with its module.
    captured : bool
        Whether the construction was recorded.  An entry that was not captured
        has no parameters and names the class only.
    uncopied : tuple of str
        Parameters whose value, or a part of it, was recorded by reference
        because it cannot be copied.
    unrecorded : tuple of str
        Parameters whose value the record no longer carries, because a pickle
        dropped a value it cannot pickle.
    """

    __slots__ = (
        "_parameters",
        "_required_importable",
        "_values",
        "captured",
        "class_name",
        "position",
        "uncopied",
        "unrecorded",
    )

    def __init__(
        self,
        *,
        position: Position,
        class_name: str,
        values: tuple[tuple[str, _Value], ...],
        captured: bool,
        uncopied: tuple[str, ...] = (),
        unrecorded: tuple[str, ...] = (),
        _required_importable: tuple[str, ...] = (),
    ) -> None:
        self.position = position
        self.class_name = class_name
        self.captured = captured
        self.uncopied = uncopied
        self.unrecorded = unrecorded
        self._required_importable = _required_importable
        self._values = values
        self._parameters: Mapping[str, Any] | None = None

    @property
    def parameters(self) -> Mapping[str, Any]:
        """Return a plain copy of the recorded arguments.

        The copy is independent of the record: changing a list, a dictionary, or
        an array through it changes neither the record nor the fingerprint and
        the unverified list of any capture.  A parameter whose value a pickle
        dropped maps to an `UnrecordedValue`.
        """
        if self._parameters is None:
            self._parameters = MappingProxyType(
                {name: _plain_value(value) for name, value in self._values}
            )
        return self._parameters


def _validated(entries: Iterable[ConfigurationEntry]) -> tuple[ConfigurationEntry, ...]:
    """Return the entries in canonical position order, each position once."""
    listed = tuple(entries)
    for entry in listed:
        if type(entry) is not ConfigurationEntry:
            raise ValidationError("A configuration holds configuration entries")
        if type(entry.position) is not Position:
            raise ValidationError("A configuration entry holds a position")
    ordered = tuple(sorted(listed, key=lambda entry: entry.position))
    if len({entry.position for entry in ordered}) != len(ordered):
        raise ValidationError("A configuration holds each position once")
    return ordered


def _position_label(position: Position) -> str:
    """Return the text of a position, naming the root explicitly."""
    text = str(position)
    return text if text else "<root>"


def _uncaptured(position: Position, class_name: str) -> _diagnostics.Diagnostic:
    """Build the warning for a component whose construction was not recorded."""
    return _diagnostics.Diagnostic(
        severity=_diagnostics.Severity.WARNING,
        code=_NOT_CAPTURED,
        message=(
            f"{class_name} was not constructed through its class call, so its "
            "configuration has no arguments"
        ),
        path=position,
    )


def capture_configuration(tree: ComponentTree) -> Configuration:
    """Capture the configuration of every component of ``tree``.

    Parameters
    ----------
    tree : ComponentTree
        Tree to capture, walked in canonical position order.

    Returns
    -------
    Configuration
        The recorded arguments of every position, with each placed component
        replaced by a reference to its position.  A component whose construction
        was not recorded is reported with a warning and names its class only.
    """
    places: dict[int, tuple[Position, Any]] = {}
    for position in tree:
        component = tree[position]
        places[id(component)] = (position, component)
    entries: list[ConfigurationEntry] = []
    diagnostics: list[_diagnostics.Diagnostic] = []
    for position in tree:
        component = tree[position]
        class_name = _type_name(type(component))
        required_importable = _required_importable_parameters(type(component))
        record = _construction_of(component)
        if record is None:
            diagnostics.append(_uncaptured(position, class_name))
            entries.append(
                ConfigurationEntry(
                    position=position,
                    class_name=class_name,
                    values=(),
                    captured=False,
                    _required_importable=required_importable,
                )
            )
            continue
        values: list[tuple[str, _Value]] = []
        uncopied: list[str] = []
        unrecorded: list[str] = []
        hook = _external_configuration_hook(type(component))
        for argument in record.arguments:
            if argument.omitted:
                continue
            if not argument.recorded:
                type_name = argument.type_name
                values.append(
                    (
                        argument.name,
                        _Value("opaque", (type_name, _MISSING)),
                    )
                )
                unrecorded.append(argument.name)
                continue
            configured = None if hook is None else hook(argument.name, argument.value)
            if configured is None:
                canonical = _canonical_value(argument.value, places, set())
            else:
                canonical = _external_value(
                    type(component),
                    position,
                    argument.name,
                    argument.value,
                    configured,
                    places,
                )
            values.append((argument.name, canonical))
            if not argument.copied:
                uncopied.append(argument.name)
        entries.append(
            ConfigurationEntry(
                position=position,
                class_name=class_name,
                values=tuple(values),
                captured=True,
                uncopied=tuple(uncopied),
                unrecorded=tuple(unrecorded),
                _required_importable=required_importable,
            )
        )
    return Configuration(entries, diagnostics)


class Configuration:
    """The captured construction of every component of one tree.

    Parameters
    ----------
    entries : iterable of ConfigurationEntry
        One entry per position, in any order.
    diagnostics : iterable of Diagnostic, optional
        Warnings the capture reported.

    Raises
    ------
    ValidationError
        If an entry is not a configuration entry, a position is not unique, or a
        diagnostic does not name a position.

    Attributes
    ----------
    diagnostics : tuple of Diagnostic
        Warnings the capture reported, ordered by position.
    unverified : tuple of UnverifiedValue
        Every recorded value the fingerprint cannot verify, in canonical order.
    """

    __slots__ = ("_by_position", "_entries", "diagnostics", "unverified")

    def __init__(
        self,
        entries: Iterable[ConfigurationEntry],
        diagnostics: Iterable[_diagnostics.Diagnostic] = (),
    ) -> None:
        self._entries = _validated(entries)
        self._by_position = {entry.position: entry for entry in self._entries}
        collected: list[tuple[Position, _diagnostics.Diagnostic]] = []
        for diagnostic in diagnostics:
            path = diagnostic.path
            if type(path) is not Position:
                raise ValidationError(
                    "A configuration reports diagnostics at positions"
                )
            collected.append((path, diagnostic))
        collected.sort(key=lambda item: item[0])
        self.diagnostics = tuple(diagnostic for _, diagnostic in collected)
        found: list[UnverifiedValue] = []
        for entry in self._entries:
            for name, value in entry._values:
                _collect_unverified(value, entry.position, name, found)
        self.unverified = tuple(found)

    @property
    def entries(self) -> tuple[ConfigurationEntry, ...]:
        """Return the entries in canonical position order."""
        return self._entries

    def __getitem__(self, position: Position) -> ConfigurationEntry:
        return self._by_position[position]

    def __iter__(self) -> Iterator[Position]:
        return (entry.position for entry in self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    def fingerprint(self) -> str:
        """Return the digest of the captured configuration.

        The digest covers the class of every position, the parameter names in
        signature order, and the canonical encoding of the values.  A float is
        encoded by ``float.hex``, so ``-0.0`` and ``0.0`` differ and every NaN is
        the one value ``nan``.  A dictionary is ordered by the encodings of its
        key and value together, whatever the order of its items.  An opaque value
        keeps its place and is left out of the digest; `unverified` lists it.

        Returns
        -------
        str
            Hexadecimal SHA-256 digest.
        """
        digest = hashlib.sha256()
        for entry in self._entries:
            state = b"captured" if entry.captured else b"uncaptured"
            digest.update(
                _frame(
                    b"entry",
                    str(entry.position).encode("utf-8", "surrogatepass"),
                    entry.class_name.encode("utf-8", "surrogatepass"),
                    state,
                )
            )
            for name, value in entry._values:
                digest.update(
                    _frame(
                        b"parameter",
                        name.encode("utf-8", "surrogatepass"),
                        value.encoded,
                    )
                )
        return digest.hexdigest()

    def to_spec(self) -> dict[str, Any]:
        """Return the configuration as nested tagged plain data.

        Returns
        -------
        dict
            A spec ``{"type": "module.QualName", "params": {name: value}}`` of
            the root position.  A child is ``{"component": spec}``, an opaque
            value is ``{"opaque": type name}``, an external value is
            ``{"external": descriptor}``, and every other value is one tagged
            mapping such as ``{"int": 1}`` or ``{"dict": [[key, value]]}``.

        Raises
        ------
        ValidationError
            If the configuration has no root entry, a component has no
            construction record, a position refers back to itself, two arguments
            refer to the same child, a placed component is not reachable from
            an argument, or an external value has no writable rebuild value.  A
            spec cannot express those, because rebuilding would restore a
            default, create the child twice, drop it, or lose the external value.
        """
        root = Position.root()
        if root not in self._by_position:
            raise ValidationError(
                "A configuration exports a spec only when it holds the root position"
            )
        uncaptured = [
            _position_label(entry.position)
            for entry in self._entries
            if not entry.captured
        ]
        if uncaptured:
            listed = ", ".join(uncaptured)
            raise ValidationError(
                f"The configuration has no construction record for {listed}, so a "
                "spec would rebuild the defaults of a component whose arguments are "
                "unknown"
            )
        self._refuse_unimportable_parameters()
        referenced: dict[Position, int] = {}
        spec = self._spec(root, referenced, frozenset())
        missing = [
            _position_label(entry.position)
            for entry in self._entries
            if entry.position != root and entry.position not in referenced
        ]
        if missing:
            listed = ", ".join(missing)
            raise ValidationError(
                f"The configuration places a component no argument refers to "
                f"({listed}), so a spec cannot rebuild it; pass the child as an "
                "argument of its parent"
            )
        return spec

    def _refuse_unimportable_parameters(self) -> None:
        """Reject a marked parameter whose value cannot be rebuilt from a spec."""
        for entry in self._entries:
            for name in entry._required_importable:
                offending = next(
                    (
                        item.type_name
                        for item in self.unverified
                        if item.position == entry.position and item.parameter == name
                    ),
                    None,
                )
                if offending is not None:
                    raise ValidationError(
                        f"The configuration cannot save {name!r} of the component "
                        f"at {_position_label(entry.position)}: its value contains "
                        f"{offending}, which is not an importable function"
                    )

    def _spec(
        self,
        position: Position,
        referenced: dict[Position, int],
        active: frozenset[Position],
    ) -> dict[str, Any]:
        """Return the nested spec of the component at ``position``."""
        entry = self._by_position.get(position)
        if entry is None:
            raise ValidationError(f"{position} is not a position of this configuration")
        if position in active:
            raise ValidationError(
                f"The configuration refers to {position} while exporting it, so "
                "the spec cannot nest it"
            )
        nested = active | {position}
        parameters: dict[str, Any] = {}
        for name, value in entry._values:
            if value.tag == "external_argument":
                parameters[name] = self._external_spec(
                    value, referenced, nested, entry.position, name
                )
            else:
                parameters[name] = self._spec_value(value, referenced, nested)
        return {"type": entry.class_name, "params": parameters}

    def _external_spec(
        self,
        value: _Value,
        referenced: dict[Position, int],
        active: frozenset[Position],
        position: Position,
        parameter: str,
    ) -> Any:
        """Return one external value as tagged plain data."""
        type_name, rebuild_value, _, _ = value.payload
        if rebuild_value is None:
            raise ValidationError(
                f"The configuration cannot save {parameter!r} of the component "
                f"at {_position_label(position)}: the external value of type "
                f"{type_name} has no rebuild value"
            )
        found: list[UnverifiedValue] = []
        _collect_unverified(rebuild_value, position, parameter, found)
        if found:
            raise ValidationError(
                f"The configuration cannot save {parameter!r} of the component "
                f"at {_position_label(position)}: the external value of type "
                f"{type_name} contains {found[0].type_name}, which cannot be written"
            )
        return self._spec_value(rebuild_value, referenced, active)

    def _spec_value(
        self,
        value: _Value,
        referenced: dict[Position, int],
        active: frozenset[Position],
    ) -> Any:
        """Return one canonical value as tagged plain data."""
        tag = value.tag
        payload = value.payload
        if tag == "component":
            position = payload
            if position in referenced:
                raise ValidationError(
                    f"{position} is referred to by more than one argument, so a "
                    "spec cannot rebuild it as one component"
                )
            referenced[position] = 1
            return {"component": self._spec(position, referenced, active)}
        if tag == "none":
            return {"none": None}
        if tag == "bool" or tag == "int":
            return {tag: payload}
        if tag == "float":
            return {"float": _float_text(payload)}
        if tag == "str":
            return {"str": payload}
        if tag == "bytes":
            return {"bytes": base64.b64encode(payload).decode("ascii")}
        if tag == "list" or tag == "tuple":
            return {
                tag: [self._spec_value(item, referenced, active) for item in payload]
            }
        if tag == "dict":
            return {
                "dict": [
                    [
                        self._spec_value(name, referenced, active),
                        self._spec_value(item, referenced, active),
                    ]
                    for name, item in payload
                ]
            }
        if tag == "array":
            spec, shape, data = payload
            return {
                "array": {
                    "data": base64.b64encode(data).decode("ascii"),
                    "dtype": copy.deepcopy(spec),
                    "shape": list(shape),
                }
            }
        if tag == "scalar":
            spec, data = payload
            return {
                "scalar": {
                    "data": base64.b64encode(data).decode("ascii"),
                    "dtype": copy.deepcopy(spec),
                }
            }
        if tag == "enum":
            identity, member = payload
            return {"enum": {"name": member.name, "type": identity}}
        if tag == "symbol":
            return {"symbol": payload[0]}
        if tag == "external":
            type_name, params = payload
            return {
                "external": {
                    "type": type_name,
                    "params": self._spec_value(params, referenced, active),
                }
            }
        return {"opaque": payload[0]}


def _import_symbol(identity: str) -> Any:
    """Import the object one ``module.QualName`` path names.

    Parameters
    ----------
    identity : str
        Dotted path, as `Configuration.to_spec` writes it.

    Returns
    -------
    Any
        The imported object.

    Raises
    ------
    ValidationError
        If no module on the path imports, or the path names no object.
    """
    parts = identity.split(".")
    for index in range(len(parts) - 1, 0, -1):
        try:
            module = importlib.import_module(".".join(parts[:index]))
        except ImportError:
            continue
        found: Any = module
        try:
            for name in parts[index:]:
                found = getattr(found, name)
        except AttributeError as error:
            raise ValidationError(
                f"{identity!r} does not name an object of its module"
            ) from error
        return found
    raise ValidationError(f"{identity!r} does not name an importable module")


def _component_spec(spec: Any) -> bool:
    """Return whether ``spec`` has the shape of a component spec."""
    return (
        type(spec) is dict
        and frozenset(spec) == {"type", "params"}
        and type(spec["type"]) is str
        and type(spec["params"]) is dict
    )


def _rebuild_array(payload: Any) -> Any:
    """Rebuild one array from its dtype, shape, and bytes."""
    if type(payload) is not dict or frozenset(payload) != {"data", "dtype", "shape"}:
        raise ValidationError("An array spec holds a dtype, a shape, and data")
    data = base64.b64decode(payload["data"])
    dtype = _dtype_from_spec(payload["dtype"])
    array = np.frombuffer(data, dtype=dtype)
    shape = tuple(int(size) for size in payload["shape"])
    if array.size != int(np.prod(shape, dtype=np.int64)):
        raise ValidationError("An array spec holds a shape its data does not fill")
    return array.reshape(shape).copy()


def _rebuild_scalar(payload: Any) -> Any:
    """Rebuild one NumPy scalar from its dtype and bytes."""
    if type(payload) is not dict or frozenset(payload) != {"data", "dtype"}:
        raise ValidationError("A scalar spec holds a dtype and data")
    data = base64.b64decode(payload["data"])
    dtype = _dtype_from_spec(payload["dtype"])
    array = np.frombuffer(data, dtype=dtype)
    if array.size != 1:
        raise ValidationError("A scalar spec holds data for one value")
    return array[0]


def _build_external(payload: Any) -> Any:
    """Rebuild one external object from its tagged type and parameters."""
    if type(payload) is not dict or frozenset(payload) != {"type", "params"}:
        raise ValidationError("An external spec holds a type and its parameters")
    identity = payload["type"]
    if type(identity) is not str:
        raise ValidationError("An external spec names its type with a dotted path")
    params = _build_value(payload["params"])
    if type(params) is not dict or any(
        type(key) is not str for key in dict.keys(params)
    ):
        raise ValidationError(
            "An external spec holds its parameters in a string-keyed mapping"
        )
    cls = _import_symbol(identity)
    if not _mro_has(type(cls), type):
        raise ValidationError(f"{identity!r} does not name a class")
    try:
        return cls(**params)
    except TypeError as error:
        raise ValidationError(f"Cannot rebuild {identity!r}: {error}") from error


def _build_marker(tag: str, payload: Any) -> Any:
    """Rebuild one tagged value of a spec."""
    if tag == "none":
        return None
    if tag == "bool":
        if type(payload) is not bool:
            raise ValidationError("A bool spec holds a boolean")
        return payload
    if tag == "int":
        if type(payload) is not int:
            raise ValidationError("An int spec holds an integer")
        return payload
    if tag == "float":
        if type(payload) is not str:
            raise ValidationError("A float spec holds hexadecimal text")
        return _float_value(payload)
    if tag == "str":
        if type(payload) is not str:
            raise ValidationError("A str spec holds a string")
        return payload
    if tag == "bytes":
        if type(payload) is not str:
            raise ValidationError("A bytes spec holds base64 text")
        return base64.b64decode(payload)
    if tag == "list" or tag == "tuple":
        if type(payload) is not list:
            raise ValidationError(f"A {tag} spec holds a list")
        items = [_build_value(item) for item in payload]
        return items if tag == "list" else tuple(items)
    if tag == "dict":
        if type(payload) is not list:
            raise ValidationError("A dict spec holds a list of pairs")
        rebuilt: dict[Any, Any] = {}
        for pair in payload:
            if type(pair) is not list or len(pair) != 2:
                raise ValidationError("A dict spec holds a list of pairs")
            rebuilt[_build_value(pair[0])] = _build_value(pair[1])
        return rebuilt
    if tag == "array":
        return _rebuild_array(payload)
    if tag == "scalar":
        return _rebuild_scalar(payload)
    if tag == "enum":
        if type(payload) is not dict or frozenset(payload) != {"name", "type"}:
            raise ValidationError("An enum spec holds a type and a member name")
        if type(payload["type"]) is not str or type(payload["name"]) is not str:
            raise ValidationError("An enum spec holds a type and a member name")
        enum_class = _import_symbol(payload["type"])
        if not _mro_has(type(enum_class), type) or not _mro_has(enum_class, enum.Enum):
            raise ValidationError(f"{payload['type']!r} does not name an enum class")
        try:
            return enum_class[payload["name"]]
        except KeyError as error:
            raise ValidationError(
                f"{payload['type']!r} has no member {payload['name']!r}"
            ) from error
    if tag == "symbol":
        if type(payload) is not str:
            raise ValidationError("A symbol spec holds a dotted path")
        return _import_symbol(payload)
    if tag == "component":
        return _build_component(payload)
    if tag == "external":
        return _build_external(payload)
    if type(payload) is not str:
        raise ValidationError("An opaque spec holds the name of its type")
    raise ValidationError(
        f"{payload!r} cannot be rebuilt from a spec, because its value is opaque"
    )


def _build_value(value: Any) -> Any:
    """Rebuild one tagged value of a spec."""
    if type(value) is dict and len(value) == 1:
        tag = next(iter(dict.keys(value)))
        if type(tag) is str and tag in _VALUE_TAGS:
            return _build_marker(tag, value[tag])
    raise ValidationError("A spec value is a mapping with one tag, such as {'int': 1}")


def _call_arguments(
    cls: type, params: dict[str, Any]
) -> tuple[list[Any], dict[str, Any], dict[str, Any]]:
    """Return the call arguments one decoded parameter mapping describes."""
    signature = _init_signature(cls)
    if signature is None:
        raise ValidationError(f"{_type_name(cls)} has no signature to build from")
    parameters = _recordable_parameters(signature)
    names = {parameter.name for parameter in parameters}
    unknown = sorted(set(params) - names)
    if unknown:
        raise ValidationError(
            f"{_type_name(cls)} does not take the parameter {unknown[0]!r}"
        )
    entries: dict[str, tuple[bool, Any]] = {}
    for parameter in parameters:
        name = parameter.name
        if name in params:
            entries[name] = (False, _build_value(params[name]))
            continue
        if parameter.default is not inspect.Parameter.empty:
            entries[name] = (True, parameter.default)
            continue
        if parameter.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            raise ValidationError(f"{_type_name(cls)} needs the parameter {name!r}")
        entries[name] = (True, None)
    return _constructor_call(cls, parameters, entries)


def _build_component(spec: Any) -> Any:
    """Rebuild one component and the components its arguments inline."""
    if not _component_spec(spec):
        raise ValidationError("A component spec holds a type and its parameters")
    cls = _import_symbol(spec["type"])
    if not _mro_has(type(cls), type) or not _mro_has(cls, _component_type()):
        raise ValidationError(f"{spec['type']!r} does not name a component class")
    args, kwargs, gaps = _call_arguments(cls, spec["params"])
    try:
        result = cls(*args, **kwargs)
    except TypeError as error:
        raise ValidationError(f"Cannot build {spec['type']!r}: {error}") from error
    _mark_omitted(result, gaps)
    return result


def build_from_spec(spec: Any) -> Component:
    """Build a component and its children from an exported spec.

    Parameters
    ----------
    spec : dict
        Spec in the shape ``{"type": "module.QualName", "params": {name: value}}``
        as `Configuration.to_spec` returns it.

    Returns
    -------
    Component
        The component at the root position, with its children built and passed
        as the arguments of its construction.

    Raises
    ------
    ValidationError
        If the spec is not a component spec, the type is not a component, a
        class cannot be imported, the parameters do not fit the class, or a value
        is opaque or cannot be rebuilt.
    """
    return _build_component(spec)

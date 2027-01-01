"""Inference of the component tree from the attributes of a component.

The tree is read without running component code.  A type is examined through
``type()`` and its real method resolution order, matched by identity, and when
the inference reads the instance dictionary or a slot value it uses only the
built-in descriptors that Python stores in the class namespace.  A type that
declares its own ``__dict__`` descriptor is not read; a type that declares its
own ``__getattribute__`` is reported, and its storage is still read through
those descriptors.  Properties, ``__getattr__``, methods, ``__repr__``, and a
container protocol that a type defines itself are never called.

A child is a component held in an instance attribute, or inside a built-in
``list``, ``tuple``, or ``dict``.  Those containers may mix components with
plain values; only the components become children.  The parent of a child is the
component that owns the attribute, not the container it sits in, so every parent
position names a placed component.  The arguments a component records for its
construction under the reserved name of the base are not an attribute, so a
child passed to a constructor is placed through the attribute that stores it.

A component held in a container the tree does not place, a component held under
a dictionary key that is not a plain string or integer, a component held under an
attribute name that is not a Python identifier, a component placed at two
positions, a component that contains itself, and a container that contains itself
together with a component are errors.  Patterns that hide children, such as
``__slots__``, a custom ``__dict__`` descriptor, a component held directly in
the instance dictionary of a wrapper object, a class attribute that holds a
component, a property, and a write hook that a subclass overrides, are warnings.

A container the tree does not place is inspected only through the storage it
declares statically: its instance dictionary, its slot values, and, for a type
that derives from a built-in container, the built-in storage read through that
base type.  A type counts as a container when its MRO holds a built-in
container, a ``collections.abc`` container, or a definition of ``__iter__``,
``__getitem__``, ``__len__``, ``__contains__``, or ``__reversed__``.  An element
reachable only through a user-defined ``__iter__``, ``__getitem__``, or
``__len__`` is not inspected, so a component held there is not reported; the
docstring of `build_tree` states the same limit.

Every order the inference produces follows the canonical position order, never
the insertion order of a dictionary.  Diagnostics at one position are ordered by
a key built from class and attribute names, and a diagnostic names types instead
of calling ``repr`` on a user object.
"""

from __future__ import annotations

import collections.abc
import types
from collections import deque
from collections.abc import Iterable, Iterator, Mapping
from types import MappingProxyType
from typing import Any, Final, cast

import numpy as np

# The diagnostics module reads component positions, so it is imported as a
# module: importing its names here would see it half initialized when a caller
# imports the diagnostics module before this package.
import saealib.diagnostics as _diagnostics
from saealib._component_names import _component_name
from saealib._public_module import _publish_public_module
from saealib.component.base import _RESERVED_DESCRIPTORS, Component
from saealib.component.config import _CONSTRUCTION_KEY
from saealib.component.position import Attribute, Position
from saealib.exceptions import ConfigurationError, ValidationError

__all__ = ["ComponentTree", "build_tree"]

_DUPLICATE_PLACEMENT: Final = "duplicate_component_placement"
_COMPONENT_CYCLE: Final = "component_cycle"
_UNSUPPORTED_CONTAINER: Final = "unsupported_container"
_RESERVED_ATTRIBUTE: Final = "reserved_attribute"
_UNINFERABLE_ATTRIBUTE: Final = "uninferable_attribute"
_UNADDRESSABLE_ATTRIBUTE: Final = "unaddressable_attribute"
_RESERVED_NAMES: Final = tuple(sorted(_RESERVED_DESCRIPTORS))
_MISSING: Final = object()

_CLASS_NAMESPACE: Final = type.__dict__["__dict__"]
_CLASS_MRO: Final = type.__dict__["__mro__"]
_CLASS_QUALNAME: Final = type.__dict__["__qualname__"]
_GETSET_DESCRIPTOR: Final = types.GetSetDescriptorType
_MEMBER_DESCRIPTOR: Final = types.MemberDescriptorType
_ARRAY_DTYPE: Final = np.ndarray.__dict__["dtype"]
_ARRAY_FLAT: Final = np.ndarray.__dict__["flat"]
_ARRAY_VIEW: Final = np.ndarray.view

_OPAQUE_TYPES: Final = (
    type,
    types.ModuleType,
    types.FunctionType,
    types.MethodType,
    types.BuiltinFunctionType,
)
_TEXT_TYPES: Final = (str, bytes, bytearray, memoryview)
_BUILTIN_CONTAINERS: Final = (list, tuple, dict, set, frozenset, deque)
_CONTAINER_ABCS: Final = (
    collections.abc.Mapping,
    collections.abc.MutableMapping,
    collections.abc.Sequence,
    collections.abc.MutableSequence,
    collections.abc.Set,
    collections.abc.MutableSet,
    collections.abc.Collection,
    collections.abc.Iterable,
    collections.abc.Container,
    collections.abc.Sized,
)
_CONTAINER_PROTOCOLS: Final = (
    "__iter__",
    "__getitem__",
    "__len__",
    "__contains__",
    "__reversed__",
)
_WRITE_HOOKS: Final = ("__setattr__", "__delattr__")


def _class_namespace(cls: type) -> Mapping[str, Any]:
    """Return the namespace a class declares, without running a metaclass hook."""
    return cast("Mapping[str, Any]", _CLASS_NAMESPACE.__get__(cls))


def _mro_of(cls: type) -> tuple[type, ...]:
    """Return the real method resolution order of a type."""
    return cast("tuple[type, ...]", _CLASS_MRO.__get__(cls))


def _type_name(cls: type) -> str:
    """Return the user-facing name of a type without a metaclass hook."""
    return _component_name(cls)


def _type_qualname(cls: type) -> str:
    """Return the qualified name of a type, without running a metaclass hook."""
    return cast("str", _CLASS_QUALNAME.__get__(cls))


def _namespace_entry(namespace: Mapping[str, Any], name: str) -> Any:
    """Return the entry of an exact string key, without a lookup by hash."""
    for key, value in namespace.items():
        if type(key) is str and key == name:
            return value
    return _MISSING


def _mro_has(mro: tuple[type, ...], candidates: tuple[type, ...]) -> bool:
    """Return whether one candidate type is in the MRO, matched by identity."""
    return any(declared is candidate for declared in mro for candidate in candidates)


def _is_component(value: object) -> bool:
    """Return whether ``value`` is a component, from its real type."""
    return _mro_has(_mro_of(type(value)), (Component,))


def _is_opaque(value: object) -> bool:
    """Return whether ``value`` is a type, module, or callable the tree skips."""
    return _mro_has(_mro_of(type(value)), _OPAQUE_TYPES)


def _is_text(mro: tuple[type, ...]) -> bool:
    """Return whether a type is a string, which never holds a child."""
    return _mro_has(mro, _TEXT_TYPES)


def _is_plain_key(value: object) -> bool:
    """Return whether ``value`` is a dictionary key a position can name."""
    return type(value) is str or type(value) is int


def _descriptor_entry(cls: type, name: str) -> Any:
    """Return the first entry for ``name`` in the class namespaces of the MRO."""
    for declared_in in _mro_of(cls):
        entry = _namespace_entry(_class_namespace(declared_in), name)
        if entry is not _MISSING:
            return entry
    return _MISSING


def _has_custom_getattribute(cls: type) -> bool:
    """Return whether a type declares its own attribute lookup."""
    return any(
        _namespace_entry(_class_namespace(declared_in), "__getattribute__")
        is not _MISSING
        for declared_in in _mro_of(cls)
        if declared_in is not object
    )


def _instance_dictionary(value: object) -> tuple[dict[str, Any] | None, bool]:
    """Return the instance dictionary read through its built-in descriptor.

    The second item tells whether a descriptor the inference cannot use hides
    the dictionary, in which case nothing is read.
    """
    cls = type(value)
    entry = _descriptor_entry(cls, "__dict__")
    if entry is _MISSING:
        return None, False
    if type(entry) is not _GETSET_DESCRIPTOR:
        return None, True
    try:
        instance_dictionary = entry.__get__(value, cls)
    except AttributeError:
        return None, False
    if type(instance_dictionary) is not dict:
        return None, True
    return instance_dictionary, False


def _slot_values(value: object) -> dict[str, Any]:
    """Return the slot values of an object, read through their descriptors."""
    values: dict[str, Any] = {}
    for declared_in in _mro_of(type(value)):
        if declared_in is object:
            continue
        for name, entry in _class_namespace(declared_in).items():
            if type(entry) is not _MEMBER_DESCRIPTOR or type(name) is not str:
                continue
            if name in values:
                continue
            try:
                values[name] = entry.__get__(value, declared_in)
            except AttributeError:
                continue
    return values


def _slot_names(cls: type) -> tuple[str, ...]:
    """Return the names of the slots a type declares, from their descriptors."""
    names: set[str] = set()
    for declared_in in _mro_of(cls):
        if declared_in is object:
            continue
        for name, entry in _class_namespace(declared_in).items():
            if type(entry) is _MEMBER_DESCRIPTOR and type(name) is str:
                names.add(name)
    return tuple(sorted(names))


def _is_container_type(cls: type) -> bool:
    """Return whether a type is a container the tree does not place."""
    mro = _mro_of(cls)
    if _mro_has(mro, _BUILTIN_CONTAINERS) or _mro_has(mro, (np.ndarray,)):
        return True
    if _mro_has(mro, _CONTAINER_ABCS):
        return True
    for declared_in in mro:
        if declared_in is object:
            continue
        for key in _class_namespace(declared_in):
            if type(key) is not str:
                continue
            if any(key == protocol for protocol in _CONTAINER_PROTOCOLS):
                return True
    return False


def _is_property(value: object) -> bool:
    """Return whether ``value`` is a property, without touching the value."""
    return _mro_has(_mro_of(type(value)), (property,))


def _array_holds_component(value: object, seen: set[int]) -> bool:
    """Return whether an array holds a component in one of its object fields.

    The dtype and the field values are read through the base type, so a
    subclass property is not called, and a structured dtype reports the fields
    that hold Python objects, not only a plain object dtype.
    """
    dtype = _ARRAY_DTYPE.__get__(value, np.ndarray)
    if not dtype.hasobject:
        return False
    base = _ARRAY_VIEW(cast("np.ndarray", value), type=np.ndarray)
    return _dtype_holds_component(base, seen)


def _dtype_holds_component(array: np.ndarray, seen: set[int]) -> bool:
    """Return whether the object fields of one dtype hold a component."""
    dtype = _ARRAY_DTYPE.__get__(array, np.ndarray)
    if dtype.kind == "O":
        return any(
            _holds_component(item, seen)
            for item in _ARRAY_FLAT.__get__(array, np.ndarray)
        )
    fields = dtype.fields
    if fields is None:
        return False
    for name in dtype.names or ():
        field = array[name]
        if not _mro_has(_mro_of(type(field)), (np.ndarray,)):
            if _holds_component(field, seen):
                return True
            continue
        if not _ARRAY_DTYPE.__get__(field, np.ndarray).hasobject:
            continue
        if _dtype_holds_component(field, seen):
            return True
    return False


def _builtin_storage(value: object) -> Iterator[Any]:
    """Iterate the storage of a built-in container through its base type."""
    value_type = type(value)
    if value_type is dict or _mro_has(_mro_of(value_type), (dict,)):
        return iter(dict.values(cast("dict[Any, Any]", value)))
    if value_type is list or _mro_has(_mro_of(value_type), (list,)):
        return iter(list.__iter__(cast("list[Any]", value)))
    if value_type is tuple or _mro_has(_mro_of(value_type), (tuple,)):
        return iter(tuple.__iter__(cast("tuple[Any, ...]", value)))
    if value_type is set or _mro_has(_mro_of(value_type), (set,)):
        return iter(set.__iter__(cast("set[Any]", value)))
    if value_type is frozenset or _mro_has(_mro_of(value_type), (frozenset,)):
        return iter(frozenset.__iter__(cast("frozenset[Any]", value)))
    return iter(deque.__iter__(cast("deque[Any]", value)))


def _storage_holds_component(value: object, seen: set[int]) -> bool:
    """Return whether the static storage of a container holds a component."""
    instance_dictionary, _ = _instance_dictionary(value)
    if instance_dictionary is not None and any(
        _holds_component(item, seen) for item in instance_dictionary.values()
    ):
        return True
    return any(_holds_component(item, seen) for item in _slot_values(value).values())


def _holds_component(value: object, seen: set[int]) -> bool:
    """Return whether ``value`` is or contains a component, without running code.

    Built-in containers, object arrays, and the static storage of other
    containers are searched all the way down.  A plain object is not entered, so
    a component it wraps does not make the value itself hold a component.
    """
    if _is_component(value):
        return True
    if _is_opaque(value):
        return False
    key = id(value)
    if key in seen:
        return False
    seen.add(key)
    value_type = type(value)
    mro = _mro_of(value_type)
    if _is_text(mro):
        return False
    if value_type is dict or _mro_has(mro, (dict,)):
        return any(
            _holds_component(name, seen) or _holds_component(item, seen)
            for name, item in dict.items(cast("dict[Any, Any]", value))
        )
    if _mro_has(mro, _BUILTIN_CONTAINERS):
        if any(_holds_component(item, seen) for item in _builtin_storage(value)):
            return True
        return _storage_holds_component(value, seen)
    if _mro_has(mro, (np.ndarray,)):
        return _array_holds_component(value, seen)
    if _mro_has(mro, (np.void,)):
        return _array_holds_component(np.asarray(value), seen)
    if _is_container_type(value_type):
        return _storage_holds_component(value, seen)
    return False


def _value_holds_component(value: object) -> bool:
    """Return whether a value is or contains a component, entering plain objects.

    This is the wider question the walk asks of a value it cannot place at all,
    such as the value of an attribute whose name is not a Python identifier.
    """
    if _holds_component(value, set()):
        return True
    if _is_component(value) or _is_opaque(value):
        return False
    if _is_text(_mro_of(type(value))):
        return False
    return _storage_holds_component(value, set())


def _wrapper_holds_component(value: object) -> bool:
    """Return whether a component sits directly in the instance dictionary."""
    instance_dictionary, _ = _instance_dictionary(value)
    if instance_dictionary is None:
        return False
    return any(_is_component(item) for item in instance_dictionary.values())


def _component_attributes(value: Component) -> tuple[dict[str, Any] | None, str | None]:
    """Return the readable attributes of a component and the reason it has none."""
    instance_dictionary, hidden = _instance_dictionary(value)
    if hidden:
        return None, (
            f"{_type_name(type(value))} defines its own __dict__ descriptor, so the "
            "tree does not read its attributes"
        )
    return instance_dictionary, None


def _qualified_class_name(component: Component) -> str:
    """Return the qualified class name of a component, with its module."""
    component_type = type(component)
    module = _namespace_entry(_class_namespace(component_type), "__module__")
    if type(module) is not str:
        module = ""
    return f"{module}.{_type_qualname(component_type)}"


def _name_label(name: object) -> str:
    """Render an attribute name without calling a user representation."""
    if type(name) is str:
        return repr(name)
    return f"of type {_type_name(type(name))}"


def _type_labels(names: Iterable[str]) -> str:
    """Render type names with their counts, in a stable order."""
    counts: dict[str, int] = {}
    for name in names:
        counts[name] = counts.get(name, 0) + 1
    return ", ".join(
        name if count == 1 else f"{name} ({count})"
        for name, count in sorted(counts.items())
    )


class _Inference:
    """One walk of the component tree that starts at a component."""

    def __init__(self, root: Component, at: Position = Position.root()) -> None:
        self._root = root
        self._at = at
        self._placements: list[tuple[Position, Position | None, Component]] = []
        self._position_by_identity: dict[int, Position] = {}
        self._path: dict[int, Position] = {}
        self._errors: list[tuple[tuple[Any, ...], _diagnostics.Diagnostic]] = []
        self._warnings: list[tuple[tuple[Any, ...], _diagnostics.Diagnostic]] = []

    def build(self) -> ComponentTree:
        """Walk the tree and return it, or raise the errors the walk found."""
        self._walk(self._root, self._at, None)
        if self._errors:
            self._errors.sort(key=lambda item: item[0])
            raise _tree_error([diagnostic for _, diagnostic in self._errors])
        self._warnings.sort(key=lambda item: item[0])
        return ComponentTree(
            self._root,
            self._placements,
            [diagnostic for _, diagnostic in self._warnings],
        )

    def _walk(
        self, component: Component, position: Position, owner: Position | None
    ) -> None:
        self._position_by_identity[id(component)] = position
        self._placements.append((position, owner, component))
        self._path[id(component)] = position
        component_type = type(component)
        slots = _slot_names(component_type)
        attributes, reason = _component_attributes(component)
        self._check_class(component, position, slots, attributes, reason)
        children: list[tuple[Position, Component]] = []
        if attributes is not None:
            addressable: list[tuple[str, Any]] = []
            unaddressable: list[tuple[Any, Any]] = []
            for name, value in attributes.items():
                if type(name) is str and name == _CONSTRUCTION_KEY:
                    continue
                if type(name) is str and name.isidentifier():
                    addressable.append((name, value))
                else:
                    unaddressable.append((name, value))
            for name, value in sorted(addressable, key=lambda item: item[0]):
                self._collect(
                    value,
                    position.child_attribute(name),
                    position,
                    children,
                    set(),
                )
            self._check_unaddressable(unaddressable, position)
        children.sort(key=lambda child: child[0])
        for child_position, child in children:
            self._place(child, child_position, position)
        del self._path[id(component)]

    def _check_unaddressable(
        self, attributes: list[tuple[Any, Any]], position: Position
    ) -> None:
        """Report a component held under a name that no position can name."""
        for name, value in attributes:
            if _value_holds_component(value):
                self._error(
                    position,
                    _UNADDRESSABLE_ATTRIBUTE,
                    f"an attribute name ({_name_label(name)}) is not a Python "
                    "identifier, so no position can name the component it holds",
                    (6, _name_label(name), _type_name(type(value))),
                )

    def _place(self, component: Component, position: Position, owner: Position) -> None:
        """Place a child at ``position``, or report why the walk cannot."""
        inside = _type_name(type(component))
        ancestor = self._path.get(id(component))
        if ancestor is not None:
            self._error(
                position,
                _COMPONENT_CYCLE,
                f"{inside} contains itself through its children",
                (7, inside),
                related=(ancestor,),
            )
            return
        placed = self._position_by_identity.get(id(component))
        if placed is not None:
            self._error(
                position,
                _DUPLICATE_PLACEMENT,
                f"{inside} is already placed in this tree",
                (7, inside),
                related=(placed,),
            )
            return
        self._walk(component, position, owner)

    def _collect(
        self,
        value: object,
        position: Position,
        owner: Position,
        children: list[tuple[Position, Component]],
        path: set[int],
    ) -> None:
        """Collect the components ``value`` holds, or report the placement."""
        if _is_component(value):
            children.append((position, cast(Component, value)))
            return
        if _is_opaque(value):
            return
        value_type = type(value)
        mro = _mro_of(value_type)
        if _is_text(mro):
            return
        if value_type is dict:
            self._collect_mapping(
                cast("dict[Any, Any]", value), position, owner, children, path
            )
            return
        if value_type is list or value_type is tuple:
            if not self._enter_container(value, position, path):
                return
            for index, item in enumerate(cast("Any", value)):
                self._collect(item, position.child_index(index), owner, children, path)
            path.discard(id(value))
            return
        if _mro_has(mro, (np.ndarray,)):
            if _array_holds_component(value, set()):
                self._error(
                    position,
                    _UNSUPPORTED_CONTAINER,
                    f"a component is held in {_type_name(value_type)}, which the "
                    "tree cannot place; hold children in a list, tuple, or dict",
                    (5, _type_name(value_type)),
                )
            return
        if _mro_has(mro, (set, frozenset, deque)):
            if _holds_component(value, set()):
                self._error(
                    position,
                    _UNSUPPORTED_CONTAINER,
                    f"a component is held in {_type_name(value_type)}, which the "
                    "tree cannot place; hold children in a list, tuple, or dict",
                    (5, _type_name(value_type)),
                )
            return
        if _mro_has(mro, _BUILTIN_CONTAINERS):
            if _holds_component(value, set()):
                self._error(
                    position,
                    _UNSUPPORTED_CONTAINER,
                    f"a component is held in {_type_name(value_type)}, which derives "
                    "from a built-in container the tree cannot place; hold "
                    "children in a list, tuple, or dict",
                    (5, _type_name(value_type)),
                )
            return
        if _is_container_type(value_type):
            if _storage_holds_component(value, set()):
                self._error(
                    position,
                    _UNSUPPORTED_CONTAINER,
                    f"a component is held in {_type_name(value_type)}, a container "
                    "the tree cannot place; hold children in a list, tuple, or "
                    "dict",
                    (5, _type_name(value_type)),
                )
            return
        if _wrapper_holds_component(value):
            self._warn(
                position,
                f"{_type_name(value_type)} holds a component directly in its "
                "instance dictionary, and the tree does not enter a wrapper "
                "object; hold the child in an attribute of the component instead",
                (5, _type_name(value_type)),
            )

    def _collect_mapping(
        self,
        value: dict[Any, Any],
        position: Position,
        owner: Position,
        children: list[tuple[Position, Component]],
        path: set[int],
    ) -> None:
        """Collect the components of a dictionary, keyed by plain strings or ints."""
        if not self._enter_container(value, position, path):
            return
        unsupported: list[str] = []
        for name, item in value.items():
            if _is_plain_key(name):
                self._collect(item, position.child_key(name), owner, children, path)
            elif _holds_component(name, set()) or _holds_component(item, set()):
                unsupported.append(_type_name(type(name)))
        if unsupported:
            labels = _type_labels(unsupported)
            self._error(
                position,
                _UNSUPPORTED_CONTAINER,
                f"a component is held under a dictionary key that is not a plain "
                f"string or integer (key type: {labels}), so the tree cannot "
                "place it",
                (5, labels),
            )
        path.discard(id(value))

    def _enter_container(
        self, value: object, position: Position, path: set[int]
    ) -> bool:
        """Return whether the walk may enter a container at ``position``."""
        if id(value) in path:
            if _holds_component(value, set()):
                self._error(
                    position,
                    _UNSUPPORTED_CONTAINER,
                    f"{_type_name(type(value))} contains itself and a component, so "
                    "the component has no finite position; break the cycle",
                    (5, _type_name(type(value))),
                )
            return False
        path.add(id(value))
        return True

    def _check_class(
        self,
        component: Component,
        position: Position,
        slots: tuple[str, ...],
        attributes: dict[str, Any] | None,
        reason: str | None,
    ) -> None:
        """Report a reserved name and the patterns that hide children."""
        component_type = type(component)
        present = attributes or {}
        self._check_reserved(component_type, position)
        declared_in_classes = [
            declared_in
            for declared_in in _mro_of(component_type)
            if declared_in is not Component and declared_in is not object
        ]
        if _has_custom_getattribute(component_type):
            self._warn(
                position,
                f"{_type_name(component_type)} defines __getattribute__, so the tree "
                "reads only the descriptors a class declares",
                (1, ""),
            )
        for declared_in in declared_in_classes:
            for name, declared in _class_namespace(declared_in).items():
                if type(name) is not str:
                    continue
                if _is_component(declared):
                    self._warn(
                        position,
                        f"{_type_name(declared_in)}.{name} holds a component as a "
                        "class attribute, so the tree does not place it",
                        (2, f"{_type_name(declared_in)}.{name}"),
                    )
        reported: set[str] = set()
        for declared_in in declared_in_classes:
            for name, declared in _class_namespace(declared_in).items():
                if type(name) is not str or name in reported:
                    continue
                if name in present:
                    continue
                if _is_property(declared):
                    reported.add(name)
                    self._warn(
                        position,
                        f"{_type_name(declared_in)}.{name} is a property, so the tree "
                        "does not read it; a component it would return is not "
                        "placed",
                        (3, f"{_type_name(declared_in)}.{name}"),
                    )
        for declared_in in declared_in_classes:
            for name in _WRITE_HOOKS:
                if (
                    _namespace_entry(_class_namespace(declared_in), name)
                    is not _MISSING
                ):
                    self._warn(
                        position,
                        f"{_type_name(declared_in)}.{name} overrides the base class, "
                        "so the tree reads only the descriptors a class declares",
                        (4, f"{_type_name(declared_in)}.{name}"),
                    )
        if slots:
            self._warn(
                position,
                f"__slots__ declares {', '.join(slots)}, and the tree does not "
                "read slot attributes",
                (5, ",".join(slots)),
            )
        if attributes is None and reason is not None:
            self._warn(position, reason, (0, ""))
        elif attributes is None and not slots:
            self._warn(
                position,
                f"{_qualified_class_name(component)} has no instance dictionary, "
                "so the tree cannot see its attributes",
                (0, ""),
            )

    def _check_reserved(self, component_type: type, position: Position) -> None:
        """Re-check every class of the MRO for a declaration of a reserved name."""
        for declared_in in _mro_of(component_type):
            if declared_in is Component:
                continue
            declared = _class_namespace(declared_in)
            annotations = _namespace_entry(declared, "__annotations__")
            for name in _RESERVED_NAMES:
                annotated = type(annotations) is dict and any(
                    type(key) is str and key == name for key in annotations
                )
                declared_here = any(
                    type(key) is str and key == name for key in declared
                )
                if not declared_here and not annotated:
                    continue
                if declared_in is component_type:
                    message = (
                        f"{_type_name(component_type)} declares the reserved "
                        f"attribute {name!r}"
                    )
                else:
                    message = (
                        f"{_type_name(component_type)} takes the reserved attribute "
                        f"{name!r} from {_type_name(declared_in)}"
                    )
                self._error(
                    position,
                    _RESERVED_ATTRIBUTE,
                    message + "; a run binds it, so a component cannot define it",
                    (0, f"{_type_name(declared_in)}.{name}"),
                )

    def _error(
        self,
        position: Position,
        code: str,
        message: str,
        key: tuple[Any, ...],
        related: tuple[Position, ...] = (),
    ) -> None:
        self._errors.append(
            (
                (position, key),
                _diagnostics.Diagnostic(
                    severity=_diagnostics.Severity.ERROR,
                    code=code,
                    message=message,
                    path=position,
                    related=related,
                ),
            )
        )

    def _warn(self, position: Position, message: str, key: tuple[Any, ...]) -> None:
        self._warnings.append(
            (
                (position, key),
                _diagnostics.Diagnostic(
                    severity=_diagnostics.Severity.WARNING,
                    code=_UNINFERABLE_ATTRIBUTE,
                    message=message,
                    path=position,
                ),
            )
        )


def _nearest_placed_ancestor(
    position: Position,
    placed: set[Position],
    root_position: Position = Position.root(),
) -> Position:
    """Return the longest placed position that is a strict prefix of ``position``."""
    for length in range(len(position) - 1, len(root_position.parts) - 1, -1):
        candidate = Position(*position.parts[:length])
        if candidate in placed:
            return candidate
    return root_position


def _tree_error(errors: list[_diagnostics.Diagnostic]) -> ConfigurationError:
    """Build the one error the walk raises for every error it found."""
    count = len(errors)
    label = "error" if count == 1 else "errors"
    lines = "\n".join(f"  - {diagnostic}" for diagnostic in errors)
    return ConfigurationError(
        f"The component tree cannot be inferred ({count} {label}):\n{lines}",
        code=errors[0].code,
        diagnostics=tuple(errors),
    )


class ComponentTree(Mapping[Position, Component]):
    """The tree inferred from a component and the components it holds.

    The tree is an immutable mapping from the position of every placed
    component to the component, iterated in canonical position order.  Each
    placement names the owner position of its component, which is the position
    of the component that holds it, so the parent of a child inside a container
    is the component that owns the attribute.  Its attributes and internal
    tables cannot be assigned, deleted, or changed after construction.

    Parameters
    ----------
    root : Component
        Component the tree is rooted at; it is placed at the root position.
    placements : iterable of tuple
        One ``(position, owner, component)`` triple per placed component, with
        ``owner`` set to ``None`` for the root.
    diagnostics : iterable of Diagnostic, optional
        Findings to report, ordered by position.

    Raises
    ------
    ValidationError
        If the placements disagree with each other or with ``root``.

    Attributes
    ----------
    root : Component
        Component the tree was built from.
    diagnostics : tuple of Diagnostic
        Warnings the inference reported, in canonical position order.
    """

    __slots__ = (
        "_children",
        "_components",
        "_order",
        "_parents",
        "_position_by_identity",
        "diagnostics",
        "root",
        "root_position",
    )
    root: Component
    root_position: Position
    diagnostics: tuple[_diagnostics.Diagnostic, ...]
    _children: Mapping[Position, tuple[Position, ...]]
    _components: Mapping[Position, Component]
    _order: tuple[Position, ...]
    _parents: Mapping[Position, Position | None]
    _position_by_identity: Mapping[int, Position]

    def __init__(
        self,
        root: Component,
        placements: Iterable[tuple[Position, Position | None, Component]],
        diagnostics: Iterable[_diagnostics.Diagnostic] = (),
    ) -> None:
        collected = tuple(diagnostics)
        for diagnostic in collected:
            if type(diagnostic.path) is not Position:
                raise ValidationError(
                    "A component tree reports diagnostics at positions"
                )
        listed = list(placements)
        for position, owner, component in listed:
            if type(position) is not Position:
                raise ValidationError("A component tree places positions")
            if owner is not None and type(owner) is not Position:
                raise ValidationError("A component tree places positions")
            if not _is_component(component):
                raise ValidationError("A component tree places components")
        ordered = sorted(listed, key=lambda placement: placement[0])
        object.__setattr__(self, "root", root)
        root_placements = [
            position
            for position, owner, component in ordered
            if owner is None and component is root
        ]
        object.__setattr__(
            self,
            "root_position",
            root_placements[0] if len(root_placements) == 1 else Position.root(),
        )
        object.__setattr__(
            self,
            "diagnostics",
            tuple(
                sorted(
                    collected,
                    key=lambda diagnostic: cast(Position, diagnostic.path),
                )
            ),
        )
        order = tuple(position for position, _, _ in ordered)
        components = {position: component for position, _, component in ordered}
        parents = {position: owner for position, owner, _ in ordered}
        position_by_identity = {
            id(component): position for position, _, component in ordered
        }
        object.__setattr__(self, "_order", order)
        object.__setattr__(self, "_components", components)
        object.__setattr__(self, "_parents", parents)
        object.__setattr__(self, "_position_by_identity", position_by_identity)
        self._validate(ordered)
        children: dict[Position, list[Position]] = {position: [] for position in order}
        for position in order:
            owner = parents[position]
            if owner is not None:
                children[owner].append(position)
        object.__setattr__(self, "_components", MappingProxyType(components))
        object.__setattr__(self, "_parents", MappingProxyType(parents))
        object.__setattr__(
            self,
            "_position_by_identity",
            MappingProxyType(position_by_identity),
        )
        object.__setattr__(
            self,
            "_children",
            MappingProxyType(
                {
                    position: tuple(position_children)
                    for position, position_children in children.items()
                }
            ),
        )

    def __setattr__(self, name: str, value: Any) -> None:
        del value
        raise AttributeError(f"read-only component tree; cannot set {name!r}")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"read-only component tree; cannot delete {name!r}")

    def __reduce__(self) -> tuple[Any, ...]:
        placements = [
            (position, self._parents[position], self._components[position])
            for position in self._order
        ]
        return (type(self), (self.root, placements, self.diagnostics))

    def _validate(
        self, ordered: list[tuple[Position, Position | None, Component]]
    ) -> None:
        """Refuse placements that do not form one tree rooted at ``root``."""
        if not _is_component(self.root):
            raise ValidationError("A component tree is rooted at a component")
        if len(self._components) != len(ordered):
            raise ValidationError("A component tree places each position once")
        if len(self._position_by_identity) != len(ordered):
            raise ValidationError("A component tree places each component once")
        root_position = self.root_position
        if self._components.get(root_position) is not self.root:
            raise ValidationError(
                "A component tree places its root at the root position"
            )
        placed = set(self._components)
        for position, owner, _ in ordered:
            if position == root_position:
                if owner is not None:
                    raise ValidationError("The root of a component tree has no owner")
                continue
            if owner is None or owner not in placed:
                raise ValidationError(
                    f"{position} must name the placed component that owns it"
                )
            nearest = _nearest_placed_ancestor(position, placed, root_position)
            if owner != nearest:
                raise ValidationError(
                    f"{position} must be owned by its nearest placed ancestor {nearest}"
                )
            remainder = position.parts[len(owner.parts) :]
            if type(remainder[0]) is not Attribute:
                raise ValidationError(
                    f"{position} must place an attribute below its owner {owner}"
                )
            if any(type(segment) is Attribute for segment in remainder[1:]):
                raise ValidationError(
                    f"{position} must reach its owner through one attribute and "
                    "container items"
                )

    def __getitem__(self, position: Position) -> Component:
        return self._components[position]

    def __iter__(self) -> Iterator[Position]:
        return iter(self._order)

    def __len__(self) -> int:
        return len(self._order)

    def position_of(self, component: Component) -> Position:
        """Return the position of ``component``, matched by identity.

        Parameters
        ----------
        component : Component
            Component to look up; it need not be hashable, and its equality is
            never used.

        Returns
        -------
        Position
            Position the component holds in this tree.

        Raises
        ------
        KeyError
            If the component is not placed in this tree.
        """
        position = self._position_by_identity.get(id(component))
        if position is None or self._components[position] is not component:
            raise KeyError(
                f"{_type_name(type(component))} is not placed in this component tree"
            )
        return position

    def parent_of(self, position: Position) -> Position | None:
        """Return the position of the component that owns ``position``.

        Parameters
        ----------
        position : Position
            Position placed in this tree.

        Returns
        -------
        Position or None
            Owner position, or ``None`` for the root.

        Raises
        ------
        KeyError
            If the position is not placed in this tree.
        """
        self._require(position)
        return self._parents[position]

    def children_of(self, position: Position) -> tuple[Position, ...]:
        """Return the positions the component at ``position`` owns.

        Parameters
        ----------
        position : Position
            Position placed in this tree.

        Returns
        -------
        tuple of Position
            Owned positions, ordered by their position segments; a child held
            inside a container is owned by the component, not by the container.

        Raises
        ------
        KeyError
            If the position is not placed in this tree.
        """
        self._require(position)
        return tuple(self._children[position])

    def describe(self) -> list[dict[str, str | None]]:
        """Return one plain row per component in canonical position order.

        Returns
        -------
        list of dict
            Rows with the keys ``position``, ``class``, and ``parent``; the
            class is the qualified name with its module, and the parent is the
            owner position, ``None`` for the root.
        """
        rows: list[dict[str, str | None]] = []
        for position in self._order:
            owner = self._parents[position]
            rows.append(
                {
                    "position": str(position),
                    "class": _qualified_class_name(self._components[position]),
                    "parent": None if owner is None else str(owner),
                }
            )
        return rows

    def _require(self, position: Position) -> None:
        if position not in self._components:
            raise KeyError(f"{position} is not a position in this component tree")


def build_tree(root: Component, *, at: Position = Position.root()) -> ComponentTree:
    """Infer the component tree rooted at ``root``.

    The walk reads the instance dictionary of each component, and the slot names
    a class declares, through the built-in descriptors, so no component code
    runs; slot values are read only to inspect a container the tree cannot
    place.  A component whose type declares its own ``__dict__`` descriptor is
    not read.  Problems are collected over the whole tree before the walk
    raises.

    Parameters
    ----------
    root : Component
        Component at the root of the tree.
    at : Position, optional
        Position the root component is placed at; the empty root position by
        default.

    Returns
    -------
    ComponentTree
        The tree, with the warnings the inference reported.

    Raises
    ------
    ValidationError
        If ``root`` is not a component.
    ConfigurationError
        If the tree holds a placement the inference cannot represent; the
        error carries every error diagnostic and the code of the first.
    """
    if not _is_component(root):
        raise ValidationError("A component tree is built from a component")
    if type(at) is not Position:
        raise ValidationError("A component tree root position must be a Position")
    return _Inference(root, at).build()


_publish_public_module("saealib.core", [ComponentTree])

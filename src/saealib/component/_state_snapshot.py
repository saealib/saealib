"""State snapshots at the ask, tell, propose and apply_results boundaries."""

from __future__ import annotations

import array as _array_module
import contextlib
import contextvars
import copy
import types
import warnings
from collections import deque
from collections.abc import Generator
from typing import Any

import numpy as np

from saealib.exceptions import ConfigurationError

_MISSING = object()
_BOUNDARY_METHODS = frozenset({"ask", "tell", "propose", "apply_results"})
_IMMUTABLE = (
    type(None),
    bool,
    int,
    float,
    complex,
    str,
    bytes,
    types.FunctionType,
    types.BuiltinFunctionType,
    types.MethodType,
    type,
    types.ModuleType,
)
_IMMUTABLE_TYPES = frozenset(_IMMUTABLE)


def _atomic(value: Any) -> bool:
    return value is None or type(value) in _IMMUTABLE_TYPES


def _immutable_tuple(value: tuple[Any, ...]) -> bool:
    for item in value:
        if item is None or type(item) in _IMMUTABLE_TYPES:
            continue
        if type(item) is tuple and _immutable_tuple(item):
            continue
        return False
    return True


_SKIP_MODULE_ROOTS = (
    "saealib",
    "threading",
    "_thread",
    "numpy",
    "builtins",
    "copy",
    "types",
    "weakref",
    "abc",
    "io",
    "_io",
    "deap",
    "pymoo",
    "sklearn",
    "torch",
    "scipy",
    "joblib",
)
_RESTORED_MODULE_ROOTS = ("saealib.population",)
_EXCLUDED_ESTIMATOR_ROOTS = ("deap", "pymoo", "sklearn", "torch", "scipy", "joblib")
_COPY_SAFE_MODULE_ROOTS = (
    "saealib",
    "numpy",
    "builtins",
    "types",
    "collections",
    "enum",
    "pathlib",
    "re",
    "functools",
    "weakref",
    "abc",
    "datetime",
    "decimal",
    "fractions",
    "uuid",
    "math",
    "statistics",
    "json",
    "io",
    "_io",
    *_EXCLUDED_ESTIMATOR_ROOTS,
)


def _module_in(module: str, roots: tuple[str, ...]) -> bool:
    return any(module == root or module.startswith(root + ".") for root in roots)


def _is_immutable(value: Any) -> bool:
    return isinstance(value, _IMMUTABLE)


def _module_of(value: Any) -> str:
    return getattr(type(value), "__module__", "") or ""


def _is_skipped_module(module: str) -> bool:
    if _module_in(module, _RESTORED_MODULE_ROOTS):
        return False
    return _module_in(module, _SKIP_MODULE_ROOTS)


class _Member:
    __slots__ = ("component", "kind", "name", "orig", "present", "slot")

    def __init__(
        self,
        component: Any,
        name: str,
        present: bool,
        orig: Any,
        *,
        slot: bool,
        kind: str,
    ) -> None:
        self.component = component
        self.kind = kind
        self.name = name
        self.present = present
        self.orig = orig
        self.slot = slot


def _list_copy(value: Any) -> list[Any]:
    return list.copy(value)


def _dict_items(value: Any) -> list[tuple[Any, Any]]:
    return list(dict.copy(value).items())


def _set_copy(value: Any) -> set[Any]:
    return set.copy(value)


def _deque_items(value: Any) -> list[Any]:
    return list(deque.copy(value))


class _Node:
    __slots__ = (
        "backup",
        "initialized",
        "kind",
        "members",
        "obj",
        "owners",
        "plain",
        "properties",
        "root_name",
    )

    def __init__(self, obj: Any, kind: str) -> None:
        self.obj = obj
        self.kind = kind
        self.initialized = False
        self.backup: Any = None
        self.members: list[_Member] = []
        self.owners: set[int] = set()
        self.plain = False
        self.properties: dict[str, Any] = {}
        self.root_name: str | None = None

    def self_changed(self) -> bool:
        obj = self.obj
        kind = self.kind
        if kind == "array":
            current = obj
            backup = self.backup
            if current.shape != backup.shape or current.dtype != backup.dtype:
                return True
            if current.dtype.hasobject or backup.dtype.hasobject:
                return any(
                    not _same_slot(a, b)
                    for a, b in zip(current.flat, backup.flat, strict=True)
                )
            return not bool(np.array_equal(current, backup))
        if kind == "list":
            current = _list_copy(obj)
            backup = self.backup
            if len(current) != len(backup):
                return True
            if self.plain:
                return current != backup
            return any(
                not _same_slot(a, b) for a, b in zip(current, backup, strict=True)
            )
        if kind == "dict":
            try:
                current = _dict_items(obj)
            except Exception:
                return True
            backup = self.backup
            if len(current) != len(backup):
                return True
            try:
                current_map = dict(current)
                backup_map = dict(backup)
            except Exception:
                return current != backup
            if list(current_map.keys()) != list(backup_map.keys()):
                return True
            return any(
                not _same_slot(current_map[key], backup_map[key]) for key in backup_map
            )
        if kind == "set":
            try:
                return _set_copy(obj) != self.backup
            except Exception:
                return True
        if kind == "bytearray":
            return bytes(obj) != self.backup
        if kind == "array_module":
            try:
                return obj.tobytes() != self.backup
            except Exception:
                return True
        if kind == "deque":
            current = _deque_items(obj)
            if len(current) != len(self.backup):
                return True
            return any(
                not _same_slot(a, b) for a, b in zip(current, self.backup, strict=True)
            )
        if kind == "property":
            for key, old in self.properties.items():
                try:
                    current = getattr(obj, key)
                except Exception:
                    return True
                if not _same_slot(current, old):
                    return True
            return False
        if kind == "object":
            if any(_member_changed(member) for member in self.members):
                return True
            dictionary = getattr(obj, "__dict__", None)
            if dictionary is not None:
                try:
                    current_keys = set(vars(obj))
                except Exception:
                    return True
                known = {member.name for member in self.members if not member.slot}
                if current_keys != known:
                    return True
            return False
        if kind == "generator":
            try:
                return not _same_state(obj.bit_generator.state, self.backup)
            except Exception:
                return True
        if kind == "random_state":
            try:
                return not _same_state(obj.get_state(), self.backup)
            except Exception:
                return True
        return False

    def touch(self) -> bool:
        return self.self_changed()

    def restore(self) -> None:
        if not self.self_changed():
            return
        obj = self.obj
        kind = self.kind
        if kind == "array":
            if getattr(obj.flags, "writeable", False):
                obj[...] = self.backup
            return
        if kind == "list":
            try:
                obj[:] = self.backup
            except Exception:
                try:
                    obj.clear()
                    obj.extend(self.backup)
                except Exception:
                    pass
            return
        if kind == "dict":
            try:
                obj.clear()
                obj.update(self.backup)
            except Exception:
                pass
            return
        if kind == "set":
            try:
                obj.clear()
                obj.update(self.backup)
            except Exception:
                pass
            return
        if kind == "bytearray":
            obj[:] = self.backup
            return
        if kind == "array_module":
            with contextlib.suppress(Exception):
                del obj[:]
                obj.frombytes(self.backup)
            return
        if kind == "deque":
            try:
                obj.clear()
                obj.extend(self.backup)
            except Exception:
                pass
            return
        if kind == "property":
            for key, old in self.properties.items():
                with contextlib.suppress(Exception):
                    setattr(obj, key, old)
            return
        if kind == "generator":
            with contextlib.suppress(Exception):
                obj.bit_generator.state = self.backup
            return
        if kind == "random_state":
            with contextlib.suppress(Exception):
                obj.set_state(self.backup)
            return
        if kind == "object":
            extra_dict: set[str] = set()
            if hasattr(obj, "__dict__"):
                try:
                    extra_dict = set(vars(obj)) - {
                        m.name for m in self.members if not m.slot
                    }
                except Exception:
                    extra_dict = set()
            for name in sorted(extra_dict):
                with contextlib.suppress(Exception):
                    vars(obj).pop(name, None)
            for member in reversed(self.members):
                if _member_changed(member):
                    _write_member(member, member.orig)


def _same_value(left: Any, right: Any) -> bool:
    if left is right:
        return True
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        if not (
            isinstance(left, np.ndarray)
            and isinstance(right, np.ndarray)
            and left.shape == right.shape
            and left.dtype == right.dtype
        ):
            return False
        if left.dtype.hasobject or right.dtype.hasobject:
            return all(
                _same_value(a, b) for a, b in zip(left.flat, right.flat, strict=True)
            )
        try:
            return bool(np.array_equal(left, right, equal_nan=True))
        except Exception:
            return False
    if _is_immutable(left) and _is_immutable(right):
        try:
            result = left == right
            if isinstance(result, np.ndarray):
                return bool(result.all())
            return bool(result)
        except Exception:
            return False
    return False


def _same_state(left: Any, right: Any) -> bool:
    if left is right:
        return True
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        return _same_value(left, right)
    if _is_immutable(left) and _is_immutable(right):
        return _same_value(left, right)
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return list(left.keys()) == list(right.keys()) and all(
            _same_state(left[key], right[key]) for key in left
        )
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(
            _same_state(a, b) for a, b in zip(left, right, strict=True)
        )
    if isinstance(left, (set, frozenset)):
        return left == right
    return False


def _same_slot(left: Any, right: Any) -> bool:
    if left is right:
        return True
    if _is_immutable(left) and _is_immutable(right):
        return _same_value(left, right)
    if isinstance(left, np.ndarray) and isinstance(right, np.ndarray):
        return _same_value(left, right)
    if type(left) is tuple and type(right) is tuple:
        return len(left) == len(right) and all(
            _same_slot(a, b) for a, b in zip(left, right, strict=True)
        )
    if type(left) in (list, dict, set) and type(left) is type(right):
        return _same_value(left, right)
    return False


def _slot_names(cls: type) -> tuple[str, ...]:
    names: list[str] = []
    for base in cls.__mro__:
        slots = base.__dict__.get("__slots__", ())
        if isinstance(slots, str):
            slots = (slots,)
        for name in slots:
            if name in ("__dict__", "__weakref__"):
                continue
            if name.startswith("__") and not name.endswith("__"):
                name = f"_{base.__name__.lstrip('_')}{name}"
            if name not in names:
                names.append(name)
    return tuple(names)


def _read_member(member: _Member) -> Any:
    if member.slot:
        return getattr(member.component, member.name)
    return vars(member.component)[member.name]


def _member_changed(member: _Member) -> bool:
    obj = member.component
    if member.slot:
        try:
            current = getattr(obj, member.name)
            present = True
        except AttributeError:
            present = False
            current = _MISSING
    else:
        dictionary = vars(obj)
        present = member.name in dictionary
        current = dictionary.get(member.name, _MISSING)
    if present != member.present:
        return True
    if not present:
        return False
    return not _same_slot(current, member.orig)


def _write_member(member: _Member, value: Any) -> None:
    obj = member.component
    if member.slot:
        try:
            object.__setattr__(obj, member.name, value)
        except Exception:
            with contextlib.suppress(Exception):
                setattr(obj, member.name, value)
    else:
        try:
            vars(obj)[member.name] = value
        except Exception:
            with contextlib.suppress(Exception):
                setattr(obj, member.name, value)


def _array_copy(value: np.ndarray) -> np.ndarray:
    """Return an independent base ndarray copy without calling a subclass hook."""
    copied = np.array(value, copy=True)
    return np.asarray(copied)


def _excluded_item_token(item: Any, depth: int = 0) -> Any:
    item_type = type(item)
    if item is None:
        return (None, None)
    if item_type in (float, complex):
        return (item_type, repr(item))
    if item_type in _IMMUTABLE_TYPES:
        if item_type in (
            type,
            types.ModuleType,
            types.FunctionType,
            types.BuiltinFunctionType,
            types.MethodType,
        ):
            return (item_type, id(item))
        return (item_type, item)
    if isinstance(item, np.ndarray):
        try:
            shape = item.shape
            dtype = item.dtype.str
        except Exception:
            return ("array", id(item))
        return ("array", id(item), shape, dtype)
    if isinstance(item, (list, tuple, dict, set, frozenset, deque)):
        try:
            length = len(item)
        except Exception:
            length = -1
        if depth < 1 and 0 <= length <= 16:
            if isinstance(item, dict):
                content: Any = tuple(
                    sorted(
                        (
                            (
                                _excluded_item_token(key, depth + 1),
                                _excluded_item_token(value, depth + 1),
                            )
                            for key, value in item.items()
                        ),
                        key=repr,
                    )
                )
            elif isinstance(item, (set, frozenset)):
                content = tuple(
                    sorted(
                        (_excluded_item_token(value, depth + 1) for value in item),
                        key=repr,
                    )
                )
            else:
                content = tuple(
                    _excluded_item_token(value, depth + 1) for value in item
                )
            return ("container", item_type, id(item), length, content)
        return ("container", item_type, id(item), length)
    return ("object", id(item))


def _excluded_state(value: Any) -> Any:
    tokens: list[tuple[Any, Any]] = []
    try:
        dictionary = vars(value)
    except Exception:
        dictionary = None
    if isinstance(dictionary, dict):
        for key in sorted(dictionary, key=str):
            try:
                tokens.append((key, _excluded_item_token(dictionary[key])))
            except Exception:
                continue
    try:
        slots = _slot_names(type(value))
    except Exception:
        slots = ()
    for name in slots:
        if isinstance(dictionary, dict) and name in dictionary:
            continue
        try:
            tokens.append((name, _excluded_item_token(getattr(value, name))))
        except Exception:
            continue
    if not tokens:
        tokens.append(("", _excluded_item_token(value)))
    return tuple(tokens)


class _SkippedState:
    __slots__ = ("module", "name", "owner", "state", "value")

    def __init__(self, owner: Any, name: str, module: str, value: Any) -> None:
        self.owner = owner
        self.name = name
        self.module = module
        self.value = value
        self.state = _excluded_state(value)


class _Snapshot:
    __slots__ = (
        "components",
        "keys",
        "members",
        "node_by_id",
        "nodes",
        "owners",
        "reuse",
        "roots",
        "skipped",
        "visited",
    )

    def __init__(self, reuse: _Snapshot | None = None) -> None:
        self.components: set[int] = set()
        self.owners: dict[int, Any] = {}
        self.keys: dict[int, set[str]] = {}
        self.members: dict[int, list[_Member]] = {}
        self.nodes: list[_Node] = []
        self.node_by_id: dict[int, _Node] = {}
        self.reuse = reuse
        self.roots: set[int] = set()
        self.skipped: list[_SkippedState] = []
        self.visited: set[int] = set()

    def _add_node(self, obj: Any, kind: str, owner: int) -> _Node:
        node = self.node_by_id.get(id(obj))
        if node is None:
            held = None
            if self.reuse is not None and kind != "component":
                candidate = self.reuse.node_by_id.get(id(obj))
                if (
                    candidate is not None
                    and candidate.kind == kind
                    and candidate.obj is obj
                    and not candidate.touch()
                ):
                    held = candidate
            if held is not None:
                node = held
                self.node_by_id[id(obj)] = node
                self.nodes.append(node)
            else:
                node = _Node(obj, kind)
                self.node_by_id[id(obj)] = node
                self.nodes.append(node)
        node.owners.add(owner)
        return node

    def _visit_value(
        self,
        value: Any,
        owner: int,
        seen: set[int] | None = None,
        label: tuple[Any, str] | None = None,
    ) -> None:
        from saealib.component.base import Component

        if value is None or _is_immutable(value) or isinstance(value, BaseException):
            return
        if isinstance(value, Component):
            self._visit_component(value)
            node = self.node_by_id.get(id(value))
            if node is not None:
                node.owners.add(owner)
            return
        if isinstance(value, np.ndarray):
            if not value.flags.writeable:
                if value.dtype.hasobject and id(value) not in self.visited:
                    self.visited.add(id(value))
                    for item in list(value.flat):
                        self._visit_value(item, owner, seen, label)
                return
            node = self._add_node(value, "array", owner)
            marker = id(value)
            if marker not in self.visited:
                self.visited.add(marker)
                if not node.initialized:
                    node.initialized = True
                    node.backup = _array_copy(value)
                if value.dtype.hasobject:
                    for item in list(value.flat):
                        self._visit_value(item, owner, seen, label)
            return
        if isinstance(value, list):
            node = self._add_node(value, "list", owner)
            marker = id(value)
            if marker not in self.visited:
                self.visited.add(marker)
                items = _list_copy(value)
                if not node.initialized:
                    node.initialized = True
                    node.backup = items
                    node.plain = True
                immutable = _IMMUTABLE_TYPES
                for item in items:
                    if item is None or type(item) in immutable:
                        continue
                    if type(item) is tuple:
                        leaf = True
                        for part in item:
                            if part is None or type(part) in immutable:
                                continue
                            if type(part) is tuple and _immutable_tuple(part):
                                continue
                            leaf = False
                            break
                        if leaf:
                            continue
                    node.plain = False
                    self._visit_value(item, owner, seen, label)
            return
        if isinstance(value, dict):
            node = self._add_node(value, "dict", owner)
            marker = id(value)
            if marker not in self.visited:
                self.visited.add(marker)
                items = _dict_items(value)
                if not node.initialized:
                    node.initialized = True
                    node.backup = items
                for key, item in items:
                    if not _atomic(key) and not (
                        type(key) is tuple and _immutable_tuple(key)
                    ):
                        self._visit_value(key, owner, seen, label)
                    if not _atomic(item) and not (
                        type(item) is tuple and _immutable_tuple(item)
                    ):
                        self._visit_value(item, owner, seen, label)
            return
        if isinstance(value, set):
            node = self._add_node(value, "set", owner)
            marker = id(value)
            if marker not in self.visited:
                self.visited.add(marker)
                items = _set_copy(value)
                if not node.initialized:
                    node.initialized = True
                    node.backup = items
                for item in items:
                    if _atomic(item):
                        continue
                    if type(item) is tuple and _immutable_tuple(item):
                        continue
                    self._visit_value(item, owner, seen, label)
            return
        if isinstance(value, (tuple, frozenset)):
            if type(value) is tuple and _immutable_tuple(value):
                return
            for item in value:
                if _atomic(item):
                    continue
                if type(item) is tuple and _immutable_tuple(item):
                    continue
                self._visit_value(item, owner, seen, label)
            return
        if isinstance(value, bytearray):
            node = self._add_node(value, "bytearray", owner)
            if not node.initialized:
                node.initialized = True
                node.backup = bytes(value)
            return
        if isinstance(value, _array_module.array):
            node = self._add_node(value, "array_module", owner)
            if not node.initialized:
                node.initialized = True
                node.backup = value.tobytes()
            return
        if isinstance(value, deque):
            node = self._add_node(value, "deque", owner)
            marker = id(value)
            if marker not in self.visited:
                self.visited.add(marker)
                items = _deque_items(value)
                if not node.initialized:
                    node.initialized = True
                    node.backup = items
                for item in items:
                    if _atomic(item):
                        continue
                    if type(item) is tuple and _immutable_tuple(item):
                        continue
                    self._visit_value(item, owner, seen, label)
            return
        if isinstance(value, np.random.Generator):
            node = self._add_node(value, "generator", owner)
            if not node.initialized:
                node.initialized = True
                node.backup = copy.deepcopy(value.bit_generator.state)
            return
        if (
            type(value).__module__.startswith("numpy.random")
            and hasattr(value, "get_state")
            and hasattr(value, "set_state")
        ):
            node = self._add_node(value, "random_state", owner)
            if not node.initialized:
                node.initialized = True
                node.backup = copy.deepcopy(value.get_state())
            return
        module = _module_of(value)
        if _is_skipped_module(module) and not isinstance(value, types.SimpleNamespace):
            if label is not None and _module_in(module, _EXCLUDED_ESTIMATOR_ROOTS):
                self.skipped.append(_SkippedState(label[0], label[1], module, value))
            # Properties and descriptor objects with get/set may still hold
            # mutable captured values (for example a cached descriptor).
            if hasattr(type(value), "__get__") and hasattr(type(value), "__set__"):
                node = self._add_node(value, "property", owner)
                for key in ("_value", "value", "cache", "_cache"):
                    if hasattr(value, key):
                        try:
                            old = getattr(value, key)
                        except Exception:
                            continue
                        node.properties.setdefault(key, old)
                        self._visit_value(old, owner, seen, label)
            return
        dictionary = getattr(value, "__dict__", None)
        slots = _slot_names(type(value))
        if dictionary is not None or slots:
            node = self._add_node(value, "object", owner)
            marker = id(value)
            if marker not in self.visited:
                self.visited.add(marker)
                if not node.initialized:
                    node.initialized = True
                    for name in sorted(slots):
                        try:
                            current = getattr(value, name)
                            present = True
                        except AttributeError:
                            present = False
                            current = _MISSING
                        node.members.append(
                            _Member(
                                value,
                                name,
                                present,
                                current,
                                slot=True,
                                kind="object",
                            )
                        )
                    if dictionary is not None:
                        try:
                            keys = list(vars(value))
                        except Exception:
                            keys = []
                        for name in keys:
                            if name == "__saealib_construction__":
                                continue
                            if any(m.name == name and m.slot for m in node.members):
                                continue
                            current = vars(value).get(name, _MISSING)
                            node.members.append(
                                _Member(
                                    value,
                                    name,
                                    current is not _MISSING,
                                    current,
                                    slot=False,
                                    kind="object",
                                )
                            )
                for member in node.members:
                    if not member.present:
                        continue
                    item = member.orig
                    if _atomic(item):
                        continue
                    if type(item) is tuple and _immutable_tuple(item):
                        continue
                    self._visit_value(item, owner, seen, label)
            return
        return

    def _visit_component(self, component: Any) -> None:
        marker = id(component)
        if marker in self.components:
            return
        self.components.add(marker)
        self.owners[marker] = component
        slots = _slot_names(type(component))
        members: list[_Member] = []
        dictionary = vars(component)
        names = set(dictionary) - {"__saealib_construction__"}
        slot_names = set(slots)
        if slot_names:
            for name in sorted(slot_names):
                try:
                    present = True
                    current = getattr(component, name)
                except AttributeError:
                    present = False
                    current = _MISSING
                member = _Member(
                    component, name, present, current, slot=True, kind="component"
                )
                members.append(member)
                if present:
                    self._visit_value(current, marker, label=(component, name))
        for name in sorted(names - slot_names):
            current = dictionary.get(name, _MISSING)
            member = _Member(
                component,
                name,
                current is not _MISSING,
                current,
                slot=False,
                kind="component",
            )
            members.append(member)
            if current is not _MISSING:
                self._visit_value(current, marker, label=(component, name))
        self.members[marker] = members
        self.keys[marker] = set(dictionary)
        node = self._add_node(component, "component", marker)
        node.members = members

    def _component_changed(self, marker: int) -> bool:
        members = self.members.get(marker, ())
        if any(_member_changed(member) for member in members):
            return True
        component = self.owners.get(marker)
        if component is None:
            return False
        if hasattr(component, "__dict__"):
            current = set(vars(component)) - {"__saealib_construction__"}
            original = self.keys.get(marker, set()) - {"__saealib_construction__"}
            if current != original:
                return True
        seen: set[int] = set()
        for member in members:
            if not member.present:
                continue
            if self._value_changed(member.orig, seen):
                return True
        return False

    def _value_changed(self, value: Any, seen: set[int]) -> bool:
        marker = id(value)
        if marker in seen:
            return False
        seen.add(marker)
        node = self.node_by_id.get(marker)
        if node is not None:
            if node.touch():
                return True
            if node.kind == "object":
                for member in node.members:
                    if member.present and self._value_changed(member.orig, seen):
                        return True
            return False
        if isinstance(value, (tuple, frozenset)):
            return any(self._value_changed(item, seen) for item in value)
        return False

    def _changed_member_names(self, marker: int) -> list[str]:
        names: list[str] = []
        for member in self.members.get(marker, ()):
            if _member_changed(member):
                names.append(member.name)
                continue
            if member.present:
                seen: set[int] = set()
                if self._value_changed(member.orig, seen):
                    names.append(member.name)
        return names

    def skipped_notices(self) -> tuple[str, ...]:
        seen: set[tuple[int, str]] = set()
        notices: list[str] = []
        for skipped in self.skipped:
            key = (id(skipped.owner), skipped.name)
            if key in seen:
                continue
            if _excluded_state(skipped.value) == skipped.state:
                continue
            seen.add(key)
            notices.append(
                f"{type(skipped.owner).__name__}.{skipped.name} ({skipped.module})"
            )
        return tuple(notices)

    def changed_names(self) -> tuple[str, ...]:
        names: list[str] = []
        target_markers = self.roots or set(self.components)
        for marker in self.keys:
            if marker not in target_markers:
                continue
            component = self.owners.get(marker)
            if component is not None:
                current = set(vars(component)) - {"__saealib_construction__"}
                original = self.keys.get(marker, set()) - {"__saealib_construction__"}
                names.extend(sorted(current - original))
                names.extend(sorted(original - current))
            names.extend(self._changed_member_names(marker))
        return tuple(dict.fromkeys(names))

    def changed_components(self) -> set[int]:
        changed: set[int] = set()
        for marker in self.components:
            if self._component_changed(marker):
                changed.add(marker)
        for node in self.nodes:
            if node.kind == "component":
                continue
            if node.touch():
                changed.update(node.owners)
        return changed

    def changed(self) -> bool:
        if any(self._component_changed(marker) for marker in self.components):
            return True
        return any(node.touch() for node in self.nodes if node.kind != "component")

    def restore(self, only: set[int] | None = None) -> None:
        allowed = None if only is None else set(only)
        # Restore captured object state in place, preserving original identity.
        for node in reversed(self.nodes):
            if node.kind == "component":
                continue
            if allowed is not None:
                allowed_found = False
                for marker in node.owners:
                    if marker in allowed:
                        allowed_found = True
                        break
                    ancestors = self._ancestor_owners(marker)
                    if ancestors & allowed:
                        allowed_found = True
                        break
                if not allowed_found:
                    continue
            node.restore()
        for marker in list(self.keys):
            if allowed is not None and marker not in allowed:
                continue
            component = self.owners.get(marker)
            if component is None:
                continue
            dictionary = vars(component)
            keys = self.keys.get(marker, set())
            for name in list(dictionary):
                if name not in keys and name != "__saealib_construction__":
                    dictionary.pop(name, None)
            for member in reversed(self.members.get(marker, ())):
                if member.slot:
                    if _member_changed(member):
                        if not member.present:
                            with contextlib.suppress(Exception):
                                object.__delattr__(component, member.name)
                        else:
                            _write_member(member, member.orig)
                else:
                    if not member.present:
                        dictionary.pop(member.name, None)
                    elif dictionary.get(
                        member.name, _MISSING
                    ) is not member.orig or _member_changed(member):
                        dictionary[member.name] = member.orig

    def _ancestor_owners(self, marker: int) -> set[int]:
        node = self.node_by_id.get(marker)
        if node is None:
            return set()
        return set(node.owners)


def _build_snapshot(
    components: list[Any], *, roots: bool = True, reuse: _Snapshot | None = None
) -> _Snapshot:
    snapshot = _Snapshot(reuse)
    for component in components:
        if roots:
            snapshot.roots.add(id(component))
        snapshot._visit_component(component)
    return snapshot


def snapshot_component(component: Any) -> _Snapshot:
    """Return a snapshot of one component's own ordinary attributes."""
    return _build_snapshot([component])


def _probe_copy(
    value: Any, owner: Any, name: str, seen: set[int] | None = None
) -> None:
    from saealib.component.base import Component

    if isinstance(value, (Component, *_IMMUTABLE, BaseException)):
        return
    if seen is None:
        seen = set()
    marker = id(value)
    if marker in seen:
        return
    if isinstance(value, (list, tuple, set, frozenset, deque)):
        seen.add(marker)
        for item in value:
            _probe_copy(item, owner, name, seen)
        return
    if isinstance(value, dict):
        seen.add(marker)
        for key, item in value.items():
            _probe_copy(key, owner, name, seen)
            _probe_copy(item, owner, name, seen)
        return
    if isinstance(value, types.SimpleNamespace):
        seen.add(marker)
        for item in vars(value).values():
            _probe_copy(item, owner, name, seen)
        return
    module = getattr(type(value), "__module__", "") or ""
    if _module_in(module, _COPY_SAFE_MODULE_ROOTS):
        return
    try:
        copied = copy.deepcopy(value)
    except Exception as error:
        raise ConfigurationError(
            f"{type(owner).__name__}.{name} cannot be copied for the "
            f"state snapshot: {type(error).__name__}: {error}",
            code="uncopyable_attribute",
        ) from error
    if copied is value and not (
        getattr(value, "__dict__", None) is not None or _slot_names(type(value))
    ):
        raise ConfigurationError(
            f"{type(owner).__name__}.{name} cannot be copied for the "
            "state snapshot: its copy shares the same opaque object",
            code="uncopyable_attribute",
        )
    seen.add(marker)


def _validate_copyable(
    snapshot: _Snapshot,
    changed: set[int] | None = None,
    *,
    only_names: bool = False,
) -> None:
    changed = snapshot.changed_components() if changed is None else changed
    seen: set[int] = set()
    for marker, component in snapshot.owners.items():
        if marker not in changed:
            continue
        names: set[str] | None = None
        if only_names:
            names = set(snapshot._changed_member_names(marker))
            names.update(
                name
                for name in (set(vars(component)) - {"__saealib_construction__"})
                if name not in snapshot.keys.get(marker, set())
            )
            if not names:
                continue
        members_by_name = {
            member.name: member for member in snapshot.members.get(marker, ())
        }
        live_names = list(members_by_name)
        if hasattr(component, "__dict__"):
            for name in vars(component):
                if name != "__saealib_construction__" and name not in members_by_name:
                    live_names.append(name)
        for name in _slot_names(type(component)):
            if name not in members_by_name and name not in live_names:
                try:
                    getattr(component, name)
                except Exception:
                    continue
                live_names.append(name)
        for name in live_names:
            if names is not None and name not in names:
                continue
            member = members_by_name.get(name)
            if member is not None:
                if not member.present and name not in vars(component):
                    continue
                try:
                    value = _read_member(member)
                except Exception:
                    if not member.present:
                        continue
                    value = member.orig
            else:
                try:
                    value = vars(component)[name]
                except Exception:
                    try:
                        value = getattr(component, name)
                    except Exception:
                        continue
            _probe_copy(value, component, name, seen)


_SCOPES: contextvars.ContextVar[tuple[_Snapshot, ...]] = contextvars.ContextVar(
    "saealib_state_snapshots", default=()
)
_FAILED_WARNINGS: contextvars.ContextVar[dict[int, BaseException] | None] = (
    contextvars.ContextVar("saealib_failed_state_warnings", default=None)
)


def _journal_of(component: Any) -> Any:
    try:
        from saealib.component._bindings import _binding_of

        binding = _binding_of(component)
        hooks = None if binding is None else binding.hooks
        return None if hooks is None else hooks.journal
    except Exception:
        return None


def _warn_excluded_state(notices: tuple[str, ...], error: BaseException) -> None:
    warned = _FAILED_WARNINGS.get()
    if warned is not None:
        if warned.get(id(error)) is error:
            return
        warned[id(error)] = error
    with contextlib.suppress(Warning):
        warnings.warn(
            "state held by excluded modules was not restored after a failed call: "
            + ", ".join(notices)
            + "; copy it into ordinary attributes to roll it back",
            RuntimeWarning,
            stacklevel=3,
        )


def _restore_failed_call(
    snapshot: _Snapshot, journal: Any, mark: int | None, error: BaseException
) -> None:
    changed = snapshot.changed_components()
    failure: BaseException | None = None
    try:
        if changed:
            _validate_copyable(snapshot, changed, only_names=True)
    except BaseException as raised:
        failure = raised
    snapshot.restore()
    if journal is not None and mark is not None:
        try:
            journal.restore_extras_since(mark)
        except BaseException as raised:
            if failure is None:
                failure = raised
    notices = snapshot.skipped_notices()
    if notices:
        _warn_excluded_state(notices, error)
    if failure is not None:
        raise failure


@contextlib.contextmanager
def state_snapshot(component: Any, method: str) -> Generator[None]:
    """Snapshot the component tree once at an outer boundary and restore on failure."""
    if method not in _BOUNDARY_METHODS:
        yield
        return
    scopes = _SCOPES.get()
    warning_token = _FAILED_WARNINGS.set({}) if not scopes else None
    try:
        covering = next(
            (item for item in reversed(scopes) if id(component) in item.components),
            None,
        )
        if covering is not None:
            local = _build_snapshot([component], reuse=covering)
            journal = _journal_of(component)
            mark = None if journal is None else journal.mark_extras()
            token = _SCOPES.set((*scopes, local))
            try:
                yield
            except BaseException as error:
                _restore_failed_call(local, journal, mark, error)
                raise
            finally:
                _SCOPES.reset(token)
            return
        snapshot = _build_snapshot([component])
        journal = _journal_of(component)
        if journal is not None:
            journal.record_restore(snapshot.restore)
        mark = None if journal is None else journal.mark_extras()
        token = _SCOPES.set((*scopes, snapshot))
        try:
            yield
        except BaseException as error:
            _restore_failed_call(snapshot, journal, mark, error)
            raise
        finally:
            _SCOPES.reset(token)
    finally:
        if warning_token is not None:
            _FAILED_WARNINGS.reset(warning_token)

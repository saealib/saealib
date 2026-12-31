"""State snapshots at the ask, tell, propose and apply_results boundaries."""

from __future__ import annotations

import array as _array_module
import contextlib
import contextvars
import copy
import hashlib
import types
import warnings
from collections import deque
from collections.abc import Generator
from typing import Any, Literal, cast

import numpy as np

from saealib._rng import _is_python_random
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


def _capture_members(value: Any) -> list[_Member]:
    members: list[_Member] = []
    slots = _slot_names(type(value))
    dictionary = getattr(value, "__dict__", None)
    for name in sorted(slots):
        try:
            current = getattr(value, name)
            present = True
        except AttributeError:
            present = False
            current = _MISSING
        members.append(
            _Member(
                value,
                name,
                present,
                current,
                slot=True,
                kind="object",
            )
        )
    if isinstance(dictionary, dict):
        for name in list(dictionary):
            if name == "__saealib_construction__":
                continue
            if any(member.name == name and member.slot for member in members):
                continue
            current = dictionary.get(name, _MISSING)
            members.append(
                _Member(
                    value,
                    name,
                    current is not _MISSING,
                    current,
                    slot=False,
                    kind="object",
                )
            )
    return members


def _mapping_keys(value: Any) -> set[str] | None:
    dictionary = getattr(value, "__dict__", None)
    if not isinstance(dictionary, dict):
        return None
    return {name for name in dictionary if name != "__saealib_construction__"}


def _node_members_changed(node: _Node) -> bool:
    if any(_member_changed(member) for member in node.members):
        return True
    current = _mapping_keys(node.obj)
    if current is None:
        return False
    known = {member.name for member in node.members if not member.slot}
    return current != known


def _restore_node_members(node: _Node) -> None:
    obj = node.obj
    dictionary = getattr(obj, "__dict__", None)
    if isinstance(dictionary, dict):
        known = {member.name for member in node.members if not member.slot}
        for name in list(dictionary):
            if name not in known and name != "__saealib_construction__":
                dictionary.pop(name, None)
    for member in reversed(node.members):
        if not _member_changed(member):
            continue
        if not member.present:
            if member.slot:
                with contextlib.suppress(AttributeError):
                    object.__delattr__(obj, member.name)
            elif isinstance(dictionary, dict):
                dictionary.pop(member.name, None)
            else:
                with contextlib.suppress(AttributeError):
                    object.__delattr__(obj, member.name)
        else:
            _write_member(member, member.orig)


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
                if current != backup:
                    return True
            elif any(
                not _same_slot(a, b) for a, b in zip(current, backup, strict=True)
            ):
                return True
            return _node_members_changed(self)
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
                if current != backup:
                    return True
                return _node_members_changed(self)
            if list(current_map.keys()) != list(backup_map.keys()):
                return True
            if any(
                not _same_slot(current_map[key], backup_map[key]) for key in backup_map
            ):
                return True
            return _node_members_changed(self)
        if kind == "set":
            try:
                if _set_copy(obj) != self.backup:
                    return True
            except Exception:
                return True
            return _node_members_changed(self)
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
            if any(
                not _same_slot(a, b) for a, b in zip(current, self.backup, strict=True)
            ):
                return True
            return _node_members_changed(self)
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
            return _node_members_changed(self)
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
        if kind == "python_random":
            try:
                return not _same_state(obj.getstate(), self.backup)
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
                if obj.shape != self.backup.shape:
                    obj.resize(self.backup.shape, refcheck=False)
                obj[...] = self.backup
            return
        if kind == "list":
            try:
                obj[:] = self.backup
            except Exception:
                obj.clear()
                obj.extend(self.backup)
            _restore_node_members(self)
            return
        if kind == "dict":
            obj.clear()
            for key, value in self.backup:
                obj[key] = value
            _restore_node_members(self)
            return
        if kind == "set":
            obj.clear()
            obj.update(self.backup)
            _restore_node_members(self)
            return
        if kind == "bytearray":
            obj[:] = self.backup
            return
        if kind == "array_module":
            del obj[:]
            obj.frombytes(self.backup)
            return
        if kind == "deque":
            obj.clear()
            obj.extend(self.backup)
            _restore_node_members(self)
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
        if kind == "python_random":
            obj.setstate(self.backup)
            return
        if kind == "object":
            _restore_node_members(self)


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


class _ExcludedInspector:
    """Build a comparable token and report whether all content was inspected."""

    __slots__ = ("active", "budget")

    def __init__(self, budget: int = 4096) -> None:
        self.active: set[int] = set()
        self.budget = budget

    def token(self, item: Any, depth: int = 0) -> tuple[Any, bool]:
        self.budget -= 1
        if self.budget <= 0 or depth > 32:
            return ("opaque", id(item)), False
        item_type = type(item)
        if item is None:
            return (None, None), True
        if item_type in (float, complex):
            return (item_type, repr(item)), True
        if item_type in _IMMUTABLE_TYPES:
            if item_type in (
                type,
                types.ModuleType,
                types.FunctionType,
                types.BuiltinFunctionType,
                types.MethodType,
            ):
                return (item_type, id(item)), True
            return (item_type, item), True
        if isinstance(item, np.generic):
            try:
                return (
                    (
                        "npgeneric",
                        item_type.__module__,
                        item_type.__qualname__,
                        item.tobytes(),
                    ),
                    True,
                )
            except Exception:
                return ("npgeneric", id(item)), False
        if isinstance(item, np.ndarray):
            try:
                shape = item.shape
                dtype = item.dtype.str
            except Exception:
                return ("array", id(item)), False
            if item.dtype.hasobject:
                tokens = []
                ok = True
                for value in list(item.flat):
                    token, part_ok = self.token(value, depth + 1)
                    tokens.append(token)
                    ok = ok and part_ok
                return ("array", id(item), shape, dtype, tuple(tokens)), ok
            try:
                contiguous = np.ascontiguousarray(item)
                digest = hashlib.blake2b(digest_size=16)
                digest.update(memoryview(cast(Any, contiguous)).cast("B"))
                content = digest.digest()
                return ("array", id(item), shape, dtype, content), True
            except Exception:
                return ("array", id(item), shape, dtype), False
        if isinstance(item, (list, tuple, dict, set, frozenset, deque)):
            marker = id(item)
            if marker in self.active:
                return ("cycle", marker), True
            self.active.add(marker)
            try:
                try:
                    length = len(item)
                except Exception:
                    length = -1
                if isinstance(item, dict):
                    entries = []
                    ok = True
                    for key, value in item.items():
                        key_token, key_ok = self.token(key, depth + 1)
                        value_token, value_ok = self.token(value, depth + 1)
                        entries.append((key_token, value_token))
                        ok = ok and key_ok and value_ok
                    content: Any = tuple(entries)
                elif isinstance(item, (set, frozenset)):
                    tokens = []
                    ok = True
                    for value in item:
                        value_token, value_ok = self.token(value, depth + 1)
                        tokens.append(value_token)
                        ok = ok and value_ok
                    content = tuple(sorted(tokens, key=repr))
                else:
                    tokens = []
                    ok = True
                    for value in item:
                        value_token, value_ok = self.token(value, depth + 1)
                        tokens.append(value_token)
                        ok = ok and value_ok
                    content = tuple(tokens)
                return ("container", item_type, marker, length, content), ok
            finally:
                self.active.remove(marker)
        marker = id(item)
        if marker in self.active:
            return ("cycle", marker), True
        dictionary: Any = None
        try:
            dictionary = vars(item)
        except Exception:
            dictionary = None
        try:
            slots = _slot_names(item_type)
        except Exception:
            slots = ()
        if not isinstance(dictionary, dict) and not slots:
            return (
                ("object", item_type.__module__, item_type.__qualname__, marker),
                False,
            )
        self.active.add(marker)
        try:
            entries = []
            ok = True
            seen_names: set[str] = set()
            if isinstance(dictionary, dict):
                for key in sorted(dictionary, key=str):
                    if not isinstance(key, str):
                        continue
                    seen_names.add(key)
                    try:
                        value_token, value_ok = self.token(dictionary[key], depth + 1)
                    except Exception:
                        value_token, value_ok = ("unreadable", key), False
                    entries.append((key, value_token))
                    ok = ok and value_ok
            for name in slots:
                if name in seen_names:
                    continue
                try:
                    value = getattr(item, name)
                except AttributeError:
                    continue
                try:
                    value_token, value_ok = self.token(value, depth + 1)
                except Exception:
                    value_token, value_ok = ("unreadable", name), False
                entries.append((name, value_token))
                ok = ok and value_ok
            if not entries:
                return (
                    ("object", item_type.__module__, item_type.__qualname__, marker),
                    False,
                )
            return (
                (
                    "object",
                    item_type.__module__,
                    item_type.__qualname__,
                    marker,
                    tuple(entries),
                ),
                ok,
            )
        finally:
            self.active.remove(marker)


def _excluded_state(value: Any) -> tuple[Any, bool]:
    inspector = _ExcludedInspector()
    tokens: list[tuple[Any, Any]] = []
    inspectable = True
    try:
        dictionary = vars(value)
    except Exception:
        dictionary = None
    if isinstance(dictionary, dict):
        for key in sorted(dictionary, key=str):
            try:
                token, ok = inspector.token(dictionary[key])
            except Exception:
                token, ok = ("unreadable", key), False
            tokens.append((key, token))
            inspectable = inspectable and ok
    try:
        slots = _slot_names(type(value))
    except Exception:
        slots = ()
    for name in slots:
        if isinstance(dictionary, dict) and name in dictionary:
            continue
        try:
            value_token, ok = inspector.token(getattr(value, name))
        except AttributeError:
            continue
        except Exception:
            value_token, ok = ("unreadable", name), False
        tokens.append((name, value_token))
        inspectable = inspectable and ok
    if not tokens:
        tokens.append(
            (
                "",
                (
                    "object",
                    type(value).__module__,
                    type(value).__qualname__,
                    id(value),
                ),
            )
        )
        inspectable = False
    return tuple(tokens), inspectable


class _SkippedState:
    __slots__ = ("inspectable", "module", "name", "owner", "state", "value")

    def __init__(self, owner: Any, name: str, module: str, value: Any) -> None:
        self.owner = owner
        self.name = name
        self.module = module
        self.value = value
        self.state, self.inspectable = _excluded_state(value)

    def notice(self) -> str | None:
        base = f"{type(self.owner).__name__}.{self.name} ({self.module})"
        if not self.inspectable:
            return f"{base} may have changed"
        try:
            state, inspectable = _excluded_state(self.value)
        except Exception:
            return f"{base} may have changed"
        if not inspectable:
            return f"{base} may have changed"
        if state == self.state:
            return None
        return base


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

    def _drain(self, stack: list[tuple[Any, int, tuple[Any, str] | None]]) -> None:
        from saealib.component.base import Component

        immutable = _IMMUTABLE_TYPES
        while stack:
            value, owner, label = stack.pop()
            if (
                value is None
                or _is_immutable(value)
                or isinstance(value, BaseException)
            ):
                continue
            if isinstance(value, Component):
                self._register_component(value, stack, owner)
                continue
            if isinstance(value, np.ndarray):
                if not value.flags.writeable:
                    if value.dtype.hasobject:
                        marker = id(value)
                        if marker not in self.visited:
                            self.visited.add(marker)
                            tasks = [(item, owner, label) for item in list(value.flat)]
                            stack.extend(reversed(tasks))
                    continue
                node = self._add_node(value, "array", owner)
                marker = id(value)
                if marker not in self.visited:
                    self.visited.add(marker)
                    if not node.initialized:
                        node.initialized = True
                        node.backup = _array_copy(value)
                    if value.dtype.hasobject:
                        tasks = [(item, owner, label) for item in list(value.flat)]
                        stack.extend(reversed(tasks))
                continue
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
                        if type(value) is not list:
                            node.members = _capture_members(value)
                    tasks: list[tuple[Any, int, tuple[Any, str] | None]] = []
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
                        tasks.append((item, owner, label))
                    for member in node.members:
                        if not member.present:
                            continue
                        item = member.orig
                        if _atomic(item):
                            continue
                        if type(item) is tuple and _immutable_tuple(item):
                            continue
                        tasks.append((item, owner, label))
                    stack.extend(reversed(tasks))
                continue
            if isinstance(value, dict):
                node = self._add_node(value, "dict", owner)
                marker = id(value)
                if marker not in self.visited:
                    self.visited.add(marker)
                    items = _dict_items(value)
                    if not node.initialized:
                        node.initialized = True
                        node.backup = items
                        if type(value) is not dict:
                            node.members = _capture_members(value)
                    tasks = []
                    for key, item in items:
                        if not _atomic(key) and not (
                            type(key) is tuple and _immutable_tuple(key)
                        ):
                            tasks.append((key, owner, label))
                        if not _atomic(item) and not (
                            type(item) is tuple and _immutable_tuple(item)
                        ):
                            tasks.append((item, owner, label))
                    for member in node.members:
                        if not member.present:
                            continue
                        member_value = member.orig
                        if _atomic(member_value):
                            continue
                        if type(member_value) is tuple and _immutable_tuple(
                            member_value
                        ):
                            continue
                        tasks.append((member_value, owner, label))
                    stack.extend(reversed(tasks))
                continue
            if isinstance(value, set):
                node = self._add_node(value, "set", owner)
                marker = id(value)
                if marker not in self.visited:
                    self.visited.add(marker)
                    items = _set_copy(value)
                    if not node.initialized:
                        node.initialized = True
                        node.backup = items
                        if type(value) is not set:
                            node.members = _capture_members(value)
                    tasks = []
                    for item in items:
                        if _atomic(item):
                            continue
                        if type(item) is tuple and _immutable_tuple(item):
                            continue
                        tasks.append((item, owner, label))
                    for member in node.members:
                        if not member.present:
                            continue
                        member_value = member.orig
                        if _atomic(member_value):
                            continue
                        if type(member_value) is tuple and _immutable_tuple(
                            member_value
                        ):
                            continue
                        tasks.append((member_value, owner, label))
                    stack.extend(reversed(tasks))
                continue
            if isinstance(value, (tuple, frozenset)):
                if type(value) is tuple and _immutable_tuple(value):
                    continue
                tasks = []
                for item in value:
                    if _atomic(item):
                        continue
                    if type(item) is tuple and _immutable_tuple(item):
                        continue
                    tasks.append((item, owner, label))
                stack.extend(reversed(tasks))
                continue
            if isinstance(value, bytearray):
                node = self._add_node(value, "bytearray", owner)
                if not node.initialized:
                    node.initialized = True
                    node.backup = bytes(value)
                continue
            if isinstance(value, _array_module.array):
                node = self._add_node(value, "array_module", owner)
                if not node.initialized:
                    node.initialized = True
                    node.backup = value.tobytes()
                continue
            if isinstance(value, deque):
                node = self._add_node(value, "deque", owner)
                marker = id(value)
                if marker not in self.visited:
                    self.visited.add(marker)
                    items = _deque_items(value)
                    if not node.initialized:
                        node.initialized = True
                        node.backup = items
                        if type(value) is not deque:
                            node.members = _capture_members(value)
                    tasks = []
                    for item in items:
                        if _atomic(item):
                            continue
                        if type(item) is tuple and _immutable_tuple(item):
                            continue
                        tasks.append((item, owner, label))
                    for member in node.members:
                        if not member.present:
                            continue
                        member_value = member.orig
                        if _atomic(member_value):
                            continue
                        if type(member_value) is tuple and _immutable_tuple(
                            member_value
                        ):
                            continue
                        tasks.append((member_value, owner, label))
                    stack.extend(reversed(tasks))
                continue
            if isinstance(value, np.random.Generator):
                node = self._add_node(value, "generator", owner)
                if not node.initialized:
                    node.initialized = True
                    node.backup = copy.deepcopy(value.bit_generator.state)
                continue
            if (
                type(value).__module__.startswith("numpy.random")
                and hasattr(value, "get_state")
                and hasattr(value, "set_state")
            ):
                node = self._add_node(value, "random_state", owner)
                if not node.initialized:
                    node.initialized = True
                    node.backup = copy.deepcopy(value.get_state())
                continue
            if _is_python_random(value):
                node = self._add_node(value, "python_random", owner)
                if not node.initialized:
                    node.initialized = True
                    node.backup = copy.deepcopy(value.getstate())
                continue
            module = _module_of(value)
            if _is_skipped_module(module) and not isinstance(
                value, types.SimpleNamespace
            ):
                if label is not None and _module_in(module, _EXCLUDED_ESTIMATOR_ROOTS):
                    self.skipped.append(
                        _SkippedState(label[0], label[1], module, value)
                    )
                if hasattr(type(value), "__get__") and hasattr(type(value), "__set__"):
                    node = self._add_node(value, "property", owner)
                    tasks = []
                    for key in ("_value", "value", "cache", "_cache"):
                        if hasattr(value, key):
                            try:
                                old = getattr(value, key)
                            except Exception:
                                continue
                            node.properties.setdefault(key, old)
                            tasks.append((old, owner, label))
                    stack.extend(reversed(tasks))
                continue
            dictionary = getattr(value, "__dict__", None)
            slots = _slot_names(type(value))
            if dictionary is not None or slots:
                node = self._add_node(value, "object", owner)
                marker = id(value)
                if marker not in self.visited:
                    self.visited.add(marker)
                    if not node.initialized:
                        node.initialized = True
                        node.members = _capture_members(value)
                    tasks = []
                    for member in node.members:
                        if not member.present:
                            continue
                        item = member.orig
                        if _atomic(item):
                            continue
                        if type(item) is tuple and _immutable_tuple(item):
                            continue
                        tasks.append((item, owner, label))
                    stack.extend(reversed(tasks))
                continue

    def _register_component(
        self,
        component: Any,
        stack: list[tuple[Any, int, tuple[Any, str] | None]],
        owner: int,
    ) -> None:
        marker = id(component)
        if marker not in self.components:
            self.components.add(marker)
            self.owners[marker] = component
            slots = _slot_names(type(component))
            members: list[_Member] = []
            dictionary = vars(component)
            names = set(dictionary) - {"__saealib_construction__"}
            slot_names = set(slots)
            tasks: list[tuple[Any, int, tuple[Any, str] | None]] = []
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
                    tasks.append((current, marker, (component, name)))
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
                    tasks.append((current, marker, (component, name)))
            self.members[marker] = members
            self.keys[marker] = set(dictionary)
            node = self._add_node(component, "component", marker)
            node.members = members
            stack.extend(reversed(tasks))
        node = self.node_by_id.get(marker)
        if node is not None:
            node.owners.add(owner)

    def _visit_value(
        self,
        value: Any,
        owner: int,
        seen: set[int] | None = None,
        label: tuple[Any, str] | None = None,
    ) -> None:
        del seen
        self._drain([(value, owner, label)])

    def _visit_component(self, component: Any) -> None:
        stack: list[tuple[Any, int, tuple[Any, str] | None]] = []
        self._register_component(component, stack, id(component))
        self._drain(stack)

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
        stack = [value]
        while stack:
            current = stack.pop()
            marker = id(current)
            if marker in seen:
                continue
            seen.add(marker)
            node = self.node_by_id.get(marker)
            if node is not None:
                if node.touch():
                    return True
                if node.kind == "object":
                    for member in node.members:
                        if member.present:
                            stack.append(member.orig)
                continue
            if isinstance(current, (tuple, frozenset)):
                stack.extend(current)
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
            notice = skipped.notice()
            if notice is None:
                continue
            seen.add(key)
            notices.append(notice)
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
        try:
            self._restore_nodes_and_components(allowed)
        finally:
            _record_skipped_notices(self)

    def _restore_nodes_and_components(self, allowed: set[int] | None) -> None:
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


def _has_custom_copy_hook(cls: type) -> bool:
    names = (
        "__copy__",
        "__deepcopy__",
        "__reduce__",
        "__reduce_ex__",
        "__getstate__",
        "__setstate__",
    )
    for base in cls.__mro__:
        if base is object:
            break
        if any(name in base.__dict__ for name in names):
            return True
    return False


def _probe_deepcopy(value: Any, owner: Any, name: str) -> None:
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


def _probe_copy(
    value: Any, owner: Any, name: str, seen: set[int] | None = None
) -> None:
    from saealib.component.base import Component

    if isinstance(value, (Component, *_IMMUTABLE, BaseException)):
        return
    if seen is None:
        seen = set()
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, (Component, *_IMMUTABLE, BaseException)):
            continue
        marker = id(item)
        if marker in seen:
            continue
        if isinstance(item, (list, tuple, set, frozenset, deque)):
            seen.add(marker)
            stack.extend(reversed(list(item)))
            continue
        if isinstance(item, dict):
            seen.add(marker)
            tasks = []
            for key, entry in item.items():
                tasks.append(key)
                tasks.append(entry)
            stack.extend(reversed(tasks))
            continue
        if isinstance(item, types.SimpleNamespace):
            seen.add(marker)
            stack.extend(reversed(list(vars(item).values())))
            continue
        module = getattr(type(item), "__module__", "") or ""
        if _module_in(module, _COPY_SAFE_MODULE_ROOTS):
            continue
        if _has_custom_copy_hook(type(item)):
            _probe_deepcopy(item, owner, name)
            seen.add(marker)
            continue
        dictionary = getattr(item, "__dict__", None)
        slots = _slot_names(type(item))
        if dictionary is None and not slots:
            _probe_deepcopy(item, owner, name)
            seen.add(marker)
            continue
        seen.add(marker)
        tasks = []
        if isinstance(dictionary, dict):
            for key in sorted(dictionary, key=str):
                if key == "__saealib_construction__":
                    continue
                tasks.append(dictionary[key])
        slot_names = set(slots)
        for slot in sorted(slot_names):
            if isinstance(dictionary, dict) and slot in dictionary:
                continue
            try:
                tasks.append(getattr(item, slot))
            except AttributeError:
                continue
        stack.extend(reversed(tasks))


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
_ROLLBACK_NOTICES: contextvars.ContextVar[list[str] | None] = contextvars.ContextVar(
    "saealib_rollback_state_notices", default=None
)
_WARNED_NOTICES: contextvars.ContextVar[
    dict[int, tuple[BaseException, set[str]]] | None
] = contextvars.ContextVar("saealib_warned_excluded_notices", default=None)


class _WarningChain:
    """Share warned rollback notices across nested steps and snapshots."""

    __slots__ = ("_token",)

    def __init__(self) -> None:
        self._token: Any = None

    def __enter__(self) -> None:
        if _WARNED_NOTICES.get() is None:
            self._token = _WARNED_NOTICES.set({})
        return None

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> Literal[False]:
        del exc_type, exc, traceback
        if self._token is not None:
            _WARNED_NOTICES.reset(self._token)
        return False


def _warning_chain() -> _WarningChain:
    return _WarningChain()


def _journal_of(component: Any) -> Any:
    try:
        from saealib.component._bindings import _binding_of

        binding = _binding_of(component)
        hooks = None if binding is None else binding.hooks
        return None if hooks is None else hooks.journal
    except Exception:
        return None


def _warn_excluded_state(notices: tuple[str, ...], error: BaseException | None) -> None:
    notices = tuple(dict.fromkeys(notices))
    if not notices:
        return
    if error is not None:
        chain = _WARNED_NOTICES.get()
        if chain is not None:
            entry = chain.get(id(error))
            if entry is not None and entry[0] is error:
                seen = entry[1]
            else:
                seen = set()
                chain[id(error)] = (error, seen)
            fresh = tuple(notice for notice in notices if notice not in seen)
            if not fresh:
                return
            seen.update(notices)
            notices = fresh
    with contextlib.suppress(Warning):
        warnings.warn(
            "state held by excluded modules was not restored after rollback: "
            + ", ".join(notices)
            + "; copy it into ordinary attributes to roll it back",
            RuntimeWarning,
            stacklevel=3,
        )


def _record_skipped_notices(snapshot: _Snapshot) -> None:
    notices = snapshot.skipped_notices()
    if not notices:
        return
    collector = _ROLLBACK_NOTICES.get()
    if collector is not None:
        for notice in notices:
            if notice not in collector:
                collector.append(notice)
        return
    _warn_excluded_state(notices, None)


@contextlib.contextmanager
def _rollback_warning_scope(error: BaseException | None = None) -> Generator[None]:
    if _ROLLBACK_NOTICES.get() is not None:
        yield
        return
    notices: list[str] = []
    token = _ROLLBACK_NOTICES.set(notices)
    try:
        yield
    finally:
        _ROLLBACK_NOTICES.reset(token)
        if notices:
            _warn_excluded_state(tuple(notices), error)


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
    with _rollback_warning_scope(error):
        try:
            snapshot.restore()
        except BaseException as raised:
            if failure is None:
                failure = raised
        if journal is not None and mark is not None:
            try:
                journal.restore_extras_since(mark)
            except BaseException as raised:
                if failure is None:
                    failure = raised
    if failure is not None:
        raise failure


@contextlib.contextmanager
def state_snapshot(component: Any, method: str) -> Generator[None]:
    """Snapshot the component tree once at an outer boundary and restore on failure."""
    if method not in _BOUNDARY_METHODS:
        yield
        return
    with _warning_chain():
        scopes = _SCOPES.get()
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


def _hash_chunk(digest: Any, data: bytes) -> None:
    digest.update(len(data).to_bytes(8, "little"))
    digest.update(data)


def _hash_type(digest: Any, cls: type) -> None:
    _hash_chunk(
        digest,
        f"{getattr(cls, '__module__', '')}.{getattr(cls, '__qualname__', '')}".encode(
            "utf-8", "surrogatepass"
        ),
    )


def _value_fingerprint(value: Any) -> bytes:
    from saealib.component.base import Component

    digest = hashlib.blake2b(digest_size=16)
    seen: set[int] = set()
    stack: list[tuple[str, Any]] = [("value", value)]
    while stack:
        kind, item = stack.pop()
        if kind == "chunk":
            digest.update(item)
            continue
        value_item = item
        if value_item is None:
            _hash_chunk(digest, b"none")
            continue
        if isinstance(value_item, Component):
            _hash_chunk(digest, b"component")
            _hash_type(digest, type(value_item))
            _hash_chunk(digest, str(id(value_item)).encode())
            continue
        if isinstance(value_item, np.ndarray):
            _hash_chunk(digest, b"array")
            _hash_type(digest, type(value_item))
            try:
                _hash_chunk(digest, repr(value_item.shape).encode())
                _hash_chunk(digest, value_item.dtype.str.encode())
                if value_item.dtype.hasobject:
                    tasks: list[tuple[str, Any]] = []
                    for element in value_item.flat:
                        tasks.append(("value", element))
                    stack.extend(reversed(tasks))
                elif getattr(value_item.flags, "writeable", False):
                    contiguous = np.ascontiguousarray(value_item)
                    content = hashlib.blake2b(
                        memoryview(cast(Any, contiguous)).cast("B"),
                        digest_size=16,
                    ).digest()
                    _hash_chunk(digest, content)
                else:
                    _hash_chunk(digest, b"readonly")
            except Exception:
                _hash_chunk(digest, b"unreadable")
            continue
        if isinstance(value_item, np.generic):
            _hash_chunk(digest, b"npgeneric")
            _hash_type(digest, type(value_item))
            try:
                _hash_chunk(digest, value_item.tobytes())
            except Exception:
                _hash_chunk(digest, str(id(value_item)).encode())
            continue
        value_type = type(value_item)
        if value_type in _IMMUTABLE_TYPES:
            _hash_chunk(digest, b"immutable")
            _hash_type(digest, value_type)
            if value_type in (
                type,
                types.ModuleType,
                types.FunctionType,
                types.BuiltinFunctionType,
                types.MethodType,
            ):
                _hash_chunk(digest, str(id(value_item)).encode())
            else:
                try:
                    _hash_chunk(
                        digest, repr(value_item).encode("utf-8", "surrogatepass")
                    )
                except Exception:
                    _hash_chunk(digest, str(id(value_item)).encode())
            continue
        module = getattr(value_type, "__module__", "") or ""
        if _is_skipped_module(module):
            _hash_chunk(digest, b"excluded")
            _hash_type(digest, value_type)
            _hash_chunk(digest, str(id(value_item)).encode())
            continue
        marker = id(value_item)
        if marker in seen:
            _hash_chunk(digest, b"ref")
            _hash_chunk(digest, str(marker).encode())
            continue
        seen.add(marker)
        if isinstance(value_item, (list, tuple)):
            _hash_chunk(digest, b"sequence")
            _hash_type(digest, value_type)
            _hash_chunk(digest, str(len(value_item)).encode())
            tasks = [("value", element) for element in value_item]
            if value_type not in (list, tuple):
                dictionary = getattr(value_item, "__dict__", None)
                if isinstance(dictionary, dict):
                    for key in sorted(dictionary, key=str):
                        if key == "__saealib_construction__":
                            continue
                        tasks.append(("chunk", b"attribute"))
                        tasks.append(
                            ("chunk", str(key).encode("utf-8", "surrogatepass"))
                        )
                        tasks.append(("value", dictionary[key]))
                for slot in _slot_names(value_type):
                    if isinstance(dictionary, dict) and slot in dictionary:
                        continue
                    try:
                        slot_value = getattr(value_item, slot)
                    except AttributeError:
                        continue
                    tasks.append(("chunk", b"slot"))
                    tasks.append(("chunk", slot.encode("utf-8", "surrogatepass")))
                    tasks.append(("value", slot_value))
            stack.extend(reversed(tasks))
            continue
        if isinstance(value_item, dict):
            _hash_chunk(digest, b"mapping")
            _hash_type(digest, value_type)
            _hash_chunk(digest, str(len(value_item)).encode())
            tasks = []
            for key, entry in value_item.items():
                tasks.append(("value", key))
                tasks.append(("chunk", b"value"))
                tasks.append(("value", entry))
            if value_type is not dict:
                dictionary = getattr(value_item, "__dict__", None)
                if isinstance(dictionary, dict):
                    for key in sorted(dictionary, key=str):
                        if key == "__saealib_construction__":
                            continue
                        tasks.append(("chunk", b"attribute"))
                        tasks.append(
                            ("chunk", str(key).encode("utf-8", "surrogatepass"))
                        )
                        tasks.append(("value", dictionary[key]))
                for slot in _slot_names(value_type):
                    if isinstance(dictionary, dict) and slot in dictionary:
                        continue
                    try:
                        slot_value = getattr(value_item, slot)
                    except AttributeError:
                        continue
                    tasks.append(("chunk", b"slot"))
                    tasks.append(("chunk", slot.encode("utf-8", "surrogatepass")))
                    tasks.append(("value", slot_value))
            stack.extend(reversed(tasks))
            continue
        if isinstance(value_item, (set, frozenset, deque)):
            _hash_chunk(digest, b"collection")
            _hash_type(digest, value_type)
            _hash_chunk(digest, str(len(value_item)).encode())
            elements = list(value_item)
            if isinstance(value_item, (set, frozenset)):
                elements.sort(key=repr)
            stack.extend(("value", element) for element in reversed(elements))
            continue
        dictionary = getattr(value_item, "__dict__", None)
        slots = _slot_names(value_type)
        if isinstance(dictionary, dict) or slots:
            _hash_chunk(digest, b"object")
            _hash_type(digest, value_type)
            tasks = []
            if isinstance(dictionary, dict):
                for key in sorted(dictionary, key=str):
                    if key == "__saealib_construction__":
                        continue
                    tasks.append(("chunk", b"attribute"))
                    tasks.append(("chunk", str(key).encode("utf-8", "surrogatepass")))
                    tasks.append(("value", dictionary[key]))
            for slot in sorted(slots):
                if isinstance(dictionary, dict) and slot in dictionary:
                    continue
                try:
                    slot_value = getattr(value_item, slot)
                except AttributeError:
                    continue
                tasks.append(("chunk", b"slot"))
                tasks.append(("chunk", slot.encode("utf-8", "surrogatepass")))
                tasks.append(("value", slot_value))
            stack.extend(reversed(tasks))
            continue
        _hash_chunk(digest, b"opaque")
        _hash_type(digest, value_type)
        _hash_chunk(digest, str(marker).encode())
    return digest.digest()


class _ComponentFingerprint:
    """Small baseline of one component's state for the population change notice."""

    __slots__ = ("entries",)

    def __init__(self, component: Any) -> None:
        self.entries = _component_fingerprint_entries(component)

    def changed_names(self, component: Any) -> tuple[str, ...]:
        current = _component_fingerprint_entries(component)
        changed = set(current) ^ set(self.entries)
        changed.update(
            name
            for name in current.keys() & self.entries.keys()
            if current[name] != self.entries[name]
        )
        return tuple(sorted(changed))


def _component_fingerprint_entries(component: Any) -> dict[str, bytes]:
    entries: dict[str, bytes] = {}
    slots = _slot_names(type(component))
    slot_names = set(slots)
    dictionary = getattr(component, "__dict__", None)
    if isinstance(dictionary, dict):
        for name, value in dictionary.items():
            if name == "__saealib_construction__" or name in slot_names:
                continue
            entries[str(name)] = _value_fingerprint(value)
    for name in slots:
        try:
            value = getattr(component, name)
        except AttributeError:
            continue
        entries[name] = _value_fingerprint(value)
    return entries


def snapshot_component_fingerprint(component: Any) -> _ComponentFingerprint:
    """Return a lightweight state fingerprint for change warnings."""
    return _ComponentFingerprint(component)

"""User-facing names of library components in messages.

A library component is named by the public module it belongs to and its class
name, for example ``crossover.Uniform``.  The implementation module a class is
defined in is not part of the name, and the package prefix is omitted.  A class
outside the public component modules keeps its ordinary class name, so custom
components stay recognisable.
"""

from __future__ import annotations

import contextlib
import importlib
import sys
import weakref
from typing import Any

__all__: list[str] = []

_CLASS_NAME: Any = type.__dict__["__name__"]
_CLASS_MODULE: Any = type.__dict__["__module__"]
_CLASS_QUALNAME: Any = type.__dict__["__qualname__"]

_PUBLIC_MODULES = (
    "acquisition",
    "algorithm",
    "algorithm.moead",
    "comparator",
    "comparator.constraint_rule",
    "comparator.dominator",
    "component",
    "controller",
    "crossover",
    "decomposition",
    "evaluation_planner",
    "evaluator",
    "feedback",
    "initializer",
    "mutation",
    "parent_selection",
    "problem",
    "repair",
    "strategy",
    "surrogate",
    "surrogate.accuracy_evaluator",
    "surrogate.fit_scope",
    "surrogate.manager",
    "surrogate.metric",
    "surrogate.rbf_kernel",
    "surrogate.rows",
    "surrogate.switcher",
    "surrogate.training_set",
    "survivor_selection",
    "termination",
    "transform",
)

_NAMES: dict[int, tuple[Any, str]] = {}
_MODULE_NAMES: dict[int, tuple[Any, str]] = {}


def _cached(cache: dict[int, tuple[Any, str]], obj: Any) -> str | None:
    entry = cache.get(id(obj))
    if entry is None:
        return None
    reference, value = entry
    return value if reference() is obj else None


def _store(cache: dict[int, tuple[Any, str]], obj: Any, value: str) -> None:
    key = id(obj)

    def discard(reference: Any) -> None:
        current = cache.get(key)
        if current is not None and current[0] is reference:
            cache.pop(key, None)

    with contextlib.suppress(TypeError):
        cache[key] = (weakref.ref(obj, discard), value)


def _name_of(obj: Any) -> str:
    if isinstance(obj, type):
        try:
            return str(_CLASS_NAME.__get__(obj, type))
        except Exception:
            return "Component"
    try:
        value = getattr(obj, "__name__", None)
    except Exception:
        return "Component"
    return value if isinstance(value, str) else "Component"


def _module_of(obj: Any) -> str:
    if isinstance(obj, type):
        try:
            value = _CLASS_MODULE.__get__(obj, type)
        except Exception:
            return ""
    else:
        try:
            value = getattr(obj, "__module__", None)
        except Exception:
            return ""
    return value if isinstance(value, str) else ""


def _qualname_of(obj: Any) -> str:
    if isinstance(obj, type):
        try:
            value = _CLASS_QUALNAME.__get__(obj, type)
        except Exception:
            value = _name_of(obj)
    else:
        try:
            value = getattr(obj, "__qualname__", None)
        except Exception:
            value = None
        if not isinstance(value, str):
            value = _name_of(obj)
    return value if isinstance(value, str) else _name_of(obj)


def _exports_object(namespace: Any, obj: Any) -> str | None:
    if not isinstance(namespace, dict):
        return None
    published = namespace.get("__all__")
    if not isinstance(published, (list, tuple)):
        return None
    for entry in published:
        if isinstance(entry, str) and namespace.get(entry) is obj:
            return entry
    return None


def _root_exports_object(obj: Any) -> bool:
    root = sys.modules.get("saealib")
    if root is None:
        return False
    namespace = getattr(root, "__dict__", None)
    if not isinstance(namespace, dict):
        return False
    published = namespace.get("__all__")
    if not isinstance(published, (list, tuple)):
        return False
    if _exports_object(namespace, obj) is not None:
        return True
    lazy = namespace.get("_LAZY_EXPORTS")
    if not isinstance(lazy, dict):
        return False
    for entry, source in lazy.items():
        if not isinstance(entry, str) or not isinstance(source, str):
            continue
        if entry not in published:
            continue
        source_module = sys.modules.get(source)
        if source_module is None:
            continue
        source_namespace = getattr(source_module, "__dict__", None)
        if isinstance(source_namespace, dict) and source_namespace.get(entry) is obj:
            return True
    return False


def _core_module() -> tuple[Any | None, bool]:
    core = sys.modules.get("saealib.core")
    if core is not None:
        namespace = getattr(core, "__dict__", None)
        if isinstance(namespace, dict) and isinstance(
            namespace.get("__all__"), (list, tuple)
        ):
            return core, True
    root = sys.modules.get("saealib")
    namespace = getattr(root, "__dict__", None)
    if not isinstance(namespace, dict) or not isinstance(
        namespace.get("__all__"), (list, tuple)
    ):
        return None, False
    return importlib.import_module("saealib.core"), True


def _public_module_name(obj: Any) -> str | None:
    cached = _cached(_MODULE_NAMES, obj)
    if cached is not None:
        return cached
    if not _module_of(obj).startswith("saealib"):
        return None
    if _root_exports_object(obj):
        result = "saealib"
    else:
        core, core_ready = _core_module()
        if (
            core is not None
            and _exports_object(getattr(core, "__dict__", None), obj) is not None
        ):
            result = "saealib.core"
        elif not core_ready:
            return None
        else:
            candidates: list[tuple[int, str]] = []
            for name, module in list(sys.modules.items()):
                if module is None or not name.startswith("saealib."):
                    continue
                parts = name.split(".")
                if any(part.startswith("_") for part in parts[1:]):
                    continue
                if _exports_object(getattr(module, "__dict__", None), obj) is not None:
                    candidates.append((len(parts), name))
            if not candidates:
                return None
            candidates.sort()
            result = candidates[0][1]
    _store(_MODULE_NAMES, obj, result)
    return result


def _public_object_path(obj: Any) -> str | None:
    module = _public_module_name(obj)
    if module is None:
        return None
    qualname = _qualname_of(obj)
    return f"{module}.{qualname}" if qualname else module


def _object_path(obj: Any) -> str:
    """Return the public path of a class or function, or its defined path."""
    public = _public_object_path(obj)
    if public is not None:
        return public
    module = _module_of(obj)
    qualname = _qualname_of(obj)
    return f"{module}.{qualname}" if module else qualname


def _class_path(cls: type) -> str:
    """Return the public path of a class, or its defining module and qualname."""
    return _object_path(cls)


def _published_path(cls: type) -> str | None:
    module = _public_module_name(cls)
    if module is None or not module.startswith("saealib."):
        return None
    relative = module.removeprefix("saealib.")
    if relative not in _PUBLIC_MODULES:
        return None
    return f"{relative}.{_qualname_of(cls)}"


def _component_name(value: object) -> str:
    """Return the public component path of a class or instance.

    ``value`` may be a class or an instance.  A class exported by a public
    component module is shown as its module path and public name, such as
    ``crossover.Uniform`` or ``surrogate.rbf_kernel.Gaussian``.  Any other
    class, including a custom component, keeps its own class name.
    """
    cls = value if isinstance(value, type) else type(value)
    cached = _cached(_NAMES, cls)
    if cached is not None:
        return cached
    name = _name_of(cls)
    path = _published_path(cls)
    result = path if path is not None else name
    if path is not None:
        _store(_NAMES, cls, result)
    return result

"""User-facing names of library components in messages.

A library component is named by the public module it belongs to and its class
name, for example ``crossover.Uniform``.  The implementation module a class is
defined in is not part of the name, and the package prefix is omitted.  A class
outside the public component modules keeps its ordinary class name, so custom
components stay recognisable.
"""

from __future__ import annotations

import contextlib
import sys
import weakref
from typing import Any

__all__: list[str] = []

_CLASS_NAME: Any = type.__dict__["__name__"]

_PUBLIC_MODULES = (
    "acquisition",
    "algorithm",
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

_NAMES: weakref.WeakKeyDictionary[type, str] = weakref.WeakKeyDictionary()


def _plain_name(cls: type) -> str:
    try:
        return str(_CLASS_NAME.__get__(cls, type))
    except Exception:
        return "Component"


def _published_path(cls: type) -> str | None:
    for relative in _PUBLIC_MODULES:
        module = sys.modules.get(f"saealib.{relative}")
        if module is None:
            continue
        namespace = getattr(module, "__dict__", None)
        if not isinstance(namespace, dict):
            continue
        published = namespace.get("__all__")
        if not isinstance(published, (list, tuple)):
            continue
        for entry in published:
            if not isinstance(entry, str):
                continue
            if namespace.get(entry) is cls:
                return f"{relative}.{entry}"
    return None


def _component_name(value: object) -> str:
    """Return the public component path of a class or instance.

    ``value`` may be a class or an instance.  A class exported by a public
    component module is shown as its module path and public name, such as
    ``crossover.Uniform`` or ``surrogate.rbf_kernel.Gaussian``.  Any other
    class, including a custom component, keeps its own class name.
    """
    cls = value if isinstance(value, type) else type(value)
    try:
        cached = _NAMES.get(cls)
    except TypeError:
        cached = None
    if cached is not None:
        return cached
    name = _plain_name(cls)
    path = _published_path(cls)
    result = path if path is not None else name
    if path is not None:
        with contextlib.suppress(TypeError):
            _NAMES[cls] = result
    return result

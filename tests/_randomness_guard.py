"""Record hidden randomness that the library creates during the test session.

A call is attributed to the nearest frame that is neither a dependency nor the
standard library, so a SciPy or scikit-learn helper reached from
``src/saealib`` is recorded against the library frame, while a test objective
called back from the library is not recorded. A call made while a dependency
module body runs is not recorded: its generators belong to the dependency's
import, not to the library line that triggered the import. Only calls through
``np.random.default_rng`` and the public functions of ``numpy.random`` and the
stdlib ``random`` module are wrapped; constructing ``Generator``,
``SeedSequence``, ``RandomState``, or a bit generator directly is not observed
because their class identity stays untouched, and the source scan covers those
direct spellings. Generators created by ``eval``/``exec`` code or by a callback
invoked from a wrapped function are not recorded, and a default argument
defined in a nested function is attributed to the frame that defines it rather
than to the nested function.

Set ``SAEALIB_RANDOMNESS_GUARD=0`` to disable the guard while debugging.
"""

from __future__ import annotations

import ast
import functools
import os
import pydoc
import sys
import sysconfig
import threading
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).parents[1] / "src" / "saealib"
_ROOT_PREFIX = str(ROOT) + os.sep
_STDLIB_PREFIX = str(Path(sysconfig.get_path("stdlib"))) + os.sep
_DEPENDENCY_MARKERS = ("site-packages", "dist-packages")
_OPT_OUT = "SAEALIB_RANDOMNESS_GUARD"
RUNTIME_RULE = "runtime-creation"
_SEEDED_SCAN_RULES = frozenset({"default-argument-generator", "literal-seed"})
_ALLOWED_PATHS = frozenset({"execution/_random_streams.py"})
_BRIDGE_FILE = str(ROOT / "_rng.py")

_records: Counter[tuple[str, str, str]] = Counter()
_trees: dict[str, ast.Module | None] = {}
_installed = False
_MISSING = object()
_nested = threading.local()
_depths = threading.local()


def install() -> None:
    """Patch the random modules so later library imports are recorded."""
    global _installed
    if _installed or os.environ.get(_OPT_OUT, "1").lower() in {"0", "false", "no"}:
        return
    _installed = True

    import random as stdlib_random

    import numpy as np

    for name in _numpy_function_names(np.random):
        if name == "default_rng":
            continue
        original = getattr(np.random, name, None)
        if callable(original) and not isinstance(original, type):
            setattr(
                np.random,
                name,
                _Recording(original, _numpy_global_rule, "numpy", name),
            )
    for name in getattr(stdlib_random, "__all__", ()):
        if not isinstance(name, str):
            continue
        original = getattr(stdlib_random, name, None)
        if callable(original) and not isinstance(original, type):
            setattr(
                stdlib_random,
                name,
                _Recording(original, _stdlib_rule, "stdlib", name),
            )
    setattr(
        np.random,
        "default_rng",
        _Recording(np.random.default_rng, _default_rng_rule(np)),
    )


def _numpy_function_names(module) -> set[str]:
    names = {name for name in getattr(module, "__all__", ()) if isinstance(name, str)}
    names.update(name for name in vars(module) if not name.startswith("_"))
    names.discard("test")
    return names


def installed() -> bool:
    """Return whether the guard is active in this process."""
    return _installed


def export_payload() -> dict[str, object]:
    """Return this process's guard state and records in a serialisable form."""
    return {
        "enabled": _installed,
        "records": [
            [path, qualname, rule, count]
            for (path, qualname, rule), count in sorted(_records.items())
        ],
    }


def merge_payload(payload: object) -> bool:
    """Merge records carried in a payload and return whether the guard was active."""
    if not isinstance(payload, dict):
        return False
    records = payload.get("records")
    if isinstance(records, list):
        for entry in records:
            if (
                isinstance(entry, list)
                and len(entry) == 4
                and isinstance(entry[0], str)
                and isinstance(entry[1], str)
                and isinstance(entry[2], str)
                and isinstance(entry[3], int)
            ):
                path, qualname, rule, count = entry
                _records[(path, qualname, rule)] += count
    return payload.get("enabled") is True


def recorded() -> dict[tuple[str, str, str], int]:
    """Return the recorded creation counts keyed by path, name, and rule."""
    return dict(sorted(_records.items()))


def unexpected() -> list[str]:
    """Return recorded sites that the shared source allowlist does not cover."""
    allowed = _allowlist()
    problems = []
    for (path, qualname, rule), count in sorted(_records.items()):
        if path in _ALLOWED_PATHS or (path, qualname, rule) in allowed:
            continue
        if rule == RUNTIME_RULE and any(
            (path, qualname, scan_rule) in allowed for scan_rule in _SEEDED_SCAN_RULES
        ):
            continue
        problems.append(f"{path}::{qualname} {rule} (count={count})")
    return problems


def unhit_runtime_sites() -> list[str]:
    """Return runtime-only allowlist entries that no call exercised."""
    return [
        f"{path}::{qualname} {rule}"
        for (path, qualname, rule), entry in sorted(_allowlist().items())
        if entry.runtime_only and (path, qualname, rule) not in _records
    ]


def _allowlist():
    tests = str(Path(__file__).parent)
    if tests not in sys.path:
        sys.path.insert(0, tests)
    from _support.randomness_allowlist import PENDING, PERMANENT

    return {**PERMANENT, **PENDING}


def _numpy_global_rule(args, kwargs) -> str:
    return "global-numpy-random"


def _stdlib_rule(args, kwargs) -> str:
    return "stdlib-random"


def _default_rng_rule(np):
    def classify(args, kwargs) -> str | None:
        seed = args[0] if args else kwargs.get("seed", _MISSING)
        if seed is _MISSING or seed is None:
            return "unseeded-generator"
        if isinstance(seed, (np.random.Generator, np.random.BitGenerator)):
            return None
        return RUNTIME_RULE

    return classify


class _Recording:
    """Callable stand-in that records a call and pickles as its original."""

    __wrapped__: Any

    def __init__(self, original, classify, family=None, name=None) -> None:
        self._classify = classify
        self._family = family
        self._name = name
        functools.update_wrapper(self, original)

    def __call__(self, *args, **kwargs):
        caller = sys._getframe(1)
        nested = getattr(_nested, "active", False)
        _nested.active = True
        try:
            result = self.__wrapped__(*args, **kwargs)
        finally:
            _nested.active = nested
        if nested:
            return result
        family, name = self._family, self._name
        bridge = _bridge_family(caller)
        if bridge is not None and bridge == family and name == "seed":
            record = True
            _set_depth(family, _depth(family) + 1)
        elif (
            bridge is not None
            and bridge == family
            and name in {"setstate", "set_state"}
        ):
            _set_depth(family, max(0, _depth(family) - 1))
            record = True
        else:
            record = family is None or _depth(family) == 0
        if record:
            rule = self._classify(args, kwargs)
            if rule is not None:
                _record(rule, caller)
        return result

    def __reduce_ex__(self, protocol):
        reduction = self.__wrapped__.__reduce_ex__(protocol)
        if isinstance(reduction, str):
            module = _defining_module(self.__wrapped__)
            if module is not None:
                return (pydoc.locate, (f"{module}.{reduction}",))
        return reduction


def _defining_module(obj) -> str | None:
    qualname = getattr(obj, "__qualname__", getattr(obj, "__name__", ""))
    for name, module in list(sys.modules.items()):
        if module is None:
            continue
        found = module
        try:
            for part in qualname.split("."):
                found = getattr(found, part)
        except (AttributeError, TypeError):
            continue
        if found is obj:
            return name
    return None


def _bridge_family(frame) -> str | None:
    if frame is None or frame.f_code.co_filename != _BRIDGE_FILE:
        return None
    name = getattr(frame.f_code, "co_qualname", frame.f_code.co_name)
    if name == "seeded_global_random":
        return "stdlib"
    if name == "seeded_global_numpy_random":
        return "numpy"
    return None


def _depth(family: str) -> int:
    return getattr(_depths, family, 0)


def _set_depth(family: str, value: int) -> None:
    setattr(_depths, family, value)


def _record(rule: str, frame) -> None:
    site = _site_for_frame(frame)
    if site is not None:
        _records[(*site, rule)] += 1


def _site_for_frame(frame) -> tuple[str, str] | None:
    """Return the nearest non-dependency library frame, if there is one."""
    while frame is not None and _is_dependency(frame.f_code.co_filename):
        if frame.f_code.co_name == "<module>":
            return None
        frame = frame.f_back
    if frame is None:
        return None
    path = _library_path(frame.f_code.co_filename)
    if path is None:
        return None
    return path, _qualname(frame)


def _is_dependency(filename: str) -> bool:
    if filename.startswith("<"):
        return True
    if any(marker in filename for marker in _DEPENDENCY_MARKERS):
        return True
    return filename.startswith(_STDLIB_PREFIX)


def _library_path(filename: str) -> str | None:
    """Return ``filename`` relative to the library source root, if it is inside."""
    if not filename.startswith(_ROOT_PREFIX):
        return None
    return os.path.relpath(filename, ROOT).replace(os.sep, "/")


def _qualname(frame) -> str:
    code = frame.f_code
    if code.co_name == "<module>" or "__qualname__" in frame.f_locals:
        tree = _tree(code.co_filename)
        if tree is not None:
            owner = _default_owner(tree, frame.f_lineno)
            if owner is not None:
                return owner
        if code.co_name == "<module>":
            return "<module>"
    qualified = getattr(code, "co_qualname", None)
    if qualified is not None:
        return qualified.replace(".<locals>.", ".")
    tree = _tree(code.co_filename)
    if tree is not None:
        found = _enclosing_name(tree, frame.f_lineno)
        if found is not None:
            return found
    return code.co_name


def _tree(filename: str) -> ast.Module | None:
    if filename not in _trees:
        try:
            source = Path(filename).read_text(encoding="utf-8")
            _trees[filename] = ast.parse(source)
        except (OSError, SyntaxError):
            _trees[filename] = None
    return _trees[filename]


def _default_owner(tree: ast.Module, line: int) -> str | None:
    """Return the definition whose default argument spans ``line``."""
    return _search_default(tree, line, ())


def _search_default(node: ast.AST, line: int, scope: tuple[str, ...]) -> str | None:
    for child in ast.iter_child_nodes(node):
        inner = scope
        if isinstance(child, ast.ClassDef):
            inner = (*scope, child.name)
        elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            inner = (*scope, child.name)
            if _spans_default(child.args, line):
                return ".".join(inner)
        elif isinstance(child, ast.Lambda) and _spans_default(child.args, line):
            return ".".join(scope) or None
        found = _search_default(child, line, inner)
        if found is not None:
            return found
    return None


def _spans_default(arguments: ast.arguments, line: int) -> bool:
    return any(
        default is not None
        and default.lineno <= line <= (default.end_lineno or default.lineno)
        for default in (*arguments.defaults, *arguments.kw_defaults)
    )


def _enclosing_name(tree: ast.Module, line: int) -> str | None:
    """Return the innermost definition name that spans ``line``."""
    return _search_name(tree, line, ())


def _search_name(node: ast.AST, line: int, scope: tuple[str, ...]) -> str | None:
    for child in ast.iter_child_nodes(node):
        if not isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if not child.lineno <= line <= (child.end_lineno or child.lineno):
            continue
        inner = (*scope, child.name)
        found = _search_name(child, line, inner)
        return found if found is not None else ".".join(inner)
    return None

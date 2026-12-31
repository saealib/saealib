"""Dotted read and write declarations of components."""

from __future__ import annotations

import contextlib
import contextvars
import keyword
import weakref
from collections.abc import Generator
from typing import Any

from saealib.exceptions import ConfigurationError

__all__ = [
    "ACCESS_PLACES",
    "PROGRESS_FIELDS",
    "effective_reads",
    "effective_writes",
    "require_read",
    "require_write",
    "resolved_names",
    "validate_access_names",
]

ACCESS_PLACES = frozenset({"progress", "shared", "archives"})
PROGRESS_FIELDS = frozenset({"step", "fe", "gen", "decision_count", "max_fe", "ratio"})
_MISSING = object()

_DECLARATION_PROBLEM: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "saealib_declaration_problem", default=None
)


@contextlib.contextmanager
def declaration_problem(problem: Any) -> Generator[None]:
    """Make ``problem`` readable through ``self.problem`` while reading declarations."""
    token = _DECLARATION_PROBLEM.set(problem)
    try:
        yield
    finally:
        _DECLARATION_PROBLEM.reset(token)


def declaration_problem_value() -> Any:
    """Return the problem of the declaration being read, or ``None``."""
    return _DECLARATION_PROBLEM.get()


def _safe_name(cls: type) -> str:
    try:
        return type.__dict__["__name__"].__get__(cls, type)
    except Exception:
        return "Component"


def validate_access_names(value: Any, label: str) -> tuple[str, ...]:
    """Return a validated tuple of dotted read or write names."""
    if isinstance(value, property):
        return ()
    if type(value) is not tuple:
        raise ConfigurationError(
            f"{label} must be a tuple of dotted names, or a property, not {value!r}",
            code="unknown_declared_value",
        )
    checked: list[str] = []
    for name in value:
        if type(name) is not str or name.count(".") != 1:
            raise ConfigurationError(
                f"{label} must contain dotted names like 'progress.max_fe', "
                f"'shared.stall', or 'archives.main', not {name!r}",
                code="unknown_declared_value",
            )
        place, _, entry = name.partition(".")
        if (
            place not in ACCESS_PLACES
            or not entry.isidentifier()
            or keyword.iskeyword(entry)
        ):
            raise ConfigurationError(
                f"{label} must contain dotted names like 'progress.max_fe', "
                f"'shared.stall', or 'archives.main', not {name!r}",
                code="unknown_declared_value",
            )
        if place == "progress" and entry not in PROGRESS_FIELDS:
            raise ConfigurationError(
                f"{label} names unknown progress value {name!r}; use one of "
                f"{', '.join(sorted(PROGRESS_FIELDS))}",
                code="unknown_declared_value",
            )
        if name in checked:
            raise ConfigurationError(
                f"{label} lists {name!r} more than once",
                code="unknown_declared_value",
            )
        checked.append(name)
    return tuple(checked)


def _problem_key(problem: Any) -> int:
    if problem is None:
        return 0
    try:
        from saealib.problem.view import _unwrap_problem

        return id(_unwrap_problem(problem))
    except Exception:
        return id(problem)


class _CacheEntry:
    __slots__ = ("owner", "problem", "value")

    def __init__(self, owner: Any, problem: Any, value: tuple[str, ...]) -> None:
        try:
            self.owner: Any = weakref.ref(owner)
        except TypeError:
            self.owner = lambda: owner
        self.problem = _problem_key(problem)
        self.value = value


_CACHE: dict[tuple[int, str], _CacheEntry] = {}
_LIBRARY_CACHE: dict[tuple[type, str], tuple[str, ...]] = {}


def clear_access_cache(component: Any) -> None:
    """Forget resolved declarations of ``component``."""
    _LIBRARY_CACHE.clear()
    if isinstance(component, type):
        for key, entry in list(_CACHE.items()):
            owner = entry.owner()
            if owner is None or isinstance(owner, component):
                del _CACHE[key]
        return
    for key in [key for key in _CACHE if key[0] == id(component)]:
        del _CACHE[key]


def _library_declarations(cls: type, attribute: str) -> tuple[str, ...]:
    """Return the declarations built-in bases of ``cls`` always keep in effect."""
    key = (cls, attribute)
    cached = _LIBRARY_CACHE.get(key)
    if cached is not None:
        return cached
    names: list[str] = []
    for base in cls.__mro__:
        module = getattr(base, "__module__", "") or ""
        if not (module == "saealib" or module.startswith("saealib.")):
            continue
        raw = vars(base).get(attribute, _MISSING)
        if raw is _MISSING or isinstance(raw, property):
            continue
        for name in validate_access_names(raw, f"{base.__name__}.{attribute}"):
            if name not in names:
                names.append(name)
    result = tuple(names)
    _LIBRARY_CACHE[key] = result
    return result


def _context_problem(component: Any) -> Any:
    try:
        from saealib.component._bindings import _binding_of

        binding = _binding_of(component)
    except Exception:
        binding = None
    if binding is not None and binding.problem is not None:
        return binding.problem
    return _DECLARATION_PROBLEM.get()


def _raw_declaration(component: Any, attribute: str) -> Any:
    try:
        return getattr(component, attribute)
    except Exception as error:
        raise ConfigurationError(
            f"{_safe_name(type(component))}.{attribute} cannot be read "
            f"({type(error).__name__}: {error})",
            code="unknown_declared_value",
        ) from error


def resolved_names(component: Any, attribute: str) -> tuple[str, ...]:
    """Return one component's effective ``reads`` or ``writes`` names once.

    A property is evaluated once per component and problem.  The resulting
    names are kept and used for every later check.
    """
    key = (id(component), attribute)
    problem = _context_problem(component)
    problem_id = _problem_key(problem)
    held = _CACHE.get(key)
    if held is not None:
        owner = held.owner()
        if owner is component and held.problem == problem_id:
            return held.value
        if owner is not None and owner is not component:
            _CACHE.pop(key, None)
    declared = _raw_declaration(component, attribute)
    names = validate_access_names(
        declared, f"{_safe_name(type(component))}.{attribute}"
    )
    inherited = _library_declarations(type(component), attribute)
    combined = tuple(dict.fromkeys((*names, *inherited)))
    if isinstance(getattr(type(component), attribute, None), property) or any(
        isinstance(vars(base).get(attribute), property)
        for base in type(component).__mro__
    ):
        _CACHE[key] = _CacheEntry(component, problem, combined)
    return combined


def effective_reads(component: Any) -> tuple[str, ...]:
    """Return the read names of ``component``; writes imply reads."""
    reads = resolved_names(component, "reads")
    writes = resolved_names(component, "writes")
    return tuple(dict.fromkeys((*reads, *writes)))


def effective_writes(component: Any) -> tuple[str, ...]:
    """Return the write names of ``component``."""
    return resolved_names(component, "writes")


def _refusal(
    component: Any, name: str, action: str, attribute: str, path: str
) -> ConfigurationError:
    declared = resolved_names(component, attribute)
    added = (*declared, path)
    line = f"{attribute} = {added!r}"
    return ConfigurationError(
        f"{_safe_name(type(component))} {action} {path!r} without declaring it; "
        f"add {line} to the class",
        code="undeclared_shared_value"
        if path.startswith("shared.")
        else "undeclared_access",
    )


_READ_ALIASES = {"progress.ratio": ("progress.max_fe",)}


def require_read(component: Any, path: str) -> None:
    """Refuse reading ``path`` unless the component declared it."""
    declared = effective_reads(component)
    if path in declared or any(
        alias in declared for alias in _READ_ALIASES.get(path, ())
    ):
        return
    raise _refusal(component, path, "reads the value", "reads", path)


def require_write(component: Any, path: str) -> None:
    """Refuse writing ``path`` unless the component declared it."""
    if path not in effective_writes(component):
        raise _refusal(component, path, "writes the value", "writes", path)


def added_line(component: Any, attribute: str, path: str) -> str:
    """Return the declaration line that allows ``path``."""
    declared = resolved_names(component, attribute)
    return f"{attribute} = {(*declared, path)!r}"


def declaration_paths(component_or_cls: Any) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return the declared reads and writes of one component."""
    if isinstance(component_or_cls, type):
        reads: Any = getattr(component_or_cls, "reads", ())
        writes: Any = getattr(component_or_cls, "writes", ())
        if isinstance(reads, property) or isinstance(writes, property):
            return (), ()
        return (
            validate_access_names(reads, f"{component_or_cls.__name__}.reads"),
            validate_access_names(writes, f"{component_or_cls.__name__}.writes"),
        )
    return effective_reads(component_or_cls), effective_writes(component_or_cls)

"""Values one optimization keeps for its components."""

from __future__ import annotations

import inspect
from collections.abc import Iterator
from typing import Any

import numpy as np

from saealib._annotations import signature
from saealib._component_names import _component_name
from saealib.component._access import effective_reads, resolved_names
from saealib.exceptions import ConfigurationError, ValidationError

_DECLARED_NAMES = "reads"
_WRITTEN_NAMES = "writes"
_MISSING = object()


def _is_shared_names(value: Any) -> bool:
    """Return whether ``value`` is a tuple of non-empty strings."""
    return type(value) is tuple and all(
        type(name) is str and bool(name) for name in value
    )


def _refuse_declaration(name: str, value: Any) -> ConfigurationError:
    """Return the refusal of a shared-value declaration."""
    return ConfigurationError(
        f"{name} must be a tuple of non-empty strings, or a property, not {value!r}",
        code="unknown_declared_value",
    )


def _takes_shared(root: Any) -> bool:
    """Return whether the optimization constructor accepts ``shared=``."""
    try:
        parameters = signature(type(root).__init__).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        parameter.name == "shared" or parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters
    )


def _missing_shared_advice(
    root: Any, name: str, *, standalone: bool = False
) -> tuple[str, tuple[str, ...]]:
    """Return what a user can do about a missing shared start value."""
    hint = f"shared={{{name!r}: ...}}"
    if standalone:
        return (
            f"pass {hint} to standalone(...)",
            (f"Pass shared={{{name!r}: value}} to standalone(...).",),
        )
    if _takes_shared(root):
        return (
            f"add {hint} to its Optimizer",
            (
                f"Pass shared={{{name!r}: value}} to the optimization's "
                "Optimizer(...).",
                f"Inside a standalone block, pass {hint} to standalone(...).",
            ),
        )
    return (
        "this optimization takes no shared= (an Islands root takes none): declare "
        "the name on a component inside an island's Optimizer",
        (
            "Declare the name on a component inside an island's Optimizer and "
            f"pass shared={{{name!r}: value}} to that Optimizer.",
            f"Inside a standalone block, pass {hint} to standalone(...).",
        ),
    )


def _shared_value(name: str, value: Any) -> Any:
    """Return ``value`` as it is kept, copying arrays and refusing others."""
    if type(value) is np.ndarray and value.dtype.kind in "biufc":
        kept = np.array(value, copy=True)
        kept.setflags(write=False)
        return kept
    if type(value) is tuple:
        return tuple(_shared_value(name, part) for part in value)
    if isinstance(value, np.generic) and value.dtype.kind in "biufc":
        converted = value.item()
        if isinstance(converted, np.generic):
            if value.dtype.kind == "c":
                return complex(converted)
            if value.dtype.kind == "b":
                return bool(converted)
            return float(converted)
        return converted
    if value is None or type(value) in (bool, int, float, complex, str):
        return value
    described = _component_name(value)
    if isinstance(value, (np.ndarray, np.generic)):
        described += f" with dtype {value.dtype}"
    raise ValidationError(
        f"shared value {name!r} is a {described}; use a number, a "
        "string, None, a numeric array, or a tuple of them"
    )


def _shared_values(values: Any) -> dict[str, Any]:
    """Return the validated start or block values as they are kept."""
    if values is None:
        return {}
    if not isinstance(values, dict):
        raise ValidationError(
            f"shared must be a dict from names to values or None, not "
            f"{_component_name(values)}"
        )
    checked: dict[str, Any] = {}
    for name, value in values.items():
        if type(name) is not str or not name:
            raise ValidationError(
                f"shared names must be non-empty strings, not {name!r}"
            )
        checked[name] = _shared_value(name, value)
    return checked


def _handed(value: Any) -> Any:
    """Return ``value`` as a component reads it: arrays are read-only views."""
    if type(value) is np.ndarray:
        return value.view()
    if type(value) is tuple:
        return tuple(_handed(part) for part in value)
    return value


def _shared_names(component: Any, attribute: str) -> tuple[str, ...]:
    """Return the shared entries of one resolved read or write declaration."""
    names = resolved_names(component, attribute)
    return tuple(name[7:] for name in names if name.startswith("shared."))


def _declared(component: Any, attribute: str) -> tuple[str, ...]:
    """Return one validated shared-value declaration of ``component``."""
    return _shared_names(component, attribute)


def _declared_names(component: Any) -> tuple[str, ...]:
    """Return the shared names a component declared, once and in order."""
    reads = tuple(
        name[7:] for name in effective_reads(component) if name.startswith("shared.")
    )
    return tuple(dict.fromkeys(reads))


class _SharedView:
    """The shared values as one component may use them."""

    __slots__ = ("_component", "_journal", "_values", "_versions")

    def __init__(
        self,
        values: dict[str, Any],
        component: Any,
        journal: Any,
        versions: Any = None,
    ) -> None:
        self._values = values
        self._component = component
        self._journal = journal
        self._versions = versions

    def _refuse(self, message: str, code: str) -> ConfigurationError:
        return ConfigurationError(
            f"{_component_name(self._component)} {message}", code=code
        )

    def __getitem__(self, name: str) -> Any:
        """Return the shared value ``name``, read-only for arrays."""
        component = self._component
        if name not in _declared_names(component):
            reads = resolved_names(component, _DECLARED_NAMES)
            raise self._refuse(
                f"reads the shared value {name!r} without declaring it; add "
                f"{_DECLARED_NAMES} = {(*reads, f'shared.{name}')!r} to the class",
                "undeclared_shared_value",
            )
        if name not in self._values:
            from saealib.component._bindings import _binding_of

            binding = _binding_of(component)
            hooks = None if binding is None else binding.hooks
            standalone = bool(hooks is not None and getattr(hooks, "standalone", False))
            if standalone:
                advice = f"pass shared={{{name!r}: ...}} to standalone(...)"
            else:
                advice = (
                    f"pass shared={{{name!r}: ...}} to its Optimizer (an Islands "
                    "root takes no shared=: declare the name on a component "
                    "inside an island's Optimizer)"
                )
            raise self._refuse(
                f"reads the shared value {name!r}, which the optimization has no "
                f"value for; {advice}",
                "unknown_shared_value",
            )
        if self._versions is not None:
            from saealib.component._bindings import _binding_of
            from saealib.component.base import _write_is_internal

            binding = _binding_of(component)
            hooks = None if binding is None else binding.hooks
            if _write_is_internal(component) or bool(
                hooks is not None and getattr(hooks, "standalone", False)
            ):
                self._versions.note_read(component, f"shared.{name}", self._journal())
        return _handed(self._values[name])

    def __setitem__(self, name: str, value: Any) -> None:
        """Validate ``value``, journal the replacement, then write it."""
        from saealib.component._bindings import _binding_of
        from saealib.component.base import _write_is_internal

        component = self._component
        if name not in _declared(component, _WRITTEN_NAMES):
            writes = resolved_names(component, _WRITTEN_NAMES)
            raise self._refuse(
                f"writes the shared value {name!r} without declaring it; add "
                f"{_WRITTEN_NAMES} = {(*writes, f'shared.{name}')!r} to the class",
                "undeclared_shared_value",
            )
        journal = self._journal()
        binding = _binding_of(component)
        hooks = None if binding is None else binding.hooks
        standalone = bool(hooks is not None and getattr(hooks, "standalone", False))
        if journal is None or not (_write_is_internal(component) or standalone):
            raise self._refuse(
                f"can write the shared value {name!r} only in the methods the run "
                "calls, such as mutate_batch, while a step runs or inside "
                "standalone()",
                "shared_write_outside_step",
            )
        checked = _shared_value(name, value)
        path = f"shared.{name}"
        if self._versions is not None:
            self._versions.check_write(component, path)
        values = self._values
        old = values.get(name, _MISSING)
        if old is _MISSING:
            journal.record_restore(
                lambda values=values, name=name: values.pop(name, None)
            )
        else:
            journal.record_restore(
                lambda values=values, name=name, old=old: values.__setitem__(name, old)
            )
        if self._versions is not None:
            self._versions.record_write(component, path, journal)
        values[name] = checked

    def __contains__(self, name: object) -> bool:
        """Return whether the component declared the shared value ``name``."""
        return name in _declared_names(self._component)

    def __iter__(self) -> Iterator[str]:
        """Iterate over the names the component declared."""
        return iter(_declared_names(self._component))

    def __len__(self) -> int:
        """Return how many shared names the component declared."""
        return len(_declared_names(self._component))

    def __repr__(self) -> str:
        return f"shared values {sorted(self._values)}"

"""Class attributes that state what a method of a component does.

A role base assigns one :class:`Declared` to the attribute. A class that defines
one of the methods it is about states the value again, because the value of a base
describes the methods of that base.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import Field
from types import FunctionType
from typing import Any

from saealib.exceptions import ConfigurationError

_MISSING_CODE = "missing_declaration"
_UNKNOWN_CODE = "unknown_declared_value"


class Declared:
    """A class attribute without a default that every implementation states.

    Parameters
    ----------
    values : Mapping
        The allowed values, each with a short text on what it means.
    about : tuple of str
        The methods the value describes.
    meaning : str
        What the value says, to complete "does not declare ...".
    """

    def __init__(
        self, values: Mapping[Any, str], *, about: tuple[str, ...], meaning: str
    ) -> None:
        self.values = dict(values)
        self.about = tuple(about)
        self.meaning = meaning
        self.name = ""

    def __set_name__(self, owner: type, name: str) -> None:
        self.name = name

    def __get__(self, component: Any, owner: type | None = None) -> Any:
        if component is None:
            return self
        raise _refusal([self.missing(type(component))])

    def accepts(self, value: Any) -> bool:
        """Return whether ``value`` is one of the allowed values."""
        return any(
            isinstance(value, type(known)) and value == known for known in self.values
        )

    def unknown(self, cls: type, value: Any) -> str:
        """Return the message that refuses ``value``."""
        return (
            f"{cls.__name__}.{self.name} is {value!r}; "
            f"use one of {', '.join(map(repr, self.values))}"
        )

    def missing(self, cls: type) -> str:
        """Return the message for a class that does not state the value."""
        subject = cls.__name__
        for definer in cls.__mro__:
            names = [name for name in self.about if name in vars(definer)]
            if vars(definer).get(self.name) is self:
                break
            if names:
                methods = " and ".join(f"{name}()" for name in names)
                subject += (
                    f" defines {methods}"
                    if definer is cls
                    else f" takes {methods} from {definer.__name__}"
                )
                subject += " but"
                break
        lines = "\n".join(
            f"    {self.name} = {value!r}  # {text}"
            for value, text in self.values.items()
        )
        return (
            f"{subject} does not declare {self.meaning}. "
            f"Add one of these lines to the class:\n{lines}"
        )


def _refusal(messages: list[str]) -> ConfigurationError:
    return ConfigurationError("\n".join(messages), code=_MISSING_CODE)


def _stating_class(cls: type, name: str, methods: tuple[str, ...]) -> type | None:
    """Return the class whose ``name`` describes the ``methods`` that ``cls`` uses.

    ``None`` means that a class nearer to ``cls`` defines one of the methods
    without stating ``name``, or that no class states it.
    """
    for definer in cls.__mro__:
        if name in vars(definer):
            return definer
        if any(method in vars(definer) for method in methods):
            return None
    return None


def _declarations(cls: type) -> dict[str, Declared]:
    found: dict[str, Declared] = {}
    for base in cls.__mro__:
        for name, value in vars(base).items():
            if type(value) is Declared:
                found.setdefault(name, value)
    return found


def _is_computed(value: Any) -> bool:
    """Return whether only an instance has the value: a property, slot, or field."""
    return isinstance(value, Field) or (
        hasattr(type(value), "__get__")
        and not isinstance(value, (FunctionType, staticmethod, classmethod))
    )


def _check_class_declarations(cls: type) -> None:
    """Refuse a class that leaves out a declaration or states an unknown value.

    A class that is still abstract may leave a declaration to its subclasses.
    """
    missing: list[str] = []
    for name, declared in _declarations(cls).items():
        definer = _stating_class(cls, name, declared.about)
        if definer is None:
            if not getattr(cls, "__abstractmethods__", None):
                missing.append(declared.missing(cls))
            continue
        value = vars(definer)[name]
        if not _is_computed(value) and not declared.accepts(value):
            raise ConfigurationError(declared.unknown(cls, value), code=_UNKNOWN_CODE)
    if missing:
        raise _refusal(missing)


def _check_component_declarations(component: Any) -> None:
    """Check the class again, for attributes assigned after its definition.

    A value the instance holds takes the place of the one of its class.
    """
    cls = type(component)
    held = getattr(component, "__dict__", {})
    missing = [
        declared.missing(cls)
        for name, declared in _declarations(cls).items()
        if name not in held and _stating_class(cls, name, declared.about) is None
    ]
    if missing:
        raise _refusal(missing)

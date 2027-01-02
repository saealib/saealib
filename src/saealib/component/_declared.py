"""Class attributes that state what a method of a component does.

A role base assigns one :class:`Declared` to the attribute. A class that defines
one of the methods it is about states the value again, because the value of a base
describes the methods of that base.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import Field
from types import FunctionType
from typing import Any

from saealib._component_names import _component_name
from saealib.exceptions import ConfigurationError

_MISSING_CODE = "missing_declaration"
_UNKNOWN_CODE = "unknown_declared_value"
_MISSING = object()


class Declared:
    """A class attribute without a default that every implementation states.

    Parameters
    ----------
    values : Mapping
        The allowed values, each with a short text on what it means.
    about : tuple of str
        The methods the value describes. Name a method before the ones that its
        version in the role base calls: the first one a class replaces is in use.
    meaning : str
        What the value says, to complete "does not declare ...".
    several : bool
        Whether a class states a tuple of any number of the values.
    by_quantity : bool
        Whether a class may also state a mapping from the names of prediction
        quantities to the values.
    derived : bool
        Whether the value follows from the parts of the component as long as it
        uses the methods of the role base. It reads as ``None`` then.
    """

    def __init__(
        self,
        values: Mapping[Any, str],
        *,
        about: tuple[str, ...],
        meaning: str,
        several: bool = False,
        by_quantity: bool = False,
        derived: bool = False,
    ) -> None:
        self.values = dict(values)
        self.about = tuple(about)
        self.meaning = meaning
        self.several = several
        self.by_quantity = by_quantity
        self.derived = derived
        self.name = ""

    def __set_name__(self, owner: type, name: str) -> None:
        self.name = name

    def __get__(self, component: Any, owner: type | None = None) -> Any:
        if component is None:
            return self
        if self._is_derived(type(component)):
            return None
        raise _refusal([self.missing(type(component))])

    def accepts(self, value: Any) -> bool:
        """Return whether ``value`` is allowed."""
        if self.by_quantity and isinstance(value, Mapping):
            return bool(value) and all(
                isinstance(name, str) and name and self._knows(held)
                for name, held in value.items()
            )
        if self.several:
            return isinstance(value, tuple) and all(map(self._knows, value))
        return self._knows(value)

    def _is_derived(self, cls: type) -> bool:
        definer = self.stating_class(cls) if self.derived else None
        return definer is not None and vars(definer)[self.name] is self

    def _knows(self, value: Any) -> bool:
        return any(
            isinstance(value, type(known)) and value == known for known in self.values
        )

    def check(self, cls: type, value: Any) -> None:
        """Refuse ``value`` when it is not allowed."""
        if self.accepts(value):
            return
        problem = f"is {value!r}"
        if self.several and self._knows(value):
            problem += f", which is written {self.name} = {(value,)!r}"
        raise self._unusable(cls, problem)

    def _unusable(self, cls: type, problem: str) -> ConfigurationError:
        use = "a tuple of" if self.several else "one of"
        return ConfigurationError(
            f"{_component_name(cls)}.{self.name} {problem}; "
            f"use {use} {', '.join(map(repr, self.values))}"
            + (
                ", or a mapping from quantity names to them" if self.by_quantity else ""
            ),
            code=_UNKNOWN_CODE,
        )

    def read(self, component: Any) -> Any:
        """Return the value of ``component``, or raise what is wrong with it.

        A value the instance holds takes the place of the one of its class.
        """
        cls = type(component)
        held = getattr(component, "__dict__", {})
        if self.name not in held and self.stating_class(cls) is None:
            raise _refusal([self.missing(cls)])
        if self.name not in held and self._is_derived(cls):
            return None
        try:
            value = getattr(component, self.name)
        except AttributeError as error:
            raise self._unusable(cls, f"cannot be read ({error})") from error
        if value is None and self.by_quantity:
            raise self._unusable(
                cls,
                f"is None; a component that wraps another component states "
                f"{self.name} = 'unknown'",
            )
        self.check(cls, value)
        return value

    def _provider(self, cls: type) -> tuple[type, str] | None:
        """Return the class outside the role base whose method ``cls`` uses."""
        for method in self.about:
            for definer in cls.__mro__:
                if method in vars(definer):
                    if vars(definer).get(self.name) is not self:
                        return definer, method
                    break
        return None

    def stating_class(self, cls: type) -> type | None:
        """Return the class whose value describes the method ``cls`` uses.

        The value of a base that has another implementation does not count. A base
        without one only holds the value.
        """
        definer = _stating_class(cls, self.name, self.about)
        if definer is None or definer is cls:
            return definer
        described = self._provider(definer)
        if described is not None and described != self._provider(cls):
            return None
        return definer

    def missing(self, cls: type) -> str:
        """Return the message for a class that does not state the value."""
        subject = _component_name(cls)
        other = _stating_class(cls, self.name, self.about)
        provider = self._provider(cls)
        if other is not None and provider is not None:
            subject += (
                f" takes {provider[1]}() from {_component_name(provider[0])} and "
                f"{self.name} from {_component_name(other)}, so it"
            )
            return self._request(subject, cls)
        for definer in cls.__mro__:
            names = [name for name in self.about if name in vars(definer)]
            if vars(definer).get(self.name) is self:
                break
            if names:
                methods = " and ".join(f"{name}()" for name in names)
                subject += (
                    f" defines {methods}"
                    if definer is cls
                    else f" takes {methods} from {_component_name(definer)}"
                )
                subject += " but"
                break
        return self._request(subject, cls)

    def _request(self, subject: str, cls: type | None = None) -> str:
        choices: dict[Any, str] = self.values
        several = ""
        if self.by_quantity:
            example_value = (
                "objective" if "objective" in self.values else next(iter(self.values))
            )
            example = {"objective": example_value}
            several = f", or a mapping from quantity names like {example}"
        if self.several:
            choices = {(value,): text for value, text in choices.items()}
            choices[()] = "none of these"
            several = f", or several values in one tuple like {tuple(self.values)[:2]}"
        lines = "\n".join(
            f"    {self.name} = {value!r}  # {text}" for value, text in choices.items()
        )
        text = (
            f"{subject} does not declare {self.meaning}. "
            f"Add one of these lines to the class{several}:\n{lines}"
        )
        inherited = self._inherited_value(cls) if cls is not None else None
        if inherited is not None:
            base, value = inherited
            text += (
                f"\nIf "
                f"it keeps what {_component_name(base)} does, copy the parent's line: "
                f"{self.name} = {value}"
            )
        return text

    def _inherited_value(self, cls: type) -> tuple[type, str] | None:
        """Return the nearest base class and value this declaration states."""
        for base in cls.__mro__[1:]:
            raw = vars(base).get(self.name, _MISSING)
            if raw is _MISSING or isinstance(raw, Declared) or raw is None:
                continue
            if isinstance(raw, property):
                return base, f"{_component_name(base)}.{self.name}"
            if _is_computed(raw):
                continue
            if self.accepts(raw):
                return base, repr(raw)
        return None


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
            if isinstance(value, Declared):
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
        definer = declared.stating_class(cls)
        if definer is None:
            if not getattr(cls, "__abstractmethods__", None):
                missing.append(declared.missing(cls))
            continue
        value = vars(definer)[name]
        if not _is_computed(value):
            declared.check(cls, value)
    if missing:
        raise _refusal(missing)


def _declaration_errors(component: Any) -> Iterator[tuple[str, ConfigurationError]]:
    """Yield what the class definition could not refuse.

    That is a value assigned later, held by the instance, or computed.
    """
    for name, declared in _declarations(type(component)).items():
        try:
            declared.read(component)
        except ConfigurationError as error:
            yield name, error
        except Exception as error:
            reason = f"cannot be read ({type(error).__name__}: {error})"
            yield name, declared._unusable(type(component), reason)

"""Positions of components inside a component tree.

A position is an ordered path of typed segments.  An attribute segment names a
Python attribute, a container index names an element of a built-in ``list`` or
``tuple``, and a dictionary key names an entry of a built-in ``dict``.  The
segment kinds stay distinct, so the index ``1``, the integer key ``1``, and the
string key ``"1"`` never compare equal and can be keys of the same dictionary
without one replacing another.

The text form is dotted attribute names with container items in brackets: a
non-negative index ``[0]``, an integer key ``[int:1]`` or ``[int:-1]``, or a
string key ``["key"]``, for example ``strategy.algorithm.crossover`` or
``surrogate_manager.surrogates[0]``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import total_ordering
from typing import Any, Final

from saealib._public_module import _publish_public_module
from saealib.exceptions import ValidationError

__all__ = ["Attribute", "Index", "Key", "Position", "PositionSegment"]


_SIGNED_DECIMAL = re.compile(r"[+-]?[0-9]+")
_INTEGER_KEY_PREFIX: Final = "int:"
_CHUNK_DIGITS: Final = 9
_CHUNK_BASE: Final = 10**_CHUNK_DIGITS
_ESCAPES: Final = {
    '"': '"',
    "\\": "\\",
    "/": "/",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
}
_SHORT_ESCAPES: Final = {
    "\b": "\\b",
    "\f": "\\f",
    "\n": "\\n",
    "\r": "\\r",
    "\t": "\\t",
}


def _is_int(value: object) -> bool:
    return type(value) is int


def _decimal(value: int) -> str:
    """Render an integer in decimal without the interpreter's digit limit."""
    if -_CHUNK_BASE < value < _CHUNK_BASE:
        return str(value)
    sign = "-" if value < 0 else ""
    remaining = abs(value)
    chunks: list[int] = []
    while remaining:
        remaining, chunk = divmod(remaining, _CHUNK_BASE)
        chunks.append(chunk)
    head = str(chunks[-1])
    tail = "".join(f"{chunk:0{_CHUNK_DIGITS}d}" for chunk in reversed(chunks[:-1]))
    return f"{sign}{head}{tail}"


def _parse_decimal(text: str) -> int:
    """Parse a signed decimal without the interpreter's digit limit."""
    sign = 1
    digits = text
    if digits[:1] in {"+", "-"}:
        if digits[0] == "-":
            sign = -1
        digits = digits[1:]
    value = 0
    for start in range(0, len(digits), _CHUNK_DIGITS):
        chunk = digits[start : start + _CHUNK_DIGITS]
        value = value * 10 ** len(chunk) + int(chunk)
    return sign * value


def _escape_string_key(value: str) -> str:
    """Render a string key between double quotes, escaping one code point at a time."""
    parts = ['"']
    for character in value:
        code = ord(character)
        if character == '"':
            parts.append('\\"')
        elif character == "\\":
            parts.append("\\\\")
        elif character in _SHORT_ESCAPES:
            parts.append(_SHORT_ESCAPES[character])
        elif code < 0x20 or 0xD800 <= code <= 0xDFFF:
            parts.append(f"\\u{code:04x}")
        else:
            parts.append(character)
    parts.append('"')
    return "".join(parts)


@dataclass(frozen=True, kw_only=True, init=False)
class Attribute:
    """Position segment that names a component attribute.

    Attributes
    ----------
    name : str
        Attribute name, a plain string that is a Python identifier.

    Raises
    ------
    ValidationError
        If ``name`` is not an identifier string or is a string subclass.
    """

    name: str

    def __new__(cls, *, name: str) -> Attribute:
        """Create an attribute segment.

        Parameters
        ----------
        name : str
            Attribute name, a plain string that is a Python identifier.

        Returns
        -------
        Attribute
            The new segment.

        Raises
        ------
        ValidationError
            If ``name`` is not an identifier string or is a string subclass.
        """
        segment = super().__new__(cls)
        if type(name) is not str or not name.isidentifier():
            raise ValidationError("An attribute segment must be a Python identifier")
        object.__setattr__(segment, "name", name)
        return segment

    def __init__(self, *, name: str) -> None:
        """Keep the name the segment was created with."""

    def __getnewargs_ex__(
        self,
    ) -> tuple[tuple[object, ...], dict[str, object]]:
        return ((), {"name": self.name})

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True, kw_only=True, init=False)
class Index:
    """Position segment that names an element of a list or tuple.

    Attributes
    ----------
    value : int
        Non-negative element index, a plain integer.

    Raises
    ------
    ValidationError
        If ``value`` is not a plain non-negative integer.
    """

    value: int

    def __new__(cls, *, value: int) -> Index:
        """Create a container index segment.

        Parameters
        ----------
        value : int
            Non-negative element index, a plain integer.

        Returns
        -------
        Index
            The new segment.

        Raises
        ------
        ValidationError
            If ``value`` is not a plain non-negative integer.
        """
        segment = super().__new__(cls)
        if not _is_int(value):
            raise ValidationError("A container index segment must be an integer")
        if value < 0:
            raise ValidationError("A container index segment must not be negative")
        object.__setattr__(segment, "value", value)
        return segment

    def __init__(self, *, value: int) -> None:
        """Keep the index the segment was created with."""

    def __getnewargs_ex__(
        self,
    ) -> tuple[tuple[object, ...], dict[str, object]]:
        return ((), {"value": self.value})

    def __str__(self) -> str:
        return f"[{_decimal(self.value)}]"


@dataclass(frozen=True, kw_only=True, init=False)
class Key:
    """Position segment that names an entry of a dictionary.

    Attributes
    ----------
    value : str or int
        Dictionary key, a plain string or a plain integer.  The two stay
        distinct.

    Raises
    ------
    ValidationError
        If ``value`` is neither a plain string nor a plain integer.
    """

    value: str | int

    def __new__(cls, *, value: str | int) -> Key:
        """Create a dictionary key segment.

        Parameters
        ----------
        value : str or int
            Dictionary key, a plain string or a plain integer.

        Returns
        -------
        Key
            The new segment.

        Raises
        ------
        ValidationError
            If ``value`` is neither a plain string nor a plain integer.
        """
        segment = super().__new__(cls)
        if type(value) is str or _is_int(value):
            object.__setattr__(segment, "value", value)
            return segment
        raise ValidationError("A dictionary key segment must be a string or an integer")

    def __init__(self, *, value: str | int) -> None:
        """Keep the key the segment was created with."""

    def __getnewargs_ex__(
        self,
    ) -> tuple[tuple[object, ...], dict[str, object]]:
        return ((), {"value": self.value})

    def __str__(self) -> str:
        if isinstance(self.value, str):
            return f"[{_escape_string_key(self.value)}]"
        return f"[{_INTEGER_KEY_PREFIX}{_decimal(self.value)}]"


PositionSegment = Attribute | Index | Key

_SEGMENT_TYPES: Final = (Attribute, Index, Key)


def _segment_order(segment: PositionSegment) -> tuple[int, int, Any]:
    if isinstance(segment, Attribute):
        return (0, 0, segment.name)
    if isinstance(segment, Index):
        return (1, 0, segment.value)
    if isinstance(segment.value, str):
        return (2, 1, segment.value)
    return (2, 0, segment.value)


def _parse_attribute(text: str, start: int) -> tuple[Attribute, int]:
    end = start
    while end < len(text) and text[end] not in ".[":
        end += 1
    name = text[start:end]
    if not name or not name.isidentifier():
        raise ValidationError(
            f"Expected an attribute name at offset {start} in position {text!r}"
        )
    return Attribute(name=name), end


def _parse_string_key(text: str, start: int, bracket: int) -> tuple[str, int]:
    characters: list[str] = []
    position = start + 1
    while position < len(text):
        character = text[position]
        if character == '"':
            return "".join(characters), position + 1
        if character != "\\":
            if ord(character) < 0x20:
                raise ValidationError(
                    f"A control character at offset {position} must be escaped in "
                    f"position {text!r}"
                )
            characters.append(character)
            position += 1
            continue
        if position + 1 >= len(text):
            raise ValidationError(
                f"An escape is not terminated at offset {position} in position {text!r}"
            )
        escape = text[position + 1]
        if escape == "u":
            digits = text[position + 2 : position + 6]
            if len(digits) != 4 or any(
                digit not in "0123456789abcdefABCDEF" for digit in digits
            ):
                raise ValidationError(
                    f"A \\u escape at offset {position} is not four hexadecimal "
                    f"digits in position {text!r}"
                )
            characters.append(chr(int(digits, 16)))
            position += 6
            continue
        mapped = _ESCAPES.get(escape)
        if mapped is None:
            raise ValidationError(
                f"An escape '\\{escape}' at offset {position} is not supported in "
                f"position {text!r}"
            )
        characters.append(mapped)
        position += 2
    raise ValidationError(
        f"A quoted dictionary key at offset {bracket} is not closed in "
        f"position {text!r}"
    )


def _parse_container(text: str, start: int) -> tuple[PositionSegment, int]:
    body = start + 1
    if text.startswith('"', body):
        value, end = _parse_string_key(text, body, start)
        if text[end : end + 1] != "]":
            raise ValidationError(
                f"A dictionary key at offset {start} is not closed by ']' in "
                f"position {text!r}"
            )
        return Key(value=value), end + 1
    integer_key = text.startswith(_INTEGER_KEY_PREFIX, body)
    number_start = body + len(_INTEGER_KEY_PREFIX) if integer_key else body
    match = _SIGNED_DECIMAL.match(text, number_start)
    if match is None:
        raise ValidationError(
            f"Expected a container index, an integer key, or a quoted dictionary "
            f"key at offset {start} in position {text!r}"
        )
    if text[match.end() : match.end() + 1] != "]":
        raise ValidationError(
            f"A container item at offset {start} is not closed by ']' in "
            f"position {text!r}"
        )
    value = _parse_decimal(match.group())
    if integer_key:
        return Key(value=value), match.end() + 1
    if value < 0:
        raise ValidationError(
            f"A container index must not be negative at offset {start} in "
            f"position {text!r}"
        )
    return Index(value=value), match.end() + 1


@total_ordering
class Position:
    """An immutable, hashable path of typed segments in a component tree.

    The root of a tree is the empty position.  Positions compare segment by
    segment: attribute segments sort before index segments, index segments
    sort before key segments, and equal kinds compare their values naturally.
    Within key segments an integer key sorts before a string key.  A position
    sorts before every position that extends it, so the ordering is canonical
    and independent of dictionary insertion order.

    Examples
    --------
    >>> Position().child_attribute("strategy").child_index(0)
    Position('strategy[0]')
    >>> Position().child_key(1)
    Position('[int:1]')
    """

    __slots__ = ("_segments",)
    _segments: tuple[PositionSegment, ...]

    def __new__(cls, *segments: PositionSegment) -> Position:
        """Create a position from typed segments.

        Parameters
        ----------
        *segments : PositionSegment
            Attribute, Index, and Key segments ordered from the root.

        Returns
        -------
        Position
            The new position.

        Raises
        ------
        ValidationError
            If a segment is not exactly an Attribute, Index, or Key value.
        """
        position = super().__new__(cls)
        parts = tuple(segments)
        if any(type(segment) not in _SEGMENT_TYPES for segment in parts):
            raise ValidationError(
                "Position segments must be Attribute, Index, or Key values"
            )
        object.__setattr__(position, "_segments", parts)
        return position

    def __init__(self, *segments: PositionSegment) -> None:
        """Keep the segments the position was created with."""

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("Positions are immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("Positions are immutable")

    def __reduce__(self) -> tuple[type[Position], tuple[PositionSegment, ...]]:
        return (type(self), self._segments)

    @classmethod
    def root(cls) -> Position:
        """Return the empty position at the root of a component tree."""
        return cls()

    @classmethod
    def from_segments(cls, segments: Iterable[PositionSegment]) -> Position:
        """Build a position from an iterable of typed segments."""
        return cls(*tuple(segments))

    @classmethod
    def parse(cls, text: str) -> Position:
        r"""Parse a position written in the text syntax.

        Parameters
        ----------
        text : str
            A position written as dotted attribute names with container items
            in brackets, or the empty string for the root.

        Returns
        -------
        Position
            The parsed position.

        Raises
        ------
        ValidationError
            If ``text`` is not a valid position.

        Notes
        -----
        An attribute name is a Python identifier.  A container item is a
        non-negative index ``[0]``, an integer key ``[int:1]`` or ``[int:-1]``,
        or a string key in double quotes.  A string key accepts the JSON
        escapes ``\"``, ``\\``, ``\/``, ``\b``, ``\f``, ``\n``, ``\r``,
        ``\t``, and ``\uXXXX``; a raw control character must be escaped.
        """
        if not isinstance(text, str):
            raise ValidationError("A position must be parsed from a string")
        if text == "":
            return cls()
        segments: list[PositionSegment] = []
        index = 0
        first = True
        while index < len(text):
            character = text[index]
            if character == "[":
                segment, index = _parse_container(text, index)
            elif character == ".":
                if first:
                    raise ValidationError(
                        f"A position cannot start with '.' in position {text!r}"
                    )
                segment, index = _parse_attribute(text, index + 1)
            elif first:
                segment, index = _parse_attribute(text, index)
            else:
                raise ValidationError(
                    f"Expected '.' or '[' at offset {index} in position {text!r}"
                )
            segments.append(segment)
            first = False
        return cls(*segments)

    @property
    def parts(self) -> tuple[PositionSegment, ...]:
        """Return the typed segments of this position in order."""
        return self._segments

    @property
    def parent(self) -> Position | None:
        """Return the position one segment closer to the root, or ``None``."""
        if not self._segments:
            return None
        return Position(*self._segments[:-1])

    def child(self, segment: PositionSegment) -> Position:
        """Return the position of a child reached through ``segment``."""
        return Position(*self._segments, segment)

    def child_attribute(self, name: str) -> Position:
        """Return the position of a child held in attribute ``name``."""
        return self.child(Attribute(name=name))

    def child_index(self, value: int) -> Position:
        """Return the position of the element at ``value`` in a container."""
        return self.child(Index(value=value))

    def child_key(self, value: str | int) -> Position:
        """Return the position of the entry ``value`` in a dictionary."""
        return self.child(Key(value=value))

    def is_ancestor_of(self, other: Position) -> bool:
        """Return whether this position is a strict ancestor of ``other``."""
        if not isinstance(other, Position):
            raise ValidationError("Ancestry is defined between positions")
        return len(self._segments) < len(other._segments) and (
            other._segments[: len(self._segments)] == self._segments
        )

    def __len__(self) -> int:
        return len(self._segments)

    def __str__(self) -> str:
        rendered = ""
        for index, segment in enumerate(self._segments):
            if isinstance(segment, Attribute):
                rendered += segment.name if index == 0 else f".{segment.name}"
            else:
                rendered += str(segment)
        return rendered

    def __repr__(self) -> str:
        return f"Position({str(self)!r})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Position):
            return NotImplemented
        return self._segments == other._segments

    def __hash__(self) -> int:
        return hash(self._segments)

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Position):
            return NotImplemented
        return tuple(map(_segment_order, self._segments)) < tuple(
            map(_segment_order, other._segments)
        )


_publish_public_module("saealib.core", [Attribute, Index, Key, Position])

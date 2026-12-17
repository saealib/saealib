from __future__ import annotations

from collections.abc import Iterator, Mapping

from saealib._preparation_vocabulary import (
    ASSUMPTION_KEYS,
    AssumptionDescriptor,
    register_assumption,
    validate_assumption_name,
)
from saealib.exceptions import ValidationError

__all__ = [
    "ASSUMPTION_KEYS",
    "AssumptionDescriptor",
    "AssumptionSet",
    "register_assumption",
    "validate_assumption_name",
]


class AssumptionSet(Mapping[str, bool]):
    """Map declared assumptions while supplying unaware defaults."""

    __slots__ = ("_values",)

    def __init__(self, values: Mapping[str, bool] | None = None) -> None:
        if values is None:
            values = {}
        if not isinstance(values, Mapping):
            raise ValidationError("AssumptionSet values must be a mapping")
        copied: dict[str, bool] = {}
        for name, value in values.items():
            validate_assumption_name(name)
            if not isinstance(value, bool):
                raise ValidationError("Assumption values must be booleans")
            copied[name] = value
        self._values = copied

    @classmethod
    def empty(cls) -> AssumptionSet:
        """Return an empty assumption set."""
        return cls()

    def __getitem__(self, name: str) -> bool:
        if name in self._values:
            return self._values[name]
        descriptor = ASSUMPTION_KEYS.get(name)
        if descriptor is None:
            raise KeyError(name)
        return descriptor.unaware_default

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AssumptionSet):
            return NotImplemented
        return self._values == other._values

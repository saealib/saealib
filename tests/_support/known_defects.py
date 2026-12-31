"""Known wrong behaviours and the configurations that show them."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Defect:
    """One wrong behaviour, its configuration condition, and failure."""

    name: str
    sentence: str
    failure_type: type[BaseException]
    markers: tuple[str, ...]
    condition: Callable[[Mapping[str, Any]], bool] = field(compare=False)

    def matches(self, config: Mapping[str, Any]) -> bool:
        return bool(self.condition(config))

    def matches_error(self, error: BaseException) -> bool:
        return type(error) is self.failure_type and all(
            marker in str(error) for marker in self.markers
        )


DEFECTS: tuple[Defect, ...] = ()


def matching_defects(config: Mapping[str, Any]) -> tuple[Defect, ...]:
    return tuple(item for item in DEFECTS if item.matches(config))


def failure_defect(config: Mapping[str, Any], error: BaseException) -> Defect | None:
    for item in matching_defects(config):
        if item.matches_error(error):
            return item
    return None

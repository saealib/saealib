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


DEFECTS: tuple[Defect, ...] = (
    Defect(
        "low_fidelity_rows_marked_true",
        "low-fidelity rows are stored in the archive with objective_source true",
        AssertionError,
        ("fidelity 0 value was stored as true",),
        condition=lambda c: bool(c.get("fidelity_evaluator")),
    ),
    Defect(
        "pso_drops_generation_on_missing_row",
        (
            "PSO drops a whole generation with its successful rows when one row of "
            "the request is missing"
        ),
        AssertionError,
        ("PSO generation with a missing row",),
        condition=lambda c: c.get("algorithm") == "pso"
        and c.get("failing_rows") == "missing_row",
    ),
    Defect(
        "process_joblib_fails_whole_request",
        (
            "process Joblib drops every surviving row of a request when one row "
            "raises an exception"
        ),
        AssertionError,
        ("process Joblib dropped surviving rows",),
        condition=lambda c: bool(c.get("process_joblib")),
    ),
)


def matching_defects(config: Mapping[str, Any]) -> tuple[Defect, ...]:
    return tuple(item for item in DEFECTS if item.matches(config))


def failure_defect(config: Mapping[str, Any], error: BaseException) -> Defect | None:
    for item in matching_defects(config):
        if item.matches_error(error):
            return item
    return None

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


@dataclass(frozen=True)
class StateObservation:
    """Measured result for a state operation without an approved expectation."""

    component: str
    operation: str
    input_value: str
    result: str


STATE_OBSERVATIONS: tuple[StateObservation, ...] = (
    StateObservation(
        "ConvertedArgumentMutation",
        "copy, deepcopy, pickle, and spec rebuild",
        "constructor amount 70 produces amount 0.7",
        "all four operations preserve amount 0.7",
    ),
    StateObservation(
        "ConvertedArgumentMutation",
        "change another undeclared setting",
        "amount 0.7 and setting 1; request setting 2",
        "rebuilt amount 0.006999999999999999 and setting 2",
    ),
    StateObservation(
        "Global, Local, and Single with targets",
        "spec export",
        "manager contains fit_scope and rows children",
        "to_spec raises ValidationError because fit_scope and rows are not "
        "constructor arguments",
    ),
    StateObservation(
        "PositionalOnlyMutation",
        "spec round trip",
        "shift 3.0",
        "spec build succeeds and restores shift 3.0",
    ),
    StateObservation(
        "RenamedArgumentMutation",
        "spec round trip",
        "amount 1.75 stored as stored",
        "spec build succeeds and restores stored 1.75",
    ),
    StateObservation(
        "DefaultStateMutation",
        "enum default spec round trip",
        "Marker.DEFAULT",
        "spec build succeeds and restores Marker.DEFAULT",
    ),
    StateObservation(
        "ObjectDefaultMutation",
        "default object spec build",
        "opaque builtins.object marker",
        "build_from_spec raises ValidationError: builtins.object cannot be "
        "rebuilt from a spec",
    ),
    StateObservation(
        "DefaultChildMutation",
        "default child spec round trip",
        "child calls 1",
        "spec build succeeds with a distinct child whose calls value is 0",
    ),
    StateObservation(
        "ChildResetMutation",
        "change an undeclared setting",
        "constructor child is stored as child_state",
        "the change is refused because constructor argument child has no "
        "readable public attribute",
    ),
    StateObservation(
        "DataclassStateMutation",
        "change label after one mutation call",
        "label dataclass and count 1",
        "label is changed; the rebuild resets count before the next call, "
        "which leaves count at 1",
    ),
)


DEFECTS: tuple[Defect, ...] = ()


def matching_defects(config: Mapping[str, Any]) -> tuple[Defect, ...]:
    return tuple(item for item in DEFECTS if item.matches(config))


def failure_defect(config: Mapping[str, Any], error: BaseException) -> Defect | None:
    for item in matching_defects(config):
        if item.matches_error(error):
            return item
    return None

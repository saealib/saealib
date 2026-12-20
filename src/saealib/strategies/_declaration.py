"""Private helpers for resolving shareable strategy declarations."""

from __future__ import annotations

from collections.abc import Mapping
from copy import copy
from typing import Any

from saealib.pipeline import Branch, Loop, Pipeline, PipelineEntry, Repeat, Stage


class _StageDefaults(dict):
    def __init__(self, selections: list[tuple[str, str, object, str]] | None) -> None:
        super().__init__()
        self.selections = selections

    def record_fallback(
        self, slot: str, role: str, component: object, reason: str
    ) -> None:
        if self.selections is not None:
            self.selections.append((slot, role, component, reason))


def resolve_declaration(
    entry: PipelineEntry,
    bindings: Mapping[str, object],
    selections: list[tuple[str, str, object, str]] | None = None,
) -> PipelineEntry:
    """Resolve each component reference from one binding snapshot."""
    return _resolve_entry(entry, bindings, _StageDefaults(selections))


def _resolve_entry(
    entry: Any,
    bindings: Mapping[str, object],
    defaults: _StageDefaults,
) -> Any:
    if isinstance(entry, Pipeline):
        return Pipeline(
            [_resolve_entry(step, bindings, defaults) for step in entry.steps],
            name=entry.name,
            label=entry.label,
            notation=entry.notation,
        )
    if isinstance(entry, Repeat):
        return Repeat(
            _resolve_entry(entry.body, bindings, defaults), entry.count, name=entry.name
        )
    if isinstance(entry, Loop):
        return Loop(
            _resolve_entry(entry.body, bindings, defaults),
            until=entry.until,
            name=entry.name,
        )
    if isinstance(entry, Branch):
        return Branch(
            entry.condition,
            then=_resolve_entry(entry.then, bindings, defaults),
            else_=(
                _resolve_entry(entry.else_, bindings, defaults)
                if entry.else_ is not None
                else None
            ),
            name=entry.name,
        )
    if isinstance(entry, Stage):
        return resolve_stage(entry, bindings, defaults)
    return entry


def _copy_own_value(value: Any) -> Any:
    if isinstance(value, list):
        return [_copy_own_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _copy_own_value(item) for key, item in value.items()}
    if isinstance(value, set):
        return set(value)
    return value


def _copy_declared_state(stage: Stage) -> Stage:
    resolved = copy(stage)
    resolved.__dict__ = {
        name: _copy_own_value(value) for name, value in stage.__dict__.items()
    }
    return resolved


def resolve_stage(
    stage: Stage,
    bindings: Mapping[str, object],
    defaults: _StageDefaults,
) -> Stage:
    """Copy and resolve one Stage without mutating its declaration."""
    if getattr(stage, "_refs", ()):
        fresh = stage._resolve_stage(bindings, defaults)
        resolved = _copy_declared_state(stage)
        resolved.__dict__.update(
            {
                name: value
                for name, value in fresh.__dict__.items()
                if name != "stages" or not stage.stages
            }
        )
    else:
        resolved = _copy_declared_state(stage)
    boundary = getattr(stage, "execution_boundary", "transaction")
    if boundary != "transaction":
        resolved.execution_boundary = boundary
    if resolved is not stage and resolved.stages:
        resolved.stages = [
            resolve_stage(child, bindings, defaults) for child in resolved.stages
        ]
    return resolved

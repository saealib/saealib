"""Preparation check for the replacement diagnostics components report."""

from __future__ import annotations

from typing import Any

from saealib.diagnostics import Diagnostic
from saealib.execution._optimization_parts import _OptimizationPart
from saealib.execution.commit import _component_replacement_diagnostics


def _replacement_checks(
    part: _OptimizationPart, problem: Any
) -> tuple[Diagnostic, ...]:
    """Return the replacement diagnostics of every component in the part."""
    return tuple(
        diagnostic
        for position in part.positions
        for diagnostic in _component_replacement_diagnostics(
            part.tree[position], position, problem, None
        )
    )

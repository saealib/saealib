"""Preparation check for the problem hooks components report."""

from __future__ import annotations

from saealib.component._bindings import _binding_of
from saealib.diagnostics import Diagnostic
from saealib.execution._optimization_parts import _OptimizationPart
from saealib.execution.commit import _component_problem_diagnostics
from saealib.problem._view import ProblemView


def _problem_hook_checks(
    part: _OptimizationPart,
    problem_view: ProblemView,
) -> tuple[Diagnostic, ...]:
    """Return the problem-hook diagnostics of every component in the part."""
    diagnostics: list[Diagnostic] = []
    for position in part.positions:
        component = part.tree[position]
        binding = _binding_of(component)
        view = (
            binding.problem
            if binding is not None and binding.problem is not None
            else problem_view
        )
        diagnostics.extend(
            _component_problem_diagnostics(component, position, view, None)
        )
    return tuple(diagnostics)

"""The error-only preparation validation entry."""

from __future__ import annotations

from _support.component_fixtures import PropertyCheckingInitializer
from _support.problems import optional_constraint_sphere_problem
from _support.strategy_builders import diagnostics_root, individual_strategy

from saealib.component.position import Position
from saealib.diagnostics import ContractPath, Diagnostic, Severity
from saealib.execution.preparation import _checks, validate_preparation


def test_validate_entry_returns_only_error_diagnostic_strings(monkeypatch) -> None:
    error = Diagnostic(
        severity=Severity.ERROR,
        code="missing_required_component",
        message="missing component",
        path=Position.parse("strategy"),
    )
    warning = Diagnostic(
        severity=Severity.WARNING,
        code="incompatible_representation",
        message="warning",
        path=ContractPath(components=("evaluator",)),
    )
    info = Diagnostic(
        severity=Severity.INFO,
        code="component_binding_selected",
        message="info",
        path=ContractPath(components=("strategy",)),
    )

    def check(part):
        del part
        return [info, warning, error]

    monkeypatch.setattr(_checks, "_CHECKS", (*_checks._CHECKS, check))
    problem = optional_constraint_sphere_problem()
    root = diagnostics_root(individual_strategy(problem))

    issues = validate_preparation(root, problem)

    assert issues == [str(error)]


def test_validate_entry_returns_no_issues_for_information_and_warnings() -> None:
    problem = optional_constraint_sphere_problem()
    root = diagnostics_root(
        individual_strategy(problem), PropertyCheckingInitializer(8, 5)
    )

    assert validate_preparation(root, problem) == []

"""Registered preparation checks and the evaluator check."""

from __future__ import annotations

from _support.problems import optional_constraint_sphere_problem
from _support.strategy_builders import diagnostics_root, individual_strategy

from saealib.diagnostics import ContractPath, Diagnostic, Severity
from saealib.evaluators import SerialEvaluator
from saealib.execution._optimization_parts import _OptimizationPart
from saealib.execution.preparation import (
    _checks,
    _components,
    preparation_diagnostics,
    validate_preparation,
)
from saealib.problem import Problem


def test_registered_check_receives_part(monkeypatch) -> None:
    diagnostic = Diagnostic(
        severity=Severity.WARNING,
        code="incompatible_representation",
        message="registered check",
        path=ContractPath(components=("evaluator",)),
    )
    calls: list[_OptimizationPart] = []

    def check(part: _OptimizationPart) -> tuple[Diagnostic, ...]:
        calls.append(part)
        return (diagnostic,)

    monkeypatch.setattr(_checks, "_CHECKS", (check,))
    problem = optional_constraint_sphere_problem()
    root = diagnostics_root(individual_strategy(problem))

    tree, diagnostics = preparation_diagnostics(root, problem)

    assert len(calls) == 1
    called_part = calls[0]
    assert called_part.tree is tree
    assert called_part.positions == tuple(tree)
    assert tree.root is root
    assert diagnostic in diagnostics
    assert sum(item == diagnostic for item in diagnostics) == 1


def test_registered_problem_check_receives_part_and_problem(monkeypatch) -> None:
    diagnostic = Diagnostic(
        severity=Severity.WARNING,
        code="incompatible_representation",
        message="registered problem check",
        path=ContractPath(components=("problem",)),
    )
    calls: list[tuple[_OptimizationPart, Problem]] = []

    def check(part: _OptimizationPart, problem: Problem) -> tuple[Diagnostic, ...]:
        calls.append((part, problem))
        return (diagnostic,)

    monkeypatch.setattr(_checks, "_PROBLEM_CHECKS", (check,))
    problem = optional_constraint_sphere_problem()
    root = diagnostics_root(individual_strategy(problem))

    tree, diagnostics = preparation_diagnostics(root, problem)

    assert len(calls) == 1
    called_part, called_problem = calls[0]
    assert called_part.tree is tree
    assert called_part.positions == tuple(tree)
    assert called_problem is problem
    assert tree.root is root
    assert diagnostic in diagnostics
    assert sum(item == diagnostic for item in diagnostics) == 1


def test_validate_entry_passes_evaluator_to_evaluator_check(monkeypatch) -> None:
    diagnostic = Diagnostic(
        severity=Severity.ERROR,
        code="inconsistent_evaluator_lifecycle",
        message="inconsistent lifecycle",
        path=ContractPath(components=("evaluator",)),
    )
    seen: list[object] = []

    def check(evaluator):
        seen.append(evaluator)
        return (diagnostic,)

    monkeypatch.setattr(_components, "_evaluator_diagnostics", check)
    problem = optional_constraint_sphere_problem()
    root = diagnostics_root(individual_strategy(problem))
    evaluator = SerialEvaluator()

    issues = validate_preparation(root, problem, evaluator=evaluator)

    assert seen == [evaluator]
    assert issues == [str(diagnostic)]

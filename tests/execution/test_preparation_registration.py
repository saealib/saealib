"""Registered preparation checks and the evaluator argument."""

from __future__ import annotations

from test_individual_based_runtime import _ib, _problem
from test_preparation_diagnostics import _root

from saealib.diagnostics import ContractPath, Diagnostic, Severity
from saealib.execution.evaluator import SerialEvaluator
from saealib.execution.preparation import (
    _checks,
    preparation_diagnostics,
    validate_preparation,
)


def test_registered_check_receives_tree_problem_and_evaluator(monkeypatch) -> None:
    diagnostic = Diagnostic(
        severity=Severity.WARNING,
        code="incompatible_representation",
        message="registered check",
        path=ContractPath(components=("evaluator",)),
    )
    calls: list[tuple[object, object, object]] = []

    def check(tree, problem, evaluator):
        calls.append((tree, problem, evaluator))
        return (diagnostic,)

    monkeypatch.setattr(_checks, "_CHECKS", (check,))
    problem = _problem()
    root = _root(_ib(problem))
    evaluator = SerialEvaluator()

    tree, diagnostics = preparation_diagnostics(root, problem, evaluator=evaluator)

    assert len(calls) == 1
    called_tree, called_problem, called_evaluator = calls[0]
    assert called_tree is tree
    assert called_problem is problem
    assert called_evaluator is evaluator
    assert tree.root is root
    assert diagnostic in diagnostics
    assert sum(item == diagnostic for item in diagnostics) == 1


def test_validate_entry_passes_evaluator_to_registered_check(monkeypatch) -> None:
    diagnostic = Diagnostic(
        severity=Severity.ERROR,
        code="inconsistent_evaluator_lifecycle",
        message="inconsistent lifecycle",
        path=ContractPath(components=("evaluator",)),
    )
    seen: list[object] = []

    def check(tree, problem, evaluator):
        del tree, problem
        seen.append(evaluator)
        return (diagnostic,)

    monkeypatch.setattr(_checks, "_CHECKS", (check,))
    problem = _problem()
    root = _root(_ib(problem))
    evaluator = SerialEvaluator()

    issues = validate_preparation(root, problem, evaluator=evaluator)

    assert seen == [evaluator]
    assert issues == [str(diagnostic)]

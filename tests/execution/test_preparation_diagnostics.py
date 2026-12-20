"""The preparation entry's diagnostics, ordering, and path conventions."""

from __future__ import annotations

import pytest
from test_individual_based_runtime import (
    _genome_algorithm,
    _ib,
    _permutation_problem,
    _problem,
)
from test_pre_selection_runtime import _ps

from saealib import max_gen
from saealib.component.position import Position
from saealib.diagnostics import ContractPath, Diagnostic, Severity
from saealib.exceptions import ConfigurationError
from saealib.execution.driving import Optimizer
from saealib.execution.initializer import RandomInitializer as DrivenRandom
from saealib.execution.preparation import _checks, preparation_diagnostics


class _PropertyInitializer(DrivenRandom):
    @property
    def hidden(self) -> None:
        return None


def _root(strategy, initializer=None):
    return Optimizer(
        strategy=strategy,
        initializer=DrivenRandom(8, 5) if initializer is None else initializer,
        termination=max_gen(2),
    )


def test_entry_returns_tree_diagnostics_and_feature_encoder_diagnostics() -> None:
    ib_problem = _problem()
    ib_root = _root(_ib(ib_problem), _PropertyInitializer(8, 5))

    ib_tree, ib_diagnostics = preparation_diagnostics(ib_root, ib_problem)

    assert ib_tree.root is ib_root
    assert (
        "uninferable_attribute",
        Severity.WARNING,
        Position.parse("initializer"),
    ) in [(item.code, item.severity, item.path) for item in ib_diagnostics]
    ib_defaults = [
        item
        for item in ib_diagnostics
        if item.code == "feature_encoder_default_selected"
    ]
    assert [(item.severity, item.path) for item in ib_defaults] == [
        (
            Severity.INFO,
            Position.parse("strategy"),
        )
    ]
    assert ib_diagnostics == preparation_diagnostics(ib_root, ib_problem)[1]
    assert len(ib_diagnostics) == len(set(ib_diagnostics))

    ps_problem = _permutation_problem()
    ps_root = _root(_ps(ps_problem, algorithm=_genome_algorithm(ps_problem)))

    ps_tree, ps_diagnostics = preparation_diagnostics(ps_root, ps_problem)

    assert ps_tree.root is ps_root
    ps_defaults = [
        item
        for item in ps_diagnostics
        if item.code == "feature_encoder_default_selected"
    ]
    assert [(item.severity, item.path) for item in ps_defaults] == [
        (
            Severity.WARNING,
            Position.parse("strategy"),
        )
    ]
    assert "explicit choice is recommended" in ps_defaults[0].message


def test_entry_orders_diagnostics_canonically_and_removes_exact_duplicates(
    monkeypatch,
) -> None:
    strategy_position = Position.parse("strategy")
    strategy_path = ContractPath(components=("strategy",))
    encoder_path = ContractPath(components=("strategy", "feature_encoder"))
    evaluator_path = ContractPath(components=("evaluator",))
    problem_path = ContractPath(components=("problem",))
    late = Diagnostic(
        severity=Severity.INFO,
        code="component_binding_selected",
        message="late",
        path=strategy_path,
    )
    another_late = Diagnostic(
        severity=Severity.INFO,
        code="component_binding_selected",
        message="another late",
        path=strategy_path,
    )
    encoder = Diagnostic(
        severity=Severity.WARNING,
        code="feature_encoder_default_selected",
        message="encoder",
        path=encoder_path,
    )
    missing = Diagnostic(
        severity=Severity.ERROR,
        code="missing_required_component",
        message="missing",
        path=strategy_position,
    )
    warning_by_code = Diagnostic(
        severity=Severity.WARNING,
        code="cannot_verify_direction_length",
        message="zz warning code",
        path=strategy_position,
    )
    warning_code = Diagnostic(
        severity=Severity.WARNING,
        code="incompatible_representation",
        message="aa warning code",
        path=strategy_position,
    )
    strategy_info = Diagnostic(
        severity=Severity.INFO,
        code="component_binding_selected",
        message="strategy info",
        path=strategy_position,
    )
    related_late = Diagnostic(
        severity=Severity.WARNING,
        code="incompatible_representation",
        message="related tie",
        path=evaluator_path,
        related=(evaluator_path,),
    )
    related_early = Diagnostic(
        severity=Severity.WARNING,
        code="incompatible_representation",
        message="related tie",
        path=evaluator_path,
        related=(strategy_position,),
    )
    resolution_late = Diagnostic(
        severity=Severity.INFO,
        code="component_binding_selected",
        message="resolution tie",
        path=problem_path,
        resolutions=("z",),
    )
    resolution_early = Diagnostic(
        severity=Severity.INFO,
        code="component_binding_selected",
        message="resolution tie",
        path=problem_path,
        resolutions=("a",),
    )

    def check(part):
        del part
        return [
            late,
            encoder,
            related_late,
            missing,
            warning_code,
            resolution_late,
            late,
            another_late,
            strategy_info,
            warning_by_code,
            related_early,
            resolution_early,
        ]

    monkeypatch.setattr(_checks, "_CHECKS", (check,))
    problem = _problem()
    root = _root(_ib(problem), _PropertyInitializer(8, 5))

    tree, first = preparation_diagnostics(root, problem)
    _, second = preparation_diagnostics(root, problem)

    assert tree.root is root
    assert first == second
    assert len(first) == len(set(first))
    assert sum(item == late for item in first) == 1
    selected = [
        (
            item.message,
            item.code,
            item.severity,
            item.path,
            item.related,
            item.resolutions,
        )
        for item in first
        if item.message
        in {
            "missing",
            "zz warning code",
            "aa warning code",
            "strategy info",
            "another late",
            "late",
            "encoder",
            "related tie",
            "resolution tie",
        }
    ]
    assert selected == [
        (
            "missing",
            "missing_required_component",
            Severity.ERROR,
            strategy_position,
            (),
            (),
        ),
        (
            "zz warning code",
            "cannot_verify_direction_length",
            Severity.WARNING,
            strategy_position,
            (),
            (),
        ),
        (
            "aa warning code",
            "incompatible_representation",
            Severity.WARNING,
            strategy_position,
            (),
            (),
        ),
        (
            "strategy info",
            "component_binding_selected",
            Severity.INFO,
            strategy_position,
            (),
            (),
        ),
        (
            "related tie",
            "incompatible_representation",
            Severity.WARNING,
            evaluator_path,
            (strategy_position,),
            (),
        ),
        (
            "related tie",
            "incompatible_representation",
            Severity.WARNING,
            evaluator_path,
            (evaluator_path,),
            (),
        ),
        (
            "resolution tie",
            "component_binding_selected",
            Severity.INFO,
            problem_path,
            (),
            ("a",),
        ),
        (
            "resolution tie",
            "component_binding_selected",
            Severity.INFO,
            problem_path,
            (),
            ("z",),
        ),
        (
            "another late",
            "component_binding_selected",
            Severity.INFO,
            strategy_path,
            (),
            (),
        ),
        (
            "late",
            "component_binding_selected",
            Severity.INFO,
            strategy_path,
            (),
            (),
        ),
        (
            "encoder",
            "feature_encoder_default_selected",
            Severity.WARNING,
            encoder_path,
            (),
            (),
        ),
    ]


def test_tree_inference_errors_propagate_as_configuration_errors() -> None:
    problem = _problem()
    root = _root(_ib(problem))
    root.strategy.duplicate = root.strategy.surrogate_manager

    with pytest.raises(ConfigurationError) as caught:
        preparation_diagnostics(root, problem)

    assert [item.code for item in caught.value.diagnostics] == [
        "duplicate_component_placement"
    ]

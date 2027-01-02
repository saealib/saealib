"""Runtime refusals and opt-outs for population-change declarations."""

from __future__ import annotations

import warnings
from typing import Any, cast

import pytest
from _support.composite_optimizers import RelayOptimizer
from _support.problems import branch_sphere_problem
from _support.scripted_evaluators import ScriptedEvaluator
from _support.strategy_builders import GA_OPERATOR_FIELDS, baseline_ga

from saealib import (
    Optimizer,
    max_gen,
)
from saealib.algorithm import GA
from saealib.exceptions import ConfigurationError
from saealib.initializer import Random
from saealib.strategy import Direct


def _plain_ga(problem: Any) -> GA:
    base = baseline_ga(problem)
    fields = {name: getattr(base, name) for name in GA_OPERATOR_FIELDS}

    class Observed(GA):
        def __init__(self) -> None:
            super().__init__(**fields)
            self.calls = 0
            self.running = 0

        def ask(
            self,
            population: Any,
            archive: Any,
            *,
            n_offspring: Any,
            comparator: Any,
        ) -> Any:
            self.calls += 1
            self.running += 1
            return super().ask(
                population,
                archive,
                n_offspring=n_offspring,
                comparator=comparator,
            )

    return Observed()


def _receive_root(
    problem: Any,
    algorithm: GA,
    attribute: str,
    value: Any,
) -> RelayOptimizer:
    child = Optimizer(
        problem.derive(),
        strategy=Direct(1, algorithm=algorithm),
        initializer=Random(2, 2),
        termination=max_gen(4),
    )

    def action(target: Optimizer, step: int) -> None:
        if step != 2:
            return
        target.receive([1.0, 2.0], target="population")
        strategy = target.strategy
        assert strategy is not None
        object.__setattr__(strategy.algorithm, attribute, value)

    return RelayOptimizer(child, action=action, problem=problem)


@pytest.mark.parametrize(
    ("attribute", "value", "code"),
    (
        (
            "on_population_change",
            cast(Any, 3),
            "invalid_population_change_declaration",
        ),
        (
            "accepts_population_change",
            cast(Any, "no"),
            "invalid_population_change_declaration",
        ),
    ),
)
def test_invalid_population_change_attributes_raise_at_notification(
    attribute: str,
    value: Any,
    code: str,
    checked_runtime: Any,
) -> None:
    problem = branch_sphere_problem()
    root = _receive_root(problem, _plain_ga(problem), attribute, value)
    with (
        pytest.raises(ConfigurationError) as raised,
        checked_runtime(root, seed=1, evaluator=ScriptedEvaluator()) as runtime,
    ):
        for _ in range(4):
            runtime.step()
    assert raised.value.code == code
    assert attribute in str(raised.value)


def test_invalid_injected_rows_assumption_raises_at_notification(
    checked_runtime: Any,
) -> None:
    problem = branch_sphere_problem()
    root = _receive_root(
        problem,
        _plain_ga(problem),
        "_assumptions",
        {"population.accepts_injected_rows": "no"},
    )
    with (
        pytest.raises(ConfigurationError) as raised,
        checked_runtime(root, seed=1, evaluator=ScriptedEvaluator()) as runtime,
    ):
        for _ in range(4):
            runtime.step()
    assert raised.value.code == "invalid_assumption_value"
    assert "population.accepts_injected_rows" in str(raised.value)


@pytest.mark.parametrize(
    ("attribute", "value"),
    (
        ("_assumptions", {"population.accepts_injected_rows": False}),
        ("accepts_population_change", False),
    ),
)
def test_declining_population_changes_avoids_the_state_warning(
    attribute: str,
    value: Any,
    checked_runtime: Any,
) -> None:
    problem = branch_sphere_problem()
    root = _receive_root(problem, _plain_ga(problem), attribute, value)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with checked_runtime(root, seed=1, evaluator=ScriptedEvaluator()) as runtime:
            for _ in range(4):
                runtime.step()
    assert not any("keeps running state" in str(item.message) for item in caught)


@pytest.mark.parametrize(
    ("attribute", "value", "code"),
    (
        (
            "_assumptions",
            {"population.accepts_injected_rows": "no"},
            "invalid_assumption_value",
        ),
        (
            "accepts_population_change",
            "no",
            "invalid_population_change_declaration",
        ),
    ),
)
def test_invalid_population_change_declarations_refuse_incoming_rows(
    attribute: str,
    value: Any,
    code: str,
    checked_runtime: Any,
) -> None:
    problem = branch_sphere_problem()
    algorithm = _plain_ga(problem)
    child = Optimizer(
        problem.derive(),
        strategy=Direct(1, algorithm=algorithm),
        initializer=Random(2, 2),
        termination=max_gen(4),
    )

    def action(target: Optimizer, step: int) -> None:
        if step != 2:
            return
        strategy = target.strategy
        assert strategy is not None
        object.__setattr__(strategy.algorithm, attribute, value)
        target.receive([1.0, 2.0], target="population")

    root = RelayOptimizer(child, action=action, problem=problem)
    with (
        pytest.raises(ConfigurationError) as raised,
        checked_runtime(root, seed=1, evaluator=ScriptedEvaluator()) as runtime,
    ):
        for _ in range(5):
            runtime.step()
    assert raised.value.code == code
    assert attribute in str(raised.value)

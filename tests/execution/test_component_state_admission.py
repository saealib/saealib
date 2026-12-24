"""Refusals for portable checkpoints and rows injected into a population."""

from __future__ import annotations

from contextlib import closing
from typing import Any, ClassVar

import numpy as np
import pytest
from _evaluator_limits import _runtime_configured
from _support.collection_helpers import column_values, dense_genomes
from _support.component_fixtures import ChildContainerComponent, NamedChildComponent
from _support.driven_runtimes import ScriptedOptimizer, commit_runtime
from _support.narrowing import root_strategy
from _support.problems import sphere_problem_bounded_by_five
from _support.run_copies import run_copy
from _support.scripted_evaluators import ScriptedEvaluator
from _support.strategy_nodes import ScaledStrategy

from saealib.component.position import Position
from saealib.exceptions import (
    ConfigurationError,
    ReplacementRejectedError,
)
from saealib.execution.commit import (
    ReplaceComponent,
    _AppendEvaluatedRows,
    _AppendUnevaluatedRows,
)
from saealib.execution.driving import StepStatus


class Unsavable(NamedChildComponent):
    """Declare that a portable checkpoint cannot carry its state."""

    _assumptions: ClassVar[dict[str, bool]] = {"state.checkpointable": False}


class ClosedPopulation(NamedChildComponent):
    """Declare that its population does not accept injected rows."""

    _assumptions: ClassVar[dict[str, bool]] = {
        "population.accepts_injected_rows": False
    }


def _evaluated(target: str) -> _AppendEvaluatedRows:
    return _AppendEvaluatedRows(
        dense_genomes([1.0, 1.0]), np.array([[-999.0]]), target=target
    )


def _unevaluated(target: str) -> _AppendUnevaluatedRows:
    return _AppendUnevaluatedRows(dense_genomes([1.0, 1.0]), target=target)


def test_a_portable_run_refuses_a_non_checkpointable_initial_component() -> None:
    node = ScaledStrategy(first=ChildContainerComponent(first=Unsavable()))
    evaluator = ScriptedEvaluator()
    with pytest.raises(ConfigurationError) as raised:
        _runtime_configured(
            ScriptedOptimizer(strategy=node),
            sphere_problem_bounded_by_five(),
            evaluator,
            seed=11,
            portable_checkpointing=True,
        )
    error = raised.value
    assert error.code == "state_not_checkpointable"
    assert error.diagnostics[0].code == "state_not_checkpointable"
    assert error.diagnostics[0].path == Position.parse("strategy.first.first")
    assert evaluator.submitted == []
    assert node.calls == 0


def test_a_non_portable_run_accepts_a_non_checkpointable_component() -> None:
    with closing(
        commit_runtime(
            first=ChildContainerComponent(first=Unsavable()),
            portable_checkpointing=False,
        )
    ) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        replacement = Unsavable()
        runtime.request(ReplaceComponent("strategy.second", replacement))
        assert runtime.step() is StepStatus.ADVANCED
        replacement = run_copy(runtime, replacement)
        assert root_strategy(runtime, ScaledStrategy).second is replacement


def test_a_portable_run_refuses_a_non_checkpointable_replacement() -> None:
    with closing(
        commit_runtime(
            first=ChildContainerComponent(),
            on_rejection="stop",
            portable_checkpointing=True,
        )
    ) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        original = root_strategy(runtime, ScaledStrategy).second
        version = runtime.configuration_version
        published = runtime.optimization.published
        population_rows = len(published.population)
        archive_rows = len(published.archive)
        columns = list(published.population.schema)
        charged = runtime.ledger.charged
        runtime.request(ReplaceComponent("strategy.second", Unsavable()))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        error = raised.value
        assert error.recoverable is True
        assert [item.code for item in error.diagnostics] == ["state_not_checkpointable"]
        assert error.diagnostics[0].path == Position.parse("strategy.second")
        assert error.version == version
        assert runtime.configuration_version == version
        assert runtime.optimization.published is published
        assert root_strategy(runtime, ScaledStrategy).second is original
        assert len(runtime.optimization.published.population) == population_rows
        assert len(runtime.optimization.published.archive) == archive_rows
        assert list(runtime.optimization.published.population.schema) == columns
        assert runtime.ledger.charged == charged


def test_a_portable_refusal_of_a_controller_replacement_names_the_controller() -> None:
    with closing(
        commit_runtime(
            first=ChildContainerComponent(),
            on_rejection="stop",
            portable_checkpointing=True,
        )
    ) as runtime:
        assert runtime.step() is StepStatus.ADVANCED

        class FromController:
            def decide(self, observation: Any) -> list[Any]:
                return [ReplaceComponent("strategy.second", Unsavable())]

        runtime.add_controller(FromController())
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.source == "controller 0 (FromController)"
        assert raised.value.diagnostics[0].code == "state_not_checkpointable"
        assert raised.value.diagnostics[0].path == Position.parse("strategy.second")


def test_an_injected_rows_refusal_names_the_controller_source() -> None:
    with closing(
        commit_runtime(first=ChildContainerComponent(), on_rejection="stop")
    ) as runtime:
        assert runtime.step() is StepStatus.ADVANCED

        class FromController:
            def decide(self, observation: Any) -> list[Any]:
                return [ReplaceComponent("strategy.second", ClosedPopulation())]

        runtime.add_controller(FromController())
        runtime.request(_unevaluated("population"))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.source == "controller 0 (FromController)"
        assert raised.value.diagnostics[0].path == Position.parse("strategy.second")


def test_population_row_requests_are_refused_at_acceptance() -> None:
    with closing(
        commit_runtime(first=ChildContainerComponent(second=ClosedPopulation()))
    ) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        version = runtime.configuration_version
        published = runtime.optimization.published
        population_rows = len(published.population)
        archive_rows = len(published.archive)
        columns = list(published.population.schema)
        charged = runtime.ledger.charged
        for command in (_evaluated("population"), _unevaluated("population")):
            with pytest.raises(ConfigurationError, match=r"strategy\.first\.second"):
                runtime.request(command)
            assert runtime._rows == []
        assert runtime.configuration_version == version
        assert runtime.optimization.published is published
        assert len(runtime.optimization.published.population) == population_rows
        assert len(runtime.optimization.published.archive) == archive_rows
        assert list(runtime.optimization.published.population.schema) == columns
        assert runtime.ledger.charged == charged


@pytest.mark.parametrize("build", [_evaluated, _unevaluated])
def test_archive_row_requests_are_accepted_and_published(build: Any) -> None:
    with closing(
        commit_runtime(first=ChildContainerComponent(second=ClosedPopulation()))
    ) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        runtime.request(build("archive"))
        assert runtime.step() is StepStatus.ADVANCED
        assert any(
            np.array_equal(row, [1.0, 1.0])
            for row in column_values(runtime.optimization.published.archive, "x")
        )


def test_a_pending_population_row_refuses_an_incoming_closed_component() -> None:
    with closing(
        commit_runtime(first=ChildContainerComponent(), on_rejection="stop")
    ) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        original = root_strategy(runtime, ScaledStrategy).second
        version = runtime.configuration_version
        published = runtime.optimization.published
        population_rows = len(published.population)
        archive_rows = len(published.archive)
        columns = list(published.population.schema)
        charged = runtime.ledger.charged
        runtime.request(_unevaluated("population"))
        replacement = ClosedPopulation()
        runtime.request(ReplaceComponent("strategy.second", replacement))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        error = raised.value
        assert error.recoverable is True
        assert [item.code for item in error.diagnostics] == [
            "optimization_takes_no_rows"
        ]
        assert error.diagnostics[0].path == Position.parse("strategy.second")
        assert "ClosedPopulation" in str(error.__cause__)
        assert "population.accepts_injected_rows=False" in str(error.__cause__)
        assert error.version == version
        assert runtime.configuration_version == version
        assert runtime.optimization.published is published
        assert root_strategy(runtime, ScaledStrategy).second is original
        assert len(runtime.optimization.published.population) == population_rows
        assert len(runtime.optimization.published.archive) == archive_rows
        assert list(runtime.optimization.published.population.schema) == columns
        assert runtime.ledger.charged == charged
        assert len(runtime._rows) == 1
        assert isinstance(runtime._rows[0], _AppendUnevaluatedRows)


def test_a_pending_archive_row_accepts_an_incoming_closed_component() -> None:
    with closing(
        commit_runtime(first=ChildContainerComponent(), on_rejection="stop")
    ) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        runtime.request(_unevaluated("archive"))
        replacement = ClosedPopulation()
        runtime.request(ReplaceComponent("strategy.second", replacement))
        assert runtime.step() is StepStatus.ADVANCED
        replacement = run_copy(runtime, replacement)
        assert root_strategy(runtime, ScaledStrategy).second is replacement
        assert any(
            np.array_equal(row, [1.0, 1.0])
            for row in column_values(runtime.optimization.published.archive, "x")
        )

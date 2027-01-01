"""The problem-check hook and restoration hooks of entering components."""

from __future__ import annotations

import warnings
from contextlib import closing
from typing import Any

import pytest
from _evaluator_limits import _runtime_configured
from _support.component_fixtures import ChildContainerComponent
from _support.driven_runtimes import ScriptedOptimizer, commit_runtime
from _support.narrowing import root_strategy
from _support.problems import sphere_problem_bounded_by_five
from _support.run_copies import assert_unbound, run_copy
from _support.scripted_evaluators import ScriptedEvaluator
from _support.strategy_nodes import ScaledStrategy

from saealib.component import Component
from saealib.component.parameters import updates
from saealib.core import Position, ProblemView
from saealib.diagnostics import ContractPath, Diagnostic, Severity
from saealib.exceptions import ConfigurationError, ReplacementRejectedError
from saealib.execution.commit import ReplaceComponent, SetParameter
from saealib.execution.optimizer import (
    Optimizer,
)
from saealib.execution.preparation import preparation_diagnostics, validate_preparation
from saealib.execution.step_status import (
    StepStatus,
)
from saealib.strategy import OptimizationStrategy


class HookRecorder(Component):
    """Return prepared diagnostics and record restoration calls."""

    def __init__(
        self,
        name: str = "recorder",
        diagnostics: Any = (),
        *,
        state: str = "fresh",
        seed: Any = None,
        restore_log: list[str] | None = None,
    ) -> None:
        self.name = name
        self.diagnostics = diagnostics
        self.state = state
        self.seed = seed
        self.restore_log = restore_log
        self.asked: list[tuple[Any, Any]] = []
        self.restore_calls = 0

    def check_problem(self, problem: Any, population_size: Any) -> Any:
        self.asked.append((problem, population_size))
        source = self.diagnostics
        if callable(source):
            return source(problem, population_size)
        return source

    def _restore_construction_state(self) -> None:
        self.state = "restored"
        self.restore_calls += 1
        if self.restore_log is not None:
            self.restore_log.append(self.name)


class Watcher(Component):
    """Observe the entering component when its parameter changes."""

    def __init__(self, callback: Any) -> None:
        self.level = 1
        self.callback = callback
        self.restore_calls = 0

    @updates("level")
    def _level(self, level: int) -> None:
        self.callback()
        self.level = level

    def _restore_construction_state(self) -> None:
        self.restore_calls += 1


def _diagnostic(severity: Severity, code: str, message: str) -> Diagnostic:
    return Diagnostic(
        severity=severity,
        code=code,
        message=message,
        path=ContractPath(components=("algorithm",)),
    )


def test_an_error_hook_diagnostic_rejects_the_replacement_before_publication() -> None:
    asked: list[tuple[Any, Any]] = []

    def mismatch(problem: Any, population_size: Any) -> Any:
        asked.append((problem, population_size))
        return (
            _diagnostic(
                Severity.ERROR,
                "pymoo_pop_size_mismatch",
                "the engine size does not match",
            ),
        )

    replacement = HookRecorder(diagnostics=mismatch)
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
        runtime.request(ReplaceComponent("strategy.second", replacement))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        error = raised.value
        assert error.recoverable is True
        assert [item.code for item in error.diagnostics] == ["pymoo_pop_size_mismatch"]
        assert error.diagnostics[0].path == Position.parse("strategy.second")
        assert error.version == version
        assert runtime.configuration_version == version
        assert runtime.optimization.published is published
        assert root_strategy(runtime, ScaledStrategy).second is original
        assert len(runtime.optimization.published.population) == population_rows
        assert len(runtime.optimization.published.archive) == archive_rows
        assert list(runtime.optimization.published.population.schema) == columns
        assert runtime.ledger.charged == charged
        assert asked == [(runtime.optimization.observation.problem, population_rows)]
        assert replacement.asked == []


def test_a_hook_refusal_of_a_controller_replacement_names_the_controller() -> None:
    replacement = HookRecorder(
        diagnostics=(
            _diagnostic(
                Severity.ERROR,
                "pymoo_pop_size_mismatch",
                "the engine size does not match",
            ),
        )
    )
    with closing(
        commit_runtime(first=ChildContainerComponent(), on_rejection="stop")
    ) as runtime:
        assert runtime.step() is StepStatus.ADVANCED

        class FromController:
            def decide(self, observation: Any) -> list[Any]:
                return [ReplaceComponent("strategy.second", replacement)]

        runtime.add_controller(FromController())
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.source == "controller 0 (FromController)"
        assert raised.value.diagnostics[0].path == Position.parse("strategy.second")


def test_an_info_hook_diagnostic_is_neither_raised_nor_warned() -> None:
    replacement = HookRecorder(
        diagnostics=(
            _diagnostic(
                Severity.INFO,
                "pymoo_pop_size_checked",
                "the engine size is checked",
            ),
        )
    )
    with closing(commit_runtime(first=ChildContainerComponent())) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        version = runtime.configuration_version
        runtime.request(ReplaceComponent("strategy.second", replacement))
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            assert runtime.step() is StepStatus.ADVANCED
        assert [
            item for item in seen if "the engine size is checked" in str(item.message)
        ] == []
        replacement = run_copy(runtime, replacement, changed=("state",))
        assert root_strategy(runtime, ScaledStrategy).second is replacement
        assert runtime.configuration_version == version + 1


def test_a_warning_hook_diagnostic_is_reported_and_the_replacement_is_published() -> (
    None
):
    replacement = HookRecorder(
        diagnostics=(
            _diagnostic(
                Severity.WARNING,
                "pymoo_pop_size_unverified",
                "the engine size is unverified",
            ),
        )
    )
    with closing(commit_runtime(first=ChildContainerComponent())) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        version = runtime.configuration_version
        runtime.request(ReplaceComponent("strategy.second", replacement))
        with pytest.warns(
            RuntimeWarning, match="the engine size is unverified"
        ) as seen:
            assert runtime.step() is StepStatus.ADVANCED
        assert "strategy.second" in str(seen[0].message)
        assert root_strategy(runtime, ScaledStrategy).second is run_copy(
            runtime, replacement, changed=("state",)
        )
        assert runtime.configuration_version == version + 1


def test_a_warning_only_initial_hook_is_not_reported_at_construction() -> None:
    recorder = HookRecorder(
        "warning",
        (
            _diagnostic(
                Severity.WARNING,
                "pymoo_pop_size_unverified",
                "initial hook warning",
            ),
        ),
    )
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        with closing(commit_runtime(first=recorder)) as runtime:
            assert [
                str(item.message)
                for item in seen
                if "initial hook warning" in str(item.message)
            ] == []
            _, diagnostics = preparation_diagnostics(
                runtime.optimization.root, runtime.optimization.problem
            )
            found = [
                item
                for item in diagnostics
                if item.code == "pymoo_pop_size_unverified"
                and item.message == "initial hook warning"
            ]
            assert len(found) == 1
            assert found[0].severity is Severity.WARNING
            assert found[0].path == Position.parse("strategy.first")
            assert len(recorder.asked) == 2
            assert all(
                asked_problem is recorder.problem for asked_problem, _ in recorder.asked
            )
            assert all(asked_size is None for _, asked_size in recorder.asked)


def test_the_hook_receives_the_published_population_row_count() -> None:
    replacement = HookRecorder()
    with closing(commit_runtime(first=ChildContainerComponent())) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        rows = len(runtime.optimization.published.population)
        runtime.request(ReplaceComponent("strategy.second", replacement))
        assert runtime.step() is StepStatus.ADVANCED
        assert replacement.asked == []
        replacement = run_copy(runtime, replacement, changed=("state",))
        assert replacement.asked == [(runtime.optimization.observation.problem, rows)]
        assert replacement.asked[0][0] is replacement.problem


def test_a_replacement_before_the_first_step_receives_no_population_size() -> None:
    replacement = HookRecorder()
    with closing(commit_runtime(first=ChildContainerComponent())) as runtime:
        runtime.request(ReplaceComponent("strategy.second", replacement))
        assert runtime.step() is StepStatus.ADVANCED
        replacement = run_copy(runtime, replacement, changed=("state",))
        assert replacement.asked == [(runtime.optimization.observation.problem, None)]
        assert replacement.asked[0][0] is replacement.problem
        assert root_strategy(runtime, ScaledStrategy).second is replacement


def test_a_construction_error_hook_raises_before_any_trial_or_evaluation() -> None:
    recorder = HookRecorder(
        diagnostics=(
            _diagnostic(
                Severity.ERROR,
                "pristine_copy_unavailable",
                "the construction copy is unavailable",
            ),
        )
    )
    problem = sphere_problem_bounded_by_five()
    node = ScaledStrategy(first=recorder)
    evaluator = ScriptedEvaluator()
    with pytest.raises(ConfigurationError) as raised:
        _runtime_configured(
            ScriptedOptimizer(strategy=node), problem, evaluator, seed=11
        )
    assert raised.value.code == "pristine_copy_unavailable"
    assert raised.value.diagnostics[0].code == "pristine_copy_unavailable"
    assert raised.value.diagnostics[0].path == Position.parse("strategy.first")
    assert len(recorder.asked) == 1
    asked_problem, asked_size = recorder.asked[0]
    assert isinstance(asked_problem, ProblemView)
    assert asked_problem.space is problem.space
    assert asked_size is None
    assert evaluator.submitted == []
    assert node.calls == 0
    assert_unbound(recorder)


def test_preparation_reports_hook_diagnostics_with_positions() -> None:
    problem = sphere_problem_bounded_by_five()
    strategy = OptimizationStrategy()
    strategy.warning = HookRecorder(
        "warning",
        (
            _diagnostic(
                Severity.WARNING,
                "pymoo_pop_size_unverified",
                "hook warning",
            ),
        ),
    )
    strategy.error = HookRecorder(
        "error",
        (
            _diagnostic(
                Severity.ERROR,
                "pymoo_pop_size_mismatch",
                "hook error",
            ),
        ),
    )
    root = Optimizer(strategy=strategy, initializer=None, termination=None)
    _, diagnostics = preparation_diagnostics(root, problem)
    found = {
        item.code: item
        for item in diagnostics
        if item.code in {"pymoo_pop_size_unverified", "pymoo_pop_size_mismatch"}
    }
    assert found["pymoo_pop_size_unverified"].severity is Severity.WARNING
    assert found["pymoo_pop_size_unverified"].path == Position.parse("strategy.warning")
    assert found["pymoo_pop_size_unverified"].message == "hook warning"
    assert found["pymoo_pop_size_mismatch"].severity is Severity.ERROR
    assert found["pymoo_pop_size_mismatch"].path == Position.parse("strategy.error")
    assert found["pymoo_pop_size_mismatch"].message == "hook error"
    for recorder in (strategy.warning, strategy.error):
        assert len(recorder.asked) == 1
        asked_problem, asked_size = recorder.asked[0]
        assert isinstance(asked_problem, ProblemView)
        assert asked_problem.space is problem.space
        assert asked_size is None
    first_view = strategy.warning.asked[0][0]
    assert strategy.error.asked[0][0] is first_view
    assert validate_preparation(root, problem) == [
        str(found["pymoo_pop_size_mismatch"])
    ]
    second_view = strategy.warning.asked[1][0]
    assert strategy.error.asked[1][0] is second_view
    assert second_view is not first_view


def test_restoration_runs_once_for_the_entering_component_before_value_writes() -> None:
    log: list[str] = []
    seen: list[str] = []
    initial = HookRecorder("initial", state="used", restore_log=log)
    candidate = HookRecorder("inserted", state="used", restore_log=log)
    watcher = Watcher(
        lambda: seen.append(root_strategy(runtime, ScaledStrategy).second.state)
    )
    with closing(commit_runtime(first=watcher, second=initial)) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        assert log == []
        runtime.request(ReplaceComponent("strategy.second", candidate))
        runtime.request(SetParameter("strategy.first", "level", 2))
        assert runtime.step() is StepStatus.ADVANCED
        assert candidate.restore_calls == 0
        assert candidate.state == "used"
        original, candidate = (
            candidate,
            run_copy(runtime, candidate, changed=("state", "restore_log")),
        )
        assert (candidate.restore_log, original.restore_log) == (["inserted"], [])
        assert candidate.restore_calls == 1
        assert candidate.state == "restored"
        assert initial.restore_calls == 0
        assert watcher.restore_calls == 0
        assert seen == ["restored"]
        assert root_strategy(runtime, ScaledStrategy).second is candidate


def test_reinserting_the_same_candidate_after_an_abort_restores_the_same_state() -> (
    None
):
    clean_candidate = HookRecorder("inserted", state="used")
    with closing(commit_runtime(first=ChildContainerComponent())) as clean:
        assert clean.step() is StepStatus.ADVANCED
        clean.request(ReplaceComponent("strategy.second", clean_candidate))
        assert clean.step() is StepStatus.ADVANCED
        placed = root_strategy(clean, ScaledStrategy).second
        assert placed is run_copy(clean, clean_candidate, changed=("state",))
        expected = (placed.state, placed.name, placed.seed)
        assert expected == ("restored", "inserted", None)

    log: list[str] = []
    candidate = HookRecorder("inserted", state="used", seed=-1, restore_log=log)
    with closing(
        commit_runtime(first=ChildContainerComponent(), on_rejection="stop")
    ) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        original = root_strategy(runtime, ScaledStrategy).second
        runtime.request(ReplaceComponent("strategy.second", candidate))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.recoverable is True
        assert root_strategy(runtime, ScaledStrategy).second is original
        assert candidate.restore_calls == 0
        assert candidate.state == "used"
        assert log == []
        candidate.seed = None
        runtime.request(ReplaceComponent("strategy.second", candidate))
        assert runtime.step() is StepStatus.ADVANCED
        placed = root_strategy(runtime, ScaledStrategy).second
        assert placed is run_copy(runtime, candidate, changed=("state", "restore_log"))
        assert placed.restore_calls == 1
        assert (placed.state, placed.name, placed.seed) == expected
        assert candidate.state == "used"

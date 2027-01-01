"""Public runtime commands, transitions, and controller rejection."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from saealib import (
    Optimizer,
    Problem,
    ReplaceComponent,
    SetParameter,
    execution,
    max_gen,
)
from saealib.algorithm import GA
from saealib.callback import ConfigurationCommittedEvent
from saealib.comparator import SingleObjective
from saealib.component.position import Position
from saealib.controller import Controller
from saealib.crossover import BLXAlpha
from saealib.evaluation_planner import EvaluateAll
from saealib.exceptions import ReplacementRejectedError
from saealib.feedback import TrueOnly
from saealib.initializer import LHS
from saealib.mutation import Uniform
from saealib.parent_selection import Sequential
from saealib.strategy import Direct
from saealib.survivor_selection import Truncation
from saealib.transition import (
    Chain,
    EvaluatedRows,
    EvaluateRows,
    StagedColumns,
    Transition,
    TransitionContext,
    chain,
)


def _problem() -> Problem:
    return Problem(
        func=lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-4.0, -4.0],
        ub=[4.0, 4.0],
        constraints=[],
    )


def _ga() -> GA:
    return GA(
        crossover=BLXAlpha(prob=0.9, alpha=0.4),
        mutation=Uniform(prob_var=0.1),
        parent_selection=Sequential(),
        survivor_selection=Truncation(),
    )


def _direct() -> Direct:
    return Direct(
        algorithm=_ga(),
        evaluation_planner=EvaluateAll(),
        feedback=TrueOnly(),
    )


class _RecordingTransition(Transition):
    def __init__(self) -> None:
        self.contexts: list[tuple[str, Any]] = []

    def apply(self, tctx: TransitionContext) -> Any:
        self.contexts.append((str(tctx.position), tctx.incoming))
        return iter(())


class _MidRun(Controller):
    def __init__(self, replacement: Any, transition: Transition) -> None:
        self.replacement = replacement
        self.transition = transition

    def decide(self, state: Any) -> list[Any]:
        if state.step == 1:
            return [
                ReplaceComponent(
                    "strategy", self.replacement, transition=self.transition
                )
            ]
        if state.step == 2:
            return [SetParameter("comparator.constraint_rule", "eps_cv", 0.33)]
        return []


def _optimizer() -> Optimizer:
    return Optimizer(
        _problem(),
        strategy=_direct(),
        initializer=LHS(4, 2),
        termination=max_gen(4),
    )


def test_the_public_command_and_transition_families_are_the_driven_ones() -> None:
    import saealib
    from saealib import transition as transition_module
    from saealib.execution import commit

    assert saealib.ReplaceComponent is commit.ReplaceComponent
    assert saealib.SetParameter is commit.SetParameter
    assert execution.ReplaceComponent is commit.ReplaceComponent
    assert execution.SetParameter is commit.SetParameter
    assert saealib.transition is transition_module
    assert transition_module.Transition is Transition
    assert transition_module.TransitionContext is TransitionContext
    assert transition_module.Chain is Chain
    assert transition_module.chain is chain
    assert transition_module.EvaluateRows is EvaluateRows
    assert transition_module.EvaluatedRows is EvaluatedRows
    assert transition_module.StagedColumns is StagedColumns
    for name in (
        "Transition",
        "TransitionContext",
        "Chain",
        "chain",
        "EvaluateRows",
        "EvaluatedRows",
        "StagedColumns",
    ):
        assert name not in saealib.__all__
        assert not hasattr(saealib, name)
    assert not hasattr(saealib, "AlignColumns")
    command = ReplaceComponent("strategy", "value")
    assert command.component == "value"
    assert not hasattr(command, "value")


def test_a_public_transition_runs_on_a_mid_run_replacement_and_retune() -> None:
    transition = _RecordingTransition()
    replacement = _direct()
    runtime = _optimizer().create_runtime(seed=1)
    runtime.add_controller(_MidRun(replacement, transition))
    committed: list[Any] = []
    runtime.callbacks.register(
        ConfigurationCommittedEvent,
        lambda event: committed.extend(change.position for change in event.changes),
    )
    try:
        final = runtime.run()
    finally:
        runtime.close()

    assert [position for position, _ in transition.contexts] == ["strategy"]
    assert any(str(position) == "strategy" for position in committed)
    assert final.comparator.constraint_rule.eps_cv == pytest.approx(0.33)


class _Refusing(Controller):
    def decide(self, state: Any) -> list[Any]:
        del state
        return [SetParameter("strategy", "not_declared", 1)]


class _Retuning(Controller):
    def decide(self, state: Any) -> list[Any]:
        del state
        return [SetParameter("comparator.constraint_rule", "eps_cv", 0.25)]


class _Setting(Controller):
    def __init__(self, position: str, name: str) -> None:
        self.position = position
        self.name = name

    def decide(self, state: Any) -> list[Any]:
        del state
        return [SetParameter(self.position, self.name, 0.1)]


def test_a_refused_controller_command_stops_the_run_and_names_the_controller() -> None:
    runtime = _optimizer().create_runtime(seed=1, on_rejection="stop")
    runtime.add_controller(_Refusing())
    try:
        assert runtime.step().name == "ADVANCED"
        before_version = runtime._runtime.configuration_version
        before_fe = runtime._runtime.optimization.observation.fe
        before_epsilon = float(runtime.optimizer.comparator.constraint_rule.eps_cv)
        before_strategy = runtime.optimizer.strategy
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.source == "controller 0 (_Refusing)"
        assert raised.value.diagnostics
        assert runtime._runtime.configuration_version == before_version
        assert runtime._runtime.optimization.observation.fe == before_fe
        assert float(
            runtime.optimizer.comparator.constraint_rule.eps_cv
        ) == pytest.approx(before_epsilon)
        assert runtime.optimizer.strategy is before_strategy
    finally:
        runtime.close()


def test_a_refused_controller_command_warns_and_keeps_the_published_configuration() -> (
    None
):
    runtime = _optimizer().create_runtime(seed=1, on_rejection="continue")
    runtime.add_controller(_Refusing())
    runtime.add_controller(_Retuning())
    before = runtime.optimizer.strategy
    try:
        assert runtime.step().name == "ADVANCED"
        with pytest.warns(RuntimeWarning, match="refused a command"):
            assert runtime.step().name == "ADVANCED"
        assert runtime.optimizer.strategy is before
        assert runtime.optimizer.comparator.constraint_rule.eps_cv == pytest.approx(
            0.25
        )
    finally:
        runtime.close()


@pytest.mark.parametrize(
    ("position", "name", "code"),
    (
        ("strategy.algorithm.crossover", "probb", "parameter_not_settable"),
        ("strategy.algorithm.crossoverr", "prob", "parameter_target_unplaced"),
        ("strategy.surrogate_manager", "foo", "parameter_target_unplaced"),
    ),
)
@pytest.mark.parametrize("policy", ("continue", "stop"))
def test_a_refused_controller_parameter_path_reports_its_diagnostic(
    position: str, name: str, code: str, policy: str
) -> None:
    runtime = _optimizer().create_runtime(seed=1, on_rejection=policy)
    runtime.add_controller(_Setting(position, name))
    try:
        assert runtime.step().name == "ADVANCED"
        strategy = runtime.optimizer.strategy
        assert strategy is not None
        crossover = strategy.algorithm.crossover
        version = runtime._runtime.configuration_version
        charged = runtime._runtime.optimization.observation.fe
        if policy == "continue":
            with pytest.warns(RuntimeWarning, match="refused a command"):
                assert runtime.step().name == "ADVANCED"
        else:
            with pytest.raises(ReplacementRejectedError) as raised:
                runtime.step()
            error = raised.value
            assert error.recoverable is True
            assert error.source == "controller 0 (_Setting)"
            assert [(d.code, d.path) for d in error.diagnostics] == [
                (code, Position.parse(position))
            ]
            assert runtime._runtime.optimization.observation.fe == charged
        assert runtime.optimizer.strategy is strategy
        assert runtime._runtime.configuration_version == version
        assert crossover.prob == pytest.approx(0.9)
        assert not hasattr(crossover, "probb")
        assert not hasattr(strategy, "surrogate_manager")
    finally:
        runtime.close()


@pytest.mark.parametrize("path", ("request", "pending"))
def test_a_public_comparator_enters_as_an_explicit_comparator_component(
    path: str,
) -> None:
    from saealib.comparator._comparator import _is_framework_default_comparator

    runtime = _optimizer().create_runtime(seed=1)
    replacement = SingleObjective()
    try:
        assert runtime.step().name == "ADVANCED"
        if path == "request":
            runtime.request(ReplaceComponent("comparator", replacement))
        else:
            runtime.optimizer.pending.comparator = replacement
        assert runtime.step().name == "ADVANCED"
        component = runtime.optimizer.comparator
        assert not _is_framework_default_comparator(component)
        assert type(component) is SingleObjective
    finally:
        runtime.close()


def test_rejected_generator_controller_finalizes_within_its_own_consultation() -> None:
    finalized_in: list[str | None] = []

    class _YieldingReject:
        def __init__(self, rt: Any) -> None:
            self._rt = rt

        def decide(self, state: Any) -> Any:
            del state
            try:
                yield SetParameter("comparator", "missing", 0.3)
            finally:
                finalized_in.append(self._rt._runtime._commit.controller_source)
                self._rt.request(
                    SetParameter("comparator.constraint_rule", "eps_cv", 0.77)
                )

    class _Empty:
        def decide(self, state: Any) -> list[Any]:
            del state
            return []

    runtime = _optimizer().create_runtime(seed=1, on_rejection="continue")
    runtime.add_controller(_YieldingReject(runtime))
    runtime.add_controller(_Empty())
    try:
        assert runtime.step().name == "ADVANCED"
        with pytest.warns(RuntimeWarning, match="refused a command"):
            assert runtime.step().name == "ADVANCED"
        assert finalized_in == ["controller 0 (_YieldingReject)"]
        assert float(
            runtime.optimizer.comparator.constraint_rule.eps_cv
        ) == pytest.approx(0.0)
    finally:
        runtime.close()

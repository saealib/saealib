"""Public runtime commands, transitions, and controller rejection."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from saealib import (
    GA,
    Controller,
    CrossoverBLXAlpha,
    DirectStrategy,
    EvaluateAll,
    EvaluationOutcome,
    LHSInitializer,
    MutationUniform,
    Optimizer,
    Problem,
    ReplaceComponent,
    SequentialSelection,
    SetParameter,
    SingleObjectiveComparator,
    StagedColumns,
    Transition,
    TransitionContext,
    TrueOnlyFeedback,
    TruncationSelection,
    execution,
    max_gen,
)
from saealib.callback import ConfigurationCommittedEvent
from saealib.exceptions import ReplacementRejectedError, ValidationError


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
        crossover=CrossoverBLXAlpha(prob=0.9, alpha=0.4),
        mutation=MutationUniform(prob_var=0.1),
        parent_selection=SequentialSelection(),
        survivor_selection=TruncationSelection(),
    )


def _direct() -> DirectStrategy:
    return DirectStrategy(
        algorithm=_ga(),
        evaluation_planner=EvaluateAll(),
        feedback_builder=TrueOnlyFeedback(),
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
            return [SetParameter("comparator", "eps_cv", 0.33)]
        return []


def _optimizer() -> Optimizer:
    return Optimizer(
        _problem(),
        strategy=_direct(),
        initializer=LHSInitializer(4, 2),
        termination=max_gen(4),
    )


def test_the_public_command_and_transition_families_are_the_driven_ones() -> None:
    import saealib
    from saealib.execution import commit, transition

    assert saealib.ReplaceComponent is commit.ReplaceComponent
    assert saealib.SetParameter is commit.SetParameter
    assert execution.ReplaceComponent is commit.ReplaceComponent
    assert execution.SetParameter is commit.SetParameter
    assert saealib.Transition is transition.Transition
    assert saealib.Chain is transition.Chain
    assert saealib.chain is transition.chain
    assert saealib.EvaluateRequest is transition.EvaluateRequest
    assert saealib.TransitionContext is transition.TransitionContext
    assert (
        saealib.EvaluationOutcome is transition.EvaluationOutcome is EvaluationOutcome
    )
    assert saealib.StagedColumns is transition.StagedColumns is StagedColumns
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
    assert final.comparator.eps_cv == pytest.approx(0.33)


def test_an_old_transition_class_is_refused_by_the_public_command() -> None:
    from saealib.transition import Transition as OldTransition

    class Old(OldTransition):
        def apply(self, tctx: Any) -> Any:
            del tctx
            return iter(())

    with pytest.raises(ValidationError):
        ReplaceComponent("strategy", "value", transition=Old())


class _Refusing(Controller):
    def decide(self, state: Any) -> list[Any]:
        del state
        return [SetParameter("strategy", "not_declared", 1)]


class _Retuning(Controller):
    def decide(self, state: Any) -> list[Any]:
        del state
        return [SetParameter("comparator", "eps_cv", 0.25)]


def test_a_refused_controller_command_stops_the_run_and_names_the_controller() -> None:
    runtime = _optimizer().create_runtime(seed=1, on_rejection="stop")
    runtime.add_controller(_Refusing())
    try:
        assert runtime.step().name == "ADVANCED"
        before_version = runtime._runtime.configuration_version
        before_fe = runtime._runtime.optimization.observation.fe
        before_epsilon = float(runtime.optimizer.comparator.eps_cv)
        before_strategy = runtime.optimizer.strategy
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.source == "controller 0 (_Refusing)"
        assert raised.value.diagnostics
        assert runtime._runtime.configuration_version == before_version
        assert runtime._runtime.optimization.observation.fe == before_fe
        assert float(runtime.optimizer.comparator.eps_cv) == pytest.approx(
            before_epsilon
        )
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
        assert runtime.optimizer.comparator.eps_cv == pytest.approx(0.25)
    finally:
        runtime.close()


@pytest.mark.parametrize("path", ("request", "pending"))
def test_a_public_comparator_enters_as_an_explicit_comparator_component(
    path: str,
) -> None:
    from saealib.comparators._component import _is_framework_default_comparator

    runtime = _optimizer().create_runtime(seed=1)
    replacement = SingleObjectiveComparator(direction=1.0)
    try:
        assert runtime.step().name == "ADVANCED"
        if path == "request":
            runtime.request(ReplaceComponent("comparator", replacement))
        else:
            runtime.optimizer.pending.comparator = replacement
        assert runtime.step().name == "ADVANCED"
        component = runtime.optimizer.comparator
        assert not _is_framework_default_comparator(component)
        assert type(component.comparator) is SingleObjectiveComparator
        assert component.comparator.direction.tolist() == [1.0]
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
                self._rt.request(SetParameter("comparator", "eps_cv", 0.77))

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
        assert float(runtime.optimizer.comparator.eps_cv) == pytest.approx(0.0)
    finally:
        runtime.close()

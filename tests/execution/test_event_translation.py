"""Callback events translated from role boundaries in driven runs."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from typing import Any

import pytest
from test_acquisition_roles_runtime import Composite, Pointwise
from test_direct_runtime import _driven_runtime, _driven_strategy
from test_direct_runtime import _problem as _direct_problem
from test_driver import ScriptedEvaluator, Strategy, _make, _problem, _settle
from test_individual_based_runtime import _ib
from test_individual_based_runtime import _problem as _ib_problem
from test_individual_based_runtime import _runtime as _ib_runtime
from test_initializer_comparator_runtime import _permutation, _run

from saealib.callback import (
    AcquisitionEndEvent,
    AcquisitionStartEvent,
    Event,
    InitialEvaluationEndEvent,
    InitialEvaluationStartEvent,
    PostEvaluationRequestEvent,
    PostSurrogateFitEvent,
    RunStartEvent,
    SurrogateEndEvent,
    SurrogateStartEvent,
)
from saealib.exceptions import EvaluationFatalError
from saealib.execution.driver import _Runtime
from saealib.execution.driving import Optimizer, StepStatus
from saealib.execution.events import register_role_event, unregister_role_event
from saealib.execution.initializer import GenomeInitializer, RandomInitializer
from saealib.surrogate import LocalSurrogateManager, RBFSurrogate
from saealib.surrogate.rbf_kernels import GaussianKernel
from saealib.termination import max_gen


@dataclass
class CustomEvent(Event):
    """A builder event a test registers for one role call."""

    value: int = 1


def _initialized_runtime() -> _Runtime:
    root = Optimizer(
        Strategy(),
        RandomInitializer(6, 4, seed=5),
        max_gen(2),
    )
    return _Runtime(root, _problem(), ScriptedEvaluator(), seed=11)


def test_step_zero_translated_events_and_run_start_order() -> None:
    runtime = _initialized_runtime()
    log: list[Any] = []
    for event_type in (
        InitialEvaluationStartEvent,
        PostEvaluationRequestEvent,
        InitialEvaluationEndEvent,
        RunStartEvent,
    ):
        runtime.callbacks.register(event_type, log.append)
    with closing(runtime):
        assert _settle(runtime) is StepStatus.ADVANCED

        assert [type(event) for event in log] == [
            InitialEvaluationStartEvent,
            PostEvaluationRequestEvent,
            InitialEvaluationEndEvent,
            RunStartEvent,
        ]
        start, request, _ended, run = log
        assert start.candidates_x.shape == (6, 2)
        assert start.candidates_x.flags.writeable is False
        with pytest.raises(ValueError):
            start.candidates_x.setflags(write=True)
        assert int(request.request_id) >= 0
        assert request.size == 6
        assert run.ctx.step == 0

        assert _settle(runtime) is StepStatus.ADVANCED
        assert sum(isinstance(event, InitialEvaluationStartEvent) for event in log) == 1
        assert sum(isinstance(event, InitialEvaluationEndEvent) for event in log) == 1
        assert sum(isinstance(event, RunStartEvent) for event in log) == 1


def test_initial_evaluation_start_is_skipped_without_an_x_column() -> None:
    _, runtime = _run(GenomeInitializer(6, 3, seed=5), _permutation())
    starts: list[InitialEvaluationStartEvent] = []
    ends: list[InitialEvaluationEndEvent] = []
    runtime.callbacks.register(InitialEvaluationStartEvent, starts.append)
    runtime.callbacks.register(InitialEvaluationEndEvent, ends.append)
    with closing(runtime):
        assert runtime.step() is StepStatus.ADVANCED
        assert starts == []
        assert len(ends) == 1
        assert len(ends[0].archive) == 6


def test_root_comparator_rank_emits_initial_end_only_at_step_zero() -> None:
    problem = _direct_problem()
    runtime = _driven_runtime(
        problem,
        ScriptedEvaluator(),
        _driven_strategy(problem),
        trace=True,
    )
    ends: list[InitialEvaluationEndEvent] = []
    runtime.callbacks.register(InitialEvaluationEndEvent, ends.append)
    with closing(runtime):
        for _ in range(80):
            if runtime.step() is StepStatus.FINISHED:
                break
        (event,) = ends
        assert event.ctx.step == 0
        assert event.archive is event.ctx.archive
        assert event.ctx.comparator is runtime.root.comparator
        ranks = [
            record
            for record in runtime.hooks.trace or []
            if record.role == "comparator" and record.method == "rank_population"
        ]
        assert len(ranks) > 1


def test_initial_evaluation_context_is_a_read_only_pre_rank_snapshot() -> None:
    runtime = _initialized_runtime()
    captured: list[Any] = []

    def handle_request(event: PostEvaluationRequestEvent) -> None:
        assert event.ctx.step == 0
        assert len(event.ctx.population) == 0
        assert len(event.ctx.archive) == 6
        array = event.ctx.archive.get_array("f")
        assert array.flags.writeable is False
        with pytest.raises(ValueError):
            array.setflags(write=True)
        with pytest.raises(AttributeError):
            event.ctx.archive.clear()
        with pytest.raises(AttributeError):
            event.ctx.population = event.ctx.archive
        captured.append(event)

    def handle_end(event: InitialEvaluationEndEvent) -> None:
        assert event.archive is event.ctx.archive
        assert len(event.ctx.population) == 0
        assert len(event.ctx.archive) == 6
        assert event.ctx.step == 0
        assert event.ctx.gen == 0
        assert event.ctx.fe == 6
        assert event.ctx.comparator is runtime.root.comparator
        assert event.archive.get_array("id").flags.writeable is False
        with pytest.raises(AttributeError):
            event.archive.delete([0])
        captured.append(event)

    runtime.callbacks.register(PostEvaluationRequestEvent, handle_request)
    runtime.callbacks.register(InitialEvaluationEndEvent, handle_end)
    with closing(runtime):
        assert _settle(runtime) is StepStatus.ADVANCED
        assert len(captured) == 2
        assert len(captured[0].ctx.population) == 0
        assert len(captured[0].ctx.archive) == 6
        assert len(captured[1].ctx.population) == 0
        assert len(captured[1].ctx.archive) == 6
        assert len(runtime.published.archive) == 6


def test_surrogate_and_acquisition_events_carry_expected_fields() -> None:
    problem = _ib_problem()
    asked: list[Any] = []
    fitted: list[Any] = []
    scored: list[Any] = []
    events: list[Any] = []
    with _ib_runtime(problem, _ib(problem)) as runtime:
        for event_type in (
            SurrogateStartEvent,
            PostSurrogateFitEvent,
            SurrogateEndEvent,
            AcquisitionStartEvent,
            AcquisitionEndEvent,
        ):
            runtime.callbacks.register(event_type, events.append)
        runtime.hooks.subscribe(
            lambda event: asked.append(event.output)
            if event.phase == "after" and event.method == "ask"
            else None,
            role="algorithm",
        )
        runtime.hooks.subscribe(
            lambda event: fitted.append(event.component)
            if event.phase == "after" and event.method == "fit"
            else None,
            role="surrogate_manager",
        )
        runtime.hooks.subscribe(
            lambda event: scored.append(event.output)
            if event.phase == "after" and event.method == "evaluate"
            else None,
            role="acquisition",
        )
        assert runtime.step() is StepStatus.ADVANCED
        assert events == []
        assert runtime.step() is StepStatus.ADVANCED

        assert [type(event) for event in events] == [
            SurrogateStartEvent,
            PostSurrogateFitEvent,
            SurrogateEndEvent,
            AcquisitionStartEvent,
            AcquisitionEndEvent,
        ]
        start, fit, ended, acq_start, acq_end = events
        assert asked
        assert start.offspring is asked[0]
        assert ended.offspring is asked[0]
        assert acq_start.offspring is asked[0]
        assert acq_end.offspring is asked[0]
        assert fit.surrogate is fitted[0].surrogate
        assert fit.train_x is None
        assert fit.train_f is None
        assert acq_end.result is scored[0]
        assert acq_end.result.scores.shape == (len(asked[0]),)
        for event in events:
            assert event.ctx.step == 0
            assert event.ctx.gen == 1
            assert event.ctx.fe == 8
            assert len(event.ctx.population) == 5
            assert len(event.ctx.archive) == 8
            assert event.ctx.comparator is runtime.root.comparator


def test_nested_acquisition_calls_emit_one_translated_event() -> None:
    runtime = _make(Composite(), trace=True)
    starts: list[AcquisitionStartEvent] = []
    ends: list[AcquisitionEndEvent] = []
    runtime.callbacks.register(AcquisitionStartEvent, starts.append)
    runtime.callbacks.register(AcquisitionEndEvent, ends.append)
    with closing(runtime):
        assert runtime.step() is StepStatus.ADVANCED
        assert len(starts) == 1
        assert len(ends) == 1


def test_role_event_handler_failure_fails_and_rolls_back_the_trial() -> None:
    runtime = _make(Pointwise())
    error = RuntimeError("acquisition observer")

    def fail(event: AcquisitionStartEvent) -> None:
        raise error

    runtime.callbacks.register(AcquisitionStartEvent, fail)
    with closing(runtime):
        with pytest.raises(RuntimeError) as info:
            runtime.step()
        assert info.value is error
        assert runtime.step_index == 0
        assert runtime.open_step is None
        assert len(runtime.published.population) == 0
        runtime.callbacks.unregister(AcquisitionStartEvent, fail)
        assert runtime.step() is StepStatus.ADVANCED


def test_initial_request_handler_failure_is_fatal_before_ranking() -> None:
    runtime = _initialized_runtime()
    error = RuntimeError("initial request observer")
    ends: list[InitialEvaluationEndEvent] = []

    def fail(event: PostEvaluationRequestEvent) -> None:
        raise error

    runtime.callbacks.register(PostEvaluationRequestEvent, fail)
    runtime.callbacks.register(InitialEvaluationEndEvent, ends.append)
    with closing(runtime):
        with pytest.raises(EvaluationFatalError) as info:
            runtime.step()
        assert info.value.__cause__ is error
        assert runtime.fatal is True
        assert runtime.step_index == 0
        assert ends == []
        assert len(runtime.published.archive) == 0
        with pytest.raises(EvaluationFatalError) as again:
            runtime.step()
        assert again.value is info.value


@pytest.mark.parametrize("register_before", [True, False])
def test_a_registered_builder_wins_and_keeps_the_permanent_translation(
    register_before: bool,
) -> None:
    custom: list[CustomEvent] = []
    ends: list[AcquisitionEndEvent] = []

    def build(ctx: Any, inputs: Any, output: Any, position: Any, receiver: Any) -> Any:
        del inputs, output, position, receiver
        return CustomEvent(ctx=ctx, value=7)

    runtime = None
    if register_before:
        register_role_event("acquisition", "evaluate", "after", build)
    try:
        runtime = _make(Composite())
        if not register_before:
            register_role_event("acquisition", "evaluate", "after", build)
        runtime.callbacks.register(CustomEvent, custom.append)
        runtime.callbacks.register(AcquisitionEndEvent, ends.append)
        with closing(runtime):
            assert runtime.step() is StepStatus.ADVANCED
        assert [event.value for event in custom] == [7, 7, 7]
        assert ends == []
        unregister_role_event("acquisition", "evaluate", "after")
        fresh = _make(Composite())
        fresh_ends: list[AcquisitionEndEvent] = []
        fresh.callbacks.register(AcquisitionEndEvent, fresh_ends.append)
        with closing(fresh):
            assert fresh.step() is StepStatus.ADVANCED
        assert len(fresh_ends) == 1
    finally:
        unregister_role_event("acquisition", "evaluate", "after")


def test_a_request_handler_registered_late_gets_no_stale_initial_request() -> None:
    runtime = _initialized_runtime()
    late: list[PostEvaluationRequestEvent] = []

    def register_late(event: InitialEvaluationEndEvent) -> None:
        del event
        if not runtime.callbacks.handlers.get(PostEvaluationRequestEvent):
            runtime.callbacks.register(PostEvaluationRequestEvent, late.append)

    runtime.callbacks.register(InitialEvaluationEndEvent, register_late)
    with closing(runtime):
        assert _settle(runtime) is StepStatus.ADVANCED
        assert late == []


def test_local_manager_translates_one_fit_event_per_step() -> None:
    problem = _ib_problem()
    manager = LocalSurrogateManager(RBFSurrogate(GaussianKernel()))._for_driver()
    events: list[Any] = []
    with _ib_runtime(problem, _ib(problem, manager=manager)) as runtime:
        for event_type in (
            SurrogateStartEvent,
            PostSurrogateFitEvent,
            SurrogateEndEvent,
            AcquisitionStartEvent,
            AcquisitionEndEvent,
        ):
            runtime.callbacks.register(event_type, events.append)
        assert runtime.step() is StepStatus.ADVANCED
        assert events == []
        assert runtime.step() is StepStatus.ADVANCED
        assert [type(event) for event in events] == [
            SurrogateStartEvent,
            PostSurrogateFitEvent,
            SurrogateEndEvent,
            AcquisitionStartEvent,
            AcquisitionEndEvent,
        ]
        fit = events[1]
        assert fit.surrogate is manager.surrogate
        assert fit.train_x is None
        assert fit.train_f is None

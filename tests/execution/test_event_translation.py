"""Callback events translated from role boundaries in driven runs."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from _evaluator_limits import _runtime_configured
from _support.component_fakes import (
    CompositeAcquisitionStrategy,
    PointwiseAcquisitionStrategy,
    WrappedComponentStrategy,
)
from _support.driven_runtimes import (
    algorithm_runtime,
    recording_initializer_runtime,
    scripted_runtime,
)
from _support.driven_runtimes import strategy_runtime_context as _ib_runtime
from _support.narrowing import event_context, require
from _support.operator_fixtures import MeanCrossover, ShiftMutation
from _support.problems import (
    linear_permutation_problem,
    sphere_problem_bounded_by_five,
    unweighted_permutation_problem,
)
from _support.problems import optional_constraint_sphere_problem as _ib_problem
from _support.problems import sphere_problem_bounded_by_five as _direct_problem
from _support.runtime_control import settle_runtime
from _support.scripted_evaluators import ScriptedEvaluator
from _support.state_checks import assert_unwritable_chain
from _support.strategy_builders import (
    direct_ga,
    driven_direct_strategy,
    genome_algorithm,
    individual_strategy,
)
from _support.strategy_nodes import ScriptedStrategy

from saealib.callback import (
    AcquisitionEndEvent,
    AcquisitionStartEvent,
    Event,
    InitialEvaluationEndEvent,
    InitialEvaluationStartEvent,
    PostAskEvent,
    PostCrossoverEvent,
    PostEvaluationRequestEvent,
    PostMutationEvent,
    PostSurrogateFitEvent,
    RunStartEvent,
    SurrogateEndEvent,
    SurrogateStartEvent,
)
from saealib.crossover.crossover import Crossover
from saealib.exceptions import EvaluationFatalError
from saealib.execution._driver import _Runtime
from saealib.execution._events import (
    register_role_event,
    unregister_role_event,
)
from saealib.execution.driving import (
    Optimizer,
    StepStatus,
)
from saealib.initializer import (
    GenomeInitializer,
    RandomInitializer,
)
from saealib.mutation.mutation import Mutation
from saealib.surrogate import RBFSurrogate
from saealib.surrogate.manager import (
    CompositeSurrogateManager,
    GlobalSurrogateManager,
    LocalSurrogateManager,
)
from saealib.surrogate.rbf_kernel import GaussianKernel
from saealib.termination import max_gen


@dataclass
class CustomEvent(Event):
    """A builder event a test registers for one role call."""

    value: int = 1


def _initialized_runtime() -> _Runtime:
    root = Optimizer(
        strategy=ScriptedStrategy(),
        initializer=RandomInitializer(6, 4, seed=5),
        termination=max_gen(2),
    )
    return _runtime_configured(
        root, sphere_problem_bounded_by_five(), ScriptedEvaluator(), seed=11
    )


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
        assert settle_runtime(runtime) is StepStatus.ADVANCED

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

        assert settle_runtime(runtime) is StepStatus.ADVANCED
        assert sum(isinstance(event, InitialEvaluationStartEvent) for event in log) == 1
        assert sum(isinstance(event, InitialEvaluationEndEvent) for event in log) == 1
        assert sum(isinstance(event, RunStartEvent) for event in log) == 1


def test_initial_evaluation_start_is_skipped_without_an_x_column() -> None:
    _, runtime = recording_initializer_runtime(
        GenomeInitializer(6, 3, seed=5), unweighted_permutation_problem()
    )
    starts: list[InitialEvaluationStartEvent] = []
    ends: list[InitialEvaluationEndEvent] = []
    runtime.callbacks.register(InitialEvaluationStartEvent, starts.append)
    runtime.callbacks.register(InitialEvaluationEndEvent, ends.append)
    with closing(runtime):
        assert runtime.step() is StepStatus.ADVANCED
        assert starts == []
        assert len(ends) == 1
        assert len(require(ends[0].archive)) == 6


def test_root_comparator_rank_emits_initial_end_only_at_step_zero() -> None:
    problem = _direct_problem()
    runtime = algorithm_runtime(
        problem,
        ScriptedEvaluator(),
        driven_direct_strategy(problem),
        trace=True,
    )
    ends: list[InitialEvaluationEndEvent] = []
    runtime.callbacks.register(InitialEvaluationEndEvent, ends.append)
    with closing(runtime):
        for _ in range(80):
            if runtime.step() is StepStatus.FINISHED:
                break
        (event,) = ends
        assert event_context(event).step == 0
        assert event.archive is event_context(event).archive
        assert event_context(event).comparator is runtime.optimization.root.comparator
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
        assert event_context(event).step == 0
        assert len(event_context(event).population) == 0
        assert len(event_context(event).archive) == 6
        array = event_context(event).archive.get_array("f")
        assert array.flags.writeable is False
        with pytest.raises(ValueError):
            array.setflags(write=True)
        with pytest.raises(AttributeError):
            event_context(event).archive.clear()
        with pytest.raises(AttributeError):
            setattr(event_context(event), "population", event_context(event).archive)
        captured.append(event)

    def handle_end(event: InitialEvaluationEndEvent) -> None:
        assert event.archive is event_context(event).archive
        assert len(event_context(event).population) == 0
        assert len(event_context(event).archive) == 6
        assert event_context(event).step == 0
        assert event_context(event).gen == 0
        assert event_context(event).fe == 6
        assert event_context(event).comparator is runtime.optimization.root.comparator
        assert event.archive.get_array("id").flags.writeable is False
        with pytest.raises(AttributeError):
            event.archive.delete([0])
        captured.append(event)

    runtime.callbacks.register(PostEvaluationRequestEvent, handle_request)
    runtime.callbacks.register(InitialEvaluationEndEvent, handle_end)
    with closing(runtime):
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        assert len(captured) == 2
        assert len(captured[0].ctx.population) == 0
        assert len(captured[0].ctx.archive) == 6
        assert len(captured[1].ctx.population) == 0
        assert len(captured[1].ctx.archive) == 6
        assert len(runtime.optimization.published.archive) == 6


def test_surrogate_and_acquisition_events_carry_expected_fields() -> None:
    problem = _ib_problem()
    asked: list[Any] = []
    fitted: list[Any] = []
    scored: list[Any] = []
    events: list[Any] = []
    with _ib_runtime(problem, individual_strategy(problem)) as runtime:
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
            assert event_context(event).step == 0
            assert event_context(event).gen == 1
            assert event_context(event).fe == 8
            assert len(event_context(event).population) == 5
            assert len(event_context(event).archive) == 8
            assert (
                event_context(event).comparator is runtime.optimization.root.comparator
            )


def test_nested_acquisition_calls_emit_one_translated_event() -> None:
    runtime = scripted_runtime(CompositeAcquisitionStrategy(), trace=True)
    starts: list[AcquisitionStartEvent] = []
    ends: list[AcquisitionEndEvent] = []
    runtime.callbacks.register(AcquisitionStartEvent, starts.append)
    runtime.callbacks.register(AcquisitionEndEvent, ends.append)
    with closing(runtime):
        assert runtime.step() is StepStatus.ADVANCED
        assert len(starts) == 1
        assert len(ends) == 1


def test_role_event_handler_failure_fails_and_rolls_back_the_trial() -> None:
    runtime = scripted_runtime(PointwiseAcquisitionStrategy())
    error = RuntimeError("acquisition observer")

    def fail(event: AcquisitionStartEvent) -> None:
        raise error

    runtime.callbacks.register(AcquisitionStartEvent, fail)
    with closing(runtime):
        with pytest.raises(RuntimeError) as info:
            runtime.step()
        assert info.value is error
        assert runtime.optimization.step_index == 0
        assert runtime.optimization.open_step is None
        assert len(runtime.optimization.published.population) == 0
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
        assert runtime.optimization.step_index == 0
        assert ends == []
        assert len(runtime.optimization.published.archive) == 0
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
        runtime = scripted_runtime(CompositeAcquisitionStrategy())
        if not register_before:
            register_role_event("acquisition", "evaluate", "after", build)
        runtime.callbacks.register(CustomEvent, custom.append)
        runtime.callbacks.register(AcquisitionEndEvent, ends.append)
        with closing(runtime):
            assert runtime.step() is StepStatus.ADVANCED
        assert [event.value for event in custom] == [7, 7, 7]
        assert ends == []
        unregister_role_event("acquisition", "evaluate", "after")
        fresh = scripted_runtime(CompositeAcquisitionStrategy())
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
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        assert late == []


def test_local_manager_translates_one_fit_event_per_step() -> None:
    problem = _ib_problem()
    manager = LocalSurrogateManager(RBFSurrogate(GaussianKernel()))
    events: list[Any] = []
    with _ib_runtime(problem, individual_strategy(problem, manager=manager)) as runtime:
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


def test_local_manager_fit_event_fires_after_the_surrogate_is_fitted() -> None:
    problem = _ib_problem()
    manager = LocalSurrogateManager(RBFSurrogate(GaussianKernel()))
    predictions: list[Any] = []
    fit_calls: list[list[str]] = []

    def check_fitted(event: PostSurrogateFitEvent) -> None:
        assert event.surrogate is not None
        predictions.append(event.surrogate.predict(np.zeros((1, 2))))

    with _ib_runtime(
        problem, individual_strategy(problem, manager=manager), trace=True
    ) as runtime:
        runtime.hooks.subscribe(
            lambda event: fit_calls.append(sorted(event.inputs))
            if event.method == "fit"
            else None,
            role="surrogate_manager",
        )
        runtime.callbacks.register(PostSurrogateFitEvent, check_fitted)
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert len(predictions) == 1
        assert fit_calls == []
        traced_fits = [
            record
            for record in runtime.hooks.trace or ()
            if record.role == "surrogate_manager" and record.method == "fit"
        ]
        assert traced_fits == []


def test_composite_manager_emits_one_fit_event() -> None:
    problem = _ib_problem()
    manager = CompositeSurrogateManager(
        {
            "objective": GlobalSurrogateManager(RBFSurrogate(GaussianKernel())),
            "aux": GlobalSurrogateManager(RBFSurrogate(GaussianKernel())),
        }
    )
    events: list[Any] = []
    with _ib_runtime(problem, individual_strategy(problem, manager=manager)) as runtime:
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


@pytest.mark.parametrize("phase", ["before", "after"])
def test_custom_ask_builder_keeps_generation_and_candidates(phase: str) -> None:
    problem = _ib_problem()
    events: list[Any] = []

    def build(*args: Any) -> Any:
        del args
        return None

    register_role_event("algorithm", "ask", phase, build)
    try:
        with _ib_runtime(problem, individual_strategy(problem)) as runtime:
            for event_type in (
                PostCrossoverEvent,
                SurrogateStartEvent,
                AcquisitionStartEvent,
            ):
                runtime.callbacks.register(event_type, events.append)
            assert runtime.step() is StepStatus.ADVANCED
            assert runtime.step() is StepStatus.ADVANCED
    finally:
        unregister_role_event("algorithm", "ask", phase)
    assert [type(event) for event in events] == [
        PostCrossoverEvent,
        SurrogateStartEvent,
        AcquisitionStartEvent,
    ]
    for event in events:
        assert event_context(event).gen == 1
    for event in events[1:]:
        assert event.offspring is not None
        assert len(event.offspring) == len(event_context(event).population)


def test_caught_crossover_failure_emits_variation_events() -> None:
    class _Failing(Crossover):
        def crossover_batch(self, parents_batch, bounds=None, rng=None):
            del parents_batch, bounds, rng
            raise RuntimeError("crossover failed")

        def crossover(self, parent, bounds=None, rng=None):
            del parent, bounds, rng
            raise RuntimeError("crossover failed")

    class _Fallback(Crossover):
        def __init__(self, first: Crossover, second: Crossover) -> None:
            self.first = first
            self.second = second

        def crossover_batch(self, parents_batch, bounds=None, rng=None):
            try:
                return self.first.crossover_batch(parents_batch, bounds, rng)
            except RuntimeError:
                return self.second.crossover_batch(parents_batch, bounds, rng)

        def crossover(self, parent, bounds=None, rng=None):
            del bounds, rng
            return parent.copy()

    problem = _direct_problem()
    strategy = driven_direct_strategy(
        problem,
        n_offspring=2,
        crossover=_Fallback(_Failing(), MeanCrossover()),
        mutation=ShiftMutation(),
    )
    runtime = algorithm_runtime(problem, ScriptedEvaluator(), strategy)
    events: list[Any] = []
    for event_type in (PostCrossoverEvent, PostMutationEvent):
        runtime.callbacks.register(event_type, events.append)
    with closing(runtime):
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
    assert [type(event) for event in events] == [
        PostCrossoverEvent,
        PostMutationEvent,
    ]


def test_crossover_invoking_mutation_emits_both_mutation_events() -> None:
    class _CrossoverCallingMutation(Crossover):
        def __init__(self, helper: Mutation) -> None:
            self.helper = helper

        def crossover_batch(self, parents_batch, bounds=None, rng=None):
            assert bounds is not None
            self.helper.mutate_batch(
                parents_batch.reshape(-1, parents_batch.shape[-1]), bounds, rng
            )
            return parents_batch

        def crossover(self, parent, bounds=None, rng=None):
            del bounds, rng
            return parent.copy()

    problem = _direct_problem()
    strategy = driven_direct_strategy(
        problem,
        n_offspring=2,
        crossover=_CrossoverCallingMutation(ShiftMutation()),
        mutation=ShiftMutation(),
    )
    runtime = algorithm_runtime(problem, ScriptedEvaluator(), strategy)
    events: list[Any] = []
    for event_type in (PostCrossoverEvent, PostMutationEvent):
        runtime.callbacks.register(event_type, events.append)
    with closing(runtime):
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
    kinds = [type(event) for event in events]
    assert kinds.count(PostCrossoverEvent) == 1
    assert kinds.count(PostMutationEvent) == 2


def _variation_runtime(*, n_offspring: int = 3, sequential: bool = False) -> _Runtime:
    problem = _direct_problem()
    if sequential:
        component = direct_ga()
        component.variation_execution = "sequential"
        strategy = driven_direct_strategy(
            problem, n_offspring=n_offspring, algorithm=component
        )
    else:
        strategy = driven_direct_strategy(problem, n_offspring=n_offspring)
    return algorithm_runtime(problem, ScriptedEvaluator(), strategy)


def test_crossover_mutation_and_ask_events_carry_output_arrays() -> None:
    runtime = _variation_runtime()
    events: list[Any] = []
    crossed: list[Any] = []
    mutated: list[Any] = []
    asked: list[Any] = []
    for event_type in (PostCrossoverEvent, PostMutationEvent, PostAskEvent):
        runtime.callbacks.register(event_type, events.append)
    runtime.hooks.subscribe(
        lambda event: crossed.append(event.output)
        if event.phase == "after" and event.method == "crossover_batch"
        else None,
        role="crossover",
    )
    runtime.hooks.subscribe(
        lambda event: mutated.append(event.output)
        if event.phase == "after" and event.method == "mutate_batch"
        else None,
        role="mutation",
    )
    runtime.hooks.subscribe(
        lambda event: asked.append(event.output)
        if event.phase == "after" and event.method == "ask"
        else None,
        role="algorithm",
    )
    with closing(runtime):
        assert runtime.step() is StepStatus.ADVANCED
        assert events == []
        assert runtime.step() is StepStatus.ADVANCED
        assert [type(event) for event in events] == [
            PostCrossoverEvent,
            PostMutationEvent,
            PostAskEvent,
        ]
        crossover, mutation, ask = events
        assert crossover.candidates.shape == (4, 2)
        assert mutation.candidates.shape == (4, 2)
        assert ask.candidates.shape == (3, 2)
        np.testing.assert_array_equal(
            crossover.candidates, np.asarray(crossed[0]).reshape(4, 2)
        )
        np.testing.assert_array_equal(mutation.candidates, np.asarray(mutated[0]))
        population = asked[0]
        np.testing.assert_array_equal(
            ask.candidates,
            np.asarray(population.get_array("x")[: len(population)]),
        )
        for event in events:
            assert event_context(event).step == 0
            assert event_context(event).gen == 1
            assert (
                event_context(event).comparator is runtime.optimization.root.comparator
            )
            assert_unwritable_chain(event.candidates)


def test_sequential_crossover_and_mutation_emit_one_event_per_call() -> None:
    runtime = _variation_runtime(sequential=True)
    events: list[Any] = []
    for event_type in (PostCrossoverEvent, PostMutationEvent, PostAskEvent):
        runtime.callbacks.register(event_type, events.append)
    with closing(runtime):
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
    crossovers = [event for event in events if isinstance(event, PostCrossoverEvent)]
    mutations = [event for event in events if isinstance(event, PostMutationEvent)]
    asks = [event for event in events if isinstance(event, PostAskEvent)]
    assert [len(crossovers), len(mutations), len(asks)] == [2, 4, 1]
    for event in crossovers:
        assert event.candidates.shape == (2, 2)
        assert_unwritable_chain(event.candidates)
    for event in mutations:
        assert event.candidates.shape == (2,)
        assert_unwritable_chain(event.candidates)
    assert asks[0].candidates.shape == (3, 2)


@pytest.mark.parametrize(
    ("phase", "method", "sequential", "expected_crossovers"),
    [
        ("before", "crossover", True, 1),
        ("after", "crossover_batch", False, 0),
    ],
)
def test_a_variation_override_keeps_the_other_translated_events(
    phase: str,
    method: str,
    sequential: bool,
    expected_crossovers: int,
) -> None:
    events: list[Any] = []

    def build(ctx: Any, inputs: Any, output: Any, position: Any, receiver: Any) -> Any:
        del inputs, output, position, receiver
        return CustomEvent(ctx=ctx, value=5)

    register_role_event("crossover", method, phase, build)
    try:
        runtime = _variation_runtime(n_offspring=2, sequential=sequential)
        for event_type in (
            PostCrossoverEvent,
            PostMutationEvent,
            PostAskEvent,
            CustomEvent,
        ):
            runtime.callbacks.register(event_type, events.append)
        with closing(runtime):
            assert runtime.step() is StepStatus.ADVANCED
            assert runtime.step() is StepStatus.ADVANCED
    finally:
        unregister_role_event("crossover", method, phase)

    custom = [event for event in events if isinstance(event, CustomEvent)]
    crossovers = [event for event in events if isinstance(event, PostCrossoverEvent)]
    mutations = [event for event in events if isinstance(event, PostMutationEvent)]
    asks = [event for event in events if isinstance(event, PostAskEvent)]
    assert [event.value for event in custom] == [5]
    assert len(crossovers) == expected_crossovers
    assert len(mutations) == (2 if sequential else 1)
    assert len(asks) == 1


def test_single_crossover_and_mutation_emit_their_own_outputs() -> None:
    class SingleCrossover(Crossover):
        def crossover_batch(self, parents_batch, bounds=None, rng=None):
            del parents_batch, bounds, rng
            raise AssertionError("batch crossover must not run in sequential mode")

        def crossover(self, parent, bounds=None, rng=None):
            del bounds, rng
            return np.repeat(parent[:1], self.n_children, axis=0) + 1.0

    class SingleMutation(Mutation):
        def mutate_batch(self, candidates_batch, mutate_range, rng=None):
            del candidates_batch, mutate_range, rng
            raise AssertionError("batch mutation must not run in sequential mode")

        def mutate(self, p, mutate_range, rng=None):
            del mutate_range, rng
            return np.asarray(p) + 2.0

    problem = _direct_problem()
    component = direct_ga(crossover=SingleCrossover(), mutation=SingleMutation())
    component.variation_execution = "sequential"
    runtime = algorithm_runtime(
        problem,
        ScriptedEvaluator(),
        driven_direct_strategy(problem, n_offspring=2, algorithm=component),
    )
    events: list[Any] = []
    crossed: list[Any] = []
    mutated: list[Any] = []
    for event_type in (PostCrossoverEvent, PostMutationEvent, PostAskEvent):
        runtime.callbacks.register(event_type, events.append)
    runtime.hooks.subscribe(
        lambda event: crossed.append(event.output)
        if event.phase == "after" and event.method == "crossover"
        else None,
        role="crossover",
    )
    runtime.hooks.subscribe(
        lambda event: mutated.append(event.output)
        if event.phase == "after" and event.method == "mutate"
        else None,
        role="mutation",
    )
    with closing(runtime):
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
    assert [type(event) for event in events] == [
        PostCrossoverEvent,
        PostMutationEvent,
        PostMutationEvent,
        PostAskEvent,
    ]
    crossover, first_mutation, second_mutation, ask = events
    assert len(crossed) == 1
    assert len(mutated) == 2
    np.testing.assert_array_equal(crossover.candidates, np.asarray(crossed[0]))
    np.testing.assert_array_equal(first_mutation.candidates, np.asarray(mutated[0]))
    np.testing.assert_array_equal(second_mutation.candidates, np.asarray(mutated[1]))
    assert crossover.candidates.shape == (2, 2)
    assert first_mutation.candidates.shape == (2,)
    assert second_mutation.candidates.shape == (2,)
    for event in events:
        assert_unwritable_chain(event.candidates)
    assert ask.candidates.shape == (2, 2)


def test_genome_ga_ask_emits_no_post_ask_event() -> None:
    problem = linear_permutation_problem()
    runtime = algorithm_runtime(
        problem,
        ScriptedEvaluator(),
        driven_direct_strategy(
            problem,
            n_offspring=2,
            algorithm=genome_algorithm(problem),
        ),
        initializer=GenomeInitializer(6, 3, seed=5),
    )
    asked: list[Any] = []
    events: list[PostAskEvent] = []
    runtime.callbacks.register(PostAskEvent, events.append)
    runtime.hooks.subscribe(
        lambda event: asked.append(event.output)
        if event.phase == "after" and event.method == "ask"
        else None,
        role="algorithm",
    )
    with closing(runtime):
        assert runtime.step() is StepStatus.ADVANCED
        assert runtime.step() is StepStatus.ADVANCED
        assert len(asked) == 1
        assert "x" not in asked[0].schema
        assert events == []


def test_wrapped_crossover_and_mutation_emit_one_event_each() -> None:
    node = WrappedComponentStrategy(
        lambda offspring, parents, rng: offspring,
        lambda offspring, mutate_range, rng: offspring,
        lambda train_x, train_y, rng: None,
    )
    runtime = scripted_runtime(node)
    events: list[Any] = []
    crossed: list[tuple[bool, Any]] = []
    mutated: list[tuple[bool, Any]] = []
    for event_type in (PostCrossoverEvent, PostMutationEvent):
        runtime.callbacks.register(event_type, events.append)
    runtime.hooks.subscribe(
        lambda event: crossed.append((event.nested, event.output))
        if event.phase == "after"
        else None,
        role="crossover",
    )
    runtime.hooks.subscribe(
        lambda event: mutated.append((event.nested, event.output))
        if event.phase == "after"
        else None,
        role="mutation",
    )
    with closing(runtime):
        assert runtime.step() is StepStatus.ADVANCED
    assert [type(event) for event in events] == [
        PostCrossoverEvent,
        PostMutationEvent,
    ]
    crossover, mutation = events
    outer_crossover = [output for nested, output in crossed if not nested]
    outer_mutation = [output for nested, output in mutated if not nested]
    assert len(outer_crossover) == 1
    assert len(outer_mutation) == 1
    np.testing.assert_array_equal(
        crossover.candidates, np.asarray(outer_crossover[0]).reshape(-1, 2)
    )
    np.testing.assert_array_equal(mutation.candidates, np.asarray(outer_mutation[0]))
    assert_unwritable_chain(crossover.candidates)
    assert_unwritable_chain(mutation.candidates)

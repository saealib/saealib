"""Runtime events: delivery order, protected values, and close structure."""

from __future__ import annotations

import time
import warnings
from contextlib import closing
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from _evaluator_limits import _runtime_configured
from _support.collection_helpers import published_snapshot
from _support.component_fixtures import ScoreColumns
from _support.driven_runtimes import scripted_optimizer_root
from _support.driven_runtimes import scripted_runtime as _plain_make
from _support.evaluation_plans import (
    promotion_request_plan,
    repeated_evaluation_plan,
    replicated_request_plan,
    two_request_plan,
)
from _support.narrowing import event_context, require
from _support.polling_evaluators import PollEvaluator
from _support.problems import sphere_problem_bounded_by_five
from _support.runtime_control import fail_step, settle_runtime
from _support.scripted_evaluators import ScriptedEvaluator
from _support.state_checks import assert_unwritable_chain
from _support.strategy_nodes import RefillingStrategy as RefillNode
from _support.strategy_nodes import ScriptedStrategy
from _support.warnings import allows_skipped_evaluation

import saealib.execution._driver as driver_module
from saealib.callback import (
    ConfigurationCommittedEvent,
    Event,
    GenerationEndEvent,
    GenerationStartEvent,
    PostEvaluationEvent,
    PostEvaluationRequestEvent,
    RunEndEvent,
    RunStartEvent,
)
from saealib.component import (
    Component,
    ParameterSpec,
    Role,
    RoleMethod,
    register_role,
)
from saealib.component.parameters import runtime_parameters
from saealib.evaluators import (
    EvaluationResult,
    EvaluationStatus,
    EvaluationUpdate,
)
from saealib.exceptions import ConfigurationError, EvaluationFatalError
from saealib.execution._driver import _Runtime
from saealib.execution._events import (
    CollectionView,
    borrow_array,
    register_role_event,
    unregister_role_event,
)
from saealib.execution._ledger import (
    EvaluationPlan,
    PlannedEvaluation,
)
from saealib.execution.commit import _CloseRequestedError
from saealib.execution.driving import (
    Proposal,
    StepStatus,
)
from saealib.execution.observation import _ReadOnlyCollection
from saealib.population import Population, PopulationAttribute
from saealib.problem import InequalityConstraint, Problem

# --------------------------------------------------------------- probe role


class Probe(Component):
    """A child component a test calls during one trial."""

    def touch(self, value: int) -> int:
        """Return one more than ``value``."""
        return int(value) + 1

    def inspect(self, candidates: Any) -> None:
        """Receive one candidate population or component."""


PROBE_ROLE = Role(
    name="event_probe",
    methods=(
        RoleMethod(
            name="touch",
            parameters=(ParameterSpec("value"),),
            returns="the incremented value",
        ),
        RoleMethod(
            name="inspect",
            parameters=(ParameterSpec("candidates"),),
            returns="nothing",
        ),
    ),
)

register_role(Probe, PROBE_ROLE)


@dataclass
class ProbeEvent(Event):
    """The callback event one probe call publishes."""

    value: int = 0
    result: int = 0


@dataclass
class ComponentProbeEvent(Event):
    """An event that carries the role call's receiver."""

    component: Any = None
    position: Any = None


@pytest.fixture
def probe_translation() -> Any:
    """Register the probe translation for one test and remove it afterwards."""

    def build(
        ctx: Any, inputs: Any, output: Any, position: Any, receiver: Any
    ) -> ProbeEvent:
        return ProbeEvent(ctx=ctx, value=int(inputs["value"]), result=int(output))

    register_role_event("event_probe", "touch", "after", build)
    try:
        yield
    finally:
        unregister_role_event("event_probe", "touch", "after")


def _make(node: Any = None, evaluator: Any = None, **options: Any) -> Any:
    """Build a run that stops once the node's ``stop_at`` step is published."""
    stop_at = getattr(node, "stop_at", None)
    if stop_at is not None and "termination" not in options:
        options["termination"] = lambda observation: observation.step >= stop_at
    return _plain_make(node, evaluator, **options)


class BoundedStrategy(ScriptedStrategy):
    """A strategy whose run stops once its ``stop_at`` step is published."""

    def __init__(self, stop_at: int = 2, **options: Any) -> None:
        super().__init__(**options)
        self.stop_at = stop_at


class ProbedStrategy(BoundedStrategy):
    """A bounded strategy that calls one probe role inside its proposal."""

    def __init__(self, probe: Probe, **options: Any) -> None:
        super().__init__(**options)
        self.probe = probe

    def _propose(
        self,
        population: Any,
        progress: Any,
        limit: int | None,
    ) -> Proposal:
        proposal = super()._propose(population, progress, limit)
        self.probe.touch(progress.step)
        self.probe.inspect(proposal.candidates)
        return proposal


class EmptyProposalStrategy(BoundedStrategy):
    """A strategy that publishes an empty proposal from the second step on."""

    def propose(
        self,
        population: Any,
        archive: Any,
        *,
        progress: Any,
        limit: int | None,
        comparator=None,
    ) -> Proposal:
        if progress.step >= 1:
            return Proposal(candidates=population.empty_like(capacity=0))
        return super().propose(
            population, archive, progress=progress, limit=limit, comparator=comparator
        )


def _record(runtime: _Runtime, event_type: type[Event], log: list[Any]) -> None:
    runtime.callbacks.register(event_type, log.append)


def _names(log: list[Any]) -> list[str]:
    return [type(event).__name__ for event in log]


def _drive(runtime: _Runtime, cap: int = 40) -> list[BaseException]:
    """Call ``step`` until the run finishes, keeping injected failures."""
    failures: list[BaseException] = []
    for _ in range(cap):
        try:
            status = runtime.step()
        except RuntimeError as error:
            failures.append(error)
            continue
        if status is StepStatus.FINISHED:
            return failures
    raise AssertionError("the run did not finish")


def _event_facts(log: list[Any]) -> list[tuple[Any, ...]]:
    facts: list[tuple[Any, ...]] = []
    for event in log:
        if isinstance(event, PostEvaluationRequestEvent):
            facts.append(
                (
                    "request",
                    event_context(event).step,
                    int(require(event.request_id)),
                    event.size,
                    event.status,
                    tuple(int(value) for value in require(event.candidate_ids)),
                )
            )
        elif isinstance(event, PostEvaluationEvent):
            facts.append(
                (
                    "plan",
                    event_context(event).step,
                    int(require(event.request_id)),
                    event.status,
                    tuple(int(value) for value in require(event.candidate_ids)),
                )
            )
        elif isinstance(event, GenerationEndEvent):
            facts.append(
                ("generation_end", event_context(event).step, event_context(event).fe)
            )
        else:
            facts.append((type(event).__name__, event_context(event).step))
    return facts


def _raise_once(
    runtime: _Runtime, event_type: type[Event], error: BaseException
) -> None:
    def handler(event: Any) -> None:
        runtime.callbacks.unregister(event_type, handler)
        raise error

    runtime.callbacks.register(event_type, handler)


def _stream_states(runtime: _Runtime) -> dict[Any, Any]:
    snapshot = runtime.streams.snapshot()
    return {
        position: generator.bit_generator.state
        for position, (generator, _) in snapshot.generators.items()
    }


# --------------------------------------------------------------- run bounds


def test_delivery_skips_the_callback_context_without_subscribers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = _make(ScriptedStrategy(n=2))
    runtime.callbacks.handlers.clear()
    calls: list[int] = []
    original = _Runtime._callback_context

    def counted(self: _Runtime) -> Any:
        calls.append(1)
        return original(self)

    monkeypatch.setattr(_Runtime, "_callback_context", counted)
    assert settle_runtime(runtime) is StepStatus.ADVANCED
    assert calls == []


def test_run_start_follows_the_step_zero_commit_and_initial_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    order: list[str] = []
    original = _Runtime._commit_point

    def commit(self: _Runtime) -> None:
        order.append("commit")
        original(self)

    monkeypatch.setattr(_Runtime, "_commit_point", commit)
    runtime = _make()
    runtime.callbacks.register(RunStartEvent, lambda event: order.append("run"))

    runtime.step()

    assert order[:2] == ["commit", "run"]


def test_a_failed_run_start_keeps_its_write_for_the_next_commit() -> None:
    node = ScriptedStrategy()
    runtime = _make(node)
    error = RuntimeError("run start")
    calls: list[int] = []

    def handler(event: RunStartEvent) -> None:
        calls.append(1)
        if len(calls) == 1:
            node.target.pending.value = 7
            raise error

    runtime.callbacks.register(RunStartEvent, handler)

    with pytest.raises(RuntimeError) as info:
        runtime.step()

    assert info.value is error
    assert node.target.value == 0
    assert len(runtime._records.take()) == 1
    assert runtime.optimization.step_index == 1

    assert runtime.step() is StepStatus.ADVANCED

    assert node.target.value == 7
    assert not runtime._records
    assert len(calls) == 1


def test_run_start_fires_once_after_a_successful_call() -> None:
    runtime = _make()
    seen: list[int] = []
    runtime.callbacks.register(
        RunStartEvent, lambda event: seen.append(event_context(event).step)
    )

    runtime.step()
    runtime.step()

    assert seen == [0]


def test_a_run_without_a_step_zero_publication_starts_before_ending() -> None:
    runtime = _make(hard_max_fe=0)
    events: list[Any] = []
    runtime.callbacks.register(RunStartEvent, events.append)
    runtime.callbacks.register(RunEndEvent, events.append)
    with closing(runtime):
        assert runtime.step() is StepStatus.FINISHED
        assert [type(event) for event in events] == [RunStartEvent, RunEndEvent]
        start, end = events
        assert start.ctx.step == 0
        assert end.ctx.finish_reason == "hard_max_fe"
        assert runtime.step() is StepStatus.FINISHED
        assert len(events) == 2


def test_a_failed_run_start_after_a_finishing_publication_delivers_run_end_once() -> (
    None
):
    node = ScriptedStrategy(n=2)
    runtime = _make(node, hard_max_fe=1)
    error = RuntimeError("run start")
    calls: list[int] = []
    events: list[Any] = []

    def start(event: RunStartEvent) -> None:
        del event
        calls.append(1)
        events.append(RunStartEvent)
        if len(calls) == 1:
            with pytest.raises(ConfigurationError) as refused:
                node.target.pending.value = 7
            assert refused.value.code == "runtime_finished"
            raise error

    runtime.callbacks.register(RunStartEvent, start)
    runtime.callbacks.register(RunEndEvent, lambda event: events.append(RunEndEvent))
    with closing(runtime):
        with pytest.raises(RuntimeError) as info:
            runtime.step()
        assert info.value is error
        assert runtime.optimization.finished is True
        assert calls == [1]
        assert events == [RunStartEvent, RunEndEvent]
        assert node.target.value == 0

        assert runtime.step() is StepStatus.FINISHED
        assert calls == [1]
        assert events == [RunStartEvent, RunEndEvent]
        assert node.target.value == 0
        assert not runtime._records


def test_generation_start_fires_after_the_commit_point_once_per_step() -> None:
    node = ScriptedStrategy(n=2)
    node.write_target = True
    node.other = ScriptedStrategy().target
    runtime = _make(node)
    seen: list[tuple[int, int, int]] = []

    def handler(event: GenerationStartEvent) -> None:
        seen.append(
            (event_context(event).step, node.target.value, len(runtime._records.take()))
        )

    runtime.callbacks.register(GenerationStartEvent, handler)

    runtime.step()
    runtime.step()
    settle_runtime(runtime)

    assert seen[0] == (0, 2, 0)
    assert [step for step, _, _ in seen] == [0, 1]


def test_generation_start_is_not_repeated_on_a_retry() -> None:
    node = ScriptedStrategy()
    node.fail_on_call = {2: RuntimeError("the proposal was refused")}
    runtime = _make(node)
    events: list[GenerationStartEvent] = []
    runtime.callbacks.register(GenerationStartEvent, events.append)

    fail_step(runtime, node.fail_on_call[2])
    settle_runtime(runtime)

    assert len(events) == 1
    assert runtime.optimization.step_index == 2


def test_a_failed_generation_start_keeps_its_write_for_the_next_commit() -> None:
    node = ScriptedStrategy()
    runtime = _make(node)
    error = RuntimeError("generation start")
    calls: list[int] = []
    seen: list[int] = []

    def handler(event: GenerationStartEvent) -> None:
        if event_context(event).step == 0:
            calls.append(1)
            seen.append(node.target.value)
            if len(calls) == 1:
                node.target.pending.value = 9
                raise error

    runtime.callbacks.register(GenerationStartEvent, handler)
    assert runtime.step() is StepStatus.ADVANCED

    with pytest.raises(RuntimeError) as info:
        runtime.step()

    assert info.value is error
    assert node.target.value == 0
    assert len(runtime._records.take()) == 1
    assert runtime.optimization.open_step is None

    assert runtime.step() is StepStatus.ADVANCED
    assert node.target.value == 9
    assert not runtime._records
    assert seen == [0, 9]


def test_a_generation_start_failure_stops_its_later_handlers() -> None:
    runtime = _make(BoundedStrategy(stop_at=1))
    error = RuntimeError("generation start")
    calls: list[str] = []
    failed_event: dict[str, Any] = {"event": None}

    def failing(event: GenerationStartEvent) -> None:
        if failed_event["event"] is None:
            failed_event["event"] = event
            calls.append("first")
            raise error

    def later(event: GenerationStartEvent) -> None:
        if event is failed_event["event"]:
            calls.append("later")

    assert runtime.step() is StepStatus.ADVANCED
    runtime.callbacks.register(GenerationStartEvent, failing)
    runtime.callbacks.register(GenerationStartEvent, later)
    with pytest.raises(RuntimeError) as info:
        runtime.step()
    assert info.value is error
    assert calls == ["first"]
    assert runtime.step() is StepStatus.ADVANCED
    assert calls == ["first"]
    assert runtime.step() is StepStatus.FINISHED


def test_a_generation_start_handler_sees_no_open_trial() -> None:
    runtime = _make(BoundedStrategy(stop_at=1))
    seen: list[int | None] = []

    def handler(event: GenerationStartEvent) -> None:
        seen.append(runtime.optimization.open_step)

    runtime.callbacks.register(GenerationStartEvent, handler)
    runtime.step()
    runtime.step()

    assert seen == [None]


# -------------------------------------------------------- publication details


class ReversingEvaluator(ScriptedEvaluator):
    """Return each result block with its row order reversed."""

    def __init__(self) -> None:
        super().__init__()
        self.orders: list[list[int]] = []

    def collect(self, handle: Any, *, wait: bool = True) -> list[EvaluationUpdate]:
        reversed_updates: list[EvaluationUpdate] = []
        for update in super().collect(handle, wait=wait):
            result = update.result
            if result is None or len(update.candidate_ids) < 2:
                reversed_updates.append(update)
                continue
            ids = update.candidate_ids[::-1].copy()
            update_result = EvaluationResult(
                f=result.f[::-1].copy(),
                g=result.g[::-1].copy(),
                candidate_ids=ids,
            )
            self.orders.append(ids.tolist())
            reversed_updates.append(
                EvaluationUpdate(
                    update.request_id,
                    update.status,
                    ids,
                    update_result,
                    update.error,
                    update.sequence,
                )
            )
        return reversed_updates


def test_a_plan_event_reports_rows_in_arrival_order() -> None:
    evaluator = ReversingEvaluator()
    runtime = _make(ScriptedStrategy(n=4), evaluator=evaluator)
    plans: list[PostEvaluationEvent] = []
    runtime.callbacks.register(PostEvaluationEvent, plans.append)
    with closing(runtime):
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        (plan,) = plans
        request = evaluator.submitted[-1]
        arrival_order = evaluator.orders[-1]
        assert request.candidate_ids.tolist() == sorted(arrival_order)
        assert arrival_order != request.candidate_ids.tolist()
        assert require(plan.candidate_ids).tolist() == arrival_order
        offspring_ids = require(plan.offspring).get_array("id")[
            : len(require(plan.offspring))
        ]
        assert offspring_ids.tolist() == arrival_order


def test_step_zero_evaluation_reports_the_ledger_request() -> None:
    evaluator = ScriptedEvaluator()
    runtime = _make(ScriptedStrategy(n=3), evaluator=evaluator)
    events: list[PostEvaluationRequestEvent] = []
    runtime.callbacks.register(PostEvaluationRequestEvent, events.append)

    settle_runtime(runtime)

    (event,) = events
    request = evaluator.submitted[0]
    assert int(require(event.request_id)) == int(request.request_id) >= 0
    assert event.size == len(request.candidate_ids) == 3
    assert event.status is EvaluationStatus.COMPLETED
    assert event.origin_kind == 0
    assert np.array_equal(require(event.candidate_ids), request.candidate_ids)
    assert event_context(event).step == 0
    assert event_context(event).fe == runtime.ledger.charged == 3
    assert event_context(event).gen == 0


def test_request_events_follow_delivery_order_of_split_requests() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.delays[1] = 1
    runtime = _make(ScriptedStrategy(n=4), evaluator=evaluator, max_pending=2)
    seen: list[PostEvaluationRequestEvent] = []
    plans: list[PostEvaluationEvent] = []
    runtime.callbacks.register(PostEvaluationRequestEvent, seen.append)
    runtime.callbacks.register(PostEvaluationEvent, plans.append)

    assert settle_runtime(runtime) is StepStatus.ADVANCED

    issued = [int(request.request_id) for request in evaluator.submitted]
    delivered = [
        int(update.request_id)
        for update in evaluator.updates
        if update.status is EvaluationStatus.COMPLETED
    ]
    assert issued == [1, 2]
    assert delivered == [2, 1]
    assert [int(require(event.request_id)) for event in seen] == delivered
    assert plans == []


@allows_skipped_evaluation
def test_a_plan_reports_its_first_request_and_combined_status() -> None:
    evaluator = ScriptedEvaluator()
    runtime = _make(
        ScriptedStrategy(n=4), evaluator=evaluator, max_pending=2, on_failure="skip"
    )
    plans: list[PostEvaluationEvent] = []
    requests: list[PostEvaluationRequestEvent] = []
    runtime.callbacks.register(PostEvaluationEvent, plans.append)
    runtime.callbacks.register(PostEvaluationRequestEvent, requests.append)
    assert settle_runtime(runtime) is StepStatus.ADVANCED
    evaluator.script[3] = [("fail", 0)]
    requests.clear()

    assert settle_runtime(runtime) is StepStatus.ADVANCED

    (plan,) = plans
    assert int(require(plan.request_id)) == 3
    assert plan.status is EvaluationStatus.FAILED
    assert [int(require(event.request_id)) for event in requests] == [3, 4]
    assert requests[0].status is EvaluationStatus.FAILED
    assert requests[0].size == 0
    assert requests[1].status is EvaluationStatus.COMPLETED


class _NoRowsFailure(ScriptedEvaluator):
    """Return a failed update with an empty result block."""

    def collect(self, handle: Any, *, wait: bool = True) -> list[EvaluationUpdate]:
        updates = super().collect(handle, wait=wait)
        return [
            EvaluationUpdate(
                update.request_id,
                update.status,
                np.empty(0, dtype=np.int64),
                None,
                update.error,
                update.sequence,
            )
            for update in updates
        ]


@allows_skipped_evaluation
def test_an_empty_failed_block_reports_no_result_rows() -> None:
    evaluator = _NoRowsFailure()
    evaluator.default_script = [("fail", 0)]
    runtime = _make(evaluator=evaluator, on_failure="skip")
    seen: list[PostEvaluationRequestEvent] = []
    runtime.callbacks.register(PostEvaluationRequestEvent, seen.append)

    assert settle_runtime(runtime) is StepStatus.ADVANCED

    (event,) = seen
    assert event.status is EvaluationStatus.FAILED
    assert event.size == 0
    assert len(require(event.candidate_ids)) == 0
    assert len(runtime.optimization.published.archive) == 0


@allows_skipped_evaluation
def test_a_failed_block_without_results_reports_no_rows() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.default_script = [("fail", 0)]
    runtime = _make(evaluator=evaluator, on_failure="skip")
    seen: list[PostEvaluationRequestEvent] = []
    runtime.callbacks.register(PostEvaluationRequestEvent, seen.append)

    assert settle_runtime(runtime) is StepStatus.ADVANCED

    (event,) = seen
    assert event.status is EvaluationStatus.FAILED
    assert event.size == 0
    assert len(require(event.candidate_ids)) == 0


def test_a_generated_empty_completion_reports_completed() -> None:
    node = ScriptedStrategy(
        plan_factory=lambda _, __: EvaluationPlan.of(np.empty(0, dtype=np.int64))
    )
    evaluator = ScriptedEvaluator()
    runtime = _make(node, evaluator)
    requests: list[PostEvaluationRequestEvent] = []
    plans: list[PostEvaluationEvent] = []
    runtime.callbacks.register(PostEvaluationRequestEvent, requests.append)
    runtime.callbacks.register(PostEvaluationEvent, plans.append)

    assert settle_runtime(runtime) is StepStatus.ADVANCED
    assert settle_runtime(runtime) is StepStatus.ADVANCED

    assert not evaluator.submitted
    assert all(
        item.size == 0 and item.status is EvaluationStatus.COMPLETED
        for item in requests
    )
    assert len(plans) == 1 and plans[0].status is EvaluationStatus.COMPLETED


def test_orphan_requests_are_reported_in_both_result_modes() -> None:
    for mode in ("budget", "reproducible"):
        evaluator = ScriptedEvaluator()
        evaluator.default_script = [("partial", 2), ("silent", 0), ("complete", 0)]
        node = ScriptedStrategy(n=4, completion="partial_allowed", vary=True)
        error = RuntimeError("trial")
        node.fail_apply_on[1] = error
        runtime = _make(node, evaluator, seed=73, failed_trial_results=mode)
        seen: list[int] = []
        runtime.callbacks.register(
            PostEvaluationRequestEvent,
            lambda event: seen.append(int(require(event.request_id))),
        )

        with pytest.raises(RuntimeError):
            runtime.step()
        assert settle_runtime(runtime) is StepStatus.ADVANCED

        assert sorted(seen) == [1, 2]
        if mode == "budget":
            orphan_ids = {
                request_id for request_id, _ in runtime.optimization.orphan_ids(0)
            }
            assert orphan_ids == {1}


# ------------------------------------------------------------ owned values


def test_a_collection_view_exposes_only_read_members() -> None:
    runtime = _make()
    captured: dict[str, Any] = {}

    def handler(event: PostEvaluationRequestEvent) -> None:
        if event_context(event).step == 0:
            return
        view = event_context(event).population
        assert isinstance(view, _ReadOnlyCollection)
        assert len(view) == 8
        array = view.get_array("f")
        assert array.flags.writeable is False
        with pytest.raises(ValueError):
            array.setflags(write=True)
        with pytest.raises(ValueError):
            array[0] = 1.0
        columns = view.columns
        assert columns
        for column in columns.values():
            with pytest.raises(ValueError):
                column.setflags(write=True)
        assert view.candidate_ids.flags.writeable is False
        assert view.value_version >= 0
        extracted = view.extract(np.arange(len(view)))
        assert isinstance(extracted, Population)
        extracted.truncate(0)
        schema = view.schema
        assert set(columns) <= set(schema)
        for name, column in columns.items():
            assert schema[name].dtype == column.dtype
        with pytest.raises(TypeError):
            schema["extra"] = None
        captured["view"] = view
        for name in (
            "argsort",
            "attrs",
            "constraints",
            "dominator",
            "empty_like",
            "genomes",
            "get_cache",
            "get_knn",
            "individual_class",
            "space",
        ):
            with pytest.raises(AttributeError):
                getattr(view, name)
        for name in (
            "add_columns",
            "append",
            "clear",
            "delete",
            "drop_columns",
            "extend",
            "mod_structure",
            "mod_value",
            "reorder",
            "set_cache",
            "truncate",
            "update_array",
            "update_rows",
        ):
            with pytest.raises(AttributeError):
                getattr(view, name)
        with pytest.raises(AttributeError):
            event_context(event).archive.add
        with pytest.raises(AttributeError):
            view.f = np.zeros(4)
        with pytest.raises(AttributeError):
            del view.f
        with pytest.raises(TypeError):
            view[0]
        with pytest.raises(TypeError):
            iter(view)

    runtime.callbacks.register(PostEvaluationRequestEvent, handler)
    runtime.step()
    runtime.step()

    assert len(captured["view"]) == 8


def test_plan_candidates_are_a_collection_view_with_protected_ids() -> None:
    runtime = _make()
    captured: dict[str, Any] = {}

    def handler(event: PostEvaluationEvent) -> None:
        assert isinstance(require(event.offspring), CollectionView)
        assert len(require(event.offspring)) == len(require(event.candidate_ids))
        assert require(event.candidate_ids).flags.writeable is False
        with pytest.raises(ValueError):
            require(event.candidate_ids).setflags(write=True)
        with pytest.raises(ValueError):
            require(event.offspring).get_array("f").setflags(write=True)
        captured["offspring"] = require(event.offspring)

    runtime.callbacks.register(PostEvaluationEvent, handler)
    runtime.step()
    assert "offspring" not in captured
    runtime.step()

    assert captured["offspring"].get_array("id").flags.writeable is False


def test_contiguous_array_borrow_is_read_only_and_base_safe() -> None:
    value = np.arange(6.0)

    borrowed = borrow_array(value)

    assert not np.shares_memory(borrowed, value)
    assert borrowed.tolist() == value.tolist()
    assert_unwritable_chain(borrowed)
    with pytest.raises(ValueError):
        borrowed[0] = 1.0


def test_f_contiguous_array_borrow_keeps_element_layout_and_base_safe() -> None:
    value = np.asfortranarray(np.arange(12.0).reshape(3, 4))

    borrowed = borrow_array(value)

    assert borrowed.shape == value.shape
    assert borrowed.flags.f_contiguous is True
    assert borrowed[0].tolist() == value[0].tolist()
    assert borrowed[:, 0].tolist() == value[:, 0].tolist()
    assert_unwritable_chain(borrowed)


def test_strided_array_borrow_copies_and_is_base_safe() -> None:
    value = np.arange(10.0)[::2]

    borrowed = borrow_array(value)

    assert not np.shares_memory(borrowed, value)
    assert borrowed.tolist() == value.tolist()
    with pytest.raises(ValueError):
        borrowed.setflags(write=True)
    base = require(borrowed.base)
    assert isinstance(base, np.ndarray)
    with pytest.raises(ValueError):
        base.setflags(write=True)
    with pytest.raises(ValueError):
        borrowed[0] = 1.0


# --------------------------------------------------------------- lifecycle


def test_a_run_end_failure_leaves_the_run_finished() -> None:
    runtime = _make(BoundedStrategy(stop_at=0))
    error = RuntimeError("the run end refused")
    seen: list[int] = []
    runtime.callbacks.register(PostEvaluationRequestEvent, lambda event: seen.append(1))
    runtime.callbacks.register(RunEndEvent, _raise_once_handler(error))
    runtime.callbacks.register(RunEndEvent, lambda event: seen.append(2))

    assert runtime.step() is StepStatus.ADVANCED
    with pytest.raises(RuntimeError) as info:
        runtime.step()

    assert info.value is error
    assert runtime.optimization.finished is True
    assert runtime.optimization.step_index == 1
    assert seen == [1, 2]

    assert runtime.step() is StepStatus.FINISHED
    assert seen == [1, 2]


def _raise_once_handler(error: BaseException) -> Any:
    def handler(event: Any) -> None:
        raise error

    return handler


def test_a_generation_failure_after_an_empty_proposal_keeps_finished() -> None:
    runtime = _make(EmptyProposalStrategy(stop_at=99))
    error = RuntimeError("generation observer")
    end: list[int] = []
    runtime.callbacks.register(
        RunEndEvent, lambda event: end.append(event_context(event).step)
    )
    _raise_once(runtime, GenerationEndEvent, error)
    assert runtime.step() is StepStatus.ADVANCED

    with pytest.raises(RuntimeError) as info:
        runtime.step()

    assert info.value is error
    assert runtime.optimization.finished is True
    assert runtime.optimization.finish_reason == "empty_proposal"
    assert runtime.optimization.step_index == 2
    assert end == [1]

    assert runtime.step() is StepStatus.FINISHED
    assert end == [1]


# ------------------------------------------------------------ close structure

_LIFECYCLE = (
    RunStartEvent,
    GenerationStartEvent,
    PostEvaluationRequestEvent,
    PostEvaluationEvent,
    GenerationEndEvent,
    RunEndEvent,
)


@pytest.mark.parametrize(
    ("event_type", "preliminary", "expected"),
    [
        (RunStartEvent, 0, (1, 1)),
        (GenerationStartEvent, 1, (1, 1)),
        (PostEvaluationRequestEvent, 0, (0, 1)),
        (PostEvaluationEvent, 1, (2, 2)),
        (GenerationEndEvent, 1, (2, 2)),
        (RunEndEvent, 2, (2, 2)),
    ],
)
def test_closing_from_each_lifecycle_event_stops_later_call_outs(
    monkeypatch: pytest.MonkeyPatch,
    event_type: type,
    preliminary: int,
    expected: tuple[int, int],
) -> None:
    node = BoundedStrategy(stop_at=1)
    node.probe = Probe()
    runtime = _make(node)
    for _ in range(preliminary):
        assert runtime.step() is StepStatus.ADVANCED
    state = {"closed": False}
    later: list[str] = []
    nested: list[ProbeEvent] = []
    calls: list[int] = []
    original = _Runtime._finish_close

    def counted(self: _Runtime) -> None:
        if not self._closed:
            calls.append(1)
        original(self)

    def build(
        ctx: Any, inputs: Any, output: Any, position: Any, receiver: Any
    ) -> ProbeEvent:
        return ProbeEvent(ctx=ctx, value=int(inputs["value"]), result=int(output))

    monkeypatch.setattr(_Runtime, "_finish_close", counted)
    register_role_event("event_probe", "touch", "after", build)
    try:
        runtime.callbacks.register(ProbeEvent, nested.append)
        for other in _LIFECYCLE:
            if other is event_type:
                continue
            runtime.callbacks.register(
                other,
                lambda event: later.append(type(event).__name__)
                if state["closed"]
                else None,
            )

        def closing(event: Any) -> None:
            state["closed"] = True
            runtime.close()
            node.probe.touch(1)

        runtime.callbacks.register(event_type, closing)

        with pytest.raises(ConfigurationError) as info:
            runtime.step()

        assert info.value.code == "runtime_closed"
        assert runtime.closed is True
        assert len(calls) == 1
        assert later == []
        assert nested == []
        assert (runtime.optimization.step_index, len(node.calls)) == expected
        applied = len(node.applied)
        with pytest.raises(ConfigurationError):
            runtime.step()
        assert len(node.applied) == applied
    finally:
        unregister_role_event("event_probe", "touch", "after")

    entry_runtime = _make()
    entry_runtime._close_requested = True
    with pytest.raises(_CloseRequestedError):
        entry_runtime._dispatch(
            RunStartEvent(ctx=entry_runtime.optimization._observation)
        )
    entry_runtime.close()

    exit_runtime = _make()

    def exit_handler(event: Any) -> None:
        exit_runtime._close_requested = True

    exit_runtime.callbacks.register(RunStartEvent, exit_handler)
    with pytest.raises(_CloseRequestedError):
        exit_runtime._dispatch(
            RunStartEvent(ctx=exit_runtime.optimization._observation)
        )
    exit_runtime.close()


def test_closing_from_a_translated_before_handler_stops_the_role_body() -> None:
    log: list[str] = []

    class BodyProbe(Probe):
        def touch(self, value: int) -> int:
            log.append("role body")
            return super().touch(value)

    @dataclass
    class Before(Event):
        pass

    def build(
        ctx: Any, inputs: Any, output: Any, position: Any, receiver: Any
    ) -> Before:
        return Before(ctx)

    register_role_event("event_probe", "touch", "before", build)
    runtime = _make(ProbedStrategy(BodyProbe(), stop_at=1))
    try:

        def close(event: Before) -> None:
            log.append("close")
            runtime.close()

        runtime.callbacks.register(Before, close)
        with pytest.raises(ConfigurationError) as info:
            runtime.step()
        assert info.value.code == "runtime_closed"
        assert log == ["close"]
        assert runtime.optimization.step_index == 0
    finally:
        unregister_role_event("event_probe", "touch", "before")


def test_closing_from_a_translated_after_handler_stops_publication() -> None:
    log: list[str] = []

    @dataclass
    class After(Event):
        pass

    def build(
        ctx: Any, inputs: Any, output: Any, position: Any, receiver: Any
    ) -> After:
        return After(ctx)

    register_role_event("event_probe", "touch", "after", build)
    runtime = _make(ProbedStrategy(Probe(), stop_at=1))
    try:

        def close(event: After) -> None:
            log.append("close")
            runtime.close()

        runtime.callbacks.register(After, close)
        with pytest.raises(ConfigurationError) as info:
            runtime.step()
        assert info.value.code == "runtime_closed"
        assert log == ["close"]
        assert runtime.optimization.step_index == 0
    finally:
        unregister_role_event("event_probe", "touch", "after")


def test_a_builder_close_stops_before_the_handler() -> None:
    log: list[str] = []
    runtime: list[_Runtime] = []

    @dataclass
    class Before(Event):
        pass

    def build(
        ctx: Any, inputs: Any, output: Any, position: Any, receiver: Any
    ) -> Before:
        log.append("builder")
        runtime[0].close()
        return Before(ctx)

    register_role_event("event_probe", "touch", "before", build)
    runtime.append(_make(ProbedStrategy(Probe(), stop_at=1)))
    try:
        runtime[0].callbacks.register(Before, lambda event: log.append("handler"))
        with pytest.raises(ConfigurationError) as info:
            runtime[0].step()
        assert info.value.code == "runtime_closed"
        assert log == ["builder"]
        assert runtime[0].optimization.step_index == 0
    finally:
        unregister_role_event("event_probe", "touch", "before")


def test_close_wins_over_a_request_event_handler_failure() -> None:
    runtime = _make()
    error = RuntimeError("request handler")

    def handler(event: PostEvaluationRequestEvent) -> None:
        runtime.close()
        raise error

    runtime.callbacks.register(PostEvaluationRequestEvent, handler)

    with pytest.raises(ConfigurationError) as info:
        runtime.step()

    assert info.value.code == "runtime_closed"
    assert info.value.__cause__ is error
    assert runtime.fatal is False


def test_close_wins_over_a_poll_failure() -> None:
    class ClosingEvaluator(ScriptedEvaluator):
        def __init__(self, runtime: list[_Runtime]) -> None:
            super().__init__()
            self.runtime = runtime

        def collect(self, handle: Any, *, wait: bool = True) -> list[EvaluationUpdate]:
            self.runtime[0].close()
            raise RuntimeError("collect failure")

    runtime: list[_Runtime] = []
    evaluator = ClosingEvaluator(runtime)
    runtime.append(_make(evaluator=evaluator))

    with pytest.raises(ConfigurationError) as info:
        runtime[0].step()

    assert info.value.code == "runtime_closed"
    assert isinstance(info.value.__cause__, RuntimeError)
    assert str(info.value.__cause__) == "collect failure"


def test_close_during_a_waiting_poll_closes_the_run() -> None:
    class ClosingEvaluator(ScriptedEvaluator):
        def __init__(self, runtime: list[_Runtime]) -> None:
            super().__init__()
            self.runtime = runtime

        def collect(self, handle: Any, *, wait: bool = True) -> list[EvaluationUpdate]:
            self.runtime[0].close()
            return []

    runtime: list[_Runtime] = []
    runtime.append(_make(evaluator=ClosingEvaluator(runtime)))

    with pytest.raises(ConfigurationError) as info:
        runtime[0].step()

    assert info.value.code == "runtime_closed"


def test_nested_step_after_close_is_refused_first() -> None:
    runtime = _make()
    seen: list[str] = []

    def handler(event: RunStartEvent) -> None:
        runtime.close()
        try:
            runtime.step()
        except ConfigurationError as error:
            seen.append(require(error.code))

    runtime.callbacks.register(RunStartEvent, handler)
    with pytest.raises(ConfigurationError) as info:
        runtime.step()

    assert seen == ["runtime_reentered"]
    assert info.value.code == "runtime_closed"
    assert runtime.closed is True


def test_a_role_call_publishes_the_translated_event(
    probe_translation: Any,
) -> None:
    runtime = _make(ProbedStrategy(Probe(), n=2, stop_at=1))
    events: list[ProbeEvent] = []
    runtime.callbacks.register(ProbeEvent, events.append)

    runtime.step()

    (event,) = events
    assert event.value == 0
    assert event.result == 1
    assert event_context(event).step == 0


def test_a_role_without_a_translation_publishes_nothing() -> None:
    runtime = _make(ProbedStrategy(Probe(), stop_at=1))
    events: list[ProbeEvent] = []
    runtime.callbacks.register(ProbeEvent, events.append)

    runtime.step()

    assert events == []


def test_a_translation_builder_receives_position_and_receiver() -> None:
    facts: list[tuple[Any, Any]] = []

    def build(
        ctx: Any, inputs: Any, output: Any, position: Any, receiver: Any
    ) -> ProbeEvent:
        facts.append((position, receiver))
        return ProbeEvent(ctx=ctx, value=int(inputs["value"]), result=int(output))

    register_role_event("event_probe", "touch", "after", build)
    try:
        assert _make(ProbedStrategy(Probe(), stop_at=1)).step() is StepStatus.ADVANCED
    finally:
        unregister_role_event("event_probe", "touch", "after")

    assert facts
    position, receiver = facts[0]
    assert position is not None
    assert isinstance(receiver, Probe)


def test_a_handler_that_calls_a_role_starts_a_fresh_boundary(
    probe_translation: Any,
) -> None:
    node = ProbedStrategy(Probe(), stop_at=1)
    runtime = _make(node)
    seen: list[ProbeEvent] = []
    runtime.callbacks.register(ProbeEvent, seen.append)

    def handler(event: PostEvaluationRequestEvent) -> None:
        if event_context(event).step == 0:
            node.probe.touch(7)

    runtime.callbacks.register(PostEvaluationRequestEvent, handler)

    runtime.step()

    assert [event.value for event in seen] == [0, 7]


def test_a_role_entered_from_a_runtime_handler_is_an_independent_boundary() -> None:
    inner = _make()

    class InnerCallingProbe(Probe):
        def touch(self, value: int) -> int:
            assert inner.step() is StepStatus.ADVANCED
            return super().touch(value)

    probe = InnerCallingProbe()
    outer = _make(ProbedStrategy(probe, stop_at=1), trace=True)
    inner.callbacks.register(RunStartEvent, lambda event: probe.inspect(None))

    assert outer.step() is StepStatus.ADVANCED

    records = [
        record
        for record in outer.hooks.trace or []
        if record.role == "event_probe" and record.method == "inspect"
    ]
    assert len(records) == 2
    assert records[0].parent is None
    assert records[1].parent is not None


def test_a_runtime_handler_write_to_a_calling_role_component_is_external() -> None:
    inner = _make()

    @runtime_parameters("value")
    class WritingProbe(Probe):
        def __init__(self) -> None:
            self._value = 0

        @property
        def value(self) -> int:
            return self._value

        @value.setter
        def value(self, value: int) -> None:
            self._value = int(value)

        def touch(self, value: int) -> int:
            assert inner.step() is StepStatus.ADVANCED
            return super().touch(value)

    probe = WritingProbe()
    outer = _make(ProbedStrategy(probe, stop_at=1))
    inner.callbacks.register(
        RunStartEvent, lambda event: setattr(probe.pending, "value", 5)
    )

    assert outer.step() is StepStatus.ADVANCED

    assert probe.value == 0
    assert len(outer._records.take()) == 1


def test_dispatch_delivers_a_configuration_event() -> None:
    runtime = _make()
    seen: list[Event] = []
    runtime.callbacks.register(ConfigurationCommittedEvent, seen.append)
    event = ConfigurationCommittedEvent(
        ctx=runtime.optimization._observation, version=1, changes=()
    )

    runtime._dispatch(event)

    assert seen == [event]


def test_a_base_event_handler_does_not_receive_subclass_events() -> None:
    runtime = _make()
    base: list[Event] = []
    exact: list[RunStartEvent] = []
    runtime.callbacks.register(Event, base.append)
    runtime.callbacks.register(RunStartEvent, exact.append)

    runtime.step()

    assert base == []
    assert len(exact) == 1


# --------------------------------------------------------------- trajectories


def test_events_of_an_interrupted_run_match_an_uninterrupted_run() -> None:
    clean = _make(BoundedStrategy(stop_at=2))
    clean_log: list[Any] = []
    for event_type in _LIFECYCLE:
        _record(clean, event_type, clean_log)
    assert _drive(clean) == []

    failed_node = BoundedStrategy(stop_at=2)
    failed_node.fail_apply_on = {2: RuntimeError("the delivery was refused")}
    failed = _make(failed_node)
    failed_log: list[Any] = []
    for event_type in _LIFECYCLE:
        _record(failed, event_type, failed_log)

    failures = _drive(failed)

    assert [str(error) for error in failures] == ["the delivery was refused"]
    assert _event_facts(failed_log) == _event_facts(clean_log)
    assert published_snapshot(failed) == published_snapshot(clean)
    assert failed.optimization.step_index == clean.optimization.step_index
    assert failed.allocator.next_value == clean.allocator.next_value
    assert _stream_states(failed) == _stream_states(clean)


def test_registering_handlers_does_not_change_the_trajectory() -> None:
    quiet = _make(BoundedStrategy(stop_at=2))
    assert _drive(quiet) == []

    loud = _make(BoundedStrategy(stop_at=2))
    log: list[Any] = []
    for event_type in _LIFECYCLE:
        _record(loud, event_type, log)

    def read(event: PostEvaluationEvent) -> None:
        assert len(require(event.offspring)) == len(require(event.candidate_ids))
        assert event_context(event).population.get_array("f").flags.writeable is False

    loud.callbacks.register(PostEvaluationEvent, read)

    assert _drive(loud) == []
    assert published_snapshot(loud) == published_snapshot(quiet)
    assert loud.allocator.next_value == quiet.allocator.next_value
    assert _stream_states(loud) == _stream_states(quiet)


def test_a_rolled_back_trial_repeats_only_the_delivered_request_event() -> None:
    node = ScriptedStrategy()
    node.fail_apply_on = {1: RuntimeError("the first delivery was refused")}
    runtime = _make(node)
    log: list[Any] = []
    for event_type in (
        PostEvaluationRequestEvent,
        PostEvaluationEvent,
        GenerationEndEvent,
    ):
        _record(runtime, event_type, log)

    with pytest.raises(RuntimeError, match="first delivery was refused"):
        runtime.step()

    assert _names(log) == ["PostEvaluationRequestEvent"]
    assert runtime.optimization.step_index == 0
    assert len(runtime.optimization.published.population) == 0

    settle_runtime(runtime)

    assert _names(log) == ["PostEvaluationRequestEvent", "PostEvaluationRequestEvent"]
    assert runtime.optimization.step_index == 1


def test_a_handler_write_during_a_publication_waits_for_the_commit_point() -> None:
    node = ScriptedStrategy(n=2)
    runtime = _make(node)

    def handler(event: PostEvaluationRequestEvent) -> None:
        if event_context(event).step == 0:
            node.target.pending.value = 9

    runtime.callbacks.register(PostEvaluationRequestEvent, handler)
    runtime.step()

    assert node.target.log == []
    assert len(runtime._records.take()) == 1

    runtime.step()

    assert node.target.log == [9]


def test_an_observation_failure_happens_before_publication(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    error = RuntimeError("observation build")
    real = driver_module.OptimizationState
    armed: list[bool] = [False]

    def building(**kwargs: Any) -> Any:
        if armed[0]:
            raise error
        return real(**kwargs)

    class ArmAfterResults(ScriptedStrategy):
        def apply_results(
            self,
            results: Any,
            population: Any,
            archive: Any,
            *,
            progress: Any,
            comparator=None,
        ) -> Any:
            outcome = super().apply_results(
                results, population, archive, progress=progress, comparator=comparator
            )
            armed[0] = True
            return outcome

    monkeypatch.setattr(driver_module, "OptimizationState", building)
    runtime = _runtime_configured(
        scripted_optimizer_root(ArmAfterResults()),
        sphere_problem_bounded_by_five(),
        ScriptedEvaluator(),
        seed=11,
    )
    initial = runtime.allocator.next_value

    with pytest.raises(RuntimeError) as info:
        runtime.step()

    assert info.value is error
    assert runtime.optimization.step_index == 0
    assert len(runtime.optimization.published.population) == 0
    assert runtime.allocator.next_value == initial

    armed[0] = False
    monkeypatch.setattr(driver_module, "OptimizationState", real)
    assert runtime.step() is StepStatus.ADVANCED
    assert runtime.optimization.step_index == 1
    assert len(runtime.optimization.published.population) > 0


def test_a_translated_namedtuple_keeps_its_fields() -> None:
    from collections import namedtuple

    Pair = namedtuple("Pair", "array label")

    class OutputProbe(Probe):
        def touch(self, value: int) -> Any:
            return Pair(np.arange(3), "a label")

    @dataclass
    class Received(Event):
        payload: Any = None

    def build(ctx: Any, inputs: Any, output: Any, position: Any, receiver: Any) -> Any:
        return Received(ctx, output)

    register_role_event("event_probe", "touch", "after", build)
    runtime = _make(ProbedStrategy(OutputProbe(), stop_at=1))
    events: list[Received] = []
    runtime.callbacks.register(Received, events.append)
    try:
        runtime.step()
    finally:
        unregister_role_event("event_probe", "touch", "after")

    (event,) = events
    assert type(event.payload) is Pair
    assert event.payload.label == "a label"
    assert event.payload.array.tolist() == [0, 1, 2]


def test_a_failing_request_event_handler_makes_the_run_fatal() -> None:
    runtime = _make()
    error = RuntimeError("the request handler refused")

    def handler(event: PostEvaluationRequestEvent) -> None:
        raise error

    runtime.callbacks.register(PostEvaluationRequestEvent, handler)

    with pytest.raises(EvaluationFatalError) as info:
        runtime.step()

    assert info.value.__cause__ is error
    assert "post-evaluation-request callback failed" in str(info.value)
    assert runtime.fatal is True
    assert runtime.optimization.step_index == 0
    assert len(runtime.optimization.published.archive) == 0

    with pytest.raises(EvaluationFatalError) as again:
        runtime.step()

    assert again.value is info.value


def test_run_start_reaches_a_supplied_callback_manager() -> None:
    from saealib.callback import CallbackManager

    manager = CallbackManager()
    seen: list[int] = []
    manager.register(
        RunStartEvent, lambda event: seen.append(event_context(event).step)
    )
    runtime = _make(callbacks=manager)

    runtime.step()

    assert seen == [0]
    assert runtime.callbacks is manager


def test_close_from_a_role_body_stops_the_step() -> None:
    holder: list[_Runtime] = []

    class ClosingProbe(Probe):
        def touch(self, value: int) -> int:
            holder[0].close()
            return super().touch(value)

    holder.append(_make(ProbedStrategy(ClosingProbe(), stop_at=1)))

    with pytest.raises(ConfigurationError) as info:
        holder[0].step()

    assert info.value.code == "runtime_closed"
    assert holder[0].optimization.step_index == 0
    assert holder[0].closed is True


def test_close_from_an_observation_build_stops_before_publication(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = driver_module.OptimizationState
    holder: list[_Runtime] = []

    def closing(**kwargs: Any) -> Any:
        if holder:
            holder[0].close()
        return real(**kwargs)

    runtime = _runtime_configured(
        scripted_optimizer_root(ScriptedStrategy()),
        sphere_problem_bounded_by_five(),
        ScriptedEvaluator(),
        seed=11,
    )
    holder.append(runtime)
    monkeypatch.setattr(driver_module, "OptimizationState", closing)

    with pytest.raises(ConfigurationError) as info:
        runtime.step()

    assert info.value.code == "runtime_closed"
    assert runtime.optimization.step_index == 0
    assert len(runtime.optimization.published.population) == 0


def test_an_object_column_is_an_independent_readable_copy() -> None:
    class TagHelper(Component):
        def get_required_attrs(self, problem: Problem) -> list[Any]:
            return [PopulationAttribute("tag", object, (), default=None)]

    register_role(
        TagHelper,
        Role(
            name="tag_helper_test",
            methods=(
                RoleMethod(
                    name="get_required_attrs",
                    parameters=(ParameterSpec("problem"),),
                    returns="attributes",
                ),
            ),
        ),
    )

    class TagStrategy(ScriptedStrategy):
        def __init__(self) -> None:
            super().__init__()
            self.helper = TagHelper()

    runtime = _make(TagStrategy())
    seen: dict[str, Any] = {}

    def handler(event: PostEvaluationRequestEvent) -> None:
        view = event_context(event).population
        array = view.get_array("tag")
        assert array.dtype == object
        assert array.flags.writeable is False
        columns = view.columns
        assert "tag" in columns
        assert "f" in columns
        assert view.tag.dtype == object
        seen["columns"] = list(columns)

    runtime.callbacks.register(PostEvaluationRequestEvent, handler)
    assert runtime.step() is StepStatus.ADVANCED

    assert "f" in seen["columns"]
    assert runtime.fatal is False


def test_schema_names_that_collide_with_members_are_read_as_columns() -> None:
    class CollidingHelper(Component):
        def get_required_attrs(self, problem: Problem) -> list[Any]:
            return [
                PopulationAttribute("clear", float, (), default=0.0),
                PopulationAttribute("space", float, (), default=0.0),
                PopulationAttribute("add_columns", float, (), default=0.0),
            ]

    register_role(
        CollidingHelper,
        Role(
            name="colliding_helper_test",
            methods=(
                RoleMethod(
                    name="get_required_attrs",
                    parameters=(ParameterSpec("problem"),),
                    returns="attributes",
                ),
            ),
        ),
    )

    class CollidingStrategy(ScriptedStrategy):
        def __init__(self) -> None:
            super().__init__()
            self.helper = CollidingHelper()

    runtime = _make(CollidingStrategy())

    def handler(event: PostEvaluationRequestEvent) -> None:
        if event_context(event).step == 0:
            return
        view = event_context(event).population
        for name in ("clear", "space", "add_columns"):
            value = getattr(view, name)
            assert isinstance(value, np.ndarray)
            assert value.shape == (8,)
            assert not callable(value)

    runtime.callbacks.register(PostEvaluationRequestEvent, handler)
    assert runtime.step() is StepStatus.ADVANCED
    assert runtime.step() is StepStatus.ADVANCED

    assert len(runtime.optimization.published.population) == 8


def test_initial_observation_failure_releases_the_binding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = driver_module.OptimizationState

    def failing(**kwargs: Any) -> Any:
        raise RuntimeError("observation build")

    root = ScriptedStrategy()
    monkeypatch.setattr(driver_module, "OptimizationState", failing)
    with pytest.raises(RuntimeError):
        _runtime_configured(
            scripted_optimizer_root(root),
            sphere_problem_bounded_by_five(),
            ScriptedEvaluator(),
            seed=1,
        )
    monkeypatch.setattr(driver_module, "OptimizationState", real)

    assert _make(root).step() is StepStatus.ADVANCED


def test_a_close_requested_from_a_poll_is_not_wrapped() -> None:
    holder: list[_Runtime] = []

    class PollCloseEvaluator(ScriptedEvaluator):
        def collect(self, handle: Any, *, wait: bool = True) -> list[EvaluationUpdate]:
            holder[0].close()
            raise _CloseRequestedError()

    holder.append(_make(evaluator=PollCloseEvaluator()))

    with pytest.raises(ConfigurationError) as info:
        holder[0].step()

    assert info.value.code == "runtime_closed"
    assert info.value.__cause__ is None


def test_request_result_rows_accumulate_over_partial_blocks() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.default_script = [("partial", 2), ("complete", 0)]
    runtime = _make(ScriptedStrategy(n=4), evaluator=evaluator)
    seen: list[PostEvaluationRequestEvent] = []
    runtime.callbacks.register(PostEvaluationRequestEvent, seen.append)

    assert settle_runtime(runtime) is StepStatus.ADVANCED

    (event,) = seen
    assert event.size == 4
    assert require(event.candidate_ids).tolist() == [0, 1, 2, 3]


def test_a_budget_refusal_before_submission_reports_no_rows() -> None:
    runtime = _make(ScriptedStrategy(n=4), ScriptedEvaluator(), hard_max_fe=2)
    seen: list[PostEvaluationRequestEvent] = []
    runtime.callbacks.register(PostEvaluationRequestEvent, seen.append)

    assert settle_runtime(runtime) is StepStatus.FINISHED
    assert runtime.optimization.finish_reason == "hard_max_fe"

    assert runtime.ledger.charged == 0
    assert seen[-1].status is EvaluationStatus.CANCELLED
    assert seen[-1].size == 0


def test_publication_events_are_ordered_plan_request_generation() -> None:
    runtime = _make(BoundedStrategy(stop_at=2))
    log: list[Any] = []
    for event_type in _LIFECYCLE:
        _record(runtime, event_type, log)
    assert runtime.step() is StepStatus.ADVANCED
    log.clear()

    assert runtime.step() is StepStatus.ADVANCED

    names = _names(log)
    assert names == [
        "GenerationStartEvent",
        "PostEvaluationEvent",
        "PostEvaluationRequestEvent",
        "GenerationEndEvent",
    ]


def test_a_plan_handler_failure_delivers_the_rest_of_the_publication() -> None:
    node = BoundedStrategy(stop_at=3)
    runtime = _make(node)
    log: list[Any] = []
    for event_type in _LIFECYCLE:
        _record(runtime, event_type, log)
    error = RuntimeError("plan observer")
    state = {"raised": False}

    def handler(event: PostEvaluationEvent) -> None:
        if event_context(event).step == 1 and not state["raised"]:
            state["raised"] = True
            raise error

    runtime.callbacks.register(PostEvaluationEvent, handler)

    failures = _drive(runtime)

    assert failures == [error]
    generation_end = [
        event_context(event).step
        for event in log
        if isinstance(event, GenerationEndEvent)
    ]
    assert generation_end == [1, 2, 3]
    assert not runtime.fatal
    assert runtime.step() is StepStatus.FINISHED


def test_a_post_publication_request_handler_failure_delivers_later_events() -> None:
    runtime = _make(BoundedStrategy(stop_at=3))
    log: list[Any] = []
    for event_type in _LIFECYCLE:
        _record(runtime, event_type, log)
    error = RuntimeError("request observer")
    state = {"raised": False}

    def handler(event: PostEvaluationRequestEvent) -> None:
        if event_context(event).step == 1 and not state["raised"]:
            state["raised"] = True
            raise error

    runtime.callbacks.register(PostEvaluationRequestEvent, handler)
    assert runtime.step() is StepStatus.ADVANCED
    log.clear()

    with pytest.raises(RuntimeError) as info:
        runtime.step()

    assert info.value is error
    assert [type(event).__name__ for event in log] == [
        "GenerationStartEvent",
        "PostEvaluationEvent",
        "PostEvaluationRequestEvent",
        "GenerationEndEvent",
    ]
    assert runtime.optimization.step_index == 2
    assert not runtime.fatal

    log.clear()
    assert runtime.step() is StepStatus.ADVANCED
    assert [type(event).__name__ for event in log][-1] == "GenerationEndEvent"


def test_a_keyboard_interrupt_after_publication_delivers_later_events() -> None:
    runtime = _make(BoundedStrategy(stop_at=3))
    log: list[Any] = []
    for event_type in _LIFECYCLE:
        _record(runtime, event_type, log)
    interrupt = KeyboardInterrupt("request observer")
    state = {"raised": False}

    def handler(event: PostEvaluationEvent) -> None:
        if event_context(event).step == 1 and not state["raised"]:
            state["raised"] = True
            raise interrupt

    runtime.callbacks.register(PostEvaluationEvent, handler)
    assert runtime.step() is StepStatus.ADVANCED
    log.clear()

    with pytest.raises(KeyboardInterrupt) as info:
        runtime.step()

    assert info.value is interrupt
    assert [type(event).__name__ for event in log] == [
        "GenerationStartEvent",
        "PostEvaluationEvent",
        "PostEvaluationRequestEvent",
        "GenerationEndEvent",
    ]
    assert runtime.optimization.step_index == 2
    assert not runtime.fatal
    log.clear()
    assert runtime.step() is StepStatus.ADVANCED


@pytest.mark.parametrize("failure", [SystemExit("stop"), GeneratorExit("stop")])
def test_a_process_exit_after_publication_propagates_immediately(
    failure: BaseException,
) -> None:
    runtime = _make(BoundedStrategy(stop_at=3))
    ended: list[int] = []
    state = {"raised": False}

    def fail(event: PostEvaluationEvent) -> None:
        if event_context(event).step == 1 and not state["raised"]:
            state["raised"] = True
            raise failure

    runtime.callbacks.register(PostEvaluationEvent, fail)
    runtime.callbacks.register(
        GenerationEndEvent, lambda event: ended.append(event_context(event).step)
    )
    assert runtime.step() is StepStatus.ADVANCED
    with pytest.raises(type(failure)) as info:
        runtime.step()
    assert info.value is failure
    assert ended == []
    assert not runtime.fatal


def test_later_handlers_of_a_publication_event_run_and_keep_their_failures() -> None:
    runtime = _make(BoundedStrategy(stop_at=3))
    first = RuntimeError("first observer")
    second = ValueError("second observer")
    calls: list[str] = []

    def failing_first(event: GenerationEndEvent) -> None:
        if event_context(event).step == 1:
            calls.append("first")
            raise first

    def failing_second(event: GenerationEndEvent) -> None:
        if event_context(event).step == 1:
            calls.append("second")
            raise second

    def record_third(event: GenerationEndEvent) -> None:
        if event_context(event).step == 1:
            calls.append("third")

    runtime.callbacks.register(GenerationEndEvent, failing_first)
    runtime.callbacks.register(GenerationEndEvent, failing_second)
    runtime.callbacks.register(GenerationEndEvent, record_third)
    assert runtime.step() is StepStatus.ADVANCED
    with pytest.raises(RuntimeError) as info:
        runtime.step()
    assert info.value is first
    assert calls == ["first", "second", "third"]
    notes = " ".join(getattr(first, "__notes__", ()))
    assert "ValueError" in notes
    assert "second observer" in notes
    assert runtime.step() is StepStatus.ADVANCED


def test_an_unprintable_later_failure_keeps_the_first_error() -> None:
    class UnprintableError(Exception):
        def __str__(self) -> str:
            raise RuntimeError("cannot describe this")

    runtime = _make(BoundedStrategy(stop_at=3))
    first = RuntimeError("first observer")

    def fail_first(event: GenerationEndEvent) -> None:
        raise first

    def fail_later(event: GenerationEndEvent) -> None:
        raise UnprintableError()

    runtime.callbacks.register(GenerationEndEvent, fail_first)
    runtime.callbacks.register(GenerationEndEvent, fail_later)
    assert runtime.step() is StepStatus.ADVANCED
    with pytest.raises(RuntimeError) as info:
        runtime.step()
    assert info.value is first
    assert "UnprintableError" in " ".join(getattr(first, "__notes__", ()))


class _NoNotesError(Exception):
    def add_note(self, note: str) -> None:
        del note
        raise TypeError("notes unavailable")

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "__notes__":
            raise AttributeError("notes unavailable")
        super().__setattr__(name, value)


def test_an_unattachable_later_failure_warns_and_still_delivers() -> None:
    runtime = _make(BoundedStrategy(stop_at=3))
    first = _NoNotesError()
    second = LookupError("later observer")
    log: list[Any] = []
    state = {"raised": False}

    def fail(event: PostEvaluationEvent) -> None:
        if event_context(event).step == 1 and not state["raised"]:
            state["raised"] = True
            log.append("first")
            raise first

    def fail_later(event: PostEvaluationEvent) -> None:
        if event_context(event).step == 1:
            log.append("later")
            raise second

    runtime.callbacks.register(PostEvaluationEvent, fail)
    runtime.callbacks.register(PostEvaluationEvent, fail_later)
    runtime.callbacks.register(
        GenerationEndEvent,
        lambda event: log.append(("end", event_context(event).step))
        if event_context(event).step == 1
        else None,
    )
    assert runtime.step() is StepStatus.ADVANCED
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(type(first)) as info:
            runtime.step()

    assert info.value is first
    assert log == ["first", "later", ("end", 1)]
    assert any(
        "could not attach" in str(warning.message)
        and "LookupError" in str(warning.message)
        for warning in caught
    )
    assert not runtime.fatal


def test_a_frozen_exception_through_public_step_warns_as_an_error() -> None:
    @dataclass(frozen=True)
    class FrozenError(Exception):
        pass

    runtime = _make(BoundedStrategy(stop_at=3))
    first = FrozenError()
    log: list[Any] = []
    state = {"raised": False}

    def fail(event: PostEvaluationEvent) -> None:
        if event_context(event).step == 1 and not state["raised"]:
            state["raised"] = True
            log.append("first")
            raise first

    def fail_later(event: PostEvaluationEvent) -> None:
        if event_context(event).step == 1:
            log.append("later")
            raise LookupError("later observer")

    runtime.callbacks.register(PostEvaluationEvent, fail)
    runtime.callbacks.register(PostEvaluationEvent, fail_later)
    runtime.callbacks.register(
        GenerationEndEvent,
        lambda event: log.append(("end", event_context(event).step))
        if event_context(event).step == 1
        else None,
    )
    assert runtime.step() is StepStatus.ADVANCED
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(type(first)) as info:
            runtime.step()

    assert info.value is first
    assert log == ["first", "later", ("end", 1)]
    assert not runtime.fatal
    assert runtime.step() is StepStatus.ADVANCED


def test_existing_tuple_notes_receive_a_later_failure_after_delivery() -> None:
    runtime = _make(BoundedStrategy(stop_at=3))
    first = RuntimeError("first observer")
    setattr(first, "__notes__", ())
    second = ValueError("second observer")
    state = {"raised": False}

    def fail(event: PostEvaluationEvent) -> None:
        if event_context(event).step == 1 and not state["raised"]:
            state["raised"] = True
            raise first

    def fail_later(event: PostEvaluationEvent) -> None:
        if event_context(event).step == 1:
            raise second

    runtime.callbacks.register(PostEvaluationEvent, fail)
    runtime.callbacks.register(PostEvaluationEvent, fail_later)
    assert runtime.step() is StepStatus.ADVANCED
    with pytest.raises(RuntimeError) as info:
        runtime.step()
    assert info.value is first
    assert "second observer" in " ".join(getattr(first, "__notes__", ()))
    assert not runtime.fatal


def test_a_warning_error_from_note_attachment_does_not_replace_the_first_failure() -> (
    None
):
    runtime = _make(BoundedStrategy(stop_at=3))
    first = _NoNotesError()
    seen: list[int] = []
    state = {"raised": False}

    def fail(event: PostEvaluationEvent) -> None:
        if event_context(event).step == 1 and not state["raised"]:
            state["raised"] = True
            raise first

    def fail_later(event: PostEvaluationEvent) -> None:
        if event_context(event).step == 1:
            raise LookupError("later observer")

    runtime.callbacks.register(PostEvaluationEvent, fail)
    runtime.callbacks.register(PostEvaluationEvent, fail_later)
    runtime.callbacks.register(
        GenerationEndEvent,
        lambda event: seen.append(event_context(event).step)
        if event_context(event).step == 1
        else None,
    )
    assert runtime.step() is StepStatus.ADVANCED
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(type(first)) as info:
            runtime.step()

    assert info.value is first
    assert seen == [1]
    assert not runtime.fatal


def test_failures_from_a_later_event_all_attach_to_the_first_failure() -> None:
    runtime = _make(BoundedStrategy(stop_at=3))
    first = RuntimeError("plan observer")
    later_first = ValueError("generation observer one")
    later_second = TypeError("generation observer two")
    state = {"plan": False, "generation": False}

    def fail_plan(event: PostEvaluationEvent) -> None:
        if event_context(event).step == 1 and not state["plan"]:
            state["plan"] = True
            raise first

    def fail_generation_one(event: GenerationEndEvent) -> None:
        if event_context(event).step == 1 and not state["generation"]:
            state["generation"] = True
            raise later_first

    def fail_generation_two(event: GenerationEndEvent) -> None:
        if event_context(event).step == 1:
            raise later_second

    runtime.callbacks.register(PostEvaluationEvent, fail_plan)
    runtime.callbacks.register(GenerationEndEvent, fail_generation_one)
    runtime.callbacks.register(GenerationEndEvent, fail_generation_two)
    assert runtime.step() is StepStatus.ADVANCED
    with pytest.raises(RuntimeError) as info:
        runtime.step()
    assert info.value is first
    notes = " ".join(getattr(first, "__notes__", ()))
    assert "generation observer one" in notes
    assert "generation observer two" in notes


def test_close_from_a_post_publication_handler_stops_later_events() -> None:
    runtime = _make(BoundedStrategy(stop_at=3))
    error = RuntimeError("request observer")
    calls: list[str] = []

    def close_and_fail(event: PostEvaluationEvent) -> None:
        calls.append("event")
        runtime.close()
        raise error

    runtime.callbacks.register(PostEvaluationEvent, close_and_fail)
    runtime.callbacks.register(
        GenerationEndEvent, lambda event: calls.append("generation end")
    )
    assert runtime.step() is StepStatus.ADVANCED
    with pytest.raises(ConfigurationError) as info:
        runtime.step()
    assert info.value.code == "runtime_closed"
    assert info.value.__cause__ is error
    assert calls == ["event"]
    assert runtime.closed is True
    assert runtime.fatal is False


def test_unregistering_a_handler_during_delivery_skips_it_like_dispatch() -> None:
    runtime = _make(BoundedStrategy(stop_at=2))
    log: list[str] = []
    assert runtime.step() is StepStatus.ADVANCED

    def removed(event: GenerationEndEvent) -> None:
        log.append("removed")

    def new(event: GenerationEndEvent) -> None:
        log.append("new")

    def change(event: GenerationEndEvent) -> None:
        runtime.callbacks.unregister(GenerationEndEvent, removed)
        runtime.callbacks.register(GenerationEndEvent, new)

    runtime.callbacks.register(GenerationEndEvent, change)
    runtime.callbacks.register(GenerationEndEvent, removed)
    assert runtime.step() is StepStatus.ADVANCED
    assert log == ["new"]


def test_a_generation_end_handler_failure_does_not_stop_the_next_step() -> None:
    runtime = _make(BoundedStrategy(stop_at=3))
    error = RuntimeError("generation observer")
    _raise_once(runtime, GenerationEndEvent, error)
    assert runtime.step() is StepStatus.ADVANCED

    with pytest.raises(RuntimeError) as info:
        runtime.step()

    assert info.value is error
    assert runtime.step() is StepStatus.ADVANCED


def test_a_plan_event_reports_only_the_planned_proposal_rows() -> None:
    class SupersetStrategy(ScriptedStrategy):
        def _propose(
            self, population: Any, progress: Any, limit: int | None
        ) -> Proposal:
            proposal = super()._propose(population, progress, limit)
            ids = proposal.candidates.get_array("id")[:2]
            return Proposal(
                candidates=proposal.candidates,
                plan=EvaluationPlan.of(ids),
            )

    runtime = _make(SupersetStrategy(n=4))
    plans: list[PostEvaluationEvent] = []
    runtime.callbacks.register(PostEvaluationEvent, plans.append)
    assert settle_runtime(runtime) is StepStatus.ADVANCED
    assert settle_runtime(runtime) is StepStatus.ADVANCED

    (plan,) = plans
    assert require(plan.candidate_ids).tolist() == [4, 5]
    assert len(require(plan.offspring)) == 2


def test_a_write_in_the_run_end_handler_is_refused_and_the_run_stays_finished() -> None:
    node = BoundedStrategy(stop_at=1)
    runtime = _make(node)

    def handler(event: RunEndEvent) -> None:
        node.target.pending.value = 7

    runtime.callbacks.register(RunEndEvent, handler)
    assert runtime.step() is StepStatus.ADVANCED
    assert runtime.step() is StepStatus.ADVANCED
    with pytest.raises(ConfigurationError) as refused:
        runtime.step()
    assert refused.value.code == "runtime_finished"
    assert not runtime.fatal
    assert runtime.step() is StepStatus.FINISHED
    assert runtime.optimization.finish_reason is not None

    assert node.target.value == 0
    assert not runtime._records

    runtime.close()

    assert node.target.value == 0
    assert not runtime._records


def test_a_generation_start_write_waits_for_the_next_commit() -> None:
    node = BoundedStrategy(stop_at=3)
    runtime = _make(node)

    def handler(event: GenerationStartEvent) -> None:
        if event_context(event).step == 0:
            node.target.pending.value = 9

    runtime.callbacks.register(GenerationStartEvent, handler)
    assert runtime.step() is StepStatus.ADVANCED
    assert runtime.step() is StepStatus.ADVANCED

    assert node.target.value == 0
    assert len(runtime._records.take()) == 1

    assert runtime.step() is StepStatus.ADVANCED
    assert node.target.value == 9


def test_close_stops_the_remaining_handlers_of_a_post_publication_event() -> None:
    runtime = _make(BoundedStrategy(stop_at=2))
    calls: list[str] = []

    def first(event: GenerationEndEvent) -> None:
        calls.append("first")
        runtime.close()

    def second(event: GenerationEndEvent) -> None:
        calls.append("second")

    runtime.callbacks.register(GenerationEndEvent, first)
    runtime.callbacks.register(GenerationEndEvent, second)
    assert runtime.step() is StepStatus.ADVANCED

    with pytest.raises(ConfigurationError) as info:
        runtime.step()

    assert info.value.code == "runtime_closed"
    assert calls == ["first"]
    assert runtime.closed is True


def test_attribute_arrays_pass_the_base_chain_check() -> None:
    runtime = _make()

    def handler(event: PostEvaluationRequestEvent) -> None:
        view = event_context(event).population
        assert_unwritable_chain(view.f)
        assert_unwritable_chain(view.x)
        assert_unwritable_chain(view.candidate_ids)
        assert_unwritable_chain(event_context(event).pareto_archive.direction)

    runtime.callbacks.register(PostEvaluationRequestEvent, handler)
    runtime.step()


def test_global_random_states_are_unchanged() -> None:
    import pickle
    import random

    before = pickle.dumps(
        (random.getstate(), np.random.get_state())  # noqa: NPY002
    )

    runtime = _make(BoundedStrategy(stop_at=2))
    for event_type in _LIFECYCLE:
        _record(runtime, event_type, [])
    assert _drive(runtime) == []

    failed_node = BoundedStrategy(stop_at=2)
    failed_node.fail_apply_on = {2: RuntimeError("retry")}
    failed = _make(failed_node)
    for event_type in _LIFECYCLE:
        _record(failed, event_type, [])
    assert _drive(failed) == [failed_node.fail_apply_on[2]]

    after = pickle.dumps(
        (random.getstate(), np.random.get_state())  # noqa: NPY002
    )
    assert after == before


def test_a_public_fatal_ledger_reentry_is_refused() -> None:
    seen: list[str] = []
    holder: list[_Runtime] = []

    class SubmitFailFatalEvaluator(ScriptedEvaluator):
        def __init__(self) -> None:
            super().__init__()
            self.cancels = 0

        def supports_batch_rollback(self) -> bool:
            return True

        def submit(self, request: Any, problem: Any) -> Any:
            if len(self.submitted) == 2:
                raise RuntimeError("submit failed")
            return super().submit(request, problem)

        def cancel(self, handle: Any) -> bool:
            self.cancels += 1
            if self.cancels == 1:
                return False
            assert holder[0].ledger.fatal is True
            try:
                holder[0].step()
            except ConfigurationError as error:
                seen.append(require(error.code))
            return True

        def detach(self, handle: Any) -> bool:
            return False

    runtime = _make(
        ScriptedStrategy(n=6), evaluator=SubmitFailFatalEvaluator(), max_pending=3
    )
    holder.append(runtime)
    with pytest.raises(EvaluationFatalError):
        runtime.step()

    assert seen == ["runtime_reentered"]


def _assert_callable_does_not_expose_collection(
    callable_value: Any, targets: tuple[Any, ...]
) -> None:
    import weakref

    def check_value(value: Any) -> None:
        assert value not in targets
        if isinstance(value, weakref.ReferenceType):
            assert value() not in targets

    check_value(getattr(callable_value, "__self__", None))
    check_value(getattr(callable_value, "__func__", None))
    check_value(getattr(callable_value, "__wrapped__", None))
    for cell in getattr(callable_value, "__closure__", None) or ():
        check_value(cell.cell_contents)
        check_value(getattr(cell.cell_contents, "__self__", None))
    for value in getattr(callable_value, "__defaults__", None) or ():
        check_value(value)
    for value in (getattr(callable_value, "__kwdefaults__", None) or {}).values():
        check_value(value)


def test_callable_members_do_not_expose_the_collection() -> None:
    runtime = _make()

    def handler(event: PostEvaluationRequestEvent) -> None:
        view = event_context(event).population
        targets = (
            runtime.optimization.published.population,
            runtime.optimization.published.archive,
            runtime.optimization.published.pareto_archive,
        )
        for member in (view.get_array, view.extract, view.__len__):
            _assert_callable_does_not_expose_collection(member, targets)
            assert getattr(member, "__closure__", None) is None
            assert getattr(member, "__wrapped__", None) is None
        assert view.extract.__defaults__ is None
        assert view.get_array.__defaults__ is None

    runtime.callbacks.register(PostEvaluationRequestEvent, handler)
    runtime.step()


def test_borrow_array_object_dtype_returns_an_independent_copy() -> None:
    value = np.array(["a", object(), None], dtype=object)

    borrowed = borrow_array(value)

    assert borrowed.dtype == object
    assert borrowed.flags.writeable is False
    assert not np.shares_memory(borrowed, value)
    borrowed.setflags(write=True)
    borrowed[0] = "changed"
    assert value[0] == "a"


@allows_skipped_evaluation
def test_a_timeout_after_a_partial_result_reports_only_result_rows() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.default_script = [("partial", 1), ("silent", 0), ("silent", 0)]
    runtime = _make(
        ScriptedStrategy(n=4), evaluator=evaluator, timeout=0.0001, on_failure="skip"
    )
    seen: list[PostEvaluationRequestEvent] = []
    runtime.callbacks.register(PostEvaluationRequestEvent, seen.append)

    status = None
    for _ in range(20):
        status = runtime.step()
        if status is not StepStatus.WAITING:
            break
        time.sleep(0.002)

    assert status is StepStatus.ADVANCED
    assert seen[-1].status is EvaluationStatus.CANCELLED
    assert seen[-1].size == 1


def test_no_earlier_step_plan_survives_a_publication() -> None:
    class NoCancelEvaluator(ScriptedEvaluator):
        def cancel(self, handle: Any) -> bool:
            return False

        def detach(self, handle: Any) -> bool:
            return False

    evaluator = NoCancelEvaluator()
    evaluator.default_script = [("partial", 2), ("silent", 0), ("complete", 0)]
    node = ScriptedStrategy(n=4, completion="partial_allowed", vary=True)
    node.fail_apply_on[1] = RuntimeError("trial")
    runtime = _make(node, evaluator, seed=73, failed_trial_results="reproducible")
    seen: list[int] = []
    runtime.callbacks.register(
        PostEvaluationRequestEvent,
        lambda event: seen.append(int(require(event.request_id))),
    )

    with pytest.raises(RuntimeError):
        runtime.step()
    assert settle_runtime(runtime) is StepStatus.ADVANCED

    assert all(
        plan.step >= runtime.optimization.step_index
        for plan in runtime.optimization.plans
    )
    assert runtime.ledger.rewind() == []

    assert runtime.step() is StepStatus.ADVANCED

    assert all(
        plan.step >= runtime.optimization.step_index
        for plan in runtime.optimization.plans
    )
    assert runtime.ledger.rewind() == []
    assert seen


def test_plan_candidates_carry_the_delivered_values() -> None:
    runtime = _make(ScriptedStrategy(n=4))
    seen: list[tuple[Any, Any]] = []

    def handler(event: PostEvaluationEvent) -> None:
        ids = require(event.offspring).get_array("id")
        archive = event_context(event).archive
        rows = {
            int(key): row
            for row, key in enumerate(archive.get_array("id")[: len(archive)])
        }
        expected = archive.get_array("f")[[rows[int(key)] for key in ids]]
        seen.append((require(event.offspring).get_array("f").copy(), expected.copy()))

    runtime.callbacks.register(PostEvaluationEvent, handler)
    runtime.step()
    runtime.step()

    ((delivered, archived),) = seen
    assert np.isfinite(delivered).all()
    np.testing.assert_array_equal(delivered, archived)


def test_plan_candidates_keep_the_delivered_values_after_the_strategy_writes() -> None:
    kept: list[Any] = []
    delivered: list[Any] = []

    class Overwriting(ScriptedStrategy):
        def apply_results(
            self,
            results: Any,
            population: Any,
            archive: Any,
            *,
            progress: Any,
            comparator=None,
        ) -> Any:
            outcome = super().apply_results(
                results, population, archive, progress=progress, comparator=comparator
            )
            candidates = results.candidates
            values = np.asarray(candidates.get_array("f"))
            delivered.append(values[: len(candidates)].copy())
            candidates.update_array("f", np.full_like(values, -1.0))
            kept.append(candidates)
            return outcome

    runtime = _make(Overwriting(n=2))
    events: list[PostEvaluationEvent] = []
    runtime.callbacks.register(PostEvaluationEvent, events.append)
    runtime.step()
    runtime.step()

    (event,) = events
    np.testing.assert_array_equal(
        require(event.offspring).get_array("f"), delivered[-1]
    )
    kept[-1].update_array("f", np.full_like(np.asarray(kept[-1].get_array("f")), 7.0))
    np.testing.assert_array_equal(
        require(event.offspring).get_array("f"), delivered[-1]
    )


def test_partially_delivered_plan_candidates_keep_each_delivery_s_values() -> None:
    delivered: list[Any] = []

    class Overwriting(ScriptedStrategy):
        def apply_results(
            self,
            results: Any,
            population: Any,
            archive: Any,
            *,
            progress: Any,
            comparator=None,
        ) -> Any:
            outcome = super().apply_results(
                results, population, archive, progress=progress, comparator=comparator
            )
            candidates = results.candidates
            values = np.asarray(candidates.get_array("f"))
            delivered.append(values[: len(candidates)].copy())
            candidates.update_array("f", np.full_like(values, -1.0))
            return outcome

    evaluator = ScriptedEvaluator()
    evaluator.default_script = [("partial", 2), ("silent", 0), ("complete", 0)]
    runtime = _make(Overwriting(n=4, completion="partial_allowed"), evaluator)
    events: list[PostEvaluationEvent] = []
    runtime.callbacks.register(PostEvaluationEvent, events.append)
    for _ in range(40):
        if (
            runtime.step() is StepStatus.ADVANCED
            and runtime.optimization.step_index == 2
        ):
            break

    archive = runtime.optimization.published.archive
    rows = {
        int(key): row for row, key in enumerate(archive.get_array("id")[: len(archive)])
    }
    event = events[0]
    expected = archive.get_array("f")[
        [rows[int(key)] for key in require(event.offspring).get_array("id")]
    ]
    np.testing.assert_array_equal(require(event.offspring).get_array("f"), expected)
    assert np.isfinite(require(event.offspring).get_array("f")).all()


def test_a_handler_registered_during_a_step_sees_evaluated_candidates() -> None:
    events: list[PostEvaluationEvent] = []
    holder: list[_Runtime] = []

    class Registering(ScriptedStrategy):
        def apply_results(
            self,
            results: Any,
            population: Any,
            archive: Any,
            *,
            progress: Any,
            comparator=None,
        ) -> Any:
            callbacks = holder[0].callbacks
            if progress.step >= 1 and not callbacks.handlers.get(PostEvaluationEvent):
                callbacks.register(PostEvaluationEvent, events.append)
            return super().apply_results(
                results, population, archive, progress=progress, comparator=comparator
            )

    runtime = _make(Registering(n=2))
    holder.append(runtime)
    runtime.step()
    runtime.step()

    assert events
    assert np.isfinite(require(events[0].offspring).get_array("f")).all()


def test_plan_candidates_keep_the_rows_a_partial_delivery_s_strategy_deletes() -> None:
    class Deleting(ScriptedStrategy):
        def apply_results(
            self,
            results: Any,
            population: Any,
            archive: Any,
            *,
            progress: Any,
            comparator=None,
        ) -> Any:
            outcome = super().apply_results(
                results, population, archive, progress=progress, comparator=comparator
            )
            if progress.step >= 1 and not results.final:
                results.candidates.delete([0])
            return outcome

    evaluator = ScriptedEvaluator()
    evaluator.default_script = [("partial", 1), ("silent", 0), ("complete", 0)]
    runtime = _make(Deleting(n=2, completion="partial_allowed"), evaluator)
    requests: list[list[int]] = []
    plans: list[PostEvaluationEvent] = []
    runtime.callbacks.register(
        PostEvaluationRequestEvent,
        lambda event: requests.append(require(event.candidate_ids).tolist()),
    )
    runtime.callbacks.register(PostEvaluationEvent, plans.append)
    for _ in range(40):
        if (
            runtime.step() is StepStatus.ADVANCED
            and runtime.optimization.step_index == 2
        ):
            break

    (plan,) = plans
    assert require(plan.candidate_ids).tolist() == requests[-1]
    assert len(require(plan.offspring)) == len(requests[-1])
    assert np.isfinite(require(plan.offspring).get_array("f")).all()


# ------------------------------------------------- delivered event values


class _Editing:
    """Edit the working rows of a delivery and watch its plan event.

    ``fill`` overwrites ``f`` and ``stain`` overwrites the named column of every
    working row, ``remove`` deletes that many leading rows once, on the first
    delivery after ``remove_after``, and ``register_plan`` registers the plan
    handler from the delivery's own ``apply_results``.
    """

    fill: float | None
    stain: str | None
    remove: int
    remove_after: int
    removed: bool
    applies: int
    register_plan: bool
    plan_events: list[PostEvaluationEvent]
    runtimes: list[_Runtime]

    def _init_editing(self) -> None:
        self.plan_events = []
        self.runtimes = []
        self.fill = None
        self.stain = None
        self.remove = 0
        self.remove_after = 0
        self.removed = False
        self.applies = 0
        self.register_plan = False

    @property
    def runtime(self) -> _Runtime | None:
        """Return the runtime this node runs in, once the test supplied it."""
        return self.runtimes[0] if self.runtimes else None

    def edit(self, results: Any) -> None:
        """Apply the configured edit to the delivery's working rows."""
        self.applies += 1
        if self.fill is not None:
            values = np.asarray(results.candidates.get_array("f"))
            results.candidates.update_array("f", np.full_like(values, self.fill))
        if self.stain is not None:
            values = np.asarray(results.candidates.get_array(self.stain))
            results.candidates.update_array(self.stain, np.full_like(values, 7.0))
        if self.remove and not self.removed and self.applies > self.remove_after:
            self.removed = True
            results.candidates.delete(list(range(self.remove)))

    def note_plan(self, progress: Any) -> None:
        """Register the plan handler once a later step delivered."""
        runtime = self.runtime
        if runtime is None or not self.register_plan or progress.step < 1:
            return
        callbacks = runtime.callbacks
        if not callbacks.handlers.get(PostEvaluationEvent):
            callbacks.register(PostEvaluationEvent, self.plan_events.append)


class Editing(_Editing, ScriptedStrategy):
    """A strategy that edits its working rows after each delivery."""

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)
        self.proposed_candidates: list[Any] = []
        self._init_editing()

    def _propose(self, population: Any, progress: Any, limit: int | None) -> Proposal:
        proposal = super()._propose(population, progress, limit)
        self.proposed_candidates.append(proposal.candidates)
        return proposal

    def apply_results(
        self,
        results: Any,
        population: Any,
        archive: Any,
        *,
        progress: Any,
        comparator=None,
    ) -> Any:
        outcome = super().apply_results(
            results, population, archive, progress=progress, comparator=comparator
        )
        self.note_plan(progress)
        self.edit(results)
        return outcome


class Refilling(_Editing, RefillNode):
    """A refilling node that edits its working rows after each delivery."""

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)
        self.proposed_candidates: list[Any] = []
        self._init_editing()

    def _proposal(self, population: Any, progress: Any, limit: int | None) -> Proposal:
        proposal = super()._proposal(population, progress, limit)
        self.proposed_candidates.append(proposal.candidates)
        return proposal

    def apply_results(
        self,
        results: Any,
        population: Any,
        archive: Any,
        *,
        progress: Any,
        comparator=None,
    ) -> Any:
        outcome = super().apply_results(
            results, population, archive, progress=progress, comparator=comparator
        )
        self.note_plan(progress)
        self.edit(results)
        return outcome


def _split_refill_plan(ids: Any, progress: Any) -> EvaluationPlan:
    """Return one request, or two from the second step on."""
    candidate_ids = np.asarray(ids, dtype=np.int64)
    if progress.step < 1:
        return EvaluationPlan.of(candidate_ids)
    return EvaluationPlan(
        requests=(
            PlannedEvaluation(candidate_ids=candidate_ids[:2]),
            PlannedEvaluation(candidate_ids=candidate_ids[2:]),
        )
    )


def _constrained_problem() -> Problem:
    """Return the problem carrying one inequality constraint."""
    return Problem(
        func=lambda x: np.array([float(np.sum(np.asarray(x) ** 2))]),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
        constraints=[InequalityConstraint(lambda x: 1.0 - float(np.sum(x)))],
    )


def _constrained_runtime(
    node: ScriptedStrategy, evaluator: Any = None, **options: Any
) -> _Runtime:
    """Return a runtime over the problem carrying one inequality constraint."""
    return _runtime_configured(
        scripted_optimizer_root(node),
        _constrained_problem(),
        ScriptedEvaluator() if evaluator is None else evaluator,
        seed=options.pop("seed", 23),
        **options,
    )


def _rows_of(candidates: Any, name: str) -> np.ndarray:
    """Return one column of a population, trimmed to its rows."""
    return np.asarray(candidates.get_array(name)[: len(candidates)])


def _offspring_columns(event: PostEvaluationEvent) -> dict[str, np.ndarray]:
    """Return the plan event's offspring columns, trimmed to its rows."""
    size = len(require(event.offspring))
    return {
        name: np.asarray(require(event.offspring).get_array(name)[:size]).copy()
        for name in ("id", "x", "f", "g", "cv")
    }


def _archived_column(runtime: _Runtime, name: str, ids: Any) -> np.ndarray:
    """Return one archived column of *ids*, in the given order."""
    archive = runtime.optimization.published.archive
    known = np.asarray(archive.get_array("id")[: len(archive)], dtype=np.int64)
    values = np.asarray(archive.get_array(name)[: len(archive)])
    position = {int(key): row for row, key in enumerate(known)}
    return np.asarray([values[position[int(key)]] for key in ids])


def _proposal_for(node: Any, ids: Any) -> Any:
    """Return the proposal whose candidate IDs are *ids*."""
    wanted = [int(value) for value in ids]
    for proposal in node.proposed_candidates:
        if [int(value) for value in _rows_of(proposal, "id")] == wanted:
            return proposal
    raise AssertionError(f"no proposal carries the candidates {wanted}")


def _published_step(runtime: _Runtime, step: int) -> None:
    """Drive the runtime until it published *step* steps."""
    for _ in range(80):
        if runtime.optimization.step_index >= step:
            return
        runtime.step()
    raise AssertionError(
        f"the run reached step {runtime.optimization.step_index}, not {step}"
    )


def _delivered_facts(node: Any, runtime: _Runtime) -> dict[str, np.ndarray]:
    """Return the first plan event's columns, checked against *runtime*."""
    (event,) = node.plan_events[:1]
    columns = _offspring_columns(event)
    proposal = _proposal_for(node, columns["id"])
    np.testing.assert_array_equal(columns["x"], _rows_of(proposal, "x"))
    for name in ("f", "g", "cv"):
        np.testing.assert_array_equal(
            columns[name], _archived_column(runtime, name, columns["id"])
        )
    return columns


def _register_plan_from_requests(
    runtime: _Runtime, sink: list[PostEvaluationEvent]
) -> None:
    """Register the plan handler on the first delivered request event."""

    def register(_event: PostEvaluationRequestEvent) -> None:
        callbacks = runtime.callbacks
        if not callbacks.handlers.get(PostEvaluationEvent):
            callbacks.register(PostEvaluationEvent, sink.append)

    runtime.callbacks.register(PostEvaluationRequestEvent, register)


def _drive_for_events(node: Any, runtime: _Runtime, count: int) -> None:
    """Drive a run until *count* plan events arrived."""
    for _ in range(80):
        if len(node.plan_events) >= count:
            return
        runtime.step()
    raise AssertionError(f"the run produced {len(node.plan_events)} plan events")


def _assert_refilling_delivered(node: Any, runtime: _Runtime, count: int) -> None:
    """Check the first *count* refilling plan events against the delivered values."""
    assert runtime.optimization.refill
    assert len(node.plan_events) >= count
    for event in node.plan_events[:count]:
        columns = _offspring_columns(event)
        proposal = _proposal_for(node, columns["id"])
        np.testing.assert_array_equal(columns["x"], _rows_of(proposal, "x"))
        for name in ("f", "g", "cv"):
            np.testing.assert_array_equal(
                columns[name], _archived_column(runtime, name, columns["id"])
            )
        assert np.isfinite(columns["f"]).all()


def test_a_plan_event_reports_the_delivered_values_a_strategy_rewrites() -> None:
    node = Editing(n=3)
    node.fill = -1.0
    node.register_plan = True
    runtime = _make(node)
    node.runtimes.append(runtime)
    _published_step(runtime, 2)

    columns = _delivered_facts(node, runtime)
    assert np.isfinite(columns["f"]).all()


def test_a_plan_event_reports_the_delivered_values_of_a_deleting_strategy() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.default_script = [("partial", 1), ("silent", 0), ("complete", 0)]
    node = Editing(n=3, completion="partial_allowed")
    node.fill = -1.0
    node.remove = 1
    node.register_plan = True
    runtime = _make(node, evaluator)
    node.runtimes.append(runtime)
    _published_step(runtime, 2)

    columns = _delivered_facts(node, runtime)
    assert len(columns["id"]) == 3
    assert np.isfinite(columns["f"]).all()


def test_a_plan_event_reports_values_written_between_deliveries() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.default_script = [("partial", 1), ("silent", 0), ("complete", 0)]
    node = Editing(n=3, completion="partial_allowed")
    node.fill = -1.0
    node.stain = "score"
    node.columns = ScoreColumns()
    runtime = _make(node, evaluator)
    node.runtimes.append(runtime)
    runtime.callbacks.register(PostEvaluationEvent, node.plan_events.append)
    _published_step(runtime, 2)

    columns = _delivered_facts(node, runtime)
    (event,) = node.plan_events[:1]
    score = np.asarray(require(event.offspring).get_array("score"), dtype=np.float64)
    assert np.isnan(score[: len(require(event.offspring))]).all()
    assert np.isfinite(columns["f"]).all()


def test_a_plan_event_reports_the_delivered_constraint_values_a_strategy_rewrites() -> (
    None
):
    node = Editing(n=3)
    node.fill = -1.0
    node.stain = "g"
    node.register_plan = True
    runtime = _constrained_runtime(node)
    node.runtimes.append(runtime)
    _published_step(runtime, 2)

    columns = _delivered_facts(node, runtime)
    constraint = 1.0 - np.sum(np.asarray(columns["x"], dtype=float), axis=1)
    np.testing.assert_allclose(columns["g"], constraint.reshape(-1, 1))
    assert np.isfinite(columns["g"]).all()
    assert np.isfinite(columns["cv"]).all()


def test_a_plan_event_reports_the_delivered_constraints_of_partial_deliveries() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.default_script = [("partial", 1), ("silent", 0), ("complete", 0)]
    node = Editing(n=3, completion="partial_allowed")
    node.fill = -1.0
    node.stain = "g"
    node.register_plan = True
    runtime = _constrained_runtime(node, evaluator)
    node.runtimes.append(runtime)
    _published_step(runtime, 2)

    columns = _delivered_facts(node, runtime)
    constraint = 1.0 - np.sum(np.asarray(columns["x"], dtype=float), axis=1)
    np.testing.assert_allclose(columns["g"], constraint.reshape(-1, 1))
    assert np.isfinite(columns["f"]).all()
    assert np.isfinite(columns["cv"]).all()


def test_a_plan_event_reports_the_folded_values_of_a_replicate_plan() -> None:
    node = Editing(n=3, plan_factory=replicated_request_plan)
    node.fill = -1.0
    node.register_plan = True
    runtime = _make(node)
    node.runtimes.append(runtime)
    _published_step(runtime, 2)

    columns = _delivered_facts(node, runtime)
    assert np.isfinite(columns["f"]).all()


def test_a_plan_event_reports_the_promoted_values_of_a_fidelity_plan() -> None:
    evaluator = PollEvaluator()
    node = Editing(n=3, plan_factory=promotion_request_plan)
    node.fill = -1.0
    node.register_plan = True
    runtime = _make(node, evaluator)
    node.runtimes.append(runtime)
    _published_step(runtime, 2)

    columns = _delivered_facts(node, runtime)
    promoted = {
        int(value)
        for request in evaluator.submitted
        if "promotion_of" in request.metadata
        for value in request.candidate_ids
    }
    assert promoted
    low = np.sum(np.asarray(columns["x"], dtype=float) ** 2, axis=1).reshape(-1, 1)
    offset = np.where(np.isin(columns["id"], list(promoted)), evaluator.advantage, 0.0)
    np.testing.assert_allclose(columns["f"], low + offset.reshape(-1, 1))


def test_a_request_handler_registers_a_handler_for_delivered_values() -> None:
    node = Editing(n=2)
    node.fill = -1.0
    runtime = _make(node)
    node.runtimes.append(runtime)
    _register_plan_from_requests(runtime, node.plan_events)
    _published_step(runtime, 2)

    columns = _delivered_facts(node, runtime)
    assert np.isfinite(columns["f"]).all()


@allows_skipped_evaluation
def test_a_plan_event_keeps_unset_objectives_of_unreached_rows() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.script[4] = [("fail", 0)]
    node = Editing(n=4, plan_factory=two_request_plan)
    node.fill = 0.0
    node.register_plan = True
    runtime = _make(node, evaluator, on_failure="skip")
    node.runtimes.append(runtime)
    _published_step(runtime, 2)

    (event,) = node.plan_events[:1]
    assert event.status is EvaluationStatus.FAILED
    columns = _offspring_columns(event)
    proposal = _proposal_for(node, columns["id"])
    np.testing.assert_array_equal(columns["x"], _rows_of(proposal, "x"))
    reached = np.isin(columns["id"], _rows_of(proposal, "id")[:2])
    assert np.isfinite(columns["f"][reached]).all()
    assert np.isnan(columns["f"][~reached]).all()


def test_a_refilling_plan_event_reports_the_written_over_values() -> None:
    node = Refilling(n=2)
    node.fill = -1.0
    node.register_plan = True
    runtime = _make(node, PollEvaluator(), max_pending=4)
    node.runtimes.append(runtime)
    _drive_for_events(node, runtime, 1)

    _assert_refilling_delivered(node, runtime, 1)


def test_a_refilling_plan_event_reports_folded_replicate_values() -> None:
    node = Refilling(
        n=2, plan_factory=lambda ids, progress: repeated_evaluation_plan(ids)
    )
    node.fill = -1.0
    node.register_plan = True
    runtime = _make(node, PollEvaluator(), max_pending=4)
    node.runtimes.append(runtime)
    _drive_for_events(node, runtime, 1)

    _assert_refilling_delivered(node, runtime, 1)


def test_a_refilling_plan_event_reports_partial_arrivals_with_writes_between_them() -> (
    None
):
    evaluator = PollEvaluator()
    evaluator.script[3] = ["partial", "complete"]
    node = Refilling(n=2)
    node.fill = -1.0
    node.stain = "cv"
    runtime = _make(node, evaluator, max_pending=4)
    node.runtimes.append(runtime)
    _register_plan_from_requests(runtime, node.plan_events)
    _drive_for_events(node, runtime, 3)

    assert any(
        update.status is EvaluationStatus.PARTIAL for update in evaluator.updates
    )
    assert len(node.applied) >= 2
    _assert_refilling_delivered(node, runtime, 3)


def test_a_refilling_plan_event_reports_rows_a_strategy_deletes() -> None:
    node = Refilling(n=2)
    node.remove = 1
    node.remove_after = 1
    # the first delivery publishes step 0, which reports no plan event
    runtime = _make(node, PollEvaluator(), max_pending=4)
    node.runtimes.append(runtime)
    _register_plan_from_requests(runtime, node.plan_events)
    _drive_for_events(node, runtime, 1)

    columns = _offspring_columns(node.plan_events[0])
    assert len(columns["id"]) == 2
    _assert_refilling_delivered(node, runtime, 1)


def test_a_request_handler_registers_a_refilling_plan_handler() -> None:
    node = Refilling(n=2)
    node.fill = -1.0
    runtime = _make(node, PollEvaluator(), max_pending=4)
    node.runtimes.append(runtime)
    _register_plan_from_requests(runtime, node.plan_events)
    _drive_for_events(node, runtime, 2)

    _assert_refilling_delivered(node, runtime, 2)


@allows_skipped_evaluation
def test_a_refilling_plan_event_keeps_unset_objectives_of_unreached_rows() -> None:
    evaluator = PollEvaluator()
    # the second row of the first refilling plan's request split
    evaluator.failed = {4}
    node = Refilling(n=2)
    node.fill = 0.0
    runtime = _make(node, evaluator, max_pending=4, on_failure="skip")
    node.runtimes.append(runtime)
    _register_plan_from_requests(runtime, node.plan_events)
    for _ in range(80):
        runtime.step()
        if any(event.status is EvaluationStatus.FAILED for event in node.plan_events):
            break

    assert runtime.optimization.refill
    (event,) = [
        item for item in node.plan_events if item.status is EvaluationStatus.FAILED
    ][:1]
    columns = _offspring_columns(event)
    proposal = _proposal_for(node, columns["id"])
    np.testing.assert_array_equal(columns["x"], _rows_of(proposal, "x"))
    missing = np.isnan(columns["f"]).reshape(-1)
    assert missing.any()
    reached = ~missing
    for name in ("f", "g", "cv"):
        np.testing.assert_array_equal(
            columns[name][reached],
            _archived_column(runtime, name, columns["id"][reached]),
        )
    np.testing.assert_array_equal(
        columns["cv"][missing], _rows_of(proposal, "cv")[missing]
    )


def test_a_split_plan_archives_its_parts_in_request_order() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.delays = {1: 1, 3: 1}
    node = Editing(n=4)
    node.fill = -1.0
    node.register_plan = True
    runtime = _make(node, evaluator, max_pending=2)
    node.runtimes.append(runtime)
    order: list[tuple[int, list[int]]] = []
    runtime.callbacks.register(
        PostEvaluationRequestEvent,
        lambda event: order.append(
            (
                event_context(event).step,
                [int(value) for value in require(event.candidate_ids)],
            )
        ),
    )
    _published_step(runtime, 2)

    columns = _delivered_facts(node, runtime)
    planned = columns["id"].tolist()
    published = [ids for step, ids in order if step == 1]
    assert published == [planned[2:], planned[:2]]
    archived = _rows_of(runtime.optimization.published.archive, "id").tolist()
    assert archived[-4:] == planned

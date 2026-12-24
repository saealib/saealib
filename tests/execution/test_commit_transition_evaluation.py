"""Evaluation requests a transition makes at the commit point."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _support.component_fixtures import ColumnSource
from _support.component_fixtures import WriteRecordingComponent as _Component
from _support.driven_runtimes import scripted_runtime
from _support.run_copies import run_copy
from _support.runtime_control import (
    MetadataAskingTransition,
    request_transition_replacement,
    settle_runtime,
)
from _support.scripted_evaluators import ScriptedEvaluator
from _support.state_checks import mark_predicted_rows
from _support.strategy_nodes import ScriptedStrategy

from saealib import Termination
from saealib.callback import (
    ConfigurationCommittedEvent,
    PostEvaluationRequestEvent,
)
from saealib.component.parameters import runtime_parameters
from saealib.exceptions import ReplacementRejectedError, ValidationError
from saealib.execution._archive_rows import rows_for
from saealib.execution.commit import ReplaceComponent, SetParameter
from saealib.execution.driving import StepStatus
from saealib.execution.transition import (
    EvaluateRequest,
    EvaluationOutcome,
    Transition,
    TransitionContext,
)
from saealib.feedback import (
    OBJECTIVE_SOURCE_CODES,
    SURROGATE,
)
from saealib.population.population import OBJECTIVE_SOURCE_COLUMN


class Sequence(Transition):
    """Ask for several row sets in order and keep the outcomes."""

    def __init__(self, *parts: Any) -> None:
        self.parts = [np.asarray(part, dtype=np.int64) for part in parts]
        self.outcomes: list[EvaluationOutcome] = []
        self.observations: list[Any] = []
        self.marks: list[list[int]] = []

    def apply(self, tctx: TransitionContext) -> Any:
        self.observations.append(tctx.observation)
        for ids in self.parts:
            population = tctx.observation.population
            self.marks.append(
                np.asarray(
                    population.get_array(OBJECTIVE_SOURCE_COLUMN)[: len(population)]
                ).tolist()
            )
            outcome = yield EvaluateRequest(ids)
            self.outcomes.append(outcome)


def _forget_archived(runtime: Any) -> None:
    """Empty both archives so a new true row is visible in them."""
    runtime.optimization.published.archive.truncate(0)
    runtime.optimization.published.pareto_archive.truncate(0)


def _pareto(runtime: Any) -> set[int]:
    archive = runtime.optimization.published.pareto_archive
    return set(np.asarray(archive.get_array("id")[: len(archive)]).tolist())


class Derived(Transition):
    """Ask for rows, then for the rows the outcomes left unevaluated."""

    def __init__(self, ids: Any) -> None:
        self.ids = np.asarray(ids, dtype=np.int64)
        self.outcomes: list[EvaluationOutcome] = []
        self.observations: list[Any] = []
        self.marks: list[list[int]] = []

    def _remaining(self, tctx: TransitionContext, done: set[int]) -> np.ndarray:
        population = tctx.observation.population
        known = np.asarray(
            population.get_array("id")[: len(population)], dtype=np.int64
        )
        wanted = set(self.ids.tolist())
        self.marks.append(
            np.asarray(
                population.get_array(OBJECTIVE_SOURCE_COLUMN)[: len(population)]
            ).tolist()
        )
        return np.asarray(
            [value for value in known if int(value) in wanted - done],
            dtype=np.int64,
        )

    def apply(self, tctx: TransitionContext) -> Any:
        self.observations.append(tctx.observation)
        first = yield EvaluateRequest(self.ids[:3])
        self.outcomes.append(first)
        done = {int(value) for value in first.candidate_ids}
        second = yield EvaluateRequest(self._remaining(tctx, done))
        self.outcomes.append(second)
        done |= {int(value) for value in second.candidate_ids}
        third = yield EvaluateRequest(self._remaining(tctx, done))
        self.outcomes.append(third)


class LiveEvents:
    """Record request events and whether their context was live when it fired."""

    def __init__(self, runtime: Any) -> None:
        self.runtime = runtime
        self.events: list[Any] = []
        self.live: list[bool] = []
        self.contexts: list[int] = []

    def __call__(self, event: Any) -> None:
        if event.origin_kind != 1:
            return
        self.events.append(event)
        self.live.append(event.ctx is self.runtime.optimization.observation)
        self.contexts.append(id(event.ctx))


def _request_events(events: list[Any]) -> list[Any]:
    return [event for event in events if event.origin_kind == 1]


def test_a_synchronous_request_evaluates_the_rows_in_one_request() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=6))
    events = LiveEvents(runtime)
    runtime.callbacks.register(PostEvaluationRequestEvent, events)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        ids = mark_predicted_rows(runtime)
        _forget_archived(runtime)
        before = len(runtime.evaluator.submitted)
        transition = MetadataAskingTransition(ids)
        request_transition_replacement(runtime, transition)
        runtime._commit_point()
        batches = runtime.evaluator.submitted[before:]
        assert batches[0].candidate_ids.tolist() == ids.tolist()
        outcome = transition.outcomes[0]
        assert outcome.candidate_ids.tolist() == ids.tolist()
        assert outcome.refused is False
        population = runtime.optimization.published.population
        rows = rows_for(population, ids)
        assert np.allclose(outcome.f, population.get_array("f")[rows])
        assert np.allclose(outcome.cv, population.get_array("cv")[rows])
        assert np.all(
            np.asarray(population.get_array(OBJECTIVE_SOURCE_COLUMN))[rows] == 0
        )
        archived = set(
            np.asarray(runtime.optimization.published.archive.get_array("id")).tolist()
        )
        assert archived == set(ids.tolist())
        pareto = _pareto(runtime)
        assert pareto
        assert pareto <= archived
        assert runtime.optimization.observation.fe == runtime.ledger.charged
        assert events.live == [True]
        reported = events.events
        assert len(reported) == 1
        assert reported[0].candidate_ids.tolist() == ids.tolist()
        assert runtime.ledger.holds == ()
        assert runtime.step() is not StepStatus.WAITING
    finally:
        runtime.close()


def test_an_asynchronous_request_is_split_by_the_free_capacity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from saealib.execution import transition as transition_module

    copied: list[int] = []
    apply_arrival = transition_module._apply_arrival

    def recording(values: Any, arrival: Any, optimization: Any) -> None:
        copied.append(id(values["population"]))
        apply_arrival(values, arrival, optimization)

    monkeypatch.setattr(transition_module, "_apply_arrival", recording)
    runtime = scripted_runtime(ScriptedStrategy(n=6), max_pending=3)
    events = LiveEvents(runtime)
    runtime.callbacks.register(PostEvaluationRequestEvent, events)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        ids = mark_predicted_rows(runtime)
        before = len(runtime.evaluator.submitted)
        transition = MetadataAskingTransition(ids, metadata={"tag": 7})
        request_transition_replacement(runtime, transition)
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        batches = runtime.evaluator.submitted[before:]
        assert [len(batch.candidate_ids) for batch in batches[:2]] == [3, 3]
        assert [batch.metadata.get("tag") for batch in batches[:2]] == [7, 7]
        assert len(copied) == 2
        assert copied[0] != copied[1]
        assert (
            np.concatenate([batch.candidate_ids for batch in batches[:2]]).tolist()
            == ids.tolist()
        )
        assert transition.outcomes[0].candidate_ids.tolist() == ids.tolist()
        assert events.live == [True, True]
        reported = events.events
        assert len(reported) == 2
        assert [event.request_id for event in reported] == sorted(
            event.request_id for event in reported
        )
        assert (
            np.concatenate([event.candidate_ids for event in reported]).tolist()
            == ids.tolist()
        )
    finally:
        runtime.close()


def test_a_row_reservation_limit_covers_every_async_request() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=6), max_pending=3, max_reserved_fe=3)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        ids = mark_predicted_rows(runtime)
        transition = MetadataAskingTransition(ids)
        request_transition_replacement(runtime, transition)
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        assert transition.outcomes[0].candidate_ids.tolist() == ids.tolist()
        assert runtime.ledger.holds == ()
        assert all(
            len(batch.candidate_ids) <= 3 for batch in runtime.evaluator.submitted
        )
    finally:
        runtime.close()


def test_a_reserved_row_limit_splits_a_request_without_a_pending_limit() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=6), max_reserved_fe=2)
    events = LiveEvents(runtime)
    runtime.callbacks.register(PostEvaluationRequestEvent, events)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        ids = mark_predicted_rows(runtime)
        before = len(runtime.evaluator.submitted)
        transition = MetadataAskingTransition(ids)
        request_transition_replacement(runtime, transition)
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        submitted = runtime.evaluator.submitted[before:]
        assert all(len(batch.candidate_ids) <= 2 for batch in submitted)
        batches = submitted[:3]
        assert [len(batch.candidate_ids) for batch in batches] == [2, 2, 2]
        assert (
            np.concatenate([batch.candidate_ids for batch in batches]).tolist()
            == ids.tolist()
        )
        assert transition.outcomes[0].candidate_ids.tolist() == ids.tolist()
        assert [len(event.candidate_ids) for event in events.events] == [2, 2, 2]
        assert (
            np.concatenate([event.candidate_ids for event in events.events]).tolist()
            == ids.tolist()
        )
        assert runtime.ledger.holds == ()
    finally:
        runtime.close()


def test_a_split_transition_request_validates_its_estimated_cost() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=6), max_reserved_fe=2)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        ids = mark_predicted_rows(runtime)
        transition = MetadataAskingTransition(
            ids, metadata={"estimated_cost": "invalid"}
        )
        request_transition_replacement(runtime, transition)
        with pytest.raises(ReplacementRejectedError) as raised:
            settle_runtime(runtime)
        assert isinstance(raised.value.__cause__, ValidationError)
        assert "estimated_cost" in str(raised.value.__cause__)
        assert runtime.ledger.charged == 6
        assert runtime.ledger.holds == ()
    finally:
        runtime.close()


def test_two_sequential_requests_keep_the_observation_and_use_the_outcomes() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=6))
    events = LiveEvents(runtime)
    runtime.callbacks.register(PostEvaluationRequestEvent, events)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        ids = mark_predicted_rows(runtime)
        published = runtime.optimization.observation
        transition = Derived(ids)
        request_transition_replacement(runtime, transition)
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        assert transition.outcomes[0].candidate_ids.tolist() == ids[:3].tolist()
        assert transition.outcomes[1].candidate_ids.tolist() == ids[3:].tolist()
        assert transition.outcomes[2].candidate_ids.tolist() == []
        assert transition.outcomes[2].refused is False
        assert len(transition.observations) == 1
        assert transition.observations[0] is published
        assert all(
            set(marks) == {OBJECTIVE_SOURCE_CODES[SURROGATE]}
            for marks in transition.marks
        )
        assert events.live == [True, True]
        assert events.contexts[0] == events.contexts[1]
        reported = events.events
        assert len(reported) == 2
        assert [event.request_id for event in reported] == sorted(
            event.request_id for event in reported
        )
        assert reported[0].candidate_ids.tolist() == ids[:3].tolist()
        assert reported[1].candidate_ids.tolist() == ids[3:].tolist()
        assert runtime.optimization.observation.fe == runtime.ledger.charged
    finally:
        runtime.close()


class Reversing(ScriptedEvaluator):
    """Complete the first request of a commit point after the second."""

    def __init__(self) -> None:
        super().__init__()
        self.armed = False
        self.delayed: int | None = None
        self.finished: list[int] = []

    def _record(self, request_id: int) -> None:
        if len(self.finished) < 2:
            self.finished.append(request_id)

    def supports_batch_rollback(self) -> bool:
        return True

    def collect(self, handle: Any, *, wait: bool = True) -> Any:
        if self.armed and self.delayed is None:
            self.delayed = int(handle.request_id)
            return []
        updates = super().collect(handle, wait=wait)
        if updates and self.armed:
            self._record(int(handle.request_id))
        return updates


def test_request_events_follow_the_issue_order_not_the_completion_order() -> None:
    evaluator = Reversing()
    runtime = scripted_runtime(ScriptedStrategy(n=6), evaluator, max_pending=3)
    events = LiveEvents(runtime)
    runtime.callbacks.register(PostEvaluationRequestEvent, events)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        ids = mark_predicted_rows(runtime)
        transition = MetadataAskingTransition(ids)
        request_transition_replacement(runtime, transition)
        evaluator.armed = True
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        reported = events.events
        assert len(evaluator.finished) == 2
        assert evaluator.finished == sorted(evaluator.finished, reverse=True)
        assert sorted(evaluator.finished) == sorted(
            int(event.request_id) for event in reported
        )
        assert (
            np.concatenate([event.candidate_ids for event in reported]).tolist()
            == ids.tolist()
        )
    finally:
        runtime.close()


def test_repeating_the_replacement_evaluates_no_row_twice() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=6))
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        ids = mark_predicted_rows(runtime)
        first = MetadataAskingTransition(ids)
        request_transition_replacement(runtime, first)
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        fe = runtime.optimization.observation.fe
        second = MetadataAskingTransition(ids)
        request_transition_replacement(runtime, second)
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        assert runtime.optimization.observation.fe == fe + 6
        assert second.outcomes[0].candidate_ids.tolist() == []
        assert second.outcomes[0].refused is False
    finally:
        runtime.close()


def test_a_request_over_budget_is_refused_and_the_plan_finishes() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=6), hard_max_fe=10)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        ids = mark_predicted_rows(runtime)
        before = len(runtime.evaluator.submitted)
        transition = Sequence(ids, ids[:2])
        request_transition_replacement(runtime, transition)
        assert settle_runtime(runtime) is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "hard_max_fe"
        assert transition.outcomes[0].refused is True
        assert transition.outcomes[0].candidate_ids.tolist() == []
        assert transition.outcomes[1].refused is False
        assert transition.outcomes[1].candidate_ids.tolist() == ids[:2].tolist()
        batches = runtime.evaluator.submitted[before:]
        assert [len(batch.candidate_ids) for batch in batches[:1]] == [2]
        assert runtime.ledger.holds == ()
    finally:
        runtime.close()


def test_transition_evaluations_ending_the_budget_finish_the_run() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=6), hard_max_fe=8)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        ids = mark_predicted_rows(runtime)
        transition = MetadataAskingTransition(ids[:2])
        request_transition_replacement(runtime, transition)
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.optimization.observation.finish_reason == "hard_max_fe"
        assert runtime.optimization.step_index == 1
        assert transition.outcomes[0].candidate_ids.tolist() == ids[:2].tolist()
        assert runtime.ledger.charged == 8
    finally:
        runtime.close()


def test_a_termination_on_the_evaluation_count_sees_the_new_observation() -> None:
    runtime = scripted_runtime(
        ScriptedStrategy(n=6), termination=Termination(lambda state: state.fe >= 8)
    )
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        assert runtime.optimization.observation.fe == 6
        ids = mark_predicted_rows(runtime)
        before = len(runtime.evaluator.submitted)
        transition = MetadataAskingTransition(ids[:2])
        request_transition_replacement(runtime, transition)
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.optimization.observation.finish_reason == "termination"
        assert runtime.optimization.step_index == 1
        assert transition.outcomes[0].candidate_ids.tolist() == ids[:2].tolist()
        assert len(runtime.evaluator.submitted) - before == 1
        assert runtime.optimization.observation.fe == 8
    finally:
        runtime.close()


def test_the_commit_point_at_step_zero_evaluates_nothing() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=2))
    transition = MetadataAskingTransition(np.empty(0, dtype=np.int64))
    try:
        request_transition_replacement(runtime, transition)
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        assert transition.outcomes[0].candidate_ids.tolist() == []
        assert runtime.ledger.charged == 2
    finally:
        runtime.close()


def test_a_candidate_absent_from_the_step_zero_population_is_rejected() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=2), on_rejection="stop")
    transition = MetadataAskingTransition(np.asarray([999], dtype=np.int64))
    try:
        request_transition_replacement(runtime, transition)
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime.step()
        assert raised.value.recoverable is False
        assert runtime.ledger.charged == 0
    finally:
        runtime.close()


@runtime_parameters("active")
class DynamicColumns(ColumnSource):
    """Declare one extra column only while it is switched on."""

    def __init__(self) -> None:
        self.active = False

    def get_required_attrs(self, problem: Any) -> list[Any]:
        if not self.active:
            return []
        return [
            __import__(
                "saealib.population", fromlist=["PopulationAttribute"]
            ).PopulationAttribute("probe_score", np.float64, (), 0.0)
        ]


def test_a_value_only_commit_point_keeps_the_evaluation_count_of_the_publication() -> (
    None
):
    columns = DynamicColumns()
    strategy = ScriptedStrategy(target=columns)
    runtime = scripted_runtime(strategy)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        strategy.fail_apply_on[2] = RuntimeError("the trial failed after charging")
        with pytest.raises(RuntimeError):
            settle_runtime(runtime)
        assert runtime.ledger.charged > runtime.optimization.observation.fe
        published_fe = runtime.optimization.observation.fe
        runtime.request(SetParameter(runtime.tree.position_of(columns), "active", True))
        strategy.fail_on_call[3] = RuntimeError("stop after the value-only commit")
        with pytest.raises(RuntimeError):
            settle_runtime(runtime)
        assert "probe_score" in runtime.optimization.published.population.schema
        assert runtime.optimization.observation.fe == published_fe
        assert runtime.ledger.charged > published_fe
    finally:
        runtime.close()


def test_a_commit_point_reports_its_requests_before_the_configuration() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=6))
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        ids = mark_predicted_rows(runtime)
        seen: list[Any] = []
        runtime.callbacks.register(PostEvaluationRequestEvent, seen.append)
        runtime.callbacks.register(ConfigurationCommittedEvent, seen.append)
        replacement = _Component()
        runtime.request(ReplaceComponent("strategy.target", replacement, Derived(ids)))
        runtime._commit_point()
        assert [type(event) for event in seen] == [
            PostEvaluationRequestEvent,
            PostEvaluationRequestEvent,
            ConfigurationCommittedEvent,
        ]
        assert [event.origin_kind for event in seen[:-1]] == [1, 1]
        assert [event.candidate_ids.tolist() for event in seen[:-1]] == [
            ids[:3].tolist(),
            ids[3:].tolist(),
        ]
        committed = seen[-1]
        assert committed.version == runtime.configuration_version
        replacement = run_copy(runtime, replacement)
        assert [change.current for change in committed.changes] == [replacement]
    finally:
        runtime.close()

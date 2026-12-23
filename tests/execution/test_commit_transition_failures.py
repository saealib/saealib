"""Failures of a commit point that runs transitions and evaluates for them."""

from __future__ import annotations

import threading
from typing import Any

import numpy as np
import pytest
from _support.component_fixtures import IntegerScoreColumns, ScoreColumns
from _support.driven_runtimes import scripted_optimizer_root, scripted_runtime
from _support.problems import sphere_problem_bounded_by_five
from _support.runtime_control import settle_runtime
from _support.scripted_evaluators import ScriptedEvaluator
from _support.state_checks import mark_predicted_rows as _predicted
from _support.strategy_nodes import ScriptedStrategy

from saealib import SerialEvaluator, max_gen
from saealib.callback import (
    ConfigurationCommittedEvent,
    PostEvaluationRequestEvent,
)
from saealib.evaluators import (
    EvaluationErrorInfo,
    EvaluationRequest,
    EvaluationStatus,
    EvaluationUpdate,
)
from saealib.exceptions import (
    EvaluationError,
    EvaluationFatalError,
    EvaluationProtocolError,
    ReplacementRejectedError,
)
from saealib.execution import commit as commit_module
from saealib.execution._driver import _Runtime
from saealib.execution.commit import ReplaceComponent, _AppendUnevaluatedRows
from saealib.execution.driving import StepStatus
from saealib.execution.transition import (
    EvaluateRequest,
    EvaluationOutcome,
    Transition,
    TransitionContext,
)
from saealib.population.genome import DenseVectorBatch
from saealib.population.population import OBJECTIVE_SOURCE_COLUMN
from saealib.problem import Problem


class LiveEvents:
    """Record transition request events and whether their context was live."""

    def __init__(self, runtime: Any) -> None:
        self.runtime = runtime
        self.events: list[Any] = []
        self.live: list[bool] = []

    def __call__(self, event: Any) -> None:
        if event.origin_kind != 1:
            return
        self.events.append(event)
        self.live.append(event.ctx is self.runtime.optimization.observation)


class AskThen(Transition):
    """Ask for rows, then run a prepared action."""

    def __init__(self, ids: Any, action: Any) -> None:
        self.ids = np.asarray(ids, dtype=np.int64)
        self.action = action
        self.outcomes: list[EvaluationOutcome] = []
        self.finished: list[str] = []

    def apply(self, tctx: TransitionContext) -> Any:
        try:
            outcome = yield EvaluateRequest(self.ids)
            self.outcomes.append(outcome)
            self.action()
        finally:
            self.finished.append("closed")


class TwoAsks(Transition):
    """Ask for one row, then for a second row of the same population."""

    def __init__(self, ids: Any) -> None:
        self.ids = np.asarray(ids, dtype=np.int64)
        self.outcomes: list[EvaluationOutcome] = []
        self.finished: list[str] = []

    def apply(self, tctx: TransitionContext) -> Any:
        try:
            first = yield EvaluateRequest(self.ids[:1])
            self.outcomes.append(first)
            second = yield EvaluateRequest(self.ids[1:2])
            self.outcomes.append(second)
        finally:
            self.finished.append("closed")


class Asker(Transition):
    """Ask for the rows it was built with and keep every outcome."""

    def __init__(self, ids: Any) -> None:
        self.ids = np.asarray(ids, dtype=np.int64)
        self.outcomes: list[EvaluationOutcome] = []
        self.finished: list[str] = []

    def apply(self, tctx: TransitionContext) -> Any:
        try:
            outcome = yield EvaluateRequest(self.ids)
            self.outcomes.append(outcome)
        finally:
            self.finished.append("closed")


def _replace(runtime: Any, transition: Transition) -> None:
    runtime.request(ReplaceComponent("strategy.target", ScoreColumns(), transition))


def _archive(runtime: Any) -> set[int]:
    archive = runtime.optimization.published.archive
    return set(np.asarray(archive.get_array("id")[: len(archive)]).tolist())


def _true_ids(runtime: Any) -> set[int]:
    """Return the published rows that carry a true evaluation."""
    population = runtime.optimization.published.population
    ids = np.asarray(population.get_array("id")[: len(population)]).tolist()
    source = np.asarray(
        population.get_array(OBJECTIVE_SOURCE_COLUMN)[: len(population)]
    ).tolist()
    return {int(row) for row, code in zip(ids, source, strict=True) if code == 0}


def _spy_ledger_after_fatal(monkeypatch: pytest.MonkeyPatch, runtime: Any) -> list[str]:
    """Record every cleanup ledger call made while the ledger is fatal."""
    calls: list[str] = []
    ledger = runtime.ledger
    for name in ("cancel", "deliver_pending", "release"):
        original = getattr(ledger, name)

        def wrapper(
            *args: Any, _name: str = name, _original: Any = original, **kw: Any
        ) -> Any:
            if ledger.fatal:
                calls.append(_name)
            return _original(*args, **kw)

        monkeypatch.setattr(ledger, name, wrapper)
    return calls


def _count_publications(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    calls: list[int] = []
    original = commit_module._CommitPoint._publish_values

    def counted(self: Any) -> None:
        calls.append(1)
        original(self)

    monkeypatch.setattr(commit_module._CommitPoint, "_publish_values", counted)
    return calls


def test_a_transition_that_raises_after_evaluating_publishes_the_values_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=6), on_rejection="stop")
    events: list[Any] = []
    runtime.callbacks.register(ConfigurationCommittedEvent, events.append)
    published_calls = _count_publications(monkeypatch)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        ids = _predicted(runtime)
        version = runtime.configuration_version
        published = runtime.optimization.published
        transition = AskThen(ids, lambda: _raise(RuntimeError("after")))
        _replace(runtime, transition)
        with pytest.raises(ReplacementRejectedError) as raised:
            settle_runtime(runtime)
        error = raised.value
        assert error.recoverable is False
        assert isinstance(error.__cause__, RuntimeError)
        assert published_calls == [1]
        assert runtime.configuration_version == version
        assert runtime.optimization.published is not published
        assert set(ids.tolist()) <= _archive(runtime)
        population = runtime.optimization.published.population
        rows = np.flatnonzero(
            np.isin(
                np.asarray(population.get_array("id")[: len(population)]).tolist(),
                ids.tolist(),
            )
        )
        assert np.all(
            np.asarray(population.get_array(OBJECTIVE_SOURCE_COLUMN))[rows] == 0
        )
        assert runtime.optimization.observation.fe == runtime.ledger.charged
        assert events == []
        assert transition.finished == ["closed"]
        assert runtime.ledger.outstanding() == 0
        assert runtime.ledger.holds == ()
        assert runtime.fatal
        with pytest.raises(ReplacementRejectedError) as again:
            runtime.step()
        assert again.value is error
    finally:
        runtime.close()


def _raise(error: BaseException) -> None:
    raise error


class PollFails(ScriptedEvaluator):
    """Fail the collect of the armed request with an ordinary exception."""

    def __init__(self) -> None:
        super().__init__()
        self.armed = False

    def arm(self) -> None:
        self.armed = True

    def collect(self, handle: Any, *, wait: bool = True) -> Any:
        if self.armed:
            raise ValueError("original poll failure")
        return super().collect(handle, wait=wait)


def test_the_hold_is_released_after_the_values_are_published(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from saealib.execution import commit as commit_module

    evaluator = PollFails()
    runtime = scripted_runtime(ScriptedStrategy(n=6), evaluator, max_pending=6)
    published: list[bool] = []
    closed: list[bool] = []
    release = runtime.ledger.release
    publish = commit_module._CommitPoint._publish_values
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        ids = _predicted(runtime)
        before = runtime.optimization.published
        _replace(runtime, Asker(ids))

        def recording(hold: Any) -> None:
            published.append(runtime.optimization.published is not before)
            release(hold)

        def generated(self: Any) -> None:
            closed.append(runtime.optimization.published is not before)
            publish(self)

        monkeypatch.setattr(runtime.ledger, "release", recording)
        monkeypatch.setattr(commit_module._CommitPoint, "_publish_values", generated)
        evaluator.arm()
        with pytest.raises(ValueError) as raised:
            settle_runtime(runtime)
        assert str(raised.value) == "original poll failure"
        assert closed == [False]
        assert published == [True]
        assert runtime.ledger.holds == ()
    finally:
        runtime.close()


def test_a_declaration_rejection_after_evaluating_publishes_the_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = scripted_runtime(
        ScriptedStrategy(n=6, target=ScoreColumns()), on_rejection="stop"
    )
    events: list[Any] = []
    runtime.callbacks.register(ConfigurationCommittedEvent, events.append)
    published_calls = _count_publications(monkeypatch)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        ids = _predicted(runtime)
        version = runtime.configuration_version
        transition = Asker(ids)
        runtime.request(
            ReplaceComponent("strategy.target", IntegerScoreColumns(), transition)
        )
        with pytest.raises(ReplacementRejectedError) as raised:
            settle_runtime(runtime)
        assert raised.value.recoverable is False
        assert raised.value.diagnostics[0].code == "column_declaration_failed"
        assert published_calls == [1]
        assert runtime.configuration_version == version
        assert set(ids.tolist()) <= _archive(runtime)
        assert events == []
        assert transition.outcomes[0].candidate_ids.tolist() == ids.tolist()
    finally:
        runtime.close()


class FailsSubmit(ScriptedEvaluator):
    """Refuse the submit after a number of armed submissions."""

    def __init__(self, skip: int = 0) -> None:
        super().__init__()
        self.skip = skip
        self.armed = False

    def arm(self) -> None:
        self.armed = True

    def supports_batch_rollback(self) -> bool:
        return False

    def submit(self, request: EvaluationRequest, problem: Any) -> Any:
        if self.armed:
            if self.skip > 0:
                self.skip -= 1
            else:
                raise ValueError("the backend refused the request")
        return super().submit(request, problem)


class InterruptingSubmit(ScriptedEvaluator):
    """Interrupt the second submit after the arming, keeping the first ticket."""

    def __init__(self) -> None:
        super().__init__()
        self.armed = False
        self.calls = 0
        self.cancelled: list[int] = []
        self.interrupt = KeyboardInterrupt("the second submit was interrupted")

    def arm(self) -> None:
        self.armed = True

    def supports_batch_rollback(self) -> bool:
        return False

    def submit(self, request: EvaluationRequest, problem: Any) -> Any:
        if self.armed:
            self.calls += 1
            if self.calls == 2:
                raise self.interrupt
        return super().submit(request, problem)


def test_the_ticket_attached_to_an_interrupted_issue_is_cancelled_and_reported() -> (
    None
):
    evaluator = InterruptingSubmit()
    runtime = scripted_runtime(ScriptedStrategy(n=6), evaluator, max_pending=3)
    events = LiveEvents(runtime)
    runtime.callbacks.register(PostEvaluationRequestEvent, events)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        transition = Asker(_predicted(runtime))
        _replace(runtime, transition)
        evaluator.arm()
        with pytest.raises(KeyboardInterrupt) as raised:
            runtime.step()
        assert raised.value is evaluator.interrupt
        assert not runtime.ledger.fatal
        assert runtime.ledger.outstanding() == 0
        assert len(evaluator.cancelled) == 1
        assert [event.status for event in events.events] == [
            EvaluationStatus.CANCELLED,
            EvaluationStatus.FAILED,
        ]
        assert transition.outcomes == []
        assert transition.finished == ["closed"]
        assert runtime.ledger.holds == ()
    finally:
        runtime.close()


def test_a_failed_first_submit_sends_no_outcome_and_keeps_the_charge() -> None:
    evaluator = FailsSubmit()
    runtime = scripted_runtime(ScriptedStrategy(n=6), evaluator)
    events = LiveEvents(runtime)
    runtime.callbacks.register(PostEvaluationRequestEvent, events)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        ids = _predicted(runtime)
        charged = runtime.ledger.charged
        transition = Asker(ids)
        _replace(runtime, transition)
        evaluator.arm()
        with pytest.raises(ValueError, match="the backend refused"):
            settle_runtime(runtime)
        assert transition.outcomes == []
        assert runtime.ledger.charged == charged + 6
        assert len(events.events) == 1
        assert events.events[0].status is EvaluationStatus.FAILED
        assert transition.finished == ["closed"]
        assert runtime.ledger.holds == ()
        assert _true_ids(runtime) == set()
    finally:
        runtime.close()


def test_a_failed_later_submit_sends_no_outcome_and_keeps_the_charge() -> None:
    evaluator = FailsSubmit(skip=1)
    runtime = scripted_runtime(ScriptedStrategy(n=6), evaluator, max_pending=3)
    events = LiveEvents(runtime)
    runtime.callbacks.register(PostEvaluationRequestEvent, events)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        ids = _predicted(runtime)
        charged = runtime.ledger.charged
        transition = Asker(ids)
        _replace(runtime, transition)
        evaluator.arm()
        with pytest.raises(ValueError, match="the backend refused"):
            settle_runtime(runtime)
        assert transition.outcomes == []
        assert runtime.ledger.charged == charged + 6
        assert len(events.events) == 2
        assert any(event.status is EvaluationStatus.FAILED for event in events.events)
        assert _true_ids(runtime) == set()
        assert runtime.ledger.holds == ()
    finally:
        runtime.close()


class FailsSecondUpdate(ScriptedEvaluator):
    """Report a failed update for the second request after the arming."""

    def __init__(self) -> None:
        super().__init__()
        self.armed = False
        self.seen: list[int] = []

    def arm(self) -> None:
        self.armed = True

    def supports_batch_rollback(self) -> bool:
        return False

    def collect(self, handle: Any, *, wait: bool = True) -> Any:
        updates = super().collect(handle, wait=wait)
        if not self.armed:
            return updates
        request_id = int(handle.request_id)
        if request_id in self.seen:
            return updates
        self.seen.append(request_id)
        if len(self.seen) != 2:
            return updates
        return [
            EvaluationUpdate(
                update.request_id,
                EvaluationStatus.FAILED,
                update.candidate_ids,
                None,
                EvaluationErrorInfo("Boom", "the backend failed"),
                update.sequence,
            )
            for update in updates
        ]


def test_a_failed_later_update_sends_no_outcome_and_keeps_the_confirmed_rows() -> None:
    evaluator = FailsSecondUpdate()
    runtime = scripted_runtime(ScriptedStrategy(n=6), evaluator, max_pending=3)
    events = LiveEvents(runtime)
    runtime.callbacks.register(PostEvaluationRequestEvent, events)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        ids = _predicted(runtime)
        transition = Asker(ids)
        _replace(runtime, transition)
        evaluator.arm()
        with pytest.raises(EvaluationError, match="the backend failed"):
            settle_runtime(runtime)
        assert transition.outcomes == []
        assert _true_ids(runtime) == set(ids[:3].tolist())
        assert len(events.events) == 2
        assert events.events[0].status is EvaluationStatus.COMPLETED
        assert events.events[1].status is EvaluationStatus.FAILED
        assert runtime.ledger.holds == ()
    finally:
        runtime.close()


class InterruptsOnce(ScriptedEvaluator):
    """Interrupt the second collect of the second request after the arming."""

    def __init__(self) -> None:
        super().__init__()
        self.armed = False
        self.calls: dict[int, int] = {}
        self.order: list[int] = []

    def arm(self) -> None:
        self.armed = True
        if hasattr(self, "calls"):
            self.calls.clear()
        self.order.clear()

    def supports_batch_rollback(self) -> bool:
        return False

    def collect(self, handle: Any, *, wait: bool = True) -> Any:
        request_id = int(handle.request_id)
        self.calls[request_id] = self.calls.get(request_id, 0) + 1
        if request_id not in self.order:
            self.order.append(request_id)
        target = self.armed and len(self.order) == 2 and self.order[1] == request_id
        if target:
            raise KeyboardInterrupt("stopped while waiting")
        return super().collect(handle, wait=wait)


def test_a_keyboard_interrupt_while_polling_publishes_the_delivered_rows() -> None:
    evaluator = InterruptsOnce()
    runtime = scripted_runtime(ScriptedStrategy(n=6), evaluator, max_pending=6)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        ids = _predicted(runtime)
        transition = TwoAsks(ids)
        _replace(runtime, transition)
        evaluator.arm()
        with pytest.raises(KeyboardInterrupt):
            settle_runtime(runtime)
        assert _true_ids(runtime) == set(ids[:1].tolist())
        assert transition.finished == ["closed"]
        assert len(transition.outcomes) == 1
        assert transition.outcomes[0].candidate_ids.tolist() == ids[:1].tolist()
        assert runtime.ledger.holds == ()
        assert runtime.configuration_version == 0
    finally:
        runtime.close()


def test_a_keyboard_interrupt_while_building_a_values_copy_keeps_the_arrivals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from saealib.execution import _driver as driver_module

    original = driver_module._copy_collection
    calls: list[int] = []

    def interrupting(source: Any) -> Any:
        calls.append(1)
        if len(calls) == 7:
            raise KeyboardInterrupt("stopped while copying")
        return original(source)

    monkeypatch.setattr(driver_module, "_copy_collection", interrupting)
    runtime = scripted_runtime(ScriptedStrategy(n=6), max_pending=6)
    try:
        monkeypatch.setattr(driver_module, "_copy_collection", original)
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        ids = _predicted(runtime)
        version = runtime.configuration_version
        transition = TwoAsks(ids)
        _replace(runtime, transition)
        calls.clear()
        monkeypatch.setattr(driver_module, "_copy_collection", interrupting)
        with pytest.raises(KeyboardInterrupt):
            settle_runtime(runtime)
        assert _true_ids(runtime) == set(ids[:2].tolist())
        assert len(transition.outcomes) == 1
        assert transition.outcomes[0].candidate_ids.tolist() == ids[:1].tolist()
        assert transition.finished == ["closed"]
        assert runtime.ledger.holds == ()
        assert runtime.configuration_version == version
    finally:
        runtime.close()


class ClosesOnCollect(ScriptedEvaluator):
    """Ask the run to close from the first armed collect."""

    def __init__(self, *, returns: bool) -> None:
        super().__init__()
        self.returns = returns
        self.runtime: Any = None
        self.armed = False
        self.closed_once = False

    def arm(self) -> None:
        self.armed = True

    def collect(self, handle: Any, *, wait: bool = True) -> Any:
        if not self.armed:
            return super().collect(handle, wait=wait)
        if not self.closed_once:
            self.closed_once = True
            self.runtime.close()
            return [] if not self.returns else super().collect(handle, wait=wait)
        return []


def _step_in_thread(runtime: Any, timeout: float = 5.0) -> list[BaseException]:
    errors: list[BaseException] = []

    def run() -> None:
        try:
            runtime.step()
        except BaseException as error:
            errors.append(error)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(timeout)
    assert not thread.is_alive()
    return errors


def test_a_close_requested_while_polling_stops_without_waiting_and_without_event() -> (
    None
):
    evaluator = ClosesOnCollect(returns=False)
    runtime = scripted_runtime(ScriptedStrategy(n=6), evaluator)
    events = LiveEvents(runtime)
    runtime.callbacks.register(PostEvaluationRequestEvent, events)
    evaluator.runtime = runtime
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        ids = _predicted(runtime)
        _replace(runtime, Asker(ids))
        evaluator.arm()
        errors = _step_in_thread(runtime)
        assert len(errors) == 1
        assert runtime.closed
        assert events.events == []
    finally:
        runtime.close()


def test_values_returned_by_the_poll_that_closed_are_published() -> None:
    evaluator = ClosesOnCollect(returns=True)
    runtime = scripted_runtime(ScriptedStrategy(n=6), evaluator)
    events = LiveEvents(runtime)
    runtime.callbacks.register(PostEvaluationRequestEvent, events)
    evaluator.runtime = runtime
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        ids = _predicted(runtime)
        _replace(runtime, Asker(ids))
        evaluator.arm()
        errors = _step_in_thread(runtime)
        assert len(errors) == 1
        assert _true_ids(runtime) == set(ids.tolist())
        assert events.events == []
    finally:
        runtime.close()


class MalformedSecond(ScriptedEvaluator):
    """Answer the second request with a malformed result on its second poll."""

    def __init__(self) -> None:
        super().__init__()
        self.armed = False
        self.calls: dict[int, int] = {}
        self.order: list[int] = []

    def arm(self) -> None:
        self.armed = True
        if hasattr(self, "calls"):
            self.calls.clear()
        self.order.clear()

    def supports_batch_rollback(self) -> bool:
        return False

    def collect(self, handle: Any, *, wait: bool = True) -> Any:
        request_id = int(handle.request_id)
        self.calls[request_id] = self.calls.get(request_id, 0) + 1
        if request_id not in self.order:
            self.order.append(request_id)
        target = self.armed and len(self.order) == 2 and self.order[1] == request_id
        if not target:
            return super().collect(handle, wait=wait)
        updates = super().collect(handle, wait=wait)
        for update in updates:
            if update.result is not None:
                update.result.f = np.repeat(update.result.f, 2, axis=1)
                update.result.__post_init__()
        return updates


def test_a_protocol_failure_after_a_delivered_arrival_publishes_only_that_arrival(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evaluator = MalformedSecond()
    runtime = scripted_runtime(ScriptedStrategy(n=6), evaluator, max_pending=6)
    published_calls = _count_publications(monkeypatch)
    fatal_calls = _spy_ledger_after_fatal(monkeypatch, runtime)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        ids = _predicted(runtime)
        transition = TwoAsks(ids)
        _replace(runtime, transition)
        evaluator.arm()
        with pytest.raises(EvaluationProtocolError):
            settle_runtime(runtime)
        assert published_calls == [1]
        assert _true_ids(runtime) == set(ids[:1].tolist())
        assert transition.finished == ["closed"]
        assert runtime.fatal
        assert runtime.ledger.fatal
        assert fatal_calls == []
    finally:
        runtime.close()


class Stubborn(ScriptedEvaluator):
    """Never answer the second request and refuse to give its handle back."""

    calls: list[int]

    def __init__(self) -> None:
        super().__init__()
        self.armed = False
        self.order: list[int] = []

    def arm(self) -> None:
        self.armed = True
        if hasattr(self, "calls"):
            self.calls.clear()
        self.order.clear()

    def supports_batch_rollback(self) -> bool:
        return False

    def cancel(self, handle: Any) -> bool:
        return False

    def detach(self, handle: Any) -> bool:
        return False

    def collect(self, handle: Any, *, wait: bool = True) -> Any:
        request_id = int(handle.request_id)
        if request_id not in self.order:
            self.order.append(request_id)
        if self.armed and len(self.order) == 2 and self.order[1] == request_id:
            return []
        return super().collect(handle, wait=wait)


def test_the_first_events_are_reported_when_a_later_request_breaks_the_ledger() -> None:
    evaluator = MalformedSecond()
    runtime = scripted_runtime(ScriptedStrategy(n=6), evaluator, max_pending=6)
    events = LiveEvents(runtime)
    runtime.callbacks.register(PostEvaluationRequestEvent, events)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        ids = _predicted(runtime)
        transition = TwoAsks(ids)
        _replace(runtime, transition)
        evaluator.arm()
        with pytest.raises(EvaluationProtocolError):
            settle_runtime(runtime)
        assert len(transition.outcomes) == 1
        assert len(events.events) == 1
        assert events.events[0].candidate_ids.tolist() == ids[:1].tolist()
        assert events.events[0].status is EvaluationStatus.COMPLETED
        assert events.live == [True]
        assert _true_ids(runtime) == set(ids[:1].tolist())
    finally:
        runtime.close()


def test_a_timeout_that_cannot_return_its_handle_keeps_the_delivered_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evaluator = Stubborn()
    runtime = scripted_runtime(
        ScriptedStrategy(n=6), evaluator, max_pending=6, timeout=0.002
    )
    fatal_calls = _spy_ledger_after_fatal(monkeypatch, runtime)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        ids = _predicted(runtime)
        transition = TwoAsks(ids)
        _replace(runtime, transition)
        evaluator.arm()
        with pytest.raises((EvaluationFatalError, EvaluationProtocolError)):
            settle_runtime(runtime)
        assert _true_ids(runtime) == set(ids[:1].tolist())
        assert transition.finished == ["closed"]
        assert runtime.fatal
        assert fatal_calls == []
    finally:
        runtime.close()


class InterruptingCancel(ScriptedEvaluator):
    """Raise from the first cancel and stop answering the second request."""

    def __init__(self) -> None:
        super().__init__()
        self.armed = False
        self.interrupted = False
        self.calls: dict[int, int] = {}
        self.order: list[int] = []

    def arm(self) -> None:
        self.armed = True
        if hasattr(self, "calls"):
            self.calls.clear()
        self.order.clear()

    def supports_batch_rollback(self) -> bool:
        return False

    def cancel(self, handle: Any) -> bool:
        if not self.interrupted:
            self.interrupted = True
            raise KeyboardInterrupt("the backend stopped inside the cancel")
        return super().cancel(handle)

    def collect(self, handle: Any, *, wait: bool = True) -> Any:
        request_id = int(handle.request_id)
        self.calls[request_id] = self.calls.get(request_id, 0) + 1
        if request_id not in self.order:
            self.order.append(request_id)
        target = self.armed and len(self.order) == 2 and self.order[1] == request_id
        if target:
            raise ValueError("the backend stopped answering")
        return super().collect(handle, wait=wait)


def test_a_cancel_interrupt_keeps_the_original_failure_and_publishes_the_values() -> (
    None
):
    evaluator = InterruptingCancel()
    runtime = scripted_runtime(ScriptedStrategy(n=6), evaluator, max_pending=6)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        ids = _predicted(runtime)
        transition = TwoAsks(ids)
        _replace(runtime, transition)
        evaluator.arm()
        with pytest.raises(ValueError) as raised:
            settle_runtime(runtime)
        assert isinstance(raised.value.__cause__, KeyboardInterrupt)
        assert raised.value.__cause__ is not raised.value
        assert _true_ids(runtime) == set(ids[:1].tolist())
        assert transition.finished == ["closed"]
        assert runtime.ledger.holds == ()
    finally:
        runtime.close()


class RefusesCancel(ScriptedEvaluator):
    """Ask to close while polling and refuse to cancel or detach."""

    def __init__(self) -> None:
        super().__init__()
        self.runtime: Any = None
        self.armed = False
        self.closed_once = False
        self.cancelled: list[int] = []

    def arm(self) -> None:
        self.armed = True

    def cancel(self, handle: Any) -> bool:
        self.cancelled.append(int(handle.request_id))
        return False

    def detach(self, handle: Any) -> bool:
        return False

    def collect(self, handle: Any, *, wait: bool = True) -> Any:
        if not self.runtime or not self.armed:
            return super().collect(handle, wait=wait)
        if not self.closed_once:
            self.closed_once = True
            self.runtime.close()
        return []


def test_a_refused_cancel_leaves_the_record_live_and_charged() -> None:
    evaluator = RefusesCancel()
    runtime = scripted_runtime(ScriptedStrategy(n=6), evaluator)
    evaluator.runtime = runtime
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        _predicted(runtime)
        transition = Asker(np.asarray([0], dtype=np.int64))
        _replace(runtime, transition)
        evaluator.arm()
        errors = _step_in_thread(runtime)
        assert len(errors) == 1
        assert runtime.closed
        assert evaluator.cancelled
        assert runtime.ledger.charged == 7
        assert transition.outcomes == []
        assert transition.finished == ["closed"]
        assert runtime.ledger.holds == ()
    finally:
        runtime.close()


def test_stopping_after_a_refused_outcome_closes_the_generator_once() -> None:
    runtime = scripted_runtime(
        ScriptedStrategy(n=6), hard_max_fe=8, on_rejection="stop"
    )
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        ids = _predicted(runtime)
        transition = AskThen(ids, lambda: _raise(RuntimeError("after the refusal")))
        _replace(runtime, transition)
        with pytest.raises(ReplacementRejectedError) as raised:
            settle_runtime(runtime)
        assert raised.value.recoverable is False
        assert transition.outcomes[0].refused is True
        assert transition.finished == ["closed"]
        assert runtime.ledger.charged == 6
        assert runtime.ledger.holds == ()
        assert _true_ids(runtime) == set()
    finally:
        runtime.close()


def test_a_raising_request_event_handler_keeps_the_published_state() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=6))
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        ids = _predicted(runtime)
        version = runtime.configuration_version
        committed: list[Any] = []
        error = RuntimeError("the request handler refused")

        def raise_from_handler(event: Any) -> None:
            raise error

        runtime.callbacks.register(PostEvaluationRequestEvent, raise_from_handler)
        runtime.callbacks.register(ConfigurationCommittedEvent, committed.append)
        transition = Asker(ids)
        _replace(runtime, transition)
        with pytest.raises(RuntimeError) as info:
            settle_runtime(runtime)
        assert info.value is error
        assert runtime.configuration_version == version + 1
        assert len(committed) == 1
        assert committed[0].version == version + 1
        assert set(ids.tolist()) <= _archive(runtime)
        assert not runtime.fatal
    finally:
        runtime.close()


def test_a_transition_request_failure_delivers_later_requests_and_commit() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=6))
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        ids = _predicted(runtime)
        seen: list[tuple[str, int]] = []
        error = RuntimeError("the first request handler refused")
        state = {"raised": False}

        def record(event: Any) -> None:
            kind = type(event).__name__
            origin = getattr(event, "origin_kind", None)
            seen.append((kind, -1 if origin is None else int(origin)))

        def fail_first(event: Any) -> None:
            if event.origin_kind == 1 and not state["raised"]:
                state["raised"] = True
                raise error

        runtime.callbacks.register(PostEvaluationRequestEvent, record)
        runtime.callbacks.register(PostEvaluationRequestEvent, fail_first)
        runtime.callbacks.register(ConfigurationCommittedEvent, record)
        _replace(runtime, TwoAsks(ids[:2]))
        with pytest.raises(RuntimeError) as info:
            settle_runtime(runtime)
        assert info.value is error
        assert seen == [
            ("PostEvaluationRequestEvent", 1),
            ("PostEvaluationRequestEvent", 1),
            ("ConfigurationCommittedEvent", -1),
        ]
        assert not runtime.fatal
    finally:
        runtime.close()


def test_a_request_handler_interrupt_keeps_the_published_state() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=6))
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        ids = _predicted(runtime)
        version = runtime.configuration_version
        committed: list[Any] = []
        interrupt = KeyboardInterrupt("the request handler stopped")

        def interrupt_from_handler(event: Any) -> None:
            raise interrupt

        runtime.callbacks.register(PostEvaluationRequestEvent, interrupt_from_handler)
        runtime.callbacks.register(ConfigurationCommittedEvent, committed.append)
        _replace(runtime, Asker(ids))
        with pytest.raises(KeyboardInterrupt) as info:
            settle_runtime(runtime)
        assert info.value is interrupt
        assert runtime.configuration_version == version + 1
        assert len(committed) == 1
        assert set(ids.tolist()) <= _archive(runtime)
        assert not runtime.fatal
    finally:
        runtime.close()


def test_a_raising_configuration_event_handler_keeps_the_published_state() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=6))
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        ids = _predicted(runtime)

        def raise_from_handler(event: Any) -> None:
            raise RuntimeError("the configuration handler refused")

        runtime.callbacks.register(ConfigurationCommittedEvent, raise_from_handler)
        transition = Asker(ids)
        _replace(runtime, transition)
        with pytest.raises(RuntimeError):
            settle_runtime(runtime)
        assert runtime.configuration_version == 1
        assert set(ids.tolist()) <= _archive(runtime)
        assert not runtime.fatal
    finally:
        runtime.close()


def test_a_handler_that_closes_while_stopping_receives_no_later_event() -> None:
    runtime = scripted_runtime(
        ScriptedStrategy(n=6), max_pending=3, on_rejection="stop"
    )
    calls: list[tuple[int, bool]] = []

    def handler(event: Any) -> None:
        if event.origin_kind != 1:
            return
        calls.append((int(event.request_id), runtime._close_requested))
        runtime.close()

    runtime.callbacks.register(PostEvaluationRequestEvent, handler)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        ids = _predicted(runtime)
        transition = AskThen(ids, lambda: _raise(RuntimeError("the transition")))
        _replace(runtime, transition)
        with pytest.raises(Exception):
            settle_runtime(runtime)
        assert len(calls) == 1
        assert calls[0][1] is False
        assert runtime.closed
    finally:
        runtime.close()


def test_a_raising_request_handler_while_stopping_is_a_warning() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=6), on_rejection="stop")
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        ids = _predicted(runtime)

        def raise_from_handler(event: Any) -> None:
            raise RuntimeError("the request handler refused")

        runtime.callbacks.register(PostEvaluationRequestEvent, raise_from_handler)
        transition = AskThen(ids, lambda: _raise(RuntimeError("the transition")))
        _replace(runtime, transition)
        with (
            pytest.warns(RuntimeWarning),
            pytest.raises(ReplacementRejectedError) as raised,
        ):
            settle_runtime(runtime)
        assert isinstance(raised.value.__cause__, RuntimeError)
        assert raised.value.__cause__.args == ("the transition",)
    finally:
        runtime.close()


def _published_snapshot(runtime: Any) -> tuple[dict[str, np.ndarray], ...]:
    published = runtime.optimization.published

    def collection(value: Any) -> dict[str, np.ndarray]:
        return {
            name: np.array(value.get_array(name)[: len(value)], copy=True)
            for name in value.schema
        }

    return (
        collection(published.population),
        collection(published.archive),
        collection(published.pareto_archive),
    )


@pytest.mark.parametrize("kind", ["transition", "appended"])
def test_a_commit_point_evaluation_failure_raises_the_original_error_and_is_fatal(
    kind: str,
) -> None:
    error = RuntimeError("original commit evaluation failure")
    state = {"armed": False}

    def objective(x: Any) -> np.ndarray:
        if state["armed"]:
            state["armed"] = False
            raise error
        return np.array([float(np.sum(np.asarray(x, dtype=float) ** 2))])

    base = sphere_problem_bounded_by_five()
    problem = Problem(
        func=objective,
        dim=base.dim,
        n_obj=base.n_obj,
        direction=base.direction,
        lb=base.lb,
        ub=base.ub,
    )
    runtime = _Runtime(
        scripted_optimizer_root(ScriptedStrategy(n=4), max_gen(5)),
        problem,
        SerialEvaluator(),
        seed=7,
    )
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        ids = _predicted(runtime)
        version = runtime.configuration_version
        before = _published_snapshot(runtime)
        archive_before = _archive(runtime)
        charged = runtime.ledger.charged
        if kind == "transition":
            transition = Asker(ids)
            _replace(runtime, transition)
        else:
            runtime.request(
                _AppendUnevaluatedRows(
                    DenseVectorBatch(np.asarray([[2.0, 3.0]])), target="archive"
                )
            )
        state["armed"] = True
        with pytest.raises(RuntimeError) as raised:
            runtime.step()
        assert raised.value is error
        assert runtime.fatal
        assert runtime.configuration_version == version
        assert _archive(runtime) == archive_before
        expected_charge = 4 if kind == "transition" else 1
        assert runtime.ledger.charged == charged + expected_charge
        after = _published_snapshot(runtime)
        for left, right in zip(before, after, strict=True):
            assert left.keys() == right.keys()
            for name in left:
                np.testing.assert_array_equal(left[name], right[name])
        with pytest.raises(EvaluationFatalError, match="RuntimeError"):
            runtime.step()
    finally:
        runtime.close()

"""Behaviour of a row request whose rows the commit point evaluates."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _support.collection_helpers import (
    dense_genomes,
    unevaluated_rows_request,
    x_row_values,
)
from _support.component_fixtures import (
    IntegerScoreColumns,
    ScoreColumns,
    WriteRecordingComponent,
)
from _support.driven_runtimes import scripted_runtime
from _support.narrowing import root_strategy
from _support.runtime_control import settle_runtime, step_in_background_thread
from _support.scripted_evaluators import ScriptedEvaluator
from _support.state_checks import mark_predicted_rows as _predicted
from _support.strategy_nodes import ScriptedStrategy
from _support.warnings import assert_runtime_warnings

import saealib.execution._step_execution as driver_module
from saealib.callback import (
    ConfigurationCommittedEvent,
    PostEvaluationRequestEvent,
)
from saealib.core import Position
from saealib.evaluation_planner import EvaluationPlan
from saealib.evaluator import (
    ORIGIN_KIND_APPENDED_ROWS,
    ORIGIN_KIND_METADATA,
    ORIGIN_KIND_TRANSITION,
    EvaluationErrorInfo,
    EvaluationRequest,
    EvaluationStatus,
    EvaluationUpdate,
)
from saealib.exceptions import (
    ConfigurationError,
    EvaluationFatalError,
    EvaluationProtocolError,
    ReplacementRejectedError,
    ValidationError,
)
from saealib.execution.commit import (
    ReplaceComponent,
    SetParameter,
    _AppendEvaluatedRows,
    _AppendUnevaluatedRows,
)
from saealib.execution.history import OBJECTIVE_SOURCE_COLUMN
from saealib.execution.step_status import StepStatus
from saealib.feedback import (
    OBJECTIVE_SOURCE_CODES,
)
from saealib.population.genome import DenseVectorBatch
from saealib.strategy import Proposal
from saealib.transition import (
    EvaluateRows,
    Transition,
    TransitionContext,
)

_UNKNOWN_CANDIDATE = 10_000


# --------------------------------------------------------------------- helpers


def _ids(collection: Any) -> list[int]:
    return np.asarray(collection.get_array("id")[: len(collection)]).tolist()


def _column(collection: Any, name: str) -> np.ndarray:
    return np.asarray(collection.get_array(name)[: len(collection)])


def _row_of(collection: Any, candidate_id: int) -> int:
    return _ids(collection).index(int(candidate_id))


def _true_ids(runtime: Any) -> set[int]:
    collection = runtime.optimization.published.population
    source = _column(collection, OBJECTIVE_SOURCE_COLUMN)
    return {
        int(candidate_id)
        for candidate_id, code in zip(_ids(collection), source, strict=True)
        if int(code) == OBJECTIVE_SOURCE_CODES["true"]
    }


def _true_archive_ids(runtime: Any) -> set[int]:
    collection = runtime.optimization.published.archive
    source = _column(collection, OBJECTIVE_SOURCE_COLUMN)
    return {
        int(candidate_id)
        for candidate_id, code in zip(_ids(collection), source, strict=True)
        if int(code) == OBJECTIVE_SOURCE_CODES["true"]
    }


def _archive_has(runtime: Any, *rows: list[float]) -> None:
    archive = runtime.optimization.published.archive
    values = x_row_values(archive)
    for row in rows:
        assert row in values


def _told(runtime: Any) -> set[int]:
    seen: set[int] = set()
    for call in root_strategy(runtime, ScriptedStrategy).applied:
        seen.update(int(value) for value in call["ids"])
    return seen


def _row_requests(evaluator: Any) -> list[EvaluationRequest]:
    return [
        request
        for request in evaluator.submitted
        if request.metadata.get(ORIGIN_KIND_METADATA) == ORIGIN_KIND_APPENDED_ROWS
    ]


class Events:
    """Record request events and whether they saw the live observation."""

    def __init__(self, runtime: Any, origin: int | None = None) -> None:
        self.runtime = runtime
        self.origin = origin
        self.events: list[Any] = []
        self.live: list[bool] = []

    def __call__(self, event: Any) -> None:
        if self.origin is not None and event.origin_kind != self.origin:
            return
        self.events.append(event)
        self.live.append(event.ctx is self.runtime.optimization.observation)


class TwoStep(ScriptedEvaluator):
    """Answer a row request with a partial confirmation, then a prepared status."""

    def __init__(self, status: EvaluationStatus | None = None) -> None:
        super().__init__()
        self.status = status

    def collect(self, handle: Any, *, wait: bool = True) -> Any:
        request, _problem = handle.backend_token
        if request.metadata.get(ORIGIN_KIND_METADATA) == ORIGIN_KIND_APPENDED_ROWS:
            request_id = int(request.request_id)
            self.script.setdefault(request_id, [("partial", 1)])
            if self.status is not None and self.applied.get(request_id):
                done = set(self.applied[request_id])
                remaining = [
                    int(value)
                    for value in request.candidate_ids
                    if int(value) not in done
                ]
                if remaining and request_id not in getattr(self, "_finished", set()):
                    self.setdefault_finished().add(request_id)
                    sequence = (
                        max(handle._delivered_sequence, handle._acknowledged_sequence)
                        + 1
                    )
                    handle._delivered_sequence = sequence
                    update = EvaluationUpdate(
                        request.request_id,
                        self.status,
                        np.asarray(remaining, dtype=np.int64),
                        None,
                        EvaluationErrorInfo("Stopped", "the backend stopped the rows"),
                        sequence,
                    )
                    self.updates.append(update)
                    return [update]
        return super().collect(handle, wait=wait)

    def setdefault_finished(self) -> set[int]:
        if not hasattr(self, "_finished"):
            self._finished: set[int] = set()
        return self._finished


class FailsRowsSubmit(ScriptedEvaluator):
    """Refuse the submit of a row request after a number of accepted ones."""

    def __init__(self, skip: int = 0) -> None:
        super().__init__()
        self.skip = skip
        self.accepted = 0

    def supports_batch_rollback(self) -> bool:
        return False

    def submit(self, request: EvaluationRequest, problem: Any) -> Any:
        if request.metadata.get(ORIGIN_KIND_METADATA) == ORIGIN_KIND_APPENDED_ROWS:
            if self.accepted >= self.skip:
                raise ValueError("the backend refused the rows")
            self.accepted += 1
        return super().submit(request, problem)


class PollFails(ScriptedEvaluator):
    """Fail the poll of a row request with the prepared exception."""

    def __init__(self, name: str = "collect") -> None:
        super().__init__()
        self.name = name
        self.error: BaseException | None = None

    def _is_rows(self, handle: Any) -> bool:
        request, _problem = handle.backend_token
        return request.metadata.get(ORIGIN_KIND_METADATA) == ORIGIN_KIND_APPENDED_ROWS

    def collect(self, handle: Any, *, wait: bool = True) -> Any:
        if self.name == "collect" and self.error is not None and self._is_rows(handle):
            error, self.error = self.error, None
            raise error
        return super().collect(handle, wait=wait)

    def acknowledge(self, handle: Any, sequence: int) -> None:
        if (
            self.name == "acknowledge"
            and self.error is not None
            and self._is_rows(handle)
        ):
            error, self.error = self.error, None
            raise error
        super().acknowledge(handle, sequence)


class InterruptsRowsCollect(ScriptedEvaluator):
    """Interrupt the collect of a row request."""

    def __init__(self) -> None:
        super().__init__()
        self.interrupt = KeyboardInterrupt("the row poll was interrupted")

    def collect(self, handle: Any, *, wait: bool = True) -> Any:
        request, _problem = handle.backend_token
        if request.metadata.get(ORIGIN_KIND_METADATA) == ORIGIN_KIND_APPENDED_ROWS:
            raise self.interrupt
        return super().collect(handle, wait=wait)


class ClosesOnRowsCollect(ScriptedEvaluator):
    """Ask the run to close from the collect of a row request."""

    def __init__(self) -> None:
        super().__init__()
        self.runtime: Any = None
        self.closed_once = False

    def collect(self, handle: Any, *, wait: bool = True) -> Any:
        request, _problem = handle.backend_token
        if request.metadata.get(ORIGIN_KIND_METADATA) != ORIGIN_KIND_APPENDED_ROWS:
            return super().collect(handle, wait=wait)
        if not self.closed_once:
            self.closed_once = True
            self.runtime.close()
            return []
        return []


class MalformedRows(ScriptedEvaluator):
    """Answer the collect of a row request with IDs the request does not carry."""

    def collect(self, handle: Any, *, wait: bool = True) -> Any:
        request, _problem = handle.backend_token
        updates = super().collect(handle, wait=wait)
        if request.metadata.get(ORIGIN_KIND_METADATA) != ORIGIN_KIND_APPENDED_ROWS:
            return updates
        return [
            EvaluationUpdate(
                update.request_id,
                update.status,
                np.array([_UNKNOWN_CANDIDATE], dtype=np.int64),
                update.result,
                update.error,
                update.sequence,
            )
            for update in updates
        ]


class Asker(Transition):
    """Ask for the rows it was built with and keep every outcome."""

    def __init__(self, ids: Any, metadata: Any = None) -> None:
        self.ids = np.asarray(ids, dtype=np.int64)
        self.metadata = {} if metadata is None else dict(metadata)
        self.outcomes: list[Any] = []
        self.finished: list[str] = []

    def apply(self, tctx: TransitionContext) -> Any:
        try:
            outcome = yield EvaluateRows(self.ids, metadata=self.metadata)
            self.outcomes.append(outcome)
        finally:
            self.finished.append("closed")


# ------------------------------------------------------------------ acceptance


def test_a_queued_request_holds_the_genomes_it_validated() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=2))
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        borrowed = runtime.optimization.published.archive.genomes
        assert isinstance(borrowed, DenseVectorBatch)
        original = np.asarray(borrowed.array).copy().tolist()
        runtime.request(_AppendUnevaluatedRows(borrowed, target="population"))
        runtime.optimization.published.archive.update_array(
            "x",
            np.full_like(_column(runtime.optimization.published.archive, "x"), 50.0),
        )
        runtime._commit_point()
        entry = runtime._rows[0]
        assert entry.genomes.array.tolist() == original
        with pytest.warns(RuntimeWarning, match="outside the bounds entered"):
            assert settle_runtime(runtime) is StepStatus.ADVANCED
        assert (
            x_row_values(runtime.optimization.published.population)[: len(original)]
            == original
        )
    finally:
        runtime.close()


def test_a_genome_batch_the_space_refuses_is_refused() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=2))
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        with pytest.raises(ValidationError, match="space accepts"):
            runtime.request(_AppendUnevaluatedRows(dense_genomes([50.0, 50.0])))
        assert runtime._rows == []
    finally:
        runtime.close()


def test_an_empty_batch_is_validated_and_not_queued() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=2))
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        runtime.request(_AppendUnevaluatedRows(dense_genomes([1.0, 1.0]).take([])))
        assert runtime._rows == []
        assert settle_runtime(runtime) is StepStatus.ADVANCED
    finally:
        runtime.close()


def test_an_invalid_value_is_refused_before_the_space_validates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=2))
    calls: list[int] = []
    space_type = type(runtime.optimization.problem.space)
    validate = space_type.validate

    def counted(self: Any, genomes: Any) -> Any:
        calls.append(1)
        return validate(self, genomes)

    monkeypatch.setattr(space_type, "validate", counted)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        with pytest.raises(ValidationError, match="needs 'f' values"):
            runtime.request(_AppendEvaluatedRows(dense_genomes([50.0, 50.0]), None))
        assert calls == []
        assert runtime._rows == []
    finally:
        runtime.close()


def test_an_unknown_target_is_refused() -> None:
    with pytest.raises(ValidationError, match="targets 'archive' or 'population'"):
        _AppendUnevaluatedRows(dense_genomes([1.0, 1.0]), target="somewhere")


def test_a_closed_run_refuses_a_row_request() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=2))
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        runtime.close()
        with pytest.raises(ConfigurationError, match="closed"):
            runtime.request(unevaluated_rows_request([1.0, 1.0]))
        assert runtime._rows == []
    finally:
        runtime.close()


def test_a_fatal_run_refuses_a_row_request() -> None:
    evaluator = InterruptsRowsCollect()
    runtime = scripted_runtime(ScriptedStrategy(n=2), evaluator)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        runtime.request(unevaluated_rows_request([2.0, 3.0], [0.5, -1.0]))
        with pytest.raises(KeyboardInterrupt):
            runtime.step()
        assert runtime.fatal
        queued = list(runtime._rows)
        with pytest.raises(EvaluationFatalError):
            runtime.request(unevaluated_rows_request([1.0, 1.0]))
        assert runtime._rows == queued
    finally:
        runtime.close()


def test_a_controller_cannot_return_a_row_request() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=2))
    controller = _Controller(unevaluated_rows_request([1.0, 1.0]))
    runtime.add_controller(controller)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        with pytest.raises(
            ValidationError, match="not a SetParameter or ReplaceComponent"
        ):
            runtime.step()
        assert runtime._rows == []
    finally:
        runtime.close()


def test_a_controller_cannot_request_rows_while_it_decides() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=2))
    controller = _Requesting(runtime)
    runtime.add_controller(controller)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        with pytest.raises(ValidationError, match="cannot add rows"):
            runtime.step()
        assert controller.calls == 1
        assert runtime._rows == []
    finally:
        runtime.close()


class _Controller:
    """Return prepared commands once per decision."""

    def __init__(self, *commands: Any) -> None:
        self.commands = list(commands)
        self.calls = 0

    def decide(self, observation: Any) -> list[Any]:
        self.calls += 1
        return list(self.commands)


class _Requesting:
    """Ask the run for rows from inside its decision."""

    def __init__(self, runtime: Any) -> None:
        self.runtime = runtime
        self.calls = 0

    def decide(self, observation: Any) -> None:
        self.calls += 1
        self.runtime.request(unevaluated_rows_request([1.0, 1.0]))
        return None


# --------------------------------------------------------------- evaluated rows


def test_evaluated_rows_join_the_next_trial_with_their_request_ids() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=2))
    events = Events(runtime, origin=ORIGIN_KIND_APPENDED_ROWS)
    runtime.callbacks.register(PostEvaluationRequestEvent, events)
    rows = [[2.0, 3.0], [0.5, -1.0], [1.5, 1.5], [-2.0, 0.0], [0.25, 0.25], [3.0, 1.0]]
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        charged = runtime.ledger.charged
        told = _told(runtime)
        runtime.request(unevaluated_rows_request(*rows))
        runtime._commit_point()
        kept = [int(value) for value in events.events[0].candidate_ids]
        assert len(kept) == len(rows)
        assert events.live == [True]
        assert runtime.ledger.charged == charged + len(rows)
        assert runtime.optimization.observation.fe == runtime.ledger.charged
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        archive = runtime.optimization.published.archive
        assert set(kept) <= set(_ids(archive))
        for row, candidate_id in zip(rows, kept, strict=True):
            index = _row_of(archive, candidate_id)
            assert x_row_values(archive)[index] == row
            assert float(_column(archive, "f")[index][0]) == pytest.approx(
                float(np.sum(np.asarray(row) ** 2))
            )
            assert (
                int(_column(archive, OBJECTIVE_SOURCE_COLUMN)[index])
                == (OBJECTIVE_SOURCE_CODES["true"])
            )
        assert not set(kept) & _told(runtime)
        assert told <= _told(runtime)
        requests = _row_requests(runtime.evaluator)
        assert len(requests) == 1
        assert requests[0].candidate_ids.tolist() == kept
        assert requests[0].metadata.get(ORIGIN_KIND_METADATA) == (
            ORIGIN_KIND_APPENDED_ROWS
        )
        assert runtime.ledger.holds == ()
    finally:
        runtime.close()


def test_a_population_target_also_appends_the_rows_to_the_population() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=2))
    rows = [[2.0, 3.0], [0.5, -1.0]]
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        runtime.request(unevaluated_rows_request(*rows, target="population"))
        runtime._commit_point()
        entry = runtime._rows[0]
        assert entry.genomes.array.tolist() == rows
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        population = runtime.optimization.published.population
        values = x_row_values(population)
        for row in rows:
            assert row in values
        assert set(entry.candidate_ids) <= set(_ids(population))
        assert _true_ids(runtime) >= set(entry.candidate_ids)
        for row in rows:
            assert row in x_row_values(runtime.optimization.published.archive)
    finally:
        runtime.close()


def test_evaluated_rows_carry_the_constraint_values() -> None:
    from _support.driven_runtimes import injection_runtime as _make_constrained
    from _support.problems import constrained_sphere_problem

    runtime = _make_constrained(constrained_sphere_problem())
    rows = [[2.0, 3.0], [-2.0, 0.0]]
    try:
        runtime.request(unevaluated_rows_request(*rows, target="population"))
        assert runtime.step() is StepStatus.ADVANCED
        archive = runtime.optimization.published.archive
        values = x_row_values(archive)
        for row, expected_g, expected_cv in zip(
            rows, [1.0, -3.0], [1.0, 0.0], strict=True
        ):
            index = values.index(row)
            assert float(_column(archive, "g")[index][0]) == pytest.approx(expected_g)
            assert float(_column(archive, "cv")[index]) == pytest.approx(expected_cv)
            assert (
                int(_column(archive, OBJECTIVE_SOURCE_COLUMN)[index])
                == (OBJECTIVE_SOURCE_CODES["true"])
            )
    finally:
        runtime.close()


def test_an_asynchronous_run_splits_the_rows_by_its_capacity() -> None:
    evaluator = ScriptedEvaluator()
    runtime = scripted_runtime(ScriptedStrategy(n=2), evaluator, max_pending=3)
    rows = [[2.0, 3.0], [0.5, -1.0], [1.5, 1.5], [-2.0, 0.0], [0.25, 0.25], [3.0, 1.0]]
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        runtime.request(unevaluated_rows_request(*rows))
        calls: list[int] = []
        hold_budget = runtime.ledger.hold_budget

        def recorded(rows: int, *args: Any, **kwargs: Any) -> Any:
            calls.append(int(rows))
            return hold_budget(rows, *args, **kwargs)

        runtime.ledger.hold_budget = recorded  # type: ignore[method-assign]
        runtime._commit_point()
        assert calls == [6]
        assert runtime.ledger.holds == ()
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        requests = _row_requests(evaluator)
        assert [len(request.candidate_ids) for request in requests] == [3, 3]
        kept = [int(value) for request in requests for value in request.candidate_ids]
        assert set(kept) <= set(_ids(runtime.optimization.published.archive))
        assert len(set(kept)) == len(rows)
    finally:
        runtime.close()


def test_a_row_reservation_limit_covers_every_asynchronous_request() -> None:
    evaluator = ScriptedEvaluator()
    runtime = scripted_runtime(
        ScriptedStrategy(n=2), evaluator, max_pending=6, max_reserved_fe=3
    )
    rows = [[2.0, 3.0], [0.5, -1.0], [1.5, 1.5], [-2.0, 0.0], [0.25, 0.25], [3.0, 1.0]]
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        runtime.request(unevaluated_rows_request(*rows))
        runtime._commit_point()
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        requests = _row_requests(evaluator)
        assert all(len(request.candidate_ids) <= 3 for request in requests)
        assert (
            len([value for request in requests for value in request.candidate_ids]) == 6
        )
        assert runtime.ledger.holds == ()
    finally:
        runtime.close()


# --------------------------------------------------------------- partial rows


def test_a_partial_then_completed_request_keeps_every_row() -> None:
    evaluator = TwoStep()
    runtime = scripted_runtime(ScriptedStrategy(n=2), evaluator)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        rows = [[2.0, 3.0], [0.5, -1.0]]
        runtime.request(unevaluated_rows_request(*rows))
        charged = runtime.ledger.charged
        runtime._commit_point()
        assert runtime.ledger.charged == charged + 2
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        _archive_has(runtime, *rows)
    finally:
        runtime.close()


def test_a_partial_then_failed_request_keeps_the_confirmed_rows() -> None:
    evaluator = TwoStep(EvaluationStatus.FAILED)
    runtime = scripted_runtime(ScriptedStrategy(n=2), evaluator, on_failure="skip")
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        rows = [[2.0, 3.0], [0.5, -1.0]]
        runtime.request(unevaluated_rows_request(*rows))
        with pytest.warns(RuntimeWarning) as caught:
            runtime._commit_point()
        assert_runtime_warnings(
            caught,
            "an evaluation failed and was skipped: EvaluationError: Stopped: "
            "the backend stopped the rows",
            "1 of 2 rows of a row request did not complete and are dropped",
        )
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        _archive_has(runtime, rows[0])
        assert rows[1] not in x_row_values(runtime.optimization.published.archive)
    finally:
        runtime.close()


def test_a_partial_then_cancelled_request_keeps_the_confirmed_rows() -> None:
    evaluator = TwoStep(EvaluationStatus.CANCELLED)
    runtime = scripted_runtime(ScriptedStrategy(n=2), evaluator, on_failure="skip")
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        rows = [[2.0, 3.0], [0.5, -1.0]]
        runtime.request(unevaluated_rows_request(*rows))
        with pytest.warns(RuntimeWarning) as caught:
            runtime._commit_point()
        assert_runtime_warnings(
            caught,
            "an evaluation failed and was skipped: EvaluationError: Stopped: "
            "the backend stopped the rows",
            "1 of 2 rows of a row request did not complete and are dropped",
        )
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        _archive_has(runtime, rows[0])
        assert rows[1] not in x_row_values(runtime.optimization.published.archive)
    finally:
        runtime.close()


# ------------------------------------------------------------------ failed rows


def test_a_failed_later_submission_drops_its_rows_and_keeps_the_others() -> None:
    evaluator = FailsRowsSubmit(skip=1)
    runtime = scripted_runtime(
        ScriptedStrategy(n=2), evaluator, max_pending=3, on_failure="skip"
    )
    rows = [[2.0, 3.0], [0.5, -1.0], [1.5, 1.5], [-2.0, 0.0], [0.25, 0.25], [3.0, 1.0]]
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        runtime.request(unevaluated_rows_request(*rows))
        with pytest.warns(RuntimeWarning) as caught:
            runtime._commit_point()
        assert_runtime_warnings(
            caught,
            "an evaluation failed and was skipped: ValueError: the backend "
            "refused the rows",
            "3 of 6 rows of a row request did not complete and are dropped",
        )
        assert runtime.ledger.holds == ()
        assert not runtime.fatal
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        values = x_row_values(runtime.optimization.published.archive)
        for row in rows[:3]:
            assert row in values
        for row in rows[3:]:
            assert row not in values
    finally:
        runtime.close()


def test_rows_that_all_fail_remove_the_request() -> None:
    evaluator = FailsRowsSubmit()
    runtime = scripted_runtime(ScriptedStrategy(n=2), evaluator, on_failure="skip")
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        runtime.request(unevaluated_rows_request([2.0, 3.0], [0.5, -1.0]))
        with pytest.warns(RuntimeWarning) as caught:
            runtime._commit_point()
        assert_runtime_warnings(
            caught,
            "an evaluation failed and was skipped: ValueError: the backend "
            "refused the rows",
            "2 of 2 rows of a row request did not complete and are dropped",
        )
        assert runtime._rows == []
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        rows = [[2.0, 3.0], [0.5, -1.0]]
        assert rows[0] not in x_row_values(runtime.optimization.published.archive)
        assert rows[1] not in x_row_values(runtime.optimization.published.archive)
        assert not runtime.fatal
    finally:
        runtime.close()


def test_cancelled_unsent_rows_are_not_charged() -> None:
    evaluator = ClosesOnRowsCollect()
    runtime = scripted_runtime(ScriptedStrategy(n=2), evaluator, max_pending=1)
    evaluator.runtime = runtime
    rows = [[2.0, 3.0], [0.5, -1.0], [1.5, 1.5], [-2.0, 0.0], [0.25, 0.25], [3.0, 1.0]]
    events = Events(runtime, origin=ORIGIN_KIND_APPENDED_ROWS)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        runtime.callbacks.register(PostEvaluationRequestEvent, events)
        charged = runtime.ledger.charged
        runtime.request(unevaluated_rows_request(*rows))
        errors = step_in_background_thread(runtime)
        assert len(errors) == 1
        assert runtime.closed
        assert runtime.ledger.charged == charged + 1
        assert runtime.ledger.holds == ()
        assert events.events == []
        assert runtime._rows == []
    finally:
        runtime.close()


# ------------------------------------------------------------ no-record commit


def _count_configuration_reads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record every declaration and root fact read a commit point makes."""
    calls: list[str] = []
    columns = driver_module._columns
    facts = driver_module._mode_facts

    def counted_columns(*args: Any, **kwargs: Any) -> Any:
        calls.append("columns")
        return columns(*args, **kwargs)

    def counted_facts(*args: Any, **kwargs: Any) -> Any:
        calls.append("facts")
        return facts(*args, **kwargs)

    monkeypatch.setattr(driver_module, "_columns", counted_columns)
    monkeypatch.setattr(driver_module, "_mode_facts", counted_facts)
    return calls


def test_a_commit_point_without_records_publishes_only_the_charge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=2))
    committed: list[Any] = []
    events = Events(runtime, origin=ORIGIN_KIND_APPENDED_ROWS)
    runtime.callbacks.register(ConfigurationCommittedEvent, committed.append)
    runtime.callbacks.register(PostEvaluationRequestEvent, events)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        calls = _count_configuration_reads(monkeypatch)
        before = (
            runtime.tree,
            runtime.optimization._declared_names,
            runtime.optimization.completion,
            runtime.optimization.refill,
        )
        published = runtime.optimization.published
        version = runtime.configuration_version
        charged = runtime.ledger.charged
        runtime.request(unevaluated_rows_request([2.0, 3.0], [0.5, -1.0]))
        runtime._commit_point()
        assert calls == []
        assert runtime.tree is before[0]
        assert runtime.optimization._declared_names is before[1]
        assert runtime.optimization.completion is before[2]
        assert runtime.optimization.refill is before[3]
        assert runtime.optimization.published is published
        assert runtime.configuration_version == version
        assert runtime.optimization.observation.fe == charged + 2
        assert len(events.events) == 1
        assert events.live == [True]
        assert committed == []
    finally:
        runtime.close()


def test_a_value_only_commit_point_publishes_a_new_tree_object() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=2))
    committed: list[Any] = []
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        runtime.callbacks.register(ConfigurationCommittedEvent, committed.append)
        before = runtime.tree
        version = runtime.configuration_version
        runtime.request(SetParameter("strategy.target", "value", 2))
        runtime._commit_point()
        assert runtime.tree is not before
        assert runtime.configuration_version == version
        assert committed == []
        target = root_strategy(runtime, ScriptedStrategy).target
        assert isinstance(target, WriteRecordingComponent)
        assert target.value == 2
    finally:
        runtime.close()


def test_a_same_value_place_record_does_not_stop_the_row_evaluation() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=2))
    committed: list[Any] = []
    runtime.callbacks.register(ConfigurationCommittedEvent, committed.append)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        target = root_strategy(runtime, ScriptedStrategy).target
        charged = runtime.ledger.charged
        runtime.request(ReplaceComponent("strategy.target", target))
        runtime.request(unevaluated_rows_request([2.0, 3.0]))
        runtime._commit_point()
        assert runtime.ledger.charged == charged + 1
        assert committed == []
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        _archive_has(runtime, [2.0, 3.0])
    finally:
        runtime.close()


def test_a_same_value_parameter_record_does_not_stop_the_row_evaluation() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=2))
    committed: list[Any] = []
    runtime.callbacks.register(ConfigurationCommittedEvent, committed.append)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        charged = runtime.ledger.charged
        runtime.request(SetParameter("strategy.target", "value", 0))
        runtime.request(unevaluated_rows_request([2.0, 3.0]))
        runtime._commit_point()
        assert runtime.ledger.charged == charged + 1
        assert committed == []
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        _archive_has(runtime, [2.0, 3.0])
    finally:
        runtime.close()


# ------------------------------------------------------- held back and ordered


def _in_flight_runtime() -> Any:
    """Return a run whose next trial retries a step that failed while proposing."""
    runtime = scripted_runtime(ScriptedStrategy(n=2))
    assert settle_runtime(runtime) is StepStatus.ADVANCED
    root_strategy(runtime, ScriptedStrategy).fail_on_call[2] = RuntimeError(
        "the proposal failed"
    )
    with pytest.raises(RuntimeError):
        runtime.step()
    assert runtime.optimization._memory[1].proposed
    return runtime


def test_rows_wait_for_a_retry_of_a_failed_proposal() -> None:
    runtime = _in_flight_runtime()
    rows = [[2.0, 3.0], [0.5, -1.0]]
    evaluated = _AppendEvaluatedRows(
        dense_genomes([1.0, 1.0]), np.array([[-5.0]]), target="population"
    )
    try:
        runtime.request(unevaluated_rows_request(*rows, target="population"))
        runtime.request(evaluated)
        runtime._commit_point()
        assert [type(entry).__name__ for entry in runtime._rows] == [
            "_AppendUnevaluatedRows",
            "_AppendEvaluatedRows",
        ]
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        assert rows[0] not in x_row_values(runtime.optimization.published.population)
        assert [1.0, 1.0] not in x_row_values(runtime.optimization.published.population)
        assert isinstance(runtime._rows[0], _AppendUnevaluatedRows)
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        population = x_row_values(runtime.optimization.published.population)
        assert rows[0] in population
        assert [1.0, 1.0] in population
        assert population.index(rows[0]) < population.index([1.0, 1.0])
        assert runtime._rows == []
    finally:
        runtime.close()


def test_a_retry_that_takes_no_rows_waits_for_the_next_commit_point() -> None:
    runtime = _in_flight_runtime()
    rows = [[2.0, 3.0]]
    try:
        runtime.request(unevaluated_rows_request(*rows, target="population"))
        runtime._commit_point()
        assert isinstance(runtime._rows[0], _AppendUnevaluatedRows)
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        assert rows[0] not in x_row_values(runtime.optimization.published.population)
        assert isinstance(runtime._rows[0], _AppendUnevaluatedRows)
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        assert rows[0] in x_row_values(runtime.optimization.published.population)
        assert (
            _ids(runtime.optimization.published.population).count(
                _ids(runtime.optimization.published.population)[
                    x_row_values(runtime.optimization.published.population).index(
                        rows[0]
                    )
                ]
            )
            == 1
        )
    finally:
        runtime.close()


def _refill_with_published_flow() -> Any:
    from _support.driven_runtimes import polling_runtime as _refill_make
    from _support.polling_evaluators import PollEvaluator
    from _support.strategy_nodes import RefillingStrategy as RefillNode

    runtime = _refill_make(RefillNode(n=2), PollEvaluator(delay=1), max_pending=4)
    for _ in range(8):
        if (
            runtime.optimization._outstanding(None)
            and runtime.optimization.open_step is None
        ):
            return runtime
        runtime.step()
    runtime.close()
    raise AssertionError("the run never left a published plan outstanding")


def test_rows_wait_while_a_published_flow_evaluation_is_outstanding() -> None:
    runtime = _refill_with_published_flow()
    rows = [[2.0, 3.0], [0.5, -1.0]]
    evaluated = _AppendEvaluatedRows(
        dense_genomes([1.0, 1.0]), np.array([[-5.0]]), target="population"
    )
    try:
        assert runtime.optimization._outstanding(None)
        assert runtime.ledger.outstanding()
        runtime.request(unevaluated_rows_request(*rows, target="population"))
        runtime.request(evaluated)
        runtime._commit_point()
        assert [type(entry).__name__ for entry in runtime._rows] == [
            "_AppendUnevaluatedRows",
            "_AppendEvaluatedRows",
        ]
        runtime.step()
        assert rows[0] not in x_row_values(runtime.optimization.published.population)
        assert [1.0, 1.0] not in x_row_values(runtime.optimization.published.population)
        assert [type(entry).__name__ for entry in runtime._rows] == [
            "_AppendUnevaluatedRows",
            "_AppendEvaluatedRows",
        ]
    finally:
        runtime.close()


# ---------------------------------------------------------------------- range


class RequestsFromSubmit(ScriptedEvaluator):
    """Add one request from inside the submit of a row request."""

    def __init__(self, make: Any) -> None:
        super().__init__()
        self.make = make
        self.runtime: Any = None
        self.made = False

    def submit(self, request: EvaluationRequest, problem: Any) -> Any:
        if not self.made and request.metadata.get(ORIGIN_KIND_METADATA) == (
            ORIGIN_KIND_APPENDED_ROWS
        ):
            self.made = True
            self.runtime.request(self.make())
        return super().submit(request, problem)


class RequestsFromCollect(RequestsFromSubmit):
    """Add one request from inside the collect of a row request."""

    def collect(self, handle: Any, *, wait: bool = True) -> Any:
        request, _problem = handle.backend_token
        if not self.made and request.metadata.get(ORIGIN_KIND_METADATA) == (
            ORIGIN_KIND_APPENDED_ROWS
        ):
            self.made = True
            self.runtime.request(self.make())
        return super().collect(handle, wait=wait)

    def submit(self, request: EvaluationRequest, problem: Any) -> Any:
        return ScriptedEvaluator.submit(self, request, problem)


@pytest.mark.parametrize("source", [RequestsFromSubmit, RequestsFromCollect])
def test_a_request_made_while_the_rows_are_evaluated_waits(source: Any) -> None:
    evaluator = source(lambda: unevaluated_rows_request([3.0, 3.0]))
    runtime = scripted_runtime(ScriptedStrategy(n=2), evaluator)
    evaluator.runtime = runtime
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        runtime.request(unevaluated_rows_request([2.0, 3.0]))
        runtime._commit_point()
        assert [type(entry).__name__ for entry in runtime._rows] == [
            "_AppendEvaluatedRows",
            "_AppendUnevaluatedRows",
        ]
        assert [3.0, 3.0] not in x_row_values(runtime.optimization.published.archive)
        runtime._commit_point()
        assert all(isinstance(entry, _AppendEvaluatedRows) for entry in runtime._rows)
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        _archive_has(runtime, [3.0, 3.0], [2.0, 3.0])
    finally:
        runtime.close()


@pytest.mark.parametrize("source", [RequestsFromSubmit, RequestsFromCollect])
def test_an_evaluated_request_made_while_the_rows_are_evaluated_joins_the_trial(
    source: Any,
) -> None:
    evaluator = source(
        lambda: _AppendEvaluatedRows(dense_genomes([1.0, 1.0]), np.array([[-5.0]]))
    )
    runtime = scripted_runtime(ScriptedStrategy(n=2), evaluator)
    evaluator.runtime = runtime
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        runtime.request(unevaluated_rows_request([2.0, 3.0]))
        runtime._commit_point()
        assert len(runtime._rows) == 2
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        _archive_has(runtime, [1.0, 1.0], [2.0, 3.0])
    finally:
        runtime.close()


def test_refused_failed_and_successful_requests_then_the_plan_finishes() -> None:
    evaluator = ScriptedEvaluator()
    runtime = scripted_runtime(
        ScriptedStrategy(n=2), evaluator, hard_max_fe=6, on_failure="skip"
    )
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED

        def refuse_two(request: EvaluationRequest) -> bool:
            return (
                request.metadata.get(ORIGIN_KIND_METADATA) == ORIGIN_KIND_APPENDED_ROWS
                and len(request.candidate_ids) == 2
            )

        original = evaluator.submit

        def submit(request: EvaluationRequest, problem: Any) -> Any:
            if refuse_two(request):
                raise ValueError("the backend refused the rows")
            return original(request, problem)

        evaluator.submit = submit  # type: ignore[method-assign]
        runtime.request(
            unevaluated_rows_request(*[[float(index), 1.0] for index in range(5)])
        )
        runtime.request(unevaluated_rows_request([1.0, 2.0], [2.0, 1.0]))
        runtime.request(unevaluated_rows_request([4.0, 4.0]))
        with pytest.warns(RuntimeWarning) as recorded:
            runtime._commit_point()
        messages = [str(item.message) for item in recorded]
        assert any("needs more than the remaining" in text for text in messages)
        assert any("2 of 2 rows" in text for text in messages)
        assert [type(entry).__name__ for entry in runtime._rows] == [
            "_AppendEvaluatedRows"
        ]
        assert runtime.ledger.charged == 2 + 2 + 1
        assert settle_runtime(runtime) is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "hard_max_fe"
        _archive_has(runtime, [4.0, 4.0])
        assert runtime.optimization.observation.fe == runtime.ledger.charged
        assert [1.0, 2.0] not in x_row_values(runtime.optimization.published.archive)
    finally:
        runtime.close()


def test_a_request_made_before_the_first_step_is_evaluated_at_step_zero() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=1))
    try:
        runtime.request(unevaluated_rows_request([2.0, 3.0], target="population"))
        assert runtime.step() is StepStatus.ADVANCED
        assert [2.0, 3.0] in x_row_values(runtime.optimization.published.population)
        assert runtime.ledger.charged == 2
    finally:
        runtime.close()


# --------------------------------------------------------------------- budget


def test_a_request_over_budget_is_dropped_then_the_plan_finishes() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=2), hard_max_fe=4)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        allocated = runtime.allocator.next_value
        submitted = len(runtime.evaluator.submitted)
        charged = runtime.ledger.charged
        archive_ids = _ids(runtime.optimization.published.archive)
        runtime.request(unevaluated_rows_request([1.0, 1.0], [2.0, 2.0], [3.0, 3.0]))
        with pytest.warns(RuntimeWarning, match="needs more than the remaining"):
            runtime._commit_point()
        assert len(runtime.evaluator.submitted) == submitted
        assert runtime.ledger.charged == charged
        assert runtime._rows == []
        assert runtime.allocator.next_value == allocated
        assert _ids(runtime.optimization.published.archive) == archive_ids
        runtime.request(unevaluated_rows_request([3.0, 3.0]))
        assert settle_runtime(runtime) is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "hard_max_fe"
        _archive_has(runtime, [3.0, 3.0])
    finally:
        runtime.close()


def test_a_request_that_spends_the_remaining_budget_takes_the_rows_and_finishes() -> (
    None
):
    runtime = scripted_runtime(ScriptedStrategy(n=2), hard_max_fe=4)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        runtime.request(unevaluated_rows_request([1.0, 1.0], [2.0, 2.0]))
        assert runtime.step() is StepStatus.FINISHED
        assert runtime.optimization.finish_reason == "hard_max_fe"
        assert runtime.optimization.observation.finish_reason == "hard_max_fe"
        assert runtime.optimization.observation.step == 1
        assert x_row_values(runtime.optimization.published.archive)[-2:] == [
            [1.0, 1.0],
            [2.0, 2.0],
        ]
        assert runtime.optimization.observation.fe == runtime.ledger.charged == 4
    finally:
        runtime.close()


def test_rows_evaluated_as_the_run_terminates_are_taken() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=2), termination=lambda state: True)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        runtime.request(unevaluated_rows_request([1.0, 1.0]))
        assert runtime.step() is StepStatus.FINISHED
        observation = runtime.optimization.observation
        assert observation.finish_reason == "termination"
        assert observation.fe == 3
        assert x_row_values(observation.archive)[-1:] == [[1.0, 1.0]]
    finally:
        runtime.close()


def test_a_retry_that_ends_the_run_takes_the_rows_requested_after_the_failure() -> None:
    class FailsThenProposesNothing(ScriptedStrategy):
        def _propose(self, population, limit):
            if self.progress.step == 0:
                return super()._propose(population, limit)
            self.attempts.append(self.progress.step)
            if self.attempts.count(1) == 1:
                raise RuntimeError("first attempt")
            return Proposal(candidates=population.empty_like())

        reads = (
            "progress.step",
            "progress.fe",
            "progress.gen",
            "progress.decision_count",
        )

    runtime = scripted_runtime(FailsThenProposesNothing(n=2))
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        with pytest.raises(RuntimeError, match="first attempt"):
            runtime.step()
        runtime.request(
            _AppendEvaluatedRows(
                dense_genomes([1.0, 1.0]), [[-999.0]], target="population"
            )
        )
        assert runtime.step() is StepStatus.FINISHED
        finished = runtime.optimization.observation
        assert finished.finish_reason == "empty_proposal"
        assert x_row_values(finished.archive).count([1.0, 1.0]) == 1
        assert x_row_values(finished.population).count([1.0, 1.0]) == 1
    finally:
        runtime.close()


def test_a_dropped_request_does_not_repeat_the_rows_behind_it() -> None:
    evaluator = RequestsFromSubmit(lambda: unevaluated_rows_request([3.0, 3.0]))
    runtime = scripted_runtime(ScriptedStrategy(n=2), evaluator, hard_max_fe=6)
    evaluator.runtime = runtime
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        runtime.request(
            unevaluated_rows_request(*([float(i), 1.0] for i in range(1, 6)))
        )
        runtime.request(unevaluated_rows_request([1.0, 2.0]))
        with pytest.warns(RuntimeWarning, match="needs more than the remaining"):
            runtime._commit_point()
        assert [type(entry).__name__ for entry in runtime._rows] == [
            "_AppendEvaluatedRows",
            "_AppendUnevaluatedRows",
        ]
    finally:
        runtime.close()


def test_a_ledger_retry_charges_each_attempt() -> None:
    class FailsFirstAttempt(ScriptedEvaluator):
        def collect(self, handle: Any, *, wait: bool = True) -> Any:
            request, _problem = handle.backend_token
            if (
                request.metadata.get(ORIGIN_KIND_METADATA) == ORIGIN_KIND_APPENDED_ROWS
                and int(request.metadata.get("attempt", 0)) == 0
            ):
                self.script.setdefault(int(request.request_id), [("fail", 0)])
            return super().collect(handle, wait=wait)

    runtime = scripted_runtime(
        ScriptedStrategy(n=2), FailsFirstAttempt(), retry_limit=1
    )
    rows = [[2.0, 3.0], [0.5, -1.0]]
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        charged = runtime.ledger.charged
        runtime.request(unevaluated_rows_request(*rows))
        runtime._commit_point()
        assert runtime.ledger.charged == charged + 4
        assert not runtime.fatal
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        _archive_has(runtime, *rows)
    finally:
        runtime.close()


# ------------------------------------------------------- failing before issue


def _fail_before_issue(
    monkeypatch: pytest.MonkeyPatch, runtime: Any, error: BaseException, where: str
) -> None:
    """Make one preparation step of the row request fail before the issue."""
    if where == "allocate":
        monkeypatch.setattr(runtime.allocator, "allocate", lambda rows: _raise(error))
        return
    population_type = type(runtime.optimization.published.population)
    original = population_type.empty_like

    def failing(self: Any, capacity: Any = None) -> Any:
        if capacity == 2:
            raise error
        return original(self, capacity)

    monkeypatch.setattr(population_type, "empty_like", failing)


def _raise(error: BaseException) -> Any:
    raise error


@pytest.mark.parametrize("error", [KeyboardInterrupt("stopped"), ValueError("no")])
def test_a_failure_between_the_hold_and_the_issue_releases_the_hold(
    error: BaseException, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=2))
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        charged = runtime.ledger.charged
        allocated = runtime.allocator.next_value
        _fail_before_issue(monkeypatch, runtime, error, "allocate")
        runtime.request(unevaluated_rows_request([2.0, 3.0], [0.5, -1.0]))
        with pytest.raises(type(error)) as raised:
            runtime.step()
        assert raised.value is error
        assert runtime.ledger.charged == charged
        assert runtime.ledger.holds == ()
        assert runtime.ledger.outstanding() == 0
        assert not runtime.fatal
        assert runtime.allocator.next_value == allocated
        assert isinstance(runtime._rows[0], _AppendUnevaluatedRows)
    finally:
        runtime.close()


def test_a_population_failure_between_the_hold_and_the_issue_releases_the_hold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    error = RuntimeError("the standalone population could not be built")
    runtime = scripted_runtime(ScriptedStrategy(n=2))
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        charged = runtime.ledger.charged
        allocated = runtime.allocator.next_value
        _fail_before_issue(monkeypatch, runtime, error, "population")
        runtime.request(unevaluated_rows_request([2.0, 3.0], [0.5, -1.0]))
        with pytest.raises(RuntimeError) as raised:
            runtime.step()
        assert raised.value is error
        assert runtime.ledger.charged == charged
        assert runtime.ledger.holds == ()
        assert runtime.ledger.outstanding() == 0
        assert not runtime.fatal
        assert runtime.allocator.next_value == allocated + 2
        assert isinstance(runtime._rows[0], _AppendUnevaluatedRows)
    finally:
        runtime.close()


def test_a_failure_inside_the_issue_stops_the_run_after_the_change() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=2))
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        charged = runtime.ledger.charged
        runtime.ledger.max_reserved_cost = 0.1
        runtime.request(unevaluated_rows_request([2.0, 3.0]))
        with pytest.raises(EvaluationProtocolError):
            runtime.step()
        assert runtime.fatal
        assert runtime.ledger.charged == charged
        assert runtime.ledger.holds == ()
        assert runtime.ledger.outstanding() == 0
        assert [2.0, 3.0] not in x_row_values(runtime.optimization.published.archive)
        with pytest.raises(EvaluationFatalError):
            runtime.step()
    finally:
        runtime.close()


def test_a_failure_before_the_issue_after_a_transition_goes_through_the_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    error = RuntimeError("stopped before the row issue")
    runtime = scripted_runtime(ScriptedStrategy(n=2), on_rejection="stop")
    committed: list[Any] = []
    runtime.callbacks.register(ConfigurationCommittedEvent, committed.append)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        ids = _predicted(runtime)
        version = runtime.configuration_version
        transition = Asker(ids)
        runtime.request(ReplaceComponent("strategy.target", ScoreColumns(), transition))
        runtime.request(unevaluated_rows_request([2.0, 3.0]))
        _fail_before_issue(monkeypatch, runtime, error, "allocate")
        with pytest.raises(RuntimeError) as raised:
            runtime._commit_point()
        assert raised.value is error
        assert transition.outcomes[0].candidate_ids.tolist() == ids.tolist()
        assert set(ids.tolist()) <= _true_archive_ids(runtime) | set(
            _ids(runtime.optimization.published.archive)
        )
        assert [2.0, 3.0] not in x_row_values(runtime.optimization.published.archive)
        assert runtime.configuration_version == version
        assert committed == []
        assert runtime.optimization.observation.fe == runtime.ledger.charged
        assert runtime.ledger.holds == ()
        assert runtime.fatal
    finally:
        runtime.close()


# ------------------------------------------------------- failing while polling


@pytest.mark.parametrize("name", ["collect", "acknowledge"])
def test_a_poll_failure_during_the_row_evaluation_stops_the_run(name: str) -> None:
    evaluator = PollFails(name)
    runtime = scripted_runtime(ScriptedStrategy(n=2), evaluator)
    error = ValueError(f"the {name} failed")
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        charged = runtime.ledger.charged
        runtime.request(unevaluated_rows_request([2.0, 3.0], [0.5, -1.0]))
        evaluator.error = error
        with pytest.raises(ValueError) as raised:
            runtime.step()
        assert raised.value is error
        assert runtime.fatal
        assert (
            runtime.optimization.observation.fe == runtime.ledger.charged == charged + 2
        )
        assert runtime.ledger.holds == ()
        assert [2.0, 3.0] not in x_row_values(runtime.optimization.published.archive)
    finally:
        runtime.close()


def test_an_interrupt_while_evaluating_rows_publishes_the_charge() -> None:
    evaluator = InterruptsRowsCollect()
    runtime = scripted_runtime(ScriptedStrategy(n=2), evaluator)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        before = runtime.optimization.published
        charged = runtime.ledger.charged
        runtime.request(unevaluated_rows_request([2.0, 3.0], [0.5, -1.0]))
        with pytest.raises(KeyboardInterrupt) as raised:
            runtime.step()
        assert raised.value is evaluator.interrupt
        assert runtime.fatal
        assert (
            runtime.optimization.observation.fe == runtime.ledger.charged == charged + 2
        )
        assert runtime.optimization.published is before
        assert runtime.ledger.holds == ()
        assert runtime.ledger.outstanding() == 0
        assert isinstance(runtime._rows[0], _AppendUnevaluatedRows)
        with pytest.raises(EvaluationFatalError):
            runtime.step()
    finally:
        runtime.close()


def test_an_interrupt_after_a_transition_publishes_the_transition_values() -> None:
    evaluator = InterruptsRowsCollect()
    runtime = scripted_runtime(ScriptedStrategy(n=2), evaluator, on_rejection="stop")
    events = Events(runtime, origin=ORIGIN_KIND_TRANSITION)
    runtime.callbacks.register(PostEvaluationRequestEvent, events)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        ids = _predicted(runtime)
        version = runtime.configuration_version
        transition = Asker(ids)
        runtime.request(ReplaceComponent("strategy.target", ScoreColumns(), transition))
        runtime.request(unevaluated_rows_request([2.0, 3.0], target="population"))
        with pytest.raises(KeyboardInterrupt) as raised:
            runtime._commit_point()
        assert raised.value is evaluator.interrupt
        assert transition.outcomes[0].candidate_ids.tolist() == ids.tolist()
        assert set(ids.tolist()) <= _true_ids(runtime)
        assert [2.0, 3.0] not in x_row_values(runtime.optimization.published.population)
        assert [2.0, 3.0] not in x_row_values(runtime.optimization.published.archive)
        assert runtime.configuration_version == version
        assert runtime.optimization.observation.fe == runtime.ledger.charged
        assert runtime.ledger.holds == ()
        assert len(events.events) == 1
        assert runtime.fatal
    finally:
        runtime.close()


def test_a_declaration_failure_after_the_rows_keeps_their_rows_out() -> None:
    runtime = scripted_runtime(
        ScriptedStrategy(n=2, target=ScoreColumns()), on_rejection="stop"
    )
    committed: list[Any] = []
    runtime.callbacks.register(ConfigurationCommittedEvent, committed.append)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        ids = _predicted(runtime)
        version = runtime.configuration_version
        transition = Asker(ids)
        runtime.request(
            ReplaceComponent("strategy.target", IntegerScoreColumns(), transition)
        )
        runtime.request(unevaluated_rows_request([2.0, 3.0], target="population"))
        with pytest.raises(ReplacementRejectedError) as raised:
            runtime._commit_point()
        assert raised.value.recoverable is False
        assert transition.outcomes[0].candidate_ids.tolist() == ids.tolist()
        assert set(ids.tolist()) <= _true_ids(runtime)
        assert [2.0, 3.0] not in x_row_values(runtime.optimization.published.population)
        assert [2.0, 3.0] not in x_row_values(runtime.optimization.published.archive)
        assert runtime.configuration_version == version
        assert committed == []
        assert runtime.optimization.observation.fe == runtime.ledger.charged
        assert runtime.ledger.holds == ()
        assert runtime.fatal
        chain: list[BaseException] = []
        current: BaseException | None = raised.value
        while current is not None and len(chain) < 10:
            chain.append(current)
            current = current.__cause__ or current.__context__
        assert not any(isinstance(item, EvaluationProtocolError) for item in chain)
    finally:
        runtime.close()


def test_a_broken_ledger_calls_no_ledger_api_in_the_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=2), MalformedRows())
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
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        runtime.request(unevaluated_rows_request([2.0, 3.0]))
        with pytest.raises(EvaluationProtocolError):
            runtime.step()
        assert runtime.ledger.fatal
        assert runtime.fatal
        assert calls == []
        assert runtime.optimization.observation.fe == runtime.ledger.charged
        assert [2.0, 3.0] not in x_row_values(runtime.optimization.published.archive)
    finally:
        runtime.close()


# -------------------------------------------------------- transitions and rows


class Reverse(ScriptedEvaluator):
    """Delay the first physical transition request so the second completes first."""

    def __init__(self) -> None:
        super().__init__()
        self.delayed = False

    def submit(self, request: EvaluationRequest, problem: Any) -> Any:
        if (
            request.metadata.get(ORIGIN_KIND_METADATA) == ORIGIN_KIND_TRANSITION
            and not self.delayed
        ):
            self.delayed = True
            self.delays[int(request.request_id)] = 1
        return super().submit(request, problem)


def test_a_transition_request_reports_the_runtime_origin() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=2))
    events = Events(runtime, origin=ORIGIN_KIND_TRANSITION)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        runtime.callbacks.register(PostEvaluationRequestEvent, events)
        ids = _predicted(runtime)
        transition = Asker(
            ids, metadata={ORIGIN_KIND_METADATA: ORIGIN_KIND_APPENDED_ROWS}
        )
        runtime.request(ReplaceComponent("strategy.target", ScoreColumns(), transition))
        runtime._commit_point()
        assert transition.outcomes[0].candidate_ids.tolist() == ids.tolist()
        assert [event.origin_kind for event in events.events] == [
            ORIGIN_KIND_TRANSITION
        ]
        submitted = runtime.evaluator.submitted[-1]
        assert submitted.metadata.get(ORIGIN_KIND_METADATA) == ORIGIN_KIND_TRANSITION
        assert submitted.candidate_ids.tolist() == ids.tolist()
    finally:
        runtime.close()


def test_a_transition_and_rows_publish_once_and_report_in_issue_order() -> None:
    evaluator = Reverse()
    runtime = scripted_runtime(
        ScriptedStrategy(n=6), evaluator, max_pending=6, max_reserved_fe=3
    )
    events = Events(runtime)
    committed: list[Any] = []
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        runtime.callbacks.register(PostEvaluationRequestEvent, events)
        runtime.callbacks.register(ConfigurationCommittedEvent, committed.append)
        ids = _predicted(runtime)
        version = runtime.configuration_version
        transition = Asker(ids)
        runtime.request(ReplaceComponent("strategy.target", ScoreColumns(), transition))
        rows = [[2.0, 3.0], [0.5, -1.0]]
        runtime.request(unevaluated_rows_request(*rows, target="population"))
        runtime._commit_point()
        assert [event.origin_kind for event in events.events] == [
            ORIGIN_KIND_TRANSITION,
            ORIGIN_KIND_TRANSITION,
            ORIGIN_KIND_APPENDED_ROWS,
        ]
        assert (
            np.concatenate(
                [event.candidate_ids for event in events.events[:2]]
            ).tolist()
            == ids.tolist()
        )
        assert len(events.events[2].candidate_ids) == len(rows)
        assert len(committed) == 1
        assert runtime.configuration_version == version + 1
        assert runtime.ledger.holds == ()
    finally:
        runtime.close()


# -------------------------------------------------------------- record identity


def _entry_candidates(runtime: Any, entry: Any) -> Any:
    owner = runtime.optimization.published.population.empty_like(
        capacity=len(entry.genomes)
    )
    owner._extend_internal(
        {"id": entry.candidate_ids, "genomes": entry.genomes}, preserve_ids=True
    )
    return owner


def test_a_flow_plan_does_not_adopt_the_records_of_a_row_request() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=2))
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        runtime.request(unevaluated_rows_request([2.0, 3.0], [0.5, -1.0]))
        runtime._commit_point()
        entry = runtime._rows[0]
        assert isinstance(entry, _AppendEvaluatedRows)
        owner = _entry_candidates(runtime, entry)
        plan = EvaluationPlan.of(entry.candidate_ids)
        assert (
            runtime.optimization._adoptable(
                plan, owner, runtime.optimization.step_index
            )
            == []
        )
        assert (
            runtime.optimization._adoptable(
                EvaluationPlan.of(
                    entry.candidate_ids, metadata={ORIGIN_KIND_METADATA: 2}
                ),
                owner,
                runtime.optimization.step_index,
            )
            == []
        )
    finally:
        runtime.close()


def test_a_trial_publication_reports_the_rows_once() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=2), max_pending=3)
    events = Events(runtime, origin=ORIGIN_KIND_APPENDED_ROWS)
    runtime.callbacks.register(PostEvaluationRequestEvent, events)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        rows = [[2.0, 3.0], [0.5, -1.0], [1.5, 1.5], [-2.0, 0.0]]
        runtime.request(unevaluated_rows_request(*rows))
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        assert len(events.events) == 2
        assert sum(event.size for event in events.events) == len(rows)
    finally:
        runtime.close()


def test_duplicate_genomes_follow_the_archive_policy() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=2))
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        existing = x_row_values(runtime.optimization.published.archive)[0]
        duplicate = [4.5, 4.5]
        runtime.request(unevaluated_rows_request(duplicate, duplicate, existing))
        events = Events(runtime, origin=ORIGIN_KIND_APPENDED_ROWS)
        runtime.callbacks.register(PostEvaluationRequestEvent, events)
        runtime._commit_point()
        kept = [int(value) for value in runtime._rows[0].candidate_ids]
        assert len(kept) == 3
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        values = x_row_values(runtime.optimization.published.archive)
        assert values.count(duplicate) == 1
        assert values.count(existing) == 1
        assert _ids(runtime.optimization.published.archive).count(kept[0]) == 1
        assert kept[1] not in _ids(runtime.optimization.published.archive)
    finally:
        runtime.close()


# ------------------------------------------------------------ arrivals of others


def test_rows_evaluated_with_an_orphan_arrival_keep_it_for_the_next_trial() -> None:
    from _support.runtime_control import abandon_issued_trial, replayed_arrivals

    runtime = scripted_runtime(ScriptedStrategy(n=6), max_pending=6)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        ticket, foreign = abandon_issued_trial(runtime)
        runtime.request(unevaluated_rows_request([2.0, 3.0], [0.5, -1.0]))
        runtime._commit_point()
        assert [
            arrival
            for arrival in replayed_arrivals(runtime)
            if arrival.ticket is ticket
        ]
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        assert set(foreign.tolist()) <= set(
            _ids(runtime.optimization.published.archive)
        )
        assert [2.0, 3.0] in x_row_values(runtime.optimization.published.archive)
    finally:
        runtime.close()


def test_a_failed_trial_keeps_the_orphan_for_its_retry_after_the_rows() -> None:
    from _support.runtime_control import abandon_issued_trial, replayed_arrivals

    runtime = scripted_runtime(ScriptedStrategy(n=6), max_pending=6)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        ticket, foreign = abandon_issued_trial(runtime)
        runtime.request(unevaluated_rows_request([2.0, 3.0]))
        runtime._commit_point()
        root_strategy(runtime, ScriptedStrategy).fail_apply_on[2] = RuntimeError(
            "the delivery failed"
        )
        with pytest.raises(RuntimeError):
            settle_runtime(runtime)
        assert [
            arrival
            for arrival in replayed_arrivals(runtime)
            if arrival.ticket is ticket
        ]
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        assert set(foreign.tolist()) <= set(
            _ids(runtime.optimization.published.archive)
        )
        assert [2.0, 3.0] in x_row_values(runtime.optimization.published.archive)
    finally:
        runtime.close()


def test_a_refilling_run_keeps_what_a_run_without_the_rows_keeps() -> None:
    from _support.driven_runtimes import polling_runtime as _refill_make
    from _support.polling_evaluators import PollEvaluator
    from _support.runtime_control import abandon_issued_trial
    from _support.strategy_nodes import RefillingStrategy as RefillNode

    def run(with_rows: bool) -> tuple[set[int], set[int]]:
        runtime = _refill_make(RefillNode(n=2), PollEvaluator(delay=0), max_pending=2)
        try:
            assert settle_runtime(runtime) is StepStatus.ADVANCED
            _ticket, foreign = abandon_issued_trial(runtime)
            if with_rows:
                runtime.request(unevaluated_rows_request([2.0, 3.0]))
                runtime._commit_point()
            for _ in range(3):
                runtime.step()
            return set(foreign.tolist()), set(
                _ids(runtime.optimization.published.archive)
            )
        finally:
            runtime.close()

    plain_foreign, plain_archive = run(False)
    rows_foreign, rows_archive = run(True)
    assert plain_foreign <= plain_archive
    assert rows_foreign <= rows_archive


def test_a_retry_after_the_rows_joined_uses_the_same_ids_once() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=2))
    rows = [[2.0, 3.0], [0.5, -1.0]]
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        runtime.request(unevaluated_rows_request(*rows, target="population"))
        root_strategy(runtime, ScriptedStrategy).fail_apply_on[2] = RuntimeError(
            "the delivery failed"
        )
        with pytest.raises(RuntimeError):
            runtime.step()
        entry = runtime._rows[0]
        assert isinstance(entry, _AppendEvaluatedRows)
        ids = [int(value) for value in entry.candidate_ids]
        submitted = len(runtime.evaluator.submitted)
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        population_ids = _ids(runtime.optimization.published.population)
        for candidate_id in ids:
            assert population_ids.count(candidate_id) == 1
        assert not any(
            set(request.candidate_ids.tolist()) & set(ids)
            for request in runtime.evaluator.submitted[submitted:]
        )
        assert runtime.optimization.observation.fe == runtime.ledger.charged
        assert runtime._rows == []
    finally:
        runtime.close()


def test_a_failed_root_step_restores_the_allocator_before_retry() -> None:
    runtime = scripted_runtime(ScriptedStrategy(n=2))
    node = root_strategy(runtime, ScriptedStrategy)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        node.fail_apply_on[2] = RuntimeError("apply failed")
        allocated = runtime.allocator.next_value
        with pytest.raises(RuntimeError, match="apply failed"):
            runtime.step()
        assert runtime.allocator.next_value == allocated
        assert settle_runtime(runtime) is StepStatus.ADVANCED
    finally:
        runtime.close()


@pytest.mark.parametrize("point", [None, "propose", "apply", "publication"])
def test_root_row_requests_retry_under_a_tight_budget(
    point: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    def run(fail_point: str | None) -> tuple[Any, ...]:
        evaluator = ScriptedEvaluator()
        runtime = scripted_runtime(ScriptedStrategy(n=2), evaluator, hard_max_fe=6)
        node = root_strategy(runtime, ScriptedStrategy)
        try:
            assert settle_runtime(runtime) is StepStatus.ADVANCED
            runtime.request(unevaluated_rows_request([1.0, 1.0], [2.0, 2.0]))
            if fail_point == "propose":
                node.fail_on_call[2] = RuntimeError("proposal failed")
            elif fail_point == "apply":
                node.fail_apply_on[2] = RuntimeError("application failed")
            elif fail_point == "publication":
                real = driver_module.OptimizationState
                failed = {"once": True}

                def building(**kwargs: Any) -> Any:
                    if (
                        failed["once"]
                        and kwargs.get("position") == Position.root()
                        and kwargs.get("step") == 1
                    ):
                        failed["once"] = False
                        raise RuntimeError("publication failed")
                    return real(**kwargs)

                monkeypatch.setattr(driver_module, "OptimizationState", building)
            if fail_point is not None:
                with pytest.raises(RuntimeError):
                    runtime.step()
            while runtime.step() is not StepStatus.FINISHED:
                pass
            observation = runtime.optimization.observation
            archive = runtime.optimization.published.archive
            return (
                observation.step,
                observation.gen,
                observation.fe,
                observation.finish_reason,
                _ids(archive),
                x_row_values(archive),
                runtime.ledger.charged,
                sorted(
                    (int(request.request_id), request.candidate_ids.tolist())
                    for request in evaluator.submitted
                ),
            )
        finally:
            runtime.close()

    assert run(point) == run(None)


def test_a_request_that_spends_the_budget_records_generation_and_evaluation() -> None:
    from saealib.callback import (
        GenerationEndEvent,
        GenerationStartEvent,
        PostEvaluationRequestEvent,
        RunEndEvent,
    )

    runtime = scripted_runtime(
        ScriptedStrategy(n=2),
        hard_max_fe=4,
        record=("summary", "evaluation", "decision_candidates"),
    )
    events: list[Any] = []
    request_events: list[Any] = []
    for event_type in (GenerationStartEvent, GenerationEndEvent, RunEndEvent):
        runtime.callbacks.register(
            event_type, lambda event, name=event_type.__name__: events.append(name)
        )
    runtime.callbacks.register(PostEvaluationRequestEvent, request_events.append)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        events.clear()
        request_events.clear()
        runtime.request(unevaluated_rows_request([1.0, 1.0], [2.0, 2.0]))
        assert runtime.step() is StepStatus.FINISHED
        observation = runtime.optimization.observation
        assert observation.step == 1
        assert observation.gen == 0
        assert observation.finish_reason == "hard_max_fe"
        assert events == [
            "GenerationStartEvent",
            "GenerationEndEvent",
            "RunEndEvent",
        ]
        appended = [
            event
            for event in request_events
            if event.origin_kind == ORIGIN_KIND_APPENDED_ROWS
        ]
        assert len(appended) == 1
        assert appended[0].size == 2
        history = runtime.optimization.history
        assert history is not None
        summary = history.table("summary")
        assert summary["gen"].tolist() == [0, 0]
        assert summary["fe"].tolist() == [2, 4]
        evaluation = history.table("evaluation")
        assert evaluation["origin_kind"].tolist().count(ORIGIN_KIND_APPENDED_ROWS) == 1
        decisions = history.table("decision_candidates")
        assert decisions == {}
    finally:
        runtime.close()


def test_a_request_before_the_first_step_that_spends_the_budget_takes_its_rows() -> (
    None
):
    runtime = scripted_runtime(ScriptedStrategy(n=2), hard_max_fe=2)
    try:
        runtime.request(unevaluated_rows_request([2.0, 3.0], [0.5, -1.0]))
        assert runtime.step() is StepStatus.FINISHED
        observation = runtime.optimization.observation
        assert observation.step == 0
        assert observation.gen == 0
        assert observation.finish_reason == "hard_max_fe"
        assert x_row_values(runtime.optimization.published.archive) == [
            [2.0, 3.0],
            [0.5, -1.0],
        ]
        assert observation.fe == runtime.ledger.charged == 2
    finally:
        runtime.close()

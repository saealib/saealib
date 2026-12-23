"""Cost and noise carried by ledger arrivals, and the rows a failure lists."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from _support.driven_runtimes import direct_promotion_runtime
from _support.evaluation_plans import grouped_plan
from _support.ledger_evaluators import MultiUpdateEvaluator, SilentEvaluator
from _support.ledger_helpers import (
    CandidateRows,
    RetryingAttemptEvaluator,
    checked_ledger,
    ledger_owner,
)
from _support.problems import constrained_sphere_problem
from _support.problems import optional_constraint_sphere_problem as driven_problem
from _support.runtime_control import drive_limited
from _support.scripted_evaluators import FidelityOffsetEvaluator

from saealib.evaluators import (
    EvaluationErrorInfo,
    EvaluationRequest,
    EvaluationResult,
    EvaluationStatus,
    EvaluationUpdate,
)
from saealib.exceptions import CheckpointError, ValidationError
from saealib.execution._ledger import (
    EvaluationPlan,
    PlannedEvaluation,
    _EvaluationLedger,
)
from saealib.execution.driving import StepStatus
from saealib.problem import Problem


def _values_block(
    request: EvaluationRequest,
    problem: Problem,
    ids: Any,
    status: EvaluationStatus,
    *,
    sequence: int = 0,
    cost: Any = None,
    noise: Any = None,
) -> EvaluationUpdate:
    """Return one update whose result rows carry the given measurement."""
    candidate_ids = np.asarray(ids, dtype=np.int64)
    values = candidate_ids.astype(np.float64).reshape(-1, 1)
    result = EvaluationResult(
        values,
        np.zeros((len(candidate_ids), problem.n_constraints), dtype=np.float64),
        candidate_ids=candidate_ids,
        cost=None if cost is None else np.asarray(cost, dtype=np.float64),
        noise=None if noise is None else np.asarray(noise, dtype=np.float64),
    )
    return EvaluationUpdate(
        request.request_id, status, candidate_ids, result, None, sequence
    )


def _no_values_block(
    request: EvaluationRequest,
    ids: Any,
    status: EvaluationStatus,
    *,
    sequence: int = 0,
) -> EvaluationUpdate:
    """Return one failing update that carries no result rows."""
    return EvaluationUpdate(
        request.request_id,
        status,
        np.asarray(ids, dtype=np.int64),
        None,
        EvaluationErrorInfo("Boom", "no values"),
        sequence,
    )


def test_an_arrival_carries_the_cost_and_noise_of_each_row() -> None:
    evaluator = MultiUpdateEvaluator(
        lambda request, problem: [
            _values_block(
                request,
                problem,
                [1, 2],
                EvaluationStatus.COMPLETED,
                cost=[0.5, 1.5],
                noise=[[0.25], [0.75]],
            )
        ]
    )
    ledger = checked_ledger(evaluator)
    ledger.issue(
        grouped_plan([1, 2]), CandidateRows([1, 2]), owner=ledger_owner(), step=0
    )

    arrival = ledger.poll()[0]

    assert arrival.candidate_ids.tolist() == [1, 2]
    assert arrival.size == 2
    assert arrival.cost.dtype == np.float64
    assert arrival.cost.shape == (2,)
    assert arrival.cost.tolist() == [0.5, 1.5]
    assert arrival.noise.dtype == np.float64
    assert arrival.noise.shape == (2, 1)
    assert arrival.noise.tolist() == [[0.25], [0.75]]
    assert not arrival.cost.flags.writeable
    assert not arrival.noise.flags.writeable


def test_an_evaluator_that_returns_no_measurement_fills_the_columns_with_nan() -> None:
    evaluator = MultiUpdateEvaluator(
        lambda request, problem: [
            _values_block(request, problem, [1, 2], EvaluationStatus.COMPLETED)
        ]
    )
    ledger = checked_ledger(evaluator)
    ledger.issue(
        grouped_plan([1, 2]), CandidateRows([1, 2]), owner=ledger_owner(), step=0
    )

    arrival = ledger.poll()[0]

    assert arrival.size == 2
    assert arrival.cost.shape == (2,)
    assert np.isnan(arrival.cost).all()
    assert arrival.noise.shape == (2, 1)
    assert np.isnan(arrival.noise).all()


def test_each_block_of_a_partial_request_carries_the_measurement_of_its_rows() -> None:
    def build(request: EvaluationRequest, problem: Problem) -> list[EvaluationUpdate]:
        return [
            _values_block(
                request,
                problem,
                [1],
                EvaluationStatus.PARTIAL,
                cost=[0.25],
                noise=[[0.5]],
            ),
            _values_block(
                request,
                problem,
                [2, 3],
                EvaluationStatus.COMPLETED,
                sequence=1,
                cost=[1.25, 2.25],
                noise=[[1.5], [2.5]],
            ),
        ]

    ledger = checked_ledger(MultiUpdateEvaluator(build))
    ledger.issue(
        grouped_plan([1, 2, 3]), CandidateRows([1, 2, 3]), owner=ledger_owner(), step=0
    )

    partial, completed = ledger.poll()

    assert partial.candidate_ids.tolist() == [1]
    assert (partial.size, partial.final) == (1, False)
    assert partial.cost.tolist() == [0.25]
    assert partial.noise.tolist() == [[0.5]]
    assert completed.candidate_ids.tolist() == [2, 3]
    assert (completed.size, completed.final) == (2, True)
    assert completed.cost.tolist() == [1.25, 2.25]
    assert completed.noise.tolist() == [[1.5], [2.5]]


def test_a_failed_block_lists_each_requested_candidate_once() -> None:
    evaluator = MultiUpdateEvaluator(
        lambda request, problem: [
            _no_values_block(request, [1, 2], EvaluationStatus.FAILED)
        ]
    )
    ledger = checked_ledger(evaluator)
    ledger.issue(
        grouped_plan([1, 2]), CandidateRows([1, 2]), owner=ledger_owner(), step=0
    )

    arrival = ledger.poll()[0]

    assert arrival.block_status is EvaluationStatus.FAILED
    assert arrival.candidate_ids.tolist() == [1, 2]
    assert arrival.valid == (False, False)
    assert arrival.size == 0
    assert np.isnan(arrival.cost).all()
    assert arrival.noise.shape == (2, 1)
    assert np.isnan(arrival.noise).all()


def test_a_failed_block_after_a_partial_block_lists_the_unfinished_rows_once() -> None:
    def build(request: EvaluationRequest, problem: Problem) -> list[EvaluationUpdate]:
        return [
            _values_block(
                request,
                problem,
                [1],
                EvaluationStatus.PARTIAL,
                cost=[0.25],
                noise=[[0.5]],
            ),
            _no_values_block(request, [2, 3], EvaluationStatus.FAILED, sequence=1),
        ]

    ledger = checked_ledger(MultiUpdateEvaluator(build))
    ledger.issue(
        grouped_plan([1, 2, 3]), CandidateRows([1, 2, 3]), owner=ledger_owner(), step=0
    )

    partial, failed = ledger.poll()

    assert partial.candidate_ids.tolist() == [1]
    assert partial.cost.tolist() == [0.25]
    assert partial.noise.tolist() == [[0.5]]
    assert failed.candidate_ids.tolist() == [2, 3]
    assert failed.size == 0
    assert np.isnan(failed.cost).all()
    assert np.isnan(failed.noise).all()


def test_a_retry_carries_the_measurement_of_the_rows_it_confirms() -> None:
    class _MeasuredAttemptScript(RetryingAttemptEvaluator):
        def _result(
            self, request: EvaluationRequest, ids: np.ndarray, problem: Problem
        ) -> EvaluationResult:
            result = super()._result(request, ids, problem)
            count = len(ids)
            return EvaluationResult(
                result.f,
                result.g,
                candidate_ids=result.candidate_ids,
                cost=np.linspace(0.5, 1.5, count),
                noise=np.asarray(ids, dtype=np.float64).reshape(-1, problem.n_obj),
            )

    evaluator = _MeasuredAttemptScript()
    ledger = checked_ledger(evaluator, retry_limit=1)
    ledger.issue(
        grouped_plan([1, 2]), CandidateRows([1, 2]), owner=ledger_owner(), step=0
    )
    evaluator.available = 10

    attempted, confirmed = ledger.poll()

    assert attempted.candidate_ids.tolist() == [1, 2]
    assert attempted.size == 0
    assert np.isnan(attempted.cost).all()
    assert confirmed.candidate_ids.tolist() == [1, 2]
    assert (confirmed.size, confirmed.final) == (2, True)
    assert confirmed.cost.tolist() == [0.5, 1.5]
    assert confirmed.noise.tolist() == [[1.0], [2.0]]


def test_a_cancelled_request_reports_nan_cost_and_noise() -> None:
    ledger = checked_ledger(SilentEvaluator())
    ticket = ledger.issue(
        grouped_plan([1, 2]), CandidateRows([1, 2]), owner=ledger_owner(), step=0
    )

    ledger.cancel(ticket)
    arrival = ledger.poll()[-1]

    assert arrival.block_status is EvaluationStatus.CANCELLED
    assert arrival.candidate_ids.tolist() == [1, 2]
    assert arrival.size == 0
    assert arrival.cost.shape == (2,)
    assert np.isnan(arrival.cost).all()
    assert arrival.noise.shape == (2, 1)
    assert np.isnan(arrival.noise).all()


def test_a_restored_arrival_keeps_the_cost_and_noise_of_its_rows() -> None:
    evaluator = MultiUpdateEvaluator(
        lambda request, problem: [
            _values_block(
                request,
                problem,
                [1, 2],
                EvaluationStatus.COMPLETED,
                cost=[0.5, 1.5],
                noise=[[0.25], [0.75]],
            )
        ]
    )
    ledger = checked_ledger(evaluator)
    ledger.issue(
        grouped_plan([1, 2]), CandidateRows([1, 2]), owner=ledger_owner(), step=0
    )
    original = [ledger.poll()[0]]

    state = ledger.export_state()
    restored_ledger = _EvaluationLedger.from_state(
        state, SilentEvaluator(), {("", 0): constrained_sphere_problem()}
    )

    restored = restored_ledger.rewind()
    assert len(restored) == len(original)
    for kept, rebuilt in zip(original, restored, strict=True):
        assert rebuilt.candidate_ids.tolist() == kept.candidate_ids.tolist()
        np.testing.assert_array_equal(rebuilt.cost, kept.cost)
        np.testing.assert_array_equal(rebuilt.noise, kept.noise)
    assert restored[0].cost.tolist() == [0.5, 1.5]
    assert restored[0].noise.tolist() == [[0.25], [0.75]]


@pytest.mark.parametrize("channel", ["cost", "noise"])
def test_a_state_without_a_measurement_channel_is_refused(channel: str) -> None:
    evaluator = MultiUpdateEvaluator(
        lambda request, problem: [
            _values_block(request, problem, [1, 2], EvaluationStatus.COMPLETED)
        ]
    )
    ledger = checked_ledger(evaluator)
    ledger.issue(
        grouped_plan([1, 2]), CandidateRows([1, 2]), owner=ledger_owner(), step=0
    )
    ledger.poll()
    state = ledger.export_state()
    state["log"][0].pop(channel)

    with pytest.raises(CheckpointError, match=f"missing {channel}"):
        _EvaluationLedger.from_state(
            state, SilentEvaluator(), {("", 0): constrained_sphere_problem()}
        )


def test_an_arrival_refuses_a_noise_block_of_the_wrong_width() -> None:
    evaluator = MultiUpdateEvaluator(
        lambda request, problem: [
            _values_block(request, problem, [1, 2], EvaluationStatus.COMPLETED)
        ]
    )
    ledger = checked_ledger(evaluator)
    ledger.issue(
        grouped_plan([1, 2]), CandidateRows([1, 2]), owner=ledger_owner(), step=0
    )
    arrival = ledger.poll()[0]

    with pytest.raises(ValidationError, match="arrival noise must have shape"):
        replace(arrival, noise=np.zeros((2, 2)))


def test_an_arrival_refuses_a_cost_column_of_the_wrong_length() -> None:
    evaluator = MultiUpdateEvaluator(
        lambda request, problem: [
            _values_block(request, problem, [1, 2], EvaluationStatus.COMPLETED)
        ]
    )
    ledger = checked_ledger(evaluator)
    ledger.issue(
        grouped_plan([1, 2]), CandidateRows([1, 2]), owner=ledger_owner(), step=0
    )
    arrival = ledger.poll()[0]

    with pytest.raises(ValidationError, match="arrival channel lengths"):
        replace(arrival, cost=np.zeros(1))


def test_each_replicate_arrival_carries_the_measurement_of_its_own_request() -> None:
    def build(request: EvaluationRequest, problem: Problem) -> list[EvaluationUpdate]:
        offset = float(int(request.request_id))
        return [
            _values_block(
                request,
                problem,
                [1, 2],
                EvaluationStatus.COMPLETED,
                cost=[offset, offset + 1.0],
                noise=[[offset], [offset + 1.0]],
            )
        ]

    ledger = checked_ledger(MultiUpdateEvaluator(build))
    ledger.issue(
        EvaluationPlan(
            requests=(
                PlannedEvaluation(
                    candidate_ids=np.asarray([1, 2], dtype=np.int64), replicates=2
                ),
            )
        ),
        CandidateRows([1, 2]),
        owner=ledger_owner(),
        step=0,
    )

    arrivals = ledger.poll()

    assert [int(arrival.request_id) for arrival in arrivals] == [1, 2]
    assert [arrival.replicate for arrival in arrivals] == [0, 1]
    assert [arrival.cost.tolist() for arrival in arrivals] == [[1.0, 2.0], [2.0, 3.0]]
    assert [arrival.noise.tolist() for arrival in arrivals] == [
        [[1.0], [2.0]],
        [[2.0], [3.0]],
    ]


def test_a_promoted_request_reports_cost_and_noise_for_both_fidelities() -> None:
    class _MeasuredPromotionEvaluator(FidelityOffsetEvaluator):
        def __init__(self) -> None:
            super().__init__()
            self.fidelity_by_request: dict[int, float] = {}

        def _result(
            self, request: EvaluationRequest, ids: np.ndarray, problem: Problem
        ) -> EvaluationResult:
            result = super()._result(request, ids, problem)
            fidelity = float(request.metadata.get("fidelity", 0) or 0)
            self.fidelity_by_request[int(request.request_id)] = fidelity
            return EvaluationResult(
                result.f,
                result.g,
                candidate_ids=result.candidate_ids,
                cost=np.full(len(ids), fidelity + 0.5),
                noise=np.asarray(ids, dtype=np.float64).reshape(-1, problem.n_obj),
            )

    problem = driven_problem()
    evaluator = _MeasuredPromotionEvaluator()
    with direct_promotion_runtime(problem, evaluator, generations=2) as run:
        arrivals: list[Any] = []
        publish = run.ledger.publish

        def record_publish(serial: int, *, step: int) -> None:
            arrivals.extend(run.ledger.rewind())
            publish(serial, step=step)

        run.ledger.publish = record_publish  # type: ignore[method-assign]
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        arrivals.extend(run.ledger.rewind())

    fidelities = {
        evaluator.fidelity_by_request[int(arrival.request_id)] for arrival in arrivals
    }
    assert fidelities == {0.0, 1.0}
    assert [arrival.serial for arrival in arrivals] == list(range(1, len(arrivals) + 1))
    for arrival in arrivals:
        fidelity = evaluator.fidelity_by_request[int(arrival.request_id)]
        assert arrival.cost.tolist() == [fidelity + 0.5] * len(arrival.candidate_ids)
        assert arrival.noise.shape == (len(arrival.candidate_ids), problem.n_obj)
        assert arrival.noise.tolist() == (
            arrival.candidate_ids.astype(float).reshape(-1, 1).tolist()
        )

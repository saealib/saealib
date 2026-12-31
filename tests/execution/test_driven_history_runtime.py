"""End-to-end History recording on the driven runtime."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from _support.collection_helpers import collection_rows
from _support.collection_helpers import unevaluated_rows_request as _append_request
from _support.driven_runtimes import algorithm_runtime, scripted_runtime
from _support.driven_runtimes import strategy_runtime as _steady_runtime
from _support.driven_runtimes import strategy_runtime_context as _ib_runtime
from _support.evaluation_plans import FidelityPlanPlanner
from _support.problems import (
    optional_constraint_sphere_problem,
    sphere_problem_bounded_by_five,
)
from _support.recording_strategies import recording_ga
from _support.runtime_control import (
    MetadataAskingTransition,
    drive_limited,
    request_transition_replacement,
    run_steps,
    settle_runtime,
)
from _support.scripted_evaluators import HeldEvaluator, ScriptedEvaluator
from _support.state_checks import mark_predicted_rows
from _support.strategy_builders import (
    baseline_ga,
    driven_direct_strategy,
    individual_strategy,
    rbf_surrogate_manager,
)
from _support.strategy_nodes import ScriptedStrategy

import saealib.execution._driver as driver_module
from saealib import GenerationBasedStrategy, MeanPrediction, RandomInitializer
from saealib.callback import GenerationEndEvent
from saealib.evaluators import SerialEvaluator
from saealib.exceptions import ReplacementRejectedError
from saealib.execution.driving import StepStatus
from saealib.execution.transition import (
    EvaluateRequest,
    Transition,
    TransitionContext,
)
from saealib.planning import RepeatedEvaluation
from saealib.result import _result_from_observation
from saealib.strategies.direct import SteadyStateStrategy
from saealib.termination import max_gen

_ALL_CHANNELS = (
    "summary",
    "front",
    "population",
    "decision_candidates",
    "evaluation",
    "surrogate_accuracy",
)


class HistoryStrategy(ScriptedStrategy):
    """Test strategy whose proposal prediction value is None."""

    def _propose(self, population, limit):
        proposal = super()._propose(population, limit)
        return replace(proposal, predictions=None)


class RaisesAfterEvaluation(Transition):
    """Evaluate one request, then raise without returning an outcome."""

    def __init__(self, ids: Any) -> None:
        self.ids = np.asarray(ids, dtype=np.int64)
        self.outcome: Any = None

    def apply(self, tctx: TransitionContext) -> Any:
        del tctx
        self.outcome = yield EvaluateRequest(self.ids)
        raise RuntimeError("the transition refused after evaluating")


def test_direct_run_records_all_channels_and_result_history() -> None:
    problem = optional_constraint_sphere_problem()
    runtime = algorithm_runtime(
        problem,
        SerialEvaluator(),
        driven_direct_strategy(problem, n_offspring=2),
        initializer=RandomInitializer(8, 5),
        history_channels=_ALL_CHANNELS,
    )
    seen: list[int] = []
    try:
        history = runtime.optimization.history
        assert history is not None

        def on_generation(event: Any) -> None:
            summary = history.channel("summary")
            assert int(event.ctx.gen) in summary["gen"].tolist()
            seen.append(int(event.ctx.gen))

        runtime.callbacks.register(GenerationEndEvent, on_generation)
        statuses = []
        for _ in range(50):
            status = runtime.step()
            statuses.append(status)
            if status is StepStatus.FINISHED:
                break
        assert statuses[-1] is StepStatus.FINISHED
        assert seen == [1, 2]
        summary = history.channel("summary")
        assert summary["gen"].tolist() == [0, 1, 2]
        assert summary["fe"].tolist() == [8, 10, 12]
        assert len(history.blocks("front", "f")) == 3
        population_f = history.blocks("population", "f")
        population_x = history.blocks("population", "x")
        assert [block.shape for block in population_f] == [(5, 1)] * 3
        assert [block.shape for block in population_x] == [(5, 2)] * 3

        decisions = history.channel("decision_candidates")
        assert decisions["decision_count"].tolist() == [1, 2]
        assert decisions["gen"].tolist() == [1, 2]
        assert decisions["fe"].tolist() == [8, 10]
        assert decisions["size"].tolist() == [2, 2]
        for selected in history.blocks("decision_candidates", "selected"):
            np.testing.assert_array_equal(selected, [[True], [True]])
        for scores in history.blocks("decision_candidates", "acquisition_scores"):
            assert np.all(np.isnan(scores))
        for mean in history.blocks("decision_candidates", "prediction_mean"):
            assert np.all(np.isnan(mean))

        evaluation = history.channel("evaluation")
        assert evaluation["request_id"].tolist() == [1, 2, 3]
        assert evaluation["status_code"].tolist() == [3, 3, 3]
        assert evaluation["gen"].tolist() == [0, 1, 2]
        assert evaluation["decision_count"].tolist() == [0, 1, 2]
        assert evaluation["origin_decision_count"].tolist() == [0, 1, 2]
        assert evaluation["origin_gen"].tolist() == [0, 1, 2]
        assert evaluation["origin_kind"].tolist() == [0, 0, 0]
        assert evaluation["size"].tolist() == [8, 2, 2]
        assert evaluation["charged"].tolist() == [8, 2, 2]
        assert evaluation["confirmed"].tolist() == [8, 2, 2]
        assert evaluation["fe_before"].tolist() == [0, 8, 10]
        assert evaluation["fe_after"].tolist() == [8, 10, 12]
        assert evaluation["charged"].dtype == np.dtype(np.int64)
        assert evaluation["confirmed"].dtype == np.dtype(np.int64)
        assert [
            len(block) for block in history.blocks("evaluation", "candidate_ids")
        ] == [
            8,
            2,
            2,
        ]
        accuracy = history.channel("surrogate_accuracy")
        assert accuracy["request_id"].tolist() == [2, 3]
        assert accuracy["size"].tolist() == [0, 0]
        assert all(
            block.shape == (0, 1)
            for block in history.blocks("surrogate_accuracy", "predicted")
        )

        result = _result_from_observation(
            runtime.optimization.observation, history=history
        )
        assert result.history is history
        assert (result.fe, result.gen) == (
            runtime.optimization.observation.fe,
            runtime.optimization.observation.gen,
        )
        assert result.f is not None and result.f.shape == (1,)
        assert result.x is not None and result.x.shape == (2,)
    finally:
        runtime.close()


def test_refill_delivery_records_arrivals_without_generation_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[bool, int, int]] = []
    original = driver_module.record_publication

    def recording(
        history: Any,
        observation: Any,
        *,
        advances: bool,
        decision: Any = None,
        arrivals: Any = (),
    ) -> None:
        calls.append((bool(advances), int(observation.gen), len(list(arrivals))))
        value = list(arrivals)
        original(
            history,
            observation,
            advances=advances,
            decision=decision,
            arrivals=value,
        )

    monkeypatch.setattr(driver_module, "record_publication", recording)
    problem = sphere_problem_bounded_by_five()
    runtime = _steady_runtime(
        problem,
        HeldEvaluator(delay=1),
        SteadyStateStrategy(algorithm=recording_ga(problem)),
        initializer=RandomInitializer(8, 5),
        termination=max_gen(2),
        max_pending=2,
        history_channels=_ALL_CHANNELS,
    )
    try:
        loop = []
        for _ in range(80):
            status = runtime.step()
            loop.append(status)
            if status is StepStatus.FINISHED:
                break
        assert loop[-1] is StepStatus.FINISHED
        epoch = runtime.optimization.history
        assert epoch is not None
        assert any(not advances for advances, _, _ in calls)
        assert any(not advances and count > 0 for advances, _, count in calls)
        summary_gens = epoch.channel("summary")["gen"].tolist()
        assert summary_gens == [gen for advances, gen, _ in calls if advances]
        assert len(epoch.channel("evaluation")["request_id"]) > 0
        assert len(epoch.channel("decision_candidates")["decision_count"]) == (
            runtime.optimization.decision_count
        )
    finally:
        runtime.close()


def test_transition_commit_point_records_evaluation_immediately_and_once() -> None:
    runtime = scripted_runtime(HistoryStrategy(n=6), history_channels=_ALL_CHANNELS)
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        assert runtime.optimization.history is not None
        ids = mark_predicted_rows(runtime)
        request_transition_replacement(runtime, MetadataAskingTransition(ids))
        runtime._commit_point()
        history = runtime.optimization.history
        evaluation = history.channel("evaluation")
        rows = np.flatnonzero(evaluation["origin_kind"] == 1)
        assert len(rows) == 1
        request_id = int(evaluation["request_id"][rows[0]])
        assert request_id == int(runtime.evaluator.submitted[-1].request_id)
        assert int(evaluation["status_code"][rows[0]]) == 3
        assert int(evaluation["size"][rows[0]]) == len(ids)
        assert int(evaluation["confirmed"][rows[0]]) == len(ids)
        assert int(evaluation["charged"][rows[0]]) == len(ids)
        assert int(evaluation["origin_decision_count"][rows[0]]) == -1
        assert int(evaluation["origin_gen"][rows[0]]) == -1
        assert int(evaluation["fe_after"][rows[0]]) == runtime.ledger.charged
        assert len(history.channel("summary")["gen"]) == 1
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        assert (
            int(
                np.count_nonzero(
                    history.channel("evaluation")["request_id"] == request_id
                )
            )
            == 1
        )
        assert len(history.channel("summary")["gen"]) == 2
    finally:
        runtime.close()


def test_append_row_commit_point_records_origin_two_and_deduplicates() -> None:
    runtime = scripted_runtime(
        HistoryStrategy(n=2),
        history_channels=["summary", "evaluation", "surrogate_accuracy"],
    )
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        runtime.request(_append_request([1.0, 1.0]))
        runtime._commit_point()
        history = runtime.optimization.history
        assert history is not None
        evaluation = history.channel("evaluation")
        rows = np.flatnonzero(evaluation["origin_kind"] == 2)
        assert len(rows) == 1
        request_id = int(evaluation["request_id"][rows[0]])
        assert request_id == int(runtime.evaluator.submitted[-1].request_id)
        assert int(evaluation["size"][rows[0]]) == 1
        assert int(evaluation["confirmed"][rows[0]]) == 1
        assert int(evaluation["charged"][rows[0]]) == 1
        assert int(evaluation["origin_decision_count"][rows[0]]) == -1
        assert int(evaluation["origin_gen"][rows[0]]) == -1
        assert len(history.channel("summary")["gen"]) == 1
        accuracy = history.channel("surrogate_accuracy")
        accuracy_row = np.flatnonzero(accuracy["request_id"] == request_id)
        assert accuracy_row.tolist() == [0]
        assert int(accuracy["size"][accuracy_row[0]]) == 0
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        assert int(np.count_nonzero(evaluation["request_id"] == request_id)) == 1
        assert len(history.channel("summary")["gen"]) == 2
    finally:
        runtime.close()


def test_failed_attempt_and_retry_record_both_arrivals_once() -> None:
    evaluator = ScriptedEvaluator()
    evaluator.script[1] = [("fail", 0), ("complete", 0)]
    runtime = scripted_runtime(
        HistoryStrategy(n=2),
        evaluator=evaluator,
        retry_limit=1,
        history_channels=["evaluation"],
    )
    try:
        assert runtime.step() is StepStatus.ADVANCED
        history = runtime.optimization.history
        assert history is not None
        channel = history.channel("evaluation")
        assert channel["request_id"].tolist() == [1, 1]
        assert channel["status_code"].tolist() == [4, 3]
        assert channel["attempt"].tolist() == [0, 1]
        assert channel["charged"].tolist() == [2, 2]
        assert channel["confirmed"].tolist() == [0, 2]
        assert channel["fe_before"].tolist() == [0, 2]
        assert channel["fe_after"].tolist() == [2, 4]
        assert channel["size"].tolist() == [2, 2]
        assert channel["origin_kind"].tolist() == [0, 0]
        ids_blocks = history.blocks("evaluation", "candidate_ids")
        np.testing.assert_array_equal(ids_blocks[0], ids_blocks[1])
        f_blocks = history.blocks("evaluation", "f")
        assert np.all(np.isnan(f_blocks[0]))
        assert np.all(np.isfinite(f_blocks[1]))
        assert int(channel["charged"].sum()) == runtime.ledger.charged == 4
    finally:
        runtime.close()


def test_repeated_requests_each_record_their_own_evaluation_and_prediction() -> None:
    problem = optional_constraint_sphere_problem()
    evaluator = ScriptedEvaluator()
    strategy = individual_strategy(
        problem,
        algorithm=baseline_ga(problem, deterministic=True),
        evaluation_planner=RepeatedEvaluation(2),
    )
    with _ib_runtime(
        problem,
        strategy,
        evaluator,
        termination=max_gen(1),
        seed=11,
        history_channels=["decision_candidates", "evaluation", "surrogate_accuracy"],
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        history = run.optimization.history
        assert history is not None
        evaluation = history.channel("evaluation")
        assert len(evaluation["request_id"]) == len(evaluator.submitted) == 4
        assert evaluation["charged"].tolist() == [8, 8, 5, 5]
        assert evaluation["confirmed"].tolist() == [8, 8, 5, 5]
        assert evaluation["status_code"].tolist() == [3, 3, 3, 3]
        assert evaluation["decision_count"].tolist() == [0, 0, 1, 1]
        assert evaluation["origin_decision_count"].tolist() == [0, 0, 1, 1]
        assert int(evaluation["charged"].sum()) == run.ledger.charged == 26
        assert len(set(evaluation["request_id"][2:].tolist())) == 2
        decisions = history.channel("decision_candidates")
        assert decisions["decision_count"].tolist() == [1]
        assert decisions["size"].tolist() == [5]
        accuracy = history.channel("surrogate_accuracy")
        assert accuracy["request_id"].tolist() == [3, 4]
        assert accuracy["size"].tolist() == [5, 5]
        predicted = history.blocks("surrogate_accuracy", "predicted")
        true = history.blocks("surrogate_accuracy", "true")
        assert predicted[0].shape == (5, 1)
        assert true[0].shape == (5, 1)
        assert predicted[1].shape == (5, 1)


def test_promotion_low_and_high_arrivals_are_both_recorded() -> None:
    problem = optional_constraint_sphere_problem()
    evaluator = ScriptedEvaluator()
    strategy = individual_strategy(
        problem,
        algorithm=baseline_ga(problem, deterministic=True),
        evaluation_planner=FidelityPlanPlanner(0, 1, promotion_count=1),
    )
    with _ib_runtime(
        problem,
        strategy,
        evaluator,
        termination=max_gen(1),
        seed=11,
        history_channels=["decision_candidates", "evaluation", "surrogate_accuracy"],
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        history = run.optimization.history
        assert history is not None
        evaluation = history.channel("evaluation")
        assert len(evaluation["request_id"]) == len(evaluator.submitted) == 3
        assert evaluation["charged"].tolist() == [8, 5, 1]
        assert evaluation["confirmed"].tolist() == [8, 5, 1]
        assert evaluation["size"].tolist() == [8, 5, 1]
        assert evaluation["origin_kind"].tolist() == [0, 0, 0]
        assert evaluation["decision_count"].tolist() == [0, 1, 1]
        assert evaluation["origin_decision_count"].tolist() == [0, 1, 1]
        high = [
            request
            for request in evaluator.submitted
            if "promotion_of" in request.metadata
        ]
        low = [
            request
            for request in evaluator.submitted
            if request.metadata.get("fidelity") == 0
            and "promotion_of" not in request.metadata
        ]
        assert len(high) == 1 and len(low) == 1
        high_row = np.flatnonzero(evaluation["request_id"] == int(high[0].request_id))
        low_row = np.flatnonzero(evaluation["request_id"] == int(low[0].request_id))
        assert high_row.tolist() == [2]
        assert low_row.tolist() == [1]
        assert int(evaluation["charged"][high_row[0]]) == 1
        assert int(evaluation["confirmed"][high_row[0]]) == 1
        assert int(evaluation["charged"].sum()) == run.ledger.charged == 14
        decisions = history.channel("decision_candidates")
        assert decisions["decision_count"].tolist() == [1]
        assert decisions["size"].tolist() == [5]
        accuracy = history.channel("surrogate_accuracy")
        assert accuracy["request_id"].tolist() == [2, 3]


def test_generation_based_decision_has_no_surrogate_prediction() -> None:
    problem = optional_constraint_sphere_problem()
    strategy = GenerationBasedStrategy(
        1,
        algorithm=baseline_ga(problem, deterministic=True),
        surrogate_manager=rbf_surrogate_manager(),
        acquisition=MeanPrediction(),
    )
    with _ib_runtime(
        problem,
        strategy,
        ScriptedEvaluator(),
        termination=max_gen(1),
        seed=11,
        history_channels=["decision_candidates"],
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        history = run.optimization.history
        assert history is not None
        prediction = history.blocks("decision_candidates", "prediction_mean")[0]
        assert prediction.shape == (5, 1)
        assert np.all(np.isnan(prediction))
        assert history.blocks("decision_candidates", "prediction_std")[0].shape == (
            5,
            1,
        )


def test_commit_cleanup_records_confirmed_values_and_rejection_keeps_history() -> None:
    runtime = scripted_runtime(
        HistoryStrategy(n=6),
        on_rejection="stop",
        history_channels=["summary", "evaluation", "surrogate_accuracy"],
    )
    try:
        assert settle_runtime(runtime) is StepStatus.ADVANCED
        history = runtime.optimization.history
        assert history is not None
        assert len(history.channel("summary")["gen"]) == 1
        ids = mark_predicted_rows(runtime)
        transition = RaisesAfterEvaluation(ids)
        request_transition_replacement(runtime, transition)
        with pytest.raises(ReplacementRejectedError):
            settle_runtime(runtime)
        evaluation = history.channel("evaluation")
        rows = np.flatnonzero(evaluation["origin_kind"] == 1)
        assert len(rows) == 1
        assert transition.outcome is not None
        assert int(evaluation["status_code"][rows[0]]) == 3
        assert int(evaluation["confirmed"][rows[0]]) == len(ids)
        assert int(evaluation["size"][rows[0]]) == len(ids)
        assert int(evaluation["fe_after"][rows[0]]) == runtime.ledger.charged
        assert len(history.channel("summary")["gen"]) == 1
    finally:
        runtime.close()

    rejected = scripted_runtime(
        HistoryStrategy(n=2),
        on_rejection="stop",
        history_channels=["summary", "evaluation", "surrogate_accuracy"],
    )
    try:
        assert settle_runtime(rejected) is StepStatus.ADVANCED
        history = rejected.optimization.history
        assert history is not None
        evaluation_before = len(history.channel("evaluation")["request_id"])
        summary_before = history.channel("summary")["gen"].tolist()
        request_transition_replacement(
            rejected, MetadataAskingTransition(np.asarray([999], dtype=np.int64))
        )
        with pytest.raises(ReplacementRejectedError):
            settle_runtime(rejected)
        assert len(history.channel("evaluation")["request_id"]) == evaluation_before
        assert history.channel("summary")["gen"].tolist() == summary_before
    finally:
        rejected.close()


def test_publication_failures_before_commit_leave_history_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prepared = scripted_runtime(HistoryStrategy(n=2), history_channels=_ALL_CHANNELS)
    try:

        def fail_prepare(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("prepare failed")

        monkeypatch.setattr(prepared.optimization, "_prepare_publish", fail_prepare)
        with pytest.raises(RuntimeError, match="prepare failed"):
            prepared.step()
        assert prepared.optimization.history is not None
        for channel in _ALL_CHANNELS:
            assert prepared.optimization.history.channel(channel) == {}
    finally:
        prepared.close()

    applied = scripted_runtime(HistoryStrategy(n=2), history_channels=_ALL_CHANNELS)
    try:

        def fail_apply(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("apply failed")

        monkeypatch.setattr(applied.optimization, "_show_publication", fail_apply)
        with pytest.raises(RuntimeError, match="apply failed"):
            applied.step()
        assert applied.optimization.history is not None
        for channel in _ALL_CHANNELS:
            assert applied.optimization.history.channel(channel) == {}
    finally:
        applied.close()


def test_history_off_keeps_runtime_values_equal_to_a_recorded_run() -> None:
    off = scripted_runtime(HistoryStrategy(n=2), history_channels=None)
    default = scripted_runtime(HistoryStrategy(n=2))
    recording = scripted_runtime(HistoryStrategy(n=2), history_channels=_ALL_CHANNELS)
    try:
        assert off.optimization.history is None
        assert default.optimization.history is None
        run_steps(off, 2)
        run_steps(default, 2)
        run_steps(recording, 2)
        assert collection_rows(
            off.optimization.published.population
        ) == collection_rows(default.optimization.published.population)
        assert collection_rows(
            off.optimization.published.population
        ) == collection_rows(recording.optimization.published.population)
        assert collection_rows(off.optimization.published.archive) == collection_rows(
            recording.optimization.published.archive
        )
        assert off.ledger.charged == default.ledger.charged == recording.ledger.charged
    finally:
        off.close()
        default.close()
        recording.close()

"""The repeated, fidelity and promotion planners on the driven runtime."""

from __future__ import annotations

from itertools import permutations
from time import sleep

import numpy as np
import pytest
from _support.collection_helpers import (
    SAMPLE_GENOMES,
    TRUE_SOURCE_CODE,
    assert_same_collections,
    collection_ids,
    objective_source_codes,
)
from _support.component_fixtures import FixedRows
from _support.driven_runtimes import (
    direct_promotion_runtime,
    strategy_runtime_context,
)
from _support.evaluation_plans import (
    ContractPlanner,
    FidelityPlanPlanner,
    PromotionHolder,
)
from _support.feedback_fixtures import RecordingFeedback
from _support.narrowing import root_strategy
from _support.problems import (
    optional_constraint_sphere_problem,
)
from _support.recording_strategies import RecordingGA, recording_ga
from _support.run_copies import run_copy
from _support.runtime_control import drive_limited
from _support.scripted_evaluators import (
    FidelityOffsetEvaluator,
    HeldEvaluator,
    ScriptedEvaluator,
)
from _support.strategy_builders import (
    baseline_ga,
    generation_strategy,
    individual_strategy,
    preselection_strategy,
    rbf_surrogate_manager,
)
from _support.warnings import allows_skipped_evaluation

from saealib import (
    DirectStrategy,
    PreSelectionStrategy,
    Problem,
    SteadyStateStrategy,
    max_gen,
)
from saealib.component.position import Position
from saealib.evaluation_planner import (
    FidelityEvaluation,
    FidelityPromotion,
    RepeatedEvaluation,
)
from saealib.evaluator import (
    EvaluationErrorInfo,
    EvaluationResult,
    EvaluationStatus,
    EvaluationUpdate,
)
from saealib.exceptions import (
    ConfigurationError,
    ReplacementRejectedError,
    ValidationError,
)
from saealib.execution._ledger import EvaluationPlan as LedgerEvaluationPlan
from saealib.execution._ledger import PlannedEvaluation
from saealib.execution.commit import ReplaceComponent, SetParameter
from saealib.execution.driving import StepStatus


class _RequestOffsetMixin(ScriptedEvaluator):
    """Add an offset derived from the physical request ID to true values."""

    def _result(self, request, ids, problem):
        result = super()._result(request, ids, problem)
        return EvaluationResult(
            result.f + float(int(request.request_id) + 1),
            result.g,
            candidate_ids=result.candidate_ids,
            cost=result.cost,
            noise=result.noise,
            outputs=result.outputs,
        )


class _RequestOffsetEvaluator(_RequestOffsetMixin):
    """Scripted evaluator whose values depend on the physical request ID."""


class _HeldRequestOffsetEvaluator(_RequestOffsetMixin, HeldEvaluator):
    """Held evaluator whose values depend on the physical request ID."""


def drive_until_advanced(run) -> bool:
    return any(run.step() is StepStatus.ADVANCED for _ in range(50))


def _candidate_batch(problem):
    with strategy_runtime_context(
        problem, preselection_strategy(problem), termination=max_gen(0)
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        return run.optimization.observation.archive.extract(np.arange(5))


# --------------------------------------------------------------- components


def test_repeated_component_validates_plans_and_normalizes_replicates() -> None:
    for bad in (0, -1, True, np.bool_(True), 1.5, "2", None):
        with pytest.raises(
            ValidationError, match="replicates must be a positive integer"
        ):
            RepeatedEvaluation(bad)
    normalized = RepeatedEvaluation(np.int64(3))
    assert normalized.replicates == 3 and type(normalized.replicates) is int
    guarded = RepeatedEvaluation(2)
    with pytest.raises(ValidationError, match="replicates must be a positive integer"):
        guarded._change_replicates(0)
    assert guarded.replicates == 2
    candidates = _candidate_batch(optional_constraint_sphere_problem())
    plan = normalized.plan(candidates, None)
    assert plan.completion_rule == "all_requests_completed"
    assert len(plan.requests) == 1
    request = plan.requests[0]
    assert request.candidate_ids.tolist() == collection_ids(candidates)
    assert (request.replicates, request.fidelity, dict(request.metadata)) == (
        3,
        None,
        {},
    )
    empty = candidates.empty_like(capacity=0)
    assert normalized.plan(empty, None).requests == ()


def test_fidelity_component_validates_and_plans_fidelity() -> None:
    for bad in (-1, True, np.bool_(True), 1.5, "2", None):
        with pytest.raises(
            ValidationError, match="fidelity must be a non-negative integer"
        ):
            FidelityEvaluation(bad)
    with pytest.raises(TypeError):
        FidelityEvaluation(extra=1)
    with pytest.raises(TypeError):
        FidelityEvaluation(0, 1)
    normalized = FidelityEvaluation(np.int64(2))
    assert normalized.fidelity == 2 and type(normalized.fidelity) is int
    keyword = FidelityEvaluation(fidelity=np.int64(2))
    assert keyword.fidelity == 2 and type(keyword.fidelity) is int
    candidates = _candidate_batch(optional_constraint_sphere_problem())
    plan = normalized.plan(candidates, None)
    assert plan.completion_rule == "all_requests_completed"
    assert len(plan.requests) == 1
    request = plan.requests[0]
    assert request.candidate_ids.tolist() == collection_ids(candidates)
    assert (request.replicates, request.fidelity, dict(request.metadata)) == (
        1,
        2,
        {},
    )
    empty = candidates.empty_like(capacity=0)
    assert normalized.plan(empty, None).requests == ()


def test_promotion_component_plans_continuation_and_none_case() -> None:
    candidates = _candidate_batch(optional_constraint_sphere_problem())
    promotion = FidelityPromotion(0, 1, promotion_count=1, promotion_fraction=0.25)
    plan = promotion.plan(candidates, None)
    assert plan.completion_rule == "fidelity_promotion"
    assert len(plan.requests) == 1
    request = plan.requests[0]
    assert request.candidate_ids.tolist() == collection_ids(candidates)
    assert (request.replicates, request.fidelity) == (1, 0)
    assert dict(request.metadata) == {
        "next_fidelity": 1,
        "promotion_count": 1,
        "promotion_fraction": 0.25,
    }
    plain = FidelityPromotion(2, None).plan(candidates, None)
    assert plain.completion_rule == "all_requests_completed"
    plain_request = plain.requests[0]
    assert (plain_request.replicates, plain_request.fidelity) == (1, 2)
    assert dict(plain_request.metadata) == {}
    empty = candidates.empty_like(capacity=0)
    assert promotion.plan(empty, None).requests == ()
    assert FidelityPromotion(0, None).plan(empty, None).requests == ()


def test_promotion_component_validates_strictly() -> None:
    for bad in (-1, True, np.bool_(True), 1.5, "2", None):
        with pytest.raises(
            ValidationError, match="fidelity must be a non-negative integer"
        ):
            FidelityPromotion(bad)
    for bad in (0, -1, 1, True, np.bool_(True), 1.5, "2"):
        with pytest.raises(
            ValidationError, match="next_fidelity must be an integer >= 2"
        ):
            FidelityPromotion(1, bad)
    for bad in (True, np.bool_(True)):
        with pytest.raises(
            ValidationError, match="next_fidelity must be a positive integer >= 1"
        ):
            FidelityPromotion(0, bad)
    for bad in (0, -1, True, np.bool_(True), 1.5, "2"):
        with pytest.raises(
            ValidationError, match="promotion_count must be a positive integer >= 1"
        ):
            FidelityPromotion(0, 1, promotion_count=bad)
    for bad in (
        0.0,
        -0.25,
        1.1,
        float("nan"),
        float("inf"),
        -float("inf"),
        True,
        np.bool_(True),
        "0.5",
        None,
    ):
        with pytest.raises(
            ValidationError, match=r"promotion_fraction must be in \(0, 1\]"
        ):
            FidelityPromotion(0, 1, promotion_fraction=bad)
    with pytest.raises(TypeError):
        FidelityPromotion(0, 1, extra=1)
    with pytest.raises(TypeError):
        FidelityPromotion(0, 1, 2)
    with pytest.raises(TypeError):
        FidelityPromotion(0, 1, next_fidelity=2)
    normalized = FidelityPromotion(
        np.int64(0),
        np.int64(1),
        promotion_count=np.int64(2),
        promotion_fraction=np.float64(0.5),
    )
    assert normalized.fidelity == 0 and type(normalized.fidelity) is int
    assert normalized.next_fidelity == 1 and type(normalized.next_fidelity) is int
    assert normalized.promotion_count == 2 and type(normalized.promotion_count) is int
    assert normalized.promotion_fraction == 0.5
    assert type(normalized.promotion_fraction) is float
    assert FidelityPromotion(0, 1, promotion_fraction=1.0).promotion_fraction == 1.0
    assert (
        FidelityPromotion(
            0, 1, promotion_count=None, promotion_fraction=0.5
        ).promotion_count
        is None
    )


def test_planners_retain_settings_and_support_subclasses() -> None:
    first = RepeatedEvaluation(3)
    second = RepeatedEvaluation(3)
    assert type(first) is RepeatedEvaluation
    assert first is not second and first.replicates == 3
    fidelity = FidelityEvaluation(2)
    assert type(fidelity) is FidelityEvaluation and fidelity.fidelity == 2
    promotion = FidelityPromotion(0, 1, promotion_count=2, promotion_fraction=0.25)
    assert type(promotion) is FidelityPromotion
    assert (
        promotion.fidelity,
        promotion.next_fidelity,
        promotion.promotion_count,
        promotion.promotion_fraction,
    ) == (0, 1, 2, 0.25)
    assert not hasattr(first, "contract")
    assert not hasattr(fidelity, "contract")
    assert not hasattr(promotion, "contract")

    class DerivedRepeated(RepeatedEvaluation):
        pass

    class DerivedFidelity(FidelityEvaluation):
        pass

    class DerivedPromotion(FidelityPromotion):
        pass

    assert isinstance(DerivedRepeated(2), RepeatedEvaluation)
    assert isinstance(DerivedFidelity(2), FidelityEvaluation)
    assert isinstance(DerivedPromotion(0, 1), FidelityPromotion)


def test_direct_runs_repeated_planner_to_termination() -> None:
    problem = optional_constraint_sphere_problem()
    evaluator = FidelityOffsetEvaluator()
    strategy = DirectStrategy(
        2,
        algorithm=baseline_ga(problem),
        evaluation_planner=RepeatedEvaluation(2),
    )
    with strategy_runtime_context(
        problem,
        strategy,
        evaluator,
        termination=max_gen(2),
        seed=15,
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        obs = run.optimization.observation
        assert run.optimization.finish_reason == "termination"
        assert (obs.gen, obs.decision_count, obs.fe) == (2, 2, 24)
        assert run.ledger.charged == 24
        assert all(
            source == TRUE_SOURCE_CODE for source in objective_source_codes(obs.archive)
        )
        assert all(
            source == TRUE_SOURCE_CODE
            for source in objective_source_codes(obs.population)
        )
        step_requests = evaluator.submitted[2:]
        assert len(step_requests) == 4
        assert all(len(request.candidate_ids) == 2 for request in step_requests)


def test_generation_based_repeated_plans_complete_and_accept_updates() -> None:
    problem = optional_constraint_sphere_problem()
    evaluator = ScriptedEvaluator()
    planner = RepeatedEvaluation(2)
    strategy = generation_strategy(problem, gen_ctrl=2, evaluation_planner=planner)
    with strategy_runtime_context(
        problem,
        strategy,
        evaluator,
        termination=max_gen(20),
        seed=15,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
        obs = run.optimization.observation
        assert (obs.gen, obs.decision_count, obs.fe) == (3, 1, 26)
        assert [len(request.candidate_ids) for request in evaluator.submitted] == [
            8,
            8,
            5,
            5,
        ]
        assert all(
            "replicate" not in request.metadata and "plan_id" not in request.metadata
            for request in evaluator.submitted[1:]
        )
        run.request(SetParameter(run.tree.position_of(strategy), "gen_ctrl", 1))
        run.request(SetParameter(run.tree.position_of(planner), "replicates", 3))
        assert run.step() is StepStatus.ADVANCED
        assert (strategy.gen_ctrl, planner.replicates) == (1, 3)
        assert (
            run.optimization.observation.gen,
            run.optimization.decision_count,
            run.optimization.observation.fe,
        ) == (
            5,
            2,
            41,
        )
        assert [len(request.candidate_ids) for request in evaluator.submitted] == [
            8,
            8,
            5,
            5,
            5,
            5,
            5,
        ]
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        assert all(
            source == TRUE_SOURCE_CODE
            for source in objective_source_codes(run.optimization.observation.archive)
        )


def test_steady_state_refills_repeated_plans() -> None:
    problem = optional_constraint_sphere_problem()
    evaluator = ScriptedEvaluator()
    strategy = SteadyStateStrategy(
        algorithm=recording_ga(problem),
        evaluation_planner=RepeatedEvaluation(2),
    )
    with strategy_runtime_context(
        problem,
        strategy,
        evaluator,
        termination=max_gen(3),
        seed=7,
        max_pending=2,
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        obs = run.optimization.observation
        assert run.optimization.finish_reason == "termination"
        assert (obs.gen, run.optimization.decision_count, obs.fe) == (3, 3, 22)
        assert run.ledger.charged == 22
        assert len(evaluator.submitted) == 4 + 3 * 2
        assert len(obs.archive) == 11
        assert all(
            source == TRUE_SOURCE_CODE for source in objective_source_codes(obs.archive)
        )
        assert all(
            source == TRUE_SOURCE_CODE
            for source in objective_source_codes(obs.population)
        )


@pytest.mark.parametrize("kind", ["ib", "ps"])
def test_ib_and_ps_explicit_planners_complete_with_hooks(kind: str) -> None:
    problem = optional_constraint_sphere_problem()
    manager = rbf_surrogate_manager(recording=True)
    evaluator = FidelityOffsetEvaluator()
    planner = RepeatedEvaluation(2)
    if kind == "ib":
        strategy = individual_strategy(
            problem,
            algorithm=baseline_ga(problem),
            manager=manager,
            evaluation_planner=planner,
        )
    else:
        strategy = preselection_strategy(
            problem,
            algorithm=baseline_ga(problem),
            manager=manager,
            evaluation_planner=planner,
            n_candidates=5,
            n_select=5,
        )
    with strategy_runtime_context(
        problem,
        strategy,
        evaluator,
        termination=max_gen(2),
        seed=17,
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        obs = run.optimization.observation
        assert run.optimization.finish_reason == "termination"
        assert (obs.gen, obs.decision_count, obs.fe) == (2, 2, 36)
        assert run.ledger.charged == 36
        assert len(obs.archive) == 18
        for collection in (obs.population, obs.archive, obs.pareto_archive):
            assert all(
                source == TRUE_SOURCE_CODE
                for source in objective_source_codes(collection)
            )
        assert manager.ends == [(1, 13), (2, 18)]
        step_requests = evaluator.submitted[2:]
        assert len(step_requests) == 4
        assert all(len(request.candidate_ids) == 5 for request in step_requests)
        assert all(
            "replicate" not in request.metadata and "plan_id" not in request.metadata
            for request in step_requests
        )


def _f_by_id(collection) -> dict[int, float]:
    ids = np.asarray(collection.get_array("id"), dtype=np.int64)
    f = np.asarray(collection.get_array("f"), dtype=float)
    return {int(cid): float(f[row, 0]) for row, cid in enumerate(ids)}


def _update_f_by_id(evaluator, request_id: int) -> dict[int, float]:
    values: dict[int, float] = {}
    for update in evaluator.updates:
        if int(update.request_id) != int(request_id) or update.result is None:
            continue
        for row, candidate_id in enumerate(update.candidate_ids):
            values[int(candidate_id)] = float(update.result.f[row, 0])
    return values


def test_repeated_charges_and_publishes_mean_in_archive_and_tell() -> None:
    problem = optional_constraint_sphere_problem()
    evaluator = _RequestOffsetEvaluator()
    feedback = RecordingFeedback()
    strategy = individual_strategy(
        problem,
        algorithm=baseline_ga(problem),
        evaluation_planner=RepeatedEvaluation(2),
        feedback_builder=feedback,
    )
    with strategy_runtime_context(
        problem,
        strategy,
        evaluator,
        termination=max_gen(1),
        seed=11,
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        obs = run.optimization.observation
        assert (obs.gen, obs.decision_count, obs.fe) == (1, 1, 26)
        assert run.ledger.charged == 26
        assert len(evaluator.submitted) == 4
        first, second = evaluator.submitted[2:]
        assert first.candidate_ids.tolist() == second.candidate_ids.tolist()
        assert len(first.candidate_ids) == 5
        for request in (first, second):
            assert "replicate" not in request.metadata
            assert "plan_id" not in request.metadata
        request_ids = {int(first.request_id), int(second.request_id)}
        observed: dict[int, list[float]] = {}
        for update in evaluator.updates:
            if int(update.request_id) not in request_ids or update.result is None:
                continue
            for row, candidate_id in enumerate(update.candidate_ids):
                observed.setdefault(int(candidate_id), []).append(
                    float(update.result.f[row, 0])
                )
        expected = {
            candidate_id: float(np.mean(values))
            for candidate_id, values in observed.items()
        }
        assert len(expected) == 5
        assert len(feedback.calls) == 1
        told_ids = feedback.calls[0][0]
        assert told_ids == first.candidate_ids.tolist()
        assert np.allclose(feedback.values[0], [expected[cid] for cid in told_ids])
        archive_values = _f_by_id(obs.archive)
        for candidate_id, mean in expected.items():
            assert archive_values[candidate_id] == pytest.approx(mean, rel=1e-12)
        population_values = _f_by_id(obs.population)
        assert set(population_values) <= set(archive_values)
        for candidate_id, value in population_values.items():
            if candidate_id in expected:
                assert value == pytest.approx(expected[candidate_id], rel=1e-12)
        assert all(
            source == TRUE_SOURCE_CODE for source in objective_source_codes(obs.archive)
        )


@allows_skipped_evaluation
def test_failed_low_request_leaves_no_true_rows() -> None:
    problem = optional_constraint_sphere_problem()
    evaluator = FidelityOffsetEvaluator()
    planner = FidelityPlanPlanner(None, 1, promotion_count=1)
    with direct_promotion_runtime(
        problem, evaluator, planner=planner, on_failure="skip"
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        initial_ids = collection_ids(run.optimization.observation.archive)
        evaluator.script[2] = [("fail", 0)]
        assert run.step() is StepStatus.ADVANCED
        assert collection_ids(run.optimization.observation.archive) == initial_ids
        assert (
            collection_ids(run.optimization.observation.population)
            == initial_ids[: len(run.optimization.observation.population)]
        )
        assert len(evaluator.submitted) == 2
        assert run.optimization.decision_count == 1


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (
            lambda ids: LedgerEvaluationPlan(
                requests=(PlannedEvaluation(candidate_ids=ids[:1]),),
                completion_rule="other",
            ),
            "completion rule cannot be",
        ),
        (
            lambda ids: LedgerEvaluationPlan(
                requests=(
                    PlannedEvaluation(candidate_ids=ids[:1]),
                    PlannedEvaluation(candidate_ids=ids[1:2]),
                ),
                completion_rule="fidelity_promotion",
            ),
            "carries one low-fidelity request",
        ),
        (
            lambda ids: LedgerEvaluationPlan(
                requests=(PlannedEvaluation(candidate_ids=ids[:1], replicates=2),),
                completion_rule="fidelity_promotion",
            ),
            "evaluates its low-fidelity rows once",
        ),
        (
            lambda ids: LedgerEvaluationPlan(
                requests=(PlannedEvaluation(candidate_ids=ids[:1]),),
                completion_rule="fidelity_promotion",
            ),
            "next_fidelity",
        ),
    ],
    ids=[
        "unknown-rule",
        "two-requests",
        "replicated-promotion",
        "missing-next",
    ],
)
def test_malformed_promotion_plans_are_refused_with_no_charge(
    build, message: str
) -> None:
    problem = optional_constraint_sphere_problem()
    evaluator = ScriptedEvaluator()
    strategy = DirectStrategy(
        2,
        algorithm=baseline_ga(problem),
        evaluation_planner=ContractPlanner(build),
    )
    with strategy_runtime_context(
        problem,
        strategy,
        evaluator,
        termination=max_gen(2),
        seed=5,
        hard_max_fe=9,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        with pytest.raises(ValidationError, match=message):
            run.step()
        assert len(evaluator.submitted) == 1
        assert run.ledger.charged == 8
        assert run.optimization.observation.step == 0
        assert run.optimization.decision_count == 0


def test_multi_request_plan_with_replicate_is_refused_by_driver_before_issuing() -> (
    None
):
    problem = optional_constraint_sphere_problem()
    evaluator = ScriptedEvaluator()
    strategy = DirectStrategy(
        2,
        algorithm=baseline_ga(problem),
        evaluation_planner=ContractPlanner(
            lambda ids: LedgerEvaluationPlan(
                requests=(
                    PlannedEvaluation(candidate_ids=ids[:1], replicates=2),
                    PlannedEvaluation(candidate_ids=ids[1:2]),
                )
            )
        ),
    )
    with strategy_runtime_context(
        problem,
        strategy,
        evaluator,
        termination=max_gen(2),
        seed=5,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        with pytest.raises(ValidationError, match="cannot carry replicated requests"):
            run.step()
        assert len(evaluator.submitted) == 1
        assert run.ledger.charged == 8
        assert run.optimization.observation.step == 0
        assert run.optimization.decision_count == 0


def test_refill_refuses_fidelity_promotion_even_as_a_public_holder() -> None:
    problem = optional_constraint_sphere_problem()
    public_holder = SteadyStateStrategy(
        algorithm=recording_ga(problem),
        evaluation_planner=PromotionHolder(FidelityPromotion(0, 1, promotion_count=1)),
    )
    with (
        pytest.raises(
            ConfigurationError, match="lower fidelity level could be returned"
        ),
        strategy_runtime_context(
            problem, public_holder, ScriptedEvaluator(), max_pending=2
        ),
    ):
        pass
    driven = SteadyStateStrategy(
        algorithm=recording_ga(problem),
        evaluation_planner=FidelityPromotion(0, 1, promotion_count=1),
    )
    evaluator = ScriptedEvaluator()
    with (
        pytest.raises(
            ConfigurationError, match="lower fidelity level could be returned"
        ),
        strategy_runtime_context(
            problem,
            driven,
            evaluator,
            termination=max_gen(2),
            seed=7,
            max_pending=2,
        ),
    ):
        pass


def test_repeated_reversed_arrival_matches_sync_and_does_not_reissue() -> None:
    problem = optional_constraint_sphere_problem()
    evaluator = _HeldRequestOffsetEvaluator(delay=0)
    strategy = DirectStrategy(
        2,
        algorithm=baseline_ga(problem),
        evaluation_planner=RepeatedEvaluation(3),
    )
    with strategy_runtime_context(
        problem,
        strategy,
        evaluator,
        initializer=FixedRows(SAMPLE_GENOMES.tolist()),
        termination=max_gen(1),
        seed=13,
        max_pending=20,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        evaluator.hold_new = True
        assert run.step() is StepStatus.WAITING
        held_ids = list(evaluator.held)
        assert len(held_ids) == 6
        submitted = len(evaluator.submitted)
        assert run.step() is StepStatus.WAITING
        assert len(evaluator.submitted) == submitted
        release_order = list(reversed(held_ids))
        statuses = []
        for request_id in release_order:
            evaluator.release(request_id)
            statuses.append(run.step())
        assert statuses[:-1] == [StepStatus.WAITING] * 5
        assert statuses[-1] is StepStatus.ADVANCED
        update_ids = [
            int(update.request_id)
            for update in evaluator.updates
            if int(update.request_id) in set(held_ids)
        ]
        assert update_ids == release_order
        assert len(evaluator.submitted) == submitted
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        assert len(evaluator.submitted) == submitted
        held_submissions = [r.candidate_ids.tolist() for r in evaluator.submitted]
        held_population = run.optimization.observation.population
        held_archive = run.optimization.observation.archive
        held_pareto = run.optimization.observation.pareto_archive
        held_counts = (
            run.optimization.observation.gen,
            run.optimization.observation.fe,
            run.optimization.decision_count,
        )

    sync_evaluator = _RequestOffsetEvaluator()
    sync_strategy = DirectStrategy(
        2,
        algorithm=baseline_ga(problem),
        evaluation_planner=RepeatedEvaluation(3),
    )
    with strategy_runtime_context(
        problem,
        sync_strategy,
        sync_evaluator,
        initializer=FixedRows(SAMPLE_GENOMES.tolist()),
        termination=max_gen(1),
        seed=13,
        max_pending=20,
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        assert held_counts == (
            run.optimization.observation.gen,
            run.optimization.observation.fe,
            run.optimization.decision_count,
        )
        assert held_submissions == [
            request.candidate_ids.tolist() for request in sync_evaluator.submitted
        ]
        columns = ("x", "f", "g", "cv", "objective_source", "id")
        assert_same_collections(
            held_population, run.optimization.observation.population, columns
        )
        assert_same_collections(
            held_archive, run.optimization.observation.archive, columns
        )
        assert_same_collections(
            held_pareto, run.optimization.observation.pareto_archive, columns
        )


@pytest.mark.parametrize(
    "fail_last", [True, False], ids=["last-arrival-fails", "first-arrival-fails"]
)
@allows_skipped_evaluation
def test_repeated_replicate_failure_order_is_preserved(fail_last: bool) -> None:
    problem = optional_constraint_sphere_problem()
    evaluator = _HeldRequestOffsetEvaluator(delay=0)
    strategy = DirectStrategy(
        2,
        algorithm=baseline_ga(problem),
        evaluation_planner=RepeatedEvaluation(2),
    )
    with strategy_runtime_context(
        problem,
        strategy,
        evaluator,
        initializer=FixedRows(SAMPLE_GENOMES.tolist()),
        termination=max_gen(1),
        seed=17,
        on_failure="skip",
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        submitted = len(evaluator.submitted)
        initial_ids = collection_ids(run.optimization.observation.archive)
        evaluator.hold_new = True
        assert run.step() is StepStatus.WAITING
        held_ids = list(evaluator.held)
        assert len(held_ids) == 2
        fail_id = held_ids[-1] if fail_last else held_ids[0]
        evaluator.script[fail_id] = [("fail", 0)]
        status = StepStatus.WAITING
        for request_id in held_ids:
            evaluator.release(request_id)
            status = run.step()
        assert status is StepStatus.ADVANCED
        update_ids = [
            int(update.request_id)
            for update in evaluator.updates
            if int(update.request_id) in set(held_ids)
        ]
        assert update_ids == held_ids
        assert len(evaluator.submitted) == submitted + 2
        assert run.optimization.decision_count == 1
        assert run.optimization.observation.fe == 20
        success_id = next(value for value in held_ids if value != fail_id)
        success_values = _update_f_by_id(evaluator, success_id)
        archive_values = _f_by_id(run.optimization.observation.archive)
        assert set(archive_values) == set(initial_ids) | set(success_values)
        for candidate_id, value in success_values.items():
            assert archive_values[candidate_id] == pytest.approx(value, rel=1e-12)


class _FailingRows(ScriptedEvaluator):
    """Fail the given (replicate, row) pairs and return the other rows."""

    def __init__(self, bad, order, *, as_nan=False) -> None:
        super().__init__()
        self.bad = bad
        self.as_nan = as_nan
        self.delays = {
            replicate + 1: poll for poll, replicate in enumerate(order, start=1)
        }

    def _result(self, request, ids, problem):
        result = super()._result(request, ids, problem)
        replicate = int(request.request_id) - 1
        f = result.f + 10.0 ** int(request.request_id)
        if self.as_nan:
            lost = [(replicate, row) in self.bad for row in range(len(ids))]
            f[lost] = np.nan
        return EvaluationResult(
            f,
            result.g,
            candidate_ids=result.candidate_ids,
        )

    def collect(self, handle, *, wait=True):
        request, problem = handle.backend_token
        replicate = int(request.request_id) - 1
        good = [row for row in range(4) if (replicate, row) not in self.bad]
        if self.as_nan or self.delays[replicate + 1] or len(good) == 4:
            return super().collect(handle, wait=wait)
        ids = request.candidate_ids[good]
        update = EvaluationUpdate(
            request.request_id,
            EvaluationStatus.FAILED,
            ids,
            self._result(request, ids, problem) if len(ids) else None,
            EvaluationErrorInfo("Boom", "scripted failure"),
            handle._delivered_sequence + 1,
        )
        handle._delivered_sequence += 1
        self.updates.append(update)
        return [update]


_FAILING = [
    *([(replicate, row)] for replicate in range(3) for row in range(4)),
    *([(replicate, row) for row in range(4)] for replicate in range(3)),
    [(0, 1), (1, 1), (2, 1)],
    [(0, 0), (1, 1), (2, 2)],
]


@pytest.mark.parametrize("bad", _FAILING, ids=str)
@pytest.mark.parametrize("order", [None, "nan", *permutations(range(3))], ids=str)
@allows_skipped_evaluation
def test_a_candidate_keeps_the_mean_of_its_successful_replicates(bad, order) -> None:
    x = [[0.1 * row, 0.2] for row in range(4)]
    calls: dict[float, int] = {}

    def func(value):
        if order is not None:
            return float(np.sum(value**2))
        row = round(float(value[0]) * 10)
        replicate = calls.get(row, 0)
        calls[row] = replicate + 1
        if (replicate, row) in bad:
            raise ValueError("no value")
        return float(np.sum(value**2)) + 10.0 ** (replicate + 1)

    problem = Problem(
        func, dim=2, n_obj=1, direction=np.array([-1.0]), lb=[-1.0] * 2, ub=[1.0] * 2
    )
    if order == "nan":
        evaluator = _FailingRows(bad, range(3), as_nan=True)
    else:
        evaluator = None if order is None else _FailingRows(bad, order)
    with strategy_runtime_context(
        problem,
        DirectStrategy(
            4, algorithm=baseline_ga(problem), evaluation_planner=RepeatedEvaluation(3)
        ),
        evaluator,
        initializer=FixedRows(x),
        termination=max_gen(0),
        on_failure="skip",
    ) as run:
        assert drive_until_advanced(run)
        observation = run.optimization.observation
        found = {
            round(float(row[0]) * 10): float(value[0])
            for row, value in zip(
                observation.archive.get_array("x"),
                observation.archive.get_array("f"),
                strict=True,
            )
        }
        expected = {}
        for row, point in enumerate(x):
            good = [r for r in range(3) if (r, row) not in bad]
            if good:
                offset = np.mean([10.0 ** (r + 1) for r in good])
                expected[row] = float(np.sum(np.square(point)) + offset)
        assert found == pytest.approx(expected)
        assert observation.fe == 12


@pytest.mark.parametrize("late", [(1,), (2,), (3,), (1, 2, 3)], ids=str)
@allows_skipped_evaluation
def test_a_replicate_that_times_out_leaves_the_mean_of_the_others(late) -> None:
    problem = optional_constraint_sphere_problem()
    evaluator = _RequestOffsetEvaluator()
    evaluator.script = {number: [("silent", 0)] * 10_000 for number in late}
    with strategy_runtime_context(
        problem,
        DirectStrategy(
            2, algorithm=baseline_ga(problem), evaluation_planner=RepeatedEvaluation(3)
        ),
        evaluator,
        initializer=FixedRows(SAMPLE_GENOMES.tolist()),
        termination=max_gen(0),
        on_failure="skip",
        timeout=0.05,
    ) as run:
        for _ in range(100):
            if run.step() is StepStatus.ADVANCED:
                break
            sleep(0.01)
        observation = run.optimization.observation
        archive = _f_by_id(observation.archive)
        values = [
            _update_f_by_id(evaluator, number)
            for number in (1, 2, 3)
            if number not in late
        ]
        assert len(archive) == (len(SAMPLE_GENOMES) if values else 0)
        for candidate, value in archive.items():
            seen = [item[candidate] for item in values]
            assert value == pytest.approx(np.mean(seen, axis=0))
        assert observation.fe == 3 * len(SAMPLE_GENOMES)


@pytest.mark.parametrize("fail", ["first-of-first-part", "last-of-last-part"])
@allows_skipped_evaluation
def test_a_failed_replicate_of_a_split_request_affects_only_its_part(fail) -> None:
    problem = optional_constraint_sphere_problem()
    evaluator = _HeldRequestOffsetEvaluator(delay=0)
    strategy = DirectStrategy(
        4, algorithm=baseline_ga(problem), evaluation_planner=RepeatedEvaluation(2)
    )
    with strategy_runtime_context(
        problem,
        strategy,
        evaluator,
        initializer=FixedRows(SAMPLE_GENOMES.tolist()),
        termination=max_gen(1),
        seed=17,
        max_pending=2,
        on_failure="skip",
    ) as run:
        assert drive_until_advanced(run)
        initial = set(collection_ids(run.optimization.observation.archive))
        evaluator.hold_new = True
        submitted = len(evaluator.submitted)
        fail_id = submitted + (1 if fail == "first-of-first-part" else 4)
        evaluator.script[fail_id] = [("fail", 0)]
        for _ in range(20):
            if run.step() is StepStatus.ADVANCED:
                break
            for request_id in list(evaluator.held):
                evaluator.release(request_id)
        parts = evaluator.submitted[submitted:]
        rows = [request.candidate_ids.tolist() for request in parts]
        assert [len(part) for part in rows] == [2, 2, 2, 2]
        assert rows[0] == rows[1] and rows[2] == rows[3]
        values = [
            _update_f_by_id(evaluator, int(request.request_id))
            for request in parts
            if int(request.request_id) != fail_id
        ]
        archive = _f_by_id(run.optimization.observation.archive)
        kept = rows[0] + rows[2]
        assert set(archive) - initial == set(kept)
        for candidate in kept:
            seen = [value[candidate] for value in values if candidate in value]
            assert archive[candidate] == pytest.approx(np.mean(seen, axis=0))
        assert run.optimization.observation.fe == 8 * 2 + 4 * 2


def test_tell_failure_retry_does_not_charge_twice() -> None:
    problem = optional_constraint_sphere_problem()
    algorithm = baseline_ga(problem, cls=RecordingGA)
    algorithm.fail_tell_at = [1]
    evaluator = ScriptedEvaluator()
    strategy = individual_strategy(
        problem,
        algorithm=algorithm,
        evaluation_planner=RepeatedEvaluation(2),
    )
    with strategy_runtime_context(
        problem,
        strategy,
        evaluator,
        termination=max_gen(2),
        seed=59,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        population = collection_ids(run.optimization.observation.population)
        archive_len = len(run.optimization.observation.archive)
        with pytest.raises(RuntimeError, match="the feedback was refused"):
            run.step()
        assert (run.ledger.charged, len(evaluator.submitted)) == (26, 4)
        assert collection_ids(run.optimization.observation.population) == population
        assert len(run.optimization.observation.archive) == archive_len
        assert run.step() is StepStatus.ADVANCED
        assert (run.ledger.charged, len(evaluator.submitted)) == (26, 4)
        assert len(run.optimization.observation.archive) == archive_len + 5
        assert len(algorithm.tells) == 2
        assert all(
            source == TRUE_SOURCE_CODE
            for source in objective_source_codes(run.optimization.observation.archive)
        )


def test_replicates_runtime_update_changes_plans_and_invalid_values_are_atomic() -> (
    None
):
    problem = optional_constraint_sphere_problem()
    evaluator = ScriptedEvaluator()
    planner = RepeatedEvaluation(2)
    strategy = DirectStrategy(
        2,
        algorithm=baseline_ga(problem),
        evaluation_planner=planner,
    )
    with strategy_runtime_context(
        problem,
        strategy,
        evaluator,
        termination=max_gen(3),
        seed=5,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        run.request(
            SetParameter(Position.parse("strategy.evaluation_planner"), "replicates", 3)
        )
        assert run.step() is StepStatus.ADVANCED
        assert planner.replicates == 3 and type(planner.replicates) is int
        assert (run.optimization.observation.fe, run.optimization.decision_count) == (
            22,
            1,
        )
        assert len(evaluator.submitted) == 5
        assert all(
            len(request.candidate_ids) == 2 for request in evaluator.submitted[2:]
        )
    for bad in (0, -1, True, np.bool_(True), 1.5, "2", None):
        problem = optional_constraint_sphere_problem()
        evaluator = ScriptedEvaluator()
        planner = RepeatedEvaluation(2)
        strategy = DirectStrategy(
            2,
            algorithm=baseline_ga(problem),
            evaluation_planner=planner,
        )
        with strategy_runtime_context(
            problem,
            strategy,
            evaluator,
            termination=max_gen(3),
            seed=5,
            on_rejection="stop",
        ) as run:
            assert run.step() is StepStatus.ADVANCED
            version = run.configuration_version
            charged = run.ledger.charged
            submitted = len(evaluator.submitted)
            run.request(
                SetParameter(
                    Position.parse("strategy.evaluation_planner"), "replicates", bad
                )
            )
            with pytest.raises(ReplacementRejectedError) as raised:
                run.step()
            assert raised.value.recoverable is True and run.fatal is False
            assert raised.value.diagnostics[0].code == "parameter_change_refused"
            assert planner.replicates == 2
            assert run.configuration_version == version
            assert run.ledger.charged == charged == 16
            assert len(evaluator.submitted) == submitted == 2
    problem = optional_constraint_sphere_problem()
    evaluator = ScriptedEvaluator()
    planner = RepeatedEvaluation(2)
    strategy = DirectStrategy(
        2,
        algorithm=baseline_ga(problem),
        evaluation_planner=planner,
    )
    with strategy_runtime_context(
        problem,
        strategy,
        evaluator,
        termination=max_gen(3),
        seed=5,
        on_rejection="continue",
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        charged = run.ledger.charged
        submitted = len(evaluator.submitted)
        run.request(
            SetParameter(Position.parse("strategy.evaluation_planner"), "replicates", 0)
        )
        with pytest.warns(RuntimeWarning, match="ValidationError refused a change"):
            assert run.step() is StepStatus.ADVANCED
        assert planner.replicates == 2 and run.fatal is False
        assert run.ledger.charged > charged
        assert len(evaluator.submitted) > submitted
    problem = optional_constraint_sphere_problem()
    evaluator = ScriptedEvaluator()
    planner = RepeatedEvaluation(2)
    strategy = DirectStrategy(
        2,
        algorithm=baseline_ga(problem),
        evaluation_planner=planner,
    )
    with strategy_runtime_context(
        problem,
        strategy,
        evaluator,
        termination=max_gen(3),
        seed=5,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        run.request(
            SetParameter(
                Position.parse("strategy.evaluation_planner"),
                "replicates",
                np.int64(4),
            )
        )
        assert run.step() is StepStatus.ADVANCED
        assert planner.replicates == 4 and type(planner.replicates) is int
        assert run.optimization.observation.fe == 24
        assert len(evaluator.submitted) == 6


def test_waiting_step_applies_queued_replicate_update_after_open_plan() -> None:
    problem = optional_constraint_sphere_problem()
    evaluator = HeldEvaluator()
    planner = RepeatedEvaluation(2)
    strategy = DirectStrategy(
        2,
        algorithm=baseline_ga(problem),
        evaluation_planner=planner,
    )
    with strategy_runtime_context(
        problem,
        strategy,
        evaluator,
        initializer=FixedRows(SAMPLE_GENOMES.tolist()),
        termination=max_gen(4),
        seed=7,
        max_pending=20,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        evaluator.hold_new = True
        assert run.step() is StepStatus.WAITING
        held_ids = list(evaluator.held)
        assert len(held_ids) == 4
        run.request(
            SetParameter(Position.parse("strategy.evaluation_planner"), "replicates", 3)
        )
        for request_id in held_ids:
            evaluator.release(request_id)
        evaluator.hold_new = False
        status = run.step()
        assert status is StepStatus.ADVANCED
        assert planner.replicates == 2
        assert run.optimization.observation.fe == 20
        assert len(evaluator.submitted) == 20
        assert run.step() is StepStatus.ADVANCED
        assert planner.replicates == 3
        assert run.optimization.observation.fe == 26
        assert len(evaluator.submitted) == 26


def test_planner_replacement_ib_ps_switch_and_role_refusals() -> None:
    problem = optional_constraint_sphere_problem()
    evaluator = ScriptedEvaluator()
    strategy = individual_strategy(
        problem,
        algorithm=baseline_ga(problem),
        evaluation_planner=RepeatedEvaluation(2),
    )
    with strategy_runtime_context(
        problem,
        strategy,
        evaluator,
        termination=max_gen(5),
        seed=71,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
        assert (run.optimization.observation.gen, run.ledger.charged) == (1, 26)
        replacement_planner = RepeatedEvaluation(3)
        run.request(
            ReplaceComponent(
                run.tree.position_of(strategy.evaluation_planner),
                replacement_planner,
            )
        )
        assert run.step() is StepStatus.ADVANCED
        replacement_planner = run_copy(run, replacement_planner)
        assert strategy.evaluation_planner is replacement_planner
        assert (run.optimization.observation.gen, run.ledger.charged) == (2, 41)
        assert len(evaluator.submitted[-1].candidate_ids) == 5
        replacement_ps = preselection_strategy(
            problem,
            algorithm=baseline_ga(problem),
            evaluation_planner=RepeatedEvaluation(2),
            n_candidates=5,
            n_select=5,
        )
        run.request(ReplaceComponent(run.tree.position_of(strategy), replacement_ps))
        assert run.step() is StepStatus.ADVANCED
        replacement_ps = run_copy(run, replacement_ps, changed=("direction",))
        assert root_strategy(run, PreSelectionStrategy) is replacement_ps
        assert (run.optimization.observation.gen, run.ledger.charged) == (3, 51)
        assert len(evaluator.submitted[-1].candidate_ids) == 5
    for planner in (
        RepeatedEvaluation(2),
        FidelityEvaluation(2),
        FidelityPromotion(0, 1),
    ):
        DirectStrategy(2, algorithm=baseline_ga(problem), evaluation_planner=planner)
        individual_strategy(problem, evaluation_planner=planner)

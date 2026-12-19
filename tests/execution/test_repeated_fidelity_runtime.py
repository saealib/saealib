"""The repeated, fidelity and promotion planners on the driven runtime."""

from __future__ import annotations

import numpy as np
import pytest
from test_direct_runtime import FixedRows
from test_driver import ScriptedEvaluator
from test_generation_based_runtime import _gb
from test_individual_based_runtime import (
    _TRUE,
    _X,
    _drive,
    _fixed,
    _ga,
    _ib,
    _ids,
    _manager,
    _max_problem,
    _problem,
    _RecordingFeedback,
    _runtime,
    _same,
    _sources,
)
from test_pre_selection_runtime import _ps
from test_steady_state_runtime import (
    _ContractPlanner,
    _HeldEvaluator,
    _MeanCrossover,
    _PromotionHolder,
    _recording_ga,
    _RecordingGA,
    _settle,
    _ShiftMutation,
)

from saealib import (
    GA,
    DirectStrategy,
    RandomInitializer,
    SequentialSelection,
    SteadyStateStrategy,
    Termination,
    TruncationSelection,
    max_gen,
)
from saealib.component.position import Position
from saealib.exceptions import (
    ConfigurationError,
    ReplacementRejectedError,
    ValidationError,
)
from saealib.execution.commit import ReplaceComponent, SetParameter
from saealib.execution.driving import StepStatus
from saealib.execution.evaluator import EvaluationResult
from saealib.execution.ledger import EvaluationPlan as LedgerEvaluationPlan
from saealib.execution.ledger import PlannedEvaluation
from saealib.optimizer import Optimizer as PublicOptimizer
from saealib.policies.evaluation import (
    FidelityEvaluation,
    FidelityPromotion,
    RepeatedEvaluation,
    _FidelityEvaluationComponent,
    _FidelityPromotionComponent,
    _RepeatedEvaluationComponent,
)
from saealib.policies.feedback import TrueOnlyFeedback


class _RequestOffsetMixin:
    """Add an offset derived from the physical request ID to true values."""

    def _result(self, request, ids, problem):
        result = super()._result(request, ids, problem)
        return EvaluationResult(
            result.f + float(int(request.request_id) + 1),
            result.g,
            result.cv,
            candidate_ids=result.candidate_ids,
            cost=result.cost,
            noise=result.noise,
            outputs=result.outputs,
        )


class _RequestOffsetEvaluator(_RequestOffsetMixin, ScriptedEvaluator):
    """Scripted evaluator whose values depend on the physical request ID."""


class _HeldRequestOffsetEvaluator(_RequestOffsetMixin, _HeldEvaluator):
    """Held evaluator whose values depend on the physical request ID."""


class _FidelityOffsetEvaluator(ScriptedEvaluator):
    """Add ten times the request fidelity to true values."""

    def _result(self, request, ids, problem):
        result = super()._result(request, ids, problem)
        offset = 10.0 * float(request.metadata.get("fidelity", 0) or 0)
        return EvaluationResult(
            result.f + offset,
            result.g,
            result.cv,
            candidate_ids=result.candidate_ids,
            cost=result.cost,
            noise=result.noise,
            outputs=result.outputs,
        )


class _CandidateOffsetEvaluator(ScriptedEvaluator):
    """Add offsets from candidate IDs and request fidelity to true values."""

    def evaluate_batch(self, x, problem):
        result = super().evaluate_batch(x, problem)
        ids = np.arange(len(result.f), dtype=float)
        offset = (ids % 5.0).reshape(-1, 1)
        return EvaluationResult(
            result.f + offset,
            result.g,
            result.cv,
            candidate_ids=result.candidate_ids,
            cost=result.cost,
            noise=result.noise,
            outputs=result.outputs,
        )

    def _result(self, request, ids, problem):
        result = super()._result(request, ids, problem)
        fidelity = float(request.metadata.get("fidelity", 0) or 0)
        offset = (np.asarray(ids, dtype=float) % 5.0 + 10.0 * fidelity).reshape(-1, 1)
        return EvaluationResult(
            result.f + offset,
            result.g,
            result.cv,
            candidate_ids=result.candidate_ids,
            cost=result.cost,
            noise=result.noise,
            outputs=result.outputs,
        )


def _candidate_batch(problem):
    with _runtime(problem, _ps(problem), termination=max_gen(0)) as run:
        assert run.step() is StepStatus.ADVANCED
        return run.optimization.observation.archive.extract(np.arange(5))


# --------------------------------------------------------------- components


def test_repeated_component_validates_plans_and_normalizes_replicates() -> None:
    for bad in (0, -1, True, np.bool_(True), 1.5, "2", None):
        with pytest.raises(
            ValidationError, match="replicates must be a positive integer"
        ):
            _RepeatedEvaluationComponent(bad)
    normalized = _RepeatedEvaluationComponent(np.int64(3))
    assert normalized.replicates == 3 and type(normalized.replicates) is int
    guarded = _RepeatedEvaluationComponent(2)
    with pytest.raises(ValidationError, match="replicates must be a positive integer"):
        guarded._change_replicates(0)
    assert guarded.replicates == 2
    candidates = _candidate_batch(_problem())
    plan = normalized.plan(candidates, None)
    assert plan.completion_rule == "all_requests_completed"
    assert len(plan.requests) == 1
    request = plan.requests[0]
    assert request.candidate_ids.tolist() == _ids(candidates)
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
            _FidelityEvaluationComponent(bad)
    normalized = _FidelityEvaluationComponent(np.int64(2))
    assert normalized.fidelity == 2 and type(normalized.fidelity) is int
    candidates = _candidate_batch(_problem())
    plan = normalized.plan(candidates, None)
    assert plan.completion_rule == "all_requests_completed"
    assert len(plan.requests) == 1
    request = plan.requests[0]
    assert request.candidate_ids.tolist() == _ids(candidates)
    assert (request.replicates, request.fidelity, dict(request.metadata)) == (
        1,
        2,
        {},
    )
    empty = candidates.empty_like(capacity=0)
    assert normalized.plan(empty, None).requests == ()


def test_promotion_component_plans_continuation_and_none_case() -> None:
    candidates = _candidate_batch(_problem())
    promotion = _FidelityPromotionComponent(
        0, 1, promotion_count=1, promotion_fraction=0.25
    )
    plan = promotion.plan(candidates, None)
    assert plan.completion_rule == "fidelity_promotion"
    assert len(plan.requests) == 1
    request = plan.requests[0]
    assert request.candidate_ids.tolist() == _ids(candidates)
    assert (request.replicates, request.fidelity) == (1, 0)
    assert dict(request.metadata) == {
        "next_fidelity": 1,
        "promotion_count": 1,
        "promotion_fraction": 0.25,
    }
    plain = _FidelityPromotionComponent(2, None).plan(candidates, None)
    assert plain.completion_rule == "all_requests_completed"
    plain_request = plain.requests[0]
    assert (plain_request.replicates, plain_request.fidelity) == (1, 2)
    assert dict(plain_request.metadata) == {}
    empty = candidates.empty_like(capacity=0)
    assert promotion.plan(empty, None).requests == ()
    assert _FidelityPromotionComponent(0, None).plan(empty, None).requests == ()


def test_promotion_component_validates_strictly() -> None:
    for bad in (-1, True, np.bool_(True), 1.5, "2", None):
        with pytest.raises(
            ValidationError, match="fidelity must be a non-negative integer"
        ):
            _FidelityPromotionComponent(bad)
    for bad in (0, -1, 1, True, np.bool_(True), 1.5, "2"):
        with pytest.raises(ValidationError, match="next_fidelity must exceed fidelity"):
            _FidelityPromotionComponent(1, bad)
    for bad in (True, np.bool_(True)):
        with pytest.raises(ValidationError, match="next_fidelity must exceed fidelity"):
            _FidelityPromotionComponent(0, bad)
    for bad in (0, -1, True, np.bool_(True), 1.5, "2"):
        with pytest.raises(ValidationError, match="promotion_count must be positive"):
            _FidelityPromotionComponent(0, 1, promotion_count=bad)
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
            _FidelityPromotionComponent(0, 1, promotion_fraction=bad)
    normalized = _FidelityPromotionComponent(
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
    assert (
        _FidelityPromotionComponent(0, 1, promotion_fraction=1.0).promotion_fraction
        == 1.0
    )
    assert (
        _FidelityPromotionComponent(
            0, 1, promotion_count=None, promotion_fraction=0.5
        ).promotion_count
        is None
    )


def test_for_driver_components_transfer_settings_and_refuse_subclasses() -> None:
    first = RepeatedEvaluation(3)._for_driver()
    second = RepeatedEvaluation(3)._for_driver()
    assert type(first) is _RepeatedEvaluationComponent
    assert first is not second and first.replicates == 3
    fidelity = FidelityEvaluation(2)._for_driver()
    assert type(fidelity) is _FidelityEvaluationComponent and fidelity.fidelity == 2
    promotion = FidelityPromotion(
        0, 1, promotion_count=2, promotion_fraction=0.25
    )._for_driver()
    assert type(promotion) is _FidelityPromotionComponent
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

    for planner in (
        DerivedRepeated(2),
        DerivedFidelity(2),
        DerivedPromotion(0, 1),
    ):
        with pytest.raises(ConfigurationError, match="_for_driver"):
            planner._for_driver()


def test_direct_runs_each_planner_to_termination() -> None:
    problem = _problem()
    cases = (
        (RepeatedEvaluation(2), 16),
        (FidelityEvaluation(2), 12),
        (FidelityPromotion(0, 1, promotion_count=1), 14),
    )
    for planner, expected_fe in cases:
        evaluator = _FidelityOffsetEvaluator()
        strategy = DirectStrategy(2)._for_driver(
            algorithm=_ga(problem),
            evaluation_planner=planner._for_driver(),
        )
        with _runtime(
            problem,
            strategy,
            evaluator,
            termination=max_gen(2),
            seed=15,
        ) as run:
            assert _drive(run)[-1] is StepStatus.FINISHED
            obs = run.optimization.observation
            assert run.optimization.finish_reason == "termination"
            assert (obs.gen, obs.decision_count, obs.fe) == (2, 2, expected_fe)
            assert run.ledger.charged == expected_fe
            assert all(source == _TRUE for source in _sources(obs.archive))
            assert all(source == _TRUE for source in _sources(obs.population))
            step_requests = evaluator.submitted[1:]
            if isinstance(planner, FidelityPromotion):
                assert len(step_requests) == 4
                assert sum(len(request.candidate_ids) for request in step_requests) == 6
            elif isinstance(planner, RepeatedEvaluation):
                assert len(step_requests) == 4
                assert all(len(request.candidate_ids) == 2 for request in step_requests)
            else:
                assert len(step_requests) == 2
                assert all(
                    request.metadata.get("fidelity") == 2 for request in step_requests
                )


def test_generation_based_repeated_plans_complete_and_accept_updates() -> None:
    problem = _problem()
    evaluator = ScriptedEvaluator()
    planner = RepeatedEvaluation(2)._for_driver()
    strategy = _gb(problem, gen_ctrl=2, evaluation_planner=planner)
    with _runtime(
        problem,
        strategy,
        evaluator,
        termination=max_gen(20),
        seed=15,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
        obs = run.optimization.observation
        assert (obs.gen, obs.decision_count, obs.fe) == (3, 1, 18)
        assert [len(request.candidate_ids) for request in evaluator.submitted] == [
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
            33,
        )
        assert [len(request.candidate_ids) for request in evaluator.submitted] == [
            8,
            5,
            5,
            5,
            5,
            5,
        ]
        assert _drive(run)[-1] is StepStatus.FINISHED
        assert all(
            source == _TRUE for source in _sources(run.optimization.observation.archive)
        )


def test_generation_based_promotion_completes_inside_step() -> None:
    problem = _problem()
    evaluator = _FidelityOffsetEvaluator()
    planner = FidelityPromotion(0, 1, promotion_count=1)._for_driver()
    strategy = _gb(problem, gen_ctrl=2, evaluation_planner=planner)
    with _runtime(
        problem,
        strategy,
        evaluator,
        termination=max_gen(2),
        seed=15,
    ) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        obs = run.optimization.observation
        assert run.optimization.finish_reason == "termination"
        assert (obs.gen, obs.decision_count, obs.fe) == (3, 1, 14)
        step_requests = evaluator.submitted[1:]
        assert [len(request.candidate_ids) for request in step_requests] == [5, 1]
        assert [request.metadata.get("fidelity") for request in step_requests] == [
            0,
            1,
        ]
        assert "promotion_of" in step_requests[1].metadata
        assert all(source == _TRUE for source in _sources(obs.archive))
        assert obs.fe == run.ledger.charged


@pytest.mark.parametrize(
    ("planner", "expected_fe", "requests_per_step"),
    [
        (RepeatedEvaluation(2), 14, 2),
        (FidelityEvaluation(2), 11, 1),
    ],
    ids=["repeated", "fidelity"],
)
def test_steady_state_refills_repeated_and_fidelity_plans(
    planner, expected_fe: int, requests_per_step: int
) -> None:
    problem = _problem()
    evaluator = ScriptedEvaluator()
    strategy = SteadyStateStrategy()._for_driver(
        algorithm=_recording_ga(problem),
        evaluation_planner=planner._for_driver(),
    )
    with _runtime(
        problem,
        strategy,
        evaluator,
        termination=max_gen(3),
        seed=7,
        max_pending=2,
    ) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        obs = run.optimization.observation
        assert run.optimization.finish_reason == "termination"
        assert (obs.gen, run.optimization.decision_count, obs.fe) == (3, 3, expected_fe)
        assert run.ledger.charged == expected_fe
        assert len(evaluator.submitted) == 2 + 3 * requests_per_step
        assert len(obs.archive) == 11
        assert all(source == _TRUE for source in _sources(obs.archive))
        assert all(source == _TRUE for source in _sources(obs.population))
        if isinstance(planner, FidelityEvaluation):
            assert all(
                request.metadata.get("fidelity") == 2
                for request in evaluator.submitted[2:]
            )


@pytest.mark.parametrize("kind", ["ib", "ps"])
@pytest.mark.parametrize(
    ("planner", "expected_fe"),
    [
        (RepeatedEvaluation(2), 28),
        (FidelityEvaluation(2), 18),
        (FidelityPromotion(0, 1, promotion_count=1), 20),
    ],
    ids=["repeated", "fidelity", "promotion"],
)
def test_ib_and_ps_explicit_planners_complete_with_hooks(
    kind: str, planner, expected_fe: int
) -> None:
    problem = _problem()
    manager = _manager(recording=True)
    evaluator = _FidelityOffsetEvaluator()
    planner_component = planner._for_driver()
    if kind == "ib":
        strategy = _ib(
            problem,
            algorithm=_ga(problem),
            manager=manager,
            evaluation_planner=planner_component,
        )
    else:
        strategy = _ps(
            problem,
            algorithm=_ga(problem),
            manager=manager,
            evaluation_planner=planner_component,
            n_candidates=5,
            n_select=5,
        )
    with _runtime(
        problem,
        strategy,
        evaluator,
        termination=max_gen(2),
        seed=17,
    ) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        obs = run.optimization.observation
        assert run.optimization.finish_reason == "termination"
        assert (obs.gen, obs.decision_count, obs.fe) == (2, 2, expected_fe)
        assert run.ledger.charged == expected_fe
        assert len(obs.archive) == 18
        for collection in (obs.population, obs.archive, obs.pareto_archive):
            assert all(source == _TRUE for source in _sources(collection))
        assert manager.ends == [(1, 13), (2, 18)]
        step_requests = evaluator.submitted[1:]
        if isinstance(planner, RepeatedEvaluation):
            assert len(step_requests) == 4
            assert all(len(request.candidate_ids) == 5 for request in step_requests)
            assert all(
                "replicate" not in request.metadata
                and "plan_id" not in request.metadata
                for request in step_requests
            )
        elif isinstance(planner, FidelityPromotion):
            assert len(step_requests) == 4
            low = [r for r in step_requests if r.metadata.get("fidelity") == 0]
            high = [r for r in step_requests if r.metadata.get("fidelity") == 1]
            assert len(low) == 2 and len(high) == 2
            assert all(len(r.candidate_ids) == 5 for r in low)
            assert all(len(r.candidate_ids) == 1 for r in high)
            assert all("promotion_of" in r.metadata for r in high)
        else:
            assert len(step_requests) == 2
            assert all(
                request.metadata.get("fidelity") == 2 for request in step_requests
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


def _direct_promotion_runtime(
    problem,
    evaluator,
    *,
    n_offspring: int = 2,
    generations: int = 1,
    planner=None,
    hard_max_fe: int | None = None,
    on_failure: str | None = None,
):
    planner = FidelityPromotion(0, 1, promotion_count=1) if planner is None else planner
    strategy = DirectStrategy(n_offspring)._for_driver(
        algorithm=_ga(problem),
        evaluation_planner=planner._for_driver(),
    )
    options: dict[str, object] = {
        "initializer": FixedRows(_X.tolist()),
        "termination": max_gen(generations),
        "seed": 5,
    }
    if hard_max_fe is not None:
        options["hard_max_fe"] = hard_max_fe
    if on_failure is not None:
        options["on_failure"] = on_failure
    return _runtime(problem, strategy, evaluator, **options)


def test_repeated_charges_and_publishes_mean_in_archive_and_tell() -> None:
    problem = _problem()
    evaluator = _RequestOffsetEvaluator()
    feedback = _RecordingFeedback()
    strategy = _ib(
        problem,
        algorithm=_ga(problem),
        evaluation_planner=RepeatedEvaluation(2)._for_driver(),
        feedback_builder=feedback,
    )
    with _runtime(
        problem,
        strategy,
        evaluator,
        termination=max_gen(1),
        seed=11,
    ) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        obs = run.optimization.observation
        assert (obs.gen, obs.decision_count, obs.fe) == (1, 1, 18)
        assert run.ledger.charged == 18
        assert len(evaluator.submitted) == 3
        first, second = evaluator.submitted[1:]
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
        assert all(source == _TRUE for source in _sources(obs.archive))


def test_promotion_continuation_completes_in_step_and_combines_values() -> None:
    problem = _problem()
    evaluator = _FidelityOffsetEvaluator()
    feedback = _RecordingFeedback()
    strategy = _ib(
        problem,
        algorithm=_ga(problem),
        evaluation_planner=FidelityPromotion(0, 1, promotion_count=1)._for_driver(),
        feedback_builder=feedback,
    )
    with _runtime(
        problem,
        strategy,
        evaluator,
        termination=max_gen(1),
        seed=11,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert len(evaluator.submitted) == 1
        assert run.step() is StepStatus.ADVANCED
        assert len(evaluator.submitted) == 3
        obs = run.optimization.observation
        assert (obs.gen, run.optimization.decision_count, obs.fe) == (1, 1, 14)
        assert run.ledger.charged == 14
        low, high = evaluator.submitted[1:]
        assert low.metadata["fidelity"] == 0
        assert low.metadata["next_fidelity"] == 1
        assert low.metadata["promotion_count"] == 1
        assert low.metadata["promotion_fraction"] == 0.5
        assert high.metadata["fidelity"] == 1
        assert high.metadata["promotion_of"] == int(low.request_id)
        assert len(low.candidate_ids) == 5 and len(high.candidate_ids) == 1
        low_values = _update_f_by_id(evaluator, int(low.request_id))
        assert high.candidate_ids.tolist() == [
            min(low_values, key=low_values.__getitem__)
        ]
        promoted_id = int(high.candidate_ids[0])
        archive_values = _f_by_id(obs.archive)
        population_values = _f_by_id(obs.population)
        for candidate_id, low_value in low_values.items():
            expected = low_value + (10.0 if candidate_id == promoted_id else 0.0)
            assert archive_values[candidate_id] == pytest.approx(expected, rel=1e-12)
        assert set(population_values) <= set(archive_values)
        for candidate_id, value in population_values.items():
            if candidate_id in low_values:
                expected = low_values[candidate_id] + (
                    10.0 if candidate_id == promoted_id else 0.0
                )
                assert value == pytest.approx(expected, rel=1e-12)
        told_ids = feedback.calls[0][0]
        told = feedback.values[0]
        for candidate_id, value in zip(told_ids, told, strict=True):
            if candidate_id in low_values:
                expected = low_values[candidate_id] + (
                    10.0 if candidate_id == promoted_id else 0.0
                )
                assert value == pytest.approx(expected, rel=1e-12)
        assert all(source == _TRUE for source in _sources(obs.archive))


@pytest.mark.parametrize("maximize", [False, True])
def test_promotion_fraction_selects_ceil_rows_for_min_and_max(maximize: bool) -> None:
    problem = _max_problem() if maximize else _problem()
    direction = float(problem.direction[0])
    evaluator = _FidelityOffsetEvaluator()
    planner = FidelityPromotion(0, 1, promotion_fraction=0.5)
    with _direct_promotion_runtime(
        problem, evaluator, n_offspring=4, planner=planner
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
        assert len(evaluator.submitted) == 3
        low, high = evaluator.submitted[1:]
        assert len(low.candidate_ids) == 4
        assert len(high.candidate_ids) == 2
        assert high.metadata["fidelity"] == 1
        low_by_id = _update_f_by_id(evaluator, int(low.request_id))
        low_ids = low.candidate_ids.tolist()
        order = np.argsort(
            -direction * np.asarray([low_by_id[cid] for cid in low_ids]),
            kind="stable",
        )[:2]
        assert high.candidate_ids.tolist() == [low_ids[index] for index in order]
        archive_values = _f_by_id(run.optimization.observation.archive)
        promoted = set(high.candidate_ids.tolist())
        for candidate_id, low_value in low_by_id.items():
            expected = low_value + (10.0 if candidate_id in promoted else 0.0)
            assert archive_values[candidate_id] == pytest.approx(expected, rel=1e-12)


def test_promotion_high_failure_keeps_low_values() -> None:
    problem = _problem()
    evaluator = _FidelityOffsetEvaluator()
    evaluator.fail_requests = {3}
    with _direct_promotion_runtime(problem, evaluator) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
        obs = run.optimization.observation
        assert (obs.gen, run.optimization.decision_count, obs.fe) == (1, 1, 11)
        assert len(evaluator.submitted) == 2
        low_values = _update_f_by_id(evaluator, int(evaluator.submitted[1].request_id))
        archive_values = _f_by_id(obs.archive)
        for candidate_id, low_value in low_values.items():
            assert archive_values[candidate_id] == pytest.approx(low_value, rel=1e-12)


def test_promotion_budget_refusal_keeps_low_values() -> None:
    problem = _problem()
    evaluator = _FidelityOffsetEvaluator()
    with _direct_promotion_runtime(
        problem, evaluator, generations=3, hard_max_fe=10
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
        obs = run.optimization.observation
        assert (obs.gen, run.optimization.decision_count, obs.fe) == (1, 1, 10)
        assert run.ledger.charged == 10
        assert len(evaluator.submitted) == 2
        low_values = _update_f_by_id(evaluator, int(evaluator.submitted[1].request_id))
        archive_values = _f_by_id(obs.archive)
        for candidate_id, low_value in low_values.items():
            assert archive_values[candidate_id] == pytest.approx(low_value, rel=1e-12)
        assert run.step() is StepStatus.FINISHED
        assert run.optimization.finish_reason == "hard_max_fe"


def test_promotion_low_failure_leaves_no_true_rows() -> None:
    problem = _problem()
    evaluator = _FidelityOffsetEvaluator()
    with _direct_promotion_runtime(problem, evaluator, on_failure="skip") as run:
        assert run.step() is StepStatus.ADVANCED
        initial_ids = _ids(run.optimization.observation.archive)
        evaluator.script[2] = [("fail", 0)]
        assert run.step() is StepStatus.ADVANCED
        assert _ids(run.optimization.observation.archive) == initial_ids
        assert (
            _ids(run.optimization.observation.population)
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
        (
            lambda ids: LedgerEvaluationPlan.of(ids[:1], replicates=2),
            "evaluates 2 rows",
        ),
    ],
    ids=[
        "unknown-rule",
        "two-requests",
        "replicated-promotion",
        "missing-next",
        "over-limit",
    ],
)
def test_malformed_promotion_and_over_limit_plans_are_refused_with_no_charge(
    build, message: str
) -> None:
    problem = _problem()
    evaluator = ScriptedEvaluator()
    strategy = DirectStrategy(2)._for_driver(
        algorithm=_ga(problem),
        evaluation_planner=_ContractPlanner(build),
    )
    with _runtime(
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
    problem = _problem()
    evaluator = ScriptedEvaluator()
    strategy = DirectStrategy(2)._for_driver(
        algorithm=_ga(problem),
        evaluation_planner=_ContractPlanner(
            lambda ids: LedgerEvaluationPlan(
                requests=(
                    PlannedEvaluation(candidate_ids=ids[:1], replicates=2),
                    PlannedEvaluation(candidate_ids=ids[1:2]),
                )
            )
        ),
    )
    with _runtime(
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


def test_refill_refuses_driven_promotion_at_issue_and_public_holder() -> None:
    problem = _problem()
    public_holder = SteadyStateStrategy()._for_driver(
        algorithm=_recording_ga(problem),
        evaluation_planner=_PromotionHolder(FidelityPromotion(0, 1, promotion_count=1)),
    )
    with (
        pytest.raises(ConfigurationError, match="fidelity_promotion"),
        _runtime(problem, public_holder, ScriptedEvaluator(), max_pending=2),
    ):
        pass
    driven = SteadyStateStrategy()._for_driver(
        algorithm=_recording_ga(problem),
        evaluation_planner=FidelityPromotion(0, 1, promotion_count=1)._for_driver(),
    )
    evaluator = ScriptedEvaluator()
    with _runtime(
        problem,
        driven,
        evaluator,
        termination=max_gen(2),
        seed=7,
        max_pending=2,
    ) as runtime:
        assert _settle(runtime) is StepStatus.ADVANCED
        before = (
            runtime.ledger.charged,
            len(evaluator.submitted),
            runtime.optimization.observation.step,
            runtime.optimization.decision_count,
        )
        with pytest.raises(ConfigurationError, match="fidelity_promotion"):
            _settle(runtime)
        assert (
            runtime.ledger.charged,
            len(evaluator.submitted),
            runtime.optimization.observation.step,
            runtime.optimization.decision_count,
        ) == before


def test_repeated_reversed_arrival_matches_sync_and_does_not_reissue() -> None:
    problem = _problem()
    evaluator = _HeldRequestOffsetEvaluator(delay=0)
    strategy = DirectStrategy(2)._for_driver(
        algorithm=_ga(problem),
        evaluation_planner=RepeatedEvaluation(3)._for_driver(),
    )
    with _runtime(
        problem,
        strategy,
        evaluator,
        initializer=FixedRows(_X.tolist()),
        termination=max_gen(1),
        seed=13,
        max_pending=20,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        evaluator.hold_new = True
        assert run.step() is StepStatus.WAITING
        held_ids = list(evaluator.held)
        assert len(held_ids) == 3
        submitted = len(evaluator.submitted)
        assert run.step() is StepStatus.WAITING
        assert len(evaluator.submitted) == submitted
        release_order = list(reversed(held_ids))
        statuses = []
        for request_id in release_order:
            evaluator.release(request_id)
            statuses.append(run.step())
        assert statuses[:-1] == [StepStatus.WAITING, StepStatus.WAITING]
        assert statuses[-1] is StepStatus.ADVANCED
        update_ids = [
            int(update.request_id)
            for update in evaluator.updates
            if int(update.request_id) in set(held_ids)
        ]
        assert update_ids == release_order
        assert len(evaluator.submitted) == submitted
        assert _drive(run)[-1] is StepStatus.FINISHED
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
    sync_strategy = DirectStrategy(2)._for_driver(
        algorithm=_ga(problem),
        evaluation_planner=RepeatedEvaluation(3)._for_driver(),
    )
    with _runtime(
        problem,
        sync_strategy,
        sync_evaluator,
        initializer=FixedRows(_X.tolist()),
        termination=max_gen(1),
        seed=13,
        max_pending=20,
    ) as run:
        assert _drive(run)[-1] is StepStatus.FINISHED
        assert held_counts == (
            run.optimization.observation.gen,
            run.optimization.observation.fe,
            run.optimization.decision_count,
        )
        assert held_submissions == [
            request.candidate_ids.tolist() for request in sync_evaluator.submitted
        ]
        columns = ("x", "f", "g", "cv", "objective_source", "id")
        _same(held_population, run.optimization.observation.population, columns)
        _same(held_archive, run.optimization.observation.archive, columns)
        _same(held_pareto, run.optimization.observation.pareto_archive, columns)


@pytest.mark.parametrize(
    "fail_last", [True, False], ids=["last-arrival-fails", "first-arrival-fails"]
)
def test_repeated_replicate_failure_order_is_preserved(fail_last: bool) -> None:
    problem = _problem()
    evaluator = _HeldRequestOffsetEvaluator(delay=0)
    strategy = DirectStrategy(2)._for_driver(
        algorithm=_ga(problem),
        evaluation_planner=RepeatedEvaluation(2)._for_driver(),
    )
    with _runtime(
        problem,
        strategy,
        evaluator,
        initializer=FixedRows(_X.tolist()),
        termination=max_gen(1),
        seed=17,
        max_pending=20,
        on_failure="skip",
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        submitted = len(evaluator.submitted)
        initial_ids = _ids(run.optimization.observation.archive)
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
        assert run.optimization.observation.fe == 12
        if fail_last:
            assert _ids(run.optimization.observation.archive) == initial_ids
        else:
            assert len(run.optimization.observation.archive) > len(initial_ids)
            success_id = next(value for value in held_ids if value != fail_id)
            success_values = _update_f_by_id(evaluator, success_id)
            archive_values = _f_by_id(run.optimization.observation.archive)
            for candidate_id, value in success_values.items():
                assert archive_values[candidate_id] == pytest.approx(value, rel=1e-12)


def test_tell_failure_retry_does_not_charge_twice() -> None:
    problem = _problem()
    algorithm = _ga(problem, cls=_RecordingGA)
    algorithm.fail_tell_at = [1]
    evaluator = ScriptedEvaluator()
    strategy = _ib(
        problem,
        algorithm=algorithm,
        evaluation_planner=RepeatedEvaluation(2)._for_driver(),
    )
    with _runtime(
        problem,
        strategy,
        evaluator,
        termination=max_gen(2),
        seed=59,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        population = _ids(run.optimization.observation.population)
        archive_len = len(run.optimization.observation.archive)
        with pytest.raises(RuntimeError, match="the feedback was refused"):
            run.step()
        assert (run.ledger.charged, len(evaluator.submitted)) == (18, 3)
        assert _ids(run.optimization.observation.population) == population
        assert len(run.optimization.observation.archive) == archive_len
        assert run.step() is StepStatus.ADVANCED
        assert (run.ledger.charged, len(evaluator.submitted)) == (18, 3)
        assert len(run.optimization.observation.archive) == archive_len + 5
        assert len(algorithm.tells) == 2
        assert all(
            source == _TRUE for source in _sources(run.optimization.observation.archive)
        )


def test_replicates_runtime_update_changes_plans_and_invalid_values_are_atomic() -> (
    None
):
    problem = _problem()
    evaluator = ScriptedEvaluator()
    planner = RepeatedEvaluation(2)._for_driver()
    strategy = DirectStrategy(2)._for_driver(
        algorithm=_ga(problem),
        evaluation_planner=planner,
    )
    with _runtime(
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
            14,
            1,
        )
        assert len(evaluator.submitted) == 4
        assert all(
            len(request.candidate_ids) == 2 for request in evaluator.submitted[1:]
        )
    for bad in (0, -1, True, np.bool_(True), 1.5, "2", None):
        problem = _problem()
        evaluator = ScriptedEvaluator()
        planner = RepeatedEvaluation(2)._for_driver()
        strategy = DirectStrategy(2)._for_driver(
            algorithm=_ga(problem),
            evaluation_planner=planner,
        )
        with _runtime(
            problem,
            strategy,
            evaluator,
            termination=max_gen(3),
            seed=5,
        ) as run:
            assert run.step() is StepStatus.ADVANCED
            run.request(
                SetParameter(
                    Position.parse("strategy.evaluation_planner"), "replicates", bad
                )
            )
            with pytest.raises(ReplacementRejectedError) as raised:
                run.step()
            assert raised.value.recoverable is False and run.fatal is True
            assert raised.value.diagnostics[0].code == "parameter_change_refused"
            assert planner.replicates == 2
            assert run.ledger.charged == 8 and len(evaluator.submitted) == 1
    problem = _problem()
    evaluator = ScriptedEvaluator()
    planner = RepeatedEvaluation(2)._for_driver()
    strategy = DirectStrategy(2)._for_driver(
        algorithm=_ga(problem),
        evaluation_planner=planner,
    )
    with _runtime(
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
        assert run.optimization.observation.fe == 16
        assert len(evaluator.submitted) == 5


def test_waiting_step_applies_queued_replicate_update_after_open_plan() -> None:
    problem = _problem()
    evaluator = _HeldEvaluator()
    planner = RepeatedEvaluation(2)._for_driver()
    strategy = DirectStrategy(2)._for_driver(
        algorithm=_ga(problem),
        evaluation_planner=planner,
    )
    with _runtime(
        problem,
        strategy,
        evaluator,
        initializer=FixedRows(_X.tolist()),
        termination=max_gen(4),
        seed=7,
        max_pending=20,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        evaluator.hold_new = True
        assert run.step() is StepStatus.WAITING
        held_ids = list(evaluator.held)
        assert len(held_ids) == 2
        run.request(
            SetParameter(Position.parse("strategy.evaluation_planner"), "replicates", 3)
        )
        for request_id in held_ids:
            evaluator.release(request_id)
        evaluator.hold_new = False
        status = run.step()
        assert status is StepStatus.ADVANCED
        assert planner.replicates == 2
        assert run.optimization.observation.fe == 12
        assert len(evaluator.submitted) == 10
        assert run.step() is StepStatus.ADVANCED
        assert planner.replicates == 3
        assert run.optimization.observation.fe == 18
        assert len(evaluator.submitted) == 13


def test_planner_replacement_ib_ps_switch_and_role_refusals() -> None:
    problem = _problem()
    evaluator = ScriptedEvaluator()
    strategy = _ib(
        problem,
        algorithm=_ga(problem),
        evaluation_planner=RepeatedEvaluation(2)._for_driver(),
    )
    with _runtime(
        problem,
        strategy,
        evaluator,
        termination=max_gen(5),
        seed=71,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
        assert (run.optimization.observation.gen, run.ledger.charged) == (1, 18)
        replacement_planner = FidelityEvaluation(2)._for_driver()
        run.request(
            ReplaceComponent(
                run.tree.position_of(strategy.evaluation_planner),
                replacement_planner,
            )
        )
        assert run.step() is StepStatus.ADVANCED
        assert strategy.evaluation_planner is replacement_planner
        assert (run.optimization.observation.gen, run.ledger.charged) == (2, 23)
        assert evaluator.submitted[-1].metadata.get("fidelity") == 2
        replacement_ps = _ps(
            problem,
            algorithm=_ga(problem),
            evaluation_planner=FidelityPromotion(0, 1, promotion_count=1)._for_driver(),
            n_candidates=5,
            n_select=5,
        )
        run.request(ReplaceComponent(run.tree.position_of(strategy), replacement_ps))
        assert run.step() is StepStatus.ADVANCED
        assert run.optimization.root.strategy is replacement_ps
        assert (run.optimization.observation.gen, run.ledger.charged) == (3, 29)
        assert evaluator.submitted[-1].metadata.get("fidelity") == 1
        assert "promotion_of" in evaluator.submitted[-1].metadata
    for planner in (
        RepeatedEvaluation(2),
        FidelityEvaluation(2),
        FidelityPromotion(0, 1),
    ):
        with pytest.raises(ConfigurationError, match="does not carry that role"):
            DirectStrategy(2)._for_driver(
                algorithm=_ga(problem),
                evaluation_planner=planner,
            )
        with pytest.raises(ConfigurationError, match="does not carry that role"):
            _ib(problem, evaluation_planner=planner)


def _public_direct(problem, planner, evaluator, generations: int):
    return (
        PublicOptimizer(problem, seed=11)
        .set_initializer(RandomInitializer(8, 5, seed=11))
        .set_algorithm(
            GA(
                _MeanCrossover(),
                _ShiftMutation(),
                SequentialSelection(),
                TruncationSelection(),
            )
        )
        .set_strategy(DirectStrategy(2))
        .set_evaluator(evaluator)
        .set_evaluation_planner(planner)
        .set_feedback_builder(TrueOnlyFeedback())
        .set_termination(Termination(max_gen(generations)))
    )


@pytest.mark.parametrize(
    "planner",
    [RepeatedEvaluation(2), FidelityEvaluation(2)],
    ids=["repeated", "fidelity"],
)
def test_public_and_driven_repeated_and_fidelity_match_on_fixed_inputs(
    monkeypatch, planner
) -> None:
    problem = _problem()
    _fixed(monkeypatch)
    public_evaluator = _CandidateOffsetEvaluator()
    public_optimizer = _public_direct(problem, planner, public_evaluator, 2)
    iterator = public_optimizer.iterate()
    driven_evaluator = _CandidateOffsetEvaluator()
    initializer = FixedRows(_X.tolist())
    initializer.n_init_population = 5
    strategy = DirectStrategy(2)._for_driver(
        algorithm=_ga(problem, deterministic=True),
        evaluation_planner=planner._for_driver(),
    )
    with _runtime(
        problem,
        strategy,
        driven_evaluator,
        initializer=initializer,
        termination=max_gen(2),
        seed=11,
    ) as run:
        columns = ("x", "f", "g", "cv", "objective_source", "id")
        for _ in range(3):
            public = next(iterator)
            assert run.step() is StepStatus.ADVANCED
            driven = run.optimization.observation
            assert (
                public.step,
                public.gen,
                public.fe,
                public.decision_count,
            ) == (
                driven.step,
                driven.gen,
                driven.fe,
                driven.decision_count,
            )
            for name in ("population", "archive", "pareto_archive"):
                _same(getattr(public, name), getattr(driven, name), columns)
        assert run.step() is StepStatus.FINISHED
        assert run.optimization.finish_reason == "termination"
        assert [r.candidate_ids.tolist() for r in public_evaluator.submitted] == [
            r.candidate_ids.tolist() for r in driven_evaluator.submitted[1:]
        ]


def test_public_and_driven_promotion_match_each_generation_and_run_end_differs(
    monkeypatch,
) -> None:
    problem = _problem()
    _fixed(monkeypatch)
    public_evaluator = _CandidateOffsetEvaluator()
    public_optimizer = _public_direct(
        problem,
        FidelityPromotion(0, 1, promotion_count=1),
        public_evaluator,
        2,
    )
    iterator = public_optimizer.iterate()
    driven_evaluator = _CandidateOffsetEvaluator()
    initializer = FixedRows(_X.tolist())
    initializer.n_init_population = 5
    strategy = DirectStrategy(2)._for_driver(
        algorithm=_ga(problem, deterministic=True),
        evaluation_planner=FidelityPromotion(0, 1, promotion_count=1)._for_driver(),
    )
    with _runtime(
        problem,
        strategy,
        driven_evaluator,
        initializer=initializer,
        termination=max_gen(2),
        seed=11,
    ) as run:
        columns = ("x", "f", "g", "cv", "objective_source", "id")
        driven_states = []
        for _ in range(2):
            public = next(iterator)
            assert run.step() is StepStatus.ADVANCED
            driven = run.optimization.observation
            driven_states.append(driven)
            assert (
                public.step,
                public.gen,
                public.fe,
                public.decision_count,
            ) == (
                driven.step,
                driven.gen,
                driven.fe,
                driven.decision_count,
            )
            for name in ("population", "archive", "pareto_archive"):
                _same(getattr(public, name), getattr(driven, name), columns)
        with pytest.raises(StopIteration) as stopped:
            next(iterator)
        public_final = stopped.value.value
        assert run.step() is StepStatus.ADVANCED
        driven_states.append(run.optimization.observation)
        assert run.step() is StepStatus.FINISHED
        assert run.optimization.finish_reason == "termination"
        assert [r.candidate_ids.tolist() for r in public_evaluator.submitted[:2]] == [
            r.candidate_ids.tolist() for r in driven_evaluator.submitted[1:3]
        ]
        assert (public_final.gen, public_final.fe) == (2, 11)
        assert (driven_states[-1].gen, driven_states[-1].fe) == (2, 14)
        assert len(public_evaluator.submitted) == 3
        assert public_evaluator.submitted[-1].metadata["fidelity"] == 0
        assert (
            sum(
                request.metadata.get("fidelity") == 1
                for request in public_evaluator.submitted
            )
            == 1
        )
        assert driven_evaluator.submitted[-1].metadata["fidelity"] == 1
        assert "promotion_of" in driven_evaluator.submitted[-1].metadata
        assert (
            sum(
                request.metadata.get("fidelity") == 1
                for request in driven_evaluator.submitted
            )
            == 2
        )

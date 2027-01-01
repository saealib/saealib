"""The pre-selection strategy and top-k planner on the driven runtime."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from _support.collection_helpers import (
    SURROGATE_SOURCE_CODE,
    TRUE_SOURCE_CODE,
    UNKNOWN_SOURCE_CODE,
    assert_same_collection_rows,
    assert_same_collections,
    collection_ids,
    objective_source_codes,
)
from _support.component_fakes import (
    EmptyGA,
    FaultyGlobalManager,
    FaultyRBF,
    RecordingComparison,
    ScalingEncoder,
)
from _support.driven_runtimes import strategy_runtime_context
from _support.evaluation_plans import ContractPlanner, EmptyPlan
from _support.feedback_fixtures import RecordingFeedback, UnknownCandidateFeedback
from _support.narrowing import root_strategy
from _support.problems import (
    linear_permutation_problem,
    maximised_sphere_problem,
    missing_encoder_problem,
    optional_constraint_sphere_problem,
    short_sequence_problem,
)
from _support.recording_strategies import RecordingGA, RecordingSwarm
from _support.run_copies import run_copy
from _support.runtime_control import drive_limited
from _support.scripted_evaluators import (
    HeldEvaluator,
    PartialScriptedEvaluator,
    ReversedDelivery,
    ScriptedEvaluator,
)
from _support.sticky import StickyList
from _support.strategy_builders import (
    baseline_ga,
    configured_swarm,
    encoder_diagnostics,
    individual_strategy,
    partial_population_pso,
    preparation_errors,
    preselection_strategy,
    rbf_surrogate_manager,
    tournament_genome_algorithm,
)
from _support.warnings import allows_skipped_evaluation

from saealib import (
    PSO,
    IndividualBasedStrategy,
    PreSelectionStrategy,
    SerialEvaluator,
    max_gen,
)
from saealib.acquisition import (
    AcquisitionFunction,
    AcquisitionResult,
    CompositeAcquisition,
    CORSDistance,
    LowerConfidenceBound,
    MeanPrediction,
    ProductOfFeasibility,
    WinRateAcquisition,
    gp_ucb_beta_schedule,
)
from saealib.component.position import Position
from saealib.diagnostics import Severity
from saealib.evaluation_planner import (
    EvaluateAll,
    TopKEvaluation,
    _StrategyTopKPlanner,
)
from saealib.exceptions import (
    ConfigurationError,
    ReplacementRejectedError,
    ValidationError,
)
from saealib.execution._ledger import EvaluationPlan as LedgerEvaluationPlan
from saealib.execution._ledger import PlannedEvaluation
from saealib.execution.commit import ReplaceComponent, SetParameter
from saealib.execution.driving import (
    ProposalResults,
    StepStatus,
)
from saealib.feedback import (
    MixedFeedback,
    NoFeedback,
    TrueOnlyFeedback,
)
from saealib.initializer import GenomeInitializer
from saealib.initializer import RandomInitializer as DrivenRandom
from saealib.population import Population, PopulationAttribute
from saealib.surrogate import (
    RBFSurrogate,
    SklearnGPRSurrogate,
    SklearnRFCClassificationSurrogate,
)
from saealib.surrogate.manager import (
    CompositeSurrogateManager,
    GlobalSurrogateManager,
    LocalSurrogateManager,
    PairwiseSurrogateManager,
    product_combine,
)
from saealib.surrogate.prediction import SurrogatePrediction
from saealib.surrogate.rbf_kernel import GaussianKernel
from saealib.surrogate.training_set import (
    ConstraintObjectiveSet,
    FeasibilityClassificationSet,
    KNNObjectiveSet,
    TopKBipartitionSet,
)


class _ScoreAcquisition(AcquisitionFunction):
    accepts = ()
    requires_uncertainty = False
    direction_sensitive = False

    def __init__(self, scores: list[float]) -> None:
        self.scores = np.asarray(scores, dtype=np.float64)

    def evaluate(  # ty: ignore[incompatible-method-override]
        self,
        candidates_x,
        prediction,
        archive,
        rng=None,
        *,
        prepared=None,
    ) -> AcquisitionResult:
        del candidates_x, prediction, archive, rng, prepared
        return AcquisitionResult(scores=self.scores.copy())


class _RecordingCORS(CORSDistance):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.prepared: list[tuple[int, float]] = []

    def prepare(self, archive, rng=None):  # ty: ignore[incompatible-method-override]
        reference = super().prepare(archive, rng=rng)
        self.prepared.append((self.progress.decision_count, reference.beta))
        return reference

    reads = ("progress.decision_count", "progress.step", "progress.fe", "progress.gen")


def _recording_swarm(problem) -> RecordingSwarm:
    return configured_swarm(problem, cls=RecordingSwarm)


def test_topk_component_validates_selects_stable_ties_and_empty_plans() -> None:
    problem = optional_constraint_sphere_problem()
    with strategy_runtime_context(
        problem, preselection_strategy(problem), termination=max_gen(0)
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        candidates = run.optimization.observation.archive.extract(np.arange(5))
    for bad in (-1, True, np.bool_(True), 1.5, "3", None):
        with pytest.raises(ValidationError):
            TopKEvaluation(bad)
        with pytest.raises(ValidationError):
            TopKEvaluation(bad)
    normalized = TopKEvaluation(np.int64(2))
    assert normalized.k == 2 and type(normalized.k) is int
    assert TopKEvaluation(0).k == 0
    planner = TopKEvaluation(2, sanitize_nonfinite=True)
    assert planner.sanitize_nonfinite is True
    scores = AcquisitionResult(
        scores=np.array([1.0, np.nan, 3.0, 2.0, 0.5], dtype=np.float64)
    )
    assert planner.plan(candidates, scores).requests[0].candidate_ids.tolist() == [
        collection_ids(candidates)[2],
        collection_ids(candidates)[3],
    ]
    assert planner.plan(candidates, scores, k=3).requests[0].candidate_ids.tolist() == [
        collection_ids(candidates)[2],
        collection_ids(candidates)[3],
        collection_ids(candidates)[0],
    ]
    with pytest.raises(ValidationError, match="non-negative"):
        planner.plan(candidates, scores, k=-1)
    tied = AcquisitionResult(
        scores=np.array([1.0, 5.0, 5.0, 5.0, 2.0], dtype=np.float64)
    )
    assert planner.plan(candidates, tied).requests[0].candidate_ids.tolist() == [
        collection_ids(candidates)[1],
        collection_ids(candidates)[2],
    ]
    assert TopKEvaluation(0).plan(candidates, tied).requests == ()
    with pytest.raises(ValidationError):
        TopKEvaluation(2, sanitize_nonfinite=False).plan(candidates, scores)
    with pytest.raises(ValidationError, match="within the score vector"):
        TopKEvaluation(6).plan(candidates, tied)
    empty = candidates.empty_like(capacity=0)
    assert planner.plan(empty, None).requests == ()
    assert _StrategyTopKPlanner(2).plan(empty, None).requests == ()


def test_pre_selection_assembly_roles_fresh_defaults_and_subclass_refusal() -> None:
    problem = optional_constraint_sphere_problem()

    def build(*, n_candidates=10, n_select=3, planner=None):
        return PreSelectionStrategy(
            n_candidates,
            n_select,
            algorithm=baseline_ga(problem),
            surrogate_manager=rbf_surrogate_manager(),
            acquisition=MeanPrediction(),
            evaluation_planner=planner,
        )

    with pytest.raises(ConfigurationError, match="PreSelectionStrategy"):
        PreSelectionStrategy(
            10,
            3,
            algorithm=baseline_ga(problem),
            surrogate_manager=object(),
            acquisition=MeanPrediction(),
        )
    with pytest.raises(ConfigurationError, match="evaluation_planner"):
        build(planner=object())
    with pytest.raises(ConfigurationError, match="algorithm"):
        PreSelectionStrategy(
            10,
            3,
            algorithm=object(),
            surrogate_manager=rbf_surrogate_manager(),
            acquisition=MeanPrediction(),
        )
    with pytest.raises(ConfigurationError, match="acquisition"):
        PreSelectionStrategy(
            10,
            3,
            algorithm=baseline_ga(problem),
            surrogate_manager=rbf_surrogate_manager(),
            acquisition=object(),
        )
    with pytest.raises(ConfigurationError, match="feedback"):
        PreSelectionStrategy(
            10,
            3,
            algorithm=baseline_ga(problem),
            surrogate_manager=rbf_surrogate_manager(),
            acquisition=MeanPrediction(),
            feedback_builder=object(),
        )
    for bad in (0, -1, True, np.bool_(True), 1.5, "3", None, np.nan, np.inf):
        with pytest.raises(ValidationError):
            build(n_candidates=bad)
        with pytest.raises(ValidationError):
            build(n_select=bad)
        with pytest.raises(ValidationError):
            build(n_candidates=bad, planner=TopKEvaluation(2))
        with pytest.raises(ValidationError):
            build(n_select=bad, planner=TopKEvaluation(2))
    normalized = build(n_candidates=np.int64(5), n_select=np.int64(2))
    assert normalized.n_candidates == 5 and type(normalized.n_candidates) is int
    assert normalized.n_select == 2 and type(normalized.n_select) is int
    capped = build(n_candidates=3, n_select=5)
    assert capped.n_select == 5 and capped.evaluation_planner.k == 3
    first, second = build(n_candidates=7, n_select=2), build(n_candidates=7, n_select=2)
    assert first.evaluation_planner is not second.evaluation_planner
    assert isinstance(first.evaluation_planner, _StrategyTopKPlanner)
    assert first.evaluation_planner.k == 2
    assert first.evaluation_planner.sanitize_nonfinite is True
    assert first.feedback_builder is not second.feedback_builder
    assert isinstance(first.feedback_builder, TrueOnlyFeedback)
    assert first.supports_async_refill is False
    assert first.completion == "complete_batch"
    assert not hasattr(first, "contract")
    planner, builder = EvaluateAll(), RecordingFeedback()
    kept = build(planner=planner)
    assert kept.evaluation_planner is planner
    kept_feedback = PreSelectionStrategy(
        10,
        3,
        algorithm=baseline_ga(problem),
        surrogate_manager=rbf_surrogate_manager(),
        acquisition=MeanPrediction(),
        feedback_builder=builder,
    )
    assert kept_feedback.feedback_builder is builder

    class DerivedStrategy(PreSelectionStrategy):
        pass

    class DerivedPlanner(TopKEvaluation):
        pass

    derived = DerivedStrategy(
        10,
        3,
        algorithm=baseline_ga(problem),
        surrogate_manager=rbf_surrogate_manager(),
        acquisition=MeanPrediction(),
    )
    assert isinstance(derived, DerivedStrategy)
    planner = DerivedPlanner(2)
    assert build(planner=planner).evaluation_planner is planner


def test_builtin_ga_rbf_run_completes_with_counts_and_generation_end() -> None:
    problem = optional_constraint_sphere_problem()
    manager = rbf_surrogate_manager(recording=True)
    strategy = preselection_strategy(problem, manager=manager)
    with strategy_runtime_context(
        problem,
        strategy,
        evaluator=SerialEvaluator(),
        initializer=DrivenRandom(8, 5),
        termination=max_gen(3),
        seed=17,
    ) as run:
        counters = []
        for _ in range(4):
            assert run.step() is StepStatus.ADVANCED
            counters.append(
                (
                    run.optimization.observation.gen,
                    run.optimization.decision_count,
                    run.ledger.charged,
                    len(run.optimization.observation.archive),
                )
            )
        assert counters == [
            (0, 0, 8, 8),
            (1, 1, 11, 11),
            (2, 2, 14, 14),
            (3, 3, 17, 17),
        ]
        assert (
            run.step() is StepStatus.FINISHED
            and run.optimization.finish_reason == "termination"
        )
        obs = run.optimization.observation
        for collection in (obs.population, obs.archive, obs.pareto_archive):
            assert all(
                source == TRUE_SOURCE_CODE
                for source in objective_source_codes(collection)
            )
    diagnostic = encoder_diagnostics(strategy, problem)
    assert len(diagnostic) == 1
    assert (diagnostic[0].code, diagnostic[0].severity) == (
        "feature_encoder_default_selected",
        Severity.INFO,
    )
    assert diagnostic[0].path == Position.parse("strategy")
    assert "framework default" in diagnostic[0].message
    assert manager.ends == [(1, 11), (2, 14), (3, 17)]


def test_cors_local_composite_and_pairwise_managers_complete() -> None:
    problem = optional_constraint_sphere_problem()
    acquisition = _RecordingCORS(delta=1.0, search_pattern=(0.9, 0.4, 0.0))
    strategy = preselection_strategy(
        problem, n_candidates=8, n_select=1, acquisition=acquisition
    )
    with strategy_runtime_context(
        problem, strategy, termination=max_gen(4), seed=7
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        obs = run.optimization.observation
        assert (obs.gen, obs.fe, obs.decision_count) == (4, 12, 4)
        assert all(
            source == TRUE_SOURCE_CODE for source in objective_source_codes(obs.archive)
        )
    assert acquisition.prepared == [(0, 0.9), (1, 0.4), (2, 0.0), (3, 0.9)]
    local = LocalSurrogateManager(RBFSurrogate(GaussianKernel()), KNNObjectiveSet(3))
    with strategy_runtime_context(
        problem,
        preselection_strategy(problem, manager=local),
        termination=max_gen(2),
        seed=7,
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        assert run.ledger.charged == 14
        assert all(
            source == TRUE_SOURCE_CODE
            for source in objective_source_codes(run.optimization.observation.archive)
        )
    constrained = optional_constraint_sphere_problem(constrained=True)
    composite = CompositeSurrogateManager(
        {
            "objective": GlobalSurrogateManager(SklearnGPRSurrogate()),
            "constraint": GlobalSurrogateManager(
                SklearnGPRSurrogate(), ConstraintObjectiveSet()
            ),
            "feasibility": GlobalSurrogateManager(
                SklearnRFCClassificationSurrogate(n_estimators=4, random_state=0),
                FeasibilityClassificationSet(),
            ),
        }
    )
    combined = CompositeAcquisition(
        {
            "objective": MeanPrediction(),
            "constraint": ProductOfFeasibility(),
            "feasibility": MeanPrediction(),
        },
        combine_fn=product_combine,
    )
    with strategy_runtime_context(
        constrained,
        preselection_strategy(constrained, manager=composite, acquisition=combined),
        termination=max_gen(2),
        seed=7,
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        obs = run.optimization.observation
        for collection in (obs.population, obs.archive, obs.pareto_archive):
            assert all(
                source == TRUE_SOURCE_CODE
                for source in objective_source_codes(collection)
            )
            for row in range(len(collection)):
                expected = float(np.sum(collection.get_array("x")[row]))
                assert collection.get_array("g")[row, 0] == pytest.approx(expected)
                assert collection.get_array("cv")[row] == pytest.approx(
                    max(0.0, expected)
                )
    pairwise = PairwiseSurrogateManager(RecordingComparison())
    with strategy_runtime_context(
        problem,
        preselection_strategy(
            problem,
            n_candidates=8,
            n_select=2,
            manager=pairwise,
            acquisition=WinRateAcquisition(),
        ),
        termination=max_gen(1),
        seed=7,
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        assert run.ledger.charged == 10
        obs = run.optimization.observation
        for collection in (obs.population, obs.archive, obs.pareto_archive):
            assert all(
                source == TRUE_SOURCE_CODE
                for source in objective_source_codes(collection)
            )
        assert np.isfinite(obs.population.get_array("f")).all()


def test_pso_tell_rules_and_candidate_pool_cap() -> None:
    problem = optional_constraint_sphere_problem()
    evaluator = ScriptedEvaluator()
    manager = rbf_surrogate_manager(recording=True)
    swarm = _recording_swarm(problem)
    with strategy_runtime_context(
        problem,
        preselection_strategy(
            problem,
            algorithm=swarm,
            manager=manager,
            n_candidates=10,
            n_select=2,
        ),
        evaluator,
        termination=max_gen(1),
        seed=23,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        before = collection_ids(run.optimization.observation.population)
        assert run.step() is StepStatus.ADVANCED
        assert swarm.tells == 1
        population = run.optimization.observation.population
        assert set(before).isdisjoint(collection_ids(population))
        assert np.isnan(population.f).sum() == 3
        assert len(evaluator.submitted[1].candidate_ids) == 2
        assert sorted(objective_source_codes(population)) == [
            *[TRUE_SOURCE_CODE] * 2,
            *[UNKNOWN_SOURCE_CODE] * 3,
        ]
        assert len(run.optimization.observation.archive) == 10
        assert manager.ends == [(1, 10)]
    swarm = _recording_swarm(problem)
    with strategy_runtime_context(
        problem,
        preselection_strategy(
            problem,
            algorithm=swarm,
            n_candidates=10,
            n_select=2,
            feedback_builder=MixedFeedback(),
        ),
        termination=max_gen(1),
        seed=23,
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        assert swarm.tells == 1
        pop = run.optimization.observation.population
        assert len(pop) == 5 and set(objective_source_codes(pop)) == {
            TRUE_SOURCE_CODE,
            SURROGATE_SOURCE_CODE,
        }
    for n_candidates, n_select in ((20, 8), (3, 5)):
        evaluator = ScriptedEvaluator()
        swarm = _recording_swarm(problem)
        with strategy_runtime_context(
            problem,
            preselection_strategy(
                problem,
                algorithm=swarm,
                n_candidates=n_candidates,
                n_select=n_select,
            ),
            evaluator,
            termination=max_gen(1),
            seed=23,
        ) as run:
            assert run.step() is StepStatus.ADVANCED
            before = collection_ids(run.optimization.observation.population)
            assert run.step() is StepStatus.ADVANCED
            assert run.ledger.charged == 13
            assert len(evaluator.submitted[1].candidate_ids) == 5
            assert swarm.tells == 1
            pop = run.optimization.observation.population
            assert set(objective_source_codes(pop)) == {TRUE_SOURCE_CODE}
            assert len(pop) == 5
            assert collection_ids(pop) != before
            assert all(
                source == TRUE_SOURCE_CODE
                for source in objective_source_codes(
                    run.optimization.observation.archive
                )
            )


def test_topk_selection_cap_zero_plan_and_nonfinite_scores() -> None:
    problem = optional_constraint_sphere_problem()
    evaluator = ScriptedEvaluator()
    tied = preselection_strategy(
        problem,
        n_candidates=6,
        n_select=3,
        acquisition=_ScoreAcquisition([1.0, 5.0, 5.0, 5.0, 2.0, 5.0]),
    )
    with strategy_runtime_context(
        problem, tied, evaluator, termination=max_gen(1), seed=11
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        assert evaluator.submitted[1].candidate_ids.tolist() == [9, 10, 11]
    evaluator = ScriptedEvaluator()
    capped = preselection_strategy(problem, n_candidates=6, n_select=16)
    with strategy_runtime_context(
        problem, capped, evaluator, termination=max_gen(1), seed=11
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        assert len(evaluator.submitted[1].candidate_ids) == 6
        assert run.ledger.charged == 14
    evaluator = ScriptedEvaluator()
    nan_scores = [np.nan, 2.0, -np.inf, 5.0, np.inf, 1.0]
    sanitized = preselection_strategy(
        problem,
        n_candidates=6,
        n_select=2,
        acquisition=_ScoreAcquisition(nan_scores),
    )
    with strategy_runtime_context(
        problem, sanitized, evaluator, termination=max_gen(1), seed=11
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        assert evaluator.submitted[1].candidate_ids.tolist() == [11, 9]
    strict = preselection_strategy(
        problem,
        n_candidates=6,
        n_select=2,
        acquisition=_ScoreAcquisition(nan_scores),
        evaluation_planner=TopKEvaluation(2, sanitize_nonfinite=False),
    )
    with strategy_runtime_context(
        problem, strict, termination=max_gen(2), seed=11
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        with pytest.raises(ValidationError, match="finite"):
            run.step()
        assert run.ledger.charged == 8
    evaluator = ScriptedEvaluator()
    manager = rbf_surrogate_manager(recording=True)
    algorithm = baseline_ga(problem, cls=RecordingGA)
    zero = preselection_strategy(
        problem,
        algorithm=algorithm,
        n_candidates=6,
        n_select=2,
        manager=manager,
        evaluation_planner=TopKEvaluation(0),
    )
    with strategy_runtime_context(
        problem, zero, evaluator, termination=max_gen(1), seed=11
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        obs = run.optimization.observation
        assert (obs.gen, obs.fe, obs.decision_count) == (1, 8, 0)
        assert algorithm.tells == []
        assert len(obs.archive) == 8
        assert len(evaluator.submitted) == 1
        assert manager.ends == [(1, 8)]
    too_large = preselection_strategy(
        problem,
        n_candidates=4,
        n_select=2,
        evaluation_planner=TopKEvaluation(5),
    )
    with strategy_runtime_context(
        problem, too_large, termination=max_gen(2), seed=11
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        with pytest.raises(ValidationError, match="within the score vector"):
            run.step()
        assert run.ledger.charged == 8 and run.optimization.decision_count == 0


@pytest.mark.parametrize("kind", ["ga", "pso"])
def test_split_reversed_and_streaming_partial_match_sync(kind: str) -> None:
    observations = []
    for mode in ("sync", "reversed", "partial"):
        problem = optional_constraint_sphere_problem()
        algorithm = baseline_ga(problem) if kind == "ga" else PSO()
        evaluator = {
            "sync": SerialEvaluator(),
            "reversed": ReversedDelivery(),
            "partial": PartialScriptedEvaluator(),
        }[mode]
        manager = rbf_surrogate_manager(recording=True)
        n_select = 3 if kind == "ga" else 5
        with strategy_runtime_context(
            problem,
            preselection_strategy(
                problem,
                algorithm=algorithm,
                manager=manager,
                n_candidates=10,
                n_select=n_select,
            ),
            evaluator,
            termination=max_gen(1),
            seed=23,
            **({"max_pending": 2} if mode == "reversed" else {}),
        ) as run:
            if mode == "reversed":
                assert isinstance(evaluator, ReversedDelivery)
                assert run.step() is StepStatus.ADVANCED
                evaluator.reverse = True
                assert drive_limited(run)[-1] is StepStatus.FINISHED
                assert evaluator.delivered == [1, 2, 4, 3]
            else:
                assert drive_limited(run)[-1] is StepStatus.FINISHED
            obs = run.optimization.observation
            assert (obs.fe, obs.decision_count) == (
                8 + n_select,
                1,
            )
            assert len(obs.archive) > 8
            assert manager.ends == [(1, len(obs.archive))]
            observations.append(obs)
    for other in observations[1:]:
        for name in ("population", "archive", "pareto_archive"):
            assert_same_collection_rows(
                getattr(observations[0], name),
                getattr(other, name),
                ("x", "f", "g", "cv", "objective_source", "id"),
            )


@pytest.mark.parametrize("kind", ["ga", "pso"])
def test_hard_budget_keeps_candidate_pool_for_default_planner(kind: str) -> None:
    problem = optional_constraint_sphere_problem()
    log: list[np.ndarray] = StickyList([])
    surrogate = FaultyRBF(GaussianKernel(), log=log)
    algorithm = baseline_ga(problem, cls=RecordingGA) if kind == "ga" else PSO()
    evaluator = ScriptedEvaluator()
    with strategy_runtime_context(
        problem,
        preselection_strategy(
            problem,
            algorithm=algorithm,
            manager=rbf_surrogate_manager(surrogate),
            n_candidates=10,
            n_select=3,
        ),
        evaluator,
        termination=max_gen(5),
        seed=11,
        hard_max_fe=9,
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        obs = run.optimization.observation
        assert obs.finish_reason == "hard_max_fe"
        assert obs.fe == 8 and len(obs.archive) == 8
        assert len(evaluator.submitted) == 1
        assert log[-1].shape[0] == (10 if kind == "ga" else 5)
        if kind == "ga":
            assert algorithm.asks == [10]


def test_explicit_planner_refusals_before_issuing() -> None:
    problem = optional_constraint_sphere_problem()
    refusals = [
        (
            lambda ids: LedgerEvaluationPlan(
                requests=(PlannedEvaluation(candidate_ids=ids[:1]),),
                completion_rule="other",
            ),
            "completion rule cannot be",
        ),
        (
            lambda ids: LedgerEvaluationPlan(
                requests=(PlannedEvaluation(candidate_ids=ids[:1]),),
                completion_rule="fidelity_promotion",
            ),
            "next_fidelity",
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
    ]
    for build, message in refusals:
        evaluator = ScriptedEvaluator()
        with strategy_runtime_context(
            problem,
            preselection_strategy(problem, evaluation_planner=ContractPlanner(build)),
            evaluator,
            termination=max_gen(3),
            seed=41,
            hard_max_fe=9,
        ) as run:
            assert run.step() is StepStatus.ADVANCED
            submitted = len(evaluator.submitted)
            with pytest.raises(ValidationError, match=message):
                run.step()
            assert (
                run.ledger.charged,
                run.optimization.observation.step,
                run.optimization.decision_count,
            ) == (
                8,
                0,
                0,
            )
            assert len(evaluator.submitted) == submitted
    evaluator = ScriptedEvaluator()
    with strategy_runtime_context(
        problem,
        preselection_strategy(
            problem,
            evaluation_planner=ContractPlanner(
                lambda ids: LedgerEvaluationPlan.of(ids[:5])
            ),
        ),
        evaluator,
        termination=max_gen(3),
        seed=41,
        hard_max_fe=9,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        submitted = len(evaluator.submitted)
        assert run.step() is StepStatus.FINISHED
        assert (
            run.ledger.charged,
            run.optimization.observation.step,
            run.optimization.decision_count,
        ) == (8, 0, 0)
        assert len(evaluator.submitted) == submitted
        assert run.optimization.finish_reason == "hard_max_fe"
    evaluator = ScriptedEvaluator()
    explicit = preselection_strategy(
        problem,
        evaluation_planner=TopKEvaluation(3),
    )
    with strategy_runtime_context(
        problem,
        explicit,
        evaluator,
        termination=max_gen(3),
        seed=41,
        hard_max_fe=9,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.FINISHED
        assert len(evaluator.submitted) == 1
        assert run.ledger.charged == 8
        assert run.optimization.finish_reason == "hard_max_fe"


@allows_skipped_evaluation
def test_partial_and_full_failure_with_true_only_feedback() -> None:
    problem = optional_constraint_sphere_problem()
    algorithm = baseline_ga(problem, cls=RecordingGA)
    evaluator = ScriptedEvaluator()
    evaluator.script[2] = [("partial", 2), ("fail", 0)]
    manager = rbf_surrogate_manager(recording=True)
    with strategy_runtime_context(
        problem,
        preselection_strategy(problem, algorithm=algorithm, manager=manager),
        evaluator,
        termination=max_gen(2),
        seed=29,
        on_failure="skip",
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
        obs = run.optimization.observation
        assert (obs.fe, len(obs.archive), run.optimization.decision_count) == (
            11,
            10,
            1,
        )
        assert len(algorithm.tells) == 1 and len(algorithm.tells[0]) == 2
        successful = evaluator.submitted[1].candidate_ids[:2].tolist()
        assert sorted(algorithm.tells[0]) == sorted(successful)
        assert all(
            source == TRUE_SOURCE_CODE for source in objective_source_codes(obs.archive)
        )
        assert manager.ends == [(1, 10)]
    algorithm = baseline_ga(problem, cls=RecordingGA)
    evaluator = ScriptedEvaluator()
    evaluator.script[2] = [("fail", 0)]
    manager = rbf_surrogate_manager(recording=True)
    with strategy_runtime_context(
        problem,
        preselection_strategy(problem, algorithm=algorithm, manager=manager),
        evaluator,
        termination=max_gen(2),
        seed=29,
        on_failure="skip",
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        before = collection_ids(run.optimization.observation.population)
        assert run.step() is StepStatus.ADVANCED
        obs = run.optimization.observation
        assert (obs.fe, len(obs.archive), run.optimization.decision_count) == (11, 8, 1)
        assert algorithm.tells == []
        assert collection_ids(obs.population) == before
        assert manager.ends == [(1, 8)]
    manager = rbf_surrogate_manager(recording=True)
    algorithm = baseline_ga(problem, cls=RecordingGA)
    with strategy_runtime_context(
        problem,
        preselection_strategy(
            problem,
            algorithm=algorithm,
            manager=manager,
            feedback_builder=NoFeedback(),
        ),
        termination=max_gen(1),
        seed=29,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
        assert algorithm.tells == []
        assert manager.ends == [(1, 11)]


@pytest.mark.parametrize("mode", ["partial", "full"])
@allows_skipped_evaluation
def test_mixed_feedback_falls_back_to_predictions_by_id(mode: str) -> None:
    problem = optional_constraint_sphere_problem()
    evaluator = ScriptedEvaluator()
    evaluator.script[2] = (
        [("partial", 2), ("fail", 0)] if mode == "partial" else [("fail", 0)]
    )
    feedback = RecordingFeedback()
    predictions: list[np.ndarray] = []
    surrogate = FaultyRBF(GaussianKernel(), outputs=predictions)
    manager = rbf_surrogate_manager(surrogate, recording=True)
    algorithm = baseline_ga(problem, cls=RecordingGA)
    with strategy_runtime_context(
        problem,
        preselection_strategy(
            problem,
            algorithm=algorithm,
            manager=manager,
            feedback_builder=feedback,
        ),
        evaluator,
        termination=max_gen(2),
        seed=29,
        on_failure="skip",
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
        obs = run.optimization.observation
        ids, evaluated = feedback.calls[0]
        assert ids == list(range(8, 18))
        source = feedback.sources[0]
        values = feedback.values[0]
        pred_by_id = dict(zip(ids, predictions[0][:, 0], strict=True))
        selected = evaluator.submitted[1].candidate_ids.tolist()
        if mode == "partial":
            successful = selected[:2]
            assert len(evaluated) == 2
            assert sorted(evaluated) == sorted(successful)
            assert source.count(TRUE_SOURCE_CODE) == 2
            assert source.count(SURROGATE_SOURCE_CODE) == 8
        else:
            successful = []
            assert evaluated == []
            assert source.count(TRUE_SOURCE_CODE) == 0
            assert source.count(SURROGATE_SOURCE_CODE) == 10
        surrogate_ids = [
            candidate_id
            for candidate_id, code in zip(ids, source, strict=True)
            if code == SURROGATE_SOURCE_CODE
        ]
        assert set(surrogate_ids) == set(ids) - set(successful)
        for row, (candidate_id, code) in enumerate(zip(ids, source, strict=True)):
            if code == SURROGATE_SOURCE_CODE:
                assert np.isfinite(values[row])
                assert values[row] == pytest.approx(pred_by_id[candidate_id])
        assert len(algorithm.tells) == 1 and len(algorithm.tells[0]) == 10
        assert all(
            source == TRUE_SOURCE_CODE for source in objective_source_codes(obs.archive)
        )
        assert len(obs.archive) == (10 if mode == "partial" else 8)
        assert manager.ends == [(1, len(obs.archive))]


def test_retry_after_predict_post_fit_tell_and_end_failures() -> None:
    for failing in ("predict", "post_fit", "tell", "on_generation_end"):
        problem = optional_constraint_sphere_problem()
        algorithm = baseline_ga(problem, cls=RecordingGA)
        surrogate = FaultyRBF(GaussianKernel())
        manager = rbf_surrogate_manager(surrogate)
        if failing == "predict":
            surrogate.predict_failures = StickyList([1])
        elif failing == "post_fit":
            surrogate.post_fit_failures = StickyList([1])
        elif failing == "tell":
            algorithm.fail_tell_at = StickyList([1])
        else:
            manager = FaultyGlobalManager(
                surrogate=manager.surrogate,
                training_set=manager.training_set,
                accuracy_evaluator=manager.accuracy_evaluator,
                end_failures=[1],
            )
        evaluator = ScriptedEvaluator()
        with strategy_runtime_context(
            problem,
            preselection_strategy(problem, algorithm=algorithm, manager=manager),
            evaluator,
            termination=max_gen(3),
            seed=59,
        ) as run:
            assert run.step() is StepStatus.ADVANCED
            population = collection_ids(run.optimization.observation.population)
            with pytest.raises(
                RuntimeError,
                match="the feedback was refused" if failing == "tell" else failing,
            ):
                run.step()
            issued = failing in ("tell", "on_generation_end")
            assert (run.ledger.charged, len(evaluator.submitted)) == (
                11 if issued else 8,
                2 if issued else 1,
            )
            assert collection_ids(run.optimization.observation.population) == population
            assert surrogate.post_fit_count == 0 and surrogate.n_features_in_ is None
            assert run.step() is StepStatus.ADVANCED
            assert run.ledger.charged == 11 and len(evaluator.submitted) == 2
            assert surrogate.post_fit_count == 1 and surrogate.n_features_in_ == 2


def test_count_parameter_updates_and_explicit_planner_interaction() -> None:
    problem = optional_constraint_sphere_problem()
    algorithm = baseline_ga(problem, cls=RecordingGA)
    strategy = preselection_strategy(
        problem, algorithm=algorithm, n_candidates=10, n_select=3
    )
    with strategy_runtime_context(
        problem, strategy, termination=max_gen(10), seed=61
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
        assert run.ledger.charged == 11 and algorithm.asks == [10]
        position = run.tree.position_of(strategy)
        run.request(SetParameter(position, "n_candidates", 6))
        run.request(SetParameter(position, "n_select", 2))
        assert run.step() is StepStatus.ADVANCED
        assert run.ledger.charged == 13 and algorithm.asks == [10, 6]
        assert (strategy.n_candidates, strategy.n_select) == (6, 2)
        run.request(SetParameter(position, "n_candidates", 8))
        assert run.step() is StepStatus.ADVANCED
        assert run.ledger.charged == 15 and algorithm.asks == [10, 6, 8]
        assert (strategy.n_candidates, strategy.n_select) == (8, 2)
        run.request(SetParameter(position, "n_select", 1))
        assert run.step() is StepStatus.ADVANCED
        assert run.ledger.charged == 16 and algorithm.asks == [10, 6, 8, 8]
        assert (strategy.n_candidates, strategy.n_select) == (8, 1)
        strategy.pending.n_candidates = 12
        strategy.pending.n_select = 4
        assert run.step() is StepStatus.ADVANCED
        assert run.ledger.charged == 20 and algorithm.asks == [10, 6, 8, 8, 12]
        assert (strategy.n_candidates, strategy.n_select) == (12, 4)
        run.request(SetParameter(position, "n_candidates", np.int64(7)))
        run.request(SetParameter(position, "n_select", np.int64(1)))
        assert run.step() is StepStatus.ADVANCED
        assert run.ledger.charged == 21 and algorithm.asks == [10, 6, 8, 8, 12, 7]
        assert strategy.n_candidates == 7 and type(strategy.n_candidates) is int
        assert strategy.n_select == 1 and type(strategy.n_select) is int
    explicit = TopKEvaluation(2)
    algorithm = baseline_ga(problem, cls=RecordingGA)
    strategy = preselection_strategy(
        problem,
        algorithm=algorithm,
        n_candidates=10,
        n_select=3,
        evaluation_planner=explicit,
    )
    evaluator = ScriptedEvaluator()
    with strategy_runtime_context(
        problem,
        strategy,
        evaluator,
        termination=max_gen(10),
        seed=67,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
        assert run.ledger.charged == 10 and algorithm.asks == [10]
        position = run.tree.position_of(strategy)
        run.request(SetParameter(position, "n_candidates", 6))
        run.request(SetParameter(position, "n_select", 5))
        assert run.step() is StepStatus.ADVANCED
        assert run.ledger.charged == 12 and algorithm.asks == [10, 6]
        assert (strategy.n_candidates, strategy.n_select) == (6, 5)
        run.request(SetParameter(position, "n_candidates", 1))
        submitted = len(evaluator.submitted)
        with pytest.raises(ValidationError, match="within the score vector"):
            run.step()
        assert run.ledger.charged == 12 and len(evaluator.submitted) == submitted


def test_invalid_count_updates_are_rejected_atomically() -> None:
    problem = optional_constraint_sphere_problem()
    invalid = (0, -1, True, np.bool_(True), 1.5, "3", None, np.nan, np.inf)
    for name in ("n_candidates", "n_select"):
        for bad in invalid:
            strategy = preselection_strategy(problem)
            with strategy_runtime_context(
                problem,
                strategy,
                termination=max_gen(2),
                seed=63,
                on_rejection="stop",
            ) as run:
                assert run.step() is StepStatus.ADVANCED
                position = run.tree.position_of(strategy)
                with pytest.raises(ReplacementRejectedError) as raised:
                    run.request(SetParameter(position, name, bad))
                    run.step()
                assert raised.value.recoverable is True and run.fatal is False
                assert raised.value.diagnostics[0].code == "parameter_change_refused"
                assert (strategy.n_candidates, strategy.n_select) == (10, 3)
    for first, second in ((12, 0), (0, 2)):
        strategy = preselection_strategy(problem)
        with strategy_runtime_context(
            problem,
            strategy,
            termination=max_gen(2),
            seed=63,
            on_rejection="stop",
        ) as run:
            assert run.step() is StepStatus.ADVANCED
            position = run.tree.position_of(strategy)
            with pytest.raises(ReplacementRejectedError) as raised:
                run.request(SetParameter(position, "n_candidates", first))
                run.request(SetParameter(position, "n_select", second))
                run.step()
            assert raised.value.recoverable is True and run.fatal is False
            assert raised.value.diagnostics[0].code == "parameter_change_refused"
            assert (strategy.n_candidates, strategy.n_select) == (10, 3)


def test_child_replacements_strategy_switches_and_fixed_attribute_refusal() -> None:
    problem = optional_constraint_sphere_problem()
    strategy = preselection_strategy(problem)
    with strategy_runtime_context(
        problem, strategy, termination=max_gen(10), seed=71
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
        assert run.ledger.charged == 11
        position = run.tree.position_of(strategy)
        for name, value in (
            ("supports_async_refill", True),
            ("completion", "partial_allowed"),
            ("missing", 1),
        ):
            with pytest.raises(ConfigurationError) as refused:
                run.request(SetParameter(position, name, value))
            assert refused.value.code == "parameter_not_settable"
        assert strategy.supports_async_refill is False
        assert strategy.completion == "complete_batch"
        replacement_algorithm = baseline_ga(problem, cls=RecordingGA)
        replacement_manager = rbf_surrogate_manager(recording=True)
        replacement_acquisition = MeanPrediction()
        replacement_planner = TopKEvaluation(4)
        replacement_feedback = RecordingFeedback()
        for old, new in (
            (strategy.algorithm, replacement_algorithm),
            (strategy.surrogate_manager, replacement_manager),
            (strategy.acquisition, replacement_acquisition),
            (strategy.evaluation_planner, replacement_planner),
            (strategy.feedback_builder, replacement_feedback),
        ):
            run.request(ReplaceComponent(run.tree.position_of(old), new))
        assert run.step() is StepStatus.ADVANCED
        assert replacement_algorithm.tells == [] and replacement_feedback.calls == []
        replacement_algorithm = run_copy(run, replacement_algorithm)
        replacement_manager = run_copy(run, replacement_manager)
        replacement_acquisition = run_copy(run, replacement_acquisition)
        replacement_planner = run_copy(run, replacement_planner)
        replacement_feedback = run_copy(run, replacement_feedback)
        assert (
            strategy.algorithm is replacement_algorithm
            and strategy.surrogate_manager is replacement_manager
        )
        assert (
            strategy.acquisition is replacement_acquisition
            and strategy.evaluation_planner is replacement_planner
        )
        assert strategy.feedback_builder is replacement_feedback
        assert run.ledger.charged == 15
        assert (
            len(replacement_algorithm.tells) == 1
            and len(replacement_feedback.calls) == 1
            and replacement_manager.ends
        )
        replacement_ib = individual_strategy(problem)
        run.request(ReplaceComponent(run.tree.position_of(strategy), replacement_ib))
        assert run.step() is StepStatus.ADVANCED
        replacement_ib = run_copy(run, replacement_ib, changed=("direction",))
        assert root_strategy(run, IndividualBasedStrategy) is replacement_ib
        assert run.ledger.charged == 17
        replacement_ps = preselection_strategy(problem, n_candidates=6, n_select=2)
        run.request(
            ReplaceComponent(run.tree.position_of(replacement_ib), replacement_ps)
        )
        assert run.step() is StepStatus.ADVANCED
        replacement_ps = run_copy(run, replacement_ps, changed=("direction",))
        assert root_strategy(run, PreSelectionStrategy) is replacement_ps
        assert run.ledger.charged == 19


def test_waiting_step_applies_queued_count_and_manager_changes() -> None:
    problem = optional_constraint_sphere_problem()
    evaluator = HeldEvaluator()
    strategy = preselection_strategy(problem)
    with strategy_runtime_context(
        problem, strategy, evaluator, termination=max_gen(4), seed=101
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        evaluator.hold_new = True
        assert run.step() is StepStatus.WAITING
        old_manager = strategy.surrogate_manager
        replacement_manager = rbf_surrogate_manager(recording=True)
        position = run.tree.position_of(strategy)
        run.request(SetParameter(position, "n_candidates", 6))
        run.request(SetParameter(position, "n_select", 1))
        run.request(
            ReplaceComponent(run.tree.position_of(old_manager), replacement_manager)
        )
        for request_id in evaluator.held:
            evaluator.release(request_id)
        evaluator.hold_new = False
        assert run.step() is StepStatus.ADVANCED
        assert (strategy.n_candidates, strategy.n_select) == (10, 3)
        assert strategy.surrogate_manager is old_manager
        assert run.ledger.charged == 11
        assert len(evaluator.submitted) == 2
        assert run.step() is StepStatus.ADVANCED
        assert (strategy.n_candidates, strategy.n_select) == (6, 1)
        replacement_manager = run_copy(run, replacement_manager)
        assert strategy.surrogate_manager is replacement_manager
        assert run.ledger.charged == 12
        assert len(evaluator.submitted) == 3
        assert len(evaluator.submitted[-1].candidate_ids) == 1
        assert replacement_manager.ends == [(2, 12)]


@allows_skipped_evaluation
def test_empty_population_empty_candidates_and_empty_plan_counts() -> None:
    problem = optional_constraint_sphere_problem()
    evaluator = ScriptedEvaluator()
    evaluator.default_script = [("fail", 0)]
    algorithm = baseline_ga(problem, cls=RecordingGA)
    with strategy_runtime_context(
        problem,
        preselection_strategy(problem, algorithm=algorithm),
        evaluator,
        termination=max_gen(2),
        seed=53,
        on_failure="skip",
    ) as run:
        assert run.step() is StepStatus.ADVANCED and run.step() is StepStatus.FINISHED
        assert (
            run.optimization.finish_reason,
            run.optimization.gen,
            run.optimization.decision_count,
        ) == (
            "empty_proposal",
            0,
            0,
        )
        assert algorithm.asks == []
    manager = rbf_surrogate_manager(recording=True)
    with strategy_runtime_context(
        problem,
        preselection_strategy(
            problem, algorithm=baseline_ga(problem, cls=EmptyGA), manager=manager
        ),
        termination=max_gen(2),
        seed=53,
    ) as run:
        assert run.step() is StepStatus.ADVANCED and run.step() is StepStatus.FINISHED
        assert (
            run.optimization.finish_reason,
            run.optimization.gen,
            run.optimization.decision_count,
        ) == (
            "empty_proposal",
            0,
            0,
        )
        assert manager.ends == []
    manager = rbf_surrogate_manager(recording=True)
    with strategy_runtime_context(
        problem,
        preselection_strategy(
            problem,
            algorithm=baseline_ga(problem),
            manager=manager,
            evaluation_planner=EmptyPlan(),
        ),
        termination=max_gen(2),
        seed=53,
    ) as run:
        assert run.step() is StepStatus.ADVANCED and run.step() is StepStatus.ADVANCED
        assert (
            run.optimization.gen,
            run.optimization.decision_count,
            run.ledger.charged,
            len(run.optimization.observation.archive),
        ) == (1, 0, 8, 8)
        assert manager.ends == [(1, 8)]


def test_non_final_delivery_comparator_guards_feedback_and_short_swarm() -> None:
    problem = optional_constraint_sphere_problem()
    algorithm, manager = (
        baseline_ga(problem, cls=RecordingGA),
        rbf_surrogate_manager(recording=True),
    )
    strategy = preselection_strategy(problem, algorithm=algorithm, manager=manager)
    results = ProposalResults(
        candidates=Population([PopulationAttribute("id", np.int64, (), -1)], 0),
        predictions=None,
        plan_state=None,
        evaluated=None,
        arrived=None,
        final=False,
    )
    assert (
        strategy.apply_results(
            results,
            results.candidates,
            None,
            comparator=object(),
        )
        is results.candidates
    )
    assert algorithm.tells == [] and manager.ends == []
    with pytest.raises(ConfigurationError, match="PreSelectionStrategy"):
        strategy.propose(None, None, limit=None, comparator=None)
    with pytest.raises(ConfigurationError, match="PreSelectionStrategy"):
        strategy.apply_results(results, results.candidates, None, comparator=None)
    with strategy_runtime_context(
        problem,
        preselection_strategy(problem, feedback_builder=UnknownCandidateFeedback()),
        termination=max_gen(2),
        seed=47,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        with pytest.raises(ValidationError, match="did not evaluate"):
            run.step()
        assert run.optimization.decision_count == 0
    with strategy_runtime_context(
        problem,
        preselection_strategy(
            problem,
            algorithm=partial_population_pso(problem),
            n_candidates=1,
            n_select=1,
        ),
        termination=max_gen(2),
        seed=97,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        with pytest.raises(ValidationError, match="1 for 5 rows"):
            run.step()
        assert run.ledger.charged == 8 and run.optimization.decision_count == 0


def test_plan_naming_candidate_outside_proposal_is_refused() -> None:
    problem = optional_constraint_sphere_problem()
    with strategy_runtime_context(
        problem,
        preselection_strategy(
            problem,
            evaluation_planner=ContractPlanner(
                lambda ids: LedgerEvaluationPlan.of([int(ids[0]), 999])
            ),
        ),
        ScriptedEvaluator(),
        termination=max_gen(2),
        seed=43,
    ) as outside:
        assert outside.step() is StepStatus.ADVANCED
        submitted = len(outside.optimization.plans)
        with pytest.raises(ValidationError, match="999"):
            outside.step()
        assert (
            outside.ledger.charged == 8 and len(outside.optimization.plans) == submitted
        )


def test_acquisition_direction_reads_bound_problem_and_runtime_replacement() -> None:
    problem = optional_constraint_sphere_problem()
    mean = MeanPrediction()
    strategy = preselection_strategy(problem, acquisition=mean)
    assert strategy.acquisition is mean
    assert getattr(mean, "direction", None) is None
    with strategy_runtime_context(
        problem, strategy, termination=max_gen(1), seed=71
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert mean.direction.tolist() == [-1.0]
    insensitive = WinRateAcquisition()
    assert (
        preselection_strategy(problem, acquisition=insensitive).acquisition
        is insensitive
    )
    child_a, child_b = MeanPrediction(), MeanPrediction()
    composite = CompositeAcquisition(
        {"a": child_a, "b": child_b}, combine_fn=product_combine
    )
    manager = CompositeSurrogateManager(
        {
            "a": GlobalSurrogateManager(RBFSurrogate(GaussianKernel())),
            "b": GlobalSurrogateManager(RBFSurrogate(GaussianKernel())),
        }
    )
    copied = preselection_strategy(problem, acquisition=composite, manager=manager)
    assert copied.acquisition is composite
    assert composite.acquisitions["a"] is child_a
    assert composite.acquisitions["b"] is child_b
    assert getattr(child_a, "direction", None) is None
    assert getattr(child_b, "direction", None) is None
    with strategy_runtime_context(
        problem, copied, termination=max_gen(1), seed=71
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        for name in ("a", "b"):
            assert composite.acquisitions[name].direction.tolist() == [-1.0]
    unchanged = CompositeAcquisition(
        {
            "a": MeanPrediction(),
            "b": WinRateAcquisition(),
        },
        combine_fn=product_combine,
    )
    assert (
        preselection_strategy(problem, acquisition=unchanged).acquisition is unchanged
    )
    max_problem = maximised_sphere_problem()
    lcb = LowerConfidenceBound()
    maximized = preselection_strategy(max_problem, acquisition=lcb)
    assert maximized.acquisition is lcb
    assert getattr(lcb, "direction", None) is None
    prediction = SurrogatePrediction.objective(
        value=np.array([[1.0], [3.0]]), std=np.ones((2, 1))
    )
    x = np.zeros((2, 2))
    rng = np.random.default_rng(0)
    undirected = LowerConfidenceBound().evaluate(x, prediction, None, rng=rng)
    maximized = preselection_strategy(
        max_problem,
        manager=rbf_surrogate_manager(SklearnGPRSurrogate()),
        acquisition=lcb,
    )
    with strategy_runtime_context(
        max_problem, maximized, termination=max_gen(1), seed=79
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        directed = lcb.evaluate(x, prediction, None, rng=rng)
        assert lcb.direction.tolist() == [1.0]
    assert not np.allclose(undirected.scores, directed.scores)
    assert np.argmax(undirected.scores) == 0
    assert np.argmax(directed.scores) == 1
    observations = []
    for replace in (False, True):
        strategy = preselection_strategy(
            max_problem,
            algorithm=baseline_ga(max_problem, deterministic=True),
            manager=rbf_surrogate_manager(SklearnGPRSurrogate()),
            acquisition=LowerConfidenceBound(),
        )
        with strategy_runtime_context(
            max_problem, strategy, termination=max_gen(1), seed=79
        ) as run:
            assert run.step() is StepStatus.ADVANCED
            if replace:
                run.request(
                    ReplaceComponent(
                        run.tree.position_of(strategy.acquisition),
                        LowerConfidenceBound(),
                    )
                )
            assert run.step() is StepStatus.ADVANCED
            observations.append(run.optimization.observation)
    for name in ("population", "archive"):
        assert_same_collections(
            getattr(observations[0], name),
            getattr(observations[1], name),
            ("x", "f", "g", "cv", "objective_source", "id"),
        )


def test_permutation_run_and_default_encoder_diagnostics() -> None:
    problem = linear_permutation_problem()
    strategy = preselection_strategy(
        problem,
        algorithm=tournament_genome_algorithm(problem),
        n_candidates=8,
        n_select=2,
    )
    diagnostic = encoder_diagnostics(strategy, problem)
    assert len(diagnostic) == 1
    assert (diagnostic[0].code, diagnostic[0].severity) == (
        "feature_encoder_default_selected",
        Severity.WARNING,
    )
    assert diagnostic[0].path == Position.parse("strategy")
    assert "framework default" in diagnostic[0].message
    with strategy_runtime_context(
        problem,
        strategy,
        initializer=GenomeInitializer(6, 4),
        termination=max_gen(2),
        seed=7,
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        assert run.optimization.observation.fe == 10
        assert all(
            source == TRUE_SOURCE_CODE
            for source in objective_source_codes(run.optimization.observation.archive)
        )
    for problem, severity in (
        (optional_constraint_sphere_problem(), Severity.INFO),
        (short_sequence_problem(), Severity.WARNING),
    ):
        strategy = preselection_strategy(
            problem, algorithm=tournament_genome_algorithm(problem)
        )
        diagnostic = encoder_diagnostics(strategy, problem)
        assert (
            len(diagnostic) == 1
            and diagnostic[0].code == "feature_encoder_default_selected"
        )
        assert diagnostic[0].severity is severity
        assert diagnostic[0].path == Position.parse("strategy")
        assert "framework default" in diagnostic[0].message
    object_problem = missing_encoder_problem()
    strategy = PreSelectionStrategy(
        4,
        2,
        algorithm=baseline_ga(optional_constraint_sphere_problem()),
        surrogate_manager=rbf_surrogate_manager(),
        acquisition=MeanPrediction(),
    )
    assert preparation_errors(strategy, object_problem)


def test_feature_encoder_priority_validation_and_single_encoding() -> None:
    problem = optional_constraint_sphere_problem()
    space_encoder, explicit = ScalingEncoder([2.0, 2.0]), ScalingEncoder([3.0, 3.0])
    problem.space.services.register("FeatureEncoder", space_encoder)
    log: list[np.ndarray] = []
    strategy = preselection_strategy(
        problem,
        manager=rbf_surrogate_manager(FaultyRBF(GaussianKernel(), log=log)),
        feature_encoder=explicit,
    )
    assert strategy.feature_encoder is explicit
    assert encoder_diagnostics(strategy, problem) == ()
    with strategy_runtime_context(
        problem, strategy, termination=max_gen(1), seed=19
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        assert explicit.calls == 2
        assert explicit.inputs[0].shape == (10, 2)
        assert explicit.inputs[1].shape == (8, 2)
        np.testing.assert_allclose(log[0], explicit.inputs[0] * explicit.scale)
    assert space_encoder.scale.tolist() == [2.0, 2.0] and space_encoder.calls == 0
    service = preselection_strategy(problem)
    assert service.feature_encoder is None
    assert encoder_diagnostics(service, problem) == ()
    with strategy_runtime_context(
        problem, service, termination=max_gen(1), seed=19
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
    assert space_encoder.scale.tolist() == [2.0, 2.0] and space_encoder.calls > 0
    for problem, bad in (
        (optional_constraint_sphere_problem(), object()),
        (optional_constraint_sphere_problem(), SimpleNamespace(encode=3)),
    ):
        assert preparation_errors(
            preselection_strategy(problem, feature_encoder=bad), problem
        )
        problem.space.services.register("FeatureEncoder", bad)
        assert preparation_errors(preselection_strategy(problem), problem)
    valid_space = optional_constraint_sphere_problem()
    space_service = ScalingEncoder([1.0, 1.0])
    valid_space.space.services.register("FeatureEncoder", space_service)
    assert preparation_errors(
        preselection_strategy(valid_space, feature_encoder=object()), valid_space
    )
    service = preselection_strategy(valid_space)
    assert service.feature_encoder is None
    with strategy_runtime_context(
        valid_space, service, termination=max_gen(1), seed=19
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
    assert space_service.scale.tolist() == [1.0, 1.0] and space_service.calls > 0


def test_surrogate_predict_receives_population_and_progress() -> None:
    problem = optional_constraint_sphere_problem()
    seen: list[tuple[int, int]] = []
    surrogate = FaultyRBF(GaussianKernel(), progress_log=seen)
    manager = GlobalSurrogateManager(
        surrogate, TopKBipartitionSet(source="population", top_ratio=0.5)
    )
    with strategy_runtime_context(
        problem,
        preselection_strategy(problem, manager=manager),
        termination=max_gen(2),
        seed=91,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
    assert seen == [(0, 0), (1, 1)]


def test_acquisition_receives_progress_with_beta_schedule() -> None:
    problem = optional_constraint_sphere_problem()
    acquisition = LowerConfidenceBound(beta_schedule=gp_ucb_beta_schedule(100))
    strategy = preselection_strategy(
        problem,
        manager=rbf_surrogate_manager(SklearnGPRSurrogate()),
        acquisition=acquisition,
    )
    with strategy_runtime_context(
        problem, strategy, termination=max_gen(1), seed=89
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        assert run.ledger.charged == 11
        assert all(
            source == TRUE_SOURCE_CODE
            for source in objective_source_codes(run.optimization.observation.archive)
        )

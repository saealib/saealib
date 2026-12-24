"""The individual-based strategy and ratio planner on the driven runtime."""

from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from _support.collection_helpers import (
    IMPUTED_SOURCE_CODE,
    SAMPLE_GENOMES,
    SURROGATE_SOURCE_CODE,
    TRUE_SOURCE_CODE,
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
from _support.component_fixtures import FixedRows
from _support.driven_runtimes import strategy_runtime_context
from _support.evaluation_plans import ContractPlanner, EmptyPlan
from _support.feedback_fixtures import RecordingFeedback, UnknownCandidateFeedback
from _support.invariants import assert_published
from _support.narrowing import root_strategy
from _support.problems import (
    linear_permutation_problem,
    maximised_sphere_problem,
    missing_encoder_problem,
    optional_constraint_sphere_problem,
    short_sequence_problem,
    sphere_value,
)
from _support.recording_strategies import RecordingGA
from _support.run_copies import run_copy
from _support.runtime_control import drive_limited
from _support.scripted_evaluators import (
    HeldEvaluator,
    PartialScriptedEvaluator,
    ReversedDelivery,
    ScriptedEvaluator,
)
from _support.strategy_builders import (
    baseline_ga,
    encoder_diagnostics,
    individual_strategy,
    partial_population_pso,
    preparation_errors,
    rbf_surrogate_manager,
    tournament_genome_algorithm,
)
from _support.warnings import allows_skipped_evaluation

from saealib import (
    PSO,
    IndividualBasedStrategy,
    Problem,
    RatioEvaluation,
    SerialEvaluator,
    max_gen,
)
from saealib.acquisition import (
    AcquisitionResult,
    CompositeAcquisition,
    LowerConfidenceBound,
    MeanPrediction,
    ProductOfFeasibility,
    WinRateAcquisition,
    gp_ucb_beta_schedule,
)
from saealib.component.position import Position
from saealib.diagnostics import Severity
from saealib.exceptions import (
    ConfigurationError,
    ReplacementRejectedError,
    ValidationError,
)
from saealib.execution._ledger import EvaluationPlan as LedgerEvaluationPlan
from saealib.execution._ledger import PlannedEvaluation
from saealib.execution.commit import ReplaceComponent, SetParameter
from saealib.execution.driving import (
    Progress,
    ProposalResults,
    StepStatus,
)
from saealib.feedback import (
    ComparatorWorstFallback,
    MixedFeedback,
    NoFeedback,
    TrueOnlyFeedback,
)
from saealib.initializers import GenomeInitializer
from saealib.initializers import RandomInitializer as DrivenRandom
from saealib.planning import EvaluateAll
from saealib.population import Population, PopulationAttribute
from saealib.space import ObjectSpace
from saealib.space.space import RepresentationSpec
from saealib.surrogate import (
    CompositeSurrogateManager,
    ConstraintObjectiveSet,
    FeasibilityClassificationSet,
    GlobalSurrogateManager,
    KNNObjectiveSet,
    LocalSurrogateManager,
    PairwiseSurrogateManager,
    RBFSurrogate,
    SklearnGPRSurrogate,
    SklearnRFCClassificationSurrogate,
    TopKBipartitionSet,
)
from saealib.surrogate.base import RegressionSurrogate
from saealib.surrogate.manager import product_combine
from saealib.surrogate.prediction import SurrogatePrediction
from saealib.surrogate.rbf_kernels import GaussianKernel


def _object_problem() -> Problem:
    return Problem(
        func=lambda g: np.asarray([1.0]),
        dim=1,
        n_obj=1,
        direction=np.array([-1.0]),
        space=ObjectSpace(RepresentationSpec(kind="sequence")),
    )


class _NaNRegression(RegressionSurrogate):
    def fit(self, train_x, train_y):
        del train_x, train_y

    def predict(self, test_x):
        arr = np.atleast_2d(np.asarray(test_x, dtype=float))
        return SurrogatePrediction.objective(
            value=np.full((len(arr), 1), np.nan), x=arr
        )


def _fixed(monkeypatch) -> list[Any]:
    captured: list[Any] = []

    def sample(problem, rng, count):
        del problem
        captured.append(copy.deepcopy(rng.bit_generator.state))
        return SAMPLE_GENOMES[:count].copy()

    monkeypatch.setattr("saealib.initializers.initializer._uniform_samples", sample)
    return captured


def test_ratio_component_validates_selects_and_sanitizes() -> None:
    problem = optional_constraint_sphere_problem()
    for ratio in (-0.25, 1.5, np.nan, np.inf, True, np.bool_(True), "0.4", None):
        with pytest.raises(ValidationError):
            RatioEvaluation(ratio)
    planner = RatioEvaluation(0.4, sanitize_nonfinite=True)
    assert (planner.ratio, planner.sanitize_nonfinite) == (0.4, True)
    with strategy_runtime_context(
        problem, individual_strategy(problem), termination=max_gen(0)
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        candidates = run.optimization.observation.archive.extract(np.arange(5))
    scores = AcquisitionResult(scores=np.array([1.0, np.nan, 3.0, 2.0, 0.5]))
    assert planner.plan(candidates, scores).requests[0].candidate_ids.tolist() == [
        collection_ids(candidates)[2],
        collection_ids(candidates)[3],
    ]
    with pytest.raises(ValidationError):
        RatioEvaluation(0.4).plan(candidates, scores)
    empty = candidates.empty_like(capacity=0)
    assert planner.plan(empty, scores).requests == ()


def test_builtin_ga_rbf_mixed_run_completes_with_counts_and_hooks() -> None:
    problem = optional_constraint_sphere_problem()
    manager = rbf_surrogate_manager(recording=True)
    strategy = individual_strategy(problem, manager=manager)
    with strategy_runtime_context(
        problem,
        strategy,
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
            (1, 1, 10, 10),
            (2, 2, 12, 12),
            (3, 3, 14, 14),
        ]
        assert (
            run.step() is StepStatus.FINISHED
            and run.optimization.finish_reason == "termination"
        )
        for collection in (
            run.optimization.observation.archive,
            run.optimization.observation.pareto_archive,
        ):
            assert all(
                source == TRUE_SOURCE_CODE
                for source in objective_source_codes(collection)
            )
        pop = run.optimization.observation.population
        assert set(objective_source_codes(pop)) <= {
            TRUE_SOURCE_CODE,
            SURROGATE_SOURCE_CODE,
        }
        for row, source in enumerate(objective_source_codes(pop)):
            if source == TRUE_SOURCE_CODE:
                assert pop.get_array("f")[row, 0] == pytest.approx(
                    sphere_value(pop.get_array("x")[row])[0]
                )
        assert manager.ends == [(1, 10), (2, 12), (3, 14)]


def test_local_and_constrained_composite_managers_complete() -> None:
    problem = optional_constraint_sphere_problem()
    manager = LocalSurrogateManager(RBFSurrogate(GaussianKernel()), KNNObjectiveSet(3))
    with strategy_runtime_context(
        problem, individual_strategy(problem, manager=manager), termination=max_gen(2)
    ) as run:
        assert (
            drive_limited(run)[-1] is StepStatus.FINISHED and run.ledger.charged == 12
        )
        assert all(
            source == TRUE_SOURCE_CODE
            for source in objective_source_codes(run.optimization.observation.archive)
        )
    constrained = optional_constraint_sphere_problem(constrained=True)
    composite = CompositeSurrogateManager(
        {
            "objective": GlobalSurrogateManager(RBFSurrogate(GaussianKernel())),
            "constraint": GlobalSurrogateManager(
                SklearnGPRSurrogate(), ConstraintObjectiveSet()
            ),
            "feasibility": GlobalSurrogateManager(
                SklearnRFCClassificationSurrogate(n_estimators=4, random_state=0),
                FeasibilityClassificationSet(),
            ),
        }
    )
    acquisition = CompositeAcquisition(
        {
            "objective": MeanPrediction(),
            "constraint": ProductOfFeasibility(),
            "feasibility": MeanPrediction(direction=np.array([1.0])),
        },
        combine_fn=product_combine,
    )
    with strategy_runtime_context(
        constrained,
        individual_strategy(constrained, manager=composite, acquisition=acquisition),
        termination=max_gen(2),
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        obs = run.optimization.observation
        for collection in (obs.archive, obs.pareto_archive):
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
        for row, source in enumerate(objective_source_codes(obs.population)):
            if source == TRUE_SOURCE_CODE:
                assert obs.population.get_array("g")[row, 0] == pytest.approx(
                    float(np.sum(obs.population.get_array("x")[row]))
                )
            else:
                assert obs.population.get_array("g")[row, 0] == 0.0
                assert obs.population.get_array("cv")[row] == 0.0


def test_pso_mixed_tells_all_and_true_only_skips_tell() -> None:
    problem = optional_constraint_sphere_problem()
    with strategy_runtime_context(
        problem,
        individual_strategy(problem, algorithm=PSO()),
        termination=max_gen(1),
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        pop = run.optimization.observation.population
        assert len(pop) == 5 and set(objective_source_codes(pop)) == {
            TRUE_SOURCE_CODE,
            SURROGATE_SOURCE_CODE,
        }
        true_ids = [
            cid
            for cid, source in zip(collection_ids(pop), objective_source_codes(pop))
            if source == TRUE_SOURCE_CODE
        ]
        assert true_ids and len(true_ids) < 5
    manager = rbf_surrogate_manager(recording=True)
    with strategy_runtime_context(
        problem,
        individual_strategy(
            problem,
            algorithm=PSO(),
            manager=manager,
            feedback_builder=TrueOnlyFeedback(),
        ),
        termination=max_gen(1),
    ) as skip:
        assert skip.step() is StepStatus.ADVANCED
        initial_population = collection_ids(skip.optimization.observation.population)
        initial_archive = collection_ids(skip.optimization.observation.archive)
        assert skip.step() is StepStatus.ADVANCED
        assert (
            collection_ids(skip.optimization.observation.population)
            == initial_population
        )
        assert len(skip.optimization.observation.archive) > len(initial_archive)
        assert set(initial_archive) < set(
            collection_ids(skip.optimization.observation.archive)
        )
        assert all(
            source == TRUE_SOURCE_CODE
            for source in objective_source_codes(skip.optimization.observation.archive)
        )
        assert manager.ends == [(1, len(skip.optimization.observation.archive))]


def test_permutation_run_and_default_encoder_diagnostics() -> None:
    problem = linear_permutation_problem()
    strategy = individual_strategy(
        problem, algorithm=tournament_genome_algorithm(problem)
    )
    diagnostic = encoder_diagnostics(strategy, problem)
    assert len(diagnostic) == 1
    assert (diagnostic[0].code, diagnostic[0].severity) == (
        "feature_encoder_default_selected",
        Severity.WARNING,
    )
    assert diagnostic[0].path == Position.parse("strategy")
    with strategy_runtime_context(
        problem, strategy, initializer=GenomeInitializer(8, 5), termination=max_gen(1)
    ) as run:
        assert (
            drive_limited(run)[-1] is StepStatus.FINISHED
            and len(run.optimization.observation.archive) == 10
        )
        assert all(
            source == TRUE_SOURCE_CODE
            for source in objective_source_codes(run.optimization.observation.archive)
        )
    for problem, severity in (
        (optional_constraint_sphere_problem(), Severity.INFO),
        (short_sequence_problem(), Severity.WARNING),
    ):
        algorithm = (
            baseline_ga(problem)
            if severity is Severity.INFO
            else tournament_genome_algorithm(problem)
        )
        strategy = individual_strategy(problem, algorithm=algorithm)
        diagnostic = encoder_diagnostics(strategy, problem)
        assert (
            len(diagnostic) == 1
            and diagnostic[0].code == "feature_encoder_default_selected"
        )
        assert diagnostic[0].severity is severity
        assert diagnostic[0].path == Position.parse("strategy")
        assert "framework default" in diagnostic[0].message
        assert diagnostic[0].resolutions == () or isinstance(
            diagnostic[0].resolutions, tuple
        )


def test_feature_encoder_priority_validation_and_unmutated_inputs() -> None:
    problem = optional_constraint_sphere_problem()
    space_encoder, explicit = ScalingEncoder([2.0, 2.0]), ScalingEncoder([3.0, 3.0])
    problem.space.services.register("FeatureEncoder", space_encoder)
    log: list[np.ndarray] = []
    strategy = individual_strategy(
        problem,
        manager=rbf_surrogate_manager(FaultyRBF(GaussianKernel(), log=log)),
        feature_encoder=explicit,
    )
    assert strategy.feature_encoder is explicit
    assert encoder_diagnostics(strategy, problem) == ()
    with strategy_runtime_context(problem, strategy, termination=max_gen(1)) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        assert explicit.calls == 2 and space_encoder.calls == 0
        assert explicit.inputs[0].shape == (5, 2) and explicit.inputs[1].shape == (8, 2)
        np.testing.assert_allclose(log[0], explicit.inputs[0] * explicit.scale)
    assert space_encoder.scale.tolist() == [2.0, 2.0] and space_encoder.calls == 0
    service = individual_strategy(problem)
    assert service.feature_encoder is None
    assert encoder_diagnostics(service, problem) == ()
    with strategy_runtime_context(problem, service, termination=max_gen(1)) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
    assert space_encoder.scale.tolist() == [2.0, 2.0] and space_encoder.calls > 0
    for bad_problem, bad in (
        (optional_constraint_sphere_problem(), object()),
        (optional_constraint_sphere_problem(), SimpleNamespace(encode=3)),
    ):
        assert preparation_errors(
            individual_strategy(bad_problem, feature_encoder=bad), bad_problem
        )
        bad_problem.space.services.register("FeatureEncoder", bad)
        assert preparation_errors(individual_strategy(bad_problem), bad_problem)
    valid_space = optional_constraint_sphere_problem()
    valid_space.space.services.register("FeatureEncoder", ScalingEncoder([1.0, 1.0]))
    assert preparation_errors(
        individual_strategy(valid_space, feature_encoder=object()), valid_space
    )
    object_problem = missing_encoder_problem()
    assert preparation_errors(
        IndividualBasedStrategy(
            0.4,
            algorithm=baseline_ga(optional_constraint_sphere_problem()),
            surrogate_manager=rbf_surrogate_manager(),
            acquisition=MeanPrediction(),
        ),
        object_problem,
    )
    bad_problem = missing_encoder_problem()
    bad_problem.space.services.register("FeatureEncoder", object())
    strategy = individual_strategy(
        bad_problem, algorithm=baseline_ga(optional_constraint_sphere_problem())
    )
    assert preparation_errors(strategy, bad_problem)
    with strategy_runtime_context(
        problem, individual_strategy(problem), termination=max_gen(1)
    ) as run:
        assert run.step() is StepStatus.ADVANCED


def test_assembly_roles_fresh_defaults_and_subclass_refusal() -> None:
    problem = optional_constraint_sphere_problem()
    with pytest.raises(ConfigurationError, match="surrogate_manager"):
        IndividualBasedStrategy(
            0.4,
            algorithm=baseline_ga(problem),
            surrogate_manager=object(),
            acquisition=MeanPrediction(),
        )
    with pytest.raises(ConfigurationError, match="evaluation_planner"):
        individual_strategy(problem, evaluation_planner=object())
    with pytest.raises(ConfigurationError, match="algorithm"):
        individual_strategy(
            problem,
            algorithm=object(),
        )
    with pytest.raises(ConfigurationError, match="acquisition"):
        individual_strategy(problem, acquisition=object())
    with pytest.raises(ConfigurationError, match="feedback"):
        individual_strategy(problem, feedback_builder=object())

    class DerivedStrategy(IndividualBasedStrategy):
        pass

    class DerivedPlanner(RatioEvaluation):
        pass

    derived = DerivedStrategy(
        0.4,
        algorithm=baseline_ga(problem),
        surrogate_manager=rbf_surrogate_manager(),
        acquisition=MeanPrediction(),
    )
    assert isinstance(derived, DerivedStrategy)
    planner = DerivedPlanner(0.4)
    assert (
        individual_strategy(problem, evaluation_planner=planner).evaluation_planner
        is planner
    )
    first, second = individual_strategy(problem), individual_strategy(problem)
    assert first.evaluation_planner is not second.evaluation_planner
    assert first.evaluation_planner.ratio == 0.4
    assert first.evaluation_planner.sanitize_nonfinite is True
    assert first.feedback_builder is not second.feedback_builder
    planner, builder = EvaluateAll(), RecordingFeedback()
    kept = individual_strategy(
        problem, evaluation_planner=planner, feedback_builder=builder
    )
    assert kept.evaluation_planner is planner and kept.feedback_builder is builder
    assert first.acquisition is not second.acquisition
    assert not hasattr(first, "contract")


def test_acquisition_direction_reads_bound_problem_and_respects_existing_settings() -> (
    None
):
    problem = optional_constraint_sphere_problem()
    mean, kept = MeanPrediction(), MeanPrediction(direction=np.array([1.0]))
    insensitive = WinRateAcquisition()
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
    strategy = individual_strategy(problem, acquisition=composite, manager=manager)
    assert strategy.acquisition is composite
    assert (
        mean.direction is None
        and child_a.direction is None
        and child_b.direction is None
    )
    assert strategy.acquisition.acquisitions["a"] is child_a
    assert strategy.acquisition.acquisitions["b"] is child_b
    with strategy_runtime_context(
        problem, strategy, termination=max_gen(1), seed=13
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        for name in ("a", "b"):
            assert (
                strategy.acquisition.acquisitions[name].direction.tolist()
                == problem.direction.tolist()
            )
    directed = individual_strategy(problem, acquisition=mean)
    assert directed.acquisition is mean and mean.direction is None
    with strategy_runtime_context(
        problem, directed, termination=max_gen(1), seed=13
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        assert mean.direction.tolist() == problem.direction.tolist()
    kept_strategy = individual_strategy(problem, acquisition=kept)
    assert kept_strategy.acquisition is kept
    with strategy_runtime_context(
        problem, kept_strategy, termination=max_gen(1), seed=13
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        assert kept.direction.tolist() == [1.0]
    assert (
        individual_strategy(problem, acquisition=insensitive).acquisition is insensitive
    )


def test_mixed_feedback_tells_evaluated_candidates_and_keeps_predictions() -> None:
    problem = optional_constraint_sphere_problem()
    feedback = RecordingFeedback()
    initializer = FixedRows(SAMPLE_GENOMES.tolist())
    initializer.n_init_population = 5
    with strategy_runtime_context(
        problem,
        individual_strategy(
            problem,
            algorithm=baseline_ga(problem, deterministic=True),
            feedback_builder=feedback,
        ),
        ScriptedEvaluator(),
        initializer=initializer,
        termination=max_gen(1),
        seed=11,
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        observation = run.optimization.observation
        assert_published(run.optimization.observation)

    assert len(feedback.calls) == 1
    all_ids, evaluated_indices = feedback.calls[0]
    assert len(all_ids) == 5 and len(evaluated_indices) < len(all_ids)
    assert (
        objective_source_codes(observation.population).count(SURROGATE_SOURCE_CODE) > 0
    )
    assert all(
        source == TRUE_SOURCE_CODE
        for source in objective_source_codes(observation.archive)
    )


def test_surrogate_predict_receives_population_and_progress() -> None:
    problem = optional_constraint_sphere_problem()
    seen: list[tuple[int, int]] = []
    surrogate = FaultyRBF(GaussianKernel(), progress_log=seen)
    manager = GlobalSurrogateManager(
        surrogate, TopKBipartitionSet(source="population", top_ratio=0.5)
    )
    with strategy_runtime_context(
        problem,
        individual_strategy(problem, manager=manager),
        termination=max_gen(2),
        seed=91,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
    assert seen == [(0, 0), (1, 1)]


def test_split_reversed_and_streaming_partial_match_sync() -> None:
    for kind in ("ga", "pso"):
        observations = []
        for mode in ("sync", "reversed", "partial"):
            problem = optional_constraint_sphere_problem()
            algorithm = baseline_ga(problem) if kind == "ga" else PSO()
            evaluator = {
                "sync": SerialEvaluator(),
                "reversed": ReversedDelivery(),
                "partial": PartialScriptedEvaluator(),
            }[mode]
            with strategy_runtime_context(
                problem,
                individual_strategy(problem, algorithm=algorithm),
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
                observations.append(run.optimization.observation)
        for other in observations[1:]:
            for name in ("population", "archive"):
                assert_same_collections(
                    getattr(observations[0], name),
                    getattr(other, name),
                    ("x", "f", "g", "cv", "objective_source", "id"),
                )


@pytest.mark.parametrize("kind", ["ga", "pso"])
@allows_skipped_evaluation
def test_failed_true_rows_fall_back_to_predictions_by_id(kind: str) -> None:
    for mode in ("partial", "full"):
        problem = optional_constraint_sphere_problem()
        algorithm = baseline_ga(problem) if kind == "ga" else PSO()
        evaluator = ScriptedEvaluator()
        evaluator.script[2] = (
            [("partial", 1), ("fail", 0)] if mode == "partial" else [("fail", 0)]
        )
        feedback = RecordingFeedback()
        predictions: list[np.ndarray] = []
        surrogate = FaultyRBF(GaussianKernel(), outputs=predictions)
        with strategy_runtime_context(
            problem,
            individual_strategy(
                problem,
                algorithm=algorithm,
                manager=rbf_surrogate_manager(surrogate),
                feedback_builder=feedback,
            ),
            evaluator,
            termination=max_gen(1),
            seed=29,
            on_failure="skip",
        ) as run:
            assert drive_limited(run)[-1] is StepStatus.FINISHED
            obs = run.optimization.observation
            assert len(obs.archive) == (9 if mode == "partial" else 8)
            assert len(feedback.calls) == 1
            ids, evaluated = feedback.calls[0]
            sources, values = feedback.sources[0], feedback.values[0]
            pred_by_id = dict(zip(ids, predictions[0][:, 0], strict=True))
            if mode == "partial":
                assert len(evaluated) == 1
                assert (
                    sources.count(TRUE_SOURCE_CODE) == 1
                    and sources.count(SURROGATE_SOURCE_CODE) == 4
                )
                assert all(
                    source == TRUE_SOURCE_CODE
                    for source in objective_source_codes(obs.archive)
                )
            else:
                assert evaluated == [] and sources == [SURROGATE_SOURCE_CODE] * 5
            for cid, source, value in zip(ids, sources, values, strict=True):
                if source == SURROGATE_SOURCE_CODE:
                    assert value == pytest.approx(pred_by_id[cid], nan_ok=True)


def test_nan_worst_fallback_and_pairwise_predictions() -> None:
    problem = optional_constraint_sphere_problem()
    feedback = RecordingFeedback()
    with strategy_runtime_context(
        problem,
        individual_strategy(
            problem,
            manager=rbf_surrogate_manager(_NaNRegression()),
            feedback_builder=feedback,
        ),
        termination=max_gen(1),
        seed=31,
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        assert IMPUTED_SOURCE_CODE in feedback.sources[0]
        assert np.isfinite(run.optimization.observation.archive.get_array("f")).all()
        assert all(
            source == TRUE_SOURCE_CODE
            for source in objective_source_codes(run.optimization.observation.archive)
        )
    with strategy_runtime_context(
        problem,
        individual_strategy(
            problem,
            algorithm=PSO(),
            manager=rbf_surrogate_manager(_NaNRegression()),
            feedback_builder=ComparatorWorstFallback(MixedFeedback()),
        ),
        termination=max_gen(1),
        seed=31,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        worst = float(np.max(run.optimization.observation.population.get_array("f")))
        assert run.step() is StepStatus.ADVANCED
        pop = run.optimization.observation.population
        imputed = [
            row
            for row, source in enumerate(objective_source_codes(pop))
            if source == IMPUTED_SOURCE_CODE
        ]
        assert imputed
        for row in imputed:
            assert pop.get_array("f")[row, 0] == pytest.approx(worst)
    pairwise = PairwiseSurrogateManager(RecordingComparison())
    feedback = RecordingFeedback()
    with strategy_runtime_context(
        problem,
        individual_strategy(
            problem,
            manager=pairwise,
            acquisition=WinRateAcquisition(),
            feedback_builder=feedback,
        ),
        termination=max_gen(1),
        seed=31,
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        assert SURROGATE_SOURCE_CODE in feedback.sources[0]
        assert np.isnan(
            feedback.values[0][feedback.sources[0].index(SURROGATE_SOURCE_CODE)]
        )
        assert all(
            source == TRUE_SOURCE_CODE
            for source in objective_source_codes(run.optimization.observation.archive)
        )


@pytest.mark.parametrize("kind", ["ga", "pso"])
def test_default_ratio_planner_caps_true_evaluations_to_remaining_budget(
    kind: str,
) -> None:
    problem = optional_constraint_sphere_problem()
    feedback = RecordingFeedback()
    algorithm = baseline_ga(problem) if kind == "ga" else PSO()
    evaluator = ScriptedEvaluator()
    with strategy_runtime_context(
        problem,
        individual_strategy(problem, algorithm=algorithm, feedback_builder=feedback),
        evaluator,
        termination=max_gen(3),
        seed=37,
        hard_max_fe=9,
    ) as run:
        assert run.step() is StepStatus.ADVANCED and run.step() is StepStatus.ADVANCED
        assert (
            run.ledger.charged == 9 and len(run.optimization.observation.archive) == 9
        )
        assert len(evaluator.submitted[1].candidate_ids) == 1
        assert len(feedback.calls[0][0]) == 5
        assert (
            run.step() is StepStatus.FINISHED
            and run.optimization.finish_reason == "hard_max_fe"
        )


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (lambda ids: LedgerEvaluationPlan.of(ids[:5]), "may evaluate 1"),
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
    ],
    ids=[
        "over-limit",
        "unknown-rule",
        "missing-next",
        "two-requests",
        "replicated-promotion",
    ],
)
def test_explicit_planner_refusals_before_issuing(build, message) -> None:
    problem = optional_constraint_sphere_problem()
    evaluator = ScriptedEvaluator()
    with strategy_runtime_context(
        problem,
        individual_strategy(problem, evaluation_planner=ContractPlanner(build)),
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


def test_a_plan_naming_a_candidate_outside_the_proposal_is_refused() -> None:
    problem = optional_constraint_sphere_problem()
    with strategy_runtime_context(
        problem,
        individual_strategy(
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


def test_feedback_outside_proposal_and_non_final_delivery() -> None:
    problem = optional_constraint_sphere_problem()
    with strategy_runtime_context(
        problem,
        individual_strategy(problem, feedback_builder=UnknownCandidateFeedback()),
        termination=max_gen(2),
        seed=47,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        with pytest.raises(ValidationError, match="did not evaluate"):
            run.step()
        assert run.optimization.decision_count == 0
    algorithm, manager = (
        baseline_ga(problem, cls=RecordingGA),
        rbf_surrogate_manager(recording=True),
    )
    strategy = individual_strategy(problem, algorithm=algorithm, manager=manager)
    results = ProposalResults(
        candidates=Population([PopulationAttribute("id", np.int64, (), -1)], 0),
        predictions=None,
        plan_state=None,
        evaluated=None,
        arrived=None,
        final=False,
    )
    strategy.apply_results(
        results,
        None,
        None,
        progress=Progress(step=1, fe=8, decision_count=0, gen=0),
        comparator=object(),
    )
    assert algorithm.tells == [] and manager.ends == []


@allows_skipped_evaluation
def test_empty_population_empty_candidates_and_empty_plan_counts() -> None:
    problem = optional_constraint_sphere_problem()
    evaluator = ScriptedEvaluator()
    evaluator.default_script = [("fail", 0)]
    algorithm = baseline_ga(problem, cls=RecordingGA)
    with strategy_runtime_context(
        problem,
        individual_strategy(problem, algorithm=algorithm),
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
        individual_strategy(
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
        individual_strategy(
            problem,
            algorithm=baseline_ga(problem, cls=RecordingGA),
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


def test_retry_after_each_stage_failure_restores_state_and_charges_once() -> None:
    problem = optional_constraint_sphere_problem()
    for stage in ("predict", "post_fit", "tell", "on_generation_end"):
        algorithm, surrogate = (
            baseline_ga(problem, cls=RecordingGA),
            FaultyRBF(GaussianKernel()),
        )
        manager = rbf_surrogate_manager(surrogate)
        if stage == "predict":
            surrogate.predict_failures = [1]
        elif stage == "post_fit":
            surrogate.post_fit_failures = [1]
        elif stage == "tell":
            algorithm.fail_tell_at = [1]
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
            individual_strategy(problem, algorithm=algorithm, manager=manager),
            evaluator,
            termination=max_gen(3),
            seed=59,
        ) as run:
            assert run.step() is StepStatus.ADVANCED
            charged, submitted, population = (
                run.ledger.charged,
                len(evaluator.submitted),
                collection_ids(run.optimization.observation.population),
            )
            with pytest.raises(
                RuntimeError,
                match="the feedback was refused" if stage == "tell" else stage,
            ):
                run.step()
            after_charge = 10 if stage in ("tell", "on_generation_end") else charged
            after_submitted = submitted + (
                1 if stage in ("tell", "on_generation_end") else 0
            )
            assert (run.ledger.charged, len(evaluator.submitted)) == (
                after_charge,
                after_submitted,
            )
            assert collection_ids(run.optimization.observation.population) == population
            assert surrogate.post_fit_count == 0 and surrogate.n_features_in_ is None
            assert run.step() is StepStatus.ADVANCED
            assert (
                run.ledger.charged == 10 and len(evaluator.submitted) == submitted + 1
            )
            assert surrogate.post_fit_count == 1 and surrogate.n_features_in_ == 2


def test_parameter_updates_fixed_attributes_and_replacements() -> None:
    problem = optional_constraint_sphere_problem()
    target = RBFSurrogate(GaussianKernel(), alpha=1e-6)
    strategy = individual_strategy(problem, manager=rbf_surrogate_manager(target))
    with strategy_runtime_context(
        problem, strategy, termination=max_gen(10), seed=61
    ) as run:
        assert run.step() is StepStatus.ADVANCED and run.step() is StepStatus.ADVANCED
        assert run.ledger.charged == 10
        strategy_pos, surrogate_pos = (
            run.tree.position_of(strategy),
            run.tree.position_of(target),
        )
        run.request(SetParameter(strategy_pos, "evaluation_ratio", 0.8))
        run.request(SetParameter(surrogate_pos, "alpha", 1e-2))
        assert run.step() is StepStatus.ADVANCED
        assert (run.ledger.charged, strategy.evaluation_ratio, target.alpha) == (
            14,
            0.8,
            1e-2,
        )
        run.request(
            ReplaceComponent(
                run.tree.position_of(strategy.evaluation_planner),
                EvaluateAll(),
            )
        )
        assert run.step() is StepStatus.ADVANCED and run.ledger.charged == 19
        run.request(SetParameter(strategy_pos, "evaluation_ratio", 0.2))
        assert run.step() is StepStatus.ADVANCED and run.ledger.charged == 24
        assert strategy.evaluation_ratio == 0.2
        for name, value in (
            ("supports_async_refill", True),
            ("completion", "partial_allowed"),
            ("missing", 1),
        ):
            with pytest.raises(ConfigurationError) as refused:
                run.request(SetParameter(strategy_pos, name, value))
            assert refused.value.code == "parameter_not_settable"
        crossover = strategy.algorithm.crossover
        run.request(SetParameter(run.tree.position_of(crossover), "prob", 0.5))
        assert run.step() is StepStatus.ADVANCED and crossover.prob == 0.5
        replacement_algorithm = baseline_ga(problem, cls=RecordingGA)
        replacement_manager = rbf_surrogate_manager(recording=True)
        replacement_acquisition = MeanPrediction(direction=problem.direction)
        replacement_feedback = RecordingFeedback()
        for old, new in (
            (strategy.algorithm, replacement_algorithm),
            (strategy.surrogate_manager, replacement_manager),
            (strategy.acquisition, replacement_acquisition),
            (strategy.feedback_builder, replacement_feedback),
        ):
            run.request(ReplaceComponent(run.tree.position_of(old), new))
        assert run.step() is StepStatus.ADVANCED
        assert replacement_algorithm.tells == [] and replacement_feedback.calls == []
        replacement_algorithm = run_copy(run, replacement_algorithm)
        replacement_manager = run_copy(run, replacement_manager)
        replacement_acquisition = run_copy(run, replacement_acquisition)
        replacement_feedback = run_copy(run, replacement_feedback)
        assert (
            strategy.algorithm is replacement_algorithm
            and strategy.surrogate_manager is replacement_manager
        )
        assert (
            strategy.acquisition is replacement_acquisition
            and strategy.feedback_builder is replacement_feedback
        )
        assert (
            len(replacement_algorithm.tells) == 1
            and len(replacement_feedback.calls) == 1
            and replacement_manager.ends
        )
        replacement_strategy = individual_strategy(problem)
        run.request(
            ReplaceComponent(run.tree.position_of(strategy), replacement_strategy)
        )
        assert run.step() is StepStatus.ADVANCED
        assert root_strategy(run, IndividualBasedStrategy) is run_copy(
            run, replacement_strategy, changed=("direction",)
        )
    for ratio in (-0.25, 1.5, np.nan, np.inf, True, np.bool_(True), "0.4", None):
        with pytest.raises(ValidationError):
            individual_strategy(problem, ratio=ratio)  # ty: ignore[invalid-argument-type]
        with pytest.raises(ValidationError):
            individual_strategy(
                problem,
                ratio=ratio,  # ty: ignore[invalid-argument-type]
                evaluation_planner=EvaluateAll(),
            )
    rejected = individual_strategy(problem)
    with strategy_runtime_context(
        problem,
        rejected,
        termination=max_gen(2),
        seed=63,
        on_rejection="stop",
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        position = run.tree.position_of(rejected)
        with pytest.raises(ReplacementRejectedError) as raised:
            run.request(SetParameter(position, "evaluation_ratio", 1.5))
            run.step()
        assert raised.value.recoverable is True and run.fatal is False
        assert raised.value.diagnostics[0].code == "parameter_change_refused"
        assert rejected.evaluation_ratio == 0.4


def test_pso_parameter_and_runtime_acquisition_replacement() -> None:
    problem = optional_constraint_sphere_problem()
    algorithm = PSO()
    with strategy_runtime_context(
        problem,
        individual_strategy(problem, algorithm=algorithm),
        termination=max_gen(3),
        seed=73,
    ) as run:
        assert run.step() is StepStatus.ADVANCED and run.step() is StepStatus.ADVANCED
        run.request(SetParameter(run.tree.position_of(algorithm), "w", 0.5))
        assert run.step() is StepStatus.ADVANCED and algorithm.w == 0.5
    max_problem = maximised_sphere_problem()
    observations = []
    for replace in (False, True):
        strategy = individual_strategy(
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
                        LowerConfidenceBound(direction=max_problem.direction),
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


def test_maximization_lcb_direction_reads_bound_problem_without_copy() -> None:
    problem = maximised_sphere_problem()
    lcb = LowerConfidenceBound()
    strategy = individual_strategy(problem, acquisition=lcb)
    assert strategy.acquisition is lcb
    assert getattr(lcb, "direction", None) is None
    prediction = SurrogatePrediction.objective(
        value=np.array([[1.0], [3.0]]), std=np.ones((2, 1))
    )
    progress = Progress(step=1, fe=8, decision_count=0, gen=0)
    x = np.zeros((2, 2))
    rng = np.random.default_rng(0)
    undirected = LowerConfidenceBound().evaluate(
        x, prediction, None, rng=rng, progress=progress
    )
    strategy = individual_strategy(
        problem,
        manager=rbf_surrogate_manager(SklearnGPRSurrogate()),
        acquisition=lcb,
    )
    with strategy_runtime_context(
        problem, strategy, termination=max_gen(1), seed=79
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        directed = lcb.evaluate(x, prediction, None, rng=rng, progress=progress)
        assert lcb.direction.tolist() == [1.0]
    assert not np.allclose(undirected.scores, directed.scores)
    assert np.argmax(undirected.scores) == 0 and np.argmax(directed.scores) == 1
    child_a, child_b = MeanPrediction(), MeanPrediction()
    composite = CompositeAcquisition(
        {"a": child_a, "b": child_b}, combine_fn=product_combine
    )
    original = dict(composite.acquisitions)
    manager = CompositeSurrogateManager(
        {
            "a": GlobalSurrogateManager(RBFSurrogate(GaussianKernel())),
            "b": GlobalSurrogateManager(RBFSurrogate(GaussianKernel())),
        }
    )
    copied = individual_strategy(problem, acquisition=composite, manager=manager)
    assert copied.acquisition is composite
    assert composite.acquisitions == original
    assert composite.acquisitions["a"] is child_a
    assert composite.acquisitions["b"] is child_b
    assert getattr(child_a, "direction", None) is None
    assert getattr(child_b, "direction", None) is None
    with strategy_runtime_context(
        problem, copied, termination=max_gen(1), seed=79
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        for name in ("a", "b"):
            assert composite.acquisitions[name].direction.tolist() == [1.0]
    unchanged = CompositeAcquisition(
        {
            "a": MeanPrediction(direction=problem.direction),
            "b": WinRateAcquisition(),
        },
        combine_fn=product_combine,
    )
    assert individual_strategy(problem, acquisition=unchanged).acquisition is unchanged


def test_acquisition_prepare_receives_progress_with_beta_schedule() -> None:
    problem = optional_constraint_sphere_problem()
    acquisition = LowerConfidenceBound(beta_schedule=gp_ucb_beta_schedule(100))
    strategy = individual_strategy(
        problem,
        manager=rbf_surrogate_manager(SklearnGPRSurrogate()),
        acquisition=acquisition,
    )
    with strategy_runtime_context(
        problem, strategy, termination=max_gen(1), seed=89
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        assert len(run.optimization.observation.archive) == 10
        assert all(
            source == TRUE_SOURCE_CODE
            for source in objective_source_codes(run.optimization.observation.archive)
        )


def test_propose_and_apply_results_require_a_comparator_and_full_swarm() -> None:
    problem = optional_constraint_sphere_problem()
    strategy = individual_strategy(problem)
    progress = Progress(step=1, fe=8, decision_count=0, gen=0)
    with pytest.raises(ConfigurationError, match="comparator"):
        strategy.propose(None, None, progress=progress, limit=None, comparator=None)
    results = ProposalResults(
        candidates=Population([PopulationAttribute("id", np.int64, (), -1)], 0),
        predictions=None,
        plan_state=None,
        evaluated=None,
        arrived=None,
        final=True,
    )
    with pytest.raises(ConfigurationError, match="comparator"):
        strategy.apply_results(results, None, None, progress=progress, comparator=None)
    with strategy_runtime_context(
        problem,
        individual_strategy(problem, algorithm=partial_population_pso(problem)),
        termination=max_gen(2),
        seed=97,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        with pytest.raises(ValidationError, match="one candidate per row"):
            run.step()
        assert run.ledger.charged == 8 and run.optimization.decision_count == 0


def test_waiting_step_applies_queued_changes_after_the_open_plan() -> None:
    problem = optional_constraint_sphere_problem()
    evaluator = HeldEvaluator()
    strategy = individual_strategy(problem)
    with strategy_runtime_context(
        problem, strategy, evaluator, termination=max_gen(4), seed=101
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        evaluator.hold_new = True
        assert run.step() is StepStatus.WAITING
        old_manager = strategy.surrogate_manager
        replacement_manager = rbf_surrogate_manager(recording=True)
        run.request(
            SetParameter(run.tree.position_of(strategy), "evaluation_ratio", 0.8)
        )
        run.request(
            ReplaceComponent(run.tree.position_of(old_manager), replacement_manager)
        )
        for request_id in evaluator.held:
            evaluator.release(request_id)
        evaluator.hold_new = False
        assert run.step() is StepStatus.ADVANCED
        assert strategy.evaluation_ratio == 0.4
        assert strategy.surrogate_manager is old_manager
        assert len(evaluator.submitted) == 2
        assert run.step() is StepStatus.ADVANCED
        assert strategy.evaluation_ratio == 0.8
        replacement_manager = run_copy(run, replacement_manager)
        assert strategy.surrogate_manager is replacement_manager
        assert len(evaluator.submitted) == 3
        assert len(evaluator.submitted[-1].candidate_ids) == 4
        assert replacement_manager.ends and replacement_manager.ends[0][0] == 2


def test_empty_feedback_still_calls_on_generation_end() -> None:
    problem = optional_constraint_sphere_problem()
    algorithm = baseline_ga(problem, cls=RecordingGA)
    manager = rbf_surrogate_manager(recording=True)
    with strategy_runtime_context(
        problem,
        individual_strategy(
            problem,
            algorithm=algorithm,
            manager=manager,
            feedback_builder=NoFeedback(),
        ),
        termination=max_gen(1),
        seed=103,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        population = collection_ids(run.optimization.observation.population)
        assert run.step() is StepStatus.ADVANCED
        assert algorithm.tells == []
        assert collection_ids(run.optimization.observation.population) == population
        assert len(run.optimization.observation.archive) == 10
        assert manager.ends == [(1, 10)]


def test_explicit_ratio_planner_ignores_ratio_update_and_budget_limit() -> None:
    problem = optional_constraint_sphere_problem()
    explicit = RatioEvaluation(0.4)
    strategy = individual_strategy(problem, evaluation_planner=explicit)
    with strategy_runtime_context(
        problem, strategy, termination=max_gen(4), seed=107
    ) as run:
        assert run.step() is StepStatus.ADVANCED and run.step() is StepStatus.ADVANCED
        assert run.ledger.charged == 10
        run.request(
            SetParameter(run.tree.position_of(strategy), "evaluation_ratio", 0.8)
        )
        assert run.step() is StepStatus.ADVANCED and run.ledger.charged == 12
    evaluator = ScriptedEvaluator()
    budgeted = individual_strategy(problem, evaluation_planner=explicit)
    with strategy_runtime_context(
        problem,
        budgeted,
        evaluator,
        termination=max_gen(2),
        seed=109,
        hard_max_fe=9,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        submitted = len(evaluator.submitted)
        with pytest.raises(ValidationError, match="evaluates 2 rows"):
            run.step()
        assert run.ledger.charged == 8 and len(evaluator.submitted) == submitted
    with strategy_runtime_context(
        problem,
        individual_strategy(problem, ratio=0.0),
        termination=max_gen(1),
        seed=113,
    ) as run:
        assert run.step() is StepStatus.ADVANCED and run.step() is StepStatus.ADVANCED
        assert run.ledger.charged == 9

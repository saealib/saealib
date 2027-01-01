"""The generation-based strategy on the driven runtime."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from _support.collection_helpers import (
    IMPUTED_SOURCE_CODE,
    SURROGATE_SOURCE_CODE,
    TRUE_SOURCE_CODE,
    UNKNOWN_SOURCE_CODE,
    assert_same_collection_rows,
    assert_same_collections,
    collection_ids,
    constraint_source_codes,
    objective_source_codes,
)
from _support.component_fakes import (
    ConstantRegression,
    EmptyGA,
    FaultyGlobalManager,
    FaultyRBF,
    RecordingComparison,
    ScalingEncoder,
    TwoCandidatesAlgorithm,
)
from _support.driven_runtimes import strategy_runtime_context
from _support.evaluation_plans import ContractPlanner, EmptyPlan
from _support.feedback_fixtures import RecordingFeedback, UnknownCandidateFeedback
from _support.narrowing import root_strategy
from _support.prediction_fixtures import FixedChannelManager, FixedScoreAcquisition
from _support.problems import (
    linear_permutation_problem,
    maximised_sphere_problem,
    missing_encoder_problem,
    optional_constraint_sphere_problem,
    short_sequence_problem,
)
from _support.recording_strategies import CountingSwarm, RecordingGA, RecordingSwarm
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
    generation_strategy,
    individual_strategy,
    partial_population_pso,
    preparation_errors,
    rbf_surrogate_manager,
    tournament_genome_algorithm,
)
from _support.warnings import allows_skipped_evaluation

from saealib import (
    PSO,
    DirectStrategy,
    GenerationBasedStrategy,
    IndividualBasedStrategy,
    Optimizer,
    PreSelectionStrategy,
    RandomInitializer,
    SerialEvaluator,
    SingleObjectiveComparator,
    max_gen,
    standalone,
)
from saealib.acquisition import (
    AcquisitionFunction,
    AcquisitionResult,
    CompositeAcquisition,
    LowerConfidenceBound,
    MeanPrediction,
    ProductOfFeasibility,
    WinRateAcquisition,
)
from saealib.comparator.constraint_rule import FeasibilityFirst
from saealib.component.position import Position
from saealib.diagnostics import Severity
from saealib.evaluation_planner import (
    EvaluateAll,
    RatioEvaluation,
    TopKEvaluation,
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
    ComparatorWorstFallback,
    MixedFeedback,
    NoFeedback,
    PredictedFeedback,
    TrueOnlyFeedback,
)
from saealib.initializer import GenomeInitializer
from saealib.population import Population, PopulationAttribute
from saealib.surrogate import (
    RBFSurrogate,
    SklearnGPRSurrogate,
)
from saealib.surrogate.accuracy_evaluator import (
    KFoldAccuracyEvaluator,
    LOOAccuracyEvaluator,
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
    ArchiveObjectiveSet,
    ConstraintObjectiveSet,
    KNNObjectiveSet,
)


class _RecordingAcquisition(AcquisitionFunction):
    accepts = ("objective",)
    requires_uncertainty = False
    direction_sensitive = False

    def __init__(self) -> None:
        self.calls: list[tuple[int, int, int, int, int]] = StickyList()

    def evaluate(  # ty: ignore[incompatible-method-override]
        self, candidates_x, prediction, archive, rng=None, *, prepared=None
    ) -> AcquisitionResult:
        del archive, rng, prepared
        self.calls.append(
            (
                self.progress.step,
                self.progress.fe,
                self.progress.decision_count,
                self.progress.gen,
                len(candidates_x),
            )
        )
        return AcquisitionResult(scores=-prediction.value[:, 0].astype(np.float64))

    reads = ("progress.decision_count", "progress.fe", "progress.gen", "progress.step")


class _RecordingGlobalManager(FaultyGlobalManager):
    predicts = "training_set"
    provides_uncertainty = "unknown"

    def __init__(
        self,
        *,
        end_failures: Any = (),
        predict_failures: Any = (),
        **options: Any,
    ) -> None:
        super().__init__(end_failures=end_failures, **options)
        self.fits: list[tuple[int, int, int, int, int, int | None]] = StickyList()
        self.predict_calls: list[tuple[int, int, int, int, bool, int, int | None]] = (
            StickyList()
        )
        self.predict_failures = StickyList(predict_failures)

    def fit(
        self,
        archive,
        *,
        population=None,
        comparator=None,
        feature_encoder=None,
    ) -> None:
        self.fits.append(
            (
                self.progress.step,
                self.progress.fe,
                self.progress.decision_count,
                self.progress.gen,
                len(archive),
                None if population is None else len(population),
            )
        )
        super().fit(
            archive,
            population=population,
            comparator=comparator,
            feature_encoder=feature_encoder,
        )

    def predict(
        self,
        candidates_x,
        archive,
        *,
        refit=True,
        population=None,
        comparator=None,
        feature_encoder=None,
    ):
        self.predict_calls.append(
            (
                self.progress.step,
                self.progress.fe,
                self.progress.decision_count,
                self.progress.gen,
                bool(refit),
                len(candidates_x),
                None if population is None else len(population),
            )
        )
        ordinal = len(self.predict_calls)
        if self.predict_failures and self.predict_failures[0] == ordinal:
            self.predict_failures.pop(0)
            raise RuntimeError("predict failed")
        return super().predict(
            candidates_x,
            archive,
            refit=refit,
            population=population,
            comparator=comparator,
            feature_encoder=feature_encoder,
        )

    reads = ("progress.decision_count", "progress.fe", "progress.gen", "progress.step")


def _recording_manager(
    surrogate: Any = None,
    *,
    accuracy: Any = None,
    end_failures: Any = (),
    predict_failures: Any = (),
) -> _RecordingGlobalManager:
    base = GlobalSurrogateManager(
        RBFSurrogate(GaussianKernel()) if surrogate is None else surrogate,
        accuracy_evaluator=accuracy,
    )
    return _RecordingGlobalManager(
        surrogate=base.surrogate,
        training_set=base.training_set,
        accuracy_evaluator=base.accuracy_evaluator,
        end_failures=end_failures,
        predict_failures=predict_failures,
    )


def _assert_same_run(left: Any, right: Any, *, unordered: bool = False) -> None:
    compare = assert_same_collection_rows if unordered else assert_same_collections
    for name in ("population", "archive", "pareto_archive"):
        compare(
            getattr(left, name),
            getattr(right, name),
            ("x", "f", "g", "cv", "objective_source"),
        )


def test_builtin_ga_rbf_run_completes_with_counts_and_hooks() -> None:
    problem = optional_constraint_sphere_problem()
    acquisition = _RecordingAcquisition()
    manager = _recording_manager()
    strategy = generation_strategy(problem, manager=manager, acquisition=acquisition)
    diagnostic = encoder_diagnostics(strategy, problem)
    assert len(diagnostic) == 1
    assert (diagnostic[0].code, diagnostic[0].severity) == (
        "feature_encoder_default_selected",
        Severity.INFO,
    )
    assert diagnostic[0].path == Position.parse("strategy")
    with strategy_runtime_context(
        problem,
        strategy,
        initializer=RandomInitializer(8, 5),
        termination=max_gen(9),
        seed=17,
    ) as run:
        counters = []
        for _ in range(4):
            assert run.step() is StepStatus.ADVANCED
            counters.append(
                (
                    run.optimization.observation.step,
                    run.optimization.observation.gen,
                    run.optimization.observation.fe,
                    run.optimization.observation.decision_count,
                )
            )
        assert counters == [
            (0, 0, 8, 0),
            (1, 3, 13, 1),
            (2, 6, 18, 2),
            (3, 9, 23, 3),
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
                    float(np.sum(pop.get_array("x")[row] ** 2))
                )
    assert manager.fits == [
        (1, 8, 0, 0, 8, 5),
        (2, 13, 1, 3, 13, 5),
        (3, 18, 2, 6, 18, 5),
    ]
    assert acquisition.calls == [
        (1, 8, 0, 0, 5),
        (1, 8, 0, 1, 5),
        (2, 13, 1, 3, 5),
        (2, 13, 1, 4, 5),
        (3, 18, 2, 6, 5),
        (3, 18, 2, 7, 5),
    ]
    assert [entry[:4] for entry in manager.predict_calls] == [
        (1, 8, 0, 0),
        (1, 8, 0, 1),
        (2, 13, 1, 3),
        (2, 13, 1, 4),
        (3, 18, 2, 6),
        (3, 18, 2, 7),
    ]
    assert manager.ends == [(3, 13), (6, 18), (9, 23)]


def test_on_generation_end_counts_inner_generations(checked_runtime: Any) -> None:
    problem = optional_constraint_sphere_problem()
    manager = _recording_manager()
    strategy = generation_strategy(problem, gen_ctrl=2, manager=manager)
    optimizer = Optimizer(
        problem,
        strategy=strategy,
        initializer=RandomInitializer(8, 5),
        termination=max_gen(9),
    )
    with checked_runtime(optimizer, seed=17) as run:
        run.run()
        bound_manager = run.optimizer.strategy.surrogate_manager
    assert bound_manager.ends
    assert [gen for gen, _ in bound_manager.ends] == [3, 6, 9]


def test_standalone_counts_finished_inner_generations(checked_runtime: Any) -> None:
    problem = optional_constraint_sphere_problem()
    acquisition = _RecordingAcquisition()
    manager = _recording_manager()
    strategy = generation_strategy(
        problem, gen_ctrl=2, manager=manager, acquisition=acquisition
    )
    probe = generation_strategy(
        problem, algorithm=TwoCandidatesAlgorithm([[0.0, 0.0], [1.0, 1.0]])
    )
    optimizer = Optimizer(
        problem,
        strategy=probe,
        initializer=RandomInitializer(8, 5),
        termination=max_gen(1),
    )
    with checked_runtime(optimizer, seed=43) as run:
        assert run.step() is StepStatus.ADVANCED
        observation = run.optimizer.observation
        population = observation.population.extract(
            np.arange(len(observation.population))
        )
        archive = observation.archive.extract(np.arange(len(observation.archive)))
    comparator = SingleObjectiveComparator()

    def propose_and_apply(bound: Any, finished_gen: int) -> None:
        proposal = bound.propose(population, archive, limit=None, comparator=comparator)
        evaluated = np.ones(len(proposal.candidates), dtype=bool)
        bound.apply_results(
            ProposalResults(
                candidates=proposal.candidates,
                predictions=None,
                plan_state=None,
                evaluated=evaluated,
                arrived=evaluated,
                final=True,
            ),
            population,
            archive,
            comparator=comparator,
        )
        assert bound.progress.gen == finished_gen

    with standalone(
        strategy, problem=problem, gen=0, rng=np.random.default_rng(0)
    ) as bound:
        propose_and_apply(bound, 2)
        propose_and_apply(bound, 2)
    assert [entry[3] for entry in acquisition.calls] == [0, 1, 0, 1]
    assert [entry[3] for entry in manager.fits] == [0, 0]
    assert [gen for gen, _ in manager.ends] == [3, 3]
    with standalone(
        strategy, problem=problem, gen=3, rng=np.random.default_rng(1)
    ) as bound:
        propose_and_apply(bound, 5)
    assert [entry[3] for entry in acquisition.calls] == [0, 1, 0, 1, 3, 4]
    assert [entry[3] for entry in manager.fits] == [0, 0, 3]
    assert [gen for gen, _ in manager.ends] == [3, 3, 6]


def test_an_overridden_propose_reads_finished_generations_in_a_run(
    checked_runtime: Any,
) -> None:
    problem = optional_constraint_sphere_problem()
    seen: list[int] = []

    class Derived(GenerationBasedStrategy):
        def propose(self, population, archive, *, limit, comparator=None):
            seen.append(self.progress.gen)
            return super().propose(
                population, archive, limit=limit, comparator=comparator
            )

        reads = (
            "progress.gen",
            "progress.step",
            "progress.fe",
            "progress.decision_count",
        )

    strategy = Derived(
        2,
        algorithm=baseline_ga(problem),
        surrogate_manager=rbf_surrogate_manager(),
        acquisition=MeanPrediction(),
    )
    optimizer = Optimizer(
        problem,
        strategy=strategy,
        initializer=RandomInitializer(8, 5),
        termination=max_gen(9),
    )
    with checked_runtime(optimizer, seed=17) as run:
        run.run()
    assert seen == [0, 3, 6]


def test_gen_ctrl_zero_with_and_without_surrogate_children() -> None:
    problem = optional_constraint_sphere_problem()
    acquisition = _RecordingAcquisition()
    manager = _recording_manager()
    with strategy_runtime_context(
        problem,
        generation_strategy(
            problem, gen_ctrl=0, manager=manager, acquisition=acquisition
        ),
        initializer=RandomInitializer(8, 5),
        termination=max_gen(2),
        seed=19,
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        assert (run.optimization.observation.gen, run.ledger.charged) == (2, 18)
    assert manager.fits == []
    assert manager.predict_calls == []
    assert acquisition.calls == []
    assert manager.ends == [(1, 13), (2, 18)]
    with strategy_runtime_context(
        problem,
        generation_strategy(problem, gen_ctrl=0, manager=None, acquisition=None),
        initializer=RandomInitializer(8, 5),
        termination=max_gen(2),
        seed=19,
    ) as bare:
        assert drive_limited(bare)[-1] is StepStatus.FINISHED
        component = root_strategy(bare, GenerationBasedStrategy)
        assert component.feature_encoder is None
        assert encoder_diagnostics(component, problem) == ()
        assert (bare.optimization.observation.gen, bare.ledger.charged) == (2, 18)


def test_local_manager_records_post_fit_progress_and_keeps_loo_accuracy() -> None:
    problem = optional_constraint_sphere_problem()
    gens: list[int] = []
    surrogate = RBFSurrogate(GaussianKernel()).with_post_fit(
        lambda train_x, train_y, progress: gens.append(progress.gen)
    )
    manager = LocalSurrogateManager(
        surrogate,
        KNNObjectiveSet(5),
        accuracy_evaluator=KFoldAccuracyEvaluator(n_splits=3),
    )
    with strategy_runtime_context(
        problem,
        generation_strategy(problem, manager=manager),
        initializer=RandomInitializer(8, 5),
        termination=max_gen(3),
        seed=23,
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        assert (run.optimization.observation.gen, run.optimization.observation.fe) == (
            3,
            13,
        )
        assert manager.last_accuracy is not None
        assert manager.last_accuracy.n_samples == 8
    assert gens == [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]


def test_constrained_composite_manager_and_pairwise_feedback_refusal() -> None:
    problem = optional_constraint_sphere_problem(constrained=True)
    composite = CompositeSurrogateManager(
        {
            "objective": GlobalSurrogateManager(SklearnGPRSurrogate()),
            "constraint": GlobalSurrogateManager(
                SklearnGPRSurrogate(),
                training_set=ConstraintObjectiveSet(),
            ),
        }
    )
    acquisition = CompositeAcquisition(
        {"objective": MeanPrediction(), "constraint": ProductOfFeasibility()},
        combine_fn=product_combine,
    )
    with strategy_runtime_context(
        problem,
        generation_strategy(problem, manager=composite, acquisition=acquisition),
        initializer=RandomInitializer(8, 5),
        termination=max_gen(3),
        seed=29,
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
        sources = objective_source_codes(obs.population)
        assert SURROGATE_SOURCE_CODE in sources
        predicted_rows = [
            row for row, code in enumerate(sources) if code == SURROGATE_SOURCE_CODE
        ]
        for row in predicted_rows:
            value = obs.population.get_array("g")[row, 0]
            assert np.isfinite(value)
            assert obs.population.get_array("cv")[row] == pytest.approx(max(0.0, value))
        assert any(
            obs.population.get_array("g")[row, 0] != 0.0 for row in predicted_rows
        )
    problem = optional_constraint_sphere_problem()
    pairwise = PairwiseSurrogateManager(RecordingComparison())
    with strategy_runtime_context(
        problem,
        generation_strategy(
            problem,
            gen_ctrl=1,
            manager=pairwise,
            acquisition=WinRateAcquisition(),
        ),
        initializer=RandomInitializer(8, 5),
        termination=max_gen(3),
        seed=31,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        with pytest.raises(ValidationError, match="objective channel"):
            run.step()
        assert run.ledger.charged == 8


class _FeedbackRecordingGA(RecordingGA):
    def __init__(self, **options: Any) -> None:
        super().__init__(**options)
        self.feedbacks: list[Any] = []

    def tell(self, population, offspring, feedback, *, comparator):
        self.feedbacks.append(feedback)
        population = super().tell(
            population, offspring, feedback, comparator=comparator
        )
        return population


def test_generation_inner_generations_receive_predicted_constraint_values() -> None:
    problem = optional_constraint_sphere_problem(constrained=True)
    manager = CompositeSurrogateManager(
        {
            "objective": GlobalSurrogateManager(RBFSurrogate(GaussianKernel())),
            "constraint": GlobalSurrogateManager(
                ConstantRegression(3.0), ConstraintObjectiveSet()
            ),
        }
    )
    algorithm = baseline_ga(problem, cls=_FeedbackRecordingGA)
    with strategy_runtime_context(
        problem,
        generation_strategy(
            problem,
            gen_ctrl=1,
            algorithm=algorithm,
            manager=manager,
            feedback_builder=TrueOnlyFeedback(),
        ),
        initializer=RandomInitializer(8, 5),
        termination=max_gen(3),
        seed=3,
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
    inner = [item for item in algorithm.feedbacks if not item.evaluated_mask.any()]
    evaluated = [item for item in algorithm.feedbacks if item.evaluated_mask.all()]
    assert inner and evaluated
    for feedback in inner:
        np.testing.assert_allclose(feedback.g, 3.0)
        np.testing.assert_allclose(feedback.cv, 3.0)
    for feedback in evaluated:
        np.testing.assert_allclose(feedback.cv, np.maximum(0.0, feedback.g[:, 0]))
        assert not np.allclose(feedback.g, 3.0)


def test_generation_with_predicted_feedback_keeps_evaluated_constraints() -> None:
    problem = optional_constraint_sphere_problem(constrained=True)
    manager = CompositeSurrogateManager(
        {
            "objective": GlobalSurrogateManager(RBFSurrogate(GaussianKernel())),
            "constraint": GlobalSurrogateManager(
                ConstantRegression(3.0), ConstraintObjectiveSet()
            ),
        }
    )
    algorithm = baseline_ga(problem, cls=_FeedbackRecordingGA)
    with strategy_runtime_context(
        problem,
        generation_strategy(
            problem,
            gen_ctrl=1,
            algorithm=algorithm,
            manager=manager,
            feedback_builder=PredictedFeedback(),
        ),
        initializer=RandomInitializer(8, 5),
        termination=max_gen(3),
        seed=3,
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        observation = run.optimization.observation
        population = observation.population
        for row in range(len(population)):
            expected = float(np.sum(population.get_array("x")[row]))
            assert population.get_array("g")[row, 0] == pytest.approx(expected)
            assert population.get_array("cv")[row] == pytest.approx(max(0.0, expected))
        assert all(
            code == TRUE_SOURCE_CODE for code in constraint_source_codes(population)
        )
        assert all(
            code == TRUE_SOURCE_CODE
            for code in constraint_source_codes(observation.archive)
        )
    predicted = [item for item in algorithm.feedbacks if item.g is not None]
    evaluated = [item for item in algorithm.feedbacks if item.g is None]
    assert predicted and evaluated
    for feedback in predicted:
        np.testing.assert_allclose(feedback.g, 3.0)
        np.testing.assert_allclose(feedback.cv, 3.0)
    for feedback in evaluated:
        assert all(code == SURROGATE_SOURCE_CODE for code in feedback.source.tolist())
        assert not feedback.evaluated_mask.any()


def test_generation_reports_unusable_constraint_prediction_once() -> None:
    problem = optional_constraint_sphere_problem(constrained=True)
    manager = CompositeSurrogateManager(
        {
            "objective": GlobalSurrogateManager(RBFSurrogate(GaussianKernel())),
            "first": GlobalSurrogateManager(
                ConstantRegression(3.0), ConstraintObjectiveSet()
            ),
            "second": GlobalSurrogateManager(
                ConstantRegression(7.0), ConstraintObjectiveSet()
            ),
        }
    )
    with strategy_runtime_context(
        problem,
        generation_strategy(problem, gen_ctrl=2, manager=manager),
        initializer=RandomInitializer(8, 5),
        termination=max_gen(2),
        seed=3,
    ) as run:
        with pytest.warns(RuntimeWarning, match="constraint") as caught:
            assert drive_limited(run)[-1] is StepStatus.FINISHED
        assert len(caught) == 1


def test_generation_zero_inner_generations_reports_multiple_channels() -> None:
    problem = optional_constraint_sphere_problem(constrained=True)
    manager = CompositeSurrogateManager(
        {
            "objective": GlobalSurrogateManager(RBFSurrogate(GaussianKernel())),
            "first": GlobalSurrogateManager(
                ConstantRegression(3.0), ConstraintObjectiveSet()
            ),
            "second": GlobalSurrogateManager(
                ConstantRegression(7.0), ConstraintObjectiveSet()
            ),
        }
    )
    with strategy_runtime_context(
        problem,
        generation_strategy(
            problem,
            gen_ctrl=0,
            manager=manager,
            feedback_builder=PredictedFeedback(),
        ),
        initializer=RandomInitializer(8, 5),
        termination=max_gen(2),
        seed=3,
    ) as run:
        with pytest.warns(RuntimeWarning, match="prediction channels") as caught:
            assert drive_limited(run)[-1] is StepStatus.FINISHED
        assert len(caught) == 1
        observation = run.optimization.observation
        for collection in (observation.population, observation.archive):
            x = np.asarray(collection.get_array("x"), dtype=float)
            expected_g = np.sum(x, axis=1)
            np.testing.assert_allclose(collection.get_array("g")[:, 0], expected_g)
            np.testing.assert_allclose(
                collection.get_array("cv"), np.maximum(0.0, expected_g)
            )
            assert all(
                code == TRUE_SOURCE_CODE for code in constraint_source_codes(collection)
            )


def test_permutation_run_diagnostics_and_object_space_assembly() -> None:
    problem = linear_permutation_problem()
    strategy = generation_strategy(
        problem,
        algorithm=tournament_genome_algorithm(problem),
    )
    diagnostic = encoder_diagnostics(strategy, problem)
    assert len(diagnostic) == 1
    assert (diagnostic[0].code, diagnostic[0].severity) == (
        "feature_encoder_default_selected",
        Severity.WARNING,
    )
    assert diagnostic[0].path == Position.parse("strategy")
    with strategy_runtime_context(
        problem,
        strategy,
        initializer=GenomeInitializer(8, 5),
        termination=max_gen(3),
        seed=37,
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        assert all(
            source == TRUE_SOURCE_CODE
            for source in objective_source_codes(run.optimization.observation.archive)
        )
    object_problem = missing_encoder_problem()
    with_manager = generation_strategy(
        object_problem,
        algorithm=baseline_ga(optional_constraint_sphere_problem()),
        manager=rbf_surrogate_manager(),
    )
    assert preparation_errors(with_manager, object_problem)
    bare = generation_strategy(
        object_problem,
        gen_ctrl=0,
        algorithm=baseline_ga(optional_constraint_sphere_problem()),
        manager=None,
        acquisition=None,
    )
    assert (
        bare.feature_encoder is None and encoder_diagnostics(bare, object_problem) == ()
    )


def test_pso_gen_ctrl_two_completes_with_true_population() -> None:
    problem = optional_constraint_sphere_problem()
    with strategy_runtime_context(
        problem,
        generation_strategy(problem, algorithm=configured_swarm(problem)),
        initializer=RandomInitializer(8, 5),
        termination=max_gen(6),
        seed=41,
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        obs = run.optimization.observation
        assert (obs.gen, obs.fe, obs.decision_count) == (6, 18, 2)
        assert all(
            source == TRUE_SOURCE_CODE
            for source in objective_source_codes(obs.population)
        )
        assert np.isfinite(obs.population.get_array("pbest_f")).all()


def test_inner_predict_and_acquisition_receive_inner_progress_and_population() -> None:
    problem = optional_constraint_sphere_problem()
    acquisition = _RecordingAcquisition()
    manager = _recording_manager()
    with strategy_runtime_context(
        problem,
        generation_strategy(problem, manager=manager, acquisition=acquisition),
        initializer=RandomInitializer(8, 5),
        termination=max_gen(3),
        seed=43,
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
    assert manager.fits == [(1, 8, 0, 0, 8, 5)]
    assert manager.predict_calls == [
        (1, 8, 0, 0, False, 5, 5),
        (1, 8, 0, 1, False, 5, 5),
    ]
    assert acquisition.calls == [(1, 8, 0, 0, 5), (1, 8, 0, 1, 5)]


def test_proposal_predictions_none_children_and_explicit_predicted_feedback() -> None:
    problem = optional_constraint_sphere_problem()
    strategy = generation_strategy(problem)
    with strategy_runtime_context(
        problem,
        strategy,
        initializer=RandomInitializer(8, 5),
        termination=max_gen(6),
        seed=47,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        tree = run.tree
        strategy_position = tree.position_of(strategy)
        paths = {str(position) for position in tree.children_of(strategy_position)}
        assert paths == {
            "strategy.algorithm",
            "strategy.surrogate_manager",
            "strategy.acquisition",
            "strategy.evaluation_planner",
            "strategy.feedback_builder",
        }
        population = run.optimization.published.population.extract(
            np.arange(len(run.optimization.published.population))
        )
        archive = run.optimization.published.archive.extract(
            np.arange(len(run.optimization.published.archive))
        )
        proposal = strategy.propose(
            population,
            archive,
            limit=None,
            comparator=run.optimization.root.comparator,
        )
        assert proposal.predictions is None
        assert proposal.generations == 3


def test_generation_based_plan_orders_scored_candidates_by_predicted_constraints(
    checked_runtime: Any,
) -> None:
    problem = optional_constraint_sphere_problem(constrained=True)
    rows = [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]]
    channels = {
        "objective": (np.array([[5.0], [4.0], [3.0], [2.0], [1.0]]), "objective"),
        "constraint": (np.array([[0.0], [2.0], [1.0], [0.0], [3.0]]), "constraint"),
    }
    strategy = GenerationBasedStrategy(
        0,
        algorithm=TwoCandidatesAlgorithm(rows),
        surrogate_manager=FixedChannelManager(channels),
        acquisition=FixedScoreAcquisition([10.0, 100.0, 50.0, 20.0, 200.0]),
        evaluation_planner=TopKEvaluation(3),
    )
    comparator = SingleObjectiveComparator(constraint_rule=FeasibilityFirst())
    optimizer = Optimizer(
        problem,
        strategy=strategy,
        initializer=RandomInitializer(8, 5),
        termination=max_gen(1),
        comparator=comparator,
    )
    with checked_runtime(optimizer, seed=3) as runtime:
        assert runtime.step() is StepStatus.ADVANCED
        observation = runtime.optimizer.observation
        population = observation.population.extract(
            np.arange(len(observation.population))
        )
        archive = observation.archive.extract(np.arange(len(observation.archive)))
        proposal = runtime.optimizer.strategy.propose(
            population,
            archive,
            limit=None,
            comparator=runtime.optimizer.comparator,
        )
    np.testing.assert_array_equal(proposal.scores, [3.0, 1.0, 2.0, 4.0, 0.0])
    ids = proposal.candidates.get_array("id")
    assert proposal.plan.requests[0].candidate_ids.tolist() == ids[[3, 0, 2]].tolist()


class _ProposalLog(GenerationBasedStrategy):
    def __init__(self, gen_ctrl: int, **parts: Any) -> None:
        super().__init__(gen_ctrl, **parts)
        self.proposals: list[Any] = []

    def propose(
        self,
        population: Any,
        archive: Any,
        *,
        limit: int | None,
        comparator: Any = None,
    ) -> Any:
        proposal = super().propose(
            population, archive, limit=limit, comparator=comparator
        )
        self.proposals.append((proposal, archive.extract(np.arange(len(archive)))))
        return proposal


@pytest.mark.parametrize("gen_ctrl", [0, 2])
@pytest.mark.parametrize("part", ["ratio", "topk", "predicted"])
def test_the_evaluated_generation_is_predicted_and_scored_when_a_part_needs_it(
    gen_ctrl: int, part: str
) -> None:
    problem = optional_constraint_sphere_problem()
    parts: dict[str, Any] = {
        "ratio": {"evaluation_planner": RatioEvaluation(0.4)},
        "topk": {"evaluation_planner": TopKEvaluation(2)},
        "predicted": {"feedback_builder": PredictedFeedback()},
    }[part]
    strategy = _ProposalLog(
        gen_ctrl,
        algorithm=baseline_ga(problem),
        surrogate_manager=rbf_surrogate_manager(),
        acquisition=MeanPrediction(),
        **parts,
    )
    with strategy_runtime_context(
        problem,
        strategy,
        initializer=RandomInitializer(8, 5),
        termination=max_gen(6),
        seed=47,
    ) as run:
        while run.step() is not StepStatus.FINISHED:
            pass
        assert strategy.proposals
        for proposal, archive in strategy.proposals:
            candidates = proposal.candidates
            manager = rbf_surrogate_manager()
            manager.surrogate.fit(archive.get_array("x"), archive.get_array("f"))
            expected = manager.surrogate.predict(candidates.get_array("x")).value
            np.testing.assert_allclose(proposal.predictions.value, expected, rtol=1e-5)
            planned = [
                int(value)
                for request in proposal.plan.requests
                for value in request.candidate_ids
            ]
            ids = candidates.get_array("id")
            if part == "predicted":
                assert proposal.scores is None
                assert planned == ids.tolist()
            else:
                best = np.argsort(expected[:, 0], kind="stable")[:2]
                assert set(planned) == set(ids[best].tolist())


@pytest.mark.parametrize("composite", [False, True])
def test_a_manager_that_measures_accuracy_is_fitted_at_gen_ctrl_zero(
    composite: bool,
) -> None:
    problem = optional_constraint_sphere_problem()

    def values(measured: bool) -> tuple[Any, np.ndarray]:
        manager: Any = GlobalSurrogateManager(
            RBFSurrogate(GaussianKernel()),
            accuracy_evaluator=LOOAccuracyEvaluator() if measured else None,
        )
        if composite:
            manager = CompositeSurrogateManager({"objective": manager})
        with strategy_runtime_context(
            problem,
            generation_strategy(problem, gen_ctrl=0, manager=manager),
            initializer=RandomInitializer(8, 5),
            termination=max_gen(3),
            seed=47,
        ) as run:
            while run.step() is not StepStatus.FINISHED:
                pass
            observation = run.optimization.observation
            return (
                observation.surrogate_accuracy["strategy.surrogate_manager"],
                observation.archive.get_array("x").copy(),
            )

    accuracy, x = values(True)
    assert accuracy is not None and "spearman" in accuracy.metrics
    without, same_x = values(False)
    assert without is None
    np.testing.assert_array_equal(x, same_x)


@pytest.mark.parametrize("kind", ["ga", "pso"])
def test_split_reversed_and_partial_deliveries_match_sync(kind: str) -> None:
    observations = []
    acquisitions = []
    for mode in ("sync", "reversed", "partial"):
        problem = optional_constraint_sphere_problem()
        algorithm = baseline_ga(problem) if kind == "ga" else configured_swarm(problem)
        evaluator = {
            "sync": SerialEvaluator(),
            "reversed": ReversedDelivery(),
            "partial": PartialScriptedEvaluator(),
        }[mode]
        acquisition = _RecordingAcquisition()
        with strategy_runtime_context(
            problem,
            generation_strategy(problem, algorithm=algorithm, acquisition=acquisition),
            evaluator,
            initializer=RandomInitializer(8, 5),
            termination=max_gen(6),
            seed=53,
            **({"max_pending": 2} if mode == "reversed" else {}),
        ) as run:
            if mode == "reversed":
                assert isinstance(evaluator, ReversedDelivery)
                assert run.step() is StepStatus.ADVANCED
                evaluator.reverse = True
                assert drive_limited(run)[-1] is StepStatus.FINISHED
                assert evaluator.delivered[:4] == [1, 2, 4, 3]
            else:
                assert drive_limited(run)[-1] is StepStatus.FINISHED
            observations.append(run.optimization.observation)
            acquisitions.append(acquisition.calls)
    for other in observations[1:]:
        _assert_same_run(observations[0], other, unordered=True)
    assert acquisitions[0] == acquisitions[1] == acquisitions[2]
    assert [call[3] for call in acquisitions[0]] == [0, 1, 3, 4]


def test_waiting_reuses_inner_loop_and_defers_queued_gen_ctrl() -> None:
    problem = optional_constraint_sphere_problem()
    evaluator = HeldEvaluator()
    acquisition = _RecordingAcquisition()
    manager = _recording_manager()
    strategy = generation_strategy(problem, manager=manager, acquisition=acquisition)
    with strategy_runtime_context(
        problem,
        strategy,
        evaluator,
        initializer=RandomInitializer(8, 5),
        termination=max_gen(10),
        seed=59,
        max_pending=2,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        evaluator.hold_new = True
        assert run.step() is StepStatus.WAITING
        assert len(acquisition.calls) == 2
        run.request(SetParameter(run.tree.position_of(strategy), "gen_ctrl", 0))
        assert run.step() is StepStatus.WAITING
        assert len(acquisition.calls) == 2
        for request_id in list(evaluator.held):
            evaluator.release(request_id)
        assert run.step() is StepStatus.ADVANCED
        assert (run.optimization.gen, manager.ends) == (3, [(3, 13)])
        assert len(acquisition.calls) == 2
        evaluator.held.clear()
        assert run.step() is StepStatus.WAITING
        assert len(acquisition.calls) == 2
        for request_id in list(evaluator.held):
            evaluator.release(request_id)
        assert run.step() is StepStatus.ADVANCED
        assert (run.optimization.gen, manager.ends) == (4, [(3, 13), (4, 18)])
    assert manager.fits == [(1, 8, 0, 0, 8, 5)]
    assert len(manager.predict_calls) == 2


@pytest.mark.parametrize("kind", ["ga", "pso"])
@pytest.mark.parametrize("mode", ["partial", "full"])
@allows_skipped_evaluation
def test_partial_and_full_failure_with_true_only_feedback(kind: str, mode: str) -> None:
    problem = optional_constraint_sphere_problem()
    algorithm = (
        baseline_ga(problem, cls=RecordingGA)
        if kind == "ga"
        else configured_swarm(problem, cls=RecordingSwarm)
    )
    evaluator = ScriptedEvaluator()
    evaluator.script[2] = (
        [("partial", 3), ("fail", 0)] if mode == "partial" else [("fail", 0)]
    )
    manager = rbf_surrogate_manager(recording=True)
    with strategy_runtime_context(
        problem,
        generation_strategy(problem, algorithm=algorithm, manager=manager),
        evaluator,
        initializer=RandomInitializer(8, 5),
        termination=max_gen(3),
        seed=61,
        on_failure="skip",
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        obs = run.optimization.observation
        expected_archive = 11 if mode == "partial" else 8
        assert (obs.gen, obs.fe, obs.decision_count) == (3, 13, 1)
        assert len(obs.archive) == expected_archive
        assert all(
            source == TRUE_SOURCE_CODE for source in objective_source_codes(obs.archive)
        )
        assert manager.ends == [(3, expected_archive)]
        if kind == "ga":
            assert len(algorithm.tells) == (3 if mode == "partial" else 2)
            if mode == "partial":
                assert len(algorithm.tells[-1]) == 3
        else:
            assert algorithm.tells == 3
            evaluated = 3 if mode == "partial" else 0
            assert sorted(objective_source_codes(obs.population)) == [
                *[TRUE_SOURCE_CODE] * evaluated,
                *[UNKNOWN_SOURCE_CODE] * (5 - evaluated),
            ]


@allows_skipped_evaluation
def test_partial_failure_worst_fallback_no_feedback_and_empty_plan() -> None:
    class _RecordingFallback(ComparatorWorstFallback):
        def __init__(self) -> None:
            super().__init__(MixedFeedback())
            self.calls: list[tuple[Any, Any, Any]] = []

        def build(
            self,
            candidates,
            prediction,
            evaluation,
            evaluated_indices,
            problem=None,
            *,
            population,
            comparator,
        ):
            result = super().build(
                candidates,
                prediction,
                evaluation,
                evaluated_indices,
                problem,
                population=population,
                comparator=comparator,
            )
            order = comparator.sort_population(population)
            fallback = population.get_array("f")[order[-1]].copy()
            self.calls.append(
                (
                    np.asarray(result.source),
                    np.asarray(result.f, dtype=float),
                    fallback,
                )
            )
            return result

    problem = optional_constraint_sphere_problem()
    evaluator = ScriptedEvaluator()
    evaluator.script[2] = [("partial", 3), ("fail", 0)]
    feedback = _RecordingFallback()
    with strategy_runtime_context(
        problem,
        generation_strategy(problem, feedback_builder=feedback),
        evaluator,
        initializer=RandomInitializer(8, 5),
        on_failure="skip",
        termination=max_gen(3),
        seed=67,
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        assert (run.optimization.gen, len(run.optimization.observation.archive)) == (
            3,
            11,
        )
        assert all(
            source == TRUE_SOURCE_CODE
            for source in objective_source_codes(run.optimization.observation.archive)
        )
    assert len(feedback.calls) == 1
    sources, values, fallback = feedback.calls[0]
    assert sources.tolist().count(TRUE_SOURCE_CODE) == 3
    assert sources.tolist().count(IMPUTED_SOURCE_CODE) == 2
    assert SURROGATE_SOURCE_CODE not in sources.tolist()
    for row in np.flatnonzero(sources == IMPUTED_SOURCE_CODE):
        assert np.isfinite(values[row]).all()
        np.testing.assert_allclose(values[row], fallback)
    algorithm = baseline_ga(problem, cls=RecordingGA)
    manager = rbf_surrogate_manager(recording=True)
    with strategy_runtime_context(
        problem,
        generation_strategy(
            problem,
            algorithm=algorithm,
            manager=manager,
            feedback_builder=NoFeedback(),
        ),
        initializer=RandomInitializer(8, 5),
        termination=max_gen(3),
        seed=67,
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        assert len(algorithm.tells) == 2
        assert len(run.optimization.observation.archive) == 13
        assert manager.ends == [(3, 13)]
    manager = rbf_surrogate_manager(recording=True)
    with strategy_runtime_context(
        problem,
        generation_strategy(problem, manager=manager, evaluation_planner=EmptyPlan()),
        initializer=RandomInitializer(8, 5),
        termination=max_gen(6),
        seed=67,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
        assert (
            run.optimization.gen,
            run.optimization.decision_count,
            run.ledger.charged,
            len(run.optimization.observation.archive),
        ) == (3, 0, 8, 8)
        assert manager.ends == [(3, 8)]
    with strategy_runtime_context(
        problem,
        generation_strategy(
            problem,
            gen_ctrl=1,
            feedback_builder=UnknownCandidateFeedback(),
        ),
        ScriptedEvaluator(),
        initializer=RandomInitializer(8, 5),
        termination=max_gen(6),
        seed=67,
    ) as refused:
        assert refused.step() is StepStatus.ADVANCED
        with pytest.raises(ValidationError, match="did not evaluate"):
            refused.step()
        assert refused.optimization.decision_count == 0


def test_hard_budget_ga_and_pso() -> None:
    problem = optional_constraint_sphere_problem()
    acquisition = _RecordingAcquisition()
    algorithm = baseline_ga(problem, cls=RecordingGA)
    with strategy_runtime_context(
        problem,
        generation_strategy(problem, algorithm=algorithm, acquisition=acquisition),
        ScriptedEvaluator(),
        initializer=RandomInitializer(8, 5),
        termination=max_gen(10),
        seed=71,
        hard_max_fe=10,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.FINISHED
        assert (run.optimization.gen, run.ledger.charged) == (0, 8)
        assert algorithm.asks == [5, 5, 5]
        assert acquisition.calls == [(1, 8, 0, 0, 5), (1, 8, 0, 1, 5)]
        assert len(root_strategy(run, GenerationBasedStrategy).algorithm.tells) == 2
        assert run.optimization.finish_reason == "hard_max_fe"
    acquisition = _RecordingAcquisition()
    manager = _recording_manager()
    with strategy_runtime_context(
        problem,
        generation_strategy(
            problem,
            algorithm=configured_swarm(problem),
            manager=manager,
            acquisition=acquisition,
        ),
        ScriptedEvaluator(),
        initializer=RandomInitializer(8, 5),
        termination=max_gen(10),
        seed=71,
        hard_max_fe=10,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        population_x = run.optimization.published.population.get_array("x").copy()
        assert run.step() is StepStatus.FINISHED
        assert run.optimization.finish_reason == "hard_max_fe"
        assert run.ledger.charged == 8
        assert acquisition.calls == [(1, 8, 0, 0, 5), (1, 8, 0, 1, 5)]
        assert manager.fits
        assert manager.predict_calls
        np.testing.assert_array_equal(
            run.optimization.published.population.get_array("x"), population_x
        )
    acquisition = _RecordingAcquisition()
    with strategy_runtime_context(
        problem,
        generation_strategy(
            problem,
            algorithm=configured_swarm(problem),
            acquisition=acquisition,
        ),
        ScriptedEvaluator(),
        initializer=RandomInitializer(8, 5),
        termination=max_gen(10),
        seed=71,
        hard_max_fe=13,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
        assert (
            run.optimization.gen,
            run.ledger.charged,
            run.optimization.decision_count,
        ) == (3, 13, 1)
        assert acquisition.calls == [(1, 8, 0, 0, 5), (1, 8, 0, 1, 5)]
        assert run.step() is StepStatus.FINISHED
        assert run.optimization.finish_reason == "hard_max_fe"
    algorithm = baseline_ga(problem, cls=RecordingGA)
    acquisition = _RecordingAcquisition()
    manager = _recording_manager()
    strategy = generation_strategy(
        problem, algorithm=algorithm, manager=manager, acquisition=acquisition
    )
    with strategy_runtime_context(
        problem,
        strategy,
        ScriptedEvaluator(),
        initializer=RandomInitializer(8, 5),
        termination=max_gen(10),
        seed=71,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        population = run.optimization.published.population.extract(
            np.arange(len(run.optimization.published.population))
        )
        archive = run.optimization.published.archive.extract(
            np.arange(len(run.optimization.published.archive))
        )
        proposal = strategy.propose(
            population,
            archive,
            limit=0,
            comparator=run.optimization.root.comparator,
        )
        assert proposal.generations == 3 and len(proposal.candidates) > 0
        assert algorithm.asks == [5, 5, 5]
        assert manager.fits and manager.predict_calls
        assert acquisition.calls


class _SwarmThatNeedsEveryValue(PSO):
    def tell(self, population, offspring, feedback, *, comparator):
        population = super().tell(
            population, offspring, feedback, comparator=comparator
        )
        return population


def test_candidates_over_budget_and_explicit_planner_refusals() -> None:
    problem = optional_constraint_sphere_problem()
    evaluator = ScriptedEvaluator()
    with strategy_runtime_context(
        problem,
        generation_strategy(
            problem,
            gen_ctrl=1,
            algorithm=TwoCandidatesAlgorithm([[0.5, 0.5], [-0.5, 0.5]]),
        ),
        evaluator,
        initializer=RandomInitializer(8, 5),
        termination=max_gen(10),
        seed=73,
        hard_max_fe=9,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.FINISHED
        assert len(evaluator.submitted) == 1
        assert run.ledger.charged == 8
        assert run.optimization.finish_reason == "hard_max_fe"
    for build, message in (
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
        (
            lambda ids: LedgerEvaluationPlan(
                requests=(PlannedEvaluation(candidate_ids=np.empty(0, dtype=np.int64)),)
            ),
            "empty candidate ID list",
        ),
    ):
        problem = optional_constraint_sphere_problem()
        evaluator = ScriptedEvaluator()
        with strategy_runtime_context(
            problem,
            generation_strategy(
                problem,
                algorithm=TwoCandidatesAlgorithm([[0.5, 0.5], [-0.5, 0.5]]),
                evaluation_planner=ContractPlanner(build),
            ),
            evaluator,
            initializer=RandomInitializer(8, 5),
            termination=max_gen(3),
            seed=79,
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
    problem = optional_constraint_sphere_problem()
    evaluator = ScriptedEvaluator()
    with strategy_runtime_context(
        problem,
        generation_strategy(
            problem,
            algorithm=configured_swarm(problem, cls=_SwarmThatNeedsEveryValue),
            evaluation_planner=ContractPlanner(
                lambda ids: LedgerEvaluationPlan.of(ids[:2])
            ),
        ),
        evaluator,
        initializer=RandomInitializer(8, 5),
        termination=max_gen(3),
        seed=79,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        submitted = len(evaluator.submitted)
        with pytest.raises(ValidationError, match="evaluates 2 rows for 5 candidates"):
            run.step()
        assert run.ledger.charged == 8 and len(evaluator.submitted) == submitted
    problem = optional_constraint_sphere_problem()
    evaluator = ScriptedEvaluator()
    with strategy_runtime_context(
        problem,
        generation_strategy(
            problem,
            algorithm=configured_swarm(problem, cls=_SwarmThatNeedsEveryValue),
            evaluation_planner=EmptyPlan(),
        ),
        evaluator,
        initializer=RandomInitializer(8, 5),
        termination=max_gen(3),
        seed=79,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        submitted = len(evaluator.submitted)
        with pytest.raises(ValidationError, match="evaluates 0 rows for 5 candidates"):
            run.step()
        assert run.ledger.charged == 8 and len(evaluator.submitted) == submitted


def test_plan_naming_candidate_outside_proposal_is_refused() -> None:
    problem = optional_constraint_sphere_problem()
    with strategy_runtime_context(
        problem,
        generation_strategy(
            problem,
            evaluation_planner=ContractPlanner(
                lambda ids: LedgerEvaluationPlan.of([int(ids[0]), 999])
            ),
        ),
        ScriptedEvaluator(),
        initializer=RandomInitializer(8, 5),
        termination=max_gen(3),
        seed=83,
    ) as outside:
        assert outside.step() is StepStatus.ADVANCED
        submitted = len(outside.optimization.plans)
        with pytest.raises(ValidationError, match="999"):
            outside.step()
        assert (
            outside.ledger.charged == 8 and len(outside.optimization.plans) == submitted
        )


def test_non_final_delivery_and_comparator_guards() -> None:
    problem = optional_constraint_sphere_problem()
    algorithm, manager = (
        baseline_ga(problem, cls=RecordingGA),
        rbf_surrogate_manager(recording=True),
    )
    strategy = generation_strategy(problem, algorithm=algorithm, manager=manager)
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
    with pytest.raises(ConfigurationError, match="GenerationBasedStrategy"):
        strategy.propose(None, None, limit=None, comparator=None)
    with pytest.raises(ConfigurationError, match="GenerationBasedStrategy"):
        strategy.apply_results(results, results.candidates, None, comparator=None)


@allows_skipped_evaluation
def test_empty_population_and_empty_candidates_end_with_empty_proposal() -> None:
    problem = optional_constraint_sphere_problem()
    evaluator = ScriptedEvaluator()
    evaluator.default_script = [("fail", 0)]
    algorithm = baseline_ga(problem, cls=RecordingGA)
    with strategy_runtime_context(
        problem,
        generation_strategy(problem, algorithm=algorithm),
        evaluator,
        initializer=RandomInitializer(8, 5),
        termination=max_gen(2),
        seed=97,
        on_failure="skip",
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.FINISHED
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
    manager = _recording_manager()
    with strategy_runtime_context(
        problem,
        generation_strategy(
            problem, algorithm=baseline_ga(problem, cls=EmptyGA), manager=manager
        ),
        initializer=RandomInitializer(8, 5),
        termination=max_gen(2),
        seed=97,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.FINISHED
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
    algorithm = configured_swarm(problem, cls=CountingSwarm)
    manager = _recording_manager()
    acquisition = _RecordingAcquisition()
    strategy = generation_strategy(
        problem, algorithm=algorithm, manager=manager, acquisition=acquisition
    )
    with strategy_runtime_context(
        problem,
        strategy,
        initializer=RandomInitializer(8, 5),
        termination=max_gen(2),
        seed=97,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        population = run.optimization.published.population.extract(
            np.empty(0, dtype=np.intp)
        )
        archive = run.optimization.published.archive.extract(np.empty(0, dtype=np.intp))
        proposal = strategy.propose(
            population,
            archive,
            limit=None,
            comparator=run.optimization.root.comparator,
        )
        assert proposal.generations == 0 and len(proposal.candidates) == 0
    assert algorithm.asks == []
    assert manager.fits == []
    assert manager.predict_calls == []
    assert acquisition.calls == []


def test_rollback_retry_after_predict_tell_and_generation_end_failures() -> None:
    problem = optional_constraint_sphere_problem()
    reference_problem = optional_constraint_sphere_problem()
    reference_manager = GlobalSurrogateManager(
        RBFSurrogate(GaussianKernel()),
        accuracy_evaluator=KFoldAccuracyEvaluator(n_splits=3),
    )
    reference_strategy = generation_strategy(
        reference_problem, manager=reference_manager
    )
    with strategy_runtime_context(
        reference_problem,
        reference_strategy,
        SerialEvaluator(),
        initializer=RandomInitializer(8, 5),
        termination=max_gen(3),
        seed=101,
    ) as reference:
        assert reference.step() is StepStatus.ADVANCED
        assert reference.step() is StepStatus.ADVANCED
        reference_state = reference.optimization.observation
        reference_streams = reference.streams.export_state()
        reference_population = reference_state.population.extract(
            np.arange(len(reference_state.population))
        )
        reference_archive = reference_state.archive.extract(
            np.arange(len(reference_state.archive))
        )
    assert reference_population is not None and reference_archive is not None

    for stage in ("fit_post_fit", "inner_predict", "outer_tell", "generation_end"):
        problem = optional_constraint_sphere_problem()
        evaluator = ScriptedEvaluator()
        algorithm = baseline_ga(problem, cls=RecordingGA)
        if stage == "outer_tell":
            algorithm.fail_tell_at = StickyList([3])
        surrogate = (
            FaultyRBF(GaussianKernel(), post_fit_failures=[1])
            if stage == "fit_post_fit"
            else RBFSurrogate(GaussianKernel())
        )
        manager = _recording_manager(
            surrogate=surrogate,
            accuracy=KFoldAccuracyEvaluator(n_splits=3),
            end_failures=[1] if stage == "generation_end" else (),
            predict_failures=[2] if stage == "inner_predict" else (),
        )
        strategy = generation_strategy(problem, algorithm=algorithm, manager=manager)
        with strategy_runtime_context(
            problem,
            strategy,
            evaluator,
            initializer=RandomInitializer(8, 5),
            termination=max_gen(3),
            seed=101,
        ) as run:
            assert run.step() is StepStatus.ADVANCED
            population_before = run.optimization.published.population.get_array(
                "x"
            ).copy()
            ids_before = collection_ids(run.optimization.published.population)
            streams_before = run.streams.export_state()
            allocator_before = run.allocator.next_value
            charged_before = run.ledger.charged
            submitted_before = len(evaluator.submitted)
            with pytest.raises(RuntimeError):
                run.step()
            assert run.optimization.gen == 0
            assert collection_ids(run.optimization.published.population) == ids_before
            np.testing.assert_array_equal(
                run.optimization.published.population.get_array("x"), population_before
            )
            assert run.streams.export_state() == streams_before
            assert run.allocator.next_value == allocator_before
            assert manager.last_accuracy is None
            assert surrogate._models is None
            if stage in ("fit_post_fit", "inner_predict"):
                assert run.ledger.charged == charged_before
                assert len(evaluator.submitted) == submitted_before
            else:
                assert run.ledger.charged == charged_before + 5
                assert len(evaluator.submitted) == submitted_before + 1
            assert run.step() is StepStatus.ADVANCED
            assert run.ledger.charged == charged_before + 5
            assert len(evaluator.submitted) == submitted_before + 1
            assert run.streams.export_state() == reference_streams
            assert len(manager.fits) == 2
            assert len(manager.predict_calls) == (2 if stage == "fit_post_fit" else 4)
            assert manager.ends == [(3, 13)]
            assert_same_collections(
                run.optimization.observation.population,
                reference_population,
                ("x", "f", "g", "cv", "objective_source"),
            )
            assert_same_collections(
                run.optimization.observation.archive,
                reference_archive,
                ("x", "f", "g", "cv", "objective_source"),
            )


def test_parameter_updates_and_invalid_gen_ctrl_rejections() -> None:
    problem = optional_constraint_sphere_problem()
    target = RBFSurrogate(GaussianKernel(), alpha=1e-2)
    strategy = generation_strategy(
        problem, gen_ctrl=0, manager=rbf_surrogate_manager(target)
    )
    with strategy_runtime_context(
        problem,
        strategy,
        initializer=RandomInitializer(8, 5),
        termination=max_gen(20),
        seed=103,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
        assert run.optimization.gen == 1
        position = run.tree.position_of(strategy)
        run.request(SetParameter(position, "gen_ctrl", np.int64(2)))
        assert run.step() is StepStatus.ADVANCED
        assert run.optimization.gen == 4
        assert strategy.gen_ctrl == 2 and type(strategy.gen_ctrl) is int
        run.request(SetParameter(position, "gen_ctrl", 0))
        assert run.step() is StepStatus.ADVANCED
        assert run.optimization.gen == 5
        strategy.pending.gen_ctrl = 1
        assert run.step() is StepStatus.ADVANCED
        assert run.optimization.gen == 7
        run.request(
            SetParameter(
                run.tree.position_of(target),
                "alpha",
                1e-6,
            )
        )
        assert run.step() is StepStatus.ADVANCED
        assert target.alpha == 1e-6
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
    for bad in (-1, True, np.bool_(True), np.bool_(False), 1.5, "2", None):
        problem = optional_constraint_sphere_problem()
        rejected = generation_strategy(problem, gen_ctrl=1)
        with strategy_runtime_context(
            problem,
            rejected,
            initializer=RandomInitializer(8, 5),
            termination=max_gen(10),
            seed=107,
            on_rejection="stop",
        ) as run:
            assert run.step() is StepStatus.ADVANCED
            with pytest.raises(ReplacementRejectedError) as raised:
                run.request(
                    SetParameter(run.tree.position_of(rejected), "gen_ctrl", bad)
                )
                run.step()
            assert raised.value.recoverable is True and run.fatal is False
            assert raised.value.diagnostics[0].code == "parameter_change_refused"
            assert rejected.gen_ctrl == 1
    problem = optional_constraint_sphere_problem()
    bare = generation_strategy(problem, gen_ctrl=0, manager=None, acquisition=None)
    with strategy_runtime_context(
        problem,
        bare,
        initializer=RandomInitializer(8, 5),
        termination=max_gen(10),
        seed=109,
        on_rejection="stop",
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        run.request(SetParameter(run.tree.position_of(bare), "gen_ctrl", 2))
        with pytest.raises(ReplacementRejectedError) as raised:
            run.step()
        assert raised.value.recoverable is True
        assert isinstance(raised.value.__cause__, ConfigurationError)
        assert bare.gen_ctrl == 0


def test_construction_validation_and_child_combinations() -> None:
    problem = optional_constraint_sphere_problem()
    algorithm = baseline_ga(problem)
    manager = rbf_surrogate_manager()
    acquisition = MeanPrediction()
    for bad in (-1, True, np.bool_(True), np.bool_(False), 1.5, "2", None):
        with pytest.raises(ValidationError, match="gen_ctrl"):
            GenerationBasedStrategy(
                gen_ctrl=bad,
                algorithm=algorithm,
                surrogate_manager=manager,
                acquisition=acquisition,
            )
    normalized = GenerationBasedStrategy(
        gen_ctrl=np.int64(2),
        algorithm=algorithm,
        surrogate_manager=manager,
        acquisition=acquisition,
    )
    assert normalized.gen_ctrl == 2 and type(normalized.gen_ctrl) is int
    missing_manager = GenerationBasedStrategy(
        gen_ctrl=2,
        algorithm=algorithm,
        surrogate_manager=None,
        acquisition=acquisition,
    )
    with pytest.raises(ConfigurationError, match="surrogate_manager"):
        missing_manager._require_surrogate_ready()
    missing_acquisition = GenerationBasedStrategy(
        gen_ctrl=2,
        algorithm=algorithm,
        surrogate_manager=manager,
        acquisition=None,
    )
    with pytest.raises(ConfigurationError, match="acquisition"):
        missing_acquisition._require_surrogate_ready()
    for with_manager, with_acquisition in (
        (False, False),
        (True, False),
        (False, True),
        (True, True),
    ):
        component = GenerationBasedStrategy(
            gen_ctrl=0,
            algorithm=algorithm,
            surrogate_manager=rbf_surrogate_manager() if with_manager else None,
            acquisition=MeanPrediction() if with_acquisition else None,
        )
        assert component.gen_ctrl == 0
        assert component.feature_encoder is None
        diagnostic = encoder_diagnostics(component, problem)
        if with_manager:
            assert len(diagnostic) == 1
            assert diagnostic[0].code == "feature_encoder_default_selected"
        else:
            assert diagnostic == ()
    with pytest.raises(ConfigurationError, match="surrogate_manager"):
        GenerationBasedStrategy(
            gen_ctrl=0,
            algorithm=algorithm,
            surrogate_manager=object(),
            acquisition=None,
        )
    with pytest.raises(ConfigurationError, match="acquisition"):
        GenerationBasedStrategy(
            gen_ctrl=0,
            algorithm=algorithm,
            surrogate_manager=None,
            acquisition=object(),
        )
    mean = MeanPrediction()
    filled = GenerationBasedStrategy(
        gen_ctrl=0,
        algorithm=algorithm,
        surrogate_manager=None,
        acquisition=mean,
    )
    assert filled.acquisition is mean
    assert getattr(mean, "direction", None) is None
    with strategy_runtime_context(
        problem, filled, termination=max_gen(1), seed=7
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert mean.direction.tolist() == problem.direction.tolist()


def test_child_replacements_strategy_switches_and_missing_surrogate_refusal() -> None:
    problem = optional_constraint_sphere_problem()
    strategy = generation_strategy(problem)
    with strategy_runtime_context(
        problem,
        strategy,
        initializer=RandomInitializer(8, 5),
        termination=max_gen(20),
        seed=113,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
        assert run.ledger.charged == 13
        replacement_algorithm = baseline_ga(problem, cls=RecordingGA)
        replacement_manager = rbf_surrogate_manager(recording=True)
        replacement_acquisition = MeanPrediction()
        replacement_planner = EvaluateAll()
        replacement_feedback = RecordingFeedback()
        for original, replacement in (
            (strategy.algorithm, replacement_algorithm),
            (strategy.surrogate_manager, replacement_manager),
            (strategy.acquisition, replacement_acquisition),
            (strategy.evaluation_planner, replacement_planner),
            (strategy.feedback_builder, replacement_feedback),
        ):
            run.request(ReplaceComponent(run.tree.position_of(original), replacement))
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
        assert run.ledger.charged == 18
        assert (
            len(replacement_algorithm.tells) == 3
            and len(replacement_feedback.calls) == 1
            and replacement_manager.ends
        )
        replacement_ib = individual_strategy(problem)
        run.request(ReplaceComponent(run.tree.position_of(strategy), replacement_ib))
        assert run.step() is StepStatus.ADVANCED
        replacement_ib = run_copy(run, replacement_ib, changed=("direction",))
        assert (
            root_strategy(run, IndividualBasedStrategy) is replacement_ib
            and run.optimization.gen == 7
        )
        replacement_ps = PreSelectionStrategy(
            6,
            2,
            algorithm=baseline_ga(problem),
            surrogate_manager=rbf_surrogate_manager(),
            acquisition=MeanPrediction(),
        )
        run.request(
            ReplaceComponent(run.tree.position_of(replacement_ib), replacement_ps)
        )
        assert run.step() is StepStatus.ADVANCED
        replacement_ps = run_copy(run, replacement_ps, changed=("direction",))
        assert (
            root_strategy(run, PreSelectionStrategy) is replacement_ps
            and run.optimization.gen == 8
        )
        replacement_direct = DirectStrategy(algorithm=baseline_ga(problem))
        run.request(
            ReplaceComponent(run.tree.position_of(replacement_ps), replacement_direct)
        )
        assert run.step() is StepStatus.ADVANCED
        replacement_direct = run_copy(run, replacement_direct)
        assert (
            root_strategy(run, DirectStrategy) is replacement_direct
            and run.optimization.gen == 9
        )
        replacement_gb = generation_strategy(problem, gen_ctrl=2)
        run.request(
            ReplaceComponent(run.tree.position_of(replacement_direct), replacement_gb)
        )
        assert run.step() is StepStatus.ADVANCED
        replacement_gb = run_copy(run, replacement_gb, changed=("direction",))
        assert (
            root_strategy(run, GenerationBasedStrategy) is replacement_gb
            and run.optimization.gen == 12
        )
    problem = optional_constraint_sphere_problem()
    bare = generation_strategy(problem, gen_ctrl=0, manager=None, acquisition=None)
    with strategy_runtime_context(
        problem,
        bare,
        initializer=RandomInitializer(8, 5),
        termination=max_gen(10),
        seed=113,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        with pytest.raises(ConfigurationError):
            run.request(
                ReplaceComponent(
                    "strategy.surrogate_manager",
                    rbf_surrogate_manager(),
                )
            )
        replacement = generation_strategy(problem, gen_ctrl=2)
        run.request(ReplaceComponent(run.tree.position_of(bare), replacement))
        assert run.step() is StepStatus.ADVANCED
        replacement = run_copy(run, replacement, changed=("direction",))
        assert (
            root_strategy(run, GenerationBasedStrategy) is replacement
            and run.optimization.gen == 3
        )
    problem = optional_constraint_sphere_problem()
    strategy = generation_strategy(problem)
    with strategy_runtime_context(
        problem,
        strategy,
        initializer=RandomInitializer(8, 5),
        termination=max_gen(10),
        seed=113,
        on_rejection="stop",
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        run.request(
            ReplaceComponent(
                run.tree.position_of(strategy.surrogate_manager),
                None,
            )
        )
        with pytest.raises(
            ReplacementRejectedError, match="surrogate_manager"
        ) as rejected:
            run.step()
        assert rejected.value.recoverable is True
        assert strategy.surrogate_manager is not None
        assert run.step() is StepStatus.ADVANCED


def test_assembly_roles_defaults_subclass_and_public_component_refusal() -> None:
    problem = optional_constraint_sphere_problem()
    with pytest.raises(ConfigurationError, match="surrogate_manager") as refused:
        GenerationBasedStrategy(
            2,
            algorithm=baseline_ga(problem),
            surrogate_manager=object(),
            acquisition=MeanPrediction(),
        )
    assert "GenerationBasedStrategy" in str(refused.value)
    with pytest.raises(ConfigurationError, match="algorithm") as refused:
        generation_strategy(
            problem,
            algorithm=object(),
        )
    assert "GenerationBasedStrategy" in str(refused.value)
    for planner in (EvaluateAll(), RatioEvaluation(0.4), TopKEvaluation(2)):
        assert (
            generation_strategy(problem, evaluation_planner=planner).evaluation_planner
            is planner
        )
    with pytest.raises(ConfigurationError, match="acquisition") as refused:
        generation_strategy(problem, acquisition=object())
    assert "GenerationBasedStrategy" in str(refused.value)
    with pytest.raises(ConfigurationError, match="feedback") as refused:
        generation_strategy(problem, feedback_builder=object())
    assert "GenerationBasedStrategy" in str(refused.value)
    with pytest.raises(ConfigurationError, match="surrogate_manager") as refused:
        generation_strategy(problem, manager=None)._require_surrogate_ready()
    assert "GenerationBasedStrategy" in str(refused.value)
    with pytest.raises(ConfigurationError, match="acquisition") as refused:
        generation_strategy(problem, acquisition=None)._require_surrogate_ready()
    assert "GenerationBasedStrategy" in str(refused.value)

    class DerivedStrategy(GenerationBasedStrategy):
        pass

    derived = DerivedStrategy(
        2,
        algorithm=baseline_ga(problem),
        surrogate_manager=rbf_surrogate_manager(),
        acquisition=MeanPrediction(),
    )
    assert isinstance(derived, DerivedStrategy)
    first, second = generation_strategy(problem), generation_strategy(problem)
    assert isinstance(first.evaluation_planner, EvaluateAll)
    assert first.evaluation_planner is not second.evaluation_planner
    assert isinstance(first.feedback_builder, TrueOnlyFeedback)
    assert first.feedback_builder is not second.feedback_builder
    planner = EvaluateAll()
    builder = RecordingFeedback()
    kept = generation_strategy(
        problem, evaluation_planner=planner, feedback_builder=builder
    )
    assert kept.evaluation_planner is planner and kept.feedback_builder is builder
    assert first.completion == "complete_batch"
    assert first.supports_async_refill is False
    assert not hasattr(first, "contract")


def test_feature_encoder_priority_validation_and_diagnostics() -> None:
    problem = optional_constraint_sphere_problem()
    space_encoder, explicit = ScalingEncoder([2.0, 2.0]), ScalingEncoder([3.0, 3.0])
    problem.space.services.register("FeatureEncoder", space_encoder)
    predictions: list[np.ndarray] = []
    strategy = generation_strategy(
        problem,
        manager=rbf_surrogate_manager(FaultyRBF(GaussianKernel(), log=predictions)),
        feature_encoder=explicit,
    )
    assert strategy.feature_encoder is explicit
    assert encoder_diagnostics(strategy, problem) == ()
    with strategy_runtime_context(
        problem,
        strategy,
        initializer=RandomInitializer(8, 5),
        termination=max_gen(3),
        seed=127,
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        assert explicit.calls == 3
        assert [item.shape for item in explicit.inputs] == [(8, 2), (5, 2), (5, 2)]
        np.testing.assert_allclose(predictions[0], explicit.inputs[1] * explicit.scale)
    assert space_encoder.scale.tolist() == [2.0, 2.0] and space_encoder.calls == 0
    service = generation_strategy(problem)
    assert service.feature_encoder is None
    assert encoder_diagnostics(service, problem) == ()
    with strategy_runtime_context(
        problem,
        service,
        initializer=RandomInitializer(8, 5),
        termination=max_gen(1),
        seed=127,
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
    assert space_encoder.scale.tolist() == [2.0, 2.0] and space_encoder.calls > 0
    for problem, bad in (
        (optional_constraint_sphere_problem(), object()),
        (optional_constraint_sphere_problem(), SimpleNamespace(encode=3)),
    ):
        assert preparation_errors(
            generation_strategy(problem, feature_encoder=bad), problem
        )
        assert preparation_errors(
            generation_strategy(
                problem, gen_ctrl=0, manager=None, acquisition=None, feature_encoder=bad
            ),
            problem,
        )
        problem.space.services.register("FeatureEncoder", bad)
        assert preparation_errors(generation_strategy(problem), problem)
    default_problem = optional_constraint_sphere_problem()
    default = generation_strategy(default_problem)
    diagnostic = encoder_diagnostics(default, default_problem)
    assert (
        len(diagnostic) == 1
        and diagnostic[0].code == "feature_encoder_default_selected"
        and diagnostic[0].severity is Severity.INFO
    )
    assert "framework default" in diagnostic[0].message
    sequence_problem = short_sequence_problem()
    sequence = generation_strategy(
        sequence_problem,
        algorithm=tournament_genome_algorithm(sequence_problem),
    )
    assert (
        encoder_diagnostics(sequence, sequence_problem)[0].severity is Severity.WARNING
    )
    object_problem = missing_encoder_problem()
    assert preparation_errors(
        generation_strategy(
            object_problem,
            algorithm=baseline_ga(optional_constraint_sphere_problem()),
            manager=rbf_surrogate_manager(),
        ),
        object_problem,
    )


def test_acquisition_direction_reads_bound_problem_and_runtime_replacement() -> None:
    problem = optional_constraint_sphere_problem()
    mean = MeanPrediction()
    strategy = generation_strategy(problem, acquisition=mean)
    assert strategy.acquisition is mean
    assert getattr(mean, "direction", None) is None
    with strategy_runtime_context(
        problem,
        strategy,
        initializer=RandomInitializer(8, 5),
        termination=max_gen(1),
        seed=91,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert mean.direction.tolist() == [-1.0]
    insensitive = WinRateAcquisition()
    assert (
        generation_strategy(problem, acquisition=insensitive).acquisition is insensitive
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
    copied = generation_strategy(problem, acquisition=composite, manager=manager)
    assert copied.acquisition is composite
    assert composite.acquisitions["a"] is child_a
    assert composite.acquisitions["b"] is child_b
    assert getattr(child_a, "direction", None) is None
    assert getattr(child_b, "direction", None) is None
    with strategy_runtime_context(
        problem,
        copied,
        initializer=RandomInitializer(8, 5),
        termination=max_gen(1),
        seed=91,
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
    assert generation_strategy(problem, acquisition=unchanged).acquisition is unchanged
    max_problem = maximised_sphere_problem()
    lcb = LowerConfidenceBound()
    maximized = generation_strategy(max_problem, acquisition=lcb)
    assert maximized.acquisition is lcb
    assert getattr(lcb, "direction", None) is None
    prediction = SurrogatePrediction.objective(
        value=np.array([[1.0], [3.0]]), std=np.ones((2, 1))
    )
    x = np.zeros((2, 2))
    rng = np.random.default_rng(0)
    undirected = LowerConfidenceBound().evaluate(x, prediction, None, rng=rng)
    maximized = generation_strategy(
        max_problem,
        manager=rbf_surrogate_manager(SklearnGPRSurrogate()),
        acquisition=lcb,
    )
    with strategy_runtime_context(
        max_problem,
        maximized,
        initializer=RandomInitializer(8, 5),
        termination=max_gen(1),
        seed=91,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        directed = lcb.evaluate(x, prediction, None, rng=rng)
        assert lcb.direction.tolist() == [1.0]
    assert not np.allclose(undirected.scores, directed.scores)
    observations = []
    for replace in (False, True):
        strategy = generation_strategy(
            max_problem,
            algorithm=baseline_ga(max_problem, deterministic=True),
            manager=rbf_surrogate_manager(SklearnGPRSurrogate()),
            acquisition=LowerConfidenceBound(),
        )
        with strategy_runtime_context(
            max_problem,
            strategy,
            initializer=RandomInitializer(8, 5),
            termination=max_gen(6),
            seed=131,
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
    _assert_same_run(observations[0], observations[1])


def test_full_population_row_count_mismatch_is_refused_before_predict_and_issue() -> (
    None
):
    for gen_ctrl in (0, 2):
        problem = optional_constraint_sphere_problem()
        evaluator = ScriptedEvaluator()
        manager = _recording_manager()
        strategy = generation_strategy(
            problem,
            gen_ctrl=gen_ctrl,
            algorithm=partial_population_pso(problem),
            manager=manager,
        )
        with strategy_runtime_context(
            problem,
            strategy,
            evaluator,
            initializer=RandomInitializer(8, 5),
            termination=max_gen(3),
            seed=89,
        ) as run:
            assert run.step() is StepStatus.ADVANCED
            submitted = len(evaluator.submitted)
            with pytest.raises(ValidationError, match="1 for 5 rows"):
                run.step()
            assert run.ledger.charged == 8
            assert run.optimization.decision_count == 0
            assert len(evaluator.submitted) == submitted
            assert manager.predict_calls == []
            assert len(manager.fits) == (1 if gen_ctrl == 2 else 0)


def test_missing_acquisition_and_gen_ctrl_zero_manager_removal() -> None:
    problem = optional_constraint_sphere_problem()
    evaluator = ScriptedEvaluator()
    manager = _recording_manager()
    strategy = generation_strategy(problem, manager=manager)
    with strategy_runtime_context(
        problem,
        strategy,
        evaluator,
        initializer=RandomInitializer(8, 5),
        termination=max_gen(3),
        seed=91,
        on_rejection="stop",
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        charged = run.ledger.charged
        submitted = len(evaluator.submitted)
        run.request(ReplaceComponent(run.tree.position_of(strategy.acquisition), None))
        with pytest.raises(ReplacementRejectedError, match="acquisition") as refused:
            run.step()
        assert refused.value.recoverable is True
        assert [d.code for d in refused.value.diagnostics] == ["missing_acquisition"]
        assert "GenerationBasedStrategy" in str(refused.value)
        assert strategy.acquisition is not None
        assert manager.fits == []
        assert manager.predict_calls == []
        assert run.ledger.charged == charged
        assert len(evaluator.submitted) == submitted
    strategy = generation_strategy(
        problem, gen_ctrl=0, manager=rbf_surrogate_manager(), acquisition=None
    )
    with strategy_runtime_context(
        problem,
        strategy,
        initializer=RandomInitializer(8, 5),
        termination=max_gen(10),
        seed=91,
        on_rejection="stop",
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        with pytest.raises(ReplacementRejectedError) as raised:
            run.request(SetParameter(run.tree.position_of(strategy), "gen_ctrl", 2))
            run.step()
        assert raised.value.recoverable is True and run.fatal is False
        assert raised.value.diagnostics[0].code == "parameter_change_refused"
        assert isinstance(raised.value.__cause__, ConfigurationError)
        assert "acquisition" in str(raised.value.__cause__)
        assert strategy.gen_ctrl == 0
        assert run.step() is StepStatus.ADVANCED
    manager = rbf_surrogate_manager(recording=True)
    strategy = generation_strategy(problem, gen_ctrl=0, manager=manager)
    with strategy_runtime_context(
        problem,
        strategy,
        initializer=RandomInitializer(8, 5),
        termination=max_gen(10),
        seed=91,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        run.request(ReplaceComponent(run.tree.position_of(manager), None))
        assert run.step() is StepStatus.ADVANCED
        assert run.optimization.gen == 1
        assert manager.ends == []
        assert run.step() is StepStatus.ADVANCED
        assert run.optimization.gen == 2
        assert manager.ends == []


def test_fit_receives_population_comparator_and_outer_progress() -> None:
    problem = optional_constraint_sphere_problem()
    seen: list[tuple[int, int]] = []
    surrogate = FaultyRBF(GaussianKernel(), progress_log=seen)
    manager = GlobalSurrogateManager(surrogate, ArchiveObjectiveSet())
    with strategy_runtime_context(
        problem,
        generation_strategy(problem, manager=manager),
        initializer=RandomInitializer(8, 5),
        termination=max_gen(6),
        seed=93,
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        assert (
            run.optimization.observation.gen,
            run.optimization.observation.decision_count,
        ) == (6, 2)
    assert seen == [(0, 0), (3, 1)]


def test_inner_empty_candidates_continue_to_next_generation() -> None:
    problem = optional_constraint_sphere_problem()

    class _EmptyFirstAskGA(RecordingGA):
        def ask(self, population, archive, *, n_offspring, comparator):
            if not self.asks:
                self.asks.append(0)
                return population.empty_like(capacity=0)
            return super().ask(
                population,
                archive,
                n_offspring=n_offspring,
                comparator=comparator,
            )

    algorithm = baseline_ga(problem, cls=_EmptyFirstAskGA)
    manager = _recording_manager()
    with strategy_runtime_context(
        problem,
        generation_strategy(problem, algorithm=algorithm, manager=manager),
        initializer=RandomInitializer(8, 5),
        termination=max_gen(3),
        seed=95,
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        assert (run.optimization.observation.gen, run.optimization.observation.fe) == (
            3,
            13,
        )
    assert algorithm.asks == [0, 5, 5]
    assert len(algorithm.tells) == 2
    assert len(manager.fits) == 1
    assert [entry[3] for entry in manager.predict_calls] == [1]
    assert manager.ends == [(3, 13)]


def test_rollback_restores_local_manager_loo_accuracy() -> None:
    problem = optional_constraint_sphere_problem()
    surrogate = RBFSurrogate(GaussianKernel())
    manager = LocalSurrogateManager(
        surrogate,
        KNNObjectiveSet(5),
        accuracy_evaluator=KFoldAccuracyEvaluator(n_splits=3),
    )
    algorithm = baseline_ga(problem, cls=RecordingGA)
    algorithm.fail_tell_at = [3]
    with strategy_runtime_context(
        problem,
        generation_strategy(problem, algorithm=algorithm, manager=manager),
        ScriptedEvaluator(),
        initializer=RandomInitializer(8, 5),
        termination=max_gen(3),
        seed=99,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        populations_before = collection_ids(run.optimization.published.population)
        streams_before = run.streams.export_state()
        with pytest.raises(RuntimeError, match="the feedback was refused"):
            run.step()
        assert manager.last_accuracy is None
        assert surrogate._models is None
        assert (
            collection_ids(run.optimization.published.population) == populations_before
        )
        assert run.streams.export_state() == streams_before
        assert run.ledger.charged == 13
        assert run.step() is StepStatus.ADVANCED
        assert run.ledger.charged == 13
        assert manager.last_accuracy is not None
        assert manager.last_accuracy.n_samples == 8


def test_predicted_feedback_inner_generation_marks_rows_unevaluated(
    checked_runtime,
) -> None:
    from _support.strategy_builders import generation_strategy

    from saealib import Optimizer

    class MaskRecordingGA(RecordingGA):
        def __init__(self, **options: Any) -> None:
            super().__init__(**options)
            self.masks: list[np.ndarray] = []

        def tell(self, population, offspring, feedback, *, comparator):
            self.masks.append(np.array(feedback.evaluated_mask, copy=True))
            population = super().tell(
                population, offspring, feedback, comparator=comparator
            )
            return population

    problem = optional_constraint_sphere_problem()
    algorithm = baseline_ga(problem, cls=MaskRecordingGA)
    optimizer = Optimizer(
        problem,
        strategy=generation_strategy(problem, algorithm=algorithm, gen_ctrl=1),
        initializer=RandomInitializer(8, 4, seed=0),
        termination=max_gen(1),
    )
    with checked_runtime(optimizer, seed=0) as runtime:
        runtime.run()
        bound = runtime.optimizer.strategy.algorithm
        masks = list(bound.masks)
    assert masks
    assert any(not mask.any() for mask in masks)
    assert any(mask.any() for mask in masks)


def test_generation_strategy_repairs_candidates_before_inner_prediction(
    checked_runtime,
) -> None:
    from saealib import (
        Algorithm,
        GenerationBasedStrategy,
        GlobalSurrogateManager,
        MeanPrediction,
        Optimizer,
        Problem,
        RandomInitializer,
        Repair,
        max_gen,
    )
    from saealib.surrogate import RBFSurrogate
    from saealib.surrogate.rbf_kernel import GaussianKernel
    from saealib.surrogate.training_set import ArchiveObjectiveSet

    seen: list[np.ndarray] = []

    class HalfRepair(Repair):
        def repair(self, x, *, constraints, lb, ub):
            del constraints, lb, ub
            return 0.5 * np.asarray(x, dtype=float)

    class ShiftAlgorithm(Algorithm):
        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, n_offspring, comparator
            current = np.asarray(population.get_array("x"), dtype=float)
            seen.append(current.copy())
            candidates = population.empty_like(capacity=len(current))
            candidates.extend({"x": current + 10.0})
            return candidates

        def tell(self, population, offspring, feedback, *, comparator):
            del population, feedback, comparator
            return offspring

    problem = Problem(
        lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
    )
    optimizer = Optimizer(
        problem,
        strategy=GenerationBasedStrategy(
            gen_ctrl=1,
            algorithm=ShiftAlgorithm(),
            surrogate_manager=GlobalSurrogateManager(
                RBFSurrogate(GaussianKernel()), ArchiveObjectiveSet()
            ),
            acquisition=MeanPrediction(),
        ),
        initializer=RandomInitializer(3, 3),
        termination=max_gen(2),
        repair=HalfRepair(),
    )
    with checked_runtime(optimizer, seed=49) as runtime:
        runtime.step()
        seen.clear()
        runtime.step()
        assert len(seen) >= 2
        assert np.all(seen[-1] <= 5.01)
        assert np.max(np.abs(seen[-1])) > 3.0

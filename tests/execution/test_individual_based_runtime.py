"""The individual-based strategy and ratio planner on the driven runtime."""

from __future__ import annotations

import copy
import warnings
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from _support.collection_helpers import (
    IMPUTED_SOURCE_CODE,
    SAMPLE_GENOMES,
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
from _support.component_fixtures import FixedRows
from _support.driven_runtimes import strategy_runtime_context
from _support.evaluation_plans import ContractPlanner, EmptyPlan
from _support.feedback_fixtures import RecordingFeedback, UnknownCandidateFeedback
from _support.invariants import assert_published
from _support.narrowing import root_strategy
from _support.prediction_fixtures import (
    ConstraintScoreAcquisition,
    FixedChannelManager,
    FixedScoreAcquisition,
    ObjectiveValueAcquisition,
)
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
from _support.sticky import StickyList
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
    Algorithm,
    IndividualBasedStrategy,
    InequalityConstraint,
    Optimizer,
    Problem,
    RatioEvaluation,
    SerialEvaluator,
    SingleObjectiveComparator,
    ViolationAggregator,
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
from saealib.comparator.constraint_rule import (
    ConstraintRule,
    FeasibilityFirst,
    Penalty,
    StochasticRanking,
)
from saealib.component.position import Position
from saealib.diagnostics import Severity
from saealib.evaluation_planner import EvaluateAll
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
    FeedbackResult,
    MixedFeedback,
    NoFeedback,
    PredictedFeedback,
    TrueOnlyFeedback,
)
from saealib.initializer import GenomeInitializer
from saealib.initializer import RandomInitializer as DrivenRandom
from saealib.population import Population, PopulationAttribute
from saealib.space import ObjectSpace
from saealib.space.space import RepresentationSpec
from saealib.surrogate import (
    PredictionChannel,
    RBFSurrogate,
    SklearnGPRSurrogate,
    SklearnRFCClassificationSurrogate,
)
from saealib.surrogate.base import RegressionSurrogate
from saealib.surrogate.manager import (
    CompositeSurrogateManager,
    GlobalSurrogateManager,
    LocalSurrogateManager,
    PairwiseSurrogateManager,
    SurrogateManager,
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


class _BandViolation(InequalityConstraint):
    def violation_from_value(self, g):
        return max(0.0, abs(g) - 1.0)


class _DoubledViolationSum(ViolationAggregator):
    def aggregate(self, violations, x, g):
        del x, g
        return 2.0 * np.sum(violations, axis=1)


class _KeepOffspring(Algorithm):
    def ask(self, population, archive, *, n_offspring, comparator):
        del archive, comparator
        count = len(population) if n_offspring is None else n_offspring
        candidates = population.empty_like(capacity=count)
        candidates.extend({"x": np.asarray(population.get_array("x"))[:count, :]})
        return candidates

    def tell(self, population, offspring, feedback, *, comparator):
        del feedback, comparator
        population.clear()
        population._extend_internal(offspring, preserve_ids=True)
        return population


class _FixedRowsAlgorithm(Algorithm):
    def __init__(self, rows: list[list[float]]) -> None:
        self.rows = np.asarray(rows, dtype=float)
        self.feedback = None
        self.offspring = None

    def ask(self, population, archive, *, n_offspring, comparator):
        del archive, n_offspring, comparator
        candidates = population.empty_like(capacity=len(self.rows))
        candidates.extend({"x": self.rows.copy()})
        return candidates

    def tell(self, population, offspring, feedback, *, comparator):
        del comparator
        self.offspring = offspring
        self.feedback = feedback
        return population


class _SparseConstraintRegression(RegressionSurrogate):
    def fit(self, train_x, train_y):
        del train_x, train_y

    def predict(self, test_x):
        rows = np.atleast_2d(np.asarray(test_x, dtype=float))
        values = np.full((len(rows), 1), 1.5)
        values[rows[:, 0] >= 0.5, 0] = np.nan
        return SurrogatePrediction.objective(value=values, x=rows)


def _feedback_subset(result: FeedbackResult, indices: Any) -> FeedbackResult:
    selected = np.asarray(indices, dtype=np.intp)
    return FeedbackResult(
        np.asarray(result.candidate_ids)[selected],
        result.f[selected],
        None if result.g is None else result.g[selected],
        None if result.cv is None else result.cv[selected],
        result.evaluated_mask[selected],
        result.source[selected],
        {name: values[selected] for name, values in result.artifacts.items()},
    )


def _sparse_constraint_manager() -> Any:
    return CompositeSurrogateManager(
        {
            "objective": GlobalSurrogateManager(RBFSurrogate(GaussianKernel())),
            "constraint": GlobalSurrogateManager(
                _SparseConstraintRegression(), ConstraintObjectiveSet()
            ),
        }
    )


class _ReorderedPredictedFeedback(PredictedFeedback):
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
        order = np.argsort(-np.asarray(result.candidate_ids, dtype=np.int64))
        return _feedback_subset(result, order)


class _SubsetPredictedFeedback(PredictedFeedback):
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
        evaluated = (
            set(int(value) for value in evaluation.candidate_ids)
            if evaluation is not None and evaluation.candidate_ids is not None
            else set()
        )
        drop = next(
            (
                int(value)
                for value in result.candidate_ids
                if int(value) not in evaluated
            ),
            None,
        )
        keep = [
            index
            for index, value in enumerate(result.candidate_ids)
            if int(value) != drop
        ]
        keep.sort(key=lambda index: -int(result.candidate_ids[index]))
        return _feedback_subset(result, keep)


def _assert_sparse_feedback(feedback: Any, offspring: Any) -> None:
    assert feedback is not None and offspring is not None
    ids = np.asarray(feedback.candidate_ids, dtype=np.int64)
    offspring_ids = np.asarray(offspring.get_array("id"), dtype=np.int64)
    x0 = np.asarray(offspring.get_array("x"), dtype=float)[:, 0]
    np.testing.assert_array_equal(ids, offspring_ids)
    for row, x_value in enumerate(x0):
        if feedback.source[row] == SURROGATE_SOURCE_CODE:
            if x_value >= 0.5:
                assert np.isnan(feedback.f[row]).all()
                assert np.isnan(feedback.g[row]).all()
                assert np.isinf(feedback.cv[row])
            else:
                assert np.isfinite(feedback.f[row]).all()
                assert feedback.g[row, 0] == pytest.approx(1.5)
                assert feedback.cv[row] == pytest.approx(1.5)
        else:
            assert feedback.source[row] == TRUE_SOURCE_CODE
            assert np.isfinite(feedback.f[row]).all()
            assert np.isfinite(feedback.g[row]).all()
            assert feedback.g[row, 0] == pytest.approx(x_value)


def _fixed(monkeypatch) -> list[Any]:
    captured: list[Any] = []

    def sample(problem, rng, count):
        del problem
        captured.append(copy.deepcopy(rng.bit_generator.state))
        return SAMPLE_GENOMES[:count].copy()

    monkeypatch.setattr("saealib.initializer.initializer._uniform_samples", sample)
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
            "feasibility": MeanPrediction(),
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
        sources = objective_source_codes(obs.population)
        predicted = [
            row for row, code in enumerate(sources) if code == SURROGATE_SOURCE_CODE
        ]
        for row, source in enumerate(sources):
            if source == TRUE_SOURCE_CODE:
                assert obs.population.get_array("g")[row, 0] == pytest.approx(
                    float(np.sum(obs.population.get_array("x")[row]))
                )
            elif source == SURROGATE_SOURCE_CODE:
                value = obs.population.get_array("g")[row, 0]
                assert np.isfinite(value)
                assert obs.population.get_array("cv")[row] == pytest.approx(
                    max(0.0, value)
                )
            else:
                assert obs.population.get_array("g")[row, 0] == 0.0
                assert obs.population.get_array("cv")[row] == 0.0
        assert any(obs.population.get_array("g")[row, 0] != 0.0 for row in predicted)


def _proposal_with_fixed_channels(
    checked_runtime,
    problem,
    rows,
    channels,
    acquisition,
    *,
    rule=None,
    comparator=None,
    ratio=1.0,
):
    if comparator is None:
        comparator = SingleObjectiveComparator(
            constraint_rule=FeasibilityFirst() if rule is None else rule
        )
    strategy = individual_strategy(
        problem,
        algorithm=TwoCandidatesAlgorithm(rows),
        manager=FixedChannelManager(channels),
        acquisition=acquisition,
        ratio=ratio,
    )
    optimizer = Optimizer(
        problem,
        strategy=strategy,
        initializer=DrivenRandom(8, 5),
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
        return proposal, runtime.optimizer.strategy.acquisition


def _five_rows():
    return [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]]


def _objective_channel(values):
    return (np.asarray(values, dtype=float).reshape(-1, 1), "objective")


def _constraint_channel(values):
    return (np.asarray(values, dtype=float).reshape(-1, 1), "constraint")


def _runtime_warning_messages(caught: Any) -> list[str]:
    return [str(item.message) for item in caught if item.category is RuntimeWarning]


def _assert_unverified_channel_warning(
    messages: list[str], channel: str, manager: str
) -> None:
    matching = [
        message
        for message in messages
        if "cannot_verify_acquisition_channel" in message
    ]
    assert len(matching) == 1
    assert f"Prediction channel {channel!r}" in matching[0]
    assert f"{manager} does not declare its channel names" in matching[0]


def test_feasibility_first_orders_predicted_candidates_by_tier_then_score(
    checked_runtime: Any,
) -> None:
    problem = optional_constraint_sphere_problem(constrained=True)
    channels = {
        "objective": _objective_channel([5.0, 4.0, 3.0, 2.0, 1.0]),
        "constraint": _constraint_channel([0.0, 2.0, 1.0, 0.0, 3.0]),
    }
    acquisition = FixedScoreAcquisition([10.0, 100.0, 50.0, 20.0, 200.0])
    proposal, _ = _proposal_with_fixed_channels(
        checked_runtime, problem, _five_rows(), channels, acquisition
    )
    np.testing.assert_array_equal(proposal.scores, [3.0, 1.0, 2.0, 4.0, 0.0])
    ids = proposal.candidates.get_array("id")
    assert (
        proposal.plan.requests[0].candidate_ids.tolist()
        == ids[[3, 0, 2, 1, 4]].tolist()
    )


def test_feasibility_first_orders_infeasible_candidates_without_feasible_rows(
    checked_runtime: Any,
) -> None:
    problem = optional_constraint_sphere_problem(constrained=True)
    channels = {
        "objective": _objective_channel([5.0, 4.0, 3.0, 2.0, 1.0]),
        "constraint": _constraint_channel([3.0, 1.0, 2.0, 1.0, 5.0]),
    }
    acquisition = FixedScoreAcquisition([10.0, 100.0, 50.0, 20.0, 200.0])
    proposal, _ = _proposal_with_fixed_channels(
        checked_runtime, problem, _five_rows(), channels, acquisition
    )
    np.testing.assert_array_equal(proposal.scores, [1.0, 4.0, 2.0, 3.0, 0.0])
    ids = proposal.candidates.get_array("id")
    assert (
        proposal.plan.requests[0].candidate_ids.tolist()
        == ids[[1, 3, 2, 0, 4]].tolist()
    )


def test_single_predicted_tier_keeps_acquisition_scores_and_ties(
    checked_runtime: Any,
) -> None:
    problem = optional_constraint_sphere_problem(constrained=True)
    channels = {
        "objective": _objective_channel([5.0, 4.0, 3.0, 2.0, 1.0]),
        "constraint": _constraint_channel([0.0, 0.0, 0.0, 0.0, 0.0]),
    }
    acquisition = FixedScoreAcquisition([5.0, 5.0, 2.0, 7.0, 3.0])
    proposal, _ = _proposal_with_fixed_channels(
        checked_runtime, problem, _five_rows(), channels, acquisition
    )
    np.testing.assert_array_equal(proposal.scores, [5.0, 5.0, 2.0, 7.0, 3.0])
    ids = proposal.candidates.get_array("id")
    assert (
        proposal.plan.requests[0].candidate_ids.tolist()
        == ids[[3, 0, 1, 4, 2]].tolist()
    )


def test_penalty_passes_penalized_values_to_acquisition(
    checked_runtime: Any,
) -> None:
    problem = optional_constraint_sphere_problem(constrained=True)
    channels = {
        "objective": _objective_channel([0.0, 1.0, 2.0, 3.0, 4.0]),
        "constraint": _constraint_channel([4.0, 1.0, 0.0, 0.0, 0.5]),
    }
    acquisition = ObjectiveValueAcquisition()
    proposal, bound = _proposal_with_fixed_channels(
        checked_runtime,
        problem,
        _five_rows(),
        channels,
        acquisition,
        rule=Penalty(10.0),
    )
    expected = np.array([40.0, 11.0, 2.0, 3.0, 9.0])
    np.testing.assert_allclose(bound.seen[-1][:, 0], expected)
    np.testing.assert_allclose(proposal.scores, -expected)
    ids = proposal.candidates.get_array("id")
    assert (
        proposal.plan.requests[0].candidate_ids.tolist()
        == ids[[2, 3, 4, 1, 0]].tolist()
    )


def test_rule_extra_value_columns_are_not_passed_to_acquisition(
    checked_runtime: Any,
) -> None:
    class _ExtraColumnRule(ConstraintRule):
        def apply(self, population):
            f = np.asarray(population.get_array("f"), dtype=float)
            cv = np.asarray(population.get_array("cv"), dtype=float)
            return np.zeros(len(cv)), np.column_stack([f[:, 0] + cv, cv])

    class _ExtraComparator(SingleObjectiveComparator):
        accepts_extra_values = True

        def order(self, group):
            return np.argsort(
                np.asarray(group.get_array("f"), dtype=float)[:, 0], kind="stable"
            )

    problem = optional_constraint_sphere_problem(constrained=True)
    channels = {
        "objective": _objective_channel([0.0, 1.0, 2.0, 3.0, 4.0]),
        "constraint": _constraint_channel([0.0, 1.0, 2.0, 0.0, 3.0]),
    }
    acquisition = ObjectiveValueAcquisition()
    proposal, bound = _proposal_with_fixed_channels(
        checked_runtime,
        problem,
        _five_rows(),
        channels,
        acquisition,
        comparator=_ExtraComparator(constraint_rule=_ExtraColumnRule()),
    )
    expected = np.array([0.0, 2.0, 4.0, 3.0, 7.0])
    assert bound.seen[-1].shape == (5, 1)
    np.testing.assert_allclose(bound.seen[-1][:, 0], expected)
    np.testing.assert_allclose(proposal.scores, -expected)


def test_stochastic_ranking_orders_predicted_candidates_by_rule(
    checked_runtime: Any,
) -> None:
    problem = optional_constraint_sphere_problem(constrained=True)
    channels = {
        "objective": _objective_channel([0.0, 1.0, 2.0, 3.0, 4.0]),
        "constraint": _constraint_channel([3.0, 1.0, 2.0, 4.0, 0.5]),
    }
    acquisition = FixedScoreAcquisition([100.0, 1.0, 50.0, 0.0, 10.0])
    proposal, bound = _proposal_with_fixed_channels(
        checked_runtime,
        problem,
        _five_rows(),
        channels,
        acquisition,
        rule=StochasticRanking(pf=0.0),
    )
    np.testing.assert_array_equal(proposal.scores, [1.0, 3.0, 2.0, 0.0, 4.0])
    ids = proposal.candidates.get_array("id")
    assert (
        proposal.plan.requests[0].candidate_ids.tolist()
        == ids[[4, 1, 2, 0, 3]].tolist()
    )
    np.testing.assert_allclose(bound.seen[-1][:, 0], [0.0, 1.0, 2.0, 3.0, 4.0])


def test_same_tier_ties_receive_equal_ranked_scores(checked_runtime: Any) -> None:
    problem = optional_constraint_sphere_problem(constrained=True)
    channels = {
        "objective": _objective_channel([0.0, 0.0, 0.0, 0.0, 0.0]),
        "constraint": _constraint_channel([0.0, 0.0, 0.0, 5.0, 0.0]),
    }
    acquisition = FixedScoreAcquisition([4.0, 4.0, 2.0, 100.0, 0.0])
    proposal, _ = _proposal_with_fixed_channels(
        checked_runtime, problem, _five_rows(), channels, acquisition
    )
    assert proposal.scores[0] == proposal.scores[1]
    assert proposal.scores[0] > proposal.scores[2] > proposal.scores[4]
    assert proposal.scores[4] > proposal.scores[3]


def test_acquisition_reading_constraint_channel_keeps_its_scores(
    checked_runtime: Any,
) -> None:
    problem = optional_constraint_sphere_problem(constrained=True)
    channels = {
        "objective": _objective_channel([5.0, 4.0, 3.0, 2.0, 1.0]),
        "constraint": _constraint_channel([0.0, 1.0, 2.0, 0.0, 3.0]),
    }
    acquisition = ConstraintScoreAcquisition([10.0, 20.0, 30.0, 40.0, 50.0])
    proposal, bound = _proposal_with_fixed_channels(
        checked_runtime, problem, _five_rows(), channels, acquisition
    )
    np.testing.assert_array_equal(proposal.scores, [10.0, 20.0, 30.0, 40.0, 50.0])
    np.testing.assert_allclose(bound.seen[-1][:, 0], [0.0, 1.0, 2.0, 0.0, 3.0])
    ids = proposal.candidates.get_array("id")
    assert (
        proposal.plan.requests[0].candidate_ids.tolist()
        == ids[[4, 3, 2, 1, 0]].tolist()
    )


def test_composite_reading_constraint_channel_keeps_its_scores(
    checked_runtime: Any,
) -> None:
    class _ConstraintChild(FixedScoreAcquisition):
        accepts = ("constraint",)

    problem = optional_constraint_sphere_problem(constrained=True)
    channels = {
        "objective": _objective_channel([5.0, 4.0, 3.0, 2.0, 1.0]),
        "constraint": _constraint_channel([0.0, 1.0, 2.0, 0.0, 3.0]),
    }
    child = _ConstraintChild([10.0, 20.0, 30.0, 40.0, 50.0])
    acquisition = CompositeAcquisition(
        {"objective": FixedScoreAcquisition([1.0] * 5), "constraint": child},
        combine_fn=lambda scores: scores[1],
    )
    proposal, bound = _proposal_with_fixed_channels(
        checked_runtime, problem, _five_rows(), channels, acquisition
    )
    np.testing.assert_array_equal(proposal.scores, [10.0, 20.0, 30.0, 40.0, 50.0])
    child_bound = bound.acquisitions["constraint"]
    np.testing.assert_allclose(child_bound.seen[-1][:, 0], [0.0, 1.0, 2.0, 0.0, 3.0])


def test_classifier_and_constraint_regression_together_order_candidates(
    checked_runtime: Any,
) -> None:
    problem = optional_constraint_sphere_problem(constrained=True)
    channels = {
        "objective": _objective_channel([2.0, 1.0, 4.0, 3.0, 0.0]),
        "constraint": _constraint_channel([0.0, 2.0, 0.0, 1.0, 0.0]),
        "feasibility": (np.array([[0.1], [0.9], [0.5], [0.8], [0.3]]), "score"),
    }
    acquisition = CompositeAcquisition(
        {"objective": MeanPrediction(), "feasibility": MeanPrediction()},
        combine_fn=lambda scores: scores[1],
    )
    proposal, _ = _proposal_with_fixed_channels(
        checked_runtime, problem, _five_rows(), channels, acquisition
    )
    np.testing.assert_array_equal(proposal.scores, [2.0, 0.0, 4.0, 1.0, 3.0])
    ids = proposal.candidates.get_array("id")
    assert (
        proposal.plan.requests[0].candidate_ids.tolist()
        == ids[[2, 4, 0, 3, 1]].tolist()
    )


def test_acquisition_declaring_constraint_reads_is_ordered_when_reading_objective(
    checked_runtime: Any,
) -> None:
    class _ReadsConstraintAcquisition(FixedScoreAcquisition):
        accepts = ("objective", "constraint")

    problem = optional_constraint_sphere_problem(constrained=True)
    channels = {
        "objective": _objective_channel([5.0, 4.0, 3.0, 2.0, 1.0]),
        "constraint": _constraint_channel([0.0, 2.0, 1.0, 0.0, 3.0]),
    }
    acquisition = _ReadsConstraintAcquisition([10.0, 100.0, 50.0, 20.0, 200.0])
    proposal, _ = _proposal_with_fixed_channels(
        checked_runtime, problem, _five_rows(), channels, acquisition
    )
    np.testing.assert_array_equal(proposal.scores, [3.0, 1.0, 2.0, 4.0, 0.0])


@pytest.mark.parametrize("dtype", [bool, np.uint8, float])
def test_custom_tier_dtype_orders_predicted_candidates(
    checked_runtime: Any, dtype: Any
) -> None:
    class _TypedTier(ConstraintRule):
        def apply(self, population):
            cv = np.asarray(population.get_array("cv"), dtype=float)
            return (cv > 0).astype(dtype), population.get_array("f")

    problem = optional_constraint_sphere_problem(constrained=True)
    channels = {
        "objective": _objective_channel([0.0, 1.0, 2.0, 3.0, 4.0]),
        "constraint": _constraint_channel([0.0, 1.0, 0.0, 1.0, 0.0]),
    }
    proposal, _ = _proposal_with_fixed_channels(
        checked_runtime,
        problem,
        _five_rows(),
        channels,
        MeanPrediction(),
        rule=_TypedTier(),
    )
    np.testing.assert_array_equal(proposal.scores, [4.0, 1.0, 3.0, 0.0, 2.0])
    ids = proposal.candidates.get_array("id")
    assert (
        proposal.plan.requests[0].candidate_ids.tolist()
        == ids[[0, 2, 4, 1, 3]].tolist()
    )


def test_infinite_tier_ranks_after_finite_tiers(checked_runtime: Any) -> None:
    class _InfiniteTier(ConstraintRule):
        def apply(self, population):
            f = np.asarray(population.get_array("f"), dtype=float)
            tier = np.where(
                np.isin(f[:, 0], [1.0, 4.0]),
                np.inf,
                np.where(f[:, 0] == 3.0, 1.0, 0.0),
            )
            return tier, f

    problem = optional_constraint_sphere_problem(constrained=True)
    channels = {
        "objective": _objective_channel([0.0, 1.0, 2.0, 3.0, 4.0]),
        "constraint": _constraint_channel([0.0, 0.0, 0.0, 0.0, 0.0]),
    }
    proposal, _ = _proposal_with_fixed_channels(
        checked_runtime,
        problem,
        _five_rows(),
        channels,
        MeanPrediction(),
        rule=_InfiniteTier(),
    )
    np.testing.assert_array_equal(proposal.scores, [4.0, 1.0, 3.0, 2.0, 0.0])
    ids = proposal.candidates.get_array("id")
    assert (
        proposal.plan.requests[0].candidate_ids.tolist()
        == ids[[0, 2, 3, 1, 4]].tolist()
    )


@pytest.mark.parametrize("rule", [FeasibilityFirst(), Penalty(10.0)])
def test_objective_channel_named_cost_is_ordered(
    checked_runtime: Any, rule: Any
) -> None:
    class _CostAcquisition(ObjectiveValueAcquisition):
        channels = ("cost",)

    problem = optional_constraint_sphere_problem(constrained=True)
    channels = {
        "cost": _objective_channel([0.0, 1.0, 2.0, 3.0, 4.0]),
        "objective": _objective_channel([5.0, 6.0, 7.0, 8.0, 9.0]),
        "constraint": _constraint_channel([1.0, 0.0, 0.0, 1.0, 0.0]),
    }
    proposal, bound = _proposal_with_fixed_channels(
        checked_runtime,
        problem,
        _five_rows(),
        channels,
        _CostAcquisition(),
        rule=rule,
    )
    if isinstance(rule, FeasibilityFirst):
        np.testing.assert_array_equal(proposal.scores, [1.0, 4.0, 3.0, 0.0, 2.0])
        np.testing.assert_allclose(bound.seen[-1][:, 0], [0.0, 1.0, 2.0, 3.0, 4.0])
    else:
        expected = np.array([10.0, 1.0, 2.0, 13.0, 4.0])
        np.testing.assert_allclose(bound.seen[-1][:, 0], expected)
        np.testing.assert_allclose(proposal.scores, -expected)
    ids = proposal.candidates.get_array("id")
    assert (
        proposal.plan.requests[0].candidate_ids.tolist()
        == ids[[1, 2, 4, 0, 3]].tolist()
    )


def test_nested_composite_reading_one_channel_twice_is_ordered(
    checked_runtime: Any,
) -> None:
    inner = CompositeAcquisition(
        {"objective": ObjectiveValueAcquisition()},
        combine_fn=lambda scores: scores[0],
    )
    outer = CompositeAcquisition({"cost": inner}, combine_fn=lambda scores: scores[0])
    problem = optional_constraint_sphere_problem(constrained=True)
    channels = {
        "cost": _objective_channel([0.0, 1.0, 2.0, 3.0, 4.0]),
        "objective": _objective_channel([5.0, 6.0, 7.0, 8.0, 9.0]),
        "constraint": _constraint_channel([1.0, 0.0, 0.0, 1.0, 0.0]),
    }
    proposal, bound = _proposal_with_fixed_channels(
        checked_runtime,
        problem,
        _five_rows(),
        channels,
        outer,
        rule=Penalty(10.0),
    )
    expected = np.array([10.0, 1.0, 2.0, 13.0, 4.0])
    part = bound.acquisitions["cost"].acquisitions["objective"]
    np.testing.assert_allclose(part.seen[-1][:, 0], expected)
    np.testing.assert_allclose(proposal.scores, -expected)


def test_composite_read_objective_channel_precedes_named_objective(
    checked_runtime: Any,
) -> None:
    problem = optional_constraint_sphere_problem(constrained=True)
    channels = {
        "cost": _objective_channel([0.0, 1.0, 2.0, 3.0, 4.0]),
        "objective": _objective_channel([5.0, 6.0, 7.0, 8.0, 9.0]),
        "constraint": _constraint_channel([1.0, 0.0, 0.0, 1.0, 0.0]),
    }
    acquisition = CompositeAcquisition(
        {"cost": ObjectiveValueAcquisition()},
        combine_fn=lambda scores: scores[0],
    )
    proposal, bound = _proposal_with_fixed_channels(
        checked_runtime,
        problem,
        _five_rows(),
        channels,
        acquisition,
        rule=Penalty(10.0),
    )
    expected = np.array([10.0, 1.0, 2.0, 13.0, 4.0])
    cost_part = bound.acquisitions["cost"]
    np.testing.assert_allclose(cost_part.seen[-1][:, 0], expected)
    np.testing.assert_allclose(proposal.scores, -expected)


def test_label_only_acquisition_prefers_named_objective_with_several_objectives(
    checked_runtime: Any,
) -> None:
    class _LabelAcquisition(FixedScoreAcquisition):
        accepts = ("score",)
        channels = ("feasibility",)

    problem = optional_constraint_sphere_problem(constrained=True)
    channels = {
        "objective": _objective_channel([5.0, 6.0, 7.0, 8.0, 9.0]),
        "cost": _objective_channel([0.0, 1.0, 2.0, 3.0, 4.0]),
        "feasibility": (
            np.array([[0.2], [0.8], [0.4], [0.9], [0.1]]),
            "score",
        ),
        "constraint": _constraint_channel([1.0, 0.0, 0.0, 1.0, 0.0]),
    }
    acquisition = _LabelAcquisition([10.0, 20.0, 30.0, 40.0, 50.0])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        proposal, bound = _proposal_with_fixed_channels(
            checked_runtime, problem, _five_rows(), channels, acquisition
        )
    messages = _runtime_warning_messages(caught)
    assert len(messages) == 1
    _assert_unverified_channel_warning(messages, "feasibility", "FixedChannelManager")
    np.testing.assert_array_equal(proposal.scores, [0.0, 2.0, 3.0, 1.0, 4.0])
    np.testing.assert_allclose(bound.seen[-1][:, 0], [0.2, 0.8, 0.4, 0.9, 0.1])
    ids = proposal.candidates.get_array("id")
    assert (
        proposal.plan.requests[0].candidate_ids.tolist()
        == ids[[4, 2, 1, 3, 0]].tolist()
    )


def test_label_only_acquisition_with_ambiguous_objectives_warns_once(
    checked_runtime: Any,
) -> None:
    class _LabelAcquisition(FixedScoreAcquisition):
        accepts = ("score",)
        channels = ("feasibility",)

    problem = optional_constraint_sphere_problem(constrained=True)
    channels = {
        "other": _objective_channel([5.0, 6.0, 7.0, 8.0, 9.0]),
        "cost": _objective_channel([0.0, 1.0, 2.0, 3.0, 4.0]),
        "feasibility": (
            np.array([[0.2], [0.8], [0.4], [0.9], [0.1]]),
            "score",
        ),
        "constraint": _constraint_channel([1.0, 0.0, 0.0, 1.0, 0.0]),
    }
    acquisition = _LabelAcquisition([10.0, 20.0, 30.0, 40.0, 50.0])
    with pytest.warns(RuntimeWarning, match="not used to order") as caught:
        proposal, bound = _proposal_with_fixed_channels(
            checked_runtime, problem, _five_rows(), channels, acquisition
        )
    messages = _runtime_warning_messages(caught)
    assert len(messages) == 2
    assert len([message for message in messages if "not used to order" in message]) == 1
    _assert_unverified_channel_warning(messages, "feasibility", "FixedChannelManager")
    np.testing.assert_array_equal(proposal.scores, [10.0, 20.0, 30.0, 40.0, 50.0])
    np.testing.assert_allclose(bound.seen[-1][:, 0], [0.2, 0.8, 0.4, 0.9, 0.1])
    ids = proposal.candidates.get_array("id")
    assert (
        proposal.plan.requests[0].candidate_ids.tolist()
        == ids[[4, 3, 2, 1, 0]].tolist()
    )


def test_two_objective_channels_warn_and_keep_raw_scores(
    checked_runtime: Any,
) -> None:
    problem = optional_constraint_sphere_problem(constrained=True)
    channels = {
        "objective": _objective_channel([0.0, 1.0, 2.0, 3.0, 4.0]),
        "cost": _objective_channel([4.0, 3.0, 2.0, 1.0, 0.0]),
        "constraint": _constraint_channel([1.0, 0.0, 0.0, 1.0, 0.0]),
    }
    acquisition = CompositeAcquisition(
        {
            "objective": FixedScoreAcquisition([10.0, 20.0, 30.0, 40.0, 50.0]),
            "cost": FixedScoreAcquisition([1.0, 2.0, 3.0, 4.0, 5.0]),
        },
        combine_fn=lambda scores: scores[0],
    )
    with pytest.warns(RuntimeWarning, match="not used to order") as caught:
        proposal, _ = _proposal_with_fixed_channels(
            checked_runtime,
            problem,
            _five_rows(),
            channels,
            acquisition,
        )
    messages = _runtime_warning_messages(caught)
    assert len(messages) == 2
    assert len([message for message in messages if "not used to order" in message]) == 1
    _assert_unverified_channel_warning(messages, "cost", "FixedChannelManager")
    np.testing.assert_array_equal(proposal.scores, [10.0, 20.0, 30.0, 40.0, 50.0])
    ids = proposal.candidates.get_array("id")
    assert (
        proposal.plan.requests[0].candidate_ids.tolist()
        == ids[[4, 3, 2, 1, 0]].tolist()
    )


def test_objective_channel_column_mismatch_warns_and_keeps_raw_scores(
    checked_runtime: Any,
) -> None:
    problem = optional_constraint_sphere_problem(constrained=True)
    channels = {
        "objective": (
            np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]]),
            "objective",
        ),
        "constraint": _constraint_channel([1.0, 0.0, 0.0, 1.0, 0.0]),
    }
    acquisition = FixedScoreAcquisition([10.0, 20.0, 30.0, 40.0, 50.0])
    with pytest.warns(RuntimeWarning, match="not used to order") as caught:
        proposal, _ = _proposal_with_fixed_channels(
            checked_runtime, problem, _five_rows(), channels, acquisition
        )
    assert len(caught) == 1
    np.testing.assert_array_equal(proposal.scores, [10.0, 20.0, 30.0, 40.0, 50.0])


@pytest.mark.parametrize("objective_name", ["objective", "cost"])
def test_label_only_acquisition_uses_the_objective_channel(
    checked_runtime: Any, objective_name: str
) -> None:
    problem = optional_constraint_sphere_problem(constrained=True)
    channels = {
        objective_name: _objective_channel([0.0, 1.0, 2.0, 3.0, 4.0]),
        "feasibility": (
            np.array([[0.2], [0.8], [0.4], [0.9], [0.1]]),
            "score",
        ),
        "constraint": _constraint_channel([1.0, 0.0, 0.0, 1.0, 0.0]),
    }

    class _LabelAcquisition(FixedScoreAcquisition):
        accepts = ("score",)
        channels = ("feasibility",)

    acquisition = _LabelAcquisition([10.0, 20.0, 30.0, 40.0, 50.0])
    proposal, bound = _proposal_with_fixed_channels(
        checked_runtime, problem, _five_rows(), channels, acquisition
    )
    np.testing.assert_array_equal(proposal.scores, [0.0, 2.0, 3.0, 1.0, 4.0])
    np.testing.assert_allclose(bound.seen[-1][:, 0], [0.2, 0.8, 0.4, 0.9, 0.1])


def test_label_only_acquisition_without_objective_channel_keeps_scores(
    checked_runtime: Any,
) -> None:
    class _LabelAcquisition(FixedScoreAcquisition):
        accepts = ("score",)
        channels = ("feasibility",)

    problem = optional_constraint_sphere_problem(constrained=True)
    channels = {
        "feasibility": (
            np.array([[0.2], [0.8], [0.4], [0.9], [0.1]]),
            "score",
        ),
        "constraint": _constraint_channel([1.0, 0.0, 0.0, 1.0, 0.0]),
    }
    acquisition = _LabelAcquisition([10.0, 20.0, 30.0, 40.0, 50.0])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        proposal, bound = _proposal_with_fixed_channels(
            checked_runtime, problem, _five_rows(), channels, acquisition
        )
    messages = _runtime_warning_messages(caught)
    assert len(messages) == 1
    _assert_unverified_channel_warning(messages, "feasibility", "FixedChannelManager")
    np.testing.assert_array_equal(proposal.scores, [10.0, 20.0, 30.0, 40.0, 50.0])
    np.testing.assert_allclose(bound.seen[-1][:, 0], [0.2, 0.8, 0.4, 0.9, 0.1])


def test_ordering_warning_is_separate_from_constraint_prediction_warning(
    checked_runtime: Any,
) -> None:
    class _ChangingChannels(SurrogateManager):
        predicts = "unknown"
        provides_uncertainty = False

        def __init__(self) -> None:
            self.calls = 0

        def fit(self, archive, **options):
            del archive, options

        def predict(self, candidates_x, archive, **options):
            del archive, options
            self.calls += 1
            count = len(candidates_x)
            objective = np.arange(count, dtype=float).reshape(-1, 1)
            channels = {
                "objective": PredictionChannel(objective, kind="objective"),
                "cost": PredictionChannel(objective, kind="objective"),
            }
            if self.calls <= 2:
                channels["constraint"] = PredictionChannel(
                    np.zeros((count, 1)), kind="constraint"
                )
            else:
                channels["first"] = PredictionChannel(
                    np.zeros((count, 1)), kind="constraint"
                )
                channels["second"] = PredictionChannel(
                    np.ones((count, 1)), kind="constraint"
                )
            return SurrogatePrediction(channels=channels)

    problem = optional_constraint_sphere_problem(constrained=True)
    acquisition = CompositeAcquisition(
        {
            "objective": FixedScoreAcquisition([1.0] * 5),
            "cost": FixedScoreAcquisition([1.0] * 5),
        },
        combine_fn=lambda scores: scores[0],
    )
    strategy = individual_strategy(
        problem,
        algorithm=TwoCandidatesAlgorithm(_five_rows()),
        manager=_ChangingChannels(),
        acquisition=acquisition,
        ratio=0.4,
    )
    optimizer = Optimizer(
        problem,
        strategy=strategy,
        initializer=DrivenRandom(8, 5),
        termination=max_gen(3),
        comparator=SingleObjectiveComparator(),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        with checked_runtime(optimizer, seed=3) as runtime:
            for _ in range(5):
                if runtime.step() is StepStatus.FINISHED:
                    break
    messages = _runtime_warning_messages(caught)
    assert len(messages) == 3
    assert len([message for message in messages if "not used to order" in message]) == 1
    assert (
        len([message for message in messages if "constraint channel" in message]) == 1
    )
    _assert_unverified_channel_warning(messages, "cost", "_ChangingChannels")


def test_predicted_rows_use_predicted_constraints_and_runtime_aggregation() -> None:
    problem = Problem(
        func=sphere_value,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
        constraints=[_BandViolation(lambda x: float(np.sum(x)))],
    )
    manager = CompositeSurrogateManager(
        {
            "objective": GlobalSurrogateManager(RBFSurrogate(GaussianKernel())),
            "penalty": GlobalSurrogateManager(
                ConstantRegression(3.0), ConstraintObjectiveSet()
            ),
        }
    )
    with strategy_runtime_context(
        problem,
        individual_strategy(problem, algorithm=PSO(), manager=manager),
        termination=max_gen(2),
        violation_aggregator=_DoubledViolationSum(),
        seed=3,
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        population = run.optimization.observation.population
        sources = objective_source_codes(population)
        predicted = [
            row for row, code in enumerate(sources) if code == SURROGATE_SOURCE_CODE
        ]
        assert predicted
        for row in predicted:
            assert population.get_array("g")[row, 0] == pytest.approx(3.0)
            assert population.get_array("cv")[row] == pytest.approx(4.0)
        for row, code in enumerate(sources):
            if code != TRUE_SOURCE_CODE:
                continue
            value = float(population.get_array("g")[row, 0])
            assert value == pytest.approx(float(np.sum(population.get_array("x")[row])))
            assert population.get_array("cv")[row] == pytest.approx(
                2.0 * max(0.0, abs(value) - 1.0)
            )


@pytest.mark.parametrize("provided", ["g", "cv"])
def test_predicted_constraint_values_leave_builder_columns_untouched(
    provided: str,
) -> None:
    class _BuilderWithConstraints(MixedFeedback):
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
            count = len(result.candidate_ids)
            if provided == "g":
                return FeedbackResult(
                    result.candidate_ids,
                    result.f,
                    np.full((count, 1), 7.0),
                    result.cv,
                    result.evaluated_mask,
                    result.source,
                    result.artifacts,
                )
            return FeedbackResult(
                result.candidate_ids,
                result.f,
                result.g,
                np.full(count, 5.0),
                result.evaluated_mask,
                result.source,
                result.artifacts,
            )

    problem = optional_constraint_sphere_problem(constrained=True)
    manager = CompositeSurrogateManager(
        {
            "objective": GlobalSurrogateManager(RBFSurrogate(GaussianKernel())),
            "constraint": GlobalSurrogateManager(
                ConstantRegression(3.0), ConstraintObjectiveSet()
            ),
        }
    )
    with strategy_runtime_context(
        problem,
        individual_strategy(
            problem,
            algorithm=PSO(),
            manager=manager,
            feedback_builder=_BuilderWithConstraints(),
        ),
        termination=max_gen(2),
        seed=3,
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        population = run.optimization.observation.population
        sources = objective_source_codes(population)
        predicted = [
            row for row, code in enumerate(sources) if code == SURROGATE_SOURCE_CODE
        ]
        assert predicted
        if provided == "g":
            np.testing.assert_allclose(population.get_array("g"), 7.0)
            for row in predicted:
                assert population.get_array("cv")[row] == pytest.approx(0.0)
        else:
            np.testing.assert_allclose(population.get_array("cv"), 5.0)
            for row in predicted:
                assert population.get_array("g")[row, 0] == pytest.approx(0.0)


@pytest.mark.parametrize("case", ["missing", "multiple", "columns"])
def test_predicted_constraints_need_one_complete_constraint_channel(case: str) -> None:
    constraints = [
        InequalityConstraint(lambda x: float(np.sum(x))),
        InequalityConstraint(lambda x: float(x[0])),
    ]
    if case == "missing":
        problem = optional_constraint_sphere_problem(constrained=True)
        manager: Any = GlobalSurrogateManager(RBFSurrogate(GaussianKernel()))
    elif case == "multiple":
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
    else:
        problem = Problem(
            func=sphere_value,
            dim=2,
            n_obj=1,
            direction=np.array([-1.0]),
            lb=[-5.0, -5.0],
            ub=[5.0, 5.0],
            constraints=constraints,
        )
        manager = CompositeSurrogateManager(
            {
                "objective": GlobalSurrogateManager(RBFSurrogate(GaussianKernel())),
                "constraint": GlobalSurrogateManager(
                    ConstantRegression(3.0), ConstraintObjectiveSet()
                ),
            }
        )
    with strategy_runtime_context(
        problem,
        individual_strategy(problem, algorithm=PSO(), manager=manager),
        termination=max_gen(2),
        seed=3,
    ) as run:
        if case == "missing":
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", RuntimeWarning)
                assert drive_limited(run)[-1] is StepStatus.FINISHED
            assert [item for item in caught if item.category is RuntimeWarning] == []
        else:
            with pytest.warns(RuntimeWarning, match="constraint") as caught:
                assert drive_limited(run)[-1] is StepStatus.FINISHED
            assert len(caught) == 1
        population = run.optimization.observation.population
        sources = objective_source_codes(population)
        predicted = [
            row for row, code in enumerate(sources) if code == SURROGATE_SOURCE_CODE
        ]
        assert predicted
        for row in predicted:
            assert np.all(population.get_array("g")[row] == 0.0)
            assert population.get_array("cv")[row] == 0.0


@pytest.mark.parametrize(
    "value", [np.nan, np.inf, -np.inf], ids=["nan", "inf", "negative-inf"]
)
def test_nonfinite_predicted_constraint_values_remove_the_row(value: float) -> None:
    problem = optional_constraint_sphere_problem(constrained=True)
    manager = CompositeSurrogateManager(
        {
            "objective": GlobalSurrogateManager(RBFSurrogate(GaussianKernel())),
            "constraint": GlobalSurrogateManager(
                ConstantRegression(value), ConstraintObjectiveSet()
            ),
        }
    )
    with strategy_runtime_context(
        problem,
        individual_strategy(problem, algorithm=PSO(), manager=manager),
        termination=max_gen(2),
        seed=3,
    ) as run:
        assert drive_limited(run)[-1] is StepStatus.FINISHED
        population = run.optimization.observation.population
        finite = np.isfinite(population.get_array("f")).all(axis=1)
        assert 0 < int(finite.sum()) < len(population)
        assert np.isnan(population.get_array("f")[~finite]).all()
        assert np.isinf(population.get_array("cv")[~finite]).all()
        order = run.optimization.root.comparator.sort_population(population)
        split = int(finite.sum())
        assert finite[order[:split]].all()
        assert (~finite[order[split:]]).all()


def test_constraintless_problem_with_constraint_channels_does_not_warn() -> None:
    class _ConstraintChannels(SurrogateManager):
        predicts = "unknown"
        provides_uncertainty = False

        def fit(self, archive, **options):
            del archive, options

        def predict(self, candidates_x, archive, **options):
            del archive, options
            count = len(candidates_x)
            return SurrogatePrediction(
                channels={
                    "objective": PredictionChannel(
                        np.ones((count, 1)), kind="objective"
                    ),
                    "first": PredictionChannel(
                        np.full((count, 1), 3.0), kind="constraint"
                    ),
                    "second": PredictionChannel(
                        np.full((count, 1), 7.0), kind="constraint"
                    ),
                }
            )

    problem = optional_constraint_sphere_problem(constrained=False)
    with strategy_runtime_context(
        problem,
        individual_strategy(
            problem,
            algorithm=PSO(),
            manager=_ConstraintChannels(),
            feedback_builder=PredictedFeedback(),
            ratio=1.0,
        ),
        termination=max_gen(1),
        seed=3,
    ) as run:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            assert run.step() is StepStatus.ADVANCED
            assert run.step() is StepStatus.ADVANCED
        assert [item for item in caught if item.category is RuntimeWarning] == []


def test_unusable_constraint_prediction_warns_without_feedback_rows() -> None:
    class _EmptyPredictedFeedback(PredictedFeedback):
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
            del (
                candidates,
                prediction,
                evaluation,
                evaluated_indices,
                problem,
                population,
                comparator,
            )
            return FeedbackResult(
                np.empty(0, dtype=np.int64),
                np.empty((0, 1), dtype=np.float64),
                None,
                None,
                np.empty(0, dtype=bool),
                np.empty(0, dtype=np.uint8),
            )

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
        individual_strategy(
            problem,
            algorithm=PSO(),
            manager=manager,
            feedback_builder=_EmptyPredictedFeedback(),
            ratio=0.4,
        ),
        termination=max_gen(1),
        seed=3,
    ) as run:
        with pytest.warns(RuntimeWarning, match="prediction channels") as caught:
            assert run.step() is StepStatus.ADVANCED
            assert run.step() is StepStatus.ADVANCED
        assert len(caught) == 1


def test_predicted_feedback_full_ratio_reports_multiple_constraint_channels() -> None:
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
        individual_strategy(
            problem,
            algorithm=PSO(),
            manager=manager,
            feedback_builder=PredictedFeedback(),
            ratio=1.0,
        ),
        termination=max_gen(1),
        seed=3,
    ) as run:
        with pytest.warns(RuntimeWarning, match="prediction channels") as caught:
            assert run.step() is StepStatus.ADVANCED
            assert run.step() is StepStatus.ADVANCED
        assert len(caught) == 1
        observation = run.optimization.observation
        population = observation.population
        archive = observation.archive
        for collection in (population, archive):
            x = np.asarray(collection.get_array("x"), dtype=float)
            expected_g = np.sum(x, axis=1)
            np.testing.assert_allclose(collection.get_array("g")[:, 0], expected_g)
            np.testing.assert_allclose(
                collection.get_array("cv"), np.maximum(0.0, expected_g)
            )
            assert all(
                code == TRUE_SOURCE_CODE for code in constraint_source_codes(collection)
            )
        x = np.asarray(archive.get_array("x"), dtype=float)
        np.testing.assert_allclose(archive.get_array("f")[:, 0], np.sum(x**2, axis=1))


def test_predicted_feedback_full_ratio_reports_column_mismatch() -> None:
    problem = Problem(
        func=sphere_value,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
        constraints=[
            InequalityConstraint(lambda x: float(np.sum(x))),
            InequalityConstraint(lambda x: float(x[0])),
        ],
    )
    manager = CompositeSurrogateManager(
        {
            "objective": GlobalSurrogateManager(RBFSurrogate(GaussianKernel())),
            "constraint": GlobalSurrogateManager(
                ConstantRegression(3.0), ConstraintObjectiveSet()
            ),
        }
    )
    with strategy_runtime_context(
        problem,
        individual_strategy(
            problem,
            algorithm=PSO(),
            manager=manager,
            feedback_builder=PredictedFeedback(),
            ratio=1.0,
        ),
        termination=max_gen(1),
        seed=3,
    ) as run:
        with pytest.warns(RuntimeWarning, match="column") as caught:
            assert run.step() is StepStatus.ADVANCED
            assert run.step() is StepStatus.ADVANCED
        assert len(caught) == 1
        observation = run.optimization.observation
        for collection in (observation.population, observation.archive):
            x = np.asarray(collection.get_array("x"), dtype=float)
            np.testing.assert_allclose(collection.get_array("g")[:, 0], x.sum(axis=1))
            np.testing.assert_allclose(collection.get_array("g")[:, 1], x[:, 0])
            np.testing.assert_allclose(
                collection.get_array("cv"),
                np.maximum(0.0, x.sum(axis=1)) + np.maximum(0.0, x[:, 0]),
            )
            assert all(
                code == TRUE_SOURCE_CODE for code in constraint_source_codes(collection)
            )


def _zero_constraint_problem(
    constraint: InequalityConstraint | None = None,
) -> Problem:
    return Problem(
        func=sphere_value,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[-5.0, -5.0],
        ub=[5.0, 5.0],
        constraints=[
            constraint
            if constraint is not None
            else InequalityConstraint(lambda x: 0.0)
        ],
    )


def _fixed_constraint_manager(value: float) -> Any:
    return CompositeSurrogateManager(
        {
            "objective": GlobalSurrogateManager(RBFSurrogate(GaussianKernel())),
            "constraint": GlobalSurrogateManager(
                ConstantRegression(value), ConstraintObjectiveSet()
            ),
        }
    )


def test_aggregator_swap_recomputes_true_and_predicted_constraint_rows() -> None:
    problem = _zero_constraint_problem()
    manager = _fixed_constraint_manager(0.0)
    with strategy_runtime_context(
        problem,
        individual_strategy(problem, algorithm=PSO(), manager=manager),
        termination=max_gen(1),
        seed=3,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
        before = run.optimization.observation.population
        sources = constraint_source_codes(before)
        assert TRUE_SOURCE_CODE in sources
        assert SURROGATE_SOURCE_CODE in sources
        np.testing.assert_array_equal(before.get_array("cv"), np.zeros(len(before)))
        run.request(
            ReplaceComponent(
                "violation_aggregator",
                lambda violations, x, g: 10.0 + np.sum(violations, axis=1),
            )
        )
        assert run.step() is StepStatus.FINISHED
        observation = run.optimization.observation
        population = observation.population
        np.testing.assert_allclose(population.get_array("cv"), 10.0)
        np.testing.assert_allclose(observation.archive.get_array("cv"), 10.0)
        assert constraint_source_codes(population) == sources
        assert all(
            code == TRUE_SOURCE_CODE
            for code in constraint_source_codes(observation.archive)
        )


def test_aggregator_swap_leaves_rows_without_constraint_prediction_unchanged() -> None:
    problem = _zero_constraint_problem()
    manager = GlobalSurrogateManager(RBFSurrogate(GaussianKernel()))
    with strategy_runtime_context(
        problem,
        individual_strategy(problem, algorithm=PSO(), manager=manager),
        termination=max_gen(1),
        seed=3,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
        before = run.optimization.observation.population
        sources = constraint_source_codes(before)
        assert TRUE_SOURCE_CODE in sources
        assert UNKNOWN_SOURCE_CODE in sources
        run.request(
            ReplaceComponent(
                "violation_aggregator",
                lambda violations, x, g: 10.0 + np.sum(violations, axis=1),
            )
        )
        assert run.step() is StepStatus.FINISHED
        observation = run.optimization.observation
        population = observation.population
        for row, source in enumerate(sources):
            if source == TRUE_SOURCE_CODE:
                assert population.get_array("cv")[row] == pytest.approx(10.0)
            else:
                assert source == UNKNOWN_SOURCE_CODE
                assert population.get_array("g")[row, 0] == pytest.approx(0.0)
                assert population.get_array("cv")[row] == pytest.approx(0.0)
        assert constraint_source_codes(population) == sources
        np.testing.assert_allclose(observation.archive.get_array("cv"), 10.0)


@pytest.mark.parametrize("algorithm", ["keep", "pso"])
@pytest.mark.parametrize(
    "value", [np.nan, np.inf, -np.inf], ids=["nan", "inf", "negative-inf"]
)
def test_nonfinite_predicted_constraint_values_stay_valueless_after_swap(
    algorithm: str, value: float
) -> None:
    problem = _zero_constraint_problem()
    manager = _fixed_constraint_manager(value)
    driver = _KeepOffspring() if algorithm == "keep" else PSO()
    with strategy_runtime_context(
        problem,
        individual_strategy(problem, algorithm=driver, manager=manager),
        termination=max_gen(1),
        seed=3,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
        before = run.optimization.observation.population
        sources = constraint_source_codes(before)
        expected = np.asarray(sources) == SURROGATE_SOURCE_CODE
        assert expected.any()
        assert not np.isfinite(before.get_array("g")[expected]).all()
        assert np.isnan(before.get_array("f")[expected]).all()
        assert np.isinf(before.get_array("cv")[expected]).all()
        run.request(
            ReplaceComponent(
                "violation_aggregator",
                lambda violations, x, g: 10.0 + np.sum(violations, axis=1),
            )
        )
        assert run.step() is StepStatus.FINISHED
        observation = run.optimization.observation
        population = observation.population
        assert constraint_source_codes(population) == sources
        assert np.isnan(population.get_array("f")[expected]).all()
        assert np.isinf(population.get_array("cv")[expected]).all()
        assert np.allclose(population.get_array("cv")[~expected], 10.0)
        np.testing.assert_allclose(observation.archive.get_array("cv"), 10.0)


def test_constraint_source_follows_rows_across_generations() -> None:
    problem = _zero_constraint_problem(InequalityConstraint(lambda x: float(np.sum(x))))
    manager = _fixed_constraint_manager(3.0)
    with strategy_runtime_context(
        problem,
        individual_strategy(problem, algorithm=PSO(), manager=manager),
        termination=max_gen(2),
        seed=3,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.FINISHED
        observation = run.optimization.observation
        population = observation.population
        for row, source in enumerate(constraint_source_codes(population)):
            if source == SURROGATE_SOURCE_CODE:
                assert population.get_array("g")[row, 0] == pytest.approx(3.0)
            else:
                assert source == TRUE_SOURCE_CODE
                assert population.get_array("g")[row, 0] == pytest.approx(
                    float(np.sum(population.get_array("x")[row]))
                )
        assert all(
            code == TRUE_SOURCE_CODE
            for code in constraint_source_codes(observation.archive)
        )


def test_predicted_feedback_preserves_evaluated_constraints_with_full_ratio() -> None:
    problem = _zero_constraint_problem()
    with strategy_runtime_context(
        problem,
        individual_strategy(
            problem,
            algorithm=PSO(),
            manager=_fixed_constraint_manager(3.0),
            feedback_builder=PredictedFeedback(),
            ratio=1.0,
        ),
        termination=max_gen(2),
        seed=3,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
        observation = run.optimization.observation
        population = observation.population
        archive = observation.archive
        np.testing.assert_allclose(population.get_array("g"), 0.0)
        np.testing.assert_allclose(population.get_array("cv"), 0.0)
        np.testing.assert_allclose(archive.get_array("g"), 0.0)
        assert all(
            code == TRUE_SOURCE_CODE for code in constraint_source_codes(population)
        )
        assert all(
            code == TRUE_SOURCE_CODE for code in constraint_source_codes(archive)
        )
        assert set(objective_source_codes(population)) == {SURROGATE_SOURCE_CODE}


def test_predicted_feedback_preserves_evaluated_constraints_in_mixed_population() -> (
    None
):
    problem = _zero_constraint_problem()
    with strategy_runtime_context(
        problem,
        individual_strategy(
            problem,
            algorithm=PSO(),
            manager=_fixed_constraint_manager(3.0),
            feedback_builder=PredictedFeedback(),
            ratio=0.4,
        ),
        termination=max_gen(1),
        seed=3,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
        population = run.optimization.observation.population
        sources = constraint_source_codes(population)
        assert TRUE_SOURCE_CODE in sources
        assert SURROGATE_SOURCE_CODE in sources
        for row, source in enumerate(sources):
            if source == TRUE_SOURCE_CODE:
                assert population.get_array("g")[row, 0] == pytest.approx(0.0)
                assert population.get_array("cv")[row] == pytest.approx(0.0)
            else:
                assert source == SURROGATE_SOURCE_CODE
                assert population.get_array("g")[row, 0] == pytest.approx(3.0)
                assert population.get_array("cv")[row] == pytest.approx(3.0)
        assert set(objective_source_codes(population)) == {SURROGATE_SOURCE_CODE}


@pytest.mark.parametrize("mode", ["reordered", "subset"])
def test_predicted_feedback_preserves_evaluated_rows_by_candidate_id(mode: str) -> None:
    problem = _zero_constraint_problem()
    algorithm = _FixedRowsAlgorithm(
        [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]]
    )
    builder = (
        _ReorderedPredictedFeedback()
        if mode == "reordered"
        else _SubsetPredictedFeedback()
    )
    with strategy_runtime_context(
        problem,
        individual_strategy(
            problem,
            algorithm=algorithm,
            manager=_fixed_constraint_manager(3.0),
            feedback_builder=builder,
            ratio=0.0,
        ),
        termination=max_gen(1),
        seed=3,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
    feedback = algorithm.feedback
    offspring = algorithm.offspring
    assert feedback is not None and offspring is not None
    ids = np.asarray(feedback.candidate_ids, dtype=np.int64)
    assert ids.tolist() == sorted(ids.tolist(), reverse=True)
    if mode == "subset":
        assert len(ids) == 4
    assert all(
        code == SURROGATE_SOURCE_CODE for code in objective_source_codes(offspring)
    )
    sources = constraint_source_codes(offspring)
    assert sources.count(TRUE_SOURCE_CODE) == 1
    assert sources.count(SURROGATE_SOURCE_CODE) == len(sources) - 1
    for row, source in enumerate(sources):
        if source == TRUE_SOURCE_CODE:
            assert offspring.get_array("g")[row, 0] == pytest.approx(0.0)
            assert offspring.get_array("cv")[row] == pytest.approx(0.0)
        else:
            assert source == SURROGATE_SOURCE_CODE
            assert offspring.get_array("g")[row, 0] == pytest.approx(3.0)
            assert offspring.get_array("cv")[row] == pytest.approx(3.0)
        assert np.isfinite(offspring.get_array("f")[row]).all()


def _unit_constraint_problem() -> Problem:
    return Problem(
        func=sphere_value,
        dim=2,
        n_obj=1,
        direction=np.array([-1.0]),
        lb=[0.0, 0.0],
        ub=[1.0, 1.0],
        constraints=[InequalityConstraint(lambda x: float(x[0]))],
    )


def test_predicted_constraint_rows_follow_feedback_order_when_reordered() -> None:
    problem = _unit_constraint_problem()

    class _ReversedFeedback(MixedFeedback):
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
            order = np.argsort(-np.asarray(result.candidate_ids, dtype=np.int64))
            return _feedback_subset(result, order)

    algorithm = _FixedRowsAlgorithm(
        [[0.0, 0.0], [0.25, 0.0], [0.5, 0.0], [0.75, 0.0], [1.0, 0.0]]
    )
    with strategy_runtime_context(
        problem,
        individual_strategy(
            problem,
            algorithm=algorithm,
            manager=_sparse_constraint_manager(),
            feedback_builder=_ReversedFeedback(),
            ratio=0.0,
        ),
        termination=max_gen(1),
        seed=3,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
    ids = np.asarray(algorithm.feedback.candidate_ids, dtype=np.int64)
    assert ids.tolist() == sorted(ids.tolist(), reverse=True)
    _assert_sparse_feedback(algorithm.feedback, algorithm.offspring)


def test_predicted_constraint_rows_follow_feedback_rows_when_subset() -> None:
    problem = _unit_constraint_problem()

    class _SubsetFeedback(MixedFeedback):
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
            candidate_ids = np.asarray(candidates.get_array("id"), dtype=np.int64)
            x0 = np.asarray(candidates.get_array("x"), dtype=float)[:, 0]
            selected_ids = {
                int(value)
                for value in candidate_ids[np.isin(x0, [0.0, 0.25, 0.5, 0.75])]
            }
            keep = [
                index
                for index, value in enumerate(result.candidate_ids)
                if int(value) in selected_ids
            ]
            keep.sort(key=lambda index: -int(result.candidate_ids[index]))
            return _feedback_subset(result, keep)

    algorithm = _FixedRowsAlgorithm(
        [[0.0, 0.0], [0.25, 0.0], [0.5, 0.0], [0.75, 0.0], [1.0, 0.0]]
    )
    with strategy_runtime_context(
        problem,
        individual_strategy(
            problem,
            algorithm=algorithm,
            manager=_sparse_constraint_manager(),
            feedback_builder=_SubsetFeedback(),
            ratio=0.0,
        ),
        termination=max_gen(1),
        seed=3,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
    ids = np.asarray(algorithm.feedback.candidate_ids, dtype=np.int64)
    assert len(ids) == 4
    assert ids.tolist() == sorted(ids.tolist(), reverse=True)
    x0 = np.asarray(algorithm.offspring.get_array("x"), dtype=float)[:, 0]
    assert set(x0.tolist()) == {0.0, 0.25, 0.5, 0.75}
    _assert_sparse_feedback(algorithm.feedback, algorithm.offspring)


def test_pso_receives_predictions_or_rows_without_value() -> None:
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
        population = skip.optimization.observation.population
        assert set(initial_population).isdisjoint(collection_ids(population))
        assert set(objective_source_codes(population)) == {
            TRUE_SOURCE_CODE,
            UNKNOWN_SOURCE_CODE,
        }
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


def test_acquisition_direction_reads_bound_problem() -> None:
    problem = optional_constraint_sphere_problem()
    mean = MeanPrediction()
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
                assert_same_collection_rows(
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


def test_fallback_filled_rows_get_cv_floor_without_prediction() -> None:
    problem = optional_constraint_sphere_problem(constrained=True)
    manager = GlobalSurrogateManager(_NaNRegression())
    with strategy_runtime_context(
        problem,
        individual_strategy(
            problem,
            algorithm=PSO(),
            manager=manager,
            feedback_builder=ComparatorWorstFallback(MixedFeedback()),
            ratio=0.4,
        ),
        termination=max_gen(1),
        seed=3,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        before = run.optimization.observation.population
        floor = float(np.max(before.get_array("cv")))
        assert floor > 0.0
        assert run.step() is StepStatus.ADVANCED
        population = run.optimization.observation.population
        sources = objective_source_codes(population)
        filled = [
            row for row, code in enumerate(sources) if code == IMPUTED_SOURCE_CODE
        ]
        assert filled
        for row in filled:
            assert population.get_array("cv")[row] == pytest.approx(floor)
            assert constraint_source_codes(population)[row] == UNKNOWN_SOURCE_CODE
        for row, code in enumerate(sources):
            if code == TRUE_SOURCE_CODE:
                assert population.get_array("cv")[row] == pytest.approx(
                    max(0.0, population.get_array("g")[row, 0])
                )


def test_fallback_filled_rows_use_predicted_g_and_cv_floor() -> None:
    problem = optional_constraint_sphere_problem(constrained=True)
    manager = CompositeSurrogateManager(
        {
            "objective": GlobalSurrogateManager(_NaNRegression()),
            "constraint": GlobalSurrogateManager(
                ConstantRegression(3.0), ConstraintObjectiveSet()
            ),
        }
    )
    with strategy_runtime_context(
        problem,
        individual_strategy(
            problem,
            algorithm=PSO(),
            manager=manager,
            feedback_builder=ComparatorWorstFallback(MixedFeedback()),
            ratio=0.4,
        ),
        termination=max_gen(1),
        seed=3,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        before = run.optimization.observation.population
        floor = float(np.max(before.get_array("cv")))
        assert floor > 0.0
        assert run.step() is StepStatus.ADVANCED
        population = run.optimization.observation.population
        filled = [
            row
            for row, code in enumerate(objective_source_codes(population))
            if code == IMPUTED_SOURCE_CODE
        ]
        assert filled
        for row in filled:
            assert population.get_array("g")[row, 0] == pytest.approx(3.0)
            assert population.get_array("cv")[row] == pytest.approx(max(floor, 3.0))
            assert constraint_source_codes(population)[row] == UNKNOWN_SOURCE_CODE


def test_fallback_filled_rows_use_predicted_g_above_cv_floor() -> None:
    problem = optional_constraint_sphere_problem(constrained=True)
    manager = CompositeSurrogateManager(
        {
            "objective": GlobalSurrogateManager(_NaNRegression()),
            "constraint": GlobalSurrogateManager(
                ConstantRegression(9.0), ConstraintObjectiveSet()
            ),
        }
    )
    with strategy_runtime_context(
        problem,
        individual_strategy(
            problem,
            algorithm=PSO(),
            manager=manager,
            feedback_builder=ComparatorWorstFallback(MixedFeedback()),
            ratio=0.4,
        ),
        termination=max_gen(1),
        seed=3,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        before = run.optimization.observation.population
        floor = float(np.max(before.get_array("cv")))
        assert 0.0 < floor < 9.0
        assert run.step() is StepStatus.ADVANCED
        population = run.optimization.observation.population
        filled = [
            row
            for row, code in enumerate(objective_source_codes(population))
            if code == IMPUTED_SOURCE_CODE
        ]
        assert filled
        for row in filled:
            assert population.get_array("g")[row, 0] == pytest.approx(9.0)
            assert population.get_array("cv")[row] == pytest.approx(9.0)
            assert constraint_source_codes(population)[row] == UNKNOWN_SOURCE_CODE


def test_feedback_artifacts_drop_filled_mask_before_tell() -> None:
    seen: list[dict[str, np.ndarray]] = []

    class _RecordingPSO(PSO):
        def tell(self, population, offspring, feedback, *, comparator):
            seen.append(dict(feedback.artifacts))
            population = super().tell(
                population, offspring, feedback, comparator=comparator
            )
            return population

    problem = optional_constraint_sphere_problem(constrained=True)
    with strategy_runtime_context(
        problem,
        individual_strategy(
            problem,
            algorithm=_RecordingPSO(),
            manager=GlobalSurrogateManager(_NaNRegression()),
            feedback_builder=ComparatorWorstFallback(MixedFeedback()),
            ratio=0.4,
        ),
        termination=max_gen(1),
        seed=3,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
    assert seen
    assert all(set(artifacts) <= {"_constraint_source"} for artifacts in seen)


def test_filled_row_keeps_cv_at_aggregator_swap() -> None:
    problem = optional_constraint_sphere_problem(constrained=True)
    with strategy_runtime_context(
        problem,
        individual_strategy(
            problem,
            algorithm=PSO(),
            manager=GlobalSurrogateManager(_NaNRegression()),
            feedback_builder=ComparatorWorstFallback(MixedFeedback()),
            ratio=0.4,
        ),
        termination=max_gen(1),
        seed=3,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
        before = run.optimization.observation.population
        before_sources = constraint_source_codes(before)
        filled = [
            row
            for row, code in enumerate(before_sources)
            if code == UNKNOWN_SOURCE_CODE
        ]
        assert filled
        old_floor = float(before.get_array("cv")[filled[0]])
        run.request(
            ReplaceComponent(
                "violation_aggregator",
                lambda violations, x, g: 10.0 + 2.0 * np.sum(violations, axis=1),
            )
        )
        assert run.step() is StepStatus.FINISHED
        population = run.optimization.observation.population
        assert all(
            constraint_source_codes(population)[row] == UNKNOWN_SOURCE_CODE
            for row in filled
        )
        for row in filled:
            assert population.get_array("cv")[row] == pytest.approx(old_floor)
        true_rows = [
            row
            for row, code in enumerate(constraint_source_codes(population))
            if code == TRUE_SOURCE_CODE
        ]
        expected_true = np.array(
            [
                10.0 + 2.0 * max(0.0, population.get_array("g")[row, 0])
                for row in true_rows
            ]
        )
        np.testing.assert_allclose(population.get_array("cv")[true_rows], expected_true)


def test_filled_row_with_predicted_g_keeps_cv_at_aggregator_swap() -> None:
    problem = optional_constraint_sphere_problem(constrained=True)
    manager = CompositeSurrogateManager(
        {
            "objective": GlobalSurrogateManager(_NaNRegression()),
            "constraint": GlobalSurrogateManager(
                ConstantRegression(3.0), ConstraintObjectiveSet()
            ),
        }
    )
    with strategy_runtime_context(
        problem,
        individual_strategy(
            problem,
            algorithm=PSO(),
            manager=manager,
            feedback_builder=ComparatorWorstFallback(MixedFeedback()),
            ratio=0.4,
        ),
        termination=max_gen(1),
        seed=3,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
        before = run.optimization.observation.population
        filled = [
            row
            for row, code in enumerate(constraint_source_codes(before))
            if code == UNKNOWN_SOURCE_CODE
        ]
        assert filled
        old_floor = float(before.get_array("cv")[filled[0]])
        run.request(
            ReplaceComponent(
                "violation_aggregator",
                lambda violations, x, g: 10.0 + 2.0 * np.sum(violations, axis=1),
            )
        )
        assert run.step() is StepStatus.FINISHED
        population = run.optimization.observation.population
        for row in filled:
            assert population.get_array("g")[row, 0] == pytest.approx(3.0)
            assert population.get_array("cv")[row] == pytest.approx(old_floor)
            assert constraint_source_codes(population)[row] == UNKNOWN_SOURCE_CODE


@pytest.mark.parametrize("source_code", [255, 2])
def test_custom_feedback_source_does_not_get_filled_cv_floor(
    source_code: int,
) -> None:
    class _SourceFeedback(MixedFeedback):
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
            return FeedbackResult(
                result.candidate_ids,
                result.f,
                result.g,
                result.cv,
                result.evaluated_mask,
                np.full(len(result.candidate_ids), source_code, dtype=np.uint8),
                result.artifacts,
            )

    problem = optional_constraint_sphere_problem(constrained=True)
    with strategy_runtime_context(
        problem,
        individual_strategy(
            problem,
            algorithm=PSO(),
            manager=GlobalSurrogateManager(ConstantRegression(1.0)),
            feedback_builder=_SourceFeedback(),
            ratio=0.4,
        ),
        termination=max_gen(1),
        seed=3,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
        before = run.optimization.observation.population
        np.testing.assert_allclose(before.get_array("cv"), 0.0)
        run.request(
            ReplaceComponent(
                "violation_aggregator",
                lambda violations, x, g: 10.0 + g[:, 0],
            )
        )
        assert run.step() is StepStatus.FINISHED
        population = run.optimization.observation.population
        sources = constraint_source_codes(population)
        measured = [row for row, code in enumerate(sources) if code == TRUE_SOURCE_CODE]
        assert len(measured) == 2
        np.testing.assert_allclose(
            np.sort(population.get_array("cv")[measured]),
            np.sort(10.0 + population.get_array("g")[measured, 0]),
        )
        np.testing.assert_allclose(
            np.sort(population.get_array("cv")[measured]),
            [4.03963, 5.23146],
            atol=1e-5,
        )
        unfilled = [row for row in range(len(population)) if row not in measured]
        for row in unfilled:
            assert population.get_array("cv")[row] == pytest.approx(0.0)


def test_fallback_artifacts_dropped_by_wrapper_get_no_cv_floor() -> None:
    class _DroppingFallback(ComparatorWorstFallback):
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
            return FeedbackResult(
                result.candidate_ids,
                result.f,
                result.g,
                result.cv,
                result.evaluated_mask,
                result.source,
                {},
            )

    problem = optional_constraint_sphere_problem(constrained=True)
    with strategy_runtime_context(
        problem,
        individual_strategy(
            problem,
            algorithm=PSO(),
            manager=GlobalSurrogateManager(_NaNRegression()),
            feedback_builder=_DroppingFallback(MixedFeedback()),
            ratio=0.4,
        ),
        termination=max_gen(1),
        seed=3,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
        population = run.optimization.observation.population
        imputed = [
            row
            for row, code in enumerate(objective_source_codes(population))
            if code == IMPUTED_SOURCE_CODE
        ]
        assert imputed
        assert all(
            constraint_source_codes(population)[row] == UNKNOWN_SOURCE_CODE
            for row in imputed
        )
        for row in imputed:
            assert population.get_array("cv")[row] == pytest.approx(0.0)


def test_filled_row_keeps_cv_at_smaller_aggregator_exchange() -> None:
    problem = optional_constraint_sphere_problem(constrained=True)
    with strategy_runtime_context(
        problem,
        individual_strategy(
            problem,
            algorithm=PSO(),
            manager=GlobalSurrogateManager(_NaNRegression()),
            feedback_builder=ComparatorWorstFallback(MixedFeedback()),
            ratio=0.4,
        ),
        termination=max_gen(1),
        seed=3,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
        before = run.optimization.observation.population
        filled = [
            row
            for row, code in enumerate(constraint_source_codes(before))
            if code == UNKNOWN_SOURCE_CODE
        ]
        assert filled
        old_floor = float(before.get_array("cv")[filled[0]])
        assert old_floor > 0.0
        run.request(
            ReplaceComponent(
                "violation_aggregator",
                lambda violations, x, g: 0.1 * np.sum(violations, axis=1),
            )
        )
        assert run.step() is StepStatus.FINISHED
        population = run.optimization.observation.population
        sources = constraint_source_codes(population)
        unfilled = [
            row for row, code in enumerate(sources) if code != UNKNOWN_SOURCE_CODE
        ]
        floor = float(np.max(population.get_array("cv")[unfilled]))
        assert floor < old_floor
        for row in filled:
            assert population.get_array("cv")[row] == pytest.approx(old_floor)


def test_builder_own_cv_is_untouched_before_and_after_exchange() -> None:
    class _OwnCvFeedback(MixedFeedback):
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
            return FeedbackResult(
                result.candidate_ids,
                result.f,
                result.g,
                np.full(len(result.candidate_ids), 99.0),
                result.evaluated_mask,
                np.full(len(result.candidate_ids), 255, dtype=np.uint8),
                result.artifacts,
            )

    artifacts_seen: list[dict[str, np.ndarray]] = []

    class _CapturingFallback(ComparatorWorstFallback):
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
            artifacts_seen.append(dict(result.artifacts))
            return result

    problem = optional_constraint_sphere_problem(constrained=True)
    with strategy_runtime_context(
        problem,
        individual_strategy(
            problem,
            algorithm=PSO(),
            manager=GlobalSurrogateManager(_NaNRegression()),
            feedback_builder=_CapturingFallback(_OwnCvFeedback()),
            ratio=0.4,
        ),
        termination=max_gen(1),
        seed=3,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
        assert artifacts_seen and all(not seen for seen in artifacts_seen)
        before = run.optimization.observation.population
        assert np.all(before.get_array("cv") == 99.0)
        run.request(
            ReplaceComponent(
                "violation_aggregator",
                lambda violations, x, g: 10.0 + g[:, 0],
            )
        )
        assert run.step() is StepStatus.FINISHED
        population = run.optimization.observation.population
        sources = constraint_source_codes(population)
        measured = [row for row, code in enumerate(sources) if code == TRUE_SOURCE_CODE]
        unmeasured = [
            row for row, code in enumerate(sources) if code != TRUE_SOURCE_CODE
        ]
        assert len(measured) == 2
        np.testing.assert_allclose(
            population.get_array("cv")[measured],
            10.0 + population.get_array("g")[measured, 0],
        )
        for row in unmeasured:
            assert population.get_array("cv")[row] == pytest.approx(99.0)
            assert sources[row] == UNKNOWN_SOURCE_CODE


def test_prefilled_candidate_constraint_code_is_not_read_or_raised() -> None:
    class _PrefilledAlgorithm(Algorithm):
        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, comparator
            count = len(population) if n_offspring is None else n_offspring
            candidates = population.empty_like(capacity=count)
            candidates.extend({"x": np.asarray(population.get_array("x"))[:count, :]})
            candidates.update_array(
                "_constraint_source",
                np.full(count, 2, dtype=np.uint8),
            )
            return candidates

        def tell(self, population, offspring, feedback, *, comparator):
            del feedback, comparator
            population.clear()
            population._extend_internal(offspring, preserve_ids=True)
            return population

    problem = optional_constraint_sphere_problem(constrained=True)
    with strategy_runtime_context(
        problem,
        individual_strategy(
            problem,
            algorithm=_PrefilledAlgorithm(),
            manager=GlobalSurrogateManager(ConstantRegression(1.0)),
            feedback_builder=MixedFeedback(),
            ratio=0.4,
        ),
        termination=max_gen(1),
        seed=3,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
        population = run.optimization.observation.population
        sources = constraint_source_codes(population)
        assert set(sources) <= {TRUE_SOURCE_CODE, UNKNOWN_SOURCE_CODE}
        assert TRUE_SOURCE_CODE in sources
        for row, code in enumerate(sources):
            if code == TRUE_SOURCE_CODE:
                assert population.get_array("cv")[row] == pytest.approx(
                    max(0.0, population.get_array("g")[row, 0])
                )
            else:
                assert population.get_array("cv")[row] == pytest.approx(0.0)
        run.request(
            ReplaceComponent(
                "violation_aggregator",
                lambda violations, x, g: 10.0 + g[:, 0],
            )
        )
        assert run.step() is StepStatus.FINISHED
        population = run.optimization.observation.population
        sources = constraint_source_codes(population)
        for row, code in enumerate(sources):
            if code == UNKNOWN_SOURCE_CODE:
                assert population.get_array("cv")[row] == pytest.approx(0.0)
            else:
                assert code == TRUE_SOURCE_CODE
                assert population.get_array("cv")[row] == pytest.approx(
                    10.0 + population.get_array("g")[row, 0]
                )


def test_true_evaluation_overwrites_prefilled_constraint_code() -> None:
    class _PrefilledAlgorithm(Algorithm):
        def ask(self, population, archive, *, n_offspring, comparator):
            del archive, comparator
            count = len(population) if n_offspring is None else n_offspring
            candidates = population.empty_like(capacity=count)
            candidates.extend({"x": np.asarray(population.get_array("x"))[:count, :]})
            candidates.update_array(
                "_constraint_source",
                np.full(count, 2, dtype=np.uint8),
            )
            return candidates

        def tell(self, population, offspring, feedback, *, comparator):
            del feedback, comparator
            population.clear()
            population._extend_internal(offspring, preserve_ids=True)
            return population

    problem = optional_constraint_sphere_problem(constrained=True)
    with strategy_runtime_context(
        problem,
        individual_strategy(
            problem,
            algorithm=_PrefilledAlgorithm(),
            manager=GlobalSurrogateManager(ConstantRegression(1.0)),
            feedback_builder=MixedFeedback(),
            ratio=1.0,
        ),
        termination=max_gen(1),
        seed=3,
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.ADVANCED
        population = run.optimization.observation.population
        assert all(
            code == TRUE_SOURCE_CODE for code in constraint_source_codes(population)
        )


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
def test_default_ratio_planner_stops_before_an_over_budget_plan(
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
        assert run.step() is StepStatus.ADVANCED
        assert run.step() is StepStatus.FINISHED
        assert run.ledger.charged == 8
        assert len(evaluator.submitted) == 1
        assert feedback.calls == []
        assert run.optimization.finish_reason == "hard_max_fe"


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
            surrogate.predict_failures = StickyList([1])
        elif stage == "post_fit":
            surrogate.post_fit_failures = StickyList([1])
        elif stage == "tell":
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
        replacement_acquisition = MeanPrediction()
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


def test_maximization_lcb_direction_reads_bound_problem_without_copy() -> None:
    problem = maximised_sphere_problem()
    lcb = LowerConfidenceBound()
    strategy = individual_strategy(problem, acquisition=lcb)
    assert strategy.acquisition is lcb
    assert getattr(lcb, "direction", None) is None
    prediction = SurrogatePrediction.objective(
        value=np.array([[1.0], [3.0]]), std=np.ones((2, 1))
    )
    x = np.zeros((2, 2))
    rng = np.random.default_rng(0)
    undirected = LowerConfidenceBound().evaluate(x, prediction, None, rng=rng)
    strategy = individual_strategy(
        problem,
        manager=rbf_surrogate_manager(SklearnGPRSurrogate()),
        acquisition=lcb,
    )
    with strategy_runtime_context(
        problem, strategy, termination=max_gen(1), seed=79
    ) as run:
        assert run.step() is StepStatus.ADVANCED
        directed = lcb.evaluate(x, prediction, None, rng=rng)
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
            "a": MeanPrediction(),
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
    with pytest.raises(ConfigurationError, match="comparator"):
        strategy.propose(None, None, limit=None, comparator=None)
    results = ProposalResults(
        candidates=Population([PopulationAttribute("id", np.int64, (), -1)], 0),
        predictions=None,
        plan_state=None,
        evaluated=None,
        arrived=None,
        final=True,
    )
    with pytest.raises(ConfigurationError, match="comparator"):
        strategy.apply_results(results, results.candidates, None, comparator=None)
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


def test_explicit_planner_over_budget_stops_before_issuing() -> None:
    problem = optional_constraint_sphere_problem()
    evaluator = ScriptedEvaluator()
    with strategy_runtime_context(
        problem,
        individual_strategy(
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
        assert run.ledger.charged == 8
        assert run.optimization.observation.step == 0
        assert run.optimization.decision_count == 0
        assert len(evaluator.submitted) == submitted
        assert run.optimization.finish_reason == "hard_max_fe"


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
        assert run.step() is StepStatus.FINISHED
        assert len(evaluator.submitted) == 1
        assert run.ledger.charged == 8
        assert run.optimization.finish_reason == "hard_max_fe"
    with strategy_runtime_context(
        problem,
        individual_strategy(problem, ratio=0.0),
        termination=max_gen(1),
        seed=113,
    ) as run:
        assert run.step() is StepStatus.ADVANCED and run.step() is StepStatus.ADVANCED
        assert run.ledger.charged == 9
